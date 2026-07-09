"""Core state, reward, and MPC logic from Behavior-based_Navigation env_coop.py."""

from math import pi
import math
import random

import numpy as np

from .mpc_filter import create_mpc_filter

NUM_AGENTS = 3
ACT_STATE_DIMENSION = 12
SCAN_SIZE = 40
ACTION_V_MAX = 0.75
ACTION_W_MAX = 0.75
LIDAR_MAX_RANGE = 5.0
# ugv_behavior body is 0.4 x 0.3 m with lidar at center → ~0.20 m to front/rear edge.
MIN_COLLISION_RANGE = 0.20
# Stuck while this close to a hit counts as collision (pressed against wall/obstacle).
STUCK_NEAR_RANGE = 0.25
STUCK_STEPS = 30
# Matches MPC / training arena bounds (formation_behavior_world walls at ±5 m).
WORLD_BOUND = 4.65
HIDDEN_OBSTACLE_XY = (20.0, 20.0)


def wrap_angle(angle):
    while angle > pi:
        angle -= 2 * pi
    while angle < -pi:
        angle += 2 * pi
    return angle


def normalize_action(vel, w, max_v=0.75, min_v=0.0, max_w=0.75, min_w=-0.75):
    return (vel - min_v) / (max_v - min_v), (w - min_w) / (max_w - min_w)


class BehaviorCore:
    """Environment-independent logic matching env_coop.py."""

    def __init__(self, act_state_dim=ACT_STATE_DIMENSION, scan_size=SCAN_SIZE):
        self.act_state_dim = act_state_dim
        self.scan_size = scan_size
        self.dist_robots = 1.5
        self.goal_x = 0.0
        self.goal_y = 0.0
        self.goal_distance = 0.0
        self.past_distance = 20.0
        self.get_goalbox = False
        self.goals_cnt = 0
        self.cols = 0
        self.cntr_rewards = 0

        self.position = np.zeros((NUM_AGENTS, 2))
        self.yaw = np.zeros(NUM_AGENTS)
        self.past_position = np.zeros((NUM_AGENTS, 2))
        self.past_yaw = np.zeros(NUM_AGENTS)
        self.past_action = np.zeros((NUM_AGENTS, 2))
        self.action = np.zeros((NUM_AGENTS, 2))
        self.ret_act = np.zeros((NUM_AGENTS, 2))
        self.obst_dist = np.full(6, 5.0)
        self.stopped = np.zeros(NUM_AGENTS, dtype=int)
        self.heading_rob_goal = np.zeros(NUM_AGENTS)
        self.state_actor_scan = np.zeros((NUM_AGENTS, scan_size))
        self.scan_angle_inc = 2 * pi / scan_size
        self.ang_min = -pi

        self.dist_01 = 0.0
        self.dist_02 = 0.0
        self.dist_12 = 0.0
        self.dist0 = 0.0
        self.dist1 = 0.0
        self.dist_goal = 0.0
        self.rel_ang_robs1 = 0.0
        self.rel_ang_robs2 = 0.0
        self.centroid_pos_x = 0.0
        self.centroid_pos_y = 0.0
        self.min_scan = 0.0
        self.closest_obst_dist = np.zeros(NUM_AGENTS)

        self.mpc_filters = [create_mpc_filter() for _ in range(NUM_AGENTS)]

    def sample_goal(self):
        self.goal_x = random.randrange(-35, 35) / 10.0
        self.goal_y = random.randrange(-35, 35) / 10.0

    def sample_reset_poses(self):
        limits = [
            (0.5, 4.0, 0.5, 4.0),
            (0.5, 4.0, -4.0, -0.5),
            (-4.0, -0.5, -4.0, -0.5),
        ]
        thetas = [0.0, pi / 2, -pi / 2, pi]
        poses = []
        for i in range(NUM_AGENTS):
            x = random.uniform(limits[i][0], limits[i][1])
            y = random.uniform(limits[i][2], limits[i][3])
            yaw = thetas[random.randint(0, 2)]
            poses.append({"x": x, "y": y, "z": 0.1, "yaw": yaw})
        return poses

    def sample_obstacle_poses(self, active=True):
        """Random obstacle layout for eval; park off-screen when inactive."""
        if not active:
            return [
                {"x": HIDDEN_OBSTACLE_XY[0], "y": HIDDEN_OBSTACLE_XY[1], "z": 0.25}
                for _ in range(3)
            ]
        return [
            {"x": random.uniform(-3.5, 3.5), "y": random.uniform(-3.5, 3.5), "z": 0.25}
            for _ in range(3)
        ]

    def reset_eval_trial(self, dist_robots=1.5, use_obstacles=False):
        """Paper-style single-goal eval reset with fixed formation spacing."""
        return self.reset_episode(use_obstacles=use_obstacles, dist_robots=dist_robots)

    def update_robot_state(self, positions, yaws, scans):
        self.past_position = self.position.copy()
        self.past_yaw = self.yaw.copy()
        self.position = np.array(positions)
        self.yaw = np.array(yaws)

        scan_np = np.array(scans, dtype=np.float32)
        scan_np[np.isinf(scan_np)] = LIDAR_MAX_RANGE
        scan_np[np.isnan(scan_np)] = 0.0
        if scan_np.shape[1] != self.scan_size:
            scan_np = self._resample_scans(scan_np)
        self.state_actor_scan = scan_np

        self.centroid_pos_x = float(np.mean(self.position[:, 0]))
        self.centroid_pos_y = float(np.mean(self.position[:, 1]))
        self.dist_01 = round(float(np.linalg.norm(self.position[0] - self.position[1])), 2)
        self.dist_02 = round(float(np.linalg.norm(self.position[0] - self.position[2])), 2)
        self.dist_12 = round(float(np.linalg.norm(self.position[1] - self.position[2])), 2)

        for ind in range(NUM_AGENTS):
            heading = math.atan2(
                self.goal_y - self.position[ind, 1],
                self.goal_x - self.position[ind, 0],
            )
            heading_r = heading - self.yaw[ind]
            if heading_r > pi:
                heading_r -= 2 * pi
            elif heading_r < -pi:
                heading_r += 2 * pi
            self.heading_rob_goal[ind] = round(heading_r, 2)

        self.past_distance = self.goal_distance
        self.goal_distance = round(
            math.hypot(self.goal_x - self.centroid_pos_x, self.goal_y - self.centroid_pos_y), 2
        )

    def _resample_scans(self, scans):
        resampled = []
        for scan in scans:
            if len(scan) == self.scan_size:
                resampled.append(scan)
            else:
                indices = np.linspace(0, len(scan) - 1, self.scan_size).astype(int)
                resampled.append(scan[indices])
        return np.array(resampled)

    def closest_obstacle(self, scan, ind):
        agents = [i for i in range(NUM_AGENTS) if i != ind]
        sorted_scan = np.sort(scan, kind="mergesort")
        rot_mat = np.array(
            [
                [math.cos(self.yaw[ind]), -math.sin(self.yaw[ind]), self.position[ind, 0]],
                [math.sin(self.yaw[ind]), math.cos(self.yaw[ind]), self.position[ind, 1]],
                [0, 0, 1],
            ]
        )
        indx = 0
        obst_dist_x = self.position[ind, 0] + LIDAR_MAX_RANGE
        obst_dist_y = self.position[ind, 1]
        for value in sorted_scan:
            if value <= 0:
                continue
            indx = scan.tolist().index(value)
            rad = self.scan_angle_inc * indx
            vec_loc = np.array([value * math.cos(rad), value * math.sin(rad), 1.0])
            vec_rot = rot_mat @ vec_loc
            obst_dist_x = vec_rot[0]
            obst_dist_y = vec_rot[1]
            if (
                math.hypot(obst_dist_x - self.position[ind, 0], obst_dist_y - self.position[ind, 1])
                < 0.25
            ):
                continue
            dist_n1 = round(
                math.hypot(obst_dist_x - self.position[agents[0], 0], obst_dist_y - self.position[agents[0], 1]),
                2,
            )
            dist_n2 = round(
                math.hypot(obst_dist_x - self.position[agents[1], 0], obst_dist_y - self.position[agents[1], 1]),
                2,
            )
            if dist_n1 > 0.2 and dist_n2 > 0.2:
                break
        return indx, obst_dist_x, obst_dist_y

    def _scan_min_raw(self, ind):
        return float(np.min(self.state_actor_scan[ind]))

    def _near_world_boundary(self, ind, margin=None):
        if margin is None:
            margin = MIN_COLLISION_RANGE + 0.15
        x, y = self.position[ind, 0], self.position[ind, 1]
        return (
            x >= WORLD_BOUND - margin
            or x <= -WORLD_BOUND + margin
            or y >= WORLD_BOUND - margin
            or y <= -WORLD_BOUND + margin
        )

    def _expand_formation_collision_chain(self, involved):
        """If the lead robot hits a wall, count compressed teammates behind it too."""
        chain = set(involved)
        changed = True
        chain_span = self.dist_robots + 0.25
        while changed:
            changed = False
            for i in range(NUM_AGENTS):
                if i in chain:
                    continue
                for j in chain:
                    if float(np.linalg.norm(self.position[i] - self.position[j])) <= chain_span:
                        chain.add(i)
                        changed = True
                        break
        return chain

    def _record_step_collisions(self, dones):
        """Count one collision event per step, even when multiple robots are involved."""
        involved = set()
        for i in range(NUM_AGENTS):
            scan_min = self._scan_min_raw(i)
            if MIN_COLLISION_RANGE > scan_min > 0:
                involved.add(i)
            elif dones[i] and 0 < scan_min < STUCK_NEAR_RANGE:
                involved.add(i)

        if not involved:
            return

        if any(self._near_world_boundary(i) for i in involved):
            for i in range(NUM_AGENTS):
                if self._near_world_boundary(i):
                    involved.add(i)

        involved = self._expand_formation_collision_chain(involved)
        self.cols += 1

    def get_agent_state(self, ind):
        heading_r = self.heading_rob_goal[ind]
        done = False

        if ind == 0:
            self.dist0 = self.dist_01
            self.dist1 = self.dist_02
        elif ind == 1:
            self.dist0 = self.dist_01
            self.dist1 = self.dist_12
        else:
            self.dist0 = self.dist_02
            self.dist1 = self.dist_12

        rel_1 = wrap_angle(
            math.atan2(
                self.position[self._neighbor_a(ind), 1] - self.position[ind, 1],
                self.position[self._neighbor_a(ind), 0] - self.position[ind, 0],
            )
            - self.yaw[ind]
        )
        rel_2 = wrap_angle(
            math.atan2(
                self.position[self._neighbor_b(ind), 1] - self.position[ind, 1],
                self.position[self._neighbor_b(ind), 0] - self.position[ind, 0],
            )
            - self.yaw[ind]
        )
        self.rel_ang_robs1 = rel_1
        self.rel_ang_robs2 = rel_2
        self.dist_goal = round(
            math.hypot(self.goal_x - self.position[ind, 0], self.goal_y - self.position[ind, 1]), 2
        )

        scan_min = self._scan_min_raw(ind)
        if MIN_COLLISION_RANGE > scan_min > 0:
            done = True

        px = round(self.position[ind, 0], 2)
        py = round(self.position[ind, 1], 2)
        ppx = round(self.past_position[ind, 0], 2)
        ppy = round(self.past_position[ind, 1], 2)
        if px == ppx and py == ppy:
            self.stopped[ind] += 1
            if self.stopped[ind] == STUCK_STEPS:
                self.stopped[ind] = 0
                done = True
        else:
            self.stopped[ind] = 0

        scan = self.state_actor_scan[ind]
        indx, obst_x, obst_y = self.closest_obstacle(scan, ind)
        self.obst_dist[ind * 2] = obst_x
        self.obst_dist[ind * 2 + 1] = obst_y
        min_scan = scan[indx]
        rad = self.scan_angle_inc * indx
        if rad > pi:
            rad -= 2 * pi
        elif rad < -pi:
            rad += 2 * pi
        self.min_scan = float(min(scan))
        self.closest_obst_dist[ind] = float(min_scan)

        past_v, past_w = normalize_action(self.past_action[ind, 0], self.past_action[ind, 1])
        state_actor = [
            min_scan,
            rad,
            self.dist0,
            self.rel_ang_robs1,
            self.dist1,
            self.rel_ang_robs2,
            self.dist_goal,
            heading_r,
            past_v,
            past_w,
            self.goal_distance,
            self.dist_robots,
        ]

        if self.goal_distance < 0.2:
            self.get_goalbox = True

        return np.asarray(state_actor, dtype=np.float32), done

    def _neighbor_a(self, ind):
        return {0: 1, 1: 0, 2: 0}[ind]

    def _neighbor_b(self, ind):
        return {0: 2, 1: 2, 2: 1}[ind]

    def compute_reward(self, done, ind):
        if self.dist0 <= (self.dist_robots - 0.05) or self.dist0 >= (self.dist_robots + 0.05):
            r1 = -2.0 * abs(self.dist0 - self.dist_robots)
        else:
            r1 = 0.0
        if self.dist1 <= (self.dist_robots - 0.05) or self.dist1 >= (self.dist_robots + 0.05):
            r2 = -2.0 * abs(self.dist1 - self.dist_robots)
        else:
            r2 = 0.0

        r3 = -3.5 * self.goal_distance
        r4 = -5.0 * abs(self.action[ind, 0] - self.ret_act[ind, 0])
        r5 = -5.0 * abs(self.action[ind, 1] - self.ret_act[ind, 1])
        # Paper r_i^obs: negative distance to closest obstacle (d_i^obs from lidar).
        r6 = -self.closest_obst_dist[ind]
        reward = r1 + r2 + r3 + r4 + r5 + r6

        if done:
            reward = -7000.0

        if self.get_goalbox:
            reward = 300.0
            self.cntr_rewards += 1
            if self.cntr_rewards == 3:
                self.get_goalbox = False
                self.cntr_rewards = 0
                self.goals_cnt += 1
                self.sample_goal()

        return reward, done

    def run_mpc(self, action, past_action):
        """Paper step part 1: MPC filter only (publish + odom read happen externally)."""
        self.past_action = past_action.copy()
        self.action = action.copy()
        self.ret_act = []

        neighbor_map = {
            0: (1, 2),
            1: (0, 2),
            2: (0, 1),
        }

        for i in range(NUM_AGENTS):
            n1, n2 = neighbor_map[i]
            curr_state = np.array(
                [round(self.position[i, 0], 2), round(self.position[i, 1], 2), round(self.yaw[i], 2)]
            )
            filtered = self.mpc_filters[i].run_mpc(
                action[i],
                curr_state,
                self.obst_dist[2 * i],
                self.obst_dist[2 * i + 1],
                self.position[n1, 0],
                self.position[n1, 1],
                self.position[n2, 0],
                self.position[n2, 1],
                i,
            )
            self.ret_act.append(np.asarray(filtered, dtype=np.float32))

        self.ret_act = np.array(self.ret_act, dtype=np.float32)
        return self.ret_act.copy()

    def evaluate(self, action, past_action):
        """Paper step part 2: state, reward, done after critic_getState / odom update."""
        self.past_action = past_action.copy()
        self.action = action.copy()

        states = np.zeros((NUM_AGENTS, self.act_state_dim), dtype=np.float32)
        dones = np.zeros(NUM_AGENTS, dtype=bool)
        rewards = np.zeros(NUM_AGENTS, dtype=np.float32)
        norm_scans = []
        rl_act_norm = np.array(self.ret_act, dtype=np.float32).copy()

        for i in range(NUM_AGENTS):
            state_act, done = self.get_agent_state(i)
            reward, done = self.compute_reward(done, i)
            states[i] = state_act
            dones[i] = done
            rewards[i] = reward
            norm_scans.append(self.state_actor_scan[i] / LIDAR_MAX_RANGE)
            rl_act_norm[i, 0], rl_act_norm[i, 1] = normalize_action(
                self.action[i, 0], self.action[i, 1]
            )

        self._record_step_collisions(dones)

        state_critic = states.reshape(1, -1)
        form_error = (
            abs(self.dist_01 - self.dist_robots)
            + abs(self.dist_02 - self.dist_robots)
            + abs(self.dist_12 - self.dist_robots)
        )
        return (
            state_critic,
            states,
            rewards,
            dones,
            norm_scans,
            form_error,
            np.array(self.ret_act),
            rl_act_norm,
            self.cols,
            self.goals_cnt,
        )

    def step(self, action, past_action):
        """Convenience wrapper (assumes odom already reflects last published cmd)."""
        self.run_mpc(action, past_action)
        return self.evaluate(action, past_action)

    def reset_episode(self, use_obstacles=False, dist_robots=None):
        if dist_robots is None:
            self.dist_robots = random.choice([1.0, 1.5, 1.25])
        else:
            self.dist_robots = float(dist_robots)
        self.cols = 0
        self.goals_cnt = 0
        self.stopped = np.zeros(NUM_AGENTS, dtype=int)
        self.position = np.zeros((NUM_AGENTS, 2))
        self.past_position = np.zeros((NUM_AGENTS, 2))
        self.yaw = np.zeros(NUM_AGENTS)
        self.past_yaw = np.zeros(NUM_AGENTS)
        self.action = np.zeros((NUM_AGENTS, 2))
        self.ret_act = np.zeros((NUM_AGENTS, 2))
        self.get_goalbox = False
        self.cntr_rewards = 0
        self.obst_dist = np.full(6, 5.0)
        self.closest_obst_dist = np.zeros(NUM_AGENTS)
        self.sample_goal()
        robot_poses = self.sample_reset_poses()
        obstacle_poses = self.sample_obstacle_poses(active=use_obstacles)
        return robot_poses, obstacle_poses

    def build_initial_states(self):
        states = np.zeros((NUM_AGENTS, self.act_state_dim), dtype=np.float32)
        norm_scans = []
        for i in range(NUM_AGENTS):
            state, _ = self.get_agent_state(i)
            states[i] = state
            norm_scans.append(self.state_actor_scan[i] / LIDAR_MAX_RANGE)
        return states.reshape(1, -1), states, norm_scans
