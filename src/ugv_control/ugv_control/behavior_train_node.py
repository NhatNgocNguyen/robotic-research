#!/usr/bin/env python3
"""ROS2 training node for SAC+ATT behavior-based cooperative navigation."""

import copy
import math
import os
import random
import threading
import time

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

from ugv_control.behavior.behavior_core import (
    ACT_STATE_DIMENSION,
    NUM_AGENTS,
    SCAN_SIZE,
    BehaviorCore,
    wrap_angle,
)
from ugv_control.behavior.gazebo_env import GazeboEpisodeReset
from ugv_control.behavior.mpc_filter import create_mpc_filter
from ugv_control.behavior.replay_buffer import MultiAgentReplayBuffer
from ugv_control.behavior.replay_buffer import device
from ugv_control.behavior.sac_att import SAC


ROBOT_NAMES = ["ugv1", "ugv2", "ugv3"]
ACTION_V_MAX = 0.75
ACTION_W_MAX = 0.75
REPLAY_INITIAL = 2000


class BehaviorTrainer(Node):
    def __init__(self):
        super().__init__("behavior_trainer")

        self.declare_parameter("control_rate", 20.0)
        self.declare_parameter("max_steps", 1500)
        self.declare_parameter("num_episodes", 4000)
        self.declare_parameter("checkpoint_interval", 100)
        self.declare_parameter("output_dir", "./checkpoints")
        self.declare_parameter("world_name", "formation_world")
        self.declare_parameter("train_interval", 4)
        self.declare_parameter("train_batch_size", 0)
        self.declare_parameter("training_stage", 0)
        self.declare_parameter("stage1_episodes", 4000)
        self.declare_parameter("stage2_episodes", 4000)
        self.declare_parameter("pretrained_model_path", "")

        self.control_rate = self.get_parameter("control_rate").value
        self.max_steps = self.get_parameter("max_steps").value
        self.num_episodes = self.get_parameter("num_episodes").value
        self.checkpoint_interval = self.get_parameter("checkpoint_interval").value
        self.output_dir = self.get_parameter("output_dir").value
        self.world_name = self.get_parameter("world_name").value
        self.train_interval = max(1, int(self.get_parameter("train_interval").value))
        self.training_stage = int(self.get_parameter("training_stage").value)
        self.stage1_episodes = int(self.get_parameter("stage1_episodes").value)
        self.stage2_episodes = int(self.get_parameter("stage2_episodes").value)
        self.pretrained_model_path = self.get_parameter("pretrained_model_path").value
        train_batch_size = int(self.get_parameter("train_batch_size").value)
        if train_batch_size <= 0:
            train_batch_size = 256 if device.type == "cuda" else 128
        self.train_batch_size = train_batch_size

        if device.type == "cpu":
            torch.set_num_threads(4)

        if self.training_stage not in (0, 1, 2):
            raise ValueError("training_stage must be 0 (full curriculum), 1, or 2")

        os.makedirs(self.output_dir, exist_ok=True)
        self._configure_training_stage()

        seed = random.randint(1, 100)
        random.seed(seed)
        np.random.seed(seed)
        self.get_logger().info(f"Training seed: {seed}")

        create_mpc_filter()
        self.get_logger().info("Acados MPC safety filter enabled")

        self.core = BehaviorCore(ACT_STATE_DIMENSION, SCAN_SIZE)
        self.positions = [None] * NUM_AGENTS
        self.yaws = [None] * NUM_AGENTS
        self.scans = [None] * NUM_AGENTS
        self._odom_msgs = [None] * NUM_AGENTS
        self._odom_spawn = [None] * NUM_AGENTS
        self._odom_baseline = [None] * NUM_AGENTS
        self._last_step_time = None
        self.past_action = np.zeros((NUM_AGENTS, 2), dtype=np.float32)
        self._sensor_cb_group = ReentrantCallbackGroup()

        self.cmd_pubs = [
            self.create_publisher(Twist, f"/{name}/cmd_vel", 10) for name in ROBOT_NAMES
        ]
        for i, name in enumerate(ROBOT_NAMES):
            self.create_subscription(
                Odometry,
                f"/{name}/odom",
                lambda msg, idx=i: self._odom_cb(msg, idx),
                10,
                callback_group=self._sensor_cb_group,
            )
            self.create_subscription(
                LaserScan,
                f"/{name}/scan",
                lambda msg, idx=i: self._scan_cb(msg, idx),
                10,
                callback_group=self._sensor_cb_group,
            )

        state_dim = ACT_STATE_DIMENSION * NUM_AGENTS
        self.replay_buffer = MultiAgentReplayBuffer(
            state_dim, ACT_STATE_DIMENSION, 2, NUM_AGENTS, SCAN_SIZE
        )
        self.policy = SAC(
            seed,
            state_dim,
            ACT_STATE_DIMENSION,
            2,
            ACTION_V_MAX,
            ACTION_W_MAX,
            SCAN_SIZE,
            self.replay_buffer,
            batch_size=self.train_batch_size,
        )
        if self.pretrained_model_path:
            self.policy.load(self.pretrained_model_path)
            self.get_logger().info(f"Loaded pretrained model: {self.pretrained_model_path}")

        self._policy_lock = threading.Lock()
        self._train_thread = None
        self._training_active_logged = False
        self._episode_start_time = None

        self.episode = 0
        self._stage_episode = 0
        self.step = 0
        self.state_c = None
        self.state_act = None
        self.norm_scans = None
        self.past_norm_scans = np.zeros((NUM_AGENTS, SCAN_SIZE), dtype=np.float32)
        self._last_goals_cnt = 0
        self._sensor_wait_logged = False
        self._deferred_episode_start = True
        self.episode_reset = GazeboEpisodeReset(self, self.world_name, self.get_logger())

        self._warmup_mpc_solvers()

        self.get_logger().info(f"Using PyTorch device: {device}")
        self.get_logger().info(
            f"SAC train_interval={self.train_interval}, batch_size={self.train_batch_size}"
        )
        self.get_logger().info(self._stage_description())
        self.get_logger().info("Behavior-based SAC+ATT trainer initialized")

    def _configure_training_stage(self):
        if self.training_stage == 1:
            self._current_stage = 1
            self._use_obstacles = False
            self.stage1_episodes = self.num_episodes
            self._active_output_dir = os.path.join(self.output_dir, "stage1")
        elif self.training_stage == 2:
            if not self.pretrained_model_path:
                raise ValueError("pretrained_model_path is required when training_stage=2")
            self._current_stage = 2
            self._use_obstacles = True
            self.stage2_episodes = self.num_episodes
            self._active_output_dir = os.path.join(self.output_dir, "stage2")
        else:
            self._current_stage = 1
            self._use_obstacles = False
            self._active_output_dir = os.path.join(self.output_dir, "stage1")
        os.makedirs(self._active_output_dir, exist_ok=True)

    def _stage_episode_limit(self):
        if self._current_stage == 1:
            return self.stage1_episodes
        return self.stage2_episodes

    def _stage_description(self):
        if self.training_stage == 0:
            return (
                f"Paper curriculum: stage 1 ({self.stage1_episodes} eps, no obstacles) -> "
                f"stage 2 ({self.stage2_episodes} eps, obstacles)"
            )
        if self.training_stage == 1:
            return f"Stage 1 only: {self.stage1_episodes} episodes, empty room, no obstacles"
        return f"Stage 2 only: {self.stage2_episodes} episodes, obstacles enabled"

    def _episode_label(self):
        return f"Stage {self._current_stage} episode {self._stage_episode}/{self._stage_episode_limit()}"

    def _training_finished(self):
        if self.training_stage == 1:
            return self._stage_episode >= self.stage1_episodes
        if self.training_stage == 2:
            return self._stage_episode >= self.stage2_episodes
        return self._current_stage == 2 and self._stage_episode >= self.stage2_episodes

    def _should_transition_to_stage2(self):
        return (
            self.training_stage == 0
            and self._current_stage == 1
            and self._stage_episode >= self.stage1_episodes
        )

    def _transition_to_stage2(self):
        self._wait_for_policy()
        final_path = os.path.join(self.output_dir, "stage1", "stage1_final")
        self.policy.save(final_path)
        self.get_logger().info("=" * 72)
        self.get_logger().info(
            f"Stage 1 complete ({self.stage1_episodes} episodes, no obstacles). "
            f"Saved checkpoint: {final_path}"
        )
        self.get_logger().info(
            "Stage 2: loading continues from stage 1 weights, enabling random obstacles"
        )
        self.get_logger().info("=" * 72)
        self._current_stage = 2
        self._stage_episode = 0
        self._use_obstacles = True
        self._active_output_dir = os.path.join(self.output_dir, "stage2")
        os.makedirs(self._active_output_dir, exist_ok=True)
        self._training_active_logged = False

    def _warmup_mpc_solvers(self):
        """Compile each agent's MPC solver once at startup (paper keeps filters across episodes)."""
        self.get_logger().info("Pre-compiling Acados MPC solvers (one-time)...")
        dummy_state = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        for i in range(NUM_AGENTS):
            self.core.mpc_filters[i].run_mpc(
                np.array([0.1, 0.0], dtype=np.float64),
                dummy_state,
                5.0,
                5.0,
                1.0,
                1.0,
                -1.0,
                -1.0,
                i,
            )
        self.get_logger().info("Acados MPC solvers ready")

    def _yaw_from_quat(self, q):
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def _odom_cb(self, msg, idx):
        self._odom_msgs[idx] = msg
        spawn = self._odom_spawn[idx]
        if spawn is None:
            return

        pos = msg.pose.pose.position
        yaw = self._yaw_from_quat(msg.pose.pose.orientation)
        if self._odom_baseline[idx] is None:
            self._odom_baseline[idx] = (pos.x, pos.y, yaw)
            self.positions[idx] = np.array([spawn["x"], spawn["y"]], dtype=np.float32)
            self.yaws[idx] = float(spawn["yaw"])
            return

        bx, by, byaw = self._odom_baseline[idx]
        self.positions[idx] = np.array(
            [spawn["x"] + pos.x - bx, spawn["y"] + pos.y - by], dtype=np.float32
        )
        self.yaws[idx] = wrap_angle(spawn["yaw"] + yaw - byaw)

    def _rate_sleep(self):
        period = 1.0 / self.control_rate
        if self._last_step_time is not None:
            elapsed = time.monotonic() - self._last_step_time
            if elapsed < period:
                time.sleep(period - elapsed)
        self._last_step_time = time.monotonic()

    def _wait_for_sensors_after_reset(self, timeout_s=1.0):
        """Wait for first odom/scan after reset. Never call spin_once from a timer callback."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if all(self._odom_baseline[i] is not None for i in range(NUM_AGENTS)) and all(
                self.scans[i] is not None for i in range(NUM_AGENTS)
            ):
                return True
            time.sleep(0.05)
        return False

    def _scan_cb(self, msg, idx):
        ranges = np.array(msg.ranges, dtype=np.float32)
        if len(ranges) != SCAN_SIZE:
            indices = np.linspace(0, len(ranges) - 1, SCAN_SIZE).astype(int)
            ranges = ranges[indices]
        self.scans[idx] = ranges
        if msg.angle_increment > 0:
            self.core.scan_angle_inc = msg.angle_increment
            self.core.ang_min = msg.angle_min

    def _sensors_ready(self):
        return all(p is not None for p in self.positions) and all(s is not None for s in self.scans)

    def _stop_robots(self):
        stop = Twist()
        for pub in self.cmd_pubs:
            pub.publish(stop)

    def _reset_episode_world(self, robot_poses, obstacle_poses):
        self._stop_robots()
        failed = self.episode_reset.reset_episode(
            ROBOT_NAMES,
            robot_poses,
            self.core.goal_x,
            self.core.goal_y,
            obstacle_poses=obstacle_poses,
        )
        if failed:
            self.get_logger().warn(f"Episode reset pose failures: {', '.join(failed)}")

    def _publish_actions(self, actions):
        for pub, action in zip(self.cmd_pubs, actions):
            cmd = Twist()
            cmd.linear.x = float(action[0])
            cmd.angular.z = float(action[1])
            pub.publish(cmd)

    def _begin_episode(self):
        if self._should_transition_to_stage2():
            self._transition_to_stage2()

        if self._training_finished():
            self.get_logger().info("Training complete")
            self._stop_robots()
            if hasattr(self, "_timer") and self._timer is not None:
                self._timer.cancel()
            return

        self.episode += 1
        self._stage_episode += 1
        self.step = 0
        robot_poses, obstacle_poses = self.core.reset_episode(use_obstacles=self._use_obstacles)
        self._odom_spawn = [
            {"x": pose["x"], "y": pose["y"], "yaw": float(pose.get("yaw", 0.0))}
            for pose in robot_poses
        ]
        self._odom_baseline = [None] * NUM_AGENTS
        self.scans = [None] * NUM_AGENTS
        self.past_action = np.zeros((NUM_AGENTS, 2), dtype=np.float32)
        self.past_norm_scans = np.zeros((NUM_AGENTS, SCAN_SIZE), dtype=np.float32)
        for i, pose in enumerate(robot_poses):
            self.positions[i] = np.array([pose["x"], pose["y"]], dtype=np.float32)
            self.yaws[i] = float(pose.get("yaw", 0.0))
        self._last_step_time = None
        self.state_c = None
        self.state_act = None
        self.norm_scans = None
        self._last_goals_cnt = 0
        self._episode_start_time = time.monotonic()
        self._reset_episode_world(robot_poses, obstacle_poses)
        self._odom_baseline = [None] * NUM_AGENTS
        self._wait_for_sensors_after_reset()
        obstacle_msg = "obstacles on" if self._use_obstacles else "no obstacles"
        self.get_logger().info(
            f"{self._episode_label()} | {obstacle_msg} | "
            f"goal=({self.core.goal_x:.2f}, {self.core.goal_y:.2f})"
        )

    def _wait_for_policy(self):
        if self._train_thread is not None and self._train_thread.is_alive():
            self._train_thread.join()

    def _run_policy_train(self):
        with self._policy_lock:
            self.policy.train()

    def _maybe_schedule_train(self):
        if self.replay_buffer.len() <= REPLAY_INITIAL:
            return
        if self.step % self.train_interval != 0:
            return
        if not self._training_active_logged:
            self._training_active_logged = True
            self.get_logger().info(
                f"Replay buffer ready ({self.replay_buffer.len()} samples) — "
                f"SAC updates every {self.train_interval} step(s)"
            )
        if self._train_thread is not None and self._train_thread.is_alive():
            return
        self._train_thread = threading.Thread(target=self._run_policy_train, daemon=True)
        self._train_thread.start()

    def _training_step(self):
        if self._training_finished() and not self._deferred_episode_start:
            return

        if self._deferred_episode_start:
            self._deferred_episode_start = False
            self._begin_episode()
            return

        if not self._sensors_ready():
            if not self._sensor_wait_logged:
                self.get_logger().warn(
                    "Waiting for odometry and lidar on /ugv1..3/odom and /ugv1..3/scan"
                )
                self._sensor_wait_logged = True
            return

        self._sensor_wait_logged = False

        if self.state_act is None:
            self.core.update_robot_state(self.positions, self.yaws, self.scans)
            self.state_c, self.state_act, self.norm_scans = self.core.build_initial_states()
            return

        self._wait_for_policy()
        with self._policy_lock:
            action = self.policy.select_action(self.state_act, self.norm_scans)
        filtered_actions = self.core.run_mpc(action, self.past_action)
        self._publish_actions(filtered_actions)
        self.core.update_robot_state(self.positions, self.yaws, self.scans)
        (
            next_state_c,
            next_state_act,
            reward,
            done,
            next_norm_scans,
            form_error,
            _filtered_actions,
            act_norm,
            cols,
            goals,
        ) = self.core.evaluate(action, self.past_action)

        self.replay_buffer.add(
            self.state_c,
            self.state_act,
            self.norm_scans,
            self.past_norm_scans,
            act_norm,
            next_state_c,
            next_state_act,
            reward,
            done,
        )

        self._maybe_schedule_train()

        self.state_c = copy.deepcopy(next_state_c)
        self.state_act = copy.deepcopy(next_state_act)
        self.norm_scans = copy.deepcopy(next_norm_scans)
        self.past_norm_scans = copy.deepcopy(next_norm_scans)
        self.past_action = copy.deepcopy(action)
        self.step += 1
        self._rate_sleep()

        if self.step % 100 == 0:
            elapsed = time.monotonic() - self._episode_start_time
            self.get_logger().info(
                f"{self._episode_label()} step {self.step}/{self.max_steps} "
                f"({elapsed:.0f}s elapsed, buffer={self.replay_buffer.len()})"
            )

        if self.core.goals_cnt > self._last_goals_cnt:
            self.episode_reset.sync_goal_marker(self.core.goal_x, self.core.goal_y)
            self._last_goals_cnt = self.core.goals_cnt

        if done.any() or self.step >= self.max_steps:
            self._wait_for_policy()
            if done.any():
                self._stop_robots()
            avg_reward = float(np.sum(reward) / NUM_AGENTS)
            self.get_logger().info(
                f"{self._episode_label()} finished: steps={self.step}, reward={avg_reward:.1f}, "
                f"form_error={form_error:.3f}, cols={cols}, goals={goals}, "
                f"cmd=({float(np.mean(np.abs(filtered_actions[:, 0]))):.3f}, "
                f"{float(np.mean(np.abs(filtered_actions[:, 1]))):.3f})"
            )
            if self._stage_episode % self.checkpoint_interval == 0:
                path = os.path.join(self._active_output_dir, f"episode_{self._stage_episode}")
                self.policy.save(path)
                self.get_logger().info(f"Saved checkpoint: {path}")
            if (
                self._current_stage == 1
                and self._stage_episode >= self.stage1_episodes
                and self.training_stage == 1
            ):
                final_path = os.path.join(self.output_dir, "stage1", "stage1_final")
                self.policy.save(final_path)
                self.get_logger().info(f"Stage 1 final checkpoint: {final_path}")
            if self._current_stage == 2 and self._stage_episode >= self.stage2_episodes:
                final_path = os.path.join(self.output_dir, "stage2", "stage2_final")
                self.policy.save(final_path)
                self.get_logger().info(f"Stage 2 final checkpoint: {final_path}")
            self._begin_episode()


def main(args=None):
    rclpy.init(args=args)
    node = BehaviorTrainer()
    node._timer = node.create_timer(1.0 / node.control_rate, node._training_step)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
