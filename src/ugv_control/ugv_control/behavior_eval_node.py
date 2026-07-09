#!/usr/bin/env python3
"""Paper-style evaluation for trained SAC+ATT behavior-based navigation."""

import json
import math
import os
import statistics
import time

import numpy as np
import rclpy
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
from ugv_control.behavior.sac_att import SAC


ROBOT_NAMES = ["ugv1", "ugv2", "ugv3"]
ACTION_V_MAX = 0.75
ACTION_W_MAX = 0.75
SCENARIOS = {
    "no_obstacles": False,
    "with_obstacles": True,
}


class BehaviorEvaluator(Node):
    def __init__(self):
        super().__init__("behavior_evaluator")

        self.declare_parameter("control_rate", 20.0)
        self.declare_parameter("max_steps", 1500)
        self.declare_parameter("num_trials", 100)
        self.declare_parameter("model_path", "")
        self.declare_parameter("dist_robots", 1.5)
        self.declare_parameter("world_name", "formation_world")
        self.declare_parameter("output_dir", "./eval_results")
        self.declare_parameter("scenario", "all")
        self.declare_parameter("use_mpc", True)

        self.control_rate = self.get_parameter("control_rate").value
        self.max_steps = self.get_parameter("max_steps").value
        self.num_trials = int(self.get_parameter("num_trials").value)
        self.model_path = self.get_parameter("model_path").value
        self.dist_robots = float(self.get_parameter("dist_robots").value)
        self.world_name = self.get_parameter("world_name").value
        self.output_dir = self.get_parameter("output_dir").value
        self.scenario = self.get_parameter("scenario").value
        self.use_mpc = bool(self.get_parameter("use_mpc").value)

        if not self.model_path:
            raise ValueError("model_path parameter is required for evaluation")

        os.makedirs(self.output_dir, exist_ok=True)

        self.core = BehaviorCore(ACT_STATE_DIMENSION, SCAN_SIZE)
        self.episode_reset = GazeboEpisodeReset(self, self.world_name, self.get_logger())

        self.positions = [None] * NUM_AGENTS
        self.yaws = [None] * NUM_AGENTS
        self.scans = [None] * NUM_AGENTS
        self._odom_spawn = [None] * NUM_AGENTS
        self._odom_baseline = [None] * NUM_AGENTS
        self._last_step_time = None
        self.past_action = np.zeros((NUM_AGENTS, 2), dtype=np.float32)
        self._sensor_cb_group = ReentrantCallbackGroup()

        state_dim = ACT_STATE_DIMENSION * NUM_AGENTS
        self.policy = SAC(
            0,
            state_dim,
            ACT_STATE_DIMENSION,
            2,
            ACTION_V_MAX,
            ACTION_W_MAX,
            SCAN_SIZE,
            replay_buffer=None,
        )
        self.policy.load(self.model_path)
        self.get_logger().info(f"Loaded model: {self.model_path}")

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

        self._scenario_names = self._resolve_scenarios()
        self._scenario_idx = 0
        self._trial = 0
        self._step = 0
        self._state_act = None
        self._norm_scans = None
        self._deferred_start = True
        self._episode_start_time = None
        self._form_error_sum = 0.0
        self._form_error_steps = 0
        self._results = {name: [] for name in self._scenario_names}
        self._sensor_wait_logged = False

        self.get_logger().info(
            f"Paper-style eval: scenarios={self._scenario_names}, "
            f"trials/scenario={self.num_trials}, mpc={self.use_mpc}"
        )

    def _resolve_scenarios(self):
        if self.scenario == "all":
            return list(SCENARIOS.keys())
        if self.scenario not in SCENARIOS:
            raise ValueError(
                f"Unknown scenario '{self.scenario}'. Use one of: all, {', '.join(SCENARIOS)}"
            )
        return [self.scenario]

    def _current_scenario(self):
        return self._scenario_names[self._scenario_idx]

    def _use_obstacles(self):
        return SCENARIOS[self._current_scenario()]

    def _yaw_from_quat(self, q):
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def _odom_cb(self, msg, idx):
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

    def _rate_sleep(self):
        period = 1.0 / self.control_rate
        if self._last_step_time is not None:
            elapsed = time.monotonic() - self._last_step_time
            if elapsed < period:
                time.sleep(period - elapsed)
        self._last_step_time = time.monotonic()

    def _wait_for_sensors_after_reset(self, timeout_s=1.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if all(self._odom_baseline[i] is not None for i in range(NUM_AGENTS)) and all(
                self.scans[i] is not None for i in range(NUM_AGENTS)
            ):
                return True
            time.sleep(0.05)
        return False

    def _stop_robots(self):
        stop = Twist()
        for pub in self.cmd_pubs:
            pub.publish(stop)

    def _reset_trial(self):
        scenario = self._current_scenario()
        robot_poses, obstacle_poses = self.core.reset_eval_trial(
            dist_robots=self.dist_robots,
            use_obstacles=self._use_obstacles(),
        )
        self._odom_spawn = [
            {"x": pose["x"], "y": pose["y"], "yaw": float(pose.get("yaw", 0.0))}
            for pose in robot_poses
        ]
        self._odom_baseline = [None] * NUM_AGENTS
        self.scans = [None] * NUM_AGENTS
        self.past_action = np.zeros((NUM_AGENTS, 2), dtype=np.float32)
        self._state_act = None
        self._norm_scans = None
        self._step = 0
        self._form_error_sum = 0.0
        self._form_error_steps = 0
        self._episode_start_time = time.monotonic()
        self._last_step_time = None

        for i, pose in enumerate(robot_poses):
            self.positions[i] = np.array([pose["x"], pose["y"]], dtype=np.float32)
            self.yaws[i] = float(pose.get("yaw", 0.0))

        self._stop_robots()
        failed = self.episode_reset.reset_episode(
            ROBOT_NAMES,
            robot_poses,
            self.core.goal_x,
            self.core.goal_y,
            obstacle_poses=obstacle_poses,
        )
        if failed:
            self.get_logger().warn(f"Trial reset pose failures: {', '.join(failed)}")

        self._odom_baseline = [None] * NUM_AGENTS
        self._wait_for_sensors_after_reset()
        self.get_logger().info(
            f"[{scenario}] trial {self._trial + 1}/{self.num_trials} | "
            f"goal=({self.core.goal_x:.2f}, {self.core.goal_y:.2f})"
        )

    def _publish_actions(self, actions):
        for pub, action in zip(self.cmd_pubs, actions):
            cmd = Twist()
            cmd.linear.x = float(action[0])
            cmd.angular.z = float(action[1])
            pub.publish(cmd)

    def _apply_actions(self, action):
        if self.use_mpc:
            return self.core.run_mpc(action, self.past_action)
        return action.copy()

    def _classify_outcome(self, done, success):
        if success:
            return "success"
        if done.any():
            return "collision"
        if self._step >= self.max_steps:
            return "timeout"
        return None

    def _record_trial(self, outcome, completion_time, avg_form_error):
        scenario = self._current_scenario()
        record = {
            "trial": self._trial + 1,
            "outcome": outcome,
            "steps": self._step,
            "completion_time_s": completion_time,
            "avg_formation_error_m": avg_form_error,
            "collisions": self.core.cols,
            "goal": [self.core.goal_x, self.core.goal_y],
        }
        self._results[scenario].append(record)
        self.get_logger().info(
            f"[{scenario}] trial {self._trial + 1}: {outcome} | "
            f"steps={self._step}, time={completion_time:.1f}s, "
            f"avg_form_err={avg_form_error:.3f}m, cols={self.core.cols}"
        )

    def _summarize_scenario(self, scenario):
        trials = self._results[scenario]
        total = len(trials)
        if total == 0:
            return {}

        successes = [t for t in trials if t["outcome"] == "success"]
        collisions = [t for t in trials if t["outcome"] == "collision"]
        timeouts = [t for t in trials if t["outcome"] == "timeout"]
        success_times = [t["completion_time_s"] for t in successes]
        form_errors = [t["avg_formation_error_m"] for t in trials]

        summary = {
            "scenario": scenario,
            "trials": total,
            "success_pct": 100.0 * len(successes) / total,
            "collision_pct": 100.0 * len(collisions) / total,
            "timeout_pct": 100.0 * len(timeouts) / total,
            "avg_completion_time_s": statistics.mean(success_times) if success_times else None,
            "std_completion_time_s": (
                statistics.stdev(success_times) if len(success_times) > 1 else 0.0
            ),
            "avg_formation_error_m": statistics.mean(form_errors) if form_errors else None,
            "trials_detail": trials,
        }
        return summary

    def _print_summary(self, summaries):
        self.get_logger().info("=" * 72)
        self.get_logger().info("Paper-style evaluation summary (Table I goal-reaching columns)")
        self.get_logger().info("=" * 72)
        for summary in summaries:
            time_str = "-"
            if summary["avg_completion_time_s"] is not None:
                time_str = (
                    f"{summary['avg_completion_time_s']:.2f} "
                    f"+/- {summary['std_completion_time_s']:.2f}"
                )
            self.get_logger().info(
                f"{summary['scenario']}: "
                f"success={summary['success_pct']:.1f}% | "
                f"collisions={summary['collision_pct']:.1f}% | "
                f"timeouts={summary['timeout_pct']:.1f}% | "
                f"time(s)={time_str} | "
                f"avg_form_err={summary['avg_formation_error_m']:.3f}m"
            )
        self.get_logger().info("=" * 72)

    def _save_results(self, summaries):
        payload = {
            "model_path": self.model_path,
            "num_trials": self.num_trials,
            "max_steps": self.max_steps,
            "dist_robots": self.dist_robots,
            "use_mpc": self.use_mpc,
            "summaries": summaries,
        }
        out_path = os.path.join(self.output_dir, "eval_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        self.get_logger().info(f"Saved results to {out_path}")

    def _finish_evaluation(self):
        self._stop_robots()
        summaries = [self._summarize_scenario(name) for name in self._scenario_names]
        self._print_summary(summaries)
        self._save_results(summaries)
        if hasattr(self, "_timer") and self._timer is not None:
            self._timer.cancel()

    def _advance_trial(self):
        self._trial += 1
        if self._trial >= self.num_trials:
            self._scenario_idx += 1
            self._trial = 0
            if self._scenario_idx >= len(self._scenario_names):
                self.get_logger().info("Evaluation complete")
                self._finish_evaluation()
                return
            self.get_logger().info(f"Starting scenario: {self._current_scenario()}")
        self._reset_trial()

    def _eval_step(self):
        if self._deferred_start:
            self._deferred_start = False
            self.get_logger().info(f"Starting scenario: {self._current_scenario()}")
            self._reset_trial()
            return

        if not self._sensors_ready():
            if not self._sensor_wait_logged:
                self.get_logger().warn(
                    "Waiting for odometry and lidar on /ugv1..3/odom and /ugv1..3/scan"
                )
                self._sensor_wait_logged = True
            return
        self._sensor_wait_logged = False

        if self._state_act is None:
            self.core.update_robot_state(self.positions, self.yaws, self.scans)
            _, self._state_act, self._norm_scans = self.core.build_initial_states()
            return

        action = self.policy.select_action(self._state_act, self._norm_scans, eval_mode=True)
        filtered_actions = self._apply_actions(action)
        self._publish_actions(filtered_actions)
        self.core.update_robot_state(self.positions, self.yaws, self.scans)
        _state_c, _state_act, _reward, done, next_norm_scans, form_error, _, _, cols, goals = (
            self.core.evaluate(action, self.past_action)
        )

        self.past_action = action.copy()
        self._norm_scans = next_norm_scans
        self._form_error_sum += float(form_error)
        self._form_error_steps += 1
        self._step += 1
        self._rate_sleep()

        success = self.core.goal_distance < 0.2
        outcome = self._classify_outcome(done, success)
        if outcome is not None:
            if outcome == "success":
                self._stop_robots()
            avg_form_error = (
                self._form_error_sum / self._form_error_steps if self._form_error_steps else 0.0
            )
            completion_time = time.monotonic() - self._episode_start_time
            self._record_trial(outcome, completion_time, avg_form_error)
            self._advance_trial()


def main(args=None):
    rclpy.init(args=args)
    node = BehaviorEvaluator()
    node._timer = node.create_timer(1.0 / node.control_rate, node._eval_step)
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
