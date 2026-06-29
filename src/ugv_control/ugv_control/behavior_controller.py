#!/usr/bin/env python3
"""ROS2 inference node for trained SAC+ATT behavior-based navigation."""

import math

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


class BehaviorController(Node):
    def __init__(self):
        super().__init__("behavior_controller")

        self.declare_parameter("control_rate", 20.0)
        self.declare_parameter("model_path", "")
        self.declare_parameter("dist_robots", 1.5)
        self.declare_parameter("world_name", "formation_world")

        self.control_rate = self.get_parameter("control_rate").value
        model_path = self.get_parameter("model_path").value
        self.world_name = self.get_parameter("world_name").value
        self.core = BehaviorCore(ACT_STATE_DIMENSION, SCAN_SIZE)
        self.core.dist_robots = float(self.get_parameter("dist_robots").value)
        self.core.sample_goal()
        self.pose_syncer = GazeboEpisodeReset(self, self.world_name, self.get_logger())
        self._sync_goal_on_start = True
        self._last_goals_cnt = 0

        self.positions = [None] * NUM_AGENTS
        self.yaws = [None] * NUM_AGENTS
        self.scans = [None] * NUM_AGENTS
        self._odom_spawn = [
            {"x": 2.0, "y": 2.0, "yaw": 0.0},
            {"x": 2.0, "y": -2.0, "yaw": 0.0},
            {"x": -2.0, "y": -2.0, "yaw": 0.0},
        ]
        self._odom_baseline = [None] * NUM_AGENTS
        self.past_action = np.zeros((NUM_AGENTS, 2), dtype=np.float32)
        self.norm_scans = None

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
        if model_path:
            self.policy.load(model_path)
            self.get_logger().info(f"Loaded model: {model_path}")
        else:
            self.get_logger().warn("No model_path set; using untrained policy")

        self.cmd_pubs = [
            self.create_publisher(Twist, f"/{name}/cmd_vel", 10) for name in ROBOT_NAMES
        ]
        for i, name in enumerate(ROBOT_NAMES):
            self.create_subscription(
                Odometry, f"/{name}/odom", lambda msg, idx=i: self._odom_cb(msg, idx), 10
            )
            self.create_subscription(LaserScan, f"/{name}/scan", lambda msg, idx=i: self._scan_cb(msg, idx), 10)

        self.create_timer(
            1.0 / self.control_rate,
            self._control_step,
            callback_group=ReentrantCallbackGroup(),
        )
        self.get_logger().info(
            f"Behavior controller running | goal=({self.core.goal_x:.2f}, {self.core.goal_y:.2f})"
        )

    def _yaw_from_quat(self, q):
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def _odom_cb(self, msg, idx):
        spawn = self._odom_spawn[idx]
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

    def _control_step(self):
        if self._sync_goal_on_start:
            self._sync_goal_on_start = False
            self.pose_syncer.sync_goal_marker(self.core.goal_x, self.core.goal_y)

        if not self._sensors_ready():
            return

        self.core.update_robot_state(self.positions, self.yaws, self.scans)
        if self.norm_scans is None:
            _, state_act, self.norm_scans = self.core.build_initial_states()
        else:
            state_act = np.zeros((NUM_AGENTS, ACT_STATE_DIMENSION), dtype=np.float32)
            for i in range(NUM_AGENTS):
                state_act[i], _ = self.core.get_agent_state(i)

        action = self.policy.select_action(state_act, self.norm_scans, eval_mode=True)
        filtered_actions = self.core.run_mpc(action, self.past_action)
        for pub, cmd_action in zip(self.cmd_pubs, filtered_actions):
            cmd = Twist()
            cmd.linear.x = float(cmd_action[0])
            cmd.angular.z = float(cmd_action[1])
            pub.publish(cmd)

        self.core.update_robot_state(self.positions, self.yaws, self.scans)
        _state_c, _state_act, _reward, _done, next_norm_scans, form_error, _, _, cols, goals = (
            self.core.evaluate(action, self.past_action)
        )

        self.past_action = action.copy()
        self.norm_scans = next_norm_scans

        if self.core.get_goalbox:
            if self.core.goals_cnt > self._last_goals_cnt:
                self.pose_syncer.sync_goal_marker(self.core.goal_x, self.core.goal_y)
                self._last_goals_cnt = self.core.goals_cnt
            self.get_logger().info(
                f"Goal reached ({goals}) | new goal=({self.core.goal_x:.2f}, {self.core.goal_y:.2f})"
            )


def main(args=None):
    rclpy.init(args=args)
    node = BehaviorController()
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
