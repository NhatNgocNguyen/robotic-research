#!/usr/bin/env python3
"""Relay DiffDrive odometry (robot odom frame) to world_pose PoseStamped topics."""

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node

ROBOT_NAMES = ["ugv1", "ugv2", "ugv3"]


class WorldPoseRelay(Node):
    """Forward odom-frame poses; trainer nodes add per-episode world origins."""
    def __init__(self):
        super().__init__("world_pose_relay")
        self._pubs = {
            name: self.create_publisher(PoseStamped, f"/{name}/world_pose", 10)
            for name in ROBOT_NAMES
        }
        for name in ROBOT_NAMES:
            self.create_subscription(
                Odometry,
                f"/{name}/odom",
                lambda msg, robot=name: self._on_odom(msg, robot),
                10,
            )
        self.get_logger().info(
            "World pose relay listening on /ugv{1,2,3}/odom (DiffDrive odometry)"
        )

    def _on_odom(self, msg: Odometry, robot: str):
        pose = PoseStamped()
        pose.header = msg.header
        if not pose.header.frame_id:
            pose.header.frame_id = "odom"
        pose.pose = msg.pose.pose
        self._pubs[robot].publish(pose)


def main(args=None):
    rclpy.init(args=args)
    node = WorldPoseRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
