"""
Mission 2: Waypoint Loop with Sharp Turns.

Leader navigates through a loop of waypoints with sharp directional changes.
Waypoints (scaled from paper for smaller area):
    (0,0) → (10,-6) → (5,-12) → (-5,-4) → (0,0)

This mission tests formation control during aggressive maneuvers
without speed reduction at waypoints.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import math
import numpy as np
from typing import List, Tuple


class WaypointLeader(Node):
    """
    Leader node that navigates through waypoints in a loop.
    
    This represents Mission 2 from the paper - testing formation
    control under sharp directional changes.
    """
    
    def __init__(self):
        super().__init__('waypoint_leader')
        
        # Parameters
        self.declare_parameter('velocity', 0.5)  # m/s
        self.declare_parameter('control_rate', 20.0)  # Hz
        self.declare_parameter('waypoint_threshold', 0.5)  # m
        self.declare_parameter('num_loops', 2)  # number of complete loops
        
        self.v = self.get_parameter('velocity').value
        self.control_rate = self.get_parameter('control_rate').value
        self.wp_threshold = self.get_parameter('waypoint_threshold').value
        self.num_loops = self.get_parameter('num_loops').value
        
        # Waypoints from paper (scaled)
        self.waypoints = [
            (0.0, 0.0),
            (10.0, -6.0),
            (5.0, -12.0),
            (-5.0, -4.0),
            (0.0, 0.0),  # Return to start
        ]
        
        self.current_wp_idx = 0
        self.current_loop = 0
        
        # State
        self.pos = np.array([0.0, 0.0])
        self.yaw = 0.0
        
        # Publisher
        self.cmd_pub = self.create_publisher(
            Twist,
            '/ugv1/cmd_vel',
            10
        )
        
        # Subscriber
        self.odom_sub = self.create_subscription(
            Odometry,
            '/ugv1/odom',
            self.odom_callback,
            10
        )
        
        # Timer
        self.create_timer(1.0 / self.control_rate, self.control_callback)
        
        self.get_logger().info(
            f'Waypoint mission: {len(self.waypoints)} waypoints, {self.num_loops} loops'
        )
    
    def odom_callback(self, msg: Odometry):
        """Update current position from odometry."""
        self.pos[0] = msg.pose.pose.position.x
        self.pos[1] = msg.pose.pose.position.y
        
        # Extract yaw from quaternion
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.yaw = math.atan2(siny_cosp, cosy_cosp)
    
    def control_callback(self):
        """Navigate to current waypoint."""
        if self.current_loop >= self.num_loops:
            # Mission complete
            cmd = Twist()
            self.cmd_pub.publish(cmd)
            self.get_logger().info('Mission 2 complete!')
            return
        
        # Get current target
        target = np.array(self.waypoints[self.current_wp_idx])
        
        # Check if reached waypoint
        dist = np.linalg.norm(target - self.pos)
        
        if dist < self.wp_threshold:
            # Move to next waypoint
            self.current_wp_idx += 1
            
            if self.current_wp_idx >= len(self.waypoints):
                # Complete loop
                self.current_wp_idx = 0
                self.current_loop += 1
                self.get_logger().info(f'Loop {self.current_loop}/{self.num_loops} complete')
            
            if self.current_loop >= self.num_loops:
                return
            
            target = np.array(self.waypoints[self.current_wp_idx])
        
        # Compute direction to target
        diff = target - self.pos
        target_yaw = math.atan2(diff[1], diff[0])
        
        # Heading error
        yaw_error = self._wrap_angle(target_yaw - self.yaw)
        
        # Control law: proportional steering
        kp_angular = 2.0
        angular_vel = kp_angular * yaw_error
        angular_vel = np.clip(angular_vel, -1.0, 1.0)
        
        # Forward velocity (reduce when turning sharply)
        turn_factor = max(0.3, 1.0 - abs(yaw_error) / math.pi)
        linear_vel = self.v * turn_factor
        
        # Publish command
        cmd = Twist()
        cmd.linear.x = float(linear_vel)
        cmd.angular.z = float(angular_vel)
        self.cmd_pub.publish(cmd)
    
    @staticmethod
    def _wrap_angle(angle: float) -> float:
        """Wrap angle to [-π, π]."""
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle


def main(args=None):
    rclpy.init(args=args)
    node = WaypointLeader()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
