"""
Mission 3: Mow-the-lawn Survey Pattern.

Leader executes a boustrophedon (mow-the-lawn) path for area coverage.
This represents realistic survey operations where UGVs must maintain
formation while executing complex search patterns.

Area: 20m x 15m
Stripe width: 3m
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import math
import numpy as np
from typing import List, Tuple


class MowTheLawnLeader(Node):
    """
    Leader node that follows a mow-the-lawn survey pattern.
    
    This represents Mission 3 from the paper - testing formation
    control during systematic area coverage operations.
    """
    
    def __init__(self):
        super().__init__('mow_lawn_leader')
        
        # Parameters
        self.declare_parameter('velocity', 0.4)  # m/s (slower for survey)
        self.declare_parameter('control_rate', 20.0)  # Hz
        self.declare_parameter('waypoint_threshold', 0.5)  # m
        self.declare_parameter('area_length', 20.0)  # m
        self.declare_parameter('area_width', 15.0)  # m
        self.declare_parameter('stripe_width', 3.0)  # m
        
        self.v = self.get_parameter('velocity').value
        self.control_rate = self.get_parameter('control_rate').value
        self.wp_threshold = self.get_parameter('waypoint_threshold').value
        self.area_length = self.get_parameter('area_length').value
        self.area_width = self.get_parameter('area_width').value
        self.stripe_width = self.get_parameter('stripe_width').value
        
        # Generate mow-the-lawn waypoints
        self.waypoints = self._generate_mow_pattern()
        self.current_wp_idx = 0
        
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
            f'Mow-the-lawn: {len(self.waypoints)} waypoints, '
            f'area={self.area_length}x{self.area_width}m'
        )
    
    def _generate_mow_pattern(self) -> List[Tuple[float, float]]:
        """
        Generate boustrophedon waypoints.
        
        Pattern:
        Start →→→→→→→→→→→
                         ↓
               ←←←←←←←←←←
               ↓
               →→→→→→→→→→→
               ...
        """
        waypoints = []
        num_stripes = int(self.area_width / self.stripe_width) + 1
        
        for i in range(num_stripes):
            y = i * self.stripe_width
            
            if i % 2 == 0:
                # Go right
                waypoints.append((0.0, y))
                waypoints.append((self.area_length, y))
            else:
                # Go left
                waypoints.append((self.area_length, y))
                waypoints.append((0.0, y))
        
        # Return to start
        waypoints.append((0.0, 0.0))
        
        return waypoints
    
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
        """Navigate through mow pattern."""
        if self.current_wp_idx >= len(self.waypoints):
            # Mission complete
            cmd = Twist()
            self.cmd_pub.publish(cmd)
            self.get_logger().info('Mission 3 complete!')
            return
        
        # Get current target
        target = np.array(self.waypoints[self.current_wp_idx])
        
        # Check if reached waypoint
        dist = np.linalg.norm(target - self.pos)
        
        if dist < self.wp_threshold:
            # Move to next waypoint
            self.current_wp_idx += 1
            self.get_logger().info(
                f'Waypoint {self.current_wp_idx}/{len(self.waypoints)}'
            )
            
            if self.current_wp_idx >= len(self.waypoints):
                return
            
            target = np.array(self.waypoints[self.current_wp_idx])
        
        # Compute direction to target
        diff = target - self.pos
        target_yaw = math.atan2(diff[1], diff[0])
        
        # Heading error
        yaw_error = self._wrap_angle(target_yaw - self.yaw)
        
        # Control law
        kp_angular = 2.0
        angular_vel = kp_angular * yaw_error
        angular_vel = np.clip(angular_vel, -0.8, 0.8)
        
        # Slow down at turns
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
    node = MowTheLawnLeader()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
