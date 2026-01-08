"""
Mission 1: Sine-wave Trajectory Tracking.

Leader follows a smooth sinusoidal path:
    x₁(t) = v × t
    y₁(t) = A × sin(ω × t)

Parameters from paper (adjusted for UGV):
    v = 0.5 m/s (reduced from 2.0 for ground vehicle)
    A = 5.0 m (amplitude)
    ω = 0.2 rad/s (frequency)
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import math
import time


class SineTrajectoryLeader(Node):
    """
    Leader node that follows a sine-wave trajectory.
    
    This represents Mission 1 from the paper - a baseline test
    for formation control under predictable, continuous motion.
    """
    
    def __init__(self):
        super().__init__('sine_trajectory_leader')
        
        # Trajectory parameters
        self.declare_parameter('velocity', 0.5)  # m/s
        self.declare_parameter('amplitude', 5.0)  # m
        self.declare_parameter('omega', 0.2)  # rad/s
        self.declare_parameter('duration', 120.0)  # seconds
        self.declare_parameter('control_rate', 20.0)  # Hz
        
        self.v = self.get_parameter('velocity').value
        self.A = self.get_parameter('amplitude').value
        self.omega = self.get_parameter('omega').value
        self.duration = self.get_parameter('duration').value
        self.control_rate = self.get_parameter('control_rate').value
        
        # Publisher
        self.cmd_pub = self.create_publisher(
            Twist,
            '/ugv1/cmd_vel',
            10
        )
        
        # Timer
        self.start_time = time.time()
        self.create_timer(1.0 / self.control_rate, self.control_callback)
        
        self.get_logger().info(
            f'Sine trajectory: v={self.v} m/s, A={self.A} m, ω={self.omega} rad/s'
        )
    
    def control_callback(self):
        """Publish velocity commands for sine trajectory."""
        t = time.time() - self.start_time
        
        if t > self.duration:
            # Stop after duration
            cmd = Twist()
            self.cmd_pub.publish(cmd)
            self.get_logger().info('Mission 1 complete!')
            rclpy.shutdown()
            return
        
        # Trajectory derivatives:
        # x(t) = v*t, y(t) = A*sin(ω*t)
        # ẋ = v, ẏ = A*ω*cos(ω*t)
        
        dx_dt = self.v
        dy_dt = self.A * self.omega * math.cos(self.omega * t)
        
        # Convert to unicycle model
        # Forward velocity
        linear_vel = math.sqrt(dx_dt**2 + dy_dt**2)
        
        # Angular velocity (rate of heading change)
        # θ = atan2(ẏ, ẋ)
        # θ̇ = (ẍẏ - ẋÿ) / (ẋ² + ẏ²)
        # ÿ = -A*ω²*sin(ω*t)
        d2y_dt2 = -self.A * self.omega**2 * math.sin(self.omega * t)
        
        numerator = -dx_dt * d2y_dt2  # since d2x_dt2 = 0
        denominator = dx_dt**2 + dy_dt**2
        
        if denominator > 1e-6:
            angular_vel = numerator / denominator
        else:
            angular_vel = 0.0
        
        # Publish command
        cmd = Twist()
        cmd.linear.x = linear_vel
        cmd.angular.z = angular_vel
        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = SineTrajectoryLeader()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()

