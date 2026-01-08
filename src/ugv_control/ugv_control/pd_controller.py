"""
PD Base Controller for UGV Formation Control.

Provides baseline stability signal that is enhanced by the RL residual policy.
Based on paper Eq. (1) and Table I parameters:
    Kp = 0.3, Kd = 0.1
"""

import numpy as np
from typing import Tuple


class PDController:
    """
    PD (Proportional-Derivative) Controller for formation tracking.
    
    Control law: u_pd = Kp * e + Kd * ė
    where e is position error and ė is velocity error.
    
    Under ideal conditions, the closed-loop error dynamics:
        ë + Kd * ė + Kp * e ≈ 0
    
    This gives a critically damped second-order system.
    """
    
    def __init__(
        self,
        kp: float = 0.3,
        kd: float = 0.1,
        max_linear_vel: float = 0.8,
        max_angular_vel: float = 0.5,
    ):
        """
        Initialize PD Controller.
        
        Args:
            kp: Proportional gain (0.3 from paper)
            kd: Derivative gain (0.1 from paper)
            max_linear_vel: Maximum linear velocity (m/s)
            max_angular_vel: Maximum angular velocity (rad/s)
        """
        self.kp = kp
        self.kd = kd
        self.max_linear_vel = max_linear_vel
        self.max_angular_vel = max_angular_vel
        
        # Previous error for derivative calculation
        self.prev_error_pos = np.zeros(2)
        self.prev_error_yaw = 0.0
        self.dt = 0.05  # 20Hz control loop
    
    def compute(
        self,
        current_pos: np.ndarray,
        current_vel: np.ndarray,
        current_yaw: float,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        target_yaw: float,
    ) -> Tuple[float, float]:
        """
        Compute PD control signal.
        
        Args:
            current_pos: Current position [x, y]
            current_vel: Current velocity [vx, vy]
            current_yaw: Current yaw angle (rad)
            target_pos: Target position [x, y]
            target_vel: Target velocity [vx, vy]
            target_yaw: Target yaw angle (rad)
            
        Returns:
            Tuple of (linear_velocity, angular_velocity)
        """
        # Position error
        error_pos = target_pos - current_pos
        
        # Velocity error (derivative of position error)
        error_vel = target_vel - current_vel
        
        # Yaw error (wrapped to [-π, π])
        error_yaw = self._wrap_angle(target_yaw - current_yaw)
        error_yaw_dot = (error_yaw - self.prev_error_yaw) / self.dt
        
        # PD control law for position (in world frame)
        control_world = self.kp * error_pos + self.kd * error_vel
        
        # Transform to body frame
        cos_yaw = np.cos(current_yaw)
        sin_yaw = np.sin(current_yaw)
        
        # Rotation matrix: world to body
        v_body_x = cos_yaw * control_world[0] + sin_yaw * control_world[1]
        v_body_y = -sin_yaw * control_world[0] + cos_yaw * control_world[1]
        
        # Linear velocity (forward direction)
        linear_vel = np.clip(v_body_x, -self.max_linear_vel, self.max_linear_vel)
        
        # Angular velocity
        angular_vel = self.kp * error_yaw + self.kd * error_yaw_dot
        angular_vel = np.clip(angular_vel, -self.max_angular_vel, self.max_angular_vel)
        
        # Update previous error
        self.prev_error_pos = error_pos.copy()
        self.prev_error_yaw = error_yaw
        
        return float(linear_vel), float(angular_vel)
    
    def compute_formation(
        self,
        follower_pos: np.ndarray,
        follower_vel: np.ndarray,
        follower_yaw: float,
        leader_pos: np.ndarray,
        leader_vel: np.ndarray,
        leader_yaw: float,
        offset: np.ndarray,
    ) -> Tuple[float, float]:
        """
        Compute PD control for formation following.
        
        The desired position is computed as:
            P_des = P_leader + R(yaw_leader) @ offset
        
        Args:
            follower_pos: Current follower position [x, y]
            follower_vel: Current follower velocity [vx, vy]
            follower_yaw: Current follower yaw (rad)
            leader_pos: Leader position [x, y]
            leader_vel: Leader velocity [vx, vy]
            leader_yaw: Leader yaw angle (rad)
            offset: Formation offset in leader's body frame [dx, dy]
            
        Returns:
            Tuple of (linear_velocity, angular_velocity)
        """
        # Compute desired position in world frame
        # R(yaw_leader) @ offset
        cos_yaw = np.cos(leader_yaw)
        sin_yaw = np.sin(leader_yaw)
        
        offset_world = np.array([
            cos_yaw * offset[0] - sin_yaw * offset[1],
            sin_yaw * offset[0] + cos_yaw * offset[1]
        ])
        
        target_pos = leader_pos + offset_world
        
        # Desired velocity (follow leader's velocity)
        target_vel = leader_vel
        
        # Desired yaw (align with leader)
        target_yaw = leader_yaw
        
        return self.compute(
            follower_pos, follower_vel, follower_yaw,
            target_pos, target_vel, target_yaw
        )
    
    def reset(self):
        """Reset controller state."""
        self.prev_error_pos = np.zeros(2)
        self.prev_error_yaw = 0.0
    
    @staticmethod
    def _wrap_angle(angle: float) -> float:
        """Wrap angle to [-π, π]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle


def main(args=None):
    """Entry point for ROS2 console_scripts."""
    print("PDController module - use formation_controller node instead")


if __name__ == '__main__':
    main()

