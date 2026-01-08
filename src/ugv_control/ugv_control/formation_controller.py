"""
Updated Formation Controller with mode selection.

Supports:
- Mode 0: PD-only control (baseline)
- Mode 1: MADDPG+RBF with trained weights
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32MultiArray
import numpy as np
import math
import os

from .pd_controller import PDController
from .maddpg_agent import MADDPGAgent
from .reward import FormationMetrics


class FormationController(Node):
    """
    Formation Controller with mode selection.
    
    control_mode:
        0 = PD-only (baseline)
        1 = MADDPG+RBF (requires trained model)
    """
    
    def __init__(self):
        super().__init__('formation_controller')
        
        # Parameters
        self.declare_parameter('control_mode', 0)
        self.declare_parameter('model_path', '')
        self.declare_parameter('control_rate', 20.0)
        
        self.control_mode = self.get_parameter('control_mode').value
        self.model_path = self.get_parameter('model_path').value
        self.control_rate = self.get_parameter('control_rate').value
        
        # Formation config (V-formation from paper)
        self.formation_offsets = [
            np.array([-3.0, -2.0]),  # Follower 1 (ugv2)
            np.array([-3.0, 2.0]),   # Follower 2 (ugv3)
        ]
        self.num_followers = 2
        
        # State storage
        self.leader_state = None
        self.follower_states = [None, None]
        
        # PD controllers (always used as base)
        self.pd_controllers = [PDController() for _ in range(self.num_followers)]
        
        # MADDPG agent (only for mode 1)
        self.maddpg = None
        if self.control_mode == 1:
            self.maddpg = MADDPGAgent(
                state_dim=8,
                action_dim=2,
                num_agents=self.num_followers,
            )
            if self.model_path and os.path.exists(self.model_path):
                self.maddpg.load(self.model_path)
                self.get_logger().info(f'Loaded model: {self.model_path}')
            else:
                self.get_logger().warn('No model loaded, using random policy!')
        
        # Metrics
        self.metrics = FormationMetrics()
        self.prev_actions = [np.zeros(2), np.zeros(2)]
        
        # Publishers
        self.cmd_pubs = {
            'ugv2': self.create_publisher(Twist, '/ugv2/cmd_vel', 10),
            'ugv3': self.create_publisher(Twist, '/ugv3/cmd_vel', 10),
        }
        
        # Metrics publisher
        self.metrics_pub = self.create_publisher(Float32MultiArray, '/formation_metrics', 10)
        
        # Subscribers
        self.create_subscription(Odometry, '/ugv1/odom', self.leader_odom_cb, 10)
        self.create_subscription(Odometry, '/ugv2/odom', lambda msg: self.follower_odom_cb(msg, 0), 10)
        self.create_subscription(Odometry, '/ugv3/odom', lambda msg: self.follower_odom_cb(msg, 1), 10)
        
        # Control timer
        self.create_timer(1.0 / self.control_rate, self.control_callback)
        
        mode_name = "PD-only" if self.control_mode == 0 else "MADDPG+RBF"
        self.get_logger().info(f'Formation Controller initialized [{mode_name}]')
    
    def leader_odom_cb(self, msg):
        self.leader_state = self._extract_state(msg)
    
    def follower_odom_cb(self, msg, idx):
        self.follower_states[idx] = self._extract_state(msg)
    
    def _extract_state(self, msg):
        pos = msg.pose.pose.position
        vel = msg.twist.twist.linear
        q = msg.pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
        return {'pos': np.array([pos.x, pos.y]), 'vel': np.array([vel.x, vel.y]), 'yaw': yaw}
    
    def _get_observation(self, idx):
        if self.leader_state is None or self.follower_states[idx] is None:
            return np.zeros(8, dtype=np.float32)
        
        f = self.follower_states[idx]
        l = self.leader_state
        delta_pos = l['pos'] - f['pos']
        delta_yaw = self._wrap_angle(l['yaw'] - f['yaw'])
        
        return np.array([
            f['pos'][0], f['pos'][1],
            f['vel'][0], f['vel'][1],
            f['yaw'],
            delta_pos[0], delta_pos[1],
            delta_yaw,
        ], dtype=np.float32)
    
    def _compute_formation_error(self, idx):
        if self.leader_state is None or self.follower_states[idx] is None:
            return np.zeros(2)
        
        l = self.leader_state
        f = self.follower_states[idx]
        offset = self.formation_offsets[idx]
        
        cos_yaw = np.cos(l['yaw'])
        sin_yaw = np.sin(l['yaw'])
        offset_world = np.array([
            cos_yaw * offset[0] - sin_yaw * offset[1],
            sin_yaw * offset[0] + cos_yaw * offset[1]
        ])
        
        desired = l['pos'] + offset_world
        return desired - f['pos']
    
    def control_callback(self):
        if self.leader_state is None or any(s is None for s in self.follower_states):
            return
        
        observations = [self._get_observation(i) for i in range(self.num_followers)]
        formation_errors = []
        actions = []
        
        for i in range(self.num_followers):
            f = self.follower_states[i]
            l = self.leader_state
            
            # PD base control
            v_pd, w_pd = self.pd_controllers[i].compute_formation(
                f['pos'], f['vel'], f['yaw'],
                l['pos'], l['vel'], l['yaw'],
                self.formation_offsets[i]
            )
            
            # Add RL residual if mode 1
            v_rl, w_rl = 0.0, 0.0
            if self.control_mode == 1 and self.maddpg is not None:
                rl_actions = self.maddpg.select_action(observations, explore=False)
                v_rl, w_rl = rl_actions[i]
                v_rl = np.clip(v_rl, -1.0, 1.0)
                w_rl = np.clip(w_rl, -0.5, 0.5)
            
            # Hybrid control
            v_cmd = v_pd + v_rl
            w_cmd = w_pd + w_rl
            
            # Publish
            cmd = Twist()
            cmd.linear.x = float(v_cmd)
            cmd.angular.z = float(w_cmd)
            self.cmd_pubs[f'ugv{i+2}'].publish(cmd)
            
            # Track
            actions.append(np.array([v_rl, w_rl]))
            formation_errors.append(self._compute_formation_error(i))
        
        # Update and publish metrics
        positions = [self.leader_state['pos']] + [s['pos'] for s in self.follower_states]
        self.metrics.update(formation_errors, positions, actions, self.prev_actions)
        
        # Publish RMSE
        metrics = self.metrics.compute()
        msg = Float32MultiArray()
        msg.data = [float(metrics['formation_rmse']), float(metrics['min_distance'])]
        self.metrics_pub.publish(msg)
        
        self.prev_actions = actions.copy()
    
    @staticmethod
    def _wrap_angle(a):
        while a > math.pi: a -= 2*math.pi
        while a < -math.pi: a += 2*math.pi
        return a


def main(args=None):
    rclpy.init(args=args)
    node = FormationController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        # Print final metrics
        metrics = node.metrics.compute()
        node.get_logger().info(f'Final RMSE: {metrics["formation_rmse"]:.3f}m')
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
