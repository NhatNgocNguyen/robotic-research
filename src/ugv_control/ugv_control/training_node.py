#!/usr/bin/env python3
"""
MADDPG+RBF Training Node for Formation Control.

This node runs the training loop with proper episode resets.
Each episode:
1. Reset robot positions in Gazebo
2. Run trajectory for episode_length steps
3. Log metrics and update networks
4. Repeat

Training process (from paper):
- 1000 episodes × 6000 steps (300s at 20Hz)
- Checkpoint every 50 episodes
- Best model selection based on formation RMSE
"""

import os
import sys
import time
import numpy as np
import json
import subprocess
from datetime import datetime

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32MultiArray
import math

# Add parent path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ugv_control.maddpg_agent import MADDPGAgent
from ugv_control.pd_controller import PDController
from ugv_control.reward import RewardFunction, FormationMetrics


class FormationTrainer(Node):
    """
    Training node for MADDPG+RBF formation control.
    Each episode resets robots to initial positions.
    """
    
    def __init__(self):
        super().__init__('formation_trainer')
        
        # Parameters
        self.declare_parameter('control_rate', 20.0)
        self.declare_parameter('episode_length', 6000)  # steps = 300s at 20Hz
        self.declare_parameter('num_episodes', 100)
        self.declare_parameter('checkpoint_interval', 10)
        self.declare_parameter('output_dir', './checkpoints')
        
        # Leader trajectory params
        self.declare_parameter('leader_velocity', 0.5)
        self.declare_parameter('leader_amplitude', 5.0)
        self.declare_parameter('leader_omega', 0.2)
        
        self.control_rate = self.get_parameter('control_rate').value
        self.episode_length = self.get_parameter('episode_length').value
        self.num_episodes = self.get_parameter('num_episodes').value
        self.checkpoint_interval = self.get_parameter('checkpoint_interval').value
        self.output_dir = self.get_parameter('output_dir').value
        
        # Leader trajectory params
        self.leader_v = self.get_parameter('leader_velocity').value
        self.leader_A = self.get_parameter('leader_amplitude').value
        self.leader_omega = self.get_parameter('leader_omega').value
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Initial positions for reset
        self.initial_poses = {
            'ugv1': {'x': 0.0, 'y': 0.0, 'z': 0.1, 'yaw': 0.0},
            'ugv2': {'x': -3.0, 'y': -2.0, 'z': 0.1, 'yaw': 0.0},
            'ugv3': {'x': -3.0, 'y': 2.0, 'z': 0.1, 'yaw': 0.0},
        }
        
        # Formation config
        self.formation_offsets = [
            np.array([-3.0, -2.0]),  # Follower 1 (ugv2)
            np.array([-3.0, 2.0]),   # Follower 2 (ugv3)
        ]
        self.num_followers = 2
        
        # State storage
        self.leader_state = None
        self.follower_states = [None, None]
        
        # Controllers
        self.pd_controllers = [PDController() for _ in range(self.num_followers)]
        
        # MADDPG Agent
        self.maddpg = MADDPGAgent(
            state_dim=8,
            action_dim=2,
            num_agents=self.num_followers,
            actor_lr=0.001,
            critic_lr=0.002,
            gamma=0.99,
            tau=0.005,
            buffer_size=1_000_000,
            batch_size=32,
        )
        
        # Reward function
        self.reward_fn = RewardFunction()
        self.metrics = FormationMetrics()
        
        # Publishers
        self.leader_cmd_pub = self.create_publisher(Twist, '/ugv1/cmd_vel', 10)
        self.cmd_pubs = {
            'ugv2': self.create_publisher(Twist, '/ugv2/cmd_vel', 10),
            'ugv3': self.create_publisher(Twist, '/ugv3/cmd_vel', 10),
        }
        
        # Subscribers
        self.create_subscription(Odometry, '/ugv1/odom', self.leader_odom_cb, 10)
        self.create_subscription(Odometry, '/ugv2/odom', lambda msg: self.follower_odom_cb(msg, 0), 10)
        self.create_subscription(Odometry, '/ugv3/odom', lambda msg: self.follower_odom_cb(msg, 1), 10)
        
        # Training state
        self.step_count = 0
        self.total_steps = 0
        self.episode = 0
        self.episode_rewards = [[], []]
        self.prev_actions = [np.zeros(2), np.zeros(2)]
        self.prev_obs = None
        self.episode_start_time = time.time()
        self.is_resetting = False
        self.reset_wait_steps = 0
        
        # Stats
        self.best_rmse = float('inf')
        self.training_history = {
            'episode_rewards': [],
            'episode_rmses': [],
            'episode_collisions': [],
        }
        
        # Control timer
        self.create_timer(1.0 / self.control_rate, self.training_step)
        
        self.get_logger().info(f'Formation Trainer initialized')
        self.get_logger().info(f'Episodes: {self.num_episodes}, Steps/episode: {self.episode_length}')
        self.get_logger().info(f'Leader: v={self.leader_v}m/s, A={self.leader_A}m, ω={self.leader_omega}rad/s')
    
    def _reset_robots(self):
        """Reset all robots to initial positions using Gazebo service."""
        self.get_logger().info(f'Resetting robots for episode {self.episode}...')
        
        # Stop all robots first
        stop_cmd = Twist()
        self.leader_cmd_pub.publish(stop_cmd)
        for pub in self.cmd_pubs.values():
            pub.publish(stop_cmd)
        
        # Reset each robot using gz service
        for name, pose in self.initial_poses.items():
            try:
                # Use gz service to set pose
                cmd = [
                    'gz', 'service', '-s', '/world/formation_world/set_pose',
                    '--reqtype', 'gz.msgs.Pose',
                    '--reptype', 'gz.msgs.Boolean',
                    '--timeout', '1000',
                    '--req', f'name: "{name}", position: {{x: {pose["x"]}, y: {pose["y"]}, z: {pose["z"]}}}, orientation: {{w: 1.0}}'
                ]
                result = subprocess.run(cmd, capture_output=True, timeout=5)
                if result.returncode != 0:
                    self.get_logger().warn(f'Failed to reset {name}: {result.stderr.decode()}')
            except Exception as e:
                self.get_logger().warn(f'Reset failed for {name}: {e}')
        
        # Clear states
        self.leader_state = None
        self.follower_states = [None, None]
        self.prev_obs = None
        self.episode_start_time = time.time()
        
        self.get_logger().info('Robots reset complete')
    
    def leader_odom_cb(self, msg):
        self.leader_state = self._extract_state(msg)
    
    def follower_odom_cb(self, msg, idx):
        self.follower_states[idx] = self._extract_state(msg)
    
    def _extract_state(self, msg):
        pos = msg.pose.pose.position
        vel = msg.twist.twist.linear
        q = msg.pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
        return {
            'pos': np.array([pos.x, pos.y]),
            'vel': np.array([vel.x, vel.y]),
            'yaw': yaw,
        }
    
    def _compute_leader_cmd(self):
        """Compute leader velocity command for sine trajectory."""
        t = time.time() - self.episode_start_time
        
        dx_dt = self.leader_v
        dy_dt = self.leader_A * self.leader_omega * math.cos(self.leader_omega * t)
        
        linear_vel = math.sqrt(dx_dt**2 + dy_dt**2)
        
        d2y_dt2 = -self.leader_A * self.leader_omega**2 * math.sin(self.leader_omega * t)
        numerator = -dx_dt * d2y_dt2
        denominator = dx_dt**2 + dy_dt**2
        
        angular_vel = numerator / denominator if denominator > 1e-6 else 0.0
        
        return linear_vel, angular_vel
    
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
    
    def _compute_min_distance(self):
        positions = []
        if self.leader_state:
            positions.append(self.leader_state['pos'])
        for s in self.follower_states:
            if s:
                positions.append(s['pos'])
        
        if len(positions) < 2:
            return float('inf')
        
        min_dist = float('inf')
        for i in range(len(positions)):
            for j in range(i+1, len(positions)):
                d = np.linalg.norm(positions[i] - positions[j])
                min_dist = min(min_dist, d)
        return min_dist
    
    def training_step(self):
        """Main training loop step."""
        # Handle reset waiting period
        if self.is_resetting:
            self.reset_wait_steps += 1
            if self.reset_wait_steps >= 40:  # Wait 2 seconds after reset
                self.is_resetting = False
                self.reset_wait_steps = 0
                self.get_logger().info('Starting episode...')
            return
        
        # Check if states are available
        if self.leader_state is None or any(s is None for s in self.follower_states):
            return
        
        # Control leader
        v_leader, w_leader = self._compute_leader_cmd()
        leader_cmd = Twist()
        leader_cmd.linear.x = v_leader
        leader_cmd.angular.z = w_leader
        self.leader_cmd_pub.publish(leader_cmd)
        
        # Get follower observations
        observations = [self._get_observation(i) for i in range(self.num_followers)]
        
        # Select RL actions (with exploration)
        rl_actions = self.maddpg.select_action(observations, explore=True)
        
        # Compute PD base + RL residual for followers
        actions = []
        for i in range(self.num_followers):
            f = self.follower_states[i]
            l = self.leader_state
            
            v_pd, w_pd = self.pd_controllers[i].compute_formation(
                f['pos'], f['vel'], f['yaw'],
                l['pos'], l['vel'], l['yaw'],
                self.formation_offsets[i]
            )
            
            v_rl, w_rl = rl_actions[i]
            v_cmd = v_pd + np.clip(v_rl, -1.0, 1.0)
            w_cmd = w_pd + np.clip(w_rl, -0.5, 0.5)
            
            cmd = Twist()
            cmd.linear.x = float(v_cmd)
            cmd.angular.z = float(w_cmd)
            self.cmd_pubs[f'ugv{i+2}'].publish(cmd)
            actions.append(np.array([v_rl, w_rl]))
        
        # Compute rewards
        min_dist = self._compute_min_distance()
        rewards = []
        formation_errors = []
        
        for i in range(self.num_followers):
            error = self._compute_formation_error(i)
            formation_errors.append(error)
            
            reward, _ = self.reward_fn.compute(
                agent_id=i,
                formation_error=error,
                min_distance=min_dist,
                action=actions[i],
            )
            rewards.append(reward)
            self.episode_rewards[i].append(reward)
        
        # Store experience
        if self.prev_obs is not None:
            self.maddpg.buffer.add(
                states=np.array(self.prev_obs),
                actions=np.array(self.prev_actions),
                rewards=np.array(rewards),
                next_states=np.array(observations),
                dones=np.array([0.0, 0.0]),
            )
        
        # Update networks every 4 steps
        if self.total_steps % 4 == 0 and len(self.maddpg.buffer) > 1000:
            self.maddpg.update()
        
        # Update metrics
        positions = [self.leader_state['pos']] + [s['pos'] for s in self.follower_states]
        self.metrics.update(
            formation_errors=formation_errors,
            positions=positions,
            actions=actions,
            prev_actions=self.prev_actions,
        )
        
        # Save for next step
        self.prev_obs = observations.copy()
        self.prev_actions = actions.copy()
        self.step_count += 1
        self.total_steps += 1
        
        # Log progress every 1000 steps
        if self.step_count % 1000 == 0:
            ep_metrics = self.metrics.compute()
            self.get_logger().info(
                f'Episode {self.episode} Step {self.step_count}/{self.episode_length}: '
                f'RMSE={ep_metrics["formation_rmse"]:.2f}m'
            )
        
        # Episode end
        if self.step_count >= self.episode_length:
            self._end_episode()
    
    def _end_episode(self):
        """Handle end of training episode."""
        ep_metrics = self.metrics.compute()
        rmse = ep_metrics['formation_rmse']
        total_reward = sum(sum(r) for r in self.episode_rewards)
        
        self.get_logger().info(
            f'Episode {self.episode} COMPLETE: reward={total_reward:.1f}, '
            f'RMSE={rmse:.3f}m, collisions={ep_metrics["collision_count"]}'
        )
        
        # Save to history
        self.training_history['episode_rewards'].append(total_reward)
        self.training_history['episode_rmses'].append(rmse)
        self.training_history['episode_collisions'].append(ep_metrics['collision_count'])
        
        # Checkpoint
        if self.episode % self.checkpoint_interval == 0:
            path = os.path.join(self.output_dir, f'checkpoint_{self.episode}.pt')
            self.maddpg.save(path)
            self.get_logger().info(f'Saved checkpoint: {path}')
        
        # Best model
        if rmse < self.best_rmse:
            self.best_rmse = rmse
            path = os.path.join(self.output_dir, 'best_model.pt')
            self.maddpg.save(path)
            self.get_logger().info(f'New best model! RMSE={rmse:.3f}m')
        
        # Decay exploration
        for noise in self.maddpg.ou_noise:
            noise.decay_sigma(0.9995)
        
        # Increment episode
        self.episode += 1
        
        # Check if training complete
        if self.episode >= self.num_episodes:
            self._finish_training()
            return
        
        # RESET for next episode
        self.step_count = 0
        self.episode_rewards = [[], []]
        self.prev_obs = None
        self.reward_fn.reset()
        self.metrics.reset()
        for pd in self.pd_controllers:
            pd.reset()
        
        # Reset robot positions
        self._reset_robots()
        self.is_resetting = True
    
    def _finish_training(self):
        """Save final model and history."""
        stop_cmd = Twist()
        self.leader_cmd_pub.publish(stop_cmd)
        for pub in self.cmd_pubs.values():
            pub.publish(stop_cmd)
        
        path = os.path.join(self.output_dir, 'final_model.pt')
        self.maddpg.save(path)
        
        history_path = os.path.join(self.output_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f)
        
        self.get_logger().info(f'Training complete! Best RMSE: {self.best_rmse:.3f}m')
        self.get_logger().info(f'Models saved to: {self.output_dir}')
        
        rclpy.shutdown()
    
    @staticmethod
    def _wrap_angle(a):
        while a > math.pi: a -= 2*math.pi
        while a < -math.pi: a += 2*math.pi
        return a


def main(args=None):
    rclpy.init(args=args)
    node = FormationTrainer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Training interrupted')
        if node.episode > 0:
            path = os.path.join(node.output_dir, 'interrupted_model.pt')
            node.maddpg.save(path)
            node.get_logger().info(f'Saved model: {path}')
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
