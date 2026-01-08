#!/usr/bin/env python3
"""
Training script for MADDPG+RBF formation control.

Based on paper hyperparameters:
- 1000 episodes × 6000 steps (300s at 20Hz)
- Checkpoint every 50 episodes
- Best model selection based on formation RMSE
"""

import os
import argparse
import time
import numpy as np
from datetime import datetime
import json

# ROS2 and Gazebo setup
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../src/ugv_control'))

from ugv_control.maddpg_agent import MADDPGAgent
from ugv_control.pd_controller import PDController
from ugv_control.reward import RewardFunction, FormationMetrics


class TrainingEnvironment:
    """
    Training environment for MADDPG+RBF formation control.
    
    Wraps ROS2/Gazebo simulation for RL training.
    """
    
    def __init__(
        self,
        num_followers: int = 2,
        max_steps: int = 6000,
        control_rate: float = 20.0,
    ):
        self.num_followers = num_followers
        self.max_steps = max_steps
        self.control_rate = control_rate
        self.dt = 1.0 / control_rate
        
        # Formation offsets (V-formation)
        self.formation_offsets = [
            np.array([-3.0, -2.0]),
            np.array([-3.0, 2.0]),
        ]
        
        # Controllers
        self.pd_controllers = [PDController() for _ in range(num_followers)]
        self.reward_fn = RewardFunction()
        self.metrics = FormationMetrics()
        
        # State storage
        self.leader_state = None
        self.follower_states = [None, None]
        self.step_count = 0
    
    def reset(self):
        """Reset environment for new episode."""
        self.step_count = 0
        self.reward_fn.reset()
        self.metrics.reset()
        
        for pd in self.pd_controllers:
            pd.reset()
        
        # Reset states (would need Gazebo reset service in practice)
        self.leader_state = {
            'pos': np.array([0.0, 0.0]),
            'vel': np.array([0.0, 0.0]),
            'yaw': 0.0,
        }
        
        self.follower_states = [
            {'pos': np.array([-3.0, -2.0]), 'vel': np.array([0.0, 0.0]), 'yaw': 0.0},
            {'pos': np.array([-3.0, 2.0]), 'vel': np.array([0.0, 0.0]), 'yaw': 0.0},
        ]
        
        return self._get_observations()
    
    def step(self, actions: list):
        """
        Execute one environment step.
        
        Args:
            actions: List of residual actions for each follower
            
        Returns:
            Tuple of (observations, rewards, dones, info)
        """
        self.step_count += 1
        
        # Compute PD control for each follower
        pd_controls = []
        for i in range(self.num_followers):
            v_pd, w_pd = self.pd_controllers[i].compute_formation(
                follower_pos=self.follower_states[i]['pos'],
                follower_vel=self.follower_states[i]['vel'],
                follower_yaw=self.follower_states[i]['yaw'],
                leader_pos=self.leader_state['pos'],
                leader_vel=self.leader_state['vel'],
                leader_yaw=self.leader_state['yaw'],
                offset=self.formation_offsets[i],
            )
            pd_controls.append((v_pd, w_pd))
        
        # Combine PD + RL residual
        total_controls = []
        for i, (pd, rl) in enumerate(zip(pd_controls, actions)):
            v_total = pd[0] + rl[0]
            w_total = pd[1] + rl[1]
            total_controls.append((v_total, w_total))
        
        # Simulate dynamics (simplified for training)
        self._simulate_step(total_controls)
        
        # Compute rewards
        rewards = []
        formation_errors = []
        
        min_dist = self._compute_min_distance()
        
        for i in range(self.num_followers):
            error = self._compute_formation_error(i)
            formation_errors.append(error)
            
            reward, _ = self.reward_fn.compute(
                agent_id=i,
                formation_error=error,
                min_distance=min_dist,
                action=np.array(actions[i]),
            )
            rewards.append(reward)
        
        # Update metrics
        positions = [self.leader_state['pos']] + [s['pos'] for s in self.follower_states]
        self.metrics.update(
            formation_errors=formation_errors,
            positions=positions,
            actions=actions,
        )
        
        # Check done condition
        done = self.step_count >= self.max_steps
        
        info = {
            'formation_errors': formation_errors,
            'min_distance': min_dist,
        }
        
        return self._get_observations(), rewards, [done] * self.num_followers, info
    
    def _simulate_step(self, controls):
        """Simplified dynamics simulation."""
        # Update leader (simple forward motion)
        t = self.step_count * self.dt
        self.leader_state['pos'][0] = 0.5 * t  # Move forward
        self.leader_state['vel'] = np.array([0.5, 0.0])
        
        # Update followers based on control
        for i, (v, w) in enumerate(controls):
            state = self.follower_states[i]
            
            # Simple unicycle model
            yaw = state['yaw']
            state['pos'][0] += v * np.cos(yaw) * self.dt
            state['pos'][1] += v * np.sin(yaw) * self.dt
            state['yaw'] += w * self.dt
            state['vel'] = np.array([v * np.cos(yaw), v * np.sin(yaw)])
    
    def _get_observations(self):
        """Get observation vectors for all followers."""
        obs = []
        for i in range(self.num_followers):
            f_state = self.follower_states[i]
            l_state = self.leader_state
            
            delta_pos = l_state['pos'] - f_state['pos']
            delta_yaw = l_state['yaw'] - f_state['yaw']
            
            obs.append(np.array([
                f_state['pos'][0],
                f_state['pos'][1],
                f_state['vel'][0],
                f_state['vel'][1],
                f_state['yaw'],
                delta_pos[0],
                delta_pos[1],
                delta_yaw,
            ], dtype=np.float32))
        
        return obs
    
    def _compute_formation_error(self, follower_idx):
        """Compute formation error for follower."""
        l_state = self.leader_state
        f_state = self.follower_states[follower_idx]
        offset = self.formation_offsets[follower_idx]
        
        cos_yaw = np.cos(l_state['yaw'])
        sin_yaw = np.sin(l_state['yaw'])
        
        offset_world = np.array([
            cos_yaw * offset[0] - sin_yaw * offset[1],
            sin_yaw * offset[0] + cos_yaw * offset[1]
        ])
        
        desired_pos = l_state['pos'] + offset_world
        
        return desired_pos - f_state['pos']
    
    def _compute_min_distance(self):
        """Compute minimum distance between agents."""
        positions = [self.leader_state['pos']] + [s['pos'] for s in self.follower_states]
        
        min_dist = float('inf')
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                dist = np.linalg.norm(positions[i] - positions[j])
                min_dist = min(min_dist, dist)
        
        return min_dist
    
    def get_metrics(self):
        """Get episode metrics."""
        return self.metrics.compute()


def train(args):
    """Main training loop."""
    print(f"Starting training: {args.episodes} episodes, {args.steps} steps/episode")
    
    # Create environment
    env = TrainingEnvironment(
        num_followers=2,
        max_steps=args.steps,
        control_rate=20.0,
    )
    
    # Create MADDPG agent
    agent = MADDPGAgent(
        state_dim=8,
        action_dim=2,
        num_agents=2,
        actor_lr=0.001,
        critic_lr=0.002,
        gamma=0.99,
        tau=0.005,
        buffer_size=1_000_000,
        batch_size=32,
    )
    
    # Training tracking
    best_rmse = float('inf')
    episode_rewards = []
    episode_rmses = []
    
    # Create output directory
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    for episode in range(args.episodes):
        obs = env.reset()
        episode_reward = [0.0, 0.0]
        
        for step in range(args.steps):
            # Select actions
            actions = agent.select_action(obs, explore=True)
            
            # Environment step
            next_obs, rewards, dones, info = env.step(actions)
            
            # Store experience
            agent.buffer.add(
                states=np.array(obs),
                actions=np.array(actions),
                rewards=np.array(rewards),
                next_states=np.array(next_obs),
                dones=np.array([float(d) for d in dones]),
            )
            
            # Update agent
            if step % 4 == 0:  # Update every 4 steps
                metrics = agent.update()
            
            # Track rewards
            for i in range(2):
                episode_reward[i] += rewards[i]
            
            obs = next_obs
            
            if all(dones):
                break
        
        # Episode metrics
        ep_metrics = env.get_metrics()
        rmse = ep_metrics['formation_rmse']
        
        episode_rewards.append(sum(episode_reward))
        episode_rmses.append(rmse)
        
        # Decay exploration noise
        for noise in agent.ou_noise:
            noise.decay_sigma(0.9995)
        
        # Logging
        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            avg_rmse = np.mean(episode_rmses[-10:])
            print(f"Episode {episode}: reward={avg_reward:.2f}, RMSE={avg_rmse:.3f}m")
        
        # Save checkpoints
        if episode % 50 == 0:
            checkpoint_path = os.path.join(output_dir, f'checkpoint_{episode}.pt')
            agent.save(checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
        
        # Save best model
        if rmse < best_rmse:
            best_rmse = rmse
            best_path = os.path.join(output_dir, 'best_model.pt')
            agent.save(best_path)
    
    # Final save
    final_path = os.path.join(output_dir, 'final_model.pt')
    agent.save(final_path)
    
    # Save training history
    history = {
        'episode_rewards': episode_rewards,
        'episode_rmses': episode_rmses,
        'best_rmse': best_rmse,
    }
    with open(os.path.join(output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f)
    
    print(f"Training complete! Best RMSE: {best_rmse:.3f}m")


def main():
    parser = argparse.ArgumentParser(description='Train MADDPG+RBF formation controller')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of episodes')
    parser.add_argument('--steps', type=int, default=6000, help='Steps per episode')
    parser.add_argument('--output-dir', type=str, default='./checkpoints', 
                        help='Directory for checkpoints')
    
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()
