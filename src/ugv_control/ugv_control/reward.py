"""
Multi-objective Reward Function for Formation Control.

Based on paper Equation (2):
    r_j(t) = -α||e||² - βC - γ||a||² + δexp(-||e||) - ε||a - a_prev||²

Coefficients from Table I:
    α = 1.0 (formation error)
    β = 10.0 (collision penalty)
    γ = 0.1 (energy)
    δ = 0.5 (formation maintenance)
    ε = 0.05 (smoothness)
"""

import numpy as np
from typing import Dict, Optional


class RewardFunction:
    """
    Multi-objective reward function for MADDPG training.
    
    Components:
    1. Formation Error Penalty: -α * ||e||²
    2. Collision Penalty: -β * C
    3. Energy Penalty: -γ * ||a||²
    4. Formation Maintenance Reward: +δ * exp(-||e||)
    5. Smoothness Penalty: -ε * ||a - a_prev||²
    """
    
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 10.0,
        gamma: float = 0.1,
        delta: float = 0.5,
        epsilon: float = 0.05,
        d_safe: float = 2.0,
    ):
        """
        Initialize reward function.
        
        Args:
            alpha: Formation error weight
            beta: Collision penalty weight
            gamma: Energy penalty weight
            delta: Formation maintenance reward weight
            epsilon: Smoothness penalty weight
            d_safe: Safety distance threshold (meters)
        """
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.epsilon = epsilon
        self.d_safe = d_safe
        
        # Store previous actions for smoothness calculation
        self.prev_actions: Dict[int, np.ndarray] = {}
    
    def compute(
        self,
        agent_id: int,
        formation_error: np.ndarray,
        min_distance: float,
        action: np.ndarray,
        prev_action: Optional[np.ndarray] = None,
    ) -> tuple:
        """
        Compute reward for a single agent.
        
        Args:
            agent_id: Agent identifier
            formation_error: Error vector [e_x, e_y] in meters
            min_distance: Minimum distance to other agents (meters)
            action: Current action [v_linear, ω_angular]
            prev_action: Previous action (if None, uses stored)
            
        Returns:
            Tuple of (total_reward, reward_components_dict)
        """
        # Get previous action
        if prev_action is None:
            prev_action = self.prev_actions.get(agent_id, np.zeros_like(action))
        
        # Formation error magnitude
        error_norm = np.linalg.norm(formation_error)
        error_sq = error_norm ** 2
        
        # 1. Formation Error Penalty
        r_formation_error = -self.alpha * error_sq
        
        # 2. Collision Penalty
        collision_term = max(0, self.d_safe - min_distance)
        r_collision = -self.beta * collision_term
        
        # 3. Energy Penalty
        action_norm_sq = np.sum(action ** 2)
        r_energy = -self.gamma * action_norm_sq
        
        # 4. Formation Maintenance Reward
        r_maintenance = self.delta * np.exp(-error_norm)
        
        # 5. Smoothness Penalty
        action_diff = action - prev_action
        action_diff_sq = np.sum(action_diff ** 2)
        r_smoothness = -self.epsilon * action_diff_sq
        
        # Total reward
        total_reward = (
            r_formation_error +
            r_collision +
            r_energy +
            r_maintenance +
            r_smoothness
        )
        
        # Store current action for next step
        self.prev_actions[agent_id] = action.copy()
        
        # Return reward and components for logging
        components = {
            'formation_error': r_formation_error,
            'collision': r_collision,
            'energy': r_energy,
            'maintenance': r_maintenance,
            'smoothness': r_smoothness,
            'total': total_reward,
            'error_norm': error_norm,
            'min_distance': min_distance,
        }
        
        return total_reward, components
    
    def reset(self):
        """Reset stored previous actions."""
        self.prev_actions.clear()


class FormationMetrics:
    """
    Metrics calculator for formation control evaluation.
    
    Implements metrics from paper Section V.B:
    - Formation RMSE
    - Minimum Distance
    - Total Control Effort
    - Trajectory Smoothness
    - Success Rate
    """
    
    def __init__(self, d_safe: float = 2.0):
        self.d_safe = d_safe
        self.reset()
    
    def reset(self):
        """Reset metrics."""
        self.formation_errors = []
        self.min_distances = []
        self.control_efforts = []
        self.action_variations = []
        self.collision_count = 0
        self.timesteps = 0
    
    def update(
        self,
        formation_errors: list,
        positions: list,
        actions: list,
        prev_actions: Optional[list] = None,
    ):
        """
        Update metrics with current timestep data.
        
        Args:
            formation_errors: List of error vectors for each follower
            positions: List of positions for all agents [leader, follower1, follower2]
            actions: List of actions for each follower
            prev_actions: List of previous actions (optional)
        """
        self.timesteps += 1
        
        # Formation RMSE
        for error in formation_errors:
            self.formation_errors.append(np.sum(error ** 2))
        
        # Minimum distance between any two agents
        min_dist = float('inf')
        n_agents = len(positions)
        for i in range(n_agents):
            for j in range(i + 1, n_agents):
                dist = np.linalg.norm(
                    np.array(positions[i]) - np.array(positions[j])
                )
                min_dist = min(min_dist, dist)
        
        self.min_distances.append(min_dist)
        if min_dist < self.d_safe:
            self.collision_count += 1
        
        # Control effort
        for action in actions:
            self.control_efforts.append(np.sum(action ** 2))
        
        # Action variation (smoothness)
        if prev_actions is not None:
            for action, prev_action in zip(actions, prev_actions):
                diff = action - prev_action
                self.action_variations.append(np.sum(diff ** 2))
    
    def compute(self) -> dict:
        """
        Compute final metrics.
        
        Returns:
            Dictionary of metrics
        """
        n_followers = len(self.formation_errors) // max(1, self.timesteps)
        
        # Formation RMSE
        mean_error = np.mean(self.formation_errors) if self.formation_errors else 0
        rmse = np.sqrt(mean_error)
        
        # Minimum distance
        min_distance = min(self.min_distances) if self.min_distances else float('inf')
        
        # Total control effort
        total_energy = sum(self.control_efforts)
        
        # Trajectory smoothness
        total_smoothness = sum(self.action_variations)
        
        # Success rate (no collisions)
        success = 1.0 if self.collision_count == 0 else 0.0
        
        return {
            'formation_rmse': rmse,
            'min_distance': min_distance,
            'total_energy': total_energy,
            'trajectory_smoothness': total_smoothness,
            'collision_count': self.collision_count,
            'success': success,
            'timesteps': self.timesteps,
        }
