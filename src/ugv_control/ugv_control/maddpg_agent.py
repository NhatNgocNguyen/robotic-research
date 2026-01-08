"""
RBF (Radial Basis Function) Network for MADDPG Actor.

Based on the paper's actor architecture:
- K = 15 Gaussian centers
- β = 0.5 (width parameter)
- Input: 8D state (x, y, vx, vy, yaw, Δx, Δy, Δyaw)
- Output: 2D action (v_linear, ω_angular) residual
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class RBFNetwork(nn.Module):
    """
    Radial Basis Function Network as Actor for MADDPG.
    
    The RBF network uses Gaussian basis functions:
        φ_k(s) = exp(-β_k * ||s - c_k||²)
    
    Output is linear combination: a = W^T * Φ(s) + b
    """
    
    def __init__(
        self,
        input_dim: int = 8,
        output_dim: int = 2,
        num_centers: int = 15,
        beta: float = 0.5,
        action_bound: float = 1.0,
    ):
        """
        Initialize RBF Network.
        
        Args:
            input_dim: Dimension of state input (8 for UGV: x, y, vx, vy, yaw, Δx, Δy, Δyaw)
            output_dim: Dimension of action output (2 for UGV: v_linear, ω_angular)
            num_centers: Number of Gaussian centers (K=15 from paper)
            beta: Width parameter for Gaussian functions (0.5 from paper)
            action_bound: Maximum action magnitude
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_centers = num_centers
        self.beta = beta
        self.action_bound = action_bound
        
        # RBF centers - initialized uniformly over state space
        # Will be updated via K-means on warm-up data in practice
        self.centers = nn.Parameter(
            torch.randn(num_centers, input_dim) * 2.0,
            requires_grad=True
        )
        
        # Per-center beta values (can be learned or fixed)
        self.betas = nn.Parameter(
            torch.ones(num_centers) * beta,
            requires_grad=False  # Fixed as per paper
        )
        
        # Linear output layer: a = W^T * Φ(s) + b
        self.linear = nn.Linear(num_centers, output_dim)
        
        # Initialize linear weights
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
    
    def compute_rbf(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute RBF activations for input x.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            RBF activations of shape (batch_size, num_centers)
        """
        # Expand dimensions for broadcasting
        # x: (batch_size, 1, input_dim)
        # centers: (1, num_centers, input_dim)
        x_expanded = x.unsqueeze(1)
        centers_expanded = self.centers.unsqueeze(0)
        
        # Compute squared distances
        # distances: (batch_size, num_centers)
        distances_sq = torch.sum((x_expanded - centers_expanded) ** 2, dim=-1)
        
        # Compute Gaussian activations: φ_k(s) = exp(-β_k * ||s - c_k||²)
        activations = torch.exp(-self.betas * distances_sq)
        
        return activations
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through RBF network.
        
        Args:
            state: State tensor of shape (batch_size, input_dim)
            
        Returns:
            Action tensor of shape (batch_size, output_dim)
        """
        # Compute RBF activations
        rbf_out = self.compute_rbf(state)
        
        # Linear output layer
        action = self.linear(rbf_out)
        
        # Apply tanh and scale to action bounds
        action = torch.tanh(action) * self.action_bound
        
        return action
    
    def initialize_centers_kmeans(self, data: np.ndarray):
        """
        Initialize RBF centers using K-means clustering on warm-up data.
        
        Args:
            data: Numpy array of shape (num_samples, input_dim)
        """
        from sklearn.cluster import KMeans
        
        kmeans = KMeans(n_clusters=self.num_centers, random_state=42, n_init=10)
        kmeans.fit(data)
        
        with torch.no_grad():
            self.centers.copy_(torch.from_numpy(kmeans.cluster_centers_).float())


class Critic(nn.Module):
    """
    Centralized Critic Network for MADDPG.
    
    Takes global state and all actions as input (CTDE - Centralized Training).
    MLP architecture: 64-64-1 with ReLU activations.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        num_agents: int = 2,
        hidden_dims: tuple = (64, 64),
    ):
        """
        Initialize Critic Network.
        
        Args:
            state_dim: Dimension of single agent state
            action_dim: Dimension of single agent action
            num_agents: Number of agents (followers)
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        # Input: all states + all actions
        # For 2 followers: 2*8 states + 2*2 actions = 20
        total_input_dim = num_agents * (state_dim + action_dim)
        
        layers = []
        prev_dim = total_input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(hidden_dim))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
    
    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass through critic network.
        
        Args:
            states: All agent states, shape (batch_size, num_agents * state_dim)
            actions: All agent actions, shape (batch_size, num_agents * action_dim)
            
        Returns:
            Q-value, shape (batch_size, 1)
        """
        x = torch.cat([states, actions], dim=-1)
        return self.network(x)


class MADDPGAgent:
    """
    MADDPG Agent with RBF Actor for formation control.
    
    Implements:
    - RBF-based actor for residual control
    - Centralized critic for CTDE
    - Experience replay buffer
    - Target networks with soft update
    """
    
    def __init__(
        self,
        state_dim: int = 8,
        action_dim: int = 2,
        num_agents: int = 2,
        actor_lr: float = 0.001,
        critic_lr: float = 0.002,
        gamma: float = 0.99,
        tau: float = 0.005,
        buffer_size: int = 1_000_000,
        batch_size: int = 32,
        device: str = 'cpu',
    ):
        """
        Initialize MADDPG Agent.
        
        Args are from paper Table I (Training Hyperparameters).
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.device = torch.device(device)
        
        # Create actor and critic networks for each agent
        self.actors = []
        self.critics = []
        self.actor_targets = []
        self.critic_targets = []
        self.actor_optimizers = []
        self.critic_optimizers = []
        
        for i in range(num_agents):
            # Actor (RBF network)
            actor = RBFNetwork(
                input_dim=state_dim,
                output_dim=action_dim,
                num_centers=15,
                beta=0.5,
                action_bound=1.0,
            ).to(self.device)
            
            actor_target = RBFNetwork(
                input_dim=state_dim,
                output_dim=action_dim,
                num_centers=15,
                beta=0.5,
                action_bound=1.0,
            ).to(self.device)
            actor_target.load_state_dict(actor.state_dict())
            
            # Critic (centralized)
            critic = Critic(
                state_dim=state_dim,
                action_dim=action_dim,
                num_agents=num_agents,
            ).to(self.device)
            
            critic_target = Critic(
                state_dim=state_dim,
                action_dim=action_dim,
                num_agents=num_agents,
            ).to(self.device)
            critic_target.load_state_dict(critic.state_dict())
            
            self.actors.append(actor)
            self.actor_targets.append(actor_target)
            self.critics.append(critic)
            self.critic_targets.append(critic_target)
            
            self.actor_optimizers.append(
                torch.optim.Adam(actor.parameters(), lr=actor_lr)
            )
            self.critic_optimizers.append(
                torch.optim.Adam(critic.parameters(), lr=critic_lr)
            )
        
        # Replay buffer
        self.buffer = ReplayBuffer(buffer_size, state_dim, action_dim, num_agents)
        
        # Exploration noise (OU process)
        self.ou_noise = [
            OUNoise(action_dim, sigma=0.2)
            for _ in range(num_agents)
        ]
    
    def select_action(
        self,
        states: list,
        explore: bool = True,
    ) -> list:
        """
        Select actions for all agents.
        
        Args:
            states: List of state arrays for each agent
            explore: Whether to add exploration noise
            
        Returns:
            List of action arrays for each agent
        """
        actions = []
        
        for i, state in enumerate(states):
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                action = self.actors[i](state_tensor).cpu().numpy()[0]
            
            if explore:
                noise = self.ou_noise[i].sample()
                action = np.clip(action + noise, -1.0, 1.0)
            
            actions.append(action)
        
        return actions
    
    def update(self) -> dict:
        """
        Update actor and critic networks.
        
        Returns:
            Dictionary of training metrics
        """
        if len(self.buffer) < self.batch_size:
            return {}
        
        # Sample batch
        batch = self.buffer.sample(self.batch_size)
        states, actions, rewards, next_states, dones = batch
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        metrics = {}
        
        for i in range(self.num_agents):
            # Compute target actions for all agents
            target_actions = []
            for j in range(self.num_agents):
                with torch.no_grad():
                    target_action = self.actor_targets[j](next_states[:, j])
                    target_actions.append(target_action)
            
            target_actions = torch.cat(target_actions, dim=-1)
            next_states_flat = next_states.view(self.batch_size, -1)
            
            # Compute TD target
            with torch.no_grad():
                q_target = self.critic_targets[i](next_states_flat, target_actions)
                y = rewards[:, i:i+1] + self.gamma * (1 - dones[:, i:i+1]) * q_target
            
            # Update critic
            states_flat = states.view(self.batch_size, -1)
            actions_flat = actions.view(self.batch_size, -1)
            q_value = self.critics[i](states_flat, actions_flat)
            
            critic_loss = nn.MSELoss()(q_value, y)
            
            self.critic_optimizers[i].zero_grad()
            critic_loss.backward()
            self.critic_optimizers[i].step()
            
            # Update actor
            # Get current actions for all agents
            current_actions = []
            for j in range(self.num_agents):
                if j == i:
                    current_action = self.actors[j](states[:, j])
                else:
                    with torch.no_grad():
                        current_action = self.actors[j](states[:, j])
                current_actions.append(current_action)
            
            current_actions = torch.cat(current_actions, dim=-1)
            
            actor_loss = -self.critics[i](states_flat, current_actions).mean()
            
            self.actor_optimizers[i].zero_grad()
            actor_loss.backward()
            self.actor_optimizers[i].step()
            
            # Soft update target networks
            self._soft_update(self.actors[i], self.actor_targets[i])
            self._soft_update(self.critics[i], self.critic_targets[i])
            
            metrics[f'agent_{i}_critic_loss'] = critic_loss.item()
            metrics[f'agent_{i}_actor_loss'] = actor_loss.item()
        
        return metrics
    
    def _soft_update(self, source: nn.Module, target: nn.Module):
        """Soft update target network: θ' ← τθ + (1-τ)θ'"""
        for param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
    
    def save(self, path: str):
        """Save model checkpoints."""
        checkpoint = {
            'actors': [a.state_dict() for a in self.actors],
            'critics': [c.state_dict() for c in self.critics],
            'actor_targets': [a.state_dict() for a in self.actor_targets],
            'critic_targets': [c.state_dict() for c in self.critic_targets],
        }
        torch.save(checkpoint, path)
    
    def load(self, path: str):
        """Load model checkpoints."""
        checkpoint = torch.load(path, map_location=self.device)
        for i in range(self.num_agents):
            self.actors[i].load_state_dict(checkpoint['actors'][i])
            self.critics[i].load_state_dict(checkpoint['critics'][i])
            self.actor_targets[i].load_state_dict(checkpoint['actor_targets'][i])
            self.critic_targets[i].load_state_dict(checkpoint['critic_targets'][i])


class ReplayBuffer:
    """Experience Replay Buffer for MADDPG."""
    
    def __init__(
        self,
        capacity: int,
        state_dim: int,
        action_dim: int,
        num_agents: int,
    ):
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        
        self.states = np.zeros((capacity, num_agents, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, num_agents, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, num_agents), dtype=np.float32)
        self.next_states = np.zeros((capacity, num_agents, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, num_agents), dtype=np.float32)
        
        self.ptr = 0
        self.size = 0
    
    def add(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
    ):
        """Add transition to buffer."""
        self.states[self.ptr] = states
        self.actions[self.ptr] = actions
        self.rewards[self.ptr] = rewards
        self.next_states[self.ptr] = next_states
        self.dones[self.ptr] = dones
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> tuple:
        """Sample random batch from buffer."""
        indices = np.random.randint(0, self.size, size=batch_size)
        
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
        )
    
    def __len__(self) -> int:
        return self.size


class OUNoise:
    """Ornstein-Uhlenbeck process for exploration."""
    
    def __init__(
        self,
        size: int,
        mu: float = 0.0,
        theta: float = 0.15,
        sigma: float = 0.2,
    ):
        self.size = size
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(size) * mu
    
    def reset(self):
        """Reset to mean."""
        self.state = np.ones(self.size) * self.mu
    
    def sample(self) -> np.ndarray:
        """Generate next noise sample."""
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.size)
        self.state += dx
        return self.state
    
    def decay_sigma(self, decay_rate: float = 0.9995):
        """Decay sigma for exploration annealing."""
        self.sigma *= decay_rate
