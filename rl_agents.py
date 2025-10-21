"""
Reinforcement Learning Agents for MEP Support Assembly Design.
Implements DDQN, QR-DQN, and Recurrent QR-DQN agents.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import deque, namedtuple
import random
import math

# Experience tuple for replay buffer
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])

class PrioritizedReplayBuffer:
    """Prioritized Experience Replay Buffer."""
    
    def __init__(self, capacity: int, alpha: float = 0.6, beta: float = 0.4, beta_increment: float = 0.001):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.buffer = []
        self.priorities = []
        self.position = 0
    
    def push(self, experience: Experience, priority: float = None):
        """Add experience to buffer."""
        if priority is None:
            priority = max(self.priorities) if self.priorities else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
            self.priorities.append(priority)
        else:
            self.buffer[self.position] = experience
            self.priorities[self.position] = priority
        
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> Tuple[List[Experience], np.ndarray, np.ndarray]:
        """Sample batch with prioritized sampling."""
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        # Calculate sampling probabilities
        priorities = np.array(self.priorities[:len(self.buffer)])
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        # Sample indices
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        
        # Calculate importance sampling weights
        weights = (len(self.buffer) * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        
        # Update beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        experiences = [self.buffer[i] for i in indices]
        return experiences, indices, weights
    
    def update_priorities(self, indices: List[int], priorities: np.ndarray):
        """Update priorities for sampled experiences."""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
    
    def __len__(self):
        return len(self.buffer)

class NoisyLinear(nn.Module):
    """Noisy linear layer for exploration."""
    
    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5):
        super(NoisyLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init
        
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))
        
        self.reset_parameters()
        self.reset_noise()
    
    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))
    
    def reset_noise(self):
        epsilon_in = self._scale_noise(self.in_features)
        epsilon_out = self._scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)
    
    def _scale_noise(self, size: int) -> torch.Tensor:
        x = torch.randn(size)
        return x.sign().mul_(x.abs().sqrt_())
    
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        
        return F.linear(input, weight, bias)

class DuelingDQN(nn.Module):
    """Dueling Deep Q-Network architecture."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 512, use_noisy: bool = True):
        super(DuelingDQN, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.use_noisy = use_noisy
        
        # Feature extraction layers
        self.feature_layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Value stream
        if use_noisy:
            self.value_stream = NoisyLinear(hidden_dim, 1)
        else:
            self.value_stream = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )
        
        # Advantage stream
        if use_noisy:
            self.advantage_stream = NoisyLinear(hidden_dim, action_dim)
        else:
            self.advantage_stream = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, action_dim)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_layers(x)
        
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        
        # Dueling architecture: Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values
    
    def reset_noise(self):
        """Reset noise for exploration."""
        if self.use_noisy:
            self.value_stream.reset_noise()
            self.advantage_stream.reset_noise()

class QR_DQN(nn.Module):
    """Quantile Regression Deep Q-Network."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 512, num_quantiles: int = 200):
        super(QR_DQN, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_quantiles = num_quantiles
        
        # Feature extraction
        self.feature_layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Quantile output layer
        self.quantile_layer = nn.Linear(hidden_dim, action_dim * num_quantiles)
        
        # Quantile fractions (tau)
        self.register_buffer('tau', torch.linspace(0.0, 1.0, num_quantiles + 1)[1:])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_layers(x)
        quantiles = self.quantile_layer(features)
        
        # Reshape to [batch_size, action_dim, num_quantiles]
        quantiles = quantiles.view(-1, self.action_dim, self.num_quantiles)
        
        return quantiles
    
    def get_q_values(self, x: torch.Tensor) -> torch.Tensor:
        """Get expected Q-values from quantiles."""
        quantiles = self.forward(x)
        return quantiles.mean(dim=2)

class RecurrentQR_DQN(nn.Module):
    """Recurrent Quantile Regression Deep Q-Network with GRU."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 512, 
                 num_quantiles: int = 200, gru_layers: int = 2):
        super(RecurrentQR_DQN, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_quantiles = num_quantiles
        self.gru_layers = gru_layers
        
        # Feature extraction
        self.feature_layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # GRU layers
        self.gru = nn.GRU(hidden_dim, hidden_dim, gru_layers, batch_first=True)
        
        # Quantile output layer
        self.quantile_layer = nn.Linear(hidden_dim, action_dim * num_quantiles)
        
        # Quantile fractions
        self.register_buffer('tau', torch.linspace(0.0, 1.0, num_quantiles + 1)[1:])
    
    def forward(self, x: torch.Tensor, hidden: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        
        # Extract features
        features = self.feature_layers(x)
        
        # Add sequence dimension if needed
        if len(features.shape) == 2:
            features = features.unsqueeze(1)  # [batch_size, 1, hidden_dim]
        
        # GRU forward pass
        gru_out, new_hidden = self.gru(features, hidden)
        
        # Get final hidden state
        final_hidden = gru_out[:, -1, :]  # [batch_size, hidden_dim]
        
        # Quantile output
        quantiles = self.quantile_layer(final_hidden)
        quantiles = quantiles.view(-1, self.action_dim, self.num_quantiles)
        
        return quantiles, new_hidden
    
    def get_q_values(self, x: torch.Tensor, hidden: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get expected Q-values from quantiles."""
        quantiles, new_hidden = self.forward(x, hidden)
        q_values = quantiles.mean(dim=2)
        return q_values, new_hidden

class DDQNAgent:
    """Dueling Double Deep Q-Network Agent."""
    
    def __init__(self, state_dim: int, action_dim: int, lr: float = 3e-4, 
                 gamma: float = 0.99, epsilon: float = 1.0, epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.995, buffer_size: int = 100000, 
                 batch_size: int = 64, target_update: int = 1000, use_noisy: bool = True):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.use_noisy = use_noisy
        
        # Networks
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = DuelingDQN(state_dim, action_dim, use_noisy=use_noisy).to(self.device)
        self.target_network = DuelingDQN(state_dim, action_dim, use_noisy=use_noisy).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Replay buffer
        self.replay_buffer = PrioritizedReplayBuffer(buffer_size)
        
        # Training variables
        self.training_step = 0
        self.episode_rewards = []
        
        # Initialize target network
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def select_action(self, state: np.ndarray, valid_actions: List[int]) -> int:
        """Select action using epsilon-greedy or noisy network."""
        if not self.use_noisy and random.random() < self.epsilon:
            return random.choice(valid_actions)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
            q_values = q_values.cpu().numpy()[0]
        
        # Mask invalid actions
        masked_q_values = np.full(self.action_dim, -np.inf)
        masked_q_values[valid_actions] = q_values[valid_actions]
        
        return np.argmax(masked_q_values)
    
    def store_experience(self, state: np.ndarray, action: int, reward: float, 
                        next_state: np.ndarray, done: bool):
        """Store experience in replay buffer."""
        experience = Experience(state, action, reward, next_state, done)
        
        # Calculate priority (TD error)
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
            
            current_q = self.q_network(state_tensor)[0, action]
            next_q = self.target_network(next_state_tensor).max(1)[0]
            target_q = reward + (1 - done) * self.gamma * next_q
            td_error = abs(target_q - current_q).item()
            
            priority = td_error + 1e-6  # Small epsilon to avoid zero priority
        
        self.replay_buffer.push(experience, priority)
    
    def train(self) -> Dict[str, float]:
        """Train the agent on a batch of experiences."""
        if len(self.replay_buffer) < self.batch_size:
            return {}
        
        # Sample batch
        experiences, indices, weights = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor([e.state for e in experiences]).to(self.device)
        actions = torch.LongTensor([e.action for e in experiences]).to(self.device)
        rewards = torch.FloatTensor([e.reward for e in experiences]).to(self.device)
        next_states = torch.FloatTensor([e.next_state for e in experiences]).to(self.device)
        dones = torch.BoolTensor([e.done for e in experiences]).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)
        
        # Current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Next Q-values (Double DQN)
        with torch.no_grad():
            next_actions = self.q_network(next_states).argmax(1)
            next_q_values = self.target_network(next_states).gather(1, next_actions.unsqueeze(1))
            target_q_values = rewards.unsqueeze(1) + (1 - dones.float().unsqueeze(1)) * self.gamma * next_q_values
        
        # Calculate loss with importance sampling weights
        td_errors = target_q_values - current_q_values
        loss = (weights.unsqueeze(1) * F.smooth_l1_loss(current_q_values, target_q_values, reduction='none')).mean()
        
        # Update network
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update priorities
        priorities = td_errors.abs().cpu().numpy().flatten() + 1e-6
        self.replay_buffer.update_priorities(indices, priorities)
        
        # Update target network
        self.training_step += 1
        if self.training_step % self.target_update == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        if not self.use_noisy:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        # Reset noise for next iteration
        if self.use_noisy:
            self.q_network.reset_noise()
            self.target_network.reset_noise()
        
        return {
            'loss': loss.item(),
            'epsilon': self.epsilon,
            'td_error': td_errors.mean().item()
        }

class QR_DQNAgent:
    """Quantile Regression Deep Q-Network Agent."""
    
    def __init__(self, state_dim: int, action_dim: int, lr: float = 3e-4,
                 gamma: float = 0.99, num_quantiles: int = 200, kappa: float = 1.0,
                 buffer_size: int = 100000, batch_size: int = 64, target_update: int = 1000):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.num_quantiles = num_quantiles
        self.kappa = kappa  # Huber loss parameter
        self.batch_size = batch_size
        self.target_update = target_update
        
        # Networks
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = QR_DQN(state_dim, action_dim, num_quantiles=num_quantiles).to(self.device)
        self.target_network = QR_DQN(state_dim, action_dim, num_quantiles=num_quantiles).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Replay buffer
        self.replay_buffer = PrioritizedReplayBuffer(buffer_size)
        
        # Training variables
        self.training_step = 0
        
        # Initialize target network
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def select_action(self, state: np.ndarray, valid_actions: List[int]) -> int:
        """Select action using quantile-based Q-values."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.q_network.get_q_values(state_tensor)
            q_values = q_values.cpu().numpy()[0]
        
        # Mask invalid actions
        masked_q_values = np.full(self.action_dim, -np.inf)
        masked_q_values[valid_actions] = q_values[valid_actions]
        
        return np.argmax(masked_q_values)
    
    def store_experience(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool):
        """Store experience in replay buffer."""
        experience = Experience(state, action, reward, next_state, done)
        
        # Calculate priority using quantile TD error
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
            
            current_quantiles = self.q_network(state_tensor)[0, action]
            next_q_values = self.target_network.get_q_values(next_state_tensor)
            target_q = reward + (1 - done) * self.gamma * next_q_values.max().item()
            
            # Use mean quantile as current Q-value
            current_q = current_quantiles.mean().item()
            td_error = abs(target_q - current_q)
            priority = td_error + 1e-6
        
        self.replay_buffer.push(experience, priority)
    
    def train(self) -> Dict[str, float]:
        """Train the agent using quantile regression."""
        if len(self.replay_buffer) < self.batch_size:
            return {}
        
        # Sample batch
        experiences, indices, weights = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor([e.state for e in experiences]).to(self.device)
        actions = torch.LongTensor([e.action for e in experiences]).to(self.device)
        rewards = torch.FloatTensor([e.reward for e in experiences]).to(self.device)
        next_states = torch.FloatTensor([e.next_state for e in experiences]).to(self.device)
        dones = torch.BoolTensor([e.done for e in experiences]).to(self.device)
        weights = torch.FloatTensor(weights).to(self.device)
        
        # Current quantiles
        current_quantiles = self.q_network(states)
        current_quantiles = current_quantiles[range(self.batch_size), actions]  # [batch_size, num_quantiles]
        
        # Target quantiles
        with torch.no_grad():
            next_quantiles = self.target_network(next_states)  # [batch_size, action_dim, num_quantiles]
            next_q_values = next_quantiles.mean(dim=2)  # [batch_size, action_dim]
            next_actions = next_q_values.argmax(dim=1)  # [batch_size]
            
            target_quantiles = next_quantiles[range(self.batch_size), next_actions]  # [batch_size, num_quantiles]
            target_quantiles = rewards.unsqueeze(1) + (1 - dones.float().unsqueeze(1)) * self.gamma * target_quantiles
        
        # Quantile regression loss
        tau = self.q_network.tau.unsqueeze(0)  # [1, num_quantiles]
        
        # Calculate quantile regression loss
        td_errors = target_quantiles.t() - current_quantiles.t()  # [num_quantiles, batch_size]
        
        # Huber loss
        huber_loss = F.smooth_l1_loss(current_quantiles.t(), target_quantiles.t(), reduction='none')
        
        # Quantile regression loss
        quantile_loss = torch.abs(tau - (td_errors < 0).float()) * huber_loss
        
        # Weighted loss
        loss = (weights * quantile_loss.mean(dim=0)).mean()
        
        # Update network
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update priorities
        priorities = td_errors.abs().mean(dim=0).cpu().numpy() + 1e-6
        self.replay_buffer.update_priorities(indices, priorities)
        
        # Update target network
        self.training_step += 1
        if self.training_step % self.target_update == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        return {
            'loss': loss.item(),
            'quantile_loss': quantile_loss.mean().item(),
            'td_error': td_errors.abs().mean().item()
        }

class RecurrentQR_DQNAgent:
    """Recurrent Quantile Regression Deep Q-Network Agent."""
    
    def __init__(self, state_dim: int, action_dim: int, lr: float = 3e-4,
                 gamma: float = 0.99, num_quantiles: int = 200, kappa: float = 1.0,
                 buffer_size: int = 100000, batch_size: int = 64, target_update: int = 1000,
                 sequence_length: int = 10):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.num_quantiles = num_quantiles
        self.kappa = kappa
        self.batch_size = batch_size
        self.target_update = target_update
        self.sequence_length = sequence_length
        
        # Networks
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = RecurrentQR_DQN(state_dim, action_dim, num_quantiles=num_quantiles).to(self.device)
        self.target_network = RecurrentQR_DQN(state_dim, action_dim, num_quantiles=num_quantiles).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Replay buffer (stores sequences)
        self.replay_buffer = deque(maxlen=buffer_size)
        
        # Training variables
        self.training_step = 0
        
        # Initialize target network
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def select_action(self, state: np.ndarray, valid_actions: List[int], 
                     hidden: Optional[torch.Tensor] = None) -> Tuple[int, torch.Tensor]:
        """Select action using recurrent quantile-based Q-values."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values, new_hidden = self.q_network.get_q_values(state_tensor, hidden)
            q_values = q_values.cpu().numpy()[0]
        
        # Mask invalid actions
        masked_q_values = np.full(self.action_dim, -np.inf)
        masked_q_values[valid_actions] = q_values[valid_actions]
        
        action = np.argmax(masked_q_values)
        return action, new_hidden
    
    def store_sequence(self, state_sequence: List[np.ndarray], action_sequence: List[int],
                      reward_sequence: List[float], next_state_sequence: List[np.ndarray],
                      done_sequence: List[bool]):
        """Store a sequence of experiences."""
        sequence = {
            'states': state_sequence,
            'actions': action_sequence,
            'rewards': reward_sequence,
            'next_states': next_state_sequence,
            'dones': done_sequence
        }
        self.replay_buffer.append(sequence)
    
    def train(self) -> Dict[str, float]:
        """Train the agent using recurrent quantile regression."""
        if len(self.replay_buffer) < self.batch_size:
            return {}
        
        # Sample batch of sequences
        sequences = random.sample(self.replay_buffer, self.batch_size)
        
        # Prepare batch data
        batch_states = []
        batch_actions = []
        batch_rewards = []
        batch_next_states = []
        batch_dones = []
        
        for seq in sequences:
            batch_states.extend(seq['states'])
            batch_actions.extend(seq['actions'])
            batch_rewards.extend(seq['rewards'])
            batch_next_states.extend(seq['next_states'])
            batch_dones.extend(seq['dones'])
        
        # Convert to tensors
        states = torch.FloatTensor(batch_states).to(self.device)
        actions = torch.LongTensor(batch_actions).to(self.device)
        rewards = torch.FloatTensor(batch_rewards).to(self.device)
        next_states = torch.FloatTensor(batch_next_states).to(self.device)
        dones = torch.BoolTensor(batch_dones).to(self.device)
        
        # Current quantiles
        current_quantiles, _ = self.q_network(states)
        current_quantiles = current_quantiles[range(len(actions)), actions]
        
        # Target quantiles
        with torch.no_grad():
            next_quantiles, _ = self.target_network(next_states)
            next_q_values = next_quantiles.mean(dim=2)
            next_actions = next_q_values.argmax(dim=1)
            
            target_quantiles = next_quantiles[range(len(actions)), next_actions]
            target_quantiles = rewards.unsqueeze(1) + (1 - dones.float().unsqueeze(1)) * self.gamma * target_quantiles
        
        # Quantile regression loss
        tau = self.q_network.tau.unsqueeze(0)
        td_errors = target_quantiles.t() - current_quantiles.t()
        huber_loss = F.smooth_l1_loss(current_quantiles.t(), target_quantiles.t(), reduction='none')
        quantile_loss = torch.abs(tau - (td_errors < 0).float()) * huber_loss
        loss = quantile_loss.mean()
        
        # Update network
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.training_step += 1
        if self.training_step % self.target_update == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        return {
            'loss': loss.item(),
            'quantile_loss': quantile_loss.mean().item(),
            'td_error': td_errors.abs().mean().item()
        }

# Example usage
if __name__ == "__main__":
    # Test agents
    state_dim = 1000  # Example state dimension
    action_dim = 5000  # Example action dimension
    
    # Create agents
    ddqn_agent = DDQNAgent(state_dim, action_dim, use_noisy=True)
    qr_dqn_agent = QR_DQNAgent(state_dim, action_dim)
    recurrent_qr_dqn_agent = RecurrentQR_DQNAgent(state_dim, action_dim)
    
    print("Agents created successfully!")
    print(f"DDQN Agent: {ddqn_agent}")
    print(f"QR-DQN Agent: {qr_dqn_agent}")
    print(f"Recurrent QR-DQN Agent: {recurrent_qr_dqn_agent}")


