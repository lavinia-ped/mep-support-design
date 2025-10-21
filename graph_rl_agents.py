"""
Graph Neural Network architectures for MEP Support Assembly Design.
Implements GNN-based RL agents for graph-structured MEP environments.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import torch_geometric
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_networkx, from_networkx

from graph_mep_environment import GraphState, GraphNode, GraphEdge

class MEPGraphConv(nn.Module):
    """Graph convolution layer for MEP components."""
    
    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int, 
                 conv_type: str = 'gcn'):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.conv_type = conv_type
        
        # Node feature transformation
        self.node_transform = nn.Linear(node_dim, hidden_dim)
        
        # Edge feature transformation
        self.edge_transform = nn.Linear(edge_dim, hidden_dim)
        
        # Graph convolution layers
        if conv_type == 'gcn':
            self.conv = GCNConv(hidden_dim, hidden_dim)
        elif conv_type == 'gat':
            self.conv = GATConv(hidden_dim, hidden_dim, heads=4, concat=False)
        elif conv_type == 'sage':
            self.conv = SAGEConv(hidden_dim, hidden_dim)
        else:
            raise ValueError(f"Unknown conv_type: {conv_type}")
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Dropout
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass through graph convolution."""
        # Transform node features
        x = self.node_transform(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Graph convolution
        x = self.conv(x, edge_index)
        x = self.layer_norm(x)
        x = F.relu(x)
        
        return x

class MEPGraphEncoder(nn.Module):
    """Graph encoder for MEP assembly states."""
    
    def __init__(self, node_dim: int = 18, edge_dim: int = 9, 
                 hidden_dim: int = 128, num_layers: int = 3):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Graph convolution layers
        self.conv_layers = nn.ModuleList([
            MEPGraphConv(hidden_dim if i > 0 else node_dim, edge_dim, hidden_dim)
            for i in range(num_layers)
        ])
        
        # Global pooling
        self.global_pool = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # mean + max pooling
            nn.ReLU(),
            nn.Dropout(0.1)
        )
    
    def forward(self, data: Data) -> torch.Tensor:
        """Encode graph to fixed-size representation."""
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # Apply graph convolutions
        for conv in self.conv_layers:
            x = conv(x, edge_index)
        
        # Global pooling
        x_mean = global_mean_pool(x, batch)
        x_max = global_max_pool(x, batch)
        x_global = torch.cat([x_mean, x_max], dim=1)
        
        # Final transformation
        x_global = self.global_pool(x_global)
        
        return x_global

class GraphDQN(nn.Module):
    """Graph-based Deep Q-Network for MEP design."""
    
    def __init__(self, node_dim: int = 18, edge_dim: int = 9, 
                 hidden_dim: int = 128, action_dim: int = 1000,
                 num_conv_layers: int = 3):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        
        # Graph encoder
        self.graph_encoder = MEPGraphEncoder(node_dim, edge_dim, hidden_dim, num_conv_layers)
        
        # Action value head
        self.q_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, data: Data) -> torch.Tensor:
        """Forward pass through graph DQN."""
        # Encode graph
        graph_features = self.graph_encoder(data)
        
        # Compute Q-values
        q_values = self.q_head(graph_features)
        
        return q_values

class GraphDuelingDQN(nn.Module):
    """Graph-based Dueling DQN for MEP design."""
    
    def __init__(self, node_dim: int = 18, edge_dim: int = 9, 
                 hidden_dim: int = 128, action_dim: int = 1000,
                 num_conv_layers: int = 3):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        
        # Graph encoder
        self.graph_encoder = MEPGraphEncoder(node_dim, edge_dim, hidden_dim, num_conv_layers)
        
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, data: Data) -> torch.Tensor:
        """Forward pass through dueling graph DQN."""
        # Encode graph
        graph_features = self.graph_encoder(data)
        
        # Compute value and advantage
        value = self.value_stream(graph_features)
        advantage = self.advantage_stream(graph_features)
        
        # Combine value and advantage
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values

class GraphQR_DQN(nn.Module):
    """Graph-based Quantile Regression DQN for MEP design."""
    
    def __init__(self, node_dim: int = 18, edge_dim: int = 9, 
                 hidden_dim: int = 128, action_dim: int = 1000,
                 num_quantiles: int = 200, num_conv_layers: int = 3):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.num_quantiles = num_quantiles
        
        # Graph encoder
        self.graph_encoder = MEPGraphEncoder(node_dim, edge_dim, hidden_dim, num_conv_layers)
        
        # Quantile regression head
        self.quantile_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, action_dim * num_quantiles)
        )
    
    def forward(self, data: Data) -> torch.Tensor:
        """Forward pass through graph QR-DQN."""
        # Encode graph
        graph_features = self.graph_encoder(data)
        
        # Compute quantiles
        quantiles = self.quantile_head(graph_features)
        quantiles = quantiles.view(-1, self.action_dim, self.num_quantiles)
        
        return quantiles
    
    def get_q_values(self, data: Data) -> torch.Tensor:
        """Get Q-values by averaging quantiles."""
        quantiles = self.forward(data)
        return quantiles.mean(dim=2)

class GraphDataConverter:
    """Converts GraphState to PyTorch Geometric Data format."""
    
    def __init__(self, node_dim: int = 18, edge_dim: int = 9):
        self.node_dim = node_dim
        self.edge_dim = edge_dim
    
    def graph_state_to_data(self, graph_state: GraphState) -> Data:
        """Convert GraphState to PyTorch Geometric Data."""
        # Node features
        node_features = []
        node_id_to_idx = {}
        
        for idx, (node_id, node) in enumerate(graph_state.nodes.items()):
            node_id_to_idx[node_id] = idx
            features = graph_state.get_node_features(node_id)
            node_features.append(features)
        
        x = torch.FloatTensor(np.array(node_features))
        
        # Edge indices and features
        edge_indices = []
        edge_features = []
        
        for edge_id, edge in graph_state.edges.items():
            source_idx = node_id_to_idx[edge.source_id]
            target_idx = node_id_to_idx[edge.target_id]
            
            edge_indices.append([source_idx, target_idx])
            edge_indices.append([target_idx, source_idx])  # Undirected graph
            
            edge_feat = graph_state.get_edge_features(edge_id)
            edge_features.append(edge_feat)
            edge_features.append(edge_feat)  # Duplicate for undirected
        
        edge_index = torch.LongTensor(edge_indices).t().contiguous()
        edge_attr = torch.FloatTensor(np.array(edge_features))
        
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    
    def batch_graph_states(self, graph_states: List[GraphState]) -> Batch:
        """Batch multiple graph states."""
        data_list = [self.graph_state_to_data(gs) for gs in graph_states]
        return Batch.from_data_list(data_list)

class GraphRLAgent:
    """Base class for graph-based RL agents."""
    
    def __init__(self, node_dim: int = 18, edge_dim: int = 9, 
                 hidden_dim: int = 128, action_dim: int = 1000,
                 lr: float = 3e-4, gamma: float = 0.99):
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.data_converter = GraphDataConverter(node_dim, edge_dim)
        
        # Training variables
        self.training_step = 0
        self.replay_buffer = []
        self.batch_size = 32
        self.target_update = 1000
    
    def select_action(self, graph_state: GraphState, valid_actions: List[int]) -> int:
        """Select action using graph-based Q-values."""
        # Convert graph state to data
        data = self.data_converter.graph_state_to_data(graph_state)
        data = data.to(self.device)
        
        # Get Q-values
        with torch.no_grad():
            q_values = self.get_q_values(data)
            q_values = q_values.cpu().numpy()[0]
        
        # Mask invalid actions
        masked_q_values = np.full(self.action_dim, -np.inf)
        masked_q_values[valid_actions] = q_values[valid_actions]
        
        return np.argmax(masked_q_values)
    
    def get_q_values(self, data: Data) -> torch.Tensor:
        """Get Q-values for given graph data."""
        raise NotImplementedError("Subclasses must implement get_q_values")
    
    def store_experience(self, graph_state: GraphState, action: int, reward: float,
                        next_graph_state: GraphState, done: bool):
        """Store experience in replay buffer."""
        experience = {
            'state': graph_state,
            'action': action,
            'reward': reward,
            'next_state': next_graph_state,
            'done': done
        }
        self.replay_buffer.append(experience)
        
        # Limit buffer size
        if len(self.replay_buffer) > 100000:
            self.replay_buffer.pop(0)
    
    def train(self) -> Dict[str, float]:
        """Train the agent."""
        if len(self.replay_buffer) < self.batch_size:
            return {}
        
        # Sample batch
        batch = np.random.choice(self.replay_buffer, self.batch_size, replace=False)
        
        # Convert to tensors
        states = [exp['state'] for exp in batch]
        actions = torch.LongTensor([exp['action'] for exp in batch]).to(self.device)
        rewards = torch.FloatTensor([exp['reward'] for exp in batch]).to(self.device)
        next_states = [exp['next_state'] for exp in batch]
        dones = torch.BoolTensor([exp['done'] for exp in batch]).to(self.device)
        
        # Convert graph states to data
        state_data = self.data_converter.batch_graph_states(states)
        next_state_data = self.data_converter.batch_graph_states(next_states)
        
        state_data = state_data.to(self.device)
        next_state_data = next_state_data.to(self.device)
        
        # Compute loss
        loss = self.compute_loss(state_data, actions, rewards, next_state_data, dones)
        
        # Update networks
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.training_step += 1
        
        return {'loss': loss.item()}

class GraphDDQNAgent(GraphRLAgent):
    """Graph-based Dueling Double DQN Agent."""
    
    def __init__(self, node_dim: int = 18, edge_dim: int = 9, 
                 hidden_dim: int = 128, action_dim: int = 1000,
                 lr: float = 3e-4, gamma: float = 0.99):
        super().__init__(node_dim, edge_dim, hidden_dim, action_dim, lr, gamma)
        
        # Networks
        self.q_network = GraphDuelingDQN(node_dim, edge_dim, hidden_dim, action_dim).to(self.device)
        self.target_network = GraphDuelingDQN(node_dim, edge_dim, hidden_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Initialize target network
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def get_q_values(self, data: Data) -> torch.Tensor:
        """Get Q-values from dueling network."""
        return self.q_network(data)
    
    def compute_loss(self, state_data: Data, actions: torch.Tensor, 
                    rewards: torch.Tensor, next_state_data: Data, 
                    dones: torch.Tensor) -> torch.Tensor:
        """Compute Double DQN loss."""
        # Current Q-values
        current_q_values = self.q_network(state_data)
        current_q = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Next Q-values (Double DQN)
        with torch.no_grad():
            next_q_values = self.q_network(next_state_data)
            next_actions = next_q_values.argmax(1)
            
            target_q_values = self.target_network(next_state_data)
            target_q = target_q_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            
            target_q = rewards + (self.gamma * target_q * ~dones)
        
        # Compute loss
        loss = F.mse_loss(current_q, target_q)
        return loss
    
    def train(self) -> Dict[str, float]:
        """Train the agent."""
        metrics = super().train()
        
        # Update target network
        if self.training_step % self.target_update == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        return metrics

class GraphQR_DQNAgent(GraphRLAgent):
    """Graph-based Quantile Regression DQN Agent."""
    
    def __init__(self, node_dim: int = 18, edge_dim: int = 9, 
                 hidden_dim: int = 128, action_dim: int = 1000,
                 num_quantiles: int = 200, lr: float = 3e-4, gamma: float = 0.99):
        super().__init__(node_dim, edge_dim, hidden_dim, action_dim, lr, gamma)
        
        self.num_quantiles = num_quantiles
        
        # Networks
        self.q_network = GraphQR_DQN(node_dim, edge_dim, hidden_dim, action_dim, num_quantiles).to(self.device)
        self.target_network = GraphQR_DQN(node_dim, edge_dim, hidden_dim, action_dim, num_quantiles).to(self.device)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Initialize target network
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def get_q_values(self, data: Data) -> torch.Tensor:
        """Get Q-values by averaging quantiles."""
        return self.q_network.get_q_values(data)
    
    def compute_loss(self, state_data: Data, actions: torch.Tensor, 
                    rewards: torch.Tensor, next_state_data: Data, 
                    dones: torch.Tensor) -> torch.Tensor:
        """Compute quantile regression loss."""
        # Current quantiles
        current_quantiles = self.q_network(state_data)
        current_quantiles = current_quantiles.gather(1, actions.unsqueeze(1).unsqueeze(2).expand(-1, 1, self.num_quantiles)).squeeze(1)
        
        # Target quantiles
        with torch.no_grad():
            next_q_values = self.q_network.get_q_values(next_state_data)
            next_actions = next_q_values.argmax(1)
            
            target_quantiles = self.target_network(next_state_data)
            target_quantiles = target_quantiles.gather(1, next_actions.unsqueeze(1).unsqueeze(2).expand(-1, 1, self.num_quantiles)).squeeze(1)
            
            target_quantiles = rewards.unsqueeze(1) + (self.gamma * target_quantiles * ~dones.unsqueeze(1))
        
        # Quantile regression loss
        loss = self.quantile_regression_loss(current_quantiles, target_quantiles)
        return loss
    
    def quantile_regression_loss(self, current_quantiles: torch.Tensor, 
                                target_quantiles: torch.Tensor) -> torch.Tensor:
        """Compute quantile regression loss."""
        # Generate quantile levels
        quantile_levels = torch.linspace(0, 1, self.num_quantiles + 1)[1:].to(self.device)
        
        # Compute loss
        diff = target_quantiles - current_quantiles
        loss = torch.where(diff >= 0, 
                          quantile_levels * diff, 
                          (quantile_levels - 1) * diff)
        
        return loss.mean()

# Example usage
if __name__ == "__main__":
    # Create graph-based agent
    agent = GraphDDQNAgent(action_dim=1000)
    
    # Create sample graph state
    from graph_mep_environment import GraphState, GraphMEPEnvironment
    
    env = GraphMEPEnvironment()
    utilities = [{'type': 'HVAC_DUCT', 'position': (1000.0, 2000.0), 'load': 2.5, 'dimensions': (600, 300)}]
    graph_state = env.reset(utilities)
    
    # Convert to data and get Q-values
    data = agent.data_converter.graph_state_to_data(graph_state)
    q_values = agent.get_q_values(data)
    
    print(f"Graph state: {len(graph_state.nodes)} nodes, {len(graph_state.edges)} edges")
    print(f"Q-values shape: {q_values.shape}")
    print(f"Max Q-value: {q_values.max().item():.2f}")
