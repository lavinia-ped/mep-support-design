"""
Graph-based MEP Environment for Reinforcement Learning.
Implements a graph representation of MEP support assemblies using nodes and edges.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Union, Set
from dataclasses import dataclass
from enum import Enum
import networkx as nx
from collections import defaultdict
import math

from components import ComponentCatalog, ComponentType
from formalized_action_space import FormalizedActionSpace

class UtilityType(Enum):
    """Types of MEP utilities."""
    HVAC_DUCT = "hvac_duct"
    ELECTRICAL_CONDUIT = "electrical_conduit"
    PLUMBING_PIPE = "plumbing_pipe"
    FIRE_SPRINKLER = "fire_sprinkler"
    DATA_CABLE = "data_cable"

@dataclass
class GraphNode:
    """Represents a node in the MEP support graph."""
    node_id: str
    node_type: str  # 'utility', 'anchor', 'rod', 'bracket', 'channel'
    component_type: Optional[ComponentType] = None
    position: Tuple[float, float] = (0.0, 0.0)  # (x, y) in mm
    properties: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.properties is None:
            self.properties = {}

@dataclass
class GraphEdge:
    """Represents an edge (connection) in the MEP support graph."""
    edge_id: str
    source_id: str
    target_id: str
    connection_type: str  # 'bracket-90°', 'direct_support', 'ceiling_attachment'
    load_transfer: float = 0.0  # Load transferred through this connection
    properties: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.properties is None:
            self.properties = {}

class GraphState:
    """Graph-based state representation for MEP support assemblies."""
    
    def __init__(self):
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: Dict[str, GraphEdge] = {}
        self.node_counter = 0
        self.edge_counter = 0
        self.ceiling_node_id = "ceiling"  # Special node representing ceiling
        
        # Initialize ceiling node
        self.add_node(
            node_id=self.ceiling_node_id,
            node_type="ceiling",
            position=(0.0, 0.0),  # Ceiling is at y=0
            properties={"load_capacity": float('inf')}
        )
    
    def add_node(self, node_id: str, node_type: str, 
                 component_type: Optional[ComponentType] = None,
                 position: Tuple[float, float] = (0.0, 0.0),
                 properties: Dict[str, Any] = None) -> str:
        """Add a node to the graph."""
        if properties is None:
            properties = {}
            
        node = GraphNode(
            node_id=node_id,
            node_type=node_type,
            component_type=component_type,
            position=position,
            properties=properties
        )
        
        self.nodes[node_id] = node
        return node_id
    
    def add_edge(self, source_id: str, target_id: str, 
                 connection_type: str, load_transfer: float = 0.0,
                 properties: Dict[str, Any] = None) -> str:
        """Add an edge to the graph."""
        if properties is None:
            properties = {}
            
        edge_id = f"edge_{self.edge_counter}"
        self.edge_counter += 1
        
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=source_id,
            target_id=target_id,
            connection_type=connection_type,
            load_transfer=load_transfer,
            properties=properties
        )
        
        self.edges[edge_id] = edge
        return edge_id
    
    def get_node_features(self, node_id: str) -> np.ndarray:
        """Get feature vector for a node."""
        node = self.nodes[node_id]
        
        # Node type encoding (one-hot)
        node_types = ['utility', 'anchor', 'rod', 'bracket', 'channel', 'ceiling']
        type_encoding = np.zeros(len(node_types))
        if node.node_type in node_types:
            type_encoding[node_types.index(node.node_type)] = 1.0
        
        # Position features
        position_features = np.array([node.position[0], node.position[1]])
        
        # Component properties
        if node.component_type:
            catalog = ComponentCatalog()
            props = catalog.get_properties(node.component_type)
            component_features = np.array([
                props.length, props.width, props.height,
                props.load_capacity, props.cost, props.weight
            ])
        else:
            component_features = np.zeros(6)
        
        # Custom properties
        custom_features = np.array([
            node.properties.get('load', 0.0),
            node.properties.get('load_capacity', 0.0),
            node.properties.get('safety_factor', 1.0),
            node.properties.get('is_supported', 0.0)
        ])
        
        return np.concatenate([
            type_encoding,      # 6 features
            position_features,  # 2 features
            component_features, # 6 features
            custom_features     # 4 features
        ])  # Total: 18 features per node
    
    def get_edge_features(self, edge_id: str) -> np.ndarray:
        """Get feature vector for an edge."""
        edge = self.edges[edge_id]
        
        # Connection type encoding
        connection_types = ['bracket-90°', 'bracket-45°', 'bracket-135°', 
                          'direct_support', 'ceiling_attachment', 'channel_connection']
        type_encoding = np.zeros(len(connection_types))
        if edge.connection_type in connection_types:
            type_encoding[connection_types.index(edge.connection_type)] = 1.0
        
        # Load transfer features
        load_features = np.array([
            edge.load_transfer,
            edge.properties.get('max_load', 0.0),
            edge.properties.get('safety_factor', 1.0)
        ])
        
        return np.concatenate([
            type_encoding,  # 6 features
            load_features   # 3 features
        ])  # Total: 9 features per edge
    
    def to_networkx(self) -> nx.Graph:
        """Convert to NetworkX graph for analysis."""
        G = nx.Graph()
        
        # Add nodes
        for node_id, node in self.nodes.items():
            G.add_node(node_id, **{
                'node_type': node.node_type,
                'component_type': node.component_type,
                'position': node.position,
                'properties': node.properties
            })
        
        # Add edges
        for edge_id, edge in self.edges.items():
            G.add_edge(edge.source_id, edge.target_id, **{
                'edge_id': edge_id,
                'connection_type': edge.connection_type,
                'load_transfer': edge.load_transfer,
                'properties': edge.properties
            })
        
        return G
    
    def get_load_paths(self) -> List[List[str]]:
        """Get all load paths from utilities to ceiling."""
        G = self.to_networkx()
        load_paths = []
        
        # Find all utility nodes
        utility_nodes = [node_id for node_id, node in self.nodes.items() 
                        if node.node_type == 'utility']
        
        for utility_id in utility_nodes:
            try:
                # Find shortest path to ceiling
                path = nx.shortest_path(G, utility_id, self.ceiling_node_id)
                load_paths.append(path)
            except nx.NetworkXNoPath:
                # No path to ceiling - unsupported utility
                pass
        
        return load_paths
    
    def get_unsupported_utilities(self) -> List[str]:
        """Get list of utility IDs that are not connected to ceiling."""
        load_paths = self.get_load_paths()
        supported_utilities = set()
        
        for path in load_paths:
            if path[0] in self.nodes and self.nodes[path[0]].node_type == 'utility':
                supported_utilities.add(path[0])
        
        all_utilities = [node_id for node_id, node in self.nodes.items() 
                        if node.node_type == 'utility']
        
        return [util_id for util_id in all_utilities if util_id not in supported_utilities]

class GraphActionSpace:
    """Graph-based action space for MEP component placement."""
    
    def __init__(self, catalog: ComponentCatalog):
        self.catalog = catalog
        self.max_position_range = 5000.0  # 5m in mm
        self.position_resolution = 100.0   # 100mm resolution
        
    def get_valid_actions(self, state: GraphState) -> List[Dict[str, Any]]:
        """Get list of valid actions given current graph state."""
        valid_actions = []
        
        # Action type 1: Add new component
        for component_type in self.catalog.get_all_components():
            # Try different positions
            for x in np.arange(0, self.max_position_range, self.position_resolution):
                for y in np.arange(0, self.max_position_range, self.position_resolution):
                    action = {
                        'action_type': 'add_component',
                        'component_type': component_type,
                        'position': (x, y),
                        'connect_to': None
                    }
                    
                    if self._is_valid_component_placement(state, action):
                        valid_actions.append(action)
        
        # Action type 2: Connect existing components
        for source_id, source_node in state.nodes.items():
            for target_id, target_node in state.nodes.items():
                if source_id != target_id:
                    # Try different connection types
                    for connection_type in ['bracket-90°', 'bracket-45°', 'direct_support']:
                        action = {
                            'action_type': 'add_connection',
                            'source_id': source_id,
                            'target_id': target_id,
                            'connection_type': connection_type
                        }
                        
                        if self._is_valid_connection(state, action):
                            valid_actions.append(action)
        
        return valid_actions
    
    def _is_valid_component_placement(self, state: GraphState, action: Dict[str, Any]) -> bool:
        """Check if component placement is valid."""
        component_type = action['component_type']
        position = action['position']
        
        # Check if component can be placed at this position
        # (simplified validation - can be expanded)
        return True
    
    def _is_valid_connection(self, state: GraphState, action: Dict[str, Any]) -> bool:
        """Check if connection is valid."""
        source_id = action['source_id']
        target_id = action['target_id']
        connection_type = action['connection_type']
        
        # Check if nodes exist
        if source_id not in state.nodes or target_id not in state.nodes:
            return False
        
        # Check if connection already exists
        for edge in state.edges.values():
            if ((edge.source_id == source_id and edge.target_id == target_id) or
                (edge.source_id == target_id and edge.target_id == source_id)):
                return False
        
        # Check component compatibility
        source_node = state.nodes[source_id]
        target_node = state.nodes[target_id]
        
        if source_node.component_type and target_node.component_type:
            return self.catalog.is_compatible(source_node.component_type, target_node.component_type)
        
        return True

class GraphMEPEnvironment:
    """Graph-based MEP Support Assembly Design Environment."""
    
    def __init__(self, max_components: int = 50):
        """
        Initialize the graph-based MEP environment.
        
        Args:
            max_components: Maximum number of components in the assembly
        """
        self.max_components = max_components
        self.catalog = ComponentCatalog()
        self.action_space = GraphActionSpace(self.catalog)
        
        # Environment state
        self.current_state = GraphState()
        self.utilities: List[Dict[str, Any]] = []
        self.done = False
        self.step_count = 0
        self.max_steps = 100
        
        # Reward parameters
        self.reward_weights = {
            'structural_stability': 1.0,
            'material_efficiency': 0.5,
            'cost_optimization': 0.3,
            'constraint_violation': -2.0,
            'trapezoidal_bonus': 5.0
        }
    
    def reset(self, utilities: List[Dict[str, Any]]) -> GraphState:
        """Reset environment with new utilities."""
        self.current_state = GraphState()
        self.utilities = utilities
        self.done = False
        self.step_count = 0
        
        # Add utility nodes to graph
        for i, utility in enumerate(utilities):
            utility_id = f"utility_{i}"
            self.current_state.add_node(
                node_id=utility_id,
                node_type="utility",
                position=utility['position'],
                properties={
                    'load': utility['load'],
                    'utility_type': utility['type'],
                    'is_supported': 0.0
                }
            )
        
        return self.current_state
    
    def step(self, action: Dict[str, Any]) -> Tuple[GraphState, float, bool, Dict[str, Any]]:
        """Execute action and return next state, reward, done, info."""
        self.step_count += 1
        
        # Execute action
        if action['action_type'] == 'add_component':
            reward = self._add_component(action)
        elif action['action_type'] == 'add_connection':
            reward = self._add_connection(action)
        else:
            reward = -1.0  # Invalid action
        
        # Check termination conditions
        self.done = (self.step_count >= self.max_steps or 
                    len(self.current_state.nodes) >= self.max_components or
                    len(self.current_state.get_unsupported_utilities()) == 0)
        
        info = {
            'step_count': self.step_count,
            'num_components': len(self.current_state.nodes),
            'num_connections': len(self.current_state.edges),
            'unsupported_utilities': len(self.current_state.get_unsupported_utilities()),
            'load_paths': len(self.current_state.get_load_paths())
        }
        
        return self.current_state, reward, self.done, info
    
    def _add_component(self, action: Dict[str, Any]) -> float:
        """Add a component to the graph."""
        component_type = action['component_type']
        position = action['position']
        
        # Generate unique node ID
        node_id = f"component_{len(self.current_state.nodes)}"
        
        # Get component properties
        props = self.catalog.get_properties(component_type)
        
        # Add node to graph
        self.current_state.add_node(
            node_id=node_id,
            node_type=self._get_node_type(component_type),
            component_type=component_type,
            position=position,
            properties={
                'load_capacity': props.load_capacity,
                'cost': props.cost,
                'weight': props.weight,
                'safety_factor': 1.0
            }
        )
        
        # Calculate reward
        reward = self._calculate_reward()
        return reward
    
    def _add_connection(self, action: Dict[str, Any]) -> float:
        """Add a connection between components."""
        source_id = action['source_id']
        target_id = action['target_id']
        connection_type = action['connection_type']
        
        # Calculate load transfer (simplified)
        load_transfer = self._calculate_load_transfer(source_id, target_id)
        
        # Add edge to graph
        self.current_state.add_edge(
            source_id=source_id,
            target_id=target_id,
            connection_type=connection_type,
            load_transfer=load_transfer,
            properties={
                'max_load': 10.0,  # Simplified
                'safety_factor': 1.5
            }
        )
        
        # Update support status
        self._update_support_status()
        
        # Calculate reward
        reward = self._calculate_reward()
        return reward
    
    def _get_node_type(self, component_type: ComponentType) -> str:
        """Get node type from component type."""
        if 'HIT-HY' in component_type.value:
            return 'anchor'
        elif 'rod' in component_type.value:
            return 'rod'
        elif 'bracket' in component_type.value:
            return 'bracket'
        elif 'C41' in component_type.value:
            return 'channel'
        else:
            return 'component'
    
    def _calculate_load_transfer(self, source_id: str, target_id: str) -> float:
        """Calculate load transfer between connected components."""
        # Simplified load calculation
        source_node = self.current_state.nodes[source_id]
        target_node = self.current_state.nodes[target_id]
        
        if source_node.node_type == 'utility':
            return source_node.properties.get('load', 0.0)
        else:
            return 1.0  # Default load transfer
    
    def _update_support_status(self):
        """Update which utilities are supported."""
        load_paths = self.current_state.get_load_paths()
        supported_utilities = set()
        
        for path in load_paths:
            if path[0] in self.current_state.nodes:
                supported_utilities.add(path[0])
        
        # Update node properties
        for node_id, node in self.current_state.nodes.items():
            if node.node_type == 'utility':
                node.properties['is_supported'] = 1.0 if node_id in supported_utilities else 0.0
    
    def _calculate_reward(self) -> float:
        """Calculate reward for current state."""
        reward = 0.0
        
        # Structural stability reward
        unsupported_count = len(self.current_state.get_unsupported_utilities())
        stability_reward = -unsupported_count * self.reward_weights['structural_stability']
        reward += stability_reward
        
        # Material efficiency reward
        component_count = len(self.current_state.nodes) - 1  # Exclude ceiling
        efficiency_reward = -component_count * self.reward_weights['material_efficiency']
        reward += efficiency_reward
        
        # Cost optimization reward
        total_cost = sum(
            self.catalog.get_properties(node.component_type).cost
            for node in self.current_state.nodes.values()
            if node.component_type
        )
        cost_reward = -total_cost * self.reward_weights['cost_optimization']
        reward += cost_reward
        
        # Trapezoidal structure bonus
        trapezoidal_reward = self._calculate_trapezoidal_reward()
        reward += trapezoidal_reward * self.reward_weights['trapezoidal_bonus']
        
        return reward
    
    def _calculate_trapezoidal_reward(self) -> float:
        """Calculate reward for trapezoidal structure pattern."""
        # Look for pattern: 2 vertical rods + 6 horizontal channels
        vertical_rods = [node for node in self.current_state.nodes.values() 
                        if node.node_type == 'rod']
        horizontal_channels = [node for node in self.current_state.nodes.values() 
                             if node.node_type == 'channel']
        
        if len(vertical_rods) == 2 and len(horizontal_channels) == 6:
            return 1.0  # Perfect trapezoidal structure
        elif len(vertical_rods) == 2 and len(horizontal_channels) >= 4:
            return 0.5  # Partial trapezoidal structure
        else:
            return 0.0
    
    def get_state_tensor(self) -> torch.Tensor:
        """Convert graph state to tensor for neural networks."""
        # This would be implemented with proper graph neural network preprocessing
        # For now, return a simple feature vector
        num_nodes = len(self.current_state.nodes)
        num_edges = len(self.current_state.edges)
        
        # Simple state representation
        state_features = np.array([
            num_nodes,
            num_edges,
            len(self.current_state.get_unsupported_utilities()),
            len(self.current_state.get_load_paths())
        ])
        
        return torch.FloatTensor(state_features)

# Example usage
if __name__ == "__main__":
    # Create environment
    env = GraphMEPEnvironment()
    
    # Define utilities
    utilities = [
        {
            'type': 'HVAC_DUCT',
            'position': (1000.0, 2000.0),  # 1m from left, 2m from ceiling
            'load': 2.5,
            'dimensions': (600, 300)  # 600mm wide, 300mm high
        }
    ]
    
    # Reset environment
    state = env.reset(utilities)
    print(f"Initial state: {len(state.nodes)} nodes, {len(state.edges)} edges")
    
    # Get valid actions
    valid_actions = env.action_space.get_valid_actions(state)
    print(f"Valid actions: {len(valid_actions)}")
    
    # Execute a few actions
    for i in range(3):
        if valid_actions:
            action = valid_actions[i % len(valid_actions)]
            next_state, reward, done, info = env.step(action)
            print(f"Step {i+1}: Reward={reward:.2f}, Nodes={len(next_state.nodes)}, Edges={len(next_state.edges)}")
            
            if done:
                break
