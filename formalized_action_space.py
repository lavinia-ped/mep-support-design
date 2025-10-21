"""
Formalized Action Space for MEP Support Assembly Design.
Implements a mathematically rigorous action space definition aligned with the mathematical formulation.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union, Set
from dataclasses import dataclass
from enum import Enum
import itertools
from components import ComponentCatalog, ComponentType

@dataclass
class ActionSpaceDefinition:
    """Formal definition of the action space components."""
    
    # Component catalog
    component_catalog: ComponentCatalog
    
    # Grid dimensions
    grid_width: int
    grid_height: int
    
    # Discrete orientation set
    orientations: List[int]  # Degrees: [0, 45, 90, 135, 180, 225, 270, 315]
    
    # Anchor types for ceiling attachment
    anchor_types: List[ComponentType]
    
    # Action space cardinality
    total_actions: int
    
    # Action space dimensions
    n_components: int
    n_positions: int
    n_orientations: int
    n_anchors: int

class FormalizedActionSpace:
    """
    Formalized Action Space for MEP Support Assembly Design.
    
    The action space A is defined as:
    A = C × P × O × H
    
    Where:
    - C: Component catalog (discrete set of component types)
    - P: Position space (2D grid coordinates)
    - O: Orientation space (discrete angles)
    - H: Anchor space (ceiling attachment types)
    
    Each action a ∈ A is a tuple:
    a = (c_i, p_j, o_k, h_l)
    
    Where:
    - c_i ∈ C: Component type from catalog
    - p_j ∈ P: Position (x_j, y_j) in 2D grid
    - o_k ∈ O: Orientation angle in degrees
    - h_l ∈ H: Ceiling anchor type
    """
    
    def __init__(self, 
                 catalog: ComponentCatalog, 
                 grid_size: Tuple[int, int] = (10, 10),
                 orientations: Optional[List[int]] = None,
                 anchor_types: Optional[List[ComponentType]] = None):
        """
        Initialize the formalized action space.
        
        Args:
            catalog: Component catalog containing available components
            grid_size: (width, height) of the 2D grid
            orientations: List of discrete orientations in degrees
            anchor_types: List of available anchor types for ceiling attachment
        """
        self.catalog = catalog
        self.grid_width, self.grid_height = grid_size
        
        # Default orientations (8 discrete angles)
        self.orientations = orientations or [0, 45, 90, 135, 180, 225, 270, 315]
        
        # Default anchor types (ceiling attachment)
        self.anchor_types = anchor_types or [
            ComponentType.HIT_HY_70,
            ComponentType.HIT_HY_110,
            ComponentType.HIT_HY_150
        ]
        
        # Get all component types from catalog
        self.component_types = catalog.get_all_components()
        
        # Calculate action space dimensions
        self.n_components = len(self.component_types)
        self.n_positions = self.grid_width * self.grid_height
        self.n_orientations = len(self.orientations)
        self.n_anchors = len(self.anchor_types)
        
        # Total action space size
        self.total_actions = self.n_components * self.n_positions * self.n_orientations * self.n_anchors
        
        # Build action mappings
        self._build_action_mappings()
        
        # Create action space definition
        self.definition = ActionSpaceDefinition(
            component_catalog=catalog,
            grid_width=self.grid_width,
            grid_height=self.grid_height,
            orientations=self.orientations,
            anchor_types=self.anchor_types,
            total_actions=self.total_actions,
            n_components=self.n_components,
            n_positions=self.n_positions,
            n_orientations=self.n_orientations,
            n_anchors=self.n_anchors
        )
    
    def _build_action_mappings(self):
        """Build bijective mappings between action indices and action parameters."""
        self.action_to_params = {}
        self.params_to_action = {}
        
        action_idx = 0
        
        # Generate all valid action combinations
        for component_type in self.component_types:
            for x in range(self.grid_width):
                for y in range(self.grid_height):
                    for orientation in self.orientations:
                        for anchor_type in self.anchor_types:
                            # Check compatibility
                            if self.catalog.is_compatible(component_type, anchor_type):
                                params = (component_type, (x, y), orientation, anchor_type)
                                self.action_to_params[action_idx] = params
                                self.params_to_action[params] = action_idx
                                action_idx += 1
        
        # Update total actions to reflect actual valid combinations
        self.total_actions = action_idx
    
    def get_action_params(self, action_idx: int) -> Tuple[ComponentType, Tuple[int, int], int, ComponentType]:
        """
        Convert action index to action parameters.
        
        Args:
            action_idx: Action index in [0, total_actions)
            
        Returns:
            Tuple of (component_type, position, orientation, anchor_type)
        """
        if not 0 <= action_idx < self.total_actions:
            raise ValueError(f"Action index {action_idx} out of range [0, {self.total_actions})")
        
        return self.action_to_params[action_idx]
    
    def get_action_index(self, 
                        component_type: ComponentType, 
                        position: Tuple[int, int], 
                        orientation: int, 
                        anchor_type: ComponentType) -> int:
        """
        Convert action parameters to action index.
        
        Args:
            component_type: Component type from catalog
            position: (x, y) position in grid
            orientation: Orientation angle in degrees
            anchor_type: Anchor type for ceiling attachment
            
        Returns:
            Action index
        """
        params = (component_type, position, orientation, anchor_type)
        
        if params not in self.params_to_action:
            raise ValueError(f"Invalid action parameters: {params}")
        
        return self.params_to_action[params]
    
    def is_valid_action(self, 
                       component_type: ComponentType, 
                       position: Tuple[int, int], 
                       orientation: int, 
                       anchor_type: ComponentType) -> bool:
        """
        Check if action parameters are valid.
        
        Args:
            component_type: Component type
            position: Grid position
            orientation: Orientation angle
            anchor_type: Anchor type
            
        Returns:
            True if action is valid
        """
        # Check if parameters exist in mapping
        params = (component_type, position, orientation, anchor_type)
        return params in self.params_to_action
    
    def get_valid_actions(self, 
                         state: np.ndarray, 
                         placed_components: List[Dict]) -> List[int]:
        """
        Get list of valid actions given current state (action masking).
        
        Args:
            state: Current state as multi-channel occupancy grid
            placed_components: List of already placed components
            
        Returns:
            List of valid action indices
        """
        valid_actions = []
        
        for action_idx in range(self.total_actions):
            component_type, position, orientation, anchor_type = self.get_action_params(action_idx)
            
            if self._is_action_valid(state, placed_components, component_type, position, orientation, anchor_type):
                valid_actions.append(action_idx)
        
        return valid_actions
    
    def _is_action_valid(self, 
                        state: np.ndarray, 
                        placed_components: List[Dict],
                        component_type: ComponentType, 
                        position: Tuple[int, int], 
                        orientation: int, 
                        anchor_type: ComponentType) -> bool:
        """
        Check if a specific action is valid given current state.
        
        Args:
            state: Current state
            placed_components: Already placed components
            component_type: Component type
            position: Position
            orientation: Orientation
            anchor_type: Anchor type
            
        Returns:
            True if action is valid
        """
        x, y = position
        
        # Check grid bounds
        if not (0 <= x < self.grid_width and 0 <= y < self.grid_height):
            return False
        
        # Check ceiling attachment constraint (must attach to ceiling)
        if y != self.grid_height - 1:
            return False
        
        # Check component footprint
        footprint = self._get_component_footprint(component_type, position, orientation)
        for fx, fy in footprint:
            if not (0 <= fx < self.grid_width and 0 <= fy < self.grid_height):
                return False
        
        # Check for overlaps with existing components
        for component in placed_components:
            existing_footprint = self._get_component_footprint(
                component['component_type'], 
                component['position'], 
                component['orientation']
            )
            if any(pos in existing_footprint for pos in footprint):
                return False
        
        # Check clearance constraints
        if not self._check_clearance_constraints(position, placed_components):
            return False
        
        return True
    
    def _get_component_footprint(self, 
                               component_type: ComponentType, 
                               position: Tuple[int, int], 
                               orientation: int) -> List[Tuple[int, int]]:
        """
        Get the grid cells occupied by a component.
        
        Args:
            component_type: Component type
            position: Position (x, y)
            orientation: Orientation angle
            
        Returns:
            List of (x, y) coordinates occupied by component
        """
        x, y = position
        footprint = []
        
        # Get component properties
        component_props = self.catalog.get_properties(component_type)
        cell_size = 100.0  # mm per grid cell
        
        # Calculate dimensions in grid cells
        length_cells = max(1, int(component_props.length / cell_size))
        width_cells = max(1, int(component_props.width / cell_size))
        
        # Generate footprint based on orientation
        if orientation == 0:  # Horizontal
            for dx in range(length_cells):
                footprint.append((x + dx, y))
        elif orientation == 90:  # Vertical
            for dy in range(length_cells):
                footprint.append((x, y - dy))
        elif orientation == 45:  # Diagonal
            for i in range(length_cells):
                footprint.append((x + i, y - i))
        elif orientation == 135:  # Diagonal
            for i in range(length_cells):
                footprint.append((x - i, y - i))
        elif orientation == 180:  # Horizontal reverse
            for dx in range(length_cells):
                footprint.append((x - dx, y))
        elif orientation == 270:  # Vertical reverse
            for dy in range(length_cells):
                footprint.append((x, y + dy))
        elif orientation == 225:  # Diagonal reverse
            for i in range(length_cells):
                footprint.append((x - i, y + i))
        elif orientation == 315:  # Diagonal reverse
            for i in range(length_cells):
                footprint.append((x + i, y + i))
        
        return footprint
    
    def _check_clearance_constraints(self, 
                                   position: Tuple[int, int], 
                                   placed_components: List[Dict]) -> bool:
        """
        Check clearance constraints for component placement.
        
        Args:
            position: Position to check
            placed_components: Already placed components
            
        Returns:
            True if clearance constraints are satisfied
        """
        x, y = position
        min_clearance = 50.0  # mm
        cell_size = 100.0  # mm per cell
        min_clearance_cells = min_clearance / cell_size
        
        # Check clearance from existing components
        for component in placed_components:
            comp_x, comp_y = component['position']
            distance = np.sqrt((x - comp_x)**2 + (y - comp_y)**2)
            
            if distance < min_clearance_cells:
                return False
        
        return True
    
    def get_action_space_info(self) -> Dict[str, Any]:
        """
        Get comprehensive information about the action space.
        
        Returns:
            Dictionary containing action space information
        """
        return {
            'total_actions': self.total_actions,
            'grid_size': (self.grid_width, self.grid_height),
            'n_components': self.n_components,
            'n_positions': self.n_positions,
            'n_orientations': self.n_orientations,
            'n_anchors': self.n_anchors,
            'orientations': self.orientations,
            'anchor_types': [anchor.value for anchor in self.anchor_types],
            'component_types': [comp.value for comp in self.component_types],
            'action_space_dimensions': {
                'C': self.n_components,
                'P': self.n_positions,
                'O': self.n_orientations,
                'H': self.n_anchors
            }
        }
    
    def sample_action(self) -> int:
        """
        Sample a random valid action.
        
        Returns:
            Random action index
        """
        return np.random.randint(0, self.total_actions)
    
    def sample_valid_action(self, 
                           state: np.ndarray, 
                           placed_components: List[Dict]) -> int:
        """
        Sample a random valid action given current state.
        
        Args:
            state: Current state
            placed_components: Already placed components
            
        Returns:
            Random valid action index
        """
        valid_actions = self.get_valid_actions(state, placed_components)
        
        if not valid_actions:
            raise ValueError("No valid actions available")
        
        return np.random.choice(valid_actions)
    
    def get_action_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the action space.
        
        Returns:
            Dictionary containing action space statistics
        """
        # Calculate action distribution by component type
        component_counts = {}
        for action_idx in range(self.total_actions):
            component_type, _, _, _ = self.get_action_params(action_idx)
            component_counts[component_type.value] = component_counts.get(component_type.value, 0) + 1
        
        # Calculate action distribution by orientation
        orientation_counts = {}
        for action_idx in range(self.total_actions):
            _, _, orientation, _ = self.get_action_params(action_idx)
            orientation_counts[orientation] = orientation_counts.get(orientation, 0) + 1
        
        return {
            'total_actions': self.total_actions,
            'component_distribution': component_counts,
            'orientation_distribution': orientation_counts,
            'actions_per_component': {k: v for k, v in component_counts.items()},
            'actions_per_orientation': orientation_counts
        }
    
    def __len__(self) -> int:
        """Return the total number of actions."""
        return self.total_actions
    
    def __repr__(self) -> str:
        """String representation of the action space."""
        return (f"FormalizedActionSpace("
                f"grid_size=({self.grid_width}, {self.grid_height}), "
                f"total_actions={self.total_actions}, "
                f"n_components={self.n_components}, "
                f"n_orientations={self.n_orientations}, "
                f"n_anchors={self.n_anchors})")

# Example usage and testing
if __name__ == "__main__":
    from components import ComponentCatalog
    
    # Create component catalog
    catalog = ComponentCatalog()
    
    # Create formalized action space
    action_space = FormalizedActionSpace(
        catalog=catalog,
        grid_size=(10, 10),
        orientations=[0, 45, 90, 135, 180, 225, 270, 315],
        anchor_types=[ComponentType.HIT_HY_70, ComponentType.HIT_HY_110, ComponentType.HIT_HY_150]
    )
    
    print("Formalized Action Space")
    print("=" * 50)
    print(f"Total actions: {action_space.total_actions}")
    print(f"Grid size: {action_space.grid_width} x {action_space.grid_height}")
    print(f"Components: {action_space.n_components}")
    print(f"Positions: {action_space.n_positions}")
    print(f"Orientations: {action_space.n_orientations}")
    print(f"Anchors: {action_space.n_anchors}")
    print()
    
    # Get action space info
    info = action_space.get_action_space_info()
    print("Action Space Information:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    print()
    
    # Sample some actions
    print("Sample Actions:")
    for i in range(5):
        action_idx = action_space.sample_action()
        component_type, position, orientation, anchor_type = action_space.get_action_params(action_idx)
        print(f"  Action {action_idx}: {component_type.value} at {position}, orientation {orientation}°, anchor {anchor_type.value}")
    print()
    
    # Get statistics
    stats = action_space.get_action_statistics()
    print("Action Statistics:")
    print(f"  Total actions: {stats['total_actions']}")
    print(f"  Component distribution: {stats['component_distribution']}")
    print(f"  Orientation distribution: {stats['orientation_distribution']}")
