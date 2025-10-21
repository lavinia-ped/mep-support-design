"""
Component catalog representation for Hilti Modular Support System.
Defines discrete action space and component properties.
"""

from enum import Enum
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np

class ComponentType(Enum):
    """Discrete component types from Hilti catalog."""
    # Channels
    C41_300 = "C41-300"      # 300mm channel
    C41_600 = "C41-600"      # 600mm channel  
    C41_1200 = "C41-1200"    # 1200mm channel
    C41_PLUS_300 = "C41-Plus-300"
    C41_PLUS_600 = "C41-Plus-600"
    C41_PLUS_1200 = "C41-Plus-1200"
    
    # Brackets/Connectors
    BRACKET_45 = "bracket-45°"
    BRACKET_90 = "bracket-90°"
    BRACKET_135 = "bracket-135°"
    BRACKET_ADJUSTABLE = "bracket-adjustable"
    
    # Anchors
    HIT_HY_70 = "HIT-HY-70"
    HIT_HY_110 = "HIT-HY-110"
    HIT_HY_150 = "HIT-HY-150"
    
    # Fasteners
    THREADED_ROD_M8 = "rod-M8"
    THREADED_ROD_M10 = "rod-M10"
    THREADED_ROD_M12 = "rod-M12"

@dataclass
class ComponentProperties:
    """Physical properties of each component type."""
    length: float = 0.0           # Length in mm
    width: float = 0.0            # Width in mm
    height: float = 0.0           # Height in mm
    load_capacity: float = 0.0    # Load capacity in kN
    cost: float = 0.0             # Cost in USD
    weight: float = 0.0           # Weight in kg
    material: str = "steel"       # Material type

class ComponentCatalog:
    """Manages the Hilti component catalog with properties and constraints."""
    
    def __init__(self):
        self._properties = self._initialize_properties()
        self._compatibility_matrix = self._initialize_compatibility()
    
    def _initialize_properties(self) -> Dict[ComponentType, ComponentProperties]:
        """Initialize component properties based on Hilti specifications."""
        properties = {}
        
        # Channel properties (C41 series)
        properties[ComponentType.C41_300] = ComponentProperties(
            length=300, width=41, height=21, load_capacity=2.5, cost=12.50, weight=1.2
        )
        properties[ComponentType.C41_600] = ComponentProperties(
            length=600, width=41, height=21, load_capacity=2.5, cost=18.75, weight=2.4
        )
        properties[ComponentType.C41_1200] = ComponentProperties(
            length=1200, width=41, height=21, load_capacity=2.5, cost=31.25, weight=4.8
        )
        
        # C41-Plus series (higher capacity)
        properties[ComponentType.C41_PLUS_300] = ComponentProperties(
            length=300, width=41, height=21, load_capacity=3.5, cost=15.00, weight=1.4
        )
        properties[ComponentType.C41_PLUS_600] = ComponentProperties(
            length=600, width=41, height=21, load_capacity=3.5, cost=22.50, weight=2.8
        )
        properties[ComponentType.C41_PLUS_1200] = ComponentProperties(
            length=1200, width=41, height=21, load_capacity=3.5, cost=37.50, weight=5.6
        )
        
        # Bracket properties
        properties[ComponentType.BRACKET_45] = ComponentProperties(
            length=100, width=50, height=30, load_capacity=1.8, cost=8.50, weight=0.3
        )
        properties[ComponentType.BRACKET_90] = ComponentProperties(
            length=100, width=50, height=30, load_capacity=2.2, cost=9.25, weight=0.35
        )
        properties[ComponentType.BRACKET_135] = ComponentProperties(
            length=100, width=50, height=30, load_capacity=1.5, cost=8.00, weight=0.28
        )
        properties[ComponentType.BRACKET_ADJUSTABLE] = ComponentProperties(
            length=150, width=60, height=40, load_capacity=2.8, cost=15.50, weight=0.6
        )
        
        # Anchor properties (pullout strength)
        properties[ComponentType.HIT_HY_70] = ComponentProperties(
            length=70, width=12, height=12, load_capacity=8.5, cost=3.25, weight=0.05
        )
        properties[ComponentType.HIT_HY_110] = ComponentProperties(
            length=110, width=12, height=12, load_capacity=12.0, cost=4.75, weight=0.08
        )
        properties[ComponentType.HIT_HY_150] = ComponentProperties(
            length=150, width=12, height=12, load_capacity=16.5, cost=6.50, weight=0.12
        )
        
        # Threaded rod properties
        properties[ComponentType.THREADED_ROD_M8] = ComponentProperties(
            length=1000, width=8, height=8, load_capacity=6.0, cost=2.50, weight=0.4
        )
        properties[ComponentType.THREADED_ROD_M10] = ComponentProperties(
            length=1000, width=10, height=10, load_capacity=9.5, cost=3.75, weight=0.6
        )
        properties[ComponentType.THREADED_ROD_M12] = ComponentProperties(
            length=1000, width=12, height=12, load_capacity=13.5, cost=5.25, weight=0.9
        )
        
        return properties
    
    def _initialize_compatibility(self) -> Dict[ComponentType, List[ComponentType]]:
        """Define which components can connect to each other."""
        compatibility = {}
        
        # Channels can connect to brackets and other channels
        channels = [ComponentType.C41_300, ComponentType.C41_600, ComponentType.C41_1200,
                   ComponentType.C41_PLUS_300, ComponentType.C41_PLUS_600, ComponentType.C41_PLUS_1200]
        
        brackets = [ComponentType.BRACKET_45, ComponentType.BRACKET_90, ComponentType.BRACKET_135,
                   ComponentType.BRACKET_ADJUSTABLE]
        
        anchors = [ComponentType.HIT_HY_70, ComponentType.HIT_HY_110, ComponentType.HIT_HY_150]
        
        rods = [ComponentType.THREADED_ROD_M8, ComponentType.THREADED_ROD_M10, ComponentType.THREADED_ROD_M12]
        
        # Channels are compatible with all brackets and can connect to other channels
        for channel in channels:
            compatibility[channel] = brackets + channels
        
        # Brackets are compatible with channels and anchors
        for bracket in brackets:
            compatibility[bracket] = channels + anchors + rods
        
        # Anchors are compatible with brackets and rods
        for anchor in anchors:
            compatibility[anchor] = brackets + rods
        
        # Rods are compatible with brackets and anchors
        for rod in rods:
            compatibility[rod] = brackets + anchors
        
        return compatibility
    
    def get_properties(self, component_type: ComponentType) -> ComponentProperties:
        """Get properties for a specific component type."""
        return self._properties[component_type]
    
    def get_compatible_components(self, component_type: ComponentType) -> List[ComponentType]:
        """Get list of components that can connect to the given component."""
        return self._compatibility_matrix[component_type]
    
    def is_compatible(self, comp1: ComponentType, comp2: ComponentType) -> bool:
        """Check if two components are compatible for connection."""
        return comp2 in self._compatibility_matrix[comp1]
    
    def get_all_components(self) -> List[ComponentType]:
        """Get all available component types."""
        return list(ComponentType)

class ActionSpace:
    """Represents the discrete action space for component placement."""
    
    def __init__(self, catalog: ComponentCatalog, grid_size: Tuple[int, int] = (50, 50)):
        self.catalog = catalog
        self.grid_size = grid_size
        self.max_x, self.max_y = grid_size
        
        # Discrete orientations (in degrees)
        self.orientations = [0, 45, 90, 135, 180, 225, 270, 315]
        
        # Build action mapping
        self._build_action_mapping()
    
    def _build_action_mapping(self):
        """Build mapping from action indices to (component_type, position, orientation, anchor_type)."""
        self.action_to_params = {}
        self.params_to_action = {}
        
        action_idx = 0
        
        for component_type in self.catalog.get_all_components():
            for x in range(self.max_x):
                for y in range(self.max_y):
                    for orientation in self.orientations:
                        # For each component, try different anchor types
                        anchor_types = [ComponentType.HIT_HY_70, ComponentType.HIT_HY_110, ComponentType.HIT_HY_150]
                        
                        for anchor_type in anchor_types:
                            if self.catalog.is_compatible(component_type, anchor_type):
                                params = (component_type, (x, y), orientation, anchor_type)
                                self.action_to_params[action_idx] = params
                                self.params_to_action[params] = action_idx
                                action_idx += 1
        
        self.n_actions = action_idx
    
    def get_action_params(self, action: int) -> Tuple[ComponentType, Tuple[int, int], int, ComponentType]:
        """Convert action index to component parameters."""
        return self.action_to_params[action]
    
    def get_action_index(self, component_type: ComponentType, position: Tuple[int, int], 
                        orientation: int, anchor_type: ComponentType) -> int:
        """Convert component parameters to action index."""
        return self.params_to_action[(component_type, position, orientation, anchor_type)]
    
    def get_valid_actions(self, state) -> List[int]:
        """Get list of valid actions given current state (action masking)."""
        valid_actions = []
        
        for action in range(self.n_actions):
            component_type, position, orientation, anchor_type = self.get_action_params(action)
            
            if self._is_valid_placement(state, component_type, position, orientation, anchor_type):
                valid_actions.append(action)
        
        return valid_actions
    
    def _is_valid_placement(self, state, component_type: ComponentType, position: Tuple[int, int], 
                           orientation: int, anchor_type: ComponentType) -> bool:
        """Check if component placement is valid given current state."""
        x, y = position
        
        # Check bounds
        if x < 0 or x >= self.max_x or y < 0 or y >= self.max_y:
            return False
        
        # Check for geometric conflicts with existing components
        if self._has_geometric_conflict(state, component_type, position, orientation):
            return False
        
        # Check clearance requirements
        if not self._meets_clearance_requirements(state, component_type, position, orientation):
            return False
        
        # Check span requirements
        if not self._meets_span_requirements(state, component_type, position, orientation):
            return False
        
        return True
    
    def _has_geometric_conflict(self, state, component_type: ComponentType, position: Tuple[int, int], 
                               orientation: int) -> bool:
        """Check for geometric conflicts with existing components."""
        # This would check against the current state's placed components
        # For now, simplified implementation
        return False
    
    def _meets_clearance_requirements(self, state, component_type: ComponentType, position: Tuple[int, int], 
                                     orientation: int) -> bool:
        """Check if placement meets clearance requirements from utilities."""
        # Minimum clearance requirements
        min_clearance = 50  # mm
        
        # This would check against utilities in the state
        # For now, simplified implementation
        return True
    
    def _meets_span_requirements(self, state, component_type: ComponentType, position: Tuple[int, int], 
                                orientation: int) -> bool:
        """Check if placement meets maximum span requirements."""
        # Maximum unbraced span requirements
        max_span = 1200  # mm
        
        # This would check span distances in the state
        # For now, simplified implementation
        return True

# Example usage
if __name__ == "__main__":
    catalog = ComponentCatalog()
    action_space = ActionSpace(catalog, grid_size=(20, 20))
    
    print(f"Total number of actions: {action_space.n_actions}")
    print(f"Available components: {len(catalog.get_all_components())}")
    
    # Example action
    action = 1000
    component_type, position, orientation, anchor_type = action_space.get_action_params(action)
    print(f"Action {action}: {component_type.value} at {position}, orientation {orientation}°, anchor {anchor_type.value}")


