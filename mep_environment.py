"""
MEP Environment for Reinforcement Learning.
Implements the 2D ceiling-mounted MEP support assembly design environment with trapezoidal reward system.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
from enum import Enum
import math
from components import ComponentCatalog, ActionSpace, ComponentType
from formalized_action_space import FormalizedActionSpace

class UtilityType(Enum):
    """Types of MEP utilities."""
    HVAC_DUCT = "hvac_duct"
    ELECTRICAL_CONDUIT = "electrical_conduit"
    PLUMBING_PIPE = "plumbing_pipe"
    FIRE_SPRINKLER = "fire_sprinkler"
    DATA_CABLE = "data_cable"

@dataclass
class Utility:
    """Represents a MEP utility in the 2D grid."""
    utility_id: str
    utility_type: UtilityType
    position: Tuple[int, int]  # (x, y) grid coordinates
    dimensions: Tuple[int, int]  # (width, height) in grid cells
    load: float  # Load in kN
    clearance_required: float  # Required clearance in mm

class MEPEnvironment:
    """2D MEP Support Assembly Design Environment with Trapezoidal Reward System."""
    
    def __init__(self, grid_size: Tuple[int, int] = (10, 10), cell_size: float = 100.0):
        """
        Initialize the MEP environment.
        
        Args:
            grid_size: (width, height) of the 2D grid
            cell_size: Size of each grid cell in mm
        """
        self.grid_width, self.grid_height = grid_size
        self.cell_size = cell_size
        self.num_channels = 5  # Multi-channel state representation
        
        # Initialize component catalog and formalized action space
        self.catalog = ComponentCatalog()
        self.action_space = FormalizedActionSpace(
            catalog=self.catalog,
            grid_size=grid_size,
            orientations=[0, 45, 90, 135, 180, 225, 270, 315],
            anchor_types=[ComponentType.HIT_HY_70, ComponentType.HIT_HY_110, ComponentType.HIT_HY_150]
        )
        
        # Environment state
        self.current_step = 0
        self.max_steps = 50
        self.utilities = []
        self.placed_components = []
        self.component_graph = {}
        
        # Trapezoidal reward parameters
        self.trapezoid_params = {
            'lambda_vert': 3.0,
            'lambda_horiz': 2.0,
            'lambda_geometry': 1.0,
            'alpha_span': 2.0,
            'alpha_symmetry': 1.0,
            'alpha_clearance': 1.0
        }
        
        # Constraint parameters
        self.constraints = {
            'min_safety_factor': 1.5,
            'min_clearance': 50.0,  # mm
            'max_span_length': 1200.0,  # mm
            'ceiling_load_capacity': 10.0  # kN per anchor
        }
        
    def reset(self, utilities: List[Utility]) -> np.ndarray:
        """
        Reset the environment with given utilities.
        
        Args:
            utilities: List of utilities to place in the environment
            
        Returns:
            Initial state as multi-channel occupancy grid
        """
        self.current_step = 0
        self.utilities = utilities.copy()
        self.placed_components = []
        self.component_graph = {}
        
        return self._get_state()
    
    def step(self, action: Union[int, Tuple[int, int, int, int]]) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute an action in the environment.
        
        Args:
            action: Either action index (int) or action parameters (component_type, position_x, position_y, orientation, anchor_type)
            
        Returns:
            (next_state, reward, done, info)
        """
        if self.current_step >= self.max_steps:
            return self._get_state(), 0.0, True, {'reason': 'max_steps'}
        
        # Parse action (handle both index and parameters)
        if isinstance(action, int):
            # Action is an index, convert to parameters
            component_type, (pos_x, pos_y), orientation, anchor_type = self.action_space.get_action_params(action)
        else:
            # Action is parameters tuple
            component_type, pos_x, pos_y, orientation, anchor_type = action
        
        # Check if action is valid using formalized action space
        if not self.action_space.is_valid_action(component_type, (pos_x, pos_y), orientation, anchor_type):
            return self._get_state(), -1.0, False, {'reason': 'invalid_action'}
        
        # Place component
        component_info = {
            'component_type': component_type,
            'position': (pos_x, pos_y),
            'orientation': orientation,
            'anchor_type': anchor_type,
            'step': self.current_step
        }
        
        self.placed_components.append(component_info)
        self._update_component_graph(component_info)
        
        # Calculate reward
        reward = self._calculate_reward((component_type, pos_x, pos_y, orientation, anchor_type))
        
        # Check if episode is done
        done = self._is_episode_done()
        
        self.current_step += 1
        
        info = {
            'component_placed': component_info,
            'total_components': len(self.placed_components),
            'utilities_supported': self._count_supported_utilities()
        }
        
        return self._get_state(), reward, done, info
    
    def get_valid_actions(self) -> List[int]:
        """
        Get list of valid actions given current state.
        
        Returns:
            List of valid action indices
        """
        return self.action_space.get_valid_actions(self._get_state(), self.placed_components)
    
    def get_action_space_info(self) -> Dict[str, Any]:
        """
        Get comprehensive information about the action space.
        
        Returns:
            Dictionary containing action space information
        """
        return self.action_space.get_action_space_info()
    
    def _get_state(self) -> np.ndarray:
        """Get current state as multi-channel occupancy grid."""
        state = np.zeros((self.num_channels, self.grid_height, self.grid_width))
        
        # Channel 1: Utility locations
        for utility in self.utilities:
            x, y = utility.position
            w, h = utility.dimensions
            for dx in range(w):
                for dy in range(h):
                    if 0 <= x + dx < self.grid_width and 0 <= y + dy < self.grid_height:
                        state[0, y + dy, x + dx] = 1.0
        
        # Channel 2: Placed support components
        for component in self.placed_components:
            x, y = component['position']
            component_type = component['component_type']
            footprint = self._get_component_footprint(component_type, (x, y), component['orientation'])
            
            for fx, fy in footprint:
                if 0 <= fx < self.grid_width and 0 <= fy < self.grid_height:
                    state[1, fy, fx] = 1.0
        
        # Channel 3: Load distribution
        for utility in self.utilities:
            x, y = utility.position
            w, h = utility.dimensions
            load_per_cell = utility.load / (w * h)
            for dx in range(w):
                for dy in range(h):
                    if 0 <= x + dx < self.grid_width and 0 <= y + dy < self.grid_height:
                        state[2, y + dy, x + dx] = load_per_cell
        
        # Channel 4: Constraint violations
        state[3] = self._get_constraint_violations()
        
        # Channel 5: Support coverage
        state[4] = self._get_support_coverage()
        
        return state
    
    def _is_valid_action(self, action: Tuple[int, int, int, int, int]) -> bool:
        """Check if action is valid."""
        component_type, pos_x, pos_y, orientation, anchor_type = action
        
        # Check grid bounds
        if not (0 <= pos_x < self.grid_width and 0 <= pos_y < self.grid_height):
            return False
        
        # Check ceiling attachment constraint
        if pos_y != self.grid_height - 1:  # Must attach to ceiling (top row)
            return False
        
        # Check component footprint
        footprint = self._get_component_footprint(component_type, (pos_x, pos_y), orientation)
        for fx, fy in footprint:
            if not (0 <= fx < self.grid_width and 0 <= fy < self.grid_height):
                return False
        
        # Check for overlaps with existing components
        for component in self.placed_components:
            existing_footprint = self._get_component_footprint(
                component['component_type'], 
                component['position'], 
                component['orientation']
            )
            if any(pos in existing_footprint for pos in footprint):
                return False
        
        return True
    
    def _get_component_footprint(self, component_type: int, position: Tuple[int, int], orientation: int) -> List[Tuple[int, int]]:
        """Get the grid cells occupied by a component."""
        x, y = position
        footprint = []
        
        # Get component dimensions from catalog
        component_props = self.catalog.get_properties(ComponentType(component_type))
        length_cells = int(component_props.length / self.cell_size)
        width_cells = int(component_props.width / self.cell_size)
        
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
        
        return footprint
    
    def _calculate_reward(self, action: Tuple[int, int, int, int, int]) -> float:
        """Calculate reward for the action."""
        # Base reward components
        feasibility_reward = self._calculate_feasibility_reward()
        stability_reward = self._calculate_stability_reward()
        cost_reward = self._calculate_cost_reward(action)
        trapezoid_reward = self._calculate_trapezoid_reward()
        
        # Weighted combination
        total_reward = (
            0.25 * feasibility_reward +
            0.20 * stability_reward +
            0.15 * cost_reward +
            0.15 * trapezoid_reward +
            0.25 * self._calculate_progress_reward()
        )
        
        return total_reward
    
    def _calculate_trapezoid_reward(self) -> float:
        """Calculate trapezoidal structure reward."""
        vertical_reward = self._calculate_vertical_reward()
        horizontal_reward = self._calculate_horizontal_reward()
        geometry_reward = self._calculate_geometry_reward()
        
        trapezoid_reward = (
            self.trapezoid_params['lambda_vert'] * vertical_reward +
            self.trapezoid_params['lambda_horiz'] * horizontal_reward +
            self.trapezoid_params['lambda_geometry'] * geometry_reward
        )
        
        return trapezoid_reward
    
    def _calculate_vertical_reward(self) -> float:
        """Calculate vertical support structure reward."""
        vertical_components = [c for c in self.placed_components if c['orientation'] == 90]
        
        if not vertical_components:
            return -2.0  # No vertical rods present
        
        # Check for optimal positions (near walls)
        optimal_positions = [1, self.grid_width - 2]  # x=1 and x=W-2
        vertical_positions = [c['position'][0] for c in vertical_components]
        
        if all(pos in optimal_positions for pos in vertical_positions) and len(vertical_positions) == 2:
            return 5.0  # Optimal trapezoidal structure
        elif any(pos in optimal_positions for pos in vertical_positions):
            return 3.0  # Suboptimal but valid positions
        else:
            return 1.0  # Present but poorly positioned
    
    def _calculate_horizontal_reward(self) -> float:
        """Calculate horizontal channel structure reward."""
        horizontal_components = [c for c in self.placed_components if c['orientation'] == 0]
        
        if not horizontal_components:
            return -1.0  # No horizontal channels present
        
        # Check span coverage
        horizontal_positions = [c['position'][0] for c in horizontal_components]
        min_x, max_x = min(horizontal_positions), max(horizontal_positions)
        
        # Optimal span: x=2 to x=W-3
        optimal_min, optimal_max = 2, self.grid_width - 3
        
        if min_x == optimal_min and max_x == optimal_max:
            return 4.0  # Optimal horizontal span
        elif min_x >= optimal_min and max_x <= optimal_max:
            return 2.0  # Partial utility area coverage
        else:
            return 1.0  # Present but misaligned
    
    def _calculate_geometry_reward(self) -> float:
        """Calculate geometric configuration reward."""
        span_efficiency = self._calculate_span_efficiency()
        symmetry_score = self._calculate_symmetry_score()
        clearance_score = self._calculate_clearance_score()
        
        geometry_reward = (
            self.trapezoid_params['alpha_span'] * span_efficiency +
            self.trapezoid_params['alpha_symmetry'] * symmetry_score +
            self.trapezoid_params['alpha_clearance'] * clearance_score
        )
        
        return geometry_reward
    
    def _calculate_span_efficiency(self) -> float:
        """Calculate span utilization efficiency."""
        if not self.utilities:
            return 0.0
        
        # Calculate utility coverage
        utility_coverage = 0
        total_utility_area = 0
        
        for utility in self.utilities:
            x, y = utility.position
            w, h = utility.dimensions
            utility_area = w * h
            total_utility_area += utility_area
            
            # Check if utility is covered by horizontal channels
            horizontal_components = [c for c in self.placed_components if c['orientation'] == 0]
            for component in horizontal_components:
                comp_x = component['position'][0]
                if x <= comp_x < x + w:
                    utility_coverage += utility_area
                    break
        
        if total_utility_area == 0:
            return 0.0
        
        coverage_ratio = utility_coverage / total_utility_area
        
        # Calculate channel span efficiency
        horizontal_components = [c for c in self.placed_components if c['orientation'] == 0]
        if not horizontal_components:
            return 0.0
        
        channel_positions = [c['position'][0] for c in horizontal_components]
        channel_span = max(channel_positions) - min(channel_positions) + 1
        available_span = self.grid_width - 2  # Excluding wall boundaries
        
        span_ratio = channel_span / available_span if available_span > 0 else 0
        
        return coverage_ratio * span_ratio
    
    def _calculate_symmetry_score(self) -> float:
        """Calculate symmetry of vertical support placement."""
        vertical_components = [c for c in self.placed_components if c['orientation'] == 90]
        
        if len(vertical_components) < 2:
            return 0.0
        
        vertical_positions = [c['position'][0] for c in vertical_components]
        left_distance = min(vertical_positions)
        right_distance = self.grid_width - 1 - max(vertical_positions)
        
        symmetry_score = 1.0 - abs(left_distance - right_distance) / self.grid_width
        return max(0.0, symmetry_score)
    
    def _calculate_clearance_score(self) -> float:
        """Calculate clearance compliance score."""
        if not self.placed_components:
            return 0.0
        
        total_clearance_score = 0.0
        
        for component in self.placed_components:
            x, y = component['position']
            component_type = component['component_type']
            
            # Calculate minimum clearance to other components
            min_clearance = float('inf')
            for other_component in self.placed_components:
                if other_component == component:
                    continue
                
                other_x, other_y = other_component['position']
                distance = math.sqrt((x - other_x)**2 + (y - other_y)**2) * self.cell_size
                min_clearance = min(min_clearance, distance)
            
            # Calculate clearance score
            required_clearance = self.constraints['min_clearance']
            clearance_ratio = min(1.0, min_clearance / required_clearance)
            total_clearance_score += clearance_ratio
        
        return total_clearance_score / len(self.placed_components)
    
    def _calculate_feasibility_reward(self) -> float:
        """Calculate feasibility reward."""
        if not self.placed_components:
            return 0.0
        
        # Check safety factors
        safety_factor_score = 0.0
        for component in self.placed_components:
            # Simplified safety factor calculation
            safety_factor = self._calculate_safety_factor(component)
            if safety_factor >= self.constraints['min_safety_factor']:
                safety_factor_score += 1.0
        
        return safety_factor_score / len(self.placed_components)
    
    def _calculate_stability_reward(self) -> float:
        """Calculate structural stability reward."""
        if not self.placed_components:
            return 0.0
        
        # Check load path continuity
        load_path_score = self._check_load_path_continuity()
        
        # Check span constraints
        span_score = self._check_span_constraints()
        
        return (load_path_score + span_score) / 2.0
    
    def _calculate_cost_reward(self, action: Tuple[int, int, int, int, int]) -> float:
        """Calculate material cost reward (negative for cost minimization)."""
        component_type = action[0]
        component_props = self.catalog.get_properties(ComponentType(component_type))
        cost = component_props.cost
        
        # Return negative cost (to minimize)
        return -cost / 1000.0  # Normalize cost
    
    def _calculate_progress_reward(self) -> float:
        """Calculate progress reward."""
        utilities_supported = self._count_supported_utilities()
        total_utilities = len(self.utilities)
        
        if total_utilities == 0:
            return 0.0
        
        return utilities_supported / total_utilities
    
    def _calculate_safety_factor(self, component: Dict) -> float:
        """Calculate safety factor for a component."""
        # Simplified safety factor calculation
        component_type = component['component_type']
        component_props = self.catalog.get_properties(ComponentType(component_type))
        capacity = component_props.load_capacity
        
        # Estimate load on component
        estimated_load = 1.0  # Simplified load estimation
        
        return capacity / estimated_load if estimated_load > 0 else float('inf')
    
    def _check_load_path_continuity(self) -> float:
        """Check if load paths are continuous."""
        if not self.placed_components:
            return 0.0
        
        # Simplified load path check
        vertical_components = [c for c in self.placed_components if c['orientation'] == 90]
        horizontal_components = [c for c in self.placed_components if c['orientation'] == 0]
        
        if vertical_components and horizontal_components:
            return 1.0  # Has both vertical and horizontal components
        elif vertical_components or horizontal_components:
            return 0.5  # Has only one type
        else:
            return 0.0
    
    def _check_span_constraints(self) -> float:
        """Check span constraint satisfaction."""
        horizontal_components = [c for c in self.placed_components if c['orientation'] == 0]
        
        if not horizontal_components:
            return 0.0
        
        # Check span lengths
        span_satisfied = 0
        for component in horizontal_components:
            component_type = component['component_type']
            component_props = self.catalog.get_properties(ComponentType(component_type))
            length = component_props.length
            
            if length <= self.constraints['max_span_length']:
                span_satisfied += 1
        
        return span_satisfied / len(horizontal_components)
    
    def _count_supported_utilities(self) -> int:
        """Count how many utilities are supported."""
        supported_count = 0
        
        for utility in self.utilities:
            if self._is_utility_supported(utility):
                supported_count += 1
        
        return supported_count
    
    def _is_utility_supported(self, utility: Utility) -> bool:
        """Check if a utility is supported."""
        x, y = utility.position
        w, h = utility.dimensions
        
        # Check if there are horizontal channels below the utility
        for component in self.placed_components:
            if component['orientation'] == 0:  # Horizontal channel
                comp_x, comp_y = component['position']
                if comp_y < y and comp_x <= x < comp_x + w:
                    return True
        
        return False
    
    def _get_constraint_violations(self) -> np.ndarray:
        """Get constraint violation map."""
        violations = np.zeros((self.grid_height, self.grid_width))
        
        # Check clearance violations
        for i, component in enumerate(self.placed_components):
            for j, other_component in enumerate(self.placed_components):
                if i >= j:
                    continue
                
                x1, y1 = component['position']
                x2, y2 = other_component['position']
                distance = math.sqrt((x1 - x2)**2 + (y1 - y2)**2) * self.cell_size
                
                if distance < self.constraints['min_clearance']:
                    violations[y1, x1] = 1.0
                    violations[y2, x2] = 1.0
        
        return violations
    
    def _get_support_coverage(self) -> np.ndarray:
        """Get support coverage map."""
        coverage = np.zeros((self.grid_height, self.grid_width))
        
        for utility in self.utilities:
            x, y = utility.position
            w, h = utility.dimensions
            
            if self._is_utility_supported(utility):
                for dx in range(w):
                    for dy in range(h):
                        if 0 <= x + dx < self.grid_width and 0 <= y + dy < self.grid_height:
                            coverage[y + dy, x + dx] = 1.0
        
        return coverage
    
    def _update_component_graph(self, component_info: Dict):
        """Update the component connectivity graph."""
        component_id = len(self.placed_components) - 1
        
        # Add component to graph
        self.component_graph[component_id] = {
            'component_info': component_info,
            'connections': []
        }
        
        # Check for connections with existing components
        for existing_id, existing_node in self.component_graph.items():
            if existing_id == component_id:
                continue
            
            if self._are_components_connected(component_info, existing_node['component_info']):
                self.component_graph[component_id]['connections'].append(existing_id)
                self.component_graph[existing_id]['connections'].append(component_id)
    
    def _are_components_connected(self, comp1: Dict, comp2: Dict) -> bool:
        """Check if two components are structurally connected."""
        # Simplified connection check based on proximity
        x1, y1 = comp1['position']
        x2, y2 = comp2['position']
        
        distance = math.sqrt((x1 - x2)**2 + (y1 - y2)**2) * self.cell_size
        return distance <= 200.0  # 200mm connection threshold
    
    def _is_episode_done(self) -> bool:
        """Check if episode is done."""
        # Episode ends when all utilities are supported or max steps reached
        utilities_supported = self._count_supported_utilities()
        return utilities_supported == len(self.utilities) or self.current_step >= self.max_steps
    
    def render(self) -> str:
        """Render the current state as ASCII art."""
        grid = [[' ' for _ in range(self.grid_width)] for _ in range(self.grid_height)]
        
        # Mark ceiling (top row)
        for x in range(self.grid_width):
            grid[self.grid_height - 1][x] = 'A'  # Anchors
        
        # Mark floor (bottom row)
        for x in range(self.grid_width):
            grid[0][x] = 'F'  # Floor
        
        # Mark utilities
        for utility in self.utilities:
            x, y = utility.position
            w, h = utility.dimensions
            for dx in range(w):
                for dy in range(h):
                    if 0 <= x + dx < self.grid_width and 0 <= y + dy < self.grid_height:
                        grid[y + dy][x + dx] = 'U'
        
        # Mark placed components
        for component in self.placed_components:
            x, y = component['position']
            orientation = component['orientation']
            
            if orientation == 0:  # Horizontal
                grid[y][x] = 'C'
            elif orientation == 90:  # Vertical
                grid[y][x] = 'V'
            else:
                grid[y][x] = 'B'  # Bracket
        
        # Convert to string
        result = "MEP Environment State:\n"
        for y in range(self.grid_height - 1, -1, -1):
            row = f"y={y:2d}: "
            for x in range(self.grid_width):
                row += f"[{grid[y][x]}] "
            result += row + "\n"
        
        result += "Legend: A = Anchors, U = Utilities, C = Channels, V = Vertical, B = Brackets, F = Floor\n"
        
        return result
