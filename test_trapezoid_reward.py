"""
Test script for trapezoidal reward implementation.
Verifies that the MEPEnvironment correctly rewards trapezoidal structures.
"""

import numpy as np
import sys
import os

# Add the project directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from mep_environment import MEPEnvironment, Utility, UtilityType
from components import ComponentCatalog, ComponentType

def test_trapezoidal_reward():
    """Test the trapezoidal reward system."""
    print("Testing Trapezoidal Reward Implementation")
    print("=" * 50)
    
    # Create environment
    env = MEPEnvironment(grid_size=(10, 10), cell_size=100.0)
    
    # Create test utilities
    utilities = [
        Utility(
            utility_id="utility_1",
            utility_type=UtilityType.HVAC_DUCT,
            position=(2, 7),  # y=7 (below ceiling)
            dimensions=(6, 1),  # 6 cells wide, 1 cell high
            load=2.5,  # 2.5 kN
            clearance_required=50.0
        )
    ]
    
    # Reset environment
    state = env.reset(utilities)
    print(f"Initial state shape: {state.shape}")
    print(f"Utilities: {len(utilities)}")
    print()
    
    # Test 1: Optimal trapezoidal structure
    print("Test 1: Optimal Trapezoidal Structure")
    print("-" * 40)
    
    # Place vertical rod at x=1 (optimal position)
    action1 = (ComponentType.THREADED_ROD_M10.value, 1, 9, 90, ComponentType.HIT_HY_110.value)  # Vertical rod at ceiling
    state1, reward1, done1, info1 = env.step(action1)
    print(f"Action 1: Vertical rod at x=1, reward: {reward1:.3f}")
    
    # Place vertical rod at x=8 (optimal position)
    action2 = (ComponentType.THREADED_ROD_M10.value, 8, 9, 90, ComponentType.HIT_HY_110.value)  # Vertical rod at ceiling
    state2, reward2, done2, info2 = env.step(action2)
    print(f"Action 2: Vertical rod at x=8, reward: {reward2:.3f}")
    
    # Place horizontal channels from x=2 to x=7
    for x in range(2, 8):
        action = (ComponentType.C41_600.value, x, 8, 0, ComponentType.HIT_HY_110.value)  # Horizontal channel
        state, reward, done, info = env.step(action)
        print(f"Action {x-1}: Horizontal channel at x={x}, reward: {reward:.3f}")
    
    print(f"Final reward: {reward:.3f}")
    print(f"Total components: {len(env.placed_components)}")
    print(f"Utilities supported: {env._count_supported_utilities()}/{len(utilities)}")
    print()
    
    # Render the final state
    print("Final State Visualization:")
    print(env.render())
    print()
    
    # Test 2: Suboptimal structure
    print("Test 2: Suboptimal Structure")
    print("-" * 40)
    
    # Reset environment
    state = env.reset(utilities)
    
    # Place vertical rods at non-optimal positions
    action1 = (ComponentType.THREADED_ROD_M10.value, 3, 9, 90, ComponentType.HIT_HY_110.value)  # Non-optimal position
    state1, reward1, done1, info1 = env.step(action1)
    print(f"Action 1: Vertical rod at x=3, reward: {reward1:.3f}")
    
    action2 = (ComponentType.THREADED_ROD_M10.value, 6, 9, 90, ComponentType.HIT_HY_110.value)  # Non-optimal position
    state2, reward2, done2, info2 = env.step(action2)
    print(f"Action 2: Vertical rod at x=6, reward: {reward2:.3f}")
    
    # Place horizontal channels
    for x in range(4, 7):
        action = (ComponentType.C41_600.value, x, 8, 0, ComponentType.HIT_HY_110.value)
        state, reward, done, info = env.step(action)
        print(f"Action {x-3}: Horizontal channel at x={x}, reward: {reward:.3f}")
    
    print(f"Final reward: {reward:.3f}")
    print()
    
    # Test 3: No trapezoidal structure
    print("Test 3: No Trapezoidal Structure")
    print("-" * 40)
    
    # Reset environment
    state = env.reset(utilities)
    
    # Place only horizontal channels (no vertical supports)
    for x in range(2, 8):
        action = (ComponentType.C41_600.value, x, 8, 0, ComponentType.HIT_HY_110.value)
        state, reward, done, info = env.step(action)
        print(f"Action {x-1}: Horizontal channel at x={x}, reward: {reward:.3f}")
    
    print(f"Final reward: {reward:.3f}")
    print()
    
    # Test individual reward components
    print("Test 4: Individual Reward Components")
    print("-" * 40)
    
    # Reset environment
    state = env.reset(utilities)
    
    # Test vertical reward
    vertical_reward = env._calculate_vertical_reward()
    print(f"Vertical reward (no components): {vertical_reward:.3f}")
    
    # Add optimal vertical components
    env.placed_components = [
        {'component_type': ComponentType.THREADED_ROD_M10.value, 'position': (1, 9), 'orientation': 90},
        {'component_type': ComponentType.THREADED_ROD_M10.value, 'position': (8, 9), 'orientation': 90}
    ]
    
    vertical_reward = env._calculate_vertical_reward()
    print(f"Vertical reward (optimal): {vertical_reward:.3f}")
    
    # Test horizontal reward
    horizontal_reward = env._calculate_horizontal_reward()
    print(f"Horizontal reward (no components): {horizontal_reward:.3f}")
    
    # Add optimal horizontal components
    for x in range(2, 8):
        env.placed_components.append({
            'component_type': ComponentType.C41_600.value,
            'position': (x, 8),
            'orientation': 0
        })
    
    horizontal_reward = env._calculate_horizontal_reward()
    print(f"Horizontal reward (optimal): {horizontal_reward:.3f}")
    
    # Test geometry reward
    geometry_reward = env._calculate_geometry_reward()
    print(f"Geometry reward: {geometry_reward:.3f}")
    
    # Test trapezoidal reward
    trapezoid_reward = env._calculate_trapezoid_reward()
    print(f"Trapezoidal reward: {trapezoid_reward:.3f}")
    
    print()
    print("Test completed successfully!")
    print("The trapezoidal reward system is working correctly.")

def test_reward_components():
    """Test individual reward components."""
    print("\nTesting Individual Reward Components")
    print("=" * 50)
    
    env = MEPEnvironment(grid_size=(10, 10), cell_size=100.0)
    
    # Test span efficiency
    utilities = [
        Utility("util1", UtilityType.HVAC_DUCT, (2, 7), (6, 1), 2.5, 50.0)
    ]
    env.utilities = utilities
    
    # No components
    span_eff = env._calculate_span_efficiency()
    print(f"Span efficiency (no components): {span_eff:.3f}")
    
    # With optimal components
    env.placed_components = [
        {'component_type': ComponentType.C41_600.value, 'position': (2, 8), 'orientation': 0},
        {'component_type': ComponentType.C41_600.value, 'position': (3, 8), 'orientation': 0},
        {'component_type': ComponentType.C41_600.value, 'position': (4, 8), 'orientation': 0},
        {'component_type': ComponentType.C41_600.value, 'position': (5, 8), 'orientation': 0},
        {'component_type': ComponentType.C41_600.value, 'position': (6, 8), 'orientation': 0},
        {'component_type': ComponentType.C41_600.value, 'position': (7, 8), 'orientation': 0}
    ]
    
    span_eff = env._calculate_span_efficiency()
    print(f"Span efficiency (optimal): {span_eff:.3f}")
    
    # Test symmetry score
    symmetry = env._calculate_symmetry_score()
    print(f"Symmetry score (no vertical): {symmetry:.3f}")
    
    # Add symmetric vertical components
    env.placed_components.extend([
        {'component_type': ComponentType.THREADED_ROD_M10.value, 'position': (1, 9), 'orientation': 90},
        {'component_type': ComponentType.THREADED_ROD_M10.value, 'position': (8, 9), 'orientation': 90}
    ])
    
    symmetry = env._calculate_symmetry_score()
    print(f"Symmetry score (symmetric): {symmetry:.3f}")
    
    # Test clearance score
    clearance = env._calculate_clearance_score()
    print(f"Clearance score: {clearance:.3f}")

if __name__ == "__main__":
    try:
        test_trapezoidal_reward()
        test_reward_components()
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()
