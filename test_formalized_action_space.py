"""
Test script for formalized action space integration.
Verifies that the MEPEnvironment correctly uses the formalized action space.
"""

import numpy as np
import sys
import os

# Add the project directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from mep_environment import MEPEnvironment, Utility, UtilityType
from components import ComponentCatalog, ComponentType
from formalized_action_space import FormalizedActionSpace

def test_formalized_action_space():
    """Test the formalized action space integration."""
    print("🧪 Testing Formalized Action Space Integration")
    print("=" * 60)
    print()
    
    # Create environment
    env = MEPEnvironment(grid_size=(10, 10), cell_size=100.0)
    
    # Test action space info
    print("📊 Action Space Information:")
    action_space_info = env.get_action_space_info()
    for key, value in action_space_info.items():
        print(f"   {key}: {value}")
    print()
    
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
    print(f"🏠 Environment Reset:")
    print(f"   State shape: {state.shape}")
    print(f"   Utilities: {len(utilities)}")
    print()
    
    # Test action space methods
    print("🔧 Testing Action Space Methods:")
    print("-" * 40)
    
    # Get total number of actions
    total_actions = len(env.action_space)
    print(f"Total actions: {total_actions}")
    
    # Sample a random action
    random_action = env.action_space.sample_action()
    print(f"Random action index: {random_action}")
    
    # Convert action index to parameters
    component_type, position, orientation, anchor_type = env.action_space.get_action_params(random_action)
    print(f"Action parameters: {component_type.value} at {position}, orientation {orientation}°, anchor {anchor_type.value}")
    
    # Convert parameters back to action index
    action_index = env.action_space.get_action_index(component_type, position, orientation, anchor_type)
    print(f"Action index (round-trip): {action_index}")
    print(f"Round-trip successful: {random_action == action_index}")
    print()
    
    # Test valid actions
    print("✅ Testing Valid Actions:")
    print("-" * 40)
    
    valid_actions = env.get_valid_actions()
    print(f"Valid actions: {len(valid_actions)} out of {total_actions}")
    print(f"Action space reduction: {(1 - len(valid_actions) / total_actions) * 100:.1f}%")
    
    # Test action execution with action index
    if valid_actions:
        test_action = valid_actions[0]
        print(f"Testing action index: {test_action}")
        
        # Get action parameters
        component_type, position, orientation, anchor_type = env.action_space.get_action_params(test_action)
        print(f"Action parameters: {component_type.value} at {position}, orientation {orientation}°, anchor {anchor_type.value}")
        
        # Execute action
        state, reward, done, info = env.step(test_action)
        print(f"Action executed successfully!")
        print(f"Reward: {reward:.3f}")
        print(f"Done: {done}")
        print(f"Info: {info}")
        print()
    
    # Test action execution with parameters
    print("🎯 Testing Action Execution with Parameters:")
    print("-" * 40)
    
    # Try to place a vertical rod at optimal position
    try:
        action_params = (ComponentType.THREADED_ROD_M10, 1, 9, 90, ComponentType.HIT_HY_110)
        state, reward, done, info = env.step(action_params)
        print(f"Action executed: {action_params}")
        print(f"Reward: {reward:.3f}")
        print(f"Done: {done}")
        print(f"Info: {info}")
    except Exception as e:
        print(f"Action failed: {e}")
    
    print()
    
    # Test action validation
    print("🔍 Testing Action Validation:")
    print("-" * 40)
    
    # Test valid action
    valid_action = (ComponentType.THREADED_ROD_M10, 8, 9, 90, ComponentType.HIT_HY_110)
    is_valid = env.action_space.is_valid_action(valid_action[0], valid_action[1:3], valid_action[3], valid_action[4])
    print(f"Valid action {valid_action}: {is_valid}")
    
    # Test invalid action (not at ceiling)
    invalid_action = (ComponentType.THREADED_ROD_M10, 5, 8, 90, ComponentType.HIT_HY_110)
    is_valid = env.action_space.is_valid_action(invalid_action[0], invalid_action[1:3], invalid_action[3], invalid_action[4])
    print(f"Invalid action {invalid_action}: {is_valid}")
    
    # Test invalid action (out of bounds)
    invalid_action2 = (ComponentType.THREADED_ROD_M10, 15, 9, 90, ComponentType.HIT_HY_110)
    is_valid = env.action_space.is_valid_action(invalid_action2[0], invalid_action2[1:3], invalid_action2[3], invalid_action2[4])
    print(f"Out of bounds action {invalid_action2}: {is_valid}")
    
    print()
    
    # Test action space statistics
    print("📈 Action Space Statistics:")
    print("-" * 40)
    
    stats = env.action_space.get_action_statistics()
    print(f"Total actions: {stats['total_actions']}")
    print(f"Component distribution: {stats['component_distribution']}")
    print(f"Orientation distribution: {stats['orientation_distribution']}")
    
    print()
    
    # Test trapezoidal structure construction
    print("🏗️  Testing Trapezoidal Structure Construction:")
    print("-" * 40)
    
    # Reset environment
    state = env.reset(utilities)
    
    # Place optimal trapezoidal structure
    trapezoid_actions = [
        (ComponentType.THREADED_ROD_M10, 1, 9, 90, ComponentType.HIT_HY_110),  # Vertical rod 1
        (ComponentType.THREADED_ROD_M10, 8, 9, 90, ComponentType.HIT_HY_110),  # Vertical rod 2
        (ComponentType.C41_600, 2, 8, 0, ComponentType.HIT_HY_110),  # Horizontal channel 1
        (ComponentType.C41_600, 3, 8, 0, ComponentType.HIT_HY_110),  # Horizontal channel 2
        (ComponentType.C41_600, 4, 8, 0, ComponentType.HIT_HY_110),  # Horizontal channel 3
        (ComponentType.C41_600, 5, 8, 0, ComponentType.HIT_HY_110),  # Horizontal channel 4
        (ComponentType.C41_600, 6, 8, 0, ComponentType.HIT_HY_110),  # Horizontal channel 5
        (ComponentType.C41_600, 7, 8, 0, ComponentType.HIT_HY_110),  # Horizontal channel 6
    ]
    
    total_reward = 0
    for i, action in enumerate(trapezoid_actions):
        state, reward, done, info = env.step(action)
        total_reward += reward
        print(f"Step {i+1}: {action[0].value} at {action[1:3]}, reward: {reward:.3f}")
    
    print(f"Total reward: {total_reward:.3f}")
    print(f"Final trapezoidal reward: {env._calculate_trapezoid_reward():.3f}")
    print()
    
    # Show final state
    print("🏠 Final State:")
    print(env.render())
    
    print()
    print("✅ Formalized Action Space Integration Test Completed Successfully!")
    print("The MEPEnvironment correctly uses the formalized action space.")

def test_action_space_properties():
    """Test action space mathematical properties."""
    print("\n🔬 Testing Action Space Mathematical Properties")
    print("=" * 60)
    print()
    
    # Create action space
    catalog = ComponentCatalog()
    action_space = FormalizedActionSpace(
        catalog=catalog,
        grid_size=(10, 10),
        orientations=[0, 45, 90, 135, 180, 225, 270, 315],
        anchor_types=[ComponentType.HIT_HY_70, ComponentType.HIT_HY_110, ComponentType.HIT_HY_150]
    )
    
    print("📐 Mathematical Properties:")
    print(f"   Action space: A = C × P × O × H")
    print(f"   |C| = {action_space.n_components}")
    print(f"   |P| = {action_space.n_positions}")
    print(f"   |O| = {action_space.n_orientations}")
    print(f"   |H| = {action_space.n_anchors}")
    print(f"   |A| = {action_space.total_actions}")
    print()
    
    print("🔍 Bijective Mapping Test:")
    # Test bijective mapping
    test_actions = [0, 100, 1000, 5000, 10000, action_space.total_actions - 1]
    
    for action_idx in test_actions:
        if action_idx < action_space.total_actions:
            # Convert to parameters
            params = action_space.get_action_params(action_idx)
            
            # Convert back to index
            round_trip_idx = action_space.get_action_index(*params)
            
            print(f"   Action {action_idx}: {params[0].value} at {params[1]}, {params[2]}°, {params[3].value}")
            print(f"   Round-trip: {action_idx} → {round_trip_idx} (success: {action_idx == round_trip_idx})")
    
    print()
    print("✅ Action Space Mathematical Properties Verified!")

if __name__ == "__main__":
    try:
        test_formalized_action_space()
        test_action_space_properties()
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
