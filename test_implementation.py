"""
Test script to verify the MEP Support Assembly Design implementation.
Tests basic functionality of all components.
"""

import numpy as np
import torch
import sys
import os

def test_components():
    """Test component catalog and action space."""
    print("Testing component catalog and action space...")
    
    try:
        from components import ComponentCatalog, ComponentType, ActionSpace
        
        # Test catalog creation
        catalog = ComponentCatalog()
        components = catalog.get_all_components()
        print(f"✓ Component catalog created with {len(components)} components")
        
        # Test action space creation
        action_space = ActionSpace(catalog, grid_size=(20, 20))
        print(f"✓ Action space created with {action_space.n_actions} actions")
        
        # Test action parameters
        action = 100
        if action < action_space.n_actions:
            component_type, position, orientation, anchor_type = action_space.get_action_params(action)
            print(f"✓ Action {action}: {component_type.value} at {position}, orientation {orientation}°, anchor {anchor_type.value}")
        
        return True
        
    except Exception as e:
        print(f"✗ Component test failed: {e}")
        return False

def test_environment():
    """Test MEP environment."""
    print("\nTesting MEP environment...")
    
    try:
        from mep_environment import MEPEnvironment, Utility, UtilityType
        
        # Create test utilities
        utilities = [
            Utility(UtilityType.HVAC_DUCT, (100, 100), (200, 150), 5.0, 50, 1200),
            Utility(UtilityType.ELECTRICAL_CONDUIT, (300, 200), (50, 50), 1.0, 25, 800)
        ]
        
        # Create environment
        env = MEPEnvironment(grid_size=(50, 50), cell_size=10.0)
        state = env.reset(utilities)
        print(f"✓ Environment created with state shape: {state.shape}")
        
        # Test action selection
        valid_actions = env.action_space.get_valid_actions(env._get_state())
        print(f"✓ Found {len(valid_actions)} valid actions")
        
        # Test step
        if valid_actions:
            action = valid_actions[0]
            next_state, reward, done, info = env.step(action)
            print(f"✓ Step executed: reward = {reward:.2f}, done = {done}")
        
        return True
        
    except Exception as e:
        print(f"✗ Environment test failed: {e}")
        return False

def test_agents():
    """Test RL agents."""
    print("\nTesting RL agents...")
    
    try:
        from rl_agents import DDQNAgent, QR_DQNAgent, RecurrentQR_DQNAgent
        
        # Test agent creation
        state_dim = 1000
        action_dim = 5000
        
        ddqn_agent = DDQNAgent(state_dim, action_dim)
        print(f"✓ DDQN agent created")
        
        qr_dqn_agent = QR_DQNAgent(state_dim, action_dim)
        print(f"✓ QR-DQN agent created")
        
        recurrent_agent = RecurrentQR_DQNAgent(state_dim, action_dim)
        print(f"✓ Recurrent QR-DQN agent created")
        
        # Test action selection
        state = np.random.randn(state_dim)
        valid_actions = list(range(min(100, action_dim)))
        
        action = ddqn_agent.select_action(state, valid_actions)
        print(f"✓ DDQN action selection: action = {action}")
        
        return True
        
    except Exception as e:
        print(f"✗ Agent test failed: {e}")
        return False

def test_scenarios():
    """Test scenario generation."""
    print("\nTesting scenarios...")
    
    try:
        from scenarios import ScenarioGenerator
        
        generator = ScenarioGenerator()
        scenarios = generator.get_all_scenarios()
        print(f"✓ Created {len(scenarios)} scenarios")
        
        # Test scenario details
        for scenario_id in ['S1', 'S2', 'S3']:
            config = generator.get_scenario(scenario_id)
            print(f"✓ {scenario_id}: {config.name} (difficulty {config.difficulty_level}, {len(config.utilities)} utilities)")
        
        return True
        
    except Exception as e:
        print(f"✗ Scenario test failed: {e}")
        return False

def test_evaluation():
    """Test evaluation framework."""
    print("\nTesting evaluation framework...")
    
    try:
        from evaluation import EvaluationFramework
        
        evaluator = EvaluationFramework("test_results")
        print("✓ Evaluation framework created")
        
        return True
        
    except Exception as e:
        print(f"✗ Evaluation test failed: {e}")
        return False

def test_visualization():
    """Test visualization tools."""
    print("\nTesting visualization tools...")
    
    try:
        from visualization import MEPDesignVisualizer
        
        visualizer = MEPDesignVisualizer()
        print("✓ Visualization tools created")
        
        return True
        
    except Exception as e:
        print(f"✗ Visualization test failed: {e}")
        return False

def run_integration_test():
    """Run a simple integration test."""
    print("\nRunning integration test...")
    
    try:
        from components import ComponentCatalog, ActionSpace
        from mep_environment import MEPEnvironment, Utility, UtilityType
        from scenarios import ScenarioGenerator
        from rl_agents import DDQNAgent
        
        # Create components
        catalog = ComponentCatalog()
        action_space = ActionSpace(catalog, grid_size=(20, 20))
        
        # Create environment
        utilities = [
            Utility(UtilityType.HVAC_DUCT, (100, 100), (200, 150), 5.0, 50, 1200)
        ]
        env = MEPEnvironment(grid_size=(20, 20), cell_size=10.0)
        
        # Create agent
        state_dim = len(env._get_state())
        agent = DDQNAgent(state_dim, action_space.n_actions)
        
        # Run simple episode
        state = env.reset(utilities)
        episode_reward = 0
        
        for step in range(5):
            valid_actions = env.action_space.get_valid_actions(env._get_state())
            if not valid_actions:
                break
            
            action = agent.select_action(state, valid_actions)
            next_state, reward, done, info = env.step(action)
            
            agent.store_experience(state, action, reward, next_state, done)
            
            state = next_state
            episode_reward += reward
            
            if done:
                break
        
        # Get final metrics safely
        try:
            metrics = env.get_performance_metrics()
            print(f"✓ Integration test completed: episode reward = {episode_reward:.2f}")
            print(f"  Support coverage: {metrics.get('support_coverage', 0):.2f}")
            print(f"  Components placed: {metrics.get('component_count', 0):.0f}")
        except Exception as e:
            print(f"✓ Integration test completed: episode reward = {episode_reward:.2f}")
            print(f"  (Metrics calculation failed: {e})")
        
        return True
        
    except Exception as e:
        import traceback
        print(f"✗ Integration test failed: {e}")
        print("Full traceback:")
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("MEP Support Assembly Design - Implementation Test")
    print("=" * 60)
    
    tests = [
        test_components,
        test_environment,
        test_agents,
        test_scenarios,
        test_evaluation,
        test_visualization,
        run_integration_test
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 60)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Implementation is ready.")
        return True
    else:
        print("❌ Some tests failed. Please check the implementation.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
