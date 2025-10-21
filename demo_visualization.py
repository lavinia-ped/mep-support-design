"""
Demo script to visualize MEP Support Assembly Design in action.
Shows the environment, agent training, and design results.
"""

import numpy as np
import matplotlib.pyplot as plt
from components import ComponentCatalog, ActionSpace
from mep_environment import MEPEnvironment, Utility, UtilityType
from scenarios import ScenarioGenerator
from rl_agents import DDQNAgent
from visualization import MEPDesignVisualizer
import time

def demo_basic_environment():
    """Demo the basic environment with visualization."""
    print("🎬 Demo: Basic Environment Visualization")
    print("=" * 50)
    
    # Create a simple scenario
    utilities = [
        Utility(UtilityType.HVAC_DUCT, (250, 250), (200, 150), 5.0, 75, 1200),
        Utility(UtilityType.ELECTRICAL_CONDUIT, (150, 150), (50, 50), 1.0, 30, 800)
    ]
    
    # Create environment
    env = MEPEnvironment(grid_size=(50, 50), cell_size=10.0, max_steps=20)
    state = env.reset(utilities)
    
    print(f"Environment created with {len(utilities)} utilities")
    print(f"State shape: {state.shape}")
    print(f"Valid actions: {len(env.action_space.get_valid_actions(env._get_state()))}")
    
    # Visualize initial state
    visualizer = MEPDesignVisualizer(figsize=(12, 8))
    fig = visualizer.visualize_design(env, 'S1', "Initial Environment State")
    plt.show()
    
    return env, visualizer

def demo_agent_training():
    """Demo agent training with visualization."""
    print("\n🎬 Demo: Agent Training Visualization")
    print("=" * 50)
    
    # Create environment and agent
    utilities = [
        Utility(UtilityType.HVAC_DUCT, (250, 250), (200, 150), 5.0, 75, 1200)
    ]
    
    env = MEPEnvironment(grid_size=(50, 50), cell_size=10.0, max_steps=15)
    state = env.reset(utilities)
    
    # Create agent
    state_dim = len(state)
    action_dim = env.action_space.n_actions
    agent = DDQNAgent(state_dim, action_dim, epsilon=0.3, epsilon_decay=0.99)
    
    print(f"Created DDQN agent with state_dim={state_dim}, action_dim={action_dim}")
    
    # Training loop with visualization
    visualizer = MEPDesignVisualizer(figsize=(15, 10))
    episode_rewards = []
    
    for episode in range(10):
        state = state = env.reset(utilities)
        episode_reward = 0
        
        print(f"\nEpisode {episode + 1}:")
        
        step = 0
        while not env.done and step < 10:
            valid_actions = env.action_space.get_valid_actions(env._get_state())
            
            if not valid_actions:
                print("  No valid actions available")
                break
            
            # Select action
            action = agent.select_action(state, valid_actions)
            component_type, position, orientation, anchor_type = env.action_space.get_action_params(action)
            
            # Take step
            next_state, reward, done, info = env.step(action)
            
            # Store experience
            agent.store_experience(state, action, reward, next_state, done)
            
            # Train agent
            if len(agent.replay_buffer) > agent.batch_size:
                training_metrics = agent.train()
            
            state = next_state
            episode_reward += reward
            step += 1
            
            print(f"  Step {step}: Placed {component_type.value} at {position}, reward={reward:.2f}")
        
        episode_rewards.append(episode_reward)
        
        # Visualize design every few episodes
        if episode % 3 == 0:
            fig = visualizer.visualize_design(env, 'S1', f"Episode {episode + 1} - Final Design")
            plt.show()
        
        print(f"  Episode reward: {episode_reward:.2f}")
        print(f"  Components placed: {len(env.placed_components)}")
        print(f"  Support coverage: {sum(env.support_coverage.values())}/{len(env.utilities)}")
    
    # Show learning curve
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(range(1, len(episode_rewards) + 1), episode_rewards, 'b-o', linewidth=2, markersize=6)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Reward')
    ax.set_title('Learning Curve - Episode Rewards')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    return env, episode_rewards

def demo_scenario_comparison():
    """Demo different scenarios and their complexity."""
    print("\n🎬 Demo: Scenario Comparison")
    print("=" * 50)
    
    generator = ScenarioGenerator()
    visualizer = MEPDesignVisualizer(figsize=(12, 8))
    
    # Show different scenarios
    scenarios_to_show = ['S1', 'S2', 'S3']
    
    for scenario_id in scenarios_to_show:
        config = generator.get_scenario(scenario_id)
        env = MEPEnvironment(grid_size=config.grid_size, cell_size=config.cell_size)
        
        print(f"\nScenario {scenario_id}: {config.name}")
        print(f"  Difficulty: {config.difficulty_level}")
        print(f"  Utilities: {len(config.utilities)}")
        print(f"  Max steps: {config.max_steps}")
        
        # Reset environment with scenario utilities
        env.reset(config.utilities)
        
        # Visualize scenario
        fig = visualizer.visualize_design(env, scenario_id, f"Scenario {scenario_id}: {config.name}")
        plt.show()
        
        time.sleep(1)  # Brief pause between visualizations

def demo_component_catalog():
    """Demo the component catalog and action space."""
    print("\n🎬 Demo: Component Catalog")
    print("=" * 50)
    
    catalog = ComponentCatalog()
    action_space = ActionSpace(catalog, grid_size=(10, 10))
    
    print(f"Available components: {len(catalog.get_all_components())}")
    
    # Show component types
    component_types = catalog.get_all_components()
    print("\nComponent Types:")
    for i, comp_type in enumerate(component_types):
        props = catalog.get_properties(comp_type)
        print(f"  {i+1:2d}. {comp_type.value:20s} - Length: {props.length:4.0f}mm, Cost: ${props.cost:5.2f}, Load: {props.load_capacity:4.1f}kN")
    
    print(f"\nAction space size: {action_space.n_actions}")
    
    # Show some example actions
    print("\nExample Actions:")
    for i in range(0, min(10, action_space.n_actions), 2):
        component_type, position, orientation, anchor_type = action_space.get_action_params(i)
        print(f"  Action {i:3d}: {component_type.value:15s} at {position}, {orientation:3d}°, {anchor_type.value}")

def demo_performance_analysis():
    """Demo performance analysis and metrics."""
    print("\n🎬 Demo: Performance Analysis")
    print("=" * 50)
    
    # Create a trained environment (simplified)
    utilities = [
        Utility(UtilityType.HVAC_DUCT, (250, 250), (200, 150), 5.0, 75, 1200)
    ]
    
    env = MEPEnvironment(grid_size=(50, 50), cell_size=10.0, max_steps=10)
    state = env.reset(utilities)
    
    # Simulate some component placements
    valid_actions = env.action_space.get_valid_actions(env._get_state())
    
    if valid_actions:
        # Place a few components
        for i in range(min(3, len(valid_actions))):
            action = valid_actions[i]
            state, reward, done, info = env.step(action)
            print(f"Placed component {i+1}: reward = {reward:.2f}")
            if done:
                break
    
    # Get performance metrics
    metrics = env.get_performance_metrics()
    
    print(f"\nPerformance Metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key:20s}: {value:8.3f}")
        else:
            print(f"  {key:20s}: {value}")
    
    # Visualize final design
    visualizer = MEPDesignVisualizer(figsize=(12, 8))
    fig = visualizer.visualize_design(env, 'S1', "Final Design with Performance Metrics")
    plt.show()

def main():
    """Run all visualization demos."""
    print("🎬 MEP Support Assembly Design - Visualization Demo")
    print("=" * 60)
    
    try:
        # Demo 1: Basic environment
        env, visualizer = demo_basic_environment()
        
        # Demo 2: Component catalog
        demo_component_catalog()
        
        # Demo 3: Scenario comparison
        demo_scenario_comparison()
        
        # Demo 4: Agent training
        env, rewards = demo_agent_training()
        
        # Demo 5: Performance analysis
        demo_performance_analysis()
        
        print("\n🎉 All demos completed successfully!")
        print("This shows the key capabilities of the MEP Support Assembly Design system:")
        print("- Environment visualization with utilities and components")
        print("- Component catalog with real engineering specifications")
        print("- Scenario complexity progression")
        print("- Agent training with learning curves")
        print("- Performance metrics and design analysis")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
