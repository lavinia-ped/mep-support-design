"""
Main training and evaluation script for MEP Support Assembly Design.
Orchestrates the complete pipeline from training agents to evaluating performance.
"""

import argparse
import numpy as np
import torch
import json
import os
from typing import Dict, List, Optional, Any
from datetime import datetime
import matplotlib.pyplot as plt

# Import our modules
from components import ComponentCatalog, ActionSpace
from mep_environment import MEPEnvironment, Utility, UtilityType
from rl_agents import DDQNAgent, QR_DQNAgent, RecurrentQR_DQNAgent
from scenarios import ScenarioGenerator, ScenarioEvaluator
from evaluation import EvaluationFramework, EvaluationMetrics
from visualization import MEPDesignVisualizer

class MEPTrainingPipeline:
    """Main pipeline for training and evaluating MEP design agents."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.results_dir = config.get('results_dir', 'results')
        self.checkpoint_dir = config.get('checkpoint_dir', 'checkpoints')
        
        # Create directories
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Initialize components
        self.catalog = ComponentCatalog()
        self.scenario_generator = ScenarioGenerator()
        self.scenario_evaluator = ScenarioEvaluator()
        self.evaluator = EvaluationFramework(self.results_dir)
        self.visualizer = MEPDesignVisualizer()
        
        # Training state
        self.agents = {}
        self.training_history = {}
        
    def create_agents(self) -> Dict[str, Any]:
        """Create RL agents based on configuration."""
        agents = {}
        
        # Get state and action dimensions from a sample scenario
        sample_config = self.scenario_generator.get_scenario('S1')
        temp_env = self.scenario_evaluator.create_environment('S1')
        state_dim = len(temp_env._get_state())
        action_dim = temp_env.action_space.n_actions
        
        print(f"State dimension: {state_dim}")
        print(f"Action dimension: {action_dim}")
        
        # Create agents based on configuration
        if self.config.get('train_ddqn', True):
            agents['DDQN'] = DDQNAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                lr=self.config.get('learning_rate', 3e-4),
                gamma=self.config.get('gamma', 0.99),
                epsilon=self.config.get('epsilon', 1.0),
                epsilon_min=self.config.get('epsilon_min', 0.01),
                epsilon_decay=self.config.get('epsilon_decay', 0.995),
                buffer_size=self.config.get('buffer_size', 100000),
                batch_size=self.config.get('batch_size', 64),
                target_update=self.config.get('target_update', 1000),
                use_noisy=self.config.get('use_noisy', True)
            )
        
        if self.config.get('train_qr_dqn', True):
            agents['QR_DQN'] = QR_DQNAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                lr=self.config.get('learning_rate', 3e-4),
                gamma=self.config.get('gamma', 0.99),
                num_quantiles=self.config.get('num_quantiles', 200),
                buffer_size=self.config.get('buffer_size', 100000),
                batch_size=self.config.get('batch_size', 64),
                target_update=self.config.get('target_update', 1000)
            )
        
        if self.config.get('train_recurrent_qr_dqn', True):
            agents['Recurrent_QR_DQN'] = RecurrentQR_DQNAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                lr=self.config.get('learning_rate', 3e-4),
                gamma=self.config.get('gamma', 0.99),
                num_quantiles=self.config.get('num_quantiles', 200),
                buffer_size=self.config.get('buffer_size', 100000),
                batch_size=self.config.get('batch_size', 64),
                target_update=self.config.get('target_update', 1000),
                sequence_length=self.config.get('sequence_length', 10)
            )
        
        self.agents = agents
        print(f"Created {len(agents)} agents: {list(agents.keys())}")
        
        return agents
    
    def train_agent(self, agent_name: str, agent, scenarios: List[str], 
                   num_episodes: int = 1000) -> Dict[str, Any]:
        """Train a single agent on multiple scenarios."""
        
        print(f"\n{'='*60}")
        print(f"Training {agent_name}")
        print(f"{'='*60}")
        
        training_history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'training_losses': [],
            'epsilon_values': [],
            'episode_metrics': []
        }
        
        # Curriculum learning: start with simple scenarios
        scenario_difficulty = {}
        for scenario_id in scenarios:
            config = self.scenario_generator.get_scenario(scenario_id)
            scenario_difficulty[scenario_id] = config.difficulty_level
        
        # Sort scenarios by difficulty
        sorted_scenarios = sorted(scenarios, key=lambda x: scenario_difficulty[x])
        
        episodes_per_scenario = num_episodes // len(scenarios)
        
        for scenario_idx, scenario_id in enumerate(sorted_scenarios):
            print(f"\nTraining on scenario {scenario_id} (episodes {episode_idx * episodes_per_scenario + 1}-{(episode_idx + 1) * episodes_per_scenario})")
            
            config = self.scenario_generator.get_scenario(scenario_id)
            env = self.scenario_evaluator.create_environment(scenario_id)
            
            for episode in range(episodes_per_scenario):
                state = env.reset(config.utilities)
                episode_reward = 0
                episode_length = 0
                
                hidden = None  # For recurrent agents
                
                while not env.done:
                    valid_actions = env.action_space.get_valid_actions(env._get_state())
                    
                    if not valid_actions:
                        break
                    
                    # Select action
                    if hasattr(agent, 'select_action') and 'hidden' in agent.select_action.__code__.co_varnames:
                        action, hidden = agent.select_action(state, valid_actions, hidden)
                    else:
                        action = agent.select_action(state, valid_actions)
                    
                    next_state, reward, done, info = env.step(action)
                    
                    # Store experience
                    if hasattr(agent, 'store_experience'):
                        agent.store_experience(state, action, reward, next_state, done)
                    
                    # Train agent
                    if hasattr(agent, 'train') and len(agent.replay_buffer) > agent.batch_size:
                        training_metrics = agent.train()
                        if training_metrics:
                            training_history['training_losses'].append(training_metrics.get('loss', 0))
                            if 'epsilon' in training_metrics:
                                training_history['epsilon_values'].append(training_metrics['epsilon'])
                    
                    state = next_state
                    episode_reward += reward
                    episode_length += 1
                
                # Record episode metrics
                training_history['episode_rewards'].append(episode_reward)
                training_history['episode_lengths'].append(episode_length)
                
                # Get final performance metrics
                metrics = env.get_performance_metrics()
                training_history['episode_metrics'].append({
                    'scenario_id': scenario_id,
                    'episode': episode,
                    'reward': episode_reward,
                    'length': episode_length,
                    'support_coverage': metrics['support_coverage'],
                    'material_efficiency': metrics['material_efficiency'],
                    'structural_stability': metrics['structural_stability'],
                    'constraint_violations': metrics['constraint_violations'],
                    'total_cost': metrics['total_cost']
                })
                
                # Log progress
                if episode % 50 == 0:
                    avg_reward = np.mean(training_history['episode_rewards'][-50:])
                    print(f"  Episode {episode}: Avg Reward = {avg_reward:.2f}, "
                          f"Support Coverage = {metrics['support_coverage']:.2f}")
        
        # Save training history
        training_history_path = os.path.join(self.results_dir, f'{agent_name}_training_history.json')
        with open(training_history_path, 'w') as f:
            json.dump(training_history, f, indent=2)
        
        # Save agent checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, f'{agent_name}_final.pth')
        torch.save(agent.q_network.state_dict(), checkpoint_path)
        
        print(f"Training completed for {agent_name}")
        print(f"Final average reward: {np.mean(training_history['episode_rewards'][-100:]):.2f}")
        
        return training_history
    
    def train_all_agents(self, scenarios: List[str], num_episodes: int = 1000):
        """Train all agents on the specified scenarios."""
        
        if not self.agents:
            self.create_agents()
        
        for agent_name, agent in self.agents.items():
            training_history = self.train_agent(agent_name, agent, scenarios, num_episodes)
            self.training_history[agent_name] = training_history
    
    def evaluate_agents(self, scenarios: List[str], num_episodes: int = 50) -> Dict[str, Dict[str, EvaluationMetrics]]:
        """Evaluate all trained agents on the specified scenarios."""
        
        if not self.agents:
            print("No agents available. Loading from checkpoints...")
            self.load_agents_from_checkpoints()
        
        print(f"\n{'='*60}")
        print("Evaluating Agents")
        print(f"{'='*60}")
        
        all_results = {}
        
        for agent_name, agent in self.agents.items():
            print(f"\nEvaluating {agent_name}...")
            results = self.evaluator.evaluate_agent(agent, agent_name, num_episodes, scenarios)
            all_results[agent_name] = results
        
        return all_results
    
    def load_agents_from_checkpoints(self):
        """Load trained agents from checkpoint files."""
        self.create_agents()  # Create agent architectures
        
        for agent_name, agent in self.agents.items():
            checkpoint_path = os.path.join(self.checkpoint_dir, f'{agent_name}_final.pth')
            if os.path.exists(checkpoint_path):
                agent.q_network.load_state_dict(torch.load(checkpoint_path))
                print(f"Loaded checkpoint for {agent_name}")
            else:
                print(f"No checkpoint found for {agent_name}")
    
    def generate_reports(self, evaluation_results: Dict[str, Dict[str, EvaluationMetrics]]):
        """Generate comprehensive evaluation reports and visualizations."""
        
        print(f"\n{'='*60}")
        print("Generating Reports and Visualizations")
        print(f"{'='*60}")
        
        # Compare agents
        comparison_results = self.evaluator.compare_agents(evaluation_results)
        
        # Generate text report
        report = self.evaluator.generate_evaluation_report(evaluation_results, comparison_results)
        report_path = os.path.join(self.results_dir, f'evaluation_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
        with open(report_path, 'w') as f:
            f.write(report)
        print(f"Text report saved to: {report_path}")
        
        # Generate performance comparison plots
        plot_path = os.path.join(self.results_dir, f'performance_comparison_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
        self.evaluator.plot_evaluation_results(evaluation_results, plot_path)
        print(f"Performance plots saved to: {plot_path}")
        
        # Generate learning curve plots
        for agent_name, history in self.training_history.items():
            learning_data = {agent_name: history['episode_rewards']}
            curve_path = os.path.join(self.results_dir, f'{agent_name}_learning_curve.png')
            self.visualizer.visualize_learning_curve(learning_data, f'{agent_name} Learning Curve', curve_path)
            print(f"Learning curve for {agent_name} saved to: {curve_path}")
        
        # Generate design visualizations for best performing agent
        best_agent = self._find_best_agent(evaluation_results)
        print(f"\nBest performing agent: {best_agent}")
        
        # Visualize designs for each scenario
        for scenario_id in evaluation_results[best_agent].keys():
            self._visualize_best_design(best_agent, scenario_id)
        
        # Generate comprehensive report
        self._generate_comprehensive_report(evaluation_results, comparison_results)
    
    def _find_best_agent(self, evaluation_results: Dict[str, Dict[str, EvaluationMetrics]]) -> str:
        """Find the best performing agent based on average reward."""
        agent_scores = {}
        
        for agent_name, scenario_results in evaluation_results.items():
            scores = [metrics.mean_reward for metrics in scenario_results.values()]
            agent_scores[agent_name] = np.mean(scores)
        
        return max(agent_scores, key=agent_scores.get)
    
    def _visualize_best_design(self, agent_name: str, scenario_id: str):
        """Visualize the best design for a specific scenario."""
        agent = self.agents[agent_name]
        config = self.scenario_generator.get_scenario(scenario_id)
        env = self.scenario_evaluator.create_environment(scenario_id)
        
        # Run one episode to get the design
        state = env.reset(config.utilities)
        hidden = None
        
        while not env.done:
            valid_actions = env.action_space.get_valid_actions(env._get_state())
            if not valid_actions:
                break
            
            if hasattr(agent, 'select_action') and 'hidden' in agent.select_action.__code__.co_varnames:
                action, hidden = agent.select_action(state, valid_actions, hidden)
            else:
                action = agent.select_action(state, valid_actions)
            
            next_state, reward, done, info = env.step(action)
            state = next_state
        
        # Visualize the design
        design_path = os.path.join(self.results_dir, f'{agent_name}_{scenario_id}_design.png')
        self.visualizer.visualize_design(env, scenario_id, f'{agent_name} - {scenario_id} Design', design_path)
        print(f"Design visualization for {agent_name} on {scenario_id} saved to: {design_path}")
    
    def _generate_comprehensive_report(self, evaluation_results: Dict[str, Dict[str, EvaluationMetrics]], 
                                     comparison_results: Dict[str, Any]):
        """Generate a comprehensive report with all results."""
        
        # Create comprehensive visualization
        best_agent = self._find_best_agent(evaluation_results)
        
        # Prepare learning data
        learning_data = {}
        for agent_name, history in self.training_history.items():
            learning_data[agent_name] = history['episode_rewards']
        
        # Prepare performance data for best agent
        performance_data = {}
        for agent_name in evaluation_results.keys():
            scores = [metrics.mean_reward for metrics in evaluation_results[agent_name].values()]
            performance_data[agent_name] = np.mean(scores)
        
        # Get a sample environment for comprehensive report
        sample_env = self.scenario_evaluator.create_environment('S1')
        config = self.scenario_generator.get_scenario('S1')
        sample_env.reset(config.utilities)
        
        # Create comprehensive report
        report_path = os.path.join(self.results_dir, f'comprehensive_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
        self.visualizer.create_comprehensive_report(sample_env, 'S1', learning_data, performance_data, report_path)
        print(f"Comprehensive report saved to: {report_path}")

def create_default_config() -> Dict[str, Any]:
    """Create default configuration for training."""
    return {
        'results_dir': 'results',
        'checkpoint_dir': 'checkpoints',
        'learning_rate': 3e-4,
        'gamma': 0.99,
        'epsilon': 1.0,
        'epsilon_min': 0.01,
        'epsilon_decay': 0.995,
        'buffer_size': 100000,
        'batch_size': 64,
        'target_update': 1000,
        'use_noisy': True,
        'num_quantiles': 200,
        'sequence_length': 10,
        'train_ddqn': True,
        'train_qr_dqn': True,
        'train_recurrent_qr_dqn': True
    }

def main():
    """Main function to run the training and evaluation pipeline."""
    
    parser = argparse.ArgumentParser(description='MEP Support Assembly Design - Training and Evaluation')
    parser.add_argument('--mode', type=str, choices=['train', 'evaluate', 'both'], default='both',
                       help='Mode to run: train, evaluate, or both')
    parser.add_argument('--scenarios', type=str, nargs='+', 
                       default=['S1', 'S2', 'S3', 'S4'],
                       help='Scenarios to use for training/evaluation')
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of training episodes per scenario')
    parser.add_argument('--eval_episodes', type=int, default=50,
                       help='Number of evaluation episodes per scenario')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file')
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        config = create_default_config()
    
    print("MEP Support Assembly Design - Training and Evaluation Pipeline")
    print("=" * 70)
    print(f"Mode: {args.mode}")
    print(f"Scenarios: {args.scenarios}")
    print(f"Training episodes: {args.episodes}")
    print(f"Evaluation episodes: {args.eval_episodes}")
    print("=" * 70)
    
    # Create pipeline
    pipeline = MEPTrainingPipeline(config)
    
    if args.mode in ['train', 'both']:
        # Training phase
        print("\nStarting training phase...")
        pipeline.train_all_agents(args.scenarios, args.episodes)
    
    if args.mode in ['evaluate', 'both']:
        # Evaluation phase
        print("\nStarting evaluation phase...")
        evaluation_results = pipeline.evaluate_agents(args.scenarios, args.eval_episodes)
        
        # Generate reports
        pipeline.generate_reports(evaluation_results)
    
    print("\nPipeline completed successfully!")
    print(f"Results saved in: {pipeline.results_dir}")
    print(f"Checkpoints saved in: {pipeline.checkpoint_dir}")

if __name__ == "__main__":
    main()


