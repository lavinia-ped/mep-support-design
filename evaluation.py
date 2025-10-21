"""
Evaluation framework and metrics for MEP Support Assembly Design.
Implements comprehensive evaluation metrics and comparison tools.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
from dataclasses import dataclass
import json
from datetime import datetime
import os

from scenarios import ScenarioEvaluator, ScenarioGenerator
from mep_environment import MEPEnvironment
from components import ComponentCatalog

@dataclass
class EvaluationMetrics:
    """Comprehensive evaluation metrics for MEP design performance."""
    
    # Basic performance metrics
    mean_reward: float
    std_reward: float
    success_rate: float
    mean_episode_length: float
    
    # Design quality metrics
    feasibility_rate: float
    constraint_violations: float
    material_efficiency: float
    structural_stability: float
    
    # Cost and efficiency metrics
    total_cost: float
    component_count: float
    anchor_count: float
    material_usage: float
    
    # Robustness metrics
    performance_variance: float
    worst_case_performance: float
    best_case_performance: float
    
    # Learning efficiency metrics
    convergence_episodes: int
    sample_efficiency: float
    learning_stability: float

class EvaluationFramework:
    """Comprehensive evaluation framework for MEP design agents."""
    
    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        self.scenario_evaluator = ScenarioEvaluator()
        self.scenario_generator = ScenarioGenerator()
        self.catalog = ComponentCatalog()
        
        # Create results directory
        os.makedirs(results_dir, exist_ok=True)
        
        # Evaluation history
        self.evaluation_history = []
    
    def evaluate_agent(self, agent, agent_name: str, num_episodes: int = 20, 
                      scenarios: Optional[List[str]] = None) -> Dict[str, EvaluationMetrics]:
        """Evaluate an agent across multiple scenarios."""
        
        if scenarios is None:
            scenarios = list(self.scenario_generator.get_all_scenarios().keys())
        
        results = {}
        
        print(f"Evaluating agent: {agent_name}")
        print(f"Scenarios: {scenarios}")
        print(f"Episodes per scenario: {num_episodes}")
        print("="*60)
        
        for scenario_id in scenarios:
            print(f"Evaluating scenario {scenario_id}...")
            
            # Run evaluation
            scenario_results = self._evaluate_scenario_detailed(agent, scenario_id, num_episodes)
            results[scenario_id] = scenario_results
            
            print(f"  Mean Reward: {scenario_results.mean_reward:.2f} ± {scenario_results.std_reward:.2f}")
            print(f"  Success Rate: {scenario_results.success_rate:.2f}")
            print(f"  Material Efficiency: {scenario_results.material_efficiency:.2f}")
            print(f"  Structural Stability: {scenario_results.structural_stability:.2f}")
        
        # Store results
        self._store_evaluation_results(agent_name, results)
        
        return results
    
    def _evaluate_scenario_detailed(self, agent, scenario_id: str, num_episodes: int) -> EvaluationMetrics:
        """Detailed evaluation of an agent on a specific scenario."""
        
        config = self.scenario_generator.get_scenario(scenario_id)
        env = self.scenario_evaluator.create_environment(scenario_id)
        
        # Performance tracking
        episode_rewards = []
        episode_lengths = []
        success_rates = []
        feasibility_rates = []
        constraint_violations = []
        material_efficiencies = []
        structural_stabilities = []
        total_costs = []
        component_counts = []
        anchor_counts = []
        material_usages = []
        
        # Learning curve tracking
        learning_rewards = []
        
        for episode in range(num_episodes):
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
                
                # Store experience for training
                if hasattr(agent, 'store_experience'):
                    agent.store_experience(state, action, reward, next_state, done)
                
                # Train agent
                if hasattr(agent, 'train'):
                    training_metrics = agent.train()
                    if training_metrics and episode % 10 == 0:  # Log every 10 episodes
                        learning_rewards.append(episode_reward)
                
                state = next_state
                episode_reward += reward
                episode_length += 1
            
            # Collect episode metrics
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            # Get final performance metrics
            metrics = env.get_performance_metrics()
            
            success_rates.append(metrics['support_coverage'])
            feasibility_rates.append(1.0 if metrics['constraint_violations'] == 0 else 0.0)
            constraint_violations.append(metrics['constraint_violations'])
            material_efficiencies.append(metrics['material_efficiency'])
            structural_stabilities.append(metrics['structural_stability'])
            total_costs.append(metrics['total_cost'])
            component_counts.append(metrics['component_count'])
            
            # Calculate additional metrics
            anchor_count = sum(1 for comp in env.placed_components 
                             if comp.anchor_type.value.startswith('HIT-HY'))
            anchor_counts.append(anchor_count)
            
            material_usage = sum(self.catalog.get_properties(comp.component_type).weight 
                               for comp in env.placed_components)
            material_usages.append(material_usage)
        
        # Calculate aggregate metrics
        mean_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)
        
        # Performance variance (robustness metric)
        performance_variance = np.var(episode_rewards)
        worst_case_performance = np.min(episode_rewards)
        best_case_performance = np.max(episode_rewards)
        
        # Learning efficiency metrics
        convergence_episodes = self._calculate_convergence_episodes(learning_rewards)
        sample_efficiency = self._calculate_sample_efficiency(learning_rewards)
        learning_stability = self._calculate_learning_stability(learning_rewards)
        
        return EvaluationMetrics(
            mean_reward=mean_reward,
            std_reward=std_reward,
            success_rate=np.mean(success_rates),
            mean_episode_length=np.mean(episode_lengths),
            feasibility_rate=np.mean(feasibility_rates),
            constraint_violations=np.mean(constraint_violations),
            material_efficiency=np.mean(material_efficiencies),
            structural_stability=np.mean(structural_stabilities),
            total_cost=np.mean(total_costs),
            component_count=np.mean(component_counts),
            anchor_count=np.mean(anchor_counts),
            material_usage=np.mean(material_usages),
            performance_variance=performance_variance,
            worst_case_performance=worst_case_performance,
            best_case_performance=best_case_performance,
            convergence_episodes=convergence_episodes,
            sample_efficiency=sample_efficiency,
            learning_stability=learning_stability
        )
    
    def _calculate_convergence_episodes(self, learning_rewards: List[float]) -> int:
        """Calculate number of episodes to convergence."""
        if len(learning_rewards) < 10:
            return len(learning_rewards)
        
        # Use moving average to detect convergence
        window_size = min(10, len(learning_rewards) // 3)
        moving_avg = np.convolve(learning_rewards, np.ones(window_size)/window_size, mode='valid')
        
        # Find where moving average stabilizes
        for i in range(len(moving_avg) - 5):
            recent_avg = np.mean(moving_avg[i:i+5])
            if abs(recent_avg - moving_avg[i]) < 0.1:  # Convergence threshold
                return i + window_size
        
        return len(learning_rewards)
    
    def _calculate_sample_efficiency(self, learning_rewards: List[float]) -> float:
        """Calculate sample efficiency (area under learning curve)."""
        if len(learning_rewards) < 2 or len(learning_rewards) == 0:
            return 0.0
        
        # Normalize rewards to [0, 1]
        min_reward = min(learning_rewards)
        max_reward = max(learning_rewards)
        if max_reward == min_reward:
            return 0.0
        
        normalized_rewards = [(r - min_reward) / (max_reward - min_reward) for r in learning_rewards]
        
        # Calculate area under curve
        if len(normalized_rewards) == 0:
            return 0.0
        auc = np.trapz(normalized_rewards, dx=1)
        return auc / len(normalized_rewards)  # Normalize by episode count
    
    def _calculate_learning_stability(self, learning_rewards: List[float]) -> float:
        """Calculate learning stability (inverse of variance in later episodes)."""
        if len(learning_rewards) < 10:
            return 1.0
        
        # Use last 30% of episodes
        last_episodes = learning_rewards[int(0.7 * len(learning_rewards)):]
        variance = np.var(last_episodes)
        
        # Convert to stability metric (higher is more stable)
        stability = 1.0 / (1.0 + variance)
        return stability
    
    def compare_agents(self, agent_results: Dict[str, Dict[str, EvaluationMetrics]]) -> Dict[str, Any]:
        """Compare multiple agents across scenarios."""
        
        comparison_results = {}
        
        # Aggregate metrics across scenarios
        for metric_name in ['mean_reward', 'success_rate', 'material_efficiency', 'structural_stability']:
            metric_comparison = {}
            
            for agent_name, scenario_results in agent_results.items():
                metric_values = []
                for scenario_id, metrics in scenario_results.items():
                    metric_values.append(getattr(metrics, metric_name))
                
                metric_comparison[agent_name] = {
                    'mean': np.mean(metric_values),
                    'std': np.std(metric_values),
                    'values': metric_values
                }
            
            comparison_results[metric_name] = metric_comparison
        
        # Ranking analysis
        rankings = self._calculate_rankings(agent_results)
        comparison_results['rankings'] = rankings
        
        # Statistical significance testing
        significance_tests = self._perform_significance_tests(agent_results)
        comparison_results['significance_tests'] = significance_tests
        
        return comparison_results
    
    def _calculate_rankings(self, agent_results: Dict[str, Dict[str, EvaluationMetrics]]) -> Dict[str, Dict[str, int]]:
        """Calculate agent rankings across scenarios."""
        rankings = {}
        
        for scenario_id in list(agent_results.values())[0].keys():
            scenario_rankings = {}
            
            # Get mean rewards for this scenario
            scenario_rewards = {}
            for agent_name, scenario_results in agent_results.items():
                scenario_rewards[agent_name] = scenario_results[scenario_id].mean_reward
            
            # Rank agents by mean reward
            sorted_agents = sorted(scenario_rewards.items(), key=lambda x: x[1], reverse=True)
            for rank, (agent_name, _) in enumerate(sorted_agents, 1):
                scenario_rankings[agent_name] = rank
            
            rankings[scenario_id] = scenario_rankings
        
        return rankings
    
    def _perform_significance_tests(self, agent_results: Dict[str, Dict[str, EvaluationMetrics]]) -> Dict[str, Any]:
        """Perform statistical significance tests between agents."""
        # Simplified significance testing (would use proper statistical tests in practice)
        significance_results = {}
        
        agent_names = list(agent_results.keys())
        
        for i, agent1 in enumerate(agent_names):
            for agent2 in agent_names[i+1:]:
                # Compare mean rewards across scenarios
                agent1_rewards = []
                agent2_rewards = []
                
                for scenario_id in agent_results[agent1].keys():
                    agent1_rewards.append(agent_results[agent1][scenario_id].mean_reward)
                    agent2_rewards.append(agent_results[agent2][scenario_id].mean_reward)
                
                # Simple t-test approximation
                mean_diff = np.mean(agent1_rewards) - np.mean(agent2_rewards)
                std_diff = np.sqrt(np.var(agent1_rewards) + np.var(agent2_rewards))
                
                if std_diff > 0:
                    t_stat = mean_diff / std_diff
                    significant = abs(t_stat) > 2.0  # Simplified threshold
                else:
                    significant = False
                
                significance_results[f"{agent1}_vs_{agent2}"] = {
                    'mean_difference': mean_diff,
                    't_statistic': t_stat if std_diff > 0 else 0,
                    'significant': significant
                }
        
        return significance_results
    
    def generate_evaluation_report(self, agent_results: Dict[str, Dict[str, EvaluationMetrics]], 
                                 comparison_results: Dict[str, Any]) -> str:
        """Generate comprehensive evaluation report."""
        
        report = []
        report.append("MEP Support Assembly Design - Evaluation Report")
        report.append("=" * 60)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Agent comparison summary
        report.append("Agent Comparison Summary")
        report.append("-" * 30)
        
        for metric_name, metric_data in comparison_results.items():
            if metric_name in ['rankings', 'significance_tests']:
                continue
                
            report.append(f"\n{metric_name.replace('_', ' ').title()}:")
            for agent_name, stats in metric_data.items():
                report.append(f"  {agent_name}: {stats['mean']:.3f} ± {stats['std']:.3f}")
        
        # Scenario-specific analysis
        report.append("\nScenario-Specific Analysis")
        report.append("-" * 30)
        
        scenarios = list(agent_results.values())[0].keys()
        for scenario_id in scenarios:
            report.append(f"\nScenario {scenario_id}:")
            
            # Get scenario info
            config = self.scenario_generator.get_scenario(scenario_id)
            report.append(f"  Name: {config.name}")
            report.append(f"  Difficulty: {config.difficulty_level}")
            report.append(f"  Utilities: {len(config.utilities)}")
            
            # Agent performance
            for agent_name, scenario_results in agent_results.items():
                metrics = scenario_results[scenario_id]
                report.append(f"  {agent_name}:")
                report.append(f"    Reward: {metrics.mean_reward:.2f} ± {metrics.std_reward:.2f}")
                report.append(f"    Success Rate: {metrics.success_rate:.2f}")
                report.append(f"    Material Efficiency: {metrics.material_efficiency:.2f}")
                report.append(f"    Structural Stability: {metrics.structural_stability:.2f}")
        
        # Rankings
        if 'rankings' in comparison_results:
            report.append("\nAgent Rankings by Scenario")
            report.append("-" * 30)
            
            for scenario_id, rankings in comparison_results['rankings'].items():
                report.append(f"\n{scenario_id}:")
                sorted_rankings = sorted(rankings.items(), key=lambda x: x[1])
                for agent_name, rank in sorted_rankings:
                    report.append(f"  {rank}. {agent_name}")
        
        return "\n".join(report)
    
    def plot_evaluation_results(self, agent_results: Dict[str, Dict[str, EvaluationMetrics]], 
                              save_path: Optional[str] = None):
        """Create comprehensive evaluation plots."""
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('MEP Support Assembly Design - Evaluation Results', fontsize=16)
        
        # Prepare data for plotting
        scenarios = list(agent_results.values())[0].keys()
        agent_names = list(agent_results.keys())
        
        # 1. Mean Reward Comparison
        ax1 = axes[0, 0]
        reward_data = []
        for agent_name in agent_names:
            rewards = [agent_results[agent_name][s].mean_reward for s in scenarios]
            reward_data.append(rewards)
        
        ax1.boxplot(reward_data, labels=agent_names)
        ax1.set_title('Mean Reward Distribution')
        ax1.set_ylabel('Mean Reward')
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Success Rate Comparison
        ax2 = axes[0, 1]
        success_data = []
        for agent_name in agent_names:
            success_rates = [agent_results[agent_name][s].success_rate for s in scenarios]
            success_data.append(success_rates)
        
        ax2.boxplot(success_data, labels=agent_names)
        ax2.set_title('Success Rate Distribution')
        ax2.set_ylabel('Success Rate')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. Material Efficiency Comparison
        ax3 = axes[0, 2]
        efficiency_data = []
        for agent_name in agent_names:
            efficiencies = [agent_results[agent_name][s].material_efficiency for s in scenarios]
            efficiency_data.append(efficiencies)
        
        ax3.boxplot(efficiency_data, labels=agent_names)
        ax3.set_title('Material Efficiency Distribution')
        ax3.set_ylabel('Material Efficiency')
        ax3.tick_params(axis='x', rotation=45)
        
        # 4. Performance vs Difficulty
        ax4 = axes[1, 0]
        difficulty_levels = []
        agent_performance = {agent: [] for agent in agent_names}
        
        for scenario_id in scenarios:
            config = self.scenario_generator.get_scenario(scenario_id)
            difficulty_levels.append(config.difficulty_level)
            
            for agent_name in agent_names:
                performance = agent_results[agent_name][scenario_id].mean_reward
                agent_performance[agent_name].append(performance)
        
        for agent_name in agent_names:
            ax4.scatter(difficulty_levels, agent_performance[agent_name], 
                       label=agent_name, alpha=0.7, s=60)
        
        ax4.set_title('Performance vs Difficulty Level')
        ax4.set_xlabel('Difficulty Level')
        ax4.set_ylabel('Mean Reward')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Structural Stability vs Material Efficiency
        ax5 = axes[1, 1]
        for agent_name in agent_names:
            stability = [agent_results[agent_name][s].structural_stability for s in scenarios]
            efficiency = [agent_results[agent_name][s].material_efficiency for s in scenarios]
            ax5.scatter(efficiency, stability, label=agent_name, alpha=0.7, s=60)
        
        ax5.set_title('Structural Stability vs Material Efficiency')
        ax5.set_xlabel('Material Efficiency')
        ax5.set_ylabel('Structural Stability')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. Learning Efficiency Comparison
        ax6 = axes[1, 2]
        learning_data = []
        for agent_name in agent_names:
            sample_eff = [agent_results[agent_name][s].sample_efficiency for s in scenarios]
            learning_data.append(sample_eff)
        
        ax6.boxplot(learning_data, labels=agent_names)
        ax6.set_title('Learning Efficiency Distribution')
        ax6.set_ylabel('Sample Efficiency')
        ax6.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def _store_evaluation_results(self, agent_name: str, results: Dict[str, EvaluationMetrics]):
        """Store evaluation results to file."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{agent_name}_evaluation_{timestamp}.json"
        filepath = os.path.join(self.results_dir, filename)
        
        # Convert results to serializable format
        serializable_results = {}
        for scenario_id, metrics in results.items():
            serializable_results[scenario_id] = {
                'mean_reward': metrics.mean_reward,
                'std_reward': metrics.std_reward,
                'success_rate': metrics.success_rate,
                'mean_episode_length': metrics.mean_episode_length,
                'feasibility_rate': metrics.feasibility_rate,
                'constraint_violations': metrics.constraint_violations,
                'material_efficiency': metrics.material_efficiency,
                'structural_stability': metrics.structural_stability,
                'total_cost': metrics.total_cost,
                'component_count': metrics.component_count,
                'anchor_count': metrics.anchor_count,
                'material_usage': metrics.material_usage,
                'performance_variance': metrics.performance_variance,
                'worst_case_performance': metrics.worst_case_performance,
                'best_case_performance': metrics.best_case_performance,
                'convergence_episodes': metrics.convergence_episodes,
                'sample_efficiency': metrics.sample_efficiency,
                'learning_stability': metrics.learning_stability
            }
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Results saved to: {filepath}")

# Example usage
if __name__ == "__main__":
    # Create evaluation framework
    evaluator = EvaluationFramework()
    
    # Example evaluation (would use real agents in practice)
    print("Evaluation Framework created successfully!")
    print(f"Available scenarios: {list(evaluator.scenario_generator.get_all_scenarios().keys())}")
    
    # Test scenario summary
    summary = evaluator.scenario_generator.get_scenario_summary()
    print("\nScenario Summary:")
    for scenario_id, info in summary.items():
        print(f"{scenario_id}: {info['name']} (Difficulty: {info['difficulty_level']})")
