"""
Visualization tools for MEP Support Assembly Design results.
Provides comprehensive visualization of design solutions, learning curves, and performance metrics.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
import numpy as np
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import pandas as pd
from dataclasses import dataclass
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap

from mep_environment import MEPEnvironment, Utility, UtilityType, PlacedComponent
from components import ComponentType, ComponentCatalog
from scenarios import ScenarioGenerator

class MEPDesignVisualizer:
    """Visualizes MEP support assembly designs and performance metrics."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        self.catalog = ComponentCatalog()
        self.scenario_generator = ScenarioGenerator()
        
        # Color schemes
        self.utility_colors = {
            UtilityType.HVAC_DUCT: '#FF6B6B',
            UtilityType.ELECTRICAL_CONDUIT: '#4ECDC4',
            UtilityType.PLUMBING_PIPE: '#45B7D1',
            UtilityType.FIRE_SUPPRESSION: '#96CEB4'
        }
        
        self.component_colors = {
            'channel': '#8B4513',
            'bracket': '#A0522D',
            'anchor': '#D2691E',
            'rod': '#CD853F'
        }
        
        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
    
    def visualize_design(self, env: MEPEnvironment, scenario_id: str, 
                        title: str = "MEP Support Assembly Design",
                        save_path: Optional[str] = None, show_metrics: bool = True) -> plt.Figure:
        """Visualize a complete MEP support assembly design."""
        
        fig, ax = plt.subplots(1, 1, figsize=self.figsize)
        
        # Get scenario configuration
        config = self.scenario_generator.get_scenario(scenario_id)
        
        # Set up the plot area
        self._setup_plot_area(ax, config)
        
        # Draw utilities
        self._draw_utilities(ax, env.utilities, env.support_coverage)
        
        # Draw placed components
        self._draw_components(ax, env.placed_components, config.cell_size)
        
        # Draw connections
        self._draw_connections(ax, env.placed_components, config.cell_size)
        
        # Draw constraint violations
        self._draw_constraint_violations(ax, env.constraint_violations, config.cell_size)
        
        # Add title and legend
        ax.set_title(title, fontsize=16, fontweight='bold')
        self._add_legend(ax)
        
        # Add metrics if requested
        if show_metrics:
            self._add_metrics_text(ax, env.get_performance_metrics())
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def _setup_plot_area(self, ax, config):
        """Set up the plot area with grid and boundaries."""
        max_x = config.grid_size[0] * config.cell_size
        max_y = config.grid_size[1] * config.cell_size
        
        ax.set_xlim(0, max_x)
        ax.set_ylim(0, max_y)
        ax.set_xlabel('X (mm)', fontsize=12)
        ax.set_ylabel('Y (mm)', fontsize=12)
        
        # Add grid
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_aspect('equal')
        
        # Add boundary
        boundary = Rectangle((0, 0), max_x, max_y, 
                           linewidth=2, edgecolor='black', facecolor='none')
        ax.add_patch(boundary)
    
    def _draw_utilities(self, ax, utilities: List[Utility], support_coverage: Dict[int, bool]):
        """Draw MEP utilities with support status."""
        for i, utility in enumerate(utilities):
            color = self.utility_colors[utility.utility_type]
            alpha = 0.8 if support_coverage[i] else 0.4
            
            # Draw utility rectangle
            x, y = utility.position
            width, height = utility.dimensions
            rect = Rectangle((x - width/2, y - height/2), width, height,
                           facecolor=color, edgecolor='black', linewidth=2,
                           alpha=alpha, zorder=2)
            ax.add_patch(rect)
            
            # Draw clearance zone
            clearance_circle = Circle(utility.position, utility.clearance_required,
                                    facecolor='none', edgecolor=color, linewidth=1,
                                    alpha=0.3, linestyle='--', zorder=1)
            ax.add_patch(clearance_circle)
            
            # Add utility label
            ax.text(x, y, f'{utility.utility_type.value.replace("_", " ").title()}\n{i}',
                   ha='center', va='center', fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
            
            # Add support status indicator
            status = "✓" if support_coverage[i] else "✗"
            status_color = 'green' if support_coverage[i] else 'red'
            ax.text(x + width/2 + 10, y, status, fontsize=16, color=status_color,
                   fontweight='bold')
    
    def _draw_components(self, ax, components: List[PlacedComponent], cell_size: float):
        """Draw placed support components."""
        for i, component in enumerate(components):
            x, y = component.position
            pos_x = x * cell_size
            pos_y = y * cell_size
            
            # Determine component type and color
            component_type = component.component_type.value
            
            if 'C41' in component_type:
                color = self.component_colors['channel']
                shape = 'rectangle'
            elif 'bracket' in component_type:
                color = self.component_colors['bracket']
                shape = 'triangle'
            elif 'HIT-HY' in component_type:
                color = self.component_colors['anchor']
                shape = 'circle'
            elif 'rod' in component_type:
                color = self.component_colors['rod']
                shape = 'line'
            else:
                color = 'gray'
                shape = 'square'
            
            # Draw component based on type
            if shape == 'rectangle':
                rect = Rectangle((pos_x - 10, pos_y - 5), 20, 10,
                               facecolor=color, edgecolor='black', linewidth=1,
                               alpha=0.8, zorder=3)
                ax.add_patch(rect)
            elif shape == 'triangle':
                triangle = plt.Polygon([(pos_x, pos_y + 8), (pos_x - 6, pos_y - 4), (pos_x + 6, pos_y - 4)],
                                     facecolor=color, edgecolor='black', linewidth=1,
                                     alpha=0.8, zorder=3)
                ax.add_patch(triangle)
            elif shape == 'circle':
                circle = Circle((pos_x, pos_y), 6, facecolor=color, edgecolor='black',
                              linewidth=1, alpha=0.8, zorder=3)
                ax.add_patch(circle)
            else:  # square
                rect = Rectangle((pos_x - 5, pos_y - 5), 10, 10,
                               facecolor=color, edgecolor='black', linewidth=1,
                               alpha=0.8, zorder=3)
                ax.add_patch(rect)
            
            # Add component label
            ax.text(pos_x, pos_y - 15, f'{i}', ha='center', va='top', fontsize=8,
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
            
            # Add orientation indicator
            if component.orientation != 0:
                angle_rad = np.radians(component.orientation)
                end_x = pos_x + 15 * np.cos(angle_rad)
                end_y = pos_y + 15 * np.sin(angle_rad)
                ax.arrow(pos_x, pos_y, end_x - pos_x, end_y - pos_y,
                        head_width=3, head_length=3, fc=color, ec=color, alpha=0.6)
    
    def _draw_connections(self, ax, components: List[PlacedComponent], cell_size: float):
        """Draw connections between components."""
        for i, component in enumerate(components):
            x, y = component.position
            pos_x = x * cell_size
            pos_y = y * cell_size
            
            # Draw connections to other components
            for connected_idx in component.connections:
                if connected_idx < len(components):
                    connected = components[connected_idx]
                    conn_x = connected.position[0] * cell_size
                    conn_y = connected.position[1] * cell_size
                    
                    ax.plot([pos_x, conn_x], [pos_y, conn_y], 
                           color='black', linewidth=1, alpha=0.5, linestyle='-')
    
    def _draw_constraint_violations(self, ax, violations: List[Dict], cell_size: float):
        """Draw constraint violations."""
        for violation in violations:
            if 'position' in violation:
                x, y = violation['position']
                pos_x = x * cell_size
                pos_y = y * cell_size
                
                # Draw violation marker
                ax.plot(pos_x, pos_y, 'x', color='red', markersize=12, 
                       markeredgewidth=3, zorder=4)
                
                # Add violation label
                ax.text(pos_x + 10, pos_y + 10, violation.get('type', 'Violation'),
                       fontsize=8, color='red', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    
    def _add_legend(self, ax):
        """Add legend to the plot."""
        legend_elements = []
        
        # Utility legend
        for utility_type, color in self.utility_colors.items():
            legend_elements.append(plt.Rectangle((0, 0), 1, 1, facecolor=color, 
                                               label=utility_type.value.replace('_', ' ').title()))
        
        # Component legend
        for component_type, color in self.component_colors.items():
            legend_elements.append(plt.Rectangle((0, 0), 1, 1, facecolor=color, 
                                               label=component_type.title()))
        
        # Status legend
        legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                        markerfacecolor='green', markersize=8, label='Supported'))
        legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                        markerfacecolor='red', markersize=8, label='Unsupported'))
        legend_elements.append(plt.Line2D([0], [0], marker='x', color='red', 
                                        markersize=8, label='Constraint Violation'))
        
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.0, 1.0))
    
    def _add_metrics_text(self, ax, metrics: Dict[str, float]):
        """Add performance metrics text to the plot."""
        metrics_text = f"""
Performance Metrics:
Support Coverage: {metrics['support_coverage']:.2f}
Total Cost: ${metrics['total_cost']:.2f}
Components: {metrics['component_count']:.0f}
Material Efficiency: {metrics['material_efficiency']:.2f}
Structural Stability: {metrics['structural_stability']:.2f}
Constraint Violations: {metrics['constraint_violations']:.0f}
        """.strip()
        
        ax.text(0.02, 0.98, metrics_text, transform=ax.transAxes, fontsize=10,
               verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', 
               facecolor='white', alpha=0.8))
    
    def visualize_learning_curve(self, learning_data: Dict[str, List[float]], 
                               title: str = "Learning Curves",
                               save_path: Optional[str] = None) -> plt.Figure:
        """Visualize learning curves for different agents."""
        
        fig, ax = plt.subplots(1, 1, figsize=self.figsize)
        
        for agent_name, rewards in learning_data.items():
            episodes = range(1, len(rewards) + 1)
            
            # Calculate moving average for smoother curve
            window_size = min(50, len(rewards) // 10)
            if window_size > 1:
                moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
                episodes_avg = range(window_size, len(rewards) + 1)
                ax.plot(episodes_avg, moving_avg, label=f'{agent_name} (Moving Avg)', linewidth=2)
            
            # Plot raw data with lower opacity
            ax.plot(episodes, rewards, alpha=0.3, linewidth=0.5)
        
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Reward', fontsize=12)
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def visualize_performance_comparison(self, performance_data: Dict[str, Dict[str, float]],
                                       title: str = "Performance Comparison",
                                       save_path: Optional[str] = None) -> plt.Figure:
        """Visualize performance comparison across agents and scenarios."""
        
        # Prepare data for plotting
        df_data = []
        for agent_name, scenarios in performance_data.items():
            for scenario_id, metrics in scenarios.items():
                df_data.append({
                    'Agent': agent_name,
                    'Scenario': scenario_id,
                    'Mean Reward': metrics.mean_reward,
                    'Success Rate': metrics.success_rate,
                    'Material Efficiency': metrics.material_efficiency,
                    'Structural Stability': metrics.structural_stability
                })
        
        df = pd.DataFrame(df_data)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # 1. Mean Reward by Scenario
        ax1 = axes[0, 0]
        reward_pivot = df.pivot(index='Scenario', columns='Agent', values='Mean Reward')
        reward_pivot.plot(kind='bar', ax=ax1, width=0.8)
        ax1.set_title('Mean Reward by Scenario')
        ax1.set_ylabel('Mean Reward')
        ax1.legend(title='Agent')
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Success Rate Heatmap
        ax2 = axes[0, 1]
        success_pivot = df.pivot(index='Scenario', columns='Agent', values='Success Rate')
        sns.heatmap(success_pivot, annot=True, fmt='.2f', cmap='RdYlGn', ax=ax2)
        ax2.set_title('Success Rate Heatmap')
        
        # 3. Material Efficiency vs Structural Stability
        ax3 = axes[1, 0]
        for agent_name in df['Agent'].unique():
            agent_data = df[df['Agent'] == agent_name]
            ax3.scatter(agent_data['Material Efficiency'], agent_data['Structural Stability'],
                       label=agent_name, alpha=0.7, s=60)
        ax3.set_xlabel('Material Efficiency')
        ax3.set_ylabel('Structural Stability')
        ax3.set_title('Material Efficiency vs Structural Stability')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Performance Distribution
        ax4 = axes[1, 1]
        reward_data = [df[df['Agent'] == agent]['Mean Reward'].values for agent in df['Agent'].unique()]
        ax4.boxplot(reward_data, labels=df['Agent'].unique())
        ax4.set_title('Performance Distribution')
        ax4.set_ylabel('Mean Reward')
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_design_animation(self, env: MEPEnvironment, scenario_id: str,
                              action_sequence: List[int], title: str = "Design Evolution",
                              save_path: Optional[str] = None) -> animation.FuncAnimation:
        """Create animation showing the design evolution."""
        
        fig, ax = plt.subplots(1, 1, figsize=self.figsize)
        
        # Initialize empty environment for animation
        temp_env = MEPEnvironment(env.grid_size, env.cell_size, env.max_steps)
        config = self.scenario_generator.get_scenario(scenario_id)
        
        def animate(frame):
            ax.clear()
            
            # Reset environment
            state = temp_env.reset(config.utilities)
            
            # Apply actions up to current frame
            for i in range(min(frame, len(action_sequence))):
                action = action_sequence[i]
                valid_actions = temp_env.action_space.get_valid_actions(temp_env._get_state())
                if action in valid_actions:
                    state, reward, done, info = temp_env.step(action)
                    if done:
                        break
            
            # Visualize current state
            self._setup_plot_area(ax, config)
            self._draw_utilities(ax, temp_env.utilities, temp_env.support_coverage)
            self._draw_components(ax, temp_env.placed_components, config.cell_size)
            self._draw_connections(ax, temp_env.placed_components, config.cell_size)
            self._draw_constraint_violations(ax, temp_env.constraint_violations, config.cell_size)
            
            ax.set_title(f"{title} - Step {frame}", fontsize=16, fontweight='bold')
            
            # Add step information
            metrics = temp_env.get_performance_metrics()
            step_text = f"Components: {len(temp_env.placed_components)}\nReward: {metrics.get('total_cost', 0):.2f}"
            ax.text(0.02, 0.98, step_text, transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', 
                   facecolor='white', alpha=0.8))
        
        # Create animation
        anim = animation.FuncAnimation(fig, animate, frames=len(action_sequence) + 1,
                                     interval=1000, repeat=True)
        
        if save_path:
            anim.save(save_path, writer='pillow', fps=1)
        
        return anim
    
    def visualize_component_usage(self, component_usage: Dict[ComponentType, int],
                                title: str = "Component Usage Distribution",
                                save_path: Optional[str] = None) -> plt.Figure:
        """Visualize component usage distribution."""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Prepare data
        component_names = [comp.value for comp in component_usage.keys()]
        usage_counts = list(component_usage.values())
        
        # Bar chart
        bars = ax1.bar(component_names, usage_counts, color='skyblue', edgecolor='black')
        ax1.set_title('Component Usage Count')
        ax1.set_ylabel('Usage Count')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, count in zip(bars, usage_counts):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(count), ha='center', va='bottom')
        
        # Pie chart
        ax2.pie(usage_counts, labels=component_names, autopct='%1.1f%%', startangle=90)
        ax2.set_title('Component Usage Distribution')
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_comprehensive_report(self, env: MEPEnvironment, scenario_id: str,
                                  learning_data: Dict[str, List[float]],
                                  performance_data: Dict[str, float],
                                  save_path: Optional[str] = None) -> plt.Figure:
        """Create a comprehensive visualization report."""
        
        fig = plt.figure(figsize=(20, 16))
        
        # Create grid layout
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
        
        # 1. Design visualization (top-left, spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        self._setup_plot_area(ax1, self.scenario_generator.get_scenario(scenario_id))
        self._draw_utilities(ax1, env.utilities, env.support_coverage)
        self._draw_components(ax1, env.placed_components, env.cell_size)
        self._draw_connections(ax1, env.placed_components, env.cell_size)
        self._draw_constraint_violations(ax1, env.constraint_violations, env.cell_size)
        ax1.set_title('Final Design Solution', fontsize=14, fontweight='bold')
        
        # 2. Performance metrics (top-right)
        ax2 = fig.add_subplot(gs[0, 2])
        metrics = env.get_performance_metrics()
        metric_names = ['Support\nCoverage', 'Material\nEfficiency', 'Structural\nStability']
        metric_values = [metrics['support_coverage'], metrics['material_efficiency'], metrics['structural_stability']]
        
        bars = ax2.bar(metric_names, metric_values, color=['green', 'blue', 'orange'])
        ax2.set_ylim(0, 1)
        ax2.set_title('Performance Metrics', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Score')
        
        # Add value labels
        for bar, value in zip(bars, metric_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{value:.2f}', ha='center', va='bottom')
        
        # 3. Learning curve (middle-left)
        ax3 = fig.add_subplot(gs[1, :2])
        for agent_name, rewards in learning_data.items():
            episodes = range(1, len(rewards) + 1)
            ax3.plot(episodes, rewards, label=agent_name, alpha=0.7)
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Reward')
        ax3.set_title('Learning Curves', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Component usage (middle-right)
        ax4 = fig.add_subplot(gs[1, 2])
        component_counts = {}
        for component in env.placed_components:
            component_counts[component.component_type] = component_counts.get(component.component_type, 0) + 1
        
        if component_counts:
            component_names = [comp.value for comp in component_counts.keys()]
            counts = list(component_counts.values())
            ax4.pie(counts, labels=component_names, autopct='%1.1f%%')
        ax4.set_title('Component Usage', fontsize=14, fontweight='bold')
        
        # 5. Cost breakdown (bottom-left)
        ax5 = fig.add_subplot(gs[2, :2])
        total_cost = metrics['total_cost']
        component_cost = sum(self.catalog.get_properties(comp.component_type).cost for comp in env.placed_components)
        anchor_cost = sum(self.catalog.get_properties(comp.anchor_type).cost for comp in env.placed_components)
        
        cost_categories = ['Components', 'Anchors', 'Other']
        cost_values = [component_cost, anchor_cost, max(0, total_cost - component_cost - anchor_cost)]
        
        bars = ax5.bar(cost_categories, cost_values, color=['skyblue', 'lightcoral', 'lightgreen'])
        ax5.set_title('Cost Breakdown', fontsize=14, fontweight='bold')
        ax5.set_ylabel('Cost ($)')
        
        # Add value labels
        for bar, value in zip(bars, cost_values):
            ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'${value:.2f}', ha='center', va='bottom')
        
        # 6. Summary statistics (bottom-right)
        ax6 = fig.add_subplot(gs[2, 2])
        ax6.axis('off')
        
        summary_text = f"""
Design Summary:
• Total Components: {metrics['component_count']:.0f}
• Constraint Violations: {metrics['constraint_violations']:.0f}
• Total Cost: ${metrics['total_cost']:.2f}
• Support Coverage: {metrics['support_coverage']:.2f}
• Material Efficiency: {metrics['material_efficiency']:.2f}
• Structural Stability: {metrics['structural_stability']:.2f}

Scenario: {scenario_id}
        """.strip()
        
        ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', 
                facecolor='lightgray', alpha=0.8))
        
        # 7. Performance comparison (bottom row, full width)
        ax7 = fig.add_subplot(gs[3, :])
        if performance_data:
            agents = list(performance_data.keys())
            rewards = [performance_data[agent] for agent in agents]
            
            bars = ax7.bar(agents, rewards, color=['red', 'blue', 'green'][:len(agents)])
            ax7.set_title('Agent Performance Comparison', fontsize=14, fontweight='bold')
            ax7.set_ylabel('Mean Reward')
            
            # Add value labels
            for bar, reward in zip(bars, rewards):
                ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        f'{reward:.2f}', ha='center', va='bottom')
        
        plt.suptitle(f'MEP Support Assembly Design Report - Scenario {scenario_id}', 
                    fontsize=18, fontweight='bold')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig

# Example usage
if __name__ == "__main__":
    # Create visualizer
    visualizer = MEPDesignVisualizer()
    
    print("MEP Design Visualizer created successfully!")
    print("Available visualization methods:")
    print("- visualize_design()")
    print("- visualize_learning_curve()")
    print("- visualize_performance_comparison()")
    print("- create_design_animation()")
    print("- visualize_component_usage()")
    print("- create_comprehensive_report()")


