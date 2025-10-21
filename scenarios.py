"""
Scenario suite for MEP Support Assembly Design.
Creates synthetic scenarios with increasing complexity for evaluation.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from mep_environment import MEPEnvironment, Utility, UtilityType
from components import ComponentCatalog, ActionSpace

@dataclass
class ScenarioConfig:
    """Configuration for a MEP design scenario."""
    name: str
    description: str
    utilities: List[Utility]
    grid_size: Tuple[int, int]
    cell_size: float
    max_steps: int
    constraints: Dict[str, float]
    difficulty_level: int

class ScenarioGenerator:
    """Generates synthetic MEP design scenarios with varying complexity."""
    
    def __init__(self):
        self.scenarios = {}
        self._generate_scenarios()
    
    def _generate_scenarios(self):
        """Generate all scenarios from S1 to S8."""
        
        # S1: Single HVAC Duct - Simple
        self.scenarios['S1'] = self._create_s1_single_hvac()
        
        # S2: Single Electrical Conduit - Simple
        self.scenarios['S2'] = self._create_s2_single_electrical()
        
        # S3: Dual Utilities with Clearance Conflict - Medium
        self.scenarios['S3'] = self._create_s3_dual_utilities_conflict()
        
        # S4: HVAC + Electrical with Span Constraints - Medium
        self.scenarios['S4'] = self._create_s4_hvac_electrical_spans()
        
        # S5: Multi-trade Assembly - Complex
        self.scenarios['S5'] = self._create_s5_multi_trade()
        
        # S6: High Load HVAC System - Complex
        self.scenarios['S6'] = self._create_s6_high_load_hvac()
        
        # S7: Dense Multi-trade with Strict Constraints - Very Complex
        self.scenarios['S7'] = self._create_s7_dense_multi_trade()
        
        # S8: High-density Configuration with Overlapping Utilities - Extremely Complex
        self.scenarios['S8'] = self._create_s8_high_density_overlapping()
    
    def _create_s1_single_hvac(self) -> ScenarioConfig:
        """S1: Single HVAC duct - simplest scenario."""
        utilities = [
            Utility(
                utility_type=UtilityType.HVAC_DUCT,
                position=(250, 250),  # Center of 500x500 grid
                dimensions=(200, 150),
                weight=3.5,  # kg/m
                clearance_required=75,  # mm
                max_span=1500  # mm
            )
        ]
        
        return ScenarioConfig(
            name="S1_Single_HVAC",
            description="Single HVAC duct requiring support structure",
            utilities=utilities,
            grid_size=(50, 50),
            cell_size=10.0,  # 10mm per cell
            max_steps=20,
            constraints={
                'min_clearance': 75,
                'max_span': 1500,
                'min_edge_distance': 50
            },
            difficulty_level=1
        )
    
    def _create_s2_single_electrical(self) -> ScenarioConfig:
        """S2: Single electrical conduit - simple with different constraints."""
        utilities = [
            Utility(
                utility_type=UtilityType.ELECTRICAL_CONDUIT,
                position=(300, 200),
                dimensions=(50, 50),
                weight=1.2,  # kg/m
                clearance_required=25,  # mm - smaller than HVAC
                max_span=800  # mm - shorter span
            )
        ]
        
        return ScenarioConfig(
            name="S2_Single_Electrical",
            description="Single electrical conduit with tight clearance requirements",
            utilities=utilities,
            grid_size=(50, 50),
            cell_size=10.0,
            max_steps=15,
            constraints={
                'min_clearance': 25,
                'max_span': 800,
                'min_edge_distance': 30
            },
            difficulty_level=1
        )
    
    def _create_s3_dual_utilities_conflict(self) -> ScenarioConfig:
        """S3: Two utilities with clearance conflicts."""
        utilities = [
            Utility(
                utility_type=UtilityType.HVAC_DUCT,
                position=(200, 200),
                dimensions=(180, 120),
                weight=3.0,
                clearance_required=80,
                max_span=1400
            ),
            Utility(
                utility_type=UtilityType.ELECTRICAL_CONDUIT,
                position=(250, 200),  # Close to HVAC duct
                dimensions=(40, 40),
                weight=1.0,
                clearance_required=30,
                max_span=600
            )
        ]
        
        return ScenarioConfig(
            name="S3_Dual_Utilities_Conflict",
            description="Two utilities with overlapping clearance zones",
            utilities=utilities,
            grid_size=(50, 50),
            cell_size=10.0,
            max_steps=30,
            constraints={
                'min_clearance': 30,
                'max_span': 1400,
                'min_edge_distance': 40,
                'cross_utility_clearance': 100  # Additional clearance between utilities
            },
            difficulty_level=2
        )
    
    def _create_s4_hvac_electrical_spans(self) -> ScenarioConfig:
        """S4: HVAC and electrical with strict span constraints."""
        utilities = [
            Utility(
                utility_type=UtilityType.HVAC_DUCT,
                position=(150, 300),
                dimensions=(200, 150),
                weight=4.0,
                clearance_required=90,
                max_span=1200  # Strict span requirement
            ),
            Utility(
                utility_type=UtilityType.ELECTRICAL_CONDUIT,
                position=(350, 200),
                dimensions=(60, 60),
                weight=1.5,
                clearance_required=35,
                max_span=500  # Very strict span requirement
            )
        ]
        
        return ScenarioConfig(
            name="S4_HVAC_Electrical_Spans",
            description="HVAC and electrical utilities with strict span constraints",
            utilities=utilities,
            grid_size=(50, 50),
            cell_size=10.0,
            max_steps=35,
            constraints={
                'min_clearance': 35,
                'max_span': 1200,
                'min_edge_distance': 45,
                'max_unsupported_length': 1000
            },
            difficulty_level=2
        )
    
    def _create_s5_multi_trade(self) -> ScenarioConfig:
        """S5: Multi-trade assembly with HVAC, electrical, and plumbing."""
        utilities = [
            Utility(
                utility_type=UtilityType.HVAC_DUCT,
                position=(200, 200),
                dimensions=(220, 160),
                weight=4.5,
                clearance_required=85,
                max_span=1300
            ),
            Utility(
                utility_type=UtilityType.ELECTRICAL_CONDUIT,
                position=(300, 150),
                dimensions=(50, 50),
                weight=1.3,
                clearance_required=30,
                max_span=700
            ),
            Utility(
                utility_type=UtilityType.PLUMBING_PIPE,
                position=(250, 300),
                dimensions=(80, 80),
                weight=2.8,
                clearance_required=50,
                max_span=1000
            )
        ]
        
        return ScenarioConfig(
            name="S5_Multi_Trade",
            description="Multi-trade assembly with HVAC, electrical, and plumbing",
            utilities=utilities,
            grid_size=(50, 50),
            cell_size=10.0,
            max_steps=50,
            constraints={
                'min_clearance': 30,
                'max_span': 1300,
                'min_edge_distance': 50,
                'cross_utility_clearance': 120,
                'max_total_load_per_support': 8.0
            },
            difficulty_level=3
        )
    
    def _create_s6_high_load_hvac(self) -> ScenarioConfig:
        """S6: High-load HVAC system requiring robust support."""
        utilities = [
            Utility(
                utility_type=UtilityType.HVAC_DUCT,
                position=(250, 250),
                dimensions=(300, 200),  # Large duct
                weight=8.0,  # High weight
                clearance_required=100,
                max_span=1000  # Strict span due to high load
            )
        ]
        
        return ScenarioConfig(
            name="S6_High_Load_HVAC",
            description="High-load HVAC system requiring robust support structure",
            utilities=utilities,
            grid_size=(50, 50),
            cell_size=10.0,
            max_steps=40,
            constraints={
                'min_clearance': 100,
                'max_span': 1000,
                'min_edge_distance': 80,
                'min_load_capacity': 12.0,  # High load capacity requirement
                'safety_factor': 3.0
            },
            difficulty_level=3
        )
    
    def _create_s7_dense_multi_trade(self) -> ScenarioConfig:
        """S7: Dense multi-trade assembly with strict constraints."""
        utilities = [
            Utility(
                utility_type=UtilityType.HVAC_DUCT,
                position=(180, 200),
                dimensions=(200, 150),
                weight=4.0,
                clearance_required=80,
                max_span=1100
            ),
            Utility(
                utility_type=UtilityType.ELECTRICAL_CONDUIT,
                position=(250, 150),
                dimensions=(40, 40),
                weight=1.2,
                clearance_required=25,
                max_span=600
            ),
            Utility(
                utility_type=UtilityType.PLUMBING_PIPE,
                position=(220, 280),
                dimensions=(70, 70),
                weight=2.5,
                clearance_required=45,
                max_span=900
            ),
            Utility(
                utility_type=UtilityType.FIRE_SUPPRESSION,
                position=(320, 220),
                dimensions=(60, 60),
                weight=2.0,
                clearance_required=40,
                max_span=800
            )
        ]
        
        return ScenarioConfig(
            name="S7_Dense_Multi_Trade",
            description="Dense multi-trade assembly with four utilities and strict constraints",
            utilities=utilities,
            grid_size=(50, 50),
            cell_size=10.0,
            max_steps=60,
            constraints={
                'min_clearance': 25,
                'max_span': 1100,
                'min_edge_distance': 35,
                'cross_utility_clearance': 80,
                'max_total_load_per_support': 6.0,
                'min_anchor_spacing': 200,
                'max_component_count': 25
            },
            difficulty_level=4
        )
    
    def _create_s8_high_density_overlapping(self) -> ScenarioConfig:
        """S8: High-density configuration with overlapping utilities."""
        utilities = [
            Utility(
                utility_type=UtilityType.HVAC_DUCT,
                position=(200, 200),
                dimensions=(180, 140),
                weight=3.5,
                clearance_required=70,
                max_span=1200
            ),
            Utility(
                utility_type=UtilityType.ELECTRICAL_CONDUIT,
                position=(230, 200),  # Overlapping with HVAC
                dimensions=(45, 45),
                weight=1.1,
                clearance_required=25,
                max_span=500
            ),
            Utility(
                utility_type=UtilityType.PLUMBING_PIPE,
                position=(200, 250),  # Overlapping with HVAC
                dimensions=(80, 80),
                weight=2.8,
                clearance_required=40,
                max_span=800
            ),
            Utility(
                utility_type=UtilityType.FIRE_SUPPRESSION,
                position=(280, 180),
                dimensions=(50, 50),
                weight=1.8,
                clearance_required=30,
                max_span=600
            ),
            Utility(
                utility_type=UtilityType.ELECTRICAL_CONDUIT,
                position=(320, 250),
                dimensions=(35, 35),
                weight=0.9,
                clearance_required=20,
                max_span=400
            )
        ]
        
        return ScenarioConfig(
            name="S8_High_Density_Overlapping",
            description="High-density configuration with five utilities and overlapping clearance zones",
            utilities=utilities,
            grid_size=(50, 50),
            cell_size=10.0,
            max_steps=80,
            constraints={
                'min_clearance': 20,
                'max_span': 1200,
                'min_edge_distance': 25,
                'cross_utility_clearance': 60,
                'max_total_load_per_support': 5.0,
                'min_anchor_spacing': 150,
                'max_component_count': 30,
                'overlap_tolerance': 10  # Allow small overlaps with penalty
            },
            difficulty_level=5
        )
    
    def get_scenario(self, scenario_id: str) -> ScenarioConfig:
        """Get a specific scenario by ID."""
        if scenario_id not in self.scenarios:
            raise ValueError(f"Scenario {scenario_id} not found. Available scenarios: {list(self.scenarios.keys())}")
        
        return self.scenarios[scenario_id]
    
    def get_all_scenarios(self) -> Dict[str, ScenarioConfig]:
        """Get all available scenarios."""
        return self.scenarios
    
    def get_scenarios_by_difficulty(self, difficulty_level: int) -> Dict[str, ScenarioConfig]:
        """Get scenarios by difficulty level."""
        return {k: v for k, v in self.scenarios.items() if v.difficulty_level == difficulty_level}
    
    def get_scenario_summary(self) -> Dict[str, Dict[str, Any]]:
        """Get summary information for all scenarios."""
        summary = {}
        
        for scenario_id, config in self.scenarios.items():
            summary[scenario_id] = {
                'name': config.name,
                'description': config.description,
                'difficulty_level': config.difficulty_level,
                'num_utilities': len(config.utilities),
                'utility_types': [u.utility_type.value for u in config.utilities],
                'max_steps': config.max_steps,
                'grid_size': config.grid_size,
                'total_weight': sum(u.weight for u in config.utilities),
                'max_span': max(u.max_span for u in config.utilities),
                'min_clearance': min(u.clearance_required for u in config.utilities)
            }
        
        return summary

class ScenarioEvaluator:
    """Evaluates agent performance across different scenarios."""
    
    def __init__(self):
        self.scenario_generator = ScenarioGenerator()
    
    def create_environment(self, scenario_id: str) -> MEPEnvironment:
        """Create an environment for a specific scenario."""
        config = self.scenario_generator.get_scenario(scenario_id)
        
        env = MEPEnvironment(
            grid_size=config.grid_size,
            cell_size=config.cell_size,
            max_steps=config.max_steps
        )
        
        return env
    
    def evaluate_scenario(self, scenario_id: str, agent, num_episodes: int = 10) -> Dict[str, float]:
        """Evaluate an agent on a specific scenario."""
        config = self.scenario_generator.get_scenario(scenario_id)
        env = self.create_environment(scenario_id)
        
        episode_rewards = []
        episode_lengths = []
        success_rates = []
        constraint_violations = []
        material_efficiency = []
        structural_stability = []
        
        for episode in range(num_episodes):
            state = env.reset(config.utilities)
            episode_reward = 0
            episode_length = 0
            
            hidden = None  # For recurrent agents
            
            while not env.done:
                valid_actions = env.action_space.get_valid_actions(env._get_state())
                
                if not valid_actions:
                    break
                
                # Select action (handle both regular and recurrent agents)
                if hasattr(agent, 'select_action') and 'hidden' in agent.select_action.__code__.co_varnames:
                    action, hidden = agent.select_action(state, valid_actions, hidden)
                else:
                    action = agent.select_action(state, valid_actions)
                
                next_state, reward, done, info = env.step(action)
                
                # Store experience (if agent supports it)
                if hasattr(agent, 'store_experience'):
                    agent.store_experience(state, action, reward, next_state, done)
                
                state = next_state
                episode_reward += reward
                episode_length += 1
            
            # Collect metrics
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            metrics = env.get_performance_metrics()
            success_rates.append(metrics['support_coverage'])
            constraint_violations.append(metrics['constraint_violations'])
            material_efficiency.append(metrics['material_efficiency'])
            structural_stability.append(metrics['structural_stability'])
        
        # Calculate aggregate metrics
        evaluation_results = {
            'scenario_id': scenario_id,
            'scenario_name': config.name,
            'difficulty_level': config.difficulty_level,
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_episode_length': np.mean(episode_lengths),
            'success_rate': np.mean(success_rates),
            'mean_constraint_violations': np.mean(constraint_violations),
            'mean_material_efficiency': np.mean(material_efficiency),
            'mean_structural_stability': np.mean(structural_stability),
            'num_episodes': num_episodes
        }
        
        return evaluation_results
    
    def evaluate_all_scenarios(self, agent, num_episodes: int = 10) -> Dict[str, Dict[str, float]]:
        """Evaluate an agent on all scenarios."""
        results = {}
        
        for scenario_id in self.scenario_generator.get_all_scenarios().keys():
            print(f"Evaluating scenario {scenario_id}...")
            results[scenario_id] = self.evaluate_scenario(scenario_id, agent, num_episodes)
        
        return results

# Example usage and testing
if __name__ == "__main__":
    # Create scenario generator
    generator = ScenarioGenerator()
    
    # Print scenario summary
    summary = generator.get_scenario_summary()
    print("Scenario Summary:")
    for scenario_id, info in summary.items():
        print(f"\n{scenario_id}: {info['name']}")
        print(f"  Difficulty: {info['difficulty_level']}")
        print(f"  Utilities: {info['num_utilities']} ({', '.join(info['utility_types'])})")
        print(f"  Max Steps: {info['max_steps']}")
        print(f"  Total Weight: {info['total_weight']:.1f} kg/m")
        print(f"  Max Span: {info['max_span']} mm")
        print(f"  Min Clearance: {info['min_clearance']} mm")
    
    # Test scenario creation
    print("\n" + "="*50)
    print("Testing scenario creation...")
    
    config = generator.get_scenario('S1')
    print(f"\nScenario S1: {config.name}")
    print(f"Description: {config.description}")
    print(f"Utilities: {len(config.utilities)}")
    for i, utility in enumerate(config.utilities):
        print(f"  Utility {i+1}: {utility.utility_type.value} at {utility.position}")
    
    # Test environment creation
    evaluator = ScenarioEvaluator()
    env = evaluator.create_environment('S1')
    print(f"\nEnvironment created with grid size: {env.grid_size}")
    print(f"Action space size: {env.action_space.n_actions}")
    
    # Test reset
    state = env.reset(config.utilities)
    print(f"Initial state shape: {state.shape}")
    print(f"Initial valid actions: {len(env.action_space.get_valid_actions(env._get_state()))}")
