# MEP Support Assembly Design using Reinforcement Learning

A comprehensive reinforcement learning framework for automating the design of mechanical, electrical, and plumbing (MEP) support structures in buildings. This system learns to sequentially place support components from standardized catalogs to optimize structural performance, material efficiency, and cost.

## 🏗️ Overview

This project implements a sequential decision-making framework for designing MEP support assemblies using deep reinforcement learning. The system addresses the challenge of placing support components (channels, brackets, anchors) to hold MEP utilities (ducts, pipes, conduits) while satisfying structural constraints and minimizing material usage.

### Key Features

- **Component Catalog Integration**: Uses real Hilti Modular Support System components
- **Sequential Decision Making**: Models the design process as a Markov Decision Process
- **Multiple RL Agents**: Implements DDQN, QR-DQN, and Recurrent QR-DQN
- **Graph-Based Architecture**: Novel graph representation for scalable MEP design
- **Comprehensive Evaluation**: 8 scenarios with increasing complexity
- **Visualization Tools**: Design visualization, learning curves, and performance analysis
- **Uncertainty Handling**: Incorporates physical and geometric uncertainties

## 📁 Project Structure

```
├── components.py              # Component catalog and action space representation
├── mep_environment.py         # 2D MEP environment implementation (5-channel)
├── graph_mep_environment.py   # Graph-based MEP environment (NEW)
├── graph_rl_agents.py         # Graph Neural Network RL agents (NEW)
├── rl_agents.py              # Reinforcement learning agents (DDQN, QR-DQN, etc.)
├── scenarios.py              # Scenario suite with increasing complexity
├── evaluation.py             # Evaluation framework and metrics
├── visualization.py          # Visualization tools for designs and results
├── main.py                   # Main training and evaluation pipeline
├── test_graph_vs_grid.py     # Graph vs Grid comparison tests (NEW)
├── requirements.txt          # Python dependencies
├── mathematical_formulation.tex # LaTeX mathematical formulation
└── README.md                 # This file
```

## 🚀 Quick Start

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd mep-support-design
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Basic Usage

1. **Train agents on simple scenarios:**
```bash
python main.py --mode train --scenarios S1 S2 --episodes 500
```

2. **Evaluate trained agents:**
```bash
python main.py --mode evaluate --scenarios S1 S2 S3 S4 --eval_episodes 20
```

3. **Test graph-based approach:**
```bash
python test_graph_vs_grid.py
```

## 🎯 Problem Formulation

### State Representation
- **Multi-channel 2D grid**: Utility locations, placed components, load distribution, constraints
- **Graph-based**: Nodes (components) and edges (connections) with explicit load paths
- **Connectivity features**: Component relationships and structural connections
- **Uncertainty parameters**: Load variations, anchor strengths, construction tolerances

### Action Space
- **Component selection**: Choose from Hilti catalog (channels, brackets, anchors, rods)
- **Position placement**: 2D grid coordinates or graph node connections
- **Orientation**: Discrete angles (0°, 45°, 90°, etc.)
- **Action masking**: Enforces feasibility constraints

### Reward Function
Multi-objective optimization balancing:
- **Structural stability**: Low deflection, adequate safety factors
- **Material efficiency**: Minimal component usage and cost
- **Feasibility**: Penalties for constraint violations
- **Support coverage**: Rewards for supporting utilities
- **Trapezoidal bonus**: Rewards for optimal structural patterns

## 📊 Scenario Suite

The system includes 8 scenarios with increasing complexity:

| Scenario | Description | Difficulty | Utilities | Key Challenges |
|----------|-------------|------------|-----------|----------------|
| S1 | Single HVAC Duct | 1 | 1 | Basic support placement |
| S2 | Single Electrical Conduit | 1 | 1 | Tight clearance requirements |
| S3 | Dual Utilities Conflict | 2 | 2 | Overlapping clearance zones |
| S4 | HVAC + Electrical Spans | 2 | 2 | Strict span constraints |
| S5 | Multi-trade Assembly | 3 | 3 | Multiple utility types |
| S6 | High Load HVAC System | 3 | 1 | High structural loads |
| S7 | Dense Multi-trade | 4 | 4 | Complex interactions |
| S8 | High-density Overlapping | 5 | 5 | Maximum complexity |

## 🤖 Reinforcement Learning Agents

### 1. Dueling Double DQN (DDQN)
- **Architecture**: Dueling network with value and advantage streams
- **Features**: Prioritized experience replay, NoisyNet exploration
- **Use case**: Baseline performance comparison

### 2. Quantile Regression DQN (QR-DQN)
- **Architecture**: Learns full return distribution
- **Features**: Risk-sensitive optimization, uncertainty quantification
- **Use case**: Robust decision making under uncertainty

### 3. Recurrent QR-DQN
- **Architecture**: GRU-based recurrent network with quantile regression
- **Features**: Handles temporal dependencies, partial observability
- **Use case**: Complex sequential reasoning

### 4. Graph-Based Agents (NEW)
- **GraphDQN**: Graph-based Deep Q-Network
- **GraphDuelingDQN**: Graph-based Dueling DQN
- **GraphQR_DQN**: Graph-based Quantile Regression DQN
- **Features**: Graph Neural Networks (GCN, GAT, SAGE)
- **Use case**: Scalable MEP design with explicit connectivity

## 📈 Performance Comparison

### Graph-Based vs Grid-Based Approach

| Metric | Grid-Based | Graph-Based | Improvement |
|--------|------------|-------------|-------------|
| **State Size** | 12,500 parameters | 54 parameters | **231.5x smaller** |
| **Speed** | 268.6ms/step | 51.3ms/step | **5.2x faster** |
| **Memory** | 97.7 KB | 0.3 KB | **333.3x less** |
| **Scalability** | Fixed overhead | Dynamic scaling | **Much better** |

## 📈 Evaluation Metrics

### Performance Metrics
- **Reward Score**: Final average episodic reward
- **Success Rate**: Fraction of valid designs
- **Learning Efficiency**: Sample efficiency and convergence speed
- **Stability**: Performance variance across runs

### Design Quality Metrics
- **Feasibility Rate**: Constraint satisfaction
- **Material Efficiency**: Component usage optimization
- **Structural Stability**: Safety factors and load capacity
- **Cost Efficiency**: Total material and installation cost

### Robustness Metrics
- **Performance Variance**: Consistency under uncertainty
- **Worst-case Performance**: Reliability under adverse conditions
- **Generalization**: Performance across different scenarios

## 🎨 Visualization Features

### Design Visualization
- **2D Assembly View**: Shows utilities, support components, and connections
- **Graph Visualization**: Interactive graph representation of assemblies
- **Constraint Violations**: Visual highlighting of problematic placements
- **Performance Metrics**: Real-time design quality indicators

### Analysis Tools
- **Learning Curves**: Training progress and convergence analysis
- **Performance Comparison**: Agent comparison across scenarios
- **Component Usage**: Distribution analysis of selected components
- **Cost Breakdown**: Material and installation cost analysis

## 🔧 Component Catalog

### Hilti Modular Support System (16 Components)

#### Channels (6 components)
- **C41-300/600/1200**: Standard channels (2.5 kN capacity)
- **C41-Plus-300/600/1200**: Enhanced capacity channels (3.5 kN capacity)

#### Brackets/Connectors (4 components)
- **bracket-45°/90°/135°**: Fixed-angle brackets
- **bracket-adjustable**: Adjustable bracket (2.8 kN capacity)

#### Anchors (3 components)
- **HIT-HY-70**: 70mm chemical anchor (8.5 kN capacity)
- **HIT-HY-110**: 110mm chemical anchor (12.0 kN capacity)
- **HIT-HY-150**: 150mm chemical anchor (16.5 kN capacity)

#### Fasteners/Threaded Rods (3 components)
- **rod-M8/M10/M12**: Threaded rods (6.0-13.5 kN capacity)

## 🧮 Mathematical Formulation

The problem is formulated as a Markov Decision Process (MDP) with:

- **State Space**: Multi-channel 2D grid or graph representation
- **Action Space**: Discrete component placement and connection actions
- **Reward Function**: Multi-objective optimization with trapezoidal bonuses
- **Transition Dynamics**: Sequential component placement with constraints

See `mathematical_formulation.tex` for complete mathematical details.

## 🚀 Advanced Usage

### Graph-Based Environment
```python
from graph_mep_environment import GraphMEPEnvironment
from graph_rl_agents import GraphDDQNAgent

# Create graph-based environment
env = GraphMEPEnvironment()
utilities = [{'type': 'HVAC_DUCT', 'position': (1000, 2000), 'load': 2.5}]
state = env.reset(utilities)

# Create graph-based agent
agent = GraphDDQNAgent(action_dim=1000)

# Training loop
while not env.done:
    valid_actions = env.action_space.get_valid_actions(state)
    action = agent.select_action(state, valid_actions)
    next_state, reward, done, info = env.step(action)
    state = next_state
```

### Custom Configuration
```json
{
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "buffer_size": 100000,
    "batch_size": 64,
    "use_noisy": true,
    "num_quantiles": 200,
    "use_graph": true
}
```

## 📚 Research Background

This project implements state-of-the-art reinforcement learning techniques for engineering design optimization, specifically:

- **Sequential Decision Making** in engineering design
- **Graph Neural Networks** for structural representation
- **Multi-objective Optimization** with uncertainty quantification
- **Real-world Component Integration** with industry-standard catalogs

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Hilti Corporation** for providing the component catalog specifications
- **PyTorch Geometric** for graph neural network implementations
- **OpenAI Gym** for reinforcement learning environment framework

## 📞 Contact

For questions, suggestions, or collaborations, please open an issue or contact the maintainers.

---

**Built with ❤️ for the construction industry**