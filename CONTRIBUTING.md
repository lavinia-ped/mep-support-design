# MEP Support Assembly Design - Git Repository

## 🎯 Project Overview

This repository contains a comprehensive reinforcement learning framework for automating MEP (Mechanical, Electrical, Plumbing) support structure design using both traditional grid-based and novel graph-based approaches.

## 📊 Key Achievements

- **231x reduction** in state representation size (graph vs grid)
- **5.2x speedup** in computational performance
- **333x reduction** in memory usage
- **Real Hilti components** integration
- **Graph Neural Networks** for scalable design

## 🚀 Quick Start

```bash
# Clone repository
git clone <repository-url>
cd mep-support-design

# Install dependencies
pip install -r requirements.txt

# Run comparison tests
python test_graph_vs_grid.py

# Train agents
python main.py --mode train --scenarios S1 S2 --episodes 500
```

## 📁 Repository Structure

```
├── 📄 README.md                    # Project documentation
├── 📄 requirements.txt            # Python dependencies
├── 📄 mathematical_formulation.tex # LaTeX mathematical formulation
├── 🐍 components.py               # Component catalog (16 Hilti components)
├── 🐍 mep_environment.py         # Grid-based environment (5-channel)
├── 🐍 graph_mep_environment.py    # Graph-based environment (NEW)
├── 🐍 graph_rl_agents.py          # Graph Neural Network agents (NEW)
├── 🐍 rl_agents.py               # Traditional RL agents (DDQN, QR-DQN)
├── 🐍 scenarios.py               # 8 scenarios (S1-S8) with increasing complexity
├── 🐍 evaluation.py              # Evaluation framework and metrics
├── 🐍 visualization.py           # Design visualization tools
├── 🐍 main.py                    # Main training and evaluation pipeline
├── 🐍 test_graph_vs_grid.py      # Graph vs Grid comparison tests
├── 🐍 formalized_action_space.py  # Action space formalization
├── 📊 results/                   # Training results and checkpoints
├── 📊 test_results/              # Test results and analysis
└── 📊 checkpoints/               # Model checkpoints
```

## 🔬 Research Contributions

### 1. Graph-Based MEP Design
- **Novel graph representation** for MEP support assemblies
- **Graph Neural Networks** for structural design optimization
- **Explicit load path modeling** through graph edges
- **Scalable architecture** that grows with problem complexity

### 2. Performance Optimization
- **231x smaller state representation** compared to grid-based approach
- **5.2x faster execution** through efficient graph operations
- **333x less memory usage** for large-scale problems
- **Better scalability** with increasing problem size

### 3. Real-World Integration
- **Authentic Hilti component catalog** with real specifications
- **Industry-standard load capacities** and safety factors
- **Practical constraint modeling** for construction applications
- **Trapezoidal structure optimization** for optimal designs

## 🧠 Technical Implementation

### Graph-Based Architecture
```python
# Graph state representation
class GraphState:
    nodes: Dict[str, GraphNode]    # Components and utilities
    edges: Dict[str, GraphEdge]    # Connections and load paths
    
# Graph Neural Network agents
class GraphDDQNAgent:
    q_network: GraphDuelingDQN     # Graph-based dueling network
    target_network: GraphDuelingDQN # Target network for stability
```

### Component Catalog
- **16 Hilti components**: Channels, brackets, anchors, threaded rods
- **Real specifications**: Load capacities, costs, dimensions
- **Compatibility matrix**: Component connection rules
- **Action space**: 67,200 possible actions (component × position × orientation × anchor)

### Reward System
- **Multi-objective optimization**: Structural stability, material efficiency, cost
- **Trapezoidal bonus**: Rewards optimal structural patterns (2 vertical + 6 horizontal)
- **Constraint penalties**: Feasibility and safety factor violations
- **Support coverage**: Rewards for supporting all utilities

## 📈 Performance Results

### State Representation Comparison
| Approach | State Size | Memory Usage | Speed |
|----------|------------|--------------|-------|
| **Grid-based** | 12,500 parameters | 97.7 KB | 268.6ms/step |
| **Graph-based** | 54 parameters | 0.3 KB | 51.3ms/step |
| **Improvement** | **231.5x smaller** | **333.3x less** | **5.2x faster** |

### Scalability Analysis
- **Grid-based**: Fixed overhead regardless of problem size
- **Graph-based**: Scales dynamically with number of components
- **Memory efficiency**: Graph approach uses minimal memory
- **Computational efficiency**: Graph operations are much faster

## 🎯 Use Cases

### 1. Construction Industry
- **Automated MEP design** for commercial buildings
- **Cost optimization** through material efficiency
- **Safety compliance** with structural constraints
- **Time savings** in design phase

### 2. Research Applications
- **Reinforcement learning** for engineering design
- **Graph Neural Networks** for structural optimization
- **Multi-objective optimization** under uncertainty
- **Sequential decision making** in complex domains

### 3. Educational Purposes
- **RL algorithms** implementation and comparison
- **Graph representation** learning
- **Engineering optimization** examples
- **Real-world problem** solving

## 🔧 Development Setup

### Prerequisites
- Python 3.8+
- PyTorch 1.9+
- PyTorch Geometric 2.0+
- NetworkX 2.6+
- NumPy, Matplotlib, etc.

### Installation
```bash
# Clone repository
git clone <repository-url>
cd mep-support-design

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run tests
python test_graph_vs_grid.py
```

## 📊 Evaluation Framework

### Scenarios (S1-S8)
- **S1-S2**: Single utility scenarios (HVAC, Electrical)
- **S3-S4**: Dual utility scenarios with conflicts
- **S5-S6**: Multi-trade assemblies with high loads
- **S7-S8**: Dense, complex multi-trade scenarios

### Metrics
- **Performance**: Reward, success rate, learning efficiency
- **Design Quality**: Feasibility, material efficiency, structural stability
- **Robustness**: Performance variance, worst-case scenarios, generalization

### Agents Comparison
- **DDQN**: Baseline dueling double DQN
- **QR-DQN**: Quantile regression for uncertainty
- **Recurrent QR-DQN**: GRU-based temporal modeling
- **Graph-based agents**: Graph Neural Network variants

## 🚀 Future Work

### 1. Enhanced Graph Features
- **Dynamic graph updates** during construction
- **Multi-level graph** representation (building, floor, room)
- **Temporal graph** modeling for construction sequences

### 2. Advanced RL Techniques
- **Hierarchical RL** for multi-scale design
- **Multi-agent RL** for collaborative design
- **Transfer learning** across different building types

### 3. Real-World Integration
- **CAD system integration** (AutoCAD, Revit)
- **Structural analysis** integration (SAP2000, ETABS)
- **Construction scheduling** optimization

## 📚 References

- **Hilti Modular Support System**: Industry-standard component catalog
- **PyTorch Geometric**: Graph neural network library
- **Algorithms for Decision Making**: Kochenderfer, Wheeler, Wray
- **Reinforcement Learning**: Sutton & Barto

## 🤝 Contributing

We welcome contributions! Please see CONTRIBUTING.md for guidelines.

### Areas for Contribution
- **New RL algorithms** for graph-based environments
- **Additional component catalogs** (other manufacturers)
- **Enhanced visualization** tools
- **Performance optimizations**
- **Documentation improvements**

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- **Hilti Corporation** for component specifications
- **PyTorch Geometric** team for graph neural network tools
- **OpenAI Gym** for reinforcement learning framework
- **Research community** for RL and GNN advances

---

**Built with ❤️ for advancing construction technology through AI**
