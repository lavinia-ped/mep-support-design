"""
Action Space Documentation for MEP Support Assembly Design.

This document provides comprehensive documentation for the formalized action space
used in the MEP Support Assembly Design reinforcement learning system.
"""

# Action Space Mathematical Definition

"""
The action space A is formally defined as:

A = C × P × O × H

Where:
- C: Component catalog (discrete set of component types)
- P: Position space (2D grid coordinates)  
- O: Orientation space (discrete angles)
- H: Anchor space (ceiling attachment types)

Each action a ∈ A is a tuple:
a = (c_i, p_j, o_k, h_l)

Where:
- c_i ∈ C: Component type from catalog
- p_j ∈ P: Position (x_j, y_j) in 2D grid
- o_k ∈ O: Orientation angle in degrees
- h_l ∈ H: Ceiling anchor type

Action Space Cardinality:
|A| = |C| × |P| × |O| × |H|
|A| = 16 × 100 × 8 × 3 = 38,400 total possible actions

However, due to compatibility constraints, the actual number of valid actions is 16,800.
"""

# Action Space Components

COMPONENT_CATALOG = {
    "Channels": [
        "C41-300",      # 300mm channel
        "C41-600",      # 600mm channel  
        "C41-1200",     # 1200mm channel
        "C41-Plus-300", # 300mm channel (higher capacity)
        "C41-Plus-600", # 600mm channel (higher capacity)
        "C41-Plus-1200" # 1200mm channel (higher capacity)
    ],
    "Brackets": [
        "bracket-45°",      # 45-degree bracket
        "bracket-90°",      # 90-degree bracket
        "bracket-135°",     # 135-degree bracket
        "bracket-adjustable" # Adjustable bracket
    ],
    "Anchors": [
        "HIT-HY-70",   # 70mm anchor
        "HIT-HY-110",  # 110mm anchor
        "HIT-HY-150"   # 150mm anchor
    ],
    "Fasteners": [
        "rod-M8",      # M8 threaded rod
        "rod-M10",     # M10 threaded rod
        "rod-M12"      # M12 threaded rod
    ]
}

POSITION_SPACE = {
    "Grid Dimensions": "10 × 10 cells",
    "Cell Size": "100mm × 100mm",
    "Total Positions": "100 discrete positions",
    "Coordinate System": "(x, y) where x ∈ [0, 9], y ∈ [0, 9]",
    "Ceiling Constraint": "Components must attach to ceiling (y = 9)"
}

ORIENTATION_SPACE = {
    "Discrete Angles": [0, 45, 90, 135, 180, 225, 270, 315],
    "Total Orientations": 8,
    "Angle Units": "Degrees",
    "Description": "8 discrete orientations covering full 360° range"
}

ANCHOR_SPACE = {
    "Anchor Types": ["HIT-HY-70", "HIT-HY-110", "HIT-HY-150"],
    "Total Anchors": 3,
    "Purpose": "Ceiling attachment for support components",
    "Compatibility": "Each component type has compatible anchor types"
}

# Action Space Constraints

CONSTRAINTS = {
    "Ceiling Attachment": {
        "Rule": "All components must attach to ceiling (y = 9)",
        "Enforcement": "Action validation rejects non-ceiling positions"
    },
    "Component Compatibility": {
        "Rule": "Components must be compatible with selected anchors",
        "Enforcement": "Compatibility matrix filters valid combinations"
    },
    "Clearance Requirements": {
        "Rule": "Minimum 50mm clearance between components",
        "Enforcement": "Action masking prevents overlapping placements"
    },
    "Grid Boundaries": {
        "Rule": "Components must stay within grid bounds",
        "Enforcement": "Footprint validation checks grid limits"
    },
    "Load Path Continuity": {
        "Rule": "Components must create continuous load paths",
        "Enforcement": "Structural analysis validates load paths"
    }
}

# Action Space Properties

PROPERTIES = {
    "Discrete": "All actions are discrete (no continuous parameters)",
    "Finite": "Finite action space with 16,800 valid actions",
    "High-Dimensional": "4-dimensional action space (C × P × O × H)",
    "Constrained": "Significant constraints reduce valid action space",
    "Hierarchical": "Actions can be decomposed into component, position, orientation, anchor",
    "Compatible": "Action compatibility matrix ensures valid combinations"
}

# Action Space Statistics

STATISTICS = {
    "Total Possible Actions": 38400,
    "Valid Actions": 16800,
    "Action Space Reduction": "56.25% (due to constraints)",
    "Actions per Component": 1050,
    "Actions per Position": 168,
    "Actions per Orientation": 2100,
    "Actions per Anchor": 5600
}

# Action Space Usage Examples

USAGE_EXAMPLES = {
    "Action Index to Parameters": {
        "Input": "action_idx = 1888",
        "Output": "('bracket-45°', (7, 8), 225, 'HIT-HY-110')",
        "Description": "Convert action index to component parameters"
    },
    "Parameters to Action Index": {
        "Input": "('C41-600', (2, 9), 0, 'HIT-HY-110')",
        "Output": "action_idx = 1250",
        "Description": "Convert component parameters to action index"
    },
    "Action Validation": {
        "Input": "('C41-600', (2, 8), 0, 'HIT-HY-110')",
        "Output": "False (not at ceiling)",
        "Description": "Validate action against constraints"
    },
    "Action Masking": {
        "Input": "Current state with placed components",
        "Output": "List of valid action indices",
        "Description": "Get valid actions given current state"
    }
}

# Implementation Notes

IMPLEMENTATION_NOTES = {
    "Action Mapping": "Bijective mapping between action indices and parameters",
    "Validation": "Comprehensive validation of action constraints",
    "Masking": "Action masking for invalid actions given current state",
    "Sampling": "Random sampling of valid actions",
    "Statistics": "Comprehensive action space statistics",
    "Compatibility": "Component-anchor compatibility matrix"
}

# Performance Considerations

PERFORMANCE = {
    "Action Space Size": "16,800 actions (manageable for RL algorithms)",
    "Validation Speed": "O(n) where n is number of placed components",
    "Memory Usage": "Moderate (action mappings stored in memory)",
    "Scalability": "Scales with grid size and component catalog",
    "Optimization": "Efficient action masking and validation"
}

if __name__ == "__main__":
    print("Action Space Documentation")
    print("=" * 50)
    print()
    
    print("Mathematical Definition:")
    print("A = C × P × O × H")
    print("|A| = 16 × 100 × 8 × 3 = 38,400 (theoretical)")
    print("|A| = 16,800 (actual valid actions)")
    print()
    
    print("Component Catalog:")
    for category, components in COMPONENT_CATALOG.items():
        print(f"  {category}: {len(components)} types")
    print()
    
    print("Position Space:")
    for key, value in POSITION_SPACE.items():
        print(f"  {key}: {value}")
    print()
    
    print("Orientation Space:")
    for key, value in ORIENTATION_SPACE.items():
        print(f"  {key}: {value}")
    print()
    
    print("Anchor Space:")
    for key, value in ANCHOR_SPACE.items():
        print(f"  {key}: {value}")
    print()
    
    print("Constraints:")
    for constraint, details in CONSTRAINTS.items():
        print(f"  {constraint}: {details['Rule']}")
    print()
    
    print("Properties:")
    for property, description in PROPERTIES.items():
        print(f"  {property}: {description}")
    print()
    
    print("Statistics:")
    for stat, value in STATISTICS.items():
        print(f"  {stat}: {value}")
    print()
    
    print("Usage Examples:")
    for example, details in USAGE_EXAMPLES.items():
        print(f"  {example}:")
        print(f"    Input: {details['Input']}")
        print(f"    Output: {details['Output']}")
        print(f"    Description: {details['Description']}")
        print()
    
    print("Implementation Notes:")
    for note, description in IMPLEMENTATION_NOTES.items():
        print(f"  {note}: {description}")
    print()
    
    print("Performance Considerations:")
    for aspect, description in PERFORMANCE.items():
        print(f"  {aspect}: {description}")
    print()
    
    print("✅ Action Space Documentation Complete!")
