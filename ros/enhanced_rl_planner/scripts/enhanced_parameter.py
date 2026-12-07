#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SGS-SAC ROS planner parameters

This file contains all parameters for the enhanced planner with:
- 6D spectral features: [x, y, utility, guidepost, bridge_label, cluster_id]
- Skeleton-guided graph generation
- Temporal decay guidepost
- Directional k-NN edge connection
"""

# ============================================================================
# ROS Map Parameters (same as original)
# ============================================================================
CELL_SIZE = 0.4  # meter
NODE_RESOLUTION = 2.0  # meter

FREE = 0
OCCUPIED = 100
UNKNOWN = -1

SENSOR_RANGE = 20  # meter
UTILITY_RANGE = 0.5 * SENSOR_RANGE  # for each node, frontiers in this range will be considered as utility
MIN_UTILITY = 3  # if the number observable frontiers is less than this value, consider it is zero utility
FRONTIER_CELL_SIZE = 1 * CELL_SIZE  # downsample the frontiers based on this value

UPDATING_MAP_SIZE = 4 * SENSOR_RANGE + 4 * NODE_RESOLUTION  # the minimal map that contains all possible updating nodes

# ============================================================================
# Enhanced Neural Network Parameters (from training code)
# ============================================================================
# CRITICAL: Must match training configuration exactly
INPUT_DIM = 6  # [x, y, utility, guidepost, bridge_label, cluster_id]
NODE_INPUT_DIM = INPUT_DIM  # Alias for compatibility
EMBEDDING_DIM = 128
K_SIZE = 30  # Directional k-NN with 30 neighbors (10 sectors, 3 per sector)

# Padding for fixed-size network input
# Increased to 5000 for larger ROS maps (10x training size)
# Model uses attention mechanism so can handle variable sequence lengths
NODE_PADDING_SIZE = 5000

# ============================================================================
# Spectral Feature Parameters (from training code)
# ============================================================================
# Reward weights for spectral features (used in training, kept for reference)
BRIDGE_WEIGHT = 0.1      # Weight for bridge point reward
CLUSTER_WEIGHT = 0.1     # Weight for cluster transition reward
TIMESTAMP_WEIGHT = 0.5   # Weight for revisit penalty

# Temporal decay parameters for guidepost
ALPHA_DECAY = 0.02  # Exponential decay coefficient: guidepost = exp(-alpha * delta_t)
MIN_GUIDEPOST = 0.01  # Minimum guidepost value after decay

# Spectral clustering parameters
# For larger maps, increase cluster count proportionally
# Training used 8 clusters for 640x480 maps
# For 5x larger maps, use ~16-20 clusters
N_CLUSTERS = 16  # Increased for larger ROS maps
SPECTRAL_UPDATE_INTERVAL = 10  # Update spectral features every N steps

# 0 = update the graph incrementally only, so that node indices stay stable between decisions
FULL_GRAPH_REGEN_INTERVAL = 0

# ============================================================================
# Graph Generation Parameters (from training code)
# ============================================================================
# Skeleton-guided sampling
USE_SKELETON_SAMPLING = True
TARGET_NODE_RATIO = 0.008  # Target 0.8% of free space as nodes (doubled for better junction coverage)
MIN_NODES = 20  # Minimum number of nodes (ensure good coverage even in small areas)
MAX_NODES = NODE_PADDING_SIZE - 1  # Maximum nodes (padding size - 1 for safety)

# Stratified sampling grid
STRATIFIED_GRID_SIZE = None  # Will be computed as sqrt(target_nodes)

# Directional k-NN parameters
NUM_SECTORS = 10  # Divide 360 degrees into 10 sectors (36 degrees each)
NEIGHBORS_PER_SECTOR = 3  # Select up to 3 nearest neighbors per sector

# Edge connection search limits
MAX_NEIGHBOR_SEARCH = 200  # Max neighbors to search when creating edges (increased for sparse graphs)
MIN_NEIGHBOR_SEARCH = 50   # Minimum neighbors to search

# ============================================================================
# Waypoint and Planning Parameters (same as original)
# ============================================================================
THR_TO_WAYPOINT = 2  # meter, the waypoint will be considered as arrived if the robot is closer than this value
THR_NEXT_WAYPOINT = 5  # meter, the planner will try to plan a waypoint farther than this value
THR_GRAPH_HARD_UPDATE = 8  # meter, node and edges in this range will be fully updated

# ============================================================================
# Distance Preference Parameters (ROS deployment adjustment)
# ============================================================================
# Optional bonus on the utility of far nodes, which favours longer moves on large maps
ENABLE_DISTANCE_BONUS = True  # Enable distance-based utility bonus
DISTANCE_BONUS_WEIGHT = 0.5   # Weight for distance bonus (0-1, higher = prefer farther)
DISTANCE_BONUS_SCALE = 100.0  # Scale factor: bonus = weight * (distance / scale)
MIN_PREFERRED_DISTANCE = 30   # Minimum distance (pixels) to start giving bonus

CLUSTER_RANGE = 10  # meter, frontiers will be clustered based on this range

AVOID_OSCILLATION = True  # if the planner outputs back and forth waypoints, move to one of them
ENABLE_SAVE_MODE = False  # if the planner outputs waypoints in loop, move to the nearest frontier
ENABLE_DSTARLITE = False  # Use D*-lite for graph rarefaction instead of A*

# ============================================================================
# Device Configuration
# ============================================================================
USE_GPU = False  # Set to True if CUDA available and desired
DEVICE = 'cpu'  # Will be overridden if GPU available

# ============================================================================
# Visualization Parameters
# ============================================================================
PUBLISH_SPECTRAL_FEATURES = True  # Publish bridge/cluster visualization
PUBLISH_SKELETON = False  # Publish skeleton visualization (debug only)

# ============================================================================
# Model Configuration
# ============================================================================
MODEL_VERSION = "v12"  # Must match training model version
DEFAULT_CHECKPOINT = "enhanced_checkpoint.pth"

# ============================================================================
# Print Configuration Summary
# ============================================================================
def print_config():
    """Print configuration summary for debugging."""
    print("=" * 70)
    print("SGS-SAC ROS PLANNER - CONFIGURATION")
    print("=" * 70)
    print(f"Neural Network:")
    print(f"  - INPUT_DIM: {INPUT_DIM} (6D spectral features)")
    print(f"  - EMBEDDING_DIM: {EMBEDDING_DIM}")
    print(f"  - K_SIZE: {K_SIZE} (directional k-NN)")
    print(f"  - NODE_PADDING_SIZE: {NODE_PADDING_SIZE}")
    print("=" * 70)
    print(f"Spectral Features:")
    print(f"  - ALPHA_DECAY: {ALPHA_DECAY}")
    print(f"  - N_CLUSTERS: {N_CLUSTERS}")
    print(f"  - SPECTRAL_UPDATE_INTERVAL: {SPECTRAL_UPDATE_INTERVAL}")
    print("=" * 70)
    print(f"Graph Generation:")
    print(f"  - USE_SKELETON_SAMPLING: {USE_SKELETON_SAMPLING}")
    print(f"  - TARGET_NODE_RATIO: {TARGET_NODE_RATIO}")
    print(f"  - NUM_SECTORS: {NUM_SECTORS}")
    print("=" * 70)


if __name__ == "__main__":
    print_config()
