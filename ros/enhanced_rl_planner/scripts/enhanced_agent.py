#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced Agent for ARiADNE ROS Planner

This agent uses the 6D spectral features from the training code:
[x, y, utility, guidepost, bridge_label, cluster_id]

Key enhancements over original Agent:
1. 6D node features (vs 4D in original)
2. Skeleton-guided graph generation
3. Temporal decay guidepost
4. Spectral clustering features (bridge_label, cluster_id)
5. Padding to NODE_PADDING_SIZE for fixed network input
"""

import time
from copy import deepcopy
import numpy as np
import torch

import enhanced_parameter as parameter
from utils import *
from enhanced_graph_generator import EnhancedGraphGenerator
from spectral_analyzer import SpectralAnalyzer


class EnhancedAgent:
    """
    Enhanced Agent with 6D spectral features.

    This agent replaces the original Agent class and uses:
    - EnhancedGraphGenerator for skeleton-guided graph generation
    - SpectralAnalyzer for bridge/cluster feature computation
    - Temporal decay guidepost system
    - Fixed-size padding for network input
    """

    def __init__(self, policy_net, device='cpu', plot=False):
        """
        Initialize the enhanced agent.

        Args:
            policy_net: Enhanced PolicyNet with 6D input
            device: PyTorch device ('cpu' or 'cuda')
            plot: Whether to enable plotting
        """
        self.device = device
        self.policy_net = policy_net
        self.plot = plot

        # Location and map
        self.location = None
        self.map_info = None

        # Map related parameters
        self.cell_size = parameter.CELL_SIZE
        self.node_resolution = parameter.NODE_RESOLUTION
        self.updating_map_size = parameter.UPDATING_MAP_SIZE

        # Map and updating map
        self.map_info = None
        self.updating_map_info = None
        self.old_map_info = None

        # Frontiers
        self.frontier = set()

        # Enhanced graph generator (replaces NodeManager)
        self.graph_generator = None  # Will be initialized when map size is known
        self.map_initialized = False

        # Spectral analyzer
        self.spectral_analyzer = SpectralAnalyzer(
            n_clusters=parameter.N_CLUSTERS,
            max_bridge_ratio=0.2
        )

        # Graph data
        self.node_coords = None
        self.utility = None
        self.guidepost = None
        self.graph_edges = None
        self.current_index = None
        self.adjacent_matrix = None
        self.neighbor_indices = None

        # Spectral features
        self.bridge_labels = None
        self.cluster_labels = None

        # Step counter for temporal decay
        self.step_counter = 0

        # Spectral update interval
        self.spectral_update_interval = parameter.SPECTRAL_UPDATE_INTERVAL

    def reset(self):
        """Reset agent state for new episode."""
        self.location = None
        self.map_info = None
        self.old_map_info = None
        self.frontier = set()
        self.map_initialized = False

        if self.graph_generator is not None:
            self.graph_generator = None

        self.spectral_analyzer.reset()
        self.node_coords = None
        self.utility = None
        self.guidepost = None
        self.graph_edges = None
        self.bridge_labels = None
        self.cluster_labels = None
        self.step_counter = 0

    def update_map(self, map_info):
        """Update the global map."""
        self.old_map_info = self.map_info
        self.map_info = map_info

        # Initialize graph generator if needed
        if not self.map_initialized:
            map_size = (map_info.map.shape[0], map_info.map.shape[1])
            self.graph_generator = EnhancedGraphGenerator(
                map_size=map_size,
                k_size=parameter.K_SIZE,
                sensor_range=int(parameter.SENSOR_RANGE / self.cell_size),
                plot=self.plot
            )
            self.map_initialized = True
        else:
            # Map origin may have changed - need to transform existing node coordinates
            # This happens because ROS map gets padded and origin shifts
            if self.old_map_info is not None and self.graph_generator.node_coords is not None:
                if len(self.graph_generator.node_coords) > 0:
                    # Check if map origin changed
                    old_origin_x = self.old_map_info.map_origin_x
                    old_origin_y = self.old_map_info.map_origin_y
                    new_origin_x = map_info.map_origin_x
                    new_origin_y = map_info.map_origin_y

                    if old_origin_x != new_origin_x or old_origin_y != new_origin_y:
                        # Convert old pixel coords to world coords using OLD map info
                        old_node_coords_pixel = self.graph_generator.node_coords
                        world_coords = np.zeros_like(old_node_coords_pixel, dtype=np.float64)
                        world_coords[:, 0] = old_origin_x + old_node_coords_pixel[:, 0] * self.old_map_info.cell_size
                        world_coords[:, 1] = old_origin_y + old_node_coords_pixel[:, 1] * self.old_map_info.cell_size

                        # Convert world coords to new pixel coords using NEW map info
                        new_node_coords_pixel = np.zeros_like(world_coords, dtype=np.float64)
                        new_node_coords_pixel[:, 0] = (world_coords[:, 0] - new_origin_x) / map_info.cell_size
                        new_node_coords_pixel[:, 1] = (world_coords[:, 1] - new_origin_y) / map_info.cell_size

                        # Update graph generator's node coords
                        self.graph_generator.node_coords = new_node_coords_pixel.astype(int)

            # Update graph generator's map size
            self.graph_generator.map_x = map_info.map.shape[1]
            self.graph_generator.map_y = map_info.map.shape[0]

    def update_updating_map(self, location):
        """Get the updating map region around robot."""
        self.updating_map_info = self.get_updating_map(location)

    def update_location(self, location):
        """Update robot location and mark visited."""
        self.location = location

        if self.graph_generator is not None and self.map_info is not None:
            # Convert world coordinates to pixel coordinates for timestamp recording
            # This is needed because node_coords in graph_generator are in pixel coordinates
            location_pixel = get_cell_position_from_coords(location, self.map_info)
            # Record visit with timestamp for temporal decay guidepost
            self.graph_generator.add_route_node_with_timestamp(location_pixel)

    def update_frontiers(self):
        """Update frontier detection using global map."""
        # Use global map for frontier detection (same as original ROS planner)
        self.frontier = get_frontier_in_map(self.map_info)

        # Diagnostic: Print frontier statistics every 10 steps
        if hasattr(self, 'step_count') and self.step_count % 10 == 0:
            n_frontiers = len(self.frontier)
            if n_frontiers > 0:
                frontier_array = np.array(list(self.frontier))
                x_min, x_max = frontier_array[:, 0].min(), frontier_array[:, 0].max()
                y_min, y_max = frontier_array[:, 1].min(), frontier_array[:, 1].max()
                print(f"[Frontier Diagnostic] Count: {n_frontiers}, "
                      f"X range: [{x_min:.1f}, {x_max:.1f}], "
                      f"Y range: [{y_min:.1f}, {y_max:.1f}]")

    def get_updating_map(self, location):
        """Get the submap around current location that may need updating."""
        updating_map_origin_x = location[0] - self.updating_map_size / 2
        updating_map_origin_y = location[1] - self.updating_map_size / 2

        updating_map_top_x = updating_map_origin_x + self.updating_map_size
        updating_map_top_y = updating_map_origin_y + self.updating_map_size

        min_x = self.map_info.map_origin_x
        min_y = self.map_info.map_origin_y
        max_x = self.map_info.map_origin_x + self.cell_size * (self.map_info.map.shape[1] - 1)
        max_y = self.map_info.map_origin_y + self.cell_size * (self.map_info.map.shape[0] - 1)

        # Clip to map bounds
        updating_map_origin_x = max(updating_map_origin_x, min_x)
        updating_map_origin_y = max(updating_map_origin_y, min_y)
        updating_map_top_x = min(updating_map_top_x, max_x)
        updating_map_top_y = min(updating_map_top_y, max_y)

        # Align to cell boundaries
        updating_map_origin_x = (updating_map_origin_x // self.cell_size + 1) * self.cell_size
        updating_map_origin_y = (updating_map_origin_y // self.cell_size + 1) * self.cell_size
        updating_map_top_x = (updating_map_top_x // self.cell_size) * self.cell_size
        updating_map_top_y = (updating_map_top_y // self.cell_size) * self.cell_size

        updating_map_origin_x = np.round(updating_map_origin_x, 1)
        updating_map_origin_y = np.round(updating_map_origin_y, 1)
        updating_map_top_x = np.round(updating_map_top_x, 1)
        updating_map_top_y = np.round(updating_map_top_y, 1)

        updating_map_origin = np.array([updating_map_origin_x, updating_map_origin_y])
        updating_map_origin_in_global_map = get_cell_position_from_coords(updating_map_origin, self.map_info)

        updating_map_top = np.array([updating_map_top_x, updating_map_top_y])
        updating_map_top_in_global_map = get_cell_position_from_coords(updating_map_top, self.map_info)

        updating_map = self.map_info.map[
            updating_map_origin_in_global_map[1]:updating_map_top_in_global_map[1] + 1,
            updating_map_origin_in_global_map[0]:updating_map_top_in_global_map[0] + 1
        ]

        updating_map_info = MapInfo(updating_map, updating_map_origin_x, updating_map_origin_y, self.cell_size)
        return updating_map_info

    def update_planning_state(self, map_info, location):
        """
        Update the complete planning state using EnhancedGraphGenerator.

        This is the main entry point called by the planner.
        Uses enhanced_graph_generator.py with:
        - Skeleton-guided sampling for narrow passages
        - Temporal decay guidepost
        - Spectral features (bridge_label, cluster_id)

        The graph generator works in PIXEL coordinates internally.
        We convert between world and pixel coordinates as needed.
        """
        self.update_map(map_info)
        self.update_location(location)
        self.update_updating_map(self.location)
        self.update_frontiers()

        print(f"[update_planning_state] Step {self.step_counter}, "
              f"map shape: {map_info.map.shape}, "
              f"location: {location}, "
              f"frontiers: {len(self.frontier)}")

        # Get frontiers in world coordinates, then convert to pixel
        frontiers_world = self.frontier
        frontiers_pixel = np.array([]).reshape(0, 2)
        if len(frontiers_world) > 0:
            frontiers_array = np.array(list(frontiers_world)).reshape(-1, 2)
            frontiers_pixel = get_cell_position_from_coords(frontiers_array, self.map_info)

        # Convert robot location to pixel coordinates for graph generator
        robot_location_pixel = get_cell_position_from_coords(location, self.map_info)

        # Get the map (robot_belief) for graph generation
        robot_belief = self.map_info.map

        # ============================================================
        # Use EnhancedGraphGenerator for graph generation
        # This provides skeleton-guided sampling, temporal decay, etc.
        # ============================================================

        # ============================================================
        # Graph Generation Strategy:
        # - Step 0: Initial full generation
        # - Every FULL_GRAPH_REGEN_INTERVAL steps: Full regeneration
        # - When node count is too low: Force full regeneration
        # - Other steps: Incremental update
        #
        # Why full regeneration? Incremental update only samples NEW
        # discovered areas (often <10 points), causing severe under-sampling.
        # Full regeneration samples ENTIRE explored area for proper coverage.
        # ============================================================

        regen_interval = getattr(parameter, 'FULL_GRAPH_REGEN_INTERVAL', 15)

        # Check if current node count is too low (safety trigger)
        current_node_count = len(self.node_coords) if self.node_coords is not None else 0
        free_area = self.graph_generator.free_area(robot_belief)
        expected_node_count = int(len(free_area) * self.graph_generator.node_percentage)
        expected_node_count = max(expected_node_count, 50)  # At least 50 expected

        # CONSERVATIVE force regeneration: Only if critically under-sampled
        # Changed threshold from 50% to 20% to avoid unnecessary regeneration
        # This prevents existing graph from being destroyed unless truly necessary
        force_regen = (current_node_count < 0.2 * expected_node_count and
                      current_node_count < 30 and  # Changed from 100 to 30
                      self.step_counter > 0)

        # DEBUG: Log regeneration decision
        print(f"[GraphStrategy DEBUG] Step={self.step_counter}, regen_interval={regen_interval}, " +
              f"nodes={current_node_count}, expected={expected_node_count}, " +
              f"step%interval={self.step_counter % regen_interval if regen_interval > 0 else 'N/A'}, " +
              f"force_regen={force_regen}")

        # Disable periodic full regeneration
        # Full regeneration CLEARS all existing nodes and edges, which violates
        # the incremental update principle. Only regenerate on first step or if
        # node count is critically low (safety trigger).
        #
        # Original logic included periodic regeneration every 15 steps:
        #   (regen_interval > 0 and self.step_counter % regen_interval == 0)
        # This caused existing graph structure to be destroyed!
        #
        should_full_regen = (self.step_counter == 0 or force_regen)

        if force_regen:
            print(f"[GraphStrategy] Step {self.step_counter}: FORCED REGENERATION - nodes too few " +
                  f"({current_node_count} < 50% of {expected_node_count})")

        if should_full_regen:
            # Full graph generation: samples from entire explored area
            print(f"[GraphStrategy] Step {self.step_counter}: FULL REGENERATION (covers entire explored area)")
            node_coords_pixel, graph_edges, node_utility, guidepost = \
                self.graph_generator.generate_graph(
                    robot_location_pixel, robot_belief, frontiers_pixel
                )
        else:
            # Incremental update: only samples new discovered areas
            # IMPORTANT: Handle ROS map expansion correctly
            # When map origin changes, old_robot_belief is in different coordinate system
            # We need to align them or use a different approach

            old_robot_belief = None
            if self.old_map_info is not None:
                # Check if map size/origin changed
                old_shape = self.old_map_info.map.shape
                new_shape = robot_belief.shape
                old_origin = (self.old_map_info.map_origin_x, self.old_map_info.map_origin_y)
                new_origin = (self.map_info.map_origin_x, self.map_info.map_origin_y)

                if old_shape == new_shape and old_origin == new_origin:
                    # Same coordinate system, can use directly
                    old_robot_belief = self.old_map_info.map
                else:
                    # Map expanded or origin shifted - need to align old belief to new coordinates
                    old_robot_belief = self._align_old_belief_to_new(
                        self.old_map_info, self.map_info
                    )

            if old_robot_belief is None:
                old_robot_belief = robot_belief

            print(f"[GraphStrategy] Step {self.step_counter}: INCREMENTAL UPDATE (only new areas)")
            node_coords_pixel, graph_edges, node_utility, guidepost = \
                self.graph_generator.update_graph(
                    robot_location_pixel, robot_belief, old_robot_belief,
                    frontiers_pixel, frontiers_pixel  # old_frontiers same as current
                )

        # ============================================================
        # Convert pixel coordinates back to WORLD coordinates
        # This is needed for ROS visualization and waypoint publishing
        # ============================================================

        if node_coords_pixel is not None and len(node_coords_pixel) > 0:
            # Convert node coordinates from pixel to world
            self.node_coords = get_coords_from_cell_position_batch(node_coords_pixel, self.map_info)
        else:
            self.node_coords = np.array([]).reshape(0, 2)

        # Store other graph data
        self.utility = node_utility.flatten() if node_utility is not None else np.array([])
        self.guidepost = guidepost if guidepost is not None else np.zeros((len(self.node_coords), 1))

        # Convert graph edges format
        if graph_edges is not None:
            self.graph_edges = {}
            total_edges = 0
            for from_node_str, edges in graph_edges.items():
                self.graph_edges[from_node_str] = {}
                for to_node_str, edge in edges.items():
                    self.graph_edges[from_node_str][to_node_str] = edge.length
                    total_edges += 1
            print(f"[Agent] Graph edges: {len(self.graph_edges)} nodes, {total_edges} directed edges")
        else:
            self.graph_edges = {}
            print(f"[Agent] Warning: No graph edges provided!")

        # Update step counter
        self.graph_generator.update_step_counter()

        # Update spectral features periodically
        if self.step_counter % self.spectral_update_interval == 0:
            self._update_spectral_features()

        # Update current node index (in world coordinates)
        old_current_index = self.current_index
        self._update_current_index(location)

        # Verify current node has edges
        if self.current_index is not None:
            current_str = str(self.current_index)
            if current_str in self.graph_edges:
                n_neighbors = len(self.graph_edges[current_str])
                print(f"[Agent] Current node {self.current_index} has {n_neighbors} neighbors")
            else:
                print(f"[Agent] WARNING: Current node {self.current_index} has NO edges in graph!")
                print(f"[Agent] Will fallback to nearest nodes as neighbors")

        self.step_counter += 1

    # Note: Node generation, utility update, edge building, and guidepost update
    # are now handled by EnhancedGraphGenerator. The following methods are kept
    # for backward compatibility but are no longer used in the main flow.

    def _update_guidepost_on_visit(self, location):
        """Record visit for guidepost update (delegated to graph_generator)."""
        if self.graph_generator is not None:
            # Convert location to pixel coordinates
            location_pixel = get_cell_position_from_coords(location, self.map_info)
            self.graph_generator.add_route_node_with_timestamp(location_pixel)

    # Legacy method stubs - no longer used but kept for potential future use
    def _legacy_init_node_data(self, n_nodes):
        """Initialize node data arrays - LEGACY, now handled by graph_generator."""
        pass

    def _legacy_add_new_nodes(self, new_coords):
        """Add new nodes - LEGACY, now handled by graph_generator."""
        pass

    def _legacy_remove_invalid_nodes(self):
        """Remove invalid nodes - LEGACY, now handled by graph_generator."""
        pass

    def _legacy_update_all_utilities(self, frontiers):
        """Update utilities - LEGACY, now handled by graph_generator."""
        pass

    def _legacy_update_graph_edges(self):
        """Update edges - LEGACY, now handled by graph_generator."""
        pass

    def _legacy_update_guidepost(self, location):
        """Update guidepost - LEGACY, now handled by graph_generator."""
        pass

    def _align_old_belief_to_new(self, old_map_info, new_map_info):
        """
        Align old belief map to new coordinate system when map expands.

        When ROS map expands, the origin shifts and size changes.
        We need to place the old belief in the correct position within
        the new (larger) map to correctly identify newly discovered areas.

        Returns:
            Aligned old belief map with same shape as new map
        """
        old_map = old_map_info.map
        new_map = new_map_info.map

        # Create new belief filled with UNKNOWN (so new areas appear as "new free")
        aligned_belief = np.full(new_map.shape, parameter.UNKNOWN, dtype=new_map.dtype)

        # Calculate offset between old and new origins
        # Origin is bottom-left corner in world coordinates
        offset_x_world = old_map_info.map_origin_x - new_map_info.map_origin_x
        offset_y_world = old_map_info.map_origin_y - new_map_info.map_origin_y

        # Convert to pixel offset
        offset_x_pixel = int(round(offset_x_world / new_map_info.cell_size))
        offset_y_pixel = int(round(offset_y_world / new_map_info.cell_size))

        # Calculate the region in new map where old map should be placed
        # Note: y-axis in image is inverted (row 0 is top)
        old_h, old_w = old_map.shape
        new_h, new_w = new_map.shape

        # Source region in old map
        src_x_start = max(0, -offset_x_pixel)
        src_y_start = max(0, -offset_y_pixel)
        src_x_end = min(old_w, new_w - offset_x_pixel)
        src_y_end = min(old_h, new_h - offset_y_pixel)

        # Destination region in new map
        dst_x_start = max(0, offset_x_pixel)
        dst_y_start = max(0, offset_y_pixel)
        dst_x_end = dst_x_start + (src_x_end - src_x_start)
        dst_y_end = dst_y_start + (src_y_end - src_y_start)

        # Copy old belief to aligned position
        if src_x_end > src_x_start and src_y_end > src_y_start:
            aligned_belief[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = \
                old_map[src_y_start:src_y_end, src_x_start:src_x_end]

        return aligned_belief

    def _convert_map_to_belief(self, ros_map):
        """
        Convert ROS map format to training belief format.

        ROS format: FREE=0, OCCUPIED=100, UNKNOWN=-1
        Training format: FREE=255, OBSTACLE=1, UNKNOWN=127
        """
        belief = np.zeros_like(ros_map, dtype=np.uint8)
        belief[ros_map == parameter.FREE] = 255
        belief[ros_map == parameter.OCCUPIED] = 1
        belief[ros_map == parameter.UNKNOWN] = 127
        return belief

    def _update_spectral_features(self):
        """Update spectral clustering features (bridge_label, cluster_id)."""
        if self.node_coords is None or len(self.node_coords) < 2:
            n_nodes = len(self.node_coords) if self.node_coords is not None else 0
            self.bridge_labels = np.zeros(n_nodes, dtype=np.float32)
            self.cluster_labels = np.zeros(n_nodes, dtype=np.float32)
            return

        # Perform spectral analysis
        spectral_result = self.spectral_analyzer.analyze(self.node_coords, self.graph_edges)

        self.bridge_labels = spectral_result['bridge_labels']
        self.cluster_labels = spectral_result['cluster_labels']

        # Debug: Log spectral features
        n_bridges = np.sum(self.bridge_labels > 0) if self.bridge_labels is not None else 0
        n_clusters = len(np.unique(self.cluster_labels)) if self.cluster_labels is not None else 0
        print(f"[Spectral] Updated: {n_bridges} bridge points, {n_clusters} clusters")

    def _update_current_index(self, robot_location):
        """Find current node index for robot location (in world coordinates)."""
        if self.node_coords is None or len(self.node_coords) == 0:
            self.current_index = 0
            return

        # Find closest node to robot (both in world coordinates)
        distances = np.linalg.norm(self.node_coords - robot_location, axis=1)
        self.current_index = np.argmin(distances)

        # Update neighbor indices
        self._update_neighbor_indices()

    def _update_neighbor_indices(self):
        """Update neighbor indices for current node."""
        if self.graph_edges is None or self.current_index is None:
            # Fallback: find nearest nodes as neighbors
            self.neighbor_indices = self._find_nearest_nodes_as_neighbors()
            return

        current_str = str(self.current_index)
        if current_str in self.graph_edges and len(self.graph_edges[current_str]) > 0:
            neighbors = list(self.graph_edges[current_str].keys())
            self.neighbor_indices = np.array([int(n) for n in neighbors])
        else:
            # Current node has no edges - find nearest nodes as neighbors
            print(f"[Agent] Warning: Node {self.current_index} has no edges! Finding nearest nodes...")
            self.neighbor_indices = self._find_nearest_nodes_as_neighbors()

    def _find_nearest_nodes_as_neighbors(self):
        """Find nearest nodes as fallback neighbors when graph edges are missing."""
        if self.node_coords is None or len(self.node_coords) <= 1:
            return np.array([0])

        current_pos = self.node_coords[self.current_index]
        distances = np.linalg.norm(self.node_coords - current_pos, axis=1)

        # Sort by distance, exclude current node
        sorted_indices = np.argsort(distances)
        neighbors = []
        for idx in sorted_indices:
            if idx != self.current_index:
                neighbors.append(idx)
                if len(neighbors) >= parameter.K_SIZE:
                    break

        if len(neighbors) == 0:
            # Last resort: include all other nodes
            neighbors = [i for i in range(len(self.node_coords)) if i != self.current_index]

        return np.array(neighbors) if len(neighbors) > 0 else np.array([0])

    def get_observation(self, robot_location):
        """
        Get 6D observation for policy network.

        Returns observation in the format expected by the enhanced PolicyNet:
        [node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask]

        Node inputs shape: (1, N, 6) where features are:
        [x, y, utility, guidepost, bridge_label, cluster_id]

        IMPORTANT: Normalization must match training code (worker.py):
        - x, y: pixel_coords / 640 (training uses 640x480 maps)
        - utility: utility / 50
        - guidepost: already in [0, 1]
        - bridge_label: 0 or 1
        - cluster_id: raw integer (not normalized in training!)
        """
        if self.node_coords is None or len(self.node_coords) == 0:
            # Return dummy observation
            return self._get_dummy_observation()

        n_nodes = len(self.node_coords)

        # ============================================================
        # CRITICAL: Use PIXEL coordinates and normalize to [0, 1] range
        # Training code uses: node_coords / 640 (for 640x480 maps)
        # We use current map's max dimension to keep values in similar range
        # ============================================================

        # Get node coordinates in PIXEL coordinates (from graph_generator)
        # node_coords are stored in world coordinates, convert back to pixel
        robot_location_pixel = get_cell_position_from_coords(robot_location, self.map_info)

        # Get pixel coordinates of all nodes
        node_coords_pixel = np.zeros((n_nodes, 2))
        for i in range(n_nodes):
            node_coords_pixel[i] = get_cell_position_from_coords(self.node_coords[i], self.map_info)

        # Update current node's position to robot's pixel position
        node_coords_pixel[self.current_index] = robot_location_pixel

        # Coordinates are expressed relative to the robot and divided by half of
        # UPDATING_MAP_SIZE, as in ARiADNE-ROS-Planner, so that the input range does
        # not depend on the size of the map (the 2D training uses absolute
        # coordinates on a fixed 640 x 480 map).
        # Get current robot position (pixel coordinates)
        current_pos_pixel = robot_location_pixel.copy()

        # Calculate RELATIVE coordinates (all nodes relative to robot)
        # This matches original ARiADNE-ROS-Planner agent.py:205-207
        node_coords_relative = np.concatenate(
            (node_coords_pixel[:, 0].reshape(-1, 1) - current_pos_pixel[0],
             node_coords_pixel[:, 1].reshape(-1, 1) - current_pos_pixel[1]),
            axis=-1
        )

        # Normalization factor: UPDATING_MAP_SIZE / 2 (fixed, based on sensor range)
        NORM_FACTOR = parameter.UPDATING_MAP_SIZE / 2.0  # 44 meters (88/2)

        # Convert to meters and normalize
        # node_coords_relative is in pixels, convert to meters first
        node_coords_relative_meters = node_coords_relative * self.cell_size
        node_coords_normalized = node_coords_relative_meters / NORM_FACTOR

        # Normalize utility by 50 (matches training: node_utility / 50)
        node_utility = self.utility.reshape(-1, 1) / 50.0

        # ============================================================
        # Distance Bonus: Encourage selecting farther waypoints
        # This compensates for the distance penalty learned during training
        # by adding a bonus to utility for nodes farther from current position
        # ============================================================
        if getattr(parameter, 'ENABLE_DISTANCE_BONUS', False):
            # Calculate distance from current position to all nodes
            current_pos = robot_location_pixel
            distances = np.linalg.norm(node_coords_pixel - current_pos, axis=1)

            # Apply distance bonus: bonus = weight * max(0, (distance - min_dist) / scale)
            weight = getattr(parameter, 'DISTANCE_BONUS_WEIGHT', 0.5)
            scale = getattr(parameter, 'DISTANCE_BONUS_SCALE', 100.0)
            min_dist = getattr(parameter, 'MIN_PREFERRED_DISTANCE', 30)

            # Calculate bonus (normalized similar to utility)
            distance_bonus = weight * np.maximum(0, (distances - min_dist) / scale)
            distance_bonus = distance_bonus.reshape(-1, 1)

            # Add bonus to utility (already normalized, so this adds to the signal)
            node_utility = node_utility + distance_bonus

            # Debug: log distance bonus for current neighbors
            if self.current_index < len(node_coords_pixel):
                neighbor_dists = distances[distances > 0]
                if len(neighbor_dists) > 0:
                    max_bonus = np.max(distance_bonus)
                    if max_bonus > 0.01:
                        print(f"[DistBonus] max_bonus={max_bonus:.3f}, max_dist={np.max(distances):.1f}px")

        # Get guidepost (already in [0, 1] from temporal decay)
        node_guidepost = self.guidepost.reshape(-1, 1) if self.guidepost is not None else np.zeros((n_nodes, 1))

        # Get spectral features
        # bridge_label: 0 or 1 (same as training)
        if self.bridge_labels is None or len(self.bridge_labels) != n_nodes:
            bridge_labels = np.zeros((n_nodes, 1), dtype=np.float32)
        else:
            bridge_labels = self.bridge_labels.reshape(-1, 1)

        # cluster_id: raw integer (training does NOT normalize this!)
        if self.cluster_labels is None or len(self.cluster_labels) != n_nodes:
            cluster_labels = np.zeros((n_nodes, 1), dtype=np.float32)
        else:
            # Keep as raw integer, same as training
            cluster_labels = self.cluster_labels.reshape(-1, 1).astype(np.float32)

        # Concatenate 6D features: [x, y, utility, guidepost, bridge_label, cluster_id]
        node_inputs = np.concatenate([
            node_coords_normalized,  # 2D (pixel / 640)
            node_utility,            # 1D (utility / 50)
            node_guidepost,          # 1D (0-1 from decay)
            bridge_labels,           # 1D (0 or 1)
            cluster_labels           # 1D (raw integer)
        ], axis=1)  # Total: 6D

        # Apply padding to NODE_PADDING_SIZE
        node_inputs_padded, node_padding_mask = self._apply_padding(node_inputs, n_nodes)

        # Build edge mask (adjacency matrix)
        edge_mask = self._build_edge_mask(n_nodes)
        edge_mask_padded = self._apply_edge_mask_padding(edge_mask, n_nodes)

        # Get current edge (neighbor indices)
        current_edge = self._get_current_edge_padded(n_nodes)

        # Build edge padding mask
        edge_padding_mask = self._build_edge_padding_mask(current_edge)

        # Current index - shape: (1,) to match training code (single value tensor)
        current_index = torch.tensor([self.current_index]).to(self.device)

        # Return in order expected by PolicyNet.forward():
        # node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask
        return [node_inputs_padded, current_edge, current_index,
                node_padding_mask, edge_padding_mask, edge_mask_padded]

    def _apply_padding(self, node_inputs, n_nodes):
        """Apply padding to fixed size.

        Returns tensors matching training code format:
        - node_inputs: (n_nodes, 6) - no batch dimension
        - node_padding_mask: (n_nodes,) - 1D mask
        """
        padding_size = parameter.NODE_PADDING_SIZE

        if n_nodes >= padding_size:
            # Truncate if too many nodes (keep first padding_size nodes)
            node_inputs_padded = node_inputs[:padding_size]
            node_padding_mask = torch.zeros((padding_size,), dtype=torch.int64).to(self.device)
        else:
            # Pad with zeros
            pad_amount = padding_size - n_nodes
            node_inputs_padded = np.pad(node_inputs, ((0, pad_amount), (0, 0)), mode='constant')
            # Create mask: 0 for real nodes, 1 for padded nodes
            node_padding_mask = torch.zeros((n_nodes,), dtype=torch.int64).to(self.device)
            node_padding = torch.ones((pad_amount,), dtype=torch.int64).to(self.device)
            node_padding_mask = torch.cat((node_padding_mask, node_padding), dim=-1)

        # Return shape: (n_nodes, 6) without batch dimension (same as training)
        node_inputs_tensor = torch.FloatTensor(node_inputs_padded).to(self.device)
        return node_inputs_tensor, node_padding_mask

    def _build_edge_mask(self, n_nodes):
        """Build adjacency matrix (edge mask)."""
        edge_mask = np.ones((n_nodes, n_nodes), dtype=np.int32)

        if self.graph_edges is not None:
            for from_node_str, neighbors in self.graph_edges.items():
                try:
                    from_node = int(from_node_str)
                    if from_node < n_nodes:
                        for to_node_str in neighbors.keys():
                            to_node = int(to_node_str)
                            if to_node < n_nodes:
                                edge_mask[from_node, to_node] = 0
                except (ValueError, TypeError):
                    continue

        return edge_mask

    def _apply_edge_mask_padding(self, edge_mask, n_nodes):
        """Apply padding to edge mask.

        Returns edge_mask in shape (n_nodes, n_nodes) without batch dimension.
        """
        padding_size = parameter.NODE_PADDING_SIZE

        if n_nodes >= padding_size:
            edge_mask_padded = edge_mask[:padding_size, :padding_size]
        else:
            # Create padded mask (1 = masked/no edge)
            edge_mask_padded = np.ones((padding_size, padding_size), dtype=np.int32)
            edge_mask_padded[:n_nodes, :n_nodes] = edge_mask

        # Return shape: (n_nodes, n_nodes) without batch dimension
        return torch.from_numpy(edge_mask_padded).float().to(self.device)

    def _get_current_edge_padded(self, n_nodes):
        """Get current node's neighbor indices with padding to K_SIZE.

        Returns edge_inputs in shape (k_size,) to match training code format.

        IMPORTANT: The model masks position 0 with `current_mask[:, :, 0] = 1`,
        so we must insert the current node at position 0 (as in training).
        Real selectable neighbors start from position 1.
        """
        k_size = parameter.K_SIZE

        if self.neighbor_indices is None or len(self.neighbor_indices) == 0:
            # Fallback: use nearest nodes as neighbors (should not happen if _update_neighbor_indices works)
            neighbors = self._find_nearest_nodes_as_neighbors()
        else:
            neighbors = self.neighbor_indices.copy()

        # ============================================================
        # CRITICAL VALIDATION: Verify all neighbors are actually connected
        # ============================================================
        if self.graph_edges is not None and self.current_index is not None:
            current_str = str(self.current_index)
            actual_neighbors = set()
            if current_str in self.graph_edges:
                actual_neighbors = set(int(n) for n in self.graph_edges[current_str].keys())

            # Filter neighbors to only include those actually in graph
            valid_neighbors = []
            invalid_neighbors = []
            for n in neighbors:
                if n == self.current_index:
                    continue  # Skip self
                if n in actual_neighbors:
                    valid_neighbors.append(n)
                else:
                    invalid_neighbors.append(n)

            # Report if we found invalid neighbors
            if len(invalid_neighbors) > 0:
                print(f"\n{'='*70}")
                print(f"[EDGE_INPUTS WARNING] Current node {self.current_index} neighbor list contains disconnected nodes!")
                print(f"  neighbor_indices had {len(neighbors)} nodes")
                print(f"  graph_edges has {len(actual_neighbors)} actual neighbors")
                print(f"  Invalid neighbors (not in graph): {invalid_neighbors[:10]}")
                print(f"  Valid neighbors: {len(valid_neighbors)}")
                print(f"  Using only VALID neighbors for edge_inputs")
                print(f"{'='*70}\n")

            neighbors = np.array(valid_neighbors) if len(valid_neighbors) > 0 else np.array([])
        else:
            # Filter out current index from neighbors to avoid duplicates
            neighbors = np.array([n for n in neighbors if n != self.current_index])

        # If no valid neighbors after filtering, find nearest nodes
        if len(neighbors) == 0:
            print(f"[EDGE_INPUTS] No valid connected neighbors! Using nearest nodes as fallback...")
            neighbors = self._find_nearest_nodes_as_neighbors()
            neighbors = np.array([n for n in neighbors if n != self.current_index])

        # CRITICAL: Insert current_index at position 0 to match training format
        # The model will mask this position, so real neighbors start from index 1
        neighbors_with_current = np.concatenate([[self.current_index], neighbors])

        # Pad or truncate to K_SIZE
        if len(neighbors_with_current) >= k_size:
            current_edge = neighbors_with_current[:k_size]
        else:
            # Pad with 0 (same as training code)
            pad_amount = k_size - len(neighbors_with_current)
            current_edge = np.pad(neighbors_with_current, (0, pad_amount), mode='constant',
                                 constant_values=0)

        # Return shape: (k_size,) to match training format
        # CRITICAL: Must be dtype=torch.long (int64) for torch.gather() operation
        return torch.tensor(current_edge, dtype=torch.long).to(self.device)

    def _build_edge_padding_mask(self, current_edge):
        """Build edge padding mask.

        Returns edge_padding_mask in shape (k_size,) to match training code.
        Marks padded edges (value 0) with 1.
        """
        k_size = parameter.K_SIZE
        edge_padding_mask = torch.zeros((k_size,), dtype=torch.int64).to(self.device)

        # Mark edges with value 0 as padded (same as training code)
        one = torch.ones_like(edge_padding_mask, dtype=torch.int64).to(self.device)
        edge_padding_mask = torch.where(current_edge == 0, one, edge_padding_mask)

        return edge_padding_mask

    def _get_dummy_observation(self):
        """Get dummy observation when no nodes available."""
        k_size = parameter.K_SIZE
        padding_size = parameter.NODE_PADDING_SIZE

        # Match training code tensor shapes exactly
        node_inputs = torch.zeros((padding_size, 6)).to(self.device)  # (n_nodes, 6)
        node_padding_mask = torch.ones((padding_size,), dtype=torch.int64).to(self.device)  # (n_nodes,)
        edge_mask = torch.ones((padding_size, padding_size)).to(self.device)  # (n_nodes, n_nodes)
        current_index = torch.tensor([0]).to(self.device)  # (1,)
        current_edge = torch.zeros((k_size,), dtype=torch.long).to(self.device)  # (k_size,)
        edge_padding_mask = torch.ones((k_size,), dtype=torch.int64).to(self.device)  # (k_size,)

        # Return in order expected by PolicyNet.forward():
        # node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask
        return [node_inputs, current_edge, current_index, node_padding_mask, edge_padding_mask, edge_mask]

    def select_next_waypoint(self, observation, greedy=True):
        """
        Select next waypoint using policy network.

        Args:
            observation: Output from get_observation()
            greedy: Whether to use greedy (argmax) or stochastic selection

        Returns:
            next_position: World coordinates of next waypoint
            next_node_index: Index of next node in graph
        """
        # Observation order: node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask
        node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask = observation

        # Add batch dimension for model inference (same as enhanced_worker.py)
        node_inputs_batch = node_inputs.unsqueeze(0)
        edge_inputs_batch = edge_inputs.unsqueeze(0).unsqueeze(0)
        current_index_batch = current_index.unsqueeze(0).unsqueeze(0)
        node_padding_mask_batch = node_padding_mask.unsqueeze(0)
        edge_padding_mask_batch = edge_padding_mask.unsqueeze(0).unsqueeze(0)
        edge_mask_batch = edge_mask.unsqueeze(0)

        with torch.no_grad():
            logp = self.policy_net(node_inputs_batch, edge_inputs_batch, current_index_batch,
                                   node_padding_mask_batch, edge_padding_mask_batch, edge_mask_batch)

        if greedy:
            action_index = torch.argmax(logp, dim=1).long()
        else:
            action_index = torch.multinomial(logp.exp(), 1).long().squeeze(1)

        # edge_inputs is shape (k_size,), get the node index at action_index
        next_node_index = edge_inputs[action_index.item()].item()

        # ===================================================================
        # CRITICAL VALIDATION: Verify selected node is actually connected
        # ===================================================================
        current_idx = current_index.item()

        # Check if next_node_index is in actual graph neighbors
        if self.graph_edges is not None:
            current_str = str(current_idx)
            if current_str in self.graph_edges:
                actual_neighbors = set(int(n) for n in self.graph_edges[current_str].keys())

                if next_node_index not in actual_neighbors and next_node_index != current_idx:
                    print(f"\n{'='*70}")
                    print(f"[VALIDATION ERROR] Selected node NOT connected!")
                    print(f"  Current node: {current_idx}")
                    print(f"  Selected node: {next_node_index}")
                    print(f"  Actual neighbors: {sorted(list(actual_neighbors))[:10]}")
                    print(f"  Edge inputs (model saw): {edge_inputs.cpu().numpy()[:10]}")
                    print(f"  Action index: {action_index.item()}")
                    print(f"{'='*70}\n")

                    # FALLBACK: Select nearest connected neighbor
                    if len(actual_neighbors) > 0:
                        # Choose neighbor with highest utility
                        best_neighbor = None
                        best_utility = -1
                        for neighbor_idx in actual_neighbors:
                            if neighbor_idx < len(self.utility):
                                neighbor_util = self.utility[neighbor_idx]
                                if neighbor_util > best_utility:
                                    best_utility = neighbor_util
                                    best_neighbor = neighbor_idx

                        if best_neighbor is not None:
                            print(f"[FALLBACK] Using connected neighbor {best_neighbor} (utility={best_utility:.2f})")
                            next_node_index = best_neighbor
                        else:
                            next_node_index = list(actual_neighbors)[0]
                            print(f"[FALLBACK] Using first neighbor {next_node_index}")

        # ===================================================================
        # DETAILED ACTION SPACE AND PROBABILITY LOGGING
        # ===================================================================
        curr_utility = self.utility[current_idx] if self.utility is not None and current_idx < len(self.utility) else 0
        next_utility = self.utility[next_node_index] if self.utility is not None and next_node_index < len(self.utility) else 0

        # Get all action probabilities
        all_probs = logp.exp()[0].cpu().numpy()  # Shape: (k_size,)
        edge_inputs_np = edge_inputs.cpu().numpy()  # Shape: (k_size,)

        # Filter out padding (node_id=0) and get valid actions
        valid_actions = []
        for action_idx, node_id in enumerate(edge_inputs_np):
            if node_id != 0:  # Not padding
                prob = all_probs[action_idx]
                utility = self.utility[node_id] if self.utility is not None and node_id < len(self.utility) else 0
                guidepost = self.guidepost[node_id, 0] if self.guidepost is not None and node_id < len(self.guidepost) else 0
                bridge = self.bridge_labels[node_id] if self.bridge_labels is not None and node_id < len(self.bridge_labels) else 0
                cluster = self.cluster_labels[node_id] if self.cluster_labels is not None and node_id < len(self.cluster_labels) else -1

                valid_actions.append({
                    'action_idx': action_idx,
                    'node_id': node_id,
                    'prob': prob,
                    'utility': utility,
                    'guidepost': guidepost,
                    'bridge': bridge,
                    'cluster': cluster
                })

        # Sort by probability (descending)
        valid_actions.sort(key=lambda x: x['prob'], reverse=True)

        print(f"\n{'='*80}")
        print(f"[MODEL DECISION] Step at node {current_idx} (utility={curr_utility})")
        print(f"{'='*80}")
        print(f"Action Space Size: {len(valid_actions)} valid neighbors (out of {len(edge_inputs_np)} total slots)")
        print(f"Selected: action_idx={action_index.item()} -> node {next_node_index} (utility={next_utility})")
        print(f"\nAll Action Probabilities (sorted by probability):")
        print(f"{'Rank':<6}{'Action':<8}{'Node':<8}{'Prob':<10}{'Utility':<10}{'Guide':<10}{'Bridge':<8}{'Cluster':<8}{'Selected'}")
        print(f"{'-'*80}")

        for rank, action in enumerate(valid_actions[:15], 1):  # Show top 15
            is_selected = '  <<<' if action['node_id'] == next_node_index else ''
            print(f"{rank:<6}{action['action_idx']:<8}{action['node_id']:<8}{action['prob']:<10.4f}"
                  f"{action['utility']:<10.1f}{action['guidepost']:<10.3f}{action['bridge']:<8}"
                  f"{action['cluster']:<8}{is_selected}")

        if len(valid_actions) > 15:
            print(f"... ({len(valid_actions) - 15} more actions not shown)")

        # Summary statistics
        import numpy as np

        # Handle case when no valid actions (graph disappeared)
        if len(valid_actions) == 0:
            print(f"\nCRITICAL ERROR: No valid neighbors!")
            print(f"   Current node: {current_idx}")
            print(f"   Total nodes: {len(self.node_coords) if self.node_coords is not None else 0}")
            print(f"   Edge inputs: {edge_inputs_np}")
            print(f"   Graph edges exist: {self.graph_edges is not None}")
            if self.graph_edges is not None and str(current_idx) in self.graph_edges:
                print(f"   Neighbors from graph: {self.graph_edges[str(current_idx)]}")
            print(f"{'='*80}\n")
            # Return current position as fallback
            return self.node_coords[current_idx] if current_idx < len(self.node_coords) else self.location, current_idx

        probs_array = np.array([a['prob'] for a in valid_actions])
        print(f"\nProbability Distribution:")
        print(f"  Max:  {probs_array.max():.4f}")
        print(f"  Mean: {probs_array.mean():.4f} (uniform would be {1.0/len(valid_actions):.4f})")
        print(f"  Std:  {probs_array.std():.4f}")
        print(f"  Top-3 sum: {sum(probs_array[:min(3, len(probs_array))]):.4f}")

        # Entropy
        entropy = -np.sum(probs_array * np.log(probs_array + 1e-10))
        max_entropy = np.log(len(valid_actions))
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
        print(f"  Entropy: {entropy:.3f} / {max_entropy:.3f} = {normalized_entropy:.3f} (0=deterministic, 1=uniform)")

        # Model confidence assessment
        if probs_array.max() > 0.5:
            confidence = "HIGH (model is confident)"
        elif probs_array.max() > 0.3:
            confidence = "MEDIUM (model has preference)"
        elif probs_array.max() > 0.15:
            confidence = "LOW (weak preference)"
        else:
            confidence = "VERY LOW (close to random)"
        print(f"  Confidence: {confidence}")
        print(f"{'='*80}\n")

        # Extra debug for low utility situations - show guidepost and spectral features
        if curr_utility == 0 and next_utility == 0:
            neighbor_nodes = edge_inputs.cpu().numpy()
            neighbor_utils = [self.utility[n] if n < len(self.utility) else 0 for n in neighbor_nodes if n != 0]
            neighbor_guideposts = [self.guidepost[n, 0] if self.guidepost is not None and n < len(self.guidepost) else 0 for n in neighbor_nodes if n != 0]
            print(f"[Agent] Low utility path: neighbor_utils={neighbor_utils[:5]}, neighbor_guideposts={[f'{g:.3f}' for g in neighbor_guideposts[:5]]}")

        # If selected node is current node (self-loop), try to select next best
        if next_node_index == current_idx:
            print(f"[Agent] Warning: Selected self-loop! Trying alternative...")
            # Get sorted actions by probability
            sorted_actions = torch.argsort(logp, dim=1, descending=True).flatten()
            for alt_action in sorted_actions:
                alt_node = edge_inputs[alt_action.item()].item()
                if alt_node != current_idx and alt_node != 0:  # 0 is padding
                    next_node_index = alt_node
                    print(f"[Agent] Selected alternative node: {next_node_index}")
                    break

        # node_coords is already in WORLD coordinates (meters), no conversion needed
        if self.node_coords is not None and next_node_index < len(self.node_coords):
            next_position = self.node_coords[next_node_index].copy()
        else:
            next_position = self.location

        return next_position, next_node_index

    def get_next_observation(self, next_node_index, observation):
        """Get observation from next node's perspective.

        IMPORTANT: Must match training format - insert next_node_index at position 0.
        """
        # Observation order: node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask
        node_inputs, _, current_index, node_padding_mask, _, edge_mask = observation

        # Get neighbors of next node - edge_mask is shape (n_nodes, n_nodes)
        next_edge_mask = edge_mask[next_node_index]
        neighbors = torch.argwhere(next_edge_mask == 0).flatten()

        # Filter out next_node_index from neighbors to avoid duplicates
        neighbors = neighbors[neighbors != next_node_index]

        # CRITICAL: Insert next_node_index at position 0 to match training format
        # The model will mask this position, so real neighbors start from index 1
        # CRITICAL: Must use dtype=torch.long (int64) for torch.gather() operation
        next_node_tensor = torch.tensor([next_node_index], dtype=torch.long, device=self.device)
        neighbors_with_current = torch.cat([next_node_tensor, neighbors])

        k_size = parameter.K_SIZE
        if len(neighbors_with_current) >= k_size:
            next_edge = neighbors_with_current[:k_size]
        else:
            # Pad with 0 (same as training code)
            pad_amount = k_size - len(neighbors_with_current)
            next_edge = torch.cat([neighbors_with_current, torch.zeros((pad_amount,), dtype=torch.long, device=self.device)])

        # Build edge padding mask for next node - shape (k_size,)
        edge_padding_mask = torch.zeros((k_size,), dtype=torch.int64).to(self.device)
        # Mark edges with value 0 as padded
        one = torch.ones_like(edge_padding_mask, dtype=torch.int64)
        edge_padding_mask = torch.where(next_edge == 0, one, edge_padding_mask)

        next_node_index_tensor = torch.tensor([next_node_index]).to(self.device)

        # Return in order expected by PolicyNet.forward():
        # node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask
        return node_inputs, next_edge, next_node_index_tensor, node_padding_mask, edge_padding_mask, edge_mask


def get_coords_from_cell_position(cell_position, map_info):
    """Convert pixel position to world coordinates."""
    x = map_info.map_origin_x + cell_position[0] * map_info.cell_size
    y = map_info.map_origin_y + cell_position[1] * map_info.cell_size
    return np.array([x, y])


def get_coords_from_cell_position_batch(cell_positions, map_info):
    """Convert batch of pixel positions to world coordinates.

    Args:
        cell_positions: numpy array of shape (N, 2) with pixel coordinates
        map_info: MapInfo object with map origin and cell size

    Returns:
        numpy array of shape (N, 2) with world coordinates
    """
    if len(cell_positions) == 0:
        return np.array([]).reshape(0, 2)

    world_coords = np.zeros_like(cell_positions, dtype=np.float64)
    world_coords[:, 0] = map_info.map_origin_x + cell_positions[:, 0] * map_info.cell_size
    world_coords[:, 1] = map_info.map_origin_y + cell_positions[:, 1] * map_info.cell_size
    return world_coords
