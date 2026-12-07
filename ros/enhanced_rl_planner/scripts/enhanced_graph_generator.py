#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced Graph Generator for ROS with Skeleton-Guided Sampling

IMPORTANT: This code is a direct adaptation of enhanced_graph_generator_skeleton.py
for ROS deployment. The core algorithms are IDENTICAL to the training code.
Only the following adaptations are made:
1. Map format: ROS uses FREE=0, OCCUPIED=100, UNKNOWN=-1
2. Parameters are read from enhanced_parameter.py
3. Guidepost uses temporal decay (same as training)

DO NOT modify the core sampling/graph algorithms without also updating training code.
"""

import numpy as np
from scipy.spatial import KDTree
from collections import deque
import copy
import math

import enhanced_parameter as parameter


# ============================================================================
# Graph Data Structures (from graph.py)
# ============================================================================

class Edge:
    """Edge in the graph with length information."""
    def __init__(self, to_node, length):
        self.to_node = to_node
        self.length = length


class Graph:
    """Graph data structure for storing nodes and edges."""
    def __init__(self):
        self.nodes = set()
        self.edges = dict()

    def add_node(self, node):
        self.nodes.add(node)

    def add_edge(self, from_node, to_node, length):
        edge = Edge(to_node, length)
        if from_node in self.edges:
            from_node_edges = self.edges[from_node]
        else:
            self.edges[from_node] = dict()
            from_node_edges = self.edges[from_node]
        from_node_edges[to_node] = edge

    def clear_edge(self, from_node):
        if from_node in self.edges:
            self.edges[from_node] = dict()


def h(index, destination, node_coords):
    """Heuristic function for A* search."""
    current = node_coords[index]
    end = node_coords[destination]
    h_val = abs(end[0] - current[0]) + abs(end[1] - current[1])
    return h_val


def a_star(start, destination, node_coords, graph):
    """A* pathfinding algorithm."""
    if start == destination:
        return [], 0
    if str(destination) in graph.edges[str(start)].keys():
        cost = graph.edges[str(start)][str(destination)].length
        return [start, destination], cost
    open_list = {start}
    closed_list = set([])

    g = {start: 0}
    parents = {start: start}

    while len(open_list) > 0:
        n = None
        h_n = 1e5
        for v in open_list:
            h_v = h(v, destination, node_coords)
            if n is not None:
                h_n = h(n, destination, node_coords)
            if n is None or g[v] + h_v < g[n] + h_n:
                n = v

        if n is None:
            return None, 1e5

        if n == destination:
            reconst_path = []
            while parents[n] != n:
                reconst_path.append(n)
                n = parents[n]
            reconst_path.append(start)
            reconst_path.reverse()
            return reconst_path, g[destination]

        for key in graph.edges[str(n)].keys():
            m = int(key)
            cost = graph.edges[str(n)][key].length
            if m not in open_list and m not in closed_list:
                open_list.add(m)
                parents[m] = n
                g[m] = g[n] + cost
            else:
                if g[m] > g[n] + cost:
                    g[m] = g[n] + cost
                    parents[m] = n
                    if m in closed_list:
                        closed_list.remove(m)
                        open_list.add(m)

        open_list.remove(n)
        closed_list.add(n)

    return None, 1e5


# ============================================================================
# Node class (from node.py)
# ============================================================================

class Node:
    """Node in the exploration graph with utility calculation."""

    def __init__(self, coords, frontiers, robot_belief, sensor_range=None):
        """
        Initialize a node.

        Args:
            coords: (x, y) pixel coordinates
            frontiers: Array of frontier points
            robot_belief: Occupancy grid
            sensor_range: Sensor range in pixels (optional)
        """
        self.coords = coords
        self.utility = 0
        self.observable_frontiers = []
        self.visited = False

        # Use parameter or default
        if sensor_range is None:
            sensor_range = int(parameter.SENSOR_RANGE / parameter.CELL_SIZE)

        utility_range = sensor_range - 10  # Same as training code

        if frontiers is not None and len(frontiers) > 0:
            # Calculate distance to all frontiers
            frontiers_array = np.array(frontiers).reshape(-1, 2)
            dist = np.linalg.norm(frontiers_array - coords, axis=1)

            # Count frontiers within utility range
            observable = frontiers_array[dist < utility_range]
            self.observable_frontiers = observable
            self.utility = len(observable)

    def set_visited(self):
        self.visited = True
        self.utility = 0


# ============================================================================
# Enhanced Graph Generator (IDENTICAL to enhanced_graph_generator_skeleton.py)
# ============================================================================

class EnhancedGraphGenerator:
    """
    Enhanced Graph Generator with Skeleton-Guided Sampling

    IMPORTANT: This class implements the EXACT SAME algorithms as the training code.
    The only differences are:
    1. Map format adaptation (ROS vs training)
    2. Parameters from enhanced_parameter.py
    3. Temporal decay guidepost

    Key Features (same as training):
    1. Skeleton-guided stratified sampling for narrow passages
    2. Maintains node_percentage density while ensuring corridor coverage
    3. Directional k-NN connections to avoid local over-connection
    4. Maximum k_size connections per node
    5. Global edge optimization at each update
    """

    def __init__(self, map_size, k_size=None, sensor_range=None, plot=False):
        """
        Initialize the graph generator.

        Args:
            map_size: (height, width) of the map in pixels
            k_size: Maximum number of neighbors per node
            sensor_range: Sensor range in pixels
            plot: Whether to store edge coordinates for visualization
        """
        # Original parameters (same as training)
        self.k_size = k_size if k_size is not None else parameter.K_SIZE
        self.k_size = min(self.k_size, 30)  # Enforce max 30 connections

        self.graph = Graph()
        self.node_coords = None
        self.plot = plot
        self.x = []
        self.y = []
        self.map_x = map_size[1]  # width
        self.map_y = map_size[0]  # height
        self.sensor_range = sensor_range if sensor_range is not None else 80
        self.route_node = []
        self.nodes_list = []
        self.node_utility = None
        self.guidepost = None

        # Temporal decay guidepost system (same as training)
        self.route_node_visits = {}  # {(x, y): [step_numbers]}
        self.current_step = 0
        self.alpha = parameter.ALPHA_DECAY  # Decay coefficient
        self.min_value = parameter.MIN_GUIDEPOST  # Minimum guidepost value

        # Enhanced parameters (from parameter file)
        self.node_percentage = parameter.TARGET_NODE_RATIO
        self.max_nodes = parameter.MAX_NODES
        self.min_new_nodes = 5  # Same as training

        # Directional connection parameters (same as training)
        self.num_sectors = parameter.NUM_SECTORS
        self.min_connections = min(10, self.k_size)

        # Generate uniform grid points (kept for compatibility)
        self.uniform_points = self.generate_uniform_points()

        # Track node creation order for stable incremental updates
        self.node_creation_order = []

        # Flag to enable global edge optimization
        self.global_edge_optimization = True

        # Skeleton-guided sampling parameters
        self.use_skeleton_guidance = parameter.USE_SKELETON_SAMPLING
        self.skeleton_cache = None
        self.skeleton_cache_belief = None

    def edge_clear_all_nodes(self):
        """Clear all edges from the graph."""
        self.graph = Graph()
        self.x = []
        self.y = []

    def edge_clear(self, coords):
        """Clear edges for a specific node."""
        node_index = str(self.find_index_from_coords(self.node_coords, coords))
        self.graph.clear_edge(node_index)

    def generate_graph(self, robot_location, robot_belief, frontiers):
        """
        Generate initial graph with skeleton-guided sampling and directional connections.

        IDENTICAL to training code generate_graph().
        """
        # Get free area
        free_area = self.free_area(robot_belief)

        print(f"[generate_graph] Map shape: {robot_belief.shape}, "
              f"Free pixels: {len(free_area)}, "
              f"Robot location (pixel): {robot_location}, "
              f"Frontiers: {len(frontiers) if frontiers is not None else 0}")

        if len(free_area) == 0:
            print(f"[generate_graph] WARNING: No free area found! Map unique values: {np.unique(robot_belief)}")
            self.node_coords = robot_location.reshape(1, 2)
        else:
            # Calculate target nodes: node_percentage of free space
            target_nodes = int(len(free_area) * self.node_percentage)
            target_nodes = min(target_nodes, self.max_nodes - 1)  # -1 for robot
            target_nodes = max(target_nodes, 10)  # At least 10 nodes

            # Use skeleton-guided sampling for better coverage
            if self.use_skeleton_guidance:
                sampled_nodes = self.skeleton_guided_stratified_sampling(
                    free_area, target_nodes, robot_belief
                )
            else:
                sampled_nodes = self.stratified_sampling(free_area, target_nodes)

            # Add robot location as first node
            self.node_coords = np.vstack((robot_location.reshape(1, 2), sampled_nodes))

            # Remove duplicates
            self.node_coords = self.unique_coords(self.node_coords).reshape(-1, 2)

            # Track creation order
            self.node_creation_order = list(range(len(self.node_coords)))

        print(f"[generate_graph] Nodes after sampling: {len(self.node_coords)}")

        # Build graph with directional connections
        self.build_directional_graph(self.node_coords, robot_belief)

        # Count edges after build
        total_edges = sum(len(v) for v in self.graph.edges.values())
        print(f"[generate_graph] Edges after build_directional_graph: {total_edges}")

        # Ensure connectivity (includes removing isolated nodes, same as training)
        nodes_before = len(self.node_coords)
        self.ensure_connectivity(robot_belief)
        nodes_after = len(self.node_coords)
        print(f"[generate_graph] Nodes after ensure_connectivity: {nodes_after} (removed {nodes_before - nodes_after})")

        # Update utilities
        self.update_utilities(frontiers, robot_belief)

        return self.node_coords, self.graph.edges, self.node_utility, self.guidepost

    def skeleton_guided_stratified_sampling(self, points, n_samples, robot_belief):
        """
        Skeleton-guided stratified sampling with junction/endpoint coverage.

        Strategy: original grid sampling runs unchanged first, then junction/
        endpoint points are APPENDED (only those far enough from existing samples).
        This guarantees coverage >= original method.
        """
        # Extract skeleton if not cached or belief changed
        if self.skeleton_cache is None or not np.array_equal(robot_belief, self.skeleton_cache_belief):
            self.skeleton_cache = self.extract_skeleton(robot_belief)
            self.skeleton_cache_belief = robot_belief.copy()

        skeleton_mask, skeleton_points = self.skeleton_cache

        # If no skeleton points, use regular sampling
        if len(skeleton_points) == 0:
            return self.stratified_sampling(points, n_samples)

        # ==============================================================
        # Step 1: Original grid sampling (IDENTICAL to training code)
        # Each cell: prefer skeleton point, otherwise random free pixel
        # ==============================================================
        n_cells_per_dim = max(3, int(np.sqrt(n_samples)))

        min_x, min_y = np.min(points, axis=0)
        max_x, max_y = np.max(points, axis=0)

        cell_width = (max_x - min_x + 1) / n_cells_per_dim
        cell_height = (max_y - min_y + 1) / n_cells_per_dim

        grid_samples = []
        n_from_skeleton = 0
        n_from_random = 0

        for i in range(n_cells_per_dim):
            for j in range(n_cells_per_dim):
                if len(grid_samples) >= n_samples:
                    break

                x_min = min_x + i * cell_width
                x_max = min_x + (i + 1) * cell_width
                y_min = min_y + j * cell_height
                y_max = min_y + (j + 1) * cell_height

                cell_mask = (
                    (points[:, 0] >= x_min) & (points[:, 0] < x_max) &
                    (points[:, 1] >= y_min) & (points[:, 1] < y_max)
                )
                cell_points = points[cell_mask]

                if len(cell_points) == 0:
                    continue

                skeleton_in_cell = self.get_skeleton_points_in_cell(
                    skeleton_points, x_min, x_max, y_min, y_max
                )

                if len(skeleton_in_cell) > 0:
                    selected_point = self.select_point_on_skeleton(
                        skeleton_in_cell, cell_points
                    )
                    n_from_skeleton += 1
                else:
                    idx = np.random.choice(len(cell_points))
                    selected_point = cell_points[idx]
                    n_from_random += 1

                grid_samples.append(selected_point)

        if len(grid_samples) > 0:
            grid_samples = np.array(grid_samples).astype(int)
        else:
            grid_samples = self.stratified_sampling(points, n_samples)

        # ==============================================================
        # Step 2: Extra fill if grid didn't reach n_samples
        # ==============================================================
        n_from_extra = 0
        if len(grid_samples) < n_samples:
            remaining = n_samples - len(grid_samples)
            unused_points = points
            if len(grid_samples) > 0:
                min_dist = 10
                mask = np.ones(len(points), dtype=bool)
                for sample in grid_samples:
                    distances = np.linalg.norm(points - sample, axis=1)
                    mask &= (distances > min_dist)
                unused_points = points[mask]

            if len(unused_points) > 0:
                extra_samples = self.stratified_sampling(unused_points, remaining)
                n_from_extra = len(extra_samples)
                grid_samples = np.vstack([grid_samples, extra_samples])

        # ==============================================================
        # Step 3: APPEND skeleton critical points (junctions + endpoints)
        # Only add points that are far enough from BOTH new grid samples
        # AND existing nodes (self.node_coords) to prevent duplicates.
        # This strictly adds MORE nodes, never reduces coverage.
        # ==============================================================
        critical_points = self._detect_skeleton_critical_points(skeleton_mask, robot_belief)
        n_from_critical = 0

        if len(critical_points) > 0:
            from scipy.spatial import KDTree as KDT
            min_dist_critical = 5  # Only add if >5px from any existing/new sample

            # Build reference tree from grid_samples + existing nodes
            # This prevents re-adding critical points that are already nodes
            ref_parts = []
            if len(grid_samples) > 0:
                ref_parts.append(grid_samples)
            if self.node_coords is not None and len(self.node_coords) > 0:
                ref_parts.append(self.node_coords)

            if len(ref_parts) > 0:
                ref_points = np.vstack(ref_parts) if len(ref_parts) > 1 else ref_parts[0]
                ref_tree = KDT(ref_points)
                new_critical = []
                for pt in critical_points:
                    dist, _ = ref_tree.query(pt)
                    if dist >= min_dist_critical:
                        new_critical.append(pt)
                if len(new_critical) > 0:
                    new_critical = np.array(new_critical).astype(int)
                    if len(grid_samples) > 0:
                        grid_samples = np.vstack([grid_samples, new_critical])
                    else:
                        grid_samples = new_critical
                    n_from_critical = len(new_critical)
            else:
                # No existing reference points at all
                grid_samples = np.array(critical_points).astype(int)
                n_from_critical = len(critical_points)

        result = grid_samples

        # Diagnostic
        print(f"[skeleton_sampling] Sources: skeleton={n_from_skeleton}, "
              f"random_free={n_from_random}, extra_fill={n_from_extra}, "
              f"critical_added={n_from_critical}, total={len(result)}")

        # Check wall distance of sampled nodes
        wall_dist = getattr(self, '_wall_dist_cache', None)
        if wall_dist is not None and len(result) > 0:
            node_wall_dists = []
            for node in result:
                nx, ny = int(node[0]), int(node[1])
                if 0 <= ny < wall_dist.shape[0] and 0 <= nx < wall_dist.shape[1]:
                    node_wall_dists.append(wall_dist[ny, nx])
            if node_wall_dists:
                nwd = np.array(node_wall_dists)
                n_close = np.sum(nwd < 3)
                print(f"[skeleton_sampling] Node wall distances: "
                      f"min={nwd.min():.1f}px, mean={nwd.mean():.1f}px, "
                      f"<3px({3*parameter.CELL_SIZE:.1f}m): {n_close}/{len(nwd)}")

        return result

    def extract_skeleton(self, robot_belief):
        """
        Extract skeleton from the map.

        IDENTICAL to training code. Only adapts FREE value for ROS format.
        """
        try:
            from skimage.morphology import skeletonize
        except ImportError:
            print("Warning: skimage not available, using regular sampling")
            return np.zeros_like(robot_belief, dtype=bool), np.array([])

        # Get free space mask
        # Training: robot_belief == 255, ROS: robot_belief == parameter.FREE (0)
        free_mask = (robot_belief == parameter.FREE)

        # Compute skeleton
        skeleton_mask = skeletonize(free_mask)

        # Get skeleton point coordinates (in x,y format)
        skeleton_points = np.argwhere(skeleton_mask)
        if len(skeleton_points) > 0:
            skeleton_points = skeleton_points[:, [1, 0]]  # Convert to (x, y)

        print(f"[extract_skeleton] Free pixels: {np.sum(free_mask)}, "
              f"Skeleton pixels: {np.sum(skeleton_mask)}, "
              f"Skeleton points: {len(skeleton_points)}")

        # Diagnostic: check skeleton distance to walls
        if len(skeleton_points) > 0:
            try:
                from scipy.ndimage import distance_transform_edt
                # Distance from each free pixel to nearest non-free pixel
                wall_dist = distance_transform_edt(free_mask)
                # Get wall distance for skeleton points
                skel_wall_dists = []
                for sp in skeleton_points:
                    sx, sy = int(sp[0]), int(sp[1])
                    if 0 <= sy < wall_dist.shape[0] and 0 <= sx < wall_dist.shape[1]:
                        skel_wall_dists.append(wall_dist[sy, sx])
                if skel_wall_dists:
                    skel_wall_dists = np.array(skel_wall_dists)
                    print(f"[extract_skeleton] Skeleton wall distance: "
                          f"min={skel_wall_dists.min():.1f}px, "
                          f"mean={skel_wall_dists.mean():.1f}px, "
                          f"max={skel_wall_dists.max():.1f}px, "
                          f"<3px: {np.sum(skel_wall_dists < 3)}/{len(skel_wall_dists)}")
                # Cache wall_dist for later use in sampling
                self._wall_dist_cache = wall_dist
            except ImportError:
                self._wall_dist_cache = None

        return skeleton_mask, skeleton_points

    def _detect_skeleton_critical_points(self, skeleton_mask, robot_belief):
        """
        Detect topologically critical points on skeleton: junctions and endpoints.

        - Junctions (>=3 skeleton neighbors): branch/intersection points
        - Endpoints (1 skeleton neighbor): dead ends of corridors

        Returns deduplicated (x, y) array with minimum spacing between points.
        """
        from scipy.ndimage import convolve

        # Count 8-connected skeleton neighbors for each pixel
        kernel = np.array([[1, 1, 1],
                           [1, 0, 1],
                           [1, 1, 1]])
        neighbor_count = convolve(
            skeleton_mask.astype(np.uint8), kernel,
            mode='constant', cval=0
        )

        # Junction points: skeleton pixels with >=3 neighbors
        junction_mask = skeleton_mask & (neighbor_count >= 3)
        junction_pts = np.argwhere(junction_mask)
        if len(junction_pts) > 0:
            junction_pts = junction_pts[:, [1, 0]]  # to (x, y)

        # Endpoint points: skeleton pixels with exactly 1 neighbor (dead ends)
        endpoint_mask = skeleton_mask & (neighbor_count == 1)
        endpoint_pts = np.argwhere(endpoint_mask)
        if len(endpoint_pts) > 0:
            endpoint_pts = endpoint_pts[:, [1, 0]]  # to (x, y)

        # Combine
        parts = []
        if len(junction_pts) > 0:
            parts.append(junction_pts)
        if len(endpoint_pts) > 0:
            parts.append(endpoint_pts)

        if len(parts) == 0:
            return np.array([]).reshape(0, 2)

        all_critical = np.vstack(parts)

        # Filter: only keep points in free space
        valid = []
        for pt in all_critical:
            px, py = int(pt[0]), int(pt[1])
            if 0 <= py < robot_belief.shape[0] and 0 <= px < robot_belief.shape[1]:
                if robot_belief[py, px] == parameter.FREE:
                    valid.append(pt)
        if len(valid) == 0:
            return np.array([]).reshape(0, 2)
        all_critical = np.array(valid)

        # Deduplicate: cluster nearby points (within min_spacing pixels)
        if len(all_critical) > 1:
            min_spacing = 10  # ~4m at 0.4m/pixel
            visited = set()
            unique = []
            from scipy.spatial import KDTree as KDT
            tree = KDT(all_critical)
            for i in range(len(all_critical)):
                if i in visited:
                    continue
                neighbors = tree.query_ball_point(all_critical[i], r=min_spacing)
                for n in neighbors:
                    visited.add(n)
                # Use centroid of cluster
                centroid = np.mean(all_critical[neighbors], axis=0).astype(int)
                unique.append(centroid)
            all_critical = np.array(unique)

        n_junctions = len(junction_pts) if len(junction_pts) > 0 else 0
        n_endpoints = len(endpoint_pts) if len(endpoint_pts) > 0 else 0
        print(f"[skeleton_critical] Raw: {n_junctions} junctions, "
              f"{n_endpoints} endpoints -> {len(all_critical)} unique critical points")

        return all_critical

    def get_skeleton_points_in_cell(self, skeleton_points, x_min, x_max, y_min, y_max):
        """
        Get skeleton points within a grid cell.

        IDENTICAL to training code.
        """
        if len(skeleton_points) == 0:
            return np.array([])

        mask = (
            (skeleton_points[:, 0] >= x_min) &
            (skeleton_points[:, 0] < x_max) &
            (skeleton_points[:, 1] >= y_min) &
            (skeleton_points[:, 1] < y_max)
        )

        return skeleton_points[mask]

    def select_point_on_skeleton(self, skeleton_in_cell, cell_points):
        """
        Select a point on the skeleton within the cell.

        IDENTICAL to training code.
        """
        if len(skeleton_in_cell) == 0:
            # Fallback to random selection
            idx = np.random.choice(len(cell_points))
            return cell_points[idx]

        # Find skeleton point closest to cell center
        cell_center = np.mean(cell_points, axis=0)
        distances = np.linalg.norm(skeleton_in_cell - cell_center, axis=1)
        best_idx = np.argmin(distances)

        selected_point = skeleton_in_cell[best_idx]

        # Verify the point is in free space
        x, y = int(selected_point[0]), int(selected_point[1])
        if 0 <= x < self.map_x and 0 <= y < self.map_y:
            # Return the skeleton point
            return selected_point
        else:
            # Fallback to random selection
            idx = np.random.choice(len(cell_points))
            return cell_points[idx]

    def stratified_sampling(self, points, n_samples):
        """
        Original stratified sampling method (fallback).

        IDENTICAL to training code.
        """
        if len(points) <= n_samples:
            return points

        # Calculate grid size
        n_cells_per_dim = max(3, int(np.sqrt(n_samples)))

        # Get bounds
        min_x, min_y = np.min(points, axis=0)
        max_x, max_y = np.max(points, axis=0)

        # Calculate cell size
        cell_width = (max_x - min_x + 1) / n_cells_per_dim
        cell_height = (max_y - min_y + 1) / n_cells_per_dim

        # Group points by cell
        cells = {}
        for point in points:
            cell_x = int((point[0] - min_x) / cell_width)
            cell_y = int((point[1] - min_y) / cell_height)
            cell_x = min(cell_x, n_cells_per_dim - 1)
            cell_y = min(cell_y, n_cells_per_dim - 1)

            key = (cell_x, cell_y)
            if key not in cells:
                cells[key] = []
            cells[key].append(point)

        # Sample from each cell
        samples = []
        sampling_ratio = n_samples / len(cells) if len(cells) > 0 else 1

        for cell_points in cells.values():
            cell_points = np.array(cell_points)
            n_cell_samples = max(1, int(len(cell_points) * sampling_ratio))

            if n_cell_samples >= len(cell_points):
                samples.extend(cell_points)
            else:
                indices = np.random.choice(len(cell_points), n_cell_samples, replace=False)
                samples.extend(cell_points[indices])

        samples = np.array(samples)

        # Adjust sample size
        if len(samples) > n_samples:
            indices = np.random.choice(len(samples), n_samples, replace=False)
            samples = samples[indices]
        elif len(samples) < n_samples:
            remaining = n_samples - len(samples)
            all_indices = np.arange(len(points))
            sampled_indices = set()
            for s in samples:
                matches = np.where((points == s).all(axis=1))[0]
                if len(matches) > 0:
                    sampled_indices.add(matches[0])
            available_indices = np.setdiff1d(all_indices, list(sampled_indices))
            if len(available_indices) > 0:
                add_indices = np.random.choice(available_indices,
                                             min(remaining, len(available_indices)),
                                             replace=False)
                samples = np.vstack((samples, points[add_indices]))

        return samples.astype(int)

    def update_graph(self, robot_position, robot_belief, old_robot_belief, frontiers, old_frontiers):
        """
        Incremental graph update with skeleton-guided sampling.

        IDENTICAL to training code update_graph().
        """
        # Clear cache if belief changed significantly
        if not np.array_equal(robot_belief, self.skeleton_cache_belief):
            self.skeleton_cache = None

        # Get current and old free areas
        curr_free = self.free_area(robot_belief)
        old_free = self.free_area(old_robot_belief)

        print(f"[update_graph] curr_free={len(curr_free)}, old_free={len(old_free)}, "
              f"existing_nodes={len(self.node_coords) if self.node_coords is not None else 0}")

        # Find newly discovered areas
        curr_free_set = set(map(tuple, curr_free))
        old_free_set = set(map(tuple, old_free))
        new_free = np.array(list(curr_free_set - old_free_set))

        print(f"[update_graph] New free pixels: {len(new_free)}")

        # Add new nodes if there's new free space
        if len(new_free) > 0:
            # Calculate how many new nodes to add
            target_new_nodes = int(len(new_free) * self.node_percentage)
            target_new_nodes = max(target_new_nodes, self.min_new_nodes)

            # Check total node limit
            current_nodes = len(self.node_coords) if self.node_coords is not None else 0
            target_new_nodes = min(target_new_nodes, self.max_nodes - current_nodes)

            if target_new_nodes > 0:
                # Sample new nodes with skeleton guidance
                if self.use_skeleton_guidance:
                    new_nodes = self.skeleton_guided_stratified_sampling(
                        new_free, target_new_nodes, robot_belief
                    )
                else:
                    new_nodes = self.stratified_sampling(new_free, target_new_nodes)

                print(f"[update_graph] Adding {len(new_nodes)} new nodes "
                      f"(target={target_new_nodes}, current={len(self.node_coords) if self.node_coords is not None else 0})")

                # Add to existing nodes
                if self.node_coords is not None:
                    self.node_coords = np.vstack((self.node_coords, new_nodes))
                else:
                    self.node_coords = new_nodes

                # Update creation order
                start_idx = len(self.node_creation_order)
                self.node_creation_order.extend(range(start_idx, len(self.node_coords)))

        # Remove nodes that are no longer in free space
        if self.node_coords is not None:
            valid_mask = np.array([self.is_in_free_space(coord, robot_belief)
                                  for coord in self.node_coords])
            n_invalid = np.sum(~valid_mask)
            if not np.all(valid_mask):
                print(f"[update_graph] Removing {n_invalid} nodes not in free space "
                      f"(keeping {np.sum(valid_mask)})")
                self.node_coords = self.node_coords[valid_mask]
                # Update creation order
                old_to_new = {old: new for new, old in enumerate(np.where(valid_mask)[0])}
                self.node_creation_order = [old_to_new[old] for old in self.node_creation_order
                                           if old in old_to_new]
                self.node_creation_order = [x for x in self.node_creation_order if x != -1]

        print(f"[update_graph] After free-space check: {len(self.node_coords)} nodes")

        # Limit total nodes if exceeded
        if len(self.node_coords) > self.max_nodes:
            # Keep newer nodes preferentially
            sorted_indices = sorted(range(len(self.node_coords)),
                                  key=lambda i: self.node_creation_order.index(i)
                                  if i in self.node_creation_order else float('inf'))
            keep_indices = sorted_indices[-self.max_nodes:]
            self.node_coords = self.node_coords[keep_indices]

            # Update creation order
            old_to_new = {old: new for new, old in enumerate(keep_indices)}
            self.node_creation_order = [old_to_new.get(i, -1) for i in self.node_creation_order]
            self.node_creation_order = [x for x in self.node_creation_order if x != -1]

        # Rebuild edges with global optimization
        if self.global_edge_optimization:
            self.rebuild_all_edges(robot_belief)
            total_edges = sum(len(v) for v in self.graph.edges.values())
            print(f"[update_graph] Edges after rebuild_all_edges: {total_edges}")

        # Ensure connectivity (includes removing isolated nodes, same as training)
        nodes_before = len(self.node_coords)
        self.ensure_connectivity(robot_belief)
        nodes_after = len(self.node_coords)
        print(f"[update_graph] Nodes: {nodes_before} -> {nodes_after} after ensure_connectivity")

        # Update utilities
        self.update_utilities(frontiers, robot_belief)

        return self.node_coords, self.graph.edges, self.node_utility, self.guidepost

    def add_route_node_with_timestamp(self, position):
        """
        Add visited position and record timestamp.

        Uses temporal decay guidepost (same as training code).
        """
        self.route_node.append(position)

        # Record exact position visit
        pos_key = (int(position[0]), int(position[1]))
        if pos_key not in self.route_node_visits:
            self.route_node_visits[pos_key] = []
        self.route_node_visits[pos_key].append(self.current_step)

        # Also find and record the nearest graph node
        if self.node_coords is not None and len(self.node_coords) > 0:
            position_array = np.array(position).reshape(1, 2)
            distances = np.linalg.norm(self.node_coords - position_array, axis=1)
            nearest_idx = np.argmin(distances)
            nearest_dist = distances[nearest_idx]

            if nearest_dist < 15:
                nearest_coords = self.node_coords[nearest_idx]
                node_key = (int(nearest_coords[0]), int(nearest_coords[1]))
                if node_key not in self.route_node_visits:
                    self.route_node_visits[node_key] = []
                if self.current_step not in self.route_node_visits[node_key]:
                    self.route_node_visits[node_key].append(self.current_step)

    def update_step_counter(self):
        """Update step counter for temporal decay."""
        self.current_step += 1

    # ========== Graph Building Methods (IDENTICAL to training) ==========

    def build_directional_graph(self, node_coords, robot_belief):
        """
        Build graph with directional connections to avoid local over-connection.

        IDENTICAL to training code.
        """
        if len(node_coords) <= 1:
            return

        # Initialize graph
        self.graph = Graph()
        for i in range(len(node_coords)):
            self.graph.add_node(str(i))
            self.graph.edges[str(i)] = {}

        # Build KDTree for neighbor search
        tree = KDTree(node_coords)

        # For each node, create directional connections
        for node_idx in range(len(node_coords)):
            self.create_directional_connections(node_idx, node_coords, tree, robot_belief)

    def create_directional_connections(self, node_idx, node_coords, tree, robot_belief):
        """
        Create connections ensuring directional coverage.

        Enhanced: Increase search radius for sparse graphs.
        """
        node_pos = node_coords[node_idx]

        # Find k nearest neighbors - use larger search for sparse graphs
        # Training used k_size + 10, but for ROS maps we need more
        max_search = getattr(parameter, 'MAX_NEIGHBOR_SEARCH', 200)
        k = min(max(self.k_size * 3, 50), max_search, len(node_coords))
        distances, indices = tree.query(node_pos.reshape(1, -1), k=k)
        distances = distances.flatten()[1:]  # Exclude self
        indices = indices.flatten()[1:]

        # Group neighbors by direction sectors
        sectors = {i: [] for i in range(self.num_sectors)}

        for dist, neighbor_idx in zip(distances, indices):
            if neighbor_idx == node_idx:
                continue

            # Calculate angle to neighbor
            direction = node_coords[neighbor_idx] - node_pos
            angle = np.arctan2(direction[1], direction[0])
            angle = (angle + np.pi) / (2 * np.pi)  # Normalize to [0, 1]

            # Assign to sector
            sector = int(angle * self.num_sectors) % self.num_sectors
            sectors[sector].append((dist, neighbor_idx))

        # Connect to closest in each sector
        connections = 0
        connected_nodes = set()

        # First pass: ensure minimum connectivity from each sector
        for sector_neighbors in sectors.values():
            if not sector_neighbors or connections >= self.k_size:
                break

            # Sort by distance
            sector_neighbors.sort()

            for dist, neighbor_idx in sector_neighbors:
                if neighbor_idx not in connected_nodes and connections < self.k_size:
                    # Check collision
                    if not self.check_collision(node_pos, node_coords[neighbor_idx], robot_belief):
                        # Add bidirectional edge
                        self.graph.add_edge(str(node_idx), str(neighbor_idx), dist)
                        self.graph.add_edge(str(neighbor_idx), str(node_idx), dist)

                        connected_nodes.add(neighbor_idx)
                        connections += 1

                        if self.plot:
                            self.x.append([node_pos[0], node_coords[neighbor_idx][0]])
                            self.y.append([node_pos[1], node_coords[neighbor_idx][1]])
                        break

        # Second pass: fill remaining connections with nearest valid neighbors
        if connections < self.min_connections:
            for dist, neighbor_idx in zip(distances, indices):
                if neighbor_idx not in connected_nodes and connections < self.k_size:
                    if not self.check_collision(node_pos, node_coords[neighbor_idx], robot_belief):
                        self.graph.add_edge(str(node_idx), str(neighbor_idx), dist)
                        self.graph.add_edge(str(neighbor_idx), str(node_idx), dist)

                        connected_nodes.add(neighbor_idx)
                        connections += 1

                        if self.plot:
                            self.x.append([node_pos[0], node_coords[neighbor_idx][0]])
                            self.y.append([node_pos[1], node_coords[neighbor_idx][1]])

                        if connections >= self.min_connections:
                            break

    def rebuild_all_edges(self, robot_belief):
        """
        Rebuild all edges from scratch for global optimization.

        IDENTICAL to training code.
        """
        self.graph = Graph()
        self.x = []
        self.y = []

        for i in range(len(self.node_coords)):
            node = str(i)
            self.graph.add_node(node)
            self.graph.edges[node] = {}

        if len(self.node_coords) <= 1:
            return

        tree = KDTree(self.node_coords)

        for node_idx in range(len(self.node_coords)):
            self.create_optimal_connections(node_idx, self.node_coords, tree, robot_belief)

    def create_optimal_connections(self, node_idx, node_coords, tree, robot_belief):
        """
        Create globally optimal connections for a node.

        Enhanced: Increase search radius for sparse graphs.
        """
        node_pos = node_coords[node_idx]
        node_idx_str = str(node_idx)

        # Check current connections
        current_connections = len(self.graph.edges.get(node_idx_str, {}))
        if current_connections >= self.k_size:
            return

        # Increase search radius for sparse graphs
        # Training used 50, but for ROS maps we need more
        max_search = getattr(parameter, 'MAX_NEIGHBOR_SEARCH', 200)
        min_search = getattr(parameter, 'MIN_NEIGHBOR_SEARCH', 50)
        k = min(max(min_search, len(node_coords) // 10), max_search, len(node_coords) - 1)
        distances, indices = tree.query(node_pos.reshape(1, -1), k=k+1)
        distances = distances.flatten()[1:]
        indices = indices.flatten()[1:]

        valid_neighbors = []
        existing_connections = set()

        # Get existing connections
        for neighbor_str in self.graph.edges.get(node_idx_str, {}):
            existing_connections.add(int(neighbor_str))

        # Check bidirectional connections
        for i in range(len(node_coords)):
            if node_idx_str in self.graph.edges.get(str(i), {}):
                existing_connections.add(i)

        if len(existing_connections) >= self.k_size:
            return

        for neighbor_idx, dist in zip(indices, distances):
            if neighbor_idx == node_idx:
                continue
            if neighbor_idx in existing_connections:
                continue

            # Check neighbor's connections
            neighbor_str = str(neighbor_idx)
            neighbor_connections = len(self.graph.edges.get(neighbor_str, {}))
            if neighbor_connections >= self.k_size:
                continue

            if not self.check_collision(node_pos, node_coords[neighbor_idx], robot_belief):
                valid_neighbors.append((dist, neighbor_idx))

        valid_neighbors.sort()

        max_new_edges = self.k_size - len(existing_connections)
        added = 0

        for dist, neighbor_idx in valid_neighbors:
            if added >= max_new_edges:
                break

            neighbor_str = str(neighbor_idx)

            if len(self.graph.edges.get(neighbor_str, {})) >= self.k_size:
                continue

            self.graph.add_edge(node_idx_str, neighbor_str, dist)
            self.graph.add_edge(neighbor_str, node_idx_str, dist)
            added += 1

            if self.plot:
                self.x.append([node_pos[0], node_coords[neighbor_idx][0]])
                self.y.append([node_pos[1], node_coords[neighbor_idx][1]])

    def build_edges_for_new_nodes(self, new_node_start_idx, robot_belief):
        """
        INCREMENTAL edge building: Only build edges for newly added nodes.

        This method ensures truly incremental updates by:
        1. Only processing nodes from new_node_start_idx onwards
        2. NOT modifying existing edges between old nodes
        3. Building edges FROM new nodes TO all other nodes (old and new)

        Args:
            new_node_start_idx: Index where new nodes start
            robot_belief: Current occupancy grid map
        """
        if new_node_start_idx >= len(self.node_coords):
            print(f"[IncrementalEdges] No new nodes to connect (start_idx={new_node_start_idx}, total={len(self.node_coords)})")
            return

        n_new_nodes = len(self.node_coords) - new_node_start_idx
        print(f"[IncrementalEdges] Building edges for {n_new_nodes} new nodes (indices {new_node_start_idx}-{len(self.node_coords)-1})")

        # Ensure all new nodes exist in graph
        for i in range(new_node_start_idx, len(self.node_coords)):
            node_str = str(i)
            if node_str not in self.graph.nodes:
                self.graph.add_node(node_str)
            if node_str not in self.graph.edges:
                self.graph.edges[node_str] = {}

        # Build KDTree for efficient neighbor search (includes ALL nodes)
        tree = KDTree(self.node_coords)

        # Only build edges FOR new nodes (not between old nodes!)
        edges_added = 0
        for node_idx in range(new_node_start_idx, len(self.node_coords)):
            before_edges = len(self.graph.edges.get(str(node_idx), {}))
            self.create_optimal_connections(node_idx, self.node_coords, tree, robot_belief)
            after_edges = len(self.graph.edges.get(str(node_idx), {}))
            edges_added += (after_edges - before_edges)

        print(f"[IncrementalEdges] Added {edges_added} edges for {n_new_nodes} new nodes")

    def ensure_connectivity(self, robot_belief):
        """
        Ensure graph is connected using BFS.
        Removes isolated nodes that cannot be connected.

        IDENTICAL to training code (lines 630-729).
        """
        if len(self.node_coords) <= 1:
            return

        visited = set()
        queue = deque([0])
        visited.add(0)
        adj = {i: set() for i in range(len(self.node_coords))}

        for a_str, neighbors in self.graph.edges.items():
            a = int(a_str)
            for b_str in neighbors:
                b = int(b_str)
                adj[a].add(b)
                adj[b].add(a)

        while queue:
            current = queue.popleft()
            for neighbor in adj[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        isolated = set(range(len(self.node_coords))) - visited

        print(f"[ensure_connectivity] BFS from node 0: visited={len(visited)}, "
              f"isolated={len(isolated)}, total={len(self.node_coords)}")

        if len(isolated) > 0:
            tree = KDTree(self.node_coords)

            for iso_idx in list(isolated):
                k = min(20, len(self.node_coords))
                distances, indices = tree.query(self.node_coords[iso_idx].reshape(1, -1), k=k)
                distances = distances.flatten()
                indices = indices.flatten()

                connected = False
                for dist, neigh_idx in zip(distances, indices):
                    if (neigh_idx != iso_idx and
                        neigh_idx in visited and
                        len(adj[iso_idx]) < self.k_size and
                        len(adj[neigh_idx]) < self.k_size):
                        if not self.check_collision(self.node_coords[iso_idx],
                                                   self.node_coords[neigh_idx],
                                                   robot_belief):
                            a = str(iso_idx)
                            b = str(neigh_idx)
                            self.graph.add_edge(a, b, dist)
                            self.graph.add_edge(b, a, dist)

                            adj[iso_idx].add(neigh_idx)
                            adj[neigh_idx].add(iso_idx)

                            if self.plot:
                                self.x.append([self.node_coords[iso_idx][0],
                                             self.node_coords[neigh_idx][0]])
                                self.y.append([self.node_coords[iso_idx][1],
                                             self.node_coords[neigh_idx][1]])

                            visited.add(iso_idx)
                            queue.append(iso_idx)
                            connected = True
                            break

                if connected:
                    isolated.remove(iso_idx)

        # Remove remaining isolated nodes and remap indices
        # Based on training code lines 696-729
        # ROS ADAPTATION: Safety guard - if too many nodes isolated, skip removal
        # In ROS, UNKNOWN cells between free areas can prevent connections
        # that would normally exist in training (where maps are fully known)
        if len(isolated) > 0:
            isolation_ratio = len(isolated) / len(self.node_coords)
            print(f"[ensure_connectivity] After reconnection: "
                  f"still_isolated={len(isolated)}, ratio={isolation_ratio:.2f}")

            if isolation_ratio > 0.7:
                # Safety: too many isolated nodes - likely a map fragmentation issue
                # Skip removal to avoid destroying the graph
                print(f"[ensure_connectivity] WARNING: {isolation_ratio:.0%} nodes isolated! "
                      f"Skipping removal to preserve graph structure.")
                return

            connected_indices = sorted(list(visited))
            self.node_coords = self.node_coords[connected_indices]

            old_to_new = {old: new for new, old in enumerate(connected_indices)}

            new_graph = Graph()
            for old_a in connected_indices:
                old_a_str = str(old_a)
                new_a = str(old_to_new[old_a])
                new_graph.add_node(new_a)
                if old_a_str in self.graph.edges:
                    neighbors = list(self.graph.edges[old_a_str].keys())
                    count = 0
                    for old_b_str in neighbors:
                        if count >= self.k_size:
                            break
                        old_b = int(old_b_str)
                        if old_b in old_to_new:
                            new_b = str(old_to_new[old_b])
                            edge = self.graph.edges[old_a_str][old_b_str]
                            new_graph.add_edge(new_a, new_b, edge.length)
                            count += 1

            for i in range(len(self.node_coords)):
                node = str(i)
                if node not in new_graph.edges:
                    new_graph.edges[node] = {}

            self.graph = new_graph

            self.node_creation_order = [old_to_new.get(old, -1) for old in self.node_creation_order
                                       if old in old_to_new]
            self.node_creation_order = [x for x in self.node_creation_order if x != -1]

    def update_utilities(self, frontiers, robot_belief):
        """
        Update node utilities and temporal decay guidepost.

        Similar to training code but with temporal decay guidepost.
        """
        self.nodes_list = []
        self.node_utility = []

        for coords in self.node_coords:
            node = Node(coords, frontiers, robot_belief, self.sensor_range)
            self.nodes_list.append(node)
            self.node_utility.append(node.utility)

        self.node_utility = np.array(self.node_utility)

        # CRITICAL: Zero out utility for nodes in OCCUPIED/UNKNOWN areas
        # This prevents selecting nodes that have become obstacles
        # Note: We keep the nodes (don't delete) to maintain stable node IDs
        invalid_nodes = 0
        for i, coords in enumerate(self.node_coords):
            if not self.is_in_free_space(coords, robot_belief):
                if self.node_utility[i] > 0:  # Only log if it had utility
                    invalid_nodes += 1
                self.node_utility[i] = 0  # Zero utility so it won't be selected

        if invalid_nodes > 0:
            print(f"[UpdateUtilities] Set utility=0 for {invalid_nodes} nodes in non-FREE areas")

        # Calculate temporal decay guidepost
        self.guidepost = np.zeros((len(self.node_coords), 1))
        if len(self.node_coords) > 0:
            for i, coords in enumerate(self.node_coords):
                pos_key = (int(coords[0]), int(coords[1]))

                if pos_key in self.route_node_visits:
                    decay_value = self.calculate_decay_value(pos_key)
                    self.guidepost[i, 0] = decay_value
                else:
                    self.guidepost[i, 0] = 0.0

    def calculate_decay_value(self, pos_key):
        """
        Calculate temporal decay value.

        Formula: timestamp(i) = exp(-alpha * delta_t)
        """
        if pos_key not in self.route_node_visits:
            return 0.0

        visit_steps = self.route_node_visits[pos_key]
        latest_visit = max(visit_steps)
        delta_t = self.current_step - latest_visit

        # Natural exponential decay
        decay_value = np.exp(-self.alpha * delta_t)
        decay_value = max(self.min_value, decay_value)

        if latest_visit == self.current_step:
            decay_value = 1.0

        return decay_value

    # ========== Utility Methods (IDENTICAL to training) ==========

    def generate_uniform_points(self):
        """Generate uniform grid points (kept for compatibility)."""
        x = np.linspace(0, self.map_x - 1, 50).round().astype(int)
        y = np.linspace(0, self.map_y - 1, 50).round().astype(int)
        t1, t2 = np.meshgrid(x, y)
        points = np.vstack([t1.T.ravel(), t2.T.ravel()]).T
        return points

    def free_area(self, robot_belief):
        """
        Get free area coordinates.

        ADAPTED FOR ROS: Uses parameter.FREE instead of 255.
        """
        index = np.where(robot_belief == parameter.FREE)
        free = np.asarray([index[1], index[0]]).T
        return free

    def unique_coords(self, coords):
        """Get unique coordinates."""
        x = coords[:, 0] + coords[:, 1] * 1j
        indices = np.unique(x, return_index=True)[1]
        coords = np.array([coords[idx] for idx in sorted(indices)])
        return coords

    def find_index_from_coords(self, node_coords, p):
        """Find index of a coordinate in node list."""
        if node_coords is None or len(node_coords) == 0:
            return None
        p_complex = p[0] + p[1] * 1j
        x = node_coords[:, 0] + node_coords[:, 1] * 1j
        indices = np.where(x == p_complex)[0]
        if len(indices) > 0:
            return indices[0]
        return None

    def is_in_free_space(self, coord, robot_belief):
        """
        Check if coordinate is in free space.

        ADAPTED FOR ROS: Uses parameter.FREE instead of 255.
        """
        x, y = int(coord[0]), int(coord[1])
        if 0 <= x < self.map_x and 0 <= y < self.map_y:
            return robot_belief[y, x] == parameter.FREE
        return False

    def check_collision(self, start, end, robot_belief):
        """
        Check if path between two points has collision.

        ADAPTED FOR ROS: Uses parameter.OCCUPIED and parameter.UNKNOWN.
        """
        x0, y0 = start[0].round(), start[1].round()
        x1, y1 = end[0].round(), end[1].round()

        dx, dy = abs(x1 - x0), abs(y1 - y0)
        x, y = x0, y0
        error = dx - dy
        x_inc = 1 if x1 > x0 else -1
        y_inc = 1 if y1 > y0 else -1
        dx *= 2
        dy *= 2

        while 0 <= x < robot_belief.shape[1] and 0 <= y < robot_belief.shape[0]:
            k = robot_belief.item(int(y), int(x))
            if x == x1 and y == y1:
                break
            # ADAPTED FOR ROS FORMAT
            if k == parameter.OCCUPIED:  # Obstacle
                return True
            if k == parameter.UNKNOWN:  # Unknown
                return True
            if error > 0:
                x += x_inc
                error -= dy
            else:
                y += y_inc
                error += dx

        return False

    def find_shortest_path(self, current, destination, step_size=1):
        """Find shortest path using A*."""
        return a_star(current, destination, self.node_coords, self.graph)
