import numpy as np
from scipy.spatial import KDTree
from skimage.morphology import skeletonize
from collections import deque

from graph import Graph
from node import Node
from parameter import *


class Graph_generator:
    """Skeleton-guided navigation graph.

    * Nodes: stratified sampling of the known free space; in every grid cell a
      point on the morphological skeleton is preferred, so narrow passages are
      covered while the number of nodes stays proportional to the free area.
    * Edges: collision-free straight lines to near neighbours, at most k_size
      per node; nodes that cannot be connected to the robot are dropped.
    * The graph is extended incrementally as new free space is observed.
    """

    def __init__(self, map_size, k_size, sensor_range):
        self.map_x = map_size[1]
        self.map_y = map_size[0]
        self.k_size = k_size                          # maximum number of neighbours
        self.sensor_range = sensor_range
        self.graph = Graph()
        self.node_coords = None
        self.nodes_list = []
        self.node_utility = None
        self.guidepost = None

        # visit history, used by the temporal-decay feature
        self.route_node = []
        self.route_node_visits = {}                   # (x, y) -> [step numbers]
        self.current_step = 0
        self.alpha = GUIDEPOST_DECAY
        self.min_value = GUIDEPOST_MIN

        # node sampling
        self.node_percentage = NODE_DENSITY
        self.max_nodes = MAX_NODES
        self.min_new_nodes = MIN_NEW_NODES
        self.node_creation_order = []
        self.skeleton_cache = None
        self.skeleton_cache_belief = None

        # directional connections
        self.num_sectors = 10                         # 36 degrees each
        self.min_connections = min(10, self.k_size)

    def generate_graph(self, robot_location, robot_belief, frontiers):
        """
        Generate initial graph with skeleton-guided sampling and directional connections
        """
        # Get free area
        free_area = self.free_area(robot_belief)

        if len(free_area) == 0:
            self.node_coords = robot_location.reshape(1, 2)
        else:
            # Number of nodes is proportional to the free space
            target_nodes = int(len(free_area) * self.node_percentage)
            target_nodes = min(target_nodes, self.max_nodes - 1)  # -1 for robot
            target_nodes = max(target_nodes, 10)  # At least 10 nodes

            sampled_nodes = self.skeleton_guided_stratified_sampling(free_area, target_nodes, robot_belief)

            # Add robot location as first node
            self.node_coords = np.vstack((robot_location.reshape(1, 2), sampled_nodes))

            # Remove duplicates
            self.node_coords = self.unique_coords(self.node_coords).reshape(-1, 2)

            # Track creation order
            self.node_creation_order = list(range(len(self.node_coords)))

        # Build graph with directional connections
        self.build_directional_graph(self.node_coords, robot_belief)

        # Ensure connectivity
        self.ensure_connectivity(robot_belief)

        # Update utilities
        self.update_utilities(frontiers, robot_belief)

        return self.node_coords, self.graph.edges, self.node_utility, self.guidepost

    def skeleton_guided_stratified_sampling(self, points, n_samples, robot_belief):
        """
        Skeleton-guided stratified sampling
        Prioritizes sampling on skeleton lines in narrow passages
        """
        # Extract skeleton if not cached or belief changed
        if self.skeleton_cache is None or not np.array_equal(robot_belief, self.skeleton_cache_belief):
            self.skeleton_cache = self.extract_skeleton(robot_belief)
            self.skeleton_cache_belief = robot_belief.copy()

        skeleton_mask, skeleton_points = self.skeleton_cache

        # If no skeleton points, use regular sampling
        if len(skeleton_points) == 0:
            return self.stratified_sampling(points, n_samples)

        # Calculate grid parameters
        n_cells_per_dim = max(3, int(np.sqrt(n_samples)))

        # Get bounds
        min_x, min_y = np.min(points, axis=0)
        max_x, max_y = np.max(points, axis=0)

        # Calculate cell dimensions
        cell_width = (max_x - min_x + 1) / n_cells_per_dim
        cell_height = (max_y - min_y + 1) / n_cells_per_dim

        samples = []
        used_cells = set()

        # Sample from each grid cell
        for i in range(n_cells_per_dim):
            for j in range(n_cells_per_dim):
                # Skip if we have enough samples
                if len(samples) >= n_samples:
                    break

                # Cell boundaries
                x_min = min_x + i * cell_width
                x_max = min_x + (i + 1) * cell_width
                y_min = min_y + j * cell_height
                y_max = min_y + (j + 1) * cell_height

                # Get points in this cell
                cell_mask = (
                    (points[:, 0] >= x_min) & (points[:, 0] < x_max) &
                    (points[:, 1] >= y_min) & (points[:, 1] < y_max)
                )
                cell_points = points[cell_mask]

                if len(cell_points) == 0:
                    continue

                # Check for skeleton points in this cell
                skeleton_in_cell = self.get_skeleton_points_in_cell(
                    skeleton_points, x_min, x_max, y_min, y_max
                )

                if len(skeleton_in_cell) > 0:
                    # Prefer skeleton points
                    selected_point = self.select_point_on_skeleton(
                        skeleton_in_cell, cell_points
                    )
                else:
                    # Random selection if no skeleton
                    idx = np.random.choice(len(cell_points))
                    selected_point = cell_points[idx]

                samples.append(selected_point)
                used_cells.add((i, j))

        # Convert to array
        if len(samples) > 0:
            samples = np.array(samples).astype(int)
        else:
            # Fallback to regular sampling if something went wrong
            samples = self.stratified_sampling(points, n_samples)

        # Ensure we have enough samples
        if len(samples) < n_samples:
            # Add more samples from unused areas
            remaining = n_samples - len(samples)
            unused_points = points
            if len(samples) > 0:
                # Filter out points too close to existing samples
                min_dist = 10  # Minimum distance between samples
                mask = np.ones(len(points), dtype=bool)
                for sample in samples:
                    distances = np.linalg.norm(points - sample, axis=1)
                    mask &= (distances > min_dist)
                unused_points = points[mask]

            if len(unused_points) > 0:
                extra_samples = self.stratified_sampling(unused_points, remaining)
                samples = np.vstack([samples, extra_samples]) if len(samples) > 0 else extra_samples

        return samples[:n_samples]  # Ensure we don't exceed target

    def extract_skeleton(self, robot_belief):
        """Extract skeleton from the map"""
        # Get free space mask
        free_mask = (robot_belief == 255)

        # Compute skeleton
        skeleton_mask = skeletonize(free_mask)

        # Get skeleton point coordinates (in x,y format)
        skeleton_points = np.argwhere(skeleton_mask)
        if len(skeleton_points) > 0:
            skeleton_points = skeleton_points[:, [1, 0]]  # Convert to (x, y)

        return skeleton_mask, skeleton_points

    def get_skeleton_points_in_cell(self, skeleton_points, x_min, x_max, y_min, y_max):
        """Get skeleton points within a grid cell"""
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
        """Select a point on the skeleton within the cell"""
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
        Original stratified sampling method (fallback)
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
        Incremental graph update with skeleton-guided sampling
        """
        # Clear cache if belief changed significantly
        if not np.array_equal(robot_belief, self.skeleton_cache_belief):
            self.skeleton_cache = None

        # Get current and old free areas
        curr_free = self.free_area(robot_belief)
        old_free = self.free_area(old_robot_belief)

        # Find newly discovered areas
        curr_free_set = set(map(tuple, curr_free))
        old_free_set = set(map(tuple, old_free))
        new_free = np.array(list(curr_free_set - old_free_set))

        # Add new nodes if there's new free space
        if len(new_free) > 0:
            # Calculate how many new nodes to add
            target_new_nodes = int(len(new_free) * self.node_percentage)
            target_new_nodes = max(target_new_nodes, self.min_new_nodes)

            # Check total node limit
            current_nodes = len(self.node_coords) if self.node_coords is not None else 0
            target_new_nodes = min(target_new_nodes, self.max_nodes - current_nodes)

            if target_new_nodes > 0:
                new_nodes = self.skeleton_guided_stratified_sampling(new_free, target_new_nodes, robot_belief)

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
            if not np.all(valid_mask):
                self.node_coords = self.node_coords[valid_mask]
                # Update creation order
                old_to_new = {old: new for new, old in enumerate(np.where(valid_mask)[0])}
                self.node_creation_order = [old_to_new[old] for old in self.node_creation_order
                                           if old in old_to_new]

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
        self.rebuild_all_edges(robot_belief)

        # Ensure connectivity
        self.ensure_connectivity(robot_belief)

        # Update utilities
        self.update_utilities(frontiers, robot_belief)

        return self.node_coords, self.graph.edges, self.node_utility, self.guidepost

    def add_route_node_with_timestamp(self, position):
        """Append a visited position to the route and store the visiting step"""
        self.route_node.append(position)

        pos_key = (position[0], position[1])
        if pos_key not in self.route_node_visits:
            self.route_node_visits[pos_key] = []
        self.route_node_visits[pos_key].append(self.current_step)


    def update_step_counter(self):
        """Advance the step counter of the temporal decay"""
        self.current_step += 1


    def build_directional_graph(self, node_coords, robot_belief):
        """Build graph with directional connections to avoid local over-connection"""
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
        """Create connections ensuring directional coverage"""
        node_pos = node_coords[node_idx]

        # Find k nearest neighbors
        k = min(self.k_size + 10, len(node_coords))  # Search extra for filtering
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


                        if connections >= self.min_connections:
                            break

    def rebuild_all_edges(self, robot_belief):
        """Rebuild all edges from scratch for global optimization"""
        self.graph = Graph()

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
        """Create globally optimal connections for a node"""
        node_pos = node_coords[node_idx]
        node_idx_str = str(node_idx)

        # Number of connections this node already has
        current_connections = len(self.graph.edges.get(node_idx_str, {}))
        if current_connections >= self.k_size:
            return

        k = min(50, len(node_coords) - 1)
        distances, indices = tree.query(node_pos.reshape(1, -1), k=k+1)
        distances = distances.flatten()[1:]
        indices = indices.flatten()[1:]

        valid_neighbors = []
        existing_connections = set()

        # Existing connections
        for neighbor_str in self.graph.edges.get(node_idx_str, {}):
            existing_connections.add(int(neighbor_str))

        # ... including those added from the other side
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

            # Skip neighbours that are already full
            neighbor_str = str(neighbor_idx)
            neighbor_connections = len(self.graph.edges.get(neighbor_str, {}))
            if neighbor_connections >= self.k_size:
                continue

            if not self.check_collision(node_pos, node_coords[neighbor_idx], robot_belief):
                valid_neighbors.append((dist, neighbor_idx))

        valid_neighbors.sort()

        # Never exceed k_size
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


    def ensure_connectivity(self, robot_belief):
        """Ensure graph is connected using BFS"""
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


                            visited.add(iso_idx)
                            queue.append(iso_idx)
                            connected = True
                            break

                if connected:
                    isolated.remove(iso_idx)

        if len(isolated) > 0:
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
        """Update node utilities and temporal decay guidepost"""
        self.nodes_list = []
        self.node_utility = []

        for coords in self.node_coords:
            node = Node(coords, frontiers, robot_belief)
            self.nodes_list.append(node)
            self.node_utility.append(node.utility)

        self.node_utility = np.array(self.node_utility)

        # Temporal-decay feature (guidepost); 0 for nodes that were never visited
        self.guidepost = np.zeros((len(self.node_coords), 1))
        if len(self.node_coords) > 0:
            for i, coords in enumerate(self.node_coords):
                pos_key = (coords[0], coords[1])

                if pos_key in self.route_node_visits:
                    decay_value = self.calculate_decay_value(pos_key)
                    self.guidepost[i, 0] = decay_value
                else:
                    self.guidepost[i, 0] = 0.0

    def calculate_decay_value(self, pos_key):
        """exp(-alpha * steps since the last visit), bounded below by min_value; 1 if visited now"""
        latest_visit = max(self.route_node_visits[pos_key])
        if latest_visit == self.current_step:
            return 1.0
        return max(self.min_value, np.exp(-self.alpha * (self.current_step - latest_visit)))

    # ========== Utility methods ==========


    def free_area(self, robot_belief):
        """Get free area coordinates"""
        index = np.where(robot_belief == 255)
        free = np.asarray([index[1], index[0]]).T
        return free

    def unique_coords(self, coords):
        """Get unique coordinates"""
        x = coords[:, 0] + coords[:, 1] * 1j
        indices = np.unique(x, return_index=True)[1]
        coords = np.array([coords[idx] for idx in sorted(indices)])
        return coords


    def is_in_free_space(self, coord, robot_belief):
        """Check if coordinate is in free space"""
        x, y = int(coord[0]), int(coord[1])
        if 0 <= x < self.map_x and 0 <= y < self.map_y:
            return robot_belief[y, x] == 255
        return False

    def check_collision(self, start, end, robot_belief):
        """Check if path between two points has collision"""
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
            if k == 1:  # Obstacle
                return True
            if k == 127:  # Unknown
                return True
            if error > 0:
                x += x_inc
                error -= dy
            else:
                y += y_inc
                error += dx

        return False
