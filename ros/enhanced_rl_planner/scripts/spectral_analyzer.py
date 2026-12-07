#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spectral Analyzer for ROS-based Enhanced ARiADNE Planner

This module provides spectral clustering and bridge point detection for robot exploration.
Adapted from spectral_visualizer.py to work with ROS MapInfo format.

Key Features:
1. Spectral clustering using normalized Laplacian
2. Bridge point detection based on Fiedler vector
3. Cluster ID stabilization across steps
4. No visualization (for ROS real-time performance)
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

import enhanced_parameter as parameter


class SpectralAnalyzer:
    """
    Spectral clustering analyzer for enhanced exploration.

    Computes bridge_labels and cluster_labels for each node in the graph.
    These features are used as part of the 6D input to the policy network.
    """

    def __init__(self, n_clusters=None, max_bridge_ratio=0.2):
        """
        Initialize the spectral analyzer.

        Args:
            n_clusters: Number of clusters (None for auto-detection)
            max_bridge_ratio: Maximum ratio of bridge points per cluster
        """
        self.n_clusters = n_clusters if n_clusters is not None else parameter.N_CLUSTERS
        self.max_bridge_ratio = max_bridge_ratio

        # Cluster stability tracking
        self.stable_cluster_map = {}
        self.next_stable_id = 0
        self.last_cluster_assignment = None
        self.cluster_centers_history = []

        # Current step results
        self.current_bridge_labels = None
        self.current_cluster_labels = None

        # Step counter for guidepost
        self.current_step = 0

    def reset(self):
        """Reset the analyzer for a new episode."""
        self.stable_cluster_map = {}
        self.next_stable_id = 0
        self.last_cluster_assignment = None
        self.cluster_centers_history = []
        self.current_bridge_labels = None
        self.current_cluster_labels = None
        self.current_step = 0

    def analyze(self, node_coords, graph_edges):
        """
        Perform spectral analysis on the graph.

        Args:
            node_coords: (N, 2) array of node coordinates
            graph_edges: Dictionary of graph edges

        Returns:
            dict: {
                'bridge_labels': np.array (N,) - 0/1 for each node,
                'cluster_labels': np.array (N,) - cluster ID for each node,
                'n_clusters': int - number of clusters
            }
        """
        if node_coords is None or len(node_coords) < 2:
            n_nodes = len(node_coords) if node_coords is not None else 0
            return {
                'bridge_labels': np.zeros(n_nodes),
                'cluster_labels': np.zeros(n_nodes),
                'n_clusters': 1
            }

        n_nodes = len(node_coords)

        # Build adjacency matrix
        adjacency_matrix = self._build_adjacency_matrix(graph_edges, n_nodes)

        # Perform spectral clustering
        cluster_labels, n_clusters, eigenvalues, eigenvectors = self._perform_spectral_clustering(
            adjacency_matrix, node_coords
        )

        # Stabilize cluster IDs across steps
        cluster_labels = self._stabilize_cluster_assignment(cluster_labels, node_coords)
        cluster_labels = self._force_sequential_ids(cluster_labels)

        # Detect bridge points using Fiedler vector
        bridge_points = self._find_bridge_points_fiedler(
            node_coords, cluster_labels, adjacency_matrix, eigenvalues, eigenvectors
        )

        # Update node labels
        self._update_node_labels(n_nodes, cluster_labels, bridge_points)

        self.current_step += 1

        return {
            'bridge_labels': self.current_bridge_labels,
            'cluster_labels': self.current_cluster_labels,
            'n_clusters': n_clusters
        }

    def _build_adjacency_matrix(self, graph_edges, n_nodes):
        """Build adjacency matrix from graph edges."""
        adjacency = np.zeros((n_nodes, n_nodes))

        if isinstance(graph_edges, dict):
            for i in range(n_nodes):
                node_str = str(i)
                if node_str in graph_edges:
                    neighbors_dict = graph_edges[node_str]
                    for neighbor_str in neighbors_dict.keys():
                        try:
                            neighbor = int(neighbor_str)
                            if 0 <= neighbor < n_nodes:
                                adjacency[i, neighbor] = 1
                        except (ValueError, TypeError):
                            continue

        # Ensure symmetry
        adjacency = np.maximum(adjacency, adjacency.T)
        return adjacency

    def _perform_spectral_clustering(self, adjacency_matrix, node_coords):
        """Perform spectral clustering using normalized Laplacian."""
        n_nodes = adjacency_matrix.shape[0]

        # Compute degree matrix
        degrees = np.sum(adjacency_matrix, axis=1)
        degrees[degrees == 0] = 1  # Avoid division by zero

        # Build normalized Laplacian: L_norm = I - D^(-1/2) A D^(-1/2)
        D_sqrt_inv = np.diag(1.0 / np.sqrt(degrees))
        L_norm = np.eye(n_nodes) - D_sqrt_inv @ adjacency_matrix @ D_sqrt_inv

        # Compute eigendecomposition
        eigenvalues, eigenvectors = self._compute_spectrum(L_norm, n_nodes)

        # Select optimal number of clusters
        adaptive_max_k = min(max(8, int(np.sqrt(n_nodes) * 1.5)), 20, n_nodes - 1)
        optimal_k = self._select_optimal_clusters(eigenvalues, max_k=adaptive_max_k)

        # Perform clustering
        if optimal_k > 1:
            cluster_labels = self._spectral_kmeans(eigenvectors, optimal_k)
        else:
            cluster_labels = np.zeros(n_nodes)
            optimal_k = 1

        return cluster_labels, optimal_k, eigenvalues, eigenvectors

    def _compute_spectrum(self, L_norm, n_nodes):
        """Compute eigendecomposition of Laplacian."""
        k = min(20, n_nodes - 1, max(8, int(np.sqrt(n_nodes))))

        try:
            # Dense solver for small graphs
            if n_nodes < 200:
                eigenvalues, eigenvectors = eigh(L_norm)
                idx = np.argsort(eigenvalues)
                return eigenvalues[idx], eigenvectors[:, idx]
        except:
            pass

        try:
            # Sparse solver
            L_sparse = csr_matrix(L_norm)
            eigenvalues, eigenvectors = eigsh(L_sparse, k=k, which='SA', tol=1e-8, maxiter=1000)
            idx = np.argsort(eigenvalues)
            return eigenvalues[idx], eigenvectors[:, idx]
        except:
            pass

        try:
            # Fallback sparse solver
            L_sparse = csr_matrix(L_norm)
            eigenvalues, eigenvectors = eigsh(L_sparse, k=k, sigma=0, which='LM', tol=1e-6, maxiter=500)
            idx = np.argsort(eigenvalues)
            return eigenvalues[idx], eigenvectors[:, idx]
        except:
            pass

        # Ultimate fallback
        try:
            eigenvalues, eigenvectors = eigh(L_norm)
            idx = np.argsort(eigenvalues)
            return eigenvalues[idx][:k], eigenvectors[:, idx][:, :k]
        except:
            eigenvalues = np.linspace(0, 2, k)
            eigenvectors = np.random.random((n_nodes, k))
            return eigenvalues, eigenvectors

    def _select_optimal_clusters(self, eigenvalues, max_k=8):
        """Select optimal number of clusters using eigengap heuristic."""
        if len(eigenvalues) < 3:
            return 2

        eigenvalues = np.sort(eigenvalues)
        n_eigs_to_check = min(max_k + 1, len(eigenvalues))

        # Compute eigengaps
        gaps = []
        for i in range(1, n_eigs_to_check - 1):
            if eigenvalues[i + 1] > 0:
                gap = eigenvalues[i + 1] - eigenvalues[i]
                gaps.append(gap)
            else:
                gaps.append(0)

        if len(gaps) > 0:
            max_gap_idx = np.argmax(gaps)
            k_gap = max_gap_idx + 2
        else:
            k_gap = 2

        optimal_k = max(2, min(k_gap, max_k))

        if len(gaps) > 0 and max(gaps) < 1e-6:
            optimal_k = 2

        return optimal_k

    def _spectral_kmeans(self, eigenvectors, k):
        """Perform spectral k-means clustering."""
        Y = eigenvectors[:, :k]
        Y_normalized = normalize(Y, axis=1, norm='l2')

        kmeans = KMeans(n_clusters=k, n_init=10, max_iter=300, random_state=42)
        cluster_labels = kmeans.fit_predict(Y_normalized)

        return cluster_labels

    def _stabilize_cluster_assignment(self, raw_cluster_labels, node_coords):
        """Stabilize cluster assignment across steps."""
        if self.last_cluster_assignment is None:
            sequential_labels = self._force_sequential_ids(raw_cluster_labels)
            self.last_cluster_assignment = {
                'labels': sequential_labels.copy(),
                'coords': node_coords.copy(),
                'cluster_centers': self._calculate_cluster_centers(sequential_labels, node_coords)
            }
            return sequential_labels

        # Calculate current cluster centers
        current_centers = self._calculate_cluster_centers(raw_cluster_labels, node_coords)
        last_centers = self.last_cluster_assignment['cluster_centers']

        # Find best matching
        label_mapping = self._find_best_cluster_matching(
            current_centers, last_centers, raw_cluster_labels, node_coords
        )

        # Apply mapping
        stabilized_labels = raw_cluster_labels.copy()
        for old_label, new_label in label_mapping.items():
            stabilized_labels[raw_cluster_labels == old_label] = new_label

        stabilized_labels = self._force_sequential_ids(stabilized_labels)

        # Update history
        self.last_cluster_assignment = {
            'labels': stabilized_labels.copy(),
            'coords': node_coords.copy(),
            'cluster_centers': self._calculate_cluster_centers(stabilized_labels, node_coords)
        }

        return stabilized_labels

    def _force_sequential_ids(self, cluster_labels):
        """Force cluster IDs to be sequential from 0."""
        unique_labels = np.unique(cluster_labels)
        sequential_labels = cluster_labels.copy()

        for i, old_label in enumerate(sorted(unique_labels)):
            sequential_labels[cluster_labels == old_label] = i

        return sequential_labels

    def _calculate_cluster_centers(self, cluster_labels, node_coords):
        """Calculate center of each cluster."""
        unique_labels = np.unique(cluster_labels)
        centers = {}
        for label in unique_labels:
            mask = cluster_labels == label
            centers[label] = np.mean(node_coords[mask], axis=0)
        return centers

    def _find_best_cluster_matching(self, current_centers, last_centers, raw_labels, node_coords):
        """Find best matching between current and previous clusters."""
        if not last_centers or not current_centers:
            return {label: label for label in current_centers.keys()}

        current_labels = list(current_centers.keys())
        last_labels = list(last_centers.keys())

        matching = {}
        used_last_labels = set()

        # Calculate similarities
        similarities = []
        for curr_label in current_labels:
            for last_label in last_labels:
                if last_label not in used_last_labels:
                    score = self._calculate_cluster_similarity(
                        curr_label, last_label, current_centers, last_centers,
                        raw_labels, node_coords
                    )
                    similarities.append((score, curr_label, last_label))

        similarities.sort(reverse=True)

        for score, curr_label, last_label in similarities:
            if curr_label not in matching and last_label not in used_last_labels:
                if score > 0.4:
                    matching[curr_label] = last_label
                    used_last_labels.add(last_label)

        # Assign new IDs to unmatched clusters
        next_new_id = max(last_labels) + 1 if last_labels else 0
        for curr_label in current_labels:
            if curr_label not in matching:
                matching[curr_label] = next_new_id
                next_new_id += 1

        return matching

    def _calculate_cluster_similarity(self, curr_label, last_label, current_centers, last_centers, raw_labels, node_coords):
        """Calculate similarity between two clusters."""
        curr_center = current_centers[curr_label]
        last_center = last_centers[last_label]
        distance = np.linalg.norm(curr_center - last_center)

        spatial_scale = np.std(node_coords, axis=0).mean()
        distance_similarity = np.exp(-distance / (spatial_scale * 0.3 + 1e-6))

        # Size similarity
        curr_nodes = set(np.where(raw_labels == curr_label)[0])
        curr_size = len(curr_nodes)

        if self.last_cluster_assignment is not None:
            last_size = len(np.where(self.last_cluster_assignment['labels'] == last_label)[0])
        else:
            last_size = curr_size

        size_similarity = min(curr_size, last_size) / max(curr_size, last_size) if max(curr_size, last_size) > 0 else 0

        total_score = 0.7 * distance_similarity + 0.3 * size_similarity
        return total_score

    def _find_bridge_points_fiedler(self, node_coords, cluster_labels, adjacency_matrix,
                                    eigenvalues, eigenvectors):
        """
        Find bridge points using Fiedler vector.

        Bridge points are nodes that connect different clusters and have
        Fiedler values between the cluster means.
        """
        if eigenvectors.shape[1] < 2:
            return {}

        unique_clusters = np.unique(cluster_labels)
        bridge_points = {}

        # Get Fiedler vector (second eigenvector)
        fiedler = eigenvectors[:, 1]

        # Calculate Fiedler mean for each cluster
        cluster_fiedler_means = {}
        for cluster_id in unique_clusters:
            cluster_mask = cluster_labels == cluster_id
            cluster_fiedler_means[cluster_id] = np.mean(fiedler[cluster_mask])

        for cluster_id in unique_clusters:
            cluster_mask = cluster_labels == cluster_id
            cluster_nodes = np.where(cluster_mask)[0]
            cluster_size = len(cluster_nodes)

            if cluster_size == 0:
                continue

            bridge_points[cluster_id] = {}

            # Find adjacent clusters
            adjacent_clusters = set()
            for node_idx in cluster_nodes:
                for neighbor_idx in range(len(cluster_labels)):
                    if (adjacency_matrix[node_idx, neighbor_idx] > 0 and
                            cluster_labels[neighbor_idx] != cluster_id):
                        adjacent_clusters.add(cluster_labels[neighbor_idx])

            # Find bridge points for each adjacent cluster
            for target_cluster_id in adjacent_clusters:
                target_mask = cluster_labels == target_cluster_id
                target_nodes = np.where(target_mask)[0]

                source_fiedler_mean = cluster_fiedler_means[cluster_id]
                target_fiedler_mean = cluster_fiedler_means[target_cluster_id]

                fiedler_min = min(source_fiedler_mean, target_fiedler_mean)
                fiedler_max = max(source_fiedler_mean, target_fiedler_mean)
                fiedler_range = fiedler_max - fiedler_min

                if fiedler_range < 1e-6:
                    margin = np.std(fiedler) * 0.1
                    fiedler_min -= margin
                    fiedler_max += margin
                    fiedler_range = fiedler_max - fiedler_min

                # Find bridge candidates
                bridge_candidates = []

                for node_idx in cluster_nodes:
                    node_fiedler = fiedler[node_idx]

                    # Check direct connections
                    direct_connections = sum(1 for t_idx in target_nodes
                                             if adjacency_matrix[node_idx, t_idx] > 0)

                    if direct_connections == 0:
                        continue

                    # Calculate Fiedler score
                    if fiedler_range > 1e-6:
                        fiedler_position = (node_fiedler - fiedler_min) / fiedler_range
                        fiedler_score = 1.0 - abs(fiedler_position - 0.5) * 2
                    else:
                        fiedler_score = 0.5

                    bridge_score = fiedler_score * 70 + direct_connections * 30
                    bridge_candidates.append((node_idx, bridge_score, direct_connections))

                # Select best bridge points
                if bridge_candidates:
                    bridge_candidates.sort(key=lambda x: x[1], reverse=True)
                    max_bridges = max(1, int(cluster_size * self.max_bridge_ratio / len(adjacent_clusters)))
                    selected_bridges = bridge_candidates[:max_bridges]

                    all_bridges = [node_idx for node_idx, score, connections in selected_bridges]

                    if all_bridges:
                        bridge_points[cluster_id][target_cluster_id] = {
                            'all': all_bridges
                        }

        return bridge_points

    def _update_node_labels(self, n_nodes, cluster_labels, bridge_points):
        """Update node labels for current step."""
        self.current_cluster_labels = cluster_labels.copy()
        self.current_bridge_labels = np.zeros(n_nodes, dtype=np.float32)

        if bridge_points:
            for cluster_id, targets in bridge_points.items():
                for target_id, bridge_info in targets.items():
                    all_bridge_nodes = bridge_info.get('all', [])
                    for bridge_node_idx in all_bridge_nodes:
                        if 0 <= bridge_node_idx < n_nodes:
                            self.current_bridge_labels[bridge_node_idx] = 1.0

    def get_node_features(self, n_nodes):
        """
        Get spectral features for all nodes.

        Returns:
            tuple: (bridge_labels, cluster_labels) as numpy arrays
        """
        if self.current_bridge_labels is None or self.current_cluster_labels is None:
            return np.zeros(n_nodes, dtype=np.float32), np.zeros(n_nodes, dtype=np.float32)

        return self.current_bridge_labels.copy(), self.current_cluster_labels.copy()
