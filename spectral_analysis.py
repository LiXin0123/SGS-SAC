"""Spectral analysis of the navigation graph.

For the current collision-free graph this module computes

* a cluster ID for every node: eigengap heuristic + k-means on the leading
  eigenvectors of the normalised Laplacian, with IDs kept consistent from one
  analysis to the next;
* a binary bridge label for every node: nodes that connect directly to a
  neighbouring cluster are scored by their Fiedler-vector position between the
  two clusters and by the number of edges into that cluster.

Both are used as node features of the policy and in the reward.
"""

import os
import platform

# scikit-learn's KMeans leaks memory on Windows when it is multi-threaded
if platform.system() == 'Windows':
    os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import ArpackError, eigsh
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

from parameter import CONNECTIVITY_WEIGHT, FIEDLER_WEIGHT, MAX_BRIDGE_RATIO, SENSOR_RANGE


def sequential_ids(labels):
    """Relabel to 0, 1, 2, ... keeping the order of the original labels."""
    return np.unique(labels, return_inverse=True)[1].reshape(-1)


def cluster_centers(labels, node_coords):
    return {label: np.mean(node_coords[labels == label], axis=0) for label in np.unique(labels)}


class SpectralAnalyzer:
    """One instance per episode: it remembers earlier clusterings to keep IDs consistent."""

    STABILITY_STEPS = 3      # a cluster that sees no frontier for N analyses is frozen
    MATCH_THRESHOLD = 0.4    # minimum similarity to inherit the ID of an earlier cluster

    def __init__(self):
        self.center_memory = {}       # stable ID -> last known cluster centre
        self.next_stable_id = 0
        self.frozen_clusters = set()
        self.frontier_history = {}    # cluster ID -> did it see a frontier, last analyses
        self.last_labels = None
        self.last_coords = None

    def analyze(self, env):
        """Return (bridge_labels, cluster_ids), two float arrays of length n_nodes."""
        node_coords = env.node_coords
        n_nodes = len(node_coords)
        if n_nodes < 3:
            return np.zeros(n_nodes), np.zeros(n_nodes)

        adjacency = self.adjacency_matrix(env.graph, n_nodes)
        eigenvalues, eigenvectors = self.spectrum(adjacency)

        max_k = min(max(8, int(np.sqrt(n_nodes) * 1.5)), 20, n_nodes - 1)
        k = self.eigengap(eigenvalues, max_k)
        labels = self.kmeans(eigenvectors, k)

        labels = self.match_center_memory(labels, node_coords)
        labels = self.keep_frozen_clusters(labels)
        labels = self.match_last_labels(sequential_ids(labels), node_coords)

        bridge_labels = self.bridge_nodes(labels, adjacency, eigenvectors)

        self.update_frozen_clusters(env, node_coords, labels)
        self.last_labels = labels.copy()
        self.last_coords = node_coords.copy()
        return bridge_labels.astype(float), labels.astype(float)

    # ----------------------------------------------------------------- spectrum
    @staticmethod
    def adjacency_matrix(graph, n_nodes):
        adjacency = np.zeros((n_nodes, n_nodes))
        for i in range(n_nodes):
            for j in graph.get(str(i), {}):
                if int(j) < n_nodes:
                    adjacency[i, int(j)] = 1
        return np.maximum(adjacency, adjacency.T)

    @staticmethod
    def spectrum(adjacency):
        """Smallest eigenpairs of the normalised Laplacian, in ascending order."""
        n_nodes = len(adjacency)
        degrees = np.sum(adjacency, axis=1)
        degrees[degrees == 0] = 1
        d_sqrt_inv = np.diag(1.0 / np.sqrt(degrees))
        laplacian = np.eye(n_nodes) - d_sqrt_inv @ adjacency @ d_sqrt_inv

        if n_nodes < 200:
            eigenvalues, eigenvectors = eigh(laplacian)
        else:
            k = min(20, n_nodes - 1, max(8, int(np.sqrt(n_nodes))))
            try:
                eigenvalues, eigenvectors = eigsh(csr_matrix(laplacian), k=k, which='SA', tol=1e-8, maxiter=1000)
            except ArpackError:
                eigenvalues, eigenvectors = eigh(laplacian)
                eigenvalues, eigenvectors = eigenvalues[:k], eigenvectors[:, :k]
        order = np.argsort(eigenvalues)
        return eigenvalues[order], eigenvectors[:, order]

    @staticmethod
    def eigengap(eigenvalues, max_k):
        """Number of clusters = position of the largest gap (lambda_k+1 - lambda_k), k >= 2."""
        n = min(max_k + 1, len(eigenvalues))
        gaps = np.diff(eigenvalues[1:n])
        if len(gaps) == 0:
            return 2
        return max(2, min(int(np.argmax(gaps)) + 2, max_k))

    @staticmethod
    def kmeans(eigenvectors, k):
        rows = normalize(eigenvectors[:, :k], axis=1, norm='l2')
        return KMeans(n_clusters=k, n_init=10, max_iter=300, random_state=42).fit_predict(rows)

    # ------------------------------------------------------------------ bridges
    @staticmethod
    def bridge_nodes(labels, adjacency, eigenvectors):
        """Binary bridge label per node."""
        fiedler = eigenvectors[:, 1]
        bridge = np.zeros(len(labels), dtype=int)
        mean = {c: np.mean(fiedler[labels == c]) for c in np.unique(labels)}

        for cluster in np.unique(labels):
            nodes = np.where(labels == cluster)[0]
            neighbours = [t for t in np.unique(labels)
                          if t != cluster and adjacency[np.ix_(nodes, labels == t)].any()]
            for target in neighbours:
                low, high = min(mean[cluster], mean[target]), max(mean[cluster], mean[target])
                if high - low < 1e-6:
                    margin = np.std(fiedler) * 0.1
                    low, high = low - margin, high + margin

                candidates = []
                for node in nodes:
                    n_edges = int(np.count_nonzero(adjacency[node, labels == target]))
                    if n_edges == 0:
                        continue
                    if high - low > 1e-6:
                        # 1 midway between the two clusters, decreasing towards either side
                        fiedler_score = 1.0 - abs((fiedler[node] - low) / (high - low) - 0.5) * 2
                    else:
                        fiedler_score = 0.5
                    score = FIEDLER_WEIGHT * 100 * fiedler_score + CONNECTIVITY_WEIGHT * 100 * n_edges
                    candidates.append((node, score))

                candidates.sort(key=lambda c: c[1], reverse=True)
                quota = max(1, int(len(nodes) * MAX_BRIDGE_RATIO / len(neighbours)))
                for node, _ in candidates[:quota]:
                    bridge[node] = 1
        return bridge

    # --------------------------------------------------------- ID consistency
    def match_center_memory(self, labels, node_coords):
        """Order the clusters by the remembered cluster whose centre they are closest to."""
        centers = cluster_centers(labels, node_coords)
        stable = {}
        if not self.center_memory:
            for label in sorted(centers):
                stable[label] = self.next_stable_id
                self.center_memory[self.next_stable_id] = centers[label]
                self.next_stable_id += 1
        else:
            threshold = np.sqrt(np.var(node_coords[:, 0]) + np.var(node_coords[:, 1])) * 0.5
            used = set()
            for label, center in centers.items():
                best, best_dist = None, float('inf')
                for stable_id, old_center in self.center_memory.items():
                    dist = np.linalg.norm(center - old_center)
                    if stable_id not in used and dist < best_dist:
                        best, best_dist = stable_id, dist
                if best is None or best_dist >= threshold:
                    best = self.next_stable_id
                    self.next_stable_id += 1
                else:
                    used.add(best)
                stable[label] = best
                self.center_memory[best] = center
        return sequential_ids(np.array([stable[label] for label in labels]))

    def keep_frozen_clusters(self, labels):
        """Do not let a finished cluster (no frontier in sight any more) be split again."""
        if self.last_labels is None:
            return labels
        constrained = labels.copy()
        for cluster in self.frozen_clusters:
            nodes = np.where(self.last_labels == cluster)[0]
            if len(nodes) == 0:
                continue
            if nodes.max() >= len(labels):   # the graph shrank, node indices no longer correspond
                continue
            values, counts = np.unique(labels[nodes], return_counts=True)
            if len(values) > 1:
                constrained[nodes] = values[np.argmax(counts)]
        return constrained

    def match_last_labels(self, labels, node_coords):
        """Give each cluster the ID of the most similar cluster of the previous analysis."""
        if self.last_labels is None:
            return sequential_ids(labels)
        last_labels, last_coords = self.last_labels, self.last_coords
        centers, last_centers = cluster_centers(labels, node_coords), cluster_centers(last_labels, last_coords)
        scale = np.std(node_coords, axis=0).mean()

        scores = []
        for c, center in centers.items():
            coords = node_coords[labels == c]
            for l, last_center in last_centers.items():
                coords_last = last_coords[last_labels == l]
                proximity = np.exp(-np.linalg.norm(center - last_center) / (scale * 0.3 + 1e-6))
                dists = np.linalg.norm(coords_last[:, None] - coords[None], axis=2)
                overlap = np.mean(dists.min(axis=1) < 10.0)
                size = min(len(coords), len(coords_last)) / max(len(coords), len(coords_last))
                scores.append((0.6 * proximity + 0.25 * overlap + 0.15 * size, c, l))
        scores.sort(reverse=True)

        mapping, used = {}, set()
        for score, c, l in scores:
            if c not in mapping and l not in used and score > self.MATCH_THRESHOLD:
                mapping[c] = l
                used.add(l)
        next_id = max(last_centers) + 1
        for c in centers:
            if c not in mapping:
                mapping[c] = next_id
                next_id += 1
        return sequential_ids(np.array([mapping[label] for label in labels]))

    def update_frozen_clusters(self, env, node_coords, labels):
        clusters = np.unique(labels)
        for cluster in clusters:
            sees_frontier = self.sees_frontier(env, node_coords[labels == cluster])
            history = self.frontier_history.setdefault(cluster, [])
            history.append(sees_frontier)
            del history[:-self.STABILITY_STEPS]
            if len(history) == self.STABILITY_STEPS:
                if not any(history):
                    self.frozen_clusters.add(cluster)
                elif sees_frontier:
                    self.frozen_clusters.discard(cluster)
        for cluster in set(self.frontier_history) - set(clusters):
            del self.frontier_history[cluster]
            self.frozen_clusters.discard(cluster)

    @staticmethod
    def sees_frontier(env, coords, step_size=5):
        """Is any frontier within sensor range of, and in line of sight from, any of `coords`?"""
        if env.frontiers is None or len(env.frontiers) == 0:
            return False
        belief = env.robot_belief
        dists = np.linalg.norm(coords[:, None] - env.frontiers[None], axis=2)
        for i, j in np.argwhere(dists <= SENSOR_RANGE):
            if dists[i, j] < step_size:
                return True
            n = int(dists[i, j] / step_size)
            t = np.arange(n + 1) / max(n, 1)
            xs = (coords[i, 0] + t * (env.frontiers[j, 0] - coords[i, 0])).astype(int)
            ys = (coords[i, 1] + t * (env.frontiers[j, 1] - coords[i, 1])).astype(int)
            inside = (xs >= 0) & (xs < belief.shape[1]) & (ys >= 0) & (ys < belief.shape[0])
            if not np.any(belief[ys[inside], xs[inside]] < 127):
                return True
        return False
