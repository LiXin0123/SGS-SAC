import copy
import os

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np
from skimage import io
from skimage.measure import block_reduce

from enhanced_graph_generator import Graph_generator
from parameter import *
from sensor import sensor_work


class Env:
    """2D exploration environment on an occupancy grid.

    Cell values: 1 = occupied, 127 = unknown, 255 = free.
    """

    def __init__(self, map_index, k_size=K_SIZE, plot=False, test=False):
        self.test = test
        self.map_dir = 'DungeonMaps/test' if test else 'DungeonMaps/train'
        self.map_list = sorted(f for f in os.listdir(self.map_dir)
                               if f.endswith('.png') and not f.startswith('.'))
        self.map_index = map_index % len(self.map_list)
        self.map_name = self.map_list[self.map_index]
        self.ground_truth, self.start_position = self.import_ground_truth(
            os.path.join(self.map_dir, self.map_name))
        self.ground_truth_size = np.shape(self.ground_truth)  # (480, 640)

        self.robot_belief = np.ones(self.ground_truth_size) * 127
        self.old_robot_belief = copy.deepcopy(self.robot_belief)
        self.downsampled_belief = None
        self.explored_rate = 0

        self.graph_generator = Graph_generator(
            map_size=self.ground_truth_size, sensor_range=SENSOR_RANGE, k_size=k_size)
        self.node_coords, self.graph, self.node_utility, self.guidepost = None, None, None, None
        self.frontiers = None

        # spectral features of the current graph, written by the worker and
        # read by the reward
        self.current_bridge_labels = None
        self.current_cluster_ids = None

        self.begin()

        self.plot = plot
        self.frame_files = []
        if self.plot:
            self.x_points = [self.start_position[0]]
            self.y_points = [self.start_position[1]]

    # ------------------------------------------------------------------ rollout
    def begin(self):
        self.robot_belief = sensor_work(self.start_position, SENSOR_RANGE, self.robot_belief, self.ground_truth)
        self.graph_generator.add_route_node_with_timestamp(self.start_position)
        self.update_downsampled_belief()
        self.frontiers = self.find_frontier()
        self.old_robot_belief = copy.deepcopy(self.robot_belief)
        self.node_coords, self.graph, self.node_utility, self.guidepost = self.graph_generator.generate_graph(
            self.start_position, self.robot_belief, self.frontiers)
        self.explored_rate = self.evaluate_exploration_rate()

    def step(self, robot_position, next_position, travel_dist):
        dist = np.linalg.norm(robot_position - next_position)
        travel_dist += dist
        prev_node_index = self.find_index_from_coords(robot_position)

        # move and observe
        robot_position = next_position
        self.graph_generator.add_route_node_with_timestamp(robot_position)
        self.graph_generator.update_step_counter()
        node_index = self.find_index_from_coords(robot_position)
        self.robot_belief = sensor_work(robot_position, SENSOR_RANGE, self.robot_belief, self.ground_truth)
        self.update_downsampled_belief()
        frontiers = self.find_frontier()
        self.explored_rate = self.evaluate_exploration_rate()

        reward = self.calculate_reward(dist, frontiers, node_index, prev_node_index)

        if self.plot:
            self.x_points.append(robot_position[0])
            self.y_points.append(robot_position[1])

        # update the navigation graph
        self.node_coords, self.graph, self.node_utility, self.guidepost = self.graph_generator.update_graph(
            robot_position, self.robot_belief, self.old_robot_belief, frontiers, self.frontiers)
        self.old_robot_belief = copy.deepcopy(self.robot_belief)
        self.frontiers = frontiers

        done = self.check_done()
        if done:
            reward += FINISH_REWARD

        return reward, done, robot_position, travel_dist

    def calculate_reward(self, dist, frontiers, node_index, prev_node_index):
        """Spectral-temporal reward: distance, frontier, bridge, cluster and decay terms."""
        distance_penalty = -dist / DISTANCE_SCALE

        new = frontiers[:, 0] + frontiers[:, 1] * 1j
        old = self.frontiers[:, 0] + self.frontiers[:, 1] * 1j
        frontier_reward = (old.shape[0] - np.intersect1d(new, old).shape[0]) / FRONTIER_SCALE

        bridge_reward = 0
        bridge_labels = self.current_bridge_labels
        if bridge_labels is not None and len(bridge_labels) > node_index and bridge_labels[node_index] > 0.5:
            bridge_reward = BRIDGE_WEIGHT

        cluster_reward = 0
        cluster_ids = self.current_cluster_ids
        if cluster_ids is not None and len(cluster_ids) > max(node_index, prev_node_index) \
                and cluster_ids[node_index] != cluster_ids[prev_node_index]:
            cluster_reward = CLUSTER_WEIGHT

        decay_penalty = -abs(float(self.guidepost[node_index, 0])) * TIMESTAMP_WEIGHT

        return distance_penalty + frontier_reward + bridge_reward + cluster_reward + decay_penalty

    def check_done(self):
        if self.test and np.sum(self.ground_truth == 255) - np.sum(self.robot_belief == 255) <= 250:
            return True
        return np.sum(self.node_utility) == 0

    # ---------------------------------------------------------------------- map
    @staticmethod
    def import_ground_truth(map_file):
        ground_truth = (io.imread(map_file, as_gray=True) * 255).astype(int)
        # the start region is drawn with grey level 208
        start = np.nonzero(ground_truth == 208)
        start_position = np.array([start[1][127], start[0][127]])
        ground_truth = (ground_truth > 150) * 254 + 1
        return ground_truth, start_position

    def evaluate_exploration_rate(self):
        return np.sum(self.robot_belief == 255) / np.sum(self.ground_truth == 255)

    def find_index_from_coords(self, position):
        return np.argmin(np.linalg.norm(self.node_coords - position, axis=1))

    def update_downsampled_belief(self):
        self.downsampled_belief = block_reduce(
            self.robot_belief.copy(), block_size=(FRONTIER_RESOLUTION, FRONTIER_RESOLUTION), func=np.min)

    def find_frontier(self):
        """Free cells of the down-sampled belief with 2-7 unknown cells among their 8 neighbours."""
        belief = self.downsampled_belief
        y_len, x_len = belief.shape
        unknown = np.pad((belief == 127) * 1, 1, 'constant', constant_values=0)
        count = unknown[2:][:, 1:x_len + 1] + unknown[:y_len][:, 1:x_len + 1] + \
            unknown[1:y_len + 1][:, 2:] + unknown[1:y_len + 1][:, :x_len] + \
            unknown[:y_len][:, 2:] + unknown[2:][:, :x_len] + \
            unknown[2:][:, 2:] + unknown[:y_len][:, :x_len]
        x, y = np.nonzero(((belief == 255) & (count > 1) & (count < 8)).T)
        return np.stack([x, y], axis=1) * FRONTIER_RESOLUTION

    # ------------------------------------------------------------ visualisation
    def plot_env(self, n, path, step, travel_dist):
        """Save one frame: belief, trajectory, frontiers and the clustered graph with its bridges."""
        os.makedirs(path, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7.2, 5.6))
        ax.imshow(self.robot_belief, cmap='gray', vmin=0, vmax=255)
        ax.axis((0, self.ground_truth_size[1], self.ground_truth_size[0], 0))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.scatter(self.frontiers[:, 0], self.frontiers[:, 1], c='r', s=2, zorder=3)
        n_nodes = len(self.node_coords)
        if self.current_cluster_ids is not None and len(self.current_cluster_ids) == n_nodes:
            ax.scatter(self.node_coords[:, 0], self.node_coords[:, 1], s=16, zorder=4,
                       c=np.asarray(self.current_cluster_ids) % 20, cmap='tab20', vmin=0, vmax=19)
            bridge = np.asarray(self.current_bridge_labels) > 0.5
            ax.scatter(self.node_coords[bridge, 0], self.node_coords[bridge, 1], s=34, marker='D', zorder=5,
                       facecolors='none', edgecolors='red', linewidths=1.2)
        else:
            ax.scatter(self.node_coords[:, 0], self.node_coords[:, 1], c=self.node_utility, s=16, zorder=4)
        ax.plot(self.x_points, self.y_points, 'b', linewidth=1.6, zorder=6)
        ax.plot(self.x_points[-1], self.y_points[-1], 'mo', markersize=8, zorder=7)
        ax.plot(self.x_points[0], self.y_points[0], 'co', markersize=8, zorder=7)
        ax.set_title('Step {}   Explored {:.1%}   Distance {:.0f}'.format(step + 1, self.explored_rate, travel_dist))
        fig.tight_layout()
        frame = os.path.join(path, f'{n}_{step}_samples.png')
        fig.savefig(frame, dpi=80)
        plt.close(fig)
        self.frame_files.append(frame)
