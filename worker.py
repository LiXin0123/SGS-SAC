import copy
import os

import imageio.v2 as imageio
import numpy as np
import torch

from env import Env
from parameter import *
from spectral_analysis import SpectralAnalyzer


class Worker:
    """Runs one episode and, during training, records its transitions."""

    def __init__(self, meta_agent_id, policy_net, global_step, device='cpu', greedy=False, save_image=False,
                 test=False):
        self.device = device
        self.greedy = greedy
        self.meta_agent_id = meta_agent_id
        self.global_step = global_step
        self.node_padding_size = NODE_PADDING_SIZE
        self.k_size = K_SIZE
        self.save_image = save_image

        self.env = Env(map_index=self.global_step, k_size=self.k_size, plot=save_image, test=test)
        self.policy_net = policy_net
        self.spectral = SpectralAnalyzer()
        self.spectral_cache = None      # (bridge_labels, cluster_ids)
        self.spectral_cache_step = 0

        self.step_count = 0
        self.travel_dist = 0
        self.robot_position = self.env.start_position

        self.episode_buffer = [[] for _ in range(15)]
        self.perf_metrics = dict()

    # -------------------------------------------------------------- observation
    def get_spectral_features(self):
        """Bridge label and cluster ID of every node of the current graph."""
        n_nodes = len(self.env.node_coords)
        if self.spectral_cache is None \
                or self.step_count - self.spectral_cache_step >= SPECTRAL_UPDATE_GAP \
                or len(self.spectral_cache[0]) != n_nodes:
            self.spectral_cache = self.spectral.analyze(self.env)
            self.spectral_cache_step = self.step_count
        return self.spectral_cache

    def update_env_spectral_features(self):
        self.env.current_bridge_labels, self.env.current_cluster_ids = self.get_spectral_features()

    def get_observations(self):
        node_coords = self.env.node_coords
        n_nodes = node_coords.shape[0]
        assert n_nodes < self.node_padding_size, 'increase NODE_PADDING_SIZE'

        # node features: [x, y, utility, guidepost, bridge_label, cluster_id]
        bridge_labels, cluster_ids = self.get_spectral_features()
        node_inputs = np.concatenate((node_coords / COORD_NORM,
                                      self.env.node_utility.reshape(n_nodes, 1) / UTILITY_NORM,
                                      self.env.guidepost,
                                      bridge_labels.reshape(n_nodes, 1),
                                      cluster_ids.reshape(n_nodes, 1)), axis=1)
        n_pad = self.node_padding_size - n_nodes
        node_inputs = torch.FloatTensor(node_inputs).to(self.device)
        node_inputs = torch.nn.functional.pad(node_inputs, (0, 0, 0, n_pad))

        # 1 marks padded nodes
        node_padding_mask = torch.zeros(self.node_padding_size, dtype=torch.int64, device=self.device)
        node_padding_mask[n_nodes:] = 1

        current_node_index = self.env.find_index_from_coords(self.robot_position)
        current_index = torch.tensor([current_node_index]).to(self.device)

        # adjacency list of every node; 1 in `edge_mask` marks node pairs without an edge
        adjacency = [list(map(int, neighbours)) for neighbours in self.env.graph.values()]
        edge_mask = np.ones((n_nodes, n_nodes))
        for i, neighbours in enumerate(adjacency):
            edge_mask[i, neighbours] = 0
        edge_mask = torch.from_numpy(edge_mask).float().to(self.device)
        edge_mask = torch.nn.functional.pad(edge_mask, (0, n_pad, 0, n_pad), value=1)

        # candidate actions = neighbours of the current node, padded with 0
        edge = list(adjacency[current_node_index])[:self.k_size]
        edge += [0] * (self.k_size - len(edge))
        edge_inputs = torch.tensor(edge).to(self.device)
        edge_padding_mask = (edge_inputs == 0).to(torch.int64)

        return node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask

    def select_node(self, observations):
        node_inputs, edge_inputs, current_index, node_padding_mask, edge_padding_mask, edge_mask = observations
        with torch.no_grad():
            logp = self.policy_net(node_inputs.unsqueeze(0),
                                   edge_inputs.unsqueeze(0).unsqueeze(0),
                                   current_index.unsqueeze(0).unsqueeze(0),
                                   node_padding_mask.unsqueeze(0),
                                   edge_padding_mask.unsqueeze(0).unsqueeze(0),
                                   edge_mask.unsqueeze(0))
        if self.greedy:
            action_index = torch.argmax(logp, dim=1).long()
        else:
            action_index = torch.multinomial(logp.exp(), 1).long().squeeze(1)
        next_node_index = edge_inputs[action_index.item()].item()
        return self.env.node_coords[next_node_index], action_index

    # ----------------------------------------------------------- replay storage
    def save_observations(self, observations, offset=0):
        for i, obs in enumerate(observations):
            obs = copy.deepcopy(obs)
            self.episode_buffer[offset + i].append(obs.bool() if i >= 3 else obs)

    def save_transition(self, action_index, reward, done):
        self.episode_buffer[6].append(action_index.squeeze())
        self.episode_buffer[7].append(torch.tensor([reward], dtype=torch.float32, device=self.device))
        self.episode_buffer[8].append(torch.tensor([int(done)], dtype=torch.int64, device=self.device))

    # ------------------------------------------------------------------ episode
    def run_episode(self, store=True):
        done = False
        total_reward = 0
        history = []
        self.step_count = 0
        self.update_env_spectral_features()
        observations = self.get_observations()

        for i in range(MAX_EPISODE_STEP):
            self.step_count = i
            if store:
                self.save_observations(observations)
            next_position, action_index = self.select_node(observations)

            # the reward reads the spectral features of the graph the action was chosen on
            self.update_env_spectral_features()
            reward, done, self.robot_position, self.travel_dist = self.env.step(
                self.robot_position, next_position, self.travel_dist)
            total_reward += reward
            history.append((self.travel_dist, self.env.explored_rate))

            observations = self.get_observations()
            if store:
                self.save_transition(action_index, reward, done)
                self.save_observations(observations, offset=9)

            if self.save_image:
                self.update_env_spectral_features()
                self.env.plot_env(self.global_step, gifs_path, i, self.travel_dist)
            if done:
                break

        self.perf_metrics['travel_dist'] = self.travel_dist
        self.perf_metrics['explored_rate'] = self.env.explored_rate
        self.perf_metrics['success_rate'] = done
        self.perf_metrics['episode_reward'] = total_reward
        self.perf_metrics['episode_length'] = i + 1
        self.perf_metrics['history'] = history

        if self.save_image:
            self.make_gif()

    def make_gif(self):
        gif = os.path.join(gifs_path, '{}_explored_rate_{:.4g}.gif'.format(self.global_step, self.env.explored_rate))
        with imageio.get_writer(gif, mode='I', duration=200, loop=0) as writer:
            for frame in self.env.frame_files:
                writer.append_data(imageio.imread(frame))
        for frame in self.env.frame_files:
            os.remove(frame)
        self.perf_metrics['gif'] = gif
