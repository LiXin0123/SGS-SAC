import ray
import torch

from model import PolicyNet
from parameter import *
from worker import Worker


class Runner:
    """Holds a local copy of the policy and runs training episodes."""

    def __init__(self, meta_agent_id):
        self.meta_agent_id = meta_agent_id
        self.device = torch.device('cuda') if USE_GPU else torch.device('cpu')
        self.local_network = PolicyNet(INPUT_DIM, EMBEDDING_DIM).to(self.device)

    def job(self, policy_weights, episode_number):
        self.local_network.load_state_dict(policy_weights)
        worker = Worker(self.meta_agent_id, self.local_network, episode_number, device=self.device,
                        save_image=episode_number % SAVE_IMG_GAP == 0, greedy=False)
        worker.run_episode()
        info = {'id': self.meta_agent_id, 'episode_number': episode_number}
        return worker.episode_buffer, worker.perf_metrics, info


@ray.remote(num_cpus=1, num_gpus=0.8 / NUM_META_AGENT if USE_GPU else 0)
class RLRunner(Runner):
    def __init__(self, meta_agent_id):
        torch.set_num_threads(1)
        super().__init__(meta_agent_id)
