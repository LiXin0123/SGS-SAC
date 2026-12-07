"""Evaluate a trained policy on the test maps.

    python test_driver.py                       # 200 maps x 2 runs, as in the paper
    python test_driver.py --num_maps 10 --num_runs 1 --save_gif
"""

import argparse
import csv
import json
import os
import random

import numpy as np
import ray
import torch

from model import PolicyNet
from parameter import *
from worker import Worker


@ray.remote(num_cpus=1)
class TestRunner:
    def __init__(self, weights, use_gpu):
        torch.set_num_threads(1)
        self.device = torch.device('cuda') if use_gpu else torch.device('cpu')
        self.policy = PolicyNet(INPUT_DIM, EMBEDDING_DIM).to(self.device)
        self.policy.load_state_dict(weights)
        self.policy.eval()

    def run(self, map_index, run, seed, save_gif):
        # node sampling is random: the seed makes an episode independent of the scheduling
        seed = seed + 10000 * run + map_index
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        worker = Worker(0, self.policy, map_index, device=self.device, greedy=True, save_image=save_gif, test=True)
        worker.run_episode(store=False)
        m = worker.perf_metrics
        return {'map_index': map_index, 'map': worker.env.map_name, 'run': run,
                'explored_rate': float(m['explored_rate']), 'travel_dist': float(m['travel_dist']),
                'steps': m['episode_length'], 'gif': m.get('gif', '')}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', default='model/sgs_sac/policy.pth')
    parser.add_argument('--num_maps', type=int, default=200)
    parser.add_argument('--num_runs', type=int, default=2, help='runs per map')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gpu', action='store_true', help='run the policy on the GPU')
    parser.add_argument('--save_gif', action='store_true', help=f'write one GIF per episode to {gifs_path}')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()

    weights = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['policy_model']
    ray.init(num_cpus=args.num_workers, num_gpus=1 if args.gpu else 0)
    runners = [TestRunner.options(num_gpus=1 / args.num_workers if args.gpu else 0).remote(weights, args.gpu)
               for _ in range(args.num_workers)]

    todo = [(m, r) for r in range(args.num_runs) for m in range(args.num_maps)]
    total = len(todo)
    running, rows = {}, []
    for runner in runners:
        if todo:
            running[runner.run.remote(*todo.pop(0), args.seed, args.save_gif)] = runner
    while running:
        done, _ = ray.wait(list(running))
        runner = running.pop(done[0])
        row = ray.get(done[0])
        rows.append(row)
        print('[{}/{}] map {:3d} run {}: explored {:.1%}, distance {:.0f}, steps {}'.format(
            len(rows), total, row['map_index'], row['run'], row['explored_rate'], row['travel_dist'], row['steps']),
            flush=True)
        if todo:
            running[runner.run.remote(*todo.pop(0), args.seed, args.save_gif)] = runner

    rows.sort(key=lambda r: (r['run'], r['map_index']))
    rate = np.array([r['explored_rate'] for r in rows])
    summary = {'episodes': len(rows), 'explored_rate_mean': rate.mean(), 'explored_rate_std': rate.std(),
               'travel_dist_mean': np.mean([r['travel_dist'] for r in rows]),
               'steps_mean': np.mean([r['steps'] for r in rows])}
    summary = {k: float(v) if k != 'episodes' else v for k, v in summary.items()}

    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, 'episodes.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(args.output, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('\nExploration rate: {:.1%} +/- {:.1%}  ({} episodes)'.format(rate.mean(), rate.std(), len(rows)))
    print('Travel distance:  {:.0f} cells'.format(summary['travel_dist_mean']))


if __name__ == '__main__':
    main()
