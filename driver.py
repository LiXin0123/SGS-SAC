"""Train SGS-SAC: soft actor-critic on the 6D spectral graph observation."""

import os
import random

import numpy as np
import ray
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from model import PolicyNet, QNet
from parameter import *
from runner import RLRunner

PERF_METRICS = ['travel_dist', 'success_rate', 'explored_rate', 'episode_reward']
TAGS = ['Losses/Batch Reward', 'Losses/Value', 'Losses/Policy Loss', 'Losses/Q Value Loss', 'Losses/Entropy',
        'Losses/Policy Grad Norm', 'Losses/Q Value Grad Norm', 'Losses/Log Alpha', 'Losses/Alpha Loss',
        'Perf/Travel Distance', 'Perf/Success Rate', 'Perf/Explored Rate', 'Perf/Episode Reward']


def write_to_tensorboard(writer, training_data, episode):
    for tag, value in zip(TAGS, np.nanmean(np.array(training_data), axis=0)):
        writer.add_scalar(tag, value, episode)


def cpu_state(network):
    return {k: v.detach().cpu() for k, v in network.state_dict().items()}


def main():
    ray.init()
    os.makedirs(model_path, exist_ok=True)
    os.makedirs(gifs_path, exist_ok=True)
    writer = SummaryWriter(train_path)
    device = torch.device('cuda') if USE_GPU_GLOBAL else torch.device('cpu')

    # networks and optimisers
    policy_net = PolicyNet(INPUT_DIM, EMBEDDING_DIM).to(device)
    q_net1 = QNet(INPUT_DIM, EMBEDDING_DIM).to(device)
    q_net2 = QNet(INPUT_DIM, EMBEDDING_DIM).to(device)
    target_q_net1 = QNet(INPUT_DIM, EMBEDDING_DIM).to(device)
    target_q_net2 = QNet(INPUT_DIM, EMBEDDING_DIM).to(device)
    log_alpha = torch.tensor([INIT_LOG_ALPHA], device=device, requires_grad=True)

    policy_optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    q_net1_optimizer = optim.Adam(q_net1.parameters(), lr=LR)
    q_net2_optimizer = optim.Adam(q_net2.parameters(), lr=LR)
    log_alpha_optimizer = optim.Adam([log_alpha], lr=LR_ALPHA)
    entropy_target = ENTROPY_TARGET_RATIO * (-np.log(1.5 / K_SIZE))

    modules = {'policy_model': policy_net, 'q_net1_model': q_net1, 'q_net2_model': q_net2,
               'policy_optimizer': policy_optimizer, 'q_net1_optimizer': q_net1_optimizer,
               'q_net2_optimizer': q_net2_optimizer, 'log_alpha_optimizer': log_alpha_optimizer}
    curr_episode = 0
    if LOAD_MODEL:
        checkpoint = torch.load(f'{model_path}/checkpoint.pth', map_location=device)
        for name, module in modules.items():
            module.load_state_dict(checkpoint[name])
        with torch.no_grad():
            log_alpha.copy_(checkpoint['log_alpha'])
        curr_episode = checkpoint['episode']
        print('Resumed from episode', curr_episode)

    target_q_net1.load_state_dict(q_net1.state_dict())
    target_q_net2.load_state_dict(q_net2.state_dict())

    # data parallelism if several GPUs are available
    dp_policy, dp_q_net1, dp_q_net2, dp_target_q_net1, dp_target_q_net2 = \
        [nn.DataParallel(net) if torch.cuda.device_count() > 1 and USE_GPU_GLOBAL else net
         for net in (policy_net, q_net1, q_net2, target_q_net1, target_q_net2)]
    mse_loss = nn.MSELoss()

    # launch the first episode on every worker
    meta_agents = [RLRunner.remote(i) for i in range(NUM_META_AGENT)]
    weights = cpu_state(policy_net)
    job_list = []
    for agent in meta_agents:
        curr_episode += 1
        job_list.append(agent.job.remote(weights, curr_episode))

    buffer = [[] for _ in range(15)]
    perf_metrics = {name: [] for name in PERF_METRICS}
    training_data = []

    try:
        while True:
            done_id, job_list = ray.wait(job_list)
            episode_buffer, metrics, info = ray.get(done_id)[0]
            for i in range(len(buffer)):
                buffer[i] += episode_buffer[i]
            for name in PERF_METRICS:
                perf_metrics[name].append(float(metrics[name]))
            print('Episode {}: explored {:.3f}, distance {:.0f}, steps {}'.format(
                info['episode_number'], metrics['explored_rate'], metrics['travel_dist'], metrics['episode_length']), flush=True)

            curr_episode += 1
            job_list.append(meta_agents[info['id']].job.remote(weights, curr_episode))

            if len(buffer[0]) < MINIMUM_BUFFER_SIZE:
                continue
            for i in range(len(buffer)):
                buffer[i] = buffer[i][-REPLAY_SIZE:]

            for _ in range(UPDATES_PER_EPISODE):
                sample = random.sample(range(len(buffer[0])), BATCH_SIZE)
                batch = [torch.stack([column[i] for i in sample]).to(device) for column in buffer]
                obs, action, reward, done, next_obs = batch[:6], batch[6], batch[7], batch[8], batch[9:]
                action = action.long().unsqueeze(1)

                # policy
                with torch.no_grad():
                    q_values = torch.min(dp_q_net1(*obs)[0], dp_q_net2(*obs)[0])
                logp = dp_policy(*obs)
                policy_loss = torch.sum(
                    logp.exp().unsqueeze(2) * (log_alpha.exp().detach() * logp.unsqueeze(2) - q_values), dim=1).mean()
                policy_optimizer.zero_grad()
                policy_loss.backward()
                policy_grad_norm = nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=10.0)
                policy_optimizer.step()

                # critics
                with torch.no_grad():
                    next_logp = dp_policy(*next_obs)
                    next_q = torch.min(dp_target_q_net1(*next_obs)[0], dp_target_q_net2(*next_obs)[0]).squeeze(-1)
                    value_prime = torch.sum(next_logp.exp() * (next_q - log_alpha.exp() * next_logp),
                                            dim=1, keepdim=True)
                    target_q = reward + GAMMA * (1 - done) * value_prime

                q1_loss = mse_loss(torch.gather(dp_q_net1(*obs)[0].squeeze(-1), 1, action), target_q)
                q_net1_optimizer.zero_grad()
                q1_loss.backward()
                nn.utils.clip_grad_norm_(q_net1.parameters(), max_norm=10.0)
                q_net1_optimizer.step()

                q2_loss = mse_loss(torch.gather(dp_q_net2(*obs)[0].squeeze(-1), 1, action), target_q)
                q_net2_optimizer.zero_grad()
                q2_loss.backward()
                q_grad_norm = nn.utils.clip_grad_norm_(q_net2.parameters(), max_norm=10.0)
                q_net2_optimizer.step()

                # temperature
                entropy = (logp * logp.exp()).sum(dim=-1)
                alpha_loss = -(log_alpha * (entropy.detach() + entropy_target)).mean()
                log_alpha_optimizer.zero_grad()
                alpha_loss.backward()
                log_alpha_optimizer.step()

            # the target networks are refreshed after every round of updates
            target_q_net1.load_state_dict(q_net1.state_dict())
            target_q_net2.load_state_dict(q_net2.state_dict())
            weights = cpu_state(policy_net)

            training_data.append([reward.mean().item(), value_prime.mean().item(), policy_loss.item(), q1_loss.item(),
                                  entropy.mean().item(), policy_grad_norm.item(), q_grad_norm.item(),
                                  log_alpha.item(), alpha_loss.item(),
                                  *[np.nanmean(perf_metrics[name]) for name in PERF_METRICS]])
            if len(training_data) >= SUMMARY_WINDOW:
                write_to_tensorboard(writer, training_data, curr_episode)
                training_data = []
                perf_metrics = {name: [] for name in PERF_METRICS}

            if curr_episode % MODEL_SAVE_GAP == 0:
                checkpoint = {name: module.state_dict() for name, module in modules.items()}
                checkpoint.update({'log_alpha': log_alpha.detach().cpu(), 'episode': curr_episode})
                torch.save(checkpoint, f'{model_path}/checkpoint.pth')
                torch.save(checkpoint, f'{model_path}/checkpoint_ep{curr_episode}.pth')
                print('Saved model at episode', curr_episode, flush=True)

    except KeyboardInterrupt:
        print('Interrupted, stopping the workers')
        for agent in meta_agents:
            ray.kill(agent)


if __name__ == '__main__':
    main()
