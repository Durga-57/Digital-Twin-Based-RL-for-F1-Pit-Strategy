"""Double + dueling recurrent Q network, with prioritized full-episode replay.

Episodes start at reset, so LSTM context is reconstructed without stale hidden
states or artificial sequence boundaries. Padding never enters losses/priorities.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


@dataclass
class AgentConfig:
    features: int
    hidden: int = 64
    gamma: float = 1.
    learning_rate: float = .0005
    batch_size: int = 8
    capacity: int = 500
    alpha: float = .6
    target_interval: int = 50
    n_step: int = 1


def recurrent_targets(rewards, dones, state_values, lengths, gamma, n_step):
    """N-step returns with terminal/padding boundaries and exact recurrent state.

    state_values contains values for all T+1 states. Uncorrected n-step replay
    is an empirical off-policy approximation, not a policy-invariance theorem.
    """
    if n_step < 1:
        raise ValueError('n_step must be positive')
    batch, width = rewards.shape
    time = torch.arange(width, device=rewards.device)[None, :].expand(batch, -1)
    alive = time < lengths[:, None]
    targets = torch.zeros_like(rewards)
    steps = torch.zeros_like(time)
    for offset in range(n_step):
        index = time + offset
        active = alive & (index < lengths[:, None])
        safe = index.clamp(max=width-1)
        targets += gamma**offset * rewards.gather(1, safe) * active
        steps += active.long()
        alive = active & ~dones.gather(1, safe)
    bootstrap = (time + steps).clamp(max=width)
    targets += gamma**steps * alive * state_values.gather(1, bootstrap)
    return targets


class D3RQN(nn.Module):
    def __init__(self, features, hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(features, hidden), nn.ReLU())
        self.memory = nn.LSTM(hidden, hidden, batch_first=True)
        self.value = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.advantage = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 4))

    def forward(self, x, hidden=None):
        z, hidden = self.memory(self.encoder(x), hidden)
        advantage = self.advantage(z)
        return self.value(z)+advantage-advantage.mean(dim=-1, keepdim=True), hidden


class EpisodeReplay:
    def __init__(self, capacity, alpha=.6, seed=0):
        self.capacity, self.alpha = capacity, alpha
        self.episodes, self.priorities = [], []
        self.rng = np.random.default_rng(seed)

    def add(self, episode):
        if len(episode['obs']) != len(episode['actions'])+1:
            raise ValueError('Replay requires a terminal next observation')
        self.episodes.append(copy.deepcopy(episode))
        self.priorities.append(max(self.priorities, default=1.))
        if len(self.episodes)>self.capacity:
            self.episodes.pop(0)
            self.priorities.pop(0)

    def sample(self, size, beta):
        probabilities = np.array(self.priorities)**self.alpha
        probabilities /= probabilities.sum()
        indices = self.rng.choice(len(self.episodes), size, p=probabilities, replace=True)
        weights = (len(self.episodes)*probabilities[indices])**(-beta)
        # Normalize against the largest possible importance weight, not this batch.
        weights /= (len(self.episodes)*probabilities.min())**(-beta)
        return indices, [self.episodes[i] for i in indices], weights


class Learner:
    def __init__(self, config, seed=0):
        if config.n_step < 1:
            raise ValueError('n_step must be positive')
        self.config = config
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.online = D3RQN(config.features, config.hidden)
        self.target = copy.deepcopy(self.online).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        self.replay = EpisodeReplay(config.capacity, config.alpha, seed)
        self.updates = 0

    @torch.no_grad()
    def action(self, observation, mask, hidden=None, epsilon=0.):
        q, hidden = self.online(torch.as_tensor(observation).float()[None,None], hidden)
        q = q[0,0].numpy()
        legal = np.flatnonzero(mask)
        if self.rng.random()<epsilon:
            # Sparse-event exploration: uniform lap-wise actions exhaust inventory
            # in the opening laps. This prior is identical across ablation arms.
            probabilities=np.array([.92 if a==0 else .08/max(1,len(legal)-int(0 in legal)) for a in legal])
            probabilities/=probabilities.sum()
            action=int(self.rng.choice(legal,p=probabilities))
        else:
            action=int(np.argmax(np.where(mask,q,-np.inf)))
        return action, hidden, q

    def update(self, beta=.4):
        c = self.config
        if len(self.replay.episodes)<c.batch_size:
            return None
        indices, episodes, weights = self.replay.sample(c.batch_size, beta)
        observations = pad_sequence([torch.tensor(np.array(e['obs']), dtype=torch.float32) for e in episodes], batch_first=True)
        length = observations.shape[1]-1
        def padded(key, dtype, fill=0):
            return pad_sequence([torch.as_tensor(np.array(e[key]), dtype=dtype) for e in episodes], batch_first=True, padding_value=fill)
        actions = padded('actions', torch.long)
        rewards = padded('rewards', torch.float32)
        dones = padded('dones', torch.bool, True)
        masks = padded('masks', torch.bool, True)
        lengths = torch.tensor([len(e['actions']) for e in episodes])
        valid = torch.arange(length)[None,:] < lengths[:,None]
        q, _ = self.online(observations)
        selected = q[:,:-1].gather(2,actions[:,:,None]).squeeze(-1)
        with torch.no_grad():
            target_q, _ = self.target(observations)
            # Double DQN: online selection, target evaluation; same recurrent history.
            next_actions = q.detach().masked_fill(~masks, -1e9).argmax(-1)
            state_values = target_q.gather(2,next_actions[:,:,None]).squeeze(-1)
            targets = recurrent_targets(rewards, dones, state_values, lengths, c.gamma, c.n_step)
        td = targets-selected
        loss_per_step = nn.functional.smooth_l1_loss(selected, targets, reduction='none')
        episode_loss = (loss_per_step*valid).sum(1)/valid.sum(1)
        loss = (episode_loss*torch.tensor(weights, dtype=torch.float32)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.)
        self.optimizer.step()
        errors = td.detach().abs()
        # Duplicate sampled episodes receive the maximum priority from this update.
        priorities = {}
        for row, index in enumerate(indices):
            e = errors[row][valid[row]]
            value = float(.9*e.max()+.1*e.mean())+1e-5
            priorities[index] = max(priorities.get(index,0.), value)
        for index, value in priorities.items():
            self.replay.priorities[index] = value
        self.updates += 1
        if self.updates % c.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach())

    def save(self, path, metadata):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(config=asdict(self.config), weights=self.online.state_dict(), metadata=metadata), path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        agent = cls(AgentConfig(**saved['config']))
        agent.online.load_state_dict(saved['weights'])
        agent.target.load_state_dict(saved['weights'])
        agent.online.eval()
        return agent, saved['metadata']
