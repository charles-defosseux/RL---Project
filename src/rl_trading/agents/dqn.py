"""Double DQN agent, following the course's TD3 (DQN with experience replay + target network,
and the DDQN target of the bonus part).

Course design kept: 2-hidden-layer ReLU MLP, Adam, MSE loss, epsilon-greedy exploration,
uniform replay buffer, hard target-network copy every `target_update_freq` updates, and the
Double DQN target  y = r + gamma * Q_target(s', argmax_a Q_online(s', a)).
Adaptations for this environment:
- epsilon decays linearly per environment step (episodes are ~25,000 steps long here, so the
  course's per-episode decay would barely move);
- the replay buffer is a numpy ring buffer (the TD's random.sample(list(deque)) copies the whole
  buffer at every step, too slow for 10^5-10^6 steps; sampling is still uniform).
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class DQNetwork(nn.Module):
    def __init__(self, state_size: int, n_actions: int, hidden_size: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, n_actions)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class ReplayBuffer:
    def __init__(self, capacity: int, state_size: int, rng: np.random.Generator):
        self.capacity, self.size, self.pos, self.rng = capacity, 0, 0, rng
        self.states = np.zeros((capacity, state_size), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        i = self.pos
        self.states[i], self.actions[i], self.rewards[i] = state, action, reward
        self.next_states[i], self.dones[i] = next_state, done
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (self.states[idx], self.actions[idx], self.rewards[idx], self.next_states[idx], self.dones[idx])

    def __len__(self):
        return self.size


class DoubleDQNAgent:
    def __init__(self, state_size: int, n_actions: int, lr: float = 1e-4, gamma: float = 0.99,
                 batch_size: int = 64, target_update_freq: int = 250, replay_buffer_size: int = 50_000,
                 hidden_size: int = 64, seed: int = 0, device: str = "cpu"):
        self.gamma, self.batch_size, self.target_update_freq = gamma, batch_size, target_update_freq
        self.state_size, self.n_actions = state_size, n_actions
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.epsilon = 1.0
        self.q_network = DQNetwork(state_size, n_actions, hidden_size).to(self.device)
        self.target_q_network = deepcopy(self.q_network).to(self.device).eval()
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.replay_buffer = ReplayBuffer(replay_buffer_size, state_size, self.rng)
        self.step_count = 0
        self.scaler = None

    def _tensor(self, state):
        return torch.as_tensor(np.asarray(state, dtype=np.float32).reshape(1, -1), device=self.device)

    def choose_action(self, state):
        """Epsilon-greedy action (training)."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.choose_action_eval(state)

    def choose_action_eval(self, state):
        """Greedy action (used by the official evaluate_agent)."""
        with torch.no_grad():
            return int(torch.argmax(self.q_network(self._tensor(state))).item())

    def store_experience(self, state, action, reward, next_state, done):
        self.replay_buffer.add(np.asarray(state, dtype=np.float32).reshape(-1), action, reward,
                               np.asarray(next_state, dtype=np.float32).reshape(-1), done)

    def train_step(self):
        """One Double DQN update from the replay buffer; returns diagnostics or None."""
        if len(self.replay_buffer) < self.batch_size:
            return None
        s, a, r, s2, d = (torch.as_tensor(x, device=self.device) for x in self.replay_buffer.sample(self.batch_size))
        current_q = self.q_network(s).gather(1, a.unsqueeze(1)).squeeze(-1)
        with torch.no_grad():
            next_actions = torch.argmax(self.q_network(s2), dim=1, keepdim=True)         # select: online
            next_q = self.target_q_network(s2).gather(1, next_actions).squeeze(-1)       # evaluate: target
            target_q = r + (1.0 - d) * self.gamma * next_q
        loss = self.criterion(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_q_network.load_state_dict(self.q_network.state_dict())
        return {"loss": loss.item(), "mean_q": current_q.mean().item()}

    def save(self, path):
        torch.save(self.q_network.state_dict(), path)

    def load(self, path):
        self.q_network.load_state_dict(torch.load(path, map_location=self.device))
        self.target_q_network.load_state_dict(self.q_network.state_dict())
