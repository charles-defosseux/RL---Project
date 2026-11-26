"""PPO agent (clipped surrogate objective + GAE + entropy bonus), following the course's TD6.

Design choices taken from the course implementation:
- shared actor-critic MLP with Tanh activations, softmax policy head and scalar value head;
- no separate old-policy network: the behaviour policy's log-probabilities are stored during the
  rollout and used in the importance ratio r_t = exp(log pi(a|s) - log pi_old(a|s));
- several epochs of shuffled mini-batches per rollout, advantage normalisation,
  loss = actor_loss + 0.5 * critic_loss - entropy_beta * entropy, gradient-norm clipping at 0.5.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class ActorCriticNetwork(nn.Module):
    def __init__(self, state_size: int, n_actions: int, hidden_size: int = 128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, n_actions)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, x):
        features = self.shared(x)
        action_probs = torch.softmax(self.actor(features), dim=-1)
        state_value = self.critic(features)
        return action_probs, state_value


class PPOAgent:
    def __init__(self, state_size: int, n_actions: int, lr: float = 3e-4, gamma: float = 0.99,
                 gae_lambda: float = 0.95, entropy_beta: float = 0.01, clip_epsilon: float = 0.2,
                 ppo_epochs: int = 10, batch_size: int = 64, hidden_size: int = 128,
                 value_coef: float = 0.5, max_grad_norm: float = 0.5, device: str = "cpu"):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_beta = entropy_beta
        self.clip_epsilon = clip_epsilon
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.state_size = state_size
        self.n_actions = n_actions
        # A tiny MLP with batch size 1 at acting time runs faster on CPU than on MPS/GPU.
        self.device = torch.device(device)
        self.network = ActorCriticNetwork(state_size, n_actions, hidden_size).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.reset_memory()

    # ------------------------------------------------------------------ rollout memory
    def reset_memory(self):
        self.states, self.actions, self.rewards = [], [], []
        self.values, self.dones, self.log_probs = [], [], []

    def store(self, state, action, reward, value, done, log_prob):
        """Store a transition; `done` marks termination OR truncation (GAE stops there).
        The training loop adds the bootstrap value to truncated rewards."""
        self.states.append(np.asarray(state, dtype=np.float32).reshape(-1))
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.log_probs.append(log_prob)

    # ------------------------------------------------------------------ acting
    def _tensor(self, state):
        return torch.as_tensor(np.asarray(state, dtype=np.float32).reshape(1, -1), device=self.device)

    def choose_action(self, state):
        """Sample from the current policy; also return V(s) and log pi(a|s) for the PPO ratio."""
        with torch.no_grad():
            probs, value = self.network(self._tensor(state))
        dist = torch.distributions.Categorical(probs=probs)
        action = dist.sample()
        return action.item(), value.item(), dist.log_prob(action).item()

    def value(self, state) -> float:
        with torch.no_grad():
            return self.network(self._tensor(state))[1].item()

    def choose_action_eval(self, state):
        """Greedy action (most probable position), used by the official evaluate_agent."""
        with torch.no_grad():
            probs, _ = self.network(self._tensor(state))
        return int(torch.argmax(probs, dim=-1).item())

    # ------------------------------------------------------------------ learning
    def compute_gae(self, next_value: float):
        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array(self.values + [next_value], dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)
        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            delta = rewards[t] + self.gamma * values[t + 1] * (1.0 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1.0 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + values[:-1]
        return returns, advantages

    def update(self, next_value: float) -> dict:
        """One PPO update on the stored rollout; returns diagnostics averaged over mini-batches."""
        if not self.states:
            return {}
        returns, advantages = self.compute_gae(next_value)
        dev = self.device
        states = torch.as_tensor(np.array(self.states), dtype=torch.float32, device=dev)
        actions = torch.as_tensor(np.array(self.actions), dtype=torch.int64, device=dev)
        returns = torch.as_tensor(returns, dtype=torch.float32, device=dev)
        advantages = torch.as_tensor(advantages, dtype=torch.float32, device=dev)
        old_log_probs = torch.as_tensor(np.array(self.log_probs), dtype=torch.float32, device=dev)
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        stats = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_fraction": 0.0}
        n_updates = 0
        n = len(states)
        for _ in range(self.ppo_epochs):
            indices = torch.randperm(n, device=dev)
            for start in range(0, n, self.batch_size):
                idx = indices[start:start + self.batch_size]
                action_probs, values = self.network(states[idx])
                dist = torch.distributions.Categorical(probs=action_probs)
                log_probs = dist.log_prob(actions[idx])
                entropy = dist.entropy().mean()

                log_ratio = log_probs - old_log_probs[idx]
                ratio = torch.exp(log_ratio)
                surr1 = ratio * advantages[idx]
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages[idx]
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(values.squeeze(-1), returns[idx])
                loss = actor_loss + self.value_coef * critic_loss - self.entropy_beta * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    stats["actor_loss"] += actor_loss.item()
                    stats["critic_loss"] += critic_loss.item()
                    stats["entropy"] += entropy.item()
                    stats["approx_kl"] += ((ratio - 1) - log_ratio).mean().item()
                    stats["clip_fraction"] += ((ratio - 1).abs() > self.clip_epsilon).float().mean().item()
                n_updates += 1

        self.reset_memory()
        return {k: v / n_updates for k, v in stats.items()}

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        torch.save(self.network.state_dict(), path)

    def load(self, path):
        self.network.load_state_dict(torch.load(path, map_location=self.device))
