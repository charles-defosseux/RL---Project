"""PPO training loop on gym-trading-env (structure of the course's TD6 train_agent)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from functools import partial

import numpy as np
import pandas as pd
import torch

from .agents.ppo import PPOAgent
from .env import POSITIONS, make_env, set_global_seed
from .evaluation import episode_metrics, run_episode
from .features import FeatureScaler


def scaled_log_return_reward(history, scale: float = 1.0):
    """Default reward of the environment (log return of the portfolio), multiplied by `scale`."""
    return scale * np.log(history["portfolio_valuation", -1] / history["portfolio_valuation", -2])


@dataclass
class PPOConfig:
    name: str = "ppo_baseline"
    # --- training budget
    total_timesteps: int = 500_000
    update_freq: int = 2048            # rollout length between two PPO updates
    # --- PPO hyperparameters (course TD6 defaults)
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_beta: float = 0.01
    clip_epsilon: float = 0.2
    ppo_epochs: int = 10
    batch_size: int = 64
    hidden_size: int = 128
    # --- environment
    positions: list = field(default_factory=lambda: list(POSITIONS))
    max_episode_duration: int | str = "max"   # "max" = one episode runs over the whole train period
    windows: int | None = None                # None = observation is the current candle only
    # --- state (observation)
    feature_set: str = "base"                 # see features.FEATURE_SETS
    n_lags: int = 0                           # number of past hourly returns added as features
    normalize: bool = False                   # z-score features with train-period statistics
    # --- reward
    reward_scale: float = 1.0                 # training reward = reward_scale * log portfolio return
    # --- logging
    eval_every_updates: int = 10

    def env_kwargs(self) -> dict:
        """Training environment settings (evaluation environments always use the default reward)."""
        return dict(positions=self.positions, max_episode_duration=self.max_episode_duration,
                    windows=self.windows,
                    reward_function=partial(scaled_log_return_reward, scale=self.reward_scale))

    def to_dict(self) -> dict:
        return asdict(self)


def _greedy_metrics(agent, df, cfg: PPOConfig, prefix: str) -> dict:
    """Greedy policy over the whole period (always from the first candle)."""
    env = make_env(df, positions=cfg.positions, windows=cfg.windows)
    m = episode_metrics(run_episode(agent, env), cfg.positions)
    return {f"{prefix}_{k}": v for k, v in m.items()}


def train_ppo(train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: PPOConfig, seed: int = 0,
              verbose: bool = True):
    """Train a PPO agent on `train_df`; track greedy performance on train and `val_df`.

    Returns (agent, history) where history has one row per PPO update.
    """
    set_global_seed(seed)
    scaler = None
    if cfg.normalize:
        scaler = FeatureScaler().fit(train_df)
        train_df, val_df = scaler.transform(train_df), scaler.transform(val_df)
    env = make_env(train_df, **cfg.env_kwargs())
    state, _ = env.reset(seed=seed)
    agent = PPOAgent(state_size=int(np.prod(env.observation_space.shape)), n_actions=len(cfg.positions),
                     lr=cfg.lr, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, entropy_beta=cfg.entropy_beta,
                     clip_epsilon=cfg.clip_epsilon, ppo_epochs=cfg.ppo_epochs, batch_size=cfg.batch_size,
                     hidden_size=cfg.hidden_size)
    agent.scaler = scaler  # needed to transform evaluation data the same way

    history, ep_rewards, ep_reward = [], [], 0.0
    rollout_rewards, rollout_actions = [], []
    n_updates, t0 = 0, time.time()
    for step in range(1, cfg.total_timesteps + 1):
        action, value, log_prob = agent.choose_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Bootstrap a truncation (end of data / max duration) from its final observation,
        # then stop GAE at the episode boundary (same handling as the course TD6).
        stored_reward = reward
        if truncated and not terminated:
            stored_reward += agent.gamma * agent.value(next_state)
        agent.store(state, action, stored_reward, value, done, log_prob)
        ep_reward += reward
        rollout_rewards.append(reward)
        rollout_actions.append(action)
        state = next_state
        if done:
            ep_rewards.append(ep_reward)
            ep_reward = 0.0
            state, _ = env.reset()

        if step % cfg.update_freq == 0 or step == cfg.total_timesteps:
            next_value = 0.0 if done else agent.value(state)
            row = {"update": n_updates + 1, "timesteps": step, **agent.update(next_value),
                   "rollout_mean_reward": float(np.mean(rollout_rewards)),
                   "episodes_done": len(ep_rewards)}
            counts = np.bincount(rollout_actions, minlength=len(cfg.positions)) / len(rollout_actions)
            row.update({f"rollout_share_pos_{p}": c for p, c in zip(cfg.positions, counts)})
            rollout_rewards, rollout_actions = [], []
            n_updates += 1
            if n_updates % cfg.eval_every_updates == 0 or step == cfg.total_timesteps:
                row.update(_greedy_metrics(agent, train_df, cfg, "train"))
                row.update(_greedy_metrics(agent, val_df, cfg, "val"))
                if verbose:
                    print(f"[{cfg.name} seed={seed}] {step:>8,} steps | {time.time() - t0:6.0f}s | "
                          f"entropy {row['entropy']:.3f} | train ret {row['train_portfolio_return']:+.2%} | "
                          f"val ret {row['val_portfolio_return']:+.2%} (market {row['val_market_return']:+.2%}) | "
                          f"val trades {row['val_n_position_changes']}")
            history.append(row)

    history = pd.DataFrame(history)
    history.attrs["train_seconds"] = time.time() - t0
    return agent, history
