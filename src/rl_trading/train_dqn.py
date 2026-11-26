"""Double DQN training loop on gym-trading-env (structure of the course's TD3 train_agent).

Uses the same environment options as PPO (features, normalisation, reward scaling, trade penalty,
observation noise) so that both algorithms are compared on identical problems.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from functools import partial

import numpy as np
import pandas as pd

from .agents.dqn import DoubleDQNAgent
from .env import POSITIONS, make_env, set_global_seed
from .features import FeatureScaler
from .train_ppo import _greedy_metrics, scaled_log_return_reward


@dataclass
class DQNConfig:
    name: str = "dqn_baseline"
    algo: str = "dqn"
    # --- training budget
    total_timesteps: int = 500_000
    log_every: int = 2048              # steps between two logged rows (same grid as PPO)
    # --- DQN hyperparameters (course TD3 defaults)
    lr: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 64
    target_update_freq: int = 250
    replay_buffer_size: int = 50_000
    hidden_size: int = 64
    learning_starts: int = 1_000       # random steps collected before the first update
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay_fraction: float = 0.5  # epsilon reaches epsilon_min after this fraction of training
    # --- environment / state / reward (same options as PPOConfig)
    positions: list = field(default_factory=lambda: list(POSITIONS))
    max_episode_duration: int | str = "max"
    windows: int | None = None
    feature_set: str = "base"
    n_lags: int = 0
    normalize: bool = False
    reward_scale: float = 1.0
    trade_penalty: float = 0.0
    obs_noise: float = 0.0
    # --- logging
    eval_every_updates: int = 10       # in units of log_every blocks

    def env_kwargs(self) -> dict:
        return dict(positions=self.positions, max_episode_duration=self.max_episode_duration,
                    windows=self.windows,
                    reward_function=partial(scaled_log_return_reward, scale=self.reward_scale,
                                            trade_penalty=self.trade_penalty))

    def to_dict(self) -> dict:
        return asdict(self)


def train_dqn(train_df: pd.DataFrame, val_df: pd.DataFrame | None, cfg: DQNConfig, seed: int = 0,
              verbose: bool = True):
    """Train a Double DQN agent; track greedy performance on train and `val_df`.
    Returns (agent, history) with one row per `log_every` steps."""
    set_global_seed(seed)
    scaler = None
    if cfg.normalize:
        scaler = FeatureScaler().fit(train_df)
        train_df = scaler.transform(train_df)
        val_df = scaler.transform(val_df) if val_df is not None else None
    env = make_env(train_df, **cfg.env_kwargs())
    state, _ = env.reset(seed=seed)
    n_obs = int(np.prod(env.observation_space.shape))
    agent = DoubleDQNAgent(state_size=n_obs, n_actions=len(cfg.positions), lr=cfg.lr, gamma=cfg.gamma,
                           batch_size=cfg.batch_size, target_update_freq=cfg.target_update_freq,
                           replay_buffer_size=cfg.replay_buffer_size, hidden_size=cfg.hidden_size, seed=seed)
    agent.scaler = scaler

    noise_mask = np.ones(n_obs, dtype=np.float32)
    noise_mask[-2:] = 0.0  # never perturb the two dynamic position features
    rng = np.random.default_rng(seed + 10_000)

    def perturb(obs):
        if cfg.obs_noise <= 0:
            return obs
        return obs + cfg.obs_noise * noise_mask * rng.standard_normal(n_obs).astype(np.float32)

    decay_steps = max(1, int(cfg.epsilon_decay_fraction * cfg.total_timesteps))
    history, block_stats, block_rewards, block_actions = [], [], [], []
    n_blocks, t0 = 0, time.time()
    state = perturb(state)
    for step in range(1, cfg.total_timesteps + 1):
        agent.epsilon = max(cfg.epsilon_min, cfg.epsilon_start - (cfg.epsilon_start - cfg.epsilon_min) * step / decay_steps)
        action = agent.choose_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        next_state = perturb(next_state)
        # As in the course: only a true termination (bankruptcy) stops bootstrapping.
        agent.store_experience(state, action, reward, next_state, done=terminated)
        if step >= cfg.learning_starts:
            stats = agent.train_step()
            if stats is not None:
                block_stats.append(stats)
        block_rewards.append(reward)
        block_actions.append(action)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()
            state = perturb(state)

        if step % cfg.log_every == 0 or step == cfg.total_timesteps:
            n_blocks += 1
            row = {"update": n_blocks, "timesteps": step, "epsilon": agent.epsilon,
                   "rollout_mean_reward": float(np.mean(block_rewards))}
            if block_stats:
                row.update({k: float(np.mean([s[k] for s in block_stats])) for k in block_stats[0]})
            counts = np.bincount(block_actions, minlength=len(cfg.positions)) / len(block_actions)
            row.update({f"rollout_share_pos_{p}": c for p, c in zip(cfg.positions, counts)})
            block_stats, block_rewards, block_actions = [], [], []
            if n_blocks % cfg.eval_every_updates == 0 or step == cfg.total_timesteps:
                row.update(_greedy_metrics(agent, train_df, cfg, "train"))
                if val_df is not None:
                    row.update(_greedy_metrics(agent, val_df, cfg, "val"))
                    if verbose:
                        print(f"[{cfg.name} seed={seed}] {step:>8,} steps | {time.time() - t0:6.0f}s | "
                              f"eps {agent.epsilon:.2f} | train ret {row['train_portfolio_return']:+.2%} | "
                              f"val ret {row['val_portfolio_return']:+.2%} (market {row['val_market_return']:+.2%}) | "
                              f"val trades {row['val_n_position_changes']}")
            history.append(row)

    history = pd.DataFrame(history)
    history.attrs["train_seconds"] = time.time() - t0
    return agent, history
