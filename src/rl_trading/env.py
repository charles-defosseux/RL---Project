"""Construction of gym-trading-env environments with the project's default settings."""

from __future__ import annotations

import random
import warnings

import gymnasium as gym
import numpy as np
import pandas as pd

import gym_trading_env  # noqa: F401  (registers "TradingEnv")
import gym_trading_env.environments  # noqa: F401  (imported eagerly so the fix below applies)

# gym_trading_env.environments calls warnings.filterwarnings("error") when it is first imported
# (lazily, at the first gym.make("TradingEnv") otherwise), which turns *every*
# warning in the process (pandas, torch, ...) into an exception. Remove exactly that rule to
# restore Python's normal warning behaviour (other filters are left untouched).
warnings.filters[:] = [f for f in warnings.filters
                       if not (f[0] == "error" and f[1] is None and f[2] is Warning and f[3] is None)]
warnings._filters_mutated()  # invalidate the warnings cache after editing the filter list

# Default action set from the instructions: short, out, half long, long, 2x leveraged long.
POSITIONS = [-1, 0, 0.5, 1, 2]
TRADING_FEES = 0.01 / 100          # 0.01 % per buy/sell (Binance)
BORROW_INTEREST_RATE = 0.0003 / 100  # 0.0003 % per hourly step


def prepare_env_data(frame: pd.DataFrame) -> pd.DataFrame:
    """TradingEnv stores dates without timezone; keep UTC clock times (from the instructions)."""
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None)
    if "date_close" in frame.columns:
        frame["date_close"] = pd.to_datetime(frame["date_close"], utc=True).dt.tz_localize(None)
    return frame


def make_env(df: pd.DataFrame, positions=POSITIONS, trading_fees=TRADING_FEES,
             borrow_interest_rate=BORROW_INTEREST_RATE, verbose: int = 0, **kwargs):
    """Create a TradingEnv. Extra kwargs (windows, reward_function, max_episode_duration,
    initial_position, ...) are passed to gym-trading-env."""
    return gym.make("TradingEnv", name="BTCUSD", df=prepare_env_data(df), positions=list(positions),
                    trading_fees=trading_fees, borrow_interest_rate=borrow_interest_rate,
                    verbose=verbose, **kwargs)


def set_global_seed(seed: int) -> None:
    """TradingEnv.reset draws the initial position / start index with the *global* np.random,
    so seeding numpy globally is required for reproducible episodes."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
