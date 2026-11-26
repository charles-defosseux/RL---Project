"""Feature engineering. Every column whose name contains "feature" is part of the agent's observation.

All features must be causal: at row t they may only use candles <= t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline features from the course instructions (5 static features)."""
    df = df.copy()
    df["feature_close"] = df["close"].pct_change()
    df["feature_open"] = df["open"] / df["close"]
    df["feature_high"] = df["high"] / df["close"]
    df["feature_low"] = df["low"] / df["close"]
    df["feature_volume"] = df["volume"] / df["volume"].rolling(7 * 24).max()
    return df.replace([np.inf, -np.inf], np.nan).dropna()


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if "feature" in c]
