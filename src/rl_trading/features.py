"""Feature engineering. Every column whose name contains "feature" is part of the agent's observation.

All features must be causal: at row t they may only use candles <= t.
Feature sets are selected by name (PPOConfig.feature_set) so experiments stay comparable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan).dropna()


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline features from the course instructions (5 static features)."""
    df = df.copy()
    df["feature_close"] = df["close"].pct_change()
    df["feature_open"] = df["open"] / df["close"]
    df["feature_high"] = df["high"] / df["close"]
    df["feature_low"] = df["low"] / df["close"]
    df["feature_volume"] = df["volume"] / df["volume"].rolling(7 * 24).max()
    return _finalize(df)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def add_extended_features(df: pd.DataFrame) -> pd.DataFrame:
    """Base features + trend, volatility, momentum, volume and calendar information."""
    df = add_base_features(df).copy()
    log_close = np.log(df["close"])
    log_ret = log_close.diff()
    # Trend / momentum over several horizons (hours)
    for h in (6, 24, 72, 168):
        df[f"feature_ret_{h}h"] = log_close.diff(h)
    for h in (24, 168):
        df[f"feature_dist_ma_{h}h"] = df["close"] / df["close"].rolling(h).mean() - 1
    df["feature_rsi_14"] = _rsi(df["close"]) / 100 - 0.5
    # Volatility regime
    for h in (24, 168):
        df[f"feature_vol_{h}h"] = log_ret.rolling(h).std()
    df["feature_vol_ratio"] = df["feature_vol_24h"] / df["feature_vol_168h"]
    # Candle shape and volume surprise
    df["feature_range"] = np.log(df["high"] / df["low"])
    log_vol = np.log1p(df["volume"])
    df["feature_volume_z"] = (log_vol - log_vol.rolling(168).mean()) / log_vol.rolling(168).std()
    # Calendar (UTC hour of day and day of week, cyclic encoding)
    hour, dow = df.index.hour, df.index.dayofweek
    df["feature_hour_sin"], df["feature_hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["feature_dow_sin"], df["feature_dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    return _finalize(df)


def add_extended_nocal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extended features without hour / day-of-week, which can act as identifiers of each training
    hour and help the agent memorise the training period."""
    df = add_extended_features(df)
    return df.drop(columns=[c for c in df.columns if c.startswith(("feature_hour_", "feature_dow_"))])


def add_return_lags(df: pd.DataFrame, n_lags: int) -> pd.DataFrame:
    """Short-term memory: the last `n_lags` hourly log returns as separate features (lag 1 = previous hour).
    Done in the dataframe rather than with TradingEnv(windows=...), which would skip the first hours
    of every episode and therefore shift the evaluation period."""
    if n_lags <= 0:
        return df
    df = df.copy()
    log_ret = np.log(df["close"]).diff()
    for k in range(1, n_lags + 1):
        df[f"feature_ret_lag_{k}"] = log_ret.shift(k)
    return _finalize(df)


FEATURE_SETS = {"base": add_base_features, "extended": add_extended_features,
                "extended_nocal": add_extended_nocal_features}


def build_features(raw: pd.DataFrame, feature_set: str = "base", n_lags: int = 0) -> pd.DataFrame:
    return add_return_lags(FEATURE_SETS[feature_set](raw), n_lags)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if "feature" in c]


class FeatureScaler:
    """Z-score normalisation fitted on the training period only (no look-ahead), clipped to
    [-clip, clip] to tame heavy tails. Must be applied identically to validation / test data."""

    def __init__(self, clip: float = 5.0):
        self.clip = clip
        self.mean = self.std = None

    def fit(self, df: pd.DataFrame) -> "FeatureScaler":
        cols = feature_columns(df)
        self.mean, self.std = df[cols].mean(), df[cols].std().replace(0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        cols = list(self.mean.index)
        df[cols] = ((df[cols] - self.mean) / self.std).clip(-self.clip, self.clip)
        return df

    def to_dict(self) -> dict:
        return {"clip": self.clip, "mean": self.mean.to_dict(), "std": self.std.to_dict()}
