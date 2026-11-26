"""Binance BTC/USDT hourly data: download, validation, caching and train/validation/test split.

Download and validation logic follow the course's Project_Instruction notebook.
All timestamps are UTC; ranges are start-inclusive and end-exclusive.
"""

from __future__ import annotations

import json
import os
import ssl
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import certifi
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

# Fixed evaluation window shared by all students (end exclusive). Do not change.
EVAL_START = pd.Timestamp("2026-08-17", tz="UTC")
EVAL_END = pd.Timestamp("2026-09-17", tz="UTC")
# Three years of history before the evaluation window (the instructions use one year by default
# and allow changing the training range as long as it stays before the evaluation window).
# Covers several market regimes (2024 bull run, 2025-26 decline) instead of a single bear year.
TRAIN_START = EVAL_START - pd.DateOffset(years=3)
# Walk-forward validation: N_FOLDS consecutive one-month validation windows (same length as the
# official test) just before the evaluation window. Each fold trains on all data before its
# validation month (expanding window). The evaluation window is never used for tuning.
N_FOLDS = 6
VAL_MONTHS = 1
# Extra days downloaded before training so that rolling features (up to 168 h windows) are warmed up.
WARMUP = pd.Timedelta(days=30)

OHLCV = ["open", "high", "low", "close", "volume"]
BINANCE_URL = "https://data-api.binance.vision/api/v3/klines?"


def validate_hourly(frame: pd.DataFrame, start, end, label: str, verbose: bool = True) -> None:
    """Raise if `frame` is not exactly one valid candle per hour in [start, end)."""
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    missing = expected.difference(frame.index)
    unexpected = frame.index.difference(expected)
    if (frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing
            or len(missing) or len(unexpected)):
        raise ValueError(f"{label}: incomplete/invalid hourly data; "
                         f"missing={len(missing)}, unexpected={len(unexpected)}, "
                         f"first missing={missing[:5].tolist()}")
    values = frame[OHLCV]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{label}: non-finite OHLCV values")
    if ((values[["open", "high", "low", "close"]] <= 0).any().any()
            or (values["volume"] < 0).any()
            or (values["high"] < values[["open", "low", "close"]].max(axis=1)).any()
            or (values["low"] > values[["open", "high", "close"]].min(axis=1)).any()):
        raise ValueError(f"{label}: invalid OHLCV values")
    if verbose:
        print(f"{label}: {len(frame):,} candles, {frame.index.min()} to {frame.index.max()}; no missing hours")


def download_binance(start: pd.Timestamp, end: pd.Timestamp, symbol: str = "BTCUSDT",
                     interval: str = "1h") -> pd.DataFrame:
    """Download klines from the public Binance market-data API (no key needed)."""
    rows = []
    cursor = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    context = ssl.create_default_context(cafile=certifi.where())
    while cursor < end_ms:
        query = urlencode(dict(symbol=symbol, interval=interval, startTime=cursor,
                               endTime=end_ms - 1, limit=1000))
        with urlopen(BINANCE_URL + query, timeout=30, context=context) as response:
            batch = json.load(response)
        if not isinstance(batch, list) or not batch:
            raise RuntimeError(f"Binance returned no usable data at {cursor}: {batch}")
        next_cursor = int(batch[-1][0]) + 3_600_000
        if next_cursor <= cursor:
            raise RuntimeError("Binance pagination did not advance")
        rows.extend(batch)
        cursor = next_cursor
        time.sleep(0.1)
    df = pd.DataFrame([row[1:6] for row in rows], columns=OHLCV, dtype=float,
                      index=pd.to_datetime([row[0] for row in rows], unit="ms", utc=True))
    df.index.name = "date_open"
    df["date_close"] = pd.to_datetime([row[6] for row in rows], unit="ms", utc=True)
    return df


def load_raw_data(start: pd.Timestamp = TRAIN_START - WARMUP, end: pd.Timestamp = EVAL_END,
                  data_dir: Path = DATA_DIR, verbose: bool = True) -> pd.DataFrame:
    """Return validated raw OHLCV candles for [start, end), using a dated pickle cache."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"binance-BTCUSDT-1h-{start:%Y%m%d}-{end:%Y%m%d}.pkl"
    if path.exists():
        df = pd.read_pickle(path)
        validate_hourly(df, start, end, "Raw data", verbose)
        return df
    df = download_binance(start, end)
    validate_hourly(df, start, end, "Raw data", verbose)
    # Atomic write (temp file + rename): parallel workers never read a half-written cache.
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    df.to_pickle(tmp)
    os.replace(tmp, path)
    return df


@dataclass
class Fold:
    """One walk-forward fold: train on everything before `val_start`, validate on the next month."""
    index: int
    train: pd.DataFrame
    val: pd.DataFrame

    @property
    def name(self) -> str:
        return f"fold{self.index} (val {self.val.index.min():%Y-%m-%d} -> {self.val.index.max():%Y-%m-%d})"


@dataclass
class Splits:
    folds: list[Fold]         # walk-forward folds, oldest first; folds[-1] is the closest to the test
    full_train: pd.DataFrame  # all data before the evaluation window, for the final re-training
    test: pd.DataFrame        # official evaluation window: used once, for the final agent only

    @property
    def dev(self) -> Fold:
        """Fold used for quick exploration: the last one, closest in time to the test."""
        return self.folds[-1]


def split_data(df: pd.DataFrame, train_start=TRAIN_START, eval_start=EVAL_START, eval_end=EVAL_END,
               n_folds: int = N_FOLDS, val_months: int = VAL_MONTHS, verbose: bool = True) -> Splits:
    """Chronological walk-forward split (expanding train window). `df` must already contain features."""
    def window(start, end, label):
        part = df.loc[(df.index >= start) & (df.index < end)].copy()
        validate_hourly(part, start, end, label, verbose)
        return part

    folds = []
    for k in range(n_folds):
        val_start = eval_start - pd.DateOffset(months=val_months * (n_folds - k))
        val_end = val_start + pd.DateOffset(months=val_months)
        fold = Fold(index=k + 1, train=window(train_start, val_start, f"Fold {k + 1} train"),
                    val=window(val_start, val_end, f"Fold {k + 1} val"))
        assert fold.train.index.max() < fold.val.index.min()
        folds.append(fold)
    assert folds[-1].val.index.max() < eval_start
    return Splits(folds=folds, full_train=window(train_start, eval_start, "Full train"),
                  test=window(eval_start, eval_end, "Test (official evaluation)"))
