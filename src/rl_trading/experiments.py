"""Experiment runner: train one configuration on several folds x seeds (in parallel) and log
everything to results/ so that experiments are reproducible and comparable."""

from __future__ import annotations

import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .data import EVAL_START, PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
EXPERIMENTS_CSV = RESULTS_DIR / "experiments.csv"


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _load_splits(feature_set: str = "base", n_lags: int = 0, fold_end: str | None = None):
    """`fold_end` (YYYY-MM-DD): shift the walk-forward so the last validation month ends there.
    Default: the official evaluation start. Shifted splits never contain the official test window."""
    from .data import load_raw_data, split_data
    from .features import build_features
    df = build_features(load_raw_data(verbose=False), feature_set, n_lags)
    if fold_end is None:
        return split_data(df, verbose=False)
    end = pd.Timestamp(fold_end, tz="UTC")
    if end >= EVAL_START:
        raise ValueError("fold_end must be before the official evaluation window")
    return split_data(df.loc[df.index < EVAL_START], eval_start=end, eval_end=EVAL_START, verbose=False)


def make_config(cfg_dict: dict):
    """Build the config object and training function for cfg_dict["algo"] ("ppo" or "dqn")."""
    if cfg_dict.get("algo", "ppo") == "dqn":
        from .train_dqn import DQNConfig, train_dqn
        return DQNConfig(**cfg_dict), train_dqn
    from .train_ppo import PPOConfig, train_ppo
    return PPOConfig(**cfg_dict), train_ppo


def _run_one(cfg_dict: dict, fold_index: int, seed: int, verbose: bool, fold_end: str | None = None) -> dict:
    """Worker: train on one fold with one seed, save history + checkpoint, return final metrics."""
    import torch
    torch.set_num_threads(1)  # several workers run in parallel: avoid CPU oversubscription
    cfg, train_fn = make_config(cfg_dict)
    fold = _load_splits(cfg.feature_set, cfg.n_lags, fold_end).folds[fold_index - 1]
    agent, history = train_fn(fold.train, fold.val, cfg, seed=seed, verbose=verbose)

    run_dir = RESULTS_DIR / "runs" / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    history.to_csv(run_dir / f"fold{fold_index}_seed{seed}_history.csv", index=False)
    ckpt_dir = CHECKPOINT_DIR / cfg.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    agent.save(ckpt_dir / f"fold{fold_index}_seed{seed}.pt")
    if agent.scaler is not None:
        (ckpt_dir / f"fold{fold_index}_seed{seed}_scaler.json").write_text(json.dumps(agent.scaler.to_dict()))

    final = history.iloc[-1]
    return {"name": cfg.name, "fold": fold_index, "seed": seed,
            "train_seconds": round(history.attrs["train_seconds"], 1),
            **{k: final[k] for k in final.index if k.startswith(("train_", "val_"))}}


def run_experiment(cfg, folds="dev", seeds=(0,), n_jobs: int = 1, verbose: bool = True,
                   fold_end: str | None = None, out_csv: Path = EXPERIMENTS_CSV) -> pd.DataFrame:
    """Train `cfg` on the given folds ("dev" = last fold, "all", or a list of fold numbers) x seeds.

    Appends one row per (fold, seed) to results/experiments.csv and returns them.
    """
    from .data import N_FOLDS
    fold_ids = {"dev": [N_FOLDS], "all": list(range(1, N_FOLDS + 1))}.get(folds, folds)
    jobs = [(cfg.to_dict(), f, s, verbose, fold_end) for f in fold_ids for s in seeds]
    t0 = time.time()
    if n_jobs == 1:
        rows = [_run_one(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            rows = list(pool.map(_run_one, *zip(*jobs)))

    results = pd.DataFrame(rows)
    results.insert(3, "commit", _git_commit())
    results.insert(4, "timestamp", pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"))
    results["config"] = json.dumps(cfg.to_dict())
    RESULTS_DIR.mkdir(exist_ok=True)
    # Rewrite the whole file (not append) so that runs with different columns (e.g. another
    # position set -> other val_share_pos_* columns) stay aligned.
    previous = pd.read_csv(out_csv) if out_csv.exists() else None
    combined = pd.concat([previous, results], ignore_index=True) if previous is not None else results
    tmp = out_csv.with_suffix(".tmp")
    combined.to_csv(tmp, index=False)
    tmp.replace(out_csv)
    if verbose:
        print(f"{cfg.name}: {len(jobs)} run(s) in {time.time() - t0:.0f}s")
    return results


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean / std over seeds and folds of the main validation metrics."""
    cols = ["val_portfolio_return", "val_excess_return", "val_sharpe", "val_max_drawdown",
            "val_n_position_changes", "train_portfolio_return"]
    return results.groupby("name")[cols].agg(["mean", "std"])
