"""Evaluation: the official `evaluate_agent` (unchanged from the instructions) plus richer
diagnostics used for model selection on the validation set."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import pandas as pd

HOURS_PER_YEAR = 24 * 365


# --------------------------------------------------------------------------------------------
# Official evaluation function — copied verbatim from Project_Instruction_New_Class.ipynb.
# Used only once, on the official evaluation window, to produce the submission CSV.
# --------------------------------------------------------------------------------------------
def evaluate_agent(agent, env, num_episodes=10, max_steps=None, render=False, csv_path="evaluation_results.csv", renderer_logs_dir="render_logs"):
    """
    Evaluate the agent on the environment for a number of episodes.
    """

    results = []
    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        step = 0
        reward_total = 0.0
        while not done and not truncated:
            action = agent.choose_action_eval(obs)
            obs, reward, done, truncated, info = env.step(action)
            reward_total += reward
            step += 1
            if (max_steps is not None) and (step >= max_steps):
                break

        # Get metrics from the environment
        metrics = env.get_metrics()
        # Transform metrics
        # Assume metrics contain keys "Portfolio Return" and "Market Return" as strings like "45.24%"
        port_ret = float(metrics["Portfolio Return"].strip('%')) / 100.0
        market_ret = float(metrics["Market Return"].strip('%')) / 100.0

        results.append({
            "episode": ep+1,
            "portfolio_return": port_ret,
            "market_return": market_ret,
            "excess_return": port_ret - market_ret,
            "steps": step,
            "total_reward": reward_total,
        })
        if render:
            print(f"Eval Episode {ep+1}: Total Reward: {reward_total:.2f}, Portfolio Return: {port_ret:.2%}, Market Return: {market_ret:.2%}, Excess Return: {(port_ret - market_ret):.2%}, Steps: {step}")
            time.sleep(1)  # Pause between episodes in case the execution is too fast and files are not saved properly
            env.save_for_render(dir = renderer_logs_dir)

    df_results = pd.DataFrame(results)

    df_results.to_csv(csv_path, index=False)
    print(f"Saved submission to {csv_path}")

    return df_results


# --------------------------------------------------------------------------------------------
# Diagnostics for development (train / validation)
# --------------------------------------------------------------------------------------------
def run_episode(agent, env):
    """Run one full episode with `agent.choose_action_eval`; return the env's history."""
    obs, _ = env.reset()
    done = truncated = False
    while not (done or truncated):
        obs, _, done, truncated, _ = env.step(agent.choose_action_eval(obs))
    return env.unwrapped.historical_info


def episode_metrics(history, positions) -> dict:
    """Return / risk / trading statistics of one finished episode."""
    value = np.asarray(history["portfolio_valuation"], dtype=float)
    close = np.asarray(history["data_close"], dtype=float)
    pos = np.asarray(history["position"], dtype=float)
    log_ret = np.diff(np.log(np.maximum(value, 1e-12)))
    std = log_ret.std()
    drawdown = 1 - value / np.maximum.accumulate(value)
    counts = Counter(pos.tolist())
    metrics = {
        "portfolio_return": value[-1] / value[0] - 1,
        "market_return": close[-1] / close[0] - 1,
        # Annualised Sharpe of hourly log returns (risk-free rate = 0). Undefined for a flat
        # equity curve (e.g. always in cash), reported as 0 there.
        "sharpe": float(np.sqrt(HOURS_PER_YEAR) * log_ret.mean() / std) if std > 1e-5 else 0.0,
        "max_drawdown": float(drawdown.max()),
        "n_position_changes": int((np.diff(pos) != 0).sum()),
        "steps": len(value) - 1,
        "bankrupt": bool(value[-1] <= 0),
    }
    metrics["excess_return"] = metrics["portfolio_return"] - metrics["market_return"]
    for p in positions:
        metrics[f"share_pos_{p}"] = counts.get(float(p), 0) / len(pos)
    return metrics


def evaluate_on(agent, env, positions, n_episodes: int = 1) -> pd.DataFrame:
    """Run `n_episodes` and return one row of metrics per episode."""
    return pd.DataFrame([episode_metrics(run_episode(agent, env), positions) for _ in range(n_episodes)])
