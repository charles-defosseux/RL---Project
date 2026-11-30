# Deep RL Trading — BTC/USDT (1h)

Project of the course *Intermediate Deep Learning — Deep Reinforcement Learning*: train a DRL agent
in [gym-trading-env](https://gym-trading-env.readthedocs.io/en/latest/) on hourly BTC/USDT data from Binance.

- **Evaluation (fixed, do not change)**: 2026-08-17 00:00 UTC → 2026-09-17 00:00 UTC (exclusive)
- **Training**: only data before the evaluation period
- **Deliverables**: code + `eval/evaluation_results.csv` + presentation (10 min)

## Reading guide

| Project requirement | Where to find it |
|---|---|
| Algorithms (PPO, Double DQN) | `src/rl_trading/agents/ppo.py`, `src/rl_trading/agents/dqn.py` |
| Training | `src/rl_trading/train_ppo.py`, `src/rl_trading/train_dqn.py` |
| Optimisation experiments | `scripts/`, `src/rl_trading/experiments.py`, results in `results/` |
| Official evaluation and final agent | `src/rl_trading/evaluation.py`, `scripts/make_submission.py`, `models/final_E9/`, `eval/evaluation_results.csv` |
| Analysis and conclusions | `reports/*.html` (executed notebooks, nothing to install); sources in `notebooks/` |

Start with `reports/02_ppo_optimisation.html`, then `reports/05_ablations_and_confirmation.html`.

## Installation

Requirement: [uv](https://docs.astral.sh/uv/) (`brew install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`).

```bash
git clone https://github.com/charles-defosseux/RL---Project.git
cd RL---Project
uv sync                                                    # creates .venv (Python 3.12) with the versions pinned in uv.lock
uv run nbstripout --install --attributes .gitattributes    # once per clone: strips notebook outputs on commit
```

Start Jupyter with `uv run jupyter lab`, or select the `.venv` kernel in VS Code.
Do not run the `pip install` cell of the instruction notebook: the environment is managed by uv.

Add a dependency: `uv add <package>` (then commit `pyproject.toml` and `uv.lock`).

## Structure

```
src/rl_trading/        reusable code (data, features, environment, training)
src/rl_trading/agents/ algorithm implementations (PPO, Double DQN) and reference agents
scripts/               run_experiment.py (folds × seeds in parallel), make_submission.py (final agent + CSV)
notebooks/             00 data/references, 01 PPO baseline, 02 PPO optimisation, 03 DQN vs PPO,
                       04 tuning around E9, 05 ablations, confirmation and limits
reports/               HTML exports of the executed notebooks (with outputs)
models/                final agent: weights, config, normalisation
results/               lightweight experiment results (metric CSVs)
eval/                  final evaluation_results.csv
data/                  cached Binance data (not versioned, downloaded again automatically)
```

## Running experiments

```bash
# 6 walk-forward folds x 3 seeds, 6 parallel processes; results in results/experiments.csv
uv run python scripts/run_experiment.py --name ppo_E9_combo --folds all --seeds 0 1 2 --jobs 6 \
    --set normalize=true feature_set=extended hidden_size=32 total_timesteps=150000 trade_penalty=0.001 reward_scale=100
uv run python scripts/run_experiment.py --algo dqn --name dqn_D0_baseline --folds all --seeds 0 1 2 --jobs 6

# Ablations and confirmation (validation only)
bash scripts/series5.sh
bash scripts/confirm_A2.sh

# WARNING: overwrites the official submission (frozen agent, do not run again)
# Final agent (trained on the full history) + eval/evaluation_results.csv (official function)
uv run python scripts/make_submission.py --name final_E9 --seed 0 --set normalize=true feature_set=extended \
    hidden_size=32 total_timesteps=150000 trade_penalty=0.001 reward_scale=100
```

## Conventions

- Logic lives in `src/`; notebooks are light and only analyse results.
- Seeds are fixed and the configuration of each experiment is recorded in `results/`.
- The submission is frozen (E9, seed 0). The test was read once; no choice was made from it afterwards.
- Hyperparameters are chosen on **validation** months (before the evaluation period), never on the evaluation period.
