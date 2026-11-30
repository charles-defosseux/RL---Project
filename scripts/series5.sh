#!/bin/bash
# Diagnostic ablations (validation folds only; the submitted agent is frozen and unaffected).
# Pairwise combinations of E4 (trade penalty), E6 (small net + short training), E8 (reward x100),
# and the two factors of E6 separated. Everything else as in E2.
cd "$(dirname "$0")/.."
mkdir -p logs
E2="normalize=true feature_set=extended"
run() { name=$1; shift; uv run --frozen python scripts/run_experiment.py --name "$name" --folds all --seeds 0 1 2 --jobs 6 --set $E2 "$@" > "logs/$name.log" 2>&1; echo "$name exit $?"; }
run ppo_A1_E4E6 trade_penalty=0.001 hidden_size=32 total_timesteps=150000
run ppo_A2_E4E8 trade_penalty=0.001 reward_scale=100
run ppo_A3_E6E8 hidden_size=32 total_timesteps=150000 reward_scale=100
run ppo_A4_net32_only hidden_size=32
run ppo_A5_150k_only total_timesteps=150000
