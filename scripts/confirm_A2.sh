#!/bin/bash
# Confirmation of A2 (E4+E8) on 6 months never used for model selection (2025-08-17 -> 2026-02-17).
# The official test window had already been seen; it is not used here and the E9 submission stays frozen.
# CRITERIA FIXED BEFORE THE RUN - A2 is "confirmed" only if all three hold:
#   1. mean gain vs the constant 0.5 position (half long) > 0
#   2. gain vs half long (3-seed mean) > 0 on at least 4 of the 6 months
#   3. at most 4 of 18 runs hold a single position >= 95% of the validation month
# Also reported (not criteria): cash, exposure-matched gain, E9 under the same protocol.
cd "$(dirname "$0")/.."
mkdir -p logs
run() { name=$1; shift; uv run --frozen python scripts/run_experiment.py --name "$name" --folds all --seeds 0 1 2 --jobs 6 --fold-end 2026-02-17 --out confirmation.csv --set normalize=true feature_set=extended trade_penalty=0.001 reward_scale=100 "$@" > "logs/$name.log" 2>&1; echo "$name exit $?"; }
run confirm_A2_E4E8
run confirm_E9 hidden_size=32 total_timesteps=150000
