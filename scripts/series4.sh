#!/bin/bash
cd "$(dirname "$0")/.."
E9="normalize=true feature_set=extended hidden_size=32 total_timesteps=150000 trade_penalty=0.001 reward_scale=100"
run() { name=$1; shift; uv run python scripts/run_experiment.py --name "$name" --folds all --seeds 0 1 2 --jobs 6 --set $E9 "$@" > "logs/$name.log" 2>&1; echo "$name exit $?"; }
run ppo_E10_nolev "positions=[-1,0,0.5,1]"
run ppo_E11_longonly "positions=[0,0.5,1]"
run ppo_E12_ep720 max_episode_duration=720
run ppo_E13_pen2x trade_penalty=0.002
run ppo_E14_pen05x trade_penalty=0.0005
run ppo_E15_300k total_timesteps=300000
run ppo_E16_gamma095 gamma=0.95
run ppo_E17_lr1e-4 lr=0.0001
