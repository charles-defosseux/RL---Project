"""Train a PPO (default) or Double DQN (--algo dqn) configuration on walk-forward folds x seeds and log results to results/.

Examples:
    uv run python scripts/run_experiment.py --name ppo_baseline --folds dev --seeds 0 1 2 --jobs 3
    uv run python scripts/run_experiment.py --name ppo_lr1e-4 --folds all --seeds 0 1 2 --jobs 8 --set lr=1e-4
    uv run python scripts/run_experiment.py --algo dqn --name dqn_baseline --folds all --seeds 0 1 2 --jobs 6
"""

import argparse
import json

from rl_trading.experiments import RESULTS_DIR, make_config, run_experiment, summarize


def parse_value(text):
    try:
        return json.loads(text)          # numbers, null, true/false, lists
    except json.JSONDecodeError:
        return text                      # plain strings, e.g. max_episode_duration=max


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    parser.add_argument("--name", required=True, help="experiment name (results/runs/<name>/)")
    parser.add_argument("--folds", nargs="+", default=["dev"], help='"dev", "all" or fold numbers')
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override PPOConfig fields")
    parser.add_argument("--fold-end", default=None, help="shift the walk-forward: end date of the last validation month")
    parser.add_argument("--out", default=None, help="results CSV (required with --fold-end: folds are other months)")
    args = parser.parse_args()
    if args.fold_end and not args.out:
        parser.error("--fold-end requires --out")

    overrides = dict(item.split("=", 1) for item in args.set)
    cfg, _ = make_config({"algo": args.algo, "name": args.name, **{k: parse_value(v) for k, v in overrides.items()}})
    folds = args.folds[0] if args.folds[0] in ("dev", "all") else [int(f) for f in args.folds]
    results = run_experiment(cfg, folds=folds, seeds=args.seeds, n_jobs=args.jobs, fold_end=args.fold_end,
                             **({"out_csv": RESULTS_DIR / args.out} if args.out else {}))
    print(summarize(results).T.to_string())
