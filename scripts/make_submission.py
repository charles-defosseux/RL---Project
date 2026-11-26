"""Train the final agent on all data before the evaluation window and write the submission CSV.

The official evaluation window is used ONLY here, once, through the course's evaluate_agent.
Results are written to eval/evaluation_results.csv but deliberately not printed, so that
they cannot influence model selection (which is done on the walk-forward validation folds).

Example:
    uv run python scripts/make_submission.py --name final_E9 --seed 0 --set normalize=true \
        feature_set=extended hidden_size=32 total_timesteps=150000 trade_penalty=0.001 reward_scale=100
"""

import argparse
import contextlib
import io
import json

from rl_trading.data import PROJECT_ROOT, load_raw_data, split_data
from rl_trading.env import make_env
from rl_trading.evaluation import evaluate_agent
from rl_trading.features import build_features
from rl_trading.experiments import make_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    def parse_value(text):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    cfg, train_fn = make_config({"algo": args.algo, "name": args.name,
                                 **{k: parse_value(v) for k, v in (i.split("=", 1) for i in args.set)}})
    splits = split_data(build_features(load_raw_data(verbose=False), cfg.feature_set, cfg.n_lags), verbose=False)

    # 1) Train on the whole history before the evaluation window.
    agent, history = train_fn(splits.full_train, None, cfg, seed=args.seed, verbose=False)

    # 2) Save everything needed to reproduce the submission.
    out = PROJECT_ROOT / "models" / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    agent.save(out / "model.pt")
    (out / "config.json").write_text(json.dumps({**cfg.to_dict(), "seed": args.seed}, indent=2))
    if agent.scaler is not None:
        (out / "scaler.json").write_text(json.dumps(agent.scaler.to_dict()))
    history.to_csv(out / "training_history.csv", index=False)

    # 3) Official evaluation on the fixed window (same normalisation as training).
    test_df = agent.scaler.transform(splits.test) if agent.scaler is not None else splits.test
    env_eval = make_env(test_df, positions=cfg.positions)
    eval_dir = PROJECT_ROOT / "eval"
    with contextlib.redirect_stdout(io.StringIO()):   # keep the test result out of sight
        evaluate_agent(agent, env_eval, num_episodes=10, csv_path=eval_dir / "evaluation_results.csv")
    print(f"Final agent saved to {out.relative_to(PROJECT_ROOT)}/ ; submission written to "
          f"eval/evaluation_results.csv (results intentionally not displayed). "
          f"Training: {history.attrs['train_seconds']:.0f}s on {len(splits.full_train):,} hours "
          f"({splits.full_train.index.min():%Y-%m-%d} -> {splits.full_train.index.max():%Y-%m-%d}).")
