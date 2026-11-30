# Deep RL Trading — BTC/USDT (1h)

Projet du cours *Intermediate Deep Learning — Deep Reinforcement Learning* : entraîner un agent de DRL
dans [gym-trading-env](https://gym-trading-env.readthedocs.io/en/latest/) sur les données horaires BTC/USDT de Binance.

- **Évaluation (fixe, ne pas modifier)** : 2026-08-17 00:00 UTC → 2026-09-17 00:00 UTC (exclu)
- **Entraînement** : uniquement des données antérieures à la période d'évaluation
- **Livrables** : code + `eval/evaluation_results.csv` + présentation (10 min)

## Guide de lecture

| Attendu du projet | Où le trouver |
|---|---|
| Algorithmes (PPO, Double DQN) | `src/rl_trading/agents/ppo.py`, `src/rl_trading/agents/dqn.py` |
| Entraînement | `src/rl_trading/train_ppo.py`, `src/rl_trading/train_dqn.py` |
| Expériences d'optimisation | `scripts/`, `src/rl_trading/experiments.py`, résultats dans `results/` |
| Évaluation officielle et agent final | `src/rl_trading/evaluation.py`, `scripts/make_submission.py`, `models/final_E9/`, `eval/evaluation_results.csv` |
| Analyse et conclusions | `reports/*.html` (notebooks exécutés, sans installation) ; sources dans `notebooks/` |

Pour aller à l'essentiel : `reports/02_ppo_optimisation.html`, puis `reports/05_ablations_and_confirmation.html`.

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/) (`brew install uv` ou `curl -LsSf https://astral.sh/uv/install.sh | sh`).

```bash
git clone https://github.com/charles-defosseux/RL---Project.git
cd RL---Project
uv sync                                                    # crée .venv (Python 3.12) avec les versions figées par uv.lock
uv run nbstripout --install --attributes .gitattributes    # à faire une fois par clone : nettoie les sorties des notebooks au commit
```

Lancer Jupyter : `uv run jupyter lab`, ou sélectionner le kernel `.venv` dans VS Code.
Ne pas exécuter la cellule `pip install` du notebook d'instructions : l'environnement est géré par uv.

Ajouter une dépendance : `uv add <paquet>` (puis committer `pyproject.toml` et `uv.lock`).

## Structure

```
src/rl_trading/        code réutilisable (données, features, environnement, entraînement)
src/rl_trading/agents/ implémentations des algorithmes (PPO, Double DQN) et agents de référence
scripts/               run_experiment.py (folds × seeds en parallèle), make_submission.py (agent final + CSV)
notebooks/             00 données/références, 01 baseline PPO, 02 optimisation PPO, 03 DQN vs PPO,
                       04 réglages autour d'E9, 05 ablations, confirmation et limites
reports/               exports HTML des notebooks exécutés (avec sorties)
models/                agent(s) final(aux) : poids, config, normalisation
results/               résultats légers des expériences (CSV de métriques)
eval/                  evaluation_results.csv final
data/                  données Binance en cache (non versionnées, re-téléchargées automatiquement)
```

## Lancer des expériences

```bash
# 6 folds walk-forward x 3 seeds, 6 processus en parallèle ; résultats dans results/experiments.csv
uv run python scripts/run_experiment.py --name ppo_E9_combo --folds all --seeds 0 1 2 --jobs 6 \
    --set normalize=true feature_set=extended hidden_size=32 total_timesteps=150000 trade_penalty=0.001 reward_scale=100
uv run python scripts/run_experiment.py --algo dqn --name dqn_D0_baseline --folds all --seeds 0 1 2 --jobs 6

# Ablations et confirmation (validation uniquement)
bash scripts/series5.sh
bash scripts/confirm_A2.sh

# ATTENTION : réécrit la soumission officielle (agent gelé, ne pas relancer)
# Agent final (entraîné sur tout l'historique) + eval/evaluation_results.csv (fonction officielle)
uv run python scripts/make_submission.py --name final_E9 --seed 0 --set normalize=true feature_set=extended \
    hidden_size=32 total_timesteps=150000 trade_penalty=0.001 reward_scale=100
```

## Conventions

- Une branche par expérience ou fonctionnalité (`exp/<nom>`, `feat/<nom>`), fusionnée dans `main` quand c'est validé.
- Logique dans `src/`, notebooks légers qui l'appellent ; éviter de modifier le même notebook à deux en parallèle.
- Seeds fixées et configuration de chaque expérience consignée dans `results/`.
- La soumission est gelée (E9, seed 0). Le test a été lu une fois ; aucun choix n'a été fait ensuite à partir de lui.
- Les hyperparamètres se choisissent sur une période de **validation** (fin des données d'entraînement), jamais sur la période d'évaluation.
