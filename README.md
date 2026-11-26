# Deep RL Trading — BTC/USDT (1h)

Projet du cours *Intermediate Deep Learning — Deep Reinforcement Learning* : entraîner un agent de DRL
dans [gym-trading-env](https://gym-trading-env.readthedocs.io/en/latest/) sur les données horaires BTC/USDT de Binance.

- **Évaluation (fixe, ne pas modifier)** : 2026-08-17 00:00 UTC → 2026-09-17 00:00 UTC (exclu)
- **Entraînement** : uniquement des données antérieures à la période d'évaluation
- **Livrables** : code + `eval/evaluation_results.csv` + présentation (10 min)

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
src/rl_trading/agents/ implémentations des algorithmes (DQN/DDQN, PPO)
notebooks/             expériences, analyses, évaluation finale
results/               résultats légers des expériences (CSV de métriques)
eval/                  evaluation_results.csv final
data/                  données Binance en cache (non versionnées, re-téléchargées automatiquement)
```

## Conventions

- Une branche par expérience ou fonctionnalité (`exp/<nom>`, `feat/<nom>`), fusionnée dans `main` quand c'est validé.
- Logique dans `src/`, notebooks légers qui l'appellent ; éviter de modifier le même notebook à deux en parallèle.
- Seeds fixées et configuration de chaque expérience consignée dans `results/`.
- Les hyperparamètres se choisissent sur une période de **validation** (fin des données d'entraînement), jamais sur la période d'évaluation.
