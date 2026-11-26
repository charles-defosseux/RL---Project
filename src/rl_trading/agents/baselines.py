"""Non-learning reference agents, used as yardsticks for the DRL agents."""

from __future__ import annotations

import numpy as np


class RandomAgent:
    """Uniformly random position at each step (the instructions' example agent)."""

    def __init__(self, n_actions: int, seed: int | None = None):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def choose_action_eval(self, state):
        return int(self.rng.integers(self.n_actions))


class ConstantPositionAgent:
    """Always holds the same position. With position 1 this is buy & hold; with 0, stay in cash."""

    def __init__(self, positions, position):
        self.action_index = list(positions).index(position)

    def choose_action_eval(self, state):
        return self.action_index
