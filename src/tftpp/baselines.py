"""Simple baselines the model has to beat to be worth anything.

Each returns a "predicted placement"-like score where LOWER = better, so they
plug into the same lobby metrics as the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def constant(meta: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """Everyone gets ~4.5. The tiny noise makes the lobby ranking random
    instead of depending on the order Riot lists participants in."""
    rng = np.random.default_rng(0)
    return 4.5 + rng.uniform(-1e-6, 1e-6, len(meta))


def level_only(meta: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """Higher level = better. Mostly measures *survival*, see parse.py."""
    return -X["level"].to_numpy(dtype=float)


def board_value(meta: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """Hand-written heuristic: stars, rarity and items, no learning."""
    score = X["star_sum"] + X["rarity_sum"] + 0.5 * X["num_items"] + 2 * X["active_traits"]
    return -score.to_numpy(dtype=float)


BASELINES = {
    "constant": constant,
    "level_only": level_only,
    "board_value": board_value,
}
