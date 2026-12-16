"""Splitting and lobby-aware metrics.

TFT placement is relative: 1st just means "better than the other seven in that
lobby". So beyond plain MAE, the main metrics rank the 8 boards *within each
lobby* by predicted placement and compare to the true order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def patch_key(patch: str) -> tuple[int, int]:
    try:
        major, minor = patch.split(".")
        return int(major), int(minor)
    except ValueError:
        return (-1, -1)


def temporal_split(meta: pd.DataFrame, test_frac: float = 0.2) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (train_mask, test_mask, description).

    Prefer holding out the newest patch entirely: that's the real use case
    (the model is always applied to a patch it wasn't trained on). If there's
    only one patch, fall back to the latest ``test_frac`` of matches by time.
    Either way, all 8 boards of a match land on the same side.
    """
    patches = sorted(meta["patch"].unique(), key=patch_key)
    if len(patches) >= 2:
        test_patch = patches[-1]
        test = (meta["patch"] == test_patch).to_numpy()
        return ~test, test, f"train on patches {patches[:-1]}, test on {test_patch}"

    match_times = meta.groupby("match_id")["game_datetime"].first().sort_values()
    cutoff = int(len(match_times) * (1 - test_frac))
    test_ids = set(match_times.index[cutoff:])
    test = meta["match_id"].isin(test_ids).to_numpy()
    return ~test, test, f"single patch; time split, last {test_frac:.0%} of matches held out"


def lobby_metrics(meta: pd.DataFrame, predicted: np.ndarray) -> dict[str, float]:
    df = meta[["match_id", "placement"]].copy()
    df["pred"] = predicted
    # Rank within lobby: lowest predicted placement -> predicted 1st.
    df["pred_rank"] = df.groupby("match_id")["pred"].rank(method="first")

    spearmans = []
    for _, g in df.groupby("match_id"):
        if g["placement"].nunique() > 1 and g["pred"].nunique() > 1:
            spearmans.append(spearmanr(g["pred"], g["placement"]).statistic)

    return {
        "mae": float(np.mean(np.abs(df["pred"] - df["placement"]))),
        "lobby_spearman": float(np.nanmean(spearmans)) if spearmans else float("nan"),
        "top4_accuracy": float(((df["pred_rank"] <= 4) == (df["placement"] <= 4)).mean()),
        "winner_accuracy": float(
            df[df["pred_rank"] == 1]["placement"].eq(1).mean()
        ),
        "n_boards": int(len(df)),
        "n_matches": int(df["match_id"].nunique()),
    }
