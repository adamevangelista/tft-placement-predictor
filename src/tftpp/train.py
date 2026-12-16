"""Build the dataset, train the model, and compare it with the baselines."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer

from .baselines import BASELINES
from .evaluate import lobby_metrics, temporal_split
from .features import DEFAULT_FAMILIES, board_features
from .parse import parse_match

log = logging.getLogger(__name__)


class NotEnoughDataError(ValueError):
    pass


@dataclass
class Dataset:
    meta: pd.DataFrame        # match_id, puuid, patch, game_datetime, placement
    X: pd.DataFrame           # one column per feature, 0 where absent


def build_dataset(matches: Iterable[dict], families: tuple[str, ...] = DEFAULT_FAMILIES,
                  min_feature_count: int = 5) -> Dataset:
    meta_rows, feat_rows = [], []
    for match in matches:
        for b in parse_match(match):
            meta_rows.append({"match_id": b.match_id, "puuid": b.puuid, "patch": b.patch,
                              "game_datetime": b.game_datetime, "placement": b.placement})
            feat_rows.append(board_features(b, families))
    if not meta_rows:
        raise NotEnoughDataError("no matches in the database yet")

    vec = DictVectorizer(sparse=False)
    X = pd.DataFrame(vec.fit_transform(feat_rows), columns=vec.get_feature_names_out())
    # Drop very rare features (a unit/item seen in only a couple of boards):
    # they add noise and columns without adding signal.
    keep = (X != 0).sum(axis=0) >= min_feature_count
    always_keep = {"level", "num_units", "num_items", "star_sum", "num_3star",
                   "rarity_sum", "active_traits"}
    keep |= X.columns.isin(always_keep)
    X = X.loc[:, keep]
    return Dataset(meta=pd.DataFrame(meta_rows), X=X)


def make_model(seed: int = 0) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        early_stopping=True, validation_fraction=0.1, random_state=seed,
    )


def run_experiment(ds: Dataset, seed: int = 0) -> dict:
    train, test, split_desc = temporal_split(ds.meta)
    if test.sum() == 0 or train.sum() == 0:
        raise NotEnoughDataError("not enough matches to make both a train and a test set")
    log.info(split_desc)

    results: dict = {"split": split_desc, "n_features": ds.X.shape[1], "models": {}}
    meta_test, X_test = ds.meta[test].reset_index(drop=True), ds.X[test].reset_index(drop=True)

    for name, fn in BASELINES.items():
        m = lobby_metrics(meta_test, fn(meta_test, X_test))
        if name != "constant":
            m["mae"] = None   # score-only baselines aren't on the 1-8 scale
        results["models"][name] = m

    model = make_model(seed)
    model.fit(ds.X[train], ds.meta.loc[train, "placement"])
    preds = np.clip(model.predict(X_test), 1, 8)
    results["models"]["gbm"] = lobby_metrics(meta_test, preds)
    return results


def format_results(results: dict) -> str:
    lines = [results["split"], f"features: {results['n_features']}", ""]
    header = f"{'model':<14}{'MAE':>8}{'lobby ρ':>10}{'top4 acc':>10}{'win acc':>10}"
    lines += [header, "-" * len(header)]
    for name, m in results["models"].items():
        mae = "-" if m["mae"] is None else f"{m['mae']:.3f}"
        lines.append(f"{name:<14}{mae:>8}{m['lobby_spearman']:>10.3f}"
                     f"{m['top4_accuracy']:>10.3f}{m['winner_accuracy']:>10.3f}")
    return "\n".join(lines)


def save_results(results: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
