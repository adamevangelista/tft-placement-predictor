import warnings

import numpy as np
import pandas as pd

from tftpp.evaluate import lobby_metrics, temporal_split


def _meta(patches_by_match):
    rows = []
    for i, (match_id, patch) in enumerate(patches_by_match.items()):
        for placement in range(1, 9):
            rows.append({"match_id": match_id, "patch": patch, "game_datetime": i,
                         "placement": placement})
    return pd.DataFrame(rows)


def test_holds_out_newest_patch_numerically_not_alphabetically():
    # "15.10" > "15.9" numerically, but not as strings.
    meta = _meta({"a": "15.9", "b": "15.9", "c": "15.10"})
    train, test, desc = temporal_split(meta)
    assert set(meta[test]["match_id"]) == {"c"}
    assert "15.10" in desc


def test_single_patch_falls_back_to_time_split_without_splitting_lobbies():
    meta = _meta({f"m{i}": "15.24" for i in range(10)})
    train, test, _ = temporal_split(meta, test_frac=0.2)
    assert set(meta[test]["match_id"]) == {"m8", "m9"}
    assert not set(meta[train]["match_id"]) & set(meta[test]["match_id"])


def test_perfect_prediction_scores_perfectly():
    meta = _meta({"a": "15.24", "b": "15.24"})
    m = lobby_metrics(meta, meta["placement"].to_numpy(dtype=float))
    assert m["mae"] == 0
    assert m["lobby_spearman"] == 1
    assert m["top4_accuracy"] == 1
    assert m["winner_accuracy"] == 1


def test_reversed_prediction_scores_terribly():
    meta = _meta({"a": "15.24"})
    m = lobby_metrics(meta, 9 - meta["placement"].to_numpy(dtype=float))
    assert m["lobby_spearman"] == -1
    assert m["top4_accuracy"] == 0
    assert m["winner_accuracy"] == 0


def test_constant_predictions_give_nan_spearman_without_warnings():
    meta = _meta({"a": "15.24"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = lobby_metrics(meta, np.full(len(meta), 4.0))
    assert np.isnan(m["lobby_spearman"])
