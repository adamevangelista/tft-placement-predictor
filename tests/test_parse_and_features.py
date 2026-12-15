from dataclasses import asdict

from tftpp.features import board_features
from tftpp.parse import LEAKY_FIELDS, parse_match, patch_from_version

from helpers import make_match


def test_patch_from_version():
    assert patch_from_version("Version 15.24.712.1234 (Dec 02 2025/12:00:00) [PUBLIC] ") == "15.24"
    assert patch_from_version("garbage") == "unknown"


def test_parse_match_one_board_per_player():
    boards = parse_match(make_match("NA1_1"))
    assert len(boards) == 8
    assert sorted(b.placement for b in boards) == list(range(1, 9))
    assert all(b.patch == "15.24" for b in boards)


def test_leaky_fields_never_reach_boards():
    board = parse_match(make_match("NA1_1"))[0]
    assert not LEAKY_FIELDS & set(asdict(board))
    feats = board_features(board)
    assert not any(leaky in key for key in feats for leaky in LEAKY_FIELDS)


def test_old_integer_item_format_is_supported():
    match = make_match("NA1_1")
    unit = match["info"]["participants"][0]["units"][0]
    unit.pop("itemNames")
    unit["items"] = [44, 17]
    board = next(b for b in parse_match(match) if b.puuid == match["info"]["participants"][0]["puuid"])
    assert board.units[0].items == ["44", "17"]


def test_features_counts_and_families():
    board = parse_match(make_match("NA1_1"))[0]
    f = board_features(board)
    assert f["num_units"] == len(board.units)
    assert f["num_items"] == sum(len(u.items) for u in board.units)
    assert sum(v for k, v in f.items() if k.startswith("unit:")) == sum(u.star for u in board.units)

    only_summary = board_features(board, families=("summary",))
    assert not any(k.startswith(("unit:", "item:", "trait:", "aug:")) for k in only_summary)


def test_inactive_traits_are_ignored():
    board = parse_match(make_match("NA1_1"))[0]
    f = board_features(board)
    for t in board.traits:
        assert (f"trait:{t.name}" in f) == (t.style > 0)
