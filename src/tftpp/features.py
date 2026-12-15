"""Board -> sparse feature dict."""

from __future__ import annotations

from collections import Counter

from .parse import Board

DEFAULT_FAMILIES = ("units", "items", "traits", "summary", "augments")


def board_features(board: Board, families: tuple[str, ...] = DEFAULT_FAMILIES) -> dict[str, float]:
    f: dict[str, float] = {}

    if "summary" in families:
        f["level"] = board.level
        f["num_units"] = len(board.units)
        f["num_items"] = sum(len(u.items) for u in board.units)
        f["star_sum"] = sum(u.star for u in board.units)
        f["num_3star"] = sum(u.star == 3 for u in board.units)
        # Rarity isn't gold cost, but it is ordinal, so the sum is still a
        # rough "how expensive is this board" signal.
        f["rarity_sum"] = sum(u.rarity for u in board.units)
        f["active_traits"] = sum(t.style > 0 for t in board.traits)

    if "units" in families:
        for u in board.units:
            # Star level as value: a 2-star unit counts more than a 1-star.
            key = f"unit:{u.character_id}"
            f[key] = f.get(key, 0) + u.star

    if "items" in families:
        for item, n in Counter(i for u in board.units for i in u.items).items():
            f[f"item:{item}"] = n

    if "traits" in families:
        for t in board.traits:
            if t.style > 0:
                f[f"trait:{t.name}"] = t.tier_current

    if "augments" in families:
        for a in board.augments:
            f[f"aug:{a}"] = 1

    return f
