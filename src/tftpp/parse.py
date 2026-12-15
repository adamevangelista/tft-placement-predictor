"""Turn raw match JSON into one "board" record per participant.

Leakage note: the API also returns fields like ``last_round``,
``time_eliminated``, ``players_eliminated`` and ``total_damage_to_players``.
These are *consequences* of placement (a player knocked out first has the
smallest ``last_round``), so a model fed them would look great and learn
nothing about board strength. They are deliberately dropped here, not later,
so nothing downstream can use them by accident.

``level`` is kept but is also partly a survival proxy: players eliminated
early never got to level 8 or 9. The "level only" baseline in baselines.py
exists to measure how much of the model's score that explains.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

LEAKY_FIELDS = {"last_round", "time_eliminated", "players_eliminated",
                "total_damage_to_players", "gold_left"}

_PATCH_RE = re.compile(r"Version\s+(\d+)\.(\d+)")


@dataclass
class Unit:
    character_id: str
    star: int                 # 1, 2 or 3 ("tier" in the API)
    rarity: int               # raw API rarity; NOT the gold cost
    items: list[str] = field(default_factory=list)


@dataclass
class Trait:
    name: str
    num_units: int
    tier_current: int
    style: int                # 0 = inactive, higher = bronze/silver/gold/prismatic


@dataclass
class Board:
    match_id: str
    puuid: str
    patch: str
    game_datetime: int
    placement: int
    level: int
    units: list[Unit]
    traits: list[Trait]
    augments: list[str]


def patch_from_version(game_version: str) -> str:
    """``'Version 15.24.712.1234 (Dec 02 2025/...) [PUBLIC]'`` -> ``'15.24'``."""
    m = _PATCH_RE.search(game_version or "")
    return f"{m.group(1)}.{m.group(2)}" if m else "unknown"


def parse_match(match: dict) -> list[Board]:
    info = match["info"]
    match_id = match["metadata"]["match_id"]
    patch = patch_from_version(info.get("game_version", ""))
    boards = []
    for p in info["participants"]:
        units = [
            Unit(
                character_id=u["character_id"],
                star=u.get("tier", 1),
                rarity=u.get("rarity", 0),
                # Newer responses use itemNames (strings); very old ones used
                # integer item IDs under "items".
                items=list(u.get("itemNames") or [str(i) for i in u.get("items", [])]),
            )
            for u in p.get("units", [])
        ]
        traits = [
            Trait(t["name"], t.get("num_units", 0), t.get("tier_current", 0), t.get("style", 0))
            for t in p.get("traits", [])
        ]
        boards.append(Board(
            match_id=match_id,
            puuid=p["puuid"],
            patch=patch,
            game_datetime=info.get("game_datetime", 0),
            placement=p["placement"],
            level=p.get("level", 0),
            units=units,
            traits=traits,
            augments=list(p.get("augments", [])),
        ))
    return boards
