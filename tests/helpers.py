"""Build match JSON shaped like tft-match-v1 responses, for tests.

These are synthetic: unit, item and trait names are made up. They exist to
test the plumbing, not to say anything about the real game.
"""

from __future__ import annotations

import random

UNITS = [f"TFTX_Unit{i}" for i in range(30)]
ITEMS = [f"TFT_Item_{n}" for n in ("Sword", "Bow", "Rod", "Tear", "Vest", "Cloak", "Belt", "Glove")]
TRAITS = [f"TFTX_Trait{i}" for i in range(8)]


def make_participant(puuid: str, placement: int, rng: random.Random, strength: float) -> dict:
    """``strength`` in [0, 1] controls how good the board looks."""
    n_units = 5 + round(strength * 4)
    units = []
    for _ in range(n_units):
        star = 3 if rng.random() < strength * 0.15 else (2 if rng.random() < 0.3 + strength * 0.5 else 1)
        n_items = rng.choices([0, 1, 2, 3], weights=[3, 2, 1 + 2 * strength, 1 + 3 * strength])[0]
        units.append({
            "character_id": rng.choice(UNITS),
            "itemNames": [rng.choice(ITEMS) for _ in range(n_items)],
            "name": "",
            "rarity": rng.choice([0, 1, 2, 4, 6]),
            "tier": star,
        })
    traits = [
        {"name": t, "num_units": rng.randint(1, 6), "style": rng.randint(0, 3),
         "tier_current": rng.randint(0, 3), "tier_total": 3}
        for t in rng.sample(TRAITS, 4)
    ]
    return {
        "augments": [f"TFT_Augment_{rng.randint(0, 20)}" for _ in range(3)],
        "gold_left": rng.randint(0, 50),
        "last_round": 40 - placement * 3,
        "level": 6 + round(strength * 3),
        "placement": placement,
        "players_eliminated": max(0, 3 - placement),
        "puuid": puuid,
        "time_eliminated": 2000.0 - placement * 100,
        "total_damage_to_players": 150 - placement * 15,
        "traits": traits,
        "units": units,
    }


def make_match(match_id: str, patch: str = "15.24", game_datetime: int = 1_765_000_000_000,
               queue_id: int = 1100, set_number: int = 16, seed: int = 0,
               puuids: list[str] | None = None) -> dict:
    rng = random.Random(seed)
    puuids = puuids or [f"puuid-{match_id}-{i}" for i in range(8)]
    participants = []
    for placement, puuid in enumerate(puuids, start=1):
        # Better placements get stronger boards, plus noise.
        strength = min(1.0, max(0.0, (8 - placement) / 7 + rng.gauss(0, 0.15)))
        participants.append(make_participant(puuid, placement, rng, strength))
    rng.shuffle(participants)   # the API does not list players in placement order
    return {
        "metadata": {"data_version": "6", "match_id": match_id, "participants": puuids},
        "info": {
            "game_datetime": game_datetime,
            "game_length": 2100.0,
            "game_version": f"Version {patch}.712.1234 (Dec 02 2025/12:00:00) [PUBLIC] ",
            "participants": participants,
            "queue_id": queue_id,
            "tft_game_type": "standard",
            "tft_set_number": set_number,
        },
    }
