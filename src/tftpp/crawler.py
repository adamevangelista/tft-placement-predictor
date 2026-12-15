"""Collect ranked TFT matches into a local Store.

Strategy: seed the player queue from the apex ladders, then for each player
pull their recent match IDs and download any match we haven't seen. Players
from those lobbies are optionally added to the queue ("snowballing"), which
widens coverage beyond the top few hundred players.

Everything is written to SQLite as it goes, so the crawler can be stopped
(or crash, or hit an expired dev key) and resumed without losing work.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

from .riot_client import RiotAPIError, RiotClient
from .storage import Store

log = logging.getLogger(__name__)

RANKED_TFT_QUEUE_ID = 1100


def seed_from_ladder(client: RiotClient, store: Store, tiers: list[str]) -> int:
    added = 0
    for tier in tiers:
        entries = client.ladder(tier)
        puuids = [e["puuid"] for e in entries if e.get("puuid")]
        if len(puuids) < len(entries):
            # Older API responses only had summonerId; we don't resolve those.
            log.warning("%d %s entries had no puuid; skipped", len(entries) - len(puuids), tier)
        store.add_players(puuids, source=f"ladder:{tier}")
        added += len(puuids)
        log.info("seeded %d players from %s", len(puuids), tier)
    return added


def crawl(
    client: RiotClient,
    store: Store,
    max_matches: int,
    matches_per_player: int = 20,
    snowball: bool = False,
    set_number: int | None = None,
    start_time: int | None = None,
    workers: int = 8,
) -> int:
    """Download matches until ``max_matches`` are stored. Returns # new matches."""
    new = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while store.match_count() < max_matches:
            batch = store.next_uncrawled(limit=50)
            if not batch:
                log.info("no players left to crawl")
                break

            histories = dict(zip(batch, pool.map(
                lambda puuid: _match_ids_or_none(client, puuid, matches_per_player, start_time),
                batch,
            )))
            for puuid, ids in histories.items():
                if ids is None:
                    store.mark_crawled(puuid, int(time.time()))

            pending = list(dict.fromkeys(
                match_id
                for ids in histories.values() if ids
                for match_id in ids
                if not store.has_match(match_id)
            ))
            new += _fetch_and_store(pool, client, store, pending, max_matches, workers,
                                    snowball, set_number)

            for puuid, ids in histories.items():
                if ids is not None and all(store.has_match(m) for m in ids):
                    store.mark_crawled(puuid, int(time.time()))
            log.info("matches stored: %d / %d", store.match_count(), max_matches)
    return new


def _match_ids_or_none(client: RiotClient, puuid: str, count: int,
                       start_time: int | None) -> list[str] | None:
    try:
        return client.match_ids(puuid, count=count, start_time=start_time)
    except RiotAPIError as exc:
        log.warning("skipping player: %s", exc)
        return None


def _fetch_and_store(pool: ThreadPoolExecutor, client: RiotClient, store: Store,
                     match_ids: list[str], max_matches: int, workers: int,
                     snowball: bool, set_number: int | None) -> int:
    remaining = iter(match_ids)
    in_flight: dict[Future, str] = {}
    new = 0

    def top_up() -> None:
        while len(in_flight) < workers and store.match_count() + len(in_flight) < max_matches:
            match_id = next(remaining, None)
            if match_id is None:
                return
            in_flight[pool.submit(client.match, match_id)] = match_id

    top_up()
    try:
        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                match_id = in_flight.pop(future)
                try:
                    match = future.result()
                except RiotAPIError as exc:
                    if exc.status != 404:
                        raise
                    store.skip_match(match_id, "404")
                    continue

                reason = _reject_reason(match, set_number)
                if reason:
                    store.skip_match(match_id, reason)
                    continue
                store.add_match(match)
                new += 1
                if snowball:
                    store.add_players(match["metadata"]["participants"], source="lobby")
            top_up()
    finally:
        for future in in_flight:
            future.cancel()
    return new


def _reject_reason(match: dict, set_number: int | None) -> str | None:
    info = match.get("info", {})
    queue = info.get("queue_id", info.get("queueId"))
    if queue != RANKED_TFT_QUEUE_ID:
        return f"queue {queue}"
    if set_number is not None and info.get("tft_set_number") != set_number:
        return f"set {info.get('tft_set_number')}"
    if len(info.get("participants", [])) != 8:
        return "not 8 players"
    return None
