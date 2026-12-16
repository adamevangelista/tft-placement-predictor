"""SQLite storage for raw matches and the crawl frontier.

Raw match JSON is stored as-is so the parsing/feature code can change without
re-downloading anything (re-crawling is the expensive part).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    match_id      TEXT PRIMARY KEY,
    game_datetime INTEGER,
    game_version  TEXT,
    queue_id      INTEGER,
    set_number    INTEGER,
    raw_json      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS players (
    puuid       TEXT PRIMARY KEY,
    source      TEXT,              -- 'ladder:challenger', 'lobby', ...
    crawled_at  INTEGER            -- unix seconds, NULL = not crawled yet
);
CREATE TABLE IF NOT EXISTS skipped_matches (
    match_id TEXT PRIMARY KEY,     -- fetched but not kept (wrong queue etc.)
    reason   TEXT
);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # -- matches -------------------------------------------------------------
    def has_match(self, match_id: str) -> bool:
        cur = self.conn.execute(
            "SELECT 1 FROM matches WHERE match_id = ? UNION "
            "SELECT 1 FROM skipped_matches WHERE match_id = ?",
            (match_id, match_id),
        )
        return cur.fetchone() is not None

    def add_match(self, match: dict) -> None:
        info = match["info"]
        self.conn.execute(
            "INSERT OR IGNORE INTO matches VALUES (?, ?, ?, ?, ?, ?)",
            (
                match["metadata"]["match_id"],
                info.get("game_datetime"),
                info.get("game_version"),
                info.get("queue_id", info.get("queueId")),
                info.get("tft_set_number"),
                json.dumps(match),
            ),
        )
        self.conn.commit()

    def skip_match(self, match_id: str, reason: str) -> None:
        self.conn.execute("INSERT OR IGNORE INTO skipped_matches VALUES (?, ?)", (match_id, reason))
        self.conn.commit()

    def match_count(self, set_number: int | None = None) -> int:
        if set_number is None:
            return self.conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        return self.conn.execute(
            "SELECT COUNT(*) FROM matches WHERE set_number = ?", (set_number,)
        ).fetchone()[0]

    def iter_matches(self, set_number: int | None = None) -> Iterator[dict]:
        sql = "SELECT raw_json FROM matches"
        params: tuple = ()
        if set_number is not None:
            sql += " WHERE set_number = ?"
            params = (set_number,)
        sql += " ORDER BY game_datetime"
        for (raw,) in self.conn.execute(sql, params):
            yield json.loads(raw)

    # -- players -------------------------------------------------------------
    def add_players(self, puuids: list[str], source: str) -> None:
        self.conn.executemany(
            "INSERT OR IGNORE INTO players (puuid, source) VALUES (?, ?)",
            [(p, source) for p in puuids],
        )
        self.conn.commit()

    def next_uncrawled(self, limit: int) -> list[str]:
        # Ladder players first: they're the highest-quality seed.
        rows = self.conn.execute(
            "SELECT puuid FROM players WHERE crawled_at IS NULL "
            "ORDER BY source LIKE 'ladder:%' DESC, rowid LIMIT ?",
            (limit,),
        )
        return [r[0] for r in rows]

    def mark_crawled(self, puuid: str, when: int) -> None:
        self.conn.execute("UPDATE players SET crawled_at = ? WHERE puuid = ?", (when, puuid))
        self.conn.commit()
