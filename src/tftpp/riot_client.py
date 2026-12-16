"""Thin client for the Riot TFT API with rate limiting and retries.

Riot enforces several rate-limit windows at once (for a development key:
20 requests / 1 s and 100 requests / 120 s). Going over them returns 429s, and
repeatedly ignoring 429s can get a key blacklisted, so the client:

* tracks every window locally and waits *before* sending a request,
* updates its windows from the ``X-App-Rate-Limit`` response header, so a
  personal or production key's higher limits are picked up automatically,
* honors ``Retry-After`` on 429 responses,
* retries 5xx responses and connection errors with exponential backoff.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Callable

import requests

log = logging.getLogger(__name__)

# Platform (league endpoints) -> regional cluster (match endpoints).
PLATFORM_TO_REGION = {
    "na1": "americas", "br1": "americas", "la1": "americas", "la2": "americas",
    "kr": "asia", "jp1": "asia",
    "euw1": "europe", "eun1": "europe", "tr1": "europe", "ru": "europe", "me1": "europe",
    "oc1": "sea", "sg2": "sea", "tw2": "sea", "vn2": "sea",
}

DEV_KEY_LIMITS = [(20, 1.0), (100, 120.0)]


@dataclass
class RequestStats:
    requests: int = 0
    rate_limited: int = 0
    server_errors: int = 0
    network_errors: int = 0


class RiotAPIError(Exception):
    def __init__(self, status: int, url: str, body: str = ""):
        super().__init__(f"HTTP {status} for {url}: {body[:200]}")
        self.status = status


class RateLimiter:
    """Sliding-window limiter over several (max_requests, seconds) windows."""

    def __init__(
        self,
        limits: list[tuple[int, float]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        safety_margin: float = 0.05,
    ):
        self.clock = clock
        self.sleep = sleep
        self.safety_margin = safety_margin
        self._lock = threading.Lock()
        self._paused_until = 0.0
        self._windows: dict[tuple[int, float], deque[float]] = {}
        self.set_limits(limits or DEV_KEY_LIMITS)

    def set_limits(self, limits: list[tuple[int, float]]) -> None:
        with self._lock:
            old = self._windows
            self._windows = {}
            for limit in limits:
                # Keep timestamps already recorded for a window with the same span.
                history = next((h for (n, s), h in old.items() if s == limit[1]), deque())
                self._windows[limit] = history

    def pause(self, seconds: float) -> None:
        with self._lock:
            self._paused_until = max(self._paused_until, self.clock() + seconds)

    def wait_time(self) -> float:
        with self._lock:
            return self._wait_time_locked()

    def _wait_time_locked(self) -> float:
        now = self.clock()
        wait = max(0.0, self._paused_until - now)
        for (max_requests, span), stamps in self._windows.items():
            while stamps and now - stamps[0] >= span:
                stamps.popleft()
            if len(stamps) >= max_requests:
                wait = max(wait, span - (now - stamps[0]) + self.safety_margin)
        return wait

    def acquire(self) -> None:
        while True:
            with self._lock:
                wait = self._wait_time_locked()
                if wait <= 0:
                    now = self.clock()
                    for stamps in self._windows.values():
                        stamps.append(now)
                    return
            log.debug("rate limiter sleeping %.2fs", wait)
            self.sleep(wait)


def parse_rate_limit_header(value: str) -> list[tuple[int, float]]:
    """Parse e.g. ``"20:1,100:120"`` into ``[(20, 1.0), (100, 120.0)]``."""
    limits = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        count, span = part.split(":")
        limits.append((int(count), float(span)))
    return limits


def _retry_after_seconds(resp: requests.Response, default: float) -> float:
    try:
        return max(0.0, float(resp.headers["Retry-After"]))
    except (KeyError, TypeError, ValueError):
        return float(default)


class RiotClient:
    def __init__(
        self,
        api_key: str,
        platform: str = "na1",
        session: requests.Session | None = None,
        limiter: RateLimiter | None = None,
        max_retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = 10.0,
        max_in_flight: int = 8,
    ):
        if platform not in PLATFORM_TO_REGION:
            raise ValueError(f"unknown platform {platform!r}")
        self.platform = platform
        self.region = PLATFORM_TO_REGION[platform]
        self._api_key = api_key
        self._shared_session = session
        if session is not None:
            session.headers["X-Riot-Token"] = api_key
        self._local = threading.local()
        self._in_flight = threading.BoundedSemaphore(max_in_flight)
        self._header_lock = threading.Lock()
        self.limiter = limiter or RateLimiter(sleep=sleep)
        self.max_retries = max_retries
        self.sleep = sleep
        self.timeout = timeout
        self._limits_from_header: str | None = None
        self._stats = RequestStats()
        self._stats_lock = threading.Lock()

    @property
    def stats(self) -> RequestStats:
        with self._stats_lock:
            return replace(self._stats)

    def _count(self, field: str) -> None:
        with self._stats_lock:
            setattr(self._stats, field, getattr(self._stats, field) + 1)

    @property
    def session(self) -> requests.Session:
        if self._shared_session is not None:
            return self._shared_session
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers["X-Riot-Token"] = self._api_key
            self._local.session = session
        return session

    # -- low level -----------------------------------------------------------
    def _get(self, host: str, path: str, params: dict | None = None):
        url = f"https://{host}.api.riotgames.com{path}"
        for attempt in range(self.max_retries + 1):
            try:
                with self._in_flight:
                    self.limiter.acquire()
                    resp = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                self._count("network_errors")
                if attempt == self.max_retries:
                    raise
                backoff = 2 ** attempt
                log.warning("network error %s; retrying in %ss", exc, backoff)
                self.sleep(backoff)
                continue

            self._count("requests")
            self._maybe_update_limits(resp)

            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429:
                self._count("rate_limited")
                retry_after = _retry_after_seconds(resp, default=2 ** attempt)
                log.warning("429 from %s (%s limit); pausing all requests for %ss",
                            path, resp.headers.get("X-Rate-Limit-Type", "?"), retry_after)
                self.limiter.pause(retry_after)
                continue
            if resp.status_code >= 500:
                self._count("server_errors")
            if resp.status_code >= 500 and attempt < self.max_retries:
                backoff = 2 ** attempt
                log.warning("%s from %s; retrying in %ss", resp.status_code, path, backoff)
                self.sleep(backoff)
                continue
            raise RiotAPIError(resp.status_code, url, resp.text)
        raise RiotAPIError(429, url, "gave up after repeated rate limiting")

    def _maybe_update_limits(self, resp: requests.Response) -> None:
        header = resp.headers.get("X-App-Rate-Limit")
        if not header:
            return
        with self._header_lock:
            if header == self._limits_from_header:
                return
            self._limits_from_header = header
            self.limiter.set_limits(parse_rate_limit_header(header))
        log.info("using app rate limits from Riot: %s", header)

    # -- endpoints -----------------------------------------------------------
    def ladder(self, tier: str, queue: str = "RANKED_TFT") -> list[dict]:
        """Entries for 'challenger', 'grandmaster' or 'master'."""
        data = self._get(self.platform, f"/tft/league/v1/{tier}", {"queue": queue})
        return data.get("entries", [])

    def match_ids(self, puuid: str, count: int = 20, start_time: int | None = None) -> list[str]:
        params = {"count": count}
        if start_time is not None:
            params["startTime"] = start_time
        return self._get(self.region, f"/tft/match/v1/matches/by-puuid/{puuid}/ids", params)

    def match(self, match_id: str) -> dict:
        return self._get(self.region, f"/tft/match/v1/matches/{match_id}")
