import threading
import time

import pytest

from tftpp.riot_client import RateLimiter, RiotAPIError, RiotClient, parse_rate_limit_header


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def test_parse_rate_limit_header():
    assert parse_rate_limit_header("20:1,100:120") == [(20, 1.0), (100, 120.0)]


def test_limiter_waits_when_short_window_full():
    fc = FakeClock()
    lim = RateLimiter([(3, 1.0)], clock=fc.clock, sleep=fc.sleep, safety_margin=0)
    for _ in range(3):
        lim.acquire()
    assert fc.sleeps == []
    lim.acquire()
    assert fc.sleeps == [pytest.approx(1.0)]


def test_limiter_respects_long_window():
    fc = FakeClock()
    lim = RateLimiter([(20, 1.0), (100, 120.0)], clock=fc.clock, sleep=fc.sleep, safety_margin=0)
    for _ in range(101):
        lim.acquire()
    # 101 requests can't fit in 120 s under a 100/120 s limit.
    assert fc.now >= 120.0


class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = str(body)

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        return self.responses.pop(0)


def make_client(responses):
    fc = FakeClock()
    session = FakeSession(responses)
    limiter = RateLimiter(clock=fc.clock, sleep=fc.sleep)
    client = RiotClient("RGAPI-test", platform="na1", session=session,
                        limiter=limiter, sleep=fc.sleep)
    return client, session, fc


def test_retries_after_429_using_retry_after():
    client, session, fc = make_client([
        FakeResponse(429, headers={"Retry-After": "7"}),
        FakeResponse(200, ["NA1_1", "NA1_2"]),
    ])
    assert client.match_ids("p") == ["NA1_1", "NA1_2"]
    assert 7 in fc.sleeps
    assert len(session.calls) == 2


def test_uses_regional_host_for_matches_and_platform_for_ladder():
    client, session, _ = make_client([FakeResponse(200, {"entries": []}), FakeResponse(200, [])])
    client.ladder("challenger")
    client.match_ids("p")
    assert session.calls[0].startswith("https://na1.api.riotgames.com/tft/league/v1/challenger")
    assert session.calls[1].startswith("https://americas.api.riotgames.com/tft/match/v1/")


def test_404_raises_without_retry():
    client, session, _ = make_client([FakeResponse(404, {"status": "not found"})])
    with pytest.raises(RiotAPIError) as exc:
        client.match("NA1_missing")
    assert exc.value.status == 404
    assert len(session.calls) == 1


def test_picks_up_limits_from_header():
    client, _, _ = make_client([FakeResponse(200, [], headers={"X-App-Rate-Limit": "500:10,30000:600"})])
    client.match_ids("p")
    assert set(client.limiter._windows) == {(500, 10.0), (30000, 600.0)}


def test_pause_blocks_next_acquire():
    fc = FakeClock()
    lim = RateLimiter([(100, 1.0)], clock=fc.clock, sleep=fc.sleep)
    lim.pause(5)
    lim.acquire()
    assert fc.now >= 5


def test_limiter_never_exceeds_limit_across_threads():
    limit, span = 5, 0.2
    stamps = []
    stamps_lock = threading.Lock()

    def recording_clock():
        return time.monotonic()

    lim = RateLimiter([(limit, span)], clock=recording_clock)
    original = lim._wait_time_locked

    def wait_and_record():
        wait = original()
        if wait <= 0:
            with stamps_lock:
                stamps.append(recording_clock())
        return wait

    lim._wait_time_locked = wait_and_record

    threads = [threading.Thread(target=lim.acquire) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    stamps.sort()
    assert len(stamps) == 20
    for earlier, later in zip(stamps, stamps[limit:]):
        assert later - earlier >= span - 0.01


class SlowSession:
    def __init__(self, delay):
        self.delay = delay
        self.headers = {}
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def get(self, url, params=None, timeout=None):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
        return FakeResponse(200, [])


def test_semaphore_caps_requests_in_flight():
    session = SlowSession(delay=0.05)
    client = RiotClient("RGAPI-test", session=session, max_in_flight=3,
                        limiter=RateLimiter([(1000, 1.0)]))
    threads = [threading.Thread(target=client.match_ids, args=("p",)) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert session.max_active == 3


def test_each_thread_gets_its_own_session():
    client = RiotClient("RGAPI-test")
    sessions = []
    t = threading.Thread(target=lambda: sessions.append(client.session))
    t.start()
    t.join()
    assert client.session is client.session
    assert sessions[0] is not client.session
    assert sessions[0].headers["X-Riot-Token"] == "RGAPI-test"


def test_stats_count_requests_and_rate_limits():
    client, _, _ = make_client([
        FakeResponse(429, headers={"Retry-After": "1"}),
        FakeResponse(503),
        FakeResponse(200, []),
    ])
    client.match_ids("p")
    stats = client.stats
    assert stats.requests == 3
    assert stats.rate_limited == 1
    assert stats.server_errors == 1
    assert stats.network_errors == 0


def test_stats_are_counted_correctly_across_threads():
    session = SlowSession(delay=0.01)
    client = RiotClient("RGAPI-test", session=session, limiter=RateLimiter([(1000, 1.0)]))
    threads = [threading.Thread(target=client.match_ids, args=("p",)) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert client.stats.requests == 16


def test_stats_snapshot_is_a_copy():
    client, _, _ = make_client([FakeResponse(200, [])])
    before = client.stats
    client.match_ids("p")
    assert before.requests == 0
    assert client.stats.requests == 1


def test_rate_limit_slot_is_taken_while_holding_connection_slot():
    held_during_acquire = []

    class CheckingLimiter(RateLimiter):
        def acquire(self):
            held_during_acquire.append(client._in_flight._value < 2)
            super().acquire()

    client = RiotClient("RGAPI-test", session=FakeSession([FakeResponse(200, [])]),
                        limiter=CheckingLimiter([(100, 1.0)]), max_in_flight=2)
    client.match_ids("p")
    assert held_during_acquire == [True]


def test_non_numeric_retry_after_falls_back_to_backoff():
    client, _, fc = make_client([
        FakeResponse(429, headers={"Retry-After": "Wed, 16 Dec 2026 12:00:00 GMT"}),
        FakeResponse(200, []),
    ])
    assert client.match_ids("p") == []
    assert fc.now >= 1
