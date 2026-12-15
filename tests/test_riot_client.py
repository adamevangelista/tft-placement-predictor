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
