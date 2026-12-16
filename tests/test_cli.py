import json

import pytest

from tftpp import cli
from tftpp.cli import format_crawl_summary, main
from tftpp.riot_client import RequestStats, RiotAPIError
from tftpp.storage import Store

from helpers import make_match


def test_crawl_summary_reports_throughput():
    text = format_crawl_summary(new=50, total=120, elapsed=10.0,
                                stats=RequestStats(requests=200, rate_limited=2))
    assert "downloaded 50 new matches (120 total) in 10.0s" in text
    assert "5.00 matches/s" in text
    assert "200 requests (20.00/s)" in text
    assert "2 rate-limited" in text


def test_crawl_summary_handles_zero_elapsed():
    text = format_crawl_summary(new=0, total=0, elapsed=0.0, stats=RequestStats())
    assert "0.00 matches/s" in text


def test_workers_must_be_positive(capsys):
    with pytest.raises(SystemExit):
        main(["crawl", "--workers", "0"])
    assert "must be at least 1" in capsys.readouterr().err


def test_train_on_empty_database_fails_cleanly(tmp_path, capsys):
    assert main(["train", "--db", str(tmp_path / "empty.sqlite")]) == 1
    assert "no matches in the database yet" in capsys.readouterr().err


def test_train_writes_results_into_missing_directory(tmp_path):
    store = Store(tmp_path / "m.sqlite")
    for i in range(60):
        store.add_match(make_match(f"NA1_{i}", patch="15.23" if i < 40 else "15.24",
                                   game_datetime=i, seed=i))
    store.close()
    out = tmp_path / "results" / "run.json"
    assert main(["train", "--db", str(tmp_path / "m.sqlite"), "--out", str(out)]) == 0
    assert "gbm" in json.loads(out.read_text())["models"]


class ExpiredKeyClient:
    def __init__(self, key, platform, max_in_flight):
        self.max_in_flight = max_in_flight
        self.stats = RequestStats(requests=1)

    def ladder(self, tier):
        raise RiotAPIError(403, "https://na1.api.riotgames.com/tft/league/v1/challenger")


def test_crawl_reports_api_errors_without_traceback(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RIOT_API_KEY", "RGAPI-expired")
    monkeypatch.setattr(cli, "RiotClient", ExpiredKeyClient)
    assert main(["crawl", "--db", str(tmp_path / "m.sqlite"), "--workers", "4"]) == 1
    captured = capsys.readouterr()
    assert "crawl stopped: HTTP 403" in captured.err
    assert "downloaded 0 new matches" in captured.out
