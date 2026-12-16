import threading
import time

from tftpp.crawler import crawl, seed_from_ladder
from tftpp.riot_client import RiotAPIError
from tftpp.storage import Store
from tftpp.train import build_dataset, run_experiment

from helpers import make_match


class FakeClient:
    """Stands in for RiotClient: 3 ladder players who share some matches."""

    def __init__(self):
        self.match_calls = []
        self.matches = {f"NA1_{i}": make_match(f"NA1_{i}", seed=i) for i in range(6)}
        self.matches["NA1_99"] = make_match("NA1_99", queue_id=1090)   # normal game
        self.history = {
            "p1": ["NA1_0", "NA1_1", "NA1_99"],
            "p2": ["NA1_1", "NA1_2", "NA1_404"],          # NA1_1 shared with p1
            "p3": ["NA1_3", "NA1_4", "NA1_5"],
        }

    def ladder(self, tier):
        return [{"puuid": p} for p in self.history] + [{"summonerId": "legacy"}]

    def match_ids(self, puuid, count=20, start_time=None):
        return self.history.get(puuid, [])[:count]

    def match(self, match_id):
        self.match_calls.append(match_id)
        if match_id not in self.matches:
            raise RiotAPIError(404, match_id)
        return self.matches[match_id]


def test_crawl_dedupes_filters_and_resumes(tmp_path):
    client = FakeClient()
    store = Store(tmp_path / "m.sqlite")
    assert seed_from_ladder(client, store, ["challenger"]) == 3

    crawl(client, store, max_matches=3)
    assert store.match_count() == 3
    store.close()

    # Re-open (as if the process restarted) and finish the job.
    store = Store(tmp_path / "m.sqlite")
    crawl(client, store, max_matches=100)
    assert store.match_count() == 6                       # NA1_99 (wrong queue) excluded
    assert client.match_calls.count("NA1_1") == 1         # shared match fetched once
    assert client.match_calls.count("NA1_404") == 1       # 404 not retried forever
    store.close()


def test_training_pipeline_beats_constant_baseline_on_synthetic_data():
    # Two patches so the patch-holdout path is exercised.
    matches = [make_match(f"NA1_{i}", patch="15.23" if i < 300 else "15.24",
                          game_datetime=i, seed=i) for i in range(400)]
    results = run_experiment(build_dataset(matches))
    assert "test on 15.24" in results["split"]
    gbm, const = results["models"]["gbm"], results["models"]["constant"]
    assert gbm["lobby_spearman"] > const["lobby_spearman"] + 0.3
    assert gbm["n_matches"] == 100


class SlowClient:
    def __init__(self, n_players=4, matches_each=6, delay=0.03):
        self.delay = delay
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.history = {
            f"p{i}": [f"NA1_{i * matches_each + j}" for j in range(matches_each)]
            for i in range(n_players)
        }

    def ladder(self, tier):
        return [{"puuid": p} for p in self.history]

    def match_ids(self, puuid, count=20, start_time=None):
        return self.history[puuid][:count]

    def match(self, match_id):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
        return make_match(match_id, seed=int(match_id.split("_")[1]))


def test_parallel_crawl_uses_workers_and_stops_exactly_at_limit(tmp_path):
    client = SlowClient()
    store = Store(tmp_path / "m.sqlite")
    seed_from_ladder(client, store, ["challenger"])

    crawl(client, store, max_matches=10, workers=4)
    assert store.match_count() == 10
    assert 2 <= client.max_active <= 4

    crawl(client, store, max_matches=100, workers=4)
    assert store.match_count() == 24
    store.close()


def test_set_filter_keeps_other_set_matches_for_later(tmp_path):
    client = FakeClient()
    client.matches["NA1_3"] = make_match("NA1_3", set_number=15, seed=3)
    store = Store(tmp_path / "m.sqlite")
    seed_from_ladder(client, store, ["challenger"])

    new = crawl(client, store, max_matches=100, set_number=16)
    assert new == 5
    assert store.match_count(16) == 5
    assert store.match_count() == 6
    assert client.match_calls.count("NA1_3") == 1
    store.close()
