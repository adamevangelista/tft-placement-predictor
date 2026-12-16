from __future__ import annotations

import argparse
import logging
import os
import sys
import time

from .crawler import crawl, seed_from_ladder
from .riot_client import PLATFORM_TO_REGION, RequestStats, RiotAPIError, RiotClient
from .storage import Store
from .train import NotEnoughDataError, build_dataset, format_results, run_experiment, save_results


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"'))


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return number


def format_crawl_summary(new: int, total: int, elapsed: float, stats: RequestStats) -> str:
    seconds = max(elapsed, 1e-9)
    return (
        f"downloaded {new} new matches ({total} total) in {elapsed:.1f}s\n"
        f"{new / seconds:.2f} matches/s, {stats.requests} requests ({stats.requests / seconds:.2f}/s)\n"
        f"{stats.rate_limited} rate-limited, {stats.server_errors} server errors, "
        f"{stats.network_errors} network errors"
    )


def cmd_crawl(args) -> int:
    key = os.environ.get("RIOT_API_KEY")
    if not key:
        print("RIOT_API_KEY is not set (put it in .env or the environment)", file=sys.stderr)
        return 1
    client = RiotClient(key, platform=args.platform, max_in_flight=args.workers)
    store = Store(args.db)
    status = 0
    try:
        started = time.monotonic()
        before = store.match_count(args.set)
        try:
            if not store.next_uncrawled(limit=1):
                seed_from_ladder(client, store, args.tiers)
            crawl(client, store, max_matches=args.max_matches,
                  matches_per_player=args.matches_per_player,
                  snowball=args.snowball, set_number=args.set, workers=args.workers)
        except RiotAPIError as exc:
            print(f"crawl stopped: {exc}", file=sys.stderr)
            status = 1
        elapsed = time.monotonic() - started
        total = store.match_count(args.set)
        print(format_crawl_summary(total - before, total, elapsed, client.stats))
    finally:
        store.close()
    return status


def cmd_train(args) -> int:
    store = Store(args.db)
    try:
        ds = build_dataset(store.iter_matches(set_number=args.set))
        results = run_experiment(ds, seed=args.seed)
    except NotEnoughDataError as exc:
        print(f"cannot train: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    print(format_results(results))
    if args.out:
        save_results(results, args.out)
        print(f"\nsaved {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    p = argparse.ArgumentParser(prog="tftpp")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("crawl", help="download ranked matches into SQLite")
    c.add_argument("--db", default="data/matches.sqlite")
    c.add_argument("--platform", default="na1", choices=sorted(PLATFORM_TO_REGION))
    c.add_argument("--tiers", nargs="+", default=["challenger", "grandmaster"])
    c.add_argument("--max-matches", type=_positive_int, default=2000)
    c.add_argument("--matches-per-player", type=_positive_int, default=20)
    c.add_argument("--snowball", action="store_true", help="also crawl players met in lobbies")
    c.add_argument("--set", type=int, help="only count matches from this TFT set number")
    c.add_argument("--workers", type=_positive_int, default=8, help="parallel request threads")
    c.set_defaults(func=cmd_crawl)

    t = sub.add_parser("train", help="train and evaluate against baselines")
    t.add_argument("--db", default="data/matches.sqlite")
    t.add_argument("--set", type=int)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", help="write metrics JSON here")
    t.set_defaults(func=cmd_train)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return args.func(args)
