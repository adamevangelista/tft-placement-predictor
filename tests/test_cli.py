from tftpp.cli import format_crawl_summary
from tftpp.riot_client import RequestStats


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
