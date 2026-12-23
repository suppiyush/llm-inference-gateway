from collections import Counter

import pytest

from gateway.breaker import CircuitBreaker
from gateway.routing import LatencyAware, LeastBusy, PrefixAware, RoundRobin, prefix_blocks
from gateway.workers import Worker


@pytest.fixture
def workers():
    return [Worker(i, f"http://w{i}", CircuitBreaker()) for i in range(3)]


def names(router, workers, count, blocks=()):
    return [router.choose(workers, list(blocks)).name for _ in range(count)]


def test_round_robin_takes_turns_and_skips_missing_workers(workers):
    router = RoundRobin()
    assert names(router, workers, 4) == ["w0", "w1", "w2", "w0"]
    assert names(router, [workers[0], workers[2]], 3) == ["w2", "w0", "w2"]


def test_least_busy_picks_the_fewest_in_progress(workers):
    for worker, inflight in zip(workers, (3, 1, 2), strict=True):
        worker.inflight = inflight
    assert names(LeastBusy(), workers, 1) == ["w1"]


def test_least_busy_shares_ties(workers):
    assert set(names(LeastBusy(), workers, 3)) == {"w0", "w1", "w2"}


class TestLatencyAware:
    def router(self, now=0.0):
        self.now = now
        return LatencyAware(half_life_s=10, clock=lambda: self.now)

    def measured(self, workers, *ttfts):
        for worker, ttft in zip(workers, ttfts, strict=True):
            worker.ttft, worker.ttft_updated_at = ttft, 0.0

    def test_prefers_the_faster_worker(self, workers):
        self.measured(workers, 0.5, 0.1, 0.5)
        assert names(self.router(), workers, 1) == ["w1"]

    def test_load_can_outweigh_speed(self, workers):
        self.measured(workers, 0.2, 0.1, 0.2)
        workers[1].inflight = 5
        assert names(self.router(), workers, 1) != ["w1"]

    def test_a_worker_without_data_is_neither_starved_nor_flooded(self, workers):
        """A worker with no data must get a normal share: some requests, but not all."""
        self.measured(workers, 0.2, 0.2, None)
        router = self.router()
        picked = Counter()
        for _ in range(30):
            worker = router.choose(workers, [])
            worker.inflight += 1
            picked[worker.name] += 1
        assert picked == {"w0": 10, "w1": 10, "w2": 10}

    def test_a_slow_worker_is_tried_again_later(self, workers):
        """Otherwise a worker that has recovered would never get traffic again."""
        self.measured(workers, 0.1, 0.1, 5.0)
        workers[0].inflight = workers[1].inflight = 1
        router = self.router()
        assert "w2" not in names(router, workers, 3)
        self.now = 100
        assert names(router, workers, 1) == ["w2"]


class TestPrefixAware:
    long_prompt = prefix_blocks("system prompt " * 200)

    def test_same_prefix_returns_to_the_same_worker(self, workers):
        assert len(set(names(PrefixAware(), workers, 5, self.long_prompt))) == 1

    def test_a_popular_prefix_does_not_overload_one_worker(self, workers):
        router = PrefixAware()
        for _ in range(30):
            router.choose(workers, self.long_prompt).inflight += 1
        assert max(w.inflight for w in workers) <= 13  # an even share would be 10

    def test_unknown_prefix_goes_to_the_least_busy(self, workers):
        workers[0].inflight = workers[1].inflight = 1
        assert names(PrefixAware(), workers, 1, self.long_prompt) == ["w2"]


def test_prefix_blocks_match_only_from_the_start():
    shared = "a" * 512
    one, two = prefix_blocks(shared + "b" * 256), prefix_blocks(shared + "c" * 256)
    assert one[:2] == two[:2]
    assert one[2] != two[2]
    assert prefix_blocks("x" + shared)[0] != prefix_blocks(shared)[0]
    assert prefix_blocks("short") == []
