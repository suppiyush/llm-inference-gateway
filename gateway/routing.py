"""Routing strategies. Each one picks a worker from those that can take a request now."""

import math
import time
from collections.abc import Callable

from gateway.workers import Pace, Worker

BLOCK_CHARS = 256  # about 64 tokens, the block size of vLLM's prefix cache
MAX_REMEMBERED_BLOCKS = 4096  # per worker


class RoundRobin:
    """Take turns, ignoring load and speed."""

    def __init__(self) -> None:
        self.last = -1

    def choose(self, candidates: list[Worker], ticket) -> Worker:
        after_last = [w for w in candidates if w.index > self.last]
        worker = min(after_last or candidates, key=lambda w: w.index)
        self.last = worker.index
        return worker


class LeastBusy:
    """Pick the worker with the fewest requests in progress."""

    def __init__(self) -> None:
        self.ties = RoundRobin()

    def choose(self, candidates: list[Worker], ticket) -> Worker:
        fewest = min(w.inflight for w in candidates)
        return self.ties.choose([w for w in candidates if w.inflight == fewest], ticket)


class LatencyAware:
    """Pick the lowest (recent TTFT x requests in progress).

    A worker that looked slow gets few requests, so its measurement could stay bad for ever
    after it recovers. To avoid that, an old measurement drifts back towards the best
    worker's, which earns the worker a new request and therefore a new measurement.
    """

    def __init__(self, half_life_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.half_life_s = half_life_s
        self.clock = clock
        self.ties = LeastBusy()

    def choose(self, candidates: list[Worker], ticket) -> Worker:
        known = [w.ttft for w in candidates if w.ttft is not None]
        best = min(known, default=1.0)

        def score(worker: Worker) -> float:
            return self.expected_ttft(worker, best) * (worker.inflight + 1)

        lowest = min(score(w) for w in candidates)
        return self.ties.choose([w for w in candidates if score(w) <= lowest * 1.0001], ticket)

    def expected_ttft(self, worker: Worker, best: float) -> float:
        if worker.ttft is None:
            return best  # no data yet: assume it is as good as the best one
        age = max(0.0, self.clock() - worker.ttft_updated_at)
        return best + (worker.ttft - best) * 0.5 ** (age / self.half_life_s)


class LeastWork:
    """Pick the worker expected to reach this request's first token soonest:

        (prompt tokens it still has to read, including this one) x (its time per token)

    TTFT alone is a poor guide, because it depends more on the prompt's length than on the
    worker. Dividing by the amount of text separates the two.
    """

    def __init__(self, half_life_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.half_life_s = half_life_s
        self.clock = clock
        self.ties = LeastBusy()

    def choose(self, candidates: list[Worker], ticket) -> Worker:
        expected = self.expected_seconds(candidates, ticket)
        # Paces are measurements, so small differences are treated as a tie.
        soonest = min(expected.values())
        close = [w for w in candidates if expected[w.index] <= soonest * 1.2]
        return self.ties.choose(close, ticket)

    def expected_seconds(self, candidates: list[Worker], ticket) -> dict[int, float]:
        pace = self.current({w.index: w.reading for w in candidates})
        return {
            w.index: pace[w.index] * (w.pending_tokens + ticket.prompt_tokens) for w in candidates
        }

    def current(self, paces: dict[int, Pace]) -> dict[int, float]:
        """Seconds per token. As in LatencyAware, a worker without data counts as the best
        one, and an old measurement drifts back towards the best."""
        best = min((p.per_token for p in paces.values() if p.tokens), default=1.0)
        result = {}
        for index, pace in paces.items():
            age = max(0.0, self.clock() - pace.updated_at)
            measured = pace.per_token if pace.tokens else best
            result[index] = best + (measured - best) * 0.5 ** (age / self.half_life_s)
        return result


class FastestFinish(LeastWork):
    """Pick the worker expected to finish this whole answer soonest:

        time to the first token, as in LeastWork
        + expected length of the answer x the worker's time per output token

    For long answers, most of the time is spent after the first token.
    """

    def expected_seconds(self, candidates: list[Worker], ticket) -> dict[int, float]:
        first_token = super().expected_seconds(candidates, ticket)
        pace = self.current({w.index: w.writing for w in candidates})
        return {i: first_token[i] + pace[i] * ticket.expected_output for i in first_token}


class PrefixAware:
    """Prefer the worker that recently saw the same opening text, unless it is too busy.

    "Too busy" means more than 25% above the average load. Without that limit, one popular
    system prompt would send all traffic to a single worker.
    """

    def __init__(self, load_factor: float = 1.25) -> None:
        self.load_factor = load_factor
        self.fallback = LeastBusy()

    def choose(self, candidates: list[Worker], ticket) -> Worker:
        in_progress = sum(w.inflight for w in candidates) + 1
        limit = math.ceil(self.load_factor * in_progress / len(candidates))
        roomy = [w for w in candidates if w.inflight < limit]
        matches = {w.index: self.matching_blocks(w, ticket.blocks) for w in roomy}
        longest = max(matches.values(), default=0)
        if longest:
            worker = self.fallback.choose([w for w in roomy if matches[w.index] == longest], ticket)
        else:
            worker = self.fallback.choose(candidates, ticket)
        self.remember(worker, ticket.blocks)
        return worker

    @staticmethod
    def matching_blocks(worker: Worker, blocks: list[int]) -> int:
        count = 0
        for block in blocks:
            if block not in worker.prefixes:
                break
            count += 1
        return count

    @staticmethod
    def remember(worker: Worker, blocks: list[int]) -> None:
        for block in blocks:
            worker.prefixes[block] = None
            worker.prefixes.move_to_end(block)
        while len(worker.prefixes) > MAX_REMEMBERED_BLOCKS:
            worker.prefixes.popitem(last=False)


def prefix_blocks(text: str) -> list[int]:
    """Hash the text in blocks. Each hash covers everything before it as well, so two
    prompts share a hash only if they are the same from the start up to that point."""
    blocks, previous = [], 0
    for start in range(0, len(text) - BLOCK_CHARS + 1, BLOCK_CHARS):
        previous = hash((previous, text[start : start + BLOCK_CHARS]))
        blocks.append(previous)
    return blocks


def make_router(strategy: str, latency_half_life_s: float):
    if strategy == "round_robin":
        return RoundRobin()
    if strategy == "least_busy":
        return LeastBusy()
    if strategy == "latency":
        return LatencyAware(latency_half_life_s)
    if strategy == "least_work":
        return LeastWork(latency_half_life_s)
    if strategy == "fastest_finish":
        return FastestFinish(latency_half_life_s)
    if strategy == "prefix":
        return PrefixAware()
    raise ValueError(f"unknown strategy: {strategy}")
