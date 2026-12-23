"""What the gateway knows about each worker, and the health checks that keep it current."""

import asyncio
import logging
import time
from collections import OrderedDict

import httpx

from gateway.breaker import CircuitBreaker

log = logging.getLogger("gateway")

TTFT_WEIGHT = 0.3  # how much one new measurement moves the average


class Worker:
    def __init__(self, index: int, url: str, breaker: CircuitBreaker) -> None:
        self.index = index
        self.url = url
        self.name = url.split("://")[-1]
        self.breaker = breaker
        self.healthy = False  # until the first health check passes
        self.failed_checks = 0
        self.inflight = 0
        self.ttft: float | None = None  # moving average, in seconds
        self.ttft_updated_at = 0.0
        # Used by least-work routing: prompt tokens sent to this worker that have not led to
        # a first token yet, and averages that give the time it needs per prompt token.
        self.pending_tokens = 0
        self.average_wait = 0.0
        self.average_tokens = 0.0
        self.prefixes: OrderedDict[int, None] = OrderedDict()  # used by prefix routing

    def available(self) -> bool:
        return self.healthy and self.breaker.allows_request()

    def record_ttft(self, seconds: float, tokens_ahead: int = 1) -> None:
        """`tokens_ahead` is the prompt text the worker had to read first, this one included."""
        self.average_wait += TTFT_WEIGHT * (seconds - self.average_wait)
        self.average_tokens += TTFT_WEIGHT * (tokens_ahead - self.average_tokens)
        if self.ttft is None:
            self.ttft = seconds
        else:
            self.ttft += TTFT_WEIGHT * (seconds - self.ttft)
        self.ttft_updated_at = time.monotonic()

    def record_check(self, passed: bool, failures_allowed: int) -> None:
        self.failed_checks = 0 if passed else self.failed_checks + 1
        was_healthy = self.healthy
        if passed:
            self.healthy = True
        elif self.failed_checks >= failures_allowed:
            self.healthy = False
        if self.healthy != was_healthy:
            log.warning("worker=%s healthy=%s", self.name, self.healthy)


async def check_all(
    workers: list[Worker], client: httpx.AsyncClient, timeout_s: float, failures_allowed: int
) -> None:
    async def check(worker: Worker) -> None:
        try:
            async with asyncio.timeout(timeout_s):
                passed = (await client.get(f"{worker.url}/health")).status_code == 200
        except (httpx.HTTPError, TimeoutError):
            passed = False
        worker.record_check(passed, failures_allowed)

    await asyncio.gather(*(check(worker) for worker in workers))
