"""What the gateway knows about each worker, and the health checks that keep it current."""

import asyncio
import logging
import socket
import time
from collections import OrderedDict
from urllib.parse import urlsplit

import httpx

from gateway.breaker import CircuitBreaker

log = logging.getLogger("gateway")

WEIGHT = 0.3  # how much one new measurement moves the average


class Pace:
    """Recent seconds per token: a moving average of the time over one of the tokens."""

    def __init__(self) -> None:
        self.seconds = 0.0
        self.tokens = 0.0
        self.updated_at = 0.0

    def record(self, seconds: float, tokens: int) -> None:
        self.seconds += WEIGHT * (seconds - self.seconds)
        self.tokens += WEIGHT * (tokens - self.tokens)
        self.updated_at = time.monotonic()

    @property
    def per_token(self) -> float | None:
        return self.seconds / self.tokens if self.tokens else None


class Worker:
    def __init__(self, index: int, url: str, breaker: CircuitBreaker) -> None:
        self.index = index
        self.url = url
        self.name = url.split("://")[-1]
        self.address = url  # the same URL, with an IP address once it has been looked up
        self.lookup: asyncio.Task | None = None
        self.breaker = breaker
        self.healthy = False  # until the first health check passes
        self.failed_checks = 0
        self.inflight = 0
        self.ttft: float | None = None  # moving average, in seconds
        self.ttft_updated_at = 0.0
        self.pending_tokens = 0  # prompt tokens sent here with no first token back yet
        self.reading = Pace()  # prompt tokens, used by least-work and fastest-finish routing
        self.writing = Pace()  # output tokens of one answer, used by fastest-finish routing
        self.prefixes: OrderedDict[int, None] = OrderedDict()  # used by prefix routing

    def available(self) -> bool:
        return self.healthy and self.breaker.allows_request()

    def refresh_address(self) -> asyncio.Task:
        """Look up the worker's name in the background, one lookup at a time.

        Requests never wait for a lookup. When a container dies, looking up its name can take
        seconds, and all lookups share a few threads. If requests did their own, one dead
        worker could make connections to every healthy worker time out.
        """
        if self.lookup is None or self.lookup.done():
            self.lookup = asyncio.create_task(self._look_up())
        return self.lookup

    async def _look_up(self) -> None:
        parts = urlsplit(self.url)
        if parts.scheme != "http":
            return  # an HTTPS certificate needs the name
        loop = asyncio.get_running_loop()
        try:
            found = await loop.getaddrinfo(
                parts.hostname, parts.port or 80, type=socket.SOCK_STREAM
            )
        except OSError:
            return  # keep the last known address
        found.sort(key=lambda entry: entry[0] != socket.AF_INET)  # IPv4 first
        host, port = found[0][4][:2]
        self.address = f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"

    def record_ttft(self, seconds: float, tokens_ahead: int = 1) -> None:
        """`tokens_ahead` is the prompt text the worker had to read first, this one included."""
        self.reading.record(seconds, tokens_ahead)
        if self.ttft is None:
            self.ttft = seconds
        else:
            self.ttft += WEIGHT * (seconds - self.ttft)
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
                lookup = worker.refresh_address()
                if not worker.healthy:
                    await asyncio.shield(lookup)  # it may have come back somewhere else
                reply = await client.get(f"{worker.address}/health", headers={"Host": worker.name})
                passed = reply.status_code == 200
        except (httpx.HTTPError, TimeoutError):
            passed = False
        worker.record_check(passed, failures_allowed)

    await asyncio.gather(*(check(worker) for worker in workers))
