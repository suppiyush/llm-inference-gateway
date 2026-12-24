"""Prometheus metrics. Each gateway has its own registry, which keeps tests independent."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from gateway.breaker import CLOSED, HALF_OPEN, OPEN
from gateway.workers import Worker

SECONDS = (0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 30, 60)
SPEEDS = (1, 5, 10, 20, 30, 40, 50, 75, 100, 200, 500)
OUTCOMES = ("ok", "client_error", "rejected", "failed", "cancelled")
FAILURES = ("connection", "http_5xx", "error_event", "closed_early", "empty_answer")
FAILURES += ("first_token_timeout", "idle_timeout", "total_timeout")
CIRCUIT_VALUES = {CLOSED: 0, HALF_OPEN: 1, OPEN: 2}


class Metrics:
    def __init__(self, workers: list[str], users: list[str]) -> None:
        registry = self.registry = CollectorRegistry()

        def counter(name, text, *labels):
            return Counter(f"gateway_{name}", text, labels, registry=registry)

        def gauge(name, text, *labels):
            return Gauge(f"gateway_{name}", text, labels, registry=registry)

        def histogram(name, text, buckets, *labels):
            return Histogram(f"gateway_{name}", text, labels, registry=registry, buckets=buckets)

        self.requests = counter("requests", "Finished requests", "user", "outcome")
        self.ttft = histogram(
            "ttft_seconds", "Request received to first token, including queueing", SECONDS, "user"
        )
        self.queue_wait = histogram("queue_wait_seconds", "Time waiting for a worker", SECONDS)
        self.tokens = counter("tokens", "Tokens processed", "worker", "kind")
        self.speed = histogram(
            "tokens_per_second", "Output speed of one answer, after its first token", SPEEDS
        )
        self.worker_ttft = histogram(
            "worker_ttft_seconds", "Request sent to a worker, to its first token", SECONDS, "worker"
        )
        self.worker_requests = counter("worker_requests", "Requests sent", "worker")
        self.worker_failures = counter("worker_failures", "Failed attempts", "worker", "reason")
        self.retries = counter("retries", "Requests moved to another worker")
        self.limited = counter("limited", "Requests over a rate limit", "user", "kind")
        self.limits_unavailable = counter("limits_unavailable", "Times that Redis failed")

        # Start these at 0. Prometheus cannot see the first increase of a counter that did not
        # exist before, so the first failure would be missing from the graphs.
        for worker in workers:
            for reason in FAILURES:
                self.worker_failures.labels(worker, reason)
        for user in users:
            for outcome in OUTCOMES:
                self.requests.labels(user, outcome)

        self.queue_length = gauge("queue_length", "Requests waiting for a worker")
        self.worker_inflight = gauge("worker_inflight", "Requests in progress", "worker")
        self.worker_healthy = gauge("worker_healthy", "1 if health checks pass", "worker")
        self.circuit = gauge("circuit_state", "0 closed, 1 half-open, 2 open", "worker")

    def worker_totals(self, worker: str) -> dict[str, int]:
        """Requests sent to one worker, and failed attempts, since the gateway started."""

        def value(name: str, **labels) -> int:
            return int(self.registry.get_sample_value(f"gateway_{name}_total", labels) or 0)

        failed = sum(value("worker_failures", worker=worker, reason=r) for r in FAILURES)
        return {"requests": value("worker_requests", worker=worker), "failed_attempts": failed}

    def render(self, workers: list[Worker], queue_length: int) -> bytes:
        """Gauges are read when Prometheus asks, so they cannot drift from the real state."""
        self.queue_length.set(queue_length)
        for worker in workers:
            self.worker_inflight.labels(worker.name).set(worker.inflight)
            self.worker_healthy.labels(worker.name).set(worker.healthy)
            self.circuit.labels(worker.name).set(CIRCUIT_VALUES[worker.breaker.state])
        return generate_latest(self.registry)
