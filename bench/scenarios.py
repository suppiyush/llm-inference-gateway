"""What each benchmark runs. These settings were committed before the first real run.

Worker capacity below is a rough calculation from the simulator's settings, used only to
choose sensible request rates.
"""

from dataclasses import dataclass, field

REPEATS = 5
WARMUP_S = 5.0  # requests sent in this time are not counted
MEASURE_S = 30.0

# A run is thrown away and repeated if the test machine itself was too slow.
MAX_SEND_DELAY_P99_S = 0.020
MAX_CPU_PERCENT = 75.0


@dataclass(frozen=True)
class Traffic:
    """Requests arriving at random times at a fixed average rate, whatever the replies do."""

    user: str
    per_second: float
    prompt_tokens: tuple[int, int]
    output_tokens: tuple[int, int]
    long_share: float = 0.0  # share of requests that use `long_prompt_tokens` instead
    long_prompt_tokens: tuple[int, int] = (0, 0)
    shared_prefixes: int = 0  # number of different system prompts
    prefix_tokens: int = 0


@dataclass(frozen=True)
class Variant:
    name: str
    traffic: tuple[Traffic, ...]
    workers: tuple[dict, ...]
    gateway: dict = field(default_factory=dict)
    kill_a_worker: bool = False  # a third of the way in; it returns after two thirds
    also_direct: bool = False  # send every second request straight to the worker


# One worker manages about 9 requests per second of the mixed traffic below.
WORKER = {"prefill_tokens_per_s": 8000, "token_interval_s": 0.01, "slots": 8}
SLOW = {**WORKER, "speed": 0.4}
NO_CAP = {"max_inflight_per_worker": 64}  # so that only the routing strategy decides


def mixed(per_second: float) -> Traffic:
    """80% short prompts and 20% long ones."""
    return Traffic("alice", per_second, (100, 300), (32, 96), 0.2, (2000, 4000))


def overhead() -> list[Variant]:
    worker = {"prefill_tokens_per_s": 1_000_000, "token_interval_s": 0.01, "slots": 256}
    return [
        Variant(
            f"{rate}rps",
            (Traffic("alice", rate, (100, 100), (20, 20)),),
            (worker,),
            {"max_inflight_per_worker": 256},
            also_direct=True,
        )
        for rate in (10, 60)
    ]


def routing() -> list[Variant]:
    """Mixed short and long prompts at about half of the total capacity."""
    clusters = {
        "one_slow": ((WORKER, WORKER, WORKER, SLOW), 16),
        "all_equal": ((WORKER,) * 4, 18),
    }
    return [
        Variant(
            f"{name}-{strategy}",
            (mixed(rate),),
            workers,
            {**NO_CAP, "strategy": strategy},
        )
        for name, (workers, rate) in clusters.items()
        for strategy in ("round_robin", "least_busy", "latency", "least_work")
    ]


def long_answers() -> list[Variant]:
    """Answers of up to 512 tokens at about half of the total capacity.

    Answers end at a random 20% to 100% of `max_tokens`, so no strategy can know their length.
    Unlike in `routing`, the gateway keeps its normal limit of 8 requests per worker.
    """
    early = {"min_output_share": 0.2}
    clusters = {
        "one_slow": (({**WORKER, **early},) * 3 + ({**SLOW, **early},), 5.5),
        "all_equal": (({**WORKER, **early},) * 4, 6.5),
    }
    return [
        Variant(
            f"{name}-{strategy}",
            (Traffic("alice", rate, (100, 300), (64, 512), 0.2, (2000, 4000)),),
            workers,
            {"strategy": strategy},
        )
        for name, (workers, rate) in clusters.items()
        for strategy in ("round_robin", "least_busy", "least_work", "fastest_finish")
    ]


def prefix() -> list[Variant]:
    """12 system prompts of 3000 tokens, some more popular than others.

    `small_cache`: a worker can remember about 5 of them. `large_cache`: all of them.
    """
    return [
        Variant(
            f"{name}-{strategy}",
            (Traffic("alice", 8, (100, 100), (32, 32), shared_prefixes=12, prefix_tokens=3000),),
            ({**WORKER, "cache_blocks": blocks},) * 4,
            {**NO_CAP, "strategy": strategy},
        )
        for name, blocks in (("small_cache", 250), ("large_cache", 5000))
        for strategy in ("least_busy", "latency", "prefix")
    ]


def kill() -> list[Variant]:
    """Kill one of three workers, adding one protection at a time.

    Health checks are always on. They need up to 4 seconds to notice.
    """
    protections = {
        "health_checks_only": {"max_attempts": 1, "breaker_failures": 1_000_000},
        "plus_breaker": {"max_attempts": 1},
        "plus_breaker_and_failover": {"max_attempts": 3},
    }
    return [
        Variant(
            name,
            (mixed(14),),
            (WORKER,) * 3,
            {"max_inflight_per_worker": 16, "strategy": "least_busy", **settings},
            kill_a_worker=True,
        )
        for name, settings in protections.items()
    ]


def flood() -> list[Variant]:
    """Three normal users, and one who sends about three times what the workers can take."""
    normal = tuple(Traffic(f"normal{i}", 1, (200, 200), (32, 32)) for i in (1, 2, 3))
    heavy = Traffic("heavy", 60, (200, 200), (64, 64))
    fifo = {"fair": False, "max_queue": 200, "max_queue_per_user": 200}
    fair = {"fair": True, "max_queue": 200, "max_queue_per_user": 50}
    limits = {"tokens_per_minute": 60_000}
    return [
        Variant("no_flood", normal, (WORKER,) * 2, fifo),
        Variant("flood-fifo", (*normal, heavy), (WORKER,) * 2, fifo),
        Variant("flood-fair", (*normal, heavy), (WORKER,) * 2, fair),
        Variant("flood-fair_and_limits", (*normal, heavy), (WORKER,) * 2, {**fair, **limits}),
    ]


SCENARIOS = {
    "overhead": overhead,
    "routing": routing,
    "long_answers": long_answers,
    "prefix": prefix,
    "kill": kill,
    "flood": flood,
}
