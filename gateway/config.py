"""Settings, read from GATEWAY_* environment variables."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Strategy = Literal["round_robin", "least_busy", "latency", "least_work", "fastest_finish", "prefix"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GATEWAY_", extra="ignore")

    # Workers, separated by commas
    workers: str = "http://localhost:8001"
    worker_api_key: str = ""
    # "key:user" pairs, separated by commas
    api_keys: str = ""

    # Routing
    strategy: Strategy = "least_busy"  # the only choice that needs no measurements
    max_inflight_per_worker: int = 8
    latency_half_life_s: float = 10.0  # how fast an old TTFT measurement is forgotten

    # Timeouts and retries
    connect_timeout_s: float = 2.0
    first_token_timeout_s: float = 30.0
    idle_timeout_s: float = 15.0  # longest gap between two chunks
    total_timeout_s: float = 300.0  # for a non-streaming answer
    max_attempts: int = 3

    # Health checks and circuit breaker
    health_interval_s: float = 2.0
    health_timeout_s: float = 1.0
    health_failures: int = 2
    breaker_failures: int = 3
    breaker_open_s: float = 10.0

    # Queue
    fair: bool = True  # False: plain first come, first served
    max_queue: int = 200
    max_queue_per_user: int = 50
    queue_timeout_s: float = 30.0

    # Per-user limits. They need Redis; 0 means no limit.
    redis_url: str = ""
    requests_per_minute: int = 0
    tokens_per_minute: int = 0
    default_max_tokens: int = 256  # assumed when a request does not set a maximum

    def worker_urls(self) -> list[str]:
        return [url.strip().rstrip("/") for url in self.workers.split(",") if url.strip()]

    def users_by_key(self) -> dict[str, str]:
        users = {}
        for pair in filter(None, (p.strip() for p in self.api_keys.split(","))):
            key, _, user = pair.rpartition(":")
            if not key or not user:
                raise ValueError("GATEWAY_API_KEYS must look like key1:alice,key2:bob")
            users[key] = user
        return users
