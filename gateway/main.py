"""The gateway's HTTP API and start-up."""

import asyncio
import logging
import re
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException

from gateway.breaker import CircuitBreaker
from gateway.config import Settings
from gateway.errors import ApiError, server_error
from gateway.limits import RateLimiter
from gateway.metrics import Metrics
from gateway.proxy import Proxy, read_job
from gateway.routing import make_router
from gateway.scheduler import Scheduler
from gateway.workers import Worker, check_all


class Gateway:
    """Everything one gateway process holds in memory."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.users_by_key = settings.users_by_key()
        if not self.users_by_key:
            raise ValueError("Set GATEWAY_API_KEYS, for example: my-key:alice")
        self.workers = [
            Worker(i, url, CircuitBreaker(settings.breaker_failures, settings.breaker_open_s))
            for i, url in enumerate(settings.worker_urls())
        ]
        self.metrics = Metrics(
            [w.name for w in self.workers], sorted(set(self.users_by_key.values()))
        )
        self.scheduler = Scheduler(
            self.workers,
            make_router(settings.strategy, settings.latency_half_life_s),
            settings.max_inflight_per_worker,
            settings.max_queue,
            settings.max_queue_per_user,
            settings.queue_timeout_s,
            settings.fair,
        )
        self.limits = RateLimiter(
            settings.redis_url,
            settings.requests_per_minute,
            settings.tokens_per_minute,
            self.metrics,
        )
        self.client = httpx.AsyncClient(
            # The proxy sets its own timeouts, except for connecting.
            timeout=httpx.Timeout(None, connect=settings.connect_timeout_s),
            # Drop idle connections before the worker does (uvicorn waits 5 seconds).
            limits=httpx.Limits(max_connections=None, keepalive_expiry=2.0),
            trust_env=False,
        )
        self.proxy = Proxy(settings, self.scheduler, self.limits, self.metrics, self.client)

    def user(self, request: Request) -> str:
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        user = self.users_by_key.get(key.strip()) if scheme.lower() == "bearer" else None
        if user is None:
            raise ApiError(
                401, "invalid_api_key", "Missing or wrong API key.", type="authentication_error"
            )
        return user

    async def check_workers(self) -> None:
        s = self.settings
        await check_all(self.workers, self.client, s.health_timeout_s, s.health_failures)
        self.scheduler.dispatch()  # a worker may have recovered

    async def check_forever(self) -> None:
        while True:
            await asyncio.sleep(self.settings.health_interval_s)
            await self.check_workers()

    async def close(self) -> None:
        await self.proxy.drain()
        for worker in self.workers:
            if worker.lookup:
                worker.lookup.cancel()
        await self.client.aclose()
        await self.limits.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    gateway = Gateway(settings or Settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await gateway.check_workers()
        checks = asyncio.create_task(gateway.check_forever())
        yield
        checks.cancel()
        await gateway.close()

    app = FastAPI(title="LLM gateway", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.gateway = gateway

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        request_id = clean_request_id(request.headers.get("x-request-id"))
        try:
            user = gateway.user(request)
            default = gateway.settings.default_max_tokens
            job = read_job(await request.body(), request_id, user, default)
            response = await gateway.proxy.handle(request, job)
        except ApiError as error:
            response = error.response()
        response.headers["X-Request-Id"] = request_id
        return response

    @app.get("/v1/models")
    async def models(request: Request) -> Response:
        gateway.user(request)
        headers = {}
        if gateway.settings.worker_api_key:
            headers["Authorization"] = f"Bearer {gateway.settings.worker_api_key}"
        # Every worker serves the same model, so any of them can answer.
        for worker in filter(Worker.available, gateway.workers):
            try:
                reply = await gateway.client.get(
                    f"{worker.address}/v1/models",
                    headers={"Host": worker.name, **headers},
                    timeout=5,
                )
            except httpx.HTTPError:
                continue
            if reply.status_code == 200:
                return JSONResponse(reply.json())
        raise server_error(503, "no_worker_available", "No worker is available.", retry_after=2)

    @app.get("/health")
    async def health() -> dict:
        """Says that the gateway itself is up, and how it sees each worker."""
        workers = [
            {"worker": w.name, "healthy": w.healthy, "circuit": w.breaker.state}
            for w in gateway.workers
        ]
        return {"status": "ok", "strategy": gateway.settings.strategy, "workers": workers}

    @app.get("/stats")
    async def stats(request: Request) -> dict:
        """What the gateway knows right now, for a quick look without Grafana."""
        gateway.user(request)
        return {
            "strategy": gateway.settings.strategy,
            "waiting": waiting_requests(gateway),
            "in_progress": sum(w.inflight for w in gateway.workers),
            "workers": [worker_stats(gateway, w) for w in gateway.workers],
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        body = gateway.metrics.render(gateway.workers, waiting_requests(gateway))
        return Response(body, media_type="text/plain; version=0.0.4")

    @app.exception_handler(ApiError)
    async def on_api_error(request: Request, error: ApiError) -> Response:
        return error.response()

    @app.exception_handler(HTTPException)
    async def on_http_error(request: Request, error: HTTPException) -> Response:
        return ApiError(error.status_code, "invalid_request", str(error.detail)).response()

    @app.exception_handler(Exception)
    async def on_bug(request: Request, error: Exception) -> Response:
        return server_error(500, "internal_error", "The gateway hit an internal error.").response()

    return app


def waiting_requests(gateway: Gateway) -> int:
    return len(gateway.scheduler.queue) + len(gateway.scheduler.retries)


def worker_stats(gateway: Gateway, worker: Worker) -> dict:
    """Speeds are recent averages from streamed answers, or null before the first one."""
    pace = worker.writing.per_token
    return {
        "worker": worker.name,
        "healthy": worker.healthy,
        "circuit": worker.breaker.state,
        "in_progress": worker.inflight,
        "ttft_ms": None if worker.ttft is None else round(worker.ttft * 1000, 1),
        "tokens_per_second_per_answer": round(1 / pace, 1) if pace else None,
        **gateway.metrics.worker_totals(worker.name),
    }


def clean_request_id(value: str | None) -> str:
    """Keep the caller's ID only if it is safe to copy into logs and headers."""
    if value and re.fullmatch(r"[A-Za-z0-9._-]{1,100}", value):
        return value
    return uuid.uuid4().hex


def app() -> FastAPI:
    """Used by: uvicorn gateway.main:app --factory"""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return create_app()
