"""Real servers on real sockets, all inside the test's own event loop."""

import asyncio
import contextlib
import json
import time
from contextlib import asynccontextmanager

import httpx
import uvicorn

from gateway.config import Settings
from gateway.main import create_app as create_gateway
from simworker.app import create_app as create_worker
from simworker.engine import SimConfig

KEYS = "alice-key:alice,bob-key:bob"
FAST = {"prefill_tokens_per_s": 100_000.0, "token_interval_s": 0.005}


@asynccontextmanager
async def serve(app):
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    config.timeout_graceful_shutdown = 1
    server = uvicorn.Server(config)
    server.capture_signals = contextlib.nullcontext
    task = asyncio.create_task(server.serve())
    while not server.started:
        if task.done():
            task.result()
        await asyncio.sleep(0.005)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


class Cluster:
    """A gateway, its simulated workers, and a client that is signed in as alice."""

    def __init__(self, url, gateway, engines, client) -> None:
        self.url = url
        self.gateway = gateway
        self.engines = engines
        self.client = client

    def metric(self, name: str, **labels) -> float:
        value = self.gateway.metrics.registry.get_sample_value(f"gateway_{name}", labels)
        return value or 0.0

    async def chat(self, content="hello", key="alice-key", **fields) -> httpx.Response:
        body = {"model": "sim-model", "messages": [{"role": "user", "content": content}]}
        body |= {"max_tokens": 5, **fields}
        return await self.client.post(
            "/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"}
        )

    async def assert_nothing_leaked(self) -> None:
        """The client can see the end of an answer just before the gateway has cleaned up."""

        def clean() -> bool:
            scheduler = self.gateway.scheduler
            busy = any(w.inflight or w.pending_tokens for w in self.gateway.workers)
            return not (busy or len(scheduler.queue) or scheduler.retries)

        await eventually(clean)


@asynccontextmanager
async def cluster(workers=1, extra_urls=(), worker_config=None, **settings):
    """`worker_config` is one dict for all workers, or a list with one dict per worker."""
    configs = worker_config if isinstance(worker_config, list) else [worker_config or {}] * workers
    apps = [create_worker(SimConfig(**{**FAST, **config}), "sim-model") for config in configs]
    async with contextlib.AsyncExitStack() as stack:
        urls = [await stack.enter_async_context(serve(app)) for app in apps]
        options = {"api_keys": KEYS, "strategy": "round_robin", "health_interval_s": 0.1}
        options |= {"workers": ",".join([*extra_urls, *urls]), **settings}
        app = create_gateway(Settings(**options))
        url = await stack.enter_async_context(serve(app))
        client = httpx.AsyncClient(
            base_url=url, headers={"Authorization": "Bearer alice-key"}, timeout=10, trust_env=False
        )
        await stack.enter_async_context(client)
        engines = [worker.state.engine for worker in apps]
        yield Cluster(url, app.state.gateway, engines, client)


@asynccontextmanager
async def scripted_worker(*steps):
    """A worker that answers every chat request with exactly these bytes.

    A step is bytes to send, or a number of seconds to wait. The connection then closes.
    """

    async def handle(reader, writer):
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode()
            if head.startswith("GET"):
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
                return
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n")
            writer.write(b"Connection: close\r\n\r\n")
            for step in steps:
                if isinstance(step, bytes):
                    writer.write(step)
                    await writer.drain()
                else:
                    await asyncio.sleep(step)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    finally:
        server.close()


def event(content=None, **fields) -> bytes:
    """One SSE event holding a chat chunk."""
    chunk = {"choices": [{"index": 0, "delta": {}, "finish_reason": None}]}
    if content is not None:
        chunk["choices"][0]["delta"]["content"] = content
    return b"data: " + json.dumps(chunk | fields).encode() + b"\n\n"


ROLE = event(choices=[{"index": 0, "delta": {"role": "assistant", "content": ""}}])
DONE = b"data: [DONE]\n\n"


def read_events(text: str) -> list:
    """Split a finished SSE body into parsed events ("[DONE]" stays a string)."""
    data = [part.removeprefix("data: ") for part in text.split("\n\n") if part]
    return [item if item == "[DONE]" else json.loads(item) for item in data]


def text_of(events: list) -> str:
    chunks = [e for e in events if isinstance(e, dict) and e.get("choices")]
    return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)


async def eventually(condition, timeout=3.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition was not met in time"
        await asyncio.sleep(0.01)
