"""What happens when workers or clients go away."""

import asyncio
import subprocess
import sys

import httpx
import openai
import pytest

from simworker.app import create_app as create_worker
from simworker.engine import SimConfig
from tests.helpers import (
    DONE,
    ROLE,
    cluster,
    event,
    eventually,
    read_events,
    scripted_worker,
    serve,
    text_of,
)

USAGE = event(choices=[], usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3})
DEAD = "http://127.0.0.1:9"  # nothing listens here


# ---- failures before the first token: the client must not notice ---------------------


@pytest.mark.parametrize(
    ("steps", "reason"),
    [
        ((), "closed_early"),
        ((ROLE,), "closed_early"),
        ((ROLE, b'data: {"error": {"message": "boom"}}\n\n', DONE), "error_event"),
        ((ROLE, DONE), "empty_answer"),
        ((ROLE, 30), "first_token_timeout"),
    ],
)
async def test_failover_before_the_first_token(steps, reason):
    async with (
        scripted_worker(*steps) as bad,
        cluster(extra_urls=[bad], first_token_timeout_s=0.3) as c,
    ):
        response = await c.chat(stream=True)
        events = read_events(response.text)
        assert response.status_code == 200
        assert events[-1] == "[DONE]"
        assert len(text_of(events).split()) == 5
        assert sum("role" in e["choices"][0]["delta"] for e in events[:-1]) == 1
        assert response.headers["x-routed-worker"] == c.gateway.workers[1].name
        bad_name = c.gateway.workers[0].name
        assert c.metric("worker_failures_total", worker=bad_name, reason=reason) == 1
        assert c.metric("retries_total") == 1
        await c.assert_nothing_leaked()


@pytest.mark.parametrize("stream", [True, False])
async def test_failover_on_500_and_dropped_connection(stream):
    broken = [{"error_rate_every": 1}, {"die_before_first_token": True}, {}]
    async with cluster(worker_config=broken) as c:
        response = await c.chat(stream=stream)
        assert response.status_code == 200
        assert response.headers["x-routed-worker"] == c.gateway.workers[2].name
        assert c.metric("retries_total") == 2
        first = c.gateway.workers[0].name
        assert c.metric("worker_failures_total", worker=first, reason="http_5xx") == 1
        await c.assert_nothing_leaked()


async def test_all_workers_failing_gives_502():
    async with cluster(workers=2, worker_config={"error_rate_every": 1}) as c:
        for stream in (True, False):
            response = await c.chat(stream=stream)
            assert response.status_code == 502
            assert response.json()["error"]["code"] == "worker_failed"
        await c.assert_nothing_leaked()


async def test_attempts_are_limited():
    async with cluster(workers=4, worker_config={"error_rate_every": 1}, max_attempts=2) as c:
        await c.chat(stream=True)
        assert sum(engine.received for engine in c.engines) == 2


async def test_no_healthy_worker_gives_503_with_retry_after():
    async with cluster(workers=0, extra_urls=[DEAD]) as c:
        response = await c.chat()
        assert response.status_code == 503
        assert response.headers["retry-after"] == "2"


async def test_non_streaming_timeout_is_not_retried():
    slow = {"token_interval_s": 1.0}
    async with cluster(workers=2, worker_config=slow, total_timeout_s=0.2) as c:
        response = await c.chat()
        assert response.status_code == 504
        assert c.metric("retries_total") == 0
        await eventually(lambda: sum(e.cancelled for e in c.engines) == 1)
        await c.assert_nothing_leaked()


# ---- failures after the first token: a clear error, and no retry ------------------------


@pytest.mark.parametrize(
    ("steps", "reason"),
    [
        ((ROLE, event("one "), event("two ")), "closed_early"),
        ((event("one two "), b'data: {"error": {"message": "x"}}\n\n', DONE), "error_event"),
        ((ROLE + event("one ") + event("two "), 30), "idle_timeout"),
    ],
)
async def test_error_event_after_the_first_token(steps, reason):
    async with (
        scripted_worker(*steps) as bad,
        cluster(extra_urls=[bad], idle_timeout_s=0.3) as c,
    ):
        events = read_events((await c.chat(stream=True)).text)
        assert text_of(events) == "one two "
        assert events[-1]["error"]["code"] == "stream_interrupted"
        assert "[DONE]" not in events
        assert c.engines[0].received == 0  # it was not sent to the healthy worker
        bad_name = c.gateway.workers[0].name
        assert c.metric("worker_failures_total", worker=bad_name, reason=reason) == 1
        await c.assert_nothing_leaked()


async def test_official_client_raises_on_an_interrupted_stream():
    async with cluster(worker_config={"die_after_tokens": 3}) as c:
        async with openai.AsyncOpenAI(base_url=f"{c.url}/v1", api_key="alice-key") as client:
            stream = await client.chat.completions.create(
                model="sim-model", messages=[{"role": "user", "content": "x"}], stream=True
            )
            received = 0
            with pytest.raises(openai.APIError, match="before the answer was complete"):
                async for _ in stream:
                    received += 1
            assert received >= 3


async def test_events_split_across_network_packets():
    whole = ROLE + event("one ") + event("two ") + USAGE + DONE
    pieces = []
    for i in range(0, len(whole), 37):
        pieces += [whole[i : i + 37], 0.002]
    async with scripted_worker(*pieces) as worker, cluster(workers=0, extra_urls=[worker]) as c:
        events = read_events((await c.chat(stream=True)).text)
        assert text_of(events) == "one two "
        assert events[-1] == "[DONE]"
        name = c.gateway.workers[0].name
        assert c.metric("tokens_total", worker=name, kind="completion") == 2


async def test_killed_worker_process():
    """A real process, really killed, with one answer started and one still waiting."""
    code = "import uvicorn, simworker.app as a; from simworker.engine import SimConfig as C;"
    code += "s = uvicorn.Server(uvicorn.Config(a.create_app(C(slots=1, token_interval_s=.05),"
    code += "'sim-model'), port=0, log_level='error'));"
    code += "s.config.load(); import asyncio, socket; k = socket.create_server(('127.0.0.1', 0));"
    code += "print(k.getsockname()[1], flush=True); asyncio.run(s.serve([k]))"
    process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        url = f"http://127.0.0.1:{int(process.stdout.readline())}"
        async with cluster(extra_urls=[url], health_interval_s=0.05) as c:
            victim = c.gateway.workers[0]
            await eventually(lambda: victim.healthy, timeout=10)
            c.gateway.workers[1].healthy, checked = False, c.gateway.workers[1].record_check
            c.gateway.workers[1].record_check = lambda *_: None  # hold it back for now
            started = asyncio.create_task(c.chat(stream=True, max_tokens=200))
            await eventually(lambda: victim.ttft is not None)
            waiting = asyncio.create_task(c.chat(stream=True, max_tokens=5))
            await eventually(lambda: victim.inflight == 2)
            c.gateway.workers[1].record_check = checked
            c.gateway.workers[1].healthy = True

            process.kill()
            broken, moved = await asyncio.gather(started, waiting)
            assert read_events(broken.text)[-1]["error"]["code"] == "stream_interrupted"
            assert read_events(moved.text)[-1] == "[DONE]"
            assert moved.headers["x-routed-worker"] == c.gateway.workers[1].name
            await eventually(lambda: not victim.healthy)
            await c.assert_nothing_leaked()
    finally:
        process.kill()
        process.wait()
        process.stdout.close()


# ---- the client goes away ----------------------------------------------------------------


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("when", ["before_first_token", "while_answering"])
async def test_disconnect_stops_the_worker(stream, when):
    slow = {"token_interval_s": 0.05}
    if when == "before_first_token":
        slow["prefill_tokens_per_s"] = 0.5
    async with cluster(worker_config=slow, breaker_failures=1) as c:
        engine = c.engines[0]
        task = asyncio.create_task(c.chat(stream=stream, max_tokens=1000))
        await eventually(lambda: engine.running == 1)
        if when == "while_answering":
            await asyncio.sleep(0.2)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await eventually(lambda: engine.running == 0)
        assert engine.cancelled == 1
        await eventually(lambda: c.metric("requests_total", user="alice", outcome="cancelled"))
        assert c.gateway.workers[0].available()  # not the worker's fault
        await c.assert_nothing_leaked()


async def test_repeated_disconnects_do_not_use_up_slots():
    config = {"token_interval_s": 0.05}
    async with cluster(worker_config=config, max_inflight_per_worker=2) as c:
        for i in range(12):
            body = {"model": "sim-model", "messages": [{"role": "user", "content": "x"}]}
            body |= {"stream": True, "max_tokens": 1000}
            async with c.client.stream("POST", "/v1/chat/completions", json=body) as response:
                if i % 2:  # leave straight after the headers, or after some output
                    await anext(response.aiter_raw())
        await eventually(lambda: c.gateway.workers[0].inflight == 0)
        assert (await c.chat()).status_code == 200


async def test_disconnect_while_queued():
    config = {"token_interval_s": 0.05}
    async with cluster(worker_config=config, max_inflight_per_worker=1) as c:
        first = asyncio.create_task(c.chat(max_tokens=20))
        await eventually(lambda: c.engines[0].running == 1)
        queued = asyncio.create_task(c.chat())
        await eventually(lambda: len(c.gateway.scheduler.queue) == 1)
        queued.cancel()
        await eventually(lambda: len(c.gateway.scheduler.queue) == 0)
        assert (await first).status_code == 200
        assert c.engines[0].received == 1
        await c.assert_nothing_leaked()


# ---- health checks and circuit breaker -----------------------------------------------------


async def test_breaker_stops_traffic_and_recovers():
    configs = [{"error_rate_every": 1}, {}]
    options = {"breaker_failures": 2, "breaker_open_s": 0.4}
    async with cluster(worker_config=configs, **options) as c:
        bad = c.engines[0]
        for _ in range(8):
            assert (await c.chat()).status_code == 200
        assert bad.received == 2  # then the circuit opened, although /health still passes
        assert c.gateway.workers[0].healthy
        assert c.gateway.workers[0].breaker.state == "open"

        bad.config.error_rate_every = 0
        await asyncio.sleep(0.5)
        for _ in range(4):
            assert (await c.chat()).status_code == 200
        assert c.gateway.workers[0].breaker.state == "closed"
        assert bad.received > 2


async def test_unhealthy_worker_gets_no_traffic_until_it_recovers():
    async with cluster(workers=2) as c:
        c.engines[0].config.healthy = False
        await eventually(lambda: not c.gateway.workers[0].healthy)
        for _ in range(4):
            await c.chat()
        assert c.engines[0].received == 0
        c.engines[0].config.healthy = True
        await eventually(lambda: c.gateway.workers[0].healthy)
        for _ in range(4):
            await c.chat()
        assert c.engines[0].received == 2


async def test_queued_request_continues_when_a_worker_recovers():
    config = {"token_interval_s": 0.05}
    async with cluster(workers=2, worker_config=config, max_inflight_per_worker=1) as c:
        c.engines[1].config.healthy = False
        await eventually(lambda: not c.gateway.workers[1].healthy)
        first = asyncio.create_task(c.chat(max_tokens=40))
        await eventually(lambda: c.engines[0].running == 1)
        second = asyncio.create_task(c.chat(max_tokens=2))
        await eventually(lambda: len(c.gateway.scheduler.queue) == 1)
        c.engines[1].config.healthy = True
        response = await second
        assert response.headers["x-routed-worker"] == c.gateway.workers[1].name
        assert not first.done()
        await first


async def test_slow_name_lookups_do_not_affect_healthy_workers(monkeypatch):
    """When a container dies, looking up its name can take seconds, and lookups share a few
    threads. So one dead worker could make requests to all the others time out."""
    loop = asyncio.get_running_loop()
    real_lookup = loop.getaddrinfo
    stuck = False

    async def lookup(host, *args, **options):
        if stuck:
            await asyncio.sleep(3600)
        return await real_lookup("127.0.0.1", *args, **options)

    async with serve(create_worker(SimConfig(), "sim-model")) as worker:
        monkeypatch.setattr(loop, "getaddrinfo", lookup)
        url = worker.replace("127.0.0.1", "worker.test")
        async with cluster(workers=0, extra_urls=[url], connect_timeout_s=0.3) as c:
            assert (await c.chat()).status_code == 200
            stuck = True
            await asyncio.sleep(2.2)  # until the open connection is too old to be used again
            assert (await c.chat()).status_code == 200
            assert c.gateway.workers[0].healthy


async def test_gateway_starts_while_workers_are_down():
    async with cluster(workers=1, extra_urls=[DEAD]) as c:
        assert (await c.chat()).status_code == 200
        with pytest.raises(httpx.ConnectError):
            await c.client.get(f"{DEAD}/health")


async def test_shutdown_does_not_spin_when_cleanup_has_just_finished():
    """Waiting for tasks that are already done must still let the event loop run."""
    async with cluster() as c:
        proxy = c.gateway.proxy
        done = asyncio.create_task(asyncio.sleep(0))
        await asyncio.wait({done})
        proxy.background.add(done)
        await proxy.drain()  # used to loop for ever, blocking everything
        assert not proxy.background
