import asyncio

import openai
import pytest

from tests.helpers import cluster, eventually, read_events, text_of


def sdk(c, key="alice-key"):
    return openai.AsyncOpenAI(base_url=f"{c.url}/v1", api_key=key, max_retries=0)


async def test_official_client_only_needs_url_and_key():
    async with cluster() as c, sdk(c) as client:
        messages = [{"role": "user", "content": "hello"}]
        models = await client.models.list()
        model = models.data[0].id
        answer = await client.chat.completions.create(model=model, messages=messages, max_tokens=5)
        assert answer.usage.completion_tokens == 5

        stream = await client.chat.completions.create(
            model=model, messages=messages, max_completion_tokens=5, stream=True
        )
        text = "".join([chunk.choices[0].delta.content or "" async for chunk in stream])
        assert text == answer.choices[0].message.content
        await c.assert_nothing_leaked()


async def test_usage_chunk_only_reaches_clients_that_asked():
    async with cluster() as c:
        plain = read_events((await c.chat(stream=True)).text)
        assert all(e == "[DONE]" or e["choices"] for e in plain)
        assert plain[-1] == "[DONE]"

        asked = await c.chat(stream=True, stream_options={"include_usage": True})
        assert read_events(asked.text)[-2]["usage"]["completion_tokens"] == 5
        # The gateway counted both answers, whether or not the client asked.
        worker = c.gateway.workers[0].name
        assert c.metric("tokens_total", worker=worker, kind="completion") == 10


async def test_tokens_arrive_as_they_are_made():
    """Buffering anywhere would make all the chunks arrive together."""
    import time

    async with cluster(worker_config={"token_interval_s": 0.05}) as c:
        arrivals = []
        body = {"model": "sim-model", "messages": [{"role": "user", "content": "x"}]}
        body |= {"stream": True, "max_tokens": 8}
        async with c.client.stream("POST", "/v1/chat/completions", json=body) as response:
            async for _ in response.aiter_raw():
                arrivals.append(time.perf_counter())
        assert len(arrivals) >= 6
        assert arrivals[-1] - arrivals[0] > 0.2


@pytest.mark.parametrize("header", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "x"}])
async def test_bad_keys_are_refused(header):
    async with cluster() as c:
        c.client.headers.pop("Authorization")
        for method, path in (("POST", "/v1/chat/completions"), ("GET", "/v1/models")):
            response = await c.client.request(method, path, headers=header, json={})
            assert response.status_code == 401
            assert response.json()["error"]["code"] == "invalid_api_key"


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        b'{"messages": [{"role": "user", "content": "x"}]}',
        b'{"model": "m", "messages": []}',
        b'{"model": "m", "messages": ["x"]}',
        b'{"model": "m", "messages": [{}], "max_tokens": -1}',
        b'{"model": "m", "messages": [{}], "max_tokens": true}',
        b'{"model": "m", "messages": [{}], "stream": "yes"}',
    ],
)
async def test_invalid_bodies_get_an_openai_style_400(body):
    async with cluster() as c:
        response = await c.client.post("/v1/chat/completions", content=body)
        assert response.status_code == 400
        assert set(response.json()["error"]) == {"message", "type", "param", "code"}


async def test_worker_4xx_is_passed_on_without_blame_or_retry():
    async with cluster(workers=2, breaker_failures=1) as c:
        for stream in (True, False):
            response = await c.chat(model="missing", stream=stream)
            assert response.status_code == 404
            assert "missing" in response.json()["error"]["message"]
        assert c.metric("retries_total") == 0
        assert all(w.available() for w in c.gateway.workers)
        await c.assert_nothing_leaked()


async def test_response_headers():
    async with cluster() as c:
        response = await c.client.post(
            "/v1/chat/completions",
            json={"model": "sim-model", "messages": [{"role": "user", "content": "x"}]},
            headers={"X-Request-Id": "trace-1"},
        )
        assert response.headers["x-request-id"] == "trace-1"
        assert response.headers["x-routed-worker"] == c.gateway.workers[0].name
        unsafe = await c.client.get("/v1/nothing", headers={"X-Request-Id": "a b"})
        assert unsafe.status_code == 404
        assert unsafe.json()["error"]["message"]


@pytest.mark.parametrize(
    "strategy",
    ["round_robin", "least_busy", "latency", "least_work", "fastest_finish", "prefix"],
)
async def test_every_strategy_uses_all_workers(strategy):
    async with cluster(workers=3, strategy=strategy) as c:
        replies = await asyncio.gather(*(c.chat(f"{i} " * 300, stream=True) for i in range(24)))
        assert all(reply.status_code == 200 for reply in replies)
        assert all(engine.received >= 4 for engine in c.engines)
        await c.assert_nothing_leaked()


async def test_learns_answer_lengths_and_writing_speed():
    """Answers use 20% to 100% of max_tokens here, and one worker writes 5 times slower."""
    slow = {"token_interval_s": 0.025, "min_output_share": 0.2}
    fast = {"token_interval_s": 0.005, "min_output_share": 0.2}
    async with cluster(worker_config=[slow, fast]) as c:
        assert c.gateway.scheduler.output_share == 1.0
        replies = [await c.chat(f"question {i}", stream=True, max_tokens=20) for i in range(8)]
        assert all(reply.status_code == 200 for reply in replies)
        await c.assert_nothing_leaked()
        assert 0.5 < c.gateway.scheduler.output_share < 0.95
        slow_pace, fast_pace = (w.writing.per_token for w in c.gateway.workers)
        assert slow_pace > 1.3 * fast_pace


async def test_unicode_passes_through():
    async with cluster() as c:
        events = read_events((await c.chat("नमस्ते 👋", stream=True)).text)
        assert text_of(events)


async def test_metrics_and_health_pages():
    async with cluster() as c:
        name = c.gateway.workers[0].name
        before = (await c.client.get("/metrics")).text
        assert f'worker_failures_total{{reason="connection",worker="{name}"}} 0.0' in before
        assert 'gateway_requests_total{outcome="failed",user="bob"} 0.0' in before
        await c.chat(stream=True)
        page = (await c.client.get("/metrics")).text
        assert 'gateway_requests_total{outcome="ok",user="alice"} 1.0' in page
        assert "gateway_circuit_state" in page
        health = (await c.client.get("/health")).json()
        assert health["workers"][0]["healthy"] is True


async def test_stats_page():
    async with cluster(workers=2, extra_urls=["http://127.0.0.1:9"]) as c:
        empty = (await c.client.get("/stats")).json()
        assert [w["healthy"] for w in empty["workers"]] == [False, True, True]
        assert empty["workers"][1]["ttft_ms"] is None
        assert empty["workers"][1]["tokens_per_second_per_answer"] is None

        for _ in range(2):
            await c.chat(stream=True, max_tokens=10)
        task = asyncio.create_task(c.chat(stream=True, max_tokens=200))
        await eventually(lambda: any(w.inflight for w in c.gateway.workers))
        stats = (await c.client.get("/stats")).json()
        assert stats["strategy"] == "round_robin"
        assert (stats["waiting"], stats["in_progress"]) == (0, 1)
        assert sum(w["requests"] for w in stats["workers"]) == 3
        assert all(w["failed_attempts"] == 0 for w in stats["workers"])
        for worker in stats["workers"][1:]:
            assert worker["circuit"] == "closed"
            assert worker["ttft_ms"] > 0
            assert 10 < worker["tokens_per_second_per_answer"] < 250
        await task


async def test_stats_need_a_key():
    async with cluster() as c:
        reply = await c.client.get("/stats", headers={"Authorization": "Bearer wrong"})
        assert reply.status_code == 401
