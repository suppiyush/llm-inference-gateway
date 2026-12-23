"""Limits and fairness. The limit tests need a real Redis, because the logic is a Lua script.

Set TEST_REDIS_URL to run them. CI always sets it.
"""

import asyncio
import os
import uuid

import openai
import pytest

from tests.helpers import cluster, eventually

REDIS_URL = os.environ.get("TEST_REDIS_URL", "")
needs_redis = pytest.mark.skipif(not REDIS_URL, reason="TEST_REDIS_URL is not set")


def limited(**limits):
    """A cluster whose users are new to Redis, so tests do not affect each other."""
    tag = uuid.uuid4().hex[:8]
    keys = f"alice-key:alice-{tag},bob-key:bob-{tag}"
    return cluster(redis_url=REDIS_URL, api_keys=keys, **limits)


async def tokens_left(c, key="alice-key") -> int:
    """Read the allowance without changing it, through the limiter itself."""
    user = c.gateway.users_by_key[key]
    return round(float((await c.gateway.limits._run(user, 0, 0, force=True))[2]))


@needs_redis
async def test_request_limit_is_per_user():
    async with limited(requests_per_minute=3) as c:
        replies = [await c.chat() for _ in range(4)]
        assert [r.status_code for r in replies] == [200, 200, 200, 429]
        assert [r.headers["x-ratelimit-remaining-requests"] for r in replies[:3]] == ["2", "1", "0"]
        assert replies[3].json()["error"]["code"] == "rate_limit_exceeded"
        assert 1 <= int(replies[3].headers["retry-after"]) <= 20  # one request per 20 seconds
        assert (await c.chat(key="bob-key")).status_code == 200


@needs_redis
async def test_simultaneous_requests_cannot_overspend():
    async with limited(requests_per_minute=5) as c:
        replies = await asyncio.gather(*(c.chat() for _ in range(25)))
        assert sum(r.status_code == 200 for r in replies) == 5


@needs_redis
async def test_allowance_refills():
    async with limited(requests_per_minute=120) as c:
        user = c.gateway.users_by_key["alice-key"]
        await c.gateway.limits._run(user, 120, 0, force=True)
        assert (await c.chat()).status_code == 429
        await asyncio.sleep(0.6)  # two per second
        assert (await c.chat()).status_code == 200


@needs_redis
@pytest.mark.parametrize("stream", [True, False])
async def test_real_token_use_replaces_the_estimate(stream):
    async with limited(tokens_per_minute=1000) as c:
        # No maximum is given, so 256 output tokens are assumed. The worker makes 64.
        response = await c.chat("x" * 400, stream=stream, max_tokens=None)
        assert response.status_code == 200
        await c.gateway.proxy.drain()
        # Used: 64 + about 100. The upper bound leaves room for the refill (17 per second).
        assert 1000 - 170 <= await tokens_left(c) <= 1000 - 120


@needs_redis
async def test_failed_requests_give_tokens_back():
    async with limited(tokens_per_minute=1000, worker_config={"error_rate_every": 1}) as c:
        assert (await c.chat()).status_code == 502
        await c.gateway.proxy.drain()
        assert await tokens_left(c) == 1000


async def test_cancelled_answer_pays_only_for_what_was_made():
    async with cluster(worker_config={"token_interval_s": 0.05}) as c:
        corrections = []

        async def correct(user, difference):
            corrections.append(difference)

        c.gateway.limits.correct = correct
        task = asyncio.create_task(c.chat(stream=True, max_tokens=5000))
        await eventually(lambda: c.gateway.workers[0].ttft is not None)
        await asyncio.sleep(0.2)
        task.cancel()
        await eventually(lambda: corrections)
        assert -5000 < corrections[0] < -4900  # a few tokens were made, the rest is returned


@needs_redis
async def test_request_that_can_never_fit_tells_the_client_not_to_retry():
    async with limited(tokens_per_minute=100) as c:
        response = await c.chat(max_tokens=500)
        assert response.status_code == 429
        assert response.headers["x-should-retry"] == "false"
        async with openai.AsyncOpenAI(base_url=f"{c.url}/v1", api_key="alice-key") as client:
            with pytest.raises(openai.RateLimitError):
                await client.chat.completions.create(
                    model="sim-model", messages=[{"role": "user", "content": "x"}], max_tokens=500
                )


async def test_requests_are_allowed_when_redis_is_down():
    async with cluster(redis_url="redis://127.0.0.1:9", requests_per_minute=1) as c:
        assert [(await c.chat()).status_code for _ in range(3)] == [200] * 3
        assert c.metric("limits_unavailable_total") == 1  # then Redis is skipped for a while


async def test_a_flood_does_not_block_another_user():
    """With one slot, bob's request must come right after the one that is running."""
    config = {"token_interval_s": 0.01}
    async with cluster(worker_config=config, max_inflight_per_worker=1) as c:
        order = []

        async def send(key):
            assert (await c.chat(key=key)).status_code == 200
            order.append(key)

        flood = [asyncio.create_task(send("alice-key")) for _ in range(20)]
        await eventually(lambda: len(c.gateway.scheduler.queue) == 19)
        await send("bob-key")
        assert len(order) <= 4
        await asyncio.gather(*flood)
        await c.assert_nothing_leaked()


async def test_being_refused_does_not_raise_priority():
    """alice keeps sending far too much. bob must still get about half of the turns."""
    config = {"token_interval_s": 0.01}
    options = {"max_inflight_per_worker": 1, "max_queue_per_user": 5}
    async with cluster(worker_config=config, **options) as c:
        served = []

        async def keep_sending(key, at_once):
            async def loop():
                while len(served) < 30:
                    if (await c.chat(key=key)).status_code == 200:
                        served.append(key)
                    else:
                        await asyncio.sleep(0.01)

            await asyncio.gather(*(loop() for _ in range(at_once)))

        await asyncio.gather(keep_sending("alice-key", 12), keep_sending("bob-key", 3))
        assert c.metric("requests_total", user="alice", outcome="rejected") > 10
        assert served[:30].count("bob-key") >= 12


async def test_full_queue_answers_at_once():
    config = {"token_interval_s": 0.05}
    options = {"max_inflight_per_worker": 1, "max_queue": 3, "max_queue_per_user": 2}
    async with cluster(worker_config=config, **options) as c:
        tasks = [asyncio.create_task(c.chat())]
        await eventually(lambda: c.engines[0].running == 1)
        tasks += [asyncio.create_task(c.chat()) for _ in range(2)]
        await eventually(lambda: len(c.gateway.scheduler.queue) == 2)
        own_limit = await c.chat()
        assert own_limit.status_code == 429
        tasks.append(asyncio.create_task(c.chat(key="bob-key")))
        await eventually(lambda: len(c.gateway.scheduler.queue) == 3)
        full = await c.chat(key="bob-key")
        assert full.status_code == 503
        assert int(full.headers["retry-after"]) >= 1
        assert all(r.status_code == 200 for r in await asyncio.gather(*tasks))
        await c.assert_nothing_leaked()
