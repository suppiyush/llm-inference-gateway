"""Sends requests on a fixed schedule and records what happened to each one.

The schedule does not wait for replies. If it did, a slow server would receive fewer
requests, and the worst delays would go unmeasured.
"""

import asyncio
import random
import time
from dataclasses import asdict, dataclass

import httpx

from bench.scenarios import Traffic
from gateway import sse


@dataclass
class Result:
    at: float  # planned send time, in seconds after the warm-up (negative: during it)
    user: str
    target: str  # "gateway" or "direct"
    prompt_tokens: int
    output_tokens: int
    send_delay: float = 0.0  # how late the test program itself was
    outcome: str = ""  # ok, http_<status>, failed_before_output, failed_during_output
    ttft: float | None = None  # from the planned time, so delays in sending count too
    total: float = 0.0
    worker: str = ""

    def row(self) -> dict:
        numbers = {k: round(v, 5) for k, v in asdict(self).items() if isinstance(v, float)}
        return asdict(self) | numbers


def words(rng: random.Random, tokens: int) -> str:
    """Random text of about this many tokens (4 characters each)."""
    return "".join(f"{rng.randrange(1000):03d} " for _ in range(tokens))


def plan(
    traffic: tuple[Traffic, ...], seed: int, warmup_s: float, measure_s: float
) -> list[tuple[Result, str]]:
    """All requests of a run, with their prompts. The same seed gives the same requests."""
    planned = []
    for stream in traffic:
        rng = random.Random(f"{seed}-{stream.user}")
        prefixes = [words(rng, stream.prefix_tokens) for _ in range(stream.shared_prefixes)]
        # The first prefix is the most popular one, the second half as popular, and so on.
        popularity = [1 / (i + 1) for i in range(stream.shared_prefixes)]
        at = -warmup_s
        while (at := at + rng.expovariate(stream.per_second)) < measure_s:
            size = stream.prompt_tokens
            if rng.random() < stream.long_share:
                size = stream.long_prompt_tokens
            tokens = rng.randint(*size)
            prompt = words(rng, tokens)
            if prefixes:
                prompt = rng.choices(prefixes, popularity)[0] + prompt
                tokens += stream.prefix_tokens
            output = rng.randint(*stream.output_tokens)
            planned.append((Result(at, stream.user, "gateway", tokens, output), prompt))
    return sorted(planned, key=lambda item: item[0].at)


async def send(
    client: httpx.AsyncClient, url: str, model: str, planned_at: float, result: Result, prompt: str
) -> None:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": result.output_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    result.send_delay = time.perf_counter() - planned_at
    ending = b""
    try:
        headers = {"Authorization": f"Bearer key-{result.user}"}
        async with client.stream(
            "POST", f"{url}/v1/chat/completions", json=body, headers=headers
        ) as reply:
            result.worker = reply.headers.get("x-routed-worker", "")
            if reply.status_code != 200:
                result.outcome = f"http_{reply.status_code}"
                return
            parser = sse.SSEParser()
            async for chunk in reply.aiter_raw():
                if result.ttft is None:
                    events = parser.feed(chunk)
                    if any(sse.has_output(sse.parse_chunk(event)) for event in events):
                        result.ttft = time.perf_counter() - planned_at
                ending = (ending + chunk)[-20:]
    except httpx.HTTPError:
        pass  # judged below by what was received
    finally:
        result.total = time.perf_counter() - planned_at
    if ending.endswith(b"data: [DONE]\n\n"):
        result.outcome = "ok"
    elif result.ttft is None:
        result.outcome = "failed_before_output"
    else:
        result.outcome = "failed_during_output"


async def run_load(
    planned: list[tuple[Result, str]], urls: dict[str, str], model: str, start: float
) -> list[Result]:
    """`start` is the time.perf_counter() value at which the warm-up ends."""
    limits = httpx.Limits(max_connections=None, keepalive_expiry=2.0)
    async with httpx.AsyncClient(timeout=90, limits=limits, trust_env=False) as client:
        tasks = []
        for result, prompt in planned:
            due = start + result.at
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
            work = send(client, urls[result.target], model, due, result, prompt)
            tasks.append(asyncio.create_task(work))
        await asyncio.gather(*tasks)
    return [result for result, _ in planned]
