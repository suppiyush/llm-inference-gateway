"""Checks the gateway against a REAL vLLM worker, and measures a few basics.

Start it as described in docker-compose.gpu.yml, then:

    docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm --no-deps bench \
        python -m bench.real_vllm --hardware "RTX 2050 4 GB laptop"

With one worker this says nothing about routing. It checks that the simulator did not hide a
difference from real vLLM.
"""

import argparse
import asyncio
import json
import re
import statistics
import time
from pathlib import Path

import httpx
import openai

from bench.report import percentile, spread, table

OUT = Path("bench/results/gpu")
QUESTION = [{"role": "user", "content": "Explain in detail how a bicycle works."}]


class Check:
    def __init__(self, gateway: str, vllm: str) -> None:
        self.gateway, self.vllm = gateway, vllm
        self.http = httpx.AsyncClient(timeout=60)
        self.api = openai.AsyncOpenAI(base_url=f"{gateway}/v1", api_key="demo-alice", max_retries=0)
        self.model = ""
        self.passed: dict[str, str] = {}

    async def running(self) -> float:
        """How many requests vLLM itself says it is working on."""
        text = (await self.http.get(f"{self.vllm}/metrics")).text
        return float(re.search(r"^vllm:num_requests_running\S* (\S+)", text, re.M).group(1))

    async def wait_for_running(self, wanted: int, limit_s: float) -> float:
        started = time.perf_counter()
        while await self.running() != wanted:
            if time.perf_counter() - started > limit_s:
                raise AssertionError(f"vLLM never reached {wanted} running requests")
            await asyncio.sleep(0.02)
        return time.perf_counter() - started

    async def ask(self, **options):
        options = {"model": self.model, "messages": QUESTION, "max_tokens": 20} | options
        return await self.api.chat.completions.create(**options)

    async def api_basics(self) -> None:
        self.model = (await self.api.models.list()).data[0].id
        full = await self.ask(temperature=0)
        text = full.choices[0].message.content
        assert full.usage.completion_tokens == 20
        stream = await self.ask(temperature=0, stream=True)
        streamed = "".join([c.choices[0].delta.content or "" async for c in stream if c.choices])
        assert streamed == text, "streaming and non-streaming gave different answers"
        self.passed["Official client, streaming and not"] = f"same text both ways: {text[:40]!r}…"

        stream = await self.ask(stream=True, stream_options={"include_usage": True})
        last = [chunk async for chunk in stream][-1]
        assert last.usage.completion_tokens == 20
        assert last.choices == []
        self.passed["Usage chunk when asked for"] = f"{last.usage.total_tokens} tokens in total"

        try:
            await self.ask(max_tokens=10_000_000)
        except openai.BadRequestError as error:
            self.passed["vLLM's own 400 reaches the client"] = f"status {error.status_code}"

    async def disconnects(self) -> None:
        """The question the docs did not answer: does the GPU really stop?"""
        for stream in (True, False):
            await self.wait_for_running(0, 20)
            options = {"stream": stream, "max_tokens": 1500, "extra_body": {"ignore_eos": True}}

            async def ask_and_read(options=options) -> None:
                answer = await self.ask(**options)
                if options["stream"]:
                    async for _ in answer:
                        pass

            task = asyncio.create_task(ask_and_read())
            await self.wait_for_running(1, 10)
            await asyncio.sleep(1)
            assert await self.running() == 1, "it finished too soon to tell"
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            seconds = await self.wait_for_running(0, 3)
            kind = "streaming" if stream else "non-streaming"
            self.passed[f"Disconnect stops vLLM ({kind})"] = f"idle after {seconds:.2f} s"

    async def ttft(self, base: str) -> float:
        body = {"model": self.model, "messages": QUESTION, "max_tokens": 8, "stream": True}
        headers = {"Authorization": "Bearer demo-alice"}
        started = time.perf_counter()
        first = None
        url = f"{base}/v1/chat/completions"
        async with self.http.stream("POST", url, json=body, headers=headers) as reply:
            assert reply.status_code == 200
            seen = b""
            async for chunk in reply.aiter_raw():
                seen += chunk
                if first is None and re.search(rb'"content":\s*"[^"]', seen):
                    first = time.perf_counter() - started
        return first * 1000

    async def overhead(self, repeats: int = 5, pairs: int = 60) -> list[dict]:
        runs = []
        for _ in range(repeats):
            run = {"direct": [], "gateway": []}
            for i in range(pairs):  # alternate which goes first
                order = ["direct", "gateway"] if i % 2 else ["gateway", "direct"]
                for target in order:
                    base = self.vllm if target == "direct" else self.gateway
                    run[target].append(round(await self.ttft(base), 3))
            runs.append(run)
        return runs

    async def sweep(self, levels=(1, 2, 4, 8, 16), seconds: float = 12) -> list[dict]:
        """More and more requests at once, to find where extra ones only wait."""
        rows = []
        for level in levels:
            tokens, waits = 0, []
            deadline = time.perf_counter() + seconds
            started = time.perf_counter()

            async def client(deadline=deadline, waits=waits) -> None:
                nonlocal tokens
                while time.perf_counter() < deadline:
                    sent, first = time.perf_counter(), None
                    options = {"stream": True, "stream_options": {"include_usage": True}}
                    options |= {"max_tokens": 128, "extra_body": {"ignore_eos": True}}
                    async for chunk in await self.ask(**options):
                        if first is None and chunk.choices and chunk.choices[0].delta.content:
                            first = time.perf_counter() - sent
                            waits.append(round(first * 1000, 2))
                        if chunk.usage:
                            tokens += chunk.usage.completion_tokens

            await asyncio.gather(*(client() for _ in range(level)))
            rate = tokens / (time.perf_counter() - started)
            rows.append({"at_once": level, "tokens_per_s": round(rate, 1), "ttft_ms": waits})
        return rows


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--gateway", default="http://gateway:8000")
    parser.add_argument("--vllm", default="http://vllm:8000")
    args = parser.parse_args()
    check = Check(args.gateway, args.vllm)
    await check.api_basics()
    await check.disconnects()
    overhead = await check.overhead()
    sweep = await check.sweep()

    version = (await check.http.get(f"{args.vllm}/version")).json()["version"]
    about = {"hardware": args.hardware, "model": check.model, "vllm": version}
    raw = {"about": about, "checks": check.passed, "overhead_ms": overhead, "sweep": sweep}
    OUT.mkdir(parents=True, exist_ok=True)
    label = f"{args.hardware} {check.model.split('/')[-1]}"
    name = re.sub(r"\W+", "-", label.lower()).strip("-")
    (OUT / f"{name}.json").write_text(json.dumps(raw, indent=1) + "\n")

    def by_run(target, percent):
        return [percentile(run[target], percent) for run in overhead]

    rows = []
    for percent in (50, 99):
        direct, gateway = by_run("direct", percent), by_run("gateway", percent)
        added = [g - d for g, d in zip(gateway, direct, strict=True)]
        rows.append([f"P{percent}", spread(direct, 1), spread(gateway, 1), spread(added, 1)])
    text = "\n".join(
        [
            f"# Results with a REAL GPU: {args.hardware}\n",
            f"One vLLM {version} worker with {check.model}. One worker cannot show anything "
            "about routing or failover.\n",
            "## Checks\n",
            table(["Check", "Result"], [[name, note] for name, note in check.passed.items()]),
            "## Time to first token added by the gateway (ms), one request at a time\n",
            table(["", "Direct", "Gateway", "Added"], rows),
            "## More requests at once, through the gateway\n",
            table(
                ["Requests at once", "Output tokens/s", "TTFT P50 (ms)"],
                [
                    [
                        str(row["at_once"]),
                        f"{row['tokens_per_s']:.0f}",
                        f"{statistics.median(row['ttft_ms']):.0f}",
                    ]
                    for row in sweep
                ],
            ),
        ]
    )
    (OUT / f"{name}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    asyncio.run(main())
