"""Runs the benchmarks against simulated workers and saves every request.

    docker compose run --rm bench python -m bench.run all

Runs are shuffled, so a slow moment on the test machine cannot always hit the same variant.
"""

import argparse
import asyncio
import csv
import gzip
import json
import multiprocessing
import os
import random
import shutil
import statistics
import time
import urllib.request
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import psutil

from bench import scenarios
from bench.load import plan, run_load
from bench.processes import Processes
from bench.report import percentile, write_report

RESULTS = Path("bench/results/simulated")
MAX_TRIES = 3


async def run_once(
    variant: scenarios.Variant, seed: int, base_port: int, redis_url: str, times: tuple
) -> tuple[list, dict]:
    warmup_s, measure_s = times
    # New user names for each run, so that limits from an earlier run do not carry over.
    tag = uuid.uuid4().hex[:8]
    keys = ",".join(f"key-{t.user}:{t.user}-{tag}" for t in variant.traffic)
    settings = {"api_keys": keys, "redis_url": redis_url, **variant.gateway}
    planned = plan(variant.traffic, seed, warmup_s, measure_s)
    if variant.also_direct:
        for result, _ in planned[::2]:
            result.target = "direct"
    processes = await asyncio.to_thread(Processes, base_port, variant.workers, settings)
    try:
        urls = {"gateway": processes.gateway_url, "direct": processes.worker_url(0)}
        start = time.perf_counter() + warmup_s + 0.5
        cpu_samples: list[float] = []
        cpu = asyncio.create_task(watch_cpu(cpu_samples))
        killer = None
        if variant.kill_a_worker:
            killer = asyncio.create_task(kill_and_restart(processes, start, measure_s))
        results = await run_load(planned, urls, "sim-model", start)
        cpu.cancel()
        if killer:
            await killer
            await asyncio.to_thread(processes.wait_for_workers)
        states = [read_json(processes.worker_url(i)) for i in range(len(variant.workers))]
    finally:
        await asyncio.to_thread(processes.stop)
    delay = percentile([r.send_delay for r in results], 99)
    load = statistics.mean(cpu_samples)
    return results, {
        "send_delay_p99_s": round(delay, 5),
        "cpu_percent": round(load, 1),
        "valid": delay <= scenarios.MAX_SEND_DELAY_P99_S and load <= scenarios.MAX_CPU_PERCENT,
        "workers": states,
    }


def run_in_process(*args) -> tuple[list, dict]:
    return asyncio.run(run_once(*args))


async def watch_cpu(samples: list[float]) -> None:
    """CPU use of the whole machine, once a second."""
    psutil.cpu_percent()
    while True:
        await asyncio.sleep(1)
        samples.append(psutil.cpu_percent())


async def kill_and_restart(processes: Processes, start: float, measure_s: float) -> None:
    await asyncio.sleep(start + measure_s / 3 - time.perf_counter())
    processes.kill_worker(0)
    await asyncio.sleep(measure_s / 3)
    processes.start_worker(0)


def read_json(url: str) -> dict:
    with urllib.request.urlopen(f"{url}/admin/state", timeout=5) as reply:
        return json.load(reply)


async def run_scenario(name: str, lanes: int, repeats: int, times: tuple, redis_url: str, out):
    folder = out / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    todo = [(v, repeat, 1) for v in scenarios.SCENARIOS[name]() for repeat in range(repeats)]
    random.Random(name).shuffle(todo)
    log = []

    async def lane(number: int) -> None:
        while todo:
            variant, repeat, attempt = todo.pop()
            port = 18000 + 20 * number
            # Every variant gets the same requests in the same repeat.
            # A process of its own, so that one run cannot delay the requests of another.
            results, info = await loop.run_in_executor(
                pool, run_in_process, variant, repeat, port, redis_url, times
            )
            info = {"variant": variant.name, "repeat": repeat, "attempt": attempt} | info
            log.append(info)
            print(name, json.dumps({k: v for k, v in info.items() if k != "workers"}), flush=True)
            if info["valid"]:
                save(folder / f"{variant.name}-r{repeat}.csv.gz", results)
            elif attempt < MAX_TRIES:
                todo.append((variant, repeat, attempt + 1))

    loop = asyncio.get_running_loop()
    with ProcessPoolExecutor(lanes, mp_context=multiprocessing.get_context("spawn")) as pool:
        await asyncio.gather(*(lane(i) for i in range(lanes)))
    log.sort(key=lambda run: (run["variant"], run["repeat"], run["attempt"]))
    (folder / "runs.json").write_text(json.dumps(log, indent=1) + "\n")


def save(path: Path, results: list) -> None:
    with gzip.open(path, "wt", newline="") as file:
        writer = csv.DictWriter(file, results[0].row())
        writer.writeheader()
        writer.writerows(result.row() for result in results)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("scenario", choices=["all", *scenarios.SCENARIOS])
    parser.add_argument("--quick", action="store_true", help="short try-out, not saved as results")
    parser.add_argument("--lanes", type=int, default=3, help="runs at the same time")
    args = parser.parse_args()
    redis_url = os.environ.get("BENCH_REDIS_URL", "")
    if not redis_url:
        parser.error("set BENCH_REDIS_URL (docker compose does this)")
    times, repeats, out = (scenarios.WARMUP_S, scenarios.MEASURE_S), scenarios.REPEATS, RESULTS
    if args.quick:
        times, repeats, out = (1.0, 4.0), 1, Path("/tmp/quick")
    names = list(scenarios.SCENARIOS) if args.scenario == "all" else [args.scenario]
    for name in names:
        # Overhead is a few milliseconds, so it is measured with nothing else running.
        lanes = 1 if name == "overhead" else args.lanes
        await run_scenario(name, lanes, repeats, times, redis_url, out)
    write_report(out)


if __name__ == "__main__":
    asyncio.run(main())
