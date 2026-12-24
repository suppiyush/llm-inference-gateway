"""Turns the raw results into tables.    python -m bench.report

Each number is worked out per run. The table shows the median of the runs, with the lowest
and highest run in brackets.
"""

import csv
import gzip
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def percentile(values: list[float], percent: float) -> float:
    """Nearest-rank percentile: always a value that was really measured."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * percent / 100) - 1)] if ordered else math.nan


def load(folder: Path) -> dict[str, list[list[dict]]]:
    """Rows after the warm-up, for each variant and each run."""
    runs = defaultdict(list)
    for path in sorted(folder.glob("*.csv.gz")):
        with gzip.open(path, "rt", newline="") as file:
            rows = [row for row in csv.DictReader(file) if float(row["at"]) >= 0]
        for row in rows:
            row["ttft"] = float(row["ttft"]) * 1000 if row["ttft"] else None  # milliseconds
        runs[path.name.rsplit("-r", 1)[0]].append(rows)
    return runs


def spread(values: list[float], digits: int = 0) -> str:
    if not values:
        return "no valid run"
    middle, low, high = statistics.median(values), min(values), max(values)
    return f"{middle:,.{digits}f} ({low:,.{digits}f}–{high:,.{digits}f})"


def ttfts(rows: list[dict]) -> list[float]:
    return [row["ttft"] for row in rows if row["ttft"] is not None]


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def overhead(runs, log) -> str:
    rows = []
    for variant, repeats in runs.items():
        cells = [variant]
        for percent in (50, 99):
            by_target = {
                target: [
                    percentile(ttfts([r for r in run if r["target"] == target]), percent)
                    for run in repeats
                ]
                for target in ("direct", "gateway")
            }
            added = [g - d for g, d in zip(*reversed(by_target.values()), strict=True)]
            cells += [spread(by_target["direct"], 1), spread(by_target["gateway"], 1)]
            cells.append(f"**{spread(added, 1)}**")
        rows.append(cells)
    header = ["Load", "P50 direct", "P50 gateway", "P50 added"]
    return table([*header, "P99 direct", "P99 gateway", "P99 added"], rows)


def strategies(runs, log) -> str:
    """Used for both routing and prefix caching."""
    rows = []
    for variant, repeats in sorted(runs.items()):
        condition, strategy = variant.split("-")
        states = [r["workers"] for r in log if r["variant"] == variant and r["valid"]]
        hits = [
            100 * sum(w["cached_tokens"] for w in s) / sum(w["prompt_tokens"] for w in s)
            for s in states
        ]
        bad = sum(r["outcome"] != "ok" for run in repeats for r in run)
        rows.append(
            [
                condition,
                strategy,
                spread([percentile(ttfts(run), 50) for run in repeats]),
                spread([percentile(ttfts(run), 99) for run in repeats]),
                spread(hits),
                f"{bad} of {sum(map(len, repeats))}",
            ]
        )
    return table(["Workers", "Strategy", "TTFT P50", "TTFT P99", "Cache hit %", "Failed"], rows)


def long_answers(runs, log) -> str:
    rows = []
    for variant, repeats in sorted(runs.items()):
        totals = [
            [float(r["total"]) * 1000 for r in run if r["outcome"] == "ok"] for run in repeats
        ]
        bad = sum(r["outcome"] != "ok" for run in repeats for r in run)
        rows.append(
            [
                *variant.split("-"),
                spread([percentile(run, 50) for run in totals]),
                spread([percentile(run, 95) for run in totals]),
                spread([percentile(ttfts(run), 50) for run in repeats]),
                spread([percentile(ttfts(run), 95) for run in repeats]),
                f"{bad} of {sum(map(len, repeats))}",
            ]
        )
    header = ["Workers", "Strategy", "Whole answer P50", "Whole answer P95"]
    return table([*header, "TTFT P50", "TTFT P95", "Failed"], rows)


def kill(runs, log) -> str:
    def count(run, *outcomes):
        return sum(r["outcome"].startswith(outcomes) for r in run)

    rows = [
        [
            variant,
            spread([len(run) for run in repeats]),
            spread([count(run, "failed_before", "http_") for run in repeats]),
            spread([count(run, "failed_during") for run in repeats]),
        ]
        for variant in ("health_checks_only", "plus_breaker", "plus_breaker_and_failover")
        for repeats in [runs.get(variant, [])]
    ]
    return table(["Variant", "Requests per run", "Failed, no output", "Cut off mid-answer"], rows)


def flood(runs, log) -> str:
    rows = []
    for variant in ("no_flood", "flood-fifo", "flood-fair", "flood-fair_and_limits"):
        repeats = runs.get(variant, [])
        normal = [[r for r in run if r["user"] != "heavy"] for run in repeats]
        heavy = [[r for r in run if r["user"] == "heavy"] for run in repeats]

        def refused(run):
            return 100 * sum(r["outcome"] != "ok" for r in run) / len(run)

        rows.append(
            [
                variant,
                spread([percentile(ttfts(run), 50) for run in normal]),
                spread([percentile(ttfts(run), 95) for run in normal]),
                spread([refused(run) for run in normal]),
                spread([refused(run) for run in heavy]) if any(heavy) else "-",
            ]
        )
    header = ["Variant", "Normal users: TTFT P50", "TTFT P95", "% refused"]
    return table([*header, "Heavy user: % refused"], rows)


TABLES = {
    "overhead": ("Time to first token added by the gateway (ms)", overhead),
    "routing": ("Routing strategies (ms)", strategies),
    "long_answers": ("Routing with long answers (ms)", long_answers),
    "prefix": ("Prefix-aware routing (ms)", strategies),
    "kill": ("One of three workers killed under load (number of requests)", kill),
    "flood": ("One user floods the gateway (ms)", flood),
}


def write_report(folder: Path) -> None:
    parts = [
        "# Results with SIMULATED workers\n",
        "No GPU or real model was involved. Each value is the median of the runs, with the "
        "lowest and highest run in brackets. Made by `python -m bench.report` from the raw "
        "files in this folder.\n",
    ]
    for name, (title, make_table) in TABLES.items():
        if (folder / name / "runs.json").exists():
            log = json.loads((folder / name / "runs.json").read_text())
            thrown_away = sum(not run["valid"] for run in log)
            parts.append(f"## {title}\n\n{make_table(load(folder / name), log)}")
            parts.append(f"{len(log) - thrown_away} valid runs, {thrown_away} thrown away.\n")
    text = "\n".join(parts)
    (folder / "RESULTS.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    write_report(Path(sys.argv[1] if len(sys.argv) > 1 else "bench/results/simulated"))
