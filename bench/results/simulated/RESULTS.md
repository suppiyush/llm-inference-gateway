# Results with SIMULATED workers

No GPU or real model was involved. Each value is the median of the runs, with the lowest and highest run in brackets. Made by `python -m bench.report` from the raw files in this folder.

## Time to first token added by the gateway (ms)

| Load | P50 direct | P50 gateway | P50 added | P99 direct | P99 gateway | P99 added |
| --- | --- | --- | --- | --- | --- | --- |
| 10rps | 2.2 (2.2–2.2) | 3.8 (3.7–3.9) | **1.5 (1.5–1.6)** | 4.9 (4.4–5.7) | 7.2 (6.3–8.1) | **1.8 (1.3–3.2)** |
| 60rps | 2.2 (2.1–2.3) | 3.7 (3.6–3.9) | **1.6 (1.5–1.6)** | 4.6 (4.1–4.7) | 7.6 (6.7–9.3) | **2.9 (2.3–4.6)** |

10 valid runs, 0 thrown away.

## Routing strategies (ms)

| Workers | Strategy | TTFT P50 | TTFT P99 | Cache hit % | Failed |
| --- | --- | --- | --- | --- | --- |
| all_equal | latency | 246 (110–295) | 1,263 (980–1,506) | 0 (0–0) | 0 of 2655 |
| all_equal | least_busy | 40 (37–120) | 895 (720–1,017) | 0 (0–0) | 0 of 2655 |
| all_equal | least_work | 35 (33–38) | 577 (503–736) | 0 (0–0) | 0 of 2655 |
| all_equal | round_robin | 42 (37–113) | 782 (732–1,286) | 0 (0–0) | 0 of 2655 |
| one_slow | latency | 282 (230–310) | 1,682 (1,344–2,010) | 0 (0–0) | 0 of 2365 |
| one_slow | least_busy | 49 (45–128) | 1,191 (1,073–1,796) | 0 (0–0) | 0 of 2365 |
| one_slow | least_work | 39 (36–40) | 882 (766–1,559) | 0 (0–0) | 0 of 2365 |
| one_slow | round_robin | 133 (119–279) | 11,623 (10,018–19,758) | 0 (0–0) | 0 of 2365 |

40 valid runs, 0 thrown away.

## Prefix-aware routing (ms)

| Workers | Strategy | TTFT P50 | TTFT P99 | Cache hit % | Failed |
| --- | --- | --- | --- | --- | --- |
| large_cache | latency | 24 (24–24) | 523 (394–642) | 80 (78–82) | 0 of 1181 |
| large_cache | least_busy | 24 (24–24) | 393 (393–441) | 79 (78–80) | 0 of 1181 |
| large_cache | prefix | 24 (24–24) | 392 (392–393) | 85 (85–85) | 0 of 1181 |
| small_cache | latency | 244 (85–376) | 898 (711–1,212) | 51 (50–58) | 0 of 1181 |
| small_cache | least_busy | 25 (25–98) | 648 (492–704) | 56 (51–58) | 0 of 1181 |
| small_cache | prefix | 24 (24–24) | 394 (393–676) | 78 (71–78) | 0 of 1181 |

30 valid runs, 0 thrown away.

## One of three workers killed under load (number of requests)

| Variant | Requests per run | Failed, no output | Cut off mid-answer |
| --- | --- | --- | --- |
| health_checks_only | 409 (372–478) | 26 (25–43) | 3 (2–4) |
| plus_breaker | 409 (372–478) | 0 (0–4) | 3 (3–4) |
| plus_breaker_and_failover | 409 (372–478) | 0 (0–0) | 3 (2–4) |

15 valid runs, 0 thrown away.

## One user floods the gateway (ms)

| Variant | Normal users: TTFT P50 | TTFT P95 | % refused | Heavy user: % refused |
| --- | --- | --- | --- | --- |
| no_flood | 29 (29–29) | 30 (30–32) | 0 (0–0) | - |
| flood-fifo | 10,698 (10,652–10,816) | 10,894 (10,873–11,015) | 65 (63–69) | 70 (70–71) |
| flood-fair | 83 (74–127) | 284 (221–444) | 0 (0–0) | 72 (71–72) |
| flood-fair_and_limits | 31 (30–35) | 262 (149–390) | 0 (0–0) | 87 (87–88) |

20 valid runs, 0 thrown away.
