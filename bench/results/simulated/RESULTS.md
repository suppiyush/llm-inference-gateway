# Results with SIMULATED workers

No GPU or real model was involved. Each value is the median of the runs, with the lowest and highest run in brackets. Made by `python -m bench.report` from the raw files in this folder.

## Time to first token added by the gateway (ms)

| Load | P50 direct | P50 gateway | P50 added | P99 direct | P99 gateway | P99 added |
| --- | --- | --- | --- | --- | --- | --- |
| 10rps | 2.0 (1.9–2.0) | 3.4 (3.3–3.4) | **1.4 (1.4–1.5)** | 4.9 (4.8–5.7) | 7.4 (7.2–8.5) | **2.5 (1.5–3.7)** |
| 60rps | 1.9 (1.9–1.9) | 3.2 (3.2–3.2) | **1.3 (1.3–1.4)** | 3.7 (3.4–4.5) | 5.8 (5.1–6.4) | **1.7 (1.5–2.7)** |

10 valid runs, 0 thrown away.

## Routing strategies (ms)

| Workers | Strategy | TTFT P50 | TTFT P99 | Cache hit % | Failed |
| --- | --- | --- | --- | --- | --- |
| all_equal | latency | 272 (61–299) | 1,266 (1,032–1,602) | 0 (0–0) | 0 of 2655 |
| all_equal | least_busy | 40 (36–120) | 894 (762–901) | 0 (0–0) | 0 of 2655 |
| all_equal | least_work | 34 (33–37) | 508 (497–749) | 0 (0–0) | 0 of 2655 |
| all_equal | round_robin | 41 (37–115) | 783 (730–1,287) | 0 (0–0) | 0 of 2655 |
| one_slow | latency | 303 (170–335) | 2,224 (1,654–2,439) | 0 (0–0) | 0 of 2365 |
| one_slow | least_busy | 58 (41–146) | 1,676 (1,434–1,797) | 0 (0–0) | 0 of 2365 |
| one_slow | least_work | 39 (36–42) | 851 (785–1,396) | 0 (0–0) | 0 of 2365 |
| one_slow | round_robin | 132 (119–277) | 11,620 (10,019–19,591) | 0 (0–0) | 0 of 2365 |

40 valid runs, 0 thrown away.

## Routing with long answers (ms)

| Workers | Strategy | Whole answer P50 | Whole answer P95 | TTFT P50 | TTFT P95 | Failed |
| --- | --- | --- | --- | --- | --- | --- |
| all_equal | fastest_finish | 1,787 (1,740–1,907) | 4,712 (4,060–4,845) | 35 (33–35) | 454 (423–470) | 0 of 951 |
| all_equal | least_busy | 1,799 (1,747–1,949) | 4,597 (4,059–4,915) | 36 (34–37) | 462 (400–482) | 0 of 951 |
| all_equal | least_work | 1,814 (1,761–1,945) | 4,657 (4,056–5,060) | 34 (32–35) | 452 (423–468) | 0 of 951 |
| all_equal | round_robin | 1,818 (1,760–1,927) | 4,724 (4,060–4,953) | 35 (34–35) | 457 (411–480) | 0 of 951 |
| one_slow | fastest_finish | 1,914 (1,812–2,093) | 4,527 (4,225–5,091) | 35 (32–37) | 449 (400–482) | 0 of 806 |
| one_slow | least_busy | 2,079 (1,884–2,221) | 6,777 (5,330–7,563) | 37 (36–37) | 502 (450–1,018) | 0 of 806 |
| one_slow | least_work | 1,897 (1,804–1,986) | 4,544 (4,171–5,042) | 34 (32–36) | 447 (398–478) | 0 of 806 |
| one_slow | round_robin | 2,213 (2,181–2,317) | 9,251 (6,887–11,040) | 39 (35–41) | 502 (470–692) | 0 of 806 |

40 valid runs, 0 thrown away.

## Prefix-aware routing (ms)

| Workers | Strategy | TTFT P50 | TTFT P99 | Cache hit % | Failed |
| --- | --- | --- | --- | --- | --- |
| large_cache | latency | 24 (24–24) | 561 (393–586) | 80 (78–81) | 0 of 1181 |
| large_cache | least_busy | 24 (24–24) | 393 (392–440) | 79 (78–80) | 0 of 1181 |
| large_cache | prefix | 24 (24–24) | 393 (392–393) | 85 (85–85) | 0 of 1181 |
| small_cache | latency | 236 (88–284) | 777 (712–1,037) | 55 (52–58) | 0 of 1181 |
| small_cache | least_busy | 25 (25–84) | 647 (542–703) | 56 (51–58) | 0 of 1181 |
| small_cache | prefix | 24 (24–24) | 394 (393–676) | 78 (71–78) | 0 of 1181 |

30 valid runs, 0 thrown away.

## One of three workers killed under load (number of requests)

| Variant | Requests per run | Failed, no output | Cut off mid-answer |
| --- | --- | --- | --- |
| health_checks_only | 409 (372–478) | 26 (23–43) | 3 (2–4) |
| plus_breaker | 409 (372–478) | 1 (0–4) | 3 (2–4) |
| plus_breaker_and_failover | 409 (372–478) | 0 (0–0) | 3 (2–4) |

15 valid runs, 0 thrown away.

## One user floods the gateway (ms)

| Variant | Normal users: TTFT P50 | TTFT P95 | % refused | Heavy user: % refused |
| --- | --- | --- | --- | --- |
| no_flood | 29 (29–29) | 30 (30–31) | 0 (0–0) | - |
| flood-fifo | 10,686 (10,670–10,783) | 10,908 (10,867–11,008) | 68 (64–78) | 70 (69–71) |
| flood-fair | 94 (73–143) | 354 (276–447) | 0 (0–0) | 72 (71–72) |
| flood-fair_and_limits | 30 (30–33) | 249 (155–383) | 0 (0–0) | 87 (87–88) |

20 valid runs, 0 thrown away.
