# Results with a REAL GPU: RTX 2050 4 GB laptop

One vLLM 0.35.0 worker with Qwen/Qwen2.5-3B-Instruct-AWQ. One worker cannot show anything about routing or failover.

## Checks

| Check | Result |
| --- | --- |
| Official client, streaming and not | same text both ways: 'Certainly! A bicycle is a simple yet eff'… |
| Usage chunk when asked for | 58 tokens in total |
| vLLM's own 400 reaches the client | status 400 |
| Disconnect stops vLLM (streaming) | idle after 0.03 s |
| Disconnect stops vLLM (non-streaming) | idle after 0.07 s |

## Time to first token added by the gateway (ms), one request at a time

|  | Direct | Gateway | Added |
| --- | --- | --- | --- |
| P50 | 125.8 (117.5–133.9) | 132.6 (120.9–136.7) | 3.2 (2.7–7.2) |
| P99 | 200.4 (172.9–470.2) | 199.7 (188.3–306.1) | -2.6 (-164.1–36.2) |

## More requests at once, through the gateway

| Requests at once | Output tokens/s | TTFT P50 (ms) |
| --- | --- | --- |
| 1 | 18 | 108 |
| 2 | 31 | 152 |
| 4 | 64 | 162 |
| 8 | 131 | 246 |
| 16 | 128 | 7483 |
