# Results with a REAL GPU: RTX 2050 4 GB laptop

One vLLM 0.35.0 worker with Qwen/Qwen2.5-0.5B-Instruct. One worker cannot show anything about routing or failover.

## Checks

| Check | Result |
| --- | --- |
| Official client, streaming and not | same text both ways: 'A bicycle is a simple and efficient mean'… |
| Usage chunk when asked for | 58 tokens in total |
| vLLM's own 400 reaches the client | status 400 |
| Disconnect stops vLLM (streaming) | idle after 0.03 s |
| Disconnect stops vLLM (non-streaming) | idle after 0.03 s |

## Time to first token added by the gateway (ms), one request at a time

|  | Direct | Gateway | Added |
| --- | --- | --- | --- |
| P50 | 20.2 (19.9–20.6) | 22.1 (22.1–22.6) | 2.0 (1.7–2.3) |
| P99 | 38.8 (35.0–45.2) | 41.8 (36.0–56.4) | 5.4 (-4.8–11.2) |

## More requests at once, through the gateway

| Requests at once | Output tokens/s | TTFT P50 (ms) |
| --- | --- | --- |
| 1 | 106 | 24 |
| 2 | 196 | 40 |
| 4 | 380 | 45 |
| 8 | 725 | 64 |
| 16 | 717 | 1485 |
