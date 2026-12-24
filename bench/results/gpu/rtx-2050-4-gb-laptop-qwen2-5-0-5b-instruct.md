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
| P50 | 21.7 (20.0–23.3) | 24.1 (22.1–25.7) | 2.3 (2.0–3.6) |
| P99 | 35.1 (29.7–45.7) | 36.5 (34.5–41.7) | 1.6 (-4.4–4.9) |

## More requests at once, through the gateway

| Requests at once | Output tokens/s | TTFT P50 (ms) |
| --- | --- | --- |
| 1 | 105 | 30 |
| 2 | 198 | 44 |
| 4 | 384 | 44 |
| 8 | 731 | 59 |
| 16 | 722 | 1464 |
