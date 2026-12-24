# LLM inference gateway

Makes several [vLLM](https://github.com/vllm-project/vllm) servers behave like one reliable service. Apps use the normal OpenAI client and change only its base URL and key. The gateway picks a worker, streams the answer back, and deals with failures, overload and greedy users.

It runs on a laptop **without a GPU**, using simulated workers.

```mermaid
flowchart LR
    A[Apps<br>OpenAI client] --> G
    subgraph G [Gateway: one asyncio process]
        direction LR
        K[API key] --> L[Limits] --> Q[Fair queue] --> R[Router] --> P[Streaming proxy]
    end
    L <--> D[(Redis)]
    P --> W1[vLLM worker 1]
    P --> W2[vLLM worker 2]
    P --> W3[vLLM worker N]
    M[Prometheus + Grafana] -. scrape .-> G
```

## Quick start

You need Docker.

```bash
docker compose up --build --wait
docker compose run --rm demo
```

Then use it from any OpenAI client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="demo-alice")
stream = client.chat.completions.create(
    model="sim-model", messages=[{"role": "user", "content": "Hi"}], stream=True
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="")
```

The dashboard is at <http://localhost:3000>. To see a failure, send some traffic and run `docker compose kill worker1`. Here a worker was killed and restarted about 15 seconds later:

![Grafana dashboard while a worker is killed and restarted](docs/dashboard.png)

For a quick look without Grafana, `/stats` shows each worker's health, load and speed:

```bash
curl -H "Authorization: Bearer demo-alice" http://localhost:8000/stats
```

If a port is taken, set `GATEWAY_PORT`, `GRAFANA_PORT` or `PROMETHEUS_PORT`. All settings are in [gateway/config.py](gateway/config.py).

## Design decisions

| Decision | Reason | Cost |
|---|---|---|
| **Retry only before the first token.** The opening chunk, which has no text, is held back until real output arrives. | Until then the client has nothing, so moving to another worker is invisible. | None that users notice |
| **After that, end with an error event and no `[DONE]`.** | A retry could repeat or contradict text the client already has. | The user must ask again |
| **Queue in the gateway, not in the workers.** Whoever has received the fewest tokens goes next. | vLLM serves first come, first served by default, so a flood that reaches it has already won. | Needs a limit on requests per worker |
| **Circuit breakers as well as health checks.** | A worker can pass `/health` and still fail every request. | Two mechanisms to understand |
| **Look up worker names in the background.** | A dead container's name took 3 seconds to look up, and lookups share a few threads. One dead worker made healthy ones time out. | HTTPS workers do not benefit |
| **Allow requests when Redis is down.** | Staying up matters more here than exact limits. | Limits are off until Redis returns |
| **One gateway process.** | Routing state stays in memory: fast and simple. | A single point of failure |

## Benchmarks

Every value is the median of 5 runs, with the lowest and highest run in brackets. The scenarios were committed before they were run. Raw data for every request is in [bench/results](bench/results).

### Simulated workers (no GPU)

**One user floods the gateway** with about three times what the workers can handle:

| | Other users: TTFT P50 | TTFT P95 | Refused |
|---|---|---|---|
| No flood | 29 ms (29–29) | 30 ms (30–31) | 0% |
| Flood, first come first served | 10,686 ms (10,670–10,783) | 10,908 ms (10,867–11,008) | 68% (64–78) |
| Flood, fair queue | 94 ms (73–143) | 354 ms (276–447) | 0% |
| Flood, fair queue and token limits | 30 ms (30–33) | 249 ms (155–383) | 0% |

**One of three workers is killed**, with about 400 requests per run:

| | Failed without any output | Cut off mid-answer |
|---|---|---|
| Health checks only | 26 (23–43) | 3 (2–4) |
| + circuit breaker | 1 (0–4) | 3 (2–4) |
| + failover | 0 (0–0) | 3 (2–4) |

The breaker does most of the work. Answers that had already started cannot be saved.

**Routing**, with mixed short and long prompts:

| TTFT in ms | One slow worker: P50 | P99 | Equal workers: P50 | P99 |
|---|---|---|---|---|
| Round robin | 132 (119–277) | 11,620 (10,019–19,591) | 41 (37–115) | 783 (730–1,287) |
| Least busy (default) | 58 (41–146) | 1,676 (1,434–1,797) | 40 (36–120) | 894 (762–901) |
| Latency (TTFT × requests) | 303 (170–335) | 2,224 (1,654–2,439) | 272 (61–299) | 1,266 (1,032–1,602) |
| Least work | 39 (36–42) | 851 (785–1,396) | 34 (33–37) | 508 (497–749) |

- **Latency-aware routing was worse than simply counting requests.** TTFT depends mostly on prompt length, so a good worker looks slow just after a long prompt.
- **Least work** was added after seeing that. It divides TTFT by the amount of text read. It did best, but the simulator reads one prompt at a time, which is exactly what this strategy assumes. It is not the default until it has been tested on several real GPUs.
- With equal workers, least busy was no better than round robin.

**Routing with long answers**, of up to 512 tokens. "Fastest finish" is least work plus the time to write the answer: its expected length times the worker's measured speed. The gateway learns how much of `max_tokens` answers really use.

| Whole answer in ms | One slow worker: P50 | P95 | Equal workers: P50 | P95 |
|---|---|---|---|---|
| Round robin | 2,213 (2,181–2,317) | 9,251 (6,887–11,040) | 1,818 (1,760–1,927) | 4,724 (4,060–4,953) |
| Least busy (default) | 2,079 (1,884–2,221) | 6,777 (5,330–7,563) | 1,799 (1,747–1,949) | 4,597 (4,059–4,915) |
| Least work | 1,897 (1,804–1,986) | 4,544 (4,171–5,042) | 1,814 (1,761–1,945) | 4,657 (4,056–5,060) |
| Fastest finish | 1,914 (1,812–2,093) | 4,527 (4,225–5,091) | 1,787 (1,740–1,907) | 4,712 (4,060–4,845) |

- With a slow worker, fastest finish cut P95 by a third compared with least busy. **It was no better than least work**, because the simulated slow worker is equally slow at reading and writing, so reading speed alone already gives it away.
- With equal workers, the strategy made no real difference.

**Prefix-aware routing** cut P99 from 647 ms (542–703) to 394 ms (393–676) when each worker's cache could hold only some of the system prompts. When everything fitted in the cache, it made no real difference (393 ms for both). P50 did not improve in either case.

**Gateway overhead:** 1.3 ms (1.3–1.4) added to P50 TTFT and 1.7 ms (1.5–2.7) to P99, at 60 requests per second.

### Real GPU: one vLLM worker on a laptop RTX 2050 (4 GB)

| vLLM 0.35.0 with | Qwen2.5-0.5B-Instruct | Qwen2.5-3B-Instruct, 4-bit (AWQ) |
|---|---|---|
| Added to P50 TTFT by the gateway | 2.3 ms (2.0–3.6) | 3.2 ms (2.7–7.2) |
| vLLM stops after a client disconnects | 0.03 s | 0.03 to 0.07 s |
| Output with 1 request at a time | 105 tokens/s | 18 tokens/s |
| Output with 8 at once | 731 tokens/s | 131 tokens/s |
| Output with 16 at once (vLLM limited to 8) | 722 tokens/s | 128 tokens/s |

The official OpenAI client works with both, streaming and not.

With one worker, this says **nothing about routing or failover on real GPUs**.

## Limitations

- Routing, failover and fairness have been measured only with simulated workers.
- There is one gateway process. A second one would share the Redis limits, but not the queue or what it knows about workers.
- All workers must serve the same model.
- Token counts are estimated at 4 characters each, then corrected with the worker's real count.
- There is no TLS and no limit on request size, so put a reverse proxy in front.

For production, look first at [LiteLLM](https://docs.litellm.ai/) or the [vLLM production stack](https://docs.vllm.ai/projects/production-stack/en/latest/). This project was built to understand and measure the hard parts.

## Development

```bash
docker compose run --rm --build tests                             # all tests, with a real Redis
docker compose run --rm --build bench python -m bench.run all     # about 30 minutes
```

To use a real vLLM worker, see [docker-compose.gpu.yml](docker-compose.gpu.yml).
