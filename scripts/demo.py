"""A short tour of the gateway using the official OpenAI client.

docker compose run --rm demo
"""

import argparse
import asyncio
import time
from collections import Counter

import openai


async def main(url: str) -> None:
    client = openai.AsyncOpenAI(base_url=f"{url}/v1", api_key="demo-alice")

    model = (await client.models.list()).data[0].id
    print(f"1. Model from /v1/models: {model}\n")

    print("2. Streaming, token by token:\n   ", end="")
    started = time.perf_counter()
    first = None
    stream = await client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": "Hi"}], stream=True, max_tokens=26
    )
    async for chunk in stream:
        if chunk.choices and (text := chunk.choices[0].delta.content):
            first = first or time.perf_counter()
            print(text, end="", flush=True)
    print(f"\n   First token after {(first - started) * 1000:.0f} ms\n")

    print("3. 60 requests, 12 at a time. worker3 is 2.5 times slower than the others:")
    limit = asyncio.Semaphore(12)

    async def ask(number: int) -> str:
        async with limit:
            reply = await client.chat.completions.with_raw_response.create(
                model=model,
                messages=[{"role": "user", "content": f"Question {number} " + "x" * 2000}],
                max_tokens=20,
                stream=True,
            )
            async for _ in reply.parse():
                pass
            return reply.headers["x-routed-worker"]

    counts = Counter(await asyncio.gather(*(ask(n) for n in range(60))))
    for worker, count in sorted(counts.items()):
        print(f"   {worker:15} {count:3} {'#' * count}")

    print("\n4. A wrong key gets the usual OpenAI error:")
    try:
        await client.with_options(api_key="wrong").models.list()
    except openai.AuthenticationError as error:
        print(f"   {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    asyncio.run(main(parser.parse_args().url))
