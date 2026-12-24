"""HTTP API of the simulated worker: the parts of vLLM's API that the gateway uses."""

import asyncio
import json
import os
import time
import uuid
from contextlib import aclosing
from dataclasses import asdict

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from simworker.engine import Engine, SimConfig, answer_length, count_tokens

DEFAULT_MAX_TOKENS = 64
WORDS = "this answer comes from a simulated worker and no real model was used ".split()


class WorkerDied(Exception):
    """Raised mid-response so the server drops the connection, like a crash would."""


def config_from_env() -> SimConfig:
    config = SimConfig()
    for name in asdict(config):
        value = os.environ.get(f"SIM_{name.upper()}")
        if value is not None:
            config.update({name: value.lower() == "true" if value in ("true", "false") else value})
    return config


def prompt_text(messages: list[dict]) -> str:
    return "\n".join(f"{m.get('role')}: {m.get('content')}" for m in messages)


def create_app(config: SimConfig | None = None, model: str | None = None) -> FastAPI:
    app = FastAPI(title="Simulated vLLM worker")
    engine = Engine(config or config_from_env())
    model = model or os.environ.get("SIM_MODEL", "sim-model")
    app.state.engine = engine

    @app.get("/health")
    async def health() -> Response:
        return Response(status_code=200 if engine.config.healthy else 503)

    @app.get("/v1/models")
    async def models() -> dict:
        return {
            "object": "list",
            "data": [{"id": model, "object": "model", "created": 0, "owned_by": "simulated"}],
        }

    @app.post("/admin/config")
    async def set_config(request: Request) -> Response:
        """Change speed, capacity or failures while running."""
        try:
            engine.config.update(await request.json())
        except ValueError as error:
            return JSONResponse({"error": str(error)}, 400)
        return JSONResponse(asdict(engine.config))

    @app.get("/admin/state")
    async def state() -> dict:
        names = ("running", "waiting", "received", "finished", "cancelled")
        names += ("prompt_tokens", "cached_tokens")
        return {name: getattr(engine, name) for name in names}

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        """The same metric names as vLLM, so one dashboard works for both."""
        label = f'{{model_name="{model}"}}'
        return PlainTextResponse(
            "# TYPE vllm:num_requests_running gauge\n"
            f"vllm:num_requests_running{label} {engine.running}\n"
            "# TYPE vllm:num_requests_waiting gauge\n"
            f"vllm:num_requests_waiting{label} {engine.waiting}\n"
            "# TYPE vllm:prefix_cache_queries_total counter\n"
            f"vllm:prefix_cache_queries_total{label} {engine.prompt_tokens}\n"
            "# TYPE vllm:prefix_cache_hits_total counter\n"
            f"vllm:prefix_cache_hits_total{label} {engine.cached_tokens}\n"
        )

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        body = await request.json()
        if not body.get("messages"):
            return api_error(400, "messages must not be empty")
        if body.get("model") != model:
            return api_error(404, f"The model `{body.get('model')}` does not exist.")

        every = engine.config.error_rate_every
        if every and (engine.received + 1) % every == 0:
            engine.received += 1
            return api_error(500, "simulated internal error")
        if engine.config.hang:
            await asyncio.sleep(3600)

        prompt = prompt_text(body["messages"])
        max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
        answer = Answer(engine, model, prompt, max_tokens or DEFAULT_MAX_TOKENS)
        if body.get("stream"):
            options = body.get("stream_options") or {}
            events = answer.stream(bool(options.get("include_usage")))
            return StreamingResponse(events, media_type="text/event-stream")
        return await until_disconnect(request, answer.full())

    return app


class Answer:
    def __init__(self, engine: Engine, model: str, prompt: str, max_tokens: int) -> None:
        self.engine = engine
        self.prompt = prompt
        self.length = answer_length(prompt, max_tokens, engine.config.min_output_share)
        self.finish_reason = "length" if self.length == max_tokens else "stop"
        self.base = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "created": int(time.time()),
            "model": model,
        }

    def usage(self) -> dict:
        prompt_tokens = count_tokens(self.prompt)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": self.length,
            "total_tokens": prompt_tokens + self.length,
        }

    async def tokens(self):
        """Yield each word, applying any configured crash."""
        config = self.engine.config
        async with aclosing(self.engine.generate(self.prompt, self.length)) as steps:
            async for index in steps:
                if config.die_before_first_token:
                    raise WorkerDied
                if config.die_after_tokens and index >= config.die_after_tokens:
                    raise WorkerDied
                yield WORDS[index % len(WORDS)] + " "

    async def stream(self, include_usage: bool):
        def event(**fields) -> str:
            chunk = {**self.base, "object": "chat.completion.chunk", **fields}
            return f"data: {json.dumps(chunk)}\n\n"

        def choice(delta: dict, finish_reason: str | None = None) -> list[dict]:
            return [{"index": 0, "delta": delta, "finish_reason": finish_reason}]

        async with aclosing(self.tokens()) as words:
            first = True
            if self.engine.config.die_before_first_token:
                yield event(choices=choice({"role": "assistant", "content": ""}))
            async for word in words:
                if first:
                    yield event(choices=choice({"role": "assistant", "content": ""}))
                    first = False
                yield event(choices=choice({"content": word}))
        yield event(choices=choice({}, self.finish_reason))
        if include_usage:
            yield event(choices=[], usage=self.usage())
        yield "data: [DONE]\n\n"

    async def full(self) -> Response:
        async with aclosing(self.tokens()) as words:
            text = "".join([word async for word in words])
        message = {"role": "assistant", "content": text}
        choice = {"index": 0, "message": message, "finish_reason": self.finish_reason}
        return JSONResponse(
            {**self.base, "object": "chat.completion", "choices": [choice], "usage": self.usage()}
        )


async def until_disconnect(request: Request, work) -> Response:
    """Stop working on a non-streaming answer when the caller goes away."""

    async def gone() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    answer, disconnect = asyncio.create_task(work), asyncio.create_task(gone())
    await asyncio.wait({answer, disconnect}, return_when=asyncio.FIRST_COMPLETED)
    disconnect.cancel()
    if answer.done():
        return answer.result()
    answer.cancel()
    return Response(status_code=499)


def api_error(status: int, message: str) -> JSONResponse:
    error = {"message": message, "type": "BadRequestError", "param": None, "code": status}
    return JSONResponse({"error": error}, status)
