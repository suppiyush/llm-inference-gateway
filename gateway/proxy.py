"""Sends one client request to a worker, and to another one if the first fails.

The main rule: a request may move to another worker only while the client has received
nothing. After that a retry could repeat or contradict text the client already has, so the
stream ends with an error event instead.
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field

import httpx
from fastapi import Request
from fastapi.responses import Response, StreamingResponse

from gateway import sse
from gateway.config import Settings
from gateway.errors import ApiError, ClientGone, WorkerFailed, server_error
from gateway.limits import RateLimiter
from gateway.metrics import Metrics
from gateway.routing import prefix_blocks
from gateway.scheduler import Lease, NoWorkerAvailable, Scheduler, Ticket

log = logging.getLogger("gateway")

CHARS_PER_TOKEN = 4  # rough average for English
DONE = b"[DONE]"


@dataclass
class Job:
    """One client request, from arrival to its final outcome."""

    id: str
    user: str
    body: dict
    ticket: Ticket
    received: float = field(default_factory=time.monotonic)
    attempts: int = 0
    worker: str = "-"
    ttft: float | None = None
    finished: bool = False

    @property
    def stream(self) -> bool:
        return self.body.get("stream") is True

    @property
    def wants_usage(self) -> bool:
        return bool((self.body.get("stream_options") or {}).get("include_usage"))

    def worker_body(self) -> bytes:
        """The client's JSON, plus a request for token counts, which the limits need."""
        body = self.body
        if self.stream:
            options = {**(body.get("stream_options") or {}), "include_usage": True}
            body = {**body, "stream_options": options}
        return json.dumps(body, ensure_ascii=False).encode()


def read_job(raw: bytes, request_id: str, user: str, default_max_tokens: int) -> Job:
    """Check only what the gateway itself needs. The worker validates the rest."""

    def bad(message: str) -> ApiError:
        return ApiError(400, "invalid_request", message)

    try:
        body = json.loads(raw)
    except ValueError:
        raise bad("The request body is not valid JSON.") from None
    if not isinstance(body, dict):
        raise bad("The request body must be a JSON object.")
    if not isinstance(body.get("model"), str):
        raise bad("`model` is required.")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise bad("`messages` must be a list with at least one message.")
    if not all(isinstance(message, dict) for message in messages):
        raise bad("Each message must be an object.")
    if not isinstance(body.get("stream"), bool | None):
        raise bad("`stream` must be true or false.")
    if not isinstance(body.get("stream_options"), dict | None):
        raise bad("`stream_options` must be an object.")

    def positive(name: str, default: int) -> int:
        value = body.get(name)
        if value is None:
            return default
        if type(value) is not int or value < 1:
            raise bad(f"`{name}` must be a positive whole number.")
        return value

    max_tokens = positive("max_completion_tokens", positive("max_tokens", default_max_tokens))
    text = "\n".join(f"{m.get('role')}: {m.get('content')}" for m in messages)
    prompt_tokens = len(text) // CHARS_PER_TOKEN + 1
    max_output = max_tokens * positive("n", 1)
    ticket = Ticket(
        user,
        cost=prompt_tokens + max_output,
        prompt_tokens=prompt_tokens,
        max_output=max_output,
        blocks=prefix_blocks(text),
    )
    return Job(request_id, user, body, ticket)


class WorkerStream:
    """An open streaming response from a worker."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.chunks = response.aiter_raw()
        self.parser = sse.SSEParser()

    async def next_events(self) -> list[bytes] | None:
        """The next whole events, or None once the worker has closed the stream."""
        async for chunk in self.chunks:
            if events := self.parser.feed(chunk):
                return events
        return None


class Proxy:
    def __init__(
        self,
        settings: Settings,
        scheduler: Scheduler,
        limits: RateLimiter,
        metrics: Metrics,
        client: httpx.AsyncClient,
    ) -> None:
        self.settings = settings
        self.scheduler = scheduler
        self.limits = limits
        self.metrics = metrics
        self.client = client
        self.background: set[asyncio.Task] = set()

    # ---- one request -----------------------------------------------------------------

    async def handle(self, request: Request, job: Job) -> Response:
        try:
            limit_headers = await self.limits.reserve(job.user, job.ticket.cost)
        except ApiError:
            job.finished = True  # nothing was reserved, so there is nothing to settle
            self.metrics.requests.labels(job.user, "rejected").inc()
            raise
        attempt = self._try_stream if job.stream else self._try_full
        try:
            response = await until_disconnect(request, self._with_failover(job, attempt))
        except ClientGone:
            self.finish(job, "cancelled", 0)
            return Response(status_code=499)
        except ApiError as error:
            rejected = error.code in ("overloaded", "too_many_queued_requests", "queue_timeout")
            self.finish(job, "rejected" if rejected else "failed", 0)
            raise
        except BaseException:
            self.finish(job, "failed", 0)
            raise
        response.headers.update(limit_headers)
        return response

    async def _with_failover(self, job: Job, attempt) -> Response:
        """Try different workers until one answers or the attempts run out."""
        failure: WorkerFailed | None = None
        while job.attempts < self.settings.max_attempts:
            try:
                lease = await self.scheduler.acquire(job.ticket)
            except NoWorkerAvailable:
                if failure:
                    break
                raise server_error(
                    503, "no_worker_available", "No worker is available.", retry_after=2
                ) from None
            worker = lease.worker
            if job.attempts == 0:
                self.metrics.queue_wait.observe(time.monotonic() - job.received)
            else:
                self.metrics.retries.inc()
            job.attempts += 1
            job.worker = worker.name
            self.metrics.worker_requests.labels(worker.name).inc()
            try:
                return await attempt(job, lease)
            except WorkerFailed as error:
                lease.finish(False)
                self.worker_failed(job, error)
                job.ticket.tried.add(worker.name)
                failure = error
                if not error.retryable:
                    break
            except BaseException:  # includes cancellation when the client leaves
                lease.finish(None)
                raise
        if "timeout" in failure.reason:
            raise server_error(504, "worker_timeout", "The worker took too long to answer.")
        raise server_error(502, "worker_failed", "The workers could not answer this request.")

    def _request(self, job: Job, lease: Lease) -> httpx.Request:
        headers = {"Content-Type": "application/json", "X-Request-Id": job.id}
        headers["Host"] = lease.worker.name  # the address below may be a bare IP
        headers["Accept-Encoding"] = "identity"  # compressed streams would be delayed
        if self.settings.worker_api_key:
            headers["Authorization"] = f"Bearer {self.settings.worker_api_key}"
        url = f"{lease.worker.address}/v1/chat/completions"
        return self.client.build_request("POST", url, content=job.worker_body(), headers=headers)

    # ---- non-streaming -----------------------------------------------------------------

    async def _try_full(self, job: Job, lease: Lease) -> Response:
        try:
            async with asyncio.timeout(self.settings.total_timeout_s):
                reply = await self.client.send(self._request(job, lease))
        except TimeoutError:
            # The answer may simply be long, so doing all the work again would not help.
            raise WorkerFailed("total_timeout", retryable=False) from None
        except httpx.HTTPError as error:
            raise WorkerFailed("connection") from error
        if reply.status_code >= 500:
            raise WorkerFailed("http_5xx")
        if reply.status_code >= 400:
            return self._client_mistake(job, lease, reply)
        usage = sse.parse_chunk(reply.content).get("usage") or {}
        lease.finish(True)
        self.finish(job, "ok", self._count_usage(job, usage))
        return self._reply(job, reply)

    def _client_mistake(self, job: Job, lease: Lease, reply: httpx.Response) -> Response:
        """A 4xx is about the request, so pass it on: no retry, no blame for the worker."""
        lease.finish(True)
        self.finish(job, "client_error", 0)
        return self._reply(job, reply)

    def _reply(self, job: Job, reply: httpx.Response) -> Response:
        return Response(
            reply.content,
            reply.status_code,
            headers={"X-Routed-Worker": job.worker},
            media_type=reply.headers.get("content-type", "application/json"),
        )

    # ---- streaming -------------------------------------------------------------------

    async def _try_stream(self, job: Job, lease: Lease) -> Response:
        """Return only once the first real token is here. Until then nothing has been sent
        to the client, so any failure can still move to another worker."""
        sent = time.monotonic()
        reply = None
        try:
            async with asyncio.timeout(self.settings.first_token_timeout_s):
                reply = await self.client.send(self._request(job, lease), stream=True)
                if reply.status_code >= 400:
                    await reply.aread()
                    if reply.status_code >= 500:
                        raise WorkerFailed("http_5xx")
                    return self._client_mistake(job, lease, reply)
                stream = WorkerStream(reply)
                events = await self._read_until_first_token(stream)
        except BaseException as error:
            if reply is not None:
                self.run_in_background(reply.aclose())
            if isinstance(error, TimeoutError):
                raise WorkerFailed("first_token_timeout") from None
            if isinstance(error, httpx.HTTPError):
                raise WorkerFailed("connection") from error
            raise
        now = time.monotonic()
        job.ttft = now - job.received
        lease.first_token(now - sent)
        self.metrics.worker_ttft.labels(job.worker).observe(now - sent)
        self.metrics.ttft.labels(job.user).observe(job.ttft)
        return StreamedAnswer(self, job, lease, stream, events)

    @staticmethod
    async def _read_until_first_token(stream: WorkerStream) -> list[bytes]:
        held: list[bytes] = []
        while (events := await stream.next_events()) is not None:
            held += events
            for event in events:
                chunk = sse.parse_chunk(event)
                if sse.has_output(chunk):
                    return held
                if chunk.get("error"):
                    raise WorkerFailed("error_event")
                if event == DONE:
                    raise WorkerFailed("empty_answer")
        raise WorkerFailed("closed_early")

    # ---- bookkeeping -----------------------------------------------------------------

    def worker_failed(self, job: Job, failure: WorkerFailed) -> None:
        self.metrics.worker_failures.labels(job.worker, failure.reason).inc()
        log.warning(
            "request=%s worker=%s failure=%s cause=%r",
            job.id,
            job.worker,
            failure.reason,
            failure.__cause__,
        )

    def _count_usage(self, job: Job, usage: dict) -> int:
        prompt = usage.get("prompt_tokens") or 0
        completion = usage.get("completion_tokens") or 0
        self.metrics.tokens.labels(job.worker, "prompt").inc(prompt)
        self.metrics.tokens.labels(job.worker, "completion").inc(completion)
        self.scheduler.note_output(job.ticket, completion)
        return prompt + completion

    def finish(self, job: Job, outcome: str, tokens_used: int) -> None:
        """Record the outcome once, and settle the token estimate against real use."""
        if job.finished:
            return
        job.finished = True
        self.metrics.requests.labels(job.user, outcome).inc()
        self.scheduler.queue.correct(job.ticket, tokens_used)
        self.run_in_background(self.limits.correct(job.user, tokens_used - job.ticket.cost))
        log.info(
            "request=%s user=%s worker=%s outcome=%s attempts=%d ttft=%s total=%.3f",
            job.id,
            job.user,
            job.worker,
            outcome,
            job.attempts,
            "-" if job.ttft is None else f"{job.ttft:.3f}",
            time.monotonic() - job.received,
        )

    def run_in_background(self, work) -> None:
        """For cleanup that must finish even if the request's own task is cancelled."""
        task = asyncio.create_task(work)
        self.background.add(task)
        task.add_done_callback(self._background_done)

    async def drain(self) -> None:
        """Wait for the cleanup that is still running."""
        while waiting_for := set(self.background):
            await asyncio.gather(*waiting_for, return_exceptions=True)
            # Remove them here. Awaiting finished tasks does not let the event loop run, so
            # their own callbacks might never get the chance to, and this would not end.
            self.background -= waiting_for

    def _background_done(self, task: asyncio.Task) -> None:
        self.background.discard(task)
        if not task.cancelled() and (error := task.exception()):
            log.error("background task failed: %r", error)


class StreamedAnswer(StreamingResponse):
    """Passes a worker's stream to the client, and cleans up however it ends."""

    def __init__(
        self, proxy: Proxy, job: Job, lease: Lease, stream: WorkerStream, events: list[bytes]
    ) -> None:
        super().__init__(
            self.relay(events),
            media_type="text/event-stream",
            headers={
                "X-Routed-Worker": job.worker,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # asks nginx, if there is one, not to buffer
            },
        )
        self.proxy = proxy
        self.job = job
        self.lease = lease
        self.stream = stream
        self.first_token_at = time.monotonic()
        self.usage: dict = {}
        self.output_chunks = 0
        self.outcome = "cancelled"  # unless the stream reaches its end or fails
        self.closed = False

    async def __call__(self, scope, receive, send) -> None:
        # Cleanup is here and not in relay(): if the client leaves before the first chunk is
        # sent, relay() never starts and its `finally` would never run.
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.close()

    async def relay(self, events: list[bytes] | None):
        idle_timeout = self.proxy.settings.idle_timeout_s
        try:
            while events is not None:
                output = self.read(events)
                if output:
                    yield output
                if self.outcome == "ok":
                    # Let the worker close its side, so that the connection can be reused.
                    async with asyncio.timeout(1):
                        await self.stream.next_events()
                    return
                if self.outcome == "failed":
                    return
                async with asyncio.timeout(idle_timeout):
                    events = await self.stream.next_events()
            reason = "closed_early"
        except TimeoutError:
            reason = "idle_timeout"
        except httpx.HTTPError:
            reason = "connection"
        if self.outcome != "ok":
            yield self.fail(reason)

    def read(self, events: list[bytes]) -> bytes:
        """Handle some events and return the bytes to pass on."""
        output = []
        for event in events:
            if event == DONE:
                self.outcome = "ok"
                output.append(sse.encode(event))
                break
            chunk = sse.parse_chunk(event)
            if chunk.get("error"):
                output.append(self.fail("error_event"))
                break
            if chunk.get("usage"):
                self.usage = chunk["usage"]
            if sse.is_usage_only(chunk) and not self.job.wants_usage:
                continue  # the gateway asked for this one, not the client
            self.output_chunks += sse.has_output(chunk)
            output.append(sse.encode(event))
        return b"".join(output)

    def fail(self, reason: str) -> bytes:
        """End with an error and without [DONE], so nobody takes the answer as complete."""
        self.outcome = "failed"
        self.proxy.worker_failed(self.job, WorkerFailed(reason))
        return server_error(
            502, "stream_interrupted", "The worker failed before the answer was complete."
        ).sse_event()

    def close(self) -> None:
        """Never awaits, so cancellation cannot interrupt it. Safe to call twice."""
        if self.closed:
            return
        self.closed = True
        self.proxy.run_in_background(self.stream.response.aclose())  # stops the worker
        self.lease.finish({"ok": True, "failed": False}.get(self.outcome))
        proxy, job = self.proxy, self.job
        if self.usage:
            used = proxy._count_usage(job, self.usage)
            seconds = time.monotonic() - self.first_token_at
            tokens = (self.usage.get("completion_tokens") or 0) - 1
            if tokens > 0 and seconds > 0:
                proxy.metrics.speed.observe(tokens / seconds)
                self.lease.worker.writing.record(seconds, tokens)
        else:  # cut short: one chunk is roughly one token
            used = job.ticket.prompt_tokens + self.output_chunks
        proxy.finish(job, self.outcome, used)


async def until_disconnect(request: Request, work) -> Response:
    """Do the work, but cancel it if the client disconnects first."""

    async def client_leaves() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    answer = asyncio.create_task(work)
    leaving = asyncio.create_task(client_leaves())
    try:
        await asyncio.wait({answer, leaving}, return_when=asyncio.FIRST_COMPLETED)
        if answer.done():
            return answer.result()
        raise ClientGone
    finally:
        answer.cancel()
        leaving.cancel()
        await asyncio.gather(answer, leaving, return_exceptions=True)
