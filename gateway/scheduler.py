"""Decides which waiting request goes next, and limits how many each worker gets.

Requests wait here, not inside the workers. vLLM serves first come, first served, so once a
flood of requests reaches a worker it is too late to be fair.
"""

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field

from gateway.errors import ApiError, server_error
from gateway.workers import Worker


@dataclass(eq=False)
class Ticket:
    """One request's place in the queue. It is reused if the request is retried."""

    user: str
    cost: int  # estimated tokens
    prompt_tokens: int = 0  # estimated
    max_output: int = 0  # the most tokens the answer may have
    expected_output: float = 0.0  # how many it will probably have
    blocks: list[int] = field(default_factory=list)
    tried: set[str] = field(default_factory=set)
    turn: asyncio.Future | None = None
    charged: bool = False  # True once the user has paid for this turn


class NoWorkerAvailable(Exception):
    """Every worker is unhealthy, has an open circuit, or was already tried."""


class FairQueue:
    """The user who has received the least service goes next.

    `served` counts tokens per user. A user who was away does not collect credit: on return
    they start level with whoever is being served now.
    """

    def __init__(self, fair: bool = True) -> None:
        self.fair = fair
        self.waiting: dict[str, deque[Ticket]] = {}
        self.served: dict[str, float] = {}
        self.level = 0.0  # `served` of the user picked most recently

    def _group(self, user: str) -> str:
        return user if self.fair else "everyone"

    def __len__(self) -> int:
        return sum(len(tickets) for tickets in self.waiting.values())

    def length_for(self, user: str) -> int:
        return len(self.waiting.get(self._group(user), ()))

    def push(self, ticket: Ticket) -> None:
        group = self._group(ticket.user)
        if group not in self.waiting:
            self.waiting[group] = deque()
            self.served[group] = max(self.served.get(group, 0.0), self.level)
        self.waiting[group].append(ticket)

    def _next_group(self) -> str:
        return min(self.waiting, key=self.served.__getitem__)

    def peek(self) -> Ticket:
        return self.waiting[self._next_group()][0]

    def pop(self) -> Ticket:
        group = self._next_group()
        ticket = self.waiting[group].popleft()
        self.level = self.served[group]
        self.served[group] += ticket.cost
        ticket.charged = True
        if not self.waiting[group]:
            del self.waiting[group]
        return ticket

    def remove(self, ticket: Ticket) -> None:
        """Does nothing if the ticket has already left the queue."""
        group = self._group(ticket.user)
        if ticket in self.waiting.get(group, ()):
            self.waiting[group].remove(ticket)
            if not self.waiting[group]:
                del self.waiting[group]

    def correct(self, ticket: Ticket, used: int) -> None:
        """Replace the estimate with what the request really used.

        A request that never got its turn was not charged, so it gets nothing back.
        Otherwise a user could gain priority by sending requests that are refused.
        """
        if ticket.charged:
            self.served[self._group(ticket.user)] += used - ticket.cost


class Lease:
    """Permission to send one request to one worker. It must be finished exactly once."""

    def __init__(self, scheduler: "Scheduler", worker: Worker, prompt_tokens: int) -> None:
        self.scheduler = scheduler
        self.worker = worker
        self.prompt_tokens = prompt_tokens
        self.reading_prompt = True
        worker.pending_tokens += prompt_tokens
        self.tokens_ahead = worker.pending_tokens
        self.started = time.monotonic()
        self.finished = False
        self.is_trial = worker.breaker.start_request()
        worker.inflight += 1

    def first_token(self, seconds: float) -> None:
        self.worker.record_ttft(seconds, self.tokens_ahead)
        self._prompt_was_read()

    def _prompt_was_read(self) -> None:
        if self.reading_prompt:
            self.reading_prompt = False
            self.worker.pending_tokens -= self.prompt_tokens

    def finish(self, success: bool | None) -> None:
        """`success` is None if the client cancelled. This never awaits, so a cancelled
        task cannot skip it halfway and leak the slot."""
        if self.finished:
            return
        self.finished = True
        self._prompt_was_read()
        self.worker.inflight -= 1
        self.worker.breaker.finish_request(self.is_trial, success)
        self.scheduler.note_duration(time.monotonic() - self.started)
        self.scheduler.dispatch()


class Scheduler:
    def __init__(
        self,
        workers: list[Worker],
        router,
        max_inflight_per_worker: int,
        max_queue: int,
        max_queue_per_user: int,
        queue_timeout_s: float,
        fair: bool = True,
    ) -> None:
        self.workers = workers
        self.router = router
        self.max_inflight = max_inflight_per_worker
        self.max_queue = max_queue
        self.max_queue_per_user = max_queue_per_user
        self.queue_timeout_s = queue_timeout_s
        self.queue = FairQueue(fair)
        self.retries: deque[Ticket] = deque()  # already waited once, so they go first
        self.average_duration = 1.0
        self.output_share = 1.0  # how much of its maximum an answer usually uses

    async def acquire(self, ticket: Ticket) -> Lease:
        """Wait for a worker. Raises NoWorkerAvailable or ApiError."""
        if not any(w.available() and w.name not in ticket.tried for w in self.workers):
            raise NoWorkerAvailable
        ticket.turn = asyncio.get_running_loop().create_future()
        if ticket.tried:
            self.retries.append(ticket)
        else:
            self._check_space(ticket.user)
            self.queue.push(ticket)
        self.dispatch()
        try:
            async with asyncio.timeout(self.queue_timeout_s):
                return await ticket.turn
        except (asyncio.CancelledError, TimeoutError) as reason:
            if ticket.turn.done() and not ticket.turn.cancelled():
                ticket.turn.result().finish(None)  # granted at the same moment: give it back
            elif ticket in self.retries:
                self.retries.remove(ticket)
            else:
                self.queue.remove(ticket)
            if isinstance(reason, TimeoutError):
                raise server_error(
                    503, "queue_timeout", "No worker became free in time.", self.expected_wait()
                ) from None
            raise

    def _check_space(self, user: str) -> None:
        if len(self.queue) >= self.max_queue:
            raise server_error(
                503, "overloaded", "The gateway is overloaded.", self.expected_wait()
            )
        if self.queue.length_for(user) >= self.max_queue_per_user:
            raise ApiError(
                429,
                "too_many_queued_requests",
                "You have too many requests waiting.",
                type="rate_limit_error",
                retry_after=self.expected_wait(),
            )

    def dispatch(self) -> None:
        """Hand out free slots. Called whenever a slot or a worker may have become free."""
        for ticket in list(self.retries):
            if ticket.turn.cancelled():
                self.retries.remove(ticket)
            elif candidates := self._candidates(ticket):
                self.retries.remove(ticket)
                self._grant(ticket, candidates)
        while self.queue:
            ticket = self.queue.peek()
            if ticket.turn.cancelled():  # the client left, but its task has not run yet
                self.queue.remove(ticket)
            elif candidates := self._candidates(ticket):
                self._grant(self.queue.pop(), candidates)
            else:
                break

    def _candidates(self, ticket: Ticket) -> list[Worker]:
        return [
            w
            for w in self.workers
            if w.inflight < self.max_inflight and w.name not in ticket.tried and w.available()
        ]

    def _grant(self, ticket: Ticket, candidates: list[Worker]) -> None:
        ticket.expected_output = ticket.max_output * self.output_share
        worker = self.router.choose(candidates, ticket)
        ticket.turn.set_result(Lease(self, worker, ticket.prompt_tokens))

    def note_duration(self, seconds: float) -> None:
        self.average_duration += 0.1 * (seconds - self.average_duration)

    def note_output(self, ticket: Ticket, tokens: int) -> None:
        """Clients often allow far more tokens than the answer needs, so learn the usual share."""
        if tokens and ticket.max_output:
            self.output_share += 0.1 * (tokens / ticket.max_output - self.output_share)

    def expected_wait(self) -> float:
        """Rough time to clear the queue, used for Retry-After (1 to 30 seconds)."""
        slots = self.max_inflight * max(1, sum(w.available() for w in self.workers))
        return min(30.0, max(1.0, self.average_duration * len(self.queue) / slots))
