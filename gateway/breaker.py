"""Circuit breaker: stop sending requests to a worker that keeps failing.

closed ──(N failures in a row)──> open ──(wait)──> half-open
  ^                                ^                  │
  │                                └──(trial fails)───┤
  └───────────────(trial succeeds)────────────────────┘
"""

import time
from collections.abc import Callable

CLOSED, HALF_OPEN, OPEN = "closed", "half_open", "open"


class CircuitBreaker:
    def __init__(
        self,
        failure_limit: int = 3,
        open_seconds: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_limit = failure_limit
        self.open_seconds = open_seconds
        self.clock = clock
        self.failures = 0
        self.opened_at: float | None = None
        self.trial_running = False

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return CLOSED
        if self.clock() - self.opened_at >= self.open_seconds:
            return HALF_OPEN
        return OPEN

    def allows_request(self) -> bool:
        state = self.state
        return state == CLOSED or (state == HALF_OPEN and not self.trial_running)

    def start_request(self) -> bool:
        """Call when a request is sent. Returns True if it is the half-open trial."""
        if self.state == HALF_OPEN:
            self.trial_running = True
            return True
        return False

    def finish_request(self, is_trial: bool, success: bool | None) -> None:
        """`success` is None when the client cancelled, which says nothing about the worker."""
        if is_trial:
            self.trial_running = False
        elif self.opened_at is not None:
            return  # an old request from before the breaker opened: ignore it
        if success:
            self.failures = 0
            self.opened_at = None
        elif success is False:
            self.failures += 1
            if is_trial or self.failures >= self.failure_limit:
                self.opened_at = self.clock()
