"""A simple timing model of one LLM server. No real model is involved.

Each request goes through the stages a vLLM request does:
  1. wait for a free slot (first come, first served)
  2. prefill: read the prompt, one prompt at a time, skipping any cached prefix
  3. decode: produce tokens one by one, slower when more requests are running
"""

import asyncio
import hashlib
import random
import time
from collections import OrderedDict
from dataclasses import dataclass, fields

CHARS_PER_TOKEN = 4
BLOCK_TOKENS = 64  # same block size as vLLM v0.35.0


@dataclass
class SimConfig:
    # Speed and capacity
    speed: float = 1.0  # 0.25 makes the worker four times slower
    slots: int = 8  # requests that can run at once
    prefill_tokens_per_s: float = 4000.0
    token_interval_s: float = 0.02  # gap between output tokens with one request running
    batch_slowdown: float = 0.05  # each extra running request adds 5% to that gap
    cache_blocks: int = 2000  # prefix cache size, in blocks
    min_output_share: float = 1.0  # below 1, answers end early, at a random length
    # Failures
    healthy: bool = True  # False: /health returns 503
    error_rate_every: int = 0  # N: every Nth request gets a 500
    hang: bool = False  # accept requests but never answer
    die_before_first_token: bool = False  # drop the connection after the role chunk
    die_after_tokens: int = 0  # N: drop the connection after N output tokens

    def update(self, values: dict) -> None:
        known = {f.name: type(getattr(self, f.name)) for f in fields(self)}
        for name, value in values.items():
            if name not in known:
                raise ValueError(f"unknown setting: {name}")
            setattr(self, name, known[name](value))


class PrefixCache:
    """Remembers which prompt blocks were seen recently (least recently used is dropped)."""

    def __init__(self) -> None:
        self.blocks: OrderedDict[bytes, None] = OrderedDict()

    def lookup_and_store(self, prompt: str, max_blocks: int) -> int:
        """Return how many leading tokens were cached, then store this prompt's blocks."""
        size = BLOCK_TOKENS * CHARS_PER_TOKEN
        digest = b""
        hits = 0
        still_matching = True
        for start in range(0, len(prompt) - size + 1, size):
            digest = hashlib.sha256(digest + prompt[start : start + size].encode()).digest()
            if digest in self.blocks:
                self.blocks.move_to_end(digest)
                hits += still_matching
            else:
                still_matching = False
                self.blocks[digest] = None
        while len(self.blocks) > max_blocks:
            self.blocks.popitem(last=False)
        return hits * BLOCK_TOKENS


class Engine:
    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.cache = PrefixCache()
        self.gpu = asyncio.Lock()  # only one prompt is read at a time
        self.running = 0
        self.waiters: list[asyncio.Future] = []
        self.received = 0
        self.finished = 0
        self.cancelled = 0
        self.cached_tokens = 0
        self.prompt_tokens = 0

    @property
    def waiting(self) -> int:
        return len(self.waiters)

    async def _take_slot(self) -> None:
        if self.running < self.config.slots and not self.waiters:
            self.running += 1
            return
        turn = asyncio.get_running_loop().create_future()
        self.waiters.append(turn)
        try:
            await turn
        except asyncio.CancelledError:
            if turn.done() and not turn.cancelled():
                self._free_slot()  # we were given the slot but no longer want it
            else:
                self.waiters.remove(turn)
            raise

    def _free_slot(self) -> None:
        self.running -= 1
        while self.waiters and self.running < self.config.slots:
            turn = self.waiters.pop(0)
            if not turn.done():
                self.running += 1
                turn.set_result(None)

    async def generate(self, prompt: str, max_tokens: int):
        """Yield once per output token. Closing this generator frees the slot."""
        self.received += 1
        done = False
        try:
            await self._take_slot()
            try:
                prompt_tokens = count_tokens(prompt)
                async with self.gpu:
                    cached = self.cache.lookup_and_store(prompt, self.config.cache_blocks)
                    self.prompt_tokens += prompt_tokens
                    self.cached_tokens += cached
                    rate = self.config.prefill_tokens_per_s * self.config.speed
                    await asyncio.sleep(max(1, prompt_tokens - cached) / rate)
                yield 0
                next_at = time.perf_counter()
                for index in range(1, max_tokens):
                    slowdown = 1 + self.config.batch_slowdown * (self.running - 1)
                    # Work from a schedule so small sleep errors do not add up.
                    next_at += self.config.token_interval_s * slowdown / self.config.speed
                    await asyncio.sleep(max(0.0, next_at - time.perf_counter()))
                    yield index
                done = True
            finally:
                self._free_slot()
        finally:
            if done:
                self.finished += 1
            else:
                self.cancelled += 1


def answer_length(prompt: str, max_tokens: int, min_share: float) -> int:
    """Random, but the same prompt always gets the same length."""
    share = random.Random(prompt).uniform(min_share, 1.0)
    return max(1, round(max_tokens * share))


def count_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)
