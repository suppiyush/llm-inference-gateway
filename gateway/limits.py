"""Requests-per-minute and tokens-per-minute limits, kept in Redis.

Each user has two token buckets. A bucket holds up to one minute's allowance and refills
steadily. The real token count is only known after the answer, so a request first pays an
estimate and the difference is settled at the end.
"""

import logging
import time

import redis.asyncio as redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

from gateway.errors import ApiError

log = logging.getLogger("gateway")

# Redis runs a script as one step, so two requests can never spend the same allowance.
# KEYS: request bucket, token bucket.  ARGV: limit and cost for each, then `force`.
SCRIPT = """
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local force = ARGV[5] == '1'
local left, wait = {}, {}
local allowed = true
for i = 1, 2 do
  local limit, cost = tonumber(ARGV[2 * i - 1]), tonumber(ARGV[2 * i])
  left[i], wait[i] = 0, 0
  if limit > 0 then
    local saved = redis.call('HMGET', KEYS[i], 'left', 'at')
    local amount = tonumber(saved[1]) or limit
    local at = tonumber(saved[2]) or now
    left[i] = math.min(limit, amount + math.max(0, now - at) * limit / 60)
    if not force and left[i] < cost then
      allowed = false
      wait[i] = (cost - left[i]) * 60 / limit
    end
  end
end
for i = 1, 2 do
  local limit, cost = tonumber(ARGV[2 * i - 1]), tonumber(ARGV[2 * i])
  if limit > 0 then
    if allowed then left[i] = math.min(limit, left[i] - cost) end
    redis.call('HSET', KEYS[i], 'left', tostring(left[i]), 'at', tostring(now))
    redis.call('EXPIRE', KEYS[i], 3600)
  end
end
return {allowed and 1 or 0, tostring(left[1]), tostring(left[2]),
        tostring(wait[1]), tostring(wait[2])}
"""

PAUSE_AFTER_ERROR_S = 5.0


class RateLimiter:
    def __init__(self, url: str, requests_per_minute: int, tokens_per_minute: int, metrics):
        self.rpm = requests_per_minute
        self.tpm = tokens_per_minute
        self.metrics = metrics
        self.skip_until = 0.0
        self.redis = None
        if url and (self.rpm or self.tpm):
            self.redis = redis.from_url(
                url,
                socket_timeout=0.25,
                socket_connect_timeout=0.25,
                retry=Retry(NoBackoff(), 0),
            )
            self.script = self.redis.register_script(SCRIPT)

    async def _run(self, user: str, requests: int, tokens: int, force: bool) -> list | None:
        """Returns None when there are no limits or Redis is down.

        Requests are allowed when Redis is down: staying up matters more here than exact
        limits. After an error Redis is skipped for a few seconds, so that requests do not
        each wait for a timeout.
        """
        if self.redis is None or time.monotonic() < self.skip_until:
            return None
        keys = [f"limit:{{{user}}}:requests", f"limit:{{{user}}}:tokens"]
        try:
            return await self.script(
                keys, [self.rpm, requests, self.tpm, tokens, "1" if force else "0"]
            )
        except (RedisError, OSError) as error:
            self.skip_until = time.monotonic() + PAUSE_AFTER_ERROR_S
            self.metrics.limits_unavailable.inc()
            log.error("rate limits are off, Redis failed: %r", error)
            return None

    async def reserve(self, user: str, tokens: int) -> dict[str, str]:
        """Pay for one request. Returns rate limit headers, or raises a 429."""
        if self.redis is not None and self.tpm and tokens > self.tpm:
            raise ApiError(
                429,
                "request_too_large",
                f"This request may use {tokens} tokens, above the limit of {self.tpm} per minute.",
                type="rate_limit_error",
                headers={"x-should-retry": "false"},  # waiting cannot help
            )
        result = await self._run(user, 1, tokens, force=False)
        if result is None:
            return {}
        allowed = result[0] == 1
        requests_left, tokens_left, request_wait, token_wait = (float(v) for v in result[1:])
        headers = {}
        if self.rpm:
            headers["x-ratelimit-limit-requests"] = str(self.rpm)
            headers["x-ratelimit-remaining-requests"] = str(max(0, int(requests_left)))
        if self.tpm:
            headers["x-ratelimit-limit-tokens"] = str(self.tpm)
            headers["x-ratelimit-remaining-tokens"] = str(max(0, int(tokens_left)))
        if allowed:
            return headers
        kind = "requests" if request_wait >= token_wait else "tokens"
        self.metrics.limited.labels(user, kind).inc()
        raise ApiError(
            429,
            "rate_limit_exceeded",
            f"You reached your limit of {kind} per minute.",
            type="rate_limit_error",
            retry_after=max(request_wait, token_wait),
            headers=headers,
        )

    async def correct(self, user: str, difference: int) -> None:
        """Charge (or give back, if negative) the gap between the estimate and real use."""
        if difference:
            await self._run(user, 0, difference, force=True)

    async def close(self) -> None:
        if self.redis is not None:
            await self.redis.aclose()
