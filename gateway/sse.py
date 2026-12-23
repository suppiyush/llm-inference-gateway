"""Reading Server-Sent Events from a worker."""

import json


class SSEParser:
    """Turns network chunks into whole events.

    One chunk may hold several events, or only part of one, so incomplete data is kept
    until the rest arrives.
    """

    def __init__(self) -> None:
        self._buffer = b""

    def feed(self, chunk: bytes) -> list[bytes]:
        """Return the `data:` content of every event completed by this chunk."""
        self._buffer += chunk
        if b"\r" in self._buffer:
            # Keep a trailing \r: its \n may be in the next chunk.
            tail = b"\r" if self._buffer.endswith(b"\r") else b""
            body = self._buffer[: len(self._buffer) - len(tail)]
            self._buffer = body.replace(b"\r\n", b"\n") + tail
        *events, self._buffer = self._buffer.split(b"\n\n")
        found = []
        for event in events:
            lines = [ln[5:].removeprefix(b" ") for ln in event.split(b"\n") if ln[:5] == b"data:"]
            if lines:
                found.append(b"\n".join(lines))
        return found


def encode(data: bytes) -> bytes:
    return b"data: " + data + b"\n\n"


def parse_chunk(data: bytes) -> dict:
    """Parse one event. Anything that is not a JSON object is treated as empty."""
    try:
        chunk = json.loads(data)
    except ValueError:
        return {}
    return chunk if isinstance(chunk, dict) else {}


def has_output(chunk: dict) -> bool:
    """True once the model has produced something: text, reasoning, a tool call or an end.

    The opening chunk only says `role: assistant`, so it does not count as a token.
    """
    for choice in chunk.get("choices") or []:
        if choice.get("finish_reason"):
            return True
        delta = choice.get("delta") or {}
        if any(value for name, value in delta.items() if name != "role"):
            return True
    return False


def is_usage_only(chunk: dict) -> bool:
    """The extra last chunk that `include_usage` adds."""
    return bool(chunk.get("usage")) and not chunk.get("choices")
