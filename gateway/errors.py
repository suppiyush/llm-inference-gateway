"""Errors in the same JSON shape that OpenAI clients expect."""

import json

from fastapi.responses import JSONResponse


class ApiError(Exception):
    """An error that is reported to the client."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        type: str = "invalid_request_error",
        retry_after: float | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.type = type
        self.headers = dict(headers or {})
        if retry_after is not None:
            # The header takes whole seconds, so round up.
            self.headers["Retry-After"] = str(max(1, int(retry_after + 0.999)))

    def body(self) -> dict:
        error = {"message": self.message, "type": self.type, "param": None, "code": self.code}
        return {"error": error}

    def response(self) -> JSONResponse:
        return JSONResponse(self.body(), self.status, headers=self.headers)

    def sse_event(self) -> bytes:
        """Used when the answer has started, so the status code can no longer change."""
        return b"data: " + json.dumps(self.body()).encode() + b"\n\n"


def server_error(status: int, code: str, message: str, retry_after: float | None = None):
    return ApiError(status, code, message, type="server_error", retry_after=retry_after)


class WorkerFailed(Exception):
    """A worker could not answer. The request may be retried on another worker."""

    def __init__(self, reason: str, retryable: bool = True) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retryable = retryable


class ClientGone(Exception):
    """The client disconnected, so nobody is waiting for the answer."""
