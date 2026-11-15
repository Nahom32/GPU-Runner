"""Synchronous client for the supervisor socket, used by the CLI.

Each call opens a connection, sends one request frame, and reads response
frames until the exchange is complete: one frame for most requests, or a
stream of ``log_chunk`` frames ending in ``log_end`` for ``logs``.
"""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any, Iterator, Mapping

from gpu_run.protocol import (
    BROKER_REQUESTS,
    BROKER_RESPONSES,
    MAX_FRAME_BYTES,
    SUPERVISOR_REQUESTS,
    SUPERVISOR_RESPONSES,
    Message,
    ProtocolError,
    Registry,
    decode,
    encode,
)

DEFAULT_TIMEOUT_SECONDS = 30.0


class ClientError(Exception):
    """Base class for client-side failures."""


class SupervisorUnavailable(ClientError):
    """Raised when nothing is listening on the socket."""

    def __init__(self, socket_path: Path, reason: str, peer: str = "gpu-run supervisor") -> None:
        super().__init__(f"cannot reach the {peer} at {socket_path}: {reason}")
        self.socket_path = socket_path
        self.peer = peer


class SupervisorError(ClientError):
    """Raised when the supervisor answers with an ``error`` frame."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class SupervisorClient:
    """Talks to one supervisor over its Unix-domain socket."""

    requests: Registry = SUPERVISOR_REQUESTS
    responses: Registry = SUPERVISOR_RESPONSES
    peer = "gpu-run supervisor"

    def __init__(
        self, socket_path: str | Path, *, timeout: float = DEFAULT_TIMEOUT_SECONDS
    ) -> None:
        self.socket_path = Path(socket_path)
        self.timeout = timeout

    def request(self, msg_type: str, payload: Mapping[str, Any] | None = None) -> Message:
        """Send one request and return its single response."""
        with self._connect(self.timeout) as sock:
            sock.sendall(encode(msg_type, payload, registry=self.requests, ref="1"))
            reader = sock.makefile("rb")
            return self._read(reader)

    def stream(
        self, msg_type: str, payload: Mapping[str, Any] | None = None
    ) -> Iterator[Message]:
        """Send one request and yield responses until ``log_end`` or an error.

        Streams have no read timeout, because ``logs --follow`` may wait for a
        long-running job.
        """
        with self._connect(None) as sock:
            sock.sendall(encode(msg_type, payload, registry=self.requests))
            reader = sock.makefile("rb")
            while True:
                message = self._read(reader)
                yield message
                if message.type == "log_end":
                    return

    def _connect(self, timeout: float | None) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(str(self.socket_path))
        except FileNotFoundError:
            sock.close()
            raise SupervisorUnavailable(self.socket_path, "the socket does not exist", self.peer) from None
        except ConnectionRefusedError:
            sock.close()
            raise SupervisorUnavailable(self.socket_path, "nothing is listening", self.peer) from None
        except OSError as exc:
            sock.close()
            raise SupervisorUnavailable(self.socket_path, str(exc), self.peer) from None
        return sock

    def _read(self, reader) -> Message:
        line = reader.readline(MAX_FRAME_BYTES + 1)
        if not line:
            raise ClientError("the supervisor closed the connection without answering")
        try:
            message = decode(line, registry=self.responses)
        except ProtocolError as exc:
            raise ClientError(f"unreadable reply from the {self.peer}: {exc}") from exc
        if message.type == "error":
            raise SupervisorError(message.payload.code, message.payload.message)
        return message


class BrokerViewClient(SupervisorClient):
    """Read-only requests (gpus, queue) to the system GPU broker."""

    requests = BROKER_REQUESTS
    responses = BROKER_RESPONSES
    peer = "GPU broker"
