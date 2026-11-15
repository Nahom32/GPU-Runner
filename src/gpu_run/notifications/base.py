"""What a notification provider is (spec section 5.10)."""

from __future__ import annotations

from typing import Protocol


class DeliveryError(Exception):
    """A provider could not deliver a message.

    *retryable* errors (timeouts, rate limits, server errors) are tried again
    with backoff; permanent ones (a wrong token or chat) end the delivery.
    *retry_after* is a provider's hint, in seconds, for when to try again.
    """

    def __init__(self, message: str, *, retryable: bool = True, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


class Provider(Protocol):
    name: str

    async def send(self, text: str) -> None:
        """Deliver *text*, or raise :class:`DeliveryError`."""
