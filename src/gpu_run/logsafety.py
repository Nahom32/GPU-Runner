"""Keep secrets out of the daemons' logs (which systemd keeps in the journal)."""

from __future__ import annotations

import logging
from typing import Iterable

from gpu_run.config import redact

# httpx logs every request URL at INFO. A Telegram request URL contains the
# bot token, so its per-request logs are never wanted.
NOISY_LOGGERS = ("httpx", "httpcore")


class RedactingFilter(logging.Filter):
    """Replace every known secret in a log record's final message."""

    def __init__(self, secrets: Iterable[str]) -> None:
        super().__init__()
        self.secrets = [s for s in secrets if s]

    def filter(self, record: logging.LogRecord) -> bool:
        if self.secrets:
            message = record.getMessage()
            cleaned = redact(message, self.secrets)
            if record.exc_info and not record.exc_text:
                record.exc_text = logging.Formatter().formatException(record.exc_info)
            if record.exc_text:
                record.exc_text = redact(record.exc_text, self.secrets)
            if cleaned != message:
                record.msg, record.args = cleaned, None
        return True


def protect_logs(secrets: Iterable[str]) -> None:
    """Silence request-URL logging and redact *secrets* on every root handler."""
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    redactor = RedactingFilter(secrets)
    for handler in logging.getLogger().handlers:
        handler.addFilter(redactor)
