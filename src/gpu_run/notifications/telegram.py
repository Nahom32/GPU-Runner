"""Telegram notifications through the Bot API (spec section 5.10).

The bot token lives only in an environment variable and in memory. It is
part of every request URL, so error messages are built without the URL
and scrubbed of the token as well.
"""

from __future__ import annotations

from typing import Any, Mapping

import httpx

from gpu_run.notifications.base import DeliveryError

API_BASE = "https://api.telegram.org"
MAX_MESSAGE_LENGTH = 4096
DEFAULT_TIMEOUT_SECONDS = 10.0


class TelegramProvider:
    name = "telegram"

    def __init__(
        self,
        token: str,
        chat_id: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        api_base: str = API_BASE,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._token = token
        self._chat_id = chat_id
        self._timeout = timeout
        self._url = f"{api_base}/bot{token}/sendMessage"
        self._transport = transport

    def _clean(self, text: str) -> str:
        return text.replace(self._token, "[redacted]") if self._token else text

    async def send(self, text: str) -> None:
        if len(text) > MAX_MESSAGE_LENGTH:
            text = text[: MAX_MESSAGE_LENGTH - 1] + "…"
        body = {"chat_id": self._chat_id, "text": text, "disable_web_page_preview": True}
        try:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
                response = await client.post(self._url, json=body)
        except httpx.TimeoutException:
            raise DeliveryError("Telegram did not answer in time") from None
        except httpx.HTTPError as exc:
            raise DeliveryError(self._clean(f"could not reach Telegram ({type(exc).__name__})")) from None

        data: dict[str, Any] = {}
        try:
            data = response.json()
        except ValueError:
            pass
        if response.status_code == 200 and data.get("ok") is True:
            return
        description = self._clean(str(data.get("description") or response.reason_phrase or "no description"))
        status = response.status_code
        if status == 429:
            retry_after = (data.get("parameters") or {}).get("retry_after")
            raise DeliveryError(f"Telegram rate limit (429): {description}", retry_after=retry_after)
        if status in (400, 401, 403, 404):
            # A wrong token, a chat the bot cannot post to, or a bad request:
            # retrying cannot fix any of them.
            raise DeliveryError(f"Telegram refused the message ({status}): {description}", retryable=False)
        raise DeliveryError(f"Telegram error ({status}): {description}")


def telegram_from_env(
    enabled: bool, token_env: str, chat_id_env: str, environ: Mapping[str, str], *, api_url: str = API_BASE
) -> tuple[TelegramProvider | None, str | None]:
    """Build the provider from the named environment variables, or say why it cannot be built."""
    if not enabled:
        return None, None
    missing = [name for name in (token_env, chat_id_env) if not environ.get(name)]
    if missing:
        return None, f"Telegram is enabled but {' and '.join(missing)} is not set; notifications are off"
    return TelegramProvider(environ[token_env], environ[chat_id_env], api_base=api_url.rstrip("/")), None
