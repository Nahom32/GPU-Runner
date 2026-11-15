"""Sortable, collision-resistant identifiers (ULID layout).

An id is 26 Crockford base32 characters: a 48-bit millisecond timestamp
followed by 80 random bits. Ids created in different milliseconds sort in
creation order, which keeps ``gpu-run list`` chronological without an extra
column.
"""

from __future__ import annotations

import secrets
import time

_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_id(*, now_ms: int | None = None) -> str:
    """Return a new 26-character ULID-style id."""
    timestamp = int(time.time() * 1000) if now_ms is None else int(now_ms)
    value = ((timestamp & ((1 << 48) - 1)) << 80) | secrets.randbits(80)
    chars = []
    for _ in range(26):
        chars.append(_ALPHABET[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))
