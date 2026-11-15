"""Human-friendly durations such as ``48h``, ``1h30m``, or ``2d``.

Used for ``gpu-run submit --time`` now and the policy file's walltime
limits later. Units are d, h, m, and s, each at most once and from largest
to smallest. A bare number is rejected because it is ambiguous (Slurm reads
it as minutes, most people as hours).
"""

from __future__ import annotations

import re

_UNITS = {"d": 86400, "h": 3600, "m": 60, "s": 1}
_PART = re.compile(r"(\d+(?:\.\d+)?)\s*([dhms])")


class DurationError(ValueError):
    """Raised for a duration that cannot be parsed."""


def parse_duration(text: str) -> float:
    """Return the number of seconds in *text* (always positive)."""
    cleaned = text.strip().lower()
    if not cleaned:
        raise DurationError("empty duration")
    position = 0
    seen: list[str] = []
    total = 0.0
    for match in _PART.finditer(cleaned):
        if cleaned[position : match.start()].strip():
            break
        unit = match.group(2)
        if seen and list(_UNITS).index(unit) <= list(_UNITS).index(seen[-1]):
            raise DurationError(
                f"invalid duration {text!r}: use each unit once, largest first (like 1h30m)"
            )
        seen.append(unit)
        total += float(match.group(1)) * _UNITS[unit]
        position = match.end()
    if not seen or cleaned[position:].strip():
        raise DurationError(
            f"invalid duration {text!r}: use a number with a unit, like 45s, 90m, 48h, or 2d"
        )
    if total <= 0:
        raise DurationError(f"invalid duration {text!r}: must be longer than zero")
    return total


def format_duration(seconds: float) -> str:
    """Render *seconds* compactly with its two most significant units."""
    whole = int(seconds)
    days, rest = divmod(whole, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


_SIZE = re.compile(r"^(\d+(?:\.\d+)?)\s*([kmgt]?)(?:i?b)?$")
_SIZE_UNITS = {"": 1, "k": 2**10, "m": 2**20, "g": 2**30, "t": 2**40}


def parse_size(text: str) -> int | None:
    """Bytes in a size such as ``32G``, ``512M``, or ``64GiB`` (binary units).

    ``none`` means no limit and returns None. A bare number is bytes.
    """
    cleaned = text.strip().lower()
    if cleaned == "none":
        return None
    match = _SIZE.match(cleaned)
    if not match:
        raise DurationError(f"invalid size {text!r}: use a number with a unit, like 512M, 32G, or 1T")
    value = int(float(match.group(1)) * _SIZE_UNITS[match.group(2)])
    if value <= 0:
        raise DurationError(f"invalid size {text!r}: must be larger than zero")
    return value
