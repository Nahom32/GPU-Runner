import pytest

from gpu_run.durations import DurationError, format_duration, parse_duration


@pytest.mark.parametrize(
    "text,seconds",
    [
        ("45s", 45),
        ("90m", 5400),
        ("48h", 172800),
        ("2d", 172800),
        ("1h30m", 5400),
        ("1d 2h", 93600),
        ("1.5h", 5400),
        (" 10M ", 600),
    ],
)
def test_parse_duration(text, seconds):
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "10", "h", "5x", "-5m", "0s", "1h-30m", "1h 1h"])
def test_invalid_durations_rejected(text):
    with pytest.raises(DurationError):
        parse_duration(text)


@pytest.mark.parametrize(
    "seconds,text",
    [
        (0, "0s"),
        (12.4, "12s"),
        (250, "4m 10s"),
        (3 * 3600 + 5 * 60, "3h 05m"),
        (2 * 86400 + 3 * 3600 + 59, "2d 3h"),
    ],
)
def test_format_duration(seconds, text):
    assert format_duration(seconds) == text
