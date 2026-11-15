"""Copy-and-truncate log rotation (spec section 5.5)."""

import os

from gpu_run.logrotate import rotate_if_needed


def _write(path, data):
    with open(path, "ab") as fh:
        fh.write(data)


def test_small_file_is_left_alone(tmp_path):
    log = tmp_path / "stdout.log"
    _write(log, b"x" * 10)
    assert rotate_if_needed(log, max_bytes=100, backup_count=3) is False
    assert log.read_bytes() == b"x" * 10
    assert not (tmp_path / "stdout.log.1").exists()


def test_missing_file_is_not_an_error(tmp_path):
    assert rotate_if_needed(tmp_path / "nope.log", max_bytes=1, backup_count=1) is False


def test_large_file_is_copied_then_truncated(tmp_path):
    log = tmp_path / "stdout.log"
    _write(log, b"a" * 200)
    assert rotate_if_needed(log, max_bytes=100, backup_count=3) is True
    assert (tmp_path / "stdout.log.1").read_bytes() == b"a" * 200
    assert log.read_bytes() == b""


def test_backups_shift_and_are_capped(tmp_path):
    log = tmp_path / "stdout.log"
    for generation in b"abcde":
        _write(log, bytes([generation]) * 200)
        rotate_if_needed(log, max_bytes=100, backup_count=3)
    assert (tmp_path / "stdout.log.1").read_bytes() == b"e" * 200
    assert (tmp_path / "stdout.log.2").read_bytes() == b"d" * 200
    assert (tmp_path / "stdout.log.3").read_bytes() == b"c" * 200
    assert not (tmp_path / "stdout.log.4").exists()


def test_zero_backups_discards_old_output(tmp_path):
    log = tmp_path / "stdout.log"
    _write(log, b"a" * 200)
    assert rotate_if_needed(log, max_bytes=100, backup_count=0) is True
    assert log.read_bytes() == b""
    assert list(tmp_path.iterdir()) == [log]


def test_writer_with_an_append_descriptor_continues_at_the_start(tmp_path):
    log = tmp_path / "stdout.log"
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, b"a" * 200)
        rotate_if_needed(log, max_bytes=100, backup_count=1)
        os.write(fd, b"after\n")
    finally:
        os.close(fd)
    # No hole of NUL bytes where the old content used to be.
    assert log.read_bytes() == b"after\n"
