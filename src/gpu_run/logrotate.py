"""Size-based copy-and-truncate log rotation (spec section 5.5).

Jobs write their logs directly through file descriptors opened with
``O_APPEND``, so the supervisor is never in the output path. Rotation
therefore cannot rename the live file (the job would keep writing to the
renamed one). Instead it copies the file to ``<name>.1`` and truncates it in
place; with ``O_APPEND`` every later write lands at the new end of the file,
so no hole of NUL bytes appears.

Lines written between the copy and the truncate are lost. The window is a
single copy of at most ``max_bytes`` plus whatever arrived since the last
check, and it is the documented price of keeping Python out of the output path.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def rotate_if_needed(path: str | Path, *, max_bytes: int, backup_count: int) -> bool:
    """Rotate *path* if it exceeds *max_bytes*; True if it was rotated.

    Backups are ``<name>.1`` (newest) through ``<name>.<backup_count>``; the
    oldest is dropped. With ``backup_count == 0`` the old output is discarded.
    """
    log = Path(path)
    try:
        size = log.stat().st_size
    except FileNotFoundError:
        return False
    if size <= max_bytes:
        return False

    if backup_count > 0:
        oldest = _backup(log, backup_count)
        oldest.unlink(missing_ok=True)
        for generation in range(backup_count - 1, 0, -1):
            source = _backup(log, generation)
            if source.exists():
                os.replace(source, _backup(log, generation + 1))
        shutil.copyfile(log, _backup(log, 1))
    os.truncate(log, 0)
    return True


def _backup(log: Path, generation: int) -> Path:
    return log.with_name(f"{log.name}.{generation}")
