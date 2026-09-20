"""SQLite connection factory.

Connections are created in WAL mode with foreign keys enabled and a busy
timeout, as required by the storage model. Only the supervisor writes; every
caller taking a connection from :func:`connect` gets the same guarantees.
"""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

BUSY_TIMEOUT_MS = 5000


@contextlib.contextmanager
def connect(path: str | Path) -> sqlite3.Connection:
    """Open a configured SQLite connection to *path*, committing on success.

    Raises :class:`sqlite3.Error` on failure; the enclosing transaction is
    rolled back and the connection closed before the exception propagates.
    """
    conn = sqlite3.connect(str(path), timeout=BUSY_TIMEOUT_MS / 1000)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()