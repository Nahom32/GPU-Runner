import sqlite3

from gpu_run.storage import database


def _pragma(tmp_path, name):
    with database.connect(tmp_path / "test.db") as conn:
        return conn.execute(f"PRAGMA {name}").fetchone()[0]


def test_connect_returns_sqlite_connection(tmp_path):
    with database.connect(tmp_path / "test.db") as conn:
        assert isinstance(conn, sqlite3.Connection)


def test_wal_mode_is_enabled(tmp_path):
    assert _pragma(tmp_path, "journal_mode") == "wal"


def test_foreign_keys_are_enabled(tmp_path):
    assert _pragma(tmp_path, "foreign_keys") == 1


def test_busy_timeout_is_set(tmp_path):
    assert _pragma(tmp_path, "busy_timeout") >= database.BUSY_TIMEOUT_MS


def test_migrations_roll_forward_via_factory(tmp_path):
    from gpu_run.storage import migrations

    with database.connect(tmp_path / "test.db") as conn:
        migrations.apply(conn)
        version = conn.execute("SELECT MAX(version) FROM _gpu_run_migrations").fetchone()[0]
    assert version == migrations.SCHEMA_VERSION