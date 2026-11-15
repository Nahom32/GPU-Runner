"""Migrations run only after an online backup of an existing database succeeds."""

import sqlite3

import pytest

from gpu_run.storage import database, migrations
from gpu_run.storage.repositories import Repository


def _make_v2_database(path):
    with database.connect(path) as conn:
        migrations.apply(conn, target_version=2)
        conn.execute(
            "INSERT INTO jobs (id, name, argv_json, uses_shell, state, env_redacted_json, "
            "submitted_at, stdout_path, stderr_path) "
            "VALUES ('j1', 'old', '[\"true\"]', 0, 'RUNNING', '{}', "
            "'2026-01-01T00:00:00+00:00', '/o', '/e')"
        )


def test_upgrading_existing_database_writes_backup_first(tmp_path):
    db = tmp_path / "gpu-run.db"
    _make_v2_database(db)

    with Repository.open(db) as repo:
        assert repo.get_job("j1")["name"] == "old"

    backups = sorted(tmp_path.glob("gpu-run.db.v2-*.bak"))
    assert len(backups) == 1
    backup = sqlite3.connect(backups[0])
    try:
        assert backup.execute("SELECT name FROM jobs").fetchall() == [("old",)]
        assert migrations.current_version(backup) == 2
    finally:
        backup.close()


def test_fresh_database_needs_no_backup(tmp_path):
    db = tmp_path / "gpu-run.db"
    with Repository.open(db):
        pass
    assert list(tmp_path.glob("*.bak")) == []


def test_current_database_is_not_backed_up_again(tmp_path):
    db = tmp_path / "gpu-run.db"
    _make_v2_database(db)
    with Repository.open(db):
        pass
    with Repository.open(db):
        pass
    assert len(list(tmp_path.glob("*.bak"))) == 1


def test_failed_backup_aborts_migration(tmp_path):
    db = tmp_path / "gpu-run.db"
    _make_v2_database(db)
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")

    with database.connect(db) as conn:
        with pytest.raises(migrations.MigrationError):
            migrations.upgrade(conn, backup_dir=blocker / "backups", db_name="gpu-run.db")
        assert migrations.current_version(conn) == 2
