import pytest

from gpu_run import config as config_module


def _write_toml(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_missing_file_uses_defaults(tmp_path):
    cfg = config_module.load_config(tmp_path / "does-not-exist.toml")
    assert cfg.server.socket_path == "~/.local/state/gpu-run/supervisor.sock"
    assert cfg.monitor.interval_seconds == 10
    assert cfg.monitor.retention_days == 14
    assert cfg.logs.max_bytes == 104857600
    assert cfg.logs.backup_count == 3
    assert cfg.notifications.max_attempts == 8
    assert cfg.notifications.telegram.enabled is False
    assert cfg.notifications.email.enabled is False


def test_toml_file_overrides_defaults(tmp_path):
    path = _write_toml(
        tmp_path,
        """
[server]
name = "my-gpu"

[monitor]
interval_seconds = 30

[logs]
max_bytes = 1000

[notifications]
max_attempts = 3

[notifications.telegram]
enabled = true
""",
    )
    cfg = config_module.load_config(path)
    assert cfg.server.name == "my-gpu"
    assert cfg.monitor.interval_seconds == 30
    assert cfg.logs.max_bytes == 1000
    assert cfg.notifications.max_attempts == 3
    assert cfg.notifications.telegram.enabled is True


def test_empty_toml_uses_defaults(tmp_path):
    cfg = config_module.load_config(_write_toml(tmp_path, ""))
    assert cfg.monitor.interval_seconds == 10


def test_invalid_toml_raises(tmp_path):
    path = _write_toml(tmp_path, "[server")
    with pytest.raises(config_module.ConfigError):
        config_module.load_config(path)


def test_unknown_top_level_key_rejected(tmp_path):
    path = _write_toml(tmp_path, "[bogus]\nx = 1\n")
    with pytest.raises(config_module.ConfigError):
        config_module.load_config(path)


def test_unknown_nested_key_rejected(tmp_path):
    path = _write_toml(tmp_path, "[monitor]\ninterval_seconds = 10\nbogus = true\n")
    with pytest.raises(config_module.ConfigError):
        config_module.load_config(path)


def test_wrong_type_rejected(tmp_path):
    path = _write_toml(tmp_path, "[monitor]\ninterval_seconds = \"ten\"\n")
    with pytest.raises(config_module.ConfigError):
        config_module.load_config(path)


def test_secrets_read_from_env(tmp_path):
    path = _write_toml(tmp_path, "[notifications.telegram]\nenabled = true\n")
    cfg = config_module.load_config(path)
    secrets = config_module.collect_secrets(
        cfg,
        {"GPU_RUN_TELEGRAM_BOT_TOKEN": "super-secret-token", "GPU_RUN_TELEGRAM_CHAT_ID": "12345"},
    )
    assert secrets == {"super-secret-token", "12345"}


def test_secret_values_never_in_parsed_object(tmp_path):
    path = _write_toml(tmp_path, "[notifications.telegram]\nenabled = true\n")
    cfg = config_module.load_config(path)
    config_module.collect_secrets(
        cfg,
        {"GPU_RUN_TELEGRAM_BOT_TOKEN": "super-secret-token", "GPU_RUN_TELEGRAM_CHAT_ID": "12345"},
    )
    dump = cfg.model_dump_json()
    assert "super-secret-token" not in dump
    assert "12345" not in dump


def test_redaction_masks_secret_values():
    out = config_module.redact(
        "auth token=super-secret-token and pw123",
        {"super-secret-token", "pw123"},
    )
    assert "super-secret-token" not in out
    assert "pw123" not in out
    assert out.count(config_module.REDACTED) == 2


def test_redaction_preserves_positional_data(tmp_path):
    cfg = config_module.load_config(tmp_path / "nope.toml")
    secrets = config_module.collect_secrets(
        cfg,
        {"GPU_RUN_SMTP_PASSWORD": "plaintextpassword", "GPU_RUN_SMTP_USERNAME": "alice"},
    )
    out = config_module.redact(
        "job wiki-train failed; cwd=/tmp/train plaintextpassword",
        secrets,
    )
    assert "/tmp/train" in out
    assert "wiki-train" in out
    assert "plaintextpassword" not in out


def test_job_overrides_defaults():
    ov = config_module.JobOverrides()
    assert ov.cwd is None
    assert ov.env_allowlist == []
    assert ov.disable_oom_detection is False
    assert ov.disable_stall_detection is False


def test_job_overrides_reject_unknown_keys():
    with pytest.raises(config_module.ConfigError):
        config_module.JobOverrides.model_validate({"bogus": 1})


def test_job_overrides_accept_known_fields():
    ov = config_module.JobOverrides(
        cwd="/data",
        env_allowlist=["HF_HOME"],
        disable_oom_detection=True,
        disable_stall_detection=True,
    )
    assert ov.cwd == "/data"
    assert ov.env_allowlist == ["HF_HOME"]
    assert ov.disable_oom_detection is True
    assert ov.disable_stall_detection is True