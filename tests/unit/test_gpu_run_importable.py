import importlib


def test_gpu_run_package_imports():
    assert importlib.import_module("gpu_run")


def test_all_top_level_modules_import():
    for name in (
        "cli",
        "config",
        "protocol",
        "supervisor",
        "processes",
        "wrapper",
        "lifecycle",
        "recovery",
    ):
        assert importlib.import_module(f"gpu_run.{name}") is not None


def test_cli_entry_point_resolves():
    from gpu_run.cli import app

    assert app is not None


def test_supervisor_entry_point_resolves():
    from gpu_run.supervisor import main

    assert callable(main)

def test_broker_package_imports():
    for name in ("broker", "broker.server", "broker.local"):
        assert importlib.import_module(f"gpu_run.{name}") is not None


def test_broker_entry_point_resolves():
    from gpu_run.broker.server import main

    assert callable(main)


def test_email_provider_removed():
    import importlib.util

    # Email notifications are deferred (spec section 15); the empty module is gone.
    assert importlib.util.find_spec("gpu_run.notifications.email") is None
