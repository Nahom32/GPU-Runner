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