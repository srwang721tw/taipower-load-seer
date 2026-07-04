"""Shared pytest fixtures."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest


@pytest.fixture()
def isolated_mlflow(tmp_path, monkeypatch):
    """Point MLflow at an isolated per-test SQLite tracking store.

    MLflow's default artifact store is CWD-relative ("./mlruns") regardless of
    the tracking *metadata* backend, so this also removes any stray "mlruns"
    directory the test run creates in the project root.
    """
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    project_mlruns = Path("mlruns")
    existing_entries = set(project_mlruns.iterdir()) if project_mlruns.exists() else set()

    yield

    for entry in set(project_mlruns.iterdir()) - existing_entries:
        shutil.rmtree(entry, ignore_errors=True)
