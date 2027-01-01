"""Shared fixtures for all tests."""

import os
from pathlib import Path

import pytest

# On GitHub Actions, Typer styles its help output even if it is captured.
os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"


@pytest.fixture
def benchmark_data_dir():
    """Return path to benchmark data directory."""
    return Path(__file__).parent / "data" / "benchmarks"


@pytest.fixture(autouse=True)
def _installed_manifest_is_untouched():
    """Fail a test that rewrites the manifest of the developer's installed data."""
    manifest = Path(__file__).parent.parent / "data" / "manifest.json"
    before = manifest.read_bytes() if manifest.is_file() else None
    yield
    after = manifest.read_bytes() if manifest.is_file() else None
    assert after == before, f"test changed {manifest}; point it to tmp_path"
