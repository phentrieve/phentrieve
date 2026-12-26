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
