"""Shared fixtures for all tests."""

from pathlib import Path

import pytest


@pytest.fixture
def benchmark_data_dir():
    """Return path to benchmark data directory."""
    return Path(__file__).parent / "data" / "benchmarks"
