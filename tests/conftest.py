"""Tests that use PyTorch live in tests/torch/ and run in a second pytest process (`make test`):
on macOS, PyTorch's OpenMP library next to LightGBM's in one process crashes it (segfault).
Run them with ``OUTAGE_TORCH_TESTS=1 pytest tests/torch``."""

import os
import sys

TORCH_RUN = os.environ.get("OUTAGE_TORCH_TESTS") == "1"
collect_ignore = [] if TORCH_RUN else ["torch"]


def pytest_collection_finish(session):
    """Fail fast, before any test runs, if both libraries ended up in this process."""
    bad = ("lightgbm", "sklearn") if TORCH_RUN else ("torch",)
    loaded = [m for m in bad if m in sys.modules]
    if loaded:
        raise RuntimeError(f"{loaded} loaded in this test process; it segfaults on macOS "
                           "next to the other OpenMP library (see tests/conftest.py)")  # fmt: skip
