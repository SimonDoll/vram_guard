"""Root test configuration: gate GPU tests behind ``pytest --gpu``.

A plain ``pytest`` run deselects every test marked ``@pytest.mark.gpu``, so the
default suite is CPU-only and CI never needs a marker filter. Pass ``--gpu`` on
a machine with a CUDA/ROCm device to include the real-device comparison tests
under ``tests/gpu/``.
"""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the ``--gpu`` flag that includes GPU-requiring tests."""
    parser.addoption(
        "--gpu",
        action="store_true",
        default=False,
        help="run tests marked @pytest.mark.gpu (requires a CUDA/ROCm GPU)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect ``gpu``-marked tests unless ``--gpu`` was passed."""
    if config.getoption("--gpu"):
        return
    deselected = [item for item in items if "gpu" in item.keywords]
    if deselected:
        items[:] = [item for item in items if "gpu" not in item.keywords]
        config.hook.pytest_deselected(items=deselected)
