"""Test setup shared by every engine. Sets the runtime environment before any CUDA library loads."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fea.core.config import apply_runtime_env, settings  # noqa: E402

apply_runtime_env()
# Tests share the machine with other work: stay modest unless a test says otherwise.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import pytest  # noqa: E402


def _has_gpu() -> bool:
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetCount() > 0
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    gpu = _has_gpu()
    s = settings()
    ccx = s.ccx_multisolver.is_file()
    for item in items:
        if "gpu" in item.keywords and not gpu:
            item.add_marker(pytest.mark.skip(reason="no CUDA device"))
        if "ccx" in item.keywords and not ccx:
            item.add_marker(pytest.mark.skip(reason="CalculiX not installed"))


@pytest.fixture
def workspace(tmp_path):
    from fea.core.workspace import Workspace

    return Workspace(tmp_path / "ws").ensure()
