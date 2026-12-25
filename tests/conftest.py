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

from suite_sets import sets_of  # noqa: E402


def _has_gpu() -> bool:
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetCount() > 0
    except Exception:
        return False


def missing_parts() -> list[str]:
    """What this machine lacks of the parts whose tests skip without them: a card, CalculiX, the reference solvers."""
    s = settings()
    wanted = (("an NVIDIA card that NVML lists", _has_gpu()),
              ("CalculiX (setting ccx_multisolver)", s.ccx_multisolver.is_file()),
              ("the reference solvers (setting oracle_env)", s.oracle_python.is_file()))
    return [name for name, there in wanted if not there]


def pytest_addoption(parser):
    parser.addoption("--complete", action="store_true", help=(
        "stop before the first test when this machine has no NVIDIA card, no CalculiX or no reference solvers; without it their tests skip"))


def pytest_configure(config):
    if config.getoption("--complete") and (missing := missing_parts()):
        raise pytest.UsageError(f"--complete: this machine lacks {', '.join(missing)}; `fea doctor` says more")


def _is_own(module) -> bool:
    return isinstance(module, str) and (module == "fea" or module.startswith("fea."))


def _frames(tb):
    while tb is not None:
        yield tb.tb_frame
        tb = tb.tb_next


def broken_own_import(exc: BaseException) -> str | None:
    """The module of this project whose failed import led to the skip ``exc``, or None.

    Two ways lead there: ``pytest.importorskip("fea.x")``, and ``pytest.skip()`` inside ``except ImportError``. A skip
    for a library, a card or a tool that is missing gives None, also when code of this project looked for it.
    Not seen: a flag set in ``except ImportError`` and read later, and a ``skipif`` on ``find_spec``.
    """
    for frame in _frames(exc.__traceback__):
        if frame.f_code.co_name == "importorskip" and _is_own(frame.f_locals.get("modname")):
            return frame.f_locals["modname"]
    seen = set()
    cause = exc.__cause__ or exc.__context__
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, ImportError):
            if _is_own(cause.name):
                return cause.name
            for frame in _frames(cause.__traceback__):  # a module of this project that stopped while it loaded
                if frame.f_code.co_name == "<module>" and _is_own(frame.f_globals.get("__name__")):
                    return frame.f_globals["__name__"]
        cause = cause.__cause__ or cause.__context__
    return None


def _fail_a_skip_for_own_code(report, call):
    """Every module of this project exists, so one that does not import is a broken build and not a reason to skip."""
    if call is None or call.excinfo is None or not call.excinfo.errisinstance(pytest.skip.Exception):
        return
    module = broken_own_import(call.excinfo.value)
    if module is not None:
        report.outcome = "failed"
        report.longrepr = (f"{report.nodeid}: skipped because {module} did not import, which is a failure: it is a "
                           f"module of this project.\n{call.excinfo.value}")


def _fail_a_skip_of_the_card_set(report, item):
    """Who asks for the set ``smoke_gpu`` wants to know whether the card works; a skip would hide that it does not."""
    if report.skipped and not hasattr(report, "wasxfail") and "smoke_gpu" in item.keywords \
            and "smoke_gpu" in item.config.getoption("markexpr"):
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else report.longrepr
        report.outcome = "failed"
        report.longrepr = f"{report.nodeid}: the card was not checked, which is a failure in this set.\n{reason}"


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    report = yield
    _fail_a_skip_for_own_code(report, call)
    _fail_a_skip_of_the_card_set(report, item)
    return report


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_make_collect_report(collector):
    report = yield
    _fail_a_skip_for_own_code(report, getattr(report, "call", None))
    return report


@pytest.hookimpl(tryfirst=True)  # before pytest applies -m
def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.path.is_relative_to(ROOT):
            nodeid = "::".join([item.path.relative_to(ROOT).as_posix(), *item.nodeid.split("::")[1:]])
            for name in sets_of(nodeid):
                if ("gpu" in item.keywords) == (name == "smoke_gpu"):
                    item.add_marker(name)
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
