"""cuDSS's threading layer is found through a function of nvmath that is not public: with it, without it, by hand."""

import logging
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.config import settings
from fea.core.errors import ToolMissingError
from fea.solvers import api
from fea.solvers.base import get_solver

cp = pytest.importorskip("cupy")

from fea.solvers.gpu import CudssSolver, GpuFactorization, _cudss, solve_mixed  # noqa: E402

pytestmark = pytest.mark.gpu

SEARCH_MODULE, SEARCH_NAME = "nvmath.sparse.advanced.direct_solver", "get_threading_lib"
RESIDUAL = 1e-9  # largest entry of A x - b for the tridiagonal system below, whose right-hand side is all ones


def small_system() -> tuple[sp.csr_matrix, np.ndarray]:
    A = (sp.diags([4.0] * 200) + sp.diags([-1.0] * 199, 1) + sp.diags([-1.0] * 199, -1)).tocsr()
    return A, np.ones(200)


@pytest.fixture
def search_module(monkeypatch):
    """nvmath's module with the search, and no path given by hand."""
    import nvmath.sparse.advanced  # noqa: F401  (loads the module)

    monkeypatch.delenv(_cudss.THREADING_LIB_ENV, raising=False)
    return sys.modules[SEARCH_MODULE]


def test_the_installed_nvmath_has_the_search_and_the_factorisation_gets_its_threads(search_module):
    path = _cudss._threading_library()
    assert path is not None and Path(path).is_file() and "cudss_mtlayer" in Path(path).name
    A, b = small_system()
    with GpuFactorization(A, precision="double", threads=2) as fac:
        assert fac._handle.threaded
        assert np.abs(A @ fac.solve(b) - b).max() <= RESIDUAL


def test_an_nvmath_without_the_search_leaves_one_thread_and_names_both_versions(search_module, monkeypatch, caplog):
    """The layer only speeds up the reordering: without the search every way in still solves on the GPU."""
    A, b = small_system()
    installed, by_hand = version("nvmath-python"), search_module.get_threading_lib()
    monkeypatch.delattr(search_module, SEARCH_NAME)
    with pytest.raises(ToolMissingError) as err:
        _cudss._nvmath_threading_search()
    assert err.value.code == "tool_missing"
    assert err.value.details == {"package": "nvmath-python", "installed": installed,
                                 "written_for": _cudss.NVMATH_WRITTEN_FOR, "missing": f"{SEARCH_MODULE}.{SEARCH_NAME}"}

    def factorised():
        with GpuFactorization(A, precision="double", threads=2) as fac:
            assert not fac._handle.threaded
            return fac.solve(b)

    def by_name():
        with get_solver("cudss", precision="double", threads=2) as solver, solver.factorize(A) as fac:
            assert not fac._handle.threaded
            return fac.solve(b)

    def front_door():
        res = api.solve_linear(A, b, backend="cudss", fallback=False)
        assert res.converged and res.backend == "cudss" and res.fallback_from is None
        return res.x

    calls = {"GpuFactorization": factorised, "solver table": by_name, "solve_mixed": lambda: solve_mixed(A, b).x,
             "front door": front_door}
    for name, call in calls.items():
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=_cudss.__name__):
            x = call()
        assert np.abs(A @ x - b).max() <= RESIDUAL, name
        for said in (f"nvmath-python {installed} is installed", f"written for nvmath-python {_cudss.NVMATH_WRITTEN_FOR}",
                     f"=={_cudss.NVMATH_WRITTEN_FOR}", _cudss.THREADING_LIB_ENV, "reordering runs on one thread"):
            assert said in caplog.text, (name, said)
    assert api.warm_up()["total"] > 0.0  # a server's start-up call works too
    # with the path given by hand nvmath is not asked, so the reordering has its threads again
    monkeypatch.setenv(_cudss.THREADING_LIB_ENV, by_hand)
    with CudssSolver(precision="double", threads=2) as solver, solver.factorize(A) as fac:
        assert fac._handle.threaded
        assert np.abs(A @ fac.solve(b) - b).max() <= RESIDUAL


def test_a_search_that_fails_or_finds_nothing_leaves_one_thread_and_says_so(search_module, monkeypatch, caplog):
    A, b = small_system()

    def broken():
        raise OSError("no such folder")

    for search, said in ((lambda: None, "no cuDSS threading layer found"),
                         (broken, "the search for the cuDSS threading layer failed: no such folder")):
        monkeypatch.setattr(search_module, SEARCH_NAME, search)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=_cudss.__name__), GpuFactorization(A, precision="double", threads=2) as fac:
            assert not fac._handle.threaded
            x = fac.solve(b)
        assert said in caplog.text
        assert np.abs(A @ x - b).max() <= RESIDUAL


def test_the_nvmath_the_wrapper_was_written_for_is_the_pinned_one():
    """A new pin in pyproject.toml means the private search has to be read again; then ``NVMATH_WRITTEN_FOR`` follows."""
    pins = tomllib.loads((settings().root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    assert f"nvmath-python[cu13]=={_cudss.NVMATH_WRITTEN_FOR}" in pins
