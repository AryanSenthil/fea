"""The settings of cuDSS that a study can reach: repeatable bits, hybrid memory with a limit, and the refusals and hints."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fea.core.config import settings
from fea.core.errors import InputError, SolverError
from fea.solvers import options
from fea.solvers.api import solve_linear

pytestmark = pytest.mark.gpu
pytest.importorskip("cupy")

from fea.solvers.gpu import CudssSolver, factorization  # noqa: E402
from fea.solvers.gpu._cudss import _raise_cudss, _set_config, cudss  # noqa: E402

GIB = 2**30


def error(x, want) -> float:
    return float(abs(x - want).max() / abs(want).max())


@pytest.fixture(scope="module")
def needs(block):
    """cuDSS's estimates for the block, in bytes, from a factorisation that a limit of one byte refused."""
    with CudssSolver(threads=8, memory_limit_bytes=1) as s, pytest.raises(SolverError) as err:
        s.factorize(block.K)
    return err.value.details


@pytest.mark.parametrize("precision", ["mixed", "emulated", "double"])
def test_deterministic_runs_give_the_same_bits(block, precision):
    asked = {"cudss_deterministic": True}
    first, second = (solve_linear(block.K, block.b, backend="cudss", precision=precision, fallback=False, solver_options=asked) for _ in range(2))
    assert first.converged and np.array_equal(first.x, second.x) and first.iterations == second.iterations


def test_deterministic_mode_needs_more_memory_and_the_hint_says_so(block, needs):
    with CudssSolver(threads=8, deterministic=True, memory_limit_bytes=int(1.1 * needs["peak_device_bytes"])) as s:
        with pytest.raises(SolverError) as err:
            s.factorize(block.K)
    assert err.value.code == "gpu_out_of_memory" and err.value.details["needed_bytes"] > 1.5 * needs["peak_device_bytes"]
    assert "cudss_deterministic false" in err.value.hint and "hybrid" not in err.value.hint


@pytest.mark.skipif(not settings().oracle_python.is_file(), reason="oracle environment not installed")
def test_hybrid_memory_below_a_limit(block, needs):
    """A limit between the minimum of hybrid memory and the need of a factor on the card alone; the answer against MUMPS."""
    low, high = needs["hybrid_min_device_bytes"], needs["peak_device_bytes"]
    limit = int(1.05 * low)
    assert limit < high
    asked = {"cudss_memory_limit_gib": limit / GIB}
    with pytest.raises(SolverError) as err:
        solve_linear(block.K, block.b, backend="cudss", fallback=False, solver_options=asked)
    assert "cudss_hybrid_memory" in err.value.details["attempts"][0]["reason"]
    r = solve_linear(block.K, block.b, backend="cudss", fallback=False, solver_options={**asked, "cudss_hybrid_memory": True})
    estimates_need = r.stats["factor"]["cudss_estimates"]["hybrid_min_device_bytes"]
    assert estimates_need <= limit and r.converged
    want = solve_linear(block.K, block.b, backend="mumps", fallback=False, threads=8).x
    assert error(r.x, want) <= 1e-9


def test_a_hybrid_limit_below_the_minimum_is_a_shortage_with_both_numbers(block, needs):
    limit = int(0.6 * needs["hybrid_min_device_bytes"])
    asked = options.cudss_arguments({"cudss_hybrid_memory": True, "cudss_memory_limit_gib": limit / GIB})
    with CudssSolver(threads=8, **asked) as s, pytest.raises(SolverError) as err:
        s.factorize(block.K)
    e = err.value
    assert e.code == "gpu_out_of_memory" and e.details["needed_bytes"] == e.details["hybrid_min_device_bytes"] > e.details["available_bytes"]
    assert e.details["available_bytes"] == pytest.approx(limit, abs=1) and "hybrid" not in e.hint
    assert "a higher solver_options cudss_memory_limit_gib" in e.hint


def test_hybrid_memory_looks_at_the_host_too(block, monkeypatch):
    monkeypatch.setattr(factorization, "psutil", SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=1_000_000)))
    with CudssSolver(threads=8, hybrid_memory=True) as s, pytest.raises(SolverError) as err:
        s.factorize(block.K)
    assert err.value.code == "out_of_memory" and err.value.details["available_bytes"] == 900_000
    assert err.value.details["needed_bytes"] == err.value.details["hybrid_max_host_bytes"] > 900_000
    with CudssSolver(threads=8) as s:  # without hybrid memory nobody asks
        assert s.factorize(block.K).exact is False


def test_deterministic_and_hybrid_are_refused_together(block):
    with CudssSolver(threads=8, deterministic=True, hybrid_memory=True) as s, pytest.raises(InputError) as err:
        s.factorize(block.K)
    assert err.value.code == "solver_options_conflict"


@pytest.mark.parametrize("asked", [{"cudss_reordering": "amd"}, {"cudss_reordering": "nd"}, {"cudss_nd_levels": 5}, {"cudss_superpanels": False}])
def test_the_other_settings_change_the_way_and_not_the_answer(block, asked):
    want = solve_linear(block.K, block.b, backend="cudss", precision="double", fallback=False).x
    r = solve_linear(block.K, block.b, backend="cudss", precision="double", fallback=False, solver_options=asked)
    assert r.converged and error(r.x, want) <= 1e-9


@pytest.fixture(scope="module")
def entries(block):
    """Entries of the factor with the settings that cuDSS chooses."""
    return solve_linear(block.K, block.b, backend="cudss", fallback=False).stats["factor"]["nnz_factor"]


@pytest.mark.parametrize("asked, changes", [({"cudss_reordering": "amd"}, True), ({"cudss_nd_levels": 2}, True), ({"cudss_superpanels": False}, True),
                                            ({"cudss_reordering": "nd"}, False)])
def test_the_settings_arrive_in_cudss_itself(block, entries, asked, changes):
    """Another ordering, tree or panel makes another factor: its size says that cuDSS took the setting. 'nd' is its own default."""
    got = solve_linear(block.K, block.b, backend="cudss", fallback=False, solver_options=asked).stats["factor"]["nnz_factor"]
    assert (abs(got - entries) > 0.01 * entries) is changes, (got, entries)


@pytest.mark.parametrize("levels", options.ND_LEVELS)
def test_both_ends_of_the_levels_work(levels):
    """One level more than is offered ended the process at 30, so the ends are run and not only checked."""
    import gpu_cases as gc

    plate = gc.fea_plate((1.0, 1.0, 0.1), (6, 6, 1))
    want = solve_linear(plate.K, plate.b, backend="superlu", fallback=False).x
    r = solve_linear(plate.K, plate.b, backend="cudss", fallback=False, solver_options={"cudss_nd_levels": levels})
    assert r.converged and error(r.x, want) <= 1e-8


def test_a_setting_that_cudss_refuses_is_an_engine_error(block):
    for levels in (1, 30):  # refused before cuDSS sees it: at 30 the process would end
        with CudssSolver(threads=2, nd_levels=levels) as s, pytest.raises(InputError) as err:
            s.factorize(block.K)
        assert err.value.code == "solver_option_value"
    config = cudss.config_create()
    try:
        with pytest.raises(SolverError) as err:
            _set_config(config, cudss.ConfigParam.ND_NLEVELS, 1)
    finally:
        cudss.config_destroy(config)
    assert err.value.code == "cudss_error" and "ND_NLEVELS = 1" in err.value.message and err.value.details["value"] == 1


def test_hints_of_a_shortage_name_what_applies(block, needs):
    def hint(**kw) -> str:
        with CudssSolver(threads=8, **kw) as s, pytest.raises(SolverError) as err:
            s.factorize(block.K)
        return err.value.hint

    between = int(0.5 * (needs["hybrid_min_device_bytes"] + needs["peak_device_bytes"]))
    assert "'mixed'" not in hint(memory_limit_bytes=between) and "cudss_hybrid_memory" in hint(memory_limit_bytes=between)
    assert "'mixed'" in hint(precision="double", memory_limit_bytes=1) and "cudss_hybrid_memory" not in hint(memory_limit_bytes=1)
    for offer, there in ((True, True), (False, False)):
        with pytest.raises(SolverError) as err:
            _raise_cudss(RuntimeError("ALLOC_FAILED (5)"), "factorization", {}, offer_hybrid=offer)
        assert err.value.code == "gpu_out_of_memory" and "coarser mesh" in err.value.hint
        assert ("cudss_hybrid_memory with cudss_memory_limit_gib" in err.value.hint) is there


def test_an_escalation_that_does_not_fit_keeps_the_breakdown():
    """A float32 factor that broke down, and no room for a float64 one: the error tells both."""
    import gpu_cases as gc

    thin = gc.fea_plate((1.0, 1.0, 0.0005), (60, 60, 1))
    with CudssSolver(threads=8, memory_limit_bytes=1) as s, pytest.raises(SolverError) as err:
        s.factorize(thin.K)
    limit = int(1.02 * err.value.details["needed_bytes"])  # room for the float32 factor and not for the float64 one
    with CudssSolver(threads=8, memory_limit_bytes=limit) as s, pytest.raises(SolverError) as err:
        s.factorize(thin.K)
    assert err.value.code == "gpu_out_of_memory" and err.value.details["escalated_from"] == "fp32"
    assert "broke down" in err.value.details["escalation_reason"]
