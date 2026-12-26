"""The options of the linear solvers that a study can set: values, refusals by name, and where each one arrives."""

from __future__ import annotations

import subprocess
import sys

import pytest

from fea.core.config import settings
from fea.core.errors import InputError, NotSupportedError, SolverError
from fea.solvers import api, options
from fea.solvers import oracle_worker as ow
from fea.solvers.options import (
    SOLVER_OPTIONS,
    cpu_arguments,
    cudss_arguments,
    problem,
    problems,
    two_level_arguments,
)

needs_oracle = pytest.mark.skipif(not settings().oracle_python.is_file(), reason="oracle environment not installed")
GIB = 2**30


def test_the_table_has_the_form_of_the_other_tables():
    assert set(SOLVER_OPTIONS) == {
        "cudss_deterministic", "cudss_hybrid_memory", "cudss_memory_limit_gib", "cudss_reordering", "cudss_nd_levels", "cudss_superpanels",
        "cpu_solver_memory_limit_gib", "low_memory_route"}
    for name, (default, text) in SOLVER_OPTIONS.items():
        assert text.endswith(".") and len(text) < 260 and text.isascii()
        assert problem(name, default) == "" and problem(name, None) == ""
        assert name.startswith(options.PREFIXES)


def test_the_module_is_light():
    """The study contract reads the table: no NumPy, no solver and no GPU library may come with it."""
    code = ("import sys, importlib.util as u\n"
            f"s = u.spec_from_file_location('options', {options.__file__!r}); m = u.module_from_spec(s)\n"
            f"sys.path[:0] = {sys.path!r}\nimport fea.core.errors\nbefore = set(sys.modules); s.loader.exec_module(m)\n"
            "print(sorted(n for n in set(sys.modules) - before if n.split('.')[0] in ('numpy', 'scipy', 'cupy', 'nvmath', 'fea')))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "[]", done.stderr


GOOD = {
    "cudss_deterministic": ([True, False], ["yes", 1, 0.0]),
    "cudss_hybrid_memory": ([True, False], ["on", 1]),
    "cudss_superpanels": ([True, False], [0, "off"]),
    "cudss_memory_limit_gib": ([0.5, 12, 1e6], [0, -1.0, "4", True, float("nan"), float("inf"), 1e300, 10**400, -(10**400)]),
    "cpu_solver_memory_limit_gib": ([0.5, 200], [0, -3, "4", False, float("inf"), float("nan"), 1e300, 10**400]),
    "cudss_reordering": (["default", "nd", "amd"], ["metis", 1, ["nd"]]),
    "cudss_nd_levels": ([2, 20], [0, 1, 21, 30, 31, 10**400, 2.0, True, "5"]),
    "low_memory_route": (["auto", "off"], ["on", True]),
}


@pytest.mark.parametrize("name", GOOD)
def test_values(name):
    good, bad = GOOD[name]
    for value in good:
        assert problems({name: value}) == []
    for value in bad:
        (found,) = problems({name: value})
        assert isinstance(found, InputError) and found.code == "solver_option_value" and name in found.message
        assert found.hint and found.details == {"option": name}
        with pytest.raises(InputError):
            cudss_arguments({name: value})


def test_unknown_keys_name_the_nearest():
    (found,) = problems({"cudss_determinstic": True})
    assert found.code == "solver_option_unknown" and found.details["nearest"] == "cudss_deterministic"
    assert found.hint.startswith("the options are cudss_deterministic,") and all(name in found.hint for name in SOLVER_OPTIONS)
    # in a mapping shared with other engines only the keys that look like one of these are looked at
    assert problems({"contact_tolerance": 1}, shared=True) == []
    assert [p.code for p in problems({"cudss_superpanel": True, "contact_tolerance": 1}, shared=True)] == ["solver_option_unknown"]


@pytest.mark.parametrize("name", options.NOT_OFFERED)
def test_settings_that_change_which_answers_are_trusted_are_not_offered(name):
    (found,) = problems({name: 1e-8})
    assert isinstance(found, NotSupportedError) and found.code == "cudss_option_not_offered" and name in found.message


@pytest.mark.parametrize("given", [["cudss_deterministic"], "low_memory_route", 3, [("low_memory_route", "off")], []])
def test_options_that_are_no_mapping_are_refused_by_name(given):
    for ask in (problems, lambda g: problems(g, shared=True)):
        (found,) = ask(given)
        assert isinstance(found, InputError) and found.code == "solver_options_not_a_mapping" and "low_memory_route" in found.hint
    with pytest.raises(InputError) as err:
        api.factorize(None, solver_options=given)  # before anything looks at the matrix
    assert err.value.code == "solver_options_not_a_mapping"


def test_conflicts():
    for pair in ({"cudss_deterministic": True, "cudss_hybrid_memory": True}, {"cudss_nd_levels": 4, "cudss_reordering": "amd"}):
        (found,) = problems(pair)
        assert isinstance(found, InputError) and found.code == "solver_options_conflict"
        with pytest.raises(InputError):
            api.factorize(None, solver_options=pair)  # before anything looks at the matrix


def test_arguments():
    assert cudss_arguments(None) == cpu_arguments({}) == two_level_arguments(None) == {}
    assert cudss_arguments({name: default for name, (default, _) in SOLVER_OPTIONS.items()}) == {}
    given = {"cudss_deterministic": True, "cudss_memory_limit_gib": 2, "cudss_reordering": "nd", "cudss_nd_levels": 7, "cudss_superpanels": False,
             "cpu_solver_memory_limit_gib": 0.5}
    assert cudss_arguments(given) == {"deterministic": True, "memory_limit_bytes": 2 * GIB, "reordering": "nd", "nd_levels": 7, "use_superpanels": False}
    assert two_level_arguments(given) == {"deterministic": True, "memory_limit_bytes": 2 * GIB}
    assert cpu_arguments(given) == {"memory_limit_bytes": GIB // 2}
    hybrid = {"cudss_hybrid_memory": True, "cudss_memory_limit_gib": 2}
    assert cudss_arguments(hybrid) == {"hybrid_memory": True, "memory_limit_bytes": 2 * GIB, "hybrid_device_memory_limit": 2 * GIB}
    assert two_level_arguments(hybrid) == {"memory_limit_bytes": 2 * GIB}
    assert cudss_arguments({"cudss_superpanels": True}) == {"use_superpanels": True}


# ------------------------------------------------------------------------------------------- where they arrive


@pytest.mark.gpu
def test_they_reach_cudss():
    import low_memory_cases as lc

    from fea.solvers.gpu._cudss import CudssOptions

    model = lc.block(3)
    kw = {"backend": "cudss", "fallback": False, "threads": 2}
    asked = {"cudss_deterministic": True, "cudss_nd_levels": 5, "cudss_superpanels": False, "cudss_memory_limit_gib": 3.0}
    with api.factorize(model.K, solver_options=asked, **kw) as system:
        assert system._fact._options == CudssOptions(host_threads=2, deterministic=True, nd_levels=5, use_superpanels=False)
        assert system._fact._memory_limit == 3 * GIB and system.stats["deterministic"] is True
        assert system.solve(model.f).converged
    with api.factorize(model.K, solver_options={"cudss_hybrid_memory": True, "cudss_memory_limit_gib": 3.0}, **kw) as system:
        assert system._fact._options == CudssOptions(host_threads=2, hybrid_memory=True, hybrid_device_memory_limit=3 * GIB)
    with api.factorize(model.K, solver_options={"cudss_reordering": "amd"}, **kw) as system:
        assert system._fact._options.reordering == "amd" and system.stats["ordering"] == "amd"
    with api.factorize(model.K, **kw) as system:
        assert system._fact._options == CudssOptions(host_threads=2)  # nothing given: nothing set
    with api.factorize(model.K, backend="pcg_two_level", low_memory=model.low_memory, solver_options=asked, fallback=False) as system:
        assert system._solver.memory_limit_bytes == 3 * GIB and system.stats["deterministic"] is True
        coarse = system._fact._coarse._options
        assert coarse.deterministic and coarse.nd_levels is None and not coarse.hybrid_memory


@needs_oracle
@pytest.mark.parametrize("backend", ["mumps", "cholmod"])
def test_the_host_limit_reaches_the_workers(backend):
    import low_memory_cases as lc

    model = lc.block(4)
    with pytest.raises(SolverError) as err:
        api.solve_linear(model.K, model.f, backend=backend, fallback=False, threads=2, solver_options={"cpu_solver_memory_limit_gib": 1e-4})
    (attempt,) = err.value.details["attempts"]
    assert attempt["code"] == "out_of_memory" and attempt["needed_bytes"] > attempt["available_bytes"] == int(1e-4 * GIB)
    assert "cpu_solver_memory_limit_gib" in attempt["reason"] and "fewer threads" not in attempt["reason"]
    r = api.solve_linear(model.K, model.f, backend=backend, fallback=False, threads=2, solver_options={"cpu_solver_memory_limit_gib": 8})
    assert r.converged


def test_the_host_limit_holds_for_pcg_amg_too():
    import low_memory_cases as lc

    model = lc.block(4)
    kw = {"backend": "pcg_amg", "fallback": False, "near_nullspace": model.modes}
    with pytest.raises(SolverError) as err:
        api.solve_linear(model.K, model.f, solver_options={"cpu_solver_memory_limit_gib": 1e-4}, **kw)
    assert err.value.details["attempts"][0]["code"] == "out_of_memory"
    assert api.solve_linear(model.K, model.f, solver_options={"cpu_solver_memory_limit_gib": 8}, **kw).converged


def test_a_solver_of_the_caller_does_not_get_them():
    import low_memory_cases as lc

    from fea.solvers.cpu import SuperLUSolver

    model = lc.block(2)
    r = api.solve_linear(model.K, model.f, backend=SuperLUSolver(), solver_options={"cpu_solver_memory_limit_gib": 8})
    assert r.converged and any("solver_options do not reach" in n for n in r.notes)


# --------------------------------------------------------------------------- the memory guard of the workers


def free_memory(monkeypatch, available) -> None:
    monkeypatch.setattr(ow, "_memory_status", lambda: {} if available is None else {"available_physical_bytes": available})


def test_a_limit_above_the_free_memory_does_not_switch_the_guard_off(monkeypatch):
    free_memory(monkeypatch, 10e9)
    with pytest.raises(ow.WorkerFailure) as err:
        ow._check_memory(50e9, 60e9, "the factorization")
    assert err.value.code == "out_of_memory"
    assert err.value.details == {"estimate_bytes": 50e9, "limit_bytes": ow.MEMORY_GUARD_FRACTION * 10e9, "limited_by": "free_memory"}


def test_the_guard_takes_the_smaller_of_the_two(monkeypatch):
    free_memory(monkeypatch, 100e9)
    ow._check_memory(50e9, None, "the factorization")
    ow._check_memory(50e9, 60e9, "the factorization")
    with pytest.raises(ow.WorkerFailure) as err:
        ow._check_memory(50e9, 40e9, "the factorization")
    assert err.value.details["limited_by"] == "limit" and err.value.details["limit_bytes"] == 40e9
    with pytest.raises(ow.WorkerFailure):
        ow._check_memory(99.9e9, None, "the factorization")
    free_memory(monkeypatch, None)  # nobody knows what is free: the limit alone decides, and nothing without one
    ow._check_memory(50e9, None, "the factorization")
    with pytest.raises(ow.WorkerFailure):
        ow._check_memory(50e9, 40e9, "the factorization")


def test_a_nonlinear_run_refuses_the_two_level_solver_by_name():
    from fea.nonlinear.linsolve import SESSION_BACKENDS, SessionSolve

    with pytest.raises(InputError, match="'pcg_two_level': an iterative solver needs a positive definite matrix") as err:
        SessionSolve(backend="pcg_two_level")
    assert "pcg_two_level" not in SESSION_BACKENDS and "cudss" in err.value.hint
