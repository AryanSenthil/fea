"""The time limit of a CalculiX run: ``solver.extra["ccx_time_limit"]`` reaches the runner, and its error names it.

A study started through ``fea.studies.run.run_study`` had no way to end a run that does not finish: the runner takes a
limit, and only ``run_ccx_study(timeout=...)`` set it. The runner is replaced by a function here, so no test waits.
"""

from __future__ import annotations

import math

import pytest
from test_new_inputs import ALU, X0, X1, ids, study

import fea.ccx.solve as solve_module
from fea.ccx import run_ccx_study, runner
from fea.ccx.extras import EXTRA_OPTIONS, TIME_LIMIT_KEY, time_limit, unknown_keys, unused_settings
from fea.core.errors import InputError, SolverError
from fea.core.testing import box_mesh
from fea.studies.run import run_study

OWN = "solver.extra['ccx_time_limit']"


def pulled(**extra):
    return study(supports=[{"kind": "fixed", "faces": ids(X0)}], loads=[{"kind": "force", "faces": ids(X1), "vector": [100.0, 0.0, 0.0]}],
                 solver={"extra": extra})


# ------------------------------------------------------------------------------- the option
def test_the_option_is_seconds_and_no_limit_when_it_is_not_given():
    assert TIME_LIMIT_KEY == "ccx_time_limit" and EXTRA_OPTIONS[TIME_LIMIT_KEY][0] is None
    assert "ccx_timeout" in EXTRA_OPTIONS[TIME_LIMIT_KEY][1] and "no limit" in EXTRA_OPTIONS[TIME_LIMIT_KEY][1]
    assert time_limit(pulled()) is None and time_limit(pulled(ccx_time_limit=None)) is None
    assert time_limit(pulled(ccx_time_limit=3600)) == 3600.0 and time_limit(pulled(ccx_time_limit=0.25)) == 0.25
    limited = pulled(ccx_time_limit=60)
    assert unknown_keys(limited) == [] and not [key for key in unused_settings(limited) if TIME_LIMIT_KEY in key]  # known, and used


@pytest.mark.parametrize("value", [0, -5.0, True, False, "60", math.inf, math.nan, [60]])
def test_a_limit_that_is_not_a_positive_number_of_seconds_is_an_input_error(value):
    with pytest.raises(InputError) as raised:
        time_limit(pulled(ccx_time_limit=value))
    assert raised.value.code == "bad_time_limit" and TIME_LIMIT_KEY in raised.value.message and TIME_LIMIT_KEY in raised.value.hint


def test_the_smaller_of_the_option_and_the_argument_counts():
    limit = solve_module._run_limit
    assert limit(pulled(), None) == (None, "")
    assert limit(pulled(ccx_time_limit=40), None) == (40.0, OWN)
    assert limit(pulled(), 12) == (12.0, solve_module.TIMEOUT_ARGUMENT)
    assert limit(pulled(ccx_time_limit=40), 12.0) == (12.0, solve_module.TIMEOUT_ARGUMENT)
    assert limit(pulled(ccx_time_limit=40), 900.0) == (40.0, OWN) and limit(pulled(ccx_time_limit=40), 40.0) == (40.0, OWN)


# ------------------------------------------------------------------------------- through the run
@pytest.fixture
def stopped_runner(monkeypatch):
    """``run_ccx`` replaced: it records what it was called with and, when it has a limit, fails as the runner does at its limit."""
    seen: dict = {}

    def run_ccx(job_dir, jobname, **kw):
        seen.update(kw, calls=seen.get("calls", 0) + 1)
        if kw["timeout"] is None:
            raise SolverError("stopped by the test", code="test_stop", details={})
        run = runner.CcxRun(jobname=jobname, job_dir=str(job_dir), build=kw["build"], executable="ccx", command=["ccx", "-i", jobname],
                            threads=kw["threads"], log_path="")
        run.timed_out, run.wall_time = True, kw["timeout"] + 0.23
        raise runner._failure(run)  # the error of the runner for a run it stopped at the limit

    monkeypatch.setattr(solve_module, "run_ccx", run_ccx)
    return seen


@pytest.mark.ccx
def test_a_study_started_through_run_study_has_no_limit_unless_it_gives_one(stopped_runner):
    with pytest.raises(SolverError) as raised:
        run_study(box_mesh(), pulled(), {1: ALU}, backend="ccx", confidence=False)
    assert raised.value.code == "test_stop" and stopped_runner["timeout"] is None and stopped_runner["calls"] == 1


@pytest.mark.ccx
def test_the_option_ends_a_run_started_through_run_study_and_the_error_names_it(stopped_runner, tmp_path):
    with pytest.raises(SolverError) as raised:
        run_study(box_mesh(), pulled(ccx_time_limit=7.5), {1: ALU}, backend="ccx", confidence=False, workdir=tmp_path / "run")
    error = raised.value
    assert stopped_runner["timeout"] == 7.5 and stopped_runner["calls"] == 1
    assert type(error) is SolverError and error.code == "ccx_timeout"  # the runner's type and code
    assert error.message == f"CalculiX did not finish within the time limit of 7.5 s ({OWN}); it was stopped after 7.7 s"
    assert error.hint.startswith(f"Raise {OWN}, or leave it out for a run without a time limit")
    assert str(tmp_path / "run") in error.hint  # where the files of the stopped run are
    assert error.details["time_limit"] == {"seconds": 7.5, "source": OWN}
    assert error.details["run"]["timed_out"] is True and error.details["workdir"] == str(tmp_path / "run")
    assert (tmp_path / "run" / "job.inp").is_file()  # the deck was written; the limit is on the run alone


@pytest.mark.ccx
@pytest.mark.parametrize(("option", "argument", "given", "named"), [
    (None, 3.0, 3.0, "the timeout argument of run_ccx_study"), (7.5, 3.0, 3.0, "the timeout argument of run_ccx_study"),
    (7.5, 300.0, 7.5, OWN), (7.5, None, 7.5, OWN),
])
def test_the_error_names_the_limit_that_ended_the_run(stopped_runner, tmp_path, option, argument, given, named):
    spec = pulled() if option is None else pulled(ccx_time_limit=option)
    with pytest.raises(SolverError) as raised:
        run_ccx_study(box_mesh(), spec, {1: ALU}, workdir=tmp_path / "run", timeout=argument)
    assert stopped_runner["timeout"] == given and raised.value.code == "ccx_timeout"
    assert f"the time limit of {given:g} s ({named})" in raised.value.message and f"Raise {named}" in raised.value.hint
    assert raised.value.details["time_limit"] == {"seconds": given, "source": named}
    # leaving one limit out gives a run without a limit only when it is the only one
    both = option is not None and argument is not None
    assert ("without a time limit" in raised.value.hint) is not both and ("the other limit given" in raised.value.hint) is both
    if both:
        assert ("solver.extra['ccx_time_limit'] = 7.5 s" if named != OWN else "the timeout argument of run_ccx_study, 300 s") in raised.value.hint


@pytest.mark.ccx
def test_a_wrong_limit_is_refused_before_anything_is_written(stopped_runner, tmp_path):
    with pytest.raises(InputError) as raised:
        run_ccx_study(box_mesh(), pulled(ccx_time_limit=-1), {1: ALU}, workdir=tmp_path / "run")
    assert raised.value.code == "bad_time_limit" and "calls" not in stopped_runner and not (tmp_path / "run").exists()
