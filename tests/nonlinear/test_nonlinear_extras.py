"""The table of the ``nl_`` options: complete, true to the driver, and cheap to import."""

import dataclasses
import subprocess
import sys

import pytest
from test_study_adapter import SY, _bar_study

from fea.core.study import SolverOptions
from fea.nonlinear import NewtonControls
from fea.nonlinear.extras import EXTRA_OPTIONS
from fea.nonlinear.study import option_names, plan_study


def test_the_table_holds_every_option_and_the_defaults_of_the_driver():
    fields = {f"nl_{f.name}" for f in dataclasses.fields(NewtonControls)} - {"nl_threads"}  # solver.threads is the place
    others = {"nl_model", "nl_pressure", "nl_load_stiffness", "nl_restart_from"}
    ties = {"nl_tie_method", "nl_tie_dependent", "nl_tie_position_tolerance"}
    contacts = {"nl_contact_method", "nl_contact_following", "nl_contact_stiffness", "nl_contact_stiffness_factor", "nl_contact_reach",
                "nl_contact_slip_limit", "nl_contact_stick_stiffness", "nl_contact_stick_ratio"}
    assert set(EXTRA_OPTIONS) == set(option_names()) == fields | others | ties | contacts
    for name in fields:
        assert EXTRA_OPTIONS[name][0] == getattr(NewtonControls(), name[3:]), name
    plan = plan_study(_bar_study(0.5 * SY))
    assert (plan.model, plan.load_stiffness) == (EXTRA_OPTIONS["nl_model"][0], EXTRA_OPTIONS["nl_load_stiffness"][0])


def test_giving_every_default_changes_nothing():
    given = {name: default for name, (default, _) in EXTRA_OPTIONS.items() if default is not None and not name.startswith("nl_arc")}
    study = _bar_study(0.5 * SY)
    same = study.model_copy(update={"solver": SolverOptions(extra=given)})
    assert plan_study(same) == plan_study(study)


@pytest.mark.parametrize("name", sorted(EXTRA_OPTIONS))
def test_every_option_has_one_line_that_says_what_it_does(name):
    default, meaning = EXTRA_OPTIONS[name]
    assert 20 < len(meaning) < 260 and "\n" not in meaning and meaning.endswith(".")
    assert default is not None or "Not given:" in meaning


def test_reading_the_table_loads_no_numerical_package():
    code = ("import sys; from fea.nonlinear.extras import EXTRA_OPTIONS; "
            "print(sorted({'numpy', 'scipy', 'pydantic', 'warp', 'cupy', 'fea.core.study'} & set(sys.modules)))")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
