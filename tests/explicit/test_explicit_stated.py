"""What an event says about its set-up: a stiff penalty when it diverges, contact without friction, peaks that come from stored
times, and a precision that does not exist here."""

import pytest
from test_impact_study import DOWN, FLOOR, cube, event, run

from fea.core.errors import SolverError
from fea.core.study import RigidWall, SolverOptions
from fea.explicit.extras import default_of
from fea.explicit.study_contact import explain_divergence
from fea.explicit.study_plan import plan_study

pytest.importorskip("fea.explicit.contact")

DROP = {"initial_velocity": DOWN, "duration": 2.0e-5}
UNSTABLE = "the time step was too large for the model, or an element inverted; lower dt_safety"


def stated(result) -> str:
    return " ".join(a.text for a in result.assumptions)


# ------------------------------------------------------------------------------------------ a stiff penalty
@pytest.mark.gpu
def test_a_run_that_diverges_with_a_stiff_penalty_names_it_first():
    """The hint used to speak of the time step and the elements only."""
    with pytest.raises(SolverError) as info:
        run(cube(1e-6, 3), event(rigid_walls=[FLOOR], contact_penalty=1e8, **DROP))
    assert info.value.code in ("diverged", "energy_balance")
    assert info.value.hint.startswith("solver.extra['explicit_contact_penalty'] is 1e+08, where the default is 0.05")
    assert "lower it first" in info.value.hint and "explicit_dt_safety (in solver.extra)" in info.value.hint


def test_only_a_penalty_above_the_default_is_blamed():
    def hint(**extra):
        return explain_divergence(UNSTABLE, plan_study(event(rigid_walls=[FLOOR | extra.pop("wall", {})], **extra)).options)

    plain = "the time step was too large for the model, or an element inverted; lower explicit_dt_safety (in solver.extra)"
    assert hint() == hint(contact_penalty=default_of("explicit_contact_penalty")) == hint(contact_penalty=0.01) == plain
    assert hint(wall={"penalty": 3.0}).startswith("the penalty of rigid wall 'floor' is 3, where the default is 0.05")
    both = hint(wall={"penalty": 3.0}, contact_penalty=2.0)
    assert both.startswith("solver.extra['explicit_contact_penalty'] is 2 and the penalty of rigid wall 'floor' is 3, ") and both.endswith(plain)
    unknown = explain_divergence("lower dt_safety (or dt_fixed), or raise energy_balance_limit", {})  # names that a study does not have
    assert unknown == "lower explicit_dt_safety (in solver.extra), or raise explicit_energy_balance_limit (in solver.extra)"


# ------------------------------------------------------------------------------------------ no friction
@pytest.mark.gpu
def test_contact_without_friction_is_stated_as_a_default():
    typed = event(**DROP).model_copy(update={"rigid_walls": [RigidWall(point=(0, 0, 0), normal=(0, 0, 1))]})
    for study, where in ((event(rigid_walls=[FLOOR], **DROP), "on rigid wall 'floor'"), (typed, "on rigid wall 'wall 0'"),
                         (event(general_contact=True, **DROP), "in general contact"),
                         (event(rigid_walls=[FLOOR], general_contact=True, **DROP), "on rigid wall 'floor' and in general contact")):
        rows = [a for a in run(cube(1e-5), study).assumptions if "frictionless" in a.text]
        assert [a.source for a in rows] == ["default"]
        assert rows[0].text.startswith(f"Contact {where} is frictionless, because no friction coefficient above 0 was given")
    rough = event(rigid_walls=[FLOOR | {"friction": 0.2}], general_contact={"friction": 0.1}, **DROP)
    assert "frictionless" not in stated(run(cube(1e-5), rough))


# ------------------------------------------------------------------------------------------ the reported maximum
@pytest.mark.gpu
def test_the_highest_stress_is_said_to_come_from_the_stored_times():
    """And the highest of all time steps stands next to it, with how much of it the stored times missed."""
    result = run(cube(1e-5), event(rigid_walls=[FLOOR], **DROP))
    s = result.summary
    assert s["max_von_mises_stored_times"] == s["n_steps"] == len(result.steps) == 21 < s["time_steps"]
    (text,) = [a.text for a in result.assumptions if "max_von_mises_over_time" in a.text]
    assert f"the largest of the 21 stored times, the start included, and not of all {s['time_steps']} time steps" in text
    every, stored = s["max_von_mises_all_steps"], s["max_von_mises_points_stored"]
    assert every > stored > 0.0 and 0.0 < s["max_von_mises_all_steps_time"] <= DROP["duration"]
    assert f"(max_von_mises_all_steps): its highest von Mises value was {every:.4g} Pa, reached by t = {s['max_von_mises_all_steps_time']:.4g} s" in text
    assert f"That is {100.0 * (every / stored - 1.0):.1f} % above the highest of the same points at the stored times ({stored:.4g} Pa)" in text
    assert "a peak between two stored times is missed" in text and "transient.output_interval" in text


@pytest.mark.gpu
def test_a_run_that_stores_every_step_has_no_peak_to_miss():
    study = event(**DROP)
    study = study.model_copy(update={"transient": study.transient.model_copy(update={"output_interval": 1.0e-8, "duration": 1.0e-7})})
    result = run(cube(1e-5), study)
    assert result.summary["time_steps"] == len(result.steps) - 1
    assert "a peak between two stored times" not in stated(result)


# ------------------------------------------------------------------------------------------ precision
@pytest.mark.gpu
@pytest.mark.parametrize("asked, ran, words", [
    ("emulated", "fp32", "is not available for an event (it is an arithmetic of the GPU's linear solver, and an explicit run solves no linear "
                         "system), so the run took the arithmetic of 'mixed'. Forces and stresses are computed in single precision"),
    ("mixed", "fp32", "Forces and stresses are computed in single precision; displacements, velocities and the energy sums are kept in double."),
    ("double", "fp64", "Everything is computed in double precision."),
])
def test_an_event_says_which_precision_ran(asked, ran, words):
    study = event(**DROP).model_copy(update={"solver": SolverOptions(precision=asked)})
    result = run(cube(1e-5), study)
    assert result.provenance.precision == ran and result.provenance.precision_requested == asked
    assert words in stated(result)
    noted = [n for n in result.provenance.notes if "'emulated' is not available" in n]
    assert len(noted) == (asked == "emulated") and all("single precision" in n and "'double' computes everything in double" in n for n in noted)


def test_options_of_other_engines_are_named_as_not_used():
    study = event().model_copy(update={"solver": SolverOptions(extra={"nl_max_iterations": 5, "small_system_dofs": 10, "explicit_dt_safety": 0.8})})
    assert "solver.extra: nl_max_iterations, small_system_dofs was not used: the explicit engine reads the explicit_ options only" in plan_study(study).notes
    assert not any("solver.extra:" in n for n in plan_study(event(dt_safety=0.8)).notes)


@pytest.mark.gpu
def test_the_highest_stress_goes_by_the_name_the_results_summary_gives_it():
    from fea.results.query import run_numbers

    result = run(cube(1e-5), event(rigid_walls=[FLOOR], **DROP))
    (text,) = [a.text for a in result.assumptions if a.text.startswith("The highest stress over the event at the nodes (")]
    name = text.partition("(")[2].partition(")")[0]
    assert name in result.summary and run_numbers(result.summary)[name]["value"] == result.summary[name]


# ------------------------------------------------------------------------------------------ settings given
def test_a_wrong_option_has_its_own_meaning_as_the_hint():
    (problem,) = [p for p in plan_study(event(contact_penalty=-1.0, rigid_walls=[FLOOR], **DROP)).problems if "explicit_contact_penalty" in p.reason]
    assert "ccx" not in problem.hint and "fea.explicit" not in problem.hint and problem.hint.startswith("explicit_contact_penalty: ")


@pytest.mark.gpu
def test_options_that_were_given_are_the_owner_s_and_contact_options_without_contact_are_not_used():
    def rows(result, key):
        return [(a.source, a.text) for a in result.assumptions if key in a.text]

    touching = run(cube(1e-5), event(rigid_walls=[FLOOR], contact_penalty=0.1, dt_safety=0.8, **DROP))
    for key, value in (("explicit_contact_penalty", 0.1), ("explicit_dt_safety", 0.8)):
        ((source, text),) = rows(touching, key)
        assert source == "owner" and text.startswith(f"solver.extra['{key}'] is {value} (as given; ")
    free = run(cube(1e-5), event(contact_penalty=0.1, **DROP))
    assert rows(free, "explicit_contact_penalty") == [("engine", "solver.extra['explicit_contact_penalty'] was given and is not used: nothing can touch in this study.")]
