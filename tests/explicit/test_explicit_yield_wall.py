"""An explicit run that yields against a rigid wall: nodal stress within what the material can carry, the largest wall force
in the summary, and a study without a duration refused in plain words. What that force is (an average over a short window,
with the largest single record beside it) is in ``test_contact_force_window.py``."""

import numpy as np
import pytest
from explicit_cases import material, quarter_cylinder

from fea.core.errors import InputError
from fea.core.results import von_mises
from fea.core.study import (
    BodiesById,
    FacesById,
    ForceLoad,
    Frictionless,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import run_explicit_study
from fea.explicit.study import supported
from fea.explicit.study_contact import wall_force_max
from fea.explicit.study_plan import plan_study

ROD_LENGTH, ROD_RADIUS, ROD_SPEED, ROD_TIME = 32.4e-3, 3.2e-3, 227.0, 80e-6
YIELD = 314e6
COPPER = material(name="copper, perfectly plastic", E=110e9, nu=0.3, rho=8970.0, yield_strength=YIELD)
#: The stored stress is the Cauchy stress and the rod yields in the Kirchhoff stress: the two differ by the change of volume,
#: a few percent under the pressure of this impact (measured: 324.7 MPa at most at the integration points).
VOLUME_CHANGE = 0.05


def rod_study(*, store: bool = False, wall: bool = True) -> StudySpec:
    extra = {"explicit_initial_velocity": [0.0, 0.0, -ROD_SPEED]}
    if wall:
        extra["explicit_rigid_walls"] = [{"point": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "name": "anvil"}]
    if store:
        extra["explicit_store_ip_fields"] = True
    planes = ("x0", "y0") if wall else ("x0", "y0", "z0")
    return StudySpec(
        name="copper rod against a wall", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=COPPER)],
        supports=[Frictionless(faces=FacesById(ids=[BOX_FACES[f]])) for f in planes],
        transient=TransientOptions(duration=ROD_TIME, output_interval=ROD_TIME / 4, scheme="explicit"), solver=SolverOptions(extra=extra))


@pytest.fixture(scope="module")
def rod():
    mesh = quarter_cylinder(ROD_RADIUS, ROD_LENGTH, 2, 20)
    return mesh, run_explicit_study(mesh, rod_study(store=True), {1: COPPER})


@pytest.mark.gpu
def test_no_nodal_stress_of_a_yielded_rod_is_above_what_its_integration_points_hold(rod):
    _, result = rod
    yielded = 0
    for step in result.steps:
        record = step.meta["yield_limit"]
        nodal, at_points = von_mises(step.node_fields["stress"]).max(), von_mises(step.elem_fields["stress_ip"]).max()
        assert nodal <= max(at_points, YIELD)
        assert record["nodal_peak"] == nodal
        yielded += record["yielded"]
    assert yielded >= 3
    summary = result.summary
    # before: 458 MPa at a node of copper that yields at 314 MPa without hardening
    assert summary["yield_limit"]["nodal_peak_before"] > 1.3 * YIELD
    assert YIELD < summary["max_von_mises_over_time"] < (1 + VOLUME_CHANGE) * YIELD
    assert summary["max_von_mises"] < (1 + VOLUME_CHANGE) * YIELD
    assert summary["peak_stress_source"] == "integration_points"
    assert any("were above what the material can carry and were cut back" in note for note in result.provenance.notes)
    assert any("perfectly plastic at its yield strength of 314 MPa" in a.text for a in result.assumptions)


@pytest.mark.gpu
def test_the_limit_does_not_need_the_integration_point_fields_in_the_result(rod):
    mesh, stored = rod
    plain = run_explicit_study(mesh, rod_study(), {1: COPPER})
    assert all("stress_ip" not in step.elem_fields for step in plain.steps)
    for a, b in zip(plain.steps, stored.steps, strict=True):
        assert np.array_equal(a.node_fields["stress"], b.node_fields["stress"])
    assert plain.summary["peak_stress_source"] == "integration_points"


@pytest.mark.gpu
def test_an_elastic_run_has_no_limit_and_reads_its_peak_at_the_nodes():
    mesh = quarter_cylinder(ROD_RADIUS, ROD_LENGTH, 2, 20)
    slow = rod_study().model_copy(update={"solver": SolverOptions(extra={
        "explicit_initial_velocity": [0.0, 0.0, -0.5],
        "explicit_rigid_walls": [{"point": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "name": "anvil"}]})})
    result = run_explicit_study(mesh, slow, {1: COPPER})
    assert result.summary["max_plastic_strain"] == 0.0 and result.summary["max_von_mises_over_time"] < 0.5 * YIELD
    # changed in the fourth round: every result that reports a peak stress says where it was read
    assert result.summary["peak_stress_source"] == "nodes" and "yield_limit" not in result.summary
    assert all(step.meta["yield_limit"]["nodes_limited"] == 0 for step in result.steps)


@pytest.mark.gpu
def test_the_largest_wall_force_is_in_the_summary(rod):
    _, result = rod
    summary = result.summary
    anvil = summary["contact"]["walls"][0]
    top = summary["wall_force_max"]
    # changed in the fourth round: 'value' is the largest force averaged over 'window' s and 'peak' the largest single record
    assert set(top) == {"value", "peak", "time", "wall", "window", "text"}
    assert top["wall"] == "anvil" and top["value"] == anvil["window_force"] > 1e4 and top["time"] == anvil["window_time"]
    assert top["peak"] == anvil["peak_force"] >= top["value"] and top["window"] == anvil["window"] > 0.0
    # the blow is over long before the first stored output time: the stored steps alone do not show it
    assert top["time"] < result.steps[1].value
    assert max(np.linalg.norm(step.meta["contact"]["wall_force"][0]) for step in result.steps) < top["value"]
    assert top["text"].startswith("Rigid wall 'anvil' carried ") and " N at most, averaged over " in top["text"]
    assert "; the largest single record, " in top["text"]
    held = run_explicit_study(quarter_cylinder(ROD_RADIUS, ROD_LENGTH, 2, 20), rod_study(wall=False), {1: COPPER})
    assert "wall_force_max" not in held.summary  # a run without a rigid wall has none


def test_the_largest_wall_force_names_its_wall_and_says_when_nothing_touched():
    """Changed in the fourth round: the value is the average over the window, and the single record is said to be a spike."""
    walls = [{"name": "floor", "peak_force": 22683.6, "peak_time": 1.088e-5, "window_force": 17842.5, "window_time": 1.744e-5, "window": 1.92e-6},
             {"name": "side", "peak_force": 120.0, "peak_time": 2.0e-5, "window_force": 110.0, "window_time": 2.1e-5, "window": 1.92e-6}]
    top = wall_force_max(walls)
    assert top == {"value": 17842.5, "peak": 22683.6, "time": 1.744e-5, "wall": "floor", "window": 1.92e-6, "text": (
        "Rigid wall 'floor' carried 17,840 N at most, averaged over 1.92e-06 s around t = 1.744e-05 s (the largest of 2 walls); the "
        "largest single record, 22,680 N at t = 1.088e-05 s, is a spike of the contact (27 % above that average) and not a force the "
        "wall carried for any length of time.")}
    none = wall_force_max([{"name": "floor", "peak_force": 0.0, "peak_time": 0.0, "window_force": 0.0, "window_time": 0.0, "window": 0.0}])
    assert none == {"value": 0.0, "peak": 0.0, "time": None, "wall": "floor", "window": 0.0,
                    "text": "Nothing touched rigid wall 'floor' during the run."}


@pytest.mark.parametrize("duration", [0.0, -1.0e-4, float("inf")])
def test_a_study_without_a_positive_duration_is_refused_and_not_divided_by(duration):
    """Before: plan_study divided by the duration, and a duration of 0 ended in ZeroDivisionError."""
    mesh = box_mesh((0.1, 0.01, 0.01), (4, 1, 1))
    steel = material(name="steel")
    study = StudySpec(
        name="no time", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=steel)],
        supports=[Frictionless(faces=FacesById(ids=[BOX_FACES["x0"]]))],
        loads=[ForceLoad(faces=FacesById(ids=[BOX_FACES["x1"]]), vector=(0.0, 0.0, -10.0))],
        transient=TransientOptions.model_construct(duration=duration, scheme="explicit", output_interval=None, rayleigh_alpha=0.0,
                                                   rayleigh_beta=0.0, initial_increment=None))
    assert supported(study) == (False, "transient.duration must be a positive time")
    plan = plan_study(study, mesh, {1: steel})
    assert [p.code for p in plan.problems] == ["bad_duration"]
    with pytest.raises(InputError, match="transient.duration must be a positive time") as refused:
        run_explicit_study(mesh, study, {1: steel})
    assert refused.value.code == "bad_duration" and "length of the event in seconds" in refused.value.hint
