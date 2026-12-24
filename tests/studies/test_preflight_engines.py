"""What the pre-run check says about the engine a study would run on: it asks the engine, it holds no list of its own.

Also here: what an engine does with a start overlap that was accepted and with a material that has no yield data,
because the check may only refuse what the engine would refuse or get wrong.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_preflight_fields import (
    END,
    FIELD,
    FIXED,
    MESH,
    METAL,
    MOMENT,
    ONE,
    STORED,
    TIP,
    WALL,
    heat,
    load,
    nonlinear,
    on_ccx,
    on_edge,
    pushed,
    shine,
    study,
)

import fea.ccx.solve
import fea.explicit.study_plan
import fea.nonlinear.study
from fea.core.materials import Material
from fea.core.study import PressureLoad, StudySpec, added_inputs
from fea.studies import run as runner
from fea.studies.preflight import check_study

EXPLICIT = {"duration": 5e-5, "scheme": "explicit"}
OVERLAP = "explicit_contact_initial_penetration"
BARE = {k: v for k, v in METAL.items() if k not in ("yield_strength", "ultimate_strength")}  # no yield data


def findings(spec: StudySpec, name: str, **kw):
    return [c for c in check_study(spec, mesh=MESH, **kw) if c.name == name]


def support(spec: StudySpec):
    return findings(spec, "backend_support")


# ------------------------------------------------------------------------------------- asking the engines
def test_an_input_no_engine_takes_in_this_scheme_is_refused_with_the_scheme_that_does():
    c, = support(pushed(rigid_walls=[WALL]))  # implicit by default: CalculiX, which has no rigid wall
    assert c.status == "fail" and c.subject == "rigid_walls"
    assert "CalculiX" in c.message and "a rigid wall" in c.message and "transient.scheme to 'explicit'" in c.hint
    assert not support(pushed(rigid_walls=[WALL], transient=EXPLICIT))


def test_calculix_is_asked_for_its_own_list(monkeypatch):
    spec = on_ccx(load(**MOMENT))
    assert not support(spec)
    monkeypatch.setattr(fea.ccx.solve, "HANDLED_INPUTS", frozenset(fea.ccx.solve.HANDLED_INPUTS) - {"loads.moment"})
    c, = support(spec)
    assert c.status == "fail" and c.subject == "loads[0]" and "'inhouse'" in c.hint
    monkeypatch.setattr(fea.ccx.solve, "HANDLED_INPUTS", frozenset(added_inputs(pushed(rigid_walls=[WALL]))))
    assert not support(on_ccx(pushed(rigid_walls=[WALL])))  # the day CalculiX takes a wall, nothing here has to change


def test_calculix_is_asked_what_it_cannot_do_with_an_input_it_knows():
    dead = nonlinear(pressure="dead").model_copy(update={"loads": [PressureLoad(faces=TIP["faces"], magnitude=1e5)]})
    c, = support(on_ccx(dead))
    assert c.status == "fail" and c.subject == "nonlinear.pressure" and "follows the deformed face" in c.message
    c, = support(on_ccx(nonlinear(arc_length=True)))
    assert c.status == "fail" and c.subject == "nonlinear.arc_length"


@pytest.mark.parametrize(("module", "names", "build"), [
    (fea.nonlinear.study, ("HANDLED",), lambda: nonlinear(residual_tolerance=0.001).model_copy(update={"solver": study(solver={"backend": "inhouse"}).solver})),
    (fea.explicit.study_plan, ("HANDLED", "HANDLED_INPUTS", "_HANDLED"), lambda: pushed(rigid_walls=[WALL], transient=EXPLICIT, solver={"backend": "inhouse"})),
])
def test_the_inhouse_engines_are_asked_too(monkeypatch, module, names, build):
    assert not support(build())
    name = next((n for n in names if hasattr(module, n)), None)
    if name is None:
        monkeypatch.setattr(runner, "supported", refuse_all)
    else:
        monkeypatch.setattr(module, name, frozenset())
    c, = support(build())
    assert c.status == "fail" and "in-house" in c.message


def refuse_all(spec, mesh=None, materials=None):
    return {spec.type.value: {name: runner.Support(status="no", reason=f"{name} does not take it") for name in ("inhouse", "ccx")}}


@pytest.mark.parametrize("item", [FIELD, STORED])
def test_a_temperature_field_runs_on_both_engines(item):
    assert not support(load(**item))
    assert not support(on_ccx(load(**item)))


def test_a_plain_study_asks_no_engine(monkeypatch):
    def asked(*args, **kw):
        raise AssertionError("the engines were asked")

    monkeypatch.setattr(runner, "supported", asked)
    for spec in (study(), study(type="modal", loads=[]), shine(), nonlinear(), on_ccx(study())):
        assert not support(spec)


def test_a_reason_about_this_computer_is_not_a_finding_about_the_study(monkeypatch):
    absent = runner.Support(status="no", reason="CalculiX is not installed", code="ccx_not_installed")
    monkeypatch.setattr(runner, "supported", lambda spec, *a, **k: {spec.type.value: {"ccx": absent}})
    assert not support(on_ccx(load(**MOMENT)))


def test_a_study_without_a_new_input_is_left_to_the_runner(monkeypatch):
    """The runner refuses it before the solve and the study command shows its reason: one cause, one block."""
    monkeypatch.setattr(runner, "supported", refuse_all)
    assert not support(nonlinear())
    c, = support(nonlinear(arc_length=True))
    assert c.status == "fail" and "does not take it" in c.message


# --------------------------------------------------------------------------- an accepted overlap at the start
def inside(value: str | None) -> StudySpec:
    """A bar at 5 m/s whose last 5 mm lie behind a rigid wall."""
    extra = {} if value is None else {OVERLAP: value}
    return pushed(materials=[{"material": "steel", "bodies": ONE}], initial_velocity=[{"velocity": [5, 0, 0], "bodies": ONE}],
                  rigid_walls=[{"point": [0.195, 0, 0], "normal": [-1, 0, 0]}], transient=EXPLICIT, solver={"device": "cpu", "extra": extra})


@pytest.mark.parametrize(("value", "status"), [(None, "fail"), ("refuse", "fail"), ("offset", "info"), ("allow", "warn")])
def test_an_accepted_overlap_at_the_start_is_seen(value, status):
    checks = check_study(inside(value), mesh=MESH)
    c, = (c for c in checks if c.name == "rigid_wall_side")
    assert c.status == status and c.value == pytest.approx(-0.005)
    assert OVERLAP in fea.explicit.study_plan.option_names()  # the engine's own name for it
    if status != "fail":
        assert value in c.message and not [x for x in checks if x.status == "fail"]


def test_a_name_no_engine_reads_accepts_nothing():
    spec = inside(None).model_copy(update={"solver": study(solver={"extra": {"explicit_initial_penetration": "offset"}}).solver})
    checks = {c.name: c.status for c in check_study(spec, mesh=MESH)}
    assert checks["rigid_wall_side"] == "fail" and checks["solver_options"] == "fail"  # the explicit engine refuses a key it does not know


# ------------------------------------------------------------------------------- a material without yield data
def test_an_elastic_event_with_a_custom_material_is_not_refused():
    spec = study(type="dynamic", materials=[{"material": BARE}], transient=EXPLICIT, loads=[{**TIP, "amplitude": "ramp"}],
                 amplitudes=[{"name": "ramp", "points": [[0, 0], [2e-5, 1]]}])
    assert spec.nonlinear.plasticity  # on by default
    checks = check_study(spec, mesh=MESH)
    assert not [(c.name, c.message) for c in checks if c.status == "fail"]
    c, = (c for c in checks if c.name == "material_plastic_data")
    assert c.status == "warn" and c.subject == "nonlinear.plasticity"


@pytest.mark.parametrize("kind", ["nonlinear_static", "dynamic"])
def test_the_engines_run_a_material_without_yield_data_elastically(kind):
    """The reason for the warning: plasticity on and off give the same displacements to the last digit."""
    top = {}
    for on in (True, False):
        spec = study(type=kind, supports=[FIXED], materials=[{"material": BARE, "bodies": ONE}], nonlinear={"plasticity": on},
                     solver={"device": "cpu", "backend": "inhouse"}, **({"transient": {"duration": 2e-5, "scheme": "explicit"}} if kind == "dynamic" else {}))
        result = runner.run_study(MESH, spec, {1: Material(**BARE)}, confidence=False)
        top[on] = max(float(np.abs(s.node_fields["displacement"]).max()) for s in result.steps if "displacement" in s.node_fields)
    assert top[True] == top[False] > 0.0


# ------------------------------------------------------------------------------------ the new inputs, by hand
def test_an_edge_support_holds_what_it_holds():
    """Two edges along y at the ends hold the bar like a hinge and a roller; it can still slide along y."""
    hinge = {"kind": "edge_displacement", "edges": {"faces_a": ONE, "faces_b": {"by": "id", "ids": [5]}}, "ux": 0, "uz": 0}
    roller = {"kind": "edge_displacement", "edges": {"faces_a": END, "faces_b": {"by": "id", "ids": [5]}}, "uz": 0}
    free = [c for c in check_study(study(supports=[hinge, roller]), mesh=MESH) if c.status == "fail"]
    assert len(free) == 1 and "y" in free[0].message.lower(), [(c.name, c.message) for c in free]
    held = study(supports=[{**hinge, "uy": 0}, roller])
    assert not [(c.name, c.message) for c in check_study(held, mesh=MESH) if c.status == "fail"]


def test_an_edge_that_moves_against_a_fixed_face_conflicts():
    c, = findings(on_edge(edges={"faces_a": ONE, "faces_b": {"by": "id", "ids": [5]}}, uz=1e-4), "support_conflict")
    assert c.status == "fail"


def test_a_moment_is_compared_with_the_stress_it_makes():
    """10 kN m on a 20 x 20 mm section: M c / I = 7.5 GPa, thirty times the yield strength of steel; 10 N m gives 7.5 MPa."""
    def named(moment):
        return {c.name for c in check_study(load(**{**MOMENT, "vector": [0, moment, 0]}), mesh=MESH) if c.status in ("fail", "warn")}
    assert named(1e4) & {"beyond_yield", "load_magnitude"} and not named(10.0)


def test_a_density_in_grams_per_cubic_centimetre_is_named():
    bad = study(type="modal", loads=[], materials=[{"material": {**METAL, "density": 7.85}}])  # frequencies come out 31.6 times too high
    c = findings(bad, "material_plausible")[0]
    assert c.status == "warn" and c.subject
    for name in ("steel", "aluminum_6061_t6", "titanium_6al4v", "copper", "abs", "nylon_pa12"):
        assert not findings(study(type="modal", loads=[], materials=[{"material": name}]), "material_plausible"), name


def test_the_view_factor_counts_in_the_heat_balance():
    """45 W leave by radiation from one 4 cm2 face of emissivity 0.9 at 293 K surroundings: 1218 K at view factor 1, 2166 K at 0.1."""
    hot = {"kind": "heat_flow", "faces": END, "power": 45.0}

    def balance(view):
        glow = {"kind": "radiation", "emissivity": 0.9, "ambient_temperature": 293, "faces": ONE, "view_factor": view}
        return [c for c in findings(heat(hot, glow), "heat_balance") if c.status in ("fail", "warn")]

    assert not balance(1.0) and balance(0.1)
