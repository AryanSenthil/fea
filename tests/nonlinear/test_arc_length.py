"""Arc-length continuation: limit loads, snap-through and buckling against paths computed without the finite element code.

The references are in ``arc_references``: a geometrically exact beam solved by collocation under displacement
control (the shallow bar), and the elastica in closed form with elliptic integrals (the columns).
"""

from __future__ import annotations

import functools
import json

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from arc_references import elastica, inclined_bar_path
from nonlinear_helpers import (
    assigned,
    face_dofs,
    faces,
    mirrored_box,
    pressure_vector,
    quarter_cylinder,
    rotated_mesh,
    rotation_matrix,
    sheared_mesh,
    traction_vector,
)

from fea.core.errors import ConvergenceError, InputError, NotSupportedError, SolverError
from fea.core.materials import Material
from fea.core.study import (
    Fixed,
    ForceLoad,
    Frictionless,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
)
from fea.core.testing import box_mesh
from fea.nonlinear import NewtonControls, SessionSolve, solve_nonlinear
from fea.nonlinear.linsolve import SparseLU
from fea.nonlinear.study import option_names, run_nonlinear_study, supported

E, NU = 70e9, 0.3
ALU = Material(name="bar", youngs_modulus=E, poisson_ratio=NU, density=2700.0)

# The shallow bar: half of a symmetric two-bar frame. Its foot is clamped, its top slides on the symmetry plane.
SPAN, RISE, DEPTH, WIDTH = 0.4, 0.02, 0.01, 0.01  # m; DEPTH is measured vertically, the end faces are vertical
BAR_DIVISIONS = (40, 1, 1)
#: The applied load is this many times the limit load of the reference, so that the path snaps through and comes back up.
OVERLOAD = 1.3
#: Limit load of the solid model against the beam (measured: force 1.0001, pressure 1.0027 on this mesh).
LIMIT_TOL = 0.01
#: Load at the same displacement up to the load minimum, as a fraction of the limit load (measured: 0.004, pressure 0.008).
PATH_TOL = 0.015
#: Load minimum after the snap (measured 1.011 and 1.012 of the beam's: one element through the depth is a little stiff).
MINIMUM_TOL = 0.025
#: Displacement at the full load on the far branch (measured: within 0.7 %, pressure 1.6 %).
FAR_BRANCH_TOL = 0.025

# The column: a cantilever that bends about its weak axis (deflection along y).
LENGTH, THICK, BROAD = 0.2, 0.01, 0.02
EULER = np.pi**2 * E * (BROAD * THICK**3 / 12.0) / (4.0 * LENGTH**2)
COLUMN_LOAD = 1.3 * EULER
#: Load of the solid column over the elastica's at the same tip deflection (measured 1.006 to 1.008 on these meshes:
#: one element through the thickness is that much too stiff; the ratio is the same along the whole path).
COLUMN_TOL = 0.015


@functools.cache
def bar_reference(pressure: bool):
    """(drops, loads, index of the limit load, index of the load minimum) of the beam reference."""
    drops = np.linspace(0.0, 2.6 * RISE, 261)[1:]
    depth = DEPTH * np.cos(np.arctan2(RISE, SPAN))
    loads = inclined_bar_path(drops, youngs=E, poisson=NU, span=SPAN, rise=RISE, depth=depth, width=WIDTH, pressure=pressure)
    top = int(np.argmax(loads[:140]))
    low = top + int(np.argmin(loads[top:200]))
    return drops, loads, top, low


def bar_study(*, pressure: bool = False, turn: np.ndarray | None = None, extra: dict | None = None, material: Material = ALU):
    """The bar as a study: mesh, study, full load and the direction that points up."""
    _, loads, top, _ = bar_reference(pressure)
    full = OVERLOAD * float(loads[top])
    mesh = sheared_mesh(box_mesh((SPAN, DEPTH, WIDTH), BAR_DIVISIONS), RISE / SPAN)
    r = np.eye(3) if turn is None else turn
    if turn is not None:
        mesh = rotated_mesh(mesh, r)
    up = r @ np.array([0.0, 1.0, 0.0])
    load = (PressureLoad(faces=faces(4), magnitude=full) if pressure
            else ForceLoad(faces=faces(2), vector=tuple(float(v) for v in -full * up)))
    study = StudySpec(
        name="bar", type="nonlinear_static", materials=[assigned(material)],
        supports=[Fixed(faces=faces(1)), Frictionless(faces=faces(2)), Frictionless(faces=faces(5))], loads=[load],
        nonlinear=NonlinearOptions(large_deformation=True, plasticity=material is not ALU, initial_increment=0.1, max_increment=0.2),
        solver=SolverOptions(extra={"nl_arc_length": True, **(extra or {})}))
    return mesh, study, full, up


def check_bar_path(result, mesh, full: float, up: np.ndarray, pressure: bool) -> None:
    """The path of a bar run against the beam reference: limit load, minimum, the points between, the far branch."""
    drops, loads, top, low = bar_reference(pressure)
    limit = float(loads[top])
    sm = result.summary
    assert sm["arc_length"] is True and sm["arc_method"] == "crisfield_cylindrical"
    assert sm["path_end"] == "full_load" and sm["full_load_reached"] is True and sm["completed"] is True
    assert result.steps[-1].value == pytest.approx(1.0, abs=1e-12)
    kinds = [(p["kind"], p["increment"]) for p in sm["critical_points"]]
    assert [k for k, _ in kinds] == ["limit_maximum", "limit_minimum"]
    assert sm["limit_load_factor"] * full == pytest.approx(limit, rel=LIMIT_TOL)
    assert sm["critical_points"][1]["estimate"] * full == pytest.approx(float(loads[low]), rel=MINIMUM_TOL)
    history = sm["load_factor_history"]
    factors = [p["load_factor"] for p in history]
    assert min(factors[kinds[0][1]:]) < 0.9 * sm["limit_load_factor"]  # the load fell after the limit load, and rose again
    assert [p["mark"] for p in history if p["mark"]] == ["limit_maximum", "limit_minimum"]
    pivots = {p["increment"]: p["negative_pivots"] for p in history}
    assert pivots[kinds[0][1] + 1] == 1 and pivots[history[-1]["increment"]] == 0  # unstable between the two, stable at the end
    nodes = mesh.face_nodes(2)
    worst = 0.0
    for step in result.steps:
        drop = -float((step.node_fields["displacement"][nodes] @ up).mean())
        if drop <= drops[low]:
            worst = max(worst, abs(step.value * full - float(np.interp(drop, drops, loads))) / limit)
    assert worst < PATH_TOL
    final = -float((result.steps[-1].node_fields["displacement"][nodes] @ up).mean())
    assert final == pytest.approx(float(np.interp(full, loads[low:], drops[low:])), rel=FAR_BRANCH_TOL)
    assert final > 1.4 * RISE  # the bar hangs below its supports: it snapped through
    marked = [s.meta["path_mark"] for s in result.steps if s.meta["path_mark"]]
    assert marked == ["limit_maximum", "limit_minimum"] and result.steps[0].meta["arc_length"] > 0.0
    grades = {c.name: c.status for c in result.checks}
    assert grades["nonlinear_converged"] == "pass" and grades["equilibrium"] == "pass"
    assert any("limit load (maximum)" in note for note in result.provenance.notes)
    json.dumps(sm)


# ---------------------------------------------------------------------- snap-through
def test_snap_through_of_a_shallow_bar_follows_the_beam_path():
    mesh, study, full, up = bar_study()
    assert supported(study, mesh=mesh, materials={1: ALU}) == (True, "")
    result = run_nonlinear_study(mesh, study, {1: ALU})
    check_bar_path(result, mesh, full, up, pressure=False)
    print(f"bar: limit load / beam {result.summary['limit_load_factor'] * full / bar_reference(False)[1][:140].max():.4f}, "
          f"{result.summary['increments']} increments, {result.summary['iterations']} solves")


def test_snap_through_is_the_same_with_oblique_supports():
    """The model turned in space: the sliding supports are oblique planes and the run uses rotated nodal axes."""
    straight = run_nonlinear_study(*bar_study()[:2], {1: ALU})
    mesh, study, full, up = bar_study(turn=rotation_matrix((1.0, 2.0, 3.0), 0.7))
    turned = run_nonlinear_study(mesh, study, {1: ALU})
    check_bar_path(turned, mesh, full, up, pressure=False)
    a = [p["load_factor"] for p in straight.summary["load_factor_history"]]
    b = [p["load_factor"] for p in turned.summary["load_factor_history"]]
    assert len(a) == len(b) and np.abs(np.array(a) - np.array(b)).max() < 1e-7
    assert turned.summary["limit_load_factor"] == pytest.approx(straight.summary["limit_load_factor"], rel=1e-8)


def test_snap_through_under_a_follower_pressure():
    """Pressure on the upper side stays normal to the bent bar; its load stiffness (unsymmetric here) is in the tangent."""
    mesh, study, full, up = bar_study(pressure=True)
    result = run_nonlinear_study(mesh, study, {1: ALU})
    check_bar_path(result, mesh, full, up, pressure=True)
    assert result.summary["pressure"] == "follower" and result.summary["load_stiffness"] == ["full"]
    print(f"bar under pressure: limit pressure / beam {result.summary['limit_load_factor'] * full / bar_reference(True)[1][:140].max():.4f}")


def test_load_control_stops_at_the_limit_load_and_offers_arc_length():
    mesh, study, full, _ = bar_study()
    study = study.model_copy(update={"solver": SolverOptions()})
    with pytest.raises(ConvergenceError) as info:
        run_nonlinear_study(mesh, study, {1: ALU})
    err = info.value
    assert err.details["arc_length_offered"] is True and "nl_arc_length" in err.hint and "limit load" in err.hint
    limit = float(bar_reference(False)[1][bar_reference(False)[2]])
    assert 0.9 * limit < err.details["last_load_factor"] * full < (1.0 + LIMIT_TOL) * limit
    assert err.partial.summary["completed"] is False and not err.partial.summary.get("arc_length")


# ---------------------------------------------------------------------- snap-through with yielding
#: The bar in an aluminium that yields at 80 MPa and hardens by 1 GPa: it yields before the elastic limit load.
SOFT = Material(name="soft", youngs_modulus=E, poisson_ratio=NU, density=2700.0, plastic_curve=[(80e6, 0.0), (580e6, 0.5)])
#: Limit load under load on the end face against the same model with its end face moved down (measured: 0.9991).
PLASTIC_LIMIT_TOL = 0.005
#: Load at the same drop up to the load minimum, as a fraction of the limit load (measured: 0.004).
PLASTIC_PATH_TOL = 0.01


def test_snap_through_with_yielding_agrees_with_displacement_control():
    """Finite-strain plasticity: no closed form, so the reference is the same mesh with a prescribed drop of its end face."""
    mesh, study, full, _ = bar_study(material=SOFT)
    result = run_nonlinear_study(mesh, study, {1: SOFT})
    sm = result.summary
    assert sm["model"] == "j2_log" and sm["path_end"] == "full_load" and sm["max_plastic_strain"] > 5e-3
    assert [p["kind"] for p in sm["critical_points"]] == ["limit_maximum", "limit_minimum"]
    lifted = face_dofs(mesh, 2, 1)
    fixed = np.unique(np.concatenate([*(face_dofs(mesh, 1, c) for c in range(3)), face_dofs(mesh, 2, 0), lifted, face_dofs(mesh, 5, 2)]))
    drop = 0.9 * RISE  # past the limit load, just short of the load minimum
    reference = solve_nonlinear(mesh, {1: SOFT}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=fixed,
                                fixed_values=np.where(np.isin(fixed, lifted), -drop, 0.0), model="j2_log",
                                options=NonlinearOptions(initial_increment=0.04, max_increment=0.04))
    loads = np.array([0.0] + [-s.node_fields["reaction_force"].reshape(-1)[lifted].sum() for s in reference.steps])
    drops = np.array([0.0] + [s.value * drop for s in reference.steps])
    limit = float(loads.max())
    assert limit < 0.95 * float(bar_reference(False)[1][bar_reference(False)[2]])  # yielding lowers the limit load
    assert sm["limit_load_factor"] * full == pytest.approx(limit, rel=PLASTIC_LIMIT_TOL)
    nodes, compared = mesh.face_nodes(2), 0
    for step in result.steps:
        down = -float(step.node_fields["displacement"][nodes, 1].mean())
        if drops[1] <= down <= drop:
            assert abs(step.value * full - float(np.interp(down, drops, loads))) < PLASTIC_PATH_TOL * limit, down
            compared += 1
    assert compared >= 6
    print(f"yielding bar: limit load / displacement control {sm['limit_load_factor'] * full / limit:.4f}, "
          f"plastic strain {sm['max_plastic_strain']:.3e}")


def test_snap_through_with_yielding_a_follower_pressure_and_oblique_supports_together():
    """Everything at once, straight and turned in space: the same path, so the three work together."""
    runs = []
    for turn in (None, rotation_matrix((1.0, 2.0, 3.0), 0.7)):
        mesh, study, _, _ = bar_study(pressure=True, turn=turn, material=SOFT)
        runs.append(run_nonlinear_study(mesh, study, {1: SOFT}).summary)
    straight, turned = runs
    for sm in runs:
        assert sm["model"] == "j2_log" and sm["pressure"] == "follower" and sm["path_end"] == "full_load"
        assert [p["kind"] for p in sm["critical_points"]] == ["limit_maximum", "limit_minimum"] and sm["max_plastic_strain"] > 5e-3
    a, b = (np.array([p["load_factor"] for p in sm["load_factor_history"]]) for sm in runs)
    assert a.size == b.size and np.abs(a - b).max() < 1e-7
    assert turned["limit_load_factor"] == pytest.approx(straight["limit_load_factor"], rel=1e-8)


# ---------------------------------------------------------------------- plastic collapse
def test_plastic_collapse_of_a_thick_cylinder_is_followed_onto_its_plateau():
    """Elastic, perfectly plastic cylinder in plane strain under 1.2 times its limit pressure 2 sy / sqrt(3) ln(b / a)."""
    yield_stress, inner, outer = 250e6, 1.0, 2.0
    steel = Material(name="epp", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, yield_strength=yield_stress)
    mesh = quarter_cylinder(inner, outer, 0.25, (4, 6, 1))
    fixed = np.concatenate([face_dofs(mesh, 3, 1), face_dofs(mesh, 4, 0), face_dofs(mesh, 5, 2), face_dofs(mesh, 6, 2)])
    p_limit = 2.0 * yield_stress / np.sqrt(3.0) * np.log(outer / inner)
    res = solve_nonlinear(mesh, {1: steel}, f_ext=pressure_vector(mesh, 1, 1.2 * p_limit), fixed_dofs=fixed, model="j2_small",
                          options=NonlinearOptions(initial_increment=0.25, max_increment=0.25, max_increments=60),
                          controls=NewtonControls(arc_length=True, arc_stop_displacement=0.02, max_iterations=12))
    sm = res.summary
    assert res.converged and sm["path_end"] == "displacement" and sm["full_load_reached"] is False
    assert np.linalg.norm(res.u, axis=1).max() >= 0.02 and sm["max_peeq"] > 0.01
    assert [p["kind"] for p in sm["critical_points"]] == ["plateau"]
    # measured: 1.00001 of the closed form on this mesh; load control brackets the same pressure (test_plasticity)
    assert sm["limit_load_factor"] * 1.2 == pytest.approx(1.0, abs=3e-3)
    factors = [p["load_factor"] for p in sm["load_factor_history"]]
    assert all(b >= a - 1e-9 for a, b in zip(factors, factors[1:], strict=False)) and max(factors) < 1.0 / 1.2 + 3e-3
    assert sm["load_factor_history"][-1]["stiffness_parameter"] < 1e-3
    print(f"cylinder: plateau at {sm['limit_load_factor'] * 1.2:.6f} of the closed-form limit pressure, "
          f"{sm['increments']} increments")


def test_a_trace_that_ends_away_from_the_full_load_is_graded_as_such():
    """A perfectly plastic bar pulled 20 % above its yield load: load control stops, arc-length follows the plateau."""
    yield_stress = 250e6
    epp = Material(name="epp", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, yield_strength=yield_stress)
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))

    def study(extra):
        return StudySpec(
            name="bar", type="nonlinear_static", materials=[assigned(epp)],
            supports=[Frictionless(faces=faces(1)), Frictionless(faces=faces(3)), Frictionless(faces=faces(5))],
            loads=[ForceLoad(faces=faces(2), vector=(1.2 * yield_stress, 0.0, 0.0))],
            nonlinear=NonlinearOptions(large_deformation=False, plasticity=True, initial_increment=0.25, min_increment=1e-4),
            solver=SolverOptions(extra=extra))

    with pytest.raises(ConvergenceError) as info:
        run_nonlinear_study(mesh, study({}), {1: epp})
    assert info.value.details["arc_length_offered"] is True and "nl_arc_length" in info.value.hint
    result = run_nonlinear_study(mesh, study({"nl_arc_length": True, "nl_arc_increments": 8}), {1: epp})
    sm = result.summary
    assert sm["completed"] is True and sm["path_end"] == "increments" and sm["increments"] == 8
    assert sm["limit_load_factor"] == pytest.approx(1.0 / 1.2, rel=1e-6) and sm["load_factor"] == pytest.approx(1.0 / 1.2, rel=1e-6)
    assert [p["kind"] for p in sm["critical_points"]] == ["plateau"]
    grades = {c.name: c.status for c in result.checks}
    assert grades["nonlinear_converged"] == "warn" and grades["equilibrium"] == "pass"
    text = next(c.message for c in result.checks if c.name == "nonlinear_converged")
    assert "nl_arc_increments" in text and "not of the full load" in text
    assert any("plateau" in note for note in result.provenance.notes)
    assert result.steps[-1].node_fields["displacement"][:, 0].max() > 3.0 * yield_stress / 200e9 * 2.0  # far past first yield
    assert sm["shifted_solves"] > 0 and any("diagonal shift" in note for note in result.provenance.notes)
    json.dumps(sm)


# ---------------------------------------------------------------------- columns
def column_run(mesh, *, side: float = 0.0, branch: str = "report", linear_solve=None, max_increments: int = 400, **controls):
    area = THICK * BROAD
    f = traction_vector(mesh, 2, (-COLUMN_LOAD / area, side * COLUMN_LOAD / area, 0.0))
    fixed = np.concatenate([face_dofs(mesh, 1, c) for c in range(3)])
    return solve_nonlinear(mesh, {1: ALU}, f_ext=f, fixed_dofs=fixed, linear_solve=linear_solve,
                           options=NonlinearOptions(large_deformation=True, plasticity=False, initial_increment=0.1,
                                                    max_increment=0.1, max_increments=max_increments),
                           controls=NewtonControls(arc_length=True, arc_branch=branch, **controls))


def column_ratios(res, mesh, side: float) -> list[float]:
    """Load of the solid column over the elastica's load at the same tip deflection, for the clearly bent states."""
    ratio, deflection = elastica(side)
    nodes = mesh.face_nodes(2)
    out = []
    for step in res.steps:
        bend = abs(float(step.node_fields["displacement"][nodes, 1].mean())) / LENGTH
        if 0.05 <= bend <= 0.7:
            out.append(step.value * COLUMN_LOAD / EULER / float(np.interp(bend, deflection, ratio)))
    return out


def test_an_imperfect_column_follows_the_elastica_past_the_euler_load():
    """A side load of 0.2 % of the axial load: the path bends smoothly past the Euler load, with no critical point."""
    mesh = box_mesh((LENGTH, THICK, BROAD), (20, 1, 2))
    res = column_run(mesh, side=0.002)
    sm = res.summary
    assert sm["path_end"] == "full_load" and sm["critical_points"] == [] and sm["cuts"] == 0
    ratios = column_ratios(res, mesh, 0.002)
    assert len(ratios) >= 5 and max(abs(r - 1.0) for r in ratios) < COLUMN_TOL
    tip = res.steps[-1].node_fields["displacement"][mesh.face_nodes(2)].mean(axis=0)
    assert tip[1] > 0.6 * LENGTH and res.steps[-1].value == pytest.approx(1.0, abs=1e-12)  # at 1.3 Euler loads
    print(f"imperfect column: load / elastica at the same deflection {min(ratios):.4f} to {max(ratios):.4f}")


def test_a_perfect_column_reports_its_buckling_load_and_stays_straight_by_default():
    """A mesh with a mirror plane: nothing bends the column, and the tangent loses a pivot at the buckling load."""
    mesh = mirrored_box((LENGTH, THICK, BROAD), (20, 1, 2))
    res = column_run(mesh)
    sm = res.summary
    assert sm["path_end"] == "full_load" and [p["kind"] for p in sm["critical_points"]] == ["bifurcation"]
    point = sm["critical_points"][0]
    assert point["switched"] is False and point["negative_pivots"] == [0, 1]
    assert point["between"][0] < point["estimate"] < point["between"][1]
    # the Euler load; shear deformation lowers it by 0.2 %, the mesh (one element through the thickness) raises it
    assert point["estimate"] * COLUMN_LOAD / EULER == pytest.approx(1.0, abs=0.01)
    assert sm["bifurcation_load_factor"] == point["estimate"] and sm["limit_load_factor"] is None
    centre = res.u[mesh.face_nodes(2), 1].mean()  # the cross-section widens (Poisson), its centre does not move
    assert abs(centre) < 1e-9 * LENGTH and np.abs(res.u[:, 1]).max() < 1e-4 * LENGTH  # straight
    assert sm["load_factor_history"][-1]["negative_pivots"] == 1  # and unstable beyond the bifurcation
    print(f"perfect column: buckling load / Euler {point['estimate'] * COLUMN_LOAD / EULER:.4f}")


def test_a_perfect_column_switches_to_the_buckled_branch_on_request():
    mesh = mirrored_box((LENGTH, THICK, BROAD), (20, 1, 2))
    res = column_run(mesh, branch="switch")
    sm = res.summary
    assert sm["path_end"] == "full_load" and [p["kind"] for p in sm["critical_points"]] == ["bifurcation"]
    assert sm["critical_points"][0]["switched"] is True
    # the only note: just past the switch the tangent is close to singular, SuperLU moves pivots off the diagonal and
    # has no count for some states, so the increments that end on such a state or start from one were not checked
    (note,) = sm["path_notes"]
    switch = sm["critical_points"][0]["increment"]
    blind = [p["increment"] for p in sm["load_factor_history"] if p["negative_pivots"] is None]
    assert blind and min(blind) > switch and max(blind) < sm["increments"] - 1
    assert sm["bifurcations_not_checked"] == sorted(set(blind) | {k + 1 for k in blind})
    assert note.startswith("bifurcation (buckling) points were not looked for") and "SuperLU after it moved pivots" in note
    ratios = column_ratios(res, mesh, 0.0)
    assert len(ratios) >= 5 and max(abs(r - 1.0) for r in ratios) < COLUMN_TOL
    assert sm["load_factor_history"][-1]["negative_pivots"] == 0  # the buckled branch is stable
    assert abs(res.steps[-1].node_fields["displacement"][mesh.face_nodes(2), 1].mean()) > 0.6 * LENGTH
    assert [p["mark"] for p in sm["load_factor_history"] if p["mark"]] == ["bifurcation"]
    print(f"perfect column, buckled branch: load / elastica at the same deflection {min(ratios):.4f} to {max(ratios):.4f}")


@pytest.mark.parametrize("branch", ["report", "switch"])
def test_a_solver_without_a_pivot_count_says_that_no_bifurcation_was_looked_for(branch):
    """The same column and the same factorisation, but nothing tells the run the signs of the pivots: it passes the
    buckling load on the straight path, as before, and now says that it could not look."""
    mesh = mirrored_box((LENGTH, THICK, BROAD), (20, 1, 2))
    counted = column_run(mesh, branch="report").summary
    lu = SparseLU()
    blind = column_run(mesh, branch=branch, linear_solve=lambda a, b: lu(a, b))  # a plain function: no ``info``
    sm = blind.summary
    assert sm["path_end"] == "full_load" and sm["critical_points"] == [] and sm["bifurcation_load_factor"] is None
    assert np.abs(blind.u[:, 1]).max() < 1e-4 * LENGTH  # straight, past the buckling load
    assert all(p["negative_pivots"] is None for p in sm["load_factor_history"])
    # every increment, the last one too: the state the run ends in is looked at as well
    assert sm["bifurcations_not_checked"] == list(range(1, sm["increments"] + 1)) and sm["increments"] > 3
    (said,) = sm["path_notes"]
    assert said.startswith(f"bifurcation (buckling) points were not looked for at {sm['increments']} increments")
    assert "the linear solver gave no count of negative pivots" in said and "passed without a report" in said
    # with the count the same path reports the point, and has nothing to add
    assert [p["kind"] for p in counted["critical_points"]] == ["bifurcation"]
    assert counted["bifurcations_not_checked"] == [] and counted["path_notes"] == []
    a, b = ([p["load_factor"] for p in s["load_factor_history"]] for s in (counted, sm))
    assert len(a) == len(b) and np.abs(np.array(a) - np.array(b)).max() < 1e-9


@pytest.mark.parametrize("branch", ["report", "switch"])
def test_a_trace_that_ends_on_the_buckling_increment_reports_the_bifurcation(branch):
    """No increment starts from the last state of a trace; the buckling point just before it is reported all the same."""
    mesh = mirrored_box((LENGTH, THICK, BROAD), (20, 1, 2))
    (whole,) = column_run(mesh).summary["critical_points"]
    ended = column_run(mesh, branch=branch, arc_increments=whole["increment"])
    sm = ended.summary
    assert sm["path_end"] == "increments" and sm["increments"] == whole["increment"]
    (point,) = sm["critical_points"]
    assert point["kind"] == "bifurcation" and point["increment"] == whole["increment"] and point["switched"] is False
    assert point["negative_pivots"] == whole["negative_pivots"] == [0, 1]
    assert point["between"] == pytest.approx(whole["between"], rel=1e-9)
    assert point["estimate"] == pytest.approx(whole["estimate"], rel=1e-6)
    assert sm["load_factor_history"][-1]["mark"] == "bifurcation" and ended.steps[-1].meta["path_mark"] == "bifurcation"
    assert sm["bifurcations_not_checked"] == []
    assert [("no increment was left to switch" in note) for note in sm["path_notes"]] == ([True] if branch == "switch" else [])
    # one increment earlier there is nothing to report
    before = column_run(mesh, arc_increments=whole["increment"] - 1).summary
    assert before["critical_points"] == [] and before["bifurcations_not_checked"] == []


def test_a_run_out_of_increments_on_the_buckling_increment_reports_the_bifurcation():
    mesh = mirrored_box((LENGTH, THICK, BROAD), (20, 1, 2))
    (whole,) = column_run(mesh).summary["critical_points"]
    with pytest.raises(ConvergenceError) as info:
        column_run(mesh, max_increments=whole["increment"])
    (point,) = info.value.partial.summary["critical_points"]
    assert point["kind"] == "bifurcation" and point["increment"] == whole["increment"]


def test_a_study_whose_solver_counts_the_pivots_has_no_such_note():
    result = run_nonlinear_study(*bar_study()[:2], {1: ALU})
    assert result.summary["bifurcations_not_checked"] == []
    assert not any("were not looked for" in note for note in result.provenance.notes)


# ---------------------------------------------------------------------- the pieces
def _block():
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    fixed = np.concatenate([face_dofs(mesh, 1, c) for c in range(3)])
    return mesh, fixed


def test_a_linear_problem_needs_one_solve_per_increment():
    """Force, prescribed displacement and thermal strain together: with the exact load tangent the predictor is the answer."""
    mesh, fixed = _block()
    lifted = face_dofs(mesh, 2, 1)
    dofs = np.concatenate([fixed, lifted])
    values = np.concatenate([np.zeros(fixed.size), np.full(lifted.size, 1e-4)])
    kwargs = dict(f_ext=traction_vector(mesh, 4, (2e6, 0.0, 1e6)), fixed_dofs=dofs, fixed_values=values,
                  model="linear_elastic", thermal_strain=np.full(mesh.n_tets, 3e-4),
                  options=NonlinearOptions(large_deformation=False, plasticity=False, initial_increment=0.25))
    arc = solve_nonlinear(mesh, {1: ALU}, **kwargs, controls=NewtonControls(arc_length=True))
    load = solve_nonlinear(mesh, {1: ALU}, **kwargs)
    assert arc.summary["path_end"] == "full_load" and arc.summary["critical_points"] == []
    assert max(r.iterations for r in arc.reports) <= 2 and min(r.iterations for r in arc.reports) == 1
    assert np.abs(arc.state.u - load.state.u).max() < 1e-9 * np.abs(load.state.u).max()
    assert all(r.stiffness_parameter == pytest.approx(1.0, rel=1e-6) for r in arc.reports)


def test_a_plain_linear_solve_function_works_and_gives_the_same_path():
    mesh, study, _, _ = bar_study()
    default = run_nonlinear_study(mesh, study, {1: ALU})
    plain = run_nonlinear_study(mesh, study, {1: ALU}, linear_solve=lambda a, b: spla.spsolve(sp.csc_matrix(a), b))
    a = [p["load_factor"] for p in default.summary["load_factor_history"]]
    b = [p["load_factor"] for p in plain.summary["load_factor_history"]]
    assert len(a) == len(b) and np.abs(np.array(a) - np.array(b)).max() < 1e-7
    assert default.summary["linear_solves"]["further_right_hand_sides"] > 0  # the default reuses each factorisation


def test_further_right_hand_sides_reuse_the_factorisation():
    rng = np.random.default_rng(3)
    n = 60
    a = sp.diags([rng.uniform(2.0, 3.0, n), rng.uniform(-0.5, 0.5, n - 1), rng.uniform(-0.5, 0.5, n - 1)], [0, 1, -1]).tocsr()
    a = (a + a.T).tocsr()
    b1, b2 = rng.standard_normal(n), rng.standard_normal(n)
    for solver in (SparseLU(), SessionSolve(device="cpu")):
        with pytest.raises(SolverError) as info:
            solver.again(b2)
        assert info.value.code == "no_factorization"
        x1 = solver(a, b1)
        x2 = solver.again(b2)
        assert np.abs(a @ x1 - b1).max() < 1e-10 and np.abs(a @ x2 - b2).max() < 1e-10
        if isinstance(solver, SessionSolve):
            assert solver.stats["solves"] == 1 and solver.stats["further_right_hand_sides"] == 1
            solver.close()
            with pytest.raises(SolverError):
                solver.again(b2)


def test_arc_length_refuses_what_it_cannot_follow():
    mesh, fixed = _block()
    f = traction_vector(mesh, 2, (1e6, 0.0, 0.0))
    arc = NewtonControls(arc_length=True)
    with pytest.raises(InputError) as info:
        solve_nonlinear(mesh, {1: ALU}, f_ext=lambda t: t * t * f, fixed_dofs=fixed, controls=arc)
    assert info.value.code == "arc_length_needs_proportional_load"
    with pytest.raises(InputError, match="load_points"):
        solve_nonlinear(mesh, {1: ALU}, f_ext=f, fixed_dofs=fixed, controls=NewtonControls(arc_length=True, load_points=(0.5,)))
    with pytest.raises(InputError, match="arc_branch"):
        solve_nonlinear(mesh, {1: ALU}, f_ext=f, fixed_dofs=fixed, controls=NewtonControls(arc_length=True, arc_branch="jump"))
    with pytest.raises(InputError, match="needs a load"):
        solve_nonlinear(mesh, {1: ALU}, f_ext=0.0 * f, fixed_dofs=fixed, controls=arc)
    with pytest.raises(InputError, match="arc_length_initial"):
        solve_nonlinear(mesh, {1: ALU}, f_ext=f, fixed_dofs=fixed, controls=NewtonControls(arc_length=True, arc_length_initial=-1.0))


def test_the_study_options_of_the_arc_length_method_are_checked():
    names = option_names()
    for name in ("nl_arc_length", "nl_arc_length_initial", "nl_arc_length_max", "nl_arc_full_load_stop", "nl_arc_increments",
                 "nl_arc_stop_displacement", "nl_arc_branch"):
        assert name in names
    mesh, study, _, _ = bar_study()

    def problems(extra):
        return supported(study.model_copy(update={"solver": SolverOptions(extra=extra)}), mesh=mesh, materials={1: ALU})

    assert problems({"nl_arc_length": True, "nl_arc_branch": "switch", "nl_arc_increments": 5, "nl_arc_length_max": 0.01,
                     "nl_arc_stop_displacement": 0.05, "nl_arc_full_load_stop": False})[0] is True
    for extra, word in (({"nl_arc_length": True, "nl_arc_branch": "jump"}, "nl_arc_branch"),
                        ({"nl_arc_length": True, "nl_arc_increments": 2.5}, "whole number"),
                        ({"nl_arc_length": True, "nl_arc_length_max": -1.0}, "positive"),
                        ({"nl_arc_length": "yes"}, "true or false"),
                        ({"nl_arc_increments": 5}, "only apply to arc-length continuation"),
                        ({"nl_arc_length": True, "nl_load_points": [0.5]}, "nl_load_points")):
        ok, why = problems(extra)
        assert ok is False and word in why, (extra, why)
    with pytest.raises(NotSupportedError):
        run_nonlinear_study(mesh, study.model_copy(update={"solver": SolverOptions(extra={"nl_arc_branch": "switch"})}), {1: ALU})


def test_a_trace_can_go_through_the_full_load_and_end_by_displacement():
    """With the stop at the full load switched off the path runs on: here to a drop of twice the rise."""
    mesh, study, full, up = bar_study(extra={"nl_arc_full_load_stop": False, "nl_arc_stop_displacement": 2.0 * RISE})
    result = run_nonlinear_study(mesh, study, {1: ALU})
    sm = result.summary
    assert sm["path_end"] == "displacement" and sm["load_factor"] > 1.0 and sm["completed"] is True
    assert {c.name: c.status for c in result.checks}["nonlinear_converged"] == "warn"
    drops, loads, _, low = bar_reference(False)
    drop = -float((result.steps[-1].node_fields["displacement"][mesh.face_nodes(2)] @ up).mean())
    assert drop >= 2.0 * RISE * 0.99
    assert drop == pytest.approx(float(np.interp(sm["load_factor"] * full, loads[low:], drops[low:])), rel=FAR_BRANCH_TOL)


@pytest.mark.gpu
def test_arc_length_on_the_gpu_solver_gives_the_same_path():
    from fea.nonlinear.linsolve import gpu_usable

    if not gpu_usable()[0]:
        pytest.skip(f"no usable GPU: {gpu_usable()[1]}")
    mesh, study, _, _ = bar_study()
    cpu = run_nonlinear_study(mesh, study, {1: ALU})
    with SessionSolve(device="gpu") as solver:
        gpu = run_nonlinear_study(mesh, study, {1: ALU}, linear_solve=solver)
        stats = dict(solver.stats)
    assert stats["by_backend"].get("cudss", 0) > 0 and stats["further_right_hand_sides"] > 0
    a = [p["load_factor"] for p in cpu.summary["load_factor_history"]]
    b = [p["load_factor"] for p in gpu.summary["load_factor_history"]]
    assert len(a) == len(b) and np.abs(np.array(a) - np.array(b)).max() < 1e-6
    assert gpu.summary["limit_load_factor"] == pytest.approx(cpu.summary["limit_load_factor"], rel=1e-6)
    assert [p["negative_pivots"] for p in gpu.summary["load_factor_history"]] == [
        p["negative_pivots"] for p in cpu.summary["load_factor_history"]]
