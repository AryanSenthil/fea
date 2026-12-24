"""The two nonlinear benchmark cases of ``fea.verify.cases``, as far as the in-house path takes them.

``epp_thick_cylinder`` runs through the adapter as written (its study only needs its named faces mapped onto a
mesh) and stops at the limit pressure. ``end_moment_cantilever`` runs as written too: its study carries the moment, and
the strip closes to a circle. A follower pressure that varies linearly over the tip face, another way to say the same
moment, is checked against the case's closed form as well and its limit is stated.
"""

import numpy as np
import pytest
from nonlinear_helpers import quarter_cylinder, resolved_case_study, rotated_mesh, rotation_matrix

from fea.core.errors import ConvergenceError
from fea.core.results import ResultSet
from fea.core.study import is_resolved
from fea.core.testing import box_mesh
from fea.fem.constraints import build_constraints
from fea.nonlinear import FollowerPressure, NewtonControls, solve_nonlinear
from fea.nonlinear.study import run_nonlinear_study, supported

cases = pytest.importorskip("fea.verify.cases")
from fea.verify.cases import end_moment_cantilever, epp_thick_cylinder  # noqa: E402

#: The in-house limit pressure on the coarse benchmark mesh against the closed form (measured: 1.4e-4 above).
LIMIT_TOL = 2.0e-3
#: The same run on a turned mesh (every support plane oblique) against the straight one, in load factor: both
#: stop within one smallest increment (1e-5) of the same limit.
TURNED_LIMIT_TOL = 5.0e-5
#: Full circle with the follower pressure couple, as a fraction of the length (the case's own band is 0.01).
FULL_CIRCLE_TOL = 0.02

#: Face ids of ``quarter_cylinder`` and of ``box_mesh`` under the names the cases use.
CYLINDER_FACES = {"bore": 1, "outer": 2, "sym_y": 3, "sym_x": 4, "end_z0": 5, "end_z1": 6}
STRIP_FACES = {"root": 1, "tip": 2}


def _within(target, value: float, kind: str) -> bool:
    band = next(t for t in target.tolerances if t.kind == kind).band(target.value)
    return abs(value - target.value) <= band


# --------------------------------------------------------------------------- epp_thick_cylinder
@pytest.mark.parametrize("turned", [False, True])
def test_epp_thick_cylinder_case_stops_at_the_limit_pressure(turned):
    """The case's own study through the adapter: the run must stop, and the last converged pressure is the limit."""
    case = epp_thick_cylinder.case()
    study = resolved_case_study(case.study, CYLINDER_FACES)
    assert is_resolved(study)
    a, b, height = (case.geometry.params[k] * 1e-3 for k in ("inner_radius", "outer_radius", "height"))
    mesh = quarter_cylinder(a, b, height, (5, 8, 1))  # the case's coarse mesh: five TET10 through the wall
    if turned:
        mesh = rotated_mesh(mesh, rotation_matrix((1.0, 2.0, 3.0), 0.7))
    material = study.materials[0].material
    assert supported(study, mesh=mesh, materials={1: material}) == (True, "")

    with pytest.raises(ConvergenceError) as info:
        run_nonlinear_study(mesh, study, {1: material})
    err = info.value
    target = case.targets[0]
    factor = err.details["last_load_factor"]
    limit = factor * target.extraction.reference  # how the harness reads a LimitLoad target
    print(f"{'turned' if turned else 'straight'} mesh, {mesh.n_tets} elements: last converged load factor {factor:.6f}, "
          f"limit pressure {limit / 1e6:.3f} MPa, closed form {target.value / 1e6:.3f} MPa, ratio {limit / target.value:.5f}")
    assert _within(target, limit, "warn") and _within(target, limit, "fail")  # the case's own bands, 3 % and 5 %
    assert abs(limit / target.value - 1.0) < LIMIT_TOL
    assert 1.0 / epp_thick_cylinder.OVERLOAD - 0.01 < factor < 1.0  # it stopped short of the 1.1 times overload

    # what the stopped run hands on: every converged increment, marked as incomplete
    partial = err.partial
    assert isinstance(partial, ResultSet) and partial.summary["completed"] is False
    assert partial.summary["load_factor"] == factor == partial.steps[-1].value
    assert partial.summary["target"] == 1.0 and partial.summary["stop_reason"]
    checks = {c.name: c.status for c in partial.checks}
    assert checks["nonlinear_converged"] == "fail" and checks["equilibrium"] == "pass"
    assert err.details["completed"] is False and err.details["increments_converged"] == len(partial.steps)
    # at the limit the plastic zone has crossed the wall: almost every integration point has yielded
    yielded = partial.steps[-1].elem_fields["plastic_strain_ip"] > 0.0
    assert yielded.mean() > 0.95
    if turned:
        assert partial.provenance.constraints["n_oblique_nodes"] > 0
        assert abs(factor - _straight_limit()) < TURNED_LIMIT_TOL
    else:
        _LIMITS["straight"] = factor


_LIMITS: dict[str, float] = {}


def _straight_limit() -> float:
    """Last converged load factor of the case on the straight mesh (run here when that test did not run first)."""
    if "straight" not in _LIMITS:
        case = epp_thick_cylinder.case()
        study = resolved_case_study(case.study, CYLINDER_FACES)
        a, b, height = (case.geometry.params[k] * 1e-3 for k in ("inner_radius", "outer_radius", "height"))
        with pytest.raises(ConvergenceError) as info:
            run_nonlinear_study(quarter_cylinder(a, b, height, (5, 8, 1)), study, {1: study.materials[0].material})
        _LIMITS["straight"] = info.value.details["last_load_factor"]
    return _LIMITS["straight"]


# --------------------------------------------------------------------------- end_moment_cantilever
def _strip_case():
    case = end_moment_cantilever.case()
    length, width, depth = (case.geometry.params[k] * 1e-3 for k in ("length", "width", "height"))
    mesh = box_mesh((length, width, depth), (100, 1, 1), origin=(0.0, -width / 2, -depth / 2))  # section centred
    return case, resolved_case_study(case.study, STRIP_FACES), mesh, (length, width, depth)


def test_end_moment_cantilever_case_states_its_moment_in_the_study():
    """The moment that closes the circle, 2 pi E I / L about -y, on the tip face, with nothing left outside the study."""
    case, study, mesh, (length, width, depth) = _strip_case()
    (moment,) = case.study.loads
    assert moment.kind == "moment" and moment.faces.names == ["tip"] and case.extensions == []
    material = study.materials[0].material
    closing = 2.0 * np.pi * material.youngs_modulus * width * depth**3 / 12.0 / length
    assert moment.vector == pytest.approx((0.0, -closing, 0.0), rel=1e-12)
    assert supported(study, mesh=mesh, materials={1: material}) == (True, "")


@pytest.mark.slow
def test_end_moment_cantilever_case_meets_its_targets():
    """The case's own study through the adapter, to the full circle: every target, and the offset a perfect solid has."""
    case, study, mesh, (length, _, _) = _strip_case()
    result = run_nonlinear_study(mesh, study, {1: study.materials[0].material})
    tip = mesh.face_nodes(STRIP_FACES["tip"])
    centre = tip[np.argmin(np.abs(mesh.nodes[tip] - [length, 0.0, 0.0]).sum(axis=1))]
    at = {step.value: step.node_fields["displacement"][centre] for step in result.steps}
    off = {0.5: 0.0, 1.0: 0.0}
    for target in case.targets:
        value = float(at[target.extraction.at]["xyz".index(target.extraction.component)])
        assert _within(target, value, "fail"), target.name
        off[target.extraction.at] = max(off[target.extraction.at], abs(value - target.value) / length)
    print(f"largest tip error {off[0.5]:.5f} L at the half circle, {off[1.0]:.5f} L at the full circle")
    assert (off[0.5], off[1.0]) == pytest.approx(end_moment_cantilever.SOLID_TIP_OFFSET, abs=2e-4)
    assert np.abs(np.array(result.summary["applied_moment"]) - case.study.loads[0].vector).max() < 1e-6 * abs(case.study.loads[0].vector[1])


def _bend(fraction: float):
    """The strip under ``fraction`` of the closing moment, applied as a pressure that varies linearly over the tip face.

    ``p(X) = M z / I`` pushes on one half of the face and pulls on the other: no resultant on a plane face, and
    the moment ``-M`` about y (the sign of the case), turning with the face. Results at half and full load.
    """
    case, study, mesh, (length, width, depth) = _strip_case()
    material = study.materials[0].material
    moment = -fraction * case.study.loads[0].vector[1]
    inertia = width * depth**3 / 12.0
    load = FollowerPressure(mesh, [([STRIP_FACES["tip"]], lambda x: moment * x[:, 2] / inertia)])
    constraints = build_constraints(mesh, study, require_restraint=True)
    result = solve_nonlinear(mesh, {1: material}, f_ext=np.zeros(mesh.n_dof), constraints=constraints, model="svk",
                             options=study.nonlinear, follower=load, controls=NewtonControls(load_points=(0.5,)))
    tip = mesh.face_nodes(STRIP_FACES["tip"])
    centre = tip[np.argmin(np.abs(mesh.nodes[tip] - [length, 0.0, 0.0]).sum(axis=1))]
    rows = {}
    for step in result.steps:
        if step.value in (0.5, 1.0):
            u = step.node_fields["displacement"][centre]
            ux, uz = end_moment_cantilever.tip_position(fraction * step.value, length)
            rows[fraction * step.value] = ((u[0] - ux) / length, (u[2] - uz) / length, abs(u[1]) / length)
    final = result.steps[-1].node_fields["displacement"]
    force = load.evaluate(final.reshape(-1)).reshape(-1, 3)
    return case, result, rows, np.abs(force.sum(axis=0)).max() / np.abs(force).max()


def test_follower_pressure_couple_bends_the_strip_to_a_half_circle():
    """Half of the closing moment: a quarter circle at half load and a half circle at the end, inside the case's band."""
    case, result, rows, net_force = _bend(0.5)
    band = case.targets[0].tolerances[0].band(case.targets[0].value) / 1.0  # 1 % of the length, in m
    for fraction, (ex, ez, ey) in sorted(rows.items()):
        print(f"{fraction:g} of the closing moment: tip error {ex:+.4f} L in x, {ez:+.4f} L in z, out of plane {ey:.4f} L")
        assert abs(ex) < band and abs(ez) < band and ey < band
    assert sorted(rows) == [0.25, 0.5]
    # the load was left on "auto": its stiffness is as unsymmetric as it can be, and all of it is in the tangent
    assert result.summary["load_stiffness"] == ["full"] and result.summary["load_stiffness_asymmetry"][0] > 1.0
    assert result.summary["symmetric_tangent"] is False and result.summary["cuts"] == 0
    # why this is not the case's moment load: the face warps a little and the couple leaves a net force
    print(f"net force of the couple on the bent strip: {net_force:.1e} of its largest nodal force")
    assert 0.0 < net_force < 2e-3


@pytest.mark.slow
def test_follower_pressure_couple_misses_the_full_circle_band():
    """The whole closing moment. Measured: 0.46 % and 0.49 % of the length at the half circle, 0.95 % and 1.33 %
    at the full circle, where the case allows 1 %. A finer mesh does not help (200 x 2 x 2: 0.36 % and 2.58 %):
    the difference is the load, not the mesh. The case itself uses the moment load, which has no net force.
    """
    case, result, rows, _ = _bend(1.0)
    for fraction, (ex, ez, ey) in sorted(rows.items()):
        print(f"{fraction:g} of the closing moment: tip error {ex:+.4f} L in x, {ez:+.4f} L in z, out of plane {ey:.4f} L")
    assert sorted(rows) == [0.5, 1.0]
    assert max(abs(v) for v in rows[0.5]) < 0.01  # the half-circle targets of the case
    assert max(abs(v) for v in rows[1.0]) < FULL_CIRCLE_TOL
    assert result.summary["increments"] >= 20  # the case's increments: 0.02 at first, 0.05 at most
