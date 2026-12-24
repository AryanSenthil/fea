"""Mesh quality: the certified TET10 Jacobian bound, the shape measures, the report and the gate."""

from __future__ import annotations

import json
from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import brentq

from fea.core.errors import InputError, MeshError
from fea.core.mesh import TET_EDGES, Mesh, boundary_tris
from fea.core.testing import box_mesh
from fea.fem.shape import tet10_grad, tet_rule, tet_rule_degree
from fea.mesh import quality as q

# ------------------------------------------------------------------------------------- helpers

REGULAR = np.array([[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0], [0.5, np.sqrt(3) / 6, np.sqrt(2.0 / 3.0)]])
REGULAR10 = np.vstack([REGULAR, [(REGULAR[a] + REGULAR[b]) / 2 for a, b in TET_EDGES]])
J_REGULAR = float(np.linalg.det(np.c_[REGULAR[1] - REGULAR[0], REGULAR[2] - REGULAR[0], REGULAR[3] - REGULAR[0]]))

_N = 30  # barycentric lattice for "dense sampling": 5456 points including the corners
_LATTICE = np.array([(i / _N, j / _N, k / _N) for i in range(_N + 1) for j in range(_N + 1 - i) for k in range(_N + 1 - i - j)])
_DN_LATTICE = tet10_grad(_LATTICE)
_DN_GAUSS4 = tet10_grad(tet_rule(4)[0])


def _straight(corners) -> np.ndarray:
    """The ten nodes of a straight-sided element."""
    C = np.asarray(corners, dtype=float)
    return np.vstack([C, [(C[a] + C[b]) / 2 for a, b in TET_EDGES]])


def one_element(X: np.ndarray) -> Mesh:
    tets = np.arange(10)[None]
    tris, tri_tet, tri_local = boundary_tris(tets)
    return Mesh(nodes=X, tets=tets, tet_body=[1], tris=tris, tri_face=np.arange(1, 5), tri_tet=tri_tet, tri_local=tri_local)


def det_samples(X: np.ndarray, dN: np.ndarray) -> np.ndarray:
    return np.linalg.det(np.einsum("qak,ai->qik", dN, X))


def bound(X: np.ndarray, levels: int = 0) -> float:
    """Level-``levels`` Bezier lower bound of det J for one element (absolute, not scaled)."""
    D = q.jacobian_columns(np.asarray(X).T[:, :, None])
    return float(q.bezier_coefficients(q.subdivide_columns(D, levels)).min())


def true_min(X: np.ndarray, tol: float = 1e-13) -> float:
    """Minimum of det J over one element by branch and bound on Bezier pieces (to ``tol`` absolute)."""
    D = q.jacobian_columns(np.asarray(X).T[:, :, None])
    upper = np.inf
    for _ in range(40):
        b = q.bezier_coefficients(D)
        lo = b.min(axis=0)
        upper = min(upper, float(b[q._CORNER_COEF].min()))  # corner coefficients are exact values
        idx = np.flatnonzero(lo < upper - tol)
        if idx.size == 0:
            return upper
        if idx.size > 4096:
            idx = idx[np.argsort(lo[idx])[:4096]]
        D = q.subdivide_columns(D[..., idx], 1)
    return upper


def curved_box(divisions=(3, 3, 3), amp: float = 0.06) -> Mesh:
    """A box mapped by a smooth function: every element is genuinely curved and valid."""
    m = box_mesh((1.0, 1.0, 1.0), divisions)
    x, y, z = m.nodes.T
    s = np.sin
    m.nodes = m.nodes + amp * np.column_stack([s(np.pi * y) * s(np.pi * z), s(np.pi * z) * s(np.pi * x), s(np.pi * x) * s(np.pi * y)])
    return m


# ------------------------------------------------------------------------- the Bernstein bound


def test_straight_box_bound_equals_corner_jacobian():
    m = box_mesh((1.0, 2.0, 0.5), (3, 4, 2))
    for levels in (0, 1):
        rmin, rmax = q.jacobian_bounds(m, subdivide=levels)
        assert np.abs(rmin - 1.0).max() < 1e-12 and np.abs(rmax - 1.0).max() < 1e-12
    e = q.element_measures(m)
    assert (e["jacobian_state"] == q.STATE_VALID).all()
    assert e["volume"].sum() == pytest.approx(1.0, rel=1e-12)
    assert e["volume_corner"].sum() == pytest.approx(1.0, rel=1e-12)
    assert np.abs(e["volume"] - m.corner_volumes()).max() < 1e-15


def test_bernstein_expansion_reproduces_det_j_and_volume():
    rng = np.random.default_rng(0)
    X = REGULAR10 + 0.08 * rng.standard_normal((10, 3))
    b = q.bezier_coefficients(q.jacobian_columns(X.T[:, :, None]))[:, 0]
    # evaluate sum b_g B_g(lambda) at random points and compare with det J from the shape functions
    lam = rng.dirichlet(np.ones(4), size=200)
    fact = np.array([1, 1, 2, 6])
    val = np.zeros(len(lam))
    for g, t in enumerate(q.BEZIER_MULTI):
        al = np.bincount(t, minlength=4)
        val += b[g] * 6.0 / np.prod(fact[al]) * np.prod(lam**al, axis=1)
    exact = det_samples(X, tet10_grad(lam[:, 1:]))
    assert np.abs(val - exact).max() < 1e-13 * np.abs(exact).max()
    # corner coefficients are the exact corner values
    assert np.allclose(b[q._CORNER_COEF], det_samples(X, tet10_grad(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]))), rtol=1e-14, atol=0)
    # volume = mean coefficient / 6 = integral of det J (a degree-3 rule is exact)
    pts, w = tet_rule_degree(3)
    assert b.mean() / 6.0 == pytest.approx(float(det_samples(X, tet10_grad(pts)) @ w), rel=1e-14)


def test_red_children_cover_the_parent_and_keep_exact_corner_values():
    vols = [abs(np.linalg.det(c[1:, 1:] - c[0, 1:])) for c in q.RED_CHILDREN]  # in units of the parent's
    assert np.allclose(vols, 1.0 / 8.0, rtol=0, atol=1e-15)
    rng = np.random.default_rng(1)
    X = REGULAR10 + 0.1 * rng.standard_normal((10, 3))
    bl = q.bezier_coefficients(q.subdivide_columns(q.jacobian_columns(X.T[:, :, None]), 1)).reshape(20, 8)
    for c in range(8):
        assert np.allclose(bl[q._CORNER_COEF, c], det_samples(X, tet10_grad(q.RED_CHILDREN[c][:, 1:])), rtol=0, atol=1e-13)
    # subdivision never loosens the bound
    assert bl.min() >= bound(X) - 1e-15


def test_tangential_mid_node_move_flags_exactly_at_the_quarter_point():
    """Moving mid-node 4 along edge 0-1 makes det J at corner 1 equal J (1 - 4 t): inversion at t = L/4."""
    e01 = REGULAR[1] - REGULAR[0]  # unit length

    def el(t):
        X = REGULAR10.copy()
        X[4] += t * e01
        return X

    for t in np.linspace(0.0, 0.35, 36):
        X = el(t)
        sampled = det_samples(X, _DN_LATTICE).min()
        assert bound(X) <= sampled + 1e-12
        assert bound(X) == pytest.approx(J_REGULAR * (1 - 4 * t), abs=1e-12)  # minimum is at a corner: exact
    t_flag = brentq(lambda t: bound(el(t)), 0.0, 0.5, xtol=1e-14)
    assert t_flag == pytest.approx(0.25, abs=1e-12)


# A curved, valid element (mid-node offsets in units of the edge length 1) and a direction to move
# mid-node 8 along. Found by a random search (scratch/mesh_quality/sweep3.py) for the case where
# the minimum of det J is inside the element, far from any node, so the bound has a real margin.
CURVED_OFFSETS = np.array([
    [-0.011818, 0.125048, -0.002691], [-0.102028, 0.071207, -0.189839], [-0.18771, -0.006568, 0.092574],
    [0.137767, -0.009465, -0.012593], [0.02668, -0.023473, -0.059527], [0.062565, -0.059821, -0.024682],
])
MOVE_NODE, MOVE_DIR = 8, np.array([0.908581, 0.176431, -0.37862])


def _curved(t: float) -> np.ndarray:
    X = REGULAR10.copy()
    X[4:] += CURVED_OFFSETS
    X[MOVE_NODE] += t * MOVE_DIR / np.linalg.norm(MOVE_DIR)
    return X


def test_mid_node_sweep_bound_below_sampling_and_flags_first():
    for t in np.linspace(0.0, 1.1, 45):
        X = _curved(t)
        b0, b1, b2, tm = bound(X), bound(X, 1), bound(X, 2), true_min(X)
        sampled = det_samples(X, _DN_LATTICE).min()
        assert b0 <= b1 + 1e-14 <= b2 + 2e-14 <= tm + 3e-13
        assert tm <= sampled + 1e-13
    t_true = brentq(lambda t: true_min(_curved(t)), 0.0, 1.5, xtol=1e-10)
    t_b0 = brentq(lambda t: bound(_curved(t)), 0.0, 1.5, xtol=1e-10)
    t_b1 = brentq(lambda t: bound(_curved(t), 1), 0.0, 1.5, xtol=1e-10)
    t_b2 = brentq(lambda t: bound(_curved(t), 2), 0.0, 1.5, xtol=1e-10)
    t_lat = brentq(lambda t: det_samples(_curved(t), _DN_LATTICE).min(), 0.0, 1.5, xtol=1e-10)
    # measured 2026-12-21: true 0.98654, level-0 bound 0.38563, level 1 0.88103, level 2 0.94130,
    # 5456-point lattice 0.98791 (it misses the first 0.0014 L of inversion), 4 Gauss points: never up to 5 L
    assert t_b0 < t_b1 < t_b2 < t_true < t_lat
    assert t_true == pytest.approx(0.98654, abs=2e-3)
    assert t_true - t_b0 > 0.5  # level 0 is conservative here ...
    assert t_true - t_b2 < 0.06  # ... and two levels close most of the gap
    assert det_samples(_curved(1.2), _DN_GAUSS4).min() > 0  # the solver's integration points never see it


def test_gate_refines_undecided_elements_adaptively():
    X = _curved(0.6)  # valid, but the level-0 bound is negative
    m = one_element(X)
    assert q.element_measures(m, refine_depth=0)["jacobian_state"][0] == q.STATE_UNCERTAIN
    e = q.element_measures(m, refine_depth=3)
    assert e["jacobian_state"][0] == q.STATE_VALID
    assert 0.0 < e["jacobian_ratio_min"][0] * J_REGULAR <= true_min(X) + 1e-13
    # past the true inversion the gate fails, whatever the depth
    for depth in (0, 3, 6):
        st = q.element_measures(one_element(_curved(1.05)), refine_depth=depth)["jacobian_state"][0]
        assert st != q.STATE_VALID
    assert q.element_measures(one_element(_curved(1.2)), refine_depth=3)["jacobian_state"][0] == q.STATE_INVERTED


def _box_with_bad_elements() -> tuple[Mesh, int, int]:
    m = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    inverted, flat = 7, 20
    t = m.tets[inverted]
    # swap corners 1 and 2 and relabel the mid-edge nodes to match: a mirrored, straight element
    m.tets[inverted] = t[[0, 2, 1, 3, 6, 5, 4, 7, 9, 8]]
    # flatten element `flat`: a new corner 3 in the plane of corners 0, 1, 2, with straight mid-edge nodes
    c = m.nodes[m.tets[flat, :3]]
    p3 = c.mean(axis=0) + 0.3 * (c[1] - c[0])
    new = [p3, 0.5 * (c[0] + p3), 0.5 * (c[1] + p3), 0.5 * (c[2] + p3)]
    base = len(m.nodes)
    m.nodes = np.vstack([m.nodes, new])
    m.tets[flat, [3, 7, 8, 9]] = [base, base + 1, base + 2, base + 3]
    return m, inverted, flat


def test_inverted_and_flat_elements_are_reported_with_their_ids():
    m, inverted, flat = _box_with_bad_elements()
    e = q.element_measures(m)
    bad = np.flatnonzero(e["jacobian_state"] != q.STATE_VALID)
    assert bad.tolist() == sorted([inverted, flat])
    assert e["jacobian_state"][inverted] == q.STATE_INVERTED and e["jacobian_state"][flat] == q.STATE_INVERTED
    assert e["jacobian_ratio_min"][inverted] < 0 and abs(e["jacobian_ratio_min"][flat]) < 1e-12
    assert e["scaled_jacobian"][inverted] < 0 and e["aspect_ratio"][flat] >= 1e12

    checks = {c.name: c for c in q.quality_checks(m)}
    gate = checks["mesh.jacobian"]
    assert gate.status == "fail" and f"{inverted} at" in gate.message and f"{flat} at" in gate.message
    mq = q.mesh_quality(m)
    assert mq.n_invalid == 2 and mq.n_inverted == 2 and mq.n_valid == m.n_tets - 2
    assert {w.id for w in mq.worst[:2]} == {inverted, flat}
    assert all(w.state == "inverted" for w in mq.worst[:2])
    reasons = {w.id: w.reasons for w in mq.worst[:2]}
    assert "jacobian inverted" in reasons[inverted] and "jacobian zero to within the tolerance" in reasons[flat]
    assert "1 inverted or singular, 1 flat" in gate.message
    assert sum(f.n_invalid for f in mq.faces) >= 1


def _corner_dets_exact(X: np.ndarray) -> list[Fraction]:
    """det J at the four corners in rational arithmetic, from the float64 coordinates as they are."""
    out = []
    for point in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]):
        g = tet10_grad(np.array([point], dtype=float))[0]  # small integers at the corners: exact
        J = [[sum(Fraction(float(X[a, i])) * Fraction(float(g[a, k])) for a in range(10)) for k in range(3)] for i in range(3)]
        out.append(J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
                   + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))
    return out


def test_an_inverted_element_far_from_the_origin_is_not_certified():
    """Coordinates near 2^20: rounding in absolute coordinates used to turn a corner value of -u/2 into +1.5u."""
    u = 2.0**-33
    X = _straight([[0, 0, 0], [1 - 2 * u, 0, 0], [-1, 1, 0], [0, 0, 1]])
    X[4, 1] += (-1 + 1.5 * u) / 4
    X = X + np.array([2.0**20 - 1.5 + 3 * u, 0, 0])
    assert min(_corner_dets_exact(X)) == Fraction(-u / 2)
    e = q.element_measures(one_element(X))
    assert e["jacobian_state"][0] == q.STATE_INVERTED and e["jacobian_ratio_min"][0] < 0


def test_the_bound_does_not_depend_on_where_the_part_sits():
    """A 1 mm curved mesh moved 1 km: the measures change by the rounding of the coordinates themselves only."""
    near = curved_box()
    near.nodes = np.round(near.nodes * 2.0**32) * 2.0**-42  # about 1 mm, on the grid of doubles near 1024: the shift is exact
    far = Mesh(**{**near.__dict__, "nodes": near.nodes + 1024.0, "meta": {}})
    assert np.array_equal(far.nodes - 1024.0, near.nodes)
    a, b = q.raw_measures(near, subdivide=1), q.raw_measures(far, subdivide=1)
    for k in ("bmin", "bmax", "bcorner", "volume"):
        assert np.abs(a[k] - b[k]).max() <= 1e-15 * np.abs(a[k]).max(), k


def test_a_positive_jacobian_below_the_tolerance_fails_as_flat_not_as_inverted():
    m = one_element(_straight([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 2.0**-44]]))
    assert min(_corner_dets_exact(m.nodes)) == Fraction(2.0**-44)  # positive everywhere: the element is straight
    gate = q.quality_checks(m)[0]
    assert gate.status == "fail" and gate.value > 0
    assert "0 inverted or singular, 1 flat" in gate.message and "1e-12" in gate.message
    assert q.mesh_quality(m).worst[0].reasons[0] == "jacobian zero to within the tolerance"


def test_a_corner_minimum_does_not_make_the_bound_exact():
    """det J = 1/4 + (x - y)^2 is smallest at corner 0, yet the coefficient of corners 0, 1, 2 is -1/12."""
    x, y, z = _straight([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]).T
    w = x - y
    X = np.column_stack([w, y / 2 - w * z, w * y + z / 2])
    assert np.allclose(det_samples(X, _DN_LATTICE), 0.25 + (_LATTICE[:, 0] - _LATTICE[:, 1]) ** 2, atol=1e-14)
    assert bound(X) == pytest.approx(-1 / 12, abs=1e-15)
    assert q.element_measures(one_element(X))["jacobian_state"][0] == q.STATE_VALID  # refinement settles it


def test_a_valid_curved_element_with_inverted_corners_is_scaled_by_the_reference():
    x, y, z = _straight([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]).T
    X = np.column_stack([x - (x - y) ** 2, y - (x - y) ** 2, z])
    m = one_element(X)
    assert np.allclose(det_samples(X, _DN_LATTICE), 1.0, atol=1e-13)
    assert m.corner_volumes()[0] == pytest.approx(-1 / 6)
    rmin, rmax = q.jacobian_bounds(m)
    assert rmin[0] > 0 and rmax[0] == pytest.approx(rmin[0], rel=1e-13)
    gate = q.quality_checks(m)[0]
    assert gate.status == "pass" and "regular element" in gate.message and "straight-sided" not in gate.message


def test_curved_scaled_jacobian_can_fall_below_minus_one():
    X = _straight([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    X[4] = [-0.5, 0, 0]
    value = q.scaled_jacobian(one_element(X), curved=True)[0]
    assert value == pytest.approx(-3 * np.sqrt(2) / 4, abs=1e-14) and value >= -np.sqrt(2)


def test_every_count_of_poor_elements_agrees():
    m, _, _ = _box_with_bad_elements()
    mq = q.mesh_quality(m)
    fraction = next(c for c in mq.checks if c.name == "mesh.poor_fraction")
    assert mq.n_poor == 2 == sum(b.n_poor for b in mq.bodies)  # the inverted and the flat element
    assert fraction.value == pytest.approx(mq.n_poor / mq.n_tets, rel=1e-15) and fraction.message.startswith("2 of ")


def test_report_and_gate_name_the_same_worst_elements():
    """The report's checks used to list the first bad elements in body order instead of the worst ones."""
    m = curved_box((4, 4, 4), amp=0.12)
    m.tet_body = np.where(m.nodes[m.tets[:, :4]].mean(axis=1)[:, 0] < 0.5, 2, 1).astype(np.int32)
    th = q.QualityThresholds(min_scaled_jacobian=0.99)
    report = {c.name: c.message for c in q.mesh_quality(m, thresholds=th).checks}
    assert report == {c.name: c.message for c in q.quality_checks(m, thresholds=th)}
    worst = int(np.argmin(q.element_measures(m)["scaled_jacobian_curved"]))
    assert f"elements {worst} at" in report["mesh.scaled_jacobian_min"]


# ------------------------------------------------------------------------------- shape measures


def test_regular_and_corner_tetrahedra_match_closed_forms():
    rm = one_element(REGULAR10)
    assert q.scaled_jacobian(rm)[0] == pytest.approx(1.0, abs=1e-14)
    assert q.aspect_ratio(rm)[0] == pytest.approx(1.0, abs=1e-14)
    dmin, dmax = q.dihedral_angles(rm)
    assert dmin[0] == pytest.approx(np.degrees(np.arccos(1 / 3)), abs=1e-12)
    assert dmax[0] == pytest.approx(np.degrees(np.arccos(1 / 3)), abs=1e-12)
    assert np.allclose(q.edge_lengths(rm), 1.0, atol=1e-15)
    assert np.abs(q.curvature_deviation(rm)).max() < 1e-15

    C = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    cm = one_element(np.vstack([C, [(C[a] + C[b]) / 2 for a, b in TET_EDGES]]))
    assert q.scaled_jacobian(cm)[0] == pytest.approx(np.sqrt(2) / 2, abs=1e-14)
    # three right angles at the axes edges, arccos(1/sqrt 3) = 54.7356 deg at the oblique ones
    dmin, dmax = q.dihedral_angles(cm)
    assert dmin[0] == pytest.approx(np.degrees(np.arccos(1 / np.sqrt(3))), abs=1e-12)
    assert dmax[0] == pytest.approx(90.0, abs=1e-12)
    # aspect ratio hmax / (2 sqrt 6 r_in), r_in = 3V/S = (1/2) / (3/2 + sqrt3/2)
    r_in = 0.5 / (1.5 + np.sqrt(3) / 2)
    assert q.aspect_ratio(cm)[0] == pytest.approx(np.sqrt(2) / (2 * np.sqrt(6) * r_in), rel=1e-14)


def test_curvature_deviation_is_offset_over_chord():
    X = REGULAR10.copy()
    X[9] += np.array([0.0, 0.0, 0.07])  # edge 2-3 has length 1
    dev = q.curvature_deviation(one_element(X))[0]
    assert dev[5] == pytest.approx(0.07, abs=1e-15) and np.abs(dev[:5]).max() < 1e-15
    assert q.element_measures(one_element(X))["curvature_deviation"][0] == pytest.approx(0.07, abs=1e-15)


def test_measures_agree_with_vtk_on_straight_elements():
    vtk = pytest.importorskip("vtkmodules.vtkFiltersVerdict")
    m = box_mesh((1.0, 2.0, 0.5), (3, 4, 2))
    rng = np.random.default_rng(3)
    m.nodes[:] += 0.03 * rng.standard_normal(m.nodes.shape)  # distort, then straighten the mid-edge nodes
    m.nodes[m.tets[:, 4:]] = 0.5 * (m.nodes[m.tets[:, TET_EDGES[:, 0]]] + m.nodes[m.tets[:, TET_EDGES[:, 1]]])
    sj = q.scaled_jacobian(m)
    assert np.abs(q.verdict_scaled_jacobian(m) - sj).max() < 1e-12
    assert np.abs(q.verdict_scaled_jacobian(m, linear=True) - sj).max() < 1e-12
    assert np.abs(q.scaled_jacobian(m, curved=True) - sj).max() < 1e-12  # straight: the bound is exact
    # aspect ratio and minimum dihedral angle through VTK's linear tetrahedron path
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkUnstructuredGrid

    g = vtkUnstructuredGrid()
    p = vtkPoints()
    p.SetData(numpy_to_vtk(m.nodes, deep=True))
    g.SetPoints(p)
    cells = vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 4 * m.n_tets + 1, 4, dtype=np.int64), deep=True),
                  numpy_to_vtkIdTypeArray(m.tets[:, :4].astype(np.int64).ravel().copy(), deep=True))
    g.SetCells(10, cells)

    def vq(setter: str) -> np.ndarray:
        f = vtk.vtkMeshQuality()
        getattr(f, setter)()
        f.SetInputData(g)
        f.Update()
        return vtk_to_numpy(f.GetOutput().GetCellData().GetArray("Quality"))

    assert np.abs(vq("SetTetQualityMeasureToAspectRatio") - q.aspect_ratio(m)).max() < 1e-12
    # Verdict's "minimum dihedral angle" compares face normals of mixed orientation (abc and acd
    # point in, abd and bcd out), so at edges 0-2 and 1-3 it takes 180 deg minus the dihedral angle.
    c = m.nodes[m.tets[:, :4]]
    e = {k: c[:, int(k[1])] - c[:, int(k[0])] for k in ("01", "03", "12", "23")}
    nabc, nabd = np.cross(e["01"], e["12"]), np.cross(e["01"], e["03"])
    nacd, nbcd = np.cross(e["03"], e["23"]), np.cross(e["12"], e["23"])

    def ang(u, v):
        return np.degrees(np.arccos(np.einsum("ij,ij->i", u, v) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)))

    verdict_min = np.min([ang(nabc, nabd), ang(nabc, nacd), ang(nabc, nbcd), ang(nabd, nacd), ang(nabd, nbcd), ang(nacd, nbcd)], axis=0)
    assert np.abs(vq("SetTetQualityMeasureToMinAngle") - verdict_min).max() < 1e-10
    # ours is the true interior dihedral angle: check it against VTK's angles taken the right way round
    d = np.stack([ang(nabc, nabd), 180 - ang(nabc, nacd), ang(nabc, nbcd), ang(nabd, nacd), 180 - ang(nabd, nbcd), ang(nacd, nbcd)])
    dmin, dmax = q.dihedral_angles(m)
    assert np.abs(d.min(axis=0) - dmin).max() < 1e-10 and np.abs(d.max(axis=0) - dmax).max() < 1e-10
    assert (verdict_min - dmin).max() > 1.0  # the two disagree on this distorted mesh


def test_vtk_tet10_scaled_jacobian_samples_nodes_and_never_undercuts_the_bound():
    pytest.importorskip("vtkmodules.vtkFiltersVerdict")
    m = curved_box(amp=0.12)
    m.nodes[m.tets[:, 4:].ravel()] += 0.02 * np.random.default_rng(5).standard_normal((m.tets[:, 4:].size, 3))
    v = q.verdict_scaled_jacobian(m)
    ours = q.scaled_jacobian(m, curved=True)
    assert (v >= ours - 1e-12).all()
    # VTK's TET10 value is sqrt(2) * (min of det J over the ten nodes) / corner normaliser
    X = m.nodes[m.tets]
    dmin = np.stack([det_samples(Xe, tet10_grad(np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, 0, 0), (.5, .5, 0), (0, .5, 0),
                                                           (0, 0, .5), (.5, 0, .5), (0, .5, .5)]))) for Xe in X]).min(axis=1)
    # ... with edge lengths taken along the two half-segments through each mid-edge node
    half = np.linalg.norm(X[:, 4:] - X[:, TET_EDGES[:, 0]], axis=2) + np.linalg.norm(X[:, TET_EDGES[:, 1]] - X[:, 4:], axis=2)
    maxprod = half[:, [(0, 2, 3), (0, 1, 4), (1, 2, 5), (3, 4, 5)]].prod(axis=2).max(axis=1)
    emulated = np.sqrt(2) * dmin / np.maximum(maxprod, np.abs(dmin))
    assert np.abs(v - emulated).max() < 1e-12
    assert (v - ours).max() > 1e-3  # curved elements: VTK's sampled value sits above the certified bound


# --------------------------------------------------------------------------- report and the gate


def test_mesh_quality_report_is_complete_json_safe_and_deterministic():
    m = curved_box((4, 4, 4))
    m.tet_body = np.where(m.nodes[m.tets[:, :4]].mean(axis=1)[:, 0] < 0.5, 1, 2).astype(np.int32)
    mq = q.mesh_quality(m)
    assert mq.n_tets == m.n_tets and mq.n_bodies == 2 and mq.n_faces == 6 and mq.n_invalid == 0
    assert mq.volume == pytest.approx(sum(b.volume for b in mq.bodies), rel=1e-13)
    # the map keeps the box's faces planar at x, y, z in {0, 1} except for the in-plane motion: volume stays near 1
    assert mq.volume == pytest.approx(1.0, abs=0.02)
    assert len(mq.worst) == q.WORST_COUNT
    sj = [w.scaled_jacobian_curved for w in mq.worst]
    assert sj == sorted(sj)
    assert set(mq.measures) >= {"jacobian_ratio_min", "scaled_jacobian", "aspect_ratio", "dihedral_min_deg", "edge_length", "curvature_deviation"}
    for s in mq.measures.values():
        assert sum(s.hist_counts) + s.n_below + s.n_above == s.n
    assert mq.measures["edge_length"].n == len(np.unique(m.tets[:, 4:]))  # each mesh edge once
    assert sum(f.area for f in mq.faces) == pytest.approx(6.0, rel=0.05)
    text = mq.model_dump_json()
    json.loads(text)  # strict JSON: no NaN or Infinity
    assert "NaN" not in text and "Infinity" not in text
    again = q.mesh_quality(m)
    assert again.model_dump(exclude={"timings"}) == mq.model_dump(exclude={"timings"})


def test_checks_warn_on_limits_and_follow_thresholds():
    m = curved_box(amp=0.12)
    checks = {c.name: c for c in q.quality_checks(m)}
    assert checks["mesh.jacobian"].status == "pass"
    assert {c.status for c in checks.values()} <= {"pass", "warn"}
    dev = q.element_measures(m)["curvature_deviation"].max()  # about 0.04 for this map
    assert checks["mesh.curvature_deviation_max"].status == "pass" and checks["mesh.curvature_deviation_max"].value == dev
    tight = q.QualityThresholds(max_curvature_deviation=0.5 * dev)
    assert {c.name: c for c in q.quality_checks(m, thresholds=tight)}["mesh.curvature_deviation_max"].status == "warn"
    strict = q.QualityThresholds(min_scaled_jacobian=0.99)
    c = {c.name: c for c in q.quality_checks(m, thresholds=strict)}["mesh.scaled_jacobian_min"]
    assert c.status == "warn" and c.limit == 0.99 and "elements" in c.message
    empty = Mesh(nodes=np.zeros((0, 3)), tets=np.zeros((0, 10)), tet_body=[], tris=np.zeros((0, 6)), tri_face=[], tri_tet=[], tri_local=[])
    assert [c.status for c in q.quality_checks(empty)] == ["fail"]
    assert q.mesh_quality(empty).n_tets == 0


def test_threads_give_identical_results():
    m = curved_box((6, 6, 6))
    a = q.raw_measures(m, threads=1)
    b = q.raw_measures(m, threads=4)
    for k in q.RAW_KEYS:
        assert np.array_equal(a[k], b[k])


def test_bad_inputs_are_rejected():
    m = box_mesh()
    with pytest.raises(InputError):
        q.jacobian_bounds(m, backend="tpu")  # type: ignore[arg-type]
    with pytest.raises(InputError):
        q.jacobian_bounds(m, subdivide=4)
    bad = box_mesh()
    bad.tets[0, 0] = bad.n_nodes + 5
    with pytest.raises(MeshError):
        q.mesh_quality(bad)


# ------------------------------------------------------------------------------------- one mid node per edge
def _with_tets(mesh, tets, nodes=None):
    from dataclasses import replace

    return replace(mesh, tets=tets, nodes=mesh.nodes if nodes is None else nodes)


def test_every_edge_has_one_mid_node_of_its_own():
    """Two elements with different mid nodes on a common edge: each one is sound, and the mesh is torn there."""
    mesh = box_mesh(divisions=(2, 2, 2))
    assert not [c for c in q.quality_checks(mesh) if c.name == "mesh.mid_nodes"]
    shared = next(k for k in range(4, 10) if (mesh.tets[1:] == mesh.tets[0, k]).any())
    torn = mesh.tets.copy()
    torn[0, shared] = mesh.n_nodes
    twin = _with_tets(mesh, torn, np.vstack([mesh.nodes, mesh.nodes[mesh.tets[0, shared]]]))
    found = [c for c in q.quality_checks(twin) if c.status == "fail"]
    assert [c.name for c in found] == ["mesh.mid_nodes"] and "more than one" in found[0].message  # nothing else sees it
    reused = mesh.tets.copy()
    reused[0, 4] = reused[0, 5]  # one node as the middle of two edges
    assert "mesh.mid_nodes" in [c.name for c in q.quality_checks(_with_tets(mesh, reused)) if c.status == "fail"]
