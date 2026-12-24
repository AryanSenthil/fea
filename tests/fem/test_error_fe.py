"""Recovery and error estimation on real finite element solutions.

The solver here is a small independent TET10 linear-elastic code (dense element matrices, SciPy sparse
solve), so these tests need nobody else's engine.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fea.core.materials import Material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.results import von_mises
from fea.core.testing import box_mesh
from fea.fem import error, recovery
from fea.fem.elemgeom import tet_geometry
from fea.fem.shape import tet10_shape, tet_rule, tet_rule_degree

E, NU = 210e9, 0.3
LAM, MU = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
MATERIALS = {1: Material(name="test steel", youngs_modulus=E, poisson_ratio=NU, density=7850.0)}

#: Suggested band for the effectivity index (estimated over true energy-norm error) from the build plan.
EFFECTIVITY_BAND = (0.7, 1.5)


# --------------------------------------------------------------------------- a small reference solver
def stiffness(mesh: Mesh) -> sp.csr_matrix:
    points, weights = tet_rule(4)
    grad, wdet, _ = tet_geometry(mesh.nodes, mesh.tets, points, weights)
    a = np.einsum("eq,eqai,eqbj->eaibj", wdet, grad, grad, optimize=True)
    s = np.einsum("eq,eqak,eqbk->eab", wdet, grad, grad, optimize=True)
    ke = LAM * a + MU * a.transpose(0, 1, 4, 3, 2) + MU * s[:, :, None, :, None] * np.eye(3)[None, None, :, None, :]
    dofs = (3 * mesh.tets[:, :, None] + np.arange(3)).reshape(mesh.n_tets, 30)
    rows, cols = np.repeat(dofs, 30, axis=1).ravel(), np.tile(dofs, (1, 30)).ravel()
    return sp.coo_matrix((ke.reshape(-1), (rows, cols)), shape=(mesh.n_dof, mesh.n_dof)).tocsr()


def body_load(mesh: Mesh, body_force) -> np.ndarray:
    points, weights = tet_rule_degree(6)
    _, wdet, xq = tet_geometry(mesh.nodes, mesh.tets, points, weights)
    force = body_force(xq.reshape(-1, 3)).reshape(xq.shape)
    element = np.einsum("eq,qa,eqi->eai", wdet, tet10_shape(points), force)
    out = np.zeros((mesh.n_nodes, 3))
    np.add.at(out, mesh.tets, element)
    return out.ravel()


def solve(mesh: Mesh, load: np.ndarray, fixed: list[tuple[np.ndarray, int, np.ndarray | float]]) -> np.ndarray:
    """Solve K u = f with prescribed values; ``fixed`` holds (nodes, component, value)."""
    k = stiffness(mesh)
    u = np.zeros(mesh.n_dof)
    is_fixed = np.zeros(mesh.n_dof, dtype=bool)
    for nodes, component, value in fixed:
        u[3 * nodes + component] = value
        is_fixed[3 * nodes + component] = True
    free = np.flatnonzero(~is_fixed)
    rhs = load[free] - k[free][:, np.flatnonzero(is_fixed)] @ u[is_fixed]
    u[free] = spla.spsolve(k[free][:, free].tocsc(), rhs)
    return u.reshape(-1, 3)


# --------------------------------------------------------------------------- manufactured smooth solution
@cache
def manufactured():
    """A smooth displacement field on the unit cube with its exact stress and body force."""
    sm = pytest.importorskip("sympy")
    x, y, z = sm.symbols("x y z")
    u = sm.Matrix([
        1e-3 * sm.sin(sm.pi * x) * sm.cos(sm.pi * y / 2) * (1 + z**2),
        1e-3 * sm.cos(sm.pi * x / 2) * sm.sin(sm.pi * y) * sm.exp(z / 2),
        1e-3 * sm.sin(sm.pi * (x + y) / 2) * sm.sin(sm.pi * z),
    ])
    grad = u.jacobian((x, y, z))
    strain = (grad + grad.T) / 2
    stress = LAM * strain.trace() * sm.eye(3) + 2 * MU * strain
    force = -sm.Matrix([sum(sm.diff(stress[i, j], (x, y, z)[j]) for j in range(3)) for i in range(3)])
    order = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))

    def numeric(expressions):
        fn = sm.lambdify((x, y, z), list(expressions), "numpy")
        return lambda p: np.column_stack([np.broadcast_to(v, (len(p),)) for v in fn(p[:, 0], p[:, 1], p[:, 2])])

    return numeric(u), numeric([stress[i, j] for i, j in order]), numeric(force)


@cache
def manufactured_run(n: int):
    """Solve the manufactured problem on an n x n x n box; return mesh, u, and the true energy-norm error."""
    u_exact, stress_exact, force = manufactured()
    mesh = box_mesh((1.0, 1.0, 1.0), (n, n, n))
    boundary = np.unique(mesh.tris)
    u = solve(mesh, body_load(mesh, force), [(boundary, c, u_exact(mesh.nodes[boundary])[:, c]) for c in range(3)])

    points, weights = tet_rule_degree(6)
    _, stress_h = recovery.strain_stress_ip(mesh, MATERIALS, u, rule_points=len(weights))
    _, wdet, xq = tet_geometry(mesh.nodes, mesh.tets, points, weights)
    exact = stress_exact(xq.reshape(-1, 3)).reshape(stress_h.shape)

    def form(s):
        normal, shear = s[..., :3], s[..., 3:]
        return ((1 + NU) * ((normal**2).sum(-1) + 2 * (shear**2).sum(-1)) - NU * normal.sum(-1) ** 2) / E

    true_sq = (wdet * form(exact - stress_h)).sum(axis=1)  # per element
    exact_sq = (wdet * form(exact)).sum()
    return mesh, u, true_sq, exact_sq


def test_true_error_converges_with_second_order_and_zz_tracks_it():
    """Effectivity = estimated / true energy-norm error. Patch recovery must sit in the suggested band."""
    true, patch, plain = [], [], []
    for n in (2, 4, 8):
        mesh, u, true_sq, exact_sq = manufactured_run(n)
        _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u)
        true.append(np.sqrt(true_sq.sum()))
        with_patch = error.zz_estimate(mesh, MATERIALS, stress_ip)
        with_average = error.zz_estimate(mesh, MATERIALS, stress_ip, recovery.extrapolate_to_nodes(mesh, stress_ip))
        patch.append(with_patch.error_norm / true[-1])
        plain.append(with_average.error_norm / true[-1])
        # the estimated relative error is close to the true one
        assert with_patch.relative_error == pytest.approx(true[-1] / np.sqrt(exact_sq), rel=0.2)

    rates = np.log2(np.array(true[:-1]) / np.array(true[1:]))
    assert 1.8 < rates[0] < 2.1 and 1.9 < rates[1] < 2.1, rates  # measured 1.90, 1.96

    assert all(EFFECTIVITY_BAND[0] <= t <= EFFECTIVITY_BAND[1] for t in patch), patch  # measured 1.05, 0.97, 0.96
    assert abs(patch[-1] - 1.0) < 0.1
    # the plain nodal average as recovered stress under-estimates, and gets worse with refinement
    assert all(0.4 < t < 0.8 for t in plain), plain  # measured 0.73, 0.63, 0.55
    assert plain[0] > plain[1] > plain[2]


def test_local_effectivity_of_patch_recovery():
    mesh, u, true_sq, _ = manufactured_run(8)
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u)
    estimate = error.zz_estimate(mesh, MATERIALS, stress_ip)
    local = estimate.element_error / np.sqrt(true_sq)
    low, mid, high = np.percentile(local, [5, 50, 95])
    assert 0.6 < low and 0.9 < mid < 1.1 and high < 1.3, (low, mid, high)  # measured 0.79, 0.97, 1.09


def test_patch_recovery_gives_better_nodal_stress_inside_the_body():
    _, stress_exact, _ = manufactured()
    mesh, u, _, _ = manufactured_run(8)
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u)
    exact = stress_exact(mesh.nodes)
    inside = np.setdiff1d(np.arange(mesh.n_nodes), np.unique(mesh.tris))
    scale = np.abs(exact).max()
    average = np.abs(recovery.extrapolate_to_nodes(mesh, stress_ip) - exact)[inside].max() / scale
    patch = np.abs(recovery.patch_recover(mesh, stress_ip).node_average() - exact)[inside].max() / scale
    assert average < 0.03 and patch < 0.01 and patch < 0.5 * average, (average, patch)  # measured 1.5e-2, 4e-3


def test_refinement_indicator_predicts_the_next_mesh():
    """Ask for a quarter of the current error: the size factor is about one half, and halving h delivers it."""
    mesh, u, _, _ = manufactured_run(4)
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u)
    estimate = error.zz_estimate(mesh, MATERIALS, stress_ip)
    target = estimate.relative_error / 4.0
    factor = error.refinement_indicator(estimate, target)
    assert factor.shape == (mesh.n_tets,)
    assert 0.4 < np.median(factor) < 0.6
    # elements with more error get smaller sizes
    assert np.corrcoef(estimate.stress_error, factor)[0, 1] < -0.8

    fine_mesh, fine_u, fine_true_sq, exact_sq = manufactured_run(8)
    assert np.sqrt(fine_true_sq.sum() / exact_sq) == pytest.approx(target, rel=0.25)


def test_strain_energy_matches_an_independent_stiffness():
    rng = np.random.default_rng(5)
    mesh = box_mesh((1.0, 0.8, 0.6), (2, 2, 2))
    is_mid = np.zeros(mesh.n_nodes, dtype=bool)
    is_mid[mesh.tets[:, 4:]] = True
    is_mid[mesh.tris] = False
    mesh.nodes[is_mid] += 0.02 * rng.standard_normal((int(is_mid.sum()), 3))  # curved elements
    u = 1e-4 * rng.standard_normal((mesh.n_nodes, 3))
    expected = 0.5 * u.ravel() @ (stiffness(mesh) @ u.ravel())
    assert recovery.strain_energy(mesh, MATERIALS, u) == pytest.approx(expected, rel=1e-12)


# --------------------------------------------------------------------------- singular and smooth peaks
def l_shape(n: int) -> Mesh:
    base = box_mesh((2.0, 2.0, 0.5), (2 * n, 2 * n, 2))
    centroid = base.nodes[base.tets[:, :4]].mean(axis=1)
    keep = ~((centroid[:, 0] > 1.0) & (centroid[:, 1] > 1.0))
    used = np.unique(base.tets[keep])
    remap = np.full(base.n_nodes, -1)
    remap[used] = np.arange(len(used))
    tets = remap[base.tets[keep]]
    tris, tri_tet, tri_local = boundary_tris(tets)
    return Mesh(nodes=base.nodes[used], tets=tets, tet_body=base.tet_body[keep], tris=tris,
                tri_face=np.ones(len(tris), dtype=np.int32), tri_tet=tri_tet, tri_local=tri_local)


def on_plane(mesh: Mesh, axis: int, value: float) -> np.ndarray:
    return np.flatnonzero(np.isclose(mesh.nodes[:, axis], value))


def test_reentrant_corner_is_flagged_and_its_peak_keeps_growing():
    """An L-bracket pulled open: the stress at the sharp inner edge grows with every refinement."""
    peaks = []
    for n in (2, 4, 8):
        mesh = l_shape(n)
        fixed = [(on_plane(mesh, 1, 0.0), 1, 0.0), (on_plane(mesh, 0, 0.0), 0, 0.0), (on_plane(mesh, 2, 0.0), 2, 0.0),
                 (on_plane(mesh, 0, 2.0), 0, 1e-3)]
        u = solve(mesh, np.zeros(mesh.n_dof), fixed)
        stress, _ = recovery.nodal_stress(mesh, MATERIALS, u)
        found = error.singularity_suspects(mesh, stress)
        peaks.append(von_mises(stress).max())

        edge = np.isclose(mesh.nodes[:, 0], 1.0) & np.isclose(mesh.nodes[:, 1], 1.0)
        assert len(found.nodes) >= 3 and edge[found.nodes].all()
        assert (found.reason & error.REASON_REENTRANT_EDGE).all()
        assert found.peak_in_zone  # the governing stress is mesh-dependent
        assert np.linalg.norm(mesh.nodes[found.peak_node, :2] - 1.0) <= 1.0 / n + 1e-9  # within one element of the edge
    assert peaks[1] > 1.1 * peaks[0] and peaks[2] > 1.1 * peaks[1], peaks  # measured 1.33e8, 1.51e8, 1.77e8 Pa


@pytest.mark.parametrize("n", [4, 8])
def test_smooth_solution_has_no_suspects(n):
    mesh, u, _, _ = manufactured_run(n)
    stress, _ = recovery.nodal_stress(mesh, MATERIALS, u)
    found = error.singularity_suspects(mesh, stress)
    assert len(found.nodes) == 0 and not found.peak_in_zone


@pytest.mark.parametrize("case", ["point load", "point constraint"])
def test_point_load_and_point_constraint_are_flagged(case):
    mesh = box_mesh((1.0, 1.0, 0.5), (4, 4, 2))
    load = np.zeros((mesh.n_nodes, 3))
    fixed = [(on_plane(mesh, 0, 0.0), 0, 0.0), (on_plane(mesh, 1, 0.0), 1, 0.0)]
    if case == "point load":
        point = int(np.argmin(np.linalg.norm(mesh.nodes - [0.5, 0.5, 0.5], axis=1)))
        load[point, 2] = -1e5
        fixed.append((on_plane(mesh, 2, 0.0), 2, 0.0))
    else:
        point = int(np.argmin(np.linalg.norm(mesh.nodes - [0.5, 0.5, 0.0], axis=1)))
        fixed += [(np.array([point]), c, 0.0) for c in range(3)]
        fixed.append((on_plane(mesh, 2, 0.5), 2, 1e-4))
    u = solve(mesh, load.ravel(), fixed)
    stress, _ = recovery.nodal_stress(mesh, MATERIALS, u)
    found = error.singularity_suspects(mesh, stress)
    # the largest nodal value sits on the point or on a mid-edge node of an element that touches it
    assert np.linalg.norm(mesh.nodes[found.peak_node] - mesh.nodes[point]) <= 0.25 and found.peak_in_zone
    assert found.nodes[0] == point and found.reason[0] & error.REASON_STEEP
    assert found.growth[0] > 10.0  # measured 23 and 34; the threshold is 2
