"""Lumped mass, the stable-step estimate and the node-to-element list (CPU only)."""

import dataclasses

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from explicit_cases import material, regular_tet_mesh, skfem_matrices, wave_speeds

from fea.core.errors import InputError, MeshError
from fea.core.testing import box_mesh
from fea.explicit import lumped_mass, stable_time_step
from fea.explicit import setup as S
from fea.fem.elemgeom import tet_jacobian_det
from fea.fem.shape import tet10_shape, tet_rule_degree

MAT = {1: material()}

#: The Schatten-16 bound may sit this far above the exact element frequency (measured: 1.9 %).
BOUND_SLACK = 1.03
#: The step estimate the kernels re-evaluate every step, over the exact step of a deformed element (measured: 0.89 to 1.04;
#: the default safety factor of 0.9 covers the top). The trace-based estimate it replaced reached 1.35.
STEP_ESTIMATE_RANGE = (0.85, 1.06)
TRACE_ESTIMATE_WORST = 1.2


def warped(mesh, scale=0.012, seed=0):
    """Move every node (corners and mid-edge nodes) by a random offset: curved, uneven elements."""
    size = np.ptp(mesh.nodes, axis=0).max() / 4
    mesh.nodes[:] += np.random.default_rng(seed).normal(scale=scale * size, size=mesh.nodes.shape)
    mesh.validate()
    return mesh


def test_hrz_mass_is_positive_and_sums_to_the_body_mass():
    mesh = box_mesh((0.2, 0.1, 0.05), (4, 2, 2))
    m_elem = S.hrz_element_mass(mesh, S.element_density(mesh, MAT))
    assert m_elem.min() > 0.0
    vol = mesh.corner_volumes()
    np.testing.assert_allclose(m_elem[:, :4] / (7800.0 * vol[:, None]), 1.0 / 36.0, rtol=1e-12)
    np.testing.assert_allclose(m_elem[:, 4:] / (7800.0 * vol[:, None]), 4.0 / 27.0, rtol=1e-12)
    m = lumped_mass(mesh, MAT)
    assert m.shape == (mesh.n_nodes,) and m.min() > 0.0
    assert m.sum() == pytest.approx(7800.0 * 0.2 * 0.1 * 0.05, rel=1e-12)


def test_row_sum_lumping_would_give_negative_corner_masses():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    points, weights = tet_rule_degree(4)
    wdet, _ = tet_jacobian_det(mesh.nodes, mesh.tets, points, weights)
    row_sum = wdet @ tet10_shape(points)  # integral of N_a: the row sum of the consistent mass for unit density
    vol = wdet.sum(axis=1)
    np.testing.assert_allclose(row_sum[:, :4] / vol[:, None], -1.0 / 20.0, atol=1e-12)
    np.testing.assert_allclose(row_sum[:, 4:] / vol[:, None], 1.0 / 5.0, atol=1e-12)


def test_curved_elements_keep_positive_masses_and_the_total():
    mesh = warped(box_mesh((0.1, 0.1, 0.1), (3, 3, 3)))
    m_elem = S.hrz_element_mass(mesh, S.element_density(mesh, MAT))
    assert m_elem.min() > 0.0
    points, weights = tet_rule_degree(6)
    wdet, _ = tet_jacobian_det(mesh.nodes, mesh.tets, points, weights)
    np.testing.assert_allclose(m_elem.sum(axis=1), 7800.0 * wdet.sum(axis=1), rtol=1e-12)


@pytest.mark.parametrize("curved", [False, True])
def test_frequency_bound_is_above_and_close_to_the_exact_element_value(curved):
    mesh = box_mesh((0.1, 0.1, 0.1), (3, 3, 3))
    if curved:
        warped(mesh)
    jinv_t, wdet = S.reference_geometry(mesh)
    m_elem = S.hrz_element_mass(mesh, S.element_density(mesh, MAT))
    lam, mu = S.lame_per_element(mesh, MAT)
    bound, trace = S.element_frequency_bounds(jinv_t, wdet, m_elem, lam, mu)
    exact, _ = S.element_frequency_bounds(jinv_t, wdet, m_elem, lam, mu, exact=True)
    ratio = np.sqrt(bound / exact)
    assert ratio.min() >= 1.0 - 1e-12
    assert ratio.max() <= BOUND_SLACK
    assert (trace >= exact * (1 - 1e-12)).all()  # the trace bound is looser but still a bound


def true_limit(mesh, mat):
    """2 / omega_max of the assembled model: scikit-fem stiffness against the HRZ lumped mass."""
    stiff, _ = skfem_matrices(mesh, mat)
    d = sp.diags(1.0 / np.sqrt(np.repeat(lumped_mass(mesh, {1: mat}), 3)))
    lam_max = spla.eigsh(d @ stiff @ d, k=1, which="LA", return_eigenvectors=False, tol=1e-10)[0]
    return 2.0 / np.sqrt(lam_max)


def test_element_estimate_is_below_the_true_limit_of_the_mesh():
    n = 3
    mesh = box_mesh((0.3, 0.3, 0.3), (n, n, n))
    cd, _ = wave_speeds(MAT[1])
    h = 0.3 / n
    limit = true_limit(mesh, MAT[1])
    estimate = stable_time_step(mesh, MAT)
    assert limit * cd / h == pytest.approx(0.265, abs=0.003)  # cube edge h, six Kuhn tetrahedra per cube
    assert 0.80 < estimate / limit < 0.90  # measured 0.859: safe, and not wastefully so
    assert stable_time_step(mesh, MAT, exact_elements=True) / limit < 1.0


def test_regular_tetrahedron_stable_step_factor():
    # exact element eigenproblem, nu = 0.3, HRZ mass: dt = 0.261 h / c_d (h = edge length); the analytic builder found the same
    mat = material(E=1.0, nu=0.3, rho=1.0)
    cd, _ = wave_speeds(mat)
    dt = stable_time_step(regular_tet_mesh(1.0), {1: mat}, exact_elements=True)
    assert dt * cd == pytest.approx(0.261, abs=0.002)


def test_lumping_slows_short_waves():
    """Axial modes of a laterally held bar: the exact frequencies are k pi c_d / L."""
    mat = material(E=1.0, nu=0.3, rho=1.0)
    length, cells = 1.0, 20
    mesh = box_mesh((length, length / cells, length / cells), (cells, 1, 1))
    stiff, mass = skfem_matrices(mesh, mat)
    free = np.arange(0, mesh.n_dof, 3)
    kx = stiff[free][:, free]
    lumped = sp.diags(lumped_mass(mesh, {1: mat}))
    cd, _ = wave_speeds(mat)
    exact = np.arange(1, 9) * np.pi * cd / length

    def modes(m):
        w2 = spla.eigsh(kx, k=9, M=m, sigma=-0.01, which="LM", return_eigenvectors=False)
        return np.sqrt(np.sort(w2)[1:])

    ratio_consistent = modes(mass[free][:, free].tocsc()) / exact
    ratio_lumped = modes(lumped.tocsc()) / exact
    np.testing.assert_allclose(ratio_consistent, 1.0, atol=1e-3)  # consistent mass: no visible dispersion here
    assert ratio_lumped[0] == pytest.approx(0.9991, abs=5e-4)  # 40 cells per wavelength
    assert ratio_lumped[3] == pytest.approx(0.986, abs=2e-3)  # 10 cells per wavelength: 1.4 % slow
    assert ratio_lumped[7] == pytest.approx(0.951, abs=3e-3)  # 5 cells per wavelength: 4.9 % slow
    assert (np.diff(ratio_lumped) < 0).all()


def test_adjacency_reproduces_a_scatter_add():
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    offset, slot = S.node_adjacency(mesh.tets, mesh.n_nodes)
    values = np.random.default_rng(1).random(mesh.tets.size)
    expect = np.zeros(mesh.n_nodes)
    np.add.at(expect, mesh.tets.reshape(-1), values)
    got = np.add.reduceat(values[slot], offset[:-1])
    np.testing.assert_allclose(got, expect, rtol=1e-13)
    assert (np.diff(offset) > 0).all() and offset[-1] == mesh.tets.size


def test_mass_scaling_reaches_the_target_step_and_reports_the_added_mass():
    mesh = box_mesh((0.1, 0.1, 0.1), (3, 3, 3))
    mesh.nodes[mesh.nodes[:, 0] > 0.05, 0] = 0.05 + 0.2 * (mesh.nodes[mesh.nodes[:, 0] > 0.05, 0] - 0.05)  # squash one side
    base = S.build_reference(mesh, MAT)
    dt_base = 2.0 / np.sqrt(base.omega2.max())
    target = 2.0 * dt_base
    scaled = S.build_reference(mesh, MAT, mass_scaling_dt=target)
    assert 2.0 / np.sqrt(scaled.omega2.max()) == pytest.approx(target, rel=1e-12)
    assert scaled.scaled_elements > 0 and scaled.mass_added > 0.0
    assert scaled.mass_node.sum() == pytest.approx(base.mass_node.sum() + scaled.mass_added, rel=1e-12)
    assert base.mass_added == 0.0 and base.scaled_elements == 0


def test_missing_material_is_reported():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    with pytest.raises(InputError):
        lumped_mass(mesh, {2: material()})


def test_geometry_that_is_not_finite_or_is_inside_out_is_refused():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    for bad in (np.nan, np.inf):
        broken = dataclasses.replace(mesh, nodes=mesh.nodes.copy())
        broken.nodes[0, 0] = bad  # a comparison with NaN is false, so "determinant <= 0" alone lets it through
        with pytest.raises(MeshError) as info:
            S.reference_geometry(broken)
        assert info.value.code == "nonfinite_geometry" and "not finite" in info.value.message and "NaN" in info.value.hint
        with pytest.raises(MeshError):
            stable_time_step(broken, MAT)
    mirrored = dataclasses.replace(mesh, nodes=mesh.nodes * np.array([-1.0, 1.0, 1.0]))
    with pytest.raises(MeshError) as info:
        S.reference_geometry(mirrored)
    assert info.value.code == "inverted_elements" and str(mesh.n_tets) in info.value.message
    jinv_t, wdet = S.reference_geometry(mesh)
    assert np.isfinite(jinv_t).all() and wdet.sum() == pytest.approx(1.0, rel=1e-12)


def test_largest_eigenvalue_closed_form_matches_lapack():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(300, 3, 3))
    a = a + a.transpose(0, 2, 1)
    a[0], a[1], a[2], a[3] = 2.5 * np.eye(3), np.diag([3.0, 3.0, 1.0]), np.diag([1.0, 3.0, 3.0]), 0.0
    np.testing.assert_allclose(S._largest_eigenvalue(a), np.linalg.eigvalsh(a)[:, -1], rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize("nu", [0.0, 0.3, 0.45])
def test_step_estimate_follows_elements_that_are_flattened_sheared_or_drawn_out(nu):
    mat = {1: material(nu=nu)}
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    ref = S.build_reference(mesh, mat)
    lam, mu = S.lame_per_element(mesh, mat)
    np.testing.assert_allclose(S.gradient_moment(ref.jinv_t, ref.wdet, ref.mass_elem, lam, mu)[0], ref.moment_ref, rtol=1e-12)
    tilt, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    shapes = {
        "flattened to a tenth": np.diag([1.0, 1.0, 0.1]),
        "flattened at constant volume": np.diag([np.sqrt(10.0), np.sqrt(10.0), 0.1]),
        "flattened along a tilted axis": tilt @ np.diag([1.0, 1.0, 0.1]) @ tilt.T,
        "drawn out to a needle": np.diag([0.1, 0.1, 1.0]),
        "sheared": np.array([[1.0, 3.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        "halved": np.diag([1.0, 0.5, 1.0]),
    }
    worst_trace = 0.0
    for name, f in shapes.items():
        current = np.einsum("ij,eqjk->eqik", np.linalg.inv(f).T, ref.jinv_t)  # gradients in the deformed shape: F^-T grad_X N
        exact, trace = S.element_frequency_bounds(current, ref.wdet, ref.mass_elem, lam, mu, exact=True)
        moment, _ = S.gradient_moment(current, ref.wdet, ref.mass_elem, lam, mu)
        ratio = np.sqrt(exact / (ref.omega2 / ref.moment_ref * moment))  # estimated stable step over the true one
        assert STEP_ESTIMATE_RANGE[0] < ratio.min() and ratio.max() < STEP_ESTIMATE_RANGE[1], name
        worst_trace = max(worst_trace, float(np.sqrt(exact / (ref.omega2 / ref.trace_ref * trace)).max()))
        # what the kernel does with the stored sums: F^-T A F^-1 at each point is the moment of the current gradients
        sums = np.zeros((mesh.n_tets, 4, 3, 3))
        sums[:, :, S.MOMENT_ROWS, S.MOMENT_COLS] = ref.moment_q
        sums[:, :, S.MOMENT_COLS, S.MOMENT_ROWS] = ref.moment_q
        finv = np.linalg.inv(f)
        pushed = (lam + 2.0 * mu)[:, None, None] * np.einsum("eq,eqij->eij", ref.wdet, finv.T @ sums @ finv)
        np.testing.assert_allclose(np.linalg.eigvalsh(pushed)[:, -1], moment, rtol=1e-10)
    assert worst_trace > TRACE_ESTIMATE_WORST  # why the trace was replaced: it let a flattened element take too large a step
