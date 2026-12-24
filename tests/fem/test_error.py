"""Error estimation on fields with known answers (no solve needed): ZZ identities, size factors, suspects."""

from __future__ import annotations

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.materials import Material, get_material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.results import von_mises
from fea.core.testing import box_mesh
from fea.fem import error, recovery

E, NU = 210e9, 0.3
STEEL = Material(name="test steel", youngs_modulus=E, poisson_ratio=NU, density=7850.0)
MATERIALS = {1: STEEL}
GRAD = np.array([[1.0e-3, 2.0e-4, -3.0e-4], [5.0e-4, -2.0e-3, 1.0e-4], [0.0, 4.0e-4, 7.0e-4]])


def with_nodes(mesh: Mesh, nodes: np.ndarray) -> Mesh:
    out = Mesh(nodes=nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face, tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    out.validate()
    return out


def quadratic_displacement(points: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(11)
    hess = 1e-3 * rng.standard_normal((3, 3, 3))
    hess = 0.5 * (hess + hess.transpose(0, 2, 1))
    return points @ GRAD.T + 0.5 * np.einsum("ijk,nj,nk->ni", hess, points, points)


def l_shape(n: int, layers: int = 2) -> Mesh:
    """L-shaped prism: [0,2] x [0,2] x [0,0.5] without the block x > 1, y > 1. Re-entrant edge at x = y = 1."""
    base = box_mesh((2.0, 2.0, 0.5), (2 * n, 2 * n, layers))
    centroid = base.nodes[base.tets[:, :4]].mean(axis=1)
    keep = ~((centroid[:, 0] > 1.0) & (centroid[:, 1] > 1.0))
    used = np.unique(base.tets[keep])
    remap = np.full(base.n_nodes, -1)
    remap[used] = np.arange(len(used))
    tets = remap[base.tets[keep]]
    tris, tri_tet, tri_local = boundary_tris(tets)
    mesh = Mesh(nodes=base.nodes[used], tets=tets, tet_body=base.tet_body[keep], tris=tris,
                tri_face=np.ones(len(tris), dtype=np.int32), tri_tet=tri_tet, tri_local=tri_local)
    mesh.validate()
    return mesh


# --------------------------------------------------------------------------- Zienkiewicz-Zhu
def test_zz_is_zero_when_the_stress_is_linear():
    """Quadratic displacement on straight elements: the element stress is already continuous."""
    mesh = box_mesh((1.0, 0.8, 0.6), (3, 2, 2))
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, quadratic_displacement(mesh.nodes))
    for recovered in (None, recovery.extrapolate_to_nodes(mesh, stress_ip), recovery.extrapolate_by_body(mesh, stress_ip)):
        estimate = error.zz_estimate(mesh, MATERIALS, stress_ip, recovered)
        assert estimate.error_norm < 1e-9 * estimate.energy_norm
        assert estimate.relative_error < 1e-9
        assert estimate.stress_error.max() < 1e-8
        assert estimate.element_error.shape == estimate.stress_error.shape == (mesh.n_tets,)


def test_zz_norm_identities():
    mesh = box_mesh((1.0, 0.8, 0.6), (3, 3, 2))
    rng = np.random.default_rng(2)
    u = quadratic_displacement(mesh.nodes) + 2e-5 * rng.standard_normal((mesh.n_nodes, 3))  # rough field: real error
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u)
    estimate = error.zz_estimate(mesh, MATERIALS, stress_ip)

    # energy norm squared is twice the strain energy (straight elements: both integrals are exact)
    assert estimate.energy_norm**2 == pytest.approx(2.0 * recovery.strain_energy(mesh, MATERIALS, u), rel=1e-12)
    np.testing.assert_allclose(estimate.element_energy_norm**2, 2.0 * recovery.element_strain_energy(mesh, MATERIALS, u), rtol=1e-10)
    assert estimate.element_volume.sum() == pytest.approx(1.0 * 0.8 * 0.6, rel=1e-13)
    assert estimate.error_norm == pytest.approx(np.sqrt((estimate.element_error**2).sum()), rel=1e-13)
    assert estimate.relative_error == pytest.approx(estimate.error_norm / np.hypot(estimate.error_norm, estimate.energy_norm), rel=1e-13)
    assert 0.0 < estimate.relative_error < 1.0
    # the element field's volume-weighted RMS is the global relative error
    rms = np.sqrt((estimate.element_volume * estimate.stress_error**2).sum() / estimate.element_volume.sum())
    assert rms == pytest.approx(estimate.relative_error, rel=1e-12)

    # scaling the stress scales the norms and leaves the relative numbers alone
    scaled = error.zz_estimate(mesh, MATERIALS, 3.0 * stress_ip)
    assert scaled.error_norm == pytest.approx(3.0 * estimate.error_norm, rel=1e-12)
    np.testing.assert_allclose(scaled.stress_error, estimate.stress_error, rtol=1e-10)


def test_zz_does_not_count_a_material_interface_as_error():
    mesh = box_mesh((1.0, 1.0, 1.0), (4, 2, 2))
    mesh.tet_body[:] = np.where(mesh.nodes[mesh.tets[:, :4], 0].mean(axis=1) < 0.5, 1, 2)
    materials = {1: STEEL, 2: get_material("aluminum_6061_t6")}
    _, stress_ip = recovery.strain_stress_ip(mesh, materials, mesh.nodes @ GRAD.T)  # uniform strain, two stress levels

    for recovered in (None, recovery.extrapolate_by_body(mesh, stress_ip)):
        assert error.zz_estimate(mesh, materials, stress_ip, recovered).relative_error < 1e-9
    smeared = error.zz_estimate(mesh, materials, stress_ip, recovery.extrapolate_to_nodes(mesh, stress_ip))
    assert smeared.relative_error > 0.05
    touches_interface = np.isclose(mesh.nodes[mesh.tets, 0], 0.5).any(axis=1)
    assert smeared.stress_error[~touches_interface].max() < 1e-9
    assert smeared.stress_error[touches_interface].min() > 0.01


def test_zz_of_a_zero_field_and_bad_input():
    mesh = box_mesh()
    estimate = error.zz_estimate(mesh, MATERIALS, np.zeros((mesh.n_tets, 4, 6)))
    assert estimate.relative_error == 0.0 and estimate.error_norm == 0.0
    assert not np.isnan(estimate.stress_error).any()
    with pytest.raises(InputError):
        error.zz_estimate(mesh, MATERIALS, np.zeros((mesh.n_tets, 4, 3)))
    with pytest.raises(InputError):
        error.zz_estimate(mesh, MATERIALS, np.zeros((mesh.n_tets, 4, 6)), np.zeros((3, 6)))


# --------------------------------------------------------------------------- refinement sizes
def _estimate(stress_error: np.ndarray) -> error.ErrorEstimate:
    ones = np.ones_like(stress_error)
    return error.ErrorEstimate(element_error=stress_error, element_energy_norm=ones, element_volume=ones,
                               stress_error=stress_error, error_norm=1.0, energy_norm=1.0, relative_error=0.1)


def test_refinement_indicator_follows_second_order_convergence():
    estimate = _estimate(np.array([0.0, 0.0125, 0.05, 0.2, 0.8, 5.0]))
    factor = error.refinement_indicator(estimate, 0.05)
    # error falls as h^2: four times the target error halves the size; clipped to [0.25, 2]
    np.testing.assert_allclose(factor, [2.0, 2.0, 1.0, 0.5, 0.25, 0.25])
    assert error.MIN_SIZE_FACTOR == 0.25 and error.MAX_SIZE_FACTOR == 2.0 and error.DEFAULT_TARGET_ERROR == 0.05
    np.testing.assert_allclose(error.refinement_indicator(estimate), factor)
    np.testing.assert_allclose(error.refinement_indicator(estimate, 0.05, order=1.0, min_factor=0.1, max_factor=10.0),
                               [10.0, 4.0, 1.0, 0.25, 0.1, 0.1])
    with pytest.raises(InputError):
        error.refinement_indicator(estimate, 0.0)


# --------------------------------------------------------------------------- sharp re-entrant edges
def test_reentrant_edge_nodes_of_a_box_and_an_l_shape():
    assert len(error.reentrant_edge_nodes(box_mesh((1.0, 1.0, 1.0), (2, 2, 2)))) == 0  # only convex edges
    mesh = l_shape(2)
    on_edge = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 1.0) & np.isclose(mesh.nodes[:, 1], 1.0))
    assert len(on_edge) == 5  # three corners and two mid-edge nodes through the thickness
    np.testing.assert_array_equal(error.reentrant_edge_nodes(mesh), on_edge)
    assert len(error.reentrant_edge_nodes(mesh, angle_deg=100.0)) == 0  # the normal turns by 90 degrees there


def test_a_smooth_concave_surface_is_not_a_sharp_edge():
    """Quarter ring, two elements round the 90 degree arc: curved elements are smooth, straight facets are not."""
    base = box_mesh((1.0, 1.0, 0.5), (2, 2, 1))
    phi = (1.0 - base.nodes[:, 0]) * np.pi / 2
    radius = 1.0 + base.nodes[:, 1]
    ring = with_nodes(base, np.column_stack([radius * np.cos(phi), radius * np.sin(phi), base.nodes[:, 2]]))
    assert len(error.reentrant_edge_nodes(ring)) == 0

    from fea.core.mesh import TET_EDGES

    faceted = ring.nodes.copy()
    faceted[ring.tets[:, 4:]] = 0.5 * (ring.nodes[ring.tets[:, TET_EDGES[:, 0]]] + ring.nodes[ring.tets[:, TET_EDGES[:, 1]]])
    flagged = error.reentrant_edge_nodes(with_nodes(ring, faceted))
    assert len(flagged) > 0
    np.testing.assert_allclose(np.hypot(*faceted[flagged, :2].T), 1.0, atol=0.08)  # all on the inner, concave face
    np.testing.assert_allclose(np.arctan2(faceted[flagged, 1], faceted[flagged, 0]), np.pi / 4, atol=1e-9)


# --------------------------------------------------------------------------- singularity suspects
def test_suspects_on_made_up_fields():
    mesh = box_mesh((1.0, 1.0, 1.0), (6, 6, 6))
    centre = int(np.argmin(np.linalg.norm(mesh.nodes - 0.5, axis=1)))
    distance = np.linalg.norm(mesh.nodes - mesh.nodes[centre], axis=1)

    spike = 1.0 / (distance + 0.02)  # grows without limit towards one node
    found = error.singularity_suspects(mesh, spike)
    assert found.peak_node == centre and found.peak_in_zone
    np.testing.assert_array_equal(found.nodes, [centre])
    assert found.reason[0] == error.REASON_STEEP
    assert found.growth[0] > 5.0
    # the zone holds the nodes within two element rings (2 * h = 1/3 along the grid lines), mid-edge nodes too
    grid_distance = np.abs(mesh.nodes - mesh.nodes[centre]).max(axis=1)
    assert set(found.zone) <= set(np.flatnonzero(grid_distance <= 2 / 6 + 1e-9))
    assert len(found.zone) > 100 and centre in found.zone

    smooth = 1.0 + 0.5 * np.cos(2.0 * distance)  # a gentle hill, same peak node
    none = error.singularity_suspects(mesh, smooth)
    assert len(none.nodes) == 0 and len(none.zone) == 0 and not none.peak_in_zone and none.peak_node == centre

    # places the caller knows to be singular are suspects once their stress is a fair share of the peak
    cone = 1.0 - 0.9 * distance / distance.max()
    corner_node = int(np.argmax(distance))
    assert cone[corner_node] < error.SINGULARITY_PEAK_FRACTION * cone[centre]
    assert len(error.singularity_suspects(mesh, cone).nodes) == 0
    hinted = error.singularity_suspects(mesh, cone, candidate_nodes=[centre, corner_node])
    np.testing.assert_array_equal(hinted.nodes, [centre])
    assert hinted.reason[0] == error.REASON_CANDIDATE and hinted.peak_in_zone

    # a full stress array goes through von Mises
    stress = np.zeros((mesh.n_nodes, 6))
    stress[:, 0] = spike
    np.testing.assert_allclose(von_mises(stress), spike)
    np.testing.assert_array_equal(error.singularity_suspects(mesh, stress).nodes, [centre])


def test_suspects_handle_empty_and_bad_input():
    mesh = box_mesh()
    nothing = error.singularity_suspects(mesh, np.zeros((mesh.n_nodes, 6)))
    assert len(nothing.nodes) == 0 and not nothing.peak_in_zone
    # an unused node carries NaN in nodal fields: it takes no part in the screen
    padded = Mesh(nodes=np.vstack([mesh.nodes, [[5.0, 5.0, 5.0]]]), tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris,
                  tri_face=mesh.tri_face, tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    with_nan = np.ones(padded.n_nodes)
    with_nan[-1] = np.nan
    assert len(error.singularity_suspects(padded, with_nan).nodes) == 0
    # NaN at a node that elements use is a broken stress, not a quiet one (this test used to accept it as zero)
    with_nan = np.ones(mesh.n_nodes)
    with_nan[0] = np.nan
    with pytest.raises(InputError) as err:
        error.singularity_suspects(mesh, with_nan)
    assert err.value.code == "non_finite_stress"
    with pytest.raises(InputError):
        error.singularity_suspects(mesh, np.zeros(3))


def test_suspects_flag_a_sharp_reentrant_edge_that_carries_stress():
    mesh = l_shape(2)
    on_edge = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 1.0) & np.isclose(mesh.nodes[:, 1], 1.0))
    uniform = np.ones(mesh.n_nodes)
    found = error.singularity_suspects(mesh, uniform)
    is_corner = np.zeros(mesh.n_nodes, dtype=bool)
    is_corner[mesh.tets[:, :4]] = True
    np.testing.assert_array_equal(np.sort(found.nodes), on_edge[is_corner[on_edge]])
    assert (found.reason == error.REASON_REENTRANT_EDGE).all()
    assert len(error.singularity_suspects(mesh, uniform, sharp_edge_angle_deg=None).nodes) == 0
    # an edge that carries little stress is left alone
    quiet = np.where(np.isin(np.arange(mesh.n_nodes), on_edge), 0.1, 1.0)
    assert len(error.singularity_suspects(mesh, quiet).nodes) == 0
