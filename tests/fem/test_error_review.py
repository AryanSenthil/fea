"""Error estimate and singularity screen: cases from the independent review of 2026-12-22.

Each test names the review finding it covers. References are closed forms worked out here, exact rational
arithmetic, or an integral taken directly at the supplied points.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.testing import box_mesh, tet4_to_tet10
from fea.fem import error, recovery
from fea.fem.elemgeom import tet_geometry, tet_jacobian_det
from fea.fem.shape import TET10_NODES, tet_rule, tet_rule_degree

E, NU, ALPHA = 70e9, 0.3, 1e-5
MATERIALS = {1: Material(name="review alloy", youngs_modulus=E, poisson_ratio=NU, density=2700.0, thermal_expansion=ALPHA)}
#: Stress of a fully held material per kelvin: E alpha / (1 - 2 nu).
BETA = E * ALPHA / (1.0 - 2.0 * NU)


def solid(points, tet4, tet_body=None) -> Mesh:
    """A TET10 mesh from corner points and 4-node tetrahedra (made right-handed), straight mid-edge nodes."""
    points, tet4 = np.asarray(points, dtype=np.float64), np.array(tet4, dtype=np.int64)
    x = points[tet4]
    flip = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) < 0
    tet4[flip] = tet4[flip][:, [0, 2, 1, 3]]
    nodes, tets = tet4_to_tet10(points, tet4)
    tris, tri_tet, tri_local = boundary_tris(tets)
    body = np.ones(len(tets), dtype=np.int32) if tet_body is None else np.asarray(tet_body, dtype=np.int32)
    mesh = Mesh(nodes=nodes, tets=tets, tet_body=body, tris=tris, tri_face=np.ones(len(tris), dtype=np.int32),
                tri_tet=tri_tet, tri_local=tri_local)
    mesh.validate()
    return mesh


def with_nodes(mesh: Mesh, nodes: np.ndarray) -> Mesh:
    out = Mesh(nodes=nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face, tri_tet=mesh.tri_tet,
               tri_local=mesh.tri_local)
    out.validate()
    tet_geometry(out.nodes, out.tets, *tet_rule_degree(5))  # raises when a curved element is folded
    return out


def reference_tet() -> tuple[Mesh, np.ndarray]:
    """The reference tetrahedron with 6 K at the corners and 1 K at the mid-edge nodes: dT = 10 sum(L_i^2) - 4."""
    mesh = solid(TET10_NODES[:4], [[0, 1, 2, 3]])
    np.testing.assert_allclose(mesh.nodes[mesh.tets[0]], TET10_NODES, atol=1e-15)
    delta_t = np.empty(10)
    delta_t[mesh.tets[0]] = np.r_[np.full(4, 6.0), np.full(6, 1.0)]
    return mesh, delta_t


def held_stress(delta_t: np.ndarray) -> np.ndarray:
    """Stress (n, 6) of a material that cannot move: -E alpha dT / (1 - 2 nu) in x, y and z."""
    stress = np.zeros((len(delta_t), 6))
    stress[:, :3] = (-BETA * delta_t)[:, None]
    return stress


# --------------------------------------------------------------------------- finding 3
@pytest.mark.parametrize("n_ip", [14, 15, 24])
def test_zz_uses_the_stress_as_given_when_enough_points_carry_it(n_ip):
    """Finding 3. Held tetrahedron, quadratic temperature: the element stress is quadratic and the exact nodal
    stress interpolates it, so the error is zero and the energy is 5 J (3 E alpha^2 / (2 (1 - 2 nu)) times the
    integral of dT^2, which is 4/21 K^2 m^3 here)."""
    mesh, delta_t = reference_tet()
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, np.zeros((10, 3)), delta_t_nodal=delta_t, rule_points=n_ip)
    estimate = error.zz_estimate(mesh, MATERIALS, stress_ip, held_stress(delta_t))
    assert 0.5 * estimate.energy_norm**2 == pytest.approx(5.0, rel=1e-12)
    assert estimate.relative_error < 1e-12 and estimate.error_norm < 1e-12 * estimate.energy_norm


def test_zz_energy_norm_of_a_curved_mesh_is_the_integral_at_the_given_points():
    """Finding 3 on curved elements: with 15 points the stress is not linear in an element, and none of it is dropped."""
    mesh = box_mesh((1.0, 0.8, 0.6), (3, 2, 2))
    x, y, z = mesh.nodes.T
    bent = with_nodes(mesh, np.column_stack([x + 0.08 * np.sin(2.0 * y) + 0.05 * z * z, y + 0.06 * x * x, z + 0.07 * np.sin(1.5 * x) * y]))
    x, y, z = bent.nodes.T
    u = 1e-3 * np.column_stack([np.sin(2.0 * x) * np.cos(y) + 0.3 * z * z, np.cos(1.5 * x + z) * y, np.sin(x * y) + 0.5 * z * x])
    _, stress_ip = recovery.strain_stress_ip(bent, MATERIALS, u, rule_points=15)
    points, weights = tet_rule(15)
    wdet, _ = tet_jacobian_det(bent.nodes, bent.tets, points, weights)
    normal, shear = stress_ip[..., :3], stress_ip[..., 3:]
    density = ((1 + NU) * ((normal**2).sum(-1) + 2 * (shear**2).sum(-1)) - NU * normal.sum(-1) ** 2) / E
    estimate = error.zz_estimate(bent, MATERIALS, stress_ip)
    assert estimate.energy_norm**2 == pytest.approx(float((wdet * density).sum()), rel=1e-12)
    np.testing.assert_allclose(estimate.element_energy_norm**2, (wdet * density).sum(axis=1), rtol=1e-11)


def test_zz_with_four_points_sees_the_linear_field_through_them():
    """Finding 3, the documented limit: four points cannot carry the quadratic thermal part (here they see none of it)."""
    mesh, delta_t = reference_tet()
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, np.zeros((10, 3)), delta_t_nodal=delta_t)
    assert np.abs(stress_ip).max() < 1e-6  # dT is zero at all four points; 10.5 MPa at the corners
    estimate = error.zz_estimate(mesh, MATERIALS, stress_ip, held_stress(delta_t))
    assert estimate.relative_error == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------- finding 4
def test_zz_refuses_a_stress_that_is_not_finite():
    """Finding 4: a NaN used to give relative_error = 0 and the largest coarsening factor."""
    mesh = solid(TET10_NODES[:4], [[0, 1, 2, 3]])
    stress_ip = np.zeros((1, 4, 6))
    nodal = np.zeros((10, 6))
    nodal[mesh.tets[0, 0], 0] = np.nan
    with pytest.raises(InputError) as err:
        error.zz_estimate(mesh, MATERIALS, stress_ip, nodal)
    assert err.value.code == "non_finite_stress"
    for bad in (np.nan, np.inf):
        broken = stress_ip.copy()
        broken[0, 2, 4] = bad
        with pytest.raises(InputError) as err:
            error.zz_estimate(mesh, MATERIALS, broken)
        assert err.value.code == "non_finite_stress"


def test_zz_ignores_nan_at_nodes_no_element_uses():
    """Nodal fields carry NaN at unused nodes (``extrapolate_to_nodes``); that is not a failed stress."""
    mesh = box_mesh()
    padded = Mesh(nodes=np.vstack([mesh.nodes, [[9.0, 9.0, 9.0]]]), tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris,
                  tri_face=mesh.tri_face, tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    stress_ip = np.zeros((mesh.n_tets, 4, 6))
    stress_ip[..., 0] = 1.0e6
    nodal = recovery.extrapolate_to_nodes(padded, stress_ip)
    assert np.isnan(nodal[-1]).all()
    estimate = error.zz_estimate(padded, MATERIALS, stress_ip, nodal)
    assert estimate.relative_error < 1e-12 and estimate.energy_norm > 0.0


# --------------------------------------------------------------------------- finding 11
def test_zz_checks_the_shape_of_a_body_nodal_field():
    """Finding 11: a scalar field used to be spread over all six stress components (relative error 1)."""
    mesh = solid(TET10_NODES[:4], [[0, 1, 2, 3]])
    stress_ip = np.zeros((1, 4, 6))
    scalar = recovery.extrapolate_by_body(mesh, np.ones((1, 4)))
    with pytest.raises(InputError) as err:
        error.zz_estimate(mesh, MATERIALS, stress_ip, scalar)
    assert err.value.code == "bad_shape"
    other = box_mesh()
    foreign = recovery.extrapolate_by_body(other, np.zeros((other.n_tets, 4, 6)))
    with pytest.raises(InputError) as err:
        error.zz_estimate(mesh, MATERIALS, stress_ip, foreign)
    assert err.value.code == "bad_shape"
    # same sizes, other numbering: the field belongs to another mesh
    twin = Mesh(nodes=mesh.nodes, tets=mesh.tets[:, [1, 2, 0, 3, 5, 6, 4, 8, 9, 7]], tet_body=mesh.tet_body, tris=mesh.tris[:0],
                tri_face=mesh.tri_face[:0], tri_tet=mesh.tri_tet[:0], tri_local=mesh.tri_local[:0])
    twin.validate()
    with pytest.raises(InputError) as err:
        error.zz_estimate(mesh, MATERIALS, stress_ip, recovery.extrapolate_by_body(twin, stress_ip))
    assert err.value.code == "bad_shape"
    good = recovery.extrapolate_by_body(mesh, stress_ip)
    assert error.zz_estimate(mesh, MATERIALS, stress_ip, good).relative_error == 0.0


# --------------------------------------------------------------------------- findings 12 and 15
def valley(surface, y_far: float = 1.0) -> Mesh:
    """Two tetrahedra under the surface z = surface(y), meeting along the x axis; their top faces are curved TRI6."""
    points = [(0.0, 0.0, surface(0.0)), (1.0, 0.0, surface(0.0)), (0.5, y_far, surface(y_far)), (0.5, -y_far, surface(-y_far)),
              (0.5, 0.0, -3.0)]
    mesh = solid(points, [[0, 1, 2, 4], [0, 1, 3, 4]])
    nodes = mesh.nodes.copy()
    top = np.isin(np.arange(mesh.n_nodes), np.unique(mesh.tets[:, 4:])) & (np.abs(np.abs(nodes[:, 1]) - 0.5 * y_far) < 1e-12) & (nodes[:, 2] > -1.0)
    assert top.sum() == 4  # the mid-edge nodes of the four sloping top edges
    nodes[top, 2] = [surface(y) for y in nodes[top, 1]]
    return with_nodes(mesh, nodes)


def on_x_axis(mesh: Mesh) -> np.ndarray:
    return np.flatnonzero((np.abs(mesh.nodes[:, 1]) < 1e-12) & (mesh.nodes[:, 2] > -1.0))


def test_reentrant_edge_is_read_from_the_surface_at_the_edge_not_from_chords():
    """Finding 12. Flat for y > 0; z = -y - 1.5 y^2 for y < 0: at the edge the surface turns up by 45 degrees
    (re-entrant: the material is below), but the far corner of the curved triangle lies 0.5 below the flat one."""
    mesh = valley(lambda y: 0.0 if y >= 0.0 else -y - 1.5 * y * y)
    np.testing.assert_array_equal(error.reentrant_edge_nodes(mesh), on_x_axis(mesh))
    assert len(on_x_axis(mesh)) == 3
    assert len(error.reentrant_edge_nodes(mesh, angle_deg=46.0)) == 0  # the normal turns by exactly 45 degrees
    # the mirror image is a ridge whose far corner rises above the flat face: convex, not flagged
    ridge = valley(lambda y: 0.0 if y >= 0.0 else y + 1.5 * y * y)
    assert len(error.reentrant_edge_nodes(ridge)) == 0


def test_a_rounding_much_smaller_than_the_elements_reads_as_a_sharp_edge():
    """Finding 15. z = sqrt(y^2 + 0.01) - 0.1 is smooth (radius 0.1 at y = 0), every node lies on it, and two
    elements of size 1 still meet at slopes of -+(4 z(0.5) - z(1)) = -+0.7346: a turn of 72.6 degrees."""
    def surface(y):
        return float(np.sqrt(y * y + 0.01) - 0.1)

    slope = 4.0 * surface(0.5) - surface(1.0)
    turn = 2.0 * np.degrees(np.arctan(slope))
    assert turn == pytest.approx(72.6, abs=0.05)
    mesh = valley(surface)
    np.testing.assert_array_equal(error.reentrant_edge_nodes(mesh, angle_deg=turn - 0.01), on_x_axis(mesh))
    assert len(error.reentrant_edge_nodes(mesh, angle_deg=turn + 0.01)) == 0
    # elements that resolve the radius (0.05 across a radius of 0.1) see a smooth surface
    assert len(error.reentrant_edge_nodes(valley(surface, y_far=0.05))) == 0


# --------------------------------------------------------------------------- finding 13
def test_suspects_refuse_a_stress_that_is_not_finite_where_elements_use_it():
    """Finding 13: an infinite stress at a candidate node used to be set to zero and dropped from the screen."""
    mesh = solid(TET10_NODES[:4], [[0, 1, 2, 3]])
    measure = np.ones(10)
    measure[mesh.tets[0, 0]] = np.inf
    with pytest.raises(InputError) as err:
        error.singularity_suspects(mesh, measure, candidate_nodes=[int(mesh.tets[0, 0])], sharp_edge_angle_deg=None)
    assert err.value.code == "non_finite_stress" and err.value.details["nodes"] == [int(mesh.tets[0, 0])]
    stress = np.zeros((10, 6))
    stress[3, 4] = np.nan
    with pytest.raises(InputError):
        error.singularity_suspects(mesh, stress)


def test_suspects_leave_unused_nodes_out():
    """A node in no element takes no part, whatever value it carries (NaN from the nodal average, or a stray number)."""
    mesh = box_mesh((1.0, 1.0, 1.0), (4, 4, 4))
    padded = Mesh(nodes=np.vstack([mesh.nodes, [[9.0, 9.0, 9.0]]]), tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris,
                  tri_face=mesh.tri_face, tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    centre = int(np.argmin(np.linalg.norm(mesh.nodes - 0.5, axis=1)))
    spike = 1.0 / (np.linalg.norm(padded.nodes - padded.nodes[centre], axis=1) + 0.02)
    want = error.singularity_suspects(mesh, spike[:-1])
    for stray in (np.nan, np.inf, 1e30):
        spike[-1] = stray
        found = error.singularity_suspects(padded, spike)
        assert found.peak_node == centre == want.peak_node and found.peak_in_zone
        np.testing.assert_array_equal(found.nodes, want.nodes)
        np.testing.assert_array_equal(found.zone, want.zone)


# --------------------------------------------------------------------------- finding 14
def exact_compliance(stress, young: float, nu: float) -> Fraction:
    """``s : C^-1 : s`` in exact rational arithmetic from the float inputs."""
    s = [Fraction(float(v)) for v in stress]
    e, n = Fraction(float(young)), Fraction(float(nu))
    squares = sum(v * v for v in s[:3]) + 2 * sum(v * v for v in s[3:])
    return ((1 + n) * squares - n * sum(s[:3]) ** 2) / e


@pytest.mark.parametrize("nu", [0.49999999999999994, 0.4999999, 0.4999, 0.3, 0.0, -0.5])
def test_compliance_form_keeps_its_digits_near_incompressibility(nu):
    """Finding 14: (1 + nu) s:s - nu tr(s)^2 cancels for a hydrostatic stress as nu goes to 0.5 (167 % off at the limit)."""
    rng = np.random.default_rng(5)
    cases = [np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), np.array([3.0e8, 3.0e8, 3.0e8, 1.0e2, -2.0e2, 5.0e1]), 1e8 * rng.standard_normal(6)]
    for stress in cases:
        got = float(error._compliance_form(stress[None, None, :], np.array([E]), np.array([nu]))[0, 0])
        want = float(exact_compliance(stress, E, nu))
        assert got == pytest.approx(want, rel=1e-13), (nu, stress)
        assert got >= 0.0
