"""Element geometry: what is refused (NaN, flat, inverted), and what the returned sums and normals mean."""

import numpy as np
import pytest

from fea.core.errors import MeshError
from fea.core.materials import get_material
from fea.core.mesh import TET_FACES, Mesh, boundary_tris
from fea.core.testing import box_mesh
from fea.fem.assembly import assemble_mass, assemble_stiffness
from fea.fem.elemgeom import tet_geometry, tet_jacobian_det, tri_geometry
from fea.fem.shape import TET10_NODES, TRI6_NODES, tet_rule, tri_rule_degree

ONE = np.arange(10)[None, :]
MIRROR = [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]  # corners 1 and 2 swapped with their edges: the inverted element


def one_tet_mesh(nodes: np.ndarray) -> Mesh:
    tets = ONE.astype(np.int32)
    tris, tri_tet, tri_local = boundary_tris(tets)
    return Mesh(nodes=nodes, tets=tets, tet_body=np.array([1]), tris=tris, tri_face=np.ones(len(tris)), tri_tet=tri_tet,
                tri_local=tri_local)


# ---------------------------------------------------------------------------- refused input
@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("mapper", [tet_geometry, tet_jacobian_det])
def test_nonfinite_coordinate_is_a_mesh_error(mapper, bad):
    """A NaN determinant is not '<= 0', so it used to pass the check and come back as NaN weights."""
    x = TET10_NODES.copy()
    x[0, 0] = bad
    with np.errstate(invalid="ignore"), pytest.raises(MeshError) as err:
        mapper(x, ONE, *tet_rule(4))
    assert err.value.code == "nonfinite_geometry"


def test_nan_does_not_hide_an_inverted_element_and_never_reaches_a_matrix():
    x = np.vstack([TET10_NODES, TET10_NODES])
    x[0, 0] = np.nan
    conn = np.vstack([np.arange(10), 10 + np.array(MIRROR)])
    with pytest.raises(MeshError) as err:
        tet_geometry(x, conn, *tet_rule(4))
    assert "1 elements" in str(err.value) and "1 more have a non-positive Jacobian" in str(err.value)
    # the same batch without the NaN: the inverted element is reported under its own code
    with pytest.raises(MeshError) as err:
        tet_geometry(np.vstack([TET10_NODES, TET10_NODES]), conn, *tet_rule(4))
    assert err.value.code == "inverted_elements" and "1 elements" in str(err.value)
    bad = TET10_NODES.copy()
    bad[7, 2] = np.nan
    steel = {1: get_material("steel")}
    for assemble in (assemble_stiffness, assemble_mass, lambda m, mats: assemble_mass(m, mats, lumped=True)):
        with pytest.raises(MeshError):
            assemble(one_tet_mesh(bad), steel)


@pytest.mark.parametrize("mapper", [tet_geometry, tet_jacobian_det])
def test_flat_element_is_a_mesh_error_even_when_floating_point_errors_raise(mapper):
    """The check runs before 1 / det, so a zero determinant cannot surface as a FloatingPointError first."""
    flat = TET10_NODES.copy()
    flat[:, 2] = 0.0
    with np.errstate(all="raise"), pytest.raises(MeshError) as err:
        mapper(flat, ONE, *tet_rule(4))
    assert err.value.code == "inverted_elements"
    with np.errstate(all="raise"):  # and a good element raises nothing at all
        _, wdet, _ = tet_geometry(TET10_NODES, ONE, *tet_rule(4))
    assert wdet.sum() == pytest.approx(1.0 / 6.0, rel=1e-15)
    assert tet_geometry(TET10_NODES, np.zeros((0, 10), dtype=np.int64), *tet_rule(4))[1].shape == (0, 4)


def test_surface_with_a_nonfinite_coordinate_is_a_mesh_error():
    x = np.column_stack([TRI6_NODES, np.zeros(6)])
    x[4, 1] = np.nan
    with pytest.raises(MeshError) as err:
        tri_geometry(x, np.arange(6)[None, :], *tri_rule_degree(4))
    assert err.value.code == "nonfinite_geometry"


def test_collapsed_surface_triangle_has_no_area_and_no_normal():
    """Three corners on a line: zero area, so zero load weight, and a zero vector where a normal cannot exist."""
    corners = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    x = np.vstack([corners, 0.5 * (corners[[0, 1, 2]] + corners[[1, 2, 0]])])
    with np.errstate(all="raise"):
        _, wdA, normal, _ = tri_geometry(x, np.arange(6)[None, :], *tri_rule_degree(4))
    assert np.array_equal(wdA, np.zeros_like(wdA)) and np.array_equal(normal, np.zeros_like(normal))


# ------------------------------------------------------------------ what the results mean
def test_weights_sum_to_the_volume_only_as_far_as_the_rule_is_exact():
    """x = xi + xi^2 (and the same in y, z) has det J = (1 + 2 xi)(1 + 2 eta)(1 + 2 zeta), volume 19/36.

    The determinant is cubic, so the 4-point rule (degree 2) gives an estimate and the larger rules the volume.
    """
    x = TET10_NODES + TET10_NODES**2  # quadratic in the reference coordinates: TET10 holds it exactly
    assert tet_geometry(x, ONE, *tet_rule(4))[1].sum() == pytest.approx(0.5287267, abs=1e-7)
    for n_points in (14, 15, 24):
        assert tet_geometry(x, ONE, *tet_rule(n_points))[1].sum() == pytest.approx(19.0 / 36.0, rel=1e-14)
        assert tet_jacobian_det(x, ONE, *tet_rule(n_points))[0].sum() == pytest.approx(19.0 / 36.0, rel=1e-14)
    # straight-sided: the determinant is constant and every rule gives the volume
    for n_points in (1, 4, 14, 15, 24):
        assert tet_geometry(TET10_NODES, ONE, *tet_rule(n_points))[1].sum() == pytest.approx(1.0 / 6.0, rel=1e-14)


def test_gradients_against_the_exact_inverse_of_a_curved_map():
    """dN/dx from the cofactor inverse against LAPACK's inverse of the same Jacobian, on a curved element."""
    from fea.fem.shape import tet10_grad

    rng = np.random.default_rng(5)
    x = TET10_NODES @ rng.uniform(-1.0, 1.0, (3, 3)).T + 0.03 * rng.uniform(-1.0, 1.0, (10, 3))
    if np.linalg.det(x[1:4] - x[0]) < 0:
        x = x[MIRROR]
    pts, w = tet_rule(15)
    dN_dx, wdet, xq = tet_geometry(x, ONE, pts, w)
    dN = tet10_grad(pts)
    J = np.einsum("qak,ai->qik", dN, x)  # J[q, i, k] = d x_i / d xi_k
    assert np.abs(dN_dx[0] - np.einsum("qak,qki->qai", dN, np.linalg.inv(J))).max() < 1e-12
    assert np.abs(wdet[0] - w * np.linalg.det(J)).max() < 1e-15
    # the gradients reproduce a linear field exactly, curved element or not
    c = rng.uniform(-1.0, 1.0, 3)
    assert np.abs(np.einsum("qai,a->qi", dN_dx[0], x @ c) - c).max() < 1e-12


def test_boundary_triangle_normals_point_out_of_the_parent_element():
    """'Outward' holds for triangles wound as ``Mesh.tris`` (rows of ``TET_FACES``), on every face."""
    pts, w = tri_rule_degree(2)
    centre = TET10_NODES[:4].mean(axis=0)
    for face in TET_FACES:
        _, wdA, normal, xq = tri_geometry(TET10_NODES, face[None, :], pts, w)
        assert (np.einsum("qi,qi->q", normal[0], xq[0] - centre) > 0).all()
        assert np.abs(np.linalg.norm(normal, axis=-1) - 1.0).max() < 1e-15
    mesh = box_mesh((1.0, 0.7, 0.4), (2, 2, 1))
    _, wdA, normal, xq = tri_geometry(mesh.nodes, mesh.tris, pts, w)
    parent = mesh.nodes[mesh.tets[mesh.tri_tet, :4]].mean(axis=1)
    assert (np.einsum("tqi,tqi->tq", normal, xq - parent[:, None, :]) > 0).all()
    assert wdA.sum() == pytest.approx(2 * (0.7 + 0.4 + 0.28), rel=1e-13)
    # the opposite winding is not a boundary triangle of the element, and its normal points inward
    _, _, inward, _ = tri_geometry(TET10_NODES, np.array([[0, 1, 2, 4, 5, 6]]), pts, w)
    assert np.allclose(inward, [0.0, 0.0, 1.0])
