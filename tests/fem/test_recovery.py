"""Stress recovery: integration-point strain and stress, nodal extrapolation, thermal strain, strain energy.

Tolerances are relative to the largest magnitude of the compared field unless a test says otherwise.
"""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.materials import Material, get_material
from fea.core.mesh import Mesh
from fea.core.testing import box_mesh
from fea.fem import recovery
from fea.fem.elemgeom import tet_geometry
from fea.fem.shape import tet_rule

E, NU, ALPHA = 210e9, 0.3, 12e-6
STEEL = Material(name="test steel", youngs_modulus=E, poisson_ratio=NU, density=7850.0, thermal_expansion=ALPHA)
MATERIALS = {1: STEEL}
VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))

#: Linear field: exact at every integration point and node (straight and curved elements).
TOL_LINEAR = 1e-12
#: Quadratic displacement on straight-sided elements: exact strain at integration points and nodes.
TOL_QUADRATIC = 1e-10
#: Patch recovery solves small least-squares systems; exactness holds to this.
TOL_PATCH = 1e-9

GRAD = np.array([[1.0e-3, 2.0e-4, -3.0e-4], [5.0e-4, -2.0e-3, 1.0e-4], [0.0, 4.0e-4, 7.0e-4]])


def voigt(tensor: np.ndarray) -> np.ndarray:
    """(..., 3, 3) symmetric tensor to (..., 6) in the contract order."""
    return np.stack([tensor[..., i, j] for i, j in VOIGT], axis=-1)


def hooke(strain: np.ndarray, young: float = E, nu: float = NU) -> np.ndarray:
    """Isotropic stress from tensor strain components (..., 6)."""
    lam = young * nu / ((1 + nu) * (1 - 2 * nu))
    mu = young / (2 * (1 + nu))
    stress = 2 * mu * strain
    stress[..., :3] += lam * strain[..., :3].sum(axis=-1, keepdims=True)
    return stress


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / np.abs(b).max())


def with_nodes(mesh: Mesh, nodes: np.ndarray) -> Mesh:
    out = Mesh(nodes=nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face, tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    out.validate()
    return out


def curved_mesh() -> Mesh:
    """A box whose interior mid-edge nodes are moved off the edge midpoints: curved, valid elements."""
    mesh = box_mesh((1.0, 0.8, 0.6), (2, 2, 2))
    rng = np.random.default_rng(3)
    on_boundary = np.zeros(mesh.n_nodes, dtype=bool)
    on_boundary[mesh.tris] = True
    is_mid = np.zeros(mesh.n_nodes, dtype=bool)
    is_mid[mesh.tets[:, 4:]] = True
    move = is_mid & ~on_boundary
    nodes = mesh.nodes.copy()
    nodes[move] += 0.02 * rng.standard_normal((int(move.sum()), 3))
    return with_nodes(mesh, nodes)


def bent_mesh() -> Mesh:
    """A box mapped through a smooth nonlinear map: every element, and the boundary, is curved."""
    mesh = box_mesh((1.0, 0.8, 0.6), (3, 2, 2))
    x, y, z = mesh.nodes.T
    nodes = np.column_stack([x + 0.08 * np.sin(2.0 * y) + 0.05 * z * z, y + 0.06 * x * x, z + 0.07 * np.sin(1.5 * x) * y])
    return with_nodes(mesh, nodes)


MESHES = {"straight": lambda: box_mesh((1.0, 0.8, 0.6), (2, 2, 2)), "curved": curved_mesh, "bent": bent_mesh}


def quadratic_field(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A quadratic displacement field and its exact strain (n, 6) at ``points``."""
    rng = np.random.default_rng(11)
    hess = 1e-3 * rng.standard_normal((3, 3, 3))
    hess = 0.5 * (hess + hess.transpose(0, 2, 1))
    u = 0.01 + points @ GRAD.T + 0.5 * np.einsum("ijk,nj,nk->ni", hess, points, points)
    grad = GRAD[None] + np.einsum("ijk,nk->nij", hess, points)
    return u, voigt(0.5 * (grad + grad.transpose(0, 2, 1)))


# --------------------------------------------------------------------------- extrapolation matrix
def test_extrapolation_matrix_is_the_calculix_c3d10_matrix():
    matrix = recovery.extrapolation_matrix(4)
    assert matrix.shape == (10, 4)
    np.testing.assert_allclose(np.diag(matrix[:4]), 1.92705, atol=5e-6)
    np.testing.assert_allclose(matrix[:4][~np.eye(4, dtype=bool)], -0.30902, atol=5e-6)
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=1e-14)
    # a linear field puts a mid-edge value halfway between its two corners
    np.testing.assert_allclose(matrix[4], 0.5 * (matrix[0] + matrix[1]), atol=1e-14)


@pytest.mark.parametrize("n_ip", [1, 4, 14, 15, 24])
def test_extrapolation_reproduces_a_linear_field_for_every_rule(n_ip):
    points, _ = tet_rule(n_ip)
    from fea.fem.shape import TET10_NODES

    def field(p):
        return 2.0 - 3.0 * p[:, 0] + 0.5 * p[:, 1] + 4.0 * p[:, 2]

    got = recovery.extrapolation_matrix(n_ip) @ field(points)
    if n_ip == 1:
        np.testing.assert_allclose(got, field(points)[0], atol=1e-14)  # one point carries a constant only
    else:
        np.testing.assert_allclose(got, field(TET10_NODES), atol=1e-12)


# --------------------------------------------------------------------------- polynomial fields
@pytest.mark.parametrize("kind", list(MESHES))
def test_linear_field_is_exact_at_integration_points_and_nodes(kind):
    mesh = MESHES[kind]()
    u = 0.01 + mesh.nodes @ GRAD.T
    strain_exact = voigt(0.5 * (GRAD + GRAD.T))
    stress_exact = hooke(strain_exact.copy())

    strain_ip, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u)
    assert strain_ip.shape == stress_ip.shape == (mesh.n_tets, 4, 6)
    assert rel(strain_ip, np.broadcast_to(strain_exact, strain_ip.shape)) < TOL_LINEAR
    assert rel(stress_ip, np.broadcast_to(stress_exact, stress_ip.shape)) < TOL_LINEAR

    stress_nodal, strain_nodal = recovery.nodal_stress(mesh, MATERIALS, u)
    assert stress_nodal.shape == strain_nodal.shape == (mesh.n_nodes, 6)
    assert rel(strain_nodal, np.broadcast_to(strain_exact, strain_nodal.shape)) < TOL_LINEAR
    assert rel(stress_nodal, np.broadcast_to(stress_exact, stress_nodal.shape)) < TOL_LINEAR

    # the flat dof vector (3 * node + component) is accepted too
    strain_flat, _ = recovery.strain_stress_ip(mesh, MATERIALS, u.ravel())
    np.testing.assert_array_equal(strain_flat, strain_ip)

    patch = recovery.patch_recover(mesh, stress_ip).node_average()
    assert rel(patch, np.broadcast_to(stress_exact, patch.shape)) < TOL_PATCH


@pytest.mark.parametrize("rule_points", [4, 14, 24])
def test_quadratic_displacement_gives_exact_strain_on_straight_elements(rule_points):
    mesh = box_mesh((1.0, 0.8, 0.6), (2, 3, 2))
    u, strain_nodes = quadratic_field(mesh.nodes)
    points, weights = tet_rule(rule_points)
    _, _, xq = tet_geometry(mesh.nodes, mesh.tets, points, weights)
    _, strain_exact = quadratic_field(xq.reshape(-1, 3))

    strain_ip, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u, rule_points=rule_points)
    assert rel(strain_ip.reshape(-1, 6), strain_exact) < TOL_QUADRATIC
    assert rel(stress_ip.reshape(-1, 6), hooke(strain_exact.copy())) < TOL_QUADRATIC

    # the strain is linear in space, so the linear extrapolation and the nodal mean are exact as well
    strain_nodal = recovery.extrapolate_to_nodes(mesh, strain_ip)
    assert rel(strain_nodal, strain_nodes) < TOL_QUADRATIC
    patch = recovery.patch_recover(mesh, strain_ip).node_average()
    assert rel(patch, strain_nodes) < TOL_PATCH


def test_cubic_displacement_nodal_error_falls_with_second_order():
    """Nodal values of a quadratic strain field (interpolated cubic displacement): error ~ h^2."""

    def field(p):
        x, y, z = p.T
        u = 1e-3 * np.column_stack([x**3 + x * y * z, y**3 - 2 * x * x * z, z**3 + x * y * y])
        grad = 1e-3 * np.array(
            [[3 * x * x + y * z, x * z, x * y], [-4 * x * z, 3 * y * y, -2 * x * x], [y * y, 2 * x * y, 3 * z * z]]
        ).transpose(2, 0, 1)
        return u, voigt(0.5 * (grad + grad.transpose(0, 2, 1)))

    errors = {"average": [], "patch": []}
    for n in (2, 4, 8):
        mesh = box_mesh((1.0, 1.0, 1.0), (n, n, n))
        u, exact = field(mesh.nodes)
        strain_ip, _ = recovery.strain_stress_ip(mesh, MATERIALS, u)
        errors["average"].append(rel(recovery.extrapolate_to_nodes(mesh, strain_ip), exact))
        errors["patch"].append(rel(recovery.patch_recover(mesh, strain_ip).node_average(), exact))
    for name, err in errors.items():
        rates = np.log2(np.array(err[:-1]) / np.array(err[1:]))
        assert rates.min() > 1.6, (name, err, rates)
    assert errors["average"][-1] < 0.02


# --------------------------------------------------------------------------- thermal strain
def test_free_thermal_expansion_gives_zero_stress():
    mesh = bent_mesh()
    d_t = 85.0
    u = ALPHA * d_t * mesh.nodes
    strain_ip, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u, delta_t_nodal=np.full(mesh.n_nodes, d_t))
    scale = E * ALPHA * d_t
    assert np.abs(stress_ip).max() < 1e-11 * scale
    # the reported strain is the total strain alpha * dT, not the mechanical strain
    np.testing.assert_allclose(strain_ip[..., :3], ALPHA * d_t, rtol=1e-11)
    assert np.abs(strain_ip[..., 3:]).max() < 1e-11 * ALPHA * d_t
    assert abs(recovery.strain_energy(mesh, MATERIALS, u, delta_t_nodal=np.full(mesh.n_nodes, d_t))) < 1e-18 * scale**2 / E


@pytest.mark.parametrize("interpolation", ["quadratic", "linear"])
def test_free_expansion_under_a_linear_temperature_field_gives_zero_stress(interpolation):
    mesh = box_mesh((1.0, 0.8, 0.6), (2, 2, 2))
    a, b = 40.0, np.array([30.0, -20.0, 55.0])
    x = mesh.nodes
    d_t = a + x @ b
    # compatible displacement of the strain alpha * dT * I
    u = ALPHA * (d_t[:, None] * x - 0.5 * b[None, :] * (x * x).sum(axis=1)[:, None])
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u, delta_t_nodal=d_t, thermal_interpolation=interpolation)
    assert np.abs(stress_ip).max() < 1e-10 * E * ALPHA * np.abs(d_t).max()


def test_bar_held_at_both_ends_carries_minus_e_alpha_dt():
    mesh = box_mesh((2.0, 0.2, 0.3), (6, 1, 1))
    d_t = 60.0
    u = np.zeros((mesh.n_nodes, 3))
    u[:, 1:] = (1.0 + NU) * ALPHA * d_t * mesh.nodes[:, 1:]  # free to grow sideways, held along x
    stress, strain = recovery.nodal_stress(mesh, MATERIALS, u, delta_t_nodal=np.full(mesh.n_nodes, d_t))
    target = -E * ALPHA * d_t
    np.testing.assert_allclose(stress[:, 0], target, rtol=1e-12)
    assert np.abs(stress[:, 1:]).max() < 1e-12 * abs(target)
    np.testing.assert_allclose(strain[:, 0], 0.0, atol=1e-18)
    # elastic energy of a uniaxial stress state: sigma^2 / (2 E) per volume
    energy = recovery.strain_energy(mesh, MATERIALS, u, delta_t_nodal=np.full(mesh.n_nodes, d_t))
    assert energy == pytest.approx(target**2 / (2 * E) * 2.0 * 0.2 * 0.3, rel=1e-12)


def test_fully_constrained_block_is_hydrostatic():
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    d_t = -40.0
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, np.zeros((mesh.n_nodes, 3)), delta_t_nodal=np.full(mesh.n_nodes, d_t))
    np.testing.assert_allclose(stress_ip[..., :3], -E * ALPHA * d_t / (1 - 2 * NU), rtol=1e-13)
    assert np.abs(stress_ip[..., 3:]).max() == 0.0


def test_thermal_input_errors():
    mesh = box_mesh()
    u = np.zeros((mesh.n_nodes, 3))
    no_alpha = {1: Material(name="no alpha", youngs_modulus=E, poisson_ratio=NU, density=1.0)}
    with pytest.raises(InputError) as info:
        recovery.strain_stress_ip(mesh, no_alpha, u, delta_t_nodal=np.ones(mesh.n_nodes))
    assert info.value.code == "missing_thermal_expansion"
    with pytest.raises(InputError):
        recovery.strain_stress_ip(mesh, MATERIALS, u, delta_t_nodal=np.ones(3))
    with pytest.raises(InputError) as info:
        recovery.strain_stress_ip(mesh, {7: STEEL}, u)
    assert info.value.code == "missing_material"
    with pytest.raises(InputError):
        recovery.strain_stress_ip(mesh, MATERIALS, np.zeros(5))


# --------------------------------------------------------------------------- strain energy
@pytest.mark.parametrize("kind", list(MESHES))
def test_strain_energy_of_a_uniform_strain_state(kind):
    mesh = MESHES[kind]()
    u = mesh.nodes @ GRAD.T
    strain = 0.5 * (GRAD + GRAD.T)
    lam, mu = STEEL.lame_lambda, STEEL.shear_modulus
    density = 0.5 * (lam * np.trace(strain) ** 2 + 2 * mu * (strain * strain).sum())
    points, weights = tet_rule(4)
    volume = tet_geometry(mesh.nodes, mesh.tets, points, weights)[1].sum()
    per_element = recovery.element_strain_energy(mesh, MATERIALS, u)
    assert per_element.shape == (mesh.n_tets,)
    assert recovery.strain_energy(mesh, MATERIALS, u) == pytest.approx(density * volume, rel=1e-12)
    assert per_element.sum() == pytest.approx(density * volume, rel=1e-12)


@pytest.mark.parametrize("kind", list(MESHES))
def test_strain_energy_equals_half_u_k_u(kind):
    assembly = pytest.importorskip("fea.fem.assembly")
    mesh = MESHES[kind]()
    rng = np.random.default_rng(5)
    u = 1e-4 * rng.standard_normal((mesh.n_nodes, 3))
    stiffness = assembly.assemble_stiffness(mesh, MATERIALS)
    expected = 0.5 * u.ravel() @ (stiffness @ u.ravel())
    assert recovery.strain_energy(mesh, MATERIALS, u) == pytest.approx(expected, rel=1e-12)


# --------------------------------------------------------------------------- bodies and averaging
def two_body_mesh() -> tuple[Mesh, dict[int, Material]]:
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    centroid_x = mesh.nodes[mesh.tets[:, :4], 0].mean(axis=1)
    mesh.tet_body[:] = np.where(centroid_x < 0.5, 1, 2)
    return mesh, {1: STEEL, 2: get_material("aluminum_6061_t6")}


def test_by_body_keeps_a_material_interface_sharp():
    mesh, materials = two_body_mesh()
    u = mesh.nodes @ GRAD.T
    strain = voigt(0.5 * (GRAD + GRAD.T))
    exact = {1: hooke(strain.copy()), 2: hooke(strain.copy(), 68.9e9, 0.33)}
    _, stress_ip = recovery.strain_stress_ip(mesh, materials, u)

    per_body = recovery.extrapolate_by_body(mesh, stress_ip)
    for body in (1, 2):
        nodes, values = per_body.for_body(body)
        assert len(nodes) == len(np.unique(mesh.tets[mesh.tet_body == body]))
        assert rel(values, np.broadcast_to(exact[body], values.shape)) < TOL_LINEAR
    assert rel(per_body.element_values(), exact[1][None, None] * (mesh.tet_body == 1)[:, None, None] + exact[2][None, None] * (mesh.tet_body == 2)[:, None, None]) < TOL_LINEAR

    interface = np.intersect1d(mesh.tets[mesh.tet_body == 1], mesh.tets[mesh.tet_body == 2])
    assert len(interface) == 25
    inside = np.setdiff1d(np.arange(mesh.n_nodes), interface)
    nodal = recovery.extrapolate_to_nodes(mesh, stress_ip, by_body=True)
    # away from the interface nothing is mixed; on it the node gets the mean of its two per-body values
    body_of_node = np.where(mesh.nodes[:, 0] < 0.5, 1, 2)
    for body in (1, 2):
        rows = inside[body_of_node[inside] == body]
        assert rel(nodal[rows], np.broadcast_to(exact[body], (len(rows), 6))) < TOL_LINEAR
    assert rel(nodal[interface], np.broadcast_to(0.5 * (exact[1] + exact[2]), (len(interface), 6))) < TOL_LINEAR

    # by_body=False counts every element equally: weights follow the number of elements of each body
    merged = recovery.extrapolate_to_nodes(mesh, stress_ip, by_body=False)
    count = {b: np.bincount(mesh.tets[mesh.tet_body == b].ravel(), minlength=mesh.n_nodes) for b in (1, 2)}
    weight = (count[1] / (count[1] + count[2]))[interface, None]
    assert rel(merged[interface], weight * exact[1] + (1 - weight) * exact[2]) < TOL_LINEAR
    assert not np.allclose(merged[interface], nodal[interface], rtol=1e-6)

    # patch recovery never fits across the interface either
    patch = recovery.patch_recover(mesh, stress_ip)
    for body in (1, 2):
        _, values = patch.for_body(body)
        assert rel(values, np.broadcast_to(exact[body], values.shape)) < TOL_PATCH


def test_scalar_fields_unused_nodes_and_bad_shapes():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    nodes = np.vstack([mesh.nodes, [[5.0, 5.0, 5.0]]])  # one node no element uses
    mesh = with_nodes(mesh, nodes)
    scalar = np.full((mesh.n_tets, 4), 3.5)
    out = recovery.extrapolate_to_nodes(mesh, scalar)
    assert out.shape == (mesh.n_nodes,)
    np.testing.assert_allclose(out[:-1], 3.5, rtol=1e-14)
    assert np.isnan(out[-1])
    with pytest.raises(InputError):
        recovery.extrapolate_to_nodes(mesh, np.zeros((mesh.n_tets + 1, 4, 6)))


def test_chunking_does_not_change_the_result(monkeypatch):
    mesh, materials = two_body_mesh()
    rng = np.random.default_rng(1)
    u = 1e-4 * rng.standard_normal((mesh.n_nodes, 3))
    d_t = 50.0 * rng.random(mesh.n_nodes)

    def run():
        strain_ip, stress_ip = recovery.strain_stress_ip(mesh, materials, u, delta_t_nodal=d_t)
        return (
            strain_ip,
            stress_ip,
            recovery.extrapolate_to_nodes(mesh, stress_ip),
            recovery.patch_recover(mesh, stress_ip).values,
            recovery.element_strain_energy(mesh, materials, u, delta_t_nodal=d_t),
        )

    whole = run()
    monkeypatch.setattr(recovery, "CHUNK_POINTS", 40)  # ten elements per chunk at four points
    pieces = run()
    for a, b in zip(whole[:2], pieces[:2], strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(whole[2:], pieces[2:], strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12 * np.abs(a).max())


def test_patch_recover_falls_back_when_patches_are_too_small():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))  # six elements: no corner has a usable patch
    u, _ = quadratic_field(mesh.nodes)
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u)
    patch = recovery.patch_recover(mesh, stress_ip)
    assert (patch.source == recovery.SOURCE_AVERAGE).all()
    np.testing.assert_allclose(patch.node_average(), recovery.extrapolate_to_nodes(mesh, stress_ip), rtol=1e-12)

    bigger = box_mesh((1.0, 1.0, 1.0), (3, 3, 3))
    source = recovery.patch_recover(bigger, np.ones((bigger.n_tets, 4, 1))).source
    assert (source == recovery.SOURCE_OWN_PATCH).sum() > 0.8 * len(source)
    assert (source == recovery.SOURCE_NEIGHBOUR_PATCH).sum() > 0
    assert (source == recovery.SOURCE_AVERAGE).sum() == 0


# --------------------------------------------------------------------------- CalculiX on the same mesh
def _run_ccx(tmp_path, mesh: Mesh, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run C3D10 with every displacement prescribed; return integration-point and nodal stress."""
    from fea.core.config import settings

    lines = ["*NODE, NSET=NALL"]
    lines += [f"{i + 1},{p[0]:.12e},{p[1]:.12e},{p[2]:.12e}" for i, p in enumerate(mesh.nodes)]
    lines += ["*ELEMENT, TYPE=C3D10, ELSET=EALL"]
    lines += [f"{e + 1}," + ",".join(str(n + 1) for n in tet) for e, tet in enumerate(mesh.tets)]
    lines += ["*MATERIAL, NAME=M", "*ELASTIC", f"{E:.12e},{NU}", "*SOLID SECTION, ELSET=EALL, MATERIAL=M", "*STEP", "*STATIC", "*BOUNDARY"]
    lines += [f"{n + 1},{c + 1},{c + 1},{u[n, c]:.12e}" for n in range(mesh.n_nodes) for c in range(3)]
    lines += ["*EL FILE", "S", "*EL PRINT, ELSET=EALL", "S", "*END STEP"]
    (tmp_path / "job.inp").write_text("\n".join(lines) + "\n")
    done = subprocess.run(
        [str(settings().require_ccx()), "-i", "job"], cwd=tmp_path, env=dict(os.environ, OMP_NUM_THREADS="1"),
        capture_output=True, text=True, timeout=300, check=False,
    )
    assert done.returncode == 0, done.stdout[-2000:]

    rows = []
    for line in (tmp_path / "job.dat").read_text().splitlines():
        parts = line.split()
        if len(parts) == 8 and parts[0].isdigit():
            rows.append([float(v) for v in parts])
    rows = np.array(rows)
    stress_ip = np.zeros((mesh.n_tets, 4, 6))
    # the .dat order is xx yy zz xy xz yz
    stress_ip[rows[:, 0].astype(int) - 1, rows[:, 1].astype(int) - 1] = rows[:, 2:][:, [0, 1, 2, 3, 5, 4]]

    stress_nodal = np.full((mesh.n_nodes, 6), np.nan)
    block = None
    for line in (tmp_path / "job.frd").read_text().splitlines():
        if line.startswith(" -4"):
            block = line.split()[1]
        elif line.startswith(" -3"):
            block = None
        elif line.startswith(" -1") and block == "STRESS":
            stress_nodal[int(line[3:13]) - 1] = [float(line[13 + 12 * i : 25 + 12 * i]) for i in range(6)]
    return stress_ip, stress_nodal


@pytest.mark.ccx
@pytest.mark.parametrize("kind", ["straight", "curved"])
def test_matches_calculix_at_integration_points_and_nodes(tmp_path, kind):
    """CalculiX 2.24 C3D10: .dat stress (7 digits) within 1e-6, .frd nodal stress (6 digits) within 5e-5."""
    mesh = MESHES[kind]()
    # both codes must read identical numbers: round coordinates and displacements through the deck format
    mesh = with_nodes(mesh, np.array([[float(f"{v:.12e}") for v in p] for p in mesh.nodes]))
    x, y, z = mesh.nodes.T
    u = 1e-3 * np.column_stack([np.sin(2.0 * x) * np.cos(y) + 0.3 * z * z, np.cos(1.5 * x + z) * y, np.sin(x * y) + 0.5 * z * x])
    u = np.array([[float(f"{v:.12e}") for v in p] for p in u])

    ccx_ip, ccx_nodal = _run_ccx(tmp_path, mesh, u)
    _, stress_ip = recovery.strain_stress_ip(mesh, {1: Material(name="m", youngs_modulus=E, poisson_ratio=NU, density=1.0)}, u)
    assert rel(stress_ip, ccx_ip) < 1e-6
    assert rel(recovery.extrapolate_to_nodes(mesh, stress_ip), ccx_nodal) < 5e-5
