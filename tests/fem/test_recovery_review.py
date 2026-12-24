"""Stress recovery: cases from the independent review of 2026-12-22 (findings 1, 2 and 16).

Findings 1 and 2 were not defects; these tests pin what the code does and why, against CalculiX on the same
mesh and against closed forms.
"""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

from fea.core.materials import Material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.testing import box_mesh, tet4_to_tet10
from fea.fem import recovery
from fea.fem.shape import TET10_NODES, tet10_shape, tet_rule

E, NU, ALPHA = 70e9, 0.3, 1e-5
MATERIALS = {1: Material(name="review alloy", youngs_modulus=E, poisson_ratio=NU, density=2700.0, thermal_expansion=ALPHA)}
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


def reference_tet() -> tuple[Mesh, np.ndarray]:
    """The reference tetrahedron with 6 K at the corners and 1 K at the mid-edge nodes: dT = 10 sum(L_i^2) - 4."""
    mesh = solid(TET10_NODES[:4], [[0, 1, 2, 3]])
    delta_t = np.empty(10)
    delta_t[mesh.tets[0]] = np.r_[np.full(4, 6.0), np.full(6, 1.0)]
    return mesh, delta_t


# --------------------------------------------------------------------------- finding 1
def test_nodal_thermal_stress_is_the_linear_extrapolation_of_the_point_values():
    """Finding 1, the review's input. The temperature change is zero at all four points (sum(L_i^2) = 0.4
    there), so the points carry no stress and neither do the nodes; pointwise it is -10.5 MPa at the corners."""
    mesh, delta_t = reference_tet()
    np.testing.assert_allclose(delta_t[mesh.tets[0]] @ tet10_shape(tet_rule(4)[0]).T, 0.0, atol=1e-14)
    u = np.zeros((10, 3))
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u, delta_t_nodal=delta_t)
    stress, strain = recovery.nodal_stress(mesh, MATERIALS, u, delta_t_nodal=delta_t)
    np.testing.assert_array_equal(stress, recovery.extrapolate_to_nodes(mesh, stress_ip))
    assert np.abs(stress).max() < 1e-6 and not strain.any()
    assert BETA * 6.0 == pytest.approx(10.5e6)
    # fourteen points do carry it: the stress at a point is the pointwise -E alpha dT / (1 - 2 nu)
    points, _ = tet_rule(14)
    _, stress_14 = recovery.strain_stress_ip(mesh, MATERIALS, u, delta_t_nodal=delta_t, rule_points=14)
    np.testing.assert_allclose(stress_14[0, :, 0], -BETA * (delta_t[mesh.tets[0]] @ tet10_shape(points).T), rtol=1e-12)


def test_nodal_thermal_stress_of_a_held_block_converges_with_second_order():
    """Finding 1: the linear extrapolation is a second-order value. Every node held, dT = 100 (x / L)^2 K:
    the stress is -E alpha dT / (1 - 2 nu) at every point."""
    length, errors = 0.4, []
    for n in (2, 4, 8):
        mesh = box_mesh((length, 0.1, 0.1), (n, 1, 1))
        delta_t = 100.0 * (mesh.nodes[:, 0] / length) ** 2
        stress, _ = recovery.nodal_stress(mesh, MATERIALS, np.zeros((mesh.n_nodes, 3)), delta_t_nodal=delta_t)
        errors.append(np.abs(stress[:, :3] + (BETA * delta_t)[:, None]).max() / (E * ALPHA * 100.0))
        assert np.abs(stress[:, 3:]).max() < 1e-6
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    print(f"held block, nodal thermal stress error / (E alpha dT): {[f'{e:.2e}' for e in errors]}, rates {np.round(rates, 2).tolist()}")
    assert errors[0] == pytest.approx(0.133, abs=0.002) and np.all(rates > 1.95)


@pytest.mark.ccx
def test_nodal_thermal_stress_matches_calculix_for_a_quadratic_temperature(tmp_path):
    """Finding 1 against CalculiX 2.24 C3D10, every node held: the .frd holds the linear extrapolation
    (6 digits: 5e-5), not the pointwise value at the node, which is 6 % of the peak away on this mesh."""
    from fea.core.config import settings

    mesh = box_mesh((1.0, 0.5, 0.5), (2, 1, 1))
    x, y, z = mesh.nodes.T
    delta_t = np.array([float(f"{v:.12e}") for v in 40.0 * x * x - 25.0 * x * y + 30.0 * z * z + 5.0 * y])
    lines = ["*NODE, NSET=NALL"]
    lines += [f"{i + 1},{p[0]:.12e},{p[1]:.12e},{p[2]:.12e}" for i, p in enumerate(mesh.nodes)]
    lines += ["*ELEMENT, TYPE=C3D10, ELSET=EALL"]
    lines += [f"{e + 1}," + ",".join(str(n + 1) for n in tet) for e, tet in enumerate(mesh.tets)]
    lines += ["*MATERIAL, NAME=M", "*ELASTIC", f"{E:.12e},{NU}", "*EXPANSION, ZERO=0.", f"{ALPHA:.12e}",
              "*SOLID SECTION, ELSET=EALL, MATERIAL=M", "*INITIAL CONDITIONS, TYPE=TEMPERATURE", "NALL,0.",
              "*STEP", "*STATIC", "*BOUNDARY", "NALL,1,3,0.", "*TEMPERATURE"]
    lines += [f"{n + 1},{delta_t[n]:.12e}" for n in range(mesh.n_nodes)]
    lines += ["*EL FILE", "S", "*EL PRINT, ELSET=EALL", "S", "*END STEP"]
    (tmp_path / "job.inp").write_text("\n".join(lines) + "\n")
    done = subprocess.run([str(settings().require_ccx()), "-i", "job"], cwd=tmp_path, env=dict(os.environ, OMP_NUM_THREADS="1"),
                          capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == 0, done.stdout[-2000:]

    rows = np.array([[float(v) for v in line.split()] for line in (tmp_path / "job.dat").read_text().splitlines()
                     if len(line.split()) == 8 and line.split()[0].isdigit()])
    ccx_ip = np.zeros((mesh.n_tets, 4, 6))
    ccx_ip[rows[:, 0].astype(int) - 1, rows[:, 1].astype(int) - 1] = rows[:, 2:][:, [0, 1, 2, 3, 5, 4]]  # .dat: xx yy zz xy xz yz
    ccx_nodal = np.full((mesh.n_nodes, 6), np.nan)
    block = None
    for line in (tmp_path / "job.frd").read_text().splitlines():
        if line.startswith(" -4"):
            block = line.split()[1]
        elif line.startswith(" -3"):
            block = None
        elif line.startswith(" -1") and block == "STRESS":
            ccx_nodal[int(line[3:13]) - 1] = [float(line[13 + 12 * i : 25 + 12 * i]) for i in range(6)]

    u = np.zeros((mesh.n_nodes, 3))
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u, delta_t_nodal=delta_t)
    stress, _ = recovery.nodal_stress(mesh, MATERIALS, u, delta_t_nodal=delta_t)
    pointwise = np.zeros((mesh.n_nodes, 6))
    pointwise[:, :3] = (-BETA * delta_t)[:, None]
    peak = np.abs(ccx_nodal).max()
    assert np.abs(stress_ip - ccx_ip).max() / np.abs(ccx_ip).max() < 1e-6
    assert np.abs(stress - ccx_nodal).max() / peak < 5e-5
    assert np.abs(pointwise - ccx_nodal).max() / peak > 0.05


# --------------------------------------------------------------------------- finding 2
def test_strain_energy_with_a_quadratic_temperature_needs_more_than_four_points_to_be_exact():
    """Finding 2, the review's input: U = 3 E alpha^2 / (2 (1 - 2 nu)) * integral of dT^2 = 5 J, with the
    integral of (10 sum(L_i^2) - 4)^2 over the reference tetrahedron equal to 4/21 K^2 m^3 (SymPy)."""
    sympy = pytest.importorskip("sympy")
    x, y, z = sympy.symbols("x y z")
    dt = 10 * ((1 - x - y - z) ** 2 + x**2 + y**2 + z**2) - 4
    integral = sympy.integrate(dt**2, (z, 0, 1 - x - y), (y, 0, 1 - x), (x, 0, 1))
    assert integral == sympy.Rational(4, 21)
    exact = 3 * E * ALPHA**2 / (2 * (1 - 2 * NU)) * float(integral)
    assert exact == pytest.approx(5.0, rel=1e-12)

    mesh, delta_t = reference_tet()
    u = np.zeros((10, 3))
    for rule_points in (14, 15, 24):
        assert recovery.strain_energy(mesh, MATERIALS, u, delta_t_nodal=delta_t, rule_points=rule_points) == pytest.approx(exact, rel=1e-12)
    # the default is the stiffness rule, which sees no temperature change on this element
    assert recovery.strain_energy(mesh, MATERIALS, u, delta_t_nodal=delta_t) < 1e-20


def test_four_point_strain_energy_with_a_quadratic_temperature_converges_with_fourth_order():
    """Finding 2: every node held, dT = 100 (x / L)^2 K; U = 3 E alpha^2 / (2 (1 - 2 nu)) * 100^2 L A / 5."""
    length, area = 0.4, 0.01
    exact = 3 * E * ALPHA**2 / (2 * (1 - 2 * NU)) * 100.0**2 * length * area / 5
    errors = []
    for n in (2, 4, 8):
        mesh = box_mesh((length, 0.1, 0.1), (n, 1, 1))
        delta_t = 100.0 * (mesh.nodes[:, 0] / length) ** 2
        u = np.zeros((mesh.n_nodes, 3))
        errors.append(abs(recovery.strain_energy(mesh, MATERIALS, u, delta_t_nodal=delta_t) / exact - 1.0))
        assert recovery.strain_energy(mesh, MATERIALS, u, delta_t_nodal=delta_t, rule_points=15) == pytest.approx(exact, rel=1e-12)
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    print(f"held block, 4-point strain energy error: {[f'{e:.2e}' for e in errors]}, rates {np.round(rates, 2).tolist()}")
    assert errors[0] < 1e-3 and np.all(rates > 3.9)


# --------------------------------------------------------------------------- finding 16
def test_a_node_shared_by_two_bodies_gets_the_mean_of_the_per_body_values():
    """Finding 16, the review's input: 10 and 10 from two elements of body 1, 40 from one element of body 2.
    The default gives every body one vote (25); ``by_body=False`` gives every element one (20)."""
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1), (1, 1, -1)]
    mesh = solid(points, [[0, 1, 2, 3], [0, 4, 5, 3], [0, 1, 2, 6]], tet_body=[1, 1, 2])
    field = np.repeat(np.array([10.0, 10.0, 40.0])[:, None], 4, axis=1)  # constant in each element
    shared = 0
    assert recovery.extrapolate_to_nodes(mesh, field)[shared] == pytest.approx(25.0, rel=1e-13)
    assert recovery.extrapolate_to_nodes(mesh, field, by_body=False)[shared] == pytest.approx(20.0, rel=1e-13)
    per_body = recovery.extrapolate_by_body(mesh, field)
    for body, want in ((1, 10.0), (2, 40.0)):
        nodes, values = per_body.for_body(body)
        assert values[nodes == shared][0, 0] == pytest.approx(want, rel=1e-13)
