"""Same-mesh parity of the CPU stiffness and mass matrices with CalculiX C3D10 on a curved mesh."""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse.linalg as spla
from test_assembly import distorted

from fea.core.config import settings
from fea.core.materials import get_material
from fea.core.testing import box_mesh
from fea.fem.assembly import assemble_mass, assemble_stiffness

pytestmark = pytest.mark.ccx

# Suggested parity gates. CalculiX prints seven significant digits, so 1e-6 is close to what its output can show.
CCX_STATIC_RTOL = 1e-6  # displacement difference relative to the largest displacement
CCX_EIGEN_RTOL = 1e-6  # relative difference of the eigenvalues omega^2
N_MODES = 8


def _run_ccx(mesh, material, fixed_nodes, load_node, load, workdir) -> tuple[np.ndarray, np.ndarray]:
    """One static step and one frequency step in CalculiX; returns (displacements (n, 3), omega^2 (N_MODES,))."""
    num = "{:.12e}".format  # CalculiX reads at most 20 characters per field
    lines = ["*NODE, NSET=NALL"]
    lines += [f"{i + 1}, {num(x)}, {num(y)}, {num(z)}" for i, (x, y, z) in enumerate(mesh.nodes)]
    lines += ["*ELEMENT, TYPE=C3D10, ELSET=EALL"]
    lines += [f"{e + 1}, " + ", ".join(str(int(n) + 1) for n in conn) for e, conn in enumerate(mesh.tets)]
    lines += ["*NSET, NSET=NFIX"] + [f"{int(n) + 1}," for n in fixed_nodes]
    lines += ["*MATERIAL, NAME=M", "*ELASTIC", f"{num(material.youngs_modulus)}, {num(material.poisson_ratio)}"]
    lines += ["*DENSITY", num(material.density), "*SOLID SECTION, ELSET=EALL, MATERIAL=M", "*BOUNDARY", "NFIX, 1, 3"]
    lines += ["*STEP", "*STATIC", "*CLOAD"] + [f"{load_node + 1}, {c + 1}, {num(load[c])}" for c in range(3)]
    lines += ["*NODE PRINT, NSET=NALL", "U", "*END STEP", "*STEP", "*FREQUENCY", str(N_MODES), "*END STEP"]
    (workdir / "parity.inp").write_text("\n".join(lines) + "\n", encoding="ascii")
    done = subprocess.run(
        [str(settings().require_ccx()), "-i", "parity"], cwd=workdir, env=dict(os.environ, OMP_NUM_THREADS="2"),
        capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0, done.stdout[-2000:]
    u = np.full((mesh.n_nodes, 3), np.nan)
    eigenvalues: list[float] = []
    block = None
    for line in (workdir / "parity.dat").read_text().splitlines():
        parts = line.split()
        if "displacements" in line:
            block = "u" if not eigenvalues and np.isnan(u).all() else None  # the static step comes first
        elif "E I G E N V A L U E   O U T P U T" in line:
            block = "eig"
        elif "P A R T I C I P A T I O N" in line:
            block = None
        elif block == "u" and len(parts) == 4:
            u[int(parts[0]) - 1] = [float(v) for v in parts[1:]]
        elif block == "eig" and len(parts) >= 4 and parts[0].isdigit():
            eigenvalues.append(float(parts[1]))
    assert not np.isnan(u).any() and len(eigenvalues) == N_MODES
    return u, np.array(eigenvalues)


def test_static_and_frequency_parity_with_calculix_on_a_curved_mesh(tmp_path):
    mesh = distorted(box_mesh((1.0, 0.4, 0.3), (3, 2, 2)), seed=21, boundary=True)  # every edge curved
    mat = get_material("steel")
    fixed_nodes = mesh.face_nodes(1)
    load_node = int(np.argmax(mesh.nodes[:, 0] + 0.3 * mesh.nodes[:, 1]))
    load = np.array([1.0e3, -2.0e3, 3.0e3])
    u_ccx, eig_ccx = _run_ccx(mesh, mat, fixed_nodes, load_node, load, tmp_path)

    free = np.ones(mesh.n_dof, dtype=bool)
    free[(3 * fixed_nodes[:, None] + np.arange(3)).ravel()] = False
    K = assemble_stiffness(mesh, {1: mat})  # 4 points, the CalculiX rule
    f = np.zeros(mesh.n_dof)
    f[3 * load_node : 3 * load_node + 3] = load
    u = np.zeros(mesh.n_dof)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
    assert np.abs(u.reshape(-1, 3) - u_ccx).max() / np.abs(u).max() < CCX_STATIC_RTOL

    Kff = K[free][:, free].toarray()

    def lowest(rule_points: int) -> np.ndarray:
        Mff = assemble_mass(mesh, {1: mat}, rule_points=rule_points)[free][:, free].toarray()
        inverse = sla.eigh(Mff, Kff, eigvals_only=True)  # 1 / omega^2; works for a semi-definite mass
        return np.sort(1.0 / inverse[inverse > 0.0])[:N_MODES]

    # CalculiX integrates the C3D10 mass with the same four points as the stiffness
    assert np.abs(lowest(4) / eig_ccx - 1.0).max() < CCX_EIGEN_RTOL
    # the exact (15-point) mass is a different, more accurate matrix: parity is lost at the 1e-4 to 1e-2 level
    assert np.abs(lowest(15) / eig_ccx - 1.0).max() > 1e-5
