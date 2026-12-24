"""Cross-check against CalculiX on the same mesh: a hand-written deck with *PLASTIC, compared at integration points."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from nonlinear_helpers import face_dofs, traction_vector

from fea.core.config import settings
from fea.core.materials import Material
from fea.core.study import NonlinearOptions
from fea.core.testing import box_mesh
from fea.nonlinear import solve_nonlinear

pytestmark = pytest.mark.ccx

#: Same mesh, same fixed increments, both codes converged tightly: displacement and stress, relative to the largest value.
CCX_DISPLACEMENT_TOL = 1.0e-6
CCX_STRESS_TOL = 1.0e-6
#: Equivalent plastic strain at integration points, relative to the largest value.
CCX_PEEQ_TOL = 1.0e-5

E, NU = 210e9, 0.3
CURVE = [(250e6, 0.0), (300e6, 0.01), (360e6, 0.05), (400e6, 0.2)]
STEEL = Material(name="steel", youngs_modulus=E, poisson_ratio=NU, density=7850.0, plastic_curve=CURVE)
#: Finite strain: the two codes use different (both legitimate) formulations, so only closeness is asked for.
CCX_NLGEOM_TOL = 0.02
INCREMENTS = 10


def _deck(mesh, fixed_nodes, f_ext, nlgeom: bool, plastic: bool = True) -> str:
    """The input deck. CalculiX reads at most 20 characters per number, so values carry 14 digits."""
    lines = ["*NODE, NSET=NALL"]
    lines += [f"{i + 1}, {x:.13e}, {y:.13e}, {z:.13e}" for i, (x, y, z) in enumerate(mesh.nodes)]
    lines.append("*ELEMENT, TYPE=C3D10, ELSET=EALL")
    lines += [f"{e + 1}, " + ", ".join(str(n + 1) for n in tet) for e, tet in enumerate(mesh.tets)]
    lines.append("*NSET, NSET=FIX")
    lines += [str(n + 1) for n in fixed_nodes]
    lines += ["*MATERIAL, NAME=STEEL", "*ELASTIC", f"{E:.13e}, {NU}"]
    if plastic:
        lines += ["*PLASTIC"] + [f"{s:.13e}, {a:.13e}" for s, a in CURVE]
    lines += ["*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL"]
    lines += [f"*STEP, INC=1000{', NLGEOM' if nlgeom else ''}", "*STATIC, DIRECT", f"{1.0 / INCREMENTS}, 1.0"]
    # tight convergence: residual and correction ratios far below the CalculiX defaults (5e-3 and 1e-2)
    lines += ["*CONTROLS, PARAMETERS=FIELD", "1.e-9, 1.e-9, , , , , , "]
    lines += ["*BOUNDARY", "FIX, 1, 3, 0."]
    lines.append("*CLOAD")
    f = f_ext.reshape(-1, 3)
    floor = 1e-12 * np.abs(f).max()  # corner nodes of a flat TRI6 carry only round-off
    lines += [f"{n + 1}, {k + 1}, {f[n, k]:.13e}" for n in range(mesh.n_nodes) for k in range(3) if abs(f[n, k]) > floor]
    lines += ["*NODE PRINT, NSET=NALL", "U", "*EL PRINT, ELSET=EALL", "S, PEEQ" if plastic else "S", "*END STEP", ""]
    return "\n".join(lines)


def _last_block(text: str, title: str, columns: int) -> np.ndarray:
    """Numbers of the last table in a CalculiX .dat file whose heading starts with ``title``."""
    start = text.rindex(title)
    rows = []
    for line in text[start:].splitlines()[1:]:
        parts = line.split()
        if not parts:
            if rows:
                break
            continue
        if len(parts) != columns:
            break
        rows.append([float(p) for p in parts])
    return np.array(rows)


def _run_ccx(name: str, deck: str) -> str:
    exe = settings().require_ccx("multisolver")
    job_dir = settings().root / "scratch" / "nonlinear" / "ccx" / name
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / f"{name}.inp").write_text(deck, encoding="ascii")
    env = dict(os.environ, OMP_NUM_THREADS="4", CCX_NPROC_EQUATION_SOLVER="4")
    done = subprocess.run([str(exe), name], cwd=job_dir, env=env, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    dat = Path(job_dir / f"{name}.dat")
    if done.returncode != 0 or not dat.is_file() or "displacements" not in dat.read_text():
        pytest.fail(f"CalculiX did not finish: exit {done.returncode}\n{done.stdout[-2000:]}")
    return dat.read_text()


def _problem(traction):
    """A short clamped bar pulled and sheared at its free end, so that plasticity spreads unevenly from the clamp."""
    mesh = box_mesh((0.1, 0.02, 0.02), (8, 2, 2))
    fixed_nodes = mesh.face_nodes(1)
    fixed = np.concatenate([face_dofs(mesh, 1, k) for k in range(3)])
    f_ext = traction_vector(mesh, 2, traction)
    return mesh, fixed_nodes, fixed, f_ext


#: Tension plus bending that yields the clamped end only, and a heavier load that yields nearly everything.
MODERATE = (200e6, 0.0, 6e6)
HEAVY = (270e6, 0.0, 14e6)


def _compare(model: str, nlgeom: bool, traction=MODERATE, name: str = "moderate"):
    mesh, fixed_nodes, fixed, f_ext = _problem(traction)
    text = _run_ccx(f"plastic_{'nlgeom' if nlgeom else 'small'}_{name}", _deck(mesh, fixed_nodes, f_ext, nlgeom))
    u_ccx = _last_block(text, " displacements", 4)[:, 1:]
    s_ccx = _last_block(text, " stresses", 8)[:, 2:].reshape(mesh.n_tets, 4, 6)[..., [0, 1, 2, 3, 5, 4]]  # ccx prints xy, xz, yz
    p_ccx = _last_block(text, " equivalent plastic strain", 3)[:, 2].reshape(mesh.n_tets, 4)
    step = 1.0 / INCREMENTS
    res = solve_nonlinear(mesh, {1: STEEL}, f_ext=f_ext, fixed_dofs=fixed, model=model,
                          options=NonlinearOptions(initial_increment=step, max_increment=step))
    assert len(res.steps) == INCREMENTS
    last = res.steps[-1]
    d_u = np.abs(res.u - u_ccx).max() / np.abs(u_ccx).max()
    d_s = np.abs(last.elem_fields["stress_ip"] - s_ccx).max() / np.abs(s_ccx).max()
    d_p = np.abs(res.state.peeq - p_ccx).max() / p_ccx.max()
    print(f"{model} vs CalculiX{' NLGEOM' if nlgeom else ''}: {mesh.n_tets} elements, max peeq {p_ccx.max():.4e} "
          f"({int((p_ccx > 0).sum())} of {p_ccx.size} points plastic), max |u| {np.abs(u_ccx).max():.4e} m; "
          f"relative differences: displacement {d_u:.2e}, stress {d_s:.2e}, peeq {d_p:.2e}")
    return d_u, d_s, d_p, p_ccx


@pytest.mark.parametrize("name, traction", [("moderate", MODERATE), ("heavy", HEAVY)])
def test_small_strain_plasticity_matches_calculix_on_the_same_mesh(name, traction):
    d_u, d_s, d_p, p_ccx = _compare("j2_small", nlgeom=False, traction=traction, name=name)
    assert 0 < (p_ccx > 0).sum() < p_ccx.size  # part of the bar yields, part stays elastic
    assert d_u < CCX_DISPLACEMENT_TOL
    assert d_s < CCX_STRESS_TOL
    assert d_p < CCX_PEEQ_TOL


@pytest.mark.parametrize("name, traction", [("moderate", MODERATE), ("heavy", HEAVY)])
def test_finite_strain_plasticity_against_calculix_nlgeom(name, traction):
    """Two different finite-strain formulations: log-strain space here, multiplicative F = Fe Fp in CalculiX."""
    d_u, d_s, d_p, _ = _compare("j2_log", nlgeom=True, traction=traction, name=name)
    assert d_u < CCX_NLGEOM_TOL
    assert d_p < CCX_NLGEOM_TOL


def test_st_venant_kirchhoff_matches_calculix_nlgeom_elastic():
    """CalculiX uses St. Venant-Kirchhoff for *ELASTIC with NLGEOM: a cantilever bent to a third of its length."""
    mesh, fixed_nodes, fixed, f_ext = _problem((0.0, 0.0, 600e6))
    text = _run_ccx("elastic_nlgeom", _deck(mesh, fixed_nodes, f_ext, nlgeom=True, plastic=False))
    u_ccx = _last_block(text, " displacements", 4)[:, 1:]
    s_ccx = _last_block(text, " stresses", 8)[:, 2:].reshape(mesh.n_tets, 4, 6)[..., [0, 1, 2, 3, 5, 4]]
    elastic = Material(name="elastic", youngs_modulus=E, poisson_ratio=NU, density=7850.0)
    step = 1.0 / INCREMENTS
    res = solve_nonlinear(mesh, {1: elastic}, f_ext=f_ext, fixed_dofs=fixed, model="svk",
                          options=NonlinearOptions(initial_increment=step, max_increment=step))
    d_u = np.abs(res.u - u_ccx).max() / np.abs(u_ccx).max()
    d_s = np.abs(res.steps[-1].elem_fields["stress_ip"] - s_ccx).max() / np.abs(s_ccx).max()
    print(f"svk vs CalculiX NLGEOM elastic: tip deflection {np.abs(u_ccx[:, 2]).max():.4e} m of 0.1 m; "
          f"relative differences: displacement {d_u:.2e}, Cauchy stress {d_s:.2e}")
    assert np.abs(u_ccx[:, 2]).max() > 0.02  # a large rotation
    assert d_u < CCX_DISPLACEMENT_TOL
    assert d_s < CCX_STRESS_TOL
