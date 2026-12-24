"""Same-mesh comparison of the in-house heat-conduction elements with CalculiX ``*HEAT TRANSFER``."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fea.core.config import settings
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.fem import thermal as th

pytestmark = pytest.mark.ccx

RUN_ROOT = Path(__file__).resolve().parents[2] / "scratch" / "fem_thermal" / "ccx"
CCX_THREADS = 4
K, RHO, C = 45.0, 7800.0, 470.0


def _mesh() -> Mesh:
    mesh = box_mesh((0.1, 0.06, 0.04), (4, 3, 2))
    rng = np.random.default_rng(7)
    nodes = mesh.nodes.copy()
    lo, hi = mesh.bbox()
    corners = np.unique(mesh.tets[:, :4])
    inner = corners[np.all((nodes[corners] > lo + 1e-9) & (nodes[corners] < hi - 1e-9), axis=1)]
    nodes[inner] += 0.002 * rng.uniform(-1, 1, (len(inner), 3))
    from fea.core.mesh import TET_EDGES

    pairs = mesh.tets[:, TET_EDGES]
    nodes[mesh.tets[:, 4:]] = 0.5 * (nodes[pairs[..., 0]] + nodes[pairs[..., 1]])
    out = Mesh(nodes=nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
               tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    out.validate()
    return out


def _deck(mesh: Mesh, step: str) -> str:
    out = ["*HEADING", "fea thermal same-mesh check", "*NODE, NSET=NALL"]
    out += [f"{i + 1}, {x!r}, {y!r}, {z!r}" for i, (x, y, z) in enumerate(mesh.nodes.tolist())]
    out.append("*ELEMENT, TYPE=C3D10, ELSET=EALL")
    out += [f"{i + 1}, " + ", ".join(str(n + 1) for n in row) for i, row in enumerate(mesh.tets.tolist())]
    for fid in range(1, 7):
        out.append(f"*NSET, NSET=NF{fid}")
        out += [f"{n + 1}," for n in mesh.face_nodes(fid).tolist()]
    out += ["*MATERIAL, NAME=MAT1", "*ELASTIC", "2.0e11, 0.3", f"*DENSITY\n{RHO!r}", f"*CONDUCTIVITY\n{K!r}",
            f"*SPECIFIC HEAT\n{C!r}", "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1",
            f"*PHYSICAL CONSTANTS, ABSOLUTE ZERO=0.0, STEFAN BOLTZMANN={th.STEFAN_BOLTZMANN!r}",
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE", "NALL, 400.0", step]
    return "\n".join(out) + "\n"


def _faces_lines(mesh: Mesh, fid: int, label: str, *values: float) -> list[str]:
    tri = mesh.face_tris(fid)
    tail = ", ".join(repr(v) for v in values)
    return [f"{t + 1}, {label}{k + 1}, {tail}" for t, k in zip(mesh.tri_tet[tri].tolist(), mesh.tri_local[tri].tolist(), strict=True)]


def _run_all(name: str, deck: str, n_nodes: int) -> tuple[list[float], list[np.ndarray]]:
    """Run CalculiX and return every printed (time, NT field) block."""
    s = settings()
    exe = s.require_ccx("multisolver")
    folder = RUN_ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob(f"{name}.*"):
        old.unlink()
    (folder / f"{name}.inp").write_text(deck, encoding="ascii")
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS=str(CCX_THREADS), CCX_NPROC_EQUATION_SOLVER=str(CCX_THREADS))
    proc = subprocess.run([str(exe), "-i", name], cwd=folder, env=env, capture_output=True, text=True, timeout=300)
    (folder / f"{name}.log").write_text(proc.stdout + proc.stderr, encoding="utf-8", errors="replace")
    assert proc.returncode == 0, proc.stdout[-2000:]
    blocks = re.split(r"temperatures for set NALL and time\s+(\S+)", (folder / f"{name}.dat").read_text())
    fields = []
    for block in blocks[2::2]:
        T = np.full(n_nodes, np.nan)
        for line in block.splitlines()[1:]:
            m = re.match(r"^\s*(\d+)\s+(\S+)\s*$", line)
            if m:
                T[int(m.group(1)) - 1] = float(m.group(2))
        assert np.isfinite(T).all()
        fields.append(T)
    return [float(x) for x in blocks[1::2]], fields


def _run(name: str, deck: str, n_nodes: int) -> np.ndarray:
    """The last printed temperature field."""
    return _run_all(name, deck, n_nodes)[1][-1]


def _study(thermal):
    return StudySpec(name="t", type="thermal", materials=[{"material": "steel"}], thermal=thermal)


def _mats():
    return {1: Material(name="m", youngs_modulus=2e11, poisson_ratio=0.3, density=RHO, conductivity=K, specific_heat=C)}


def _print_rounding(T: np.ndarray) -> np.ndarray:
    """Half a unit in the 7th significant digit: CalculiX prints NT as ``%13.6E``."""
    return 0.5 * 10.0 ** (np.floor(np.log10(np.abs(T))) - 6)


#: Agreement to within CalculiX's print rounding (ratio 1 = exactly half a unit in the last digit).
PRINT_RATIO = 1.05


def test_same_mesh_fixed_flux_body_heat():
    """Fixed temperature, surface flux and body heat: both codes integrate these exactly on straight TET10."""
    mesh = _mesh()
    q, Q = 2500.0, 4.0e5  # W/m^2 on face z1, W/m^3 everywhere
    step = "\n".join(["*STEP", "*HEAT TRANSFER, STEADY STATE", "1.0, 1.0", "*BOUNDARY", "NF1, 11, 11, 350.0",
                      "*DFLUX", *_faces_lines(mesh, 6, "S", q), f"EALL, BF, {Q!r}",
                      "*NODE PRINT, NSET=NALL", "NT", "*END STEP"])
    T_ccx = _run("fixed_flux_body", _deck(mesh, step), mesh.n_nodes)
    V = float(np.sum(mesh.corner_volumes()))
    system = th.assemble_thermal(mesh, _study([
        {"kind": "fixed_temperature", "faces": {"by": "id", "ids": [1]}, "temperature": 350.0},
        {"kind": "heat_flux", "faces": {"by": "id", "ids": [6]}, "flux": q},
        {"kind": "internal_heat", "power": Q * V}]), _mats())
    T = th.solve_steady(system)
    ratio = (np.abs(T - T_ccx) / _print_rounding(T_ccx)).max()
    print(f"ccx (fixed, flux, body heat): max |dT| {np.abs(T - T_ccx).max():.2e} K over a rise of "
          f"{np.abs(T - 350.0).max():.1f} K; {ratio:.2f} x print rounding")
    assert ratio < PRINT_RATIO


def _film_radiation_case():
    mesh = _mesh()
    step = "\n".join(["*STEP", "*HEAT TRANSFER, STEADY STATE", "1.0, 1.0", "*BOUNDARY", "NF1, 11, 11, 500.0",
                      "*FILM", *_faces_lines(mesh, 3, "F", 300.0, 40.0), *_faces_lines(mesh, 2, "F", 300.0, 40.0),
                      "*RADIATE", *_faces_lines(mesh, 4, "R", 280.0, 0.85), *_faces_lines(mesh, 6, "R", 280.0, 0.85),
                      "*NODE PRINT, NSET=NALL", "NT", "*END STEP"])
    study = _study([
        {"kind": "fixed_temperature", "faces": {"by": "id", "ids": [1]}, "temperature": 500.0},
        {"kind": "convection", "faces": {"by": "id", "ids": [3, 2]}, "coefficient": 40.0, "ambient_temperature": 300.0},
        {"kind": "radiation", "faces": {"by": "id", "ids": [4, 6]}, "emissivity": 0.85, "ambient_temperature": 280.0}])
    return mesh, _run("film_radiate", _deck(mesh, step), mesh.n_nodes), study


def test_same_mesh_convection_and_radiation():
    """Film and radiation on faces where T varies. With CalculiX's 3-point face rule the codes agree to print
    precision; our default degree-4 rule (exact on flat TRI6) differs by CalculiX's under-integration."""
    mesh, T_ccx, study = _film_radiation_case()
    parity = th.assemble_thermal(mesh, study, _mats(), surface_degree=th.CCX_SURFACE_RULE_DEGREE)
    T = th.solve_steady(parity)
    ratio = (np.abs(T - T_ccx) / _print_rounding(T_ccx)).max()
    default = th.solve_steady(th.assemble_thermal(mesh, study, _mats()))
    rel = np.abs(default - T_ccx).max() / np.abs(default - 500.0).max()
    print(f"ccx (film, radiation): ccx face rule {ratio:.2f} x print rounding; default rule max |dT| / drop {rel:.2e}")
    assert ratio < PRINT_RATIO
    assert rel < 1e-3


def test_same_mesh_transient():
    """Backward Euler with a step change of a face temperature and a film. CalculiX integrates the capacity
    with its 4-point rule and the film with its 3-point face rule; with both chosen here every step agrees."""
    mesh = _mesh()
    dt, duration = 20.0, 200.0
    step = "\n".join(["*AMPLITUDE, NAME=ONE", "0.0, 1.0, 1.0e6, 1.0", "*STEP, INC=1000", "*HEAT TRANSFER, DIRECT",
                      f"{dt!r}, {duration!r}", "*BOUNDARY, AMPLITUDE=ONE", "NF1, 11, 11, 500.0",
                      "*FILM, AMPLITUDE=ONE", *_faces_lines(mesh, 2, "F", 300.0, 40.0),
                      "*NODE PRINT, NSET=NALL", "NT", "*END STEP"])
    times, fields = _run_all("transient", _deck(mesh, step).replace("NALL, 400.0", "NALL, 300.0"), mesh.n_nodes)
    study = _study([
        {"kind": "fixed_temperature", "faces": {"by": "id", "ids": [1]}, "temperature": 500.0},
        {"kind": "convection", "faces": {"by": "id", "ids": [2]}, "coefficient": 40.0, "ambient_temperature": 300.0}])
    system = th.assemble_thermal(mesh, study, _mats(), surface_degree=th.CCX_SURFACE_RULE_DEGREE)
    C = th.assemble_capacity(mesh, _mats(), rule_points=4)
    run = th.solve_transient(system, C, initial=300.0, duration=duration, dt=dt)
    assert np.allclose(run.times[1:], times, rtol=1e-12)
    ratio = max((np.abs(T - Tc) / _print_rounding(Tc)).max() for T, Tc in zip(run.temperatures[1:], fields, strict=True))
    exact_capacity = th.solve_transient(system, th.assemble_capacity(mesh, _mats()), initial=300.0, duration=duration, dt=dt)
    rel = np.abs(exact_capacity.temperatures[-1] - fields[-1]).max() / 200.0
    print(f"ccx transient: {len(times)} steps, worst {ratio:.2f} x print rounding; "
          f"with the exact 15-point capacity the last step differs by {rel:.2e} of the 200 K step")
    assert ratio < PRINT_RATIO
