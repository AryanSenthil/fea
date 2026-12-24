"""CalculiX runs of the linear step writers against closed-form answers.

Until ``fea.ccx.model`` exists the model part of each deck is written here by hand (``hand_model``):
``*NODE`` with id = index + 1, ``*ELEMENT, TYPE=C3D10``, and the agreed set and surface names.
Numbers come from the MultiSolver JSON (``CCX_JSON=1``, 11 significant digits) where it has them, else
from the ``.dat`` file (7 significant digits); each check states which and its tolerance.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from fea.ccx import names
from fea.ccx.bc import fmt
from fea.ccx.steps_linear import build_steps
from fea.core.config import settings
from fea.core.geometry import FacesById
from fea.core.materials import Material, get_material
from fea.core.mesh import Mesh
from fea.core.study import (
    Convection,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    MaterialAssignment,
    PressureLoad,
    Radiation,
    StudySpec,
    TemperatureChange,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem.elemgeom import tet_geometry
from fea.fem.shape import tet10_shape, tet_rule_degree

pytestmark = pytest.mark.ccx

STEEL = get_material("steel")
#: Relative tolerance for checks read from the JSON (11 significant digits).
TOL_JSON = 1e-8
#: Relative tolerance for checks read from the .dat file (7 significant digits).
TOL_DAT = 1e-6
SIGMA_SB = 5.670374419e-8
#: Test-only output: element stresses at the integration points.
S_PRINT = "*EL PRINT, ELSET=EALL\nS\n"


# ============================================================================ deck and run helpers
def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def study(type_: str, **kw) -> StudySpec:
    return StudySpec(name="t", type=type_, materials=[MaterialAssignment(material=kw.pop("material", STEEL))], **kw)


def hand_model(mesh: Mesh, materials: dict[int, Material]) -> str:
    """The model part of a deck, written the way ``fea.ccx.model`` is agreed to write it."""

    def rows(ids):
        ids = [str(i) for i in ids]
        return "".join(",".join(ids[k : k + 16]) + "\n" for k in range(0, len(ids), 16))

    out = [f"*NODE, NSET={names.ALL_NODES}\n"]
    out += [f"{i + 1},{fmt(x)},{fmt(y)},{fmt(z)}\n" for i, (x, y, z) in enumerate(mesh.nodes.tolist())]
    out.append(f"*ELEMENT, TYPE=C3D10, ELSET={names.ALL_ELEMENTS}\n")
    out += [f"{e + 1}," + ",".join(str(n + 1) for n in t) + "\n" for e, t in enumerate(mesh.tets.tolist())]
    for b in mesh.body_ids().tolist():
        out += [f"*ELSET, ELSET={names.body_element_set(b)}\n", rows((mesh.body_tets([b]) + 1).tolist())]
    for f in mesh.face_ids().tolist():
        out += [f"*NSET, NSET={names.face_node_set(f)}\n", rows((mesh.face_nodes([f]) + 1).tolist())]
        idx = mesh.face_tris([f])
        out.append(f"*SURFACE, NAME={names.face_surface(f)}, TYPE=ELEMENT\n")
        out += [f"{t + 1},S{k + 1}\n" for t, k in zip(mesh.tri_tet[idx].tolist(), mesh.tri_local[idx].tolist(), strict=True)]
    for i, b in enumerate(mesh.body_ids().tolist()):
        m = materials[b]
        out.append(f"*MATERIAL, NAME={names.material_name(i)}\n*ELASTIC\n{fmt(m.youngs_modulus)},{fmt(m.poisson_ratio)}\n")
        out.append(f"*DENSITY\n{fmt(m.density)}\n")
        if m.thermal_expansion is not None:
            out.append(f"*EXPANSION, ZERO={fmt(m.reference_temperature)}\n{fmt(m.thermal_expansion)}\n")
        if m.conductivity is not None:
            out.append(f"*CONDUCTIVITY\n{fmt(m.conductivity)}\n")
        if m.specific_heat is not None:
            out.append(f"*SPECIFIC HEAT\n{fmt(m.specific_heat)}\n")
        out.append(f"*SOLID SECTION, ELSET={names.body_element_set(b)}, MATERIAL={names.material_name(i)}\n")
    return "".join(out)


def add_prints(steps: str, text: str, step: int = -1) -> str:
    """Insert extra output requests before the ``*END STEP`` of one step (test-only output)."""
    parts = steps.split("*END STEP\n")
    parts[step - 1] += text  # step n is parts[n - 1]; the last step is parts[-2]
    return "*END STEP\n".join(parts)


@dataclass
class Run:
    workdir: Path
    job: str
    data: dict | None
    dat: str
    stdout: str

    # -------------------------------------------------------------- .dat blocks per step
    def dat_blocks(self, step: int) -> list[tuple[str, str, list[list[float]]]]:
        """``(name, set, rows)`` of every ``... for set X and time t`` block in one step of the .dat file."""
        chunks = re.split(r"\n\s*S T E P\s+(\d+)\s*\n", self.dat)
        text = dict(zip(map(int, chunks[1::2]), chunks[2::2], strict=True)).get(step, "")
        blocks = []
        lines = text.splitlines()
        i = 0
        while i < len(lines):
            m = re.match(r"\s*(.+?) for set (\S+) and time", lines[i])
            if not m:
                i += 1
                continue
            name, set_name, rows = m.group(1).strip(), m.group(2), []
            i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            while i < len(lines) and lines[i].strip():
                try:
                    rows.append([float(v) for v in lines[i].split()])
                except ValueError:
                    break
                i += 1
            blocks.append((name, set_name, rows))
        return blocks

    def dat_block(self, step: int, prefix: str, set_name: str) -> np.ndarray:
        for name, s, rows in self.dat_blocks(step):
            if name.startswith(prefix) and s == set_name.upper():
                return np.array(rows)
        raise KeyError(f"no '{prefix}' block for set {set_name} in step {step}")

    # -------------------------------------------------------------- JSON (high precision)
    def json_set(self, step: int, set_name: str, field: str, kind: str = "node_sets") -> dict | None:
        """One printed set of the JSON output (its last increment; a buckle step keeps only its last mode)."""
        if not self.data:
            return None
        for s in self.data.get("steps", []):
            if s.get("step_number") == step and s.get("increments"):
                entry = s["increments"][-1].get(kind, {}).get(f"{set_name.upper()}{'N' if kind == 'node_sets' else 'E'}_{field}")
                return entry
        return None

    def node_values(self, step: int, set_name: str, field: str, dat_prefix: str) -> tuple[np.ndarray, np.ndarray, float]:
        """``(node indices, values, tolerance)`` of a ``*NODE PRINT`` request, from JSON when present."""
        entry = self.json_set(step, set_name, field)
        if entry is not None:
            return np.array(entry["nodes"]) - 1, np.array(entry["values"], dtype=float), TOL_JSON
        rows = self.dat_block(step, dat_prefix, set_name)
        return rows[:, 0].astype(int) - 1, rows[:, 1:], TOL_DAT

    def total(self, step: int, set_name: str, field: str, dat_prefix: str) -> tuple[np.ndarray, float]:
        """Total of a ``TOTALS`` print (the .dat fallback gives the step's first such block)."""
        entry = self.json_set(step, set_name, field)
        if entry is not None and "total" in entry:
            return np.array(entry["total"], dtype=float), TOL_JSON
        return self.dat_block(step, dat_prefix, set_name)[0], TOL_DAT

    def element_stress(self, step: int) -> tuple[np.ndarray, float]:
        """Stresses of the first integration point of each element (JSON), or of all points (.dat)."""
        entry = self.json_set(step, names.ALL_ELEMENTS, "S", kind="element_sets")
        if entry is not None:
            return np.array([v["s"] for v in entry["values"]], dtype=float), TOL_JSON
        return self.dat_block(step, "stresses", names.ALL_ELEMENTS)[:, 2:], TOL_DAT

    def table(self, title: str) -> np.ndarray:
        """Rows that start with an integer after a spaced-out title such as 'E I G E N V A L U E'."""
        start = self.dat.find(title)
        assert start >= 0, f"'{title}' not found in the .dat file"
        rows = []
        for line in self.dat[start:].splitlines()[1:]:
            parts = line.split()
            if parts and re.fullmatch(r"\d+", parts[0]):
                try:
                    rows.append([float(v) for v in parts])
                except ValueError:
                    break
            elif rows and not line.strip():
                break
        return np.array(rows)


def run_ccx(deck: str, workdir: Path, job: str = "job") -> Run:
    """Run CalculiX MultiSolver on a deck and return its outputs; fail the test on any CalculiX error."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / f"{job}.inp").write_text(deck, encoding="ascii")
    env = dict(os.environ, CCX_JSON="1", OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"))
    proc = subprocess.run([str(settings().require_ccx())] + ["-i", job], cwd=workdir, capture_output=True,
                          text=True, env=env, timeout=600)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "*ERROR" not in out, f"CalculiX failed (rc={proc.returncode}):\n{out[-3000:]}"
    jpath = workdir / f"{job}.json"
    data = json.loads(jpath.read_text()) if jpath.is_file() else None
    return Run(workdir, job, data, (workdir / f"{job}.dat").read_text(), out)


def run_with_model(spec: StudySpec, mesh: Mesh, materials: dict[int, Material], steps: str, workdir: Path) -> Run:
    """Write the deck with ``fea.ccx.model`` and run it with ``fea.ccx.runner`` (builder C1's engine)."""
    model = pytest.importorskip("fea.ccx.model")
    runner = pytest.importorskip("fea.ccx.runner")
    model.write_deck(workdir / "job.inp", mesh, spec, materials, steps)
    result = runner.run_ccx(workdir, "job", threads=4)
    jpath = workdir / "job.json"
    data = json.loads(jpath.read_text()) if jpath.is_file() else None
    return Run(workdir, "job", data, (workdir / "job.dat").read_text(), Path(result.log_path).read_text())


@pytest.fixture(params=["hand", "model"])
def deck(request) -> str:
    """Who writes the model part: the hand-written helper here, or ``fea.ccx.model`` when it exists."""
    if request.param == "model":
        pytest.importorskip("fea.ccx.model")
        pytest.importorskip("fea.ccx.runner")
    return request.param


def solve(deck: str, spec: StudySpec, mesh: Mesh, tmp_path: Path, *, materials: dict[int, Material] | None = None,
          extra: str = "", step: int = -1) -> Run:
    """Build the steps with ``build_steps`` (plus test-only output requests) and run the deck."""
    materials = materials or {int(b): get_material(spec.materials[0].material) for b in mesh.body_ids()}
    steps = build_steps(spec, mesh, materials)
    if extra:
        steps = add_prints(steps, extra, step)
    tmp_path.mkdir(parents=True, exist_ok=True)
    if deck == "model":
        return run_with_model(spec, mesh, materials, steps, tmp_path)
    return run_ccx(hand_model(mesh, materials) + steps, tmp_path)


def assert_close(actual, expected, rel: float, scale: float | None = None, what: str = "") -> float:
    """Assert ``|actual - expected| <= rel * scale`` everywhere; returns the measured relative error."""
    actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    scale = float(np.abs(expected).max()) if scale is None else scale
    err = float(np.abs(actual - expected).max()) / scale
    print(f"[measured] {what}: relative error {err:.2e} (tolerance {rel:.0e})")
    assert err <= rel, f"{what}: relative error {err:.3e} > {rel:.1e}"
    return err


# =================================================================================== static
L, B, H = 2.0, 0.5, 0.4  # bar along x
BAR = dict(size=(L, B, H), divisions=(4, 1, 1))
E, NU, ALPHA = STEEL.youngs_modulus, STEEL.poisson_ratio, STEEL.thermal_expansion
SLIDE = [Frictionless(faces=faces("x0")), Frictionless(faces=faces("y0")), Frictionless(faces=faces("z0"))]


def _uniaxial_checks(run: Run, mesh: Mesh, sigma: float):
    """Uniform uniaxial stress sigma along x on the bar: displacements at x = L and every element's stress."""
    nodes, u, tol = run.node_values(1, "NF2", "U", "displacements")
    x = mesh.nodes[nodes]
    expect = np.column_stack([sigma / E * x[:, 0], -NU * sigma / E * x[:, 1], -NU * sigma / E * x[:, 2]])
    err_u = assert_close(u, expect, tol, what="displacement")
    s, tol_s = run.element_stress(1)
    expect_s = np.zeros_like(s)
    expect_s[:, 0] = sigma
    err_s = assert_close(s, expect_s, tol_s, scale=abs(sigma), what="stress")
    total, tol_r = run.total(1, "NF1", "RF", "total force")
    err_r = assert_close(total, [-sigma * B * H, 0, 0], tol_r, scale=abs(sigma) * B * H, what="reaction")
    return err_u, err_s, err_r


def test_bar_tension_by_force(tmp_path, deck):
    mesh = box_mesh(**BAR)
    F = 1.0e5
    spec = study("static", supports=SLIDE, loads=[ForceLoad(faces=faces("x1"), vector=(F, 0.0, 0.0))])
    run = solve(deck, spec, mesh, tmp_path, extra="*NODE PRINT, NSET=NF2\nU\n" + S_PRINT)
    _uniaxial_checks(run, mesh, F / (B * H))


def test_bar_tension_by_pressure(tmp_path, deck):
    mesh = box_mesh(**BAR)
    p = 3.0e6
    spec = study("static", supports=SLIDE, loads=[PressureLoad(faces=faces("x1"), magnitude=-p)])
    run = solve(deck, spec, mesh, tmp_path, extra="*NODE PRINT, NSET=NF2\nU\n" + S_PRINT)
    _uniaxial_checks(run, mesh, p)  # negative pressure pulls: tension


def test_bar_tension_by_displacement(tmp_path, deck):
    mesh = box_mesh(**BAR)
    d = 1.0e-4
    spec = study("static", supports=[*SLIDE, Displacement(faces=faces("x1"), ux=d)])
    run = solve(deck, spec, mesh, tmp_path, extra="*NODE PRINT, NSET=NF2\nU\n" + S_PRINT)
    _uniaxial_checks(run, mesh, E * d / L)


def test_oblique_force_reaction(tmp_path, deck):
    mesh = box_mesh(**BAR)
    F = np.array([300.0, -400.0, 1200.0])
    spec = study("static", supports=[Fixed(faces=faces("x0"))], loads=[ForceLoad(faces=faces("x1"), vector=tuple(F))])
    run = solve(deck, spec, mesh, tmp_path)
    total, tol = run.total(1, "NF1", "RF", "total force")
    assert_close(total, -F, tol, scale=float(np.linalg.norm(F)), what="reaction")


def _consistent_gravity(mesh: Mesh, rho: float, g: np.ndarray) -> np.ndarray:
    """Consistent nodal gravity forces (n, 3), integrated here independently of the code under test."""
    pts, w = tet_rule_degree(5)
    _, wdet, _ = tet_geometry(mesh.nodes, mesh.tets, pts, w)
    share = np.bincount(mesh.tets.ravel(), weights=(wdet @ tet10_shape(pts)).ravel(), minlength=mesh.n_nodes)
    return rho * np.outer(share, g)


def test_gravity_reaction_is_the_weight(tmp_path, deck):
    mesh = box_mesh((0.3, 0.2, 0.5), (2, 2, 3))
    g = np.array([0.0, 0.0, -9.80665])
    spec = study("static", supports=[Fixed(faces=faces("z0"))], loads=[Gravity(acceleration=tuple(g))])
    run = solve(deck, spec, mesh, tmp_path)
    weight = STEEL.density * 0.3 * 0.2 * 0.5 * g
    f = _consistent_gravity(mesh, STEEL.density, g)
    on_support = f[mesh.face_nodes([BOX_FACES["z0"]])].sum(axis=0)
    # CalculiX's RF is the external force at a node: reaction plus the gravity share of the support nodes.
    total, tol = run.total(1, "NF5", "RF", "total force")
    assert_close(total, -weight + on_support, tol, scale=float(np.linalg.norm(weight)), what="weight reaction")
    mass = run.dat_block(1, "total mass", names.ALL_ELEMENTS)[0, 0]
    assert_close(mass, STEEL.density * 0.03, TOL_DAT, what="mass")


def _rotation() -> np.ndarray:
    a, b, c = 0.4, -0.7, 1.1
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def test_frictionless_oblique_planes_give_uniaxial_stress(tmp_path, deck):
    mesh = box_mesh(**BAR)
    R = _rotation()
    mesh.nodes = mesh.nodes @ R.T  # every face is now oblique
    p = 2.0e6
    spec = study("static", supports=SLIDE, loads=[PressureLoad(faces=faces("x1"), magnitude=-p)])
    run = solve(deck, spec, mesh, tmp_path, extra="*NODE PRINT, NSET=NALL\nU\n" + S_PRINT)
    steps_text = (tmp_path / "job.inp").read_text()
    assert "*EQUATION" in steps_text
    # stress: p along the rotated x axis
    sig = R @ np.diag([p, 0.0, 0.0]) @ R.T
    s, tol = run.element_stress(1)
    expect = np.array([sig[0, 0], sig[1, 1], sig[2, 2], sig[0, 1], sig[0, 2], sig[1, 2]])  # .dat/JSON order xx yy zz xy xz yz
    assert_close(s, np.tile(expect, (len(s), 1)), tol, scale=p, what="rotated stress")
    # displacement u = R eps R^T x with eps = diag(1, -nu, -nu) p / E in the local frame
    nodes, u, tol_u = run.node_values(1, "NALL", "U", "displacements")
    eps = R @ np.diag([1.0, -NU, -NU]) @ R.T * p / E
    assert_close(u, mesh.nodes[nodes] @ eps.T, tol_u, what="rotated displacement")
    total, tol_r = run.total(1, "NF1", "RF", "total force")
    assert_close(total, -p * B * H * R[:, 0], tol_r, scale=p * B * H, what="reaction on the oblique face")


def test_free_block_uniform_heating_is_stress_free(tmp_path, deck):
    mesh = box_mesh((0.4, 0.3, 0.2), (2, 2, 1))
    dT = 80.0
    spec = study("static", supports=SLIDE, loads=[TemperatureChange(delta=dT)])
    run = solve(deck, spec, mesh, tmp_path, extra="*NODE PRINT, NSET=NALL\nU\n" + S_PRINT)
    nodes, u, tol = run.node_values(1, "NALL", "U", "displacements")
    assert_close(u, ALPHA * dT * mesh.nodes[nodes], tol, what="free growth")
    s, tol_s = run.element_stress(1)
    assert_close(s, np.zeros_like(s), tol_s, scale=E * ALPHA * dT, what="free stress")


@pytest.mark.parametrize("restraint", ["all_faces", "axial"])
def test_restrained_block_heating(tmp_path, deck, restraint):
    mesh = box_mesh((0.4, 0.3, 0.2), (2, 2, 1))
    dT = 50.0
    if restraint == "all_faces":  # u = 0 everywhere: hydrostatic -E alpha dT / (1 - 2 nu)
        sup = [Frictionless(faces=faces("x0", "x1", "y0", "y1", "z0", "z1"))]
        sx = sy = -E * ALPHA * dT / (1.0 - 2.0 * NU)
    else:  # only x restrained: uniaxial -E alpha dT
        sup = [Frictionless(faces=faces("x0", "x1")), Frictionless(faces=faces("y0")), Frictionless(faces=faces("z0"))]
        sx, sy = -E * ALPHA * dT, 0.0
    spec = study("static", supports=sup, loads=[TemperatureChange(delta=dT)])
    run = solve(deck, spec, mesh, tmp_path, extra=S_PRINT)
    s, tol = run.element_stress(1)
    expect = np.tile([sx, sy, sy, 0.0, 0.0, 0.0], (len(s), 1))
    assert_close(s, expect, tol, scale=E * ALPHA * dT, what=restraint)


# ================================================================================ frequency
def test_cantilever_first_bending_frequency(tmp_path, deck):
    Lb, h = 1.0, 0.05
    mesh = box_mesh((Lb, h, h), (20, 2, 2))
    spec = study("modal", supports=[Fixed(faces=faces("x0"))], modal={"n_modes": 4})
    run = solve(deck, spec, mesh, tmp_path)
    table = run.table("E I G E N V A L U E   O U T P U T")
    f1 = table[0, 3]  # mode, eigenvalue, rad/time, cycles/time
    inertia, area = h**4 / 12.0, h * h
    beam = 1.875104068711961**2 / (2 * math.pi) * math.sqrt(E * inertia / (STEEL.density * area * Lb**4))
    rel = abs(f1 - beam) / beam
    print(f"[measured] cantilever f1 {f1:.4f} Hz, beam theory {beam:.4f} Hz, {rel:.3%}")
    assert rel < 0.02, f"f1 {f1:.4f} Hz vs beam theory {beam:.4f} Hz ({rel:.2%})"
    assert "P A R T I C I P A T I O N" in run.dat


# ================================================================================= buckling
def test_euler_column_buckling(tmp_path, deck):
    Lc, h = 1.0, 0.04
    mesh = box_mesh((h, h, Lc), (2, 2, 20))
    P = 1.0e4
    spec = study("buckling", supports=[Fixed(faces=faces("z0"))],
                 loads=[ForceLoad(faces=faces("z1"), vector=(0.0, 0.0, -P))], buckling={"n_modes": 2})
    run = solve(deck, spec, mesh, tmp_path)
    factor = run.table("B U C K L I N G   F A C T O R   O U T P U T")[0, 1]
    euler = math.pi**2 * E * h**4 / 12.0 / (4.0 * Lc**2) / P  # fixed-free column
    rel = abs(factor - euler) / euler
    print(f"[measured] buckling factor {factor:.5f}, Euler {euler:.5f}, {rel:.3%}")
    assert rel < 0.03, f"buckling factor {factor:.4f} vs Euler {euler:.4f} ({rel:.2%})"
    # the buckle step also writes the static state under the reference load: its block comes first in
    # the .dat (the JSON keeps only the last mode of a buckle step)
    total = run.dat_block(1, "total force", "NF5")[0]
    assert_close(total, [0.0, 0.0, P], TOL_DAT, scale=P, what="reference-load reaction")


# ============================================================================ heat transfer
LS = 0.5  # slab thickness along x
SLAB = dict(size=(LS, 0.2, 0.1), divisions=(4, 2, 1))
K = STEEL.conductivity


def _temps(run: Run, mesh: Mesh, step: int = 1):
    nodes, t, tol = run.node_values(step, "NALL", "NT", "temperatures")
    return mesh.nodes[nodes, 0], t[:, 0], tol


def test_slab_fixed_temperatures(tmp_path, deck):
    mesh = box_mesh(**SLAB)
    t0, t1 = 300.0, 400.0
    spec = study("thermal", thermal=[FixedTemperature(faces=faces("x0"), temperature=t0),
                                     FixedTemperature(faces=faces("x1"), temperature=t1)])
    run = solve(deck, spec, mesh, tmp_path, extra="*NODE PRINT, NSET=NALL\nNT\n")
    x, t, tol = _temps(run, mesh)
    assert_close(t, t0 + (t1 - t0) * x / LS, tol, what="linear profile")
    q = K * (t1 - t0) / LS * 0.2 * 0.1  # W through the slab, leaving at x0
    total, tol_r = run.total(1, "NF1", "RFL", "total heat generation")
    assert_close(total[0], -q, tol_r, what="heat flow at x0")


def test_slab_flux_and_film(tmp_path, deck):
    mesh = box_mesh(**SLAB)
    q, h, tinf = 5.0e3, 25.0, 290.0
    spec = study("thermal", thermal=[HeatFluxLoad(faces=faces("x0"), flux=q),
                                     Convection(faces=faces("x1"), coefficient=h, ambient_temperature=tinf)])
    run = solve(deck, spec, mesh, tmp_path, extra="*NODE PRINT, NSET=NALL\nNT\n")
    x, t, tol = _temps(run, mesh)
    t_end = tinf + q / h
    assert_close(t, t_end + q * (LS - x) / K, tol, what="flux + film profile")


def test_slab_internal_heat(tmp_path, deck):
    mesh = box_mesh(**SLAB)
    t0, power = 300.0, 1.0e4
    vol = LS * 0.2 * 0.1
    spec = study("thermal", thermal=[FixedTemperature(faces=faces("x0", "x1"), temperature=t0),
                                     InternalHeat(power=power)])
    run = solve(deck, spec, mesh, tmp_path, extra="*NODE PRINT, NSET=NALL\nNT\n")
    x, t, tol = _temps(run, mesh)
    qv = power / vol
    assert_close(t - t0, qv * x * (LS - x) / (2 * K), tol, scale=float(t.max()), what="internal heat profile")


def test_slab_heat_flow(tmp_path, deck):
    mesh = box_mesh(**SLAB)
    t1, power = 350.0, 400.0
    spec = study("thermal", thermal=[HeatFlow(faces=faces("x0"), power=power),
                                     FixedTemperature(faces=faces("x1"), temperature=t1)])
    run = solve(deck, spec, mesh, tmp_path, extra="*NODE PRINT, NSET=NALL\nNT\n")
    x, t, tol = _temps(run, mesh)
    assert_close(t, t1 + power / (0.2 * 0.1) * (LS - x) / K, tol, what="heat flow profile")


def test_slab_radiation(tmp_path, deck):
    mesh = box_mesh(**SLAB)
    q, eps, tinf = 2.0e3, 0.8, 300.0
    spec = study("thermal", thermal=[HeatFluxLoad(faces=faces("x0"), flux=q),
                                     Radiation(faces=faces("x1"), emissivity=eps, ambient_temperature=tinf)],
                 thermal_options={"initial_temperature": 400.0})
    run = solve(deck, spec, mesh, tmp_path, extra="*NODE PRINT, NSET=NALL\nNT\n")
    x, t, tol = _temps(run, mesh)
    t_end = (q / (eps * SIGMA_SB) + tinf**4) ** 0.25
    assert_close(t, t_end + q * (LS - x) / K, 1e-5, what="radiation profile")


# ============================================================================ thermal stress
@pytest.mark.parametrize("rotated", [False, True], ids=["aligned", "rotated"])
def test_thermal_stress_restrained_bar(tmp_path, deck, rotated):
    """Bar heated at one end, sliding on all six faces: an exact 1D state (quadratic u_x).

    Rotated, every face is oblique, so the sliding supports are equations that are already active
    during the heat-transfer step.
    """
    mesh = box_mesh((1.0, 0.2, 0.2), (6, 1, 1))
    R = _rotation() if rotated else np.eye(3)
    mesh.nodes = mesh.nodes @ R.T
    t0, t1, tref = 300.0, 420.0, 293.15
    spec = study("thermal_stress", reference_temperature=tref,
                 thermal=[FixedTemperature(faces=faces("x0"), temperature=t0),
                          FixedTemperature(faces=faces("x1"), temperature=t1)],
                 supports=[Frictionless(faces=faces("x0", "x1", "y0", "y1", "z0", "z1"))])
    run = solve(deck, spec, mesh, tmp_path, extra="*EL PRINT, ELSET=EALL\nS, COORD\n*NODE PRINT, NSET=NALL\nNT\n", step=2)
    nodes, t, tol_t = run.node_values(2, "NALL", "NT", "temperatures")
    x_local = (mesh.nodes[nodes] @ R)[:, 0]
    assert_close(t[:, 0], t0 + (t1 - t0) * x_local, tol_t, what="temperature carried into the static step")
    lam, mu = STEEL.lame_lambda, STEEL.shear_modulus
    three_k_alpha = E * ALPHA / (1 - 2 * NU)
    sxx = -three_k_alpha * (0.5 * (t0 + t1) - tref)
    rows = run.dat_block(2, "stresses", names.ALL_ELEMENTS)
    coords = run.dat_block(2, "global coordinates", names.ALL_ELEMENTS)
    xq = (coords[:, 2:5] @ R)[:, 0]
    dT = t0 + (t1 - t0) * xq - tref
    dudx = (sxx + three_k_alpha * dT) / (lam + 2 * mu)
    syy = lam * dudx - three_k_alpha * dT
    local = np.zeros((len(xq), 3, 3))
    local[:, 0, 0], local[:, 1, 1], local[:, 2, 2] = sxx, syy, syy
    g = np.einsum("ij,pjk,lk->pil", R, local, R)
    expect = np.column_stack([g[:, 0, 0], g[:, 1, 1], g[:, 2, 2], g[:, 0, 1], g[:, 0, 2], g[:, 1, 2]])
    assert_close(rows[:, 2:], expect, TOL_DAT, scale=abs(sxx), what="thermal stress")


# ================================================================ the .frd holds what results need
def _frd_steps(run: Run, mesh: Mesh):
    frd = pytest.importorskip("fea.ccx.frd")
    return frd.to_result_steps(frd.read_frd(run.workdir / f"{run.job}.frd"), mesh)


#: The ASCII .frd writes E12.5 numbers: 6 significant digits.
TOL_FRD = 1e-5


def test_frd_static_fields(tmp_path):
    mesh = box_mesh(**BAR)
    p = 3.0e6
    spec = study("static", supports=SLIDE, loads=[PressureLoad(faces=faces("x1"), magnitude=-p)])
    steps = _frd_steps(solve("hand", spec, mesh, tmp_path), mesh)
    assert [s.kind for s in steps] == ["static"]
    f = steps[0].node_fields
    assert {"displacement", "stress", "strain", "reaction_force"} <= set(f)
    x = mesh.nodes
    assert_close(f["displacement"][:, 0], p / E * x[:, 0], TOL_FRD, what="frd displacement")
    expect = np.zeros((mesh.n_nodes, 6))
    expect[:, 0] = p
    assert_close(f["stress"], expect, TOL_FRD, scale=p, what="frd stress")
    assert_close(f["strain"][:, :3], np.tile([p / E, -NU * p / E, -NU * p / E], (mesh.n_nodes, 1)), TOL_FRD, what="frd strain")


def test_frd_thermal_and_thermal_stress_fields(tmp_path):
    mesh = box_mesh((1.0, 0.2, 0.2), (4, 1, 1))
    t0, t1 = 300.0, 400.0
    th = [FixedTemperature(faces=faces("x0"), temperature=t0), FixedTemperature(faces=faces("x1"), temperature=t1)]
    steps = _frd_steps(solve("hand", study("thermal", thermal=th), mesh, tmp_path / "heat"), mesh)
    assert [s.kind for s in steps] == ["thermal"]
    f = steps[0].node_fields
    assert_close(f["temperature"], t0 + (t1 - t0) * mesh.nodes[:, 0], TOL_FRD, what="frd temperature")
    flux = np.tile([-STEEL.conductivity * (t1 - t0), 0.0, 0.0], (mesh.n_nodes, 1))
    # measured: CalculiX writes the nodal heat flux 1.0e-5 low (4999.95 for 5000) on this slab
    assert_close(f["heat_flux"], flux, 2 * TOL_FRD, what="frd heat flux")
    spec = study("thermal_stress", thermal=th, supports=[Frictionless(faces=faces("x0", "x1", "y0", "y1", "z0", "z1"))])
    steps = _frd_steps(solve("hand", spec, mesh, tmp_path / "ts"), mesh)
    assert len(steps) == 2 and "temperature" in steps[0].node_fields
    assert {"displacement", "stress", "temperature"} <= set(steps[1].node_fields)
    sxx = -E * ALPHA / (1 - 2 * NU) * (0.5 * (t0 + t1) - spec.reference_temperature)
    # E12.5 rounding plus CalculiX's extrapolation to the nodes: measured 1.1e-5
    assert_close(steps[1].node_fields["stress"][:, 0], np.full(mesh.n_nodes, sxx), 2 * TOL_FRD, what="frd thermal stress")


def test_frd_modes_and_buckling_modes(tmp_path):
    mesh = box_mesh((1.0, 0.05, 0.05), (10, 1, 1))
    spec = study("modal", supports=[Fixed(faces=faces("x0"))], modal={"n_modes": 3})
    run = solve("hand", spec, mesh, tmp_path / "modal")
    steps = _frd_steps(run, mesh)
    freqs = run.table("E I G E N V A L U E   O U T P U T")[:, 3]
    assert [s.kind for s in steps] == ["mode"] * 3
    np.testing.assert_allclose([s.value for s in steps], freqs, rtol=TOL_FRD)
    spec = study("buckling", supports=[Fixed(faces=faces("x0"))], buckling={"n_modes": 2},
                 loads=[ForceLoad(faces=faces("x1"), vector=(-1.0e3, 0.0, 0.0))])
    run = solve("hand", spec, mesh, tmp_path / "buckle")
    steps = _frd_steps(run, mesh)
    factors = run.table("B U C K L I N G   F A C T O R   O U T P U T")[:, 1]
    assert [s.kind for s in steps] == ["static", "buckling_mode", "buckling_mode"]
    np.testing.assert_allclose([s.value for s in steps[1:]], factors, rtol=TOL_FRD)
