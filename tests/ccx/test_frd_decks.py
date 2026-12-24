"""Hand-written CalculiX decks and a runner, shared by the .frd and .dat parser tests.

This module holds helpers only (no tests). Decks are built on ``box_mesh`` with node id = index + 1 and
element id = index + 1, so the parser tests need no other engine. Runs land in ``scratch/ccx_results/runs``
and are cached for the test session.
"""

from __future__ import annotations

import functools
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fea.core.config import settings
from fea.core.mesh import Mesh
from fea.core.testing import box_mesh

RUN_ROOT = settings().root / "scratch" / "ccx_results" / "runs"
CCX_THREADS = 4  # threads per CalculiX run in tests

# Material used by the structural decks (SI).
E_MOD = 200.0e9
NU = 0.3
RHO = 7800.0
COND = 50.0  # W/(m K)
SPEC_HEAT = 460.0  # J/(kg K)

BAR_SIZE = (1.0, 0.1, 0.1)
BAR_DIVS = (10, 2, 2)


@dataclass(frozen=True)
class CcxRun:
    """One finished CalculiX run."""

    name: str
    folder: Path
    mesh: Mesh

    @property
    def frd(self) -> Path:
        return self.folder / f"{self.name}.frd"

    @property
    def dat(self) -> Path:
        return self.folder / f"{self.name}.dat"

    @property
    def json(self) -> Path:
        return self.folder / f"{self.name}.json"


# --------------------------------------------------------------------------- deck pieces
def _f(v: float) -> str:
    """A number for a deck. CalculiX 2.24 rejects number fields longer than 20 characters."""
    return f"{float(v):.12e}"


def _ids_lines(ids: np.ndarray, per_line: int = 16) -> str:
    ids = np.asarray(ids, dtype=np.int64)
    return "\n".join(", ".join(str(v) for v in ids[i : i + per_line]) for i in range(0, len(ids), per_line))


def model_deck(mesh: Mesh, *, material: str = "", faces: bool = True) -> str:
    """``*NODE``, ``*ELEMENT``, one node set ``NF<id>`` and one surface ``SF<id>`` per face, and the material."""
    out = ["*HEADING", "fea frd parser test", "*NODE, NSET=NALL"]
    out += [f"{i + 1}, {_f(x)}, {_f(y)}, {_f(z)}" for i, (x, y, z) in enumerate(mesh.nodes.tolist())]
    out.append("*ELEMENT, TYPE=C3D10, ELSET=EALL")
    out += [f"{i + 1}, " + ", ".join(str(n + 1) for n in row) for i, row in enumerate(mesh.tets.tolist())]
    if faces:
        for fid in mesh.face_ids().tolist():
            out.append(f"*NSET, NSET=NF{fid}")
            out.append(_ids_lines(mesh.face_nodes(fid) + 1))
            tri = mesh.face_tris(fid)
            out.append(f"*SURFACE, NAME=SF{fid}, TYPE=ELEMENT")
            out += [f"{t + 1}, S{k + 1}" for t, k in zip(mesh.tri_tet[tri].tolist(), mesh.tri_local[tri].tolist(), strict=True)]
    out.append(material or default_material())
    out.append("*SOLID SECTION, ELSET=EALL, MATERIAL=MAT1")
    return "\n".join(out) + "\n"


def default_material() -> str:
    return (
        "*MATERIAL, NAME=MAT1\n*ELASTIC\n"
        f"{E_MOD!r}, {NU!r}\n*DENSITY\n{RHO!r}\n*EXPANSION\n1.2e-5\n"
        f"*CONDUCTIVITY\n{COND!r}\n*SPECIFIC HEAT\n{SPEC_HEAT!r}"
    )


def bar_mesh() -> Mesh:
    return box_mesh(BAR_SIZE, BAR_DIVS)


# --------------------------------------------------------------------------- runner
def run_ccx(name: str, deck: str, mesh: Mesh, *, build: str = "multisolver", timeout: float = 300.0) -> CcxRun:
    """Write ``deck`` to ``RUN_ROOT/<name>/<name>.inp``, run CalculiX there, return the run."""
    s = settings()
    exe = s.require_ccx(build)
    folder = RUN_ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob(f"{name}.*"):
        old.unlink()
    (folder / f"{name}.inp").write_text(deck, encoding="ascii")
    env = s.oracle_process_env() if build != "multisolver" else dict(os.environ)
    if build == "multisolver":
        env["CCX_JSON"] = "1"  # also write <job>.json (MultiSolver only); .frd and .dat are unchanged
    env["OMP_NUM_THREADS"] = str(CCX_THREADS)
    env["CCX_NPROC_EQUATION_SOLVER"] = str(CCX_THREADS)
    env["CCX_NPROC_RESULTS"] = str(CCX_THREADS)
    proc = subprocess.run(
        [str(exe), "-i", name], cwd=folder, env=env, capture_output=True, text=True, timeout=timeout, check=False
    )
    (folder / f"{name}.log").write_text(proc.stdout + proc.stderr, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not (folder / f"{name}.frd").is_file():
        raise RuntimeError(f"CalculiX failed on {name} (exit {proc.returncode}):\n{proc.stdout[-3000:]}\n{proc.stderr[-2000:]}")
    return CcxRun(name, folder, mesh)


# --------------------------------------------------------------------------- the cases
TENSION_P = 1.0e7  # Pa, axial traction on face x1


@functools.cache
def tension_run(build: str = "multisolver") -> CcxRun:
    """Bar in uniaxial tension with symmetry supports: the exact solution is linear."""
    mesh = bar_mesh()
    deck = model_deck(mesh) + (
        "*BOUNDARY\nNF1, 1, 1\nNF3, 2, 2\nNF5, 3, 3\n"
        "*STEP\n*STATIC\n"
        f"*DLOAD\nSF2, P, {-TENSION_P!r}\n"
        "*NODE FILE\nU, RF\n*EL FILE\nS, E\n"
        "*NODE PRINT, NSET=NF1, TOTALS=YES\nRF\n"
        "*NODE PRINT, NSET=NF2\nU\n"
        "*EL PRINT, ELSET=EALL, TOTALS=ONLY\nELSE\n"
        "*END STEP\n"
    )
    return run_ccx(f"tension_{build}", deck, mesh, build=build)


#: Imposed linear strain field (tensor components xx, yy, zz, xy, yz, zx), all different.
SHEAR_STRAIN = (1.0e-5, -2.0e-5, 3.0e-5, 4.0e-4, -5.0e-4, 6.0e-4)


def shear_displacement(x: np.ndarray) -> np.ndarray:
    """u = eps x for the symmetric strain ``SHEAR_STRAIN``."""
    exx, eyy, ezz, exy, eyz, ezx = SHEAR_STRAIN
    eps = np.array([[exx, exy, ezx], [exy, eyy, eyz], [ezx, eyz, ezz]])
    return x @ eps.T


@functools.cache
def shear_run() -> CcxRun:
    """Every boundary node moved by u = eps x: a patch test with distinct normal and shear strains."""
    mesh = box_mesh((0.2, 0.3, 0.4), (2, 2, 2))
    bnodes = np.unique(mesh.tris)
    u = shear_displacement(mesh.nodes[bnodes])
    lines = [f"{n + 1}, {d + 1}, {d + 1}, {_f(u[i, d])}" for i, n in enumerate(bnodes.tolist()) for d in range(3)]
    deck = model_deck(mesh) + (
        "*STEP\n*STATIC\n*BOUNDARY\n" + "\n".join(lines) + "\n"
        "*NODE FILE\nU, RF\n*EL FILE\nS, E, ENER\n*EL PRINT, ELSET=EALL\nS, COORD\n*END STEP\n"
    )
    return run_ccx("shear", deck, mesh)


N_MODES = 6


@functools.cache
def frequency_run() -> CcxRun:
    """Cantilever bar, first six modes."""
    mesh = bar_mesh()
    deck = model_deck(mesh) + (
        "*BOUNDARY\nNF1, 1, 3\n"
        f"*STEP\n*FREQUENCY\n{N_MODES}\n"
        "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    )
    return run_ccx("frequency", deck, mesh)


N_BUCKLE = 3


@functools.cache
def buckle_run() -> CcxRun:
    """Cantilever column under end compression, first three buckling factors."""
    mesh = bar_mesh()
    deck = model_deck(mesh) + (
        "*BOUNDARY\nNF1, 1, 3\n"
        f"*STEP\n*BUCKLE\n{N_BUCKLE}\n"
        f"*DLOAD\nSF2, P, {1.0e6!r}\n"
        "*NODE FILE\nU\n*END STEP\n"
    )
    return run_ccx("buckle", deck, mesh)


T_COLD, T_HOT = 300.0, 400.0


@functools.cache
def heat_run() -> CcxRun:
    """Steady conduction along the bar: T fixed on faces x0 and x1, linear T, uniform flux."""
    mesh = bar_mesh()
    deck = model_deck(mesh) + (
        "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 300.0\n"
        "*STEP\n*HEAT TRANSFER, STEADY STATE\n"
        f"*BOUNDARY\nNF1, 11, 11, {T_COLD!r}\nNF2, 11, 11, {T_HOT!r}\n"
        "*NODE FILE\nNT, RFL\n*EL FILE\nHFL\n"
        "*NODE PRINT, NSET=NF1, TOTALS=YES\nRFL\n"
        "*END STEP\n"
    )
    return run_ccx("heat", deck, mesh)


NL_INC = 0.25
SIGMA_Y = 2.0e8  # Pa


@functools.cache
def plastic_run() -> CcxRun:
    """Bar in tension past yield with fixed increments of 0.25: four increments, PEEQ at the end."""
    mesh = bar_mesh()
    material = (
        "*MATERIAL, NAME=MAT1\n*ELASTIC\n"
        f"{E_MOD!r}, {NU!r}\n*PLASTIC\n{SIGMA_Y!r}, 0.0\n{2 * SIGMA_Y!r}, 0.1\n*DENSITY\n{RHO!r}"
    )
    deck = model_deck(mesh, material=material) + (
        "*BOUNDARY\nNF1, 1, 1\nNF3, 2, 2\nNF5, 3, 3\n"
        f"*STEP, INC=100\n*STATIC, DIRECT\n{NL_INC!r}, 1.0\n"
        f"*DLOAD\nSF2, P, {-1.5 * SIGMA_Y!r}\n"
        "*NODE FILE\nU, RF\n*EL FILE\nS, E, PEEQ, ENER\n"
        "*NODE PRINT, NSET=NF1, TOTALS=YES\nRF\n"
        "*EL PRINT, ELSET=EALL, TOTALS=ONLY\nELSE\n"
        "*END STEP\n"
    )
    return run_ccx("plastic", deck, mesh)


@functools.cache
def binary_run() -> CcxRun:
    """The tension bar again, written with *NODE OUTPUT / *ELEMENT OUTPUT (binary .frd)."""
    mesh = bar_mesh()
    deck = model_deck(mesh) + (
        "*BOUNDARY\nNF1, 1, 1\nNF3, 2, 2\nNF5, 3, 3\n"
        "*STEP\n*STATIC\n"
        f"*DLOAD\nSF2, P, {-TENSION_P!r}\n"
        "*NODE OUTPUT\nU, RF\n*ELEMENT OUTPUT\nS, E\n*END STEP\n"
    )
    return run_ccx("binary", deck, mesh)


@functools.cache
def subset_run() -> CcxRun:
    """Reaction forces written only for the support set: the RF block has missing nodes."""
    mesh = bar_mesh()
    deck = model_deck(mesh) + (
        "*BOUNDARY\nNF1, 1, 1\nNF3, 2, 2\nNF5, 3, 3\n"
        "*STEP\n*STATIC\n"
        f"*DLOAD\nSF2, P, {-TENSION_P!r}\n"
        "*NODE FILE\nU\n*NODE FILE, NSET=NF1\nRF\n*END STEP\n"
    )
    return run_ccx("subset", deck, mesh)


@functools.cache
def zoo_run() -> CcxRun:
    """The tension bar with many element outputs, to see every block name CalculiX writes."""
    mesh = bar_mesh()
    deck = model_deck(mesh) + (
        "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 293.0\n"
        "*BOUNDARY\nNF1, 1, 1\nNF3, 2, 2\nNF5, 3, 3\n"
        "*STEP\n*STATIC\n"
        f"*DLOAD\nSF2, P, {-TENSION_P!r}\n"
        "*NODE FILE\nU, RF, NT\n*EL FILE\nS, E, ME, PEEQ, ENER, ZZS, ERR\n*END STEP\n"
    )
    return run_ccx("zoo", deck, mesh)


def two_box_mesh() -> Mesh:
    """Two unit-area boxes stacked in z, not connected. Faces 1..6 on the lower box, 7..12 on the upper."""
    a = box_mesh((0.2, 0.2, 0.1), (2, 2, 1))
    b = box_mesh((0.2, 0.2, 0.1), (2, 2, 1), origin=(0.0, 0.0, 0.1))
    n = a.n_nodes
    return Mesh(
        nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + n]),
        tet_body=np.concatenate([a.tet_body, b.tet_body + 1]), tris=np.vstack([a.tris, b.tris + n]),
        tri_face=np.concatenate([a.tri_face, b.tri_face + 6]), tri_tet=np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]),
        tri_local=np.concatenate([a.tri_local, b.tri_local]),
    )


CONTACT_P = 1.0e6  # Pa on the top of the upper box


@functools.cache
def contact_run() -> CcxRun:
    """Upper box pressed onto the lower one through penalty surface-to-surface contact."""
    mesh = two_box_mesh()
    deck = model_deck(mesh) + (
        "*SURFACE INTERACTION, NAME=SI1\n*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n1.0e13\n"
        "*CONTACT PAIR, INTERACTION=SI1, TYPE=SURFACE TO SURFACE\nSF11, SF6\n"
        "*BOUNDARY\nNF5, 3, 3\nNF1, 1, 1\nNF7, 1, 1\nNF3, 2, 2\nNF9, 2, 2\n"
        "*STEP, INC=100\n*STATIC\n0.5, 1.0\n"
        f"*DLOAD\nSF12, P, {CONTACT_P!r}\n"
        "*NODE FILE\nU, RF\n*EL FILE\nS\n*CONTACT FILE\nCDIS, CSTR, CELS\n"
        "*CONTACT PRINT\nCSTR, CDIS\n*END STEP\n"
    )
    return run_ccx("contact", deck, mesh)


BEND_KAPPA = 1.0e-3  # 1/m


def bending_displacement(x: np.ndarray) -> np.ndarray:
    """Pure bending about z (beam along x): sigma_xx = -E kappa y, every other stress zero."""
    kappa = BEND_KAPPA
    return np.column_stack([
        -kappa * x[:, 0] * x[:, 1],
        0.5 * kappa * (x[:, 0] ** 2 + NU * (x[:, 1] ** 2 - x[:, 2] ** 2)),
        kappa * NU * x[:, 1] * x[:, 2],
    ])


@functools.cache
def bending_run() -> CcxRun:
    """Every boundary node moved by the pure-bending field: stress varies linearly in y inside each element."""
    mesh = box_mesh((1.0, 0.1, 0.1), (4, 2, 2), origin=(0.0, -0.05, -0.05))
    bnodes = np.unique(mesh.tris)
    u = bending_displacement(mesh.nodes[bnodes])
    lines = [f"{n + 1}, {d + 1}, {d + 1}, {_f(u[i, d])}" for i, n in enumerate(bnodes.tolist()) for d in range(3)]
    deck = model_deck(mesh) + (
        "*STEP\n*STATIC\n*BOUNDARY\n" + "\n".join(lines) + "\n"
        "*NODE FILE\nU\n*EL FILE\nS\n*EL PRINT, ELSET=EALL\nS, COORD\n*END STEP\n"
    )
    return run_ccx("bending", deck, mesh)
