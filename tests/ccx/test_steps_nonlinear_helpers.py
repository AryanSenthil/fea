"""Helpers for the nonlinear CalculiX tests: a hand-written model part, a runner and small readers.

This file holds no tests. It exists so the step and contact tests need nobody else's engine: the model
part of the deck (nodes, elements, the agreed sets and surfaces, materials) is written here in the
conventions of ``fea.ccx.names``, CalculiX is started with ``subprocess``, and the ``.dat`` and ``.sta``
files are read with a few lines of NumPy.
"""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fea.ccx import names
from fea.core.config import settings
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import MaterialAssignment, StudySpec

SCRATCH = settings().root / "scratch" / "ccx_steps_nonlinear"
#: Wall-clock limit of one CalculiX run in the tests, seconds.
RUN_TIMEOUT_S = 300.0
CCX_THREADS = 4


# ------------------------------------------------------------------ meshes
def merge_meshes(parts: list[Mesh]) -> Mesh:
    """Join meshes that share no nodes into one ``Mesh``; face ids must already be distinct."""
    nodes, tets, tet_body, tris, tri_face, tri_tet, tri_local = [], [], [], [], [], [], []
    node_offset = tet_offset = 0
    for part in parts:
        nodes.append(part.nodes)
        tets.append(part.tets + node_offset)
        tet_body.append(part.tet_body)
        tris.append(part.tris + node_offset)
        tri_face.append(part.tri_face)
        tri_tet.append(part.tri_tet + tet_offset)
        tri_local.append(part.tri_local)
        node_offset += part.n_nodes
        tet_offset += part.n_tets
    mesh = Mesh(
        nodes=np.vstack(nodes), tets=np.vstack(tets), tet_body=np.concatenate(tet_body),
        tris=np.vstack(tris), tri_face=np.concatenate(tri_face), tri_tet=np.concatenate(tri_tet),
        tri_local=np.concatenate(tri_local), meta={"mesher": "merge_meshes"},
    )
    mesh.validate()
    return mesh


def shift_faces(mesh: Mesh, offset: int) -> Mesh:
    """Return the same mesh with every CAD face id raised by ``offset``."""
    return Mesh(
        nodes=mesh.nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris,
        tri_face=mesh.tri_face + offset, tri_tet=mesh.tri_tet, tri_local=mesh.tri_local, meta=dict(mesh.meta),
    )


def two_blocks(side: float = 0.02, height: float = 0.01, lower=(2, 2, 1), upper=(3, 3, 1), gap: float = 0.0) -> Mesh:
    """Two stacked blocks with separate nodes: body 1 (faces 1-6) below body 2 (faces 7-12).

    The interface is face 6 (top of the lower block) against face 11 (bottom of the upper block); the
    default divisions give meshes that do not match across it.
    """
    from fea.core.testing import box_mesh

    low = box_mesh((side, side, height), lower, body=1)
    up = shift_faces(box_mesh((side, side, height), upper, origin=(0.0, 0.0, height + gap), body=2), 6)
    return merge_meshes([low, up])


# ------------------------------------------------------------------ studies
def faces(*ids: int) -> FacesById:
    """A resolved face selector."""
    return FacesById(ids=list(ids))


def make_study(study_type: str, materials: dict[int, Material], **fields) -> StudySpec:
    """A resolved ``StudySpec`` with one material assignment per body."""
    assignments = [MaterialAssignment(bodies=BodiesById(ids=[body]), material=material)
                   for body, material in sorted(materials.items())]
    return StudySpec(name=fields.pop("name", "test"), type=study_type, materials=assignments, **fields)


def full_deck(mesh: Mesh, materials: dict[int, Material], study: StudySpec, deck, *, extra_step: str = "") -> str:
    """Hand-written model part plus the cards of a ``NonlinearDeck``; ``extra_step`` goes before ``*END STEP``."""
    step = insert_before_end_step(deck.step_text, extra_step) if extra_step else deck.step_text
    return model_cards(mesh, materials, plasticity=study.nonlinear.plasticity) + deck.model_cards + step


# ------------------------------------------------------------- model cards
def _rows(values, per_line: int = 12) -> list[str]:
    values = [str(int(v)) for v in values]
    return [", ".join(values[i : i + per_line]) for i in range(0, len(values), per_line)]


def material_cards(index: int, material: Material, *, plasticity: bool) -> list[str]:
    """``*MATERIAL`` block of one assignment: elastic, density and, if asked, the hardening curve."""
    out = [f"*MATERIAL, NAME={names.material_name(index)}", "*ELASTIC",
           f"{material.youngs_modulus:.12e}, {material.poisson_ratio:.12e}",
           "*DENSITY", f"{material.density:.12e}"]
    if plasticity:
        curve = material.plastic_curve
        if curve is None and material.yield_strength is not None:
            curve = [(material.yield_strength, 0.0)]
        if curve:
            out.append("*PLASTIC")
            out += [f"{stress:.12e}, {strain:.12e}" for stress, strain in curve]
    return out


def model_cards(mesh: Mesh, materials: dict[int, Material], *, plasticity: bool = True) -> str:
    """The model part of a deck in the conventions of ``fea.ccx.names`` (what ``fea.ccx.model`` writes)."""
    out = ["*HEADING", "nonlinear step test", f"*NODE, NSET={names.ALL_NODES}"]
    out += [f"{i + 1}, {x:.12e}, {y:.12e}, {z:.12e}" for i, (x, y, z) in enumerate(mesh.nodes)]
    out.append(f"*ELEMENT, TYPE=C3D10, ELSET={names.ALL_ELEMENTS}")
    out += [f"{e + 1}, " + ", ".join(str(int(n) + 1) for n in tet) for e, tet in enumerate(mesh.tets)]
    for face in mesh.face_ids():
        out.append(f"*NSET, NSET={names.face_node_set(int(face))}")
        out += _rows(mesh.face_nodes(face) + 1)
        out.append(f"*SURFACE, NAME={names.face_surface(int(face))}, TYPE=ELEMENT")
        idx = mesh.face_tris(face)
        out += [f"{int(mesh.tri_tet[i]) + 1}, S{int(mesh.tri_local[i]) + 1}" for i in idx]
    for index, body in enumerate(sorted(materials)):
        out.append(f"*ELSET, ELSET={names.body_element_set(body)}")
        out += _rows(mesh.body_tets(body) + 1)
        out += material_cards(index, materials[body], plasticity=plasticity)
        out.append(f"*SOLID SECTION, ELSET={names.body_element_set(body)}, MATERIAL={names.material_name(index)}")
    return "\n".join(out) + "\n"


def boundary_cards(entries: list[tuple], amplitude: str | None = None) -> str:
    """``*BOUNDARY`` lines from (face id or node index array, first dof, last dof[, value]) entries."""
    head = "*BOUNDARY" + (f", AMPLITUDE={amplitude}" if amplitude else "")
    out = [head]
    for entry in entries:
        target, first, last, *value = entry
        tail = f", {value[0]:.12e}" if value else ""
        if isinstance(target, (int, np.integer)):
            out.append(f"{names.face_node_set(int(target))}, {first}, {last}{tail}")
        else:
            out += [f"{int(n) + 1}, {first}, {last}{tail}" for n in np.atleast_1d(target)]
    return "\n".join(out) + "\n"


def pressure_cards(face_id: int, pressure: float, amplitude: str | None = None) -> str:
    """A pressure on one CAD face (``*DSLOAD``); positive pushes into the body."""
    head = "*DSLOAD" + (f", AMPLITUDE={amplitude}" if amplitude else "")
    return f"{head}\n{names.face_surface(face_id)}, P, {pressure:.12e}\n"


def traction_cards(mesh: Mesh, face_id: int, force: tuple[float, float, float], amplitude: str | None = None) -> str:
    """A total force spread as a uniform traction on a flat, straight-sided face (consistent ``*CLOAD``).

    For a straight TRI6 a uniform traction puts one third of the triangle's load on each mid-edge node
    and nothing on the corners.
    """
    idx = mesh.face_tris(face_id)
    area, _ = mesh.tri_areas_normals(idx)
    load = np.zeros((mesh.n_nodes, 3))
    share = (area / area.sum() / 3.0)[:, None] * np.asarray(force, dtype=np.float64)[None, :]
    for local in (3, 4, 5):
        np.add.at(load, mesh.tris[idx, local], share)
    head = "*CLOAD" + (f", AMPLITUDE={amplitude}" if amplitude else "")
    out = [head]
    for node in np.flatnonzero(np.abs(load).sum(axis=1) > 0.0):
        out += [f"{node + 1}, {dof + 1}, {load[node, dof]:.12e}" for dof in range(3) if load[node, dof] != 0.0]
    return "\n".join(out) + "\n"


def print_cards(node_sets: list[str] = (), reaction_sets: list[str] = (), element_keys: str = "S, E, PEEQ") -> str:
    """``.dat`` requests the tests read: nodal displacements, reaction totals and integration-point values."""
    out = []
    for name in node_sets:
        out += [f"*NODE PRINT, NSET={name}", "U"]
    for name in reaction_sets:
        out += [f"*NODE PRINT, NSET={name}, TOTALS=ONLY", "RF"]
    if element_keys:
        out += [f"*EL PRINT, ELSET={names.ALL_ELEMENTS}", element_keys]
    return "\n".join(out) + "\n"


def insert_before_end_step(step_text: str, cards: str, which: int = 0) -> str:
    """Put extra step cards just before the ``*END STEP`` of step ``which`` (0-based)."""
    parts = step_text.split("*END STEP")
    parts[which] = parts[which] + cards
    return "*END STEP".join(parts)


# ------------------------------------------------------------------ running
@dataclass
class CcxRun:
    """One finished CalculiX run."""

    workdir: Path
    job: str
    returncode: int
    stdout: str
    wall_s: float
    blocks: list[DatBlock] = field(default_factory=list)
    increments: list[tuple[int, int, int, int, float, float, float]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and "Job finished" in self.stdout and "*ERROR" not in self.stdout

    @property
    def n_increments(self) -> int:
        """Converged increments."""
        return sum(1 for row in self.increments if row[2] > 0)

    @property
    def n_cutbacks(self) -> int:
        """Attempts that did not converge and were repeated with a smaller increment."""
        return sum(1 for row in self.increments if row[2] < 0)

    @property
    def step_times(self) -> list[float]:
        """Step time at the end of each converged increment."""
        return [row[5] for row in self.increments if row[2] > 0]

    @property
    def n_iterations(self) -> int:
        return int(sum(row[3] for row in self.increments))

    def find(self, title: str, set_name: str | None = None) -> list[DatBlock]:
        """Blocks of the ``.dat`` file whose title starts with ``title`` (and belong to ``set_name``)."""
        return [b for b in self.blocks if b.title.startswith(title) and (set_name is None or b.set_name == set_name.upper())]

    def last(self, title: str, set_name: str | None = None) -> DatBlock:
        return self.find(title, set_name)[-1]

    def summary(self) -> str:
        return (f"{self.job}: {self.n_increments} increments, {self.n_cutbacks} cutbacks, "
                f"{self.n_iterations} iterations, {self.wall_s:.2f} s")


@dataclass
class DatBlock:
    """One table of the ``.dat`` file."""

    title: str
    set_name: str
    time: float
    data: np.ndarray  # one row per printed line, the leading integer columns included


_HEADER = re.compile(r"^\s*(?P<title>[A-Za-z].*?)\s*\bfor\s+(?:set\s+(?P<set>\S+)\s+)?and\s+time\s+(?P<time>\S+)\s*$")
_HEADER_STAT = re.compile(r"^\s*(?P<title>statistics)\s+for\s+slave\s+set\s+(?P<set>[^,\s]+),.*?and\s+time\s+(?P<time>\S+)\s*$")
_HEADER_ALL = re.compile(r"^\s*(?P<title>[A-Za-z].*?)\s*\bfor\s+all\s+.*?and\s+time\s+(?P<time>\S+)\s*$")


def read_dat(path: Path) -> list[DatBlock]:
    """Read every table of a CalculiX ``.dat`` file."""
    blocks: list[DatBlock] = []
    title = set_name = None
    when = 0.0
    rows: list[list[float]] = []

    def flush() -> None:
        if title is not None:
            width = max((len(r) for r in rows), default=0)
            data = np.array([r + [np.nan] * (width - len(r)) for r in rows], dtype=np.float64).reshape(len(rows), width)
            blocks.append(DatBlock(title, set_name or "", when, data))

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _HEADER_STAT.match(line) or _HEADER_ALL.match(line) or _HEADER.match(line)
        if match:
            flush()
            title, when, rows = match.group("title").strip(), float(match.group("time")), []
            set_name = (match.groupdict().get("set") or "").upper()
            continue
        if title is None or not line.strip():
            continue
        try:
            rows.append([float(tok) for tok in line.split() if tok not in ("L",)])
        except ValueError:
            continue
    flush()
    return blocks


def read_sta(path: Path) -> list[tuple[int, int, int, int, float, float, float]]:
    """Rows of the ``.sta`` file: step, increment, attempt, iterations, total time, step time, increment size.

    A failed attempt is flagged by CalculiX with a ``U`` after the attempt number; it is returned with a
    negative attempt number so cutbacks can be counted.
    """
    out = []
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        tok = line.split()
        if len(tok) >= 7 and tok[0].isdigit():
            failed = tok[2].endswith("U")
            attempt = int(tok[2].rstrip("U"))
            out.append((int(tok[0]), int(tok[1]), -attempt if failed else attempt, int(tok[3]),
                        float(tok[4]), float(tok[5]), float(tok[6])))
    return out


def run_deck(deck: str, job: str, *, threads: int = CCX_THREADS, timeout: float = RUN_TIMEOUT_S) -> CcxRun:
    """Write ``deck`` to ``scratch/ccx_steps_nonlinear/<job>/<job>.inp`` and run the MultiSolver build on it."""
    import os

    exe = settings().require_ccx("multisolver")
    workdir = SCRATCH / job
    workdir.mkdir(parents=True, exist_ok=True)
    for old in workdir.glob(f"{job}.*"):
        old.unlink()
    (workdir / f"{job}.inp").write_text(deck, encoding="utf-8")
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    env["CCX_NPROC_STIFFNESS"] = str(threads)
    started = time.perf_counter()
    done = subprocess.run([str(exe), "-i", job], cwd=workdir, env=env, capture_output=True, text=True,
                          timeout=timeout, check=False)
    wall = time.perf_counter() - started
    (workdir / f"{job}.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    run = CcxRun(workdir, job, done.returncode, done.stdout + done.stderr, wall)
    dat = workdir / f"{job}.dat"
    if dat.is_file():
        run.blocks = read_dat(dat)
    run.increments = read_sta(workdir / f"{job}.sta")
    return run


# ----------------------------------------------------------------- reading
def node_table(block: DatBlock, n_nodes: int) -> np.ndarray:
    """Spread a nodal table (node id, values...) over all nodes; missing nodes are NaN."""
    out = np.full((n_nodes, block.data.shape[1] - 1), np.nan)
    out[block.data[:, 0].astype(int) - 1] = block.data[:, 1:]
    return out


def contact_totals(block: DatBlock) -> dict[str, np.ndarray | float]:
    """Unpack a ``*CONTACT PRINT`` ``CF`` statistics table: force on the slave surface, area, normal and shear force."""
    d = block.data
    return {"force": d[0, :3], "moment": d[0, 3:6], "area": float(d[3, 0]), "normal": float(d[3, 1]), "shear": float(d[3, 2])}


def ip_values(block: DatBlock) -> np.ndarray:
    """Values of an integration-point table without the element and point columns."""
    return block.data[:, 2:]
