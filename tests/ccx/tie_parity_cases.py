"""The same tied joint in CalculiX (``*TIE``) and in the in-house engine: meshes, studies, decks and runs. No tests here.

The decks are written by hand with ``model_cards`` of ``test_steps_nonlinear_helpers.py``; the product's deck writers
are not used, because its linear decks take no contact. Every tie names the dependent side the in-house planner chose
(``plan_ties``) as its slave surface, and carries ``ADJUST=NO``, so CalculiX moves no node.

Nodal values, frequencies and load factors are read from the JSON file of the MultiSolver build (11 digits), values at
the integration points from the ``.dat`` file (7 digits).
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import test_steps_nonlinear_helpers as h

from fea.ccx import names
from fea.ccx.dat import DatData, ip_stress, read_ccx_json, read_dat
from fea.core.config import settings
from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh
from fea.core.study import Contact, StudySpec
from fea.core.testing import box_mesh
from fea.fem.assembly import assemble_stiffness
from fea.fem.loads import assemble_loads
from fea.fem.mpc import TiedConstraints
from fea.fem.recovery import strain_stress_ip
from fea.fem.shape import tri6_shape, tri_rule_degree
from fea.fem.ties import build_tied_constraints, plan_ties
from fea.solvers import solve_linear

E, NU, DENSITY, SY = 200e9, 0.3, 7800.0, 250e6
STEEL = Material(name="steel", youngs_modulus=E, poisson_ratio=NU, density=DENSITY)
HARDENING = Material(name="hardening steel", youngs_modulus=E, poisson_ratio=NU, density=DENSITY,
                     plastic_curve=[(SY, 0.0), (SY + 10e9, 1.0)])
SIDE, HEIGHT = 0.02, 0.01  # m: ``h.two_blocks``
#: Faces of ``h.two_blocks`` and ``column``: the base, the two sides of the joint and the top.
BASE, LOWER_TOP, UPPER_BOTTOM, TOP = 5, 6, 11, 12
THREADS = 2
RUN_TIMEOUT_S = 300.0


# ------------------------------------------------------------------------------------------- meshes and studies
def column(thickness: float, half: float, lower, upper) -> Mesh:
    """A square bar along z in two halves of length ``half`` with separate nodes, face 6 under face 11."""
    low = box_mesh((thickness, thickness, half), lower, body=1)
    up = box_mesh((thickness, thickness, half), upper, origin=(0.0, 0.0, half), body=2)
    return h.merge_meshes([low, h.shift_faces(up, 6)])


def overhanging(shift: float) -> Mesh:
    """Blocks of 4 x 4 (below) and 2 x 2 divisions; the upper one is moved by ``shift`` along x, so the lower one reaches
    out from under it by that much and its nodes lie ``shift`` beside the edges of the upper facets."""
    low = box_mesh((SIDE, SIDE, HEIGHT), (4, 4, 1), body=1)
    up = box_mesh((SIDE, SIDE, HEIGHT), (2, 2, 1), origin=(shift, 0.0, HEIGHT), body=2)
    return h.merge_meshes([low, h.shift_faces(up, 6)])


def irregular(seed: int, lower=(3, 3, 1), upper=(4, 4, 1), amount: float = 0.25) -> Mesh:
    """``h.two_blocks`` with every corner node moved at random by up to ``amount`` of a cell inside its face, its edge or
    its block, and the mid-side nodes put back in the middle of the straight edges."""
    rng = np.random.default_rng(seed)
    parts = []
    for body, divisions, bottom in ((1, lower, 0.0), (2, upper, HEIGHT)):
        mesh = box_mesh((SIDE, SIDE, HEIGHT), divisions, origin=(0.0, 0.0, bottom), body=body)
        x = mesh.nodes.copy()
        corners = np.unique(mesh.tets[:, :4])
        move = rng.uniform(-amount, amount, (corners.size, 3)) * np.array([SIDE, SIDE, HEIGHT]) / divisions
        for axis, (low, high) in enumerate(((0.0, SIDE), (0.0, SIDE), (bottom, bottom + HEIGHT))):
            at = x[corners, axis]
            move[(np.abs(at - low) < 1e-9) | (np.abs(at - high) < 1e-9), axis] = 0.0
        x[corners] += move
        x[mesh.tets[:, 4:]] = x[mesh.tets[:, TET_EDGES]].mean(axis=2)
        mesh = replace(mesh, nodes=x, meta=dict(mesh.meta))
        mesh.validate()
        parts.append(mesh if body == 1 else h.shift_faces(mesh, 6))
    return h.merge_meshes(parts)


def edge_clearance(mesh: Mesh, study: StudySpec) -> float:
    """Smallest distance of a dependent node from an edge of a facet of the other side, as a share of the mean length of
    those edges. A node that lies on an edge does not count."""
    plan = plan_ties(mesh, study)[0]
    tris = mesh.tris[mesh.face_tris(list(plan.faces_independent))]
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    start, along = mesh.nodes[edges[:, 0]], mesh.nodes[edges[:, 1]] - mesh.nodes[edges[:, 0]]
    length = np.linalg.norm(along, axis=1)
    off = mesh.nodes[plan.nodes][:, None] - start[None]
    at = np.clip(np.einsum("nej,ej->ne", off, along) / length**2, 0.0, 1.0)
    distance = np.linalg.norm(off - at[..., None] * along, axis=2)
    return float(distance[distance > 1e-9 * SIDE].min() / length.mean())


def bending_load(mesh: Mesh, face: int, moment: float) -> np.ndarray:
    """Nodal forces (n_dof,) of a traction along z on a flat face that grows linearly with x and adds up to no force and to
    ``moment`` (N m) about the y axis."""
    rs, weight = tri_rule_degree(4)
    shape = tri6_shape(rs)
    tris = mesh.tris[mesh.face_tris(face)]
    x = mesh.nodes[tris]
    twice_area = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    arm = np.einsum("qa,ea->eq", shape, x[:, :, 0])
    share = np.einsum("e,q->eq", twice_area, weight)
    arm = arm - (share * arm).sum() / share.sum()
    traction = -moment * arm / (share * arm**2).sum()
    out = np.zeros((mesh.n_nodes, 3))
    np.add.at(out[:, 2], tris, np.einsum("eq,eq,qa->ea", share, traction, shape))
    return out.reshape(-1)


def tied_study(study_type: str = "static", *, material: Material = STEEL, supports=(), loads=(), a=LOWER_TOP, b=UPPER_BOTTOM,
               extra: dict | None = None, **fields) -> StudySpec:
    """A resolved study of two bodies of one material, bonded between face ``a`` and face ``b``."""
    study = h.make_study(study_type, {1: material, 2: material}, supports=list(supports), loads=list(loads),
                         contacts=[Contact(kind="bonded", faces_a=h.faces(a), faces_b=h.faces(b))], **fields)
    study.solver.extra.update(extra or {})
    return study


def materials_of(study: StudySpec) -> dict[int, Material]:
    """Body id -> material of a ``tied_study``."""
    return {int(body): item.material for item in study.materials for body in item.bodies.ids}


# ----------------------------------------------------------------------------------------------- the in-house side
@dataclass(eq=False)
class Tied:
    """A linear static answer across a tie: displacement and reaction (n_nodes, 3), stress (n_tets, 4, 6)."""

    constraints: TiedConstraints
    K: object
    u: np.ndarray
    reaction: np.ndarray
    stress: np.ndarray


def solve_tied(mesh: Mesh, study: StudySpec, load: np.ndarray | None = None) -> Tied:
    """The linear static chain of the engine with the joint tied; ``load`` (n_dof,) in the place of the study's loads."""
    materials = materials_of(study)
    constraints = build_tied_constraints(mesh, study)
    assert isinstance(constraints, TiedConstraints)
    K = assemble_stiffness(mesh, materials)
    f = assemble_loads(mesh, study, materials) if load is None else load
    K_ff, f_f = constraints.reduce(K, f)
    result = solve_linear(K_ff, f_f, backend="superlu", fallback=False)
    assert result.converged
    u = constraints.expand(result.x)
    _, stress = strain_stress_ip(mesh, materials, u)
    return Tied(constraints, K, u.reshape(-1, 3), np.asarray(constraints.reactions(K, u, f)).reshape(-1, 3), stress)


# ---------------------------------------------------------------------------------------------- the CalculiX side
def tie_card(mesh: Mesh, study: StudySpec, *, adjust: bool = False) -> str:
    """``*TIE`` with the dependent side of ``plan_ties`` as the slave, within the position tolerance of that plan.

    ``adjust`` leaves ``ADJUST=NO`` out: CalculiX then moves the slave nodes onto the other side.
    """
    plan = plan_ties(mesh, study)[0]
    return (f"*TIE, NAME=TIE1, POSITION TOLERANCE={plan.tolerance:.12e}{'' if adjust else ', ADJUST=NO'}\n"
            f"{names.face_surface(plan.faces_dependent[0])}, {names.face_surface(plan.faces_independent[0])}\n")


def load_cards(load: np.ndarray) -> str:
    """A load vector (n_dof,) as ``*CLOAD``, one line for every value that is not zero."""
    rows = np.asarray(load, dtype=np.float64).reshape(-1, 3)
    return "*CLOAD\n" + "".join(f"{n + 1}, {d + 1}, {rows[n, d]:.13e}\n" for n, d in zip(*np.nonzero(rows), strict=True))


def step(procedure: str, *cards: str, head: str = "") -> str:
    """One ``*STEP`` with the procedure lines and the cards."""
    return f"*STEP{head}\n{procedure}\n" + "".join(cards) + "*END STEP\n"


#: Newton in CalculiX goes on until residual and correction are at round-off, so what is left is not where it stopped.
TIGHT = ("*CONTROLS, PARAMETERS=FIELD\n1.E-9, 1.E-9, , , 0.02, 1.E-5, 1.E-3, 1.E-8\n"
         "*CONTROLS, PARAMETERS=TIME INCREMENTATION\n4, 8, 9, 40, 10, 4, , 5, ,\n0.25, 0.5, 0.75, 0.85, , , 1.5,\n")


def output_cards(*, points: str = "", nodes: str = "U, RF") -> str:
    """Prints of nodal values of all nodes and of ``points`` (``S`` or ``S, PEEQ``) at the integration points."""
    out = f"*NODE PRINT, NSET={names.ALL_NODES}\n{nodes}\n"
    return out + (f"*EL PRINT, ELSET={names.ALL_ELEMENTS}\n{points}\n" if points else "")


@dataclass(eq=False)
class Run:
    """A finished CalculiX run: its log, the ``.dat`` tables and the JSON tables."""

    folder: Path
    returncode: int
    log: str
    dat: DatData | None
    json: DatData | None

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and "Job finished" in self.log and "*ERROR" not in self.log

    @property
    def left_out(self) -> int:
        """Dofs CalculiX says it left out of the tie because something else holds them."""
        return self.log.count("no tied constraint is generated")

    def nodal(self, name: str, n_nodes: int, step: int | None = None) -> np.ndarray:
        """The last nodal table ``name`` (of a step, when given), (n_nodes, 3); a node that is not printed is NaN."""
        assert self.json is not None
        table = [t for t in self.json.tables if t.name == name and not t.total and step in (None, t.step)][-1]
        out = np.full((n_nodes, 3), np.nan)
        out[table.ids[:, 0] - 1] = table.values
        return out

    def stress(self, mesh: Mesh) -> np.ndarray:
        """The last stresses, (n_tets, 4, 6) in the order of the engine."""
        assert self.dat is not None
        return ip_stress([t for t in self.dat.tables if t.name == "stresses"][-1], mesh)

    def plastic_strain(self, mesh: Mesh) -> np.ndarray:
        """The last equivalent plastic strains, (n_tets, 4)."""
        assert self.dat is not None
        table = [t for t in self.dat.tables if t.name == "equivalent plastic strain"][-1]
        out = np.full((mesh.n_tets, 4), np.nan)
        out[table.ids[:, 0] - 1, table.ids[:, 1] - 1] = table.values[:, 0]
        return out


def run_ccx(folder: Path, deck: str, job: str = "tie") -> Run:
    """Run a deck in ``folder`` with the MultiSolver build and read what it printed."""
    exe = settings().require_ccx("multisolver")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{job}.inp").write_text(deck, encoding="utf-8")
    env = {**os.environ, "OMP_NUM_THREADS": str(THREADS), "CCX_NPROC_STIFFNESS": str(THREADS), "CCX_JSON": "1"}
    done = subprocess.run([str(exe), "-i", job], cwd=folder, env=env, capture_output=True, text=True, timeout=RUN_TIMEOUT_S, check=False)
    dat, js = folder / f"{job}.dat", folder / f"{job}.json"
    return Run(folder, done.returncode, done.stdout + done.stderr, read_dat(dat) if dat.is_file() and dat.stat().st_size else None,
               read_ccx_json(js) if js.is_file() else None)


def deck(mesh: Mesh, study: StudySpec, *steps: str, tie: str | None = None, plasticity: bool = False) -> str:
    """Model part (by hand), the ``*TIE`` of ``tie_card`` and the steps."""
    return h.model_cards(mesh, materials_of(study), plasticity=plasticity) + (tie_card(mesh, study) if tie is None else tie) + "".join(steps)


# ------------------------------------------------------------------------------------------------------ measures
def apart(got: np.ndarray, want: np.ndarray) -> float:
    """Largest difference as a share of the largest value wanted. A value that is missing (NaN) fails every gate."""
    return float(np.abs(np.asarray(got) - np.asarray(want)).max() / np.abs(want).max())


def recovered_weights(mesh: Mesh, study: StudySpec, folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, Run]:
    """The equations CalculiX makes of ``*TIE``, read off its answers: ``(slave nodes, master nodes, weights)`` and the run.

    One step for every three master nodes: all master nodes are held, one of them moved by one in x, the next in y, the
    next in z. A tied node then moves by the weight it gives to that master, so each step shows three columns of the
    weights. A node that CalculiX leaves out of the tie does not follow: its row does not add up to one.
    """
    plan = plan_ties(mesh, study)[0]
    slave, master = mesh.face_nodes(plan.faces_dependent[0]), mesh.face_nodes(plan.faces_independent[0])
    columns = -(-master.size // 3)
    steps = []
    for k in range(columns):
        values = np.zeros((master.size, 3))
        for axis, column_ in enumerate(range(3 * k, min(3 * k + 3, master.size))):
            values[column_, axis] = 1.0
        held = "".join(f"{n + 1}, {d + 1}, {d + 1}, {values[i, d]:.1f}\n" for i, n in enumerate(master) for d in range(3))
        steps.append(step("*STATIC", f"*BOUNDARY\n{held}", output_cards(nodes="U")))
    run = run_ccx(folder, deck(mesh, study, *steps))
    assert run.ok, run.log[-2000:]
    weights = np.full((slave.size, master.size), np.nan)
    for k in range(columns):
        u = run.nodal("displacements", mesh.n_nodes, step=k + 1)[slave]
        for axis, column_ in enumerate(range(3 * k, min(3 * k + 3, master.size))):
            weights[:, column_] = u[:, axis]
    return slave, master, weights, run
