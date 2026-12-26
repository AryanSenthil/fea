"""Models for the tests of the low-memory route and its solvers: meshes, reduced systems, coarse spaces. No tests here.

Tests in other folders put this folder on the path first (``sys.path.append``).
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import (
    Fixed,
    ForceLoad,
    Frictionless,
    MaterialAssignment,
    StudySpec,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem.assembly import assemble_stiffness
from fea.fem.coarse import coarse_space
from fea.fem.constraints import Constraints, build_constraints
from fea.fem.loads import assemble_loads
from fea.solvers.cpu import rigid_body_modes
from fea.solvers.low_memory import LowMemory

E = 200e9  # Pa
FORCE = 1000.0  # N
X0, X1 = BOX_FACES["x0"], BOX_FACES["x1"]


@dataclass
class Model:
    """A reduced system K x = f and what the iterative solvers want to know about it."""

    mesh: Mesh
    constraints: Any  # Constraints or TiedConstraints
    K: sp.csr_array
    f: np.ndarray

    @property
    def n(self) -> int:
        return self.K.shape[0]

    @cached_property
    def modes(self) -> np.ndarray:
        return self.constraints.near_nullspace(rigid_body_modes(self.mesh.nodes))

    def coarse(self) -> sp.csr_matrix:
        return coarse_space(self.mesh, self.constraints)

    @property
    def low_memory(self) -> LowMemory:
        return LowMemory(near_nullspace=lambda: self.modes, coarse_space=self.coarse)


def steel(nu: float = 0.3) -> Material:
    return Material(name="steel", youngs_modulus=E, poisson_ratio=nu, density=7850.0)


def faces(*ids: int) -> FacesById:
    return FacesById(ids=list(ids))


def spec(supports, loads, material: Material, bodies=(1,), contacts=()) -> StudySpec:
    return StudySpec(name="low-memory", type="static", supports=supports, loads=loads, contacts=list(contacts),
                     materials=[MaterialAssignment(bodies=BodiesById(ids=[b]), material=material) for b in bodies])


def reduced(mesh: Mesh, study: StudySpec, build: Callable[..., Any] = build_constraints) -> Model:
    materials = {b: item.material for item in study.materials for b in item.bodies.ids}
    constraints = build(mesh, study)
    K, f = constraints.reduce(assemble_stiffness(mesh, materials), assemble_loads(mesh, study, materials))
    return Model(mesh, constraints, sp.csr_array(K), f)


def held(mesh: Mesh, *, nu: float = 0.3, supports=None, vector=(0.0, FORCE, FORCE)) -> Model:
    """A mesh of ``box_mesh`` kind held at its first face and pulled at the opposite one."""
    return reduced(mesh, spec(supports or [Fixed(faces=faces(X0))], [ForceLoad(faces=faces(X1), vector=vector)], steel(nu)))


def block(cells: int = 16, nu: float = 0.3) -> Model:
    """A 0.1 m cube; 16 cells per side give 104,544 unknowns."""
    return held(box_mesh((0.1, 0.1, 0.1), (cells,) * 3), nu=nu)


def plate(cells: int = 52, ratio: float = 100.0) -> Model:
    """A plate of 1 x 1 m, one element thick; 52 cells per side give 98,280 unknowns."""
    return held(box_mesh((1.0, 1.0, 1.0 / ratio), (cells, cells, 1)))


def bent_shell(thickness: float, cells=(80, 54, 1), radius: float = 0.1, size=(0.16, 0.108)) -> Model:
    """A plate bent onto a cylinder with curved elements; 80 x 54 cells give 156,960 unknowns."""
    flat = box_mesh((*size, thickness), cells)
    angle, r = flat.nodes[:, 0] / radius, radius + flat.nodes[:, 2]
    nodes = np.column_stack([r * np.sin(angle), flat.nodes[:, 1], r * np.cos(angle)])
    return held(replace(flat, nodes=nodes, meta=dict(flat.meta)))


def tied(lower=(14, 14, 7), upper=(18, 18, 9), side: float = 0.1, height: float = 0.05) -> Model:
    """Two blocks with meshes that do not match, bonded by the mortar tie: the lower one held, the upper one pulled."""
    sys.path.append(str(Path(__file__).resolve().parents[1] / "fem"))
    import tie_cases as tc

    from fea.fem.ties import build_tied_constraints

    mesh = tc.two_blocks(side, height, lower, upper)
    study = tc.tie_study([tc.bonded()], supports=[Fixed(faces=faces(5))], loads=[ForceLoad(faces=faces(12), vector=(0.0, FORCE, FORCE))])
    return reduced(mesh, study, build_tied_constraints)


def rollers(cells: int = 4) -> Model:
    """A block on three rollers."""
    sides = [Frictionless(faces=faces(BOX_FACES[k])) for k in ("x0", "y0", "z0")]
    return held(box_mesh((0.1, 0.1, 0.1), (cells,) * 3), supports=sides)


def sheared(mesh: Mesh, slope: float = 0.3) -> Mesh:
    """The mesh with its top face inclined, so that a roller there has a normal along no axis."""
    nodes = mesh.nodes.copy()
    nodes[:, 2] *= 1.0 + slope * nodes[:, 0] / nodes[:, 0].max()
    return replace(mesh, nodes=nodes, meta=dict(mesh.meta))


def oblique(cells: int = 4) -> Model:
    """A block with a roller on an inclined face, and one held face."""
    return held(sheared(box_mesh((0.1, 0.1, 0.1), (cells,) * 3)),
                supports=[Fixed(faces=faces(X0)), Frictionless(faces=faces(BOX_FACES["z1"]))])


def _by_hand(mesh: Mesh, held_nodes: np.ndarray, components: tuple[int, ...], f: np.ndarray) -> Model:
    """A model that ``build_constraints`` would refuse as not held: the unknowns are taken away here."""
    n = 3 * mesh.n_nodes
    fixed = (3 * held_nodes[:, None] + np.asarray(components)).ravel()
    free = np.setdiff1d(np.arange(n), fixed)
    T = sp.csr_array((np.ones(free.size), (free, np.arange(free.size))), shape=(n, free.size))
    none = np.zeros(0, dtype=np.int64)
    c = Constraints(n_dof=n, T=T, u0=np.zeros(n), free_dofs=free, fixed_dofs=fixed, fixed_values=np.zeros(fixed.size), general_nodes=none,
                    constrained_nodes=held_nodes)
    K, f_f = c.reduce(assemble_stiffness(mesh, {int(b): steel() for b in np.unique(mesh.tet_body)}), f)
    return Model(mesh, c, sp.csr_array(K), f_f)


def sliding(cells: int = 6) -> Model:
    """A block held in y and z only: free to slide in x, with no load that way."""
    mesh = box_mesh((0.1, 0.1, 0.1), (cells,) * 3)
    f = np.zeros(3 * mesh.n_nodes)
    f[1::3] = 1.0
    return _by_hand(mesh, mesh.face_nodes(X0), (1, 2), f)


def loose_body(cells: int = 5) -> Model:
    """A held block under load, and beside it another that nothing holds and nothing loads."""
    sys.path.append(str(Path(__file__).resolve().parents[1] / "fem"))
    import tie_cases as tc

    one = box_mesh((0.1, 0.1, 0.1), (cells,) * 3)
    two = tc.shift_faces(box_mesh((0.1, 0.1, 0.1), (cells,) * 3, origin=(0.0, 0.0, 0.5), body=2), 6)
    mesh = tc.merge_meshes([one, two])
    f = np.zeros(3 * mesh.n_nodes)
    f[3 * mesh.face_nodes(X1) + 1] = 1.0
    return _by_hand(mesh, mesh.face_nodes(X0), (0, 1, 2), f)


def pulled_bar(cells=(12, 3, 3), size=(1.0, 0.1, 0.1)) -> tuple[Model, np.ndarray]:
    """A bar of nu = 0 in tension: the system, and its closed form ``u = F x / (E A)`` on the unknowns."""
    mesh = box_mesh(size, cells)
    model = held(mesh, nu=0.0, vector=(FORCE, 0.0, 0.0))
    u = np.zeros((mesh.n_nodes, 3))
    u[:, 0] = FORCE * mesh.nodes[:, 0] / (E * size[1] * size[2])
    return model, model.constraints.T.T @ u.ravel()

