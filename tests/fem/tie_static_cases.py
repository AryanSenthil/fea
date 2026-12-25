"""The linear static solve across a tie, its reference, and the studies of ``test_ties_static.py``. No tests here.

``solve_static`` is the chain of ``fea.studies.inhouse_structural`` (supports, stiffness and loads, reduction, solve,
expansion, reactions, stress), with the constraints made by ``build_tied_constraints`` and nothing of the study layer.

``saddle_point`` is what it is compared with: the full stiffness with one multiplier per held dof and per tied dof. It
shares nothing with ``fea.fem.mpc`` or ``fea.fem.ties``: the weights come from ``tie_oracle`` (its own shape functions,
its own cutting, its own integration), the rows are written down here, and the held dofs are read off the faces.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import tie_cases as tc
import tie_oracle as oracle

from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import Contact, StudySpec
from fea.fem.assembly import assemble_stiffness
from fea.fem.constraints import Constraints
from fea.fem.loads import assemble_loads
from fea.fem.recovery import strain_stress_ip
from fea.fem.ties import build_tied_constraints
from fea.solvers import solve_linear
from fea.solvers.base import SolveResult

SIDE, HEIGHT = 0.02, 0.01  # m: ``tc.two_blocks``
AREA = SIDE**2
E, NU = tc.STEEL.youngs_modulus, tc.STEEL.poisson_ratio
#: Steel that does not widen when it is pulled: plane sections stay as they are in bending.
NO_LATERAL = tc.STEEL.model_copy(update={"name": "steel without lateral strain", "poisson_ratio": 0.0})
#: Faces of ``tc.two_blocks``: the base of the lower block and the top of the upper one.
BASE, TOP = 5, 12


# ------------------------------------------------------------------------------------------- the solve chain
@dataclass(eq=False)
class Solved:
    """A solved static study and everything the tests ask about it."""

    mesh: Mesh
    constraints: Constraints
    K: Any  # (n_dof, n_dof) N/m
    load: np.ndarray  # (n_dof,) N
    u: np.ndarray  # (n_dof,) m
    reaction: np.ndarray  # (n_nodes, 3) N
    strain_ip: np.ndarray  # (n_tets, 4, 6)
    stress_ip: np.ndarray  # (n_tets, 4, 6) Pa
    result: SolveResult

    @property
    def nodal(self) -> np.ndarray:
        """Displacement (n_nodes, 3) in m."""
        return self.u.reshape(-1, 3)


def materials_of(study: StudySpec) -> dict[int, Material]:
    """Body id -> material of a ``tc.tie_study``."""
    return {int(body): item.material for item in study.materials for body in item.bodies.ids}


def solve_static(mesh: Mesh, study: StudySpec, materials: dict[int, Material] | None = None, *, extra_load: np.ndarray | None = None,
                 **solver) -> Solved:
    """The linear static answer of a resolved study whose bonded contacts are ties.

    ``extra_load`` (n_dof,) is added to the loads of the study. ``solver`` goes to ``solve_linear``; without it the
    system is solved by SuperLU.
    """
    materials = materials_of(study) if materials is None else materials
    constraints = build_tied_constraints(mesh, study)
    K = assemble_stiffness(mesh, materials)
    load = assemble_loads(mesh, study, materials)
    if extra_load is not None:
        load = load + extra_load
    K_ff, f_f = constraints.reduce(K, load)
    result = solve_linear(K_ff, f_f, **(solver or {"backend": "superlu", "fallback": False}))
    assert result.converged
    u = constraints.expand(result.x)
    strain, stress = strain_stress_ip(mesh, materials, u)
    return Solved(mesh, constraints, K, load, u, constraints.reactions(K, u, load), strain, stress, result)


# -------------------------------------------------------------------------------------- meshes and studies
def tapered(far: float) -> Mesh:
    """``tc.two_blocks`` whose upper block has an inclined bottom face: the gap grows from zero at x = 0 to ``far`` at the
    other end, and the top and the sides stay where they are, so a uniform stress along z is still an exact answer of
    either block. (``tc.wedge`` turns the whole upper block: a pressure on its top is then no longer along z.)"""
    mesh = tc.two_blocks()
    nodes = mesh.nodes.copy()
    upper = np.unique(mesh.tets[mesh.tet_body == 2])
    nodes[upper, 2] += far * nodes[upper, 0] / SIDE * (1.0 - (nodes[upper, 2] - HEIGHT) / HEIGHT)
    return replace(mesh, nodes=nodes, meta=dict(mesh.meta))


def study(supports, loads=(), *, material: Material = tc.STEEL, contacts: list[Contact] | None = None, **extra) -> StudySpec:
    """``tc.tie_study`` with supports and loads, one material for both bodies, and the ``tie_*`` keys ``extra``."""
    out = tc.tie_study(contacts, extra=extra, supports=list(supports), loads=list(loads))
    return out.model_copy(update={"materials": [item.model_copy(update={"material": material}) for item in out.materials]})


def edge_of(dependent: str, lower, upper) -> float:
    """Edge length of the dependent side of ``tc.two_blocks`` as the tie measures it, in m: that of an equilateral triangle
    with the mean facet area."""
    n = lower if dependent == "a" else upper
    return float(np.sqrt(4.0 * AREA / (2 * n[0] * n[1]) / np.sqrt(3.0)))


# ------------------------------------------------------------------------------------- the saddle-point solve
def saddle_point(solved: Solved, dependent: str, fixed_faces) -> SimpleNamespace:
    """The answer for ``solved.K`` and ``solved.load`` with ``fixed_faces`` held at zero and the joint of ``tc.two_blocks``
    tied by mortar, side ``dependent`` following. All rows are kept, none is eliminated.

    A dependent node on a held face keeps the row of the support and loses its row of the tie. Gives the displacement
    (n_dof,), and the forces of the supports and of the tie, (n_nodes, 3) each, from ``K u = f + reaction + tie``.
    """
    mesh, n = solved.mesh, solved.mesh.n_dof
    sides = [tc.side_tris(mesh, [tc.LOWER_TOP]), tc.side_tris(mesh, [tc.UPPER_BOTTOM])]
    dep, ind = sides if dependent == "a" else sides[::-1]
    nodes, weights, _, _ = oracle.mortar_weights(mesh.nodes, dep, ind)
    held = np.unique(mesh.tris[np.isin(mesh.tri_face, fixed_faces)])
    tied = ~np.isin(nodes, held)
    rows_node = np.vstack([np.eye(mesh.n_nodes)[held], np.eye(mesh.n_nodes)[nodes[tied]] - weights[tied]])
    rows = np.kron(rows_node, np.eye(3))
    K = solved.K.toarray()
    scale = float(np.mean(np.diag(K)))  # the rows are scaled to the size of the stiffness
    system = np.block([[K, scale * rows.T], [scale * rows, np.zeros((len(rows), len(rows)))]])
    answer = np.linalg.solve(system, np.concatenate([solved.load, np.zeros(len(rows))]))
    force = -scale * answer[n:]
    split = 3 * held.size
    return SimpleNamespace(
        u=answer[:n], held=held, dependent=nodes, n_dropped=int((~tied).sum()),
        reaction=(rows[:split].T @ force[:split]).reshape(-1, 3), tie=(rows[split:].T @ force[split:]).reshape(-1, 3),
    )


# ------------------------------------------------------------------------------------------ measures of an error
def relative(got: np.ndarray, want: np.ndarray) -> float:
    """Largest difference as a share of the largest value wanted."""
    return float(np.abs(got - want).max() / np.abs(want).max())


def stress_error(solved: Solved, want, scale: float) -> float:
    """Largest error of any stress component at any integration point of both bodies, over ``scale``. ``want`` (6,) or
    (n_tets, 4, 6) is in the order xx, yy, zz, xy, yz, zx."""
    return float(np.abs(solved.stress_ip - np.asarray(want, dtype=np.float64)).max() / scale)


def points_of_stress(mesh: Mesh) -> np.ndarray:
    """Places (n_tets, 4, 3) of the integration points of ``Solved.stress_ip`` in a mesh with straight edges."""
    a, b = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0, (5.0 - np.sqrt(5.0)) / 20.0
    share = np.full((4, 4), b)
    share[np.arange(4), np.arange(4)] = a  # the first point is near the first corner, and so on
    return np.einsum("qc,ecj->eqj", share, mesh.nodes[mesh.tets[:, :4]])


def order(errors) -> float:
    """The order of convergence between the last two of a row of errors, each on elements half the size of the one before."""
    return float(np.log2(errors[-2] / errors[-1]))
