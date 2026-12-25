"""Meshes, studies and the linear tied solve for the tests of the nonlinear solver across a tie. This file holds no tests.

``two_blocks`` is the pair the tie design was measured on: body 1 (faces 1 to 6) under body 2 (faces 7 to 12), with
separate nodes and meshes that do not match across the joint (face 6 against face 11). The mesh makers are those of
``tests/fem/tie_cases.py``; the tests of this folder cannot import that file by name, so what they need is here too.

``linear_tied_solve`` is what the nonlinear runs are compared with. It goes the linear path's own way (its
stiffness, its loads, the composed map) and uses nothing of ``fea.nonlinear``.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import scipy.sparse.linalg as spla

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import Contact, MaterialAssignment, NonlinearOptions, StudySpec
from fea.core.testing import box_mesh
from fea.fem.assembly import assemble_stiffness
from fea.fem.loads import assemble_loads
from fea.fem.mpc import TiedConstraints, compose
from fea.fem.ties import build_tied_constraints

E, NU, SY = 200e9, 0.3, 250e6
STEEL = Material(name="steel", youngs_modulus=E, poisson_ratio=NU, density=7800.0)
HARDENING = Material(name="hardening steel", youngs_modulus=E, poisson_ratio=NU, density=7800.0,
                     plastic_curve=[(SY, 0.0), (SY + 10e9, 1.0)])
#: Steel that does not widen when it is pressed: a column of it on a fixed base stays straight under an axial load, and
#: that uniform state is an exact answer of the discrete problem (also across a tie, which passes a uniform stress).
STEEL_NO_LATERAL = Material(name="steel without lateral strain", youngs_modulus=E, poisson_ratio=0.0, density=7800.0)
#: The joint of ``two_blocks``: top of the lower block, bottom of the upper block.
LOWER_TOP, UPPER_BOTTOM = 6, 11
SIDE, HEIGHT = 0.02, 0.01
#: The key of ``solver.extra`` with which a nonlinear_static study asks the in-house solver for ties.
TIE_KEY = "nl_tie_method"


# ------------------------------------------------------------------------------------------------ meshes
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
    """The same mesh with every CAD face id raised by ``offset``."""
    return dataclasses.replace(mesh, tri_face=mesh.tri_face + offset, meta=dict(mesh.meta))


def two_blocks(side: float = SIDE, height: float = HEIGHT, lower=(2, 2, 1), upper=(3, 3, 1), gap: float = 0.0,
               upper_height: float | None = None) -> Mesh:
    """Two stacked blocks with separate nodes: body 1 (faces 1-6) below body 2 (faces 7-12).

    The joint is face 6 (top of the lower block) against face 11 (bottom of the upper block); ``gap`` lifts the
    upper block. Faces 1 and 7 are in the plane x = 0, faces 3 and 9 in y = 0, face 5 is the base and face 12 the top.
    """
    low = box_mesh((side, side, height), lower, body=1)
    up = box_mesh((side, side, height if upper_height is None else upper_height), upper, origin=(0.0, 0.0, height + gap), body=2)
    return merge_meshes([low, shift_faces(up, 6)])


def tied_column(width: float = 0.01, depth: float = 0.02, half: float = 0.1, lower=(1, 2, 6), upper=(2, 3, 8)) -> tuple[Mesh, float]:
    """A column of two tied halves along z and its Euler load in N. The faces are numbered as in ``two_blocks``.

    The section is ``width`` (x) by ``depth`` (y), so with ``width`` the smaller one the column bends in x first. The
    Euler load is that of the whole column as a cantilever, base fixed and top free: ``pi^2 E I / (4 L^2)`` with
    ``I = depth width^3 / 12`` and ``L = 2 half``. Bending about the other axis needs ``(depth / width)^2`` times that load.
    """
    low = box_mesh((width, depth, half), lower, body=1)
    up = box_mesh((width, depth, half), upper, origin=(0.0, 0.0, half), body=2)
    euler = np.pi**2 * E * (depth * width**3 / 12.0) / (4.0 * (2.0 * half) ** 2)
    return merge_meshes([low, shift_faces(up, 6)]), float(euler)


def wedge_blocks(rise: float, **sizes) -> Mesh:
    """``two_blocks`` with the upper block sheared upwards along x: its bottom face lies on the joint at x = 0 and
    ``rise`` above it at the far edge, so the gap of the joint varies by ``rise`` and every face stays flat."""
    mesh = two_blocks(**sizes)
    nodes = mesh.nodes.copy()
    upper = body_nodes(mesh, 2)
    nodes[upper, 2] += rise * nodes[upper, 0] / np.ptp(nodes[:, 0])
    out = dataclasses.replace(mesh, nodes=nodes, meta=dict(mesh.meta))
    out.validate()
    return out


def welded(mesh: Mesh) -> tuple[Mesh, np.ndarray]:
    """The same mesh with coincident nodes merged, and the new number of every old node: a joint of matching meshes
    becomes one mesh. The facets of the joint stay in the list of boundary facets, where no test of this folder reads them."""
    key = np.round(mesh.nodes / 1e-9).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    return dataclasses.replace(mesh, nodes=mesh.nodes[first], tets=inverse[mesh.tets], tris=inverse[mesh.tris], meta=dict(mesh.meta)), inverse


def moved(mesh: Mesh, turn: np.ndarray) -> Mesh:
    """The same mesh with every node turned by the rotation ``turn`` about the origin."""
    return dataclasses.replace(mesh, nodes=mesh.nodes @ np.asarray(turn, dtype=np.float64).T, meta=dict(mesh.meta))


def body_nodes(mesh: Mesh, body: int) -> np.ndarray:
    """The nodes of one body (sorted)."""
    return np.unique(mesh.tets[mesh.tet_body == body])


# ----------------------------------------------------------------------------------------------- studies
def faces(*ids: int) -> FacesById:
    """A resolved face selector."""
    return FacesById(ids=list(ids))


def tie_study(supports, loads=(), *, material: Material = STEEL, large: bool = False, plasticity: bool = False,
              increment: float = 0.5, max_increment: float | None = None, study_type: str = "nonlinear_static") -> StudySpec:
    """A resolved study of ``two_blocks``: one material for both bodies and the joint as a bonded contact.

    The load goes on in increments of ``increment``, which may grow up to ``max_increment`` when that is given.
    """
    return StudySpec(
        name="tied blocks", type=study_type,
        materials=[MaterialAssignment(bodies=BodiesById(ids=[body]), material=material) for body in (1, 2)],
        contacts=[Contact(kind="bonded", faces_a=faces(LOWER_TOP), faces_b=faces(UPPER_BOTTOM))],
        supports=list(supports), loads=list(loads),
        nonlinear=NonlinearOptions(large_deformation=large, plasticity=plasticity, initial_increment=increment,
                                   max_increment=increment if max_increment is None else max_increment),
    )


def asking_for_ties(study: StudySpec, method: str = "mortar", **extra) -> StudySpec:
    """The same study with ``nl_tie_method`` in its solver extras (and whatever else is given there), on the CPU."""
    solver = study.solver.model_copy(update={"device": "cpu", "extra": {**study.solver.extra, TIE_KEY: method, **extra}})
    return study.model_copy(update={"solver": solver})


def materials_of(study: StudySpec) -> dict[int, Material]:
    """Body id -> material of a ``tie_study``."""
    return {int(body): assignment.material for assignment in study.materials for body in assignment.bodies.ids}


def tied_constraints(mesh: Mesh, study: StudySpec) -> TiedConstraints:
    """The supports of the study with its bonded joint as a tie, as the tie builder makes them."""
    tied = build_tied_constraints(mesh, study)
    assert isinstance(tied, TiedConstraints), "the joint of this mesh needs a tie"
    return tied


def with_node_values(tied: TiedConstraints, mesh: Mesh, nodes: np.ndarray, values: np.ndarray) -> TiedConstraints:
    """The same supports and the same ties with other prescribed displacements ``values`` (n, 3) at ``nodes``.

    A support of a study prescribes one value for a whole face. A motion that differs from node to node (a face that
    turns) is put into the supports' map here, and the map is composed again with the ties and the reports of the tie
    builder. The nodes must be held in all three directions.
    """
    supports = tied.supports
    dofs = (3 * np.asarray(nodes, dtype=np.int64)[:, None] + np.arange(3)[None, :]).ravel()
    assert supports.free_dofs is not None and np.isin(dofs, supports.fixed_dofs).all(), "the nodes are not held in every direction"
    u0 = np.array(supports.u0, dtype=np.float64)
    u0[dofs] = np.asarray(values, dtype=np.float64).ravel()
    changed = dataclasses.replace(supports, u0=u0, fixed_values=u0[supports.fixed_dofs], rows=None)
    return compose(changed, tied.ties, mesh=mesh, reports=tied.reports)


# ------------------------------------------------------------------------------- the linear tied solve
def linear_tied_solve(mesh: Mesh, study: StudySpec, tied: TiedConstraints | None = None):
    """The linear static answer of a tied study: ``(u, reaction, load)``, each (n_dof,).

    Stiffness and loads of the linear path, reduced by the composed map, solved by SuperLU.
    """
    materials = materials_of(study)
    tied = tied_constraints(mesh, study) if tied is None else tied
    k = assemble_stiffness(mesh, materials)
    f = assemble_loads(mesh, study, materials)
    k_ff, f_f = tied.reduce(k, f)
    u = np.asarray(tied.expand(spla.spsolve(k_ff.tocsc(), f_f)), dtype=np.float64).reshape(-1)
    return u, np.asarray(tied.reactions(k, u, f), dtype=np.float64).reshape(-1), f
