"""Ties on curved faces, on meshes of the real mesher and on a lap joint: what ``test_ties_curved.py`` measures with.

``fea.fem.ties`` refuses a joint that is not flat (``tie_curved_interface``). To measure what such a tie would do,
``past_the_refusal`` takes that one check out of the module while it is open. This is the only way past it, and it is in
this file: the product has no switch, option or variable for it. ``tie_anyway`` plans and builds inside of it and hands
the relation to ``compose`` itself, so nothing that was made this way is kept with the mesh for a later study.

The rings. A thick cylinder is cut at a middle radius into two concentric rings that do not share nodes. It is a slice of
a long cylinder in plane strain: both end faces slide in their planes (no displacement along the axis, no shear), which is
what the planes of an endless cylinder do. So the closed form of Lame holds for the slice whatever its length, without any
end effect. A quarter of the circle is modelled, held on its two planes of symmetry.

The lap joint is the catalogue part ``two_plate_assembly``: neither face is covered by the other. ``nitsche`` is the
other way to join its two sides, as a term of the stiffness in place of a relation between nodes. It is made here for the
comparison only and is no part of the product. This file holds no tests.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib.util
import math
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import scipy.sparse as sp
import tie_cases as tc
import tie_static_cases as sc
from scipy.sparse.linalg import eigsh
from tie_static_cases import NU, E

from fea.core.mesh import TET_EDGES, Mesh
from fea.core.study import Contact, Frictionless, LocalSize, PressureLoad, StudySpec
from fea.core.testing import box_mesh
from fea.fem import ties
from fea.fem.assembly import assemble_mass, assemble_stiffness
from fea.fem.constraints import build_constraints
from fea.fem.elemgeom import tet_geometry
from fea.fem.loads import assemble_loads
from fea.fem.mpc import compose
from fea.fem.shape import tet10_grad, tet10_shape, tet_rule_degree, tri6_shape, tri_rule_degree
from fea.solvers import solve_linear
from fea.verify import mms

BORE, JOINT, OUTER, LENGTH = 0.02, 0.03, 0.05, 0.01  # m: radii of the rings and their length along the axis
P = 1.0e8  # Pa: pressure in the bore
#: Faces of ``rings``: inner ring 1 to 6, outer ring 7 to 12.
BORE_FACE, INNER_SIDE, OUTER_SIDE, OUTER_FACE = 1, 2, 7, 8
PLANES = (3, 4, 5, 6, 9, 10, 11, 12)  # the planes of symmetry and the end faces of both rings
SHEAR_MODULUS = E / (2.0 * (1.0 + NU))


# ------------------------------------------------------------------------------------------ past the refusal
@contextlib.contextmanager
def past_the_refusal() -> Iterator[None]:
    """While this is open, ``fea.fem.ties`` does not ask whether a joint is flat. For the measurement only. The module keeps
    the ties it made with their mesh and does not know that the check was off, so what it keeps is thrown away on both ends."""
    def forget() -> None:
        with ties._kept_lock:
            ties._kept.clear()

    kept = ties._check_flat
    forget()
    ties._check_flat = lambda mesh, label, geo: None
    try:
        yield
    finally:
        ties._check_flat = kept
        forget()


def tie_anyway(mesh: Mesh, study: StudySpec) -> SimpleNamespace:
    """The one tie of a study, its joint flat or not: ``plan``, ``relation``, ``report`` and the composed ``constraints``."""
    with past_the_refusal():
        plan, = ties.plan_ties(mesh, study)
        relation = ties.tie_relation(mesh, plan)
        report = ties.tie_report(mesh, plan, relation)
    constraints = compose(build_constraints(mesh, study, require_restraint=False), [relation], mesh=mesh, reports=[report])
    return SimpleNamespace(plan=plan, relation=relation, report=report, constraints=constraints)


def solve(mesh: Mesh, study: StudySpec, constraints, *, extra_stiffness=None, load: np.ndarray | None = None) -> SimpleNamespace:
    """The linear static answer on a given map. ``extra_stiffness`` is added to the stiffness; ``load`` takes the place of the
    loads of the study. ``work`` is the load times the displacement (J): twice the strain energy."""
    materials = sc.materials_of(study)
    stiffness = assemble_stiffness(mesh, materials)
    if extra_stiffness is not None:
        stiffness = stiffness + extra_stiffness
    load = assemble_loads(mesh, study, materials) if load is None else load
    reduced, right = constraints.reduce(stiffness, load)
    result = solve_linear(reduced, right)
    assert result.converged
    u = constraints.expand(result.x)
    return SimpleNamespace(u=u, load=load, stiffness=stiffness, work=float(load @ u))


# --------------------------------------------------------------------------------------------------- rings
def _bent(mesh: Mesh, radius: float, turn: float, curved: bool) -> Mesh:
    """A box whose x, y and z are radius, angle and height, bent into a ring; ``curved``: the mid-side nodes lie on the
    cylinder, else in the middle of straight edges."""
    r, angle, z = (mesh.nodes + [radius, turn, 0.0]).T
    nodes = np.column_stack([r * np.cos(angle), r * np.sin(angle), z])
    if not curved:
        nodes[mesh.tets[:, 4:]] = nodes[mesh.tets[:, TET_EDGES]].mean(axis=2)
    return dataclasses.replace(mesh, nodes=nodes, meta=dict(mesh.meta))


def rings(inner, outer, *, curved: bool = True) -> Mesh:
    """A quarter of the two rings: body 1 inside (face 2 on the joint), body 2 outside (face 7 on the joint). ``inner`` and
    ``outer`` are the divisions along the radius, around the quarter and along the axis."""
    parts = []
    for body, (first, last, cells) in enumerate(((BORE, JOINT, inner), (JOINT, OUTER, outer)), start=1):
        ring = _bent(box_mesh((last - first, 0.5 * math.pi, LENGTH), cells, body=body), first, 0.0, curved)
        ring.nodes[np.abs(ring.nodes) < 1e-15] = 0.0  # the plane x = 0 exactly: cos(pi / 2) is not zero in round-off
        parts.append(tc.shift_faces(ring, 6 * (body - 1)))
    return tc.merge_meshes(parts)


def closed_rings(inner, outer, *, curved: bool = True, turn: float = 0.0) -> Mesh:
    """The whole circle of the two rings, the outer one turned by ``turn`` (rad): for the free motions of the pair."""
    parts = []
    for body, (first, last, cells) in enumerate(((BORE, JOINT, inner), (JOINT, OUTER, outer)), start=1):
        ring = _bent(box_mesh((last - first, 2.0 * math.pi, LENGTH), cells, body=body), first, turn * (body - 1), curved)
        kept = ~np.isin(ring.tri_face, (3, 4))  # the cut at the angle zero is no surface once its nodes are joined
        ring = tc.welded(dataclasses.replace(ring, tris=ring.tris[kept], tri_face=ring.tri_face[kept], tri_tet=ring.tri_tet[kept],
                                             tri_local=ring.tri_local[kept]))
        ring.validate()
        parts.append(tc.shift_faces(ring, 6 * (body - 1)))
    return tc.merge_meshes(parts)


def ring_contact() -> list[Contact]:
    return [tc.bonded((INNER_SIDE,), (OUTER_SIDE,))]


def pressed_rings(**extra) -> StudySpec:
    """The pressure in the bore, on the planes of symmetry and in plane strain."""
    return sc.study([Frictionless(faces=tc.faces(*PLANES))], [PressureLoad(faces=tc.faces(BORE_FACE), magnitude=P)],
                    contacts=ring_contact(), **extra)


@functools.cache
def lame() -> SimpleNamespace:
    """The closed form of Lame for a long cylinder in plane strain: ``field`` (for ``fea.verify.mms``), the radial
    displacement of the bore, the hoop stress there, and the radial stress at a radius."""
    a = P * BORE**2 / (OUTER**2 - BORE**2)
    b = a * OUTER**2
    linear, inverse = (1.0 - 2.0 * NU) * a / (2.0 * SHEAR_MODULUS), b / (2.0 * SHEAR_MODULUS)
    stretch = linear + inverse / (mms.X**2 + mms.Y**2)
    return SimpleNamespace(
        field=mms.elastic_field((stretch * mms.X, stretch * mms.Y, 0 * mms.X), tc.STEEL),
        bore=linear * BORE + inverse / BORE, hoop=a + b / BORE**2, radial=lambda r: a - b / r**2,
    )


@functools.cache
def sheared():
    """A field that crosses the joint as shear alone: the outside turned and pushed along the axis against a fixed bore,
    ``u_angle = c (r - BORE^2 / r)`` and ``u_z = c BORE log(r / BORE)``. Both meet equilibrium without a body force."""
    import sympy

    square = mms.X**2 + mms.Y**2
    turn = 1e-3 * (1 - BORE**2 / square)
    return mms.elastic_field((-turn * mms.Y, turn * mms.X, 1e-3 * BORE * sympy.log(square / BORE**2) / 2), tc.STEEL)


# --------------------------------------------------------------------------------- stress at points of a face
_CORNERS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
#: Rows of the strain: xx, yy, zz, xy, yz, zx.
_SHEAR_ROWS = ((3, 0, 1), (4, 1, 2), (5, 2, 0))


def _elasticity() -> np.ndarray:
    lam = E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
    out = np.diag([2.0 * SHEAR_MODULUS] * 3 + [SHEAR_MODULUS] * 3)
    out[:3, :3] += lam
    return out


def _strain_matrix(slopes: np.ndarray) -> np.ndarray:
    """The matrices (..., 6, 30) that give the strain from the 30 displacements of an element, from the slopes (..., 10, 3)
    of its functions."""
    out = np.zeros((*slopes.shape[:-2], 6, 30))
    for i in range(3):
        out[..., i, i::3] = slopes[..., i]
    for row, i, j in _SHEAR_ROWS:
        out[..., row, i::3] = slopes[..., j]
        out[..., row, j::3] = slopes[..., i]
    return out


def _at_face(mesh: Mesh, rows: np.ndarray, at: np.ndarray) -> SimpleNamespace:
    """The element behind facet ``rows[k]`` of ``mesh.tris`` at reference point ``at[k]`` of that facet: its nodes, its shape
    functions and strain matrix there, and the place."""
    tets, corners = mesh.tets[mesh.tri_tet[rows]], mesh.tris[rows][:, :3]
    ref = np.stack([_CORNERS[(tets[:, :4] == corners[:, k : k + 1]).argmax(axis=1)] for k in range(3)], axis=1)
    point = np.einsum("nk,nkj->nj", np.column_stack([1.0 - at.sum(axis=1), at]), ref)
    shape, slopes, x = np.asarray(tet10_shape(point)), np.asarray(tet10_grad(point)), mesh.nodes[tets]
    jacobian = np.einsum("nai,naj->nij", x, slopes)
    return SimpleNamespace(tets=tets, shape=shape, strain=_strain_matrix(np.einsum("naj,nji->nai", slopes, np.linalg.inv(jacobian))),
                           place=np.einsum("na,nai->ni", shape, x))


def face_stress(mesh: Mesh, u: np.ndarray, rows: np.ndarray, at: np.ndarray) -> SimpleNamespace:
    """The raw stress of the elements behind points of facets, in directions of the ring: ``radial``, ``hoop`` and the two
    shears on the cylinder, ``turning`` and ``axial`` (Pa each)."""
    here = _at_face(mesh, rows, at)
    s = np.einsum("ij,njk,nk->ni", _elasticity(), here.strain, u.reshape(-1, 3)[here.tets].reshape(len(rows), 30))
    r = np.hypot(here.place[:, 0], here.place[:, 1])
    c, d = here.place[:, 0] / r, here.place[:, 1] / r
    return SimpleNamespace(
        radial=c * c * s[:, 0] + d * d * s[:, 1] + 2.0 * c * d * s[:, 3], hoop=d * d * s[:, 0] + c * c * s[:, 1] - 2.0 * c * d * s[:, 3],
        turning=c * d * (s[:, 1] - s[:, 0]) + (c * c - d * d) * s[:, 3], axial=c * s[:, 5] + d * s[:, 4], place=here.place,
    )


def joint_stress(mesh: Mesh, tie: SimpleNamespace, u: np.ndarray) -> tuple[SimpleNamespace, SimpleNamespace]:
    """The stress on the two sides of a joint at the points that lie on each other."""
    pairing = ties.tie_pairing(mesh, tie.plan)
    return (face_stress(mesh, u, pairing.facet_dependent, pairing.at_dependent),
            face_stress(mesh, u, pairing.facet_independent, pairing.at_independent))


@functools.cache
def pressed(inner, outer, dependent: str, curved: bool, level: int) -> SimpleNamespace:
    """The measures of the curved gates for one mesh: every division is ``level`` times that of the first mesh. All are
    largest errors over all points looked at: the nodes of the bore for its displacement, the points of a rule of degree
    4, the corners and the middles of the edges of every facet for its stresses, and the points of the pairing for the jump."""
    mesh = rings(tuple(level * n for n in inner), tuple(level * n for n in outer), curved=curved)
    # the flat triangles through the corners are farther apart than the default tolerance on the coarse meshes
    study = pressed_rings(tie_dependent=dependent, tie_position_tolerance=0.2 * LENGTH)
    tie = tie_anyway(mesh, study)
    u, exact = solve(mesh, study, tie.constraints).u, lame()
    nodes = np.unique(tc.side_tris(mesh, [BORE_FACE]))
    miss = u.reshape(-1, 3)[nodes] - exact.field.displacement(mesh.nodes[nodes])
    points = np.vstack([tri_rule_degree(4)[0], [[0, 0], [1, 0], [0, 1], [0.5, 0], [0.5, 0.5], [0, 0.5]]])
    rows = mesh.face_tris([BORE_FACE])
    bore = face_stress(mesh, u, np.repeat(rows, len(points)), np.tile(points, (len(rows), 1)))
    one, other = joint_stress(mesh, tie, u)
    return SimpleNamespace(
        report=tie.report, n_nodes=mesh.n_nodes, bore=float(np.linalg.norm(miss, axis=1).max() / exact.bore),
        radial=float(np.abs(bore.radial + P).max() / P), hoop=float(np.abs(bore.hoop / exact.hoop - 1.0).max()),
        energy=mms.energy_error(mesh, u, exact.field, relative=True), jump=float(np.abs(one.radial - other.radial).max() / P),
    )


# ------------------------------------------------------------------------------------------------- free motions
def rigid_energies(mesh: Mesh, contact: Contact, **extra) -> tuple[np.ndarray, ties.TieReport]:
    """The six lowest eigenvalues of a free tied pair as shares of the seventh, in rising order: 0 for a motion that costs no
    energy. SciPy's eigen solver on the reduced matrices, nothing of ``fea.solvers``."""
    study = tc.tie_study([contact], study_type="modal", extra=extra)
    tie, materials = tie_anyway(mesh, study), sc.materials_of(study)
    stiffness, mass = (sp.csc_matrix(tie.constraints.reduce_matrix(matrix))
                       for matrix in (assemble_stiffness(mesh, materials), assemble_mass(mesh, materials)))
    shift = -1e-6 * abs(stiffness).max() / abs(mass).max()
    start = np.random.default_rng(1).standard_normal(stiffness.shape[0])
    found = np.sort(eigsh(stiffness, 8, mass, sigma=shift, which="LM", v0=start, return_eigenvectors=False))
    return np.sort(np.abs(found[:6])) / found[6], tie.report


# --------------------------------------------------------------------------------------------- the inside test
def weights_from_points(mesh: Mesh, pairing: ties.TiePairing, facet: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The mortar weights (n_dep, n_nodes) from the points of a pairing, with every facet of the dependent side given dual
    functions of its own; ``facet`` and ``at`` say where the points lie on the other side."""
    dependent = np.unique(mesh.tris[pairing.tris_dependent])
    mine = ties.tri6_modified(pairing.at_dependent)
    row = np.searchsorted(pairing.tris_dependent, pairing.facet_dependent)
    mass = np.zeros((len(pairing.tris_dependent), 6, 6))
    np.add.at(mass, row, pairing.weight[:, None, None] * mine[:, :, None] * mine[:, None, :])
    dual = np.einsum("nij,nj->ni", (mass.sum(axis=2)[:, :, None] * np.linalg.inv(mass))[row], mine)
    mortar = np.zeros((dependent.size, mesh.n_nodes))
    np.add.at(mortar, (np.searchsorted(dependent, mesh.tris[pairing.facet_dependent])[:, :, None], mesh.tris[facet][:, None, :]),
              pairing.weight[:, None, None] * dual[:, :, None] * tri6_shape(at)[:, None, :])
    modified = mortar / mortar.sum(axis=1)[:, None]
    out = modified.copy()
    for tri in np.searchsorted(dependent, mesh.tris[pairing.tris_dependent]):
        for k, (a, b) in enumerate(((0, 1), (1, 2), (2, 0)), start=3):
            out[tri[k]] = (1.0 - 2.0 * ties.DUAL_ALPHA) * modified[tri[k]] + ties.DUAL_ALPHA * (modified[tri[a]] + modified[tri[b]])
    return out


def outside(at: np.ndarray) -> np.ndarray:
    """How far reference points lie outside the reference triangle (negative: inside)."""
    return -np.minimum(np.minimum(at[:, 0], at[:, 1]), 1.0 - at[:, 0] - at[:, 1])


def with_an_inside_test(mesh: Mesh, pairing: ties.TiePairing, locate) -> tuple[np.ndarray, np.ndarray, int]:
    """The facets and places of the other side when every point that lies outside its facet is given to the facet it is
    least outside of, for a joint in the plane z = const; and how many points changed their facet. ``locate`` finds a
    point on a six-node facet (``tie_oracle.locate``)."""
    facet, at, moved = pairing.facet_independent.copy(), pairing.at_independent.copy(), 0
    rows, xy = pairing.tris_independent, mesh.nodes[:, :2]
    centres, far = xy[mesh.tris[rows][:, :3]].mean(axis=1), outside(at)
    for k in np.flatnonzero(far > 1e-12):
        point, best = tri6_shape(at[k : k + 1]) @ xy[mesh.tris[facet[k]]], far[k]
        for row in rows[np.argsort(np.linalg.norm(centres - point, axis=1))[:12]]:
            try:
                found = locate(xy[mesh.tris[row]], point)
            except (ArithmeticError, np.linalg.LinAlgError):
                continue  # far from this facet, whose map does not reach the point
            if outside(found)[0] < best - 1e-13:
                best, facet[k], at[k] = outside(found)[0], row, found[0]
        moved += int(facet[k] != pairing.facet_independent[k])
    return facet, at, moved


# ------------------------------------------------------------------------------------------- the lap joint
def lap_study(contacts, support, load, **extra) -> StudySpec:
    return sc.study([support], [load], contacts=contacts, **extra)


def kept_facets(mesh: Mesh, plan: ties.TiePlan, least: float, face: int) -> Mesh:
    """The same mesh with the facets of the dependent side that lie on the other side to ``least`` or more on a face of
    their own, ``face``: a contact that names it ties these and leaves the others out."""
    faces = mesh.tri_face.copy()
    faces[plan.geometry.dep.tris[plan.geometry.cover >= least]] = face
    return dataclasses.replace(mesh, tri_face=faces, meta=dict(mesh.meta))


def _largest_flux(mesh: Mesh, rows: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """For the element behind each facet, the largest integral of the squared traction over the facet for a unit of
    ``integral of strain : stress`` in the element, times the number of facets the element has on the joint."""
    points, weights = tri_rule_degree(4)
    nq = len(weights)
    here = _at_face(mesh, np.repeat(rows, nq), np.tile(points, (len(rows), 1)))
    traction = (_onto(np.repeat(normals, nq, axis=0)) @ _elasticity() @ here.strain).reshape(len(rows), nq, 3, 30)
    area = mesh.tri_areas_normals(rows)[0]
    flux = np.einsum("f,q,fqia,fqib->fab", area / weights.sum(), weights, traction, traction)
    slopes, volume, _ = tet_geometry(mesh.nodes, mesh.tets[mesh.tri_tet[rows]], *tet_rule_degree(4))
    strain = _strain_matrix(slopes)
    stiffness = np.einsum("fq,fqia,ij,fqjb->fab", volume, strain, _elasticity(), strain, optimize=True)
    values, vectors = np.linalg.eigh(stiffness)
    scaled = vectors[:, :, 6:] / np.sqrt(values[:, None, 6:])  # without the six rigid motions
    largest = np.linalg.eigvalsh(np.swapaxes(scaled, 1, 2) @ flux @ scaled)[:, -1]
    behind = mesh.tri_tet[rows]
    return largest * np.bincount(behind)[behind]


def _onto(normal: np.ndarray) -> np.ndarray:
    """The matrices (n, 3, 6) that give the traction on planes with the given normals from the stress."""
    out = np.zeros((len(normal), 3, 6))
    for i in range(3):
        out[:, i, i] = normal[:, i]
    for row, i, j in _SHEAR_ROWS:
        out[:, i, row], out[:, j, row] = normal[:, j], normal[:, i]
    return out


def nitsche(mesh: Mesh, plan: ties.TiePlan, gamma: float = 2.0) -> sp.csr_array:
    """The stiffness (n_dof, n_dof) that joins the two sides of a plan over the part where they lie on each other, by the
    symmetric method of Nitsche: minus the mean traction times the jump, twice, plus a stiffness times the jump squared.

    The stiffness is ``gamma`` times the mean of ``_largest_flux`` of the two elements. The sum with the stiffness of the
    bodies is positive for every ``gamma`` above 1: with that value the first two terms can take no more than the energy.
    """
    pairing = ties.tie_pairing(mesh, plan)
    normal, bound = np.zeros((len(mesh.tris), 3)), np.zeros(len(mesh.tris))
    for side, points in ((pairing.tris_dependent, pairing.facet_dependent), (pairing.tris_independent, pairing.facet_independent)):
        normal[side] = mesh.tri_areas_normals(side)[1]
        used = np.unique(points)
        bound[used] = _largest_flux(mesh, used, normal[used])
    total, chunk = sp.csr_array((mesh.n_dof, mesh.n_dof)), 20_000
    for start in range(0, len(pairing.weight), chunk):
        part = slice(start, start + chunk)
        rows, others, weight = pairing.facet_dependent[part], pairing.facet_independent[part], pairing.weight[part]
        sides = [_at_face(mesh, rows, pairing.at_dependent[part]), _at_face(mesh, others, pairing.at_independent[part])]
        onto = _onto(normal[rows]) @ _elasticity()
        value = [np.einsum("na,ij->niaj", side.shape, np.eye(3)).reshape(len(rows), 3, 30) for side in sides]
        jump = np.concatenate([value[0], -value[1]], axis=2)
        traction = 0.5 * np.concatenate([onto @ side.strain for side in sides], axis=2)
        cross = np.einsum("n,nia,nib->nab", weight, traction, jump)
        stiff = 0.5 * gamma * (bound[rows] + bound[others])
        block = np.einsum("n,nia,nib->nab", weight * stiff, jump, jump) - cross - np.swapaxes(cross, 1, 2)
        dofs = np.concatenate([(3 * side.tets[:, :, None] + np.arange(3)).reshape(len(rows), 30) for side in sides], axis=1)
        total = total + sp.csr_array((block.ravel(), (np.repeat(dofs, 60, axis=1).ravel(), np.tile(dofs, (1, 60)).ravel())), shape=total.shape)
    return total


# ----------------------------------------------------------------------------- parts for the real mesher (mm)
@functools.cache
def mesher_parts() -> ModuleType:
    """``tests/mesh/test_gmsh_parts.py`` with the round parts of this file added. It is loaded by its path under a name of its
    own; without OCP or Gmsh the calling test is skipped."""
    import pytest

    if importlib.util.find_spec("gmsh") is None:  # looked up, never imported: Gmsh must not load beside OCP
        pytest.skip("gmsh is not installed")
    name = "tie_curved_gmsh_parts"
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "mesh" / "test_gmsh_parts.py")
    parts = importlib.util.module_from_spec(spec)
    sys.modules[name] = parts
    try:
        spec.loader.exec_module(parts)
    except BaseException:
        del sys.modules[name]
        raise

    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    def disc(radius: float, height: float, z: float = 0.0):
        return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, z), gp_Dir(0, 0, 1)), radius, height).Shape()

    parts.PARTS.update({
        "pad_on_pad": lambda: parts.compound(disc(10.0, 6.0), disc(10.0, 6.0, 6.0)),
        "boss_on_plate": lambda: parts.compound(parts.box_shape(40.0, 40.0, 6.0, origin=(-20.0, -20.0, 0.0)), disc(8.0, 8.0, 6.0)),
        "shaft_in_hub": lambda: parts.compound(disc(10.0, 20.0), parts._cut(disc(25.0, 20.0), disc(10.0, 22.0, -1.0))),
        "lap_joint": lambda: parts.compound(parts.box_shape(100.0, 50.0, 5.0), parts.box_shape(100.0, 50.0, 5.0, origin=(60.0, 0.0, 5.0))),
    })
    return parts


def plane_face(part: str, axis: int, value: float, body: int) -> int:
    """Id of the flat face of one body of a part that lies at ``value`` (mm) along ``axis``."""
    found = [face.id for face in mesher_parts().model(part).faces if face.surface_type == "plane" and face.body == body
             and abs(face.bbox[axis] - 1e-3 * value) < 1e-9 and abs(face.bbox[axis + 3] - 1e-3 * value) < 1e-9]
    assert len(found) == 1
    return found[0]


def two_meshes(part: str, size: float, second: float | None = None, **recipe) -> Mesh:
    """The mesher's mesh of a part of two bodies that share no node, element size ``size`` (m), and ``second`` on the faces of
    body 2. The mesher meshes both bodies in one call; without ``second`` two equal outlines can come out alike."""
    parts = mesher_parts()
    if second is not None:
        faces = [face.id for face in parts.model(part).faces if face.body == 2]
        recipe["refinements"] = [LocalSize(faces=tc.faces(*faces), size=second)]
    return parts.mesh(part, size=size, conformal_interfaces=False, **recipe)
