"""Runs, meshes and references for the tests of contact in the nonlinear driver. This file holds no tests.

``run`` goes the way a study goes: supports without the sliding contacts (and with the ties, if there are any), the plans of the
contacts, the set, the driver. The references (``uniaxial_joint``, ``lame``) are written out here and use nothing of
``fea.nonlinear``. The rings are those of ``tests/fem/tie_curved_cases.py``, which this folder cannot import by name.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import history_cases as hc
import numpy as np
import tie_nl_cases as tc
from nonlinear_helpers import (
    faces,
    pressure_vector,
    rotation_matrix,
    traction_vector,
    uniaxial_supports,
)

from fea.core.geometry import BodiesById
from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh
from fea.core.study import (
    Contact,
    Displacement,
    Fixed,
    Frictionless,
    MaterialAssignment,
    NonlinearOptions,
    StudySpec,
)
from fea.core.testing import box_mesh
from fea.fem.ties import build_tied_constraints
from fea.nonlinear.contact import ContactSet, plan_contacts
from fea.nonlinear.driver import NewtonControls, NonlinearResult, solve_nonlinear
from fea.nonlinear.follower import FollowerPressure
from fea.nonlinear.history import LoadHistory, PiecewiseLinear
from fea.nonlinear.linsolve import SparseLU
from fea.nonlinear.models import FINITE_MODELS

CPU = NewtonControls(element_device="cpu", threads=1)


# --------------------------------------------------------------------------------------- runs without a contact
def recorded_elastic() -> NonlinearResult:
    """Large displacements of an elastic block under a traction across it and a follower pressure."""
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 2, 1))
    held = np.unique(3 * mesh.face_nodes(1)[:, None] + np.arange(3))
    return solve_nonlinear(mesh, {1: hc.ELASTIC}, f_ext=traction_vector(mesh, 2, (0.0, 2e9, 0.5e9)), fixed_dofs=held, fixed_values=np.zeros(held.size),
                           follower=[FollowerPressure(mesh, [([6], 1e9)])], model="svk",
                           options=NonlinearOptions(initial_increment=0.3, max_increment=0.5), controls=CPU, linear_solve=SparseLU())


def recorded_plastic() -> NonlinearResult:
    """Plasticity at small strain past yield in two directions."""
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 2, 1))
    held = np.unique(uniaxial_supports(mesh))
    return solve_nonlinear(mesh, {1: hc.HARDENING}, f_ext=traction_vector(mesh, 2, (1.2 * hc.SY, 0.0, 0.2 * hc.SY)), fixed_dofs=held,
                           fixed_values=np.zeros(held.size), model="j2_small", options=NonlinearOptions(initial_increment=0.25, max_increment=0.4),
                           controls=CPU, linear_solve=SparseLU())


def recorded_tie() -> NonlinearResult:
    """Two tied blocks whose followed face is moved, the upper one pulled past yield."""
    mesh = tc.two_blocks()
    study = tc.tie_study([Fixed(faces=faces(5)), Displacement(faces=faces(tc.LOWER_TOP), ux=2e-5, uz=1e-5)], material=tc.HARDENING, plasticity=True,
                         increment=0.4)
    return solve_nonlinear(mesh, tc.materials_of(study), f_ext=traction_vector(mesh, 12, (0.3 * tc.SY, 0.1 * tc.SY, 0.9 * tc.SY)),
                           constraints=tc.tied_constraints(mesh, study), model="j2_small", options=study.nonlinear, controls=CPU, linear_solve=SparseLU())


def recorded_history() -> NonlinearResult:
    """A load that goes up past yield, back through zero and up again."""
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 2, 1))
    held = np.unique(uniaxial_supports(mesh))
    share, load = PiecewiseLinear([0.0, 0.3, 0.7, 1.0], [0.0, 1.0, -1.0, 0.5]), traction_vector(mesh, 2, (1.2 * hc.SY, 0.0, 0.1 * hc.SY))
    return solve_nonlinear(mesh, {1: hc.HARDENING}, f_ext=lambda t: share(t) * load, fixed_dofs=held, fixed_values=np.zeros(held.size),
                           model="j2_small", options=NonlinearOptions(initial_increment=0.15, max_increment=0.2), controls=CPU,
                           history=LoadHistory(points=(0.3, 0.7), turns=(0.3, 0.7)), linear_solve=SparseLU())


#: Runs without a contact. ``contact_records.json`` holds what they gave before the driver knew about contacts.
RECORDED_RUNS = {"elastic": recorded_elastic, "plastic": recorded_plastic, "tie": recorded_tie, "history": recorded_history}


# ----------------------------------------------------------------------------------------- studies and runs with contact
P = 1.0e8  # Pa
E, NU, SY, H = hc.E, hc.NU, hc.SY, hc.H
STEEL = tc.STEEL
#: The joint of ``tc.two_blocks``: top of the lower block (side a here), bottom of the upper one (side b).
JOINT = ((tc.LOWER_TOP,), (tc.UPPER_BOTTOM,))
#: Supports of ``two_blocks`` that leave the upper block to the contact along z: base, x = 0 and y = 0 of both blocks.
GUIDES = (1, 7, 3, 9, 5)


def touching(a, b, kind: str = "frictionless", friction: float = 0.0) -> Contact:
    return Contact(kind=kind, faces_a=faces(*a), faces_b=faces(*b), friction=friction)


def study(supports, contacts=None, materials=None, **fields) -> StudySpec:
    """A resolved nonlinear study: steel unless ``materials`` (body -> material) says otherwise, and the joint of two blocks."""
    materials = {1: STEEL, 2: STEEL} if materials is None else materials
    return StudySpec(name="contact", type=fields.pop("type", "nonlinear_static"), supports=list(supports),
                     materials=[MaterialAssignment(bodies=BodiesById(ids=[body]), material=m) for body, m in materials.items()],
                     contacts=[touching(*JOINT)] if contacts is None else list(contacts), **fields)


def guided(*more, contacts=None, materials=None) -> StudySpec:
    return study([Frictionless(faces=faces(*GUIDES)), *more], contacts, materials)


def supports_of(mesh: Mesh, spec: StudySpec):
    return build_tied_constraints(mesh, spec, require_restraint=False, sliding_elsewhere=True)


def contact_set(mesh: Mesh, spec: StudySpec, *, finite: bool = False, **options) -> ContactSet:
    """The set of a study. A study with a frictional contact asks for friction, which ``plan_contacts`` refuses otherwise."""
    asked = {"friction": True} if any(contact.kind == "frictional" for contact in spec.contacts) else {}
    return ContactSet(mesh, plan_contacts(mesh, spec, tc.materials_of(spec), finite=finite, options=options, **asked))


def steps_of(size: float, largest: float | None = None, **options) -> NonlinearOptions:
    return NonlinearOptions(initial_increment=size, max_increment=size if largest is None else largest, **options)


def run(mesh: Mesh, spec: StudySpec, *, f_ext=None, model: str = "linear_elastic", steps: NonlinearOptions | None = None,
        controls: NewtonControls = CPU, contacts: ContactSet | None = None, contact_options=None, **more) -> NonlinearResult:
    contacts = contact_set(mesh, spec, finite=model in FINITE_MODELS, **(contact_options or {})) if contacts is None else contacts
    if "fixed_dofs" not in more:
        more["constraints"] = supports_of(mesh, spec)
    return solve_nonlinear(mesh, tc.materials_of(spec), f_ext=np.zeros(mesh.n_dof) if f_ext is None else f_ext, model=model,
                           options=steps_of(0.5) if steps is None else steps, controls=controls, contact=contacts, **more)


def stress_of(step) -> np.ndarray:
    """The stress at the integration points as matrices (n, 3, 3)."""
    return step.elem_fields["stress_ip"].reshape(-1, 6)[:, np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])]


def off_uniform(step, pressure: float, normal=(0.0, 0.0, 1.0)) -> float:
    """Largest entry by which the stress differs from ``- pressure n n``, over the pressure."""
    n = np.asarray(normal, dtype=np.float64)
    return float(np.abs(stress_of(step) + pressure * np.outer(n, n)).max() / pressure)


# --------------------------------------------------------------------------------------------------------- meshes
def small_on_large(shift: float = 0.0) -> Mesh:
    """A block of 10 x 10 x 5 mm on the middle of one of 20 x 20 x 10 mm; the faces are numbered as in ``two_blocks``."""
    low = box_mesh((0.02, 0.02, 0.01), (3, 3, 2), body=1)
    return tc.merge_meshes([low, tc.shift_faces(box_mesh((0.01, 0.01, 0.005), (2, 2, 1), origin=(0.005 + shift, 0.004, 0.01), body=2), 6)])


def stack(first: float, second: float) -> Mesh:
    """Three blocks on each other with gaps ``first`` and ``second``: faces 1 to 6, 7 to 12 and 13 to 18."""
    parts, z = [], 0.0
    for k, (cells, gap) in enumerate((((2, 2, 1), 0.0), ((3, 3, 1), first), ((2, 3, 1), second))):
        z += gap
        parts.append(tc.shift_faces(box_mesh((0.02, 0.02, 0.01), cells, origin=(0.0, 0.0, z), body=k + 1), 6 * k))
        z += 0.01
    return tc.merge_meshes(parts)


def tilted(angle: float) -> tuple[Mesh, np.ndarray]:
    """Two blocks, the upper one turned about the y axis so that it stands on one edge, and the held degrees of freedom: all of the
    base, and of the upper block its motions in the plane alone (two nodes). Contact must hold the other three."""
    mesh = tc.two_blocks(lower=(4, 4, 2), upper=(5, 5, 2))
    upper, nodes = tc.body_nodes(mesh, 2), mesh.nodes.copy()
    foot = np.array([0.0 if angle < 0.0 else tc.SIDE, 0.0, tc.HEIGHT])
    nodes[upper] = (nodes[upper] - foot) @ rotation_matrix((0.0, 1.0, 0.0), angle).T + foot
    base = (3 * mesh.face_nodes(5)[:, None] + np.arange(3)).ravel()
    bottom = mesh.nodes[upper]

    def at(x: float) -> int:
        return int(upper[np.linalg.norm(bottom - [x, 0.0, tc.HEIGHT], axis=1).argmin()])

    first, second = at(0.0), at(tc.SIDE)
    held = np.unique(np.concatenate([base, [3 * first, 3 * first + 1, 3 * second + 1]]))
    return dataclasses.replace(mesh, nodes=nodes, meta=dict(mesh.meta)), held


# ------------------------------------------------------------------------------------------------- a joint of one axis
def uniaxial_joint(pushes, gap: float, length: float, stiffness: float) -> tuple[np.ndarray, np.ndarray]:
    """Pressure and plastic strain at the corners of a history of the push on two bars of the total ``length`` with a gap between them.

    The bars are free to widen, so one stress acts. Only pressing makes plastic strain here: an open joint carries nothing, so the
    stress never turns round. With the plastic strain ``ep``: ``push - gap = length (p / E + ep) + p / K``."""
    give, ep, out = length / E + 1.0 / stiffness, 0.0, []
    for push in pushes:
        p = max(0.0, (push - gap - length * ep) / give)
        if p > SY + H * ep:
            ep = (push - gap - SY * give) / (length + H * give)
            p = SY + H * ep
        out.append((p, ep))
    pressure, strain = np.array(out).T
    return pressure, strain


# ---------------------------------------------------------------------------------------------------------- rings
BORE, MIDDLE, OUTER, LENGTH = 0.02, 0.03, 0.05, 0.01  # m
#: Faces of ``rings``: inner ring 1 to 6 (bore 1, joint 2), outer ring 7 to 12 (joint 7, outside 8); the others are planes.
BORE_FACE, INNER_SIDE, OUTER_SIDE = 1, 2, 7
PLANES = (3, 4, 5, 6, 9, 10, 11, 12)


def rings(inner, outer) -> Mesh:
    """A quarter of two concentric rings with curved elements; divisions along the radius, around the quarter and along the axis."""
    parts = []
    for body, (first, last, cells) in enumerate(((BORE, MIDDLE, inner), (MIDDLE, OUTER, outer)), start=1):
        box = box_mesh((last - first, 0.5 * math.pi, LENGTH), cells, body=body)
        r, angle, z = (box.nodes + [first, 0.0, 0.0]).T
        nodes = np.column_stack([r * np.cos(angle), r * np.sin(angle), z])
        nodes[np.abs(nodes) < 1e-15] = 0.0
        assert box.tets.shape[1] == 4 + len(TET_EDGES)  # the mid-side nodes lie on the cylinders too
        parts.append(tc.shift_faces(dataclasses.replace(box, nodes=nodes, meta={}), 6 * (body - 1)))
    return tc.merge_meshes(parts)


def lame(pressure: float) -> SimpleNamespace:
    """The closed form of Lame in plane strain for the pair as one cylinder: displacement of the bore, and the pressure at the joint."""
    a = pressure * BORE**2 / (OUTER**2 - BORE**2)
    b, shear = a * OUTER**2, E / (2.0 * (1.0 + NU))
    return SimpleNamespace(bore=(1.0 - 2.0 * NU) * a / (2.0 * shear) * BORE + b / (2.0 * shear) / BORE, joint=b / MIDDLE**2 - a)


def plain(youngs: float, name: str = "plain", nu: float = 0.0) -> Material:
    return Material(name=name, youngs_modulus=youngs, poisson_ratio=nu, density=7800.0)


# ------------------------------------------------------------------------------------------- recorded runs with contact
def dome(rise: float, lower, upper) -> Mesh:
    """Two blocks, the lower side of the upper one bent up by ``rise`` at its corners (mid-side nodes on the paraboloid too)."""
    mesh = tc.two_blocks(lower=lower, upper=upper)
    nodes, top = mesh.nodes.copy(), tc.body_nodes(mesh, 2)
    out = 2.0 * ((nodes[top, :2] / tc.SIDE - 0.5) ** 2).sum(axis=1)
    nodes[top, 2] += rise * out * (2 * tc.HEIGHT - nodes[top, 2]) / tc.HEIGHT
    return dataclasses.replace(mesh, nodes=nodes, meta={})


def _recorded(mesh: Mesh, spec: StudySpec, how: dict, *, model: str = "linear_elastic", options=None, **more) -> tuple[NonlinearResult, ContactSet]:
    """One run on the host with SuperLU. ``how`` replaces the kind and the coefficient of the contacts that can slide."""
    spec = spec.model_copy(update={"contacts": [c if c.kind == "bonded" else c.model_copy(update=how) for c in spec.contacts]})
    contacts = contact_set(mesh, spec, finite=model in FINITE_MODELS, **(options or {}))
    return run(mesh, spec, model=model, contacts=contacts, linear_solve=SparseLU(), **more), contacts


def recorded_blocks(how: dict, folder: Path | None = None):
    """Two blocks, the upper one held by contact alone, through a gap: the help for the first touch is in it."""
    mesh = tc.two_blocks(gap=1e-5)
    return _recorded(mesh, guided(), how, f_ext=pressure_vector(mesh, 12, P))


def recorded_large(how: dict, folder: Path | None = None):
    """Large deformation: a small block pressed on a large one and moved aside, the points on the large one."""
    mesh = small_on_large()
    spec = study([Fixed(faces=faces(5)), Displacement(faces=faces(12), ux=2e-5, uy=1e-5)])
    return _recorded(mesh, spec, how, model="svk", options={"following": "a"}, follower=[FollowerPressure(mesh, [([12], P)])])


def recorded_dome(how: dict, folder: Path | None = None):
    """A dome that touches on a part of its face, a coarse mesh."""
    mesh = dome(2e-6, (4, 4, 2), (6, 6, 2))
    return _recorded(mesh, guided(), how, f_ext=pressure_vector(mesh, 12, 1e7), steps=steps_of(0.5))


def recorded_beside_a_tie(how: dict, folder: Path | None = None):
    """A block falls on another one that is tied to a third."""
    mesh = stack(0.0, 1e-5)
    spec = study([Frictionless(faces=faces(1, 7, 13, 3, 9, 15, 5))], [touching((12,), (17,)), Contact(kind="bonded", faces_a=faces(6), faces_b=faces(11))],
                 {body: STEEL for body in (1, 2, 3)})
    spec = spec.model_copy(update={"solver": spec.solver.model_copy(update={"extra": {"nl_tie_method": "mortar"}})})
    return _recorded(mesh, spec, how, f_ext=pressure_vector(mesh, 18, P))


def recorded_event(how: dict, folder: Path | None = None):
    """A push that closes a gap past yield, goes back until it opens, and comes again farther."""
    mesh, at = tc.two_blocks(gap=5e-6), (0.0, 0.4, 0.7, 1.0)
    share = PiecewiseLinear(at, [0.0, 4.0 / 6.0, -1.0 / 6.0, 1.0])
    spec = guided(Displacement(faces=faces(12), uz=-6e-5), materials={1: tc.HARDENING, 2: tc.HARDENING})
    u0 = np.asarray(supports_of(mesh, spec).u0)
    return _recorded(mesh, spec, how, model="j2_small", steps=steps_of(0.1), history=LoadHistory(points=at[1:-1], turns=at[1:-1], held=lambda t: share(t) * u0))


def recorded_rings(how: dict, folder: Path | None = None):
    """Two rings that fit each other, with large deformation: curved facets on both sides."""
    mesh = rings((2, 6, 1), (2, 9, 1))
    spec = study([Frictionless(faces=faces(*PLANES))], [touching((INNER_SIDE,), (OUTER_SIDE,))])
    return _recorded(mesh, spec, how, model="svk", follower=[FollowerPressure(mesh, [([BORE_FACE], 10 * P)])])


def recorded_hertz(how: dict, folder: Path | None = None):
    """The ball on a block on the coarse mesh of its case. Skips without the geometry engine or Gmsh."""
    import hertz_cases as hz

    from fea.fem.loads import assemble_loads

    case = hz.hertz("coarse", folder)
    spec = case.study.model_copy(update={"contacts": [c.model_copy(update=how) for c in case.study.contacts]})
    asked = {"friction": True} if how.get("kind") == "frictional" else {}
    contacts = ContactSet(case.mesh, plan_contacts(case.mesh, spec, case.materials, finite=False, **asked))
    result = solve_nonlinear(case.mesh, case.materials, f_ext=assemble_loads(case.mesh, spec, case.materials), constraints=supports_of(case.mesh, spec),
                             model="linear_elastic", options=steps_of(0.5), controls=CPU, contact=contacts, linear_solve=SparseLU())
    return result, contacts


#: Runs with contact and without friction. ``friction_records.json`` holds what they gave before the kernel knew of friction.
RECORDED_CONTACTS = {"blocks": recorded_blocks, "large deformation": recorded_large, "dome": recorded_dome, "beside a tie": recorded_beside_a_tie,
                     "event": recorded_event, "rings": recorded_rings, "hertz": recorded_hertz}


#: What the rows of the report have now and had not when the records were made.
ADDED_TO_ROWS = ("pressure_force_share",)


def recorded_rows(rows: list[dict]) -> list[dict]:
    """Rows of the report as the records have them: without what was added since."""
    return [{name: value for name, value in row.items() if name not in ADDED_TO_ROWS} for row in rows]


def contact_record_of(result: NonlinearResult, contacts: ContactSet) -> dict:
    """What is stored of a run with contact: the record of any run, every bit of the contact fields of every step, the rows of the report, the
    marks, and the mesh it was made on."""
    digest = hashlib.sha256()
    for step in result.steps:
        for name in ("contact_pressure", "contact_opening"):
            digest.update(np.ascontiguousarray(step.node_fields[name], dtype=np.float64).tobytes())
    rows = json.loads(json.dumps([recorded_rows(step.meta["contacts"]) for step in result.steps]))
    return json.loads(json.dumps({**hc.record_of(result), "contact_sha256": digest.hexdigest(), "rows": rows, "marks": contacts.marks(),
                                  "closed": [[r.n_closed, r.n_changed] for r in result.reports], "mesh": contacts.mesh.content_hash()}))


# ------------------------------------------------------------------------------------------------------- friction
MU = 0.3
NO_LATERAL = tc.STEEL_NO_LATERAL
#: Newton to round-off. Below 10 MPa of pressure the round-off of the places keeps a run from getting there.
TIGHT = NewtonControls(residual_tolerance=1e-11, correction_tolerance=1e-10, linear_bypass=1e-30, element_device="cpu", threads=2)


def rubbing(friction: float = MU, sides=JOINT) -> Contact:
    return touching(*sides, kind="frictional", friction=friction)


def base_held(*more, contacts=None, material: Material = NO_LATERAL, bodies=(1, 2), **fields) -> StudySpec:
    """Blocks of which only the lowest is held, at its base: friction alone holds the others along the joint."""
    return study([Fixed(faces=faces(5)), *more], [rubbing()] if contacts is None else contacts, {body: material for body in bodies}, **fields)


def pushed_block(lower=(5, 5, 2), upper=(4, 4, 2)) -> Mesh:
    """A block of 10 x 10 x 5 mm on one of 20 x 20 x 10 mm, a little off its middle; the faces are numbered as in ``two_blocks``."""
    low = box_mesh((0.02, 0.02, 0.01), lower, body=1)
    return tc.merge_meshes([low, tc.shift_faces(box_mesh((0.01, 0.01, 0.005), upper, origin=(0.005, 0.004, 0.01), body=2), 6)])


def shear_load(mesh: Mesh, pressure: float, shear: float, blocks: int = 2) -> np.ndarray:
    """The nodal forces of the uniform stress ``s_zz = -pressure, s_xz = shear`` on the top and on the faces x = 0 and x = L of stacked blocks."""
    out = traction_vector(mesh, 6 * blocks, (shear, 0.0, -pressure))
    for k in range(blocks):
        out = out + traction_vector(mesh, 6 * k + 2, (0.0, 0.0, shear)) - traction_vector(mesh, 6 * k + 1, (0.0, 0.0, shear))
    return out


def off_sheared(step, pressure: float, shear: float, turn=np.eye(3)) -> float:
    """Largest entry by which the stress differs from that uniform one, over the pressure. ``turn`` is the rotation of the whole model."""
    want = np.array([[0.0, 0.0, shear], [0.0, 0.0, 0.0], [shear, 0.0, -pressure]])
    return float(np.abs(stress_of(step) - turn @ want @ turn.T).max() / pressure)


def watched_states(contacts: ContactSet) -> list:
    """The state of the friction after every accepted increment, as the run goes on, with its displacement."""
    seen, advance = [], contacts.advance

    def watched(u, state):
        out = advance(u, state)
        seen.append((np.array(u), out))
        return out

    contacts.advance = watched
    return seen


def point_shear(contacts: ContactSet, state) -> np.ndarray:
    """The shear (n_points, 2) of a state along the two unit vectors of the set (Pa): positive resists a positive slide of the side with the points."""
    return state.elastic * contacts.stick_stiffness[:, None]


def body_force(contacts: ContactSet, u: np.ndarray, state, body: int) -> np.ndarray:
    """The force (N) of the contact on a body, from its nodes."""
    force = contacts.evaluate(np.asarray(u).ravel(), tangent=False, state=state).force.reshape(-1, 3)
    return -force[tc.body_nodes(contacts.mesh, body)].sum(axis=0)
