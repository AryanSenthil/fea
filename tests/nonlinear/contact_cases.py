"""Runs, meshes and references for the tests of contact in the nonlinear driver. This file holds no tests.

``run`` goes the way a study goes: supports without the sliding contacts (and with the ties, if there are any), the plans of the
contacts, the set, the driver. The references (``uniaxial_joint``, ``lame``) are written out here and use nothing of
``fea.nonlinear``. The rings are those of ``tests/fem/tie_curved_cases.py``, which this folder cannot import by name.
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import history_cases as hc
import numpy as np
import tie_nl_cases as tc
from nonlinear_helpers import faces, rotation_matrix, traction_vector, uniaxial_supports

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
    return ContactSet(mesh, plan_contacts(mesh, spec, tc.materials_of(spec), finite=finite, options=options))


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
