"""References and problems for the tests of load histories in the nonlinear driver. This file holds no tests.

The one-dimensional return mappings are written out here in plain NumPy and use nothing of ``fea.nonlinear``. For linear
isotropic hardening and one stress component they are exact from corner to corner of a history, however the way between
two corners is divided: the strain only goes one way there, and stress and plastic strain follow in closed form.

``RECORDED_RUNS`` are runs without a history. ``test_load_history.py`` holds the numbers they gave before the driver knew
about histories.
"""

from __future__ import annotations

import hashlib

import numpy as np
import tie_nl_cases as tc
from nonlinear_helpers import (
    assigned,
    face_dofs,
    faces,
    rotated_mesh,
    rotation_matrix,
    traction_vector,
    uniaxial_supports,
)

from fea.core.materials import Material
from fea.core.study import Displacement, Fixed, Frictionless, NonlinearOptions, StudySpec
from fea.core.testing import box_mesh
from fea.fem.constraints import build_constraints
from fea.nonlinear.driver import NewtonControls, NonlinearResult, solve_nonlinear
from fea.nonlinear.follower import FollowerPressure
from fea.nonlinear.linsolve import SparseLU
from fea.nonlinear.moment import FaceMoment

E, NU, SY = 200e9, 0.3, 250e6
#: d(yield stress) / d(equivalent plastic strain) of ``HARDENING``, Pa.
H = 10e9
G, BULK = E / (2.0 * (1.0 + NU)), E / (3.0 * (1.0 - 2.0 * NU))
ELASTIC = Material(name="elastic", youngs_modulus=E, poisson_ratio=NU, density=7800.0)
HARDENING = Material(name="hardening", youngs_modulus=E, poisson_ratio=NU, density=7800.0, plastic_curve=[(SY, 0.0), (SY + H, 1.0)])
#: A rotation with no axis in common with the mesh: every support plane is oblique.
TURN = rotation_matrix((1.0, 2.0, 3.0), 0.7)
#: Newton to round-off: a run then differs from a closed form by the arithmetic and not by where the iteration stopped.
TIGHT = NewtonControls(residual_tolerance=1e-11, correction_tolerance=1e-10, linear_bypass=1e-30, element_device="cpu", threads=2)


# ------------------------------------------------------------------------------------- one-dimensional references
def uniaxial_stress_path(strains, thermal=None) -> tuple[np.ndarray, np.ndarray]:
    """Axial stress and equivalent plastic strain at the corners of an axial strain history, sides free to move.

    ``strains`` are the total axial strains at the corners, ``thermal`` the expansion ``alpha dT`` at the same corners. The
    bar starts without stress.
    """
    strains = np.asarray(strains, dtype=np.float64)
    elastic_part = strains if thermal is None else strains - np.asarray(thermal, dtype=np.float64)
    plastic, peeq, out = 0.0, 0.0, []
    for strain in elastic_part:
        trial = E * (strain - plastic)
        over = abs(trial) - (SY + H * peeq)
        flow = max(over, 0.0) / (E + H)
        plastic += np.sign(trial) * flow
        peeq += flow
        out.append((E * (strain - plastic), peeq))
    stress, strain = np.array(out).T
    return stress, strain


def uniaxial_strain_path(strains) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Axial stress, side stress and equivalent plastic strain at the corners of an axial strain history, sides held.

    With ``q = axial - side`` and the axial plastic strain ``ep`` (the sides get ``-ep / 2`` each): ``q = 2 G e - 3 G ep``, and
    the mean stress is ``K e``.
    """
    plastic, peeq, out = 0.0, 0.0, []
    for strain in np.asarray(strains, dtype=np.float64):
        trial = 2.0 * G * strain - 3.0 * G * plastic
        flow = max(abs(trial) - (SY + H * peeq), 0.0) / (3.0 * G + H)
        plastic += np.sign(trial) * flow
        peeq += flow
        q = 2.0 * G * strain - 3.0 * G * plastic
        out.append((BULK * strain + 2.0 * q / 3.0, BULK * strain - q / 3.0, peeq))
    axial, side, strain = np.array(out).T
    return axial, side, strain


# ---------------------------------------------------------------------------------------- runs without a history
def _direct() -> SparseLU:
    """The direct linear solver of the recorded runs: SuperLU in this process."""
    return SparseLU()


def recorded_dead_load() -> NonlinearResult:
    """J2 at small strain: a function of the load factor that goes up and down, a prescribed end and a warm half."""
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 2, 1))
    side = face_dofs(mesh, 2, 1)
    fixed = np.concatenate([uniaxial_supports(mesh), side])
    fixed, first = np.unique(fixed, return_index=True)
    values = np.concatenate([np.zeros(uniaxial_supports(mesh).size), np.full(side.size, 2e-4)])[first]
    load = traction_vector(mesh, 2, (1.2 * SY, 0.0, 0.1 * SY))
    warm = np.where(mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 0] > 1.0, 4e-4, 0.0)
    return solve_nonlinear(mesh, {1: HARDENING}, f_ext=lambda t: min(2.0 * t, 2.0 - 1.5 * t) * load, fixed_dofs=fixed, fixed_values=values,
                           thermal_strain=warm, model="j2_small", options=NonlinearOptions(initial_increment=0.2, max_increment=0.3),
                           controls=NewtonControls(load_points=(0.5,), element_device="cpu", threads=1), linear_solve=_direct())


def recorded_follower_loads() -> NonlinearResult:
    """J2 at finite strain on oblique planes: a follower pressure, a moment, a prescribed face, warmth and a cut increment."""
    mesh = rotated_mesh(box_mesh((2.0, 1.0, 1.0), (2, 2, 1)), TURN)
    push = TURN @ np.array([1.5e-2, 0.0, 0.0])
    study = StudySpec(name="block", type="nonlinear_static", materials=[assigned(HARDENING)],
                      supports=[Frictionless(faces=faces(3)), Frictionless(faces=faces(5)),
                                Displacement(faces=faces(1), ux=push[0], uy=push[1], uz=push[2])])
    follower = [FollowerPressure(mesh, [([4], 1.2 * SY)]), FaceMoment(mesh, [2], TURN @ np.array([0.0, 2.0e7, 0.0]))]
    return solve_nonlinear(mesh, {1: HARDENING}, f_ext=np.zeros(mesh.n_dof), constraints=build_constraints(mesh, study), follower=follower,
                           thermal_strain=np.full(mesh.n_tets, 1e-3), model="j2_log",
                           options=NonlinearOptions(initial_increment=1.0, max_increment=1.0),
                           controls=NewtonControls(max_iterations=4, element_device="cpu", threads=1), linear_solve=_direct())


def recorded_tie() -> NonlinearResult:
    """J2 at small strain across a tie whose followed face is moved, with a pull on the block that follows."""
    mesh = tc.two_blocks()
    study = tc.tie_study([Fixed(faces=faces(5)), Displacement(faces=faces(tc.LOWER_TOP), ux=1e-5, uz=2e-5)],
                         material=tc.HARDENING, plasticity=True, increment=0.4)
    return solve_nonlinear(mesh, tc.materials_of(study), f_ext=traction_vector(mesh, 12, (0.4 * SY, 0.0, 0.9 * SY)),
                           constraints=tc.tied_constraints(mesh, study), model="j2_small", options=study.nonlinear,
                           controls=NewtonControls(element_device="cpu", threads=1), linear_solve=_direct())


RECORDED_RUNS = {"dead load": recorded_dead_load, "follower loads": recorded_follower_loads, "tie": recorded_tie}
#: How many values of every field a record holds beside the digest of all of them.
PICKED = 8


def record_of(result: NonlinearResult) -> dict:
    """What is stored of a run: the digest of every bit of its fields, its increments, and some values in full."""
    fields = {"u": result.state.u, "peeq": result.state.peeq, "stress": result.steps[-1].elem_fields["stress_ip"],
              "reaction": result.steps[-1].node_fields["reaction_force"]}
    digest = hashlib.sha256()
    picked = {}
    for name, value in fields.items():
        value = np.ascontiguousarray(value, dtype=np.float64)
        digest.update(value.tobytes())
        flat = value.reshape(-1)
        largest = np.sort(np.argsort(-np.abs(flat), kind="stable")[:: max(1, flat.size // (4 * PICKED))][:PICKED])
        picked[name] = [(int(k), float(flat[k]).hex()) for k in largest]
    return {"sha256": digest.hexdigest(), "increments": [(float(r.load_factor).hex(), r.converged, r.iterations) for r in result.reports],
            "picked": picked}
