"""Studies for the tests of friction in the study adapter of the nonlinear solver. This file holds no tests.

``RECORDED_STUDIES`` are studies with contact and without friction. ``friction_study_records.json`` holds what the adapter made of them
before it took friction, and ``friction_record_of`` is what is stored of a result. The studies with friction follow: a uniform joint, a small
block on a large one, and the points and states of a run, which a result does not hold.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import contact_cases as cc
import contact_study_cases as csc
import event_cases as ec
import numpy as np
import tie_nl_cases as tc
from nonlinear_helpers import faces

from fea.core.errors import ConvergenceError
from fea.core.mesh import Mesh
from fea.core.results import ResultSet
from fea.core.study import (
    Contact,
    Displacement,
    Fixed,
    ForceLoad,
    Frictionless,
    PressureLoad,
    StudySpec,
    TransientOptions,
)

TOP = 12


# --------------------------------------------------------------------------------------- recorded studies without friction
def _one_thread(study: StudySpec, **extra) -> StudySpec:
    asked = csc.asking(study, **extra)
    return asked.model_copy(update={"solver": asked.solver.model_copy(update={"threads": 1})})


def _pressed(pressure: float = cc.P, face: int = TOP, **fields) -> StudySpec:
    fields.setdefault("nonlinear", cc.steps_of(0.5, large_deformation=False))
    return cc.study([Frictionless(faces=faces(*cc.GUIDES))], loads=[PressureLoad(faces=faces(face), magnitude=pressure)], **fields)


def recorded_blocks() -> tuple[Mesh, StudySpec]:
    """Two blocks, the upper one held by contact alone, through a gap."""
    return tc.two_blocks(gap=1e-5), _one_thread(_pressed())


def recorded_dome() -> tuple[Mesh, StudySpec]:
    """A dome that touches on a part of its face."""
    return cc.dome(2e-6, (4, 4, 2), (6, 6, 2)), _one_thread(_pressed(1e7))


def recorded_large() -> tuple[Mesh, StudySpec]:
    """Large deformation: a small block pressed on a large one and moved aside, the points on the large one."""
    supports = [Fixed(faces=faces(5)), Displacement(faces=faces(TOP), ux=2e-5, uy=1e-5)]
    study = cc.study(supports, loads=[PressureLoad(faces=faces(TOP), magnitude=cc.P)], nonlinear=cc.steps_of(0.5, large_deformation=True))
    return cc.small_on_large(), _one_thread(study, nl_contact_following="a")


def recorded_beside_a_tie() -> tuple[Mesh, StudySpec]:
    """A block falls on another one that is tied to a third."""
    study = cc.study([Frictionless(faces=faces(1, 7, 13, 3, 9, 15, 5))], [cc.touching((12,), (17,)), Contact(kind="bonded", faces_a=faces(6), faces_b=faces(11))],
                     {body: cc.STEEL for body in (1, 2, 3)}, loads=[PressureLoad(faces=faces(18), magnitude=cc.P)])
    return cc.stack(0.0, 1e-5), _one_thread(study, nl_tie_method="mortar")


def _event(limit: int = 200, output: float | None = None) -> StudySpec:
    push = [(0.0, 0.0), (4.0, 4.0 / 6.0), (7.0, -1.0 / 6.0), (10.0, 1.0)]
    return cc.study([Frictionless(faces=faces(*cc.GUIDES)), Displacement(faces=faces(TOP), uz=-6e-5, amplitude="push")],
                    materials={1: tc.HARDENING, 2: tc.HARDENING}, type="quasi_static", amplitudes=[ec.amplitude("push", *push)],
                    transient=TransientOptions(duration=10.0, output_interval=output), nonlinear=cc.steps_of(0.1, plasticity=True, large_deformation=False, max_increments=limit))


def recorded_event() -> tuple[Mesh, StudySpec]:
    """A push that closes a gap past yield, goes back until it opens, and comes again farther."""
    return tc.two_blocks(gap=5e-6), _one_thread(_event())


def recorded_stop() -> tuple[Mesh, StudySpec]:
    """The same event out of increments on the way: what is stored to go on from, and the marks of its inputs."""
    return tc.two_blocks(gap=5e-6), _one_thread(_event(limit=6, output=5.0))


def recorded_hertz(folder: Path) -> tuple[Mesh, StudySpec, dict]:
    """The ball on a block on the coarse mesh of its case. Skips without the geometry engine or Gmsh."""
    import hertz_cases as hz

    case = hz.hertz("coarse", folder)
    study = hz.in_house(case.study, device="cpu")
    return case.mesh, study.model_copy(update={"solver": study.solver.model_copy(update={"threads": 1})}), case.materials


RECORDED_STUDIES: dict[str, Callable[..., tuple]] = {
    "blocks": recorded_blocks, "dome": recorded_dome, "large deformation": recorded_large, "beside a tie": recorded_beside_a_tie,
    "event": recorded_event, "stopped event": recorded_stop, "hertz": recorded_hertz}


def outcome(mesh: Mesh, study: StudySpec, materials: dict | None = None) -> ResultSet:
    """The result of a study, or what it reached when it stopped."""
    from fea.nonlinear.study import run_nonlinear_study

    try:
        return run_nonlinear_study(mesh, study, tc.materials_of(study) if materials is None else materials)
    except ConvergenceError as error:
        return error.partial


def friction_record_of(result: ResultSet, mesh: Mesh) -> dict:
    """The record of any result, the rows of the contacts of every step, and the mesh. The seconds that the contact took are left out, and so is
    what the rows have had since the records were made (``cc.ADDED_TO_ROWS``)."""
    record = csc.record_of(result)
    record["summary"]["contact"] = {k: v for k, v in record["summary"]["contact"].items() if k != "seconds"}
    record["summary"]["contact"]["pairs"] = cc.recorded_rows(record["summary"]["contact"]["pairs"])
    record["summary"]["contact_units"] = {k: v for k, v in record["summary"]["contact_units"].items() if k not in cc.ADDED_TO_ROWS}
    record["rows"] = [cc.recorded_rows(step.meta["contacts"]) for step in result.steps]
    record["options"] = {k: v for k, v in result.provenance.options.items() if k != "controls"}
    record["mesh"] = mesh.content_hash()
    return json.loads(json.dumps(record))


# ----------------------------------------------------------------------------------------------------- studies with friction
P, MU = cc.P, cc.MU
AREA, SIDE_AREA = tc.SIDE**2, tc.SIDE * tc.HEIGHT  # m^2: of the joint of two equal blocks, and of one side of one block
SMALL_AREA = 1.0e-4  # m^2, of the upper block of ``cc.pushed_block``


def joint_mesh(gap: float = 0.0) -> Mesh:
    return tc.two_blocks(lower=(3, 3, 2), upper=(4, 4, 2), gap=gap)


def shear_forces(shear: float, blocks: int = 2, **more) -> list[ForceLoad]:
    """The forces on the faces x = 0 and x = L of stacked blocks that belong to the uniform shear ``s_xz = shear`` (not the one on the top)."""
    return [ForceLoad(faces=faces(6 * k + face), vector=(0.0, 0.0, sign * shear * SIDE_AREA), **more) for k in range(blocks) for face, sign in ((1, -1.0), (2, 1.0))]


def uniform_joint(q: float, *more, friction: float = MU, large: bool = False, step: float = 0.5, **fields) -> StudySpec:
    """Two equal blocks under the pressure ``P`` and the shear ``q MU P``, which are uniform. Friction alone holds the upper one."""
    shear = q * MU * P
    loads = [ForceLoad(faces=faces(TOP), vector=(shear * AREA, 0.0, -P * AREA)), *shear_forces(shear), *more]
    fields.setdefault("nonlinear", cc.steps_of(step, large_deformation=large))
    return cc.base_held(contacts=[cc.rubbing(friction)], loads=loads, **fields)


def small_block(q: float, *, large: bool = False, step: float = 0.25, material=cc.STEEL) -> StudySpec:
    """A small block pressed on a large one and pushed along it by dead forces on its top."""
    return cc.base_held(loads=[ForceLoad(faces=faces(TOP), vector=(q * MU * P * SMALL_AREA, 0.0, -P * SMALL_AREA))], material=material,
                        nonlinear=cc.steps_of(step, large_deformation=large))


def pressed_then_pushed(q: float, *, large: bool = False, step: float = 0.125) -> StudySpec:
    """The small block as an event of 2 s: pressed in the first second, then pushed with a force that ends at ``q MU P``. Its largest value
    ``MU P`` times the area is the same for every ``q``, so that runs with different ends have one scale."""
    amplitudes = [ec.amplitude("press", (0.0, 0.0), (1.0, 1.0), (2.0, 1.0)), ec.amplitude("push", (0.0, 0.0), (1.0, 0.0), (2.0, q))]
    loads = [ForceLoad(faces=faces(TOP), vector=(0.0, 0.0, -P * SMALL_AREA), amplitude="press"), ForceLoad(faces=faces(TOP), vector=(MU * P * SMALL_AREA, 0.0, 0.0), amplitude="push")]
    return cc.base_held(loads=loads, material=cc.STEEL, type="quasi_static", amplitudes=amplitudes, transient=TransientOptions(duration=2.0),
                        nonlinear=cc.steps_of(step, large_deformation=large))


def watched_run(monkeypatch, mesh: Mesh, study: StudySpec, materials: dict | None = None) -> SimpleNamespace:
    """Run a study and keep what the result does not hold: the contact set of the run, and displacement and friction state after every accepted
    increment. ``error`` is the stop of a run that did not reach its end, and ``result`` then what it reached."""
    from fea.nonlinear import study as adapter

    kept, original = SimpleNamespace(contacts=None, states=None, error=None, result=None), adapter._problems

    def problems(*args):
        out = original(*args)
        kept.contacts = out[1].contact_set
        kept.states = cc.watched_states(kept.contacts)
        return out

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "_problems", problems)
        try:
            kept.result = adapter.run_nonlinear_study(mesh, study, tc.materials_of(study) if materials is None else materials)
        except ConvergenceError as error:
            kept.error, kept.result = error, error.partial
    return kept


def shear_on(contacts, state, body_side: str = "a") -> np.ndarray:
    """The shear traction (n_points, 3) at the points in global axes (Pa), on side ``body_side``."""
    sign = -1.0 if contacts.plans[0].following == body_side else 1.0
    return sign * np.einsum("ni,nij->nj", cc.point_shear(contacts, state), contacts._along)
