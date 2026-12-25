"""Studies for the tests of contact in the study adapter of the nonlinear solver. This file holds no tests.

``RECORDED`` are studies without a sliding contact. ``contact_study_records.json`` holds what the adapter made of them before it
knew of contacts, and ``record_of`` is what is stored of a result. ``asking`` turns contact on in a study.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable

import event_cases as ec
import history_cases as hc
import numpy as np
import tie_nl_cases as tc
from nonlinear_helpers import assigned, faces

from fea.core.mesh import Mesh
from fea.core.results import ResultSet
from fea.core.study import (
    Displacement,
    Fixed,
    ForceLoad,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
)
from fea.core.testing import box_mesh
from fea.nonlinear.study import run_nonlinear_study


def asking(study: StudySpec, **extra) -> StudySpec:
    """The same study with its contacts solved in-house (and whatever else is given in the solver extras), on the CPU."""
    solver = study.solver.model_copy(update={"device": "cpu", "extra": {**study.solver.extra, "nl_contact_method": "stiffness", **extra}})
    return study.model_copy(update={"solver": solver})


def run(mesh: Mesh, study: StudySpec, **options) -> ResultSet:
    """``run_nonlinear_study`` with the materials the study assigns."""
    return run_nonlinear_study(mesh, study, tc.materials_of(study), **options)


def statuses(result: ResultSet) -> dict[str, str]:
    return {check.name: check.status for check in result.checks}


# --------------------------------------------------------------------------------------- studies without a contact
def _bar() -> Mesh:
    return box_mesh((2.0, 1.0, 1.0), (2, 2, 1))


def _one_body(material, loads, **options) -> StudySpec:
    return StudySpec(name="block", type="nonlinear_static", materials=[assigned(material)], supports=[Fixed(faces=faces(1))], loads=loads,
                     nonlinear=NonlinearOptions(initial_increment=0.3, max_increment=0.4, **options), solver=SolverOptions(device="cpu", threads=1))


def recorded_elastic() -> tuple[Mesh, StudySpec]:
    """Large displacements of an elastic block under a force across it and a pressure that follows its face."""
    return _bar(), _one_body(hc.ELASTIC, [ForceLoad(faces=faces(2), vector=(0.0, 2e9, 0.5e9)), PressureLoad(faces=faces(6), magnitude=1e9)],
                             large_deformation=True, plasticity=False)


def recorded_plastic() -> tuple[Mesh, StudySpec]:
    """Past yield in two directions at small strain."""
    return _bar(), _one_body(hc.HARDENING, [ForceLoad(faces=faces(2), vector=(1.1 * hc.SY, 0.0, 0.1 * hc.SY))], large_deformation=False, plasticity=True)


def recorded_tie() -> tuple[Mesh, StudySpec]:
    """Two tied blocks, the upper one pulled past yield."""
    study = tc.tie_study([Fixed(faces=faces(5))], [ForceLoad(faces=faces(12), vector=(0.0, 0.05 * tc.SY * tc.SIDE**2, 1.05 * tc.SY * tc.SIDE**2))],
                         material=tc.HARDENING, plasticity=True, increment=0.4)
    study = tc.asking_for_ties(study)
    return tc.two_blocks(), study.model_copy(update={"solver": study.solver.model_copy(update={"threads": 1})})


def recorded_history() -> tuple[Mesh, StudySpec]:
    """An event: a force that goes up past yield and back through zero, and an end that moves aside."""
    study = ec.event_study(hc.HARDENING, [Fixed(faces=faces(1)), Displacement(faces=faces(2), uz=1e-4, amplitude="aside")],
                           [ForceLoad(faces=faces(2), vector=(1.1 * hc.SY, 0.0, 0.0), amplitude="force")],
                           amplitudes=[ec.amplitude("force", (0.0, 0.0), (0.5 * ec.DURATION, 1.0), (ec.DURATION, -0.5)),
                                       ec.amplitude("aside", (0.0, 0.0), (ec.DURATION, 1.0))], solver={"threads": 1})
    return _bar(), study


RECORDED: dict[str, Callable[[], tuple[Mesh, StudySpec]]] = {
    "elastic": recorded_elastic, "plastic": recorded_plastic, "tie": recorded_tie, "history": recorded_history}
#: Entries of the summary that hold times, or numbers of the linear solver that say how fast it was.
TIMED = ("increment_history", "linear_solves", "tie")


def record_of(result: ResultSet) -> dict:
    """The digest of every bit of every field of every step, the increments, the notes and checks, the names in the summary, and some
    values in full for another machine."""
    digest, picked = hashlib.sha256(), {}
    for step in result.steps:
        for kind in ("node_fields", "elem_fields"):
            for name, value in sorted(getattr(step, kind).items()):
                digest.update(name.encode() + np.ascontiguousarray(value, dtype=np.float64).tobytes())
    for name in ("displacement", "reaction_force"):
        flat = np.asarray(result.steps[-1].node_fields[name], dtype=np.float64).reshape(-1)
        at = np.sort(np.argsort(-np.abs(flat), kind="stable")[:8])
        picked[name] = [[int(k), float(flat[k]).hex()] for k in at]
    return {
        "sha256": digest.hexdigest(), "picked": picked,
        "increments": [[float(r["load_factor"]).hex(), r["converged"], r["iterations"]] for r in result.summary["increment_history"]],
        "summary_names": sorted(result.summary), "summary": {k: v for k, v in sorted(result.summary.items()) if k not in TIMED},
        "step_names": sorted({name for step in result.steps for name in (*step.node_fields, *step.elem_fields, *step.meta)}),
        "notes": list(result.provenance.notes), "checks": [[check.name, check.status, check.message] for check in result.checks],
    }
