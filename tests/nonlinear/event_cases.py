"""Studies with a time axis for the tests of load histories in the study adapter. This file holds no tests."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import sphere_cases as sc
from nonlinear_helpers import assigned, faces

from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import (
    Amplitude,
    Frictionless,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.nonlinear.study import run_nonlinear_study

#: Length of the events, s. No power of two and not 1: a fraction taken for a time, or the other way round, shows.
DURATION = 12.0
#: Up to the full load and back, over ``DURATION``.
UP_AND_DOWN = ((0.0, 0.0), (0.5 * DURATION, 1.0), (DURATION, 0.0))
#: The two types of study that run as an event.
EVENT_TYPES = ("quasi_static", "nonlinear_static")


def amplitude(name: str, *points: tuple[float, float]) -> Amplitude:
    return Amplitude(name=name, points=[list(point) for point in points])


def event_study(material: Material, supports=(), loads=(), *, study_type: str = "quasi_static", amplitudes=(), step: float = 0.25,
                duration: float = DURATION, output: float | None = None, transient: dict | None = None, nonlinear: dict | None = None,
                solver: dict | None = None, extra: dict | None = None, **fields) -> StudySpec:
    """A resolved study of one body. ``step`` is the first and the largest increment and ``output`` the interval of the results, both
    as fractions of the event. It runs on the CPU."""
    return StudySpec(
        name="event", type=study_type, materials=[assigned(material)], supports=list(supports), loads=list(loads), amplitudes=list(amplitudes),
        transient=TransientOptions(duration=duration, output_interval=None if output is None else output * duration, **(transient or {})),
        nonlinear=NonlinearOptions(**{"initial_increment": step, "max_increment": step, "large_deformation": False,
                                      "plasticity": material.plastic_curve is not None or material.yield_strength is not None, **(nonlinear or {})}),
        solver=SolverOptions(device="cpu", extra=dict(extra or {}), **(solver or {})), **fields)


@lru_cache(maxsize=4)
def octant(sphere: sc.Sphere, n: int, layers: int) -> Mesh:
    return sc.octant(sphere.a, sphere.b, n, layers)


def sphere_study(sphere: sc.Sphere, study_type: str = "quasi_static", *, step: float = 0.1, output: float | None = 0.1, scale: float = 1.0,
                 points=UP_AND_DOWN, **options) -> StudySpec:
    """The octant with sliding supports on its cut faces, its inner pressure up to ``scale`` times the pressure of the closed form and back."""
    return event_study(sphere.material, [Frictionless(faces=faces(face)) for face in sc.PLANES],
                       [PressureLoad(faces=faces(sc.INNER), magnitude=scale * sphere.pressure, amplitude="autofrettage")],
                       study_type=study_type, amplitudes=[amplitude("autofrettage", *points)], step=step, output=output, **options)


def run(mesh: Mesh, study: StudySpec, **options):
    """``run_nonlinear_study`` with the materials the study assigns."""
    materials = {int(body): item.material for item in study.materials for body in item.bodies.ids}
    return run_nonlinear_study(mesh, study, materials, **options)


def at_time(result, seconds: float):
    """The one step of a result at a time."""
    (step,) = [step for step in result.steps if step.value == seconds]
    return step


def status(result) -> dict[str, str]:
    return {check.name: check.status for check in result.checks}


def largest_apart(a, b) -> float:
    """Largest difference as a share of the largest value of ``b``."""
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())
