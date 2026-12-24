"""A soft block on a rigid plane with Coulomb friction: what the three block cases share."""

from __future__ import annotations

import math
from pathlib import Path

from fea.core.study import Amplitude, Gravity, RigidWall, StudySpec, StudyType
from fea.verify import analytic

from ._impact import explicit_study
from ._materials import elastic
from ._parts import box_facts, write_box
from ._spec import recipe
from .base import BenchmarkCase, Citation, GeometryFacts, MeshGuidance, Target, Vec3

PARAMS = {"length": 40.0, "width": 20.0, "height": 10.0}
#: A soft, light solid: the slide lasts tens of milliseconds, which a stiff block's time step would not bear.
MATERIAL = elastic("benchmark_soft_block", 10e6, 0.3, 1000.0, "benchmark definition (closed-form case)")
#: Friction of the block that slides to rest.
FRICTION = 0.5
#: Friction of the slope cases. Lower on purpose: an undamped elastic block that starts to slide from rest with a
#: coefficient of 0.5 chatters on the plane, friction on some nodes turns round while the block is slower than it
#: vibrates, and it slides 14 % too far (measured with this project's explicit engine; 0.03 % with 0.2). The closed
#: form is for a rigid block, so the case stays where an elastic one behaves like it.
SLOPE_FRICTION = 0.2
GRAVITY = analytic.STANDARD_GRAVITY
NAMES = {"x0": "back", "x1": "front", "y0": "side", "y1": "side", "z0": "bottom", "z1": "top"}
#: Results are written this many times over the event; the targets sit on these times.
OUTPUTS = 40
#: The slope cases sit this far from the friction angle atan(mu), in degrees.
SLOPE_OFFSET_DEG = 5.0
SLOPE_DURATION = 0.060  # s
#: The weight of the slope cases comes on over this time: put on at once it makes the block bounce on the plane, and a
#: block that should hold creeps each time the normal force dips.
RAMP = 0.010  # s
RAMP_NAME = "weight_on"
SOURCE = Citation(document="Meriam, J. L., Kraige, L. G., Engineering Mechanics: Statics and Dynamics (Wiley)",
                  section="friction of a block on a plane; particle kinetics (any edition)", access="paid")


def block_points(length: float, width: float, height: float) -> dict[str, Vec3]:
    return {"centre": (length / 2, width / 2, height / 2)}


def write_block(out_dir: Path, stem: str, length: float, width: float, height: float) -> Path:
    """The block on 0 <= z <= height, its bottom on the plane z = 0, its length along x."""
    return write_box(out_dir, stem, (length, width, height), (0.0, 0.0, 0.0), NAMES, "block")


def block_facts(length: float, width: float, height: float) -> GeometryFacts:
    return box_facts((length, width, height), NAMES, "block", block_points(length, width, height))


def mass() -> float:
    return MATERIAL.density * PARAMS["length"] * PARAMS["width"] * PARAMS["height"] * 1e-9


def floor(friction: float) -> RigidWall:
    return RigidWall(name="floor", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), friction=friction)


def ramped_slide(acceleration: float, t: float) -> tuple[float, float]:
    """Distance and speed at time t >= RAMP of a block that starts from rest while its weight grows linearly over RAMP.

    Pull and friction grow together, so the acceleration is ``acceleration`` x t / RAMP on the ramp and constant after it.
    """
    if t < RAMP:
        raise ValueError(f"t = {t:g} s is on the ramp of {RAMP:g} s")
    return acceleration * (t * t / 2 - t * RAMP / 2 + RAMP * RAMP / 6), acceleration * (t - RAMP / 2)


def slope_gravity(angle: float) -> Vec3:
    """Gravity in the axes of a plane tilted by ``angle``: +x points down the slope, +z away from the plane."""
    return (GRAVITY * math.sin(angle), 0.0, -GRAVITY * math.cos(angle))


def block_study(case_id: str, *, duration: float, output_interval: float, gravity: Vec3, velocity: Vec3 | None,
                friction: float, assumptions: list[str], ramp: bool = False) -> StudySpec:
    """The block on its plane under ``gravity``, which acts in full from t = 0 or, with ``ramp``, grows over ``RAMP``."""
    history = [Amplitude(name=RAMP_NAME, points=[(0.0, 0.0), (RAMP, 1.0), (duration, 1.0)])] if ramp else []
    weight = f"gravity grows linearly from zero over the first {RAMP * 1e3:g} ms" if ramp else "gravity acts in full from t = 0"
    return explicit_study(
        case_id, MATERIAL, duration=duration, output_interval=output_interval,
        velocity=velocity, walls=[floor(friction)], loads=[Gravity(acceleration=gravity, amplitude=RAMP_NAME if ramp else None)],
        amplitudes=history,
        assumptions=["linear elastic block, stiff against its own weight", "rigid plane with Coulomb friction, one "
                     f"coefficient {friction:g} for sticking and sliding", weight, *assumptions],
    )


def block_case(module: str, case_id: str, title: str, summary: str, study: StudySpec, targets: list[Target],
               friction: float, traps: list[str], notes: list[str]) -> BenchmarkCase:
    return BenchmarkCase(
        id=case_id,
        title=title,
        study_type=StudyType.DYNAMIC,
        tier="T1",
        summary=summary,
        source=SOURCE,
        geometry=recipe(module, PARAMS, "a 40 x 20 x 10 mm block with its bottom on the plane z = 0"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.005, 0.0035, 0.0025), curved=False,
                          notes="the block moves as a rigid body: a coarse mesh is enough, the contact carries the case"),
        traps=[
            "Gravity put on at once makes the block bounce on a penalty contact: the normal force swings about the "
            "weight, and with it the friction force. The mean motion is still the closed form.",
            "A penalty friction law has an elastic stick range before it slides; it must be small against the motion read.",
            f"The block does not tip: friction coefficient x height = {friction * PARAMS['height']:g} mm against a length "
            f"of {PARAMS['length']:g} mm.",
            *traps,
        ],
        notes=notes,
    )
