"""Shared pieces of the impact cases: the explicit study, targets at a time, tolerance bands, the parts.

Millimetres for the parts, SI for everything else. The tolerances are suggestions for the owner; each is a
named constant. The cases themselves are in the ``impact_*`` modules.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from build123d import Align, Box, Circle, Edge, GeomType, Plane, Rectangle, Sphere, extrude

from fea.core.geometry import BodiesAll, BodiesByName
from fea.core.materials import Material
from fea.core.results import BodyMean, HistoryValue, ValueAtPoint
from fea.core.study import (
    InitialVelocity,
    MaterialAssignment,
    NonlinearOptions,
    RigidWall,
    SolverOptions,
    StudySpec,
    StudyType,
    TransientOptions,
)

from ._geom import center_where, name_faces, of_type, plane, single_solid, write_named_step
from ._parts import box_solid
from .base import FaceFact, GeometryFacts, PointValue, Tolerance, Vec3

# ------------------------------------------------------------ suggested tolerances
#: A displacement at a given time against a closed-form motion, as a share of the motion's own size.
TOL_MOTION_WARN = 0.02
TOL_MOTION_FAIL = 0.05
#: Forces and stresses of an impact: the plan's stress bands.
TOL_IMPACT_FORCE_WARN = 0.05
TOL_IMPACT_FORCE_FAIL = 0.10
#: Times of events (contact time, standstill).
TOL_EVENT_TIME_WARN = 0.02
TOL_EVENT_TIME_FAIL = 0.05
#: Speeds after an impact, as a share of the closing speed (a restitution of 1 +- this).
TOL_SPEED_WARN = 0.02
TOL_SPEED_FAIL = 0.05
#: Energy that should not be there (vibration left in a bar that theory leaves quiet), as a share of the kinetic energy.
TOL_ENERGY_WARN = 0.02
TOL_ENERGY_FAIL = 0.05
#: A block near the friction angle: its acceleration is the small difference of two forces (see the slope cases).
TOL_SLOPE_WARN = 0.05
TOL_SLOPE_FAIL = 0.10
#: Taylor's estimate of the final length against a three-dimensional solve with the same material.
TOL_TAYLOR_WARN = 0.02
TOL_TAYLOR_FAIL = 0.04


def motion_bands(scale: float, warn: float = TOL_MOTION_WARN, fail: float = TOL_MOTION_FAIL) -> list[Tolerance]:
    """Absolute bands as shares of ``scale`` (the size of the motion, force or energy compared)."""
    return [Tolerance(kind="warn", absolute=warn * abs(scale)), Tolerance(kind="fail", absolute=fail * abs(scale))]


def relative_bands(warn: float, fail: float) -> list[Tolerance]:
    return [Tolerance(kind="warn", relative=warn), Tolerance(kind="fail", relative=fail)]


def at_point(field: str, component: str, point_mm: Vec3, at: float | str = "last") -> PointValue:
    """A field component at a point given in millimetres, at a time in seconds or at the last step."""
    return PointValue(field=field, component=component, point=(point_mm[0] * 1e-3, point_mm[1] * 1e-3, point_mm[2] * 1e-3),
                      at=at)


def mean_velocity(body: str, component: str, at: float | None = None) -> BodyMean:
    """The velocity of a body's centre of mass at a time in seconds, or at the last step."""
    return BodyMean(field="velocity", component=component, bodies=BodiesByName(names=[body]), time=at)


def displacement_at(point_mm: Vec3, component: str) -> ValueAtPoint:
    """A displacement at a point given in millimetres, at the last step or to be followed over the steps."""
    return ValueAtPoint(field="displacement", component=component, point=tuple(1e-3 * x for x in point_mm))


def contact_force(series: Literal["wall_force", "pair_force"], component: str, reduce: str, since: float | None = None,
                  until: float | None = None) -> HistoryValue:
    """A number from the recorded force of the case's only wall (on the part) or only contact pair (of side b on side a)."""
    return HistoryValue(series=series, component=component, reduce=reduce, since=since, until=until)


def explicit_study(
    name: str,
    materials: Material | Sequence[MaterialAssignment],
    *,
    duration: float,
    output_interval: float,
    assumptions: Sequence[str],
    velocity: Vec3 | Mapping[str, Vec3] | None = None,
    walls: Sequence[RigidWall] = (),
    supports: Sequence[Any] = (),
    loads: Sequence[Any] = (),
    contacts: Sequence[Any] = (),
    amplitudes: Sequence[Any] = (),
    large_deformation: bool = False,
    plasticity: bool = False,
    precision: str = "mixed",
    record_interval: float | None = None,
) -> StudySpec:
    """A dynamic study on the explicit scheme.

    ``velocity`` is one start velocity for every body, or one per body name (a body left out starts at rest).
    ``record_interval`` (s) is how often forces and energies are recorded; None leaves it to the engine, which takes
    about a thousand records.
    """
    if velocity is None:
        start = []
    elif isinstance(velocity, Mapping):
        start = [InitialVelocity(bodies=BodiesByName(names=[body]), velocity=v) for body, v in velocity.items() if any(v)]
    else:
        start = [InitialVelocity(velocity=velocity)]
    if isinstance(materials, Material):
        materials = [MaterialAssignment(bodies=BodiesAll(), material=materials)]
    return StudySpec(
        name=name,
        type=StudyType.DYNAMIC,
        materials=list(materials),
        supports=list(supports),
        loads=list(loads),
        contacts=list(contacts),
        amplitudes=list(amplitudes),
        nonlinear=NonlinearOptions(large_deformation=large_deformation, plasticity=plasticity),
        transient=TransientOptions(duration=duration, output_interval=output_interval, scheme="explicit"),
        solver=SolverOptions(precision=precision, extra={"explicit_energy_interval": record_interval} if record_interval else {}),
        assumptions=list(assumptions),
        initial_velocity=start,
        rigid_walls=list(walls),
    )


# ------------------------------------------------------------------ two bars end on
def write_two_bars(out_dir: Path, stem: str, length_1: float, length_2: float, side: float) -> Path:
    """The striker on -length_1 <= x <= 0 and the target on 0 <= x <= length_2, both ``side`` square, touching at x = 0."""
    striker = box_solid((length_1, side, side), (-length_1, 0.0, 0.0))
    target = box_solid((length_2, side, side), (0.0, 0.0, 0.0))
    around = [plane((0, -1, 0), 0.0), plane((0, 1, 0), side), plane((0, 0, -1), 0.0), plane((0, 0, 1), side)]

    def lateral(face) -> bool:
        return any(rule(face) for rule in around)

    faces = {
        **name_faces(striker, {"striker_front": plane((1, 0, 0), 0.0), "striker_free": plane((-1, 0, 0), length_1),
                               "striker_side": lateral}),
        **name_faces(target, {"target_front": plane((-1, 0, 0), 0.0), "target_free": plane((1, 0, 0), length_2),
                              "target_side": lateral}),
    }
    return write_named_step(out_dir, stem, {"striker": striker, "target": target}, faces)


def two_bar_facts(length_1: float, length_2: float, side: float, points: Mapping[str, Vec3]) -> GeometryFacts:
    end = side * side
    faces = [
        FaceFact(name="striker_front", count=1, area=end, surface="plane", normal=(1.0, 0.0, 0.0)),
        FaceFact(name="striker_free", count=1, area=end, surface="plane", normal=(-1.0, 0.0, 0.0)),
        FaceFact(name="striker_side", count=4, area=4 * side * length_1, surface="plane"),
        FaceFact(name="target_front", count=1, area=end, surface="plane", normal=(-1.0, 0.0, 0.0)),
        FaceFact(name="target_free", count=1, area=end, surface="plane", normal=(1.0, 0.0, 0.0)),
        FaceFact(name="target_side", count=4, area=4 * side * length_2, surface="plane"),
    ]
    volumes = {"striker": end * length_1, "target": end * length_2}
    return GeometryFacts(volume=sum(volumes.values()), bodies=volumes, faces=faces, points=dict(points),
                         formula="side^2 * (length_1 + length_2)")


# ------------------------------------------------------------------ quarter ball
#: The circle that bounds the contact cap is stored as an approximated curve on the sphere: its areas carry this error.
BALL_AREA_REL_TOL = 1e-8


def _cap_height(radius: float, cap: float) -> float:
    """Height of the contact cap: how far the circle of radius ``cap`` on the ball lies above its lowest point."""
    return radius - math.sqrt(radius * radius - cap * cap)


def _imprint(solid: Any, edge: Edge) -> Any:
    """The solid with the face the edge lies on split along it (the solid itself stays in one piece)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.collections import List_TopoDS_Shape

    arguments, tools = List_TopoDS_Shape(), List_TopoDS_Shape()
    arguments.Append(solid.wrapped)
    tools.Append(edge.wrapped)
    splitter = BRepAlgoAPI_Splitter()
    splitter.SetArguments(arguments)
    splitter.SetTools(tools)
    splitter.Build()
    return single_solid(type(solid).cast(splitter.Shape()))


def write_quarter_ball(out_dir: Path, stem: str, radius: float, clearance: float, cap: float) -> Path:
    """The x >= 0, y >= 0 quarter of a ball whose lowest point is ``clearance`` above the plane z = 0.

    The part of its surface within ``cap`` of the vertical axis at the bottom is a face of its own (``ball_contact``),
    so that the mesh can be made fine where the ball touches: a mesh recipe refines faces, not points.
    """
    R = radius
    # The sphere's parametric axis is tilted so that its poles and its seam lie off the modelled quarter (STEP
    # does not store the degenerate edge at a pole; see hertz_sphere_flat).
    tilted = Plane(origin=(0, 0, clearance + R), x_dir=(-1, -1, 1), z_dir=(1, -1, 0))
    corner = Box(2 * R, 2 * R, 2 * R + clearance, align=(Align.MIN, Align.MIN, Align.MIN))
    whole = single_solid((tilted * Sphere(R)) & corner)
    rim = clearance + _cap_height(R, cap)
    ball = _imprint(whole, Edge.make_circle(cap, Plane(origin=(0, 0, rim)), start_angle=0, end_angle=90))
    faces = name_faces(ball, {
        "ball_contact": of_type(GeomType.SPHERE, center_where(lambda x, y, z: z < rim)),
        "ball_surface": of_type(GeomType.SPHERE, center_where(lambda x, y, z: z > rim)),
        "ball_sym_x": plane((-1, 0, 0), 0.0),
        "ball_sym_y": plane((0, -1, 0), 0.0),
    })
    return write_named_step(out_dir, stem, {"ball": ball}, faces)


def quarter_ball_facts(radius: float, cap: float, points: Mapping[str, Vec3]) -> GeometryFacts:
    R = radius
    half_disc = math.pi * R * R / 2
    cap_area = math.pi * R * _cap_height(R, cap) / 2  # a quarter of 2 pi R h
    faces = [
        FaceFact(name="ball_contact", count=1, area=cap_area, surface="sphere"),
        FaceFact(name="ball_surface", count=1, area=math.pi * R * R - cap_area, surface="sphere"),
        FaceFact(name="ball_sym_x", count=1, area=half_disc, surface="plane", normal=(-1.0, 0.0, 0.0)),
        FaceFact(name="ball_sym_y", count=1, area=half_disc, surface="plane", normal=(0.0, -1.0, 0.0)),
    ]
    volume = math.pi * R**3 / 3
    return GeometryFacts(volume=volume, bodies={"ball": volume}, faces=faces, area_rel_tol=BALL_AREA_REL_TOL, points=dict(points),
                         formula="pi R^3 / 3 (a quarter of the ball)")


# ------------------------------------------------------------------ quarter rod
def write_quarter_rod(out_dir: Path, stem: str, radius: float, length: float) -> Path:
    """The x >= 0, y >= 0 quarter of a round rod along z from z = 0 (the struck end) to z = length."""
    section = Circle(radius) & Rectangle(2 * radius, 2 * radius, align=(Align.MIN, Align.MIN))
    rod = single_solid(extrude(section, amount=length))
    faces = name_faces(rod, {
        "rod_surface": of_type(GeomType.CYLINDER),
        "rod_sym_x": plane((-1, 0, 0), 0.0),
        "rod_sym_y": plane((0, -1, 0), 0.0),
        "rod_front": plane((0, 0, -1), 0.0),
        "rod_rear": plane((0, 0, 1), length),
    })
    return write_named_step(out_dir, stem, {"rod": rod}, faces)


def quarter_rod_facts(radius: float, length: float, points: Mapping[str, Vec3]) -> GeometryFacts:
    end = math.pi * radius * radius / 4
    faces = [
        FaceFact(name="rod_surface", count=1, area=math.pi * radius * length / 2, surface="cylinder"),
        FaceFact(name="rod_sym_x", count=1, area=radius * length, surface="plane", normal=(-1.0, 0.0, 0.0)),
        FaceFact(name="rod_sym_y", count=1, area=radius * length, surface="plane", normal=(0.0, -1.0, 0.0)),
        FaceFact(name="rod_front", count=1, area=end, surface="plane", normal=(0.0, 0.0, -1.0)),
        FaceFact(name="rod_rear", count=1, area=end, surface="plane", normal=(0.0, 0.0, 1.0)),
    ]
    volume = end * length
    return GeometryFacts(volume=volume, bodies={"rod": volume}, faces=faces, points=dict(points),
                         formula="pi R^2 L / 4 (a quarter of the rod)")
