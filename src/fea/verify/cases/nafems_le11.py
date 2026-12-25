"""NAFEMS LE11: solid cylinder, taper and sphere under a prescribed temperature field (90-degree model)."""

from __future__ import annotations

import math
from pathlib import Path

from build123d import Axis, CenterArc, GeomType, Line, Plane, make_face, revolve

from fea.core.study import MaterialAssignment, StudySpec, StudyType

from ._geom import name_faces, of_type, plane, single_solid, write_named_step
from ._materials import elastic
from ._sources import ABQ_LE11, NAFEMS_TNSB
from ._spec import recipe, rollers
from .base import (
    BenchmarkCase,
    FaceFact,
    GeometryFacts,
    LocalSizeHint,
    MeshGuidance,
    PointValue,
    SymmetryPlane,
    Target,
    TemperatureField,
    mm,
    stress_bands,
)

CASE_ID = "nafems_le11"
#: Radii and heights of the profile, mm. The taper starts on the outer sphere at ``taper_z0`` (30 degrees up).
PARAMS = {"inner_radius": 1000.0, "outer_radius": 1400.0, "bore_radius": 707.1, "neck_radius": 1000.0,
          "taper_z0": 700.0, "taper_z1": 1390.0, "height": 1790.0}
MATERIAL = elastic("nafems_le11_steel", 210e9, 0.3, 7850.0, "NAFEMS LE11 definition (density not used)",
                   thermal_expansion=2.3e-4)
SIGMA_A = -105e6  # Pa
POINT_A = (1000.0, 0.0, 0.0)
ALTAIR_LE11 = "https://help.altair.com/hwsolvers/os/topics/solvers/os/nafems_test_problem_le11_r.htm"


def _corners(inner_radius: float, outer_radius: float, bore_radius: float, taper_z0: float) -> tuple[float, float]:
    """Radius where the taper leaves the outer sphere, and height where the bore meets the inner sphere."""
    return math.sqrt(outer_radius**2 - taper_z0**2), math.sqrt(inner_radius**2 - bore_radius**2)


def build_geometry(out_dir: Path, *, inner_radius: float, outer_radius: float, bore_radius: float, neck_radius: float,
                   taper_z0: float, taper_z1: float, height: float) -> Path:
    """The profile in the x-z plane turned 90 degrees about z, from the +x to the +y axis."""
    r_taper, z_bore = _corners(inner_radius, outer_radius, bore_radius, taper_z0)
    up = math.degrees(math.asin(taper_z0 / outer_radius))
    inner_up = math.degrees(math.asin(z_bore / inner_radius))
    # Sketch on the XZ plane: local (r, z). Its normal is -y, so the revolve below goes the other way round.
    edges = [
        Line((inner_radius, 0), (outer_radius, 0)),
        CenterArc((0, 0), outer_radius, 0, up),
        Line((r_taper, taper_z0), (neck_radius, taper_z1)),
        Line((neck_radius, taper_z1), (neck_radius, height)),
        Line((neck_radius, height), (bore_radius, height)),
        Line((bore_radius, height), (bore_radius, z_bore)),
        CenterArc((0, 0), inner_radius, 0, inner_up),
    ]
    profile = Plane.XZ * make_face(edges)
    solid = single_solid(revolve(profile, axis=Axis.Z, revolution_arc=90))
    box = solid.bounding_box()
    if box.min.Y < -1e-6:  # turned towards -y: put the quarter in x >= 0, y >= 0
        solid = single_solid(solid.mirror(Plane.XZ))
    mid = (inner_radius + outer_radius) / 2
    rules = {
        "base": plane((0, 0, -1), 0.0),
        "top": plane((0, 0, 1), height),
        "sym_x": plane((-1, 0, 0), 0.0),
        "sym_y": plane((0, -1, 0), 0.0),
        "outer_sphere": of_type(GeomType.SPHERE, lambda f: f.position_at(0.5, 0.5).length > mid),
        "inner_sphere": of_type(GeomType.SPHERE, lambda f: f.position_at(0.5, 0.5).length < mid),
        "taper": of_type(GeomType.CONE),
        "neck": of_type(GeomType.CYLINDER, lambda f: _axis_distance(f) > (bore_radius + neck_radius) / 2),
        "bore": of_type(GeomType.CYLINDER, lambda f: _axis_distance(f) < (bore_radius + neck_radius) / 2),
    }
    return write_named_step(out_dir, CASE_ID, {"body": solid}, name_faces(solid, rules))


def _axis_distance(face) -> float:
    p = face.position_at(0.5, 0.5)
    return math.hypot(p.X, p.Y)


def _disc_strip(radius: float, z: float) -> float:
    """Area under a circle of ``radius``: the integral of sqrt(radius^2 - s^2) from 0 to z."""
    return 0.5 * (z * math.sqrt(radius**2 - z**2) + radius**2 * math.asin(z / radius))


def geometry_facts(*, inner_radius: float, outer_radius: float, bore_radius: float, neck_radius: float,
                   taper_z0: float, taper_z1: float, height: float) -> GeometryFacts:
    ri, ro, rb, rn, z0, z1, H = inner_radius, outer_radius, bore_radius, neck_radius, taper_z0, taper_z1, height
    r_taper, z_bore = _corners(ri, ro, rb, z0)
    cone_h = z1 - z0
    # Integrals of r^2 dz along the outer and the inner profile; the quarter volume is pi/4 of the difference.
    outer = ro**2 * z0 - z0**3 / 3 + cone_h * (r_taper**2 + r_taper * rn + rn**2) / 3 + rn**2 * (H - z1)
    inner = ri**2 * z_bore - z_bore**3 / 3 + rb**2 * (H - z_bore)
    volume = math.pi / 4 * (outer - inner)
    profile = (_disc_strip(ro, z0) + cone_h * (r_taper + rn) / 2 + rn * (H - z1)
               - _disc_strip(ri, z_bore) - rb * (H - z_bore))
    quarter = math.pi / 2
    faces = [
        FaceFact(name="base", count=1, area=quarter / 2 * (ro**2 - ri**2), surface="plane", normal=(0.0, 0.0, -1.0)),
        FaceFact(name="top", count=1, area=quarter / 2 * (rn**2 - rb**2), surface="plane", normal=(0.0, 0.0, 1.0)),
        FaceFact(name="sym_x", count=1, area=profile, surface="plane", normal=(-1.0, 0.0, 0.0)),
        FaceFact(name="sym_y", count=1, area=profile, surface="plane", normal=(0.0, -1.0, 0.0)),
        FaceFact(name="outer_sphere", count=1, area=quarter * ro * z0, surface="sphere"),
        FaceFact(name="inner_sphere", count=1, area=quarter * ri * z_bore, surface="sphere"),
        FaceFact(name="taper", count=1, area=quarter / 2 * (r_taper + rn) * math.hypot(cone_h, r_taper - rn), surface="cone"),
        FaceFact(name="neck", count=1, area=quarter * rn * (H - z1), surface="cylinder"),
        FaceFact(name="bore", count=1, area=quarter * rb * (H - z_bore), surface="cylinder"),
    ]
    return GeometryFacts(volume=volume, bodies={"body": volume}, faces=faces, points={"A": (ri, 0.0, 0.0)},
                         formula="pi/4 * (integral of r_outer^2 dz - integral of r_inner^2 dz)")


def case() -> BenchmarkCase:
    targets = [
        Target(
            name="szz_A", quantity="axial stress zz at point A (inner surface, base plane)",
            extraction=PointValue(field="stress", component="zz", point=mm(POINT_A)), value=SIGMA_A, unit="Pa",
            tolerances=stress_bands(), status="confirmed", basis="published", citation=ABQ_LE11,
            confirmation="read from the free Abaqus benchmark page, which restates the NAFEMS reference; the Altair page "
            "gives the same reference",
            correction="the research synthesis gave -105 MPa without a component; review-07 fixed it as the axial (zz) "
            "stress. The Altair page turns the axes, so its component has another name",
        ),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.THERMAL_STRESS,
        materials=[MaterialAssignment(material=MATERIAL)],
        supports=rollers("sym_x", "sym_y", "base", "top"),
        reference_temperature=273.15,
        assumptions=["linear elastic", "temperature field prescribed, not solved", "stress free at 0 degC",
                     "u_z held on the base and on the top face"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="NAFEMS LE11: solid cylinder, taper and sphere with a temperature field",
        study_type=StudyType.THERMAL_STRESS,
        tier="T1",
        summary="A thick axisymmetric body (a spherical shell that tapers into a hollow cylinder) is held axially on both "
        "end faces and carries a temperature that rises linearly with radius and height. A quarter turn is modelled "
        "with symmetry on both cut faces. The target is the axial stress at the inner edge of the base.",
        source=NAFEMS_TNSB.model_copy(update={"section": "test LE11"}),
        geometry=recipe(__name__, PARAMS, "profile turned 90 degrees about z; radii 707.1 to 1400 mm, height 1790 mm"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.2, 0.1, 0.05),
                          local=[LocalSizeHint(near_point=mm(POINT_A), radius=0.3, sizes=(0.1, 0.05, 0.025))],
                          notes="the stress at A sits on an edge of a curved surface and converges slowly"),
        model_fraction=0.25,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), faces=["sym_x"]), SymmetryPlane(normal=(0, 1, 0), faces=["sym_y"])],
        extensions=[TemperatureField(expression="sqrt(x**2 + y**2) + z", unit="degC")],
        traps=[
            "The temperature is given in degC with coordinates in metres, and the stress-free state is 0 degC. "
            "r + z is not linear in x, y and z, so the study's ``LinearTemperature`` cannot state it: it is in ``extensions``.",
            "Published ten-node tetrahedral results on this case are 6 to 12 % off (-91.97 and -98.68 MPa on the Altair "
            "page), so a coarse mesh can fail the 10 % band without a solver error.",
            "The FeenoX example uses heights about 7 mm larger than this profile; the target is the same, the geometry "
            "facts are not.",
        ],
        notes=["Second free source: " + ALTAIR_LE11],
    )
