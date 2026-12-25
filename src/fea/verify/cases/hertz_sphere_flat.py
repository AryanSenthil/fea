"""Hertz contact: an elastic ball pressed on an elastic flat, frictionless (quarter model, needs CalculiX)."""

from __future__ import annotations

import math
from pathlib import Path

from build123d import Align, Box, GeomType, Plane, Sphere

from fea.core.geometry import BodiesAll
from fea.core.study import Contact, ForceLoad, MaterialAssignment, NonlinearOptions, StudySpec, StudyType
from fea.verify import analytic

from ._geom import name_faces, of_type, plane, single_solid, write_named_step
from ._materials import elastic
from ._parts import box_solid
from ._spec import cite, closed_form, on, recipe, rollers
from .base import (
    TOL_EQUILIBRIUM,
    BenchmarkCase,
    Citation,
    FaceFact,
    GeometryFacts,
    LocalSizeHint,
    MeshGuidance,
    PointValue,
    ReactionResultant,
    SymmetryPlane,
    fail_within,
    stress_bands,
)

CASE_ID = "hertz_sphere_flat"
#: Quarter of the lower half of a ball resting on z = 0, and a quarter block below it.
PARAMS = {"ball_radius": 50.0, "block_side": 25.0}
MATERIAL = elastic("benchmark_contact_steel", 210e9, 0.3, 7850.0, "benchmark definition (closed-form case)")
FORCE = 10e3  # N on the full ball
FREE_SOURCE = Citation(document="Wikipedia, Contact mechanics", section="contact between a sphere and a half-space",
                       access="free", url="https://en.wikipedia.org/wiki/Contact_mechanics")


def build_geometry(out_dir: Path, *, ball_radius: float, block_side: float) -> Path:
    """Two bodies touching at the origin: the ball piece above z = 0, the block below."""
    R, s = ball_radius, block_side
    # The sphere's parametric axis is tilted so that its poles and its seam lie off the modelled piece. STEP
    # does not store the degenerate edge at a pole, and the strict importer cannot rebuild a spherical face
    # whose boundary touches one (seen here with the axis along z, x or y).
    tilted = Plane(origin=(0, 0, R), x_dir=(-1, -1, 1), z_dir=(1, -1, 0))
    corner = Box(2 * R, 2 * R, R, align=(Align.MIN, Align.MIN, Align.MIN))
    ball = single_solid((tilted * Sphere(R)) & corner)
    block = box_solid((s, s, s), (0.0, 0.0, -s))
    ball_faces = name_faces(ball, {
        "ball_surface": of_type(GeomType.SPHERE),
        "ball_top": plane((0, 0, 1), R),
        "ball_sym_x": plane((-1, 0, 0), 0.0),
        "ball_sym_y": plane((0, -1, 0), 0.0),
    })
    block_faces = name_faces(block, {
        "block_top": plane((0, 0, 1), 0.0),
        "block_bottom": plane((0, 0, -1), s),
        "block_sym_x": plane((-1, 0, 0), 0.0),
        "block_sym_y": plane((0, -1, 0), 0.0),
        "block_far_x": plane((1, 0, 0), s),
        "block_far_y": plane((0, 1, 0), s),
    })
    return write_named_step(out_dir, CASE_ID, {"ball": ball, "block": block}, {**ball_faces, **block_faces})


def geometry_facts(*, ball_radius: float, block_side: float) -> GeometryFacts:
    R, s = ball_radius, block_side
    disc = math.pi * R * R / 4
    square = s * s
    faces = [
        FaceFact(name="ball_surface", count=1, area=math.pi * R * R / 2, surface="sphere"),
        FaceFact(name="ball_top", count=1, area=disc, surface="plane", normal=(0.0, 0.0, 1.0)),
        FaceFact(name="ball_sym_x", count=1, area=disc, surface="plane", normal=(-1.0, 0.0, 0.0)),
        FaceFact(name="ball_sym_y", count=1, area=disc, surface="plane", normal=(0.0, -1.0, 0.0)),
        FaceFact(name="block_top", count=1, area=square, surface="plane", normal=(0.0, 0.0, 1.0)),
        FaceFact(name="block_bottom", count=1, area=square, surface="plane", normal=(0.0, 0.0, -1.0)),
        FaceFact(name="block_sym_x", count=1, area=square, surface="plane", normal=(-1.0, 0.0, 0.0)),
        FaceFact(name="block_sym_y", count=1, area=square, surface="plane", normal=(0.0, -1.0, 0.0)),
        FaceFact(name="block_far_x", count=1, area=square, surface="plane", normal=(1.0, 0.0, 0.0)),
        FaceFact(name="block_far_y", count=1, area=square, surface="plane", normal=(0.0, 1.0, 0.0)),
    ]
    volumes = {"ball": math.pi * R**3 / 6, "block": s**3}
    return GeometryFacts(volume=sum(volumes.values()), bodies=volumes, faces=faces, points={"contact": (0.0, 0.0, 0.0)},
                         formula="pi R^3 / 6 (an eighth of the ball) + s^3")


def case() -> BenchmarkCase:
    R, s = PARAMS["ball_radius"] * 1e-3, PARAMS["block_side"] * 1e-3
    ref = analytic.hertz_sphere(FORCE, R, MATERIAL.youngs_modulus, MATERIAL.poisson_ratio)
    radius, peak = ref["contact_radius"], ref["peak_pressure"]
    quarter = FORCE / 4
    targets = [
        closed_form("szz_contact", "stress zz at the first point of contact (minus the peak contact pressure)",
                    PointValue(field="stress", component="zz", point=(0.0, 0.0, 0.0)), -peak, "Pa", stress_bands(),
                    cite(ref), "-(3 F) / (2 pi a^2), a = (3 F R / (4 E*))^(1/3), 1/E* = 2 (1 - nu^2) / E"),
        closed_form("block_reaction_z", "reaction force z on the bottom of the block (a quarter of the load)",
                    ReactionResultant(faces=["block_bottom"], component="z"), quarter, "N", fail_within(TOL_EQUILIBRIUM),
                    cite(ref), "F / 4", "equilibrium"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.NONLINEAR_STATIC,
        materials=[MaterialAssignment(bodies=BodiesAll(), material=MATERIAL)],
        supports=rollers("ball_sym_x", "ball_sym_y", "block_sym_x", "block_sym_y", "block_bottom"),
        loads=[ForceLoad(faces=on("ball_top"), vector=(0.0, 0.0, -quarter))],
        contacts=[Contact(kind="frictionless", faces_a=on("ball_surface"), faces_b=on("block_top"))],
        nonlinear=NonlinearOptions(large_deformation=False, plasticity=False, initial_increment=0.05, max_increment=0.2),
        assumptions=["linear elastic", "frictionless contact", "contact patch small against both bodies"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Hertz contact of a steel ball on a steel flat",
        study_type=StudyType.NONLINEAR_STATIC,
        tier="T1",
        summary="A steel ball of 50 mm radius is pressed on a steel block with 10 kN without friction. A quarter of the "
        "lower half of the ball and a quarter of the block are modelled. Hertz's solution gives the peak contact "
        "pressure at the first point of contact.",
        source=FREE_SOURCE,
        geometry=recipe(__name__, PARAMS, "an eighth of a 50 mm ball above z = 0, a 25 mm cube below, touching at the origin"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.008, 0.006, 0.004), conformal_interfaces=False,
                          local=[LocalSizeHint(near_point=(0.0, 0.0, 0.0), radius=2 * radius,
                                               sizes=(radius / 4, radius / 8, radius / 12))],
                          notes="the contact patch needs its own fine size on both bodies; without the point size field "
                          "it has less than one element and the result means nothing"),
        model_fraction=0.25,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), faces=["ball_sym_x", "block_sym_x"]),
                  SymmetryPlane(normal=(0, 1, 0), faces=["ball_sym_y", "block_sym_y"])],
        needs_ccx=True,
        traps=[
            f"The contact radius is only {radius * 1e3:.2f} mm against a 50 mm ball.",
            "The two bodies touch at one point at the start, so nothing holds the ball vertically until contact forms. A "
            "force-driven run may need a weak spring, contact stabilisation or a first displacement-driven step.",
            "The bodies must not be merged: the mesh recipe turns conformal interfaces off.",
            "The origin lies in both bodies. Either side may be read; the two values should agree.",
            f"The block is {s / radius:.0f} contact radii deep and wide and its far sides are free, so it stands in for a "
            "half-space; its finite size matters much more for the approach of the bodies than for the peak pressure, "
            "which is why the approach is not a target.",
            "The ball's cut top carries a uniform traction. It is far enough away not to matter at the contact.",
            "The peak pressure is far above yield for ordinary steel; the case is elastic on purpose.",
        ],
        notes=["The two-dimensional line-contact variant is not a case yet. Against its published check (Ansys VM191) "
               "the formula gives the same contact half-width and an approach of the two axes that is 4.4 % smaller."],
    )
