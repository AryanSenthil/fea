"""Limit pressure of an elastic-perfectly-plastic thick cylinder in plane strain (needs CalculiX)."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import MaterialAssignment, NonlinearOptions, PressureLoad, StudySpec, StudyType
from fea.verify import analytic

from . import _parts
from ._materials import elastic
from ._spec import cite, closed_form, on, recipe, rollers
from .base import BenchmarkCase, Citation, GeometryFacts, LimitLoad, MeshGuidance, SymmetryPlane, Tolerance

CASE_ID = "epp_thick_cylinder"
PARAMS = {"inner_radius": 100.0, "outer_radius": 200.0, "height": 10.0}
NAMES = {"inner": "bore", "outer": "outer", "x0": "sym_x", "y0": "sym_y", "z0": "end_z0", "z1": "end_z1"}
YIELD = 240e6  # Pa
MATERIAL = elastic("benchmark_perfectly_plastic_steel", 210e9, 0.3, 7850.0, "benchmark definition (perfect plasticity)",
                   yield_strength=YIELD)
#: The run applies this multiple of the limit pressure, so it must stop converging before the end.
OVERLOAD = 1.1
#: Limit load bands (this case's own choice): the last converged increment sits just below the limit.
TOL_LIMIT_WARN, TOL_LIMIT_FAIL = 0.03, 0.05

FREE_SOURCE = Citation(
    document="arXiv 2405.04970 (thick cylinder under internal pressure, perfect plasticity)", section="section 4.2",
    access="free", url="https://arxiv.org/abs/2405.04970",
    note="states the same geometry, material and plane-strain limit pressure",
)
OTHER_SOURCES = (
    "https://bleyerj.github.io/comet-fenicsx/tours/nonlinear_problems/plasticity/plasticity.html",
    "https://ansyshelp.ansys.com/public/views/secured/corp/v252/en/wb_vm/wbvt_VM-WB-MECH-068.html",
)


def build_geometry(out_dir: Path, *, inner_radius: float, outer_radius: float, height: float) -> Path:
    """The x >= 0, y >= 0 quarter of a ring slice, z from 0 to ``height``."""
    return _parts.write_quarter_ring(out_dir, CASE_ID, inner_radius, outer_radius, height, NAMES, "cylinder")


def geometry_facts(*, inner_radius: float, outer_radius: float, height: float) -> GeometryFacts:
    return _parts.quarter_ring_facts(inner_radius, outer_radius, height, NAMES, "cylinder",
                                     {"bore": (inner_radius, 0.0, height / 2)})


def case() -> BenchmarkCase:
    a, b = PARAMS["inner_radius"] * 1e-3, PARAMS["outer_radius"] * 1e-3
    ref = analytic.elastic_plastic_cylinder(a, b, YIELD, plastic_radius=a, criterion="mises",
                                            poisson_ratio=MATERIAL.poisson_ratio, youngs_modulus=MATERIAL.youngs_modulus,
                                            ends="plane_strain")
    limit, onset = ref["limit_pressure"], ref["yield_onset_pressure_exact"]
    applied = OVERLOAD * limit
    targets = [
        closed_form("limit_pressure", "largest internal pressure the cylinder can carry", LimitLoad(reference=applied),
                    limit, "Pa",
                    [Tolerance(kind="warn", relative=TOL_LIMIT_WARN), Tolerance(kind="fail", relative=TOL_LIMIT_FAIL)],
                    cite(ref), "(2 / sqrt(3)) sigma_y ln(b / a)",
                    "closed form evaluated in code; the free sources give the same formula for the same radii and yield"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.NONLINEAR_STATIC,
        materials=[MaterialAssignment(material=MATERIAL)],
        supports=rollers("sym_x", "sym_y", "end_z0", "end_z1"),
        loads=[PressureLoad(faces=on("bore"), magnitude=applied)],
        nonlinear=NonlinearOptions(large_deformation=False, plasticity=True, initial_increment=0.05, max_increment=0.05,
                                   min_increment=1e-5),
        assumptions=["perfect plasticity (von Mises, no hardening)", "small strain", "plane strain slice"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Elastic-perfectly-plastic thick cylinder: limit pressure",
        study_type=StudyType.NONLINEAR_STATIC,
        tier="T1",
        summary="A cylinder with a 100 mm bore radius and a 200 mm outer radius yields at 240 MPa without hardening. The "
        "bore pressure is raised past the plastic limit in small steps; the largest converged pressure is compared "
        "with the closed-form collapse pressure in plane strain.",
        source=FREE_SOURCE,
        geometry=recipe(__name__, PARAMS, "quarter ring a = 100, b = 200 mm, 10 mm along z"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.02, 0.0133, 0.00667), notes="coarse = 5 TET10 through the wall"),
        model_fraction=0.25,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), faces=["sym_x"]), SymmetryPlane(normal=(0, 1, 0), faces=["sym_y"]),
                  SymmetryPlane(normal=(0, 0, 1), faces=["end_z0"]),
                  SymmetryPlane(normal=(0, 0, 1), offset=PARAMS["height"] * 1e-3, faces=["end_z1"])],
        needs_ccx=True,
        traps=[
            "The run is meant to stop converging. A harness must read the last converged load factor and not treat the "
            "stop as a solver failure.",
            f"First yield at the bore is at {onset / 1e6:.2f} MPa (derived from the elastic plane-strain state), so the "
            "limit is well beyond the elastic range.",
            "Large deformation is off on purpose: with it on, the growing bore changes the limit.",
            "Fully integrated linear elements lock in plastic flow; ten-node tetrahedra are used here.",
        ],
        notes=["Other free sources with the same formula: " + "; ".join(OTHER_SOURCES)],
    )
