"""An unsupported block: exactly six rigid-body modes, and the mass matrix adds up to rho V."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import MaterialAssignment, ModalOptions, StudySpec, StudyType
from fea.verify import analytic

from . import _parts
from ._materials import STEEL
from ._spec import cite, closed_form, recipe
from .base import (
    TOL_MASS,
    BenchmarkCase,
    Citation,
    GeometryFacts,
    MeshGuidance,
    RigidModeCount,
    TotalMass,
    fail_within,
)

CASE_ID = "free_free_block"
PARAMS = {"length": 100.0, "width": 60.0, "height": 40.0}
NAMES = {"x0": "x_min", "x1": "x_max", "y0": "y_min", "y1": "y_max", "z0": "z_min", "z1": "z_max"}
#: A count is right or wrong; half a mode is the widest band that still rejects every wrong integer.
COUNT_BAND = 0.5
MASS_SOURCE = Citation(document="Definition of mass, m = rho V", access="free", note="closed form evaluated in code")


def build_geometry(out_dir: Path, *, length: float, width: float, height: float) -> Path:
    """The block with one corner at the origin."""
    return _parts.write_box(out_dir, CASE_ID, (length, width, height), (0.0, 0.0, 0.0), NAMES, "block")


def geometry_facts(*, length: float, width: float, height: float) -> GeometryFacts:
    return _parts.box_facts((length, width, height), NAMES, "block")


def case() -> BenchmarkCase:
    ref = analytic.rigid_body_mode_count()
    mass = STEEL.density * PARAMS["length"] * PARAMS["width"] * PARAMS["height"] * 1e-9
    targets = [
        closed_form("rigid_modes", "number of rigid-body modes (frequency below 1 Hz)", RigidModeCount(), ref["n_rigid"],
                    "1", fail_within(absolute=COUNT_BAND), cite(ref), "3 translations + 3 rotations"),
        closed_form("total_mass", "total mass of the block", TotalMass(), mass, "kg", fail_within(TOL_MASS), MASS_SOURCE,
                    "rho lx ly lz"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.MODAL,
        materials=[MaterialAssignment(material=STEEL)],
        modal=ModalOptions(n_modes=12),
        assumptions=["no supports on purpose: the block floats", "linear elastic"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Free-free block: six rigid-body modes and total mass",
        study_type=StudyType.MODAL,
        tier="T0",
        summary="A 100 x 60 x 40 mm steel block without any support. An eigensolver must return six modes at zero "
        "frequency and then the elastic modes; the mass matrix must sum to rho V.",
        source=targets[0].citation,
        geometry=recipe(__name__, PARAMS, "block 100 x 60 x 40 mm"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.02, 0.01, 0.005)),
        traps=[
            "The stiffness matrix is singular: a shift-invert solver needs a shift away from zero.",
            "Rigid modes come out as small positive or negative numbers, not exact zeros. The first elastic mode is in "
            "the tens of kHz, so any cut between 1 Hz and 1 kHz separates them.",
            "A supported-model check that refuses unconstrained studies must let modal runs through.",
        ],
    )
