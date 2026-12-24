"""Simply supported square plate in uniaxial compression: buckling coefficient k = 4 (quarter model)."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import (
    BucklingOptions,
    Displacement,
    MaterialAssignment,
    PressureLoad,
    StudySpec,
    StudyType,
)
from fea.verify import analytic

from . import _parts
from ._materials import STEEL
from ._spec import cite, closed_form, on, recipe, rollers
from .base import (
    TOL_BUCKLING,
    BenchmarkCase,
    BucklingFactor,
    Citation,
    GeometryFacts,
    MeshGuidance,
    SymmetryPlane,
    fail_within,
)

CASE_ID = "plate_buckling_ss"
#: Quarter plate: half-length along x (load direction), half-width along y, thickness along z.
PARAMS = {"half_length": 250.0, "half_width": 250.0, "thickness": 5.0}
PRESSURE = 1e6  # Pa, compression on the loaded edge; the load factor multiplies it
NAMES = {"x0": "loaded_edge", "x1": "sym_x", "y0": "supported_edge", "y1": "sym_y", "z0": "bottom", "z1": "top"}

FREE_SOURCE = Citation(
    document="PolyU AAE virtual laboratory, buckling of a simply supported plate",
    section="k = 4 for a square plate", access="free",
    url="https://www.polyu.edu.hk/aae/AAEVirtualLab/modules/panel-buckling/plates.html",
    note="confirms the coefficient; the closed form itself is Timoshenko and Gere",
)


def build_geometry(out_dir: Path, *, half_length: float, half_width: float, thickness: float) -> Path:
    """Quarter plate, x and y from 0 (supported edges) to the symmetry planes, z centred."""
    return _parts.write_box(out_dir, CASE_ID, (half_length, half_width, thickness), (0.0, 0.0, -thickness / 2), NAMES,
                            "plate")


def geometry_facts(*, half_length: float, half_width: float, thickness: float) -> GeometryFacts:
    return _parts.box_facts((half_length, half_width, thickness), NAMES, "plate",
                            {"plate_centre": (half_length, half_width, 0.0)})


def soft_support_drop(thickness: float, side: float, nu: float) -> float:
    """Estimated relative drop of the critical load because only u_z is held on the edges.

    A free twisting moment on each edge removes torsional stiffness from a strip about 0.315 t wide. For the
    one-half-wave mode of a square plate the twisting energy lost over the bending energy is
    2 (1 - nu) * 4 * 0.315 * t / (2 a) = 1.26 (1 - nu) t / a.
    """
    return 1.26 * (1.0 - nu) * thickness / side


def case() -> BenchmarkCase:
    E, nu = STEEL.youngs_modulus, STEEL.poisson_ratio
    a, b, t = 2 * PARAMS["half_length"] * 1e-3, 2 * PARAMS["half_width"] * 1e-3, PARAMS["thickness"] * 1e-3
    ref = analytic.plate_buckling_ss(a, b, t, E, nu)
    drop = soft_support_drop(t, a, nu)
    targets = [
        closed_form("factor_1", "lowest buckling load factor (one half-wave in each direction)",
                    BucklingFactor(mode=1), ref["critical_stress"] / PRESSURE, "1", fail_within(TOL_BUCKLING), cite(ref),
                    "4 pi^2 E / (12 (1 - nu^2)) (t / b)^2 / p_ref"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.BUCKLING,
        materials=[MaterialAssignment(material=STEEL)],
        supports=[
            Displacement(faces=on("loaded_edge"), uz=0.0),
            Displacement(faces=on("supported_edge"), uz=0.0),
            *rollers("sym_x", "sym_y"),
        ],
        loads=[PressureLoad(faces=on("loaded_edge"), magnitude=PRESSURE)],
        buckling=BucklingOptions(n_modes=2),
        assumptions=["linear buckling (no imperfection, no plasticity)", "edges hold u_z only; they slide in plane"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Simply supported square plate in uniaxial compression (k = 4)",
        study_type=StudyType.BUCKLING,
        tier="T1",
        summary="A steel plate 500 x 500 x 5 mm is simply supported on all four edges and compressed along x. A "
        "quarter is modelled: u_z is held on the two edge faces and the two cut faces are symmetry planes. The "
        "critical stress is the classical thin-plate value with buckling coefficient 4.",
        source=FREE_SOURCE,
        geometry=recipe(__name__, PARAMS, "quarter plate 250 x 250 x 5 mm, z centred"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.02, 0.01, 0.005), min_layers=1,
                          notes="one or two TET10 through 5 mm; curvature is carried in plane by the quadratic shape"),
        model_fraction=0.25,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), offset=a / 2, faces=["sym_x"]),
                  SymmetryPlane(normal=(0, 1, 0), offset=b / 2, faces=["sym_y"])],
        traps=[
            f"Expect the solid about {100 * drop:.1f} % below the target (estimate). Holding only u_z leaves the "
            "twisting rotation of the edges free (a soft simple support), which thin-plate theory does not see; the "
            "drop grows with t/a, about 1.8 % at t = 10 mm, so the plate is 5 mm thick. Transverse shear takes "
            "about another 0.1 %.",
            "Do not add u_y = 0 on the loaded edge to harden the support: it blocks the Poisson expansion and changes "
            "the pre-buckling stress.",
            "Symmetry planes allow only modes with odd half-wave numbers in x and y. The lowest mode is one of them; "
            "higher factors from this model are not the plate's full spectrum.",
        ],
        notes=["The target stress (about 76 MPa) is well below yield for common steels, so linear buckling applies."],
    )
