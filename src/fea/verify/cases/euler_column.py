"""Euler column: the bar fixed at its root and compressed at its free tip (effective length factor 2)."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import BucklingOptions, Fixed, ForceLoad, MaterialAssignment, StudySpec, StudyType
from fea.verify import analytic

from . import _beam
from ._materials import STEEL
from ._spec import cite, closed_form, on, recipe
from .base import (
    TOL_BUCKLING,
    BenchmarkCase,
    BucklingFactor,
    Citation,
    GeometryFacts,
    MeshGuidance,
    fail_within,
)

CASE_ID = "euler_column"
PARAMS = dict(_beam.DEFAULTS)
LOAD = 1000.0  # N, compressive reference load on the tip; the load factor multiplies it

FREE_SOURCE = Citation(
    document="University of Washington ME 354, chapter 10 (buckling of columns)",
    section="fixed-free column, effective length 2 L", access="free",
    url="https://courses.washington.edu/me354a/chap10.pdf",
)


def build_geometry(out_dir: Path, *, length: float, width: float, height: float) -> Path:
    """The bar, root at x = 0."""
    return _beam.write(out_dir, CASE_ID, length, width, height)


def geometry_facts(*, length: float, width: float, height: float) -> GeometryFacts:
    return _beam.facts(length, width, height, {"tip_centre": (length, 0.0, 0.0)})


def case() -> BenchmarkCase:
    E, nu = STEEL.youngs_modulus, STEEL.poisson_ratio
    L, b, h = (PARAMS[k] * 1e-3 for k in ("length", "width", "height"))
    area, weak, strong = _beam.section(b, h)

    def column(inertia: float) -> analytic.Reference:
        return analytic.euler_column(L, E, inertia, ends="fixed-free", area=area, poisson_ratio=nu, section="rectangle")

    first, second = column(weak), column(strong)
    band = fail_within(TOL_BUCKLING)
    targets = [
        closed_form("factor_1", "lowest buckling load factor (bending in z, the weak direction)",
                    BucklingFactor(mode=1), first["critical_load"] / LOAD, "1", band, cite(first),
                    "pi^2 E I_weak / (2 L)^2 / P_ref"),
        closed_form("factor_2", "second buckling load factor (bending in y, the strong direction)",
                    BucklingFactor(mode=2), second["critical_load"] / LOAD, "1", band, cite(second),
                    "pi^2 E I_strong / (2 L)^2 / P_ref"),
        closed_form("factor_1_shear", "lowest buckling load factor with the shear correction (Engesser)",
                    BucklingFactor(mode=1), first["critical_load_shear_corrected"] / LOAD, "1", band, cite(first),
                    "P_E / (1 + P_E / (kappa G A)) / P_ref",
                    "re-derived for fixed-free ends: E I psi'' = -P psi / (1 - P/(kappa G A)) with k L = pi/2 gives "
                    "this form; the correction is only 0.025 % for this slender bar"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.BUCKLING,
        materials=[MaterialAssignment(material=STEEL)],
        supports=[Fixed(faces=on("root"))],
        loads=[ForceLoad(faces=on("tip"), vector=(-LOAD, 0.0, 0.0))],
        buckling=BucklingOptions(n_modes=3),
        assumptions=["linear buckling (no imperfection, no plasticity)", "root face fully fixed",
                     "the compressive load keeps its direction as the column bends"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Euler column, fixed at one end and free at the other",
        study_type=StudyType.BUCKLING,
        tier="T0",
        summary="The steel bar of the cantilever case (1000 x 30 x 20 mm) is fixed at x = 0 and compressed by 1000 N "
        "spread over the free tip. The load factors are Euler's loads for an effective length of 2 L, first about "
        "the weak and then about the strong axis.",
        source=FREE_SOURCE,
        geometry=recipe(__name__, PARAMS, "bar 1000 x 30 x 20 mm, root at x = 0, section centred"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.01, 0.005, 0.0025), min_layers=2, notes="at least two TET10 through the depth"),
        traps=[
            "End conditions: the root face has all three displacements fixed; the tip carries a uniform traction and "
            "is otherwise free. The fixed face also stops the section warping and contracting there, which makes the "
            "solid slightly stiffer than the beam: another builder's solver measured +0.34 to +0.43 % here.",
            "A pinned-pinned solid column goes the other way, about 0.8 % below raw Euler (0.62 % shear for that "
            "builder's stockier bar plus about 0.21 % from the axial term of the stress stiffness); do not carry "
            "that offset over to this case.",
            "A follower load (one that turns with the tip) has a different critical load; the load here is dead.",
        ],
    )
