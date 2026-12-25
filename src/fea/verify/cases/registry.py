"""The list of benchmark cases, and lookups by id, study type and verification tier."""

from __future__ import annotations

import importlib
from functools import cache

from fea.core.errors import NotFoundError
from fea.core.study import StudyType

from .base import TIERS, BenchmarkCase, Tier

#: One module per case, in groups named after the steps of the build plan (research/synthesis/build-plan.md,
#: section 7). The groups do not all stand in the plan's order: the cooling cases (step 7) stand next to the
#: thermal ones, and the quasi-static case (step 5) was added after the impact cases (step 6) and stands last, so
#: that verify/targets.yaml only grew at its end. Each has ``case()``.
CASE_MODULES: tuple[str, ...] = (
    # step 1: static stress
    "patch_uniaxial",
    "cantilever_static",
    "lame_cylinder",
    "kirsch_plate",
    "macneal_harder_cylinder",
    "nafems_le1",
    "nafems_le1_plane_stress_3d",
    "nafems_le10",
    # step 2: buckling and modal
    "euler_column",
    "plate_buckling_ss",
    "free_free_block",
    "cantilever_modal",
    "nafems_fv32",
    "nafems_fv52",
    # step 3: thermal, then thermal stress
    "slab_1d_convection",
    "slab_1d_generation",
    "pin_fin",
    "lumped_block_cooling",
    "free_expansion",
    "restrained_bar",
    "nafems_le11",
    # electronics cooling: the film coefficients come from formulas (in-house only)
    "plate_in_still_air",
    "wall_in_air_stream",
    # step 4: nonlinear static (CalculiX only for now)
    "epp_thick_cylinder",
    "end_moment_cantilever",
    "hertz_sphere_flat",
    # step 6: impact (explicit dynamics, on the GPU)
    "impact_bar_wall",
    "impact_two_bars_equal",
    "impact_two_bars_unequal",
    "impact_hertz_sphere",
    "impact_hertz_sphere_points",
    "impact_ball_drop",
    "impact_sliding_block",
    "impact_block_slope_holds",
    "impact_block_slope_slides",
    "impact_taylor_bar",
    # step 5: quasi-static (an event in time, stepped explicitly on the GPU); added after the impact cases
    "autofrettage_ring",
)


@cache
def _load() -> dict[str, BenchmarkCase]:
    out: dict[str, BenchmarkCase] = {}
    for name in CASE_MODULES:
        case = importlib.import_module(f"{__package__}.{name}").case()
        if case.id in out:
            raise ValueError(f"duplicate case id {case.id}")
        out[case.id] = case
    return out


def all_cases() -> dict[str, BenchmarkCase]:
    """Every case by id, in the order of ``CASE_MODULES`` (fresh copies, safe to modify)."""
    return {k: v.model_copy(deep=True) for k, v in _load().items()}


def get_case(case_id: str) -> BenchmarkCase:
    """One case by id."""
    cases = _load()
    if case_id not in cases:
        raise NotFoundError(f"no benchmark case '{case_id}'", hint=f"known cases: {', '.join(cases)}")
    return cases[case_id].model_copy(deep=True)


def cases_for(study_type: StudyType | str) -> list[BenchmarkCase]:
    """The cases of one study type."""
    kind = StudyType(study_type)
    return [c for c in all_cases().values() if c.study_type == kind]


def cases_for_tier(tier: Tier, *, cumulative: bool = True) -> list[BenchmarkCase]:
    """The cases a tier runs: T0 per commit, T1 nightly, T2 weekly.

    Tiers are cumulative by default (the nightly run also runs every per-commit case); with
    ``cumulative=False`` only the cases assigned to that tier are returned.
    """
    if tier not in TIERS:
        raise NotFoundError(f"unknown tier '{tier}'", hint=f"tiers: {', '.join(TIERS)}")
    rank = TIERS.index(tier)
    return [c for c in all_cases().values()
            if (TIERS.index(c.tier) <= rank if cumulative else c.tier == tier)]
