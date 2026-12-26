"""Run gates: each one turns numbers from a finished run into a ``Check`` for the confidence card.

The gates work on plain numbers and arrays that other engines compute and hand in; they run no solver
and import no other engine (``fea.studies.evidence`` computes those numbers from a real mesh, study and
result). A gate grades a measure ``x`` against a pass limit and a fail limit: ``x <= pass`` passes,
``x <= fail`` warns, anything larger (or not a number) fails.

Every limit and default lives in one model, ``GateDefaults``. The values are working
values: ``research/synthesis/working-assumptions.md`` lists them, and each stands until the owner changes it. The counts
quoted beside them are explained in ``fea.studies.errorband`` ("Where the counts come from").

A gate that was not run produces no check at all; ``fidelity_gate`` then lists it as not done.

Every check carries ``kind`` ("gate" here; the fidelity statement and the no-evidence warning are "note";
error bands are "error_band", made in ``fea.studies.confidence``) and ``unit``: "1" marks a value and limit
that are fractions (0.001 = 0.1 percent), ``None`` a count or a check without a number.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from fea.core.errors import InputError
from fea.core.geometry import GateReport, HealingRecord
from fea.core.results import Assumption, Check, Status

__all__ = [
    "CHECK_ALIASES", "DEFAULTS", "FIDELITIES", "GateDefaults", "IncrementRecord", "MeshQualitySummary",
    "buckling_place_gate", "buckling_yield_gate", "canonical_checks", "check_title", "eigen_gates", "energy_gate", "equilibrium_gate", "fidelity_gate", "geometry_gates", "healing_assumptions",
    "linear_yield_gate", "mesh_gates", "mesh_verdict_caveat", "mesh_verdict_gate", "nodal_resultant", "nonlinear_gates", "residual_gate", "stress_peak_gate",
    "symmetry_gate", "thermal_balance_gate",
]

FIDELITIES = ("quick", "accurate", "custom")

# Stable check names. The card, its text and compare_cards key on these.
RESIDUAL = "solver_residual"
EQUILIBRIUM = "equilibrium"
ENERGY = "energy_balance"
SYMMETRY = "symmetry"
EIGEN_RESIDUAL = "eigen_residual"
EIGEN_DETERMINISM = "eigen_determinism"
RIGID_MODES = "rigid_body_modes"
THERMAL_BALANCE = "thermal_balance"
#: A transient heat run: its temperatures against the range that its start and boundary values allow. Made only when
#: the temperatures leave that range.
TEMPERATURE_RANGE = "temperature_range"
NL_CONVERGED = "nonlinear_converged"
NL_CUTBACKS = "nonlinear_cutbacks"
NL_ITERATION_LIMIT = "nonlinear_iteration_limit"
MESH_VALIDITY = "mesh_validity"
MESH_QUALITY = "mesh_quality"
MESH_THICKNESS = "mesh_through_thickness"
#: The runner's check of a run that stopped early (``fea.studies.run``); it is made only when it fails.
RUN_COMPLETED = "run_completed"
#: A result whose summary withholds a peak because the field is not finite.
FINITE_VALUES = "finite_values"
MESH_VERDICT = "mesh_verdict"
#: Buckling: the lowest factor against the factor at which the material first yields.
BUCKLING_YIELD = "buckling_yield"
#: An elastic study whose stress passes the yield strength of a material; it is made only then.
LINEAR_YIELD = "stress_above_yield"
#: Buckling: modes that are a wrinkle at a support edge or a sharp edge.
BUCKLING_PLACE = "buckling_mode_place"
GEOMETRY = "geometry_gate"
HEALING = "geometry_healing"
STRESS_PEAK = "stress_peak"
FIDELITY = "fidelity"
EVIDENCE = "evidence"
#: The note that says which earlier results of the study, on other meshes, this one was compared with.
MESH_SERIES = "mesh_series"
#: Error-band checks are named ``error_band.<quantity>``.
BAND_PREFIX = "error_band."

#: Plain titles of the checks, for the card text.
CHECK_TITLES: dict[str, str] = {
    RUN_COMPLETED: "Run to its end",
    FINITE_VALUES: "Finite values",
    RESIDUAL: "Solver residual",
    EQUILIBRIUM: "Force and moment balance",
    ENERGY: "Energy balance",
    SYMMETRY: "Symmetry",
    EIGEN_RESIDUAL: "Mode residuals",
    EIGEN_DETERMINISM: "Run-twice determinism",
    RIGID_MODES: "Rigid-body modes",
    THERMAL_BALANCE: "Heat balance",
    TEMPERATURE_RANGE: "Temperature range",
    NL_CONVERGED: "Nonlinear convergence",
    NL_CUTBACKS: "Increment cut-backs",
    NL_ITERATION_LIMIT: "Iteration limit",
    MESH_VALIDITY: "Mesh validity",
    MESH_QUALITY: "Mesh quality",
    MESH_THICKNESS: "Elements through the thickness",
    MESH_VERDICT: "Mesh verdict",
    BUCKLING_YIELD: "Buckling against yielding",
    BUCKLING_PLACE: "Place of the buckling modes",
    LINEAR_YIELD: "Stress against yielding",
    GEOMETRY: "Geometry check",
    HEALING: "Geometry healing",
    STRESS_PEAK: "Peak stress",
    FIDELITY: "Fidelity",
    EVIDENCE: "Evidence",
    MESH_SERIES: "Meshes compared",
    "touching_bodies": "Bodies that touch",
    "stress_free_temperature": "Stress-free temperature",
    "setting_not_used": "Setting not used",
    # checks the study runners make themselves and hand on to the card
    "rigid_body_restraint": "Rigid-body restraint",
    "eigen_converged": "Eigen solver convergence",
    "buckling_factor_plausible": "Buckling factor plausibility",
    "ccx_run": "CalculiX run",
    "force_balance": "Force balance (CalculiX)",  # shown for a check that came in under this name (see CHECK_ALIASES)
    "heat_balance": "Heat balance (CalculiX)",
    "film_iteration": "Film coefficient iteration",
    "film_correlations": "Film correlations",
    "film_uncertainty": "Film coefficient range",
    "separate_parts": "Separate parts",
    "bond_held": "Bonds between parts",
    "solvers_compared": "Two solvers compared",
    "confidence_card": "Confidence card",
}


#: Names under which a runner reports a check the card has under another name -> the card's name. The card
#: shows one check per thing checked: the CalculiX runner calls its force balance ``force_balance`` and its
#: heat balance ``heat_balance``. The runners keep their names; ``canonical_checks`` applies this table.
CHECK_ALIASES: dict[str, str] = {"force_balance": EQUILIBRIUM, "heat_balance": THERMAL_BALANCE}
_SEVERITY = {"fail": 3, "warn": 2, "pass": 1, "info": 0}


def check_title(name: str) -> str:
    """The plain title of a check: from ``CHECK_TITLES``, else its name with spaces for underscores."""
    return CHECK_TITLES.get(name) or name.replace("_", " ").replace(".", " ").capitalize()


def canonical_checks(checks: Iterable[Check]) -> list[Check]:
    """The checks under the card's own names, one per thing checked (``CHECK_ALIASES``).

    A check that came in under an alias is renamed; its old name stays in ``details["reported_as"]``. Of an
    alias and the check it stands for, one is kept: the worse verdict (fail, then warning, pass, a note), and
    of two alike the one under the card's own name. The one left out is recorded, with its verdict and
    message, in ``details["also_reported"]`` of the one kept. Other checks pass through untouched, in order.
    """
    targets = set(CHECK_ALIASES.values())
    out: list[Check] = []
    place: dict[str, int] = {}
    for check in checks:
        name = CHECK_ALIASES.get(check.name)
        if name is None and check.name not in targets:
            out.append(check)
            continue
        own = name is None
        new = check if own else check.model_copy(
            update={"name": name, "details": {**(check.details or {}), "reported_as": check.name}})
        at = place.get(new.name)
        if at is None:
            place[new.name] = len(out)
            out.append(new)
            continue
        kept = out[at]
        kept_own = "reported_as" not in (kept.details or {})
        if own and kept_own:  # two checks under the card's own name are not an alias matter
            out.append(new)
            continue
        rank_new, rank_kept = _SEVERITY[new.status], _SEVERITY[kept.status]
        wins = rank_new > rank_kept or (rank_new == rank_kept and own and not kept_own)
        winner, loser = (new, kept) if wins else (kept, new)
        dropped = {"name": (loser.details or {}).get("reported_as", loser.name), "status": loser.status,
                   "message": loser.message, "value": loser.value}
        also = [*((winner.details or {}).get("also_reported") or []), dropped,
                *((loser.details or {}).get("also_reported") or [])]
        out[at] = winner.model_copy(update={"details": {**(winner.details or {}), "also_reported": also}})
    return out


def _per_fidelity(accurate: float, quick: float) -> dict[str, float]:
    return {"accurate": accurate, "quick": quick, "custom": accurate}


#: The band of every reported natural frequency, or buckling factor, above the lowest: one figure, that of the worst.
HIGHER_FREQUENCIES, HIGHER_BUCKLING_FACTORS = "higher_frequencies", "higher_buckling_factors"


class GateDefaults(BaseModel):
    """Every limit and default the gates, error bands and card use. All are working values, which the owner can change."""

    model_config = ConfigDict(extra="forbid")

    # ---- linear solve: final relative residual ||b - Ax|| / ||b||
    residual_pass: float = 1e-8
    residual_fail: float = 1e-6
    # ---- applied loads against reactions, as a fraction of the applied magnitude
    equilibrium_pass: float = 1e-3
    equilibrium_fail: float = 1e-2
    # ---- linear statics, Clapeyron: external work against strain energy, relative difference
    energy_pass: float = 1e-4
    energy_fail: float = 1e-2
    # ---- symmetric setup: largest mirror difference over the peak magnitude
    symmetry_pass: float = 0.02
    symmetry_fail: float = 0.10
    # ---- eigenproblems: ||K x - lambda M x|| / (|lambda| ||M x||) per mode, and run-twice difference
    eigen_residual_pass: float = 1e-6
    eigen_residual_fail: float = 1e-4
    determinism_pass: float = 1e-8
    determinism_fail: float = 1e-5
    # ---- heat balance: |in - out - stored| over the larger flow
    thermal_balance_pass: float = 1e-3
    thermal_balance_fail: float = 1e-2
    # ---- nonlinear increments
    load_factor_tolerance: float = 1e-6  # the final load factor may fall short of the target by this much
    cutbacks_warn: int = 5  # more cut-backs than this is a warning
    # ---- mesh (quality measure: 1 is ideal, 0 or less is inverted, e.g. scaled Jacobian or SICN)
    min_quality_warn: float = 0.1
    #: An element below this scaled Jacobian counts as poor. None: the limit the mesh report counted with
    #: (``fea.mesh.quality.QualityThresholds.poor_scaled_jacobian``, 0.2), so there is one number to change. A
    #: number here is used instead: the elements are then counted again with it.
    poor_quality: float | None = None
    poor_fraction_warn: float = 1e-3  # more than this fraction of poor elements is a warning
    through_thickness_pass: float = 2.0  # quadratic elements through bending walls, in whole layers
    # ---- counting the elements through a wall (fea.studies.evidence.wall_layers)
    #: A count of layers stands for a wall when more than this share of the body's surface has it: single tilted
    #: facets at the rim of a hole do not (the same share as ``PreflightLimits.thin_area_fraction``).
    thin_area_fraction: float = 0.01
    #: A smaller region (a rib on a thick part) counts too when it is a wall seen from both sides: the surfaces face
    #: each other within this angle, in degrees, ...
    thin_wall_facing_deg: float = 20.0
    #: ... and the two sides read the same thickness within this share of it.
    thin_wall_agreement: float = 0.25
    #: The height of the elements is averaged around each node over the triangles of one smooth patch; a patch ends
    #: where the surface turns by more than this, in degrees (else a two-layer plate read 1.3 along its rim).
    wall_patch_turn_deg: float = 40.0
    # ---- geometry
    unapproved_healing_status: Literal["warn", "fail"] = "warn"
    # ---- peak stress: relative discretisation error at the peak
    stress_peak_pass: dict[str, float] = Field(default_factory=lambda: _per_fidelity(0.05, 0.15))
    stress_peak_fail: dict[str, float] = Field(default_factory=lambda: _per_fidelity(0.10, 0.30))
    #: A peak on a sharp re-entrant edge, or climbing into one node (a point load or point support): the real
    #: stress depends on a radius or an area the model does not have, so the peak is not a usable number.
    singular_peak_status: Literal["warn", "fail"] = "fail"
    #: A peak at the rim of a support or of a contact face: an artefact of the ideal support, which leaves the
    #: stress away from it untouched. A warning; the stress band is removed.
    support_rim_peak_status: Literal["warn", "fail"] = "warn"
    #: A peak at the edge of a load that pulls along a smooth surface: it grows with the logarithm of the element
    #: size, about a tenth of the peak per halving. A warning; the stress band is removed.
    load_edge_peak_status: Literal["warn", "fail"] = "warn"
    # ---- error-band targets per fidelity: a band above its target is a warning
    band_targets: dict[str, dict[str, float]] = Field(
        default_factory=lambda: {
            "accurate": {"displacement": 0.01, "stress": 0.05, "frequency": 0.02, "buckling_factor": 0.03,
                         "temperature": 0.01, HIGHER_FREQUENCIES: 0.02, HIGHER_BUCKLING_FACTORS: 0.03},
            "quick": {"displacement": 0.05, "stress": 0.15, "frequency": 0.05, "buckling_factor": 0.10,
                      "temperature": 0.05, HIGHER_FREQUENCIES: 0.05, HIGHER_BUCKLING_FACTORS: 0.10},
            "custom": {"displacement": 0.01, "stress": 0.05, "frequency": 0.02, "buckling_factor": 0.03,
                       "temperature": 0.01, HIGHER_FREQUENCIES: 0.02, HIGHER_BUCKLING_FACTORS: 0.03},
        }
    )
    #: Target for a quantity not named in ``band_targets``.
    band_target_other: dict[str, float] = Field(default_factory=lambda: _per_fidelity(0.05, 0.15))
    # ---- what accurate fidelity promises, per study type
    accurate_min_meshes: int = 2  # a mesh-convergence series of at least this many meshes
    required_checks: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "static": [RESIDUAL, EQUILIBRIUM, ENERGY, MESH_VALIDITY, MESH_QUALITY, GEOMETRY, STRESS_PEAK],
            # EIGEN_DETERMINISM is not asked for: it needs a second solve, which the in-house runner makes up to a number of
            # unknowns (solver.extra eigen_repeat_max_dofs) and CalculiX does not. Where none was made the card says so.
            "modal": [EIGEN_RESIDUAL, RIGID_MODES, MESH_VALIDITY, MESH_QUALITY, GEOMETRY],
            "buckling": [RESIDUAL, EQUILIBRIUM, EIGEN_RESIDUAL, MESH_VALIDITY, MESH_QUALITY, GEOMETRY],
            "thermal": [RESIDUAL, THERMAL_BALANCE, MESH_VALIDITY, MESH_QUALITY, GEOMETRY],
            "thermal_stress": [RESIDUAL, THERMAL_BALANCE, EQUILIBRIUM, MESH_VALIDITY, MESH_QUALITY, GEOMETRY,
                               STRESS_PEAK],
            "nonlinear_static": [NL_CONVERGED, NL_ITERATION_LIMIT, EQUILIBRIUM, MESH_VALIDITY, MESH_QUALITY,
                                 GEOMETRY, STRESS_PEAK],
            "quasi_static": [NL_CONVERGED, NL_ITERATION_LIMIT, EQUILIBRIUM, MESH_VALIDITY, MESH_QUALITY, GEOMETRY,
                             STRESS_PEAK],
            "dynamic": [MESH_VALIDITY, MESH_QUALITY, GEOMETRY],
            "electronics_cooling": [THERMAL_BALANCE, MESH_VALIDITY, GEOMETRY],
        }
    )
    #: Quantities whose error band every result of the study type must state.
    required_bands: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "static": ["stress", "displacement"],
            "modal": ["frequency"],
            "buckling": ["buckling_factor"],
            "thermal": ["temperature"],
            "thermal_stress": ["stress", "displacement", "temperature"],
            "nonlinear_static": ["stress", "displacement"],
            "quasi_static": ["stress", "displacement"],
            "dynamic": ["displacement"],
            "electronics_cooling": ["temperature"],
        }
    )
    # ---- error bands from a mesh-convergence series (Roache 1994/1998; Celik et al. 2008)
    gci_safety_three_mesh: float = 1.25
    gci_safety_two_mesh: float = 3.0
    #: Order a two-mesh band assumes (never above the element's formal order). Two meshes cannot show the order.
    #: At the formal order the band held 81 percent of 74 measured summary series and 94 percent of 3,669 node
    #: series, and was up to 112 times too small; at order 1 it held 97 and 99 percent. No two-mesh rule holds
    #: every series: two meshes can agree by accident.
    two_mesh_order: float = 1.0
    #: No band is stated below this (relative): a result is never more exact than the arithmetic behind it.
    round_off_band: float = 1e-9
    #: Factor on the distance to the fitted converged value in the least-squares band of a mesh series (Eca and
    #: Hoekstra 2014 use 1.25 for a good fit and 3 otherwise). 3 held every one of 2,494 measured series; 2
    #: missed one and 1.25 missed four.
    least_squares_safety: float = 3.0
    #: Formal convergence order of TET10 for smooth solutions, per quantity (E for buckling). Heat flux is a
    #: gradient like stress.
    formal_order: dict[str, float] = Field(
        default_factory=lambda: {"displacement": 3.0, "stress": 2.0, "frequency": 4.0, "buckling_factor": 4.0,
                                 "temperature": 3.0, "heat_flux": 2.0, HIGHER_FREQUENCIES: 4.0,
                                 HIGHER_BUCKLING_FACTORS: 4.0}
    )
    #: Observed order within this fraction of the formal order: Fs 1.25 with the observed order.
    #: Otherwise Fs 3 with the observed order, capped at the formal one (Oberkampf and Roy 2010, s8.7, without
    #: their floor of 0.5 on the order, which understates the error of a slowly converging series).
    order_match_tolerance: float = 0.1
    unknown_order_cap: float = 2.0  # cap on the observed order when the quantity has no formal order
    min_refinement_ratio: float = 1.3  # Celik et al. 2008 recommend r > 1.3
    #: A mesh series whose value "does not settle" is no finding when its last two changes are at most this share of
    #: the band that one mesh gives: changes that small are scatter between meshes, not a trend, and the band of one
    #: mesh stands. Seen: changes of 0.014 and 0.017 percent beside 2 percent, 0.54 and 1.1 beside 10 (share 0.11 at
    #: most), where the value was good; a peak at a sharp corner moved by 27 to 35 percent beside 27 to 62 (0.43 and up).
    series_small_change: float = 0.25
    oscillation_safety: float = 3.0  # oscillatory series: band = safety * half the spread
    # ---- error bands from an error estimator on one mesh (Zienkiewicz-Zhu with patch recovery)
    #: Effectivity range (estimated / true energy-norm error) of ``fea.fem.error.zz_estimate(..., stress_nodal=None)``,
    #: as the recovery builder measured it on TET10 box meshes: 0.96 to 1.05 on a smooth manufactured solution
    #: (48 to 24,576 elements) and 0.73 to 0.79 at a sharp re-entrant corner (144 to 9,216 elements, good to
    #: about 10 percent). The band divides by the low end. The plain nodal average measured 0.51 to 0.73 and
    #: must not feed this band.
    estimator_effectivity: tuple[float, float] = (0.73, 1.05)
    estimator_max_reliable: float = 0.3  # above this relative error the mesh is too coarse to trust the estimate
    # ---- frequency, buckling factor and temperature from one mesh
    #: Band of the lowest natural frequency or buckling factor over its estimated error. The relative error of an
    #: eigenvalue is the square of the relative energy-norm error of its mode (half of that for a frequency),
    #: estimated by Zienkiewicz-Zhu on the stress of the mode shape. With two elements or more through the
    #: thinnest wall the estimate measured 0.35 to 4.1 times the true error; 4 leaves a margin of 1.4.
    mode_error_safety: float = 4.0
    #: Fewest elements through the thinnest wall for that band. With one, the estimate was up to 76 times too
    #: small (torsion of a bar) and a coarse mesh skipped a mode (a 1 mm shell): no band is given.
    mode_min_through_thickness: float = 2.0
    #: No band when the estimated relative error of the frequency or factor is above this: the mode is not
    #: resolved, or it is a local buckle at a point where the stress is singular (its factor falls with the mesh).
    mode_max_estimate: float = 0.1
    #: Band of the highest steady temperature over the estimate: the relative energy-norm error of the heat flux
    #: times the part's temperature span. The estimate measured at least 5 times the true error of the highest
    #: temperature and 2 times that of the worst node, where the error was above 2e-5 of the span.
    temperature_error_safety: float = 1.0
    #: The band is at least this share of the temperature span: the error of the curved shape itself, which the
    #: heat flux does not show, measured up to 1.4e-5 of the span on tubes with one element through the wall.
    temperature_error_floor: float = 1e-4
    #: A transient temperature counts as outside the range of the start and boundary values when it is further out than
    #: this share of the largest absolute temperature (K) in play. A result file that holds six digits (the text results
    #: of CalculiX) rounds a temperature by up to 5e-6 of its value; twice that is taken as round-off. The swing of a
    #: time step at half the shortest that the elements can follow is 4e-4 of the jump or more, and it grows fast below.
    temperature_range_round_off: float = 1e-5
    # ---- buckling
    #: Besides the peak, yielding is judged by the stress that this share of a body's volume exceeds: the peak can be a
    #: single point at the edge of a hole or a support.
    yield_volume_share: float = 0.05
    #: A mode is a wrinkle at an edge when its largest motion is within this many element sizes of a support edge or a
    #: sharp inside edge ...
    mode_edge_elements: float = 3.0
    #: ... and less than this share of the volume moves more than half as far. Measured on an L-bracket: 0.00002 or less
    #: for the wrinkles at a fixed hole, 0.22 and more for the true modes.
    mode_local_volume: float = 0.01
    # ---- quick-mode calibration (quick runs against accurate runs on similar parts)
    calibration_min_samples: int = 3
    calibration_safety: float = 1.5
    calibration_safety_thin: float = 3.0  # fewer samples than calibration_min_samples
    # ---- evidence read from a real result (fea.studies.evidence)
    #: Loads count as balanced by design (pure thermal load, a squeezed part, prescribed displacements only)
    #: when their resultant is below this fraction of the sum of nodal force magnitudes; the equilibrium gate
    #: then judges the imbalance against that sum instead of against the resultant.
    self_balanced_load_fraction: float = 0.01
    #: A sliding (frictionless) support is the same as a mirror, so its rim is singular only where the part
    #: meets the support plane at more than a right angle inside. Up to this angle the rim is not a suspect.
    sliding_support_safe_angle_deg: float = 95.0
    #: Stress at a node over the median two element rings away, at or above which a steep peak with no sharp
    #: edge or support rim behind it counts as a suspected singularity. The recovery builder measured 23 to
    #: 37 at point loads and point supports and up to 2.2 at resolved holes and fillets; 7 is about the
    #: geometric middle. A steep peak below it is left to the error estimate at the peak.
    steep_peak_growth: float = 7.0


DEFAULTS = GateDefaults()


# --------------------------------------------------------------------------- formatting helpers
def sci_text(x: float) -> str:
    """A number in short scientific notation, e.g. ``3.0e-12``."""
    return f"{x:.1e}"


def percent_text(x: float) -> str:
    """A relative measure as plain percent text, e.g. ``0.0021 percent``."""
    if not math.isfinite(x):
        return "not a number"
    p = abs(x) * 100.0
    if p == 0.0:
        return "0 percent"
    if p < 1e-3:
        return "less than 0.001 percent"
    if p >= 10.0:
        return f"{p:.0f} percent"
    if p >= 1.0:
        return f"{p:.1f} percent"
    return f"{p:.2g} percent"


def about_percent_text(x: float) -> str:
    """A band as ``about N percent``, rounded up so it is never understated."""
    p = abs(x) * 100.0
    if p < 1e-3:
        return "less than 0.001 percent"
    if p >= 1.0:
        return f"about {math.ceil(p - 1e-9):d} percent"
    e = math.floor(math.log10(p))
    m = math.ceil(p / 10.0**e - 1e-9)
    if m >= 10:
        m, e = 1, e + 1
    v = m * 10.0**e
    return f"about {v:.{max(0, -e)}f} percent"


def _stress_text(x: float) -> str:
    return f"{x / 1e6:.4g} MPa"


def _length_text(x: float) -> str:
    """A wall thickness in mm, or in um below a hundredth of a millimetre."""
    return f"{x * 1e3:.3g} mm" if abs(x) >= 1e-5 else f"{x * 1e6:.3g} um"


# --------------------------------------------------------------------------- grading
def _d(defaults: GateDefaults | None) -> GateDefaults:
    return defaults if defaults is not None else DEFAULTS


def _check_fidelity(fidelity: str) -> str:
    if fidelity not in FIDELITIES:
        raise InputError(f"unknown fidelity '{fidelity}'", hint=f"use one of {', '.join(FIDELITIES)}")
    return fidelity


def _limits(limit: float | None, default_pass: float, default_fail: float) -> tuple[float, float]:
    """(pass, fail) limits; an explicit ``limit`` replaces the pass limit and scales the fail limit with it."""
    if limit is None:
        return default_pass, default_fail
    if not (limit > 0 and math.isfinite(limit)):
        raise InputError(f"a gate limit must be a positive number, got {limit}")
    return float(limit), float(limit) * default_fail / default_pass


def _grade(x: float, pass_limit: float, fail_limit: float) -> Status:
    if not math.isfinite(x):
        return "fail"
    if x <= pass_limit:
        return "pass"
    if x <= fail_limit:
        return "warn"
    return "fail"


def _num(x: float | None) -> float | None:
    return float(x) if x is not None and math.isfinite(x) else None


#: ``Check.unit`` of a value and limit that are fractions (0.001 = 0.1 percent) or other pure ratios.
RATIO = "1"


def _vec(x: Any, name: str) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64).ravel()
    if v.size not in (3, 6):
        raise InputError(f"{name} must have 3 (force) or 6 (force and moment) components, got {v.size}")
    return v


# --------------------------------------------------------------------------- helpers for callers
def nodal_resultant(points: Any, forces: Any, about: Sequence[float] = (0.0, 0.0, 0.0)) -> tuple[np.ndarray, float]:
    """Resultant ``[Fx, Fy, Fz, Mx, My, Mz]`` of nodal forces about a point, and the sum of force magnitudes.

    The sum of magnitudes is the reference ``equilibrium_gate`` needs when the resultant is zero by design.
    """
    x = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(forces, dtype=np.float64).reshape(-1, 3)
    if x.shape != f.shape:
        raise InputError("points and forces must have the same number of rows")
    arm = x - np.asarray(about, dtype=np.float64)
    out = np.concatenate([f.sum(axis=0), np.cross(arm, f).sum(axis=0)])
    return out, float(np.linalg.norm(f, axis=1).sum())


# --------------------------------------------------------------------------- linear solve
def residual_gate(relative_residual: float | None, limit: float | None = None, *,
                  defaults: GateDefaults | None = None) -> Check:
    """Grade the final relative residual of the linear solve."""
    d = _d(defaults)
    lo, hi = _limits(limit, d.residual_pass, d.residual_fail)
    if relative_residual is None:
        return Check(name=RESIDUAL, unit=RATIO, status="warn", limit=lo,
                     message="The solver did not report its final residual, so the solve is unchecked.")
    r = float(relative_residual)
    if r < 0:
        raise InputError(f"a relative residual cannot be negative, got {r}")
    status = _grade(r, lo, hi)
    if not math.isfinite(r):
        msg = "The solver residual is not a number: the solve failed."
    elif status == "pass":
        msg = f"The linear solve converged: relative residual {sci_text(r)} (limit {sci_text(lo)})."
    elif status == "warn":
        msg = f"The linear solve is only loosely converged: relative residual {sci_text(r)} is above the limit {sci_text(lo)}."
    else:
        msg = f"The linear solve did not converge: relative residual {sci_text(r)} is far above the limit {sci_text(lo)}."
    return Check(name=RESIDUAL, unit=RATIO, status=status, message=msg, value=_num(r), limit=lo)


# --------------------------------------------------------------------------- equilibrium
def equilibrium_gate(applied_resultant: Any, reaction_resultant: Any | None, limit: float | None = None, *,
                     reference_magnitude: float | None = None, length_scale: float | None = None, round_off: float = 0.0,
                     loaded: bool = False, defaults: GateDefaults | None = None) -> Check:
    """Grade applied loads against support reactions, force and moment, as a fraction of the applied magnitude.

    Both resultants are 3 (force) or 6 (force, then moment about one common point) components.
    ``reaction_resultant`` is the force the supports exert on the part (the CalculiX RF convention), so a
    balanced model has ``applied + reaction = 0``. ``None`` means nothing is supported.

    The force imbalance is measured against ``max(|applied force|, reference_magnitude)``; pass the sum of
    nodal force magnitudes (``nodal_resultant``) as the reference whenever the applied resultant is zero by
    design (self-equilibrated loads, pure thermal loading). The moment imbalance is measured against
    ``max(|applied moment|, force scale * length_scale)``; give the part's size as ``length_scale``.

    ``round_off``: the sum of nodal force magnitudes that rounding alone can leave (N). When neither the loads nor the
    reference are larger, no force is real: a part that is heated and free to expand has nothing to balance. Where a load acts, however
    small (``loaded``, or an applied resultant above it), it is the imbalance that is compared: one no larger than ``round_off`` (its moment: times ``length_scale``) can be the solver's, so the balance
    is not known any more finely, which is a warning and no failure.
    """
    d = _d(defaults)
    lo, hi = _limits(limit, d.equilibrium_pass, d.equilibrium_fail)
    a = _vec(applied_resultant, "applied_resultant")
    fa = float(np.linalg.norm(a[:3]))
    ma = float(np.linalg.norm(a[3:])) if a.size == 6 else 0.0
    if reaction_resultant is None:
        if fa == 0.0 and ma == 0.0:
            return Check(name=EQUILIBRIUM, unit=RATIO, status="info",
                         message="Nothing is supported and no net load is applied, so there are no reactions to balance.")
        net = f"net force {fa:.4g} N" + (f", net moment {ma:.4g} N m" if ma else "")
        return Check(name=EQUILIBRIUM, unit=RATIO, status="fail", value=1.0, limit=lo,
                     message=f"Loads are applied ({net}) but nothing is supported, so nothing balances them: the "
                             "part is not held.")
    r = _vec(reaction_resultant, "reaction_resultant")
    if r.size != a.size:
        raise InputError("applied and reaction resultants must have the same number of components")
    if not (np.isfinite(a).all() and np.isfinite(r).all()):
        return Check(name=EQUILIBRIUM, unit=RATIO, status="fail", limit=lo,
                     message="The load or reaction resultant is not a number: the solve failed.")
    ref = float(reference_magnitude) if reference_magnitude is not None else 0.0
    if ref < 0:
        raise InputError("reference_magnitude cannot be negative")
    scale_f = max(fa, ref)
    imb_f = float(np.linalg.norm(a[:3] + r[:3]))
    imb_m = float(np.linalg.norm(a[3:] + r[3:])) if a.size == 6 else 0.0
    scale_m = max(ma, scale_f * float(length_scale)) if length_scale is not None else ma

    if 0.0 < scale_f <= round_off and not loaded:
        return Check(name=EQUILIBRIUM, unit=RATIO, status="pass", value=0.0, limit=lo,
                     message=f"No load is applied, and what the supports carry ({scale_f:.2g} N together) is too small to be told from the "
                             f"rounding error of the thermal forces and of the solver (up to {round_off:.2g} N).")
    if scale_f == 0.0:
        if imb_f == 0.0 and imb_m == 0.0:
            return Check(name=EQUILIBRIUM, unit=RATIO, status="pass", value=0.0, limit=lo,
                         message="No net load is applied and the reactions sum to zero.")
        return Check(name=EQUILIBRIUM, unit=RATIO, status="warn", limit=lo,
                     message=f"The applied loads sum to zero by design, so the reaction resultant ({imb_f:.3g} N) cannot be "
                             "judged without a reference: pass the sum of nodal force magnitudes.")
    rf = imb_f / scale_f
    if a.size == 6 and scale_m == 0.0 and imb_m > 0.0:
        return Check(name=EQUILIBRIUM, unit=RATIO, status="warn", value=_num(rf), limit=lo,
                     message=f"Forces balance (imbalance {percent_text(rf)}), but the moment imbalance ({imb_m:.3g} N m) cannot be "
                             "judged: give the part's size as the length scale.")
    rm = imb_m / scale_m if scale_m > 0.0 else 0.0
    ratio = max(rf, rm)
    status = _grade(ratio, lo, hi)
    if status != "pass" and imb_f <= round_off and imb_m <= round_off * (float(length_scale) if length_scale is not None else 0.0):
        return Check(name=EQUILIBRIUM, unit=RATIO, status="warn", value=_num(ratio), limit=lo,
                     message=f"The balance of loads and reactions cannot be judged more finely than {round_off:.2g} N: the solver leaves that much of the "
                             f"thermal forces, which are far larger than the load ({scale_f:.2g} N in all). The imbalance, {imb_f:.2g} N, is within it. "
                             "A direct solver in double precision leaves less.")
    of = "of the reference load (sum of nodal force magnitudes)" if ref > fa else "of the applied load"
    parts = f"force imbalance {percent_text(rf)}" + (f", moment imbalance {percent_text(rm)}" if a.size == 6 else "")
    if status == "pass":
        msg = f"Loads and reactions balance: {parts} {of} (limit {percent_text(lo)})."
    elif status == "warn":
        msg = f"Loads and reactions balance only roughly: {parts} {of}, above the limit {percent_text(lo)}."
    else:
        msg = (f"Loads and reactions do not balance: {parts} {of} (limit {percent_text(lo)}). "
               "A load, a support or the solve is wrong.")
    return Check(name=EQUILIBRIUM, unit=RATIO, status=status, message=msg, value=_num(ratio), limit=lo)


# --------------------------------------------------------------------------- energy
def energy_gate(external_work: float, strain_energy: float, limit: float | None = None, *, applicable: bool = True,
                defaults: GateDefaults | None = None) -> Check:
    """Grade external work against strain energy for linear statics (equal by Clapeyron's theorem).

    Both are energies in J: ``external_work = 1/2 sum f . u`` including reaction work at prescribed
    non-zero displacements. Set ``applicable=False`` with thermal strain, contact or nonlinear material.
    """
    d = _d(defaults)
    lo, hi = _limits(limit, d.energy_pass, d.energy_fail)
    if not applicable:
        return Check(name=ENERGY, unit=RATIO, status="info",
                     message="Energy balance does not apply to this run (thermal strain, contact or nonlinear "
                             "behaviour), so it was not checked.")
    w, u = float(external_work), float(strain_energy)
    if not (math.isfinite(w) and math.isfinite(u)):
        return Check(name=ENERGY, unit=RATIO, status="fail", limit=lo, message="The work or the strain energy is not a number.")
    if u < 0:
        return Check(name=ENERGY, unit=RATIO, status="fail", value=_num(u), limit=lo,
                     message=f"The strain energy is negative ({u:.4g} J): the stiffness is not positive definite.")
    scale = max(abs(w), abs(u))
    if scale == 0.0:
        return Check(name=ENERGY, unit=RATIO, status="pass", value=0.0, limit=lo, message="No load and no strain energy.")
    rel = abs(w - u) / scale
    status = _grade(rel, lo, hi)
    if status == "pass":
        msg = f"External work matches strain energy (Clapeyron): difference {percent_text(rel)} (limit {percent_text(lo)})."
    else:
        msg = (f"External work ({w:.4g} J) and strain energy ({u:.4g} J) differ by {percent_text(rel)} "
               f"(limit {percent_text(lo)}): loads, supports or stresses are inconsistent.")
    return Check(name=ENERGY, unit=RATIO, status=status, message=msg, value=_num(rel), limit=lo)


# --------------------------------------------------------------------------- symmetry
def symmetry_gate(values: Any, mirrored_values: Any, limit: float | None = None, *, quantity: str = "displacement",
                  scale: float | None = None, defaults: GateDefaults | None = None) -> Check:
    """Grade how far a symmetric setup's answer is from symmetric.

    ``values`` holds the quantity at sample points; ``mirrored_values`` the same quantity at the mirror
    points, already reflected by the caller (the normal component's sign flipped). The difference is
    measured against ``scale`` or, by default, the largest magnitude in either array.
    """
    d = _d(defaults)
    lo, hi = _limits(limit, d.symmetry_pass, d.symmetry_fail)
    a = np.asarray(values, dtype=np.float64)
    b = np.asarray(mirrored_values, dtype=np.float64)
    if a.shape != b.shape:
        raise InputError(f"values and mirrored values differ in shape: {a.shape} and {b.shape}")
    if a.size == 0:
        return Check(name=SYMMETRY, unit=RATIO, status="info", message="No mirror pairs were given, so symmetry was not checked.")
    diff = float(np.max(np.abs(a - b)))
    sc = float(scale) if scale is not None else float(max(np.max(np.abs(a)), np.max(np.abs(b))))
    if sc == 0.0:
        return Check(name=SYMMETRY, unit=RATIO, status="pass" if diff == 0.0 else "fail", value=0.0 if diff == 0.0 else None,
                     limit=lo, message=f"The {quantity} is zero on both sides of the symmetry plane." if diff == 0.0
                     else f"The {quantity} differs across the symmetry plane but its scale is zero.")
    rel = diff / sc
    status = _grade(rel, lo, hi)
    if status == "pass":
        msg = f"The symmetric setup gives a symmetric {quantity}: largest mirror difference {percent_text(rel)} of the peak."
    elif status == "warn":
        msg = (f"The symmetric setup gives a slightly asymmetric {quantity} ({percent_text(rel)} of the peak); "
               "an unsymmetric mesh can do this.")
    else:
        msg = (f"The symmetric setup gives an asymmetric {quantity} ({percent_text(rel)} of the peak): "
               "check the loads, supports and mesh.")
    return Check(name=SYMMETRY, unit=RATIO, status=status, message=msg, value=_num(rel), limit=lo)


# --------------------------------------------------------------------------- eigenproblems
def eigen_gates(residuals: Sequence[float], determinism_difference: float | None = None,
                rigid_modes_found: int | None = None, rigid_modes_expected: int | None = None, *,
                kind: Literal["modal", "buckling"] = "modal", residual_limit: float | None = None,
                determinism_limit: float | None = None, defaults: GateDefaults | None = None) -> list[Check]:
    """Grade an eigen solve: per-mode residuals, the run-twice difference and the rigid-body mode count.

    ``residuals`` are ``||K x - lambda M x|| / (|lambda| ||M x||)`` per mode (or the buckling analogue).
    ``determinism_difference`` is the largest relative eigenvalue difference between two identical runs;
    ``None`` means the run-twice check was not made, and no check is returned for it.
    """
    d = _d(defaults)
    out: list[Check] = []
    lo, hi = _limits(residual_limit, d.eigen_residual_pass, d.eigen_residual_fail)
    res = np.asarray(residuals, dtype=np.float64).ravel()
    word = "mode" if kind == "modal" else "buckling mode"
    if res.size == 0:
        out.append(Check(name=EIGEN_RESIDUAL, unit=RATIO, status="fail", limit=lo, message=f"No {word}s were found."))
    else:
        finite = np.isfinite(res)
        worst = float(np.max(res)) if finite.all() else math.inf
        status = _grade(worst, lo, hi)
        bad = [int(i) + 1 for i in np.flatnonzero(~finite | (res > lo))]
        if status == "pass":
            what = f"The {word}" if res.size == 1 else f"All {res.size} {word}s"
            msg = f"{what} satisfy the eigen equation to {sci_text(worst)} (limit {sci_text(lo)})."
        else:
            msg = (f"{word.capitalize()}(s) {', '.join(map(str, bad))} miss the eigen equation: worst residual "
                   f"{sci_text(worst) if math.isfinite(worst) else 'not a number'} (limit {sci_text(lo)}).")
        out.append(Check(name=EIGEN_RESIDUAL, unit=RATIO, status=status, message=msg, value=_num(worst), limit=lo))

    if determinism_difference is not None:
        dlo, dhi = _limits(determinism_limit, d.determinism_pass, d.determinism_fail)
        dd = float(determinism_difference)
        status = _grade(abs(dd), dlo, dhi)
        if status == "pass":
            msg = f"Running the eigen solve twice gave the same eigenvalues (largest difference {sci_text(abs(dd))})."
        else:
            msg = (f"Running the eigen solve twice gave different eigenvalues (largest relative difference "
                   f"{sci_text(abs(dd))}, limit {sci_text(dlo)}): the solve is not repeatable to that limit. Mixed precision on a graphics card alone can give about 1e-8.")
        out.append(Check(name=EIGEN_DETERMINISM, unit=RATIO, status=status, message=msg, value=_num(abs(dd)), limit=dlo))

    if rigid_modes_found is not None:
        n = int(rigid_modes_found)
        if rigid_modes_expected is None:
            out.append(Check(name=RIGID_MODES, status="info", value=float(n),
                             message=f"Found {n} rigid-body mode(s); no expected count was given."))
        else:
            e = int(rigid_modes_expected)
            if n == e:
                msg = ("No rigid-body modes: the supports hold the part." if e == 0
                       else f"Found the expected {e} rigid-body mode(s).")
                out.append(Check(name=RIGID_MODES, status="pass", message=msg, value=float(n), limit=float(e)))
            elif n > e:
                out.append(Check(name=RIGID_MODES, status="fail", value=float(n), limit=float(e),
                                 message=f"Found {n} rigid-body mode(s) where {e} were expected: part of the model can "
                                         "move without deforming (a support is missing or a body is not connected)."))
            else:
                out.append(Check(name=RIGID_MODES, status="fail", value=float(n), limit=float(e),
                                 message=f"Found {n} rigid-body mode(s) where {e} were expected: something holds a "
                                         "free body, or the eigen solve missed modes."))
    return out


# --------------------------------------------------------------------------- heat balance
def thermal_balance_gate(power_in: float, power_out: float, limit: float | None = None, *, stored_rate: float = 0.0,
                         round_off: float = 0.0, defaults: GateDefaults | None = None) -> Check:
    """Grade the heat balance: power in against power out (plus the rate of stored heat, if transient). W.

    ``round_off``: the heat flow that rounding alone can leave (``fea.studies.inhouse.heat_round_off``). When no flow is
    larger, none is real: a part held at one temperature has nothing to balance.
    """
    d = _d(defaults)
    lo, hi = _limits(limit, d.thermal_balance_pass, d.thermal_balance_fail)
    pin, pout, st = float(power_in), float(power_out), float(stored_rate)
    if not all(math.isfinite(v) for v in (pin, pout, st)):
        return Check(name=THERMAL_BALANCE, unit=RATIO, status="fail", limit=lo, message="A heat flow is not a number.")
    imb = abs(pin - pout - st)
    scale = max(abs(pin), abs(pout), abs(st))
    if scale == 0.0 or scale <= round_off:
        return Check(name=THERMAL_BALANCE, unit=RATIO, status="pass", value=0.0, limit=lo, message="No heat flows in or out."
                     + (f" What is left ({scale:.2g} W) is rounding error." if scale else ""))
    rel = imb / scale
    status = _grade(rel, lo, hi)
    if status == "pass":
        msg = f"Heat in matches heat out: difference {percent_text(rel)} (limit {percent_text(lo)})."
    else:
        msg = (f"Heat in ({pin:.4g} W) and heat out ({pout + st:.4g} W) differ by {percent_text(rel)} "
               f"(limit {percent_text(lo)}): a boundary condition or the solve is wrong.")
    return Check(name=THERMAL_BALANCE, unit=RATIO, status=status, message=msg, value=_num(rel), limit=lo)


def _time_text(seconds: float) -> str:
    """A time span in s, ms or us, three digits."""
    x = abs(float(seconds))
    if x >= 1.0 or x == 0.0:
        return f"{x:.3g} s"
    return f"{x * 1e3:.3g} ms" if x >= 1e-3 else f"{x * 1e6:.3g} us"


def _degc(kelvin: float) -> str:
    return f"{float(kelvin) - 273.15:.4g} degC"


#: The rule behind the temperature-range warning, as the card writes it.
SHORT_STEP_RULE = "h^2 rho c / (6 k)"


def temperature_range_gate(lowest: float, highest: float, low_limit: float | None, high_limit: float | None, *,
                           low_from: str = "", high_from: str = "", lowest_at: str = "", highest_at: str = "",
                           time_step: float | None = None, critical_step: float | None = None,
                           element_size: float | None = None, smaller_size: float | None = None, where: str = "",
                           defaults: GateDefaults | None = None) -> Check:
    """Grade the temperatures of a transient heat run against the range that its start and boundary values allow. K.

    Heat flows from warm to cold only. A part that starts at one temperature and is driven by fixed temperatures, films
    and radiation cannot get colder than the lowest of those values or warmer than the highest; a source that puts heat
    in opens the upper side, one that takes heat out the lower side (the caller passes ``None`` for an open side).
    ``lowest`` and ``highest`` are the extremes over the stored time steps, ``low_from`` / ``high_from`` say what sets
    each limit, ``lowest_at`` / ``highest_at`` where and when the extreme was found. A temperature outside the range
    by more than round-off (``temperature_range_round_off``) is a warning: it is an error of the time stepping.

    The warning names the cause when it can be shown. Backward Euler with quadratic elements swings past the start
    value behind a face whose temperature or heat flow jumps when the time step is shorter than about
    ``h^2 rho c / (6 k)``, h being the depth of the elements at that face (measured on bars with a face held hot, a
    film and a heat flow: no swing at or above that step, 0.1 percent of the jump at half of it, 4 percent at a
    fiftieth). ``critical_step`` is that step for the elements at ``where`` (``element_size`` deep), ``time_step`` the
    step of the run, ``smaller_size`` the element depth that would suit ``time_step``.
    """
    d = _d(defaults)
    values = [float(v) for v in (lowest, highest, low_limit, high_limit) if v is not None]
    if not all(math.isfinite(v) for v in values):
        return Check(name=TEMPERATURE_RANGE, unit="K", status="fail", message="A temperature is not a number.")
    tolerance = d.temperature_range_round_off * max(abs(v) for v in values)
    below = 0.0 if low_limit is None else float(low_limit) - float(lowest)
    above = 0.0 if high_limit is None else float(highest) - float(high_limit)
    worst = max(below, above)
    if worst <= tolerance:
        sides = [f"not below {_degc(low_limit)}" if low_limit is not None else "", f"not above {_degc(high_limit)}" if high_limit is not None else ""]
        kept = " and ".join(x for x in sides if x)
        msg = (f"Every temperature of the run is {kept}, as its start and boundary values allow." if kept
               else "The heat sources of the study leave no range that its temperatures must stay in.")
        return Check(name=TEMPERATURE_RANGE, unit="K", status="pass", message=msg, value=_num(max(worst, 0.0)), limit=tolerance)

    span = None if low_limit is None or high_limit is None or not high_limit > low_limit else float(high_limit) - float(low_limit)

    def side(value: float, limit: float, by: float, word: str, extreme: str, source: str, at: str) -> str:
        share = f", {percent_text(by / span)} of the {span:.4g} K between the lowest and the highest of them" if span else ""
        return (f"the {extreme} temperature of the run is {_degc(value)}{f' ({at})' if at else ''}, {by:.3g} K {word} the "
                f"{extreme} of its start and boundary values ({_degc(limit)}{f', {source}' if source else ''}){share}")

    found = []
    if below > tolerance:
        found.append(side(lowest, low_limit, below, "below", "lowest", low_from, lowest_at))
    if above > tolerance:
        found.append(side(highest, high_limit, above, "above", "highest", high_from, highest_at))
    text = "; ".join(found)
    msg = (f"{text[0].upper()}{text[1:]}. Heat flows from warm to cold only, so nothing in this study can take the part "
           "there: it is an error of the time stepping, not a temperature the part has.")
    place = where or "the face where the temperature or the heat flow jumps"
    if critical_step is not None and time_step is not None and time_step < critical_step:
        depth = "" if element_size is None else f" for the {_length_text(element_size)} deep elements at {place}"
        msg += (f" The cause: the time step of {_time_text(time_step)} is shorter than about {_time_text(critical_step)}, which is "
                f"{SHORT_STEP_RULE}{depth}. In so short a step the heat gets less than half an element deep, which the elements "
                "cannot follow, and the nodes behind the face swing the other way.")
        finer = "" if smaller_size is None else f" (about {_length_text(smaller_size)} deep for a step of {_time_text(time_step)})"
        msg += (f" Two ways out: a longer first time step (transient.initial_increment of {_time_text(critical_step)} or more), "
                f"or smaller elements at that face{finer}.")
    else:
        here = ""
        if critical_step is not None:
            depth = "" if element_size is None else f" for the {_length_text(element_size)} deep elements at {place}"
            step = "" if time_step is None else f"; the time step of this run was {_time_text(time_step)}"
            here = f" (here about {_time_text(critical_step)}{depth}{step})"
        msg += (" The usual cause is a temperature that changes steeply within one element: behind a face whose temperature or heat "
                f"flow jumps, when the time step is shorter than about {SHORT_STEP_RULE} for the element depth h there{here}. "
                "Two ways out: a longer first time step (transient.initial_increment), or smaller elements where the temperature "
                "changes steeply.")
    return Check(name=TEMPERATURE_RANGE, unit="K", status="warn", message=msg, value=_num(worst), limit=tolerance)


# --------------------------------------------------------------------------- nonlinear
class IncrementRecord(BaseModel):
    """One attempted load increment of a nonlinear solve."""

    model_config = ConfigDict(extra="ignore")

    index: int = 0
    load_factor: float  # fraction of the step's load reached at the end of this attempt
    iterations: int = 0
    converged: bool = True
    cutback: bool = False  # the attempt was abandoned and retried with a smaller increment


def nonlinear_gates(increment_history: Iterable[IncrementRecord | Mapping[str, Any]], *,
                    target_load_factor: float = 1.0, max_iterations: int | None = None,
                    defaults: GateDefaults | None = None) -> list[Check]:
    """Grade a nonlinear solve's increment history: converged, cut-backs, increments at the iteration limit."""
    d = _d(defaults)
    hist = [h if isinstance(h, IncrementRecord) else IncrementRecord.model_validate(h) for h in increment_history]
    if not hist:
        return [Check(name=NL_CONVERGED, status="fail", message="The nonlinear solve recorded no increments.")]
    accepted = [h for h in hist if h.converged and not h.cutback]
    reached = max((h.load_factor for h in accepted), default=0.0)
    last_ok = hist[-1].converged and not hist[-1].cutback
    done = last_ok and reached >= target_load_factor - d.load_factor_tolerance
    out: list[Check] = []
    frac = reached / target_load_factor if target_load_factor else 0.0
    if done:
        out.append(Check(name=NL_CONVERGED, unit=RATIO, status="pass", value=_num(frac), limit=1.0,
                         message=f"The nonlinear solve converged and reached the full load in {len(accepted)} increment(s)."))
    else:
        out.append(Check(name=NL_CONVERGED, unit=RATIO, status="fail", value=_num(frac), limit=1.0,
                         message=f"The nonlinear solve stopped at {percent_text(frac)} of the load: the result is not "
                                 "the requested load case."))
    n_cut = sum(1 for h in hist if h.cutback or not h.converged)
    status: Status = "pass" if n_cut <= d.cutbacks_warn else "warn"
    msg = ("No increment had to be cut back." if n_cut == 0
           else f"{n_cut} increment(s) were cut back and retried smaller"
           + ("." if status == "pass" else f", more than {d.cutbacks_warn}: the solve struggled."))
    out.append(Check(name=NL_CUTBACKS, status=status, message=msg, value=float(n_cut), limit=float(d.cutbacks_warn)))
    if max_iterations is not None:
        at_limit = [h.index for h in accepted if h.iterations >= max_iterations]
        if at_limit:
            out.append(Check(name=NL_ITERATION_LIMIT, status="warn", value=float(len(at_limit)),
                             limit=float(max_iterations),
                             message=f"Increment(s) {', '.join(map(str, at_limit))} were accepted on the last allowed "
                                     f"iteration ({max_iterations}): convergence there is marginal."))
        else:
            out.append(Check(name=NL_ITERATION_LIMIT, status="pass", value=0.0, limit=float(max_iterations),
                             message=f"No accepted increment needed the iteration limit ({max_iterations})."))
    return out


# --------------------------------------------------------------------------- mesh
class MeshQualitySummary(BaseModel):
    """Mesh quality numbers handed in by the mesh engine. Unknown keys are ignored."""

    model_config = ConfigDict(extra="ignore")

    n_elements: int | None = None
    min_quality: float | None = None  # 1 is ideal; 0 or less is inverted
    quality_measure: str = "minimum scaled Jacobian"
    n_inverted: int | None = None  # elements proven inverted or singular
    #: Elements whose Jacobian could not be proven positive (the mesh engine's "uncertain"); they fail too.
    n_uncertain: int | None = None
    n_poor: int | None = None  # elements below ``poor_below``
    poor_below: float | None = None  # the limit ``n_poor`` was counted with
    min_elements_through_thickness: float | None = None  # whole layers of elements through the thinnest wall
    wall_thickness: float | None = None  # m, of that wall
    wall_face: int | None = None  # a CAD face of it
    #: Shape warnings of the mesh engine that have no field here (aspect ratio, dihedral angles, ...), as
    #: short phrases; each one makes the quality check a warning.
    other_problems: list[str] = Field(default_factory=list)


#: What a wall with too few elements does to the answer, by study type; bending stress for the types not named.
_THIN_WALL_EFFECT = {
    "thermal": "the temperature across it may be coarse",
    "electronics_cooling": "the temperature across it may be coarse",
    "modal": "it may bend too stiffly, which puts the frequencies too high",
    "buckling": "it may bend too stiffly, which puts the buckling factors too high",
}


def mesh_gates(quality_summary: MeshQualitySummary | Mapping[str, Any], *,
               defaults: GateDefaults | None = None, study_type: str | None = None) -> list[Check]:
    """Grade mesh validity, quality and elements through the thickness from plain numbers.

    ``study_type`` picks the words for what a thin wall does to the answer: a heat study has no bending stress.
    """
    d = _d(defaults)
    q = (quality_summary if isinstance(quality_summary, MeshQualitySummary)
         else MeshQualitySummary.model_validate(dict(quality_summary)))
    out: list[Check] = []
    inverted, uncertain = q.n_inverted or 0, q.n_uncertain or 0
    if inverted > 0 or uncertain > 0 or (q.min_quality is not None and q.min_quality <= 0.0):
        counts = [f"{inverted} inverted element(s)"] if inverted else []
        if uncertain:
            counts.append(f"{uncertain} element(s) whose Jacobian could not be proven positive")
        n = " and ".join(counts) if counts else f"{q.quality_measure} {q.min_quality:.3g}"
        out.append(Check(name=MESH_VALIDITY, unit=RATIO, status="fail", value=_num(q.min_quality), limit=0.0,
                         message=f"The mesh is invalid: {n}. Results on it are meaningless."))
    elif q.min_quality is None and q.n_inverted is None:
        out.append(Check(name=MESH_VALIDITY, unit=RATIO, status="warn", message="Mesh validity was not measured."))
    else:
        out.append(Check(name=MESH_VALIDITY, unit=RATIO, status="pass", value=_num(q.min_quality), limit=0.0,
                         message="No inverted elements."))

    if q.min_quality is not None and q.min_quality > 0.0:
        problems = []
        if q.min_quality < d.min_quality_warn:
            problems.append(f"{q.quality_measure} is {q.min_quality:.3g} (warning below {d.min_quality_warn:g})")
        if q.n_poor is not None and q.n_elements:
            frac = q.n_poor / q.n_elements
            if frac > d.poor_fraction_warn:
                below = q.poor_below if q.poor_below is not None else d.poor_quality
                problems.append(f"{q.n_poor} of {q.n_elements} elements ({percent_text(frac)}) are "
                                + ("poor" if below is None else f"below {below:g}"))
        problems += q.other_problems
        if problems:
            out.append(Check(name=MESH_QUALITY, unit=RATIO, status="warn", value=_num(q.min_quality), limit=d.min_quality_warn,
                             message="Some elements are poorly shaped: " + "; ".join(problems) + "."))
        else:
            out.append(Check(name=MESH_QUALITY, unit=RATIO, status="pass", value=_num(q.min_quality), limit=d.min_quality_warn,
                             message=f"Element shapes are fine: {q.quality_measure} {q.min_quality:.3g}."))
    elif q.min_quality is None:
        out.append(Check(name=MESH_QUALITY, unit=RATIO, status="warn", message="Element quality was not measured."))

    t = q.min_elements_through_thickness
    if t is not None:
        size = None if q.wall_thickness is None else (
            f"{_length_text(q.wall_thickness)} thick" + (f" at face {q.wall_face}" if q.wall_face else ""))
        if t >= d.through_thickness_pass:
            out.append(Check(name=MESH_THICKNESS, unit="elements", status="pass", value=float(t),
                             limit=d.through_thickness_pass,
                             message=f"At least {t:g} elements through "
                                     + ("the thinnest wall." if size is None else f"every wall; the fewest are in one {size}.")))
        else:
            word = "element" if t == 1 else "elements"
            out.append(Check(name=MESH_THICKNESS, unit="elements", status="warn", value=float(t),
                             limit=d.through_thickness_pass,
                             message=f"Only {t:g} {word} through {'the thinnest wall' if size is None else f'a wall {size}'} "
                                     f"(suggested {d.through_thickness_pass:g}): "
                                     f"{_THIN_WALL_EFFECT.get(study_type or '', 'bending stress there may be poor')}."))
    return out


#: The verdicts the mesh store gives a mesh (``usable`` in the mesh report and in ``mesh.info``).
MESH_VERDICTS = ("yes", "ask_owner", "no")


#: A mesh verdict that says yes with a reservation: "USABLE, but <what stands against a plain yes>. Tell the owner. ..."
_USABLE_BUT = re.compile(r"^\s*usable\s*,\s*but\s+(.+)$", re.IGNORECASE | re.DOTALL)
_TELL_THE_OWNER = re.compile(r"\.\s+tell the owner\b", re.IGNORECASE)


def mesh_verdict_caveat(verdict: str) -> str:
    """What a "usable" mesh verdict holds against a plain yes: its words after "USABLE, but"; empty when it has none.

    The mesh store writes "USABLE, but <reason>. Tell the owner. ..." for a part that passed its geometry check
    only against limits looser than the default. The reason is returned without the instruction that follows it.
    """
    found = _USABLE_BUT.match(verdict or "")
    if not found:
        return ""
    rest = found.group(1).strip()
    cut = _TELL_THE_OWNER.search(rest)
    return (rest[:cut.start()] if cut else rest).strip().rstrip(".")


def mesh_verdict_gate(usable: str, ask_owner: Sequence[str] = (), verdict: str = "") -> Check:
    """The mesh store's verdict on the mesh a study ran on: usable, usable only if the owner agrees, or not usable.

    ``usable`` is "yes", "ask_owner" or "no"; ``ask_owner`` lists what the owner must agree to (a surface the
    fallback mesher moved, a geometry check that failed and was accepted); ``verdict`` is the store's own sentence.
    The card cannot know whether the owner agreed, so "ask_owner" is a warning that repeats every point.
    A "yes" whose verdict reads "USABLE, but ..." (``mesh_verdict_caveat``) is a warning too, in the verdict's
    own words: the mesh can be used, and the card does not say there is nothing more to know.
    """
    if usable not in MESH_VERDICTS:
        raise InputError(f"unknown mesh verdict '{usable}'", code="bad_mesh_verdict",
                         hint=f"use one of {', '.join(MESH_VERDICTS)}")
    points = [str(p).strip() for p in ask_owner if str(p).strip()]
    details: dict[str, Any] = {"usable": usable, "ask_owner": points}
    if verdict.strip():
        details["verdict"] = verdict.strip()
    if usable == "no":
        why = verdict.strip() or "The mesh store marks it as not usable."
        return Check(name=MESH_VERDICT, status="fail", details=details,
                     message=f"The study ran on a mesh that is recorded as not usable. {why}")
    if usable == "ask_owner":
        listed = " ".join(f"({i}) {p}" for i, p in enumerate(points, 1)) or verdict.strip() or "The record does not say what."
        n = len(points)
        return Check(name=MESH_VERDICT, status="warn", value=float(n), limit=0.0, details=details,
                     message=f"The mesh needs the owner's agreement on {n if n else 'some'} point{'s' if n != 1 else ''} "
                             f"before its results are used: {listed}")
    caveat = mesh_verdict_caveat(verdict)
    if caveat:
        return Check(name=MESH_VERDICT, status="warn", details={**details, "caveat": caveat},
                     message=f"The mesh is recorded as usable, with a reservation. The mesh record says: {verdict.strip()}")
    return Check(name=MESH_VERDICT, status="pass", details=details,
                 message="The mesh is recorded as usable, with nothing for the owner to agree to.")


# --------------------------------------------------------------------------- geometry
def _faces(where: Sequence[int]) -> str:
    if not where:
        return ""
    shown = ", ".join(map(str, where[:6])) + (", ..." if len(where) > 6 else "")
    return f" (face{'s' if len(where) > 1 else ''} {shown})"


#: Operation prefix the geometry store gives a healing record that was worked out but not applied
#: (``fea.geometry.store.PROPOSED_PREFIX``; not imported, because that module loads the CAD kernel).
HEALING_PROPOSED_PREFIX = "proposed:"
#: Code of the geometry check that says healing beyond tolerance was applied with the owner's approval.
HEALING_APPROVED_CODE = "healing_beyond_tolerance"


def is_healing_proposal(record: HealingRecord) -> bool:
    """True for a healing change that was only proposed: a dry run, or one waiting for the owner's OK."""
    return not record.applied or record.operation.startswith(HEALING_PROPOSED_PREFIX)


def _operations(records: Iterable[HealingRecord]) -> str:
    return ", ".join(sorted({h.operation.removeprefix(HEALING_PROPOSED_PREFIX).strip() for h in records}))


def geometry_gates(gate_report: GateReport | None, healing_records: Iterable[HealingRecord] = (), *,
                   healing_approved: bool | None = None, defaults: GateDefaults | None = None) -> list[Check]:
    """Carry the geometry gate's outcome and every healing change onto the card.

    A healing change beyond tolerance that was applied gets its own check and is stated prominently;
    without the owner's OK it is a warning by default. ``healing_approved=None`` reads the approval from
    the gate report (its ``healing_beyond_tolerance`` check is only written for approved healing).
    A record that was only proposed (``applied=False``) is reported as a proposal, never as a change made.
    """
    d = _d(defaults)
    out: list[Check] = []
    if healing_approved is None:
        healing_approved = gate_report is not None and any(c.code == HEALING_APPROVED_CODE for c in gate_report.checks)
    if gate_report is None:
        out.append(Check(name=GEOMETRY, status="warn", message="The geometry was not checked before meshing."))
    else:
        failed = [c for c in gate_report.checks if not c.passed and c.severity == "fail"]
        warned = [c for c in gate_report.checks if not c.passed and c.severity == "warn"]
        details = {"n_checks": len(gate_report.checks),
                   "not_passed": [{"code": c.code, "severity": c.severity, "where": list(c.where), "value": _num(c.value),
                                   "limit": _num(c.limit), **({"details": c.details} if c.details else {})}
                                  for c in (*failed, *warned)]}
        if not gate_report.passed or failed:
            what = "; ".join(f"{c.message}{_faces(c.where)}" for c in failed) or "the gate did not pass"
            out.append(Check(name=GEOMETRY, status="fail", value=float(len(failed)), limit=0.0, details=details,
                             message=f"The geometry check failed: {what}. Nothing downstream should run on it."))
        elif warned:
            what = "; ".join(f"{c.message}{_faces(c.where)}" for c in warned)
            out.append(Check(name=GEOMETRY, status="warn", value=float(len(warned)), limit=0.0, details=details,
                             message=f"The geometry check passed with warnings: {what}."))
        else:
            out.append(Check(name=GEOMETRY, status="pass", value=0.0, limit=0.0, details=details,
                             message=f"The geometry passed all {len(gate_report.checks)} checks."))

    every = list(healing_records)
    proposed = [h for h in every if is_healing_proposal(h)]
    if proposed:
        waiting = sum(not h.within_tolerance for h in proposed)
        tail = (f"; {waiting} of them would change the part beyond tolerance and wait for the owner's OK"
                if waiting else "")
        out.append(Check(name=HEALING, status="info", value=float(len(proposed)),
                         details={"proposed": len(proposed), "beyond_tolerance": waiting},
                         message=f"Healing was worked out but not applied: {len(proposed)} proposed change(s) "
                                 f"({_operations(proposed)}){tail}. The results are for the geometry as read."))
    records = [h for h in every if not is_healing_proposal(h)]
    beyond = [h for h in records if not h.within_tolerance]
    for h in beyond:
        dev = f", moving geometry by up to {h.max_deviation * 1e3:.3g} mm" if h.max_deviation is not None else ""
        if healing_approved:
            status: Status = "info"
            tail = "The owner approved this change."
        else:
            status = d.unapproved_healing_status
            tail = "This changes the part beyond tolerance and needs the owner's OK."
        out.append(Check(name=HEALING, unit="m", status=status, value=_num(h.max_deviation),
                         message=f"Healing changed the geometry beyond tolerance ({h.operation}): {h.message}"
                                 f"{_faces(h.where)}{dev}. {tail}"))
    small = [h for h in records if h.within_tolerance]
    if small:
        out.append(Check(name=HEALING, status="info", value=float(len(small)),
                         message=f"Healing made {len(small)} change(s) within tolerance ({_operations(small)})."))
    return out


def healing_assumptions(healing_records: Iterable[HealingRecord], *, approved: bool = False) -> list[Assumption]:
    """One assumption per applied healing change beyond tolerance: the healed shape stands in for the part."""
    out = []
    for h in healing_records:
        if h.within_tolerance or is_healing_proposal(h):
            continue
        out.append(Assumption(
            text=f"The healed geometry stands in for the part ({h.operation}): {h.message}{_faces(h.where)}.",
            source="owner" if approved else "engine", topic="geometry"))
    return out


# --------------------------------------------------------------------------- peak stress
def _location_text(info: str | Mapping[str, Any] | None) -> str:
    if info is None:
        return ""
    if isinstance(info, str):
        return f" at {info}" if info else ""
    parts = [f"{key} {info[key]}" for key in ("face", "body", "node", "element") if info.get(key) is not None]
    pt = info.get("point", info.get("xyz"))
    if pt is not None:
        parts.append("(" + ", ".join(f"{float(c) * 1e3:.4g}" for c in pt) + ") mm")
    feature = info.get("feature")
    if feature:
        return f" at the {feature}" + (f" ({', '.join(parts)})" if parts else "")
    return " at " + ", ".join(parts) if parts else ""


#: What to do about a peak on a suspected singularity, by kind (the wording of ``fea.results.singular.ADVICE``).
SINGULAR_ADVICE: dict[str, str] = {
    "geometry": "Read the stress a short distance away, or add a fillet.",
    "support": "Read the stress away from the support: an ideal support is stiffer than any real one.",
    "load": "Read the stress a few elements away from the edge of the load: a real load fades out, it does not stop at a line.",
    "point": "Read the stress a short distance away, or spread the load or the support over an area.",
}


#: What a peak on a suspected singularity leaves untouched, said with the failure: the result is not all lost.
STILL_HOLDS = ("The other numbers of this result usually still hold: the deflection and the reaction forces are hardly "
               "touched by such a peak, and neither is the stress away from it. Their own checks and error bands on this card "
               "say how well.")


def stress_peak_gate(peak_value: float, peak_location_info: str | Mapping[str, Any] | None = None,
                     discretisation_error_at_peak: float | None = None, is_singular_suspect: bool | str = False, *,
                     fidelity: str = "accurate", label: str = "von Mises stress",
                     singular_kind: Literal["geometry", "support", "load", "point"] = "geometry", unusable: str = "",
                     at_yield: bool = False, plastic_strain: float | None = None, cut_from: float | None = None,
                     zero_within: Literal["", "mesh", "rounding"] = "", largest_component: float | None = None,
                     hidden_by: float | None = None, stress_free: bool = False, unsolved: float | None = None,
                     solve_error: float | None = None, solve_not_checked: str = "", cautious_error: float | None = None,
                     lost_beside: float | None = None, loaded: bool = False, steep: bool = False,
                     defaults: GateDefaults | None = None) -> Check:
    """Say whether the headline stress can be trusted, or sits on a suspected singularity.

    The check's ``value`` is the relative error at the peak (``None`` when unknown or singular); the peak
    stress itself is in the message.

    ``discretisation_error_at_peak`` is the relative error estimate at the peak (a local error indicator
    or the grid convergence index of the peak). ``is_singular_suspect`` is ``True`` or a reason, e.g.
    "sharp re-entrant edge", "edge of a fixed support", and ``singular_kind`` says what it is:

    * "geometry", a sharp re-entrant edge, and "point", a point load or point support: the peak keeps rising
      with refinement and is not a usable number (``singular_peak_status``, a failure);
    * "support", the rim of a support or contact face: the same at the rim, but an artefact of the ideal
      support that leaves the stress away from it untouched (``support_rim_peak_status``, a warning);
    * "load", the edge of a load that pulls along a smooth surface: the peak keeps rising, slowly
      (``load_edge_peak_status``, a warning).

    ``unusable`` says why the stress field itself cannot be read (it holds NaN or infinite values): a failure.

    ``at_yield`` says that the peak is capped by yielding: ``peak_value`` is what the material can carry (read at the
    integration points of yielded material, or a nodal value that was cut back to the yield stress), which no mesh
    raises. The check passes, gives no error of the stress, never says that the stress keeps rising, and points to the
    plastic strain (``plastic_strain``, the largest of the result); at a suspected singularity it says that the plastic
    strain there depends on the mesh. A ``plastic_strain`` of exactly zero means that nothing has yielded yet at the
    integration points and only the stress carried to the nodes passed the yield stress; ``cut_from`` is then the largest
    such nodal value before it was cut back, for the text.

    ``zero_within`` says that the whole field is zero to within the error of the "mesh", or to within what "rounding"
    leaves (``fea.studies.evidence.zero_stress``). An error relative to zero means nothing and the place of the largest value
    is chance, so nothing is graded: a note with that finding, neither a pass nor a failure. ``largest_component`` (Pa) is
    the largest stress component of the part, for the text: equal stress in all directions has no von Mises stress.

    ``hidden_by`` is the pressure (Pa) at the peak when the peak is a very small share of it and the error estimate cannot tell it
    from zero (``fea.studies.evidence.HIDDEN_STRESS``). A warning without an error; at a suspected singularity the grade stays
    what it is, and the message says that the peak may be error.

    ``stress_free``: with ``zero_within``, the study itself shows that the true stress is zero, so the largest value is the error of the
    calculation, however large. ``unsolved`` is the relative error that the solve left in the peak, estimated
    from the forces out of balance at the nodes, when it is above ``fea.studies.evidence.SOLVE_LIMIT``: the value can be the error of the solve alone, and nobody can tell. A warning without an error, as above, also
    where the error of the mesh fails by itself: that estimate is read from the same stress. The message gives its number. ``steep`` says that the stress also climbs steeply into the
    peak: a singularity if the climb is real, which only a better solve shows, so the message says that and the grade stays.

    ``lost_beside`` is the stress (Pa) that the heating of the part would make in it if it were held, when the peak is no more than what rounding leaves
    of that and nothing else tells whether the part is free of stress. A warning without an error, at a suspected singularity too: no finding holds there.
    ``loaded`` says that a mechanical load acts, for the words: there is a stress then, and only its size is not known.

    ``cautious_error`` is a second, wider reading of the error of the mesh at the peak, when it is larger than ``discretisation_error_at_peak``: how
    far the stress misses the load on the surface there, or the estimate widened for a nearly incompressible material. It is stated as the error and
    takes a pass away, but does not fail by itself, because it is often several times the true error. The message gives both numbers.

    ``solve_error`` is that same estimate below that limit, when it is larger than both. It is the error that is
    stated then, and at most a warning that names the solver: the estimate is a cautious one. Only an error of the mesh that fails by itself fails. ``solve_not_checked`` says why an in-house linear result could not be asked for it: a sentence more.
    """
    d = _d(defaults)
    _check_fidelity(fidelity)
    lo, hi = d.stress_peak_pass[fidelity], d.stress_peak_fail[fidelity]
    if unusable:
        return Check(name=STRESS_PEAK, unit=RATIO, status="fail", limit=lo,
                     message=f"The stress of this result cannot be used: {unusable.rstrip('.')}. No peak stress and no "
                             "stress band can be stated.")
    peak = float(peak_value)
    where = _location_text(peak_location_info)
    head = f"Peak {label} {_stress_text(peak)}{where}"
    if not math.isfinite(peak):
        return Check(name=STRESS_PEAK, unit=RATIO, status="fail", limit=lo, message=f"The peak {label} is not a number.")
    if at_yield:
        strain = (f" (largest {percent_text(plastic_strain)})"
                  if plastic_strain is not None and math.isfinite(plastic_strain) and plastic_strain > 0.0 else "")
        why = is_singular_suspect if isinstance(is_singular_suspect, str) else "a stress singularity"
        corner = (f" The peak sits where no mesh gives a converged value ({why}), so the plastic strain there depends on "
                  "the mesh.") if is_singular_suspect else ""
        if plastic_strain == 0.0:  # only the fit to the nodes passed the yield stress: nothing has yielded at the points yet
            above = (f" ({_stress_text(cut_from)} at most)" if cut_from is not None and math.isfinite(cut_from) and cut_from > peak
                     else "")
            return Check(name=STRESS_PEAK, unit=RATIO, status="pass", value=None, limit=None,
                         message=f"Peak {label} {_stress_text(peak)} is the yield stress of the material: the stress carried to "
                                 f"the nodes was above it{above} and was cut back to it, while nothing has yielded yet at the "
                                 "integration points of this mesh. The stress is capped by yielding and not set by the mesh, so "
                                 "no stress band is given; from here on the plastic strain is the number that grows, and the one "
                                 f"to judge the part by.{corner}")
        return Check(name=STRESS_PEAK, unit=RATIO, status="pass", value=None, limit=None,
                     message=f"Peak {label} {_stress_text(peak)} is at the yield stress of the material: the material has "
                             "yielded there, so the stress is capped by yielding (set by the yield curve of the material, not "
                             f"by the mesh) and no stress band is given. Judge the part by the plastic strain{strain}, which is "
                             f"the number that grows there.{corner}")
    if zero_within:
        left = ("is no more than the estimated error of the stress on this mesh" if zero_within == "mesh" else "is what rounding leaves")
        if stress_free:
            return Check(name=STRESS_PEAK, unit=RATIO, status="info", value=None, limit=None,
                         message=f"The {label} is zero: no load acts, and the supports and temperatures let the part take its shape without any stress. "
                                 f"The largest value of this result, {_stress_text(peak)}{where}, is what rounding and the solver leave. There is no "
                                 "peak to judge, and no stress band is given.")
        carried = "" if largest_component is None or not largest_component > 0.0 or zero_within == "rounding" and largest_component <= 1e3 * peak else (
            f" The part is not free of stress: its largest stress component is {_stress_text(largest_component)}, and the stress is the "
            f"same in all directions, which the {label} does not show.")
        return Check(name=STRESS_PEAK, unit=RATIO, status="info", value=None, limit=None,
                     message=f"The {label} is zero to within the error of this result: its largest value, {_stress_text(peak)}{where}, "
                             f"{left}. There is no peak to judge, and no stress band is given.{carried}")
    if lost_beside is not None:
        why = ("A load acts as well, and the stress it makes may be as small as this, but the result does not show it" if loaded else
               "The study does not show whether the part is free of stress")
        return Check(name=STRESS_PEAK, unit=RATIO, status="warn", value=None, limit=None,
                     message=f"{head} cannot be told from zero: the heating of the part would make {_stress_text(lost_beside)} in it if it were held, and the "
                             f"peak is no more than what rounding leaves of that. {why}, so "
                             "there is no peak to judge, and no stress band is given.")
    hidden = "" if hidden_by is None else (
        f" It is only {percent_text(peak / hidden_by)} of the pressure in the material there ({_stress_text(hidden_by)}). The error of the pressure on this "
        "mesh is as large as that, so the mesh is too coarse to tell this stress from zero, as happens in a nearly incompressible material that is "
        "held or pressed on all sides.")
    if unsolved is not None:
        hidden += (" The forces of this stress do not balance at the nodes: what is left over can change it by "
                   f"{percent_text(unsolved) if unsolved < 1.0 else 'as much as the value itself'}, so it can be the error of the solve alone, and this result cannot tell whether there is a stress. It happens where a part moves far as a whole or expands freely "
                   "beside a small load, and most with an iterative solver.")
    unchecked = f" What the solver itself left in it could not be checked: {solve_not_checked}." if solve_not_checked else ""
    if is_singular_suspect:
        if singular_kind not in SINGULAR_ADVICE:
            raise InputError(f"unknown kind of singularity '{singular_kind}'", code="bad_singular_kind",
                             hint=f"use one of {', '.join(SINGULAR_ADVICE)}")
        why = is_singular_suspect if isinstance(is_singular_suspect, str) else "a stress singularity"
        if singular_kind == "support":
            return Check(name=STRESS_PEAK, unit=RATIO, status=d.support_rim_peak_status, value=None, limit=None,
                         message=f"{head} sits at the rim of a support ({why}): the stress there has no converged "
                                 "value and keeps rising as the mesh is refined, so no stress band is given. "
                                 f"{SINGULAR_ADVICE['support']}{hidden}{unchecked}")
        if singular_kind == "load":
            return Check(name=STRESS_PEAK, unit=RATIO, status=d.load_edge_peak_status, value=None, limit=None,
                         message=f"{head} sits at the edge of a load ({why}): the stress there has no converged value and "
                                 "keeps rising slowly as the mesh is refined, so no stress band is given. "
                                 f"{SINGULAR_ADVICE['load']}{hidden}{unchecked}")
        return Check(name=STRESS_PEAK, unit=RATIO, status=d.singular_peak_status, value=None, limit=None,
                     message=f"{head} sits on a suspected singularity ({why}): it is not converged and keeps rising "
                             f"as the mesh is refined, so it is not a usable number. {SINGULAR_ADVICE[singular_kind]} "
                             f"{STILL_HOLDS}{hidden}{unchecked}")
    usual = None if discretisation_error_at_peak is None else abs(float(discretisation_error_at_peak))
    err = usual if usual is None or cautious_error is None else max(usual, float(cautious_error))
    of_two = "" if usual is None or percent_text(err) == percent_text(usual) else (
        f" This is the wider of two readings and often several times the true error: the usual estimate is {percent_text(usual)}, and the wider one, "
        f"{percent_text(err)}, says how far the stress misses the load on the surface there, or is made larger for a nearly incompressible material.")
    if hidden:
        advice = "Use a direct solver in double precision, or move the part by less." if unsolved is not None else "If the peak falls on a finer mesh, it was error."
        if unsolved is not None and steep:
            advice += (" The stress also climbs steeply into this point. If it still does after that, it is a singularity, as at a point load or a point support: "
                       f"it then keeps rising as the mesh is refined and is not a usable number. {SINGULAR_ADVICE['point']}")
        if unsolved is not None and err is not None and _grade(err, lo, hi) != "pass":
            advice += (f" The estimated error of the mesh is {percent_text(err)} (limit {percent_text(lo)}), but it is read from the same stress. If it is still "
                       f"above the limit after that{', and the climb is gone' if steep else ''}, refine the mesh at the peak.")
        return Check(name=STRESS_PEAK, unit=RATIO, status="warn", value=None, limit=lo,
                     message=f"{head} is unverified.{hidden} No stress band is given. {advice}")
    if usual is None or err is None:
        return Check(name=STRESS_PEAK, unit=RATIO, status="warn", value=None, limit=lo,
                     message=f"{head}: its discretisation error is unknown, so the peak is unverified.")
    of_mesh = _grade(err, lo, hi)
    status = "fail" if _grade(usual, lo, hi) == "fail" else "warn" if of_mesh != "pass" else "pass"  # the wider reading does not fail by itself
    if solve_error is not None and solve_error > err and status != "fail" and _grade(solve_error, lo, hi) != "pass":
        better = ("so a finer mesh does not help: use a direct solver in double precision, or move the part by less." if of_mesh == "pass" else
                  "which is above the limit as well. Both have to get better: use a direct solver in double precision, or move the part by less, and "
                  "refine the mesh at the peak.")
        return Check(name=STRESS_PEAK, unit=RATIO, status="warn", value=float(solve_error), limit=lo,
                     message=f"{head} is only roughly known: the solver may have left an error of {percent_text(solve_error)} there (limit "
                             f"{percent_text(lo)}), estimated with caution from the forces that do not balance at the nodes. The estimated error of the mesh "
                             f"is {percent_text(err)}, {better}{of_two}")
    if solve_error is not None and status != "fail" and solve_error > err:
        err, of_two = float(solve_error), ""
    if status == "pass":
        msg = f"{head} is resolved: estimated error there {percent_text(err)} (limit {percent_text(lo)}).{of_two}"
    elif status == "warn":
        msg = f"{head} is only roughly resolved: estimated error there {percent_text(err)} (limit {percent_text(lo)}).{of_two}"
        if of_two:
            msg += " A finer mesh at the peak settles it."
    else:
        msg = f"{head} is not resolved: estimated error there {percent_text(err)} (limit {percent_text(lo)}).{of_two} Refine the mesh at the peak."
    return Check(name=STRESS_PEAK, unit=RATIO, status=status, message=msg + unchecked, value=err, limit=lo)


# --------------------------------------------------------------------------- buckling
def buckling_yield_gate(factor: float | None, first_yield: float | None, volume_yield: float | None = None, *,
                        peak: float | None = None, strength: float | None = None, where: str = "", critical: str = "",
                        no_strength: Sequence[str] = (), reason: str = "", defaults: GateDefaults | None = None) -> Check:
    """Which comes first as the loads grow: buckling, or yielding of the material.

    ``factor`` is the lowest buckling factor for the load as given. ``first_yield`` is the factor on the loads at which
    the largest von Mises stress before buckling (``peak``, Pa, ``where``) reaches the yield strength (``strength``, Pa),
    and ``volume_yield`` the one at which the stress that ``yield_volume_share`` of the volume exceeds does. A buckling
    factor holds for an elastic part only, so yielding first is a warning, with both numbers. ``critical`` is the
    load at the buckling factor in words ("45.04 kN in -Z"). ``no_strength`` names materials without a yield
    strength: with nothing else to compare, the check is a note that says so. ``reason``: why there is no
    comparison for another cause.
    """
    d = _d(defaults)
    share = f"{100 * d.yield_volume_share:g} percent of the volume"
    lacking = ""
    if no_strength:
        names = ", ".join(no_strength)
        lacking = f"{names} {'has' if len(no_strength) == 1 else 'have'} no yield strength"
    load = f" ({critical})" if critical else ""
    if factor is None or first_yield is None or reason:
        why = reason or (lacking if factor is not None else "there is no buckling factor for the load as given")
        found = f"The lowest buckling factor, {factor:.4g}{load}, " if factor is not None else "Buckling "
        return Check(name=BUCKLING_YIELD, status="info", kind="note",
                     message=f"{found}could not be compared with yielding: {why}. A part can yield before it buckles, and "
                             "then the buckling factor is not its strength.")
    also = f" Not compared: {lacking}." if lacking else ""
    at_peak = f"the largest von Mises stress{where}" + (
        f", {_stress_text(peak)} at the load as given," if peak is not None else "") + " reaches the yield strength" + (
        f" ({_stress_text(strength)})" if strength is not None else "") + f" at {first_yield:.4g} times the load"
    spread = "" if volume_yield is None else f", and {share} is past it at {volume_yield:.4g} times"
    if first_yield >= factor:
        return Check(name=BUCKLING_YIELD, status="pass", value=_num(first_yield), limit=float(factor),
                     message=f"The part buckles before it yields: the lowest buckling factor is {factor:.4g}{load}; {at_peak}{spread}.{also}")
    if volume_yield is not None and volume_yield >= factor:
        text = (f"Yielding starts before the part buckles, in one place: {at_peak}{spread}, while the lowest buckling factor is "
                f"{factor:.4g}{load}. The factor holds for an elastic part, so expect the real part to give way somewhat earlier.")
    else:
        text = (f"The part yields before it buckles: {at_peak}{spread}, but the lowest buckling factor is {factor:.4g}{load}. That "
                "factor holds for an elastic part and is not the strength of this one: yielding limits the load. A nonlinear study with "
                "plasticity shows where it gives way.")
    return Check(name=BUCKLING_YIELD, status="warn", value=_num(first_yield), limit=float(factor), message=text + also)


def linear_yield_gate(peak: float, strength: float, *, where: str = "", spreads: bool = False, others: Sequence[str] = (),
                      defaults: GateDefaults | None = None) -> Check | None:
    """A warning when the largest von Mises stress of an elastic study is above the yield strength; None when it is not.

    ``peak`` and ``strength`` in Pa, ``where`` the place as words that follow the stress. ``spreads``: more than
    ``yield_volume_share`` of the volume of the body is past the yield strength, not one spot. ``others`` names further bodies that
    pass theirs.
    """
    if not peak > strength:
        return None
    share = f"{100 * _d(defaults).yield_volume_share:g} percent of its volume"
    also = f" Also past their yield strength: {', '.join(others)}." if others else ""
    return Check(name=LINEAR_YIELD, status="warn", value=_num(peak / strength), limit=1.0,
                 message=f"The largest von Mises stress{where}, {_stress_text(peak)}, is {peak / strength:.3g} times the yield strength "
                         f"({_stress_text(strength)}), and this study takes the material as elastic at any stress. The real part yields there: its "
                         "stress stays near the yield strength and it gives way more than this result says. "
                         + (f"More than {share} is past the yield strength, so the displacements are too small as well."
                            if spreads else f"Less than {share} is past it: one spot, or a thin layer.")
                         + f"{also} A nonlinear static study with plasticity shows what the part does.")


def buckling_place_gate(wrinkles: Sequence[Mapping[str, Any]], lowest: str | None = None) -> Check:
    """Buckling modes that are a wrinkle at a support edge or a sharp edge, named with their numbers.

    Each entry of ``wrinkles`` has ``mode`` (its name, "3"), ``factor``, ``edge`` (in words), ``distance`` (m, of the
    largest motion from that edge) and ``elements`` (the same in element sizes). ``lowest`` is the name of the mode
    with the lowest factor. The stress at such an edge has no converged value, so the factor falls as the mesh is refined.
    """
    if not wrinkles:
        return Check(name=BUCKLING_PLACE, status="pass", message="No buckling mode is a small wrinkle at the edge of a support or at a sharp edge.")
    by_edge: dict[str, list[Mapping[str, Any]]] = {}
    for w in wrinkles:
        by_edge.setdefault(str(w["edge"]), []).append(w)
    rows = []
    for edge, group in by_edge.items():
        names = ", ".join(f"{w['mode']} (factor {float(w['factor']):.4g})" for w in group)
        far = max(max(float(w["elements"]) for w in group), 0.1)
        rows.append(f"mode{'s' if len(group) > 1 else ''} {names} at the {edge} (largest motion within "
                    f"{_length_text(max(float(w['distance']) for w in group))} of it, about {far:.1g} element{'s' if far > 1 else ''})")
    one = len(wrinkles) == 1
    text = (f"Not true buckling of the part but {'a small wrinkle' if one else 'small wrinkles'} where almost nothing else moves: "
            f"{'; '.join(rows)}. The stress at such an edge has no converged value, so {'this factor falls' if one else 'these factors fall'} "
            f"as the mesh is refined: do not read {'it as a buckling load' if one else 'them as buckling loads'}.")
    if lowest is not None and any(str(w["mode"]) == str(lowest) for w in wrinkles):
        text += (f" Mode {lowest} is the lowest, so the buckling factor of this result may depend on the mesh: compare it with the same "
                 "study on a finer mesh, or round the edge or support it less stiffly.")
    return Check(name=BUCKLING_PLACE, status="warn", value=float(len(wrinkles)), limit=0.0, message=text)


# --------------------------------------------------------------------------- fidelity
def _titles(names: Iterable[str]) -> str:
    return ", ".join(check_title(n).lower() for n in names)


def _not_run_text(names: Iterable[str], reasons: Mapping[str, str]) -> str:
    return ", ".join(check_title(n).lower() + (f" ({reasons[n]})" if reasons.get(n) else "") for n in names)


def fidelity_gate(fidelity: str, *, study_type: str | None = None, checks: Iterable[Check] = (),
                  convergence_meshes: int = 0, error_estimate: bool = False,
                  not_run: Mapping[str, str] | None = None, mesh: str = "",
                  defaults: GateDefaults | None = None) -> Check:
    """State the dial setting the run used, and what was and was not done at that setting.

    The fidelity is the owner's: this gate never suggests a lower one. At accurate fidelity a missing
    required gate or no mesh-convergence evidence is a warning, because accurate promises both.
    ``not_run`` maps the name of a gate that could not be run to the reason, in plain words; those gates
    are listed with their reason whether or not the study type requires them.

    ``mesh`` names a mesh that was made with a given element size ("3 mm mesh"). Such a mesh was not made at a
    fidelity level, so the text names the mesh and no level; the grade is the same.
    """
    d = _d(defaults)
    _check_fidelity(fidelity)
    checks = list(checks)
    run = {c.name for c in checks}  # a gate that was not run leaves no check
    notes = {c.name for c in checks if c.kind == "note"}  # something the card says, not a gate that was run
    reasons = {n: r for n, r in (not_run or {}).items() if n not in run}
    required = d.required_checks.get(study_type, []) if study_type else []
    missing = [n for n in required if n not in run]
    skipped = [*missing, *(n for n in reasons if n not in missing)]
    done = [n for n in required if n in run]
    extra = sorted(n for n in run - notes if n not in required and not n.startswith(BAND_PREFIX)
                   and n not in (FIDELITY, EVIDENCE))
    series = next((c for c in checks if c.name == MESH_SERIES), None)
    if convergence_meshes >= 2:
        conv = f"a {convergence_meshes}-mesh convergence study"
    elif series is not None and (series.details or {}).get("compared"):  # compared, and no band came of it
        conv = (("one mesh with an error estimate" if error_estimate else "one mesh without an error estimate")
                + "; the comparison with a result on another mesh gave no band")
    elif error_estimate:
        conv = "one mesh with an error estimate (not compared with a result on another mesh)"
    else:
        conv = "one mesh, not compared with a result on another mesh and no error estimate"
    parts = [f"Run on the {mesh}, the owner's setting: {conv}." if mesh
             else f"Run at {fidelity} fidelity, the owner's setting: {conv}."]
    if required:
        parts.append(f"Gates run: {_titles(done + extra) or 'none'}.")
        parts.append("Every gate for this study type was run." if not missing
                     else f"Not run: {_not_run_text(skipped, reasons)}.")
        if not missing and reasons:
            parts.append(f"Also not run: {_not_run_text(reasons, reasons)}.")
    else:
        if extra:
            parts.append(f"Gates run: {_titles(extra)}.")
        if reasons:
            parts.append(f"Not run: {_not_run_text(reasons, reasons)}.")
    status: Status = "info"
    if fidelity == "accurate":
        short = []
        if missing:
            short.append("gates are missing")
        if convergence_meshes < d.accurate_min_meshes and not error_estimate:
            short.append("there is no mesh-convergence evidence")
        if short:
            status = "warn"
            parts.append(("Full evidence needs a converged mesh and every gate, but " if mesh else
                          "Accurate fidelity promises a converged mesh and every gate, but ") + " and ".join(short) + ".")
    elif mesh:
        parts.append("The element size is the owner's own; the band is whatever the evidence shows.")
    elif fidelity == "quick":
        parts.append("Quick fidelity trades accuracy for speed; its error bands come from the same evidence as those of any other "
                     "mesh, and are judged by wider targets.")
    else:
        parts.append("Custom fidelity uses the owner's own mesh settings; the band is whatever the evidence shows.")
    details = {"gates_run": done + extra, "not_run": {n: reasons.get(n, "") for n in skipped},
               "convergence_meshes": int(convergence_meshes), "error_estimate": bool(error_estimate)}
    if mesh:
        details["mesh"] = mesh
    return Check(name=FIDELITY, kind="note", status=status, message=" ".join(parts), details=details,
                 value=float(len(missing)) if required else None, limit=0.0 if required else None)
