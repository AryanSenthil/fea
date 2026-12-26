"""Evidence for the confidence card, measured on a real mesh, study and result.

``fea.studies.gates`` grades plain numbers and ``fea.studies.confidence`` builds the card; this module gets
the numbers. Each ``*_evidence`` function calls the engine that owns a quantity (load assembly, stress
recovery, the error estimate, the heat balance, mesh quality, the wall-thickness map) on what the result
holds, and returns a small record. A record whose ``reason`` is set could not be measured: its gate is not
run, and the card lists it as not run with that reason. Nothing is guessed and no band is invented.

``collect_evidence`` gathers the records a study type calls for; ``card_for_result`` grades them and builds
the card. Every threshold used here is a named field of ``GateDefaults``.

What the run itself checked (its solver verdict, its restraint check, a cooling run's film checks) and what it
assumed (``ResultSet.assumptions``) goes on the card as it is. A temperature band of a cooling result is never
shown without what the film coefficients alone do to the temperature: they are usually the larger error.

Where a stress is singular is one rule, in ``fea.results.singular`` (after Williams 1952): sharp re-entrant
edges, the rims of sticking supports, the rims of sliding supports that the part meets at more than a right
angle, the rims of contact faces, and the edges of tangential loads on a smooth surface. Its edges are what the singularity screen
(``fea.fem.error.singularity_suspects``) is handed, and its kinds decide what the card does with a peak
that sits on one: a re-entrant edge fails the peak-stress check (the real stress depends on a radius the model
does not have); the rim of a support or contact and the edge of a tangential load are a warning (an artefact of
the ideal support or load: read the stress away from it). A peak that climbs into a single node, as at a point load, fails like a re-entrant
edge. In every case the stress band is removed, whatever a mesh series says.

The lowest frequency, the lowest buckling factor and the highest steady temperature get a band from one mesh
(``ModeErrorEvidence``, ``TemperatureErrorEvidence``) under the conditions in which it held against known answers;
otherwise the card says why there is none.

A stress field that holds NaN or infinite values fails the peak-stress check with that reason: nothing is
read from it, and no stress band is given.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fea.core.errors import FeaError
from fea.core.geometry import GateReport, GeometryModel, HealingRecord
from fea.core.materials import Material
from fea.core.mesh import TET_FACES, Mesh
from fea.core.results import Assumption, Check, ConfidenceCard, ResultSet, ResultStep
from fea.core.study import (
    TEMPERATURE_FIELD_LOADS,
    Convection,
    Displacement,
    FixedTemperature,
    ForceLoad,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    MomentLoad,
    PressureLoad,
    Radiation,
    StudySpec,
    StudyType,
    TemperatureChange,
    TemperatureFromResult,
)
from fea.studies.confidence import build_card
from fea.studies.errorband import (
    FINER_MESH,
    ErrorBand,
    beside_one_mesh,
    convergence_band,
    estimator_bands,
    higher_modes_band,
    leaving_out,
    mode_band,
    representative_size,
    solver_agreement_band,
    temperature_band,
    unknown_band,
)
from fea.studies.extras import acts_from_extra
from fea.studies.gates import (
    BUCKLING_PLACE,
    BUCKLING_YIELD,
    CHECK_ALIASES,
    DEFAULTS,
    EIGEN_DETERMINISM,
    ENERGY,
    EQUILIBRIUM,
    EVIDENCE,
    FIDELITY,
    FINITE_VALUES,
    GEOMETRY,
    HEALING_APPROVED_CODE,
    HIGHER_BUCKLING_FACTORS,
    HIGHER_FREQUENCIES,
    LINEAR_YIELD,
    MESH_QUALITY,
    MESH_SERIES,
    MESH_THICKNESS,
    MESH_VALIDITY,
    MESH_VERDICT,
    RESIDUAL,
    RUN_COMPLETED,
    STRESS_PEAK,
    SYMMETRY,
    TEMPERATURE_RANGE,
    THERMAL_BALANCE,
    GateDefaults,
    MeshQualitySummary,
    buckling_place_gate,
    buckling_yield_gate,
    energy_gate,
    equilibrium_gate,
    geometry_gates,
    healing_assumptions,
    linear_yield_gate,
    mesh_gates,
    mesh_verdict_caveat,
    mesh_verdict_gate,
    residual_gate,
    stress_peak_gate,
    temperature_range_gate,
    thermal_balance_gate,
)
from fea.studies.stress_error import free_imbalance, free_of_stress, heat_stress, share_nodes, solve_error
from fea.studies.symmetry import SymmetryEvidence, symmetry_evidence

log = logging.getLogger(__name__)

#: Step kinds that hold one static load state.
STATIC_STEPS = ("static", "increment")
#: Step kinds of a run in time. Where a result holds no static step, the stress of its last time step is screened for a
#: singular peak: nothing else of the peak-stress evidence is made from it.
TIME_STEPS = ("time",)
#: Why a result without a static step has no error estimate of its stress.
NO_STATIC_STEP = "the result holds no static load step"
#: Mesh-engine checks with no field of their own in ``MeshQualitySummary``; a warning there is passed on.
OTHER_MESH_CHECKS = ("mesh.jacobian_ratio_min", "mesh.jacobian_ratio_max", "mesh.aspect_ratio_max",
                     "mesh.dihedral_min", "mesh.dihedral_max", "mesh.curvature_deviation_max")
#: The measured count of elements through a wall is rounded to this many decimals, so an exact 2 does not read 1.999999.
THICKNESS_DECIMALS = 3
#: Element integrals are taken over blocks of this many elements on this many threads (numpy releases the GIL).
#: Measured on a 64-core desktop at 211,200 elements: 0.27 s, against 0.44 s in one piece; 8 threads save another tenth and 16 lose
#: it again. The energy is the same number whatever the blocks, so a processor of another kind costs time only.
ENERGY_BLOCK, ENERGY_THREADS = 16_384, 4
#: Name of the cooling runner's check of the temperature range its film coefficients leave open.
FILM_RANGE = "film_uncertainty"
#: Name of the cooling runner's check that holds the largest stated uncertainty of a film coefficient.
FILM_CORRELATIONS = "film_correlations"
#: ``source`` of the entry in ``ConfidenceCard.other_errors`` for the film coefficients of a cooling result.
FILM_SOURCE = "film coefficients"
#: ``source`` and text of the entry for a stress or displacement that a computed temperature field loads.
TEMPERATURE_SOURCE = "temperature field"
TEMPERATURE_TEXT = "the error of the temperature field that loads the part"
#: ``source``, text and warning for the band of a mesh series of a run in time: its time steps are not in it.
TIME_SOURCE = "time steps"
TIME_TEXT = "the error of the time steps, which a finer mesh does not show"
TIME_WARNING = ("This band is for the mesh only: the time steps add an error of their own, which no mesh series shows. To see it, "
                "run the study again with smaller time steps and compare the two results.")
#: Entry of ``ResultSet.summary`` that says where the headline peak stress was read; ``"integration_points"`` is set for a
#: result with yielded material, whose peak is then the yield stress of the material. ``"nodes"``: the peak is a nodal
#: value, which ``YIELD_LIMIT`` may have cut back to the yield stress.
PEAK_STRESS_SOURCE = "peak_stress_source"
AT_INTEGRATION_POINTS = "integration_points"
AT_NODES = "nodes"
#: Entry of ``ResultSet.summary`` of a result with a plastic law: what the limit of the nodal stress to the yield stress did
#: on the step of the headline peak (``fea.results.yield_limit.YieldLimit.record``: ``nodes_limited``, ``limit`` by body,
#: ``nodal_peak_before``, ``nodal_peak``). Each step of such a result carries its own record under this name in ``meta``.
YIELD_LIMIT = "yield_limit"
#: A nodal peak counts as one that was cut back when it is within this share of the limit of a body: the cut puts a
#: value a few parts in 1e16 below its limit, and a peak in a body that cannot yield is not at any limit.
AT_LIMIT = 1e-9
#: Why a result with yielded material has no band of its peak stress.
YIELDED_NO_BAND = ("the material has yielded at the peak, so the peak stress is the yield stress of the material and an error "
                   "estimate of an elastic stress does not apply; judge the mesh by the plastic strain")
#: The same for a peak that was cut back to the yield stress before any integration point yielded.
CUT_NO_BAND = ("the peak stress was cut back to the yield stress of the material, which it cannot pass, so it is capped by "
               "yielding and an error estimate of an elastic stress does not apply; judge the mesh by the plastic strain once "
               "there is some")
#: Why a result with yielded material has no displacement band from one mesh either: the estimate knows elastic energy only.
YIELDED_NO_DISPLACEMENT = ("the material has yielded, and the error estimate of one mesh is for elastic material: the plastic strain, "
                           f"which adds to the displacement, is not in it; to get a band, {FINER_MESH}")
#: Strain that changes the shape over strain that changes the volume, at the peak, below which a stress is even in all directions. Where the
#: von Mises stress is zero in theory it measured at most 0.018 up to a Poisson ratio of 0.45, and 0.18 or more in plates, blocks, layers and
#: parts with one face free. Lower only in a layer heated between two held faces, whose stress is even but for its rim: 0.019 at a thickness
#: of 1/1000 of the side. In a nearly incompressible part the limit does not find every zero: the same true zeros gave up to 0.08 at 0.49, 1
#: at 0.499 and 11 at 0.4999, more than a real stress can show there. ``HIDDEN_STRESS`` speaks for those.
EVEN_STRESS = 0.02
#: A von Mises stress below this share of the pressure (the mean of the three normal stresses) at the same place can be lost beside it: the
#: error estimate is a share of the whole stress, which is nearly all pressure. Measured with Poisson ratios from 0.3 to 0.4999: at most 0.0071
#: where the true value is zero, 0.012 or more where it is not.
HIDDEN_STRESS = 0.01
#: Why a von Mises stress that is lost beside the pressure has no band from one mesh.
HIDDEN_NO_BAND = ("the von Mises stress is less than 1 percent of the pressure in the part, and the error estimate of one mesh is a share of the "
                  f"whole stress, nearly all of it pressure; to get a band, {FINER_MESH}")
#: Beside a large pressure the error estimate understates the error of the von Mises stress: the pressure of a nearly incompressible part
#: oscillates from element to element, and patch recovery smooths that away in part. Its reading at the peak is multiplied by a factor that grows
#: from 1, where the pressure is no larger than the von Mises stress, to ``PRESSED_SAFETY`` at ``PRESSED`` times and above. Measured against
#: Lame on 110 tubes pressed on both sides (Poisson ratios 0.45 to 0.4999, pressure 9 to 385 times the von Mises stress): the true error was at
#: most 3.0 times the reading on the shape-changing part alone, and up to 170 times the one on the whole stress.
PRESSED, PRESSED_SAFETY = 10.0, 3.0
#: The most pressure, as a share of the von Mises stress, that a free surface can hold (two equal stresses along it). Up to here the reading on
#: the whole stress stands as measured on such parts; from a pressure as large as the von Mises stress on, the one on the shape-changing part counts.
SURFACE_PRESSURE = 2.0 / 3.0
#: The same error of the pressure stands in a nearly incompressible part whose peak is under little pressure: the reading is also widened by the
#: stiffness against a change of volume over the one against a change of shape (K / 3G, for the same strain), step by step in its logarithm from
#: 1 at the first value (a Poisson ratio of 0.467) to ``PRESSED_SAFETY`` at the second (0.498).
#: The price is high there. On 13 other shapes and meshes (holes, fillets, a thick cap, a curved beam, bars) 10 of 20 right results kept their pass
#: at a ratio of 0.49 and 1 of 12 at 0.499, all others became a warning, and no wrong one passed any more (2 before). Widening only where the stress misses the load on
#: the surface by more than 0.01, 0.02 or 0.03 of the peak would give back 3, 21 or 31 passes to 204 right results on rubber tubes, bars and plates, but
#: also pass 1, 3 or 8 of 205 wrong ones, against none, and 9, 15 or 22 bands miss the truth, against 4. The share of the energy that is change of volume tells no better.
VOLUME_STIFF = (5.0, 100.0)
#: On a face without a support the stress across the surface is known: it is the load on it, or nothing. How far the stress found misses it at
#: the peak, over the peak, times this, is a second reading of the error there. The larger one is stated, but
#: only the energy can fail a peak. The energy of the elements at the peak is an average over them, and a stress at a curved surface is off by
#: more: Lame's tubes and balls (3,400 cases, 1 to 5 elements through the wall, Poisson ratios 0.3 to 0.4999, pressed inside, outside or both)
#: had an error above the band in 932 of 1,714 passes, and with this reading and ``VOLUME_STIFF`` in none of 1,404. The price is 110 of 1,514
#: right results that passed and are now a warning; on the 13 other shapes above it was 33 of 92. Where the miss set the reading, the true error was at
#: most 2.15 times the miss. A moment counts as a load too: it is spread as ``w x r``. In 420 round bars in torsion the band without that was below the
#: true error in 209 of 307, by up to 2.07 times, and 111 of 344 results more than 5 percent wrong passed; with it 3 of 307, by up to 1.27 times, and 10,
#: and none of 63 right passes was lost. So the band is an estimate and no bound: beside a hole it was exceeded in 5 of 283, by up to 1.27 times (1.58 in other runs).
TRACTION_SAFETY = 1.8
#: Error of the peak that the solve may have left, by ``fea.studies.stress_error.solve_error``: above it the value can be error alone. True zeros
#: gave 0.34 and more, whatever the solver, the mesh and the size of the number, and so did every stress that was wrong by a quarter or more.
SOLVE_LIMIT = 0.2
#: Why a result that the solve left out of balance has no band from one mesh.
UNSOLVED_NO_BAND = ("the forces of the stress do not balance at the nodes, so the stress can be the error of the solve alone, which an error "
                    "estimate of the mesh does not see; to get a band, use a direct solver in double precision, or move the part by less")
#: Why a stress that cannot be told from the rounding of a heated part has no band from one mesh, and neither has its displacement.
LOST_NO_BAND = ("the stress is no more than what rounding leaves in a heated part, so the error estimate of one mesh compares rounding errors; to get a "
                f"band, {FINER_MESH}")
#: Why a result whose von Mises stress is zero has no band of it.
ZERO_NO_BAND = "the von Mises stress is zero to within the error of this result, and a share of zero is no band"
#: Why a part without any stress has no displacement band from one mesh: the estimate is a share of its stress.
STRESS_FREE_NO_DISPLACEMENT = ("the part is free of stress, and the error estimate of one mesh is a share of the stress: here it would "
                               f"compare rounding errors; to get a band, {FINER_MESH}")
#: Why a large-deformation result has no band from one mesh.
LARGE_NO_BAND = ("the run follows large deformation, and the error estimate of one mesh is made for small displacement and small "
                 f"strain; to get a band, {FINER_MESH}")
#: Why run-twice determinism cannot be shown from one finished result.
RUN_ONCE = "the modes were computed once; no second run was made to compare"
#: Why a required band is unknown when one mesh gives no estimate for the quantity.
NO_ESTIMATE = f"one mesh gives no error estimate for {{quantity}}; to get one, {FINER_MESH}"
#: Why there is no estimate when the study switched it off.
ESTIMATE_OFF = "the study switches the error estimate off: solver.extra error_estimate = false"

_STEEP_TEXT = "stress climbing steeply into one node, as at a point load or a point support"
#: ``source`` and text of the entry for every band of a run that stopped early.
STOPPED_SOURCE = "early stop"
STOPPED_TEXT = "the rest of the load or the time, which the run did not reach"
#: Entry of ``ResultSet.summary`` that says why a peak is not given, ``{name of the peak: reason}``: its field is
#: not finite somewhere. The quantity a peak belongs to is read from its name.
PEAKS_WITHHELD = "peaks_withheld"
PEAK_QUANTITY = {"von_mises": "stress", "displacement": "displacement", "temperature": "temperature"}
#: ``code`` of a ``fea.core.errors`` error raised for a stress that holds NaN or infinite values.
NON_FINITE_STRESS = "non_finite_stress"


# --------------------------------------------------------------------------- small helpers
def _d(defaults: GateDefaults | None) -> GateDefaults:
    return defaults if defaults is not None else DEFAULTS


def _why(exc: Exception) -> str:
    """An engine's error message as a clause: no capital, no full stop."""
    text = str(exc).strip().rstrip(".") or type(exc).__name__
    return text[:1].lower() + text[1:]


def _plain(obj: Any) -> Any:
    """JSON-safe copy: dataclasses and models become dicts, arrays lists, numbers that are not finite None."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if hasattr(obj, "model_dump"):
        return _plain(obj.model_dump(mode="json"))
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def _with(check: Check, details: Mapping[str, Any], note: str = "") -> Check:
    """The check with its measured numbers in ``details`` and, if given, one more sentence."""
    update: dict[str, Any] = {"details": {**(check.details or {}), **_plain(details)}}
    if note:
        update["message"] = f"{check.message} {note}"
    return check.model_copy(update=update)


def last_step(result: ResultSet, kinds: Iterable[str], holding: str | None = None) -> ResultStep | None:
    """The last step of one of the kinds, if any, that holds the named node field."""
    kinds = tuple(kinds)
    for step in reversed(result.steps):
        if step.kind in kinds and (holding is None or holding in step.node_fields):
            return step
    return None


def _node_field(mesh: Mesh, step: ResultStep, name: str, width: int | None) -> np.ndarray | None:
    """A node field as float64 with the expected shape, or None when the step does not hold it."""
    values = step.node_fields.get(name)
    if values is None:
        return None
    out = np.asarray(values, dtype=np.float64)
    want = (mesh.n_nodes,) if width is None else (mesh.n_nodes, width)
    if out.shape != want:
        raise FeaError(f"the result's {name} field has shape {out.shape}; the mesh needs {want}", code="bad_shape")
    return out


def _has_thermal_strain(study: StudySpec, step: ResultStep) -> bool:
    return (study.type == StudyType.THERMAL_STRESS or "temperature" in step.node_fields
            or any(isinstance(load, (TemperatureChange, *TEMPERATURE_FIELD_LOADS)) for load in study.loads))


def _not_small_static(study: StudySpec, step: ResultStep | None) -> str:
    """Why loads cannot be compared with reactions on the undeformed shape; empty when they can."""
    if step is None or step.kind not in STATIC_STEPS:
        return "the result holds no static load step"
    if study.type == StudyType.DYNAMIC:
        return "the inertia forces of a dynamic run are not in the result"
    if study.type in (StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC) and study.nonlinear.large_deformation:
        return "loads and reactions are compared on the undeformed shape, which does not hold for a large-deformation run"
    return ""


def _mechanical_loads(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], step: ResultStep) -> np.ndarray:
    """Nodal forces (n_nodes, 3) of the study's mechanical loads at the step's load factor, in N.

    Thermal strain loads are left out: they have no resultant and do no net work against the supports.
    """
    from fea.fem.loads import assemble_loads

    thermal = (TemperatureChange, *TEMPERATURE_FIELD_LOADS)
    mechanical = study.model_copy(update={"loads": [x for x in study.loads if not isinstance(x, thermal)]})
    return float(step.value) * assemble_loads(mesh, mechanical, materials).reshape(-1, 3)


# --------------------------------------------------------------------------- the records
@dataclass(frozen=True, kw_only=True)
class SolverEvidence:
    """The linear solve's final relative residual, as the run recorded it."""

    reason: str = ""  # why it could not be read; empty when it was
    residual: float | None = None

    @property
    def available(self) -> bool:
        return not self.reason

    def checks(self, defaults: GateDefaults | None = None) -> list[Check]:
        return [residual_gate(self.residual, defaults=defaults)] if self.available else []


@dataclass(frozen=True, kw_only=True)
class EquilibriumEvidence:
    """Applied loads and support reactions as resultants about one point."""

    reason: str = ""
    applied: tuple[float, ...] = ()  # force (N), then moment (N m) about ``about``
    reaction: tuple[float, ...] | None = None  # the same for the supports; None = nothing is supported
    about: tuple[float, ...] = (0.0, 0.0, 0.0)  # m
    length_scale: float = 0.0  # the part's bounding-box diagonal, m
    #: Sum of nodal force magnitudes, set only when the loads balance themselves by design.
    reference_magnitude: float | None = None
    round_off: float = 0.0  # N, what rounding and the solver can leave of the thermal forces inside the part
    loaded: bool = False  # a mechanical load acts, however small
    load_factor: float = 1.0

    @property
    def available(self) -> bool:
        return not self.reason

    def checks(self, defaults: GateDefaults | None = None) -> list[Check]:
        if not self.available:
            return []
        check = equilibrium_gate(self.applied, self.reaction, reference_magnitude=self.reference_magnitude,
                                 length_scale=self.length_scale, round_off=self.round_off, loaded=self.loaded, defaults=defaults)
        return [_with(check, {"applied_force": self.applied[:3], "applied_moment": self.applied[3:],
                              "reaction_force": None if self.reaction is None else self.reaction[:3],
                              "reaction_moment": None if self.reaction is None else self.reaction[3:],
                              "moment_about": self.about, "load_factor": self.load_factor})]


@dataclass(frozen=True, kw_only=True)
class EnergyEvidence:
    """External work against strain energy (Clapeyron), or why that balance does not apply."""

    reason: str = ""
    applicable: bool = True
    not_applicable_because: str = ""
    external_work: float = 0.0  # J
    strain_energy: float = 0.0  # J

    @property
    def available(self) -> bool:
        return not self.reason

    def checks(self, defaults: GateDefaults | None = None) -> list[Check]:
        if not self.available:
            return []
        check = energy_gate(self.external_work, self.strain_energy, applicable=self.applicable, defaults=defaults)
        if not self.applicable:
            return [_with(check, {"not_applicable_because": self.not_applicable_because})]
        return [_with(check, {"external_work": self.external_work, "strain_energy": self.strain_energy})]


@dataclass(frozen=True, kw_only=True)
class MeshEvidence:
    """Validity and shape of the elements, from the mesh engine's quality report."""

    reason: str = ""
    summary: MeshQualitySummary | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return not self.reason


@dataclass(frozen=True)
class WallLayers:
    """The wall of one closed surface with the fewest elements through it (``wall_layers``)."""

    layers: float  # whole layers of elements through it, 1 or more
    measured: float  # wall thickness over element height at the typical triangle of the region, not rounded
    thickness: float  # m, the wall there
    element_height: float  # m, the size of the elements on it, across the wall
    triangle: int  # row of the typical triangle in the surface
    region: np.ndarray  # rows of every triangle with no more layers than this
    area_share: float  # their share of the surface
    device: str = ""


@dataclass(frozen=True, kw_only=True)
class ThicknessEvidence:
    """Elements through the wall that has the fewest, from the wall-thickness map of every body (``wall_layers``)."""

    reason: str = ""
    elements_through: float | None = None  # whole layers of elements
    measured: float | None = None  # wall thickness over element height, not rounded
    thickness: float | None = None  # m, the wall where the count is lowest
    element_height: float | None = None  # m, the size of the elements on it, across the wall
    point: tuple[float, ...] | None = None  # m, where
    face: int | None = None
    body: int | None = None
    area_share: float | None = None  # share of the body's surface with no more layers than this
    device: str = ""

    @property
    def available(self) -> bool:
        return not self.reason


@dataclass(frozen=True, kw_only=True)
class PeakStressEvidence:
    """The peak von Mises stress, the error estimate there, and whether it sits on a suspected singularity."""

    reason: str = ""
    peak: float = 0.0  # Pa
    location: dict[str, Any] = field(default_factory=dict)  # for the gate's message: face or feature, node, point
    error_at_peak: float | None = None  # relative energy-norm error of the elements at the peak node
    #: The part of the mesh in ``error_at_peak``, when the larger part is what the solve may have left; None when the mesh has the larger one.
    mesh_error_at_peak: float | None = None
    #: The part of the mesh by the energy alone, when a wider reading (``TRACTION_SAFETY``, ``VOLUME_STIFF``) is larger; only this one can fail the peak.
    energy_error_at_peak: float | None = None
    solve_not_checked: str = ""  # why an in-house linear result could not be asked what its solve left; empty when it was, or for another result
    no_estimate: str = ""  # why there is no error estimate although the stress could be read; empty when there is one
    relative_error: float | None = None  # the same for the whole model (the Zienkiewicz-Zhu estimate)
    singular: str = ""  # why the peak is a suspected singularity; empty when it is not
    #: What the singularity is: "geometry" (a re-entrant edge), "support" (the rim of a support or contact
    #: face), "load" (the edge of a load along a smooth surface) or "point" (stress climbing into one node). Empty
    #: when the peak is not a suspect.
    singular_kind: str = ""
    unusable: str = ""  # why the stress field cannot be read at all (NaN or infinite values); empty when it can
    #: The peak is capped by yielding (``capped_by_yield``): it is the yield stress of the material, so it gets no elastic
    #: band, from one mesh or from a series, and is not said to rise with the mesh.
    at_yield: bool = False
    plastic_strain: float | None = None  # the largest of the result, when ``at_yield``
    peak_source: str = ""  # ``summary["peak_stress_source"]``, when ``at_yield``
    #: The largest nodal stress before the cut, when ``at_yield`` and the peak is a nodal value cut back to the yield stress.
    cut_from: float | None = None
    #: Why the error estimate of this result makes no band of the stress, or of the displacement; empty where it does.
    #: The estimate is for elastic material and small deformation (``_without_elastic_bands``).
    no_stress_band: str = ""
    no_displacement_band: str = ""
    #: The von Mises stress of the whole part is zero to within the error of the "mesh", or what "rounding" and the solver leave
    #: (``zero_stress``); empty where there is a stress to judge.
    zero_within: str = ""
    stress_free: bool = False  # the study itself shows that the true stress is zero (``free_of_stress``)
    unsolved: float | None = None  # the estimated error that the solve left in the peak, when above ``SOLVE_LIMIT``: cannot tell
    largest_component: float | None = None  # Pa, the largest stress component, when ``zero_within``
    hidden_by: float | None = None  # Pa, the pressure at the peak when the von Mises stress may be error beside it (``HIDDEN_STRESS``)
    steep: bool = False  # with ``unsolved``: the stress climbs steeply into the peak, which is a singularity if it is no error of the solve
    lost_beside: float | None = None  # Pa, E alpha dT at the peak, when the peak is a ``round_off_band`` of it or less and nothing tells it from zero
    loaded: bool = False  # with ``lost_beside``: a mechanical load acts, so the study does not say that the true stress is zero
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return not self.reason

    def checks(self, fidelity: str, defaults: GateDefaults | None = None) -> list[Check]:
        if not self.available:
            return []
        if self.unusable:
            check = stress_peak_gate(math.nan, fidelity=fidelity, unusable=self.unusable, defaults=defaults)
            return [_with(check, {"unusable": self.unusable, **self.details})]
        by_solve = self.mesh_error_at_peak is not None
        of_mesh = self.mesh_error_at_peak if by_solve else self.error_at_peak
        wider = self.energy_error_at_peak is not None
        check = stress_peak_gate(self.peak, self.location, self.energy_error_at_peak if wider else of_mesh, self.singular or False,
                                 cautious_error=of_mesh if wider else None,
                                 solve_error=self.error_at_peak if by_solve else None, solve_not_checked=self.solve_not_checked,
                                 fidelity=fidelity, singular_kind=self.singular_kind or "geometry", at_yield=self.at_yield,
                                 plastic_strain=self.plastic_strain, cut_from=self.cut_from, zero_within=self.zero_within,
                                 largest_component=self.largest_component, hidden_by=self.hidden_by, stress_free=self.stress_free,
                                 unsolved=self.unsolved, steep=self.steep, lost_beside=self.lost_beside, loaded=self.loaded, defaults=defaults)
        zero = {"zero_within": self.zero_within, "largest_component": self.largest_component} if self.zero_within else {}
        if self.hidden_by is not None:
            zero = {"pressure_at_peak": self.hidden_by}
        if self.unsolved is not None:
            zero = {**zero, "unsolved": True, **({"steep_peak": True} if self.steep else {})}
        if self.lost_beside is not None:
            zero = {"heat_stress": self.lost_beside}
        more = ({PEAK_STRESS_SOURCE: self.peak_source or AT_INTEGRATION_POINTS, "max_plastic_strain": self.plastic_strain,
                 "capped_by_yield": True} if self.at_yield else {})
        return [_with(check, {"peak": self.peak, "error_at_peak": self.error_at_peak, **({"mesh_error_at_peak": self.mesh_error_at_peak} if by_solve else {}),
                              **({"energy_error_at_peak": self.energy_error_at_peak} if wider else {}),
                              "relative_error": self.relative_error, "singular": bool(self.singular),
                              "singular_kind": self.singular_kind or None, **more, **zero, **self.details})]

    def bands(self, defaults: GateDefaults | None = None) -> list[ErrorBand]:
        """Stress and displacement bands from the error estimate; no stress band at a suspected singularity.

        The stress band at a suspected singularity is marked as not settling, so no other figure for stress
        (a mesh series that happens to look convergent on coarse meshes) takes its place on the card. The
        same holds for a stress field that is not finite.
        """
        if not self.available:
            return []
        if self.unusable:
            return [unknown_band("stress", f"the stress of this result cannot be used ({self.unusable})",
                                 method="estimator", convergence="divergent")]
        where = {"support": "sits at the rim of a support", "load": "sits at the edge of a load"}.get(
            self.singular_kind, "sits on a suspected singularity")
        refused = unknown_band("stress", f"the peak stress {where} ({self.singular}), "
                                         "where no mesh gives a converged value", method="estimator",
                               convergence="divergent")
        if self.at_yield:  # no elastic band, singular or not: the stress there is the material's, whatever the mesh
            refused = unknown_band("stress", CUT_NO_BAND if self.plastic_strain == 0.0 else YIELDED_NO_BAND, method="estimator")
        elif self.zero_within:
            refused = unknown_band("stress", ZERO_NO_BAND, method="estimator", convergence="unknown")
        elif self.hidden_by is not None and not self.singular:
            refused = unknown_band("stress", HIDDEN_NO_BAND, method="estimator", convergence="unknown")
        elif self.unsolved is not None and not self.singular:
            refused = unknown_band("stress", UNSOLVED_NO_BAND, method="estimator", convergence="unknown")
        elif self.lost_beside is not None:
            refused = unknown_band("stress", LOST_NO_BAND, method="estimator", convergence="unknown")
        no_band = bool(self.singular or self.at_yield or self.zero_within or self.hidden_by is not None or self.unsolved is not None or self.lost_beside is not None)
        eta = self.relative_error
        if eta is None or not math.isfinite(eta):
            return [refused] if no_band else []
        stress, displacement = estimator_bands(eta, peak_error=self.error_at_peak, defaults=defaults)
        if self.no_stress_band:
            stress = unknown_band("stress", self.no_stress_band, method="estimator")
        if self.no_displacement_band:
            displacement = unknown_band("displacement", self.no_displacement_band, method="estimator")
        return [refused if no_band else stress, displacement]


@dataclass(frozen=True, kw_only=True)
class ModeErrorEvidence:
    """The estimated error of the natural frequencies or buckling factors, from the stress of their mode shapes."""

    quantity: str  # "frequency" or "buckling_factor"
    reason: str = ""
    value: float | None = None  # Hz, or the load factor
    estimate: float | None = None  # estimated relative error of the value; None when the wall refuses the band
    elements_through: float | None = None  # through the thinnest wall; None when it was not measured
    #: The modes above the lowest, in order: ``name`` ("mode 2"), ``value`` and ``estimate``, as for the lowest.
    higher: tuple[dict[str, Any], ...] = ()
    higher_reason: str = ""  # why the higher modes have no estimate; empty when they have, or when there are none

    @property
    def available(self) -> bool:
        return not self.reason

    def mode_bands(self, defaults: GateDefaults | None = None) -> dict[str, ErrorBand]:
        """The one-mesh band of each mode above the lowest, by its name."""
        if self.higher_reason:
            return {m["name"]: unknown_band(HIGHER[self.quantity], f"no error estimate was made ({self.higher_reason})") for m in self.higher}
        return {m["name"]: mode_band(HIGHER[self.quantity], m["estimate"], self.elements_through, value=m["value"], defaults=defaults)
                for m in self.higher}

    def bands(self, defaults: GateDefaults | None = None) -> list[ErrorBand]:
        if not self.available:
            return [unknown_band(self.quantity, f"no error estimate could be made ({self.reason})")]
        out = [mode_band(self.quantity, self.estimate, self.elements_through, value=self.value, defaults=defaults)]
        return [*out, higher_modes_band(HIGHER[self.quantity], self.mode_bands(defaults))] if self.higher else out


@dataclass(frozen=True, kw_only=True)
class TemperatureErrorEvidence:
    """The estimated error of the highest steady temperature, from the heat flux."""

    reason: str = ""
    relative_error: float | None = None  # relative energy-norm error of the heat flux
    lowest: float | None = None  # K
    highest: float | None = None  # K
    unsettled: float = 0.0  # K, the last change of a cooling run's film iteration; 0 when nothing was iterated
    prescribed: bool = False  # the highest temperature is one the study sets, so it has no error
    #: No heat flows through the part (the round-off rule of the heat balance): the flux is rounding error, so the
    #: estimate is not used and nothing is said about the mesh.
    no_flow: bool = False

    @property
    def available(self) -> bool:
        return not self.reason

    def bands(self, defaults: GateDefaults | None = None) -> list[ErrorBand]:
        if not self.available:
            return [unknown_band("temperature", f"no error estimate could be made ({self.reason})")]
        return [temperature_band(self.relative_error, self.highest - self.lowest, self.highest, unsettled=self.unsettled,
                                 prescribed=self.prescribed, no_flow=self.no_flow, defaults=defaults)]


@dataclass(frozen=True, kw_only=True)
class BucklingYieldEvidence:
    """The lowest buckling factor and the factors on the loads at which the material reaches its yield strength."""

    reason: str = ""  # why they could not be compared, other than a missing yield strength
    factor: float | None = None  # the lowest for the load as given
    first_yield: float | None = None  # yield strength over the largest von Mises stress before buckling
    volume_yield: float | None = None  # the same for the stress that ``yield_volume_share`` of a body's volume exceeds
    peak: float | None = None  # Pa, the largest von Mises stress before buckling in the body that yields first
    strength: float | None = None  # Pa, of that body
    where: str = ""  # its place, as words that follow the stress
    no_strength: tuple[str, ...] = ()  # materials in use without a yield strength
    critical: str = ""  # the load at the buckling factor in words
    details: dict[str, Any] = field(default_factory=dict)

    def checks(self, defaults: GateDefaults | None = None) -> list[Check]:
        check = buckling_yield_gate(self.factor, self.first_yield, self.volume_yield, peak=self.peak, strength=self.strength,
                                    where=self.where, critical=self.critical, no_strength=self.no_strength, reason=self.reason,
                                    defaults=defaults)
        return [_with(check, {"buckling_factor": self.factor, "first_yield_factor": self.first_yield,
                              "volume_yield_factor": self.volume_yield, **self.details})]


@dataclass(frozen=True, kw_only=True)
class LinearYieldEvidence:
    """Where the stress of an elastic study is past the yield strength of the material. Made only when it is."""

    peak: float  # Pa, the largest von Mises stress of the body that is furthest past its yield strength
    strength: float  # Pa, of that body
    where: str = ""  # its place, as words that follow the stress
    spreads: bool = False  # more than ``yield_volume_share`` of that body's volume is past it
    others: tuple[str, ...] = ()  # further bodies that pass theirs, in words
    details: dict[str, Any] = field(default_factory=dict)

    def checks(self, defaults: GateDefaults | None = None) -> list[Check]:
        check = linear_yield_gate(self.peak, self.strength, where=self.where, spreads=self.spreads, others=self.others, defaults=defaults)
        return [] if check is None else [_with(check, {"peak": self.peak, "yield_strength": self.strength, **self.details})]


@dataclass(frozen=True, kw_only=True)
class BucklingPlaceEvidence:
    """Which buckling modes are a wrinkle at a support edge or a sharp edge."""

    reason: str = ""
    wrinkles: tuple[dict[str, Any], ...] = ()
    lowest: str | None = None  # the name of the mode with the lowest factor
    modes: tuple[dict[str, Any], ...] = ()  # every mode: its largest motion, the nearest such edge, the volume that moves

    def checks(self, defaults: GateDefaults | None = None) -> list[Check]:
        return [] if self.reason else [_with(buckling_place_gate(self.wrinkles, self.lowest), {"modes": self.modes})]


@dataclass(frozen=True, kw_only=True)
class ThermalBalanceEvidence:
    """Heat entering and leaving through every thermal condition at the result's temperatures."""

    reason: str = ""
    power_in: float = 0.0  # W
    power_out: float = 0.0  # W
    recomputed: bool = False  # the heat through fixed temperatures was rebuilt from the temperature field
    round_off: float = 0.0  # W, what rounding alone can leave at these temperatures: smaller flows are no flow
    by_condition: tuple[dict[str, Any], ...] = ()

    @property
    def available(self) -> bool:
        return not self.reason

    @property
    def no_flow(self) -> bool:
        """No heat flows in or out, by the rule of ``gates.thermal_balance_gate``: every flow is at most ``round_off``."""
        return self.available and max(abs(self.power_in), abs(self.power_out)) <= self.round_off

    def checks(self, defaults: GateDefaults | None = None) -> list[Check]:
        if not self.available:
            return []
        note = ("The heat through the fixed temperatures was recomputed from the temperature field; the result "
                "does not hold it." if self.recomputed else "")
        check = thermal_balance_gate(self.power_in, self.power_out, round_off=self.round_off, defaults=defaults)
        return [_with(check, {"power_in": self.power_in, "power_out": self.power_out, "round_off": self.round_off, "recomputed": self.recomputed,
                              "by_condition": self.by_condition}, note)]


@dataclass(frozen=True, kw_only=True)
class TemperatureRangeEvidence:
    """The temperatures of a transient heat run over its stored steps, beside the range its start and boundary values allow."""

    reason: str = ""
    lowest: float = 0.0  # K, over the stored time steps
    highest: float = 0.0  # K
    lowest_at: str = ""  # step and node of the lowest
    highest_at: str = ""
    #: K, the lowest of the start temperature and the fixed, film and surroundings temperatures; None when a source
    #: takes heat out, which leaves the temperatures open on that side. ``high_limit`` likewise for heat put in.
    low_limit: float | None = None
    high_limit: float | None = None
    low_from: str = ""  # what sets the limit, in words
    high_from: str = ""
    time_step: float | None = None  # s, of the run
    #: s, h^2 rho c / (6 k) for the deepest elements at a face whose temperature or heat flow jumps at the start;
    #: ``element_size`` is that depth (m) and ``where`` the face. None when the study has no such face.
    critical_step: float | None = None
    element_size: float | None = None
    smaller_size: float | None = None  # m, the element depth that suits ``time_step`` in the same material
    where: str = ""

    @property
    def available(self) -> bool:
        return not self.reason

    def checks(self, defaults: GateDefaults | None = None) -> list[Check]:
        """The warning when a temperature is outside the range; nothing when all are inside (the check is no gate of a study type)."""
        if not self.available:
            return []
        check = temperature_range_gate(self.lowest, self.highest, self.low_limit, self.high_limit, low_from=self.low_from,
                                       high_from=self.high_from, lowest_at=self.lowest_at, highest_at=self.highest_at,
                                       time_step=self.time_step, critical_step=self.critical_step, element_size=self.element_size,
                                       smaller_size=self.smaller_size, where=self.where, defaults=defaults)
        return [] if check.status == "pass" else [_with(check, {k: v for k, v in _plain(self).items() if k != "reason"})]


@dataclass(frozen=True, kw_only=True)
class FilmEvidence:
    """What the film coefficients of a cooling run leave open in the highest temperature, as the run recorded it."""

    reason: str = ""  # why the run holds no temperature range; empty when it does
    low: float | None = None  # K, the highest temperature with every film at the cooler end of its uncertainty
    high: float | None = None  # K, the same at the warmer end
    peak: float | None = None  # K, the highest temperature as computed
    largest_uncertainty: float | None = None  # largest stated relative uncertainty of a film coefficient

    @property
    def available(self) -> bool:
        return not self.reason

    def clause(self) -> str:
        """The film coefficients' part of the temperature error, as the phrase a temperature band is read with."""
        if self.available:
            computed = "" if self.peak is None else f" (computed {self.peak - 273.15:.1f} degC)"
            return ("the film coefficients, which alone put the highest temperature between "
                    f"{self.low - 273.15:.1f} and {self.high - 273.15:.1f} degC{computed}")
        size = ("" if self.largest_uncertainty is None
                else f", uncertain by up to {100 * self.largest_uncertainty:.0f} percent")
        return f"the film coefficients{size}, whose effect on the temperatures was not worked out ({self.reason})"

    def left_out_of(self, band: ErrorBand) -> ErrorBand:
        """The temperature band with the film coefficients named as an error it leaves out (range in K when solved)."""
        if self.available:
            return leaving_out(band, FILM_SOURCE, self.clause(), low=self.low, high=self.high, unit="K")
        return leaving_out(band, FILM_SOURCE, self.clause())


@dataclass(frozen=True, kw_only=True)
class Evidence:
    """Everything measured for one result. A record that is ``None`` does not apply to the study type."""

    study_type: str
    fidelity: str
    #: The mesh in words when it was made with a given element size ("3 mm mesh"); the card then names it and no
    #: fidelity level. ``mesh_note`` is one sentence more when the mesh did not reach that size.
    mesh_label: str = ""
    mesh_note: str = ""
    solver: SolverEvidence | None = None
    equilibrium: EquilibriumEvidence | None = None
    energy: EnergyEvidence | None = None
    mesh: MeshEvidence | None = None
    thickness: ThicknessEvidence | None = None
    peak_stress: PeakStressEvidence | None = None
    thermal_balance: ThermalBalanceEvidence | None = None
    temperature_range: TemperatureRangeEvidence | None = None  # transient heat runs only
    film: FilmEvidence | None = None  # cooling results only
    symmetry: SymmetryEvidence | None = None  # linear static, thermal stress and steady heat results
    mode_error: ModeErrorEvidence | None = None  # modal and buckling results
    temperature_error: TemperatureErrorEvidence | None = None  # results with a temperature field of their own
    buckling_yield: BucklingYieldEvidence | None = None  # buckling results
    buckling_place: BucklingPlaceEvidence | None = None  # buckling results
    linear_yield: LinearYieldEvidence | None = None  # an elastic study whose stress is above yield
    notes: tuple[Check, ...] = ()  # what the study rests on without saying it (``setup_notes``)
    geometry: GateReport | None = None
    geometry_reason: str = ""  # why there is no geometry report; empty when there is one
    healing: tuple[HealingRecord, ...] = ()
    #: The mesh store's verdict on the mesh (``usable``, ``ask_owner``, ``verdict``), when it came with the run.
    mesh_report: dict[str, Any] | None = None
    skipped: dict[str, str] = field(default_factory=dict)  # gates left out on request -> reason
    #: Gates the study type calls for that one finished result cannot show -> reason.
    unmeasured: dict[str, str] = field(default_factory=dict)

    def _mesh_checks(self, defaults: GateDefaults | None) -> list[Check]:
        mesh_ok = self.mesh is not None and self.mesh.available and self.mesh.summary is not None
        thick_ok = self.thickness is not None and self.thickness.available
        if not (mesh_ok or thick_ok):
            return []
        summary = self.mesh.summary if mesh_ok else MeshQualitySummary()
        if thick_ok:
            summary = summary.model_copy(update={"min_elements_through_thickness": self.thickness.elements_through,
                                                 "wall_thickness": self.thickness.thickness, "wall_face": self.thickness.face})
        out = []
        for check in mesh_gates(summary, defaults=defaults, study_type=self.study_type):
            if check.name == MESH_THICKNESS:
                out.append(_with(check, {k: v for k, v in _plain(self.thickness).items() if k != "reason"}))
            elif mesh_ok:
                out.append(_with(check, self.mesh.details))
        return out

    def checks(self, defaults: GateDefaults | None = None) -> list[Check]:
        """One graded check per gate whose evidence was measured; a gate that was not is left out."""
        out: list[Check] = []
        for record in (self.solver, self.equilibrium, self.energy, self.thermal_balance, self.temperature_range):
            if record is not None:
                out += record.checks(defaults)
        out += self._mesh_checks(defaults)
        if self.mesh_report is not None and self.mesh_report.get("usable") is not None:
            out.append(mesh_verdict_gate(str(self.mesh_report["usable"]), self.mesh_report.get("ask_owner") or (),
                                         str(self.mesh_report.get("verdict") or "")))
        if self.geometry is not None:
            out += geometry_gates(self.geometry, self.healing, defaults=defaults)
        if self.peak_stress is not None:
            out += self.peak_stress.checks(self.fidelity, defaults)
        for record in (self.linear_yield, self.symmetry, self.buckling_yield, self.buckling_place):
            if record is not None:
                out += record.checks(defaults)
        return [*out, *self.notes]

    def not_run(self) -> dict[str, str]:
        """Gate name -> why it was not run, for every gate that applies to the study but has no evidence."""
        out = {**self.skipped, **self.unmeasured}
        for names, record in (((RESIDUAL,), self.solver), ((EQUILIBRIUM,), self.equilibrium), ((ENERGY,), self.energy),
                              ((THERMAL_BALANCE,), self.thermal_balance), ((MESH_VALIDITY, MESH_QUALITY), self.mesh),
                              ((MESH_THICKNESS,), self.thickness), ((STRESS_PEAK,), self.peak_stress)):
            if record is not None and not record.available:
                out.update(dict.fromkeys(names, record.reason))
        if self.geometry is None and self.geometry_reason:
            out[GEOMETRY] = self.geometry_reason
        if self.mesh_report is not None and self.mesh_report.get("usable") is None:
            out[MESH_VERDICT] = "the mesh report that came with the run holds no verdict"
        if self.film is not None and not self.film.available:
            out[FILM_RANGE] = self.film.reason
        if self.symmetry is not None and self.symmetry.reason:
            out[SYMMETRY] = self.symmetry.reason
        if self.buckling_place is not None and self.buckling_place.reason:
            out[BUCKLING_PLACE] = self.buckling_place.reason
        return out

    def bands(self, defaults: GateDefaults | None = None) -> list[ErrorBand]:
        """The error bands this evidence supports (from the error estimates); may be empty."""
        records = (self.peak_stress, self.mode_error, self.temperature_error)
        return [band for record in records if record is not None for band in record.bands(defaults)]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe copy of every record, for logs and reports."""
        return _plain(self)


# --------------------------------------------------------------------------- solver
def solver_evidence(result: ResultSet) -> SolverEvidence:
    """The final relative residual from the result's provenance."""
    residual = result.provenance.residual
    if residual is None:
        return SolverEvidence(reason="the run did not record the solver's final residual")
    return SolverEvidence(residual=float(residual))


# --------------------------------------------------------------------------- equilibrium and energy
def _thermal_force_sum(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], step: ResultStep) -> float:
    """The sum of the magnitudes (N) of the nodal forces of the thermal strain; zero where they cannot be worked out again.

    They are large and cancel, so what a solver leaves of them stands in the reactions. The temperatures of another result are not in the
    study: the in-house run leaves the sum of the forces in the step (``THERMAL_FORCE_SUM``), and a CalculiX step holds the temperatures.
    """
    from fea.fem.loads import assemble_loads, temperature_change_field

    if not _has_thermal_strain(study, step):
        return 0.0
    thermal = study.model_copy(update={"loads": [x for x in study.loads if isinstance(x, (TemperatureChange, *TEMPERATURE_FIELD_LOADS))]})
    if any(isinstance(load, TemperatureFromResult) for load in study.loads):
        from fea.studies.inhouse import THERMAL_FORCE_SUM

        known = step.meta.get(THERMAL_FORCE_SUM)
        if known is not None:
            return float(known)
        temperature = _node_field(mesh, step, "temperature", None)
        if temperature is None:
            return 0.0
        change = np.where(np.isfinite(temperature), temperature - study.reference_temperature, 0.0)  # of every load together
        forces = assemble_loads(mesh, study.model_copy(update={"loads": []}), materials, delta_t_nodal=change).reshape(-1, 3)
        return float(np.linalg.norm(forces, axis=1).sum())
    change = None
    if study.type == StudyType.THERMAL_STRESS:
        temperature = _node_field(mesh, step, "temperature", None)
        if temperature is None:
            return 0.0
        change = np.where(np.isfinite(temperature), temperature - study.reference_temperature, 0.0)
    forces = assemble_loads(mesh, thermal, materials, delta_t_nodal=change, load_field_change=temperature_change_field(mesh, study)).reshape(-1, 3)
    return float(np.linalg.norm(forces, axis=1).sum())


#: What a solve leaves of the forces of the thermal strain in the reactions, as a share of their sum. A direct solver in double precision left at
#: most 3.5e-13 (a foil of 1/10,000 of its length); an iterative one, and FP32 with refinement, at most 0.5 times the relative residual it stopped
#: at (102 cases, tolerances 1e-10 and 1e-8, walls down to 0.01 mm, Poisson ratios to 0.4999). Beside a load the second is only the most that is
#: allowed: where the forces of the result can be balanced at the nodes, what the solve left is measured (``fea.studies.stress_error.free_imbalance``).
DIRECT_LEFT, ITERATIVE_LEFT = 1e-12, 5.0


def equilibrium_evidence(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], step: ResultStep | None, *,
                         residual: float = 0.0, defaults: GateDefaults | None = None) -> EquilibriumEvidence:
    """Resultant force and moment of the study's loads and of the result's reaction forces, about the part's centre.

    The loads are assembled again from the study (``fea.fem.loads``) at the step's load factor; the reactions
    are the result's ``reaction_force`` field. When the loads balance themselves by design (resultant below
    ``self_balanced_load_fraction`` of the sum of nodal force magnitudes, or no force load at all), that sum,
    or the sum of reaction magnitudes, is passed as the reference the gate measures against.

    A thermal strain acts with forces that are far larger than a small load beside it, and the solver leaves a share of them (``DIRECT_LEFT``,
    or ``ITERATIVE_LEFT`` times ``residual``, that of an iterative solve). It goes to the gate as ``round_off``: without a load the reactions
    themselves can be that alone (and are, below ``round_off_band``); beside a load it says how finely the balance can be judged. The allowance of
    an iterative solve is ten times what it leaves and more, so beside a load the forces left at the free nodes are added up instead. They are exactly
    what loads and reactions miss: an imbalance that is another one is not the solver's, and is judged as with a direct solver, so a missing
    reaction is not hidden behind the thermal forces of a hot part next to it.
    """
    from fea.fem.loads import resultant

    d = _d(defaults)
    why = _not_small_static(study, step)
    if why:
        return EquilibriumEvidence(reason=why)
    try:
        reaction = _node_field(mesh, step, "reaction_force", 3)
        if reaction is None and study.supports:
            return EquilibriumEvidence(reason="the result holds no reaction forces")
        loads = _mechanical_loads(mesh, study, materials, step)
    except FeaError as exc:
        return EquilibriumEvidence(reason=f"the loads or reactions could not be read ({_why(exc)})")
    lo, hi = mesh.bbox()
    about = 0.5 * (lo + hi)
    force, moment = resultant(mesh, loads, about)
    load_sum = float(np.linalg.norm(loads, axis=1).sum())
    reference = None
    reacted = None
    if reaction is not None:
        reacted = (*resultant(mesh, reaction, about)[0].tolist(), *resultant(mesh, reaction, about)[1].tolist())
    round_off = 0.0
    if reaction is not None:
        try:
            share = max(d.round_off_band if load_sum == 0.0 else DIRECT_LEFT, ITERATIVE_LEFT * residual)
            thermal = _thermal_force_sum(mesh, study, materials, step)
            round_off = share * thermal
            if thermal > 0.0 and load_sum > 0.0 and residual > 0.0 and _forces_known(mesh, step, study) == "":
                from fea.fem.constraints import build_constraints

                values = np.asarray(step.elem_fields["stress_ip"], dtype=np.float64)
                left = free_imbalance(mesh, values, loads, build_constraints(mesh, study, require_restraint=False).T, about)
                size = float(np.linalg.norm(hi - lo))
                floor = DIRECT_LEFT * thermal
                more = np.array([*force, *moment]) + np.array(reacted) + left  # what the solve does not explain
                explained = max(np.linalg.norm(more[:3]), np.linalg.norm(more[3:]) / size) <= floor
                if np.isfinite(left).all():
                    round_off = min(round_off, floor + (max(float(np.linalg.norm(left[:3])), float(np.linalg.norm(left[3:])) / size) if explained else 0.0))
        except FeaError as exc:
            log.debug("the rounding error of the reactions could not be told: %s", exc)
    if load_sum == 0.0:
        if reaction is not None:
            reference = float(np.linalg.norm(reaction, axis=1).sum()) or None
    elif float(np.linalg.norm(force)) < d.self_balanced_load_fraction * load_sum:
        reference = load_sum
    return EquilibriumEvidence(applied=(*force.tolist(), *moment.tolist()), reaction=reacted, about=tuple(about.tolist()),
                               length_scale=float(np.linalg.norm(hi - lo)), reference_magnitude=reference, round_off=round_off, loaded=load_sum > 0.0,
                               load_factor=float(step.value))


def _energy_exclusion(study: StudySpec, step: ResultStep) -> str:
    """Why external work need not equal strain energy for this run; empty when it must."""
    if study.type not in (StudyType.STATIC, StudyType.BUCKLING, StudyType.THERMAL_STRESS):
        return "nonlinear behaviour"
    if _has_thermal_strain(study, step):
        return "thermal strain"
    if any(c.kind != "bonded" for c in study.contacts):
        return "contact"
    return ""


def _by_blocks(mesh: Mesh, work: Callable[[Mesh, slice], Any]) -> list[Any]:
    """``work(some, part)`` for blocks of elements on a few threads: ``some`` is the mesh with only the elements
    ``part`` (all nodes, no boundary triangles). The answers come back in element order."""
    none = slice(0, 0)

    def block(start: int) -> Any:
        part = slice(start, start + ENERGY_BLOCK)
        some = dataclasses.replace(mesh, tets=mesh.tets[part], tet_body=mesh.tet_body[part], tris=mesh.tris[none],
                                   tri_face=mesh.tri_face[none], tri_tet=mesh.tri_tet[none], tri_local=mesh.tri_local[none])
        return work(some, part)

    starts = range(0, mesh.n_tets, ENERGY_BLOCK)
    if len(starts) <= 1:
        return [block(0)]
    with ThreadPoolExecutor(ENERGY_THREADS) as pool:
        return list(pool.map(block, starts))


def _strain_energy(mesh: Mesh, materials: Mapping[int, Material], u: np.ndarray, rule_points: int) -> float:
    """Total strain energy in J from ``fea.fem.recovery``, element by element."""
    from fea.fem.recovery import element_strain_energy

    parts = _by_blocks(mesh, lambda some, _: element_strain_energy(some, dict(materials), u, rule_points=rule_points))
    return float(np.concatenate(parts).sum())


def energy_evidence(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], step: ResultStep | None, *,
                    defaults: GateDefaults | None = None) -> EnergyEvidence:
    """External work ``1/2 sum (f + r) . u`` against the strain energy of the result's displacement.

    The strain energy is integrated by ``fea.fem.recovery.element_strain_energy`` with the stiffness rule of the
    study's integration preset. It is not read from the result (``step.meta["strain_energy"]``): the runner has
    that from ``1/2 u.K.u`` with the reactions ``r = K u - f``, so it equals the work for any matrix K, a wrong one
    too. Worked out from the strain and the material, element by element, it shows that K was right.
    With thermal strain, contact that can open or slide, or a nonlinear study
    the two need not be equal, and the record says the balance does not apply.
    """
    from fea.fem.shape import integration_rule

    why = _not_small_static(study, step)
    if why:
        return EnergyEvidence(reason=why)
    excluded = _energy_exclusion(study, step)
    if excluded:
        return EnergyEvidence(applicable=False, not_applicable_because=excluded)
    try:
        u = _node_field(mesh, step, "displacement", 3)
        if u is None:
            return EnergyEvidence(reason="the result holds no displacement")
        reaction = _node_field(mesh, step, "reaction_force", 3)
        moved = any(isinstance(s, Displacement) and any(c not in (None, 0.0) for c in (s.ux, s.uy, s.uz))
                    for s in study.supports)
        if reaction is None and moved:
            return EnergyEvidence(reason="the result holds no reaction forces, and a support is moved, so the work "
                                         "done there is unknown")
        loads = _mechanical_loads(mesh, study, materials, step)
        points = integration_rule(study.solver.integration)["stiffness"]
        energy = _strain_energy(mesh, materials, u, points)
    except FeaError as exc:
        return EnergyEvidence(reason=f"work or strain energy could not be computed ({_why(exc)})")
    work = 0.5 * float(np.sum((loads if reaction is None else loads + reaction) * u))
    return EnergyEvidence(external_work=work, strain_energy=energy)


# --------------------------------------------------------------------------- mesh
def mesh_evidence(mesh: Mesh, quality: Any = None, *, threads: int | None = None,
                  defaults: GateDefaults | None = None) -> MeshEvidence:
    """Element validity and shape from ``fea.mesh.quality.mesh_quality`` (run here unless a report is given).

    ``quality`` may be that engine's ``MeshQuality`` report or a ready ``MeshQualitySummary``. Elements
    whose Jacobian could not be proven positive count as invalid, as in the mesh engine's own gate. Poor elements are
    counted with the mesh engine's limit; when ``GateDefaults.poor_quality`` names another one, a report that was made
    with a different limit is made again.
    """
    if isinstance(quality, MeshQualitySummary):
        return MeshEvidence(summary=quality)
    limit = _d(defaults).poor_quality
    if quality is None or (limit is not None and quality.thresholds.poor_scaled_jacobian != limit):
        from fea.mesh.quality import QualityThresholds, mesh_quality

        try:
            more = {} if limit is None else {"thresholds": QualityThresholds(poor_scaled_jacobian=limit)}
            quality = mesh_quality(mesh, threads=threads, **more)
        except FeaError as exc:
            return MeshEvidence(reason=f"the mesh quality could not be measured ({_why(exc)})")
    measure = quality.measures.get("scaled_jacobian_curved")
    if quality.n_tets == 0 or measure is None or measure.min is None:
        return MeshEvidence(reason="the mesh quality report holds no scaled Jacobian")
    other = [c.message.split(": elements ")[0] for c in quality.checks
             if c.name in OTHER_MESH_CHECKS and c.status == "warn"]
    summary = MeshQualitySummary(n_elements=quality.n_tets, min_quality=float(measure.min),
                                 quality_measure="minimum scaled Jacobian", n_inverted=int(quality.n_inverted),
                                 n_uncertain=int(quality.n_uncertain), n_poor=int(quality.n_poor),
                                 poor_below=float(quality.thresholds.poor_scaled_jacobian), other_problems=other)
    return MeshEvidence(summary=summary, details={"n_elements": quality.n_tets, "n_inverted": quality.n_inverted,
                                                  "n_uncertain": quality.n_uncertain, "n_poor": quality.n_poor,
                                                  "backend": quality.backend})


def _groups(n: int, pairs: np.ndarray) -> np.ndarray:
    """(n,) label of the connected group of each of ``n`` items that ``pairs`` (m, 2) join."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    link = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(link, directed=False)[1]


def _walls_from_both_sides(region: np.ndarray, x: np.ndarray, normal: np.ndarray, area: np.ndarray, tmap: Any,
                           d: GateDefaults) -> np.ndarray:
    """The triangles of a small region that are a real wall: its other side is in the region too, faces this one, reads
    the same thickness, and the patch is at least as large as the wall is thick, squared."""
    from scipy.spatial import cKDTree

    wall = np.asarray(tmap.triangle_thickness, dtype=np.float64)
    rows = np.flatnonzero(region)
    opposite = np.full((len(x), 3), np.nan)
    opposite[tmap.sample_triangle] = tmap.opposite
    rows = rows[np.isfinite(opposite[rows]).all(axis=1)]
    out = np.zeros(len(x), dtype=bool)
    if not len(rows):
        return out
    gap, nearest = cKDTree(x[rows].mean(axis=1)).query(opposite[rows])
    other = rows[nearest]
    edge = np.linalg.norm(x[other] - x[other][:, [1, 2, 0]], axis=2).max(axis=1)
    faces_it = np.einsum("ij,ij->i", normal[rows], normal[other]) < -math.cos(math.radians(d.thin_wall_facing_deg))
    good = (gap <= edge) & faces_it & (np.abs(wall[other] - wall[rows]) <= d.thin_wall_agreement * wall[rows])
    sure = np.zeros(len(x), dtype=bool)
    sure[rows[good]] = True
    label = _groups(len(x), tmap.adjacency[sure[tmap.adjacency].all(axis=1)])
    for one in np.unique(label[sure]):
        patch = sure & (label == one)
        if area[patch].sum() >= float(np.median(wall[patch])) ** 2:
            out |= patch
    return out


def wall_layers(nodes: np.ndarray, triangles: np.ndarray, volumes: np.ndarray, *, defaults: GateDefaults | None = None,
                device: str | int | None = None) -> WallLayers | None:
    """The wall of one closed surface with the fewest layers of elements through it; None when no wall was measured.

    ``triangles`` (n, 3) are the corner triangles of one body's whole surface, outward, and ``volumes`` (n,) the
    volumes of the tetrahedra behind them. Layers are the wall thickness (``fea.mesh.thickness.thickness_map``, one ray
    per triangle) over the height of the elements on it, 3 V / A. Three things keep one odd facet from speaking for the
    part, and a real thin wall in the count:

    * the height scatters from element to element, so it is averaged around each node, over one smooth patch of the
      surface (``wall_patch_turn_deg``);
    * the count is rounded to whole layers: in an irregular mesh two layers measure about 1.7 to 2.1, one about 1.0 to 1.2;
    * a number of layers counts from the first that more than ``thin_area_fraction`` of the surface has, or, below that
      share, a wall seen from both sides (a rib on a thick part). A tilted facet at the rim of a hole is neither.

    What is reported is the typical (median) triangle of that region. The check before a run asks the same question
    of a mesh; it can call this too: its ``thin`` is ``layers < min_elements_through_thickness``. FeaError from the
    thickness map (a surface that is not closed) passes through.
    """
    from fea.mesh.thickness import thickness_map

    d = _d(defaults)
    tris = np.ascontiguousarray(np.asarray(triangles)[:, :3], dtype=np.int64)
    tmap = thickness_map(nodes, tris, device=device)
    wall = np.asarray(tmap.triangle_thickness, dtype=np.float64)
    x = np.asarray(nodes, dtype=np.float64)[tris]
    cross = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    size = np.linalg.norm(cross, axis=1)
    area, normal = 0.5 * size, cross / np.maximum(size, np.finfo(float).tiny)[:, None]
    pairs = tmap.adjacency
    turn = np.einsum("ij,ij->i", normal[pairs[:, 0]], normal[pairs[:, 1]])
    patch = _groups(len(tris), pairs[turn > math.cos(math.radians(d.wall_patch_turn_deg))])
    _, corner = np.unique(patch[:, None].astype(np.int64) * len(nodes) + tris, return_inverse=True)
    corner = corner.reshape(-1)
    of_node = [np.bincount(corner, np.repeat(v, 3))[corner].reshape(-1, 3).sum(axis=1)
               for v in (3.0 * np.abs(np.asarray(volumes, dtype=np.float64)), area)]
    with np.errstate(divide="ignore", invalid="ignore"):
        height = of_node[0] / of_node[1]
        measured = wall / height
    known = np.isfinite(measured) & (measured > 0.0)
    if not known.any():
        return None
    whole = np.where(known, np.maximum(np.rint(np.where(known, measured, 1.0)), 1.0), np.inf)
    total = float(area[known].sum())
    for level in np.unique(whole[known]):  # the last level is the whole surface, so one is always found
        region = whole <= level
        if area[region].sum() <= d.thin_area_fraction * total:
            region = _walls_from_both_sides(region, x, normal, area, tmap, d)
            if not region.any():
                continue
        rows = np.flatnonzero(region)
        typical = int(rows[np.argsort(measured[rows], kind="stable")[len(rows) // 2]])
        return WallLayers(layers=float(level), measured=float(measured[typical]), thickness=float(wall[typical]),
                          element_height=float(height[typical]), triangle=typical, region=rows,
                          area_share=float(area[region].sum()) / total, device=str(tmap.device))
    return None


def _body_surfaces(mesh: Mesh) -> Iterable[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """(body, corner triangles, their tetrahedra, their CAD faces or 0) of the closed surface of every body.

    A side that two bodies share is on the surface of both; the mesh lists it once, so with several bodies each
    surface is taken from the body's own elements.
    """
    bodies = [int(b) for b in mesh.body_ids()]
    if len(bodies) == 1:
        yield bodies[0], mesh.tris[:, :3], mesh.tri_tet, mesh.tri_face
        return
    face_of = np.zeros((mesh.n_tets, 4), dtype=np.int64)
    face_of[mesh.tri_tet, mesh.tri_local] = mesh.tri_face
    for body in bodies:
        own = np.flatnonzero(mesh.tet_body == body)
        sides = mesh.tets[own][:, TET_FACES[:, :3]].reshape(-1, 3).astype(np.int64)
        key = np.sort(sides, axis=1)
        order = np.lexsort(key.T) if mesh.n_nodes >= 2**21 else np.argsort(  # one sort of a packed key: a second per million
            (key[:, 0] << 42) | (key[:, 1] << 21) | key[:, 2], kind="stable")
        same = (key[order][1:] == key[order][:-1]).all(axis=1)
        alone = np.sort(order[~(np.r_[False, same] | np.r_[same, False])])  # a side of one element only
        tet, local = own[alone // 4], alone % 4
        yield body, sides[alone], tet, face_of[tet, local]


def thickness_evidence(mesh: Mesh, *, device: str | int | None = None,
                       defaults: GateDefaults | None = None) -> ThicknessEvidence:
    """Fewest whole layers of elements through a wall of any body, by ``wall_layers``.

    On a layered mesh this is the number of layers; on a free tetrahedral mesh the thickness over the height of the
    elements, rounded (``measured`` is the number before that). ``device`` is passed to the thickness map ("numpy"
    keeps it off the GPU).
    """
    volume = np.abs(mesh.corner_volumes())
    worst: tuple[WallLayers, int, np.ndarray, np.ndarray] | None = None
    for body, tris, tet, faces in _body_surfaces(mesh):
        try:
            found = wall_layers(mesh.nodes, tris, volume[tet], defaults=defaults, device=device)
        except FeaError as exc:
            return ThicknessEvidence(reason=f"the wall thickness could not be measured ({_why(exc)})")
        if found is not None and (worst is None or (found.layers, found.measured) < (worst[0].layers, worst[0].measured)):
            worst = (found, body, tris, faces)
    if worst is None:
        return ThicknessEvidence(reason="the wall-thickness map found no valid wall")
    found, body, tris, faces = worst
    return ThicknessEvidence(elements_through=found.layers, measured=round(found.measured, THICKNESS_DECIMALS),
                             thickness=found.thickness, element_height=found.element_height,
                             point=tuple(mesh.nodes[tris[found.triangle]].mean(axis=0).tolist()),
                             face=int(faces[found.triangle]), body=body, area_share=found.area_share, device=found.device)


# --------------------------------------------------------------------------- where the stress is singular
def _suspect(mesh: Mesh, study: StudySpec, edges: Any, node: int, bits: int) -> tuple[str, str]:
    """(why, kind) for a node the singularity screen flagged: the rule's strongest reason, else a steep peak."""
    from fea.fem import error
    from fea.results import singular as rule

    if bits & (error.REASON_REENTRANT_EDGE | error.REASON_CANDIDATE):
        reasons = rule.singular_reasons(mesh, node, study, edges=edges)
        if reasons:
            return str(reasons[0]["name"]), str(reasons[0]["kind"])
        if bits & error.REASON_REENTRANT_EDGE:  # flagged by the screen's own edge test at another threshold
            return "sharp re-entrant edge", rule.GEOMETRY
    return _STEEP_TEXT, rule.POINT


def _non_finite(mesh: Mesh, name: str, values: np.ndarray) -> str:
    """Why a field cannot be read: how many of the nodes that elements use hold NaN or infinite values; else empty."""
    used = np.zeros(mesh.n_nodes, dtype=bool)
    used[mesh.tets] = True
    bad = used & ~np.isfinite(values.reshape(mesh.n_nodes, -1)).all(axis=1)
    if not bad.any():
        return ""
    return f"the {name} is not a finite number at {int(bad.sum())} of {int(used.sum())} nodes"


def _location(found: Mapping[str, Any]) -> dict[str, Any]:
    """The peak's place in the words the stress-peak gate prints: a face, or the edge or corner between faces."""
    faces = [int(f) for f in found.get("faces", [])]
    out: dict[str, Any] = {"node": int(found["node"]), "point": [float(c) for c in found["coordinates"]]}
    if len(faces) == 1:
        out["face"] = faces[0]
    elif len(faces) == 2:
        out["feature"] = f"edge between faces {faces[0]} and {faces[1]}"
    elif faces:
        out["feature"] = "corner of faces " + ", ".join(map(str, faces[:-1])) + f" and {faces[-1]}"
    return out


# --------------------------------------------------------------------------- peak stress
#: Linear solvers that stop at a tolerance.
ITERATIVE_SOLVERS = ("pcg_amg",)


def _iterative_residual(result: ResultSet) -> float:
    """The relative residual that an iterative solver, or the refinement of an FP32 factorization, stopped at; else 0.

    That of a direct solve says nothing of its error: 2e-5 was seen on a rubber strip whose stress agreed with CalculiX.
    """
    found = result.provenance
    iterated = found.linear_solver in ITERATIVE_SOLVERS or str(found.precision or "").startswith("fp32")
    return float(found.residual) if iterated and found.residual is not None and math.isfinite(found.residual) else 0.0


def _shape_energy(mesh: Mesh, materials: Mapping[int, Material], values: np.ndarray, own: np.ndarray | None = None) -> np.ndarray:
    """Per element (of ``own``, else all): the integral of the shape-changing part of ``s : C^-1 : s`` of the stress at the integration points."""
    from fea.core.results import von_mises
    from fea.fem.elemgeom import tet_jacobian_det
    from fea.fem.shape import tet_rule

    points, weights = tet_rule(values.shape[1])
    tets, body_of, values = (mesh.tets, mesh.tet_body, values) if own is None else (mesh.tets[own], mesh.tet_body[own], values[own])
    out = np.empty(len(tets))
    factor = np.zeros(int(mesh.tet_body.max()) + 1)
    for body in mesh.body_ids():
        m = materials[int(body)]
        factor[int(body)] = 2.0 * (1.0 + m.poisson_ratio) / (3.0 * m.youngs_modulus)
    for start in range(0, len(tets), ENERGY_BLOCK):
        sl = slice(start, start + ENERGY_BLOCK)
        wdet, _ = tet_jacobian_det(mesh.nodes, tets[sl], points, weights)
        out[sl] = factor[body_of[sl]] * np.einsum("eq,eq->e", wdet, von_mises(values[sl]) ** 2)
    return out


def _error_at_peak(mesh: Mesh, materials: Mapping[int, Material], stress: np.ndarray, node: int, peak: float, stress_ip: Any, estimate: Any,
                   around: np.ndarray, d: GateDefaults) -> tuple[float, float, float | None]:
    """The relative error in the elements at the peak, the same widened for a nearly incompressible material, and the pressure (Pa) there when the peak may be error alone beside it, else None.

    The estimated error is measured twice, against the whole stress and against its shape-changing part alone, which is all that a von Mises
    stress shows, and the larger counts: beside a large pressure the first says how good the pressure is. ``PRESSED`` widens it there. With no more
    pressure than a free surface holds (``SURFACE_PRESSURE``) the first stands alone, and in between the second comes in step by step.
    The widened value brings the second in and widens it whatever the pressure (``VOLUME_STIFF``).
    The peak may be error alone when it is below ``HIDDEN_STRESS`` of the pressure and the second is above ``estimator_max_reliable``.
    """
    pressure = abs(float(stress[node, :3].sum())) / 3.0
    err = float(np.sum(np.asarray(estimate.element_error)[around] ** 2))
    energy = float(np.sum(np.asarray(estimate.element_energy_norm)[around] ** 2))
    whole = math.sqrt(err / (err + energy)) if err + energy > 0.0 else 0.0
    if stress_ip is None or not peak > 0.0:
        return whole, whole, None
    own = float(_shape_energy(mesh, materials, np.asarray(stress_ip, dtype=np.float64), around).sum())
    shape = math.sqrt(err / (err + own)) if err + own > 0.0 else 0.0
    hidden = peak < HIDDEN_STRESS * pressure and float(estimate.relative_error) <= d.estimator_max_reliable < shape
    widen = 1.0 + (PRESSED_SAFETY - 1.0) * min(max((pressure / peak - 1.0) / (PRESSED - 1.0), 0.0), 1.0)
    share = min(max((pressure / peak - SURFACE_PRESSURE) / (1.0 - SURFACE_PRESSURE), 0.0), 1.0)
    nu = max(materials[int(body)].poisson_ratio for body in np.unique(mesh.tet_body[around]))
    low, high = (math.log(v) for v in VOLUME_STIFF)
    stiff = min(max((math.log(max(2.0 * (1.0 + nu) / (9.0 * (1.0 - 2.0 * nu)), 1e-3)) - low) / (high - low), 0.0), 1.0)

    def reading(widen: float, share: float) -> float:
        return min(widen * (whole + share * max(shape - whole, 0.0)), max(1.0, whole))

    wide = reading(max(widen, 1.0 + (PRESSED_SAFETY - 1.0) * stiff), max(share, min((PRESSED_SAFETY - 1.0) * stiff, 1.0)))
    return reading(widen, share), wide, pressure if hidden else None


def _moment_traction(mesh: Mesh, load: MomentLoad, at: np.ndarray) -> np.ndarray:
    """The traction (Pa) at the point ``at`` that a moment puts on its faces: ``w x (x - c)``, as ``fea.fem.loads.moment_vector`` spreads it."""
    from fea.fem.elemgeom import tri_geometry
    from fea.fem.shape import tri_rule_degree

    _, area, _, x = tri_geometry(mesh.nodes, mesh.tris[mesh.face_tris(sorted(int(i) for i in load.faces.ids))], *tri_rule_degree(6))
    centre = np.einsum("tq,tqi->i", area, x) / float(area.sum())
    second = np.einsum("tq,tqi,tqj->ij", area, x - centre, x - centre)
    return np.cross(np.linalg.solve(np.trace(second) * np.eye(3) - second, np.asarray(load.vector, dtype=np.float64)), at - centre)


def _missed_traction(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], step: ResultStep, stress: np.ndarray, node: int, around: np.ndarray,
                     ) -> float | None:
    """How far (Pa) the stress at a node misses the load on the faces it lies on; None where no such face tells it.

    A face with a support or a contact has a traction that nobody gave. Where two faces ask for tractions that no
    stress can give together (the edge of a pressed patch, or a shear that ends at an edge) the miss is no error of the mesh, and nor is it at a
    node that two bodies share, whose stress is a mean of two. Where it is the traction of a moment that does not fit (``w x r`` at the edge of a face that is
    not round), the other faces are read without it. Where the loads of the study and the reactions do not add up to nothing, other loads
    act than the study names, and it cannot say what is on a face either.
    """
    from fea.fem.elemgeom import tri_geometry
    from fea.fem.loads import face_area

    linear = (StudyType.STATIC, StudyType.THERMAL_STRESS, StudyType.BUCKLING, StudyType.NONLINEAR_STATIC)  # the others can hold loads in time
    if study.type not in linear or _not_small_static(study, step) or len(np.unique(mesh.tet_body[around])) > 1:
        return None
    rows = np.flatnonzero((mesh.tris == node).any(axis=1))
    outside = [int((np.isin(mesh.tets[around, :4], mesh.tris[row, :3]).sum(axis=1) == 3).sum()) == 1 for row in rows]
    rows = rows[np.array(outside, dtype=bool)]
    held = {int(i) for s in study.supports if hasattr(s, "faces") for i in s.faces.ids}
    held |= {int(i) for c in study.contacts for i in (*c.faces_a.ids, *c.faces_b.ids)}
    reaction = _node_field(mesh, step, "reaction_force", 3)
    if reaction is None:
        return None
    if np.any(reaction[node]) and not held & set(mesh.tri_face[rows].tolist()):
        return None  # an edge is held there
    corners = np.array([[0, 0], [1, 0], [0, 1], [0.5, 0], [0.5, 0.5], [0, 0.5]])  # the nodes of a triangle, in its own coordinates
    found, facets = [], [np.zeros((0, 3))]
    for face in np.unique(mesh.tri_face[rows]):
        loads = [x for x in study.loads if hasattr(x, "faces") and int(face) in x.faces.ids]
        if int(face) in held or any(not isinstance(x, (ForceLoad, MomentLoad, PressureLoad)) for x in loads):
            continue
        own = mesh.tris[rows[mesh.tri_face[rows] == face]]
        _, area, normals, _ = tri_geometry(mesh.nodes, own, corners, np.full(6, 1.0 / 12.0))
        at = own == node
        normal = (normals[at] * area.sum(axis=1)[:, None]).sum(axis=0)
        length = float(np.linalg.norm(normal))
        if not length > 0.0:
            continue
        normal = normal / length
        facets.append(normals[at])
        load = np.zeros(3)
        for x in loads:
            if isinstance(x, MomentLoad):
                load += _moment_traction(mesh, x, mesh.nodes[node])
            else:
                load += -float(x.magnitude) * normal if isinstance(x, PressureLoad) else np.asarray(x.vector, dtype=np.float64) / face_area(mesh, sorted(x.faces.ids))
        found.append((normal, float(step.value) * load, any(isinstance(x, MomentLoad) for x in loads)))
    if not found:
        return None
    acting = _mechanical_loads(mesh, study, materials, step)
    if float(np.linalg.norm((acting + reaction).sum(axis=0))) > 0.01 * float(np.linalg.norm(acting, axis=1).sum() + np.linalg.norm(reaction, axis=1).sum()):
        return None
    each = np.concatenate(facets)  # triangles meet at a small angle on a curved surface, whose true normal is between theirs
    turn = np.linalg.norm(each[:, None] - each[None], axis=2)
    off = 0.01 + 0.55 * float(turn[turn < 0.45].max())
    tensor = np.asarray(stress[node], dtype=np.float64)[[0, 3, 5, 3, 1, 4, 5, 4, 2]].reshape(3, 3)
    for told in (found, [x for x in found if not x[2]]):
        size = max((float(np.linalg.norm(t)) for _, t, _ in told), default=0.0)
        if told and not any(abs(float(m @ t) - float(n @ s)) > off * size or float(n @ m) > 0.9 and float(np.linalg.norm(t - s)) > 0.01 * size
                            for i, (n, t, _) in enumerate(told) for m, s, _ in told[:i]):
            return max(float(np.linalg.norm(tensor @ n - t)) for n, t, _ in told)
    return None


def _forces_known(mesh: Mesh, step: ResultStep, study: StudySpec) -> str | None:
    """Why the forces of an in-house static step cannot be balanced at the nodes; empty when they can. None: the step is not one of those.

    A linear step says how many points its stress has (``INTEGRATION_POINTS``) and a nonlinear one the limit of its iterations, which CalculiX
    results do not. A bond between shared nodes adds no force.
    """
    from fea.studies.inhouse import INTEGRATION_POINTS

    if study.type == StudyType.NONLINEAR_STATIC and step.kind == "increment" and "iteration_limit" in step.meta:
        return "the forces of a nonlinear step are not balanced here, and only the limit of its iteration says how far they may be off"
    if study.type not in (StudyType.STATIC, StudyType.THERMAL_STRESS, StudyType.BUCKLING) or step.kind != "static" or INTEGRATION_POINTS not in step.meta:
        return None
    if step.elem_fields.get("stress_ip") is None:
        return "the result holds no stress at the integration points"
    if study.supports and step.node_fields.get("reaction_force") is None:
        return "the result holds no reaction forces"
    if any(c.kind != "bonded" or not share_nodes(mesh, c) for c in study.contacts):
        return "the forces of its contacts are not in the result"
    return ""


def _left_by_the_solve(mesh: Mesh, materials: Mapping[int, Material], step: ResultStep, study: StudySpec, stress: np.ndarray, node: int, peak: float,
                    ) -> float | None:
    """``solve_error`` of a linear static step of the in-house solver; None where the loads and reactions of the result are not all the forces."""
    if _forces_known(mesh, step, study) != "":
        return None
    return solve_error(mesh, stress, np.asarray(step.elem_fields["stress_ip"], dtype=np.float64), node, peak, _mechanical_loads(mesh, study, materials, step),
                       _node_field(mesh, step, "reaction_force", 3), heated=_has_thermal_strain(study, step))


def zero_stress(mesh: Mesh, materials: Mapping[int, Material], stress: np.ndarray, measure: np.ndarray, stress_ip: Any,
                estimate: Any, around: np.ndarray, *, free: bool = False, defaults: GateDefaults | None = None) -> str:
    """Is the von Mises stress of a result zero to within its own error? "mesh", "rounding", or empty when it is not.

    A part under equal stress in all directions (held on every face and heated, or pressed from all sides) has none, and
    what a mesh of curved elements shows is error alone. "mesh" needs all of these:

    * the stress at the largest value is even: the strain that changes the shape there is below ``EVEN_STRESS`` of the one that
      changes the volume. That is the sign of such a part; the others only guard it. Strains are compared, not stresses, because
      a nearly incompressible material carries a high pressure beside any real stress;
    * the error estimate of the whole part is at most ``estimator_max_reliable``: above it, it stands for nothing;
    * the shape-changing part of the stress is no more than its error can be. If the true one is zero, its energy norm is at
      most the estimated error over ``estimator_effectivity[0]`` (the same reading as the stress band). The reverse does not hold:
      the norm of a real stress on a coarse mesh is within its error too, so this alone shows nothing;
    * the elements at the peak (``around``) agree: there the estimated error is above ``estimator_max_reliable``. A small place
      with a real stress would be lost in the whole part; a peak that is resolved any better is judged as a peak.

    "rounding": the true stress of the study is zero (``free``, from ``fea.studies.stress_error.free_of_stress``), or the largest value is below
    ``round_off_band`` of the largest stress component, the share below which no number is stated. A value is never called zero for being small.
    """
    d = _d(defaults)
    used = np.unique(mesh.tets)
    node = int(used[np.argmax(measure[used])])
    peak = float(measure[node])
    if free or peak <= d.round_off_band * float(np.abs(stress[used]).max()):
        return "rounding"
    if estimate is None or stress_ip is None or not float(estimate.relative_error) <= d.estimator_max_reliable:
        return ""
    nu = max(materials[int(body)].poisson_ratio for body in np.unique(mesh.tet_body[around]))
    # peak / 3G against pressure / K, with K / 3G = 2 (1 + nu) / (9 (1 - 2 nu))
    if peak * 2.0 * (1.0 + nu) > EVEN_STRESS * 9.0 * (1.0 - 2.0 * nu) * abs(float(stress[node, :3].sum())) / 3.0:
        return ""
    error_sq = np.asarray(estimate.element_error) ** 2
    if not float(error_sq.sum()) > 0.0:
        return ""
    shape_sq = _shape_energy(mesh, materials, np.asarray(stress_ip, dtype=np.float64))
    if float(shape_sq.sum()) * d.estimator_effectivity[0] ** 2 > float(error_sq.sum()):
        return ""
    err, own = float(error_sq[around].sum()), float(shape_sq[around].sum())
    return "mesh" if err > d.estimator_max_reliable**2 * (err + own) else ""


def peak_stress_evidence(mesh: Mesh, materials: Mapping[int, Material], step: ResultStep | None, study: StudySpec, *,
                         estimate: Any = None, make_estimate: bool = True, capped: bool = False,
                         defaults: GateDefaults | None = None) -> PeakStressEvidence:
    """The peak von Mises stress of a step, the error estimate at it, and the singularity screen's verdict.

    Stress is the step's own (nodal ``stress``, element ``stress_ip``); when the step lacks one and the run
    has no thermal strain it is recovered from the displacement. The error is the Zienkiewicz-Zhu estimate
    with patch recovery (``fea.fem.error.zz_estimate(..., stress_nodal=None)``; pass a ready ``estimate`` to
    save the work): for the whole model, and for the elements that share the peak node. With ``make_estimate``
    false none is made or used, and the record says that the study switched it off. The peak is a
    suspected singularity when it lies within two element rings of a node the screen flags
    (``fea.fem.error.singularity_suspects`` with the edges of ``fea.results.singular.singular_edges`` and
    ``steep_peak_growth``). A stress that holds NaN or infinite values at a node an element uses, or at an
    integration point, is not read: the record says why in ``unusable`` and its check fails.

    A step that is not a static one (the last time step of a quasi-static run) is screened only: the record is
    available when its peak is a suspected singularity, without an error estimate, and otherwise says that the result
    holds no static load step, as it does for no step at all. A mesh series must not give such a peak a band.
    ``capped`` says that the result's peak is capped by yielding (``capped_by_yield``): such a step then gives a record
    whether or not its peak is a suspect, because the card has to say that of the peak in every study type.

    A von Mises stress that is zero to within the error of the result (``zero_stress``) has no peak: where its largest value
    sits is chance, so the screen is not asked and the record says ``zero_within``. One that may be error alone beside a much
    larger pressure gets no band and says so (``hidden_by``), and so does one that may be the error of the solve (``unsolved``, above
    ``SOLVE_LIMIT``); below that, the error at the peak is at least the one that the solve left, and where that is the larger one the check names the solver.
    One that is no more than what rounding leaves of the heat stress (``lost_beside``), where the forces were not balanced, is neither: a warning.
    """
    from fea.fem import error, recovery
    from fea.results import singular as rule
    from fea.results.derive import von_mises
    from fea.results.query import extreme

    d = _d(defaults)
    if step is None:
        return PeakStressEvidence(reason=NO_STATIC_STEP)
    screen_only = step.kind not in STATIC_STEPS
    if screen_only:
        make_estimate, estimate = False, None
    thermal = _has_thermal_strain(study, step)
    try:
        u = _node_field(mesh, step, "displacement", 3)
        stress = _node_field(mesh, step, "stress", 6)
        if stress is None:
            if screen_only:
                return PeakStressEvidence(reason=NO_STATIC_STEP)
            if u is None or thermal:
                return PeakStressEvidence(reason="the result holds no stress")
            stress, _ = recovery.nodal_stress(mesh, dict(materials), u)
        broken = _non_finite(mesh, "stress", stress)
        if broken:
            if screen_only:
                return PeakStressEvidence(reason=NO_STATIC_STEP)
            return PeakStressEvidence(unusable=broken, details={"code": NON_FINITE_STRESS})
        measure = von_mises(stress)
        found = extreme(mesh, measure)
        node = int(found["node"])
        notes: dict[str, Any] = {"node": node, "point": found["coordinates"], "faces": found.get("faces", [])}

        stress_ip = step.elem_fields.get("stress_ip")
        why_none = NO_STATIC_STEP if screen_only else "" if make_estimate else ESTIMATE_OFF
        if not make_estimate:
            estimate = None
        elif estimate is None and stress_ip is None and u is not None and not thermal:
            _, stress_ip = recovery.strain_stress_ip(mesh, dict(materials), u)
        if make_estimate and estimate is None and stress_ip is not None:
            estimate = error.zz_estimate(mesh, dict(materials), np.asarray(stress_ip, dtype=np.float64))
        local = total = None
        around = np.flatnonzero((mesh.tets == node).any(axis=1))
        top = float(np.abs(stress[np.unique(mesh.tets)]).max())
        free = free_of_stress(mesh, study, materials, step)
        zero = zero_stress(mesh, materials, stress, measure, stress_ip, estimate, around, free=free, defaults=d)
        peak = float(found["value"])
        left = None if zero else _left_by_the_solve(mesh, materials, step, study, stress, node, peak)
        unsolved = left if left is not None and not left <= SOLVE_LIMIT else None
        if left is not None:
            notes["solve_error"] = left
        lost, loaded = None, False
        if not zero and left is None and thermal and not capped:  # where the forces were balanced they tell a small stress from an error
            held = heat_stress(mesh, study, materials, step, around)
            lost = held if peak <= d.round_off_band * held else None
            loaded = lost is not None and (bool(np.any(_mechanical_loads(mesh, study, materials, step))) or bool(acts_from_extra(study)))
        unchecked = "" if zero else _forces_known(mesh, step, study) or ""
        if unchecked:
            notes["solve_not_checked"] = unchecked
        hidden = of_mesh = by_energy = None
        if estimate is not None:
            energy, local, hidden = _error_at_peak(mesh, materials, stress, node, peak, stress_ip, estimate, around, d)
            hidden = None if zero else hidden
            missed = None if zero else _missed_traction(mesh, study, materials, step, stress, node, around)
            if missed is not None and peak > 0.0:
                notes["missed_traction"] = missed / peak
                local = max(local, min(TRACTION_SAFETY * missed / peak, 1.0))
            by_energy = energy if local > energy else None
            if left is not None and unsolved is None and left > local:
                of_mesh, local = local, left
            total = float(estimate.relative_error)
            notes["elements_at_peak"] = int(len(around))
        else:
            why_none = why_none or "the result holds no integration-point stress"
            notes["no_error_estimate"] = why_none

        edges = rule.singular_edges(mesh, study, sliding_safe_angle_deg=d.sliding_support_safe_angle_deg)
        rims = edges.node_codes(corners_only=True)
        suspects = error.singularity_suspects(
            mesh, stress, candidate_nodes=np.fromiter(rims, dtype=np.int64) if rims else None,
            growth=d.steep_peak_growth)
    except FeaError as exc:
        if screen_only:
            return PeakStressEvidence(reason=NO_STATIC_STEP)
        if getattr(exc, "code", "") == NON_FINITE_STRESS:  # raised by the error estimate or the screen
            return PeakStressEvidence(unusable=_why(exc), details={"code": NON_FINITE_STRESS})
        return PeakStressEvidence(reason=f"the stress could not be examined ({_why(exc)})")

    singular, kind, steep = "", "", False
    if suspects.peak_in_zone and len(suspects.nodes) and not zero and lost is None:
        gap = np.linalg.norm(mesh.nodes[suspects.nodes] - mesh.nodes[suspects.peak_node], axis=1)
        nearest = int(np.argmin(gap))
        near, bits = int(suspects.nodes[nearest]), int(suspects.reason[nearest])
        singular, kind = _suspect(mesh, study, edges, near, bits)
        if singular == _STEEP_TEXT and unsolved is not None:  # nothing in the shape or the loads says so: it is read from the stress that may be error
            singular, kind, steep = "", "", True  # so it is no finding, but the message says it: the estimate of the error is cautious
        growth = float(suspects.growth[nearest])
        notes.update(suspect_node=near, suspect_distance=float(gap[nearest]),
                     suspect_growth=growth if math.isfinite(growth) else None)
    if screen_only and not singular and not capped:
        return PeakStressEvidence(reason=NO_STATIC_STEP)
    notes.update(n_suspect_nodes=int(len(suspects.nodes)),
                 n_support_rim_nodes=sum(rule.KIND[code] == rule.SUPPORT for code in rims.values()),
                 steep_peak_growth=d.steep_peak_growth, sliding_support_safe_angle_deg=d.sliding_support_safe_angle_deg)
    if screen_only:
        notes["step"] = step.label or step.kind
    return PeakStressEvidence(peak=float(found["value"]), location=_location(found), error_at_peak=local, mesh_error_at_peak=of_mesh, energy_error_at_peak=by_energy,
                              solve_not_checked=unchecked,
                              no_displacement_band=STRESS_FREE_NO_DISPLACEMENT if free else UNSOLVED_NO_BAND if unsolved is not None else LOST_NO_BAND if lost is not None else "",
                              stress_free=free, unsolved=unsolved, steep=steep, lost_beside=lost, loaded=loaded,
                              relative_error=total, no_estimate=why_none, singular=singular, singular_kind=kind,
                              zero_within=zero, largest_component=top if zero else None, hidden_by=hidden, details=_plain(notes))


# --------------------------------------------------------------------------- heat balance
def thermal_balance_evidence(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material],
                             step: ResultStep | None) -> ThermalBalanceEvidence:
    """Heat through every thermal condition of the study at a steady step's temperatures, in W.

    Heat flows, fluxes, internal heat, convection and radiation are evaluated by ``fea.fem.thermal`` from
    the study and the temperature field. The heat through fixed temperatures is the result's
    ``reaction_heat``; when the result does not hold it, it is recomputed from the temperature field with
    the in-house heat matrices, and the record says so.
    """
    from fea.fem import thermal
    from fea.studies.inhouse import heat_round_off

    if step is None:
        return ThermalBalanceEvidence(reason="the result holds no steady temperature step")
    if not study.thermal:
        why = ("the temperatures come from another result, whose own card holds the heat balance"
               if study.temperature_from else "the study has no thermal conditions")
        return ThermalBalanceEvidence(reason=why)
    if study.environment is not None:
        return ThermalBalanceEvidence(reason="the film coefficients of a cooling study are set by the cooling engine, "
                                             "not by the study's thermal conditions")
    try:
        temperature = _node_field(mesh, step, "temperature", None)
        stored = _node_field(mesh, step, "reaction_heat", None)
        system = thermal.assemble_thermal(mesh, study, dict(materials), temperature=temperature)
        entries = [dict(e) for e in thermal.heat_balance(system, temperature).by_condition]
    except FeaError as exc:
        return ThermalBalanceEvidence(reason=f"the heat flows could not be evaluated ({_why(exc)})")
    fixed = [(e, term) for e, term in zip(entries, system.terms, strict=True) if term.kind == "fixed_temperature"]
    if stored is not None:
        for entry, term in fixed:
            entry["power"] = float(stored[term.nodes].sum())
    powers = [float(e["power"]) for e in entries]
    return ThermalBalanceEvidence(power_in=sum(p for p in powers if p > 0.0), power_out=-sum(p for p in powers if p < 0.0),
                                  recomputed=stored is None and bool(fixed), round_off=heat_round_off(system, temperature),
                                  by_condition=tuple(_plain(entries)))


def _source_signs(study: StudySpec) -> tuple[bool, bool]:
    """(some source can put heat in, some source can take heat out), over the load history of each."""
    from fea.fem.loads import find_amplitude

    heats, cools = False, False
    for condition in study.thermal:
        if not isinstance(condition, (HeatFlow, HeatFluxLoad, InternalHeat)):
            continue
        power = float(condition.flux if isinstance(condition, HeatFluxLoad) else condition.power)
        factors = [1.0] if condition.amplitude is None else [float(f) for _, f in find_amplitude(study, condition.amplitude).points]
        heats = heats or any(power * f > 0.0 for f in factors)
        cools = cools or any(power * f < 0.0 for f in factors)
    return heats, cools


def _faces_text(selector: Any) -> str:
    """The faces of a resolved selector in words: "face 3", "faces 1, 2"."""
    ids = sorted({int(i) for i in getattr(selector, "ids", None) or ()})
    if not ids:
        return "its faces"
    return f"face {ids[0]}" if len(ids) == 1 else "faces " + ", ".join(str(i) for i in ids[:4]) + (" ..." if len(ids) > 4 else "")


def _short_step(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material]) -> tuple[float, float, int, float] | None:
    """(critical step s, element depth m, CAD face, diffusivity m^2/s) of the deepest elements at a face that jumps at the start.

    A face jumps when the study holds it at a temperature other than the start temperature, puts a film or radiation
    with another surroundings temperature on it, or a heat flow or flux through it. The depth of an element at such
    a face is the height of its tetrahedron over the triangle on the face, and the critical step is
    ``depth^2 rho c / (6 k)`` with the material of its body. None when no face jumps or a material lacks a property.
    """
    start = float(study.thermal_options.initial_temperature)
    ids: set[int] = set()
    for condition in study.thermal:
        if isinstance(condition, FixedTemperature):
            jumps = condition.temperature != start
        elif isinstance(condition, (Convection, Radiation)):
            jumps = condition.ambient_temperature != start
        elif isinstance(condition, (HeatFlow, HeatFluxLoad)):
            jumps = (condition.flux if isinstance(condition, HeatFluxLoad) else condition.power) != 0.0
        else:
            jumps = False
        if jumps and getattr(condition.faces, "by", None) == "id":
            ids.update(int(i) for i in condition.faces.ids)
    if not ids:
        return None
    tris = np.flatnonzero(np.isin(mesh.tri_face, sorted(ids)))
    if not tris.size:
        return None
    tets = mesh.tri_tet[tris]
    area, _ = mesh.tri_areas_normals(tris)
    depth = 3.0 * np.abs(mesh.corner_volumes()[tets]) / np.where(area > 0.0, area, np.inf)
    diffusivity = np.zeros(len(tets))
    for body in np.unique(mesh.tet_body[tets]):
        material = materials.get(int(body))
        k, c, rho = (getattr(material, name, None) for name in ("conductivity", "specific_heat", "density"))
        if not all(isinstance(v, (int, float)) and v > 0.0 for v in (k, c, rho)):
            return None
        diffusivity[mesh.tet_body[tets] == body] = float(k) / (float(rho) * float(c))
    critical = depth**2 / (6.0 * diffusivity)
    worst = int(np.argmax(critical))
    return float(critical[worst]), float(depth[worst]), int(mesh.tri_face[tris[worst]]), float(diffusivity[worst])


def temperature_range_evidence(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material],
                               result: ResultSet) -> TemperatureRangeEvidence | None:
    """The lowest and highest temperature of a transient heat run, and the range that the study allows them.

    None for a study that is no transient heat run of its own conditions. The range is that of the start temperature
    and of every fixed, film and surroundings temperature of the study: a source that puts heat in opens it upward,
    one that takes heat out downward (over its whole load history). The extremes are taken over every stored step in
    time. With them comes what the warning needs to name its cause: the time step of the run and the shortest step
    that the elements at the driven faces can follow (``_short_step``).
    """
    if not study.thermal_options.transient or not study.thermal or study.environment is not None or study.temperature_from:
        return None
    steps = [s for s in result.steps if s.kind in TIME_STEPS and "temperature" in s.node_fields]
    if not steps:
        return None
    used = np.zeros(mesh.n_nodes, dtype=bool)
    used[mesh.tets] = True
    nodes = np.flatnonzero(used)
    low: tuple[float, str] | None = None
    high: tuple[float, str] | None = None
    try:
        for step in steps:
            values = _node_field(mesh, step, "temperature", None)[nodes]
            if not np.isfinite(values).all():
                return TemperatureRangeEvidence(reason="a temperature field holds values that are not finite")
            a, b = int(np.argmin(values)), int(np.argmax(values))
            if low is None or values[a] < low[0]:
                low = (float(values[a]), f"{step.label or f'step {step.index}'}, node {int(nodes[a])}")
            if high is None or values[b] > high[0]:
                high = (float(values[b]), f"{step.label or f'step {step.index}'}, node {int(nodes[b])}")
        heats, cools = _source_signs(study)
        short = _short_step(mesh, study, materials)
    except FeaError as exc:
        return TemperatureRangeEvidence(reason=_why(exc))
    start = float(study.thermal_options.initial_temperature)
    bounds = [(start, "the start temperature")]
    for condition in study.thermal:
        if isinstance(condition, FixedTemperature):
            bounds.append((float(condition.temperature), f"the temperature that {_faces_text(condition.faces)} is held at"))
        elif isinstance(condition, Convection):
            bounds.append((float(condition.ambient_temperature), f"the ambient temperature of the film on {_faces_text(condition.faces)}"))
        elif isinstance(condition, Radiation):
            bounds.append((float(condition.ambient_temperature), f"the surroundings that {_faces_text(condition.faces)} radiates to"))
    floor, ceiling = min(bounds, key=lambda b: b[0]), max(bounds, key=lambda b: b[0])
    step_size = _number(result.summary.get("time_step")) or _number(steps[-1].meta.get("time_step"))
    critical, depth, face, diffusivity = short if short is not None else (None, None, None, None)
    return TemperatureRangeEvidence(
        lowest=low[0], highest=high[0], lowest_at=low[1], highest_at=high[1],
        low_limit=None if cools else floor[0], high_limit=None if heats else ceiling[0],
        low_from="" if cools else floor[1], high_from="" if heats else ceiling[1],
        time_step=step_size, critical_step=critical, element_size=depth, where="" if face is None else f"face {face}",
        smaller_size=None if step_size is None or diffusivity is None else math.sqrt(6.0 * diffusivity * step_size))


# --------------------------------------------------------------------------- one mesh: frequency, buckling, heat
#: The quantity that stands for the modes above the lowest, by the quantity of the lowest.
HIGHER = {"frequency": HIGHER_FREQUENCIES, "buckling_factor": HIGHER_BUCKLING_FACTORS}
#: The error of the higher modes is estimated up to this many elements times modes: each mode costs about as much as the
#: estimate of a static run. Above it the card says so and gives them no band.
HIGHER_MODES_WORK = 3_000_000
#: A mode of a result that does not say which modes are rigid counts as one below this share of the highest frequency: the
#: rounding error that stands in place of zero is about 1e-6 of an elastic frequency, and the modes one asks for span less.
RIGID_SHARE = 1e-4
#: Modes whose stress is recovered in one go: they share the fit of the patches.
MODES_AT_ONCE = 4


def _modes(result: ResultSet, kind: str) -> list[ResultStep]:
    """The elastic modes by frequency, or the buckling modes for the load as given by factor, lowest first.

    A rigid-body motion is no elastic mode. The in-house runner marks each mode (``meta["rigid"]``); CalculiX does not, and
    there one is told by its frequency (``RIGID_SHARE``).
    """
    found = sorted((s for s in result.steps if s.kind == kind and s.value is not None and math.isfinite(s.value) and s.value > 0
                    and not s.meta.get("rigid") and not s.meta.get("reversed_load")), key=lambda s: s.value)
    if kind == "mode" and found:
        least = RIGID_SHARE * float(found[-1].value)
        found = [s for s in found if "rigid" in s.meta or s.value > least]
    return found


def _mode_names(result: ResultSet, kind: str, modes: Sequence[ResultStep]) -> list[str]:
    """What to call each of these modes: by its place among all the modes of the result, as every list of them counts."""
    place = {id(s): i for i, s in enumerate((s for s in result.steps if s.kind == kind), start=1)}
    return [f"mode {place[id(s)]}" for s in modes]


def _lowest_mode(result: ResultSet, kind: str) -> ResultStep | None:
    """The elastic mode with the lowest frequency, or the buckling mode with the lowest factor for the load as given."""
    return next(iter(_modes(result, kind)), None)


def _mode_estimates(mesh: Mesh, materials: dict[int, Material], shapes: Sequence[np.ndarray]) -> list[float | None]:
    """The square of the relative Zienkiewicz-Zhu error norm of each mode shape's stress; None for a shape without strain."""
    from fea.fem.error import zz_estimate
    from fea.fem.recovery import patch_recover, strain_stress_ip

    out: list[float | None] = []
    for start in range(0, len(shapes), MODES_AT_ONCE):
        some_shapes = shapes[start:start + MODES_AT_ONCE]
        stress = [np.concatenate(_by_blocks(mesh, lambda some, _, u=u: strain_stress_ip(some, materials, u)[1])) for u in some_shapes]
        nodal = patch_recover(mesh, np.concatenate(stress, axis=2))
        for i, own in enumerate(stress):
            values = nodal.values[:, 6 * i:6 * i + 6]
            found = _by_blocks(mesh, lambda some, part, own=own, nodal=dataclasses.replace(nodal, values=values): zz_estimate(
                some, materials, own[part], dataclasses.replace(nodal, tet_slots=nodal.tet_slots[part])))
            error, energy = (sum(getattr(f, name) ** 2 for f in found) for name in ("error_norm", "energy_norm"))
            out.append(error / energy if energy > 0.0 else None)
    return out


def mode_error_evidence(mesh: Mesh, materials: Mapping[int, Material], result: ResultSet, study_type: str,
                        elements_through: float | None, *, defaults: GateDefaults | None = None) -> ModeErrorEvidence:
    """Estimated relative error of the frequencies (modal) or buckling factors (buckling) of the result.

    With r the Zienkiewicz-Zhu error norm of the stress of the mode shape over its energy norm, the eigenvalue
    (the square of the frequency, or the factor) is too high by about ``r**2``. The lowest mode is the number that is
    read and always gets its own estimate; the others get theirs up to ``HIGHER_MODES_WORK``. With too few elements
    through the thinnest wall the band is refused whatever the estimate, so none is worked out.
    """
    modal = study_type == StudyType.MODAL.value
    quantity, kind, share = ("frequency", "mode", 0.5) if modal else ("buckling_factor", "buckling_mode", 1.0)
    modes = _modes(result, kind)
    if not modes:
        what = "elastic mode" if modal else "buckling mode for the load as given"
        return ModeErrorEvidence(quantity=quantity, reason=f"the result holds no {what}")
    try:
        shape = _node_field(mesh, modes[0], "displacement", 3)
        if shape is None:
            return ModeErrorEvidence(quantity=quantity, reason="the result does not hold the mode shape")
        higher = [{"name": name, "value": float(s.value), "estimate": None}
                  for name, s in zip(_mode_names(result, kind, modes[1:]), modes[1:], strict=True)]
        common = {"quantity": quantity, "value": float(modes[0].value), "elements_through": elements_through}
        if elements_through is None or elements_through < _d(defaults).mode_min_through_thickness:
            return ModeErrorEvidence(**common, higher=tuple(higher))
        lowest = _mode_estimates(mesh, dict(materials), [shape])[0]
    except FeaError as exc:
        return ModeErrorEvidence(quantity=quantity, reason=_why(exc))
    if lowest is None:
        return ModeErrorEvidence(quantity=quantity, reason="the mode shape holds no strain")
    common["estimate"] = share * lowest
    if not higher:
        return ModeErrorEvidence(**common)
    if len(higher) * mesh.n_tets > HIGHER_MODES_WORK:
        return ModeErrorEvidence(**common, higher=tuple(higher), higher_reason=(
            f"it is made up to {HIGHER_MODES_WORK:,} elements times modes, and here are {mesh.n_tets:,} elements and {len(higher)} higher modes"))
    try:  # the lowest mode has its estimate: nothing here may lose it
        shapes = [_node_field(mesh, s, "displacement", 3) for s in modes[1:]]
        if any(u is None for u in shapes):
            return ModeErrorEvidence(**common, higher=tuple(higher), higher_reason="the result does not hold every mode shape")
        found = _mode_estimates(mesh, dict(materials), shapes)
    except FeaError as exc:
        return ModeErrorEvidence(**common, higher=tuple(higher), higher_reason=_why(exc))
    if any(x is None for x in found):
        return ModeErrorEvidence(**common, higher=tuple(higher), higher_reason="a mode shape holds no strain")
    return ModeErrorEvidence(**common, higher=tuple({**m, "estimate": share * x} for m, x in zip(higher, found, strict=True)))


def temperature_error_evidence(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material],
                               step: ResultStep | None, *, defaults: GateDefaults | None = None) -> TemperatureErrorEvidence:
    """Zienkiewicz-Zhu estimate of the heat flux of a steady temperature field, and the field's range.

    The recovered flux is fitted by patches inside each body (``fea.fem.recovery.patch_recover``), so the jump of
    the flux at a material interface is not counted as error. Transient runs get none: their time steps add an
    error that the mesh does not show. ``prescribed`` is set when the highest temperature is that of a face the study
    holds at a temperature.
    """
    from fea.fem.elemgeom import tet_jacobian_det
    from fea.fem.error import ZZ_RULE_DEGREE
    from fea.fem.recovery import element_property, linear_fit_matrix, patch_recover
    from fea.fem.shape import tet10_shape, tet_rule_degree
    from fea.fem.thermal import heat_flux_ip

    if study.thermal_options.transient:
        return TemperatureErrorEvidence(reason="the run is transient, and its time steps add an error that one mesh "
                                               "does not show")
    if step is None:
        return TemperatureErrorEvidence(reason="the result holds no steady temperature step")
    if study.temperature_from:
        return TemperatureErrorEvidence(reason="the temperatures come from another result, whose own card holds "
                                               "their band")
    try:
        temperature = _node_field(mesh, step, "temperature", None)
        used = np.zeros(mesh.n_nodes, dtype=bool)
        used[mesh.tets] = True
        if not np.isfinite(temperature[used]).all():
            return TemperatureErrorEvidence(reason="the temperature field holds values that are not finite")
        filled = np.where(used, temperature, 0.0)
        flux = np.concatenate(_by_blocks(mesh, lambda some, _: heat_flux_ip(some, dict(materials), filled)))
        nodal = patch_recover(mesh, flux)
        resistivity = 1.0 / element_property(mesh, dict(materials), "conductivity")
    except FeaError as exc:
        return TemperatureErrorEvidence(reason=_why(exc))
    points, weights = tet_rule_degree(ZZ_RULE_DEGREE)
    fit, shape = linear_fit_matrix(flux.shape[1], points), tet10_shape(points)

    def integrals(some: Mesh, part: slice) -> tuple[float, float]:
        wdet, _ = tet_jacobian_det(mesh.nodes, some.tets, points, weights)
        weight = wdet * resistivity[part, None]
        raw = np.einsum("zn,enk->ezk", fit, flux[part], optimize=True)
        gap = np.einsum("za,eak->ezk", shape, nodal.values[nodal.tet_slots[part]], optimize=True) - raw
        return (float(np.einsum("eq,eqk,eqk->", weight, gap, gap, optimize=True)),
                float(np.einsum("eq,eqk,eqk->", weight, raw, raw, optimize=True)))

    parts = _by_blocks(mesh, integrals)
    error, energy = (sum(p[i] for p in parts) for i in (0, 1))
    total = error + energy
    history = step.meta.get("film_history") or [0.0]
    lowest, highest = float(temperature[used].min()), float(temperature[used].max())
    held = np.zeros(mesh.n_nodes, dtype=bool)
    for condition in study.thermal:
        if isinstance(condition, FixedTemperature):
            held[mesh.face_nodes(condition.faces.ids)] = True
    # a free node that reads a hair above a prescribed face (within the floor of the band) is that face's temperature
    slack = _d(defaults).temperature_error_floor * (highest - lowest)
    prescribed = bool((held & used).any()) and float(temperature[held & used].max()) >= highest - slack
    return TemperatureErrorEvidence(relative_error=math.sqrt(error / total) if total > 0.0 else 0.0, unsettled=float(history[-1]),
                                    lowest=lowest, highest=highest, prescribed=prescribed)


# --------------------------------------------------------------------------- buckling: yielding, and where a mode sits
def von_mises_by_body(mesh: Mesh, stress: np.ndarray, *, defaults: GateDefaults | None = None) -> list[dict[str, Any]]:
    """The von Mises stress of every body from a nodal stress (n_nodes, 6): the peak, and what part of the volume exceeds.

    One JSON-safe row per body: ``body``, ``peak`` (Pa) at ``node``, ``point`` (m), and ``exceeded`` (Pa), the stress that
    ``volume_share`` of the body's volume exceeds (an element counts with the mean of its corners). ``peak`` and
    ``exceeded`` are None where the stress is not finite.
    """
    from fea.results.derive import von_mises

    share = _d(defaults).yield_volume_share
    vm = np.asarray(von_mises(np.asarray(stress, dtype=np.float64)), dtype=np.float64)
    corners, volume = mesh.tets[:, :4], np.abs(mesh.corner_volumes())
    mean = vm[corners].mean(axis=1)
    out = []
    for body in mesh.body_ids():
        own = mesh.tet_body == body
        nodes = np.unique(mesh.tets[own])
        row: dict[str, Any] = {"body": int(body), "peak": None, "exceeded": None, "volume_share": share}
        if np.isfinite(vm[nodes]).all():
            node = int(nodes[np.argmax(vm[nodes])])
            order = np.argsort(-mean[own], kind="stable")
            above = np.cumsum(volume[own][order])
            at = int(np.searchsorted(above, share * above[-1]))
            row.update(peak=float(vm[node]), node=node, point=mesh.nodes[node].tolist(),
                       exceeded=float(mean[own][order[min(at, len(order) - 1)]]))
        out.append(row)
    return out


def critical_load(study: StudySpec, factor: float | None) -> dict[str, Any] | None:
    """The loads of a study at a buckling factor, from ``fea.results.loads.critical_load``; None without a factor or a load."""
    from fea.results.loads import critical_load as at_factor

    return None if factor is None else at_factor(study.model_dump(mode="json"), factor)


def buckling_yield_evidence(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], result: ResultSet, *,
                            defaults: GateDefaults | None = None) -> BucklingYieldEvidence:
    """Compare the lowest buckling factor with the factors on the loads at which the material yields.

    The stress before buckling grows in proportion to the loads, so a body yields first at its yield strength over
    its largest von Mises stress, and over a good part of its volume at the yield strength over the stress that
    ``yield_volume_share`` of the volume exceeds. The stress is that of the result's static step (CalculiX keeps
    one), else the figures the in-house runner leaves in ``summary["prestress"]``.
    """
    from fea.results import singular as rule
    from fea.studies.preflight import material_yield

    lowest = _lowest_mode(result, "buckling_mode")
    factor = None if lowest is None else float(lowest.value)
    load = critical_load(study, factor)
    rows = load["loads"] if load else []
    common: dict[str, Any] = {"factor": factor, "critical": load["short"] if len(rows) == 1 else "; ".join(r["critical"] for r in rows) if len(rows) <= 3 else ""}
    step = last_step(result, STATIC_STEPS, holding="stress")
    try:
        stress = None if step is None else _node_field(mesh, step, "stress", 6)
    except FeaError as exc:
        return BucklingYieldEvidence(**common, reason=_why(exc))
    rows = (von_mises_by_body(mesh, stress, defaults=defaults) if stress is not None
            else ((result.summary or {}).get("prestress") or {}).get("von_mises_by_body"))
    if not rows:
        return BucklingYieldEvidence(**common, reason="the result does not hold the stress before buckling")
    if any(row.get("peak") is None for row in rows):
        return BucklingYieldEvidence(**common, reason="the stress before buckling is not a finite number everywhere")
    details = {"critical_load": load, "von_mises_by_body": rows}
    missing, found = [], []
    for row in rows:
        material = materials[int(row["body"])]
        strength = material_yield(material)
        if strength is None:
            missing.append(material.name)
        elif row["peak"] > 0.0:
            found.append((strength / row["peak"], strength / row["exceeded"] if row["exceeded"] > 0.0 else math.inf, strength, row, material))
    lacking = tuple(dict.fromkeys(missing))
    if not found:
        return BucklingYieldEvidence(**common, no_strength=lacking, details=details,
                                     reason="" if lacking else "the loads as given cause no stress before buckling")
    first, _, strength, row, material = min(found, key=lambda f: f[0])
    spread = min(f[1] for f in found)
    where = f" of body {row['body']} ({material.name})" if len(rows) > 1 else ""
    if row.get("point"):
        where += " at (" + ", ".join(f"{1e3 * float(c):.4g}" for c in row["point"]) + ") mm"
        reasons = rule.singular_reasons(mesh, int(row["node"]), study, sliding_safe_angle_deg=_d(defaults).sliding_support_safe_angle_deg)
        if reasons:  # said here because this factor falls with the mesh; the one for the volume does not
            where += f" (the {reasons[0]['name']}, where it grows as the mesh is refined)"
            details["peak_singular"] = reasons[0]["code"]
    return BucklingYieldEvidence(**common, first_yield=first, volume_yield=spread if math.isfinite(spread) else None,
                                 peak=float(row["peak"]), strength=float(strength), where=where, no_strength=lacking, details=details)


def linear_yield_evidence(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], step: ResultStep | None, *,
                          defaults: GateDefaults | None = None) -> LinearYieldEvidence | None:
    """The bodies of an elastic study whose largest von Mises stress is above their yield strength; None when there is none.

    Elastic are the static and thermal stress studies, and a nonlinear one with its plasticity switched off. The stress is the
    nodal one of the step, body by body (``von_mises_by_body``). A stress that is not finite, or not there, is a matter of the
    peak-stress check, and a material without a yield strength has nothing to compare with.
    """
    from fea.results import singular as rule
    from fea.results.derive import von_mises
    from fea.studies.preflight import material_yield

    elastic = study.type in (StudyType.STATIC, StudyType.THERMAL_STRESS) or (
        study.type in (StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC) and not study.nonlinear.plasticity)
    strengths = {int(b): s for b in mesh.body_ids() if (m := materials.get(int(b))) is not None and (s := material_yield(m)) is not None}
    if not elastic or step is None or step.kind not in STATIC_STEPS or not strengths:
        return None
    try:
        stress = _node_field(mesh, step, "stress", 6)
    except FeaError:
        return None  # the peak-stress check says so
    if stress is None or not np.isfinite(stress).all() or not float(von_mises(stress).max(initial=0.0)) > min(strengths.values()):
        return None
    rows = [row for row in von_mises_by_body(mesh, stress, defaults=defaults) if row["body"] in strengths and row["peak"] is not None]
    past = sorted((r for r in rows if r["peak"] > strengths[r["body"]]), key=lambda r: strengths[r["body"]] / r["peak"])
    if not past:
        return None
    first, several = past[0], len(mesh.body_ids()) > 1
    strength, details = strengths[first["body"]], {"von_mises_by_body": past}
    where = f" of body {first['body']} ({materials[first['body']].name})" if several else f" of {materials[first['body']].name}"
    where += " at (" + ", ".join(f"{1e3 * float(c):.4g}" for c in first["point"]) + ") mm"
    reasons = rule.singular_reasons(mesh, int(first["node"]), study, sliding_safe_angle_deg=_d(defaults).sliding_support_safe_angle_deg)
    if reasons:
        where += f" (the {reasons[0]['name']}, where it grows as the mesh is refined)"
        details["peak_singular"] = reasons[0]["code"]
    return LinearYieldEvidence(peak=float(first["peak"]), strength=float(strength), where=where, spreads=first["exceeded"] > strength,
                               others=tuple(f"body {r['body']} ({r['peak'] / strengths[r['body']]:.3g} times)" for r in past[1:]), details=details)


def buckling_place_evidence(mesh: Mesh, study: StudySpec, result: ResultSet, *,
                            defaults: GateDefaults | None = None) -> BucklingPlaceEvidence:
    """Which buckling modes sit at a support edge or a sharp inside edge and move next to nothing else.

    A mode counts when its largest motion is within ``mode_edge_elements`` element sizes of an edge that
    ``fea.results.singular`` names (the edge of a load is left out: a part may well buckle under its load) and less than
    ``mode_local_volume`` of the volume moves more than half as far. The second test keeps a true mode of a short or
    coarsely meshed part, whose free end is only a few elements from its support, out of it.
    """
    from scipy.spatial import cKDTree

    from fea.results import singular as rule

    d = _d(defaults)
    modes = [s for s in result.steps if s.kind == "buckling_mode" and s.value is not None and math.isfinite(s.value)]
    if not modes:
        return BucklingPlaceEvidence(reason="the result holds no buckling mode")
    codes = {node: code for node, code in rule.singular_edges(mesh, study, sliding_safe_angle_deg=d.sliding_support_safe_angle_deg)
             .node_codes().items() if code != rule.LOAD_EDGE}
    at_edge = np.fromiter(codes, dtype=np.int64, count=len(codes))
    tree = cKDTree(mesh.nodes[at_edge]) if len(at_edge) else None
    volume, corners = np.abs(mesh.corner_volumes()), mesh.tets[:, :4]
    best = _lowest_mode(result, "buckling_mode")
    rows, lowest, count = [], None, {False: 0, True: 0}
    for step in modes:
        reversed_load = bool(step.meta.get("reversed_load"))
        count[reversed_load] += 1
        name = f"{count[reversed_load]}{' of the reversed load' if reversed_load else ''}"
        if step is best:
            lowest = name
        try:
            shape = _node_field(mesh, step, "displacement", 3)
        except FeaError as exc:
            return BucklingPlaceEvidence(reason=_why(exc))
        if shape is None:
            return BucklingPlaceEvidence(reason="the result does not hold the mode shapes")
        size = np.nan_to_num(np.linalg.norm(shape, axis=1))
        node = int(np.argmax(size))
        row: dict[str, Any] = {"mode": name, "factor": float(step.value), "node": node, "point": mesh.nodes[node].tolist(),
                               "moving_volume": float(volume[size[corners].mean(axis=1) > 0.5 * size[node]].sum() / volume.sum())}
        if tree is not None and size[node] > 0.0:
            x = mesh.nodes[corners[(mesh.tets == node).any(axis=1)]]
            element = float(np.mean([np.linalg.norm(x[:, a] - x[:, b], axis=1) for a in range(4) for b in range(a)]))
            gap, nearest = tree.query(mesh.nodes[node])
            edge = int(at_edge[int(nearest)])
            row.update(distance=float(gap), elements=float(gap) / element, edge_code=codes[edge], edge_node=edge,
                       wrinkle=bool(gap <= d.mode_edge_elements * element and row["moving_volume"] < d.mode_local_volume))
            if row["wrinkle"]:
                edges = rule.singular_reasons(mesh, edge, study, sliding_safe_angle_deg=d.sliding_support_safe_angle_deg)
                row["edge"] = edges[0]["name"] if edges else "edge of a support"
        rows.append(row)
    return BucklingPlaceEvidence(wrinkles=tuple(row for row in rows if row.get("wrinkle")), lowest=lowest, modes=tuple(rows))


# --------------------------------------------------------------------------- what the study rests on without saying it
def _estimate_off(study: StudySpec) -> bool:
    """The study switched the stress error estimate off (``solver.extra["error_estimate"]``)."""
    from fea.studies.inhouse import ERROR_ESTIMATE

    return not study.solver.extra.get("error_estimate", ERROR_ESTIMATE)


#: Study types whose stress error estimate ``solver.extra["error_estimate"]`` switches (see ``fea.studies.extras``).
ESTIMATE_SWITCHED = (StudyType.STATIC, StudyType.THERMAL_STRESS)


def _touching_bodies(mesh: Mesh) -> list[tuple[int, int]]:
    """Pairs of bodies that share nodes, by body id."""
    ids = mesh.body_ids()
    if len(ids) < 2:
        return []
    top = int(ids.max()) + 1
    key = np.unique(mesh.tets[:, :4].astype(np.int64).ravel() * top + np.repeat(mesh.tet_body.astype(np.int64), 4))
    node, body = key // top, key % top  # sorted by node, then by body
    pairs: set[tuple[int, int]] = set()
    for step in range(1, len(ids)):
        same = node[step:] == node[:-step]
        if not same.any():
            break
        both = np.unique(np.column_stack([body[:-step][same], body[step:][same]]), axis=0)
        pairs |= {(int(a), int(b)) for a, b in both}
    return sorted(pairs)


def _without_contact(mesh: Mesh, study: StudySpec, pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The pairs that no contact of the study speaks of.

    Where two bodies share their nodes the mesh lists the common side under one of the two faces only, so a contact
    whose other face has no triangle is taken to speak of every pair its body is in.
    """
    out = list(pairs)
    for contact in study.contacts:
        sides = [set(mesh.tet_body[mesh.tri_tet[np.isin(mesh.tri_face, getattr(faces, "ids", []))]].tolist())
                 for faces in (contact.faces_a, contact.faces_b)]
        named = sides[0] | sides[1]
        out = [p for p in out if not (set(p) <= named or (not all(sides) and named & set(p)))]
    return out


def _pairs_text(pairs: list[tuple[int, int]], most: int = 4) -> str:
    text = [f"{a} and {b}" for a, b in pairs[:most]]
    more = f" and {len(pairs) - most} more pairs" if len(pairs) > most else ""
    return "Bodies " + ", ".join(text) + more


def setup_notes(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material]) -> list[Check]:
    """One plain line for each silent default that can decide the answer; none when it does not apply.

    Touching bodies without a contact are glued together, a study with thermal strain in several materials measures it
    from one stress-free temperature, and an ``error_estimate`` switch in a study that does not have one does nothing.
    """
    kind, out = StudyType(study.type), []
    heat = kind in (StudyType.THERMAL, StudyType.ELECTRONICS_COOLING)
    pairs = _without_contact(mesh, study, _touching_bodies(mesh))
    if pairs:
        glued = ("so they are bonded (the default): glued over the whole face they share, without slip or gap. A bolted, clamped or "
                 "loose joint gives more than that: the real parts can move more, and vibrate or buckle lower, than this result says.")
        open_ = ("so heat passes between them without any resistance (the default). A dry or screwed joint resists, and the hot side "
                 "then runs hotter than this result says.")
        text = open_ if heat else glued
        if kind is StudyType.THERMAL_STRESS and study.thermal:
            text += " Heat also passes between them without any resistance."
        out.append(Check(name="touching_bodies", status="info", kind="note", details={"pairs": [list(p) for p in pairs]},
                         message=f"{_pairs_text(pairs)} touch and the study gives no contact for them, {text}"))
    strained = not heat and kind is not StudyType.MODAL and (
        kind is StudyType.THERMAL_STRESS or any(isinstance(x, (TemperatureChange, *TEMPERATURE_FIELD_LOADS)) for x in study.loads))
    names = sorted({m.name for m in materials.values()})
    if strained and len(names) > 1:
        at = float(study.reference_temperature)
        default = " (the default)" if at == StudySpec.model_fields["reference_temperature"].default else ""
        out.append(Check(name="stress_free_temperature", status="info", kind="note",
                         details={"reference_temperature": at, "materials": names},
                         message=f"{'Both' if len(names) == 2 else f'All {len(names)}'} materials are taken as free of stress at {at - 273.15:.4g} degC{default}, and thermal strain is "
                                 "measured from there. Parts that were soldered, cast, welded or assembled hot are free of stress near "
                                 "that temperature instead: set the study's reference_temperature to it, or the stress between the parts "
                                 "can be far off."))
    if kind not in ESTIMATE_SWITCHED and _estimate_off(study):
        out.append(Check(name="setting_not_used", status="info", kind="note",
                         message="solver.extra error_estimate = false was not used: it switches the stress error estimate of static and "
                                 f"thermal stress studies, and this is a {kind.value.replace('_', ' ')} study, whose card makes its own estimate."))
    return out


# --------------------------------------------------------------------------- film coefficients of a cooling run
def film_evidence(result: ResultSet) -> FilmEvidence:
    """The range of the highest temperature that a cooling run found by moving every film to the ends of its uncertainty.

    Read from the run's own record (``max_temperature_low`` and ``max_temperature_high`` in the thermal step's
    ``meta``); nothing is solved again here. The largest stated film uncertainty comes from the run's
    ``film_correlations`` check or from its per-face film records.
    """
    step = last_step(result, ("thermal", *STATIC_STEPS), holding="temperature") or last_step(result, ("thermal",))
    meta = step.meta if step is not None else {}
    by_name = {c.name: c for c in result.checks}
    stated = [float(row["uncertainty"]) for row in meta.get("films") or [] if row.get("uncertainty") is not None]
    largest = max(stated) if stated else None
    if largest is None and FILM_CORRELATIONS in by_name and by_name[FILM_CORRELATIONS].value is not None:
        largest = float(by_name[FILM_CORRELATIONS].value)
    low, high = meta.get("max_temperature_low"), meta.get("max_temperature_high")
    recorded = (by_name[FILM_RANGE].details or {}) if FILM_RANGE in by_name else {}
    if low is None or high is None:
        low, high = recorded.get("max_temperature_low"), recorded.get("max_temperature_high")
    if low is None or high is None or not (math.isfinite(low) and math.isfinite(high)):
        return FilmEvidence(reason="the run did not solve with the films at the ends of their uncertainty",
                            largest_uncertainty=largest)
    peak = recorded.get("max_temperature")
    if step is not None and "temperature" in step.node_fields:
        peak = float(np.max(step.node_fields["temperature"]))
    return FilmEvidence(low=float(low), high=float(high), peak=None if peak is None else float(peak),
                        largest_uncertainty=largest)


def _loaded_by_computed_temperature(study: StudySpec, result: ResultSet) -> bool:
    """True when the part is strained by a temperature field that was itself computed (here or in another result)."""
    if study.temperature_from:
        return True
    static = last_step(result, STATIC_STEPS)
    return bool(study.thermal) and static is not None and (
        "temperature" in static.node_fields or last_step(result, ("thermal",), holding="temperature") is not None)


# --------------------------------------------------------------------------- the same study on other meshes
#: What two results of one study may differ in and still make a mesh series: names, words, and the mesh itself.
_SERIES_FREE = ("name", "description", "assumptions", "mesh")
#: ``solver`` settings that change how a system is solved, and not which system: they may differ too.
_SERIES_FREE_EXTRA = ("small_system_dofs", "gpu_solve_min_dofs", "gpu_assembly_min_elements", "error_estimate",
                      "eigen_repeat_max_dofs")


@dataclass(frozen=True, kw_only=True)
class SeriesEvidence:
    """Mesh-series bands from this result and earlier results of the same study on coarser meshes of the same part."""

    bands: tuple[ErrorBand, ...] = ()
    meshes: tuple[dict[str, Any], ...] = ()  # the meshes compared, coarsest first, this one last: name, n_elements, size (m)
    values: dict[str, list[float]] = field(default_factory=dict)  # quantity -> its value on each of them
    sizes: dict[str, list[float]] = field(default_factory=dict)  # quantity -> the size (m) of the mesh of each of those values
    #: The modes above the lowest: quantity -> mode name -> its value on each mesh of ``mode_sizes[quantity]`` (m).
    modes: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    mode_sizes: dict[str, list[float]] = field(default_factory=dict)
    left_out: tuple[str, ...] = ()  # results that could not be used, with the reason
    #: The highest temperature is one the study sets, so it was not compared: it is the same on every mesh.
    prescribed_temperature: bool = False

    def checks(self) -> list[Check]:
        if not self.meshes and not self.left_out:
            return []
        parts = []
        if self.meshes:
            counts = [f"{m['n_elements']:,}" for m in self.meshes]
            meshes = (f"{len(self.meshes) - 1} coarser mesh{'es' if len(self.meshes) > 2 else ''} of the part "
                      f"({' and '.join(counts[:-1]) if len(counts) < 4 else ', '.join(counts[:-1])} elements, against {counts[-1]} here)")
            same = "the highest temperature is prescribed by the study, so it is the same on every mesh"
            if self.values:
                parts.append(f"This result was compared with the same study on {meshes}.")
                if self.prescribed_temperature:
                    parts.append(f"The temperature was not compared: {same}.")
            else:  # a coarser result is there, and nothing of it could be compared: do not say that it was
                why = same if self.prescribed_temperature else "neither result holds a number that a band is given for"
                parts.append(f"A result of the same study on {meshes} exists. It was not compared: {why}.")
        if self.left_out:
            parts.append("Not compared: " + "; ".join(self.left_out) + ".")
        return [Check(name=MESH_SERIES, status="info", kind="note", message=" ".join(parts),
                      details=_plain({"meshes": self.meshes, "values": self.values, "modes": self.modes, "compared": sorted(self.values)}))]


def same_but_for_mesh(first: Any, second: Any) -> bool:
    """Whether two results' studies are one study on one part, their name, words, mesh and way of solving aside.

    Only then does the number of one say anything about the error of the other. A study that names no geometry never is:
    its faces could be those of another part.
    """
    return bool((first or {}).get("geometry_id")) and _series_study(first) == _series_study(second)


def _series_study(study: Any) -> dict[str, Any]:
    """What of a study must agree between two results of a mesh series, as plain data."""
    try:
        data = StudySpec.model_validate(study).model_dump(mode="json")  # a field added since the older result was made: its default
    except ValueError:
        data = dict(study)
    out = {k: v for k, v in data.items() if k not in _SERIES_FREE}
    solver = data.get("solver") or {}
    out["solver"] = {"integration": solver.get("integration"),
                     "extra": {k: v for k, v in (solver.get("extra") or {}).items() if k not in _SERIES_FREE_EXTRA}}
    out["curved elements"] = (data.get("mesh") or {}).get("curved")  # straight elements are another shape, not a coarser one
    return out


def _solver_settings(study: Any) -> Any:
    """The whole ``solver`` group of a study as plain data, with the defaults of this version filled in."""
    from fea.core.study import SolverOptions

    given = (study or {}).get("solver") or {}
    try:
        return SolverOptions.model_validate(given).model_dump(mode="json")
    except ValueError:
        return given


def _headline_value(result: ResultSet, quantity: str) -> float | None:
    """The number a band of this quantity stands for, as either backend writes it into the summary (or the steps)."""
    s = result.summary or {}
    if quantity == "frequency":
        step = _lowest_mode(result, "mode")
        value = step.value if step is not None else None
    elif quantity == "buckling_factor":
        step = _lowest_mode(result, "buckling_mode")
        value = step.value if step is not None else None
    else:
        names = {"displacement": ("max_displacement",), "stress": ("max_von_mises",), "temperature": ("max_temperature", "temperature_max")}
        value = next((s[name] for name in names.get(quantity, ()) if s.get(name) is not None), None)
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def headline_values(result: ResultSet, *, defaults: GateDefaults = DEFAULTS) -> dict[str, float]:
    """The numbers of a result that its study type must give a band for, by quantity, in SI units; those it holds."""
    found = {q: _headline_value(result, q) for q in defaults.required_bands.get(str((result.study or {}).get("type")), [])}
    return {q: v for q, v in found.items() if v is not None}


#: Quantity -> the node field whose largest difference between two solvers stands for it. For the headline number this errs on
#: the safe side: the peaks of two fields differ by no more than the fields do.
COMPARED_FIELDS = {"displacement": ("displacement", 3), "stress": ("stress", 6), "temperature": ("temperature", None)}


def solver_bands(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], first: ResultSet, second: ResultSet, first_name: str, second_name: str, *,
                 defaults: GateDefaults = DEFAULTS) -> tuple[list[ErrorBand], str]:
    """The difference between two solvers on one mesh, a band per quantity that the study type states, and a sentence on what was not compared.

    A field is compared node by node, the stress as von Mises stress: the largest difference over the largest value. Frequencies
    and buckling factors are compared mode by mode, each against its own value. The bands are evidence about the solvers
    alone (``component="solver"``): ``errorband.combine_bands`` adds them to a band for the mesh and makes none from them alone.
    """
    from fea.results.derive import von_mises

    used, bands, missing = np.unique(mesh.tets), [], []

    def add(quantity: str, a: Any, b: Any) -> None:
        try:
            bands.append(solver_agreement_band(quantity, a, b, solver_a=first_name[:1].upper() + first_name[1:], solver_b=second_name))
        except FeaError as exc:
            missing.append(f"{quantity.replace('_', ' ')} ({_why(exc)})")

    for quantity in defaults.required_bands.get(study.type.value, []):
        if quantity in HIGHER:
            kind = "mode" if quantity == "frequency" else "buckling_mode"
            a, b = ([s.value for s in _modes(r, kind)] for r in (first, second))
            if not a or len(a) != len(b):
                missing.append(f"{quantity.replace('_', ' ')} ({len(a)} modes against {len(b)})")
                continue
            add(quantity, a[0], b[0])
            if len(a) > 1:
                worst = max(range(1, len(a)), key=lambda i: abs(a[i] - b[i]) / max(abs(a[i]), abs(b[i])))
                add(HIGHER[quantity], a[worst], b[worst])
            continue
        name, width = COMPARED_FIELDS[quantity]
        kinds = STATIC_STEPS if name != "temperature" else ("thermal", *STATIC_STEPS)
        steps = [last_step(r, kinds, holding=name) for r in (first, second)]
        if None in steps or (name != "temperature" and not math.isclose(float(steps[0].value or 0.0), float(steps[1].value or 0.0), rel_tol=1e-6)):
            missing.append(f"{quantity} (the two results do not hold it for the same load)")
            continue
        try:
            a, b = (_node_field(mesh, s, name, width)[used] for s in steps)
        except FeaError as exc:
            missing.append(f"{quantity} ({_why(exc)})")
            continue
        if name == "displacement":  # the length of the difference of two arrows against the longest arrow
            scale = max(np.linalg.norm(a, axis=1).max(), np.linalg.norm(b, axis=1).max())
            gap = np.linalg.norm(a - b, axis=1).max()
            a, b = np.array([scale]), np.array([scale - gap])
        elif name == "stress":
            a, b = von_mises(a), von_mises(b)
            if any(free_of_stress(mesh, study, materials, s) for s in steps):
                missing.append("stress (the part is free of stress: what both hold is the error of the calculation)")
                continue
            errors = [_left_by_the_solve(mesh, materials, s, study, _node_field(mesh, s, "stress", 6), int(used[np.argmax(v)]), float(v.max()))
                      for s, v in zip(steps, (a, b), strict=True)]
            wrong = [who for who, left in zip((first_name, second_name), errors, strict=True) if left is not None and not left <= SOLVE_LIMIT]
            if wrong:
                missing.append(f"stress (that of {' and '.join(wrong)} cannot be told from the error of the solve: its forces do not balance at the nodes)")
                continue
        add(quantity, a, b)
    return bands, f"Not compared: {'; '.join(missing)}." if missing else ""


def _solved_by(result: ResultSet) -> str:
    return "CalculiX" if str(result.provenance.backend).startswith("ccx") else "the in-house solver"


def series_evidence(mesh: Mesh, result: ResultSet, earlier: Mapping[str, ResultSet] | Iterable[ResultSet], *,
                    prescribed_temperature: bool = False, defaults: GateDefaults = DEFAULTS) -> SeriesEvidence:
    """Two- and three-mesh bands (``errorband.convergence_band``) from earlier results of the same study on coarser meshes.

    ``earlier`` holds results of this study on other meshes of the same geometry, by result id or in any order; only their
    study, summary, provenance and step values are read, so they may be loaded without their fields. A result is left out,
    with the reason in ``left_out``, when its study differs in anything but its name, its words and its mesh, when another
    solver made it, when it stopped early, or when its mesh is not coarser than this one: the band is for the finest mesh.
    The size of a mesh is ``(volume / elements) ** (1/3)``, with the volume of this mesh for all of them. A temperature the
    study prescribes makes no series (``prescribed_temperature``): it is the same on every mesh.
    """
    named = earlier.items() if isinstance(earlier, Mapping) else ((f"result {i}", r) for i, r in enumerate(earlier, start=1))
    mine, solver, volume = _series_study(result.study), _solved_by(result), float(np.abs(mesh.corner_volumes()).sum())
    kept: dict[int, tuple[str, ResultSet]] = {}
    left_out = []
    for name, other in named:
        theirs, count = _series_study(other.study), int(other.provenance.n_elements or 0)
        differs = sorted(k for k in mine.keys() | theirs.keys() if mine.get(k) != theirs.get(k))
        if differs:
            left_out.append(f"{name} (its study differs in {', '.join(k.replace('_', ' ') for k in differs[:4])})")
        elif _solved_by(other) != solver:
            left_out.append(f"{name} (made by {_solved_by(other)}, this one by {solver})")
        elif any(c.name == RUN_COMPLETED and c.status == "fail" for c in other.checks):
            left_out.append(f"{name} (that run stopped early)")
        elif not count:
            left_out.append(f"{name} (it does not say how many elements its mesh has)")
        elif count > mesh.n_tets:
            left_out.append(f"{name} (its mesh is finer, {count:,} elements: the band belongs on its card)")
        elif count < mesh.n_tets:
            kept[count] = (str(name), other)  # of two results on the same mesh the later one counts
    if not kept:
        return SeriesEvidence(left_out=tuple(left_out))
    line = [(count, *kept[count]) for count in sorted(kept)] + [(mesh.n_tets, "this result", result)]
    sizes = [representative_size(count, volume) for count, _, _ in line]
    bands, values, used, skipped = [], {}, {}, False
    for quantity in defaults.required_bands.get(str(mine.get("type")), []):
        if quantity == "temperature" and prescribed_temperature:
            skipped = True
            continue
        found = [_headline_value(r, quantity) for _, _, r in line]
        have = [(v, h) for v, h in zip(found, sizes, strict=True) if v is not None]
        if found[-1] is None or len(have) < 2:
            continue
        values[quantity], used[quantity] = [v for v, _ in have], [h for _, h in have]
        bands.append(convergence_band(quantity, values[quantity], used[quantity], defaults=defaults))
    modes, mode_sizes = {}, {}
    for quantity, kind in (("frequency", "mode"), ("buckling_factor", "buckling_mode")):
        if quantity in values:
            # by order: on every mesh the n-th value is an upper bound of the true n-th one, whichever shapes swap places
            found = [[float(s.value) for s in _modes(r, kind)] for _, _, r in line]
            same = [(v, h) for v, h in zip(found, sizes, strict=True) if len(v) == len(found[-1])]
            if len(found[-1]) > 1 and len(same) > 1:
                mode_sizes[HIGHER[quantity]] = [h for _, h in same]
                names = _mode_names(result, kind, _modes(result, kind))
                modes[HIGHER[quantity]] = {names[i]: [v[i] for v, _ in same] for i in range(1, len(names))}
    return SeriesEvidence(bands=tuple(bands), values=values, sizes=used, modes=modes, mode_sizes=mode_sizes, left_out=tuple(left_out), prescribed_temperature=skipped,
                          meshes=tuple({"name": name, "n_elements": count, "size": size} for (count, name, _), size in zip(line, sizes, strict=True)))


def stored_series(workspace: Any, study: StudySpec, n_elements: int) -> dict[str, ResultSet]:
    """The stored results that can make a mesh series with a run of ``study`` on a mesh of ``n_elements``, by result id.

    They are results of the same geometry and the same study (its name, words and mesh aside) on coarser meshes, one
    of each mesh size and solver, read without their fields: the latest that was made with the solver settings of
    ``study``, and only where there is none, the latest with other solver settings (a caller that wants the settings
    equal can then say which result it left out). So a newer result with another tolerance does not hide an older one
    that matches. This is what ``fea.studies.run.run_study`` takes as ``earlier``. A study that names no geometry gets
    none: its faces could be those of another part.
    """
    from fea.results.store import list_results, load_result, result_info

    if not study.geometry_id:
        return {}
    wanted, mine = _series_study(study), _solver_settings(study.model_dump(mode="json"))
    latest: dict[tuple[int, bool], tuple[str, bool]] = {}
    for row in list_results(workspace):  # oldest first, so the latest of each size stays
        if 0 < int(row.get("n_tets") or 0) < n_elements:
            found = result_info(workspace, row["result_id"]).get("study") or {}
            if found.get("geometry_id") == study.geometry_id and _series_study(found) == wanted:
                key, same = (int(row["n_tets"]), str(row.get("backend")).startswith("ccx")), _solver_settings(found) == mine
                if same or key not in latest or not latest[key][1]:
                    latest[key] = (row["result_id"], same)
    return {rid: load_result(workspace, rid, fields=[]) for _, (rid, _) in sorted(latest.items())}


# --------------------------------------------------------------------------- collecting
def _geometry(geometry: GeometryModel | GateReport | None,
              healing: Iterable[HealingRecord] | None) -> tuple[GateReport | None, tuple[HealingRecord, ...]]:
    report = geometry.gate if isinstance(geometry, GeometryModel) else geometry
    if healing is None:
        healing = geometry.healing if isinstance(geometry, GeometryModel) else ()
    return report, tuple(healing)


def collect_evidence(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], result: ResultSet, *,
                     quality: Any = None, geometry: GeometryModel | GateReport | None = None,
                     healing: Iterable[HealingRecord] | None = None, defaults: GateDefaults = DEFAULTS,
                     skip: Iterable[str] = (), estimate: Any = None, thickness_device: str | int | None = None,
                     mesh_report: Mapping[str, Any] | None = None) -> Evidence:
    """Measure what the gates of this study type need, from the mesh, the resolved study and the result.

    Which gates apply follows ``defaults.required_checks`` for the study type, plus the mesh, wall-thickness
    and geometry gates for every study, and the energy balance wherever equilibrium applies. ``quality`` is a
    ready mesh-quality report, ``geometry`` the geometry model or its gate report (``healing`` defaults to
    the model's records), ``estimate`` a ready ``fea.fem.error.ErrorEstimate`` of the step's stress.
    ``mesh_report`` is what the mesh store says of the mesh (``usable``, ``ask_owner``, ``verdict``, as
    ``mesh.info`` returns them); its verdict becomes a check. ``skip`` names gates to leave out; they are
    listed as not run, like any gate whose input is missing.
    """
    kind = study.type.value
    wanted = set(defaults.required_checks.get(kind, [])) | {MESH_VALIDITY, MESH_QUALITY, MESH_THICKNESS}
    if EQUILIBRIUM in wanted:
        wanted.add(ENERGY)
    left_out = {name: "left out by the caller" for name in skip}
    wanted -= set(left_out)
    states = set(defaults.required_bands.get(kind, []))  # the quantities this study type must give a band for
    static = last_step(result, STATIC_STEPS)
    capped = capped_by_yield(result.summary)
    if capped and STRESS_PEAK not in left_out:  # said of the peak in every study type, whether or not it asks for the gate
        wanted.add(STRESS_PEAK)
    # a run in time has no static step: the stress of its last time step is screened for a singular peak all the same
    stressed = static if static is not None or not ("stress" in states or capped) else _step_of_peak(result, capped)
    steady = last_step(result, ("thermal", *STATIC_STEPS), holding="temperature")
    report, records = _geometry(geometry, healing)

    solver = None
    made = {c.name for c in result.checks}
    if RESIDUAL in wanted and RESIDUAL not in made:
        solver = solver_evidence(result)  # the run's own solver check, when there is one, is the better evidence
    cooled = study.type == StudyType.ELECTRONICS_COOLING or study.environment is not None
    # the element measures are the longest single part of the work: they run beside the others
    pool = ThreadPoolExecutor(1)
    quality_job = pool.submit(mesh_evidence, mesh, quality, defaults=defaults) if {MESH_VALIDITY, MESH_QUALITY} & wanted else None
    pool.shutdown(wait=False)  # takes no more work; the thread ends with the job
    thickness = thickness_evidence(mesh, device=thickness_device, defaults=defaults) if MESH_THICKNESS in wanted else None
    balance = thermal_balance_evidence(mesh, study, materials, steady) if THERMAL_BALANCE in wanted else None
    heat = temperature_error_evidence(mesh, study, materials, steady, defaults=defaults) if "temperature" in states else None
    if heat is not None and heat.available and balance is not None and balance.no_flow:
        heat = dataclasses.replace(heat, no_flow=True)  # the flux is rounding error: no estimate from it, no word on the mesh
    label, note = mesh_words(mesh, study, geometry if isinstance(geometry, GeometryModel) else None)
    out = Evidence(
        study_type=kind,
        fidelity=study.mesh.fidelity,
        mesh_label=label,
        mesh_note=note,
        solver=solver,
        equilibrium=equilibrium_evidence(mesh, study, materials, static, residual=_iterative_residual(result), defaults=defaults) if EQUILIBRIUM in wanted else None,
        energy=energy_evidence(mesh, study, materials, static, defaults=defaults) if ENERGY in wanted else None,
        thickness=thickness,
        peak_stress=(_without_elastic_bands(_at_yield(peak_stress_evidence(mesh, materials, stressed, study, estimate=estimate, defaults=defaults, capped=capped,
                                                    make_estimate=not (study.type in ESTIMATE_SWITCHED and _estimate_off(study))), result), study, result)
                     if STRESS_PEAK in wanted else None),
        thermal_balance=balance,
        temperature_range=temperature_range_evidence(mesh, study, materials, result) if TEMPERATURE_RANGE not in left_out else None,
        film=film_evidence(result) if cooled else None,
        symmetry=(symmetry_evidence(mesh, study, materials, steady if study.type == StudyType.THERMAL else static, defaults=defaults)
                  if SYMMETRY not in left_out else None),
        mode_error=(mode_error_evidence(mesh, materials, result, kind, None if thickness is None else thickness.elements_through,
                                        defaults=defaults) if states & {"frequency", "buckling_factor"} else None),
        temperature_error=heat,
        buckling_yield=(buckling_yield_evidence(mesh, study, materials, result, defaults=defaults)
                        if study.type == StudyType.BUCKLING and BUCKLING_YIELD not in left_out else None),
        buckling_place=(buckling_place_evidence(mesh, study, result, defaults=defaults)
                        if study.type == StudyType.BUCKLING and BUCKLING_PLACE not in left_out else None),
        linear_yield=linear_yield_evidence(mesh, study, materials, static, defaults=defaults) if LINEAR_YIELD not in left_out else None,
        notes=tuple(setup_notes(mesh, study, materials)),
        geometry=report if GEOMETRY not in left_out else None,
        geometry_reason="" if report is not None or GEOMETRY in left_out else "no geometry check report came with the run",
        healing=records,
        mesh_report=None if mesh_report is None else _plain(mesh_report),
        skipped=left_out,
        # not a gap: the card says it as information, whether or not a caller asks for that gate
        unmeasured=({EIGEN_DETERMINISM: _why_run_once(result)} if study.type in (StudyType.MODAL, StudyType.BUCKLING)
                    and EIGEN_DETERMINISM not in made and EIGEN_DETERMINISM not in left_out else {}),
    )
    return out if quality_job is None else dataclasses.replace(out, mesh=quality_job.result())


def _why_run_once(result: ResultSet) -> str:
    """Why a modal or buckling result has no run-twice check, as its runner recorded it (``provenance.eigen_repeat``)."""
    said = (result.provenance.model_extra or {}).get("eigen_repeat")
    if isinstance(said, Mapping) and said.get("reason"):
        return str(said["reason"])
    return f"{RUN_ONCE} (CalculiX is not run a second time)" if str(result.provenance.backend).startswith("ccx") else RUN_ONCE


def _without_elastic_bands(found: PeakStressEvidence, study: StudySpec, result: ResultSet) -> PeakStressEvidence:
    """The peak-stress record with the bands withheld that an elastic, small-deformation error estimate cannot give.

    Yielded material (plastic strain anywhere, or a peak read at yielded integration points) takes the displacement band, and
    the stress band where the peak itself is not capped; a run with large deformation takes both.
    """
    if not found.available:
        return found
    summary = result.summary or {}
    strain = found.plastic_strain if found.plastic_strain is not None else _number(summary.get("max_plastic_strain"))
    yielded = (strain or 0.0) > 0.0 or (strain is None and summary.get(PEAK_STRESS_SOURCE) == AT_INTEGRATION_POINTS)
    if yielded:
        return dataclasses.replace(found, no_displacement_band=YIELDED_NO_DISPLACEMENT,
                                   no_stress_band=YIELDED_NO_DISPLACEMENT.replace("adds to the displacement", "moves stress to other places"))
    if study.type in (StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC) and study.nonlinear.large_deformation:
        return dataclasses.replace(found, no_displacement_band=LARGE_NO_BAND, no_stress_band=LARGE_NO_BAND)
    return found


def _number(x: Any) -> float | None:
    """A finite number as a float; anything else is None."""
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def capped_by_yield(summary: Mapping[str, Any] | None) -> bool:
    """True when the headline peak stress of a result is at the limit that yielding sets, whatever the study type.

    The results engine says where the peak was read in ``summary["peak_stress_source"]``. ``"integration_points"``: the peak
    is the largest stress the integration points of yielded material hold. ``"nodes"`` with ``yield_limit.nodes_limited``
    above zero: nodal values were cut back to what the material can carry, and the peak is one of them when it equals the
    limit of a body (``AT_LIMIT``); a higher nodal stress in a body that cannot yield is an elastic peak and is judged as
    one. A record without those numbers is taken at its word.
    """
    summary = summary or {}
    source = summary.get(PEAK_STRESS_SOURCE)
    if source == AT_INTEGRATION_POINTS:
        return True
    record = summary.get(YIELD_LIMIT)
    if source != AT_NODES or not isinstance(record, Mapping) or not record.get("nodes_limited"):
        return False
    peak = _number(record.get("nodal_peak"))
    limits = [x for x in map(_number, (record.get("limit") or {}).values()) if x is not None]
    return peak is None or not limits or any(abs(peak - limit) <= AT_LIMIT * limit for limit in limits)


def _step_of_peak(result: ResultSet, capped: bool) -> ResultStep | None:
    """The step in time whose stress the card looks at: the last that holds one, or, for a peak that is capped by
    yielding, the one the headline peak is from (the highest nodal peak in the steps' ``yield_limit`` records)."""
    steps = [s for s in result.steps if s.kind in TIME_STEPS and "stress" in s.node_fields]
    if not steps:
        return None
    peaks = [_number((s.meta.get(YIELD_LIMIT) or {}).get("nodal_peak")) for s in steps] if capped else [None]
    return steps[-1] if None in peaks else steps[int(np.argmax(peaks))]


def _at_yield(found: PeakStressEvidence, result: ResultSet) -> PeakStressEvidence:
    """The peak-stress record of a result whose headline peak is capped by yielding (``capped_by_yield``).

    The peak is then the result's ``max_von_mises`` (the yield stress of the material), and the record carries the largest
    plastic strain for the check to point to. A result whose stress could not be examined, or a run in time without a
    stress field on its steps, still gets the record: the summary alone says that the peak is capped.
    """
    summary = result.summary or {}
    if not capped_by_yield(summary) or found.unusable:
        return found
    record = summary.get(YIELD_LIMIT) if isinstance(summary.get(YIELD_LIMIT), Mapping) else {}
    peak, strain = _number(summary.get("max_von_mises")), _number(summary.get("max_plastic_strain"))
    if strain is None:  # a summary without it: the record of the step the peak is from holds the largest of that step
        strain = _number(record.get("plastic_strain"))
    if not found.available:
        if peak is None:
            return found
        found = PeakStressEvidence(peak=peak, no_estimate=found.reason)
    source = str(summary.get(PEAK_STRESS_SOURCE))
    before = _number(record.get("nodal_peak_before")) if source == AT_NODES else None
    return dataclasses.replace(found, at_yield=True, peak=found.peak if peak is None else peak, plastic_strain=strain,
                               peak_source=source, cut_from=before)


def mesh_words(mesh: Mesh, study: StudySpec, model: GeometryModel | None = None) -> tuple[str, str]:
    """(what to call the mesh, one sentence more) when the mesh was made with a given element size; else two empty texts.

    The size is that of the recipe the mesh carries (``mesh.meta["recipe"]``), else the study's ``mesh.size``. Such a mesh
    was not made at a fidelity level, so the card says "3 mm mesh" and not "accurate fidelity". When the mesh did not
    reach the size (``fea.mesh.size_check.size_missed``), the name says that the size was asked for and the sentence
    says what came of it.
    """
    recipe = (mesh.meta or {}).get("recipe")
    size = recipe.get("size") if isinstance(recipe, Mapping) else study.mesh.size
    if isinstance(size, bool) or not isinstance(size, (int, float)) or not (math.isfinite(size) and size > 0.0):
        return "", ""
    from fea.studies.describe import format_quantity

    text = format_quantity(float(size), "length", 3)
    try:
        from fea.mesh.size_check import size_missed

        missed = size_missed(mesh.meta or {}, model)
    except Exception as exc:  # noqa: BLE001 - the name of the mesh must not cost the card
        log.warning("whether the mesh reached its element size could not be told: %s", exc)
        missed = None
    if missed is None:
        return f"{text} mesh", ""
    return f"mesh asked for at {text}", str(getattr(missed, "text", missed)).strip()


def _in_time(study: StudySpec) -> bool:
    """The run steps through time, so its numbers hold an error of the time steps beside that of the mesh."""
    return study.type in (StudyType.DYNAMIC, StudyType.QUASI_STATIC) or bool(study.thermal_options.transient)


def _series_bands(series: SeriesEvidence, ev: Evidence, study: StudySpec, d: GateDefaults) -> list[ErrorBand]:
    """The bands of a mesh series as they go on the card.

    Each is first held against the band that one mesh gives for the quantity (``errorband.beside_one_mesh``). A band
    of a run in time then names the time steps as an error it leaves out, with a warning: a mesh series alone must
    not grade such a number as good.
    """
    alone = {b.quantity: b for b in ev.bands(d) if b.band is not None}
    out = []
    for band in series.bands:
        q = band.quantity
        band = beside_one_mesh(band, alone.get(q), series.values[q], series.sizes[q], defaults=d)
        if q in HIGHER and HIGHER[q] in series.modes:
            out.append(_higher_series_band(series, HIGHER[q], {} if ev.mode_error is None else ev.mode_error.mode_bands(d), d))
        if _in_time(study):
            band = leaving_out(band, TIME_SOURCE, TIME_TEXT)
            if band.band is not None:
                band = band.model_copy(update={"warnings": [*band.warnings, TIME_WARNING]})
        out.append(band)
    return out


def _higher_series_band(series: SeriesEvidence, quantity: str, alone: Mapping[str, ErrorBand], d: GateDefaults) -> ErrorBand:
    """The band of the modes above the lowest from a mesh series: each mode judged like the lowest, then the worst of them.

    A mode for which the series gives no figure beside its one-mesh band (scatter, or meshes too alike) keeps that band.
    """
    found = {}
    for name, values in series.modes[quantity].items():
        one = alone.get(name)
        band = beside_one_mesh(convergence_band(quantity, values, series.mode_sizes[quantity], defaults=d), one, values,
                               series.mode_sizes[quantity], defaults=d)
        found[name] = one if band.band is None and band.convergence != "divergent" and one is not None and one.known else band
    return higher_modes_band(quantity, found)


def _withheld(result: ResultSet) -> dict[str, tuple[str, str]]:
    """Peak name -> (quantity, reason) for the peaks the run did not give because their field is not finite."""
    named = (result.summary or {}).get(PEAKS_WITHHELD) or {}
    return {str(name): (next((q for part, q in PEAK_QUANTITY.items() if part in str(name)), str(name)), str(why))
            for name, why in named.items()}


def _finite_check(withheld: Mapping[str, tuple[str, str]]) -> Check:
    whys = "; ".join(dict.fromkeys(why.split(", so its peak")[0] for _, why in withheld.values()))
    return Check(name=FINITE_VALUES, status="fail", details={"peaks_withheld": {name: why for name, (_, why) in withheld.items()}},
                 message=f"This result cannot be used as it is: {whys}. No peak and no error band can be stated for it.")


def card_for_result(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], result: ResultSet, *,
                    quality: Any = None, geometry: GeometryModel | GateReport | None = None,
                    healing: Iterable[HealingRecord] | None = None, bands: Iterable[ErrorBand] = (),
                    checks: Iterable[Check] = (), assumptions: Iterable[Assumption] = (),
                    evidence: Evidence | None = None, defaults: GateDefaults = DEFAULTS, skip: Iterable[str] = (),
                    estimate: Any = None, thickness_device: str | int | None = None,
                    mesh_report: Mapping[str, Any] | None = None,
                    earlier: Mapping[str, ResultSet] | Iterable[ResultSet] = ()) -> ConfidenceCard:
    """The confidence card of a finished run, built from evidence measured on its mesh, study and result.

    Checks: every gate measured here, then the checks the result already carries and the caller's ``checks``
    whose names were not measured here (a gate measured here replaces a same-named one handed in; the run's
    own notes are kept). Bands: the caller's ``bands`` (a convergence study, a calibration) together with the
    error-estimate bands; a quantity the study type must state and nothing supports is stated as unknown, with
    the reason; the temperature band of a cooling result always names what the film coefficients add. A run that
    stopped early (a failed ``run_completed`` check) fails the card, and its bands say that they are for the state
    it reached. A peak that the run withheld because its field is not finite (``summary["peaks_withheld"]``) fails
    the card too, and the quantity gets no band.
    Assumptions: the owner's from the study, the result's own (``ResultSet.assumptions``), the caller's
    ``assumptions``, one for each applied healing change beyond tolerance, and one for a mesh report that says
    "usable, but ..." (a part that passed its geometry check only against looser limits). Pass ``evidence`` to reuse a
    ``collect_evidence`` result. ``earlier`` holds results of the same study on coarser meshes of the same part: with them the
    card has the band of the mesh series (``series_evidence``), and a note says which meshes were compared. The card is
    returned and the result is left as it is: ``fea.studies.run`` sets it as ``result.confidence``.
    """
    d = defaults
    ev = evidence if evidence is not None else collect_evidence(
        mesh, study, materials, result, quality=quality, geometry=geometry, healing=healing, defaults=d, skip=skip,
        estimate=estimate, thickness_device=thickness_device, mesh_report=mesh_report)
    measured = ev.checks(d)
    if earlier:
        heat = ev.temperature_error
        series = series_evidence(mesh, result, earlier, defaults=d,
                                 prescribed_temperature=heat is not None and heat.available and heat.prescribed)
        bands, measured = [*bands, *_series_bands(series, ev, study, d)], [*measured, *series.checks()]
    own = ev.bands(d)
    if ev.peak_stress is not None and ev.peak_stress.at_yield:  # the yield stress is the same on every mesh: no band of it
        bands = [b for b in bands if b.quantity != "stress"]
        if "stress" not in d.required_bands.get(ev.study_type, []):  # a study type that states no stress band gets none
            own = [b for b in own if b.quantity != "stress"]
    elif ev.peak_stress is not None and ev.peak_stress.zero_within:  # the values of a series are its errors: no band of zero
        bands = [b for b in bands if b.quantity != "stress"]
    names = {c.name for c in measured}
    handed = [c for c in (*result.checks, *checks) if c.name not in names and c.name not in (FIDELITY, EVIDENCE)]
    made = names | {CHECK_ALIASES.get(c.name, c.name) for c in handed}  # a runner's own name for a gate counts

    withheld = _withheld(result)
    broken = {quantity for quantity, _ in withheld.values()}
    if ev.peak_stress is not None and ev.peak_stress.unusable:  # its own check says so already
        withheld = {name: row for name, row in withheld.items() if row[0] != "stress"}
    if withheld:
        measured.append(_finite_check(withheld))

    all_bands = [unknown_band(q, "the field is not finite everywhere", convergence="divergent") for q in sorted(broken)
                 if q in d.required_bands.get(ev.study_type, [])]
    all_bands += [b for b in (*bands, *own) if b.quantity not in broken]
    stated = {b.quantity for b in all_bands}
    estimated = ev.peak_stress is not None and ev.peak_stress.available and ev.peak_stress.relative_error is not None
    for quantity in d.required_bands.get(ev.study_type, []):
        if quantity in stated:
            continue
        if quantity in ("stress", "displacement") and ev.peak_stress is not None and not estimated:
            why = ev.peak_stress.reason or ev.peak_stress.unusable or ev.peak_stress.no_estimate
            all_bands.append(unknown_band(quantity, f"no error estimate was made ({why})" if why == ESTIMATE_OFF else
                                          f"no error estimate could be made ({why})"))
        else:
            all_bands.append(unknown_band(quantity, NO_ESTIMATE.format(quantity=quantity.replace("_", " "))))
    if ev.film is not None:  # a cooling result: no temperature band without the films' share
        all_bands = [ev.film.left_out_of(b) if b.quantity == "temperature" else b for b in all_bands]
    if _loaded_by_computed_temperature(study, result):  # the stress follows a temperature field with its own error
        all_bands = [leaving_out(b, TEMPERATURE_SOURCE, TEMPERATURE_TEXT) if b.quantity in ("stress", "displacement")
                     else b for b in all_bands]

    if any(c.name == RUN_COMPLETED and c.status == "fail" for c in handed):
        all_bands = [leaving_out(b, STOPPED_SOURCE, STOPPED_TEXT) if b.known else b for b in all_bands]

    approved = ev.geometry is not None and any(c.code == HEALING_APPROVED_CODE for c in ev.geometry.checks)
    rows = [*result.assumptions, *assumptions]
    have = {a.text for a in rows}
    rows += [a for a in healing_assumptions(ev.healing, approved=approved) if a.text not in have]
    report = ev.mesh_report or {}
    caveat = mesh_verdict_caveat(str(report.get("verdict") or "")) if report.get("usable") == "yes" else ""
    if caveat:  # what the mesh record holds against a plain yes was accepted when the part was imported
        text = f"The mesh record says: {caveat}. That was accepted when the part was imported; the results rest on it."
        rows += [Assumption(text=text, source="owner", topic="geometry")] if text not in have else []
    not_run = {name: why for name, why in ev.not_run().items() if name not in made}
    return build_card(fidelity=ev.fidelity, checks=[*measured, *handed], assumptions=rows, error_bands=all_bands,
                      owner_assumptions=study.assumptions, study_type=ev.study_type, not_run=not_run, defaults=d,
                      mesh=ev.mesh_label, mesh_note=ev.mesh_note)
