"""Run an electronics cooling study: conduction in the parts, film coefficients and radiation on their skin.

The air flow is not solved. Each cooled face gets a film coefficient from published correlations at its own mean
temperature; conduction is solved; the films are evaluated again at the new temperatures until nothing changes.
Everything a reader needs to judge the films is in the step's ``meta``: per face the coefficient, the
correlation with its valid range and stated uncertainty, and the heat that left.

With ``thermal_options.transient`` the same model is followed in time from a uniform start temperature
(``fea.cooling.transient``): the films are settled in the same way inside every time step.

Parts that are meshed apart exchange heat only through a contact of the study (``fea.fem.thermal_contact``): with its
conductance, or as perfect contact when it is bonded and gives none. Where such parts lie against each other they are
not cooled, with a contact or without; the ``separate_parts`` check names the places no contact joins. A cavity that
such parts close between them is not found, and the ``cavity_between_parts`` check warns of it whenever they touch.
"""

from __future__ import annotations

import logging
import math
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, NamedTuple

import numpy as np

from fea.cooling.correlations import Correlation
from fea.cooling.coupling import (
    FilmIteration,
    StudyThermalSolve,
    film_reevaluator,
    iterate_film,
)
from fea.cooling.exposure import Exposure, classify_surface
from fea.cooling.extras import EXTRA_OPTIONS
from fea.cooling.fluids import fluid_state
from fea.cooling.gaps import Gaps, find_gaps
from fea.cooling.model import CoolingConditions, Environment
from fea.core.errors import InputError, NotSupportedError, SelectionError
from fea.core.geometry import GeometryModel
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import Assumption, Check, Provenance, ResultSet, ResultStep
from fea.core.study import Convection, Radiation, StudySpec, StudyType, is_resolved, resolve_study

log = logging.getLogger(__name__)

#: Surface temperature above the air that the first films are evaluated at, K. The answer does not depend on it.
STARTING_RISE_K = 20.0
#: Options read from ``SolverOptions.extra``, with their defaults (``fea.cooling.extras`` says what each does).
EXTRA_DEFAULTS: dict[str, Any] = {name: default for name, (default, _) in EXTRA_OPTIONS.items()}
#: While the films still change, radiation is solved to this share of the film tolerance.
RADIATION_SHARE = 0.1
#: A film with a larger stated uncertainty than this makes the film check a warning.
FILM_UNCERTAINTY_WARN = 0.35
#: The film uncertainty is a warning when it moves the highest temperature by more than this share of its rise above the air.
BAND_SHARE_WARN = 0.25
#: Mesh and geometry must agree on the bounding box within this share of its diagonal.
GEOMETRY_TOLERANCE = 0.01
#: A face with less than this share of its area open to the fluid is not cooled.
MIN_EXPOSED_SHARE = 1e-3
#: Face ids written out in a sentence before the rest is only counted.
MAX_IDS_IN_TEXT = 12
#: What ``film_holes`` can be: the ``holes`` of ``fea.cooling.model.conditions_for_faces``.
HOLE_CHOICES = ("skip", "external")
#: With the films at the low end of their uncertainty each keeps at least this share of its value. A film that is
#: given with 100 % would otherwise vanish, and a part cooled through such faces alone would have no temperature.
BAND_LOW_FLOOR = 0.1


# ------------------------------------------------------------------ what can run
#: Refusals that are a mistake in the study, not a limit of this adapter. Faces of a contact that do not touch are
#: refused where the interface is worked out (``fea.fem.thermal_contact.assemble_contacts``), as a mistake as well.
SETUP_ERRORS = frozenset({"missing_environment", "radiation_given_twice", "missing_transient", "contact_conductance_missing",
                          "contact_on_shared_nodes", "contact_same_body"})
#: Key of ``solver.extra`` that asks the heat solver for time steps that adapt. A cooling study in time takes equal steps.
ADAPTIVE_STEP_OPTION = "adaptive_time_step"
#: Keys of ``solver.extra`` that belong to this adapter alone; a misspelt one is refused.
OPTION_PREFIX = "film_"


def _refusal(study: StudySpec) -> tuple[str, str, str] | None:
    """Why the study cannot run here as (code, reason, hint), or None."""
    kind = StudyType(study.type)
    if kind is not StudyType.ELECTRONICS_COOLING:
        return "study_type_not_supported", f"this is a {kind.value} study, not an electronics cooling study", "set type to electronics_cooling"
    if study.environment is None:
        return ("missing_environment", "the study has no cooling environment, so nothing says how warm the air is or whether it moves",
                "give study.environment: at least air_temperature, and velocity if there is a fan")
    if study.thermal_options.transient and (late := _time_refusal(study)) is not None:
        return late
    if study.solver.backend == "ccx":
        return "backend_not_supported", "CalculiX has no film correlations", "use solver.backend 'auto' or 'inhouse'"
    from fea.fem.thermal_contact import refusal

    return refusal(study) or _radiating_twice(study)  # what the mesh shows about a contact comes later (``_check_contacts``)


def _time_refusal(study: StudySpec) -> tuple[str, str, str] | None:
    """Why a cooling study in time cannot run as asked, as (code, reason, hint), or None."""
    time_options = study.transient
    if time_options is None:
        return ("missing_transient", "the study asks for a run in time and gives no time options, so nothing says how long it lasts",
                "set transient with at least a duration (and initial_increment for the time step), or set thermal_options.transient to false")
    if time_options.scheme != "implicit":
        return ("explicit_thermal", "heat conduction is integrated in time with backward Euler (implicit) only",
                "set transient.scheme to 'implicit'")
    if study.solver.extra.get(ADAPTIVE_STEP_OPTION):
        return ("adaptive_time_step_not_supported", "a cooling study in time takes equal time steps: its film coefficients are settled "
                "inside every step, which the step control of the heat solver does not do",
                f"leave solver.extra['{ADAPTIVE_STEP_OPTION}'] out and set transient.initial_increment to the time step you want")
    return None


def _ids(selector: Any) -> set[int]:
    """The face ids of a settled selection; nothing for a rule that still has to be settled."""
    return set(selector.ids) if getattr(selector, "by", None) == "id" else set()


def _radiating_twice(study: StudySpec) -> tuple[str, str, str] | None:
    """The refusal of a study whose environment and own radiation conditions both make a face radiate."""
    env = study.environment
    if env is None or env.emissivity is None or env.faces is None:  # without a list, faces with a condition of their own are not cooled
        return None
    listed = _ids(env.faces)
    twice = {k: listed & _ids(c.faces) for k, c in enumerate(study.thermal) if isinstance(c, Radiation)}
    named = [f"thermal[{k}]" for k, both in twice.items() if both]
    if not named:
        return None
    both = set().union(*twice.values())
    return ("radiation_given_twice", f"{_names(both)} would radiate twice: from environment.emissivity ({env.emissivity:g}) and from the radiation "
            f"condition {' and '.join(named)}", "give radiation once: leave out environment.emissivity and keep the radiation conditions, or take "
            f"the radiation condition{'s' if len(named) > 1 else ''} out and keep environment.emissivity (for a view factor or another emissivity "
            "on some faces, use radiation conditions for all of them)")


def supported(study: StudySpec) -> tuple[bool, str]:
    """Whether ``run_cooling_study`` can run this study, and why not."""
    refusal = _refusal(study)
    return (True, "") if refusal is None else (False, refusal[1])


def refusal_hint(study: StudySpec) -> str:
    """What to change so that ``run_cooling_study`` can run this study; empty when it can."""
    refusal = _refusal(study)
    return "" if refusal is None else refusal[2]


def _refuse(refusal: tuple[str, str, str] | None) -> None:
    """Raise the error of a refusal, if there is one."""
    if refusal is not None:
        code, reason, hint = refusal
        raise (InputError if code in SETUP_ERRORS else NotSupportedError)(f"the cooling study cannot run: {reason}", code=code, hint=hint)


def _options(study: StudySpec) -> dict[str, Any]:
    """The film options of this run, checked."""
    unknown = sorted(str(k) for k in study.solver.extra if str(k).startswith(OPTION_PREFIX) and k not in EXTRA_DEFAULTS)
    if unknown:
        raise InputError(f"unknown option {', '.join(repr(k) for k in unknown)} in solver.extra", code="bad_option",
                         hint=f"the options of a cooling study are {', '.join(EXTRA_DEFAULTS)}")
    out = {name: study.solver.extra.get(name, default) for name, default in EXTRA_DEFAULTS.items()}
    for name, value in out.items():
        if name == "film_band":
            ok = isinstance(value, bool)
        elif name == "film_holes":
            ok = value in HOLE_CHOICES
        elif value is None:
            ok = name == "critical_reynolds"
        else:
            whole = name != "film_max_iterations" or isinstance(value, int)
            ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0 and whole
        if not ok:
            raise InputError(f"solver.extra['{name}'] has the unusable value {value!r}", code="bad_option",
                             hint="film_band is true or false and film_holes is 'skip' or 'external'; the other film options are positive numbers")
    return out


# ------------------------------------------------------------------ faces
def _names(ids: Iterable[int]) -> str:
    """Face ids for a sentence."""
    ids = sorted(ids)
    text = ", ".join(map(str, ids[:MAX_IDS_IN_TEXT]))
    return f"{'face' if len(ids) == 1 else 'faces'} {text}" + (f" and {len(ids) - MAX_IDS_IN_TEXT} more" if len(ids) > MAX_IDS_IN_TEXT else "")


def _check_geometry(mesh: Mesh, geometry: GeometryModel) -> None:
    """The face ids of the mesh must mean the same faces in the geometry."""
    hint = "pass the geometry model this mesh was made from"
    source = mesh.meta.get("geometry_id")
    if source and source != geometry.id:  # an edited part can have the same size and other face ids
        raise InputError("the mesh was made from another geometry model", code="geometry_mismatch", hint=hint,
                         details={"mesh_geometry_id": source, "geometry_id": geometry.id})
    unknown = sorted(set(mesh.face_ids().tolist()) - {f.id for f in geometry.faces})
    if unknown:
        raise InputError(f"the mesh has {_names(unknown)}, which the geometry does not have", code="geometry_mismatch", hint=hint)
    low, high = mesh.bbox()
    box = np.array(geometry.bbox)
    size = float(np.linalg.norm(box[3:] - box[:3]))
    if max(np.abs(low - box[:3]).max(), np.abs(high - box[3:]).max()) > GEOMETRY_TOLERANCE * size:
        raise InputError("the mesh and the geometry do not have the same size or position", code="geometry_mismatch", hint=hint,
                         details={"mesh_bbox": [*low.tolist(), *high.tolist()], "geometry_bbox": list(geometry.bbox)})


def _cooled_faces(mesh: Mesh, study: StudySpec, exposure: Exposure) -> tuple[list[int], np.ndarray, list[str]]:
    """Faces to cool, the share of every triangle of the mesh that touches the fluid, and notes on what was left out."""
    shares = exposure.shares(mesh)
    own = {i for c in study.thermal if hasattr(c, "faces") for i in c.faces.ids}
    notes: list[str] = []
    if study.environment.faces is None:
        exposed = exposure.open_share()
        wanted = [i for i in shares if i not in own]
        if own:
            notes.append(f"not cooled, because they carry a thermal condition of their own: {_names(own)}")
        closed = [i for i in wanted if shares[i][1] > 1.0 - MIN_EXPOSED_SHARE]
        if closed:
            notes.append(f"not cooled, because they line a closed cavity: {_names(closed)}")
    else:
        exposed = exposure.open_share(cavities_closed=False)
        wanted = sorted(set(study.environment.faces.ids))
        unknown = [i for i in wanted if i not in shares]
        if unknown:
            raise SelectionError(f"the mesh has no {_names(unknown)} to cool", details={"missing": unknown})
        both = own & set(wanted)
        if both:
            notes.append(f"cooled on top of a thermal condition of their own, because the study lists them: {_names(both)}")
    hidden = [i for i in wanted if shares[i][0] > 1.0 - MIN_EXPOSED_SHARE]
    if hidden:
        notes.append(f"not cooled, because another body covers them: {_names(hidden)}")
    found = _found_by_where_they_lie(exposure, wanted)
    if found:
        notes.append(found)
    for i in wanted:
        if MIN_EXPOSED_SHARE < shares[i][0] <= 1.0 - MIN_EXPOSED_SHARE:
            notes.append(f"face {i} is {100 * shares[i][0]:.0f} % covered by another body: only the open part is cooled, with the film "
                         "coefficient of the whole face")
    open_share = {i: 1.0 - shares[i][0] - (shares[i][1] if study.environment.faces is None else 0.0) for i in wanted}
    cooled = [i for i in wanted if open_share[i] >= MIN_EXPOSED_SHARE]
    if not cooled:
        raise SelectionError("no face is left for the environment to cool",
                             hint="every outer face is covered or has a thermal condition of its own; name the faces in environment.faces")
    return cooled, exposed, notes


def _bodies_without_heat(study: StudySpec, geometry: GeometryModel, exposure: Exposure) -> set[int]:
    """Bodies that stay at the temperature of the fluid, because nothing heats them.

    A part of the mesh that shares no node with the rest gets no heat when none of its faces carries a thermal condition
    of the study and no heat is generated inside it. Surroundings warmer than the fluid would warm it by radiation, so
    then no body counts.
    """
    env = study.environment
    if env.emissivity is not None and env.surroundings_temperature is not None and env.surroundings_temperature > env.air_temperature:
        return set()
    body_of = {f.id: f.body for f in geometry.faces}
    touched = {body_of[i] for c in study.thermal if hasattr(c, "faces") for i in c.faces.ids}
    touched |= {int(b) for c in study.thermal if hasattr(c, "bodies") for b in c.bodies.ids}
    return {b for group in exposure.separate_groups if not touched & set(group) for b in group}


def _gaps_by_heated_walls(geometry: GeometryModel, mesh: Mesh, cold: set[int]) -> Gaps:
    """The gaps of the geometry, found on the mesh; one whose walls belong to a heated body and to one of ``cold`` has one
    heated wall."""
    gaps = find_gaps(geometry, mesh)
    if cold:
        body_of = {f.id: f.body for f in geometry.faces}
        for i, gap in list(gaps.items()):
            if (body_of[gap.wall] in cold) != (body_of[gap.across] in cold):
                gaps[i] = replace(gap, heated_walls=1)  # in place: the answer keeps what the search knew and left open
    return gaps


def _found_by_where_they_lie(exposure: Exposure, wanted: Sequence[int]) -> str:
    """The rule by which faces of parts that are meshed apart count as covered, and the largest distance that was found
    between two such faces; empty when no face to cool lies against another part."""
    from fea.fem.thermal_contact import GAP_ROUND_OFF, touching_rule

    pairs = {pair: gap for pair, gap in exposure.gaps.items() if set(pair) & set(wanted)}
    if not pairs:
        return ""
    (a, b), widest = max(pairs.items(), key=lambda item: item[1].share)
    seen = (f"the largest distance found is {widest.largest * 1e3:.3g} mm, between face {a} and face {b}: if that is a gap in the "
            "model, whether those faces count as covered depends on the element size" if widest.share > GAP_ROUND_OFF
            else "no distance between such faces was found")
    rule = touching_rule()
    return f"parts that are meshed apart cover each other where their faces lie against each other. {rule}; {seen}"


def _check_contacts(mesh: Mesh, study: StudySpec, missing: tuple[str, str, str] | None = None) -> None:
    """Refuse a contact that the nodes of the mesh show to be wrong, before anything is worked out: a conductance, or a
    contact that can part, between faces that share nodes, and two faces of one body. Whether the faces of a contact
    touch at all is found when its interface is worked out (``fea.fem.thermal_contact.assemble_contacts``), and
    refused there.

    ``missing`` is the refusal of a contact that can part and gives no conductance, which the study alone shows. It
    is raised here, unless the faces share their nodes: that is said first, because the conductance would not help."""
    from fea.fem.thermal_contact import refusal

    shown = refusal(study, mesh)
    _refuse(missing if missing is not None and (shown is None or shown[0] != "contact_on_shared_nodes") else shown)


def _parts_check(mesh: Mesh, exposure: Exposure, contacts: list[Any]) -> Check | None:
    """What the run did with parts of the mesh that share no nodes; None when the mesh is one part.

    ``fea.fem.thermal_contact.parts_check`` with what the exposure already found: a warning where two parts lie against
    each other with no contact (no heat crosses there, and they are not cooled there), and when parts are left that
    exchange no heat with the others.
    """
    from fea.fem.thermal_contact import parts_check

    return parts_check(mesh, contacts, groups=exposure.separate_groups, touching=exposure.touching, gaps=exposure.gaps, cooled=True)


def _cavity_check(exposure: Exposure) -> Check | None:
    """The warning that a cavity between parts meshed apart is not found, whenever such parts lie against each other
    (``fea.fem.thermal_contact.cavity_check``); None when none do. It is a check of its own, so that the one on the parts
    tells a study that lacks a contact from one that does not."""
    from fea.fem.thermal_contact import cavity_check

    return cavity_check(exposure.touching) if len(exposure.separate_groups) > 1 else None


# ------------------------------------------------------------------ what is reported
def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _correlation_record(c: Correlation, length: float) -> dict[str, Any]:
    return {
        "name": c.name, "source": c.source, "regime": c.regime, "nusselt": float(c.nusselt),
        "length": float(length), "length_basis": c.length_basis,
        "inputs": {k: _finite(v) for k, v in c.inputs.items()},
        "validity": {k: [_finite(low), _finite(high)] for k, (low, high) in c.validity.items()},  # None = no limit
        "in_range": c.in_range, "uncertainty": float(c.uncertainty), "uncertainty_basis": c.uncertainty_basis, "flags": list(c.flags),
    }


def _face_records(geometry: GeometryModel, cooling: CoolingConditions, solved: dict[int, float], solve: StudyThermalSolve,
                  leaving: dict[int, tuple[float, float]]) -> list[dict[str, Any]]:
    """One JSON-safe row per cooled face."""
    known = {f.id: f for f in geometry.faces}
    emissivity = {c.faces.ids[0]: c.effective_emissivity for c in cooling.conditions if isinstance(c, Radiation)}
    rows = []
    for i, film in cooling.films.items():
        gap = cooling.gaps.get(i)
        rows.append({
            "face": i, "name": known[i].name, "area": solve.area[i], "surface_temperature": solved[i],
            "film_coefficient": float(film.coefficient), "uncertainty": float(film.uncertainty), "regime": film.regime,
            "evaluated_at": float(film.surface_temperature),
            "correlations": [_correlation_record(c, film.forced_length if c is film.forced else film.natural_length) for c in film.correlations],
            "flags": list(film.flags), "applied_emissivity": emissivity.get(i),
            "convection": leaving[i][0], "radiation": leaving[i][1],  # W, positive out of the part
            "gap": None if gap is None else {"width": gap.width, "across": gap.across, "wall": gap.wall, "view_factor": gap.view_factor,
                                             "heated_walls": gap.heated_walls},
        })
    return rows


def _film_statements(states: Iterable[CoolingConditions], still_without_gravity: str = "", over_time: bool = False) -> list[Assumption]:
    """What was assumed about the films, one line per correlation instead of one per face.

    ``states`` are the films that were used: those of the steady state, or with ``over_time`` those of every stored time
    of a run in time, and each line then gives the range its correlation covered over the run.
    ``still_without_gravity``: the fluid, when gravity is zero. Nothing then drives natural convection, and what its formula
    leaves is conduction into the still fluid; the line says that and not "natural convection"."""
    groups: dict[tuple[Any, ...], list[tuple[int, Any]]] = defaultdict(list)
    for cooling in states:
        for i, film in cooling.films.items():
            groups[(film.regime, *((c.name, c.source) for c in film.correlations))].append((i, film))
    out = []
    for (regime, *used), members in groups.items():
        ids = {i for i, _ in members}
        h = [film.coefficient for _, film in members]
        u = max(film.uncertainty for _, film in members)
        span = f"{min(h):.3g}" if max(h) - min(h) < 0.005 * max(h) else f"{min(h):.3g} to {max(h):.3g}"
        text = " with ".join(f"{name} ({source})" for name, source in used)
        what = f"{regime} convection"
        if still_without_gravity and regime == "natural":
            what, text = f"no convection without gravity, only conduction into the still {still_without_gravity}", f"{text} at zero buoyancy"
        out.append(Assumption(text=f"{_names(ids).capitalize()}: {what}, {span} W/(m^2 K){' over the run' if over_time else ''}, from {text}; within about "
                                   f"{100 * u:.0f} %.", source="engine", topic="physics"))
    return out


def _assumptions(study: StudySpec, mesh: Mesh, geometry: GeometryModel, materials: dict[int, Material],
                 solved: Solved, notes: list[str], provenance: Provenance, parts: Check | None = None,
                 cavity: Check | None = None) -> list[Assumption]:
    """The study's own list, with its general remarks on cooling replaced by what this run really did.

    ``parts`` is the check on parts that share no nodes. When it warns, some of them exchange no heat: what it found is
    stated, and the general remark that touching bodies conduct heat perfectly is taken out. ``cavity`` is the warning
    that a cavity between parts meshed apart is not found, stated as well. Only the engine's own rows are taken out: a
    sentence of the owner stays, whatever its words."""
    from fea.studies.assumptions import ENGINE_ASSUMPTIONS, collect_assumptions

    apart = parts is not None and parts.status == "warn"
    general = [e.key for e in ENGINE_ASSUMPTIONS if e.key.startswith("cooling_") or (apart and e.key == "perfect_thermal_contact")]
    rows = collect_assumptions(study, mesh=mesh, geometry=geometry, materials=materials, provenance=provenance, withdrawn=general)
    rows += [Assumption(text=found.message, source="engine", topic="contact") for found in (parts if apart else None, cavity)
             if found is not None]
    rows += [a for a in solved.cooling.general_assumptions if a.source != "default"]  # the study's list already states the defaults
    env = study.environment
    rows += _film_statements(solved.states, env.fluid if env is not None and not any(env.gravity) else "", bool(solved.summary.get("transient")))
    rows += solved.statements
    if solved.system.contacts:
        from fea.fem.thermal_contact import statements

        rows += statements(solved.system.contacts)
    rows += [Assumption(text=f"{n[0].upper()}{n[1:]}.", source="engine", topic="load") for n in notes]
    return rows


def _film_check(cooling: CoolingConditions, environment: Environment) -> Check:
    """Whether every film lies inside the published range of its correlation and of the fluid data, with a usable uncertainty."""
    outside, vague = [], []
    for i, film in cooling.films.items():
        if not all(c.in_range for c in film.correlations) or fluid_state(environment.fluid, film.film_temperature, environment.pressure).flags:
            outside.append(i)
        elif film.uncertainty > FILM_UNCERTAINTY_WARN:
            vague.append(i)
    worst = max(f.uncertainty for f in cooling.films.values())
    parts = []
    if outside:
        parts.append(f"{_names(outside)}: outside the published range of the correlation or of the fluid data.")
    if vague:
        parts.append(f"{_names(vague)}: no correlation really fits, so the film coefficient is a rough estimate.")
    text = " ".join(p[0].upper() + p[1:] for p in parts) or "Every film coefficient is inside the published range of its correlation."
    return Check(name="film_correlations", status="warn" if parts else "pass", value=worst, limit=FILM_UNCERTAINTY_WARN, unit="1",
                 message=f"{text} Largest stated uncertainty {100 * worst:.0f} %.", details={"outside_range": outside, "rough_estimate": vague})


def _scaled(cooling: CoolingConditions, side: float) -> list[Convection | Radiation]:
    """The conditions with every film moved to one end of its uncertainty (side -1 or +1); the low end keeps ``BAND_LOW_FLOOR``."""
    return [c.model_copy(update={"coefficient": c.coefficient * max(BAND_LOW_FLOOR, 1.0 + side * cooling.films[c.faces.ids[0]].uncertainty)})
            if isinstance(c, Convection) else c for c in cooling.conditions]


def _film_band(solve: StudyThermalSolve, cooling: CoolingConditions, peak: float, air: float) -> tuple[dict[str, float], Check]:
    """Highest temperature with all films low and all films high, and whether the spread is acceptable."""
    ends = []
    for side in (1.0, -1.0):
        solve(_scaled(cooling, side))
        ends.append(float(solve.temperature.max()))
    low, high = min(*ends, peak), max(*ends, peak)
    spread, limit = max(high - peak, peak - low), BAND_SHARE_WARN * abs(peak - air)
    check = Check(
        name="film_uncertainty", status="pass" if spread <= limit else "warn", value=spread, limit=limit, unit="K",
        message=f"The film coefficients alone put the highest temperature between {low - 273.15:.1f} and {high - 273.15:.1f} degC "
                f"(computed {peak - 273.15:.1f} degC). Mesh and material errors come on top.",
        details={"max_temperature_low": low, "max_temperature_high": high, "max_temperature": peak})
    return {"max_temperature_low": low, "max_temperature_high": high}, check


# ------------------------------------------------------------------ the run
def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Solved(NamedTuple):
    """What a solve hands to the result: the steady state, or the last state of a run in time with its steps."""

    cooling: CoolingConditions  # the films of the state
    system: Any  # its equations (``fea.fem.thermal.ThermalSystem``)
    temperature: np.ndarray  # K
    flux: np.ndarray  # W/m^2
    steps: list[ResultStep]
    checks: list[Check]  # heat balance, film iteration, film correlations and, when it was made, the film band
    heat: dict[str, Any]  # heat balance of the state, as the step's ``meta`` holds it
    given_off: dict[str, float]  # W that left through the films, by convection and by radiation
    own_off: dict[str, float]  # W that left through the study's own conditions, the same two
    film_solves: int  # thermal solves the films took
    summary: dict[str, Any]  # what the summary says beyond temperatures and heat: the band, and the time steps of a run in time
    states: tuple[CoolingConditions, ...]  # the films that were used, for the statements: ``cooling``, or those of every stored time
    statements: tuple[Assumption, ...] = ()  # what the solve itself assumed


class Apart:
    """Times a block that lies inside the solve stage under its own name, and takes its time out of the solve stage."""

    def __init__(self, run: Any, name: str):
        self._run, self._name = run, name

    def __enter__(self) -> None:
        self._began = time.perf_counter()

    def __exit__(self, *exc: object) -> None:
        spent, timings = time.perf_counter() - self._began, self._run.timings
        timings["solve"] = timings.get("solve", 0.0) - spent  # first, so that the stages stay listed in their order
        timings[self._name] = timings.get(self._name, 0.0) + spent


def heat_record(study: StudySpec, balance: Any, leaving: dict[int, tuple[float, float]]) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    """A heat balance as a step's ``meta`` holds it, and the heat (W) that left by convection and by radiation: through
    the films, and through the study's own conditions."""
    own_terms = len(study.thermal)
    by_condition = [{"source": "study" if e["index"] < own_terms else "environment", "kind": e["kind"],
                     "index": int(e["index"]) if e["index"] < own_terms else None, "ids": [int(i) for i in e["ids"]],
                     "power": float(e["power"])} for e in balance.by_condition]
    given_off = {kind: sum(part) for kind, part in zip(("convection", "radiation"), zip(*leaving.values(), strict=True), strict=True)}
    own_off = {kind: sum((-e["power"] for e in by_condition if e["source"] == "study" and e["kind"] == kind), 0.0) for kind in given_off}
    heat = {"heat_in": float(balance.power_in), "heat_out": float(balance.power_out), "imbalance": float(balance.imbalance),
            "relative": float(balance.relative), "by_condition": by_condition}
    if balance.by_contact:  # heat that stays inside the model: from faces_a to faces_b of each contact between separate meshes, W
        heat["by_contact"] = [{"contact": int(e["index"]), "faces_a": [int(i) for i in e["faces_a"]], "faces_b": [int(i) for i in e["faces_b"]],
                               "heat": float(e["power"])} for e in balance.by_contact]
    return heat, given_off, own_off


def environment_record(environment: Environment, cooling: CoolingConditions) -> dict[str, Any]:
    """The air side as a step's ``meta`` holds it, with the faces it cooled."""
    return {**environment.model_dump(mode="json"), "critical_reynolds": environment.critical_reynolds, "faces": sorted(cooling.films)}


def _solve_steady(run: Any, solve: StudyThermalSolve, first: CoolingConditions, films: Callable[..., CoolingConditions],
                  options: dict[str, Any], environment: Environment, geometry: GeometryModel) -> Solved:
    """The steady state: conduction and films repeated until they agree, then the heat balance and the film band.
    It is called inside the solve stage of ``run_cooling_study``."""
    from fea.fem import thermal, thermal_contact
    from fea.studies.gates import thermal_balance_gate
    from fea.studies.inhouse import heat_round_off, peak

    mesh, study, materials = run.mesh, run.study, run.materials
    settled: FilmIteration = iterate_film(
        solve, first, films, tolerance=options["film_tolerance"], max_iterations=options["film_max_iterations"],
        relaxation=options["film_relaxation"],
        on_iteration=lambda k, change: run.stage(min(0.7, 0.1 + 0.1 * k), f"film update {k}: temperatures moved {change:.2g} K"))
    surface = solve.finish()
    cooling, system, temperature = settled.cooling, solve.system, solve.temperature
    run.stage(0.75, "recovering heat flux and heat balance")
    with Apart(run, "recover"):
        flux = thermal.heat_flux_nodal(mesh, materials, temperature, rule_points=run.rule["conductivity"])
        reaction = thermal.reaction_heat(system, temperature)
        balance = thermal.heat_balance(system, temperature)
        leaving = solve.heat_leaving()
    band: dict[str, float] = {}
    band_checks: list[Check] = []
    if options["film_band"]:
        run.stage(0.8, "solving with the films at the ends of their uncertainty")
        with Apart(run, "film_band"):
            band, band_check = _film_band(solve, cooling, peak(temperature)[0], environment.air_temperature)
        band_checks = [band_check]
    heat, given_off, own_off = heat_record(study, balance, leaving)
    step = ResultStep(
        index=0, kind="thermal", value=1.0, label="steady heat transfer",
        node_fields={"temperature": temperature, "heat_flux": flux, "reaction_heat": reaction},
        meta={
            "environment": environment_record(environment, cooling),
            "films": _face_records(geometry, cooling, surface, solve, leaving),
            "film_iterations": settled.iterations, "film_history": [float(x) for x in settled.history],
            "film_tolerance": float(options["film_tolerance"]), "not_cooled": sorted(cooling.skipped),
            "heat_balance": heat, **band, **thermal_contact.step_meta(system.contacts, temperature),
        })
    checks = [thermal_balance_gate(balance.power_in, balance.power_out, round_off=heat_round_off(system, temperature)), settled.check,
              _film_check(cooling, environment), *band_checks]
    if system.contacts:
        checks.append(thermal_contact.contact_check(system.contacts, temperature))
    return Solved(cooling, system, temperature, flux, [step], checks, heat, given_off, own_off, settled.iterations,
                  {"transient": False, **band}, states=(cooling,))


def run_cooling_study(
    mesh: Mesh, study: StudySpec, materials: dict[int, Material], geometry: GeometryModel, *, workdir: Any = None,
    progress: Callable[[float, str], None] | None = None, cancel: Any = None,
) -> ResultSet:
    """Temperatures of parts cooled by still or moving air (or water), with the evidence for every film.

    The steady state, or with ``thermal_options.transient`` the history from ``thermal_options.initial_temperature``
    over the study's time options, in equal backward-Euler steps whose films follow the surface temperatures
    (``fea.cooling.transient``). ``geometry`` is the model the mesh was made from: face sizes and directions come from
    it. Without ``environment.faces`` every outer face that has no thermal condition of its own is cooled. ``progress``
    and ``cancel`` work as in ``fea.studies.run.run_study``. ``workdir`` is accepted for the common signature; nothing
    is written. Each step has ``temperature`` [K], ``heat_flux`` [W/m^2] and ``reaction_heat`` [W]; a run in time has
    one step per stored time.
    """
    from fea.studies.inhouse import Run, StudySolver, assemble, peak, solver_check

    early = _refusal(study)
    if early is not None and early[0] != "contact_conductance_missing":
        _refuse(early)  # a contact that gives no conductance is refused below, once the nodes of its faces are known
    if geometry is None:
        raise InputError("an electronics cooling study needs the geometry model", code="geometry_missing",
                         hint="pass the geometry model the mesh was made from")
    missing = [int(b) for b in mesh.body_ids() if int(b) not in materials]
    if missing:
        raise InputError(f"no material for body id(s) {missing}", code="missing_material")
    started, t0 = _now(), time.perf_counter()
    options = _options(study)
    _check_geometry(mesh, geometry)
    if not is_resolved(study):
        from fea.geometry.select import resolver_for

        study = resolve_study(study, *resolver_for(geometry))
        _refuse(_radiating_twice(study))  # only now are the faces of every condition known
    _check_contacts(mesh, study, early)

    run = Run(mesh, study, materials, progress=progress, cancel=cancel)
    run.options_used.update(options)
    run.stage(0.0, "finding the cooled faces")
    with run.timed("prepare"):
        extra = {} if options["critical_reynolds"] is None else {"critical_reynolds": options["critical_reynolds"]}
        environment = Environment.from_contract(study.environment, **extra)
        exposure = classify_surface(mesh)
        faces, exposed, notes = _cooled_faces(mesh, study, exposure)
        gaps = _gaps_by_heated_walls(geometry, mesh, _bodies_without_heat(study, geometry, exposure))
        films = film_reevaluator(geometry, faces, environment, holes=options["film_holes"], gaps=gaps)
        first = films(dict.fromkeys(faces, environment.air_temperature + STARTING_RISE_K))
        if not first.films:
            raise SelectionError("none of the faces can be cooled: they are all insides of holes",
                                 hint="no formula covers the air inside a hole; give those faces a convection condition instead, or set "
                                      "solver.extra film_holes to 'external' for a ceiling")
    if study.supports or study.loads:
        run.note("supports and mechanical loads play no part in a cooling study")

    solver = StudySolver(run)
    try:
        run.stage(0.1, "assembling the conduction system")
        with run.timed("assemble"):
            conductivity = assemble(run, "conductivity")
            capacity = assemble(run, "capacity") if study.thermal_options.transient else None
            run.release_gpu()  # the solve may need the card
            solve = StudyThermalSolve(mesh, study, materials, first.films, exposed=exposed, solve=solver.solve,
                                      rule_points=run.rule["conductivity"], tolerance=RADIATION_SHARE * options["film_tolerance"],
                                      conductivity=conductivity)
        with run.timed("solve"):
            if study.thermal_options.transient:
                from fea.cooling.transient import solve_in_time

                solved = solve_in_time(run, solve, films, options, environment, geometry, capacity)
            else:
                solved = _solve_steady(run, solve, first, films, options, environment, geometry)
    finally:
        solver.close()
        run.release_gpu()
    system, temperature, flux, heat, given_off, own_off = solved.system, solved.temperature, solved.flux, solved.heat, solved.given_off, solved.own_off

    checks = [solver_check(solver), *solved.checks]
    parts, cavity = _parts_check(mesh, exposure, system.contacts), _cavity_check(exposure)
    checks += [found for found in (parts, cavity) if found is not None]

    main = solver.main
    solve_device = solver.device_of(main) if main is not None else "cpu"  # the card that ran it, not the configured one
    assembly_device = run.assembly_device_used
    device = next((d for d in (solve_device, assembly_device) if d != "cpu"), "cpu")
    for record in solver.records:
        for text in record["notes"]:
            run.note(f"linear solver: {text}")
    for text in [*notes, *system.notes]:
        run.note(text)
    unread = sorted(str(k) for k in study.solver.extra if k not in run.options_used)
    if unread:
        run.note(f"solver.extra: {', '.join(unread)} was not used by this cooling study")
    import scipy

    import fea

    provenance = Provenance(
        backend="inhouse-cpu" if device == "cpu" else "inhouse-gpu", linear_solver=main["backend"] if main else None,
        precision=main["precision"] if main else None, device=device, assembly_device=assembly_device, solve_device=solve_device,
        iterations=sum(int(r["iterations"]) for r in solver.records), residual=max((r["residual"] for r in solver.records), default=None),
        n_nodes=mesh.n_nodes, n_elements=mesh.n_tets, n_dof=mesh.n_nodes,
        timings={**{k: float(v) for k, v in run.timings.items()}, "total": time.perf_counter() - t0},
        versions={"fea": fea.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        started=started, finished=_now(), notes=run.notes, study_type=StudyType.ELECTRONICS_COOLING.value,
        options=run.options_used, film_iterations=solved.film_solves, linear_solves=sum(int(r["n_solves"]) for r in solver.records))
    q, q_node = peak(np.linalg.norm(flux, axis=1))
    hottest, hottest_node = peak(temperature)
    summary = {
        "study_type": StudyType.ELECTRONICS_COOLING.value, "backend": provenance.backend, "n_nodes": mesh.n_nodes,
        "n_elements": mesh.n_tets, "n_dof": mesh.n_nodes, "max_temperature": hottest, "max_temperature_node": hottest_node,
        "min_temperature": float(temperature.min()), "min_temperature_node": int(np.argmin(temperature)), "max_heat_flux": q,
        "max_heat_flux_node": q_node, "heat_in": heat["heat_in"], "heat_out": heat["heat_out"],
        "heat_imbalance_relative": heat["relative"], "heat_by_convection": given_off["convection"] + own_off["convection"],
        "heat_by_radiation": given_off["radiation"] + own_off["radiation"],
        # the share of these two that the study's own conditions carry, not the environment
        "heat_by_own_conditions": own_off, "film_iterations": solved.film_solves, **solved.summary,
        **({"heat_by_contact": heat["by_contact"]} if "by_contact" in heat else {}),
    }
    return ResultSet(study=study.model_dump(mode="json"), steps=solved.steps, provenance=provenance, summary=summary, checks=checks,
                     assumptions=_assumptions(study, mesh, geometry, materials, solved, notes, provenance, parts, cavity))
