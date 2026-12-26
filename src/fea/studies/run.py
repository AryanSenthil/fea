"""One call that runs a study end to end: ``run_study(mesh, study, materials) -> ResultSet``.

The call picks the backend (the argument, else the study's, else the named tables ``AUTO_BACKEND`` and
``AUTO_BACKEND_EXPLICIT``), runs the platform's own engines or CalculiX, fills the provenance honestly and
attaches the confidence card. ``supported()`` says, per study type and backend, whether a run is possible and
why not when it is not.

Events in time (``dynamic``, ``quasi_static``) are routed by ``transient.scheme``: the in-house solver for them
is explicit only, so the implicit scheme goes to CalculiX and the explicit one to
``fea.explicit.study.run_explicit_study`` first.

In-house contact rule: bodies that share nodes are already joined, so a bonded contact between faces that
share their nodes needs nothing. Any other contact is refused and points at the CalculiX backend. Bodies that
touch without sharing nodes, with no contact between them, are not connected at all: each moves and conducts
on its own, and a body left without supports is reported as not held.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import logging
import math
import platform
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from fea.core.errors import FeaError, InputError, JobCancelled, NotSupportedError
from fea.core.geometry import GeometryModel
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import Assumption, Check, Provenance, ResultSet
from fea.core.study import (
    MeshRecipe,
    StudySpec,
    StudyType,
    TemperatureFromResult,
    added_inputs,
    is_resolved,
    refuse_unhandled,
)
from fea.studies.gates import SYMMETRY, percent_text

log = logging.getLogger(__name__)

__all__ = ["AUTO_BACKEND", "AUTO_BACKEND_EXPLICIT", "BACKENDS", "JOINS", "Support", "run_study", "supported"]

BACKENDS = ("inhouse", "ccx")

#: ``backend="auto"``: the backends tried for each study type, in order; the first that can run the study is
#: used and the choice is written into the provenance notes. A suggestion: the owner can change the table.
AUTO_BACKEND: dict[StudyType, tuple[str, ...]] = {
    StudyType.STATIC: ("inhouse",),
    StudyType.MODAL: ("inhouse",),
    StudyType.BUCKLING: ("inhouse",),
    StudyType.THERMAL: ("inhouse",),
    StudyType.THERMAL_STRESS: ("inhouse",),
    StudyType.NONLINEAR_STATIC: ("inhouse", "ccx"),
    StudyType.QUASI_STATIC: ("ccx",),
    StudyType.DYNAMIC: ("ccx",),
    StudyType.ELECTRONICS_COOLING: ("inhouse",),
}
#: The rows used in place of the ones above when the study's ``transient.scheme`` is "explicit".
AUTO_BACKEND_EXPLICIT: dict[StudyType, tuple[str, ...]] = {
    StudyType.QUASI_STATIC: ("inhouse", "ccx"),
    StudyType.DYNAMIC: ("inhouse", "ccx"),
}

#: Pieces written elsewhere, loaded on first use: ``(module, function)``. A missing one is reported with a
#: stable code, never worked around.
JOINS: dict[str, tuple[str, str]] = {
    "ccx": ("fea.ccx.solve", "run_ccx_study"),
    "thermal_stress": ("fea.fem.thermoelastic", "solve_thermal_stress"),
    "nonlinear": ("fea.nonlinear.study", "run_nonlinear_study"),
    "nonlinear_supported": ("fea.nonlinear.study", "supported"),
    "cooling": ("fea.cooling.study", "run_cooling_study"),
    "cooling_supported": ("fea.cooling.study", "supported"),
    "explicit": ("fea.explicit.study", "run_explicit_study"),
    "explicit_supported": ("fea.explicit.study", "supported"),
    "card": ("fea.studies.evidence", "card_for_result"),
}

#: Study types CalculiX runs through ``fea.ccx.solve.run_ccx_study``.
CCX_TYPES = frozenset(StudyType) - {StudyType.ELECTRONICS_COOLING}
#: Study types the in-house linear runners of ``fea.studies.inhouse_*`` solve.
INHOUSE_LINEAR_TYPES = frozenset({StudyType.STATIC, StudyType.MODAL, StudyType.BUCKLING, StudyType.THERMAL,
                                  StudyType.THERMAL_STRESS})
#: Study types handed to the explicit dynamics adapter when ``transient.scheme`` is "explicit"; it has the last
#: word on each study (``fea.explicit.study.supported``).
EXPLICIT_TYPES = frozenset({StudyType.DYNAMIC, StudyType.QUASI_STATIC})
#: Code of the explicit engine's refusal of a pressure that follows the deformed surface (``fea.explicit.study_plan``).
FOLLOWER_PRESSURE = "follower_pressure_not_supported"
#: Code of the cell when the cooling adapter says it does not cover a study. ``run_study`` then lets the adapter
#: raise its own error, which names the exact reason (no environment, transient, a sliding contact).
COOLING_REFUSED = "cooling_study_not_supported"
#: Name of the note check added when the confidence card is not built.
CHECK_CARD = "confidence_card"
#: Name of the check, and of the provenance field, that list the settings a run did not use; ``fea.ccx.solve`` writes the same names.
CHECK_UNUSED = "settings_not_used"
#: Code of the in-house refusal of a thermal stress study that asks for a transient (CalculiX runs it).
TRANSIENT_THERMAL_STRESS = "transient_thermal_stress"
#: Written into every modal result of a supported body, so that anyone who sets the two backends side by side
#: reads why their participation factors differ (measured: 9e-5 to 8e-4 on the bending modes of a clamped beam;
#: with the supported nodes left out of the in-house unit motion too, the two agree to 1.2e-7).
PARTICIPATION_NOTES = {
    "inhouse": "modal participation: the unit motion moves the whole body, supported nodes included (what a base "
               "excitation does); CalculiX leaves the supported nodes out, so its participation factors and "
               "effective masses differ slightly from these on the same mesh",
    "ccx": "modal participation: CalculiX leaves the supported nodes out of the unit motion; the in-house backend "
           "moves the whole body (what a base excitation does), so its participation factors and effective masses "
           "differ slightly from these on the same mesh",
}
#: Name of the note on a result that was computed while the program's own files were newer than the program in memory.
CHECK_CODE = "program_files_changed"
#: The failed check on the partial result of a run that stopped early (the explicit adapter writes its own).
CHECK_COMPLETED = "run_completed"

ProgressFn = Callable[[float, str], None]


@dataclass(frozen=True)
class Support:
    """Whether one backend can run one study type: ``status`` is "yes", "no" or "pending", with the reason."""

    status: Literal["yes", "no", "pending"]
    reason: str
    code: str | None = None  # the stable code ``run_study`` raises with when status is not "yes"
    hint: str | None = None
    setup_error: bool = False  # the study itself is wrong (``InputError``), not merely out of this backend's reach


# ---------------------------------------------------------------------------------------------------
# Joins
# ---------------------------------------------------------------------------------------------------


def _join(key: str) -> Any:
    """The function of a join, or None when its module (or the function) is not there yet."""
    module_name, attribute = JOINS[key]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if module_name == missing or module_name.startswith(missing + "."):
            return None
        raise  # the module exists and one of its own imports failed: that is an error, not a pending piece
    return getattr(module, attribute, None)


def _expected(key: str) -> str:
    module_name, attribute = JOINS[key]
    return f"{module_name}.{attribute}"


# ---------------------------------------------------------------------------------------------------
# What is supported
# ---------------------------------------------------------------------------------------------------


def _ccx_executable(build: str) -> Path:
    from fea.core.config import settings

    s = settings()
    return s.ccx_multisolver if build == "multisolver" else s.ccx_conda


def _ccx_cell(study_type: StudyType, study: StudySpec | None, given_temperature: bool = False) -> Support:
    if given_temperature:  # CalculiX solves the temperatures of a thermal stress study itself
        return Support("no", "temperature= gives the temperatures of a thermal stress study to the in-house solver; "
                             "the CalculiX path solves them itself and does not read it",
                       "ccx_given_temperature", "use backend 'inhouse', or leave temperature out", setup_error=True)
    if study_type not in CCX_TYPES:
        return Support("no", f"CalculiX has no {study_type.value} study", "study_type_not_supported",
                       "use backend 'inhouse' for this study type")
    if _join("ccx") is None:
        return Support("pending", f"the CalculiX study runner {_expected('ccx')} is not present",
                       "ccx_runner_missing", "use backend 'inhouse' where it covers the study type")
    build = study.solver.ccx_build if study is not None else "multisolver"
    exe = _ccx_executable(build)
    if not exe.is_file():
        return Support("no", f"the CalculiX executable ({build} build) is not installed at {exe}",
                       "ccx_not_installed", "install it with the project's setup, or use backend 'inhouse'")
    if study is not None and study_type is StudyType.QUASI_STATIC and _scheme(study) == "explicit":
        return Support("no", "CalculiX solves a quasi-static event implicitly", "ccx_scheme_not_supported",
                       "set transient.scheme to 'implicit', or use backend 'inhouse' for the explicit scheme")
    ask = getattr(sys.modules.get(_join("ccx").__module__), "refusals", None)
    if study is not None and ask is not None and (reasons := ask(study)):
        return Support("no", f"CalculiX cannot run this study as asked: {'; '.join(reasons)}", "ccx_input_not_supported",
                       "remove it from the study, or use backend 'inhouse'")
    if study is not None and study.contacts and study_type in INHOUSE_LINEAR_TYPES:
        # the deck writer refuses it (fea.ccx.steps_linear): said here, the table, the check and the run agree
        kind = study.contacts[0].kind
        hint = _linear_contact_hint(study_type, True) if kind != "bonded" else (
            "remove the contact where the bodies share their nodes: they are one piece already, and the in-house solver "
            "(solver.backend 'auto') takes a bonded contact on shared nodes as it is. Where they do not, "
            + _linear_contact_hint(study_type, False))
        return Support("no", f"CalculiX cannot run this study as asked: contact 0 is {kind}, and CalculiX takes a contact in "
                             f"its nonlinear steps only, not in a {study_type.value} study", "ccx_input_not_supported", hint)
    return Support("yes", "CalculiX runs it, on the CPU")


def _inhouse_cell(study_type: StudyType, study: StudySpec | None, mesh: Mesh | None,
                  materials: Mapping[int, Material] | None = None, given_temperature: bool = False) -> Support:
    if study_type in INHOUSE_LINEAR_TYPES:
        if study_type is StudyType.THERMAL_STRESS and _join("thermal_stress") is None:
            return Support("pending", f"the thermal stress engine {_expected('thermal_stress')} is not present",
                           "thermal_stress_missing", "use backend 'ccx' for thermal stress")
        if (study_type is StudyType.THERMAL_STRESS and study is not None and study.thermal_options.transient
                and not given_temperature):
            return Support("no", "the in-house thermal stress chain solves the steady temperatures, and the study "
                                 "asks for a transient", TRANSIENT_THERMAL_STRESS,
                           "use backend 'ccx', or run the transient as a thermal study and pass the temperatures of "
                           "the time you want as temperature=")
        if study is not None and study.contacts:
            problem = _contact_problem(study, mesh)
            if problem is not None:
                return problem
        if study is not None and (unread := [text for name, text in added_inputs(study).items() if name not in LINEAR_INPUTS]):
            return Support("no", f"the in-house linear solver cannot use {', '.join(unread)}", "input_not_supported",
                           "remove it from the study, or choose an engine that supports it")
        if study is not None and (bad := _bad_size_options(study)) is not None:
            return bad
        return Support("yes", "the in-house solver of the platform runs it")
    if study_type is StudyType.NONLINEAR_STATIC:
        if _join("nonlinear") is None:
            return Support("pending", f"the nonlinear study adapter {_expected('nonlinear')} is not present",
                           "nonlinear_adapter_missing", "use backend 'ccx' for nonlinear static")
        check = _join("nonlinear_supported")
        if study is not None and check is not None:
            known = {k: v for k, v in (("mesh", mesh), ("materials", materials)) if v is not None}
            ok, reason = check(study, **known)  # the mesh and the materials let the adapter say more
            if not ok:
                return Support("no", f"the in-house nonlinear solver does not cover this study: {reason}",
                               "nonlinear_study_not_supported", "change the study as the reason says, or use backend 'ccx'")
        return Support("yes", "the in-house nonlinear solver runs it")
    if study_type is StudyType.ELECTRONICS_COOLING:
        if _join("cooling") is None:
            return Support("pending", f"the electronics cooling adapter {_expected('cooling')} is not present",
                           "cooling_adapter_missing", "no other backend runs electronics cooling")
        check = _join("cooling_supported")
        if study is not None and check is not None:
            ok, reason = check(_as_inhouse(study))
            if not ok:
                hint = getattr(sys.modules.get(check.__module__), "refusal_hint", None)
                return Support("no", f"the electronics cooling adapter does not cover this study: {reason}",
                               COOLING_REFUSED, (hint(_as_inhouse(study)) if hint is not None else "") or "no other backend runs electronics cooling")
        if study is not None and (bad := _bad_size_options(study)) is not None:  # its conduction solve reads them too
            return bad
        return Support("yes", "the in-house cooling engine runs it: it works out the film coefficients from the shape of the part "
                              "and solves the heat conduction, so it reads the geometry of the part as well as the mesh")
    if study_type in EXPLICIT_TYPES:
        return _explicit_cell(study_type, study, mesh, materials)
    return Support("no", f"the platform has no in-house {study_type.value} solver", "study_type_not_supported",
                   "use backend 'ccx' for this study type")


def _bad_size_options(study: StudySpec) -> Support | None:
    """The refusal for a bad value of an in-house size option (``small_system_dofs`` and the like), or None.

    The run refuses the same value by the same rule (``fea.studies.inhouse.Run.option``); judged here, the check
    before the run says so, as it does for the options of the nonlinear and the cooling engines.
    """
    from fea.studies.inhouse import size_option_problems

    problems = size_option_problems(study.solver.extra)
    if not problems:
        return None
    return Support("no", "; ".join(problems), "bad_option",
                   "give a whole number, zero or more, or leave the option out to get its default", setup_error=True)


def _scheme(study: StudySpec) -> str:
    """The time integration scheme the study asks for ("implicit" when it has no time options)."""
    return study.transient.scheme if study.transient is not None else "implicit"


def _explicit_cell(study_type: StudyType, study: StudySpec | None, mesh: Mesh | None,
                   materials: Mapping[int, Material] | None) -> Support:
    """Events in time on the in-house path: explicit only, through the explicit dynamics adapter."""
    if _join("explicit") is None:
        return Support("pending", f"the in-house explicit dynamics adapter {_expected('explicit')} is not built yet",
                       "explicit_dynamics_pending", f"use backend 'ccx' for a {study_type.value} study")
    if study is None:
        return Support("yes", "the in-house explicit dynamics engine runs it when transient.scheme is "
                              "'explicit' (the implicit scheme is CalculiX's); a study is judged when it is given")
    if _scheme(study) != "explicit":
        return Support("no", f"the in-house solver for a {study_type.value} study is explicit, and this study asks "
                             "for the implicit scheme", "implicit_scheme_not_supported",
                       "use backend 'ccx', or set transient.scheme to 'explicit'")
    check = _join("explicit_supported")
    if check is not None:
        known = {k: v for k, v in (("mesh", mesh), ("materials", materials)) if v is not None}
        ok, reason = check(_as_inhouse(study), **known)
        if not ok:
            problems = _explicit_problems(_as_inhouse(study), known)
            if problems and all(getattr(p, "code", None) == FOLLOWER_PRESSURE for p in problems):
                # the one thing in the way has a setting that removes it: said with the reason, which is all that an
                # automatic choice keeps of an engine it passed over
                reason += ("; that is all this engine refuses here: with nonlinear.pressure = 'dead' (the pressure keeps its first "
                           "direction and area) it runs the study")
            return Support("no", f"the in-house explicit dynamics solver does not cover this study: {reason}",
                           "explicit_study_not_supported", _explicit_hint(problems))
    return Support("yes", "the in-house explicit dynamics engine runs it")


def _explicit_problems(study: StudySpec, known: Mapping[str, Any]) -> list[Any]:
    """What stands in the way of an event on the explicit engine, as the engine's own plan lists it (code, reason, hint)."""
    plan = getattr(sys.modules.get(_join("explicit_supported").__module__), "plan_study", None)
    return list(plan(study, known.get("mesh"), known.get("materials")).problems) if plan is not None else []


def _explicit_hint(problems: list[Any]) -> str:
    """What to do about an event the explicit engine refuses: change that input, and how. Another backend is named only by the
    engine's own hint, where the input is right and only this engine lacks it: CalculiX takes no rigid wall and no wrong value."""
    hints = [p.hint for p in problems if p.hint]
    return "remove or change that input" + (f": {'; '.join(dict.fromkeys(hints))}" if hints else "")


def _as_inhouse(study: StudySpec) -> StudySpec:
    """The study as the in-house adapters must read it when the caller's ``backend`` argument overrides its own."""
    if study.solver.backend != "ccx":
        return study
    return study.model_copy(update={"solver": study.solver.model_copy(update={"backend": "inhouse"})})


def _cell(study_type: StudyType, backend: str, study: StudySpec | None = None, mesh: Mesh | None = None,
          materials: Mapping[int, Material] | None = None, given_temperature: bool = False) -> Support:
    if backend == "ccx":
        return _ccx_cell(study_type, study, given_temperature)
    return _inhouse_cell(study_type, study, mesh, materials, given_temperature)


def supported(study: StudySpec | None = None, mesh: Mesh | None = None,
              materials: Mapping[int, Material] | None = None) -> dict[str, dict[str, Support]]:
    """Per study type and backend ("inhouse", "ccx"): "yes", "no" or "pending", with the reason.

    With a ``study`` its own type is judged for that study (its contacts, its transient flag, what the
    nonlinear and cooling adapters say about it); with its ``mesh`` too, bonded contacts are checked for shared
    nodes; ``materials`` (by body id) let the nonlinear adapter check what it needs of them.
    """
    table: dict[str, dict[str, Support]] = {}
    for study_type in StudyType:
        own = study if study is not None and StudyType(study.type) is study_type else None
        more = (mesh, materials) if own is not None else (None, None)
        table[study_type.value] = {b: _cell(study_type, b, own, *more) for b in BACKENDS}
    return table


# ---------------------------------------------------------------------------------------------------
# Contacts on the in-house path
# ---------------------------------------------------------------------------------------------------


def _linear_contact_hint(study_type: StudyType, sliding: bool, shared: bool = False) -> str:
    """What to do about a contact in a linear study type, which no engine takes there.

    CalculiX has contact in its nonlinear steps only, so backend 'ccx' is no way out of a static, modal, buckling,
    thermal or thermal stress study. The ways that work: bodies that are joined share their nodes (a conformal mesh) and
    need no contact; a static study with a real contact becomes a nonlinear_static study, which CalculiX runs.
    ``sliding``: the contact is not bonded. ``shared``: its two sides share nodes in the mesh at hand.
    """
    static = study_type is StudyType.STATIC
    if not sliding:
        return ("mesh the bodies with mesh.conformal_interfaces true, so that they share their nodes there and are one piece"
                + (", or use a nonlinear_static study with this contact: CalculiX ties the faces there" if static else ""))
    joined = ("remove the contact: bodies that share their nodes are one piece already" if shared else
              "mesh them with mesh.conformal_interfaces true, so that they share their nodes there, and remove the contact")
    if static:
        apart = " on a mesh made with conformal_interfaces=False, so that each side has its own nodes" if shared else ""
        return f"use a nonlinear_static study with this contact{apart}: it runs on CalculiX. Or, if the bodies are joined there, {joined}"
    return f"no engine takes a sliding contact in a {study_type.value} study. If the bodies are joined there, {joined}"


def _contact_problem(study: StudySpec, mesh: Mesh | None) -> Support | None:
    """Why the in-house path cannot honour the study's contacts, or None when every one of them needs nothing.

    The in-house path has no contact at all. A bonded contact between faces that share their nodes (a conformal
    interface) is already satisfied by the mesh. A sliding contact between faces that share nodes is a setup
    error on any backend: the two sides are one mesh there and cannot slide or separate. The hints name what works
    in a linear study type (``_linear_contact_hint``): CalculiX refuses every contact there too.
    """
    study_type = StudyType(study.type)
    for index, contact in enumerate(study.contacts):
        common = smaller = None
        if mesh is not None:
            a = mesh.face_nodes(list(contact.faces_a.ids))
            b = mesh.face_nodes(list(contact.faces_b.ids))
            common, smaller = int(np.intersect1d(a, b, assume_unique=True).size), int(min(a.size, b.size))
        if contact.kind != "bonded":
            if common:
                return Support(
                    "no", f"contact {index} is {contact.kind}, and its two sides share {common} of {smaller} nodes: "
                          "they are one mesh there and cannot slide or separate",
                    "contact_on_shared_nodes", _linear_contact_hint(study_type, True, shared=True), setup_error=True)
            return Support("no", f"contact {index} is {contact.kind}: the in-house path has no contact",
                           "contact_not_supported", _linear_contact_hint(study_type, True))
        if common is not None and common < smaller:
            return Support(
                "no", f"bonded contact {index} joins faces that do not share their nodes ({common} of {smaller} nodes "
                      "are common): the in-house path has no tie between separate meshes",
                "contact_not_supported", _linear_contact_hint(study_type, False))
    return None


# ---------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _json_safe(value: Any) -> Any:
    """Plain Python numbers, lists and dicts; a number that is not finite becomes None."""
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def _threads(study: StudySpec, recorded: Any) -> int:
    """Threads the linear solver reported, else the count a CPU solver of this study would get."""
    from fea.studies.inhouse import solver_threads

    return int(recorded) if recorded else solver_threads(study.solver.threads)


def _versions() -> dict[str, str]:
    """Versions of the packages this run could have used: only those already loaded, so nothing is imported here."""
    import scipy

    import fea

    out = {"fea": fea.__version__, "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    for name in ("skfem", "cupy", "warp", "nvmath", "sksparse", "pyamg", "pydantic"):
        module = sys.modules.get(name)
        version = getattr(module, "__version__", None) if module is not None else None
        if version:
            out[name] = str(version)
    return out


def _peak_memory() -> int | None:
    """Peak memory of this process so far, in bytes (Windows: peak working set); None when the system does not say."""
    try:
        import psutil

        info = psutil.Process().memory_info()
    except Exception:  # a missing counter must not lose a result
        return None
    value = getattr(info, "peak_wset", None)
    return int(value) if value else None


def _pick_backend(study: StudySpec, backend: str | None, mesh: Mesh, materials: Mapping[int, Material],
                  given_temperature: bool = False) -> tuple[str, Support, list[str]]:
    """The backend to run, its support cell, and the notes that explain an automatic choice."""
    asked = backend if backend is not None else study.solver.backend
    study_type = StudyType(study.type)
    if asked != "auto":
        if asked not in BACKENDS:
            raise InputError(f"unknown backend '{asked}'", code="backend_unknown",
                             hint=f"choices: auto, {', '.join(BACKENDS)}")
        return asked, _cell(study_type, asked, study, mesh, materials, given_temperature), []
    notes: list[str] = []
    row = AUTO_BACKEND[study_type]
    if _scheme(study) == "explicit":
        row = AUTO_BACKEND_EXPLICIT.get(study_type, row)
    cells = [(name, _cell(study_type, name, study, mesh, materials, given_temperature)) for name in row]
    for name, cell in cells:
        if cell.status == "yes":
            notes.insert(0, f"backend 'auto' chose '{name}' for a {study_type.value} study")
            return name, cell, notes
        notes.append(f"backend 'auto' passed over '{name}': {cell.reason}")
    name, cell = cells[0]
    return name, cell, notes


def _refuse(study_type: StudyType, backend: str, cell: Support, notes: list[str]) -> FeaError:
    kind = InputError if cell.setup_error else NotSupportedError
    return kind(
        f"a {study_type.value} study cannot run on backend '{backend}': {cell.reason}",
        code=cell.code or "study_type_not_supported", hint=cell.hint,
        details={"study_type": study_type.value, "backend": backend, "status": cell.status, "tried": notes},
    )


# ---------------------------------------------------------------------------------------------------
# In-house runs
# ---------------------------------------------------------------------------------------------------


def _inhouse_runner(study_type: StudyType) -> Callable[[Any], Any]:
    if study_type is StudyType.THERMAL:
        from fea.studies.inhouse_thermal import run_thermal

        return run_thermal
    from fea.studies import inhouse_structural as structural

    return {StudyType.STATIC: structural.run_static, StudyType.MODAL: structural.run_modal,
            StudyType.BUCKLING: structural.run_buckling, StudyType.THERMAL_STRESS: structural.run_thermal_stress}[study_type]


def _check_materials(mesh: Mesh, materials: Mapping[int, Material]) -> None:
    missing = [int(b) for b in mesh.body_ids() if int(b) not in materials]
    if missing:
        raise InputError(f"no material for body id(s) {missing}", code="missing_material",
                         hint="pass materials as a dict keyed by body id that covers every body of the mesh")


#: Names of ``fea.core.study.added_inputs`` the in-house linear runners use; any other one is refused, never left out.
LINEAR_INPUTS = frozenset({"loads.moment", "loads.temperature_linear", "loads.temperature_result",
                           "supports.edge_displacement", "thermal.view_factor"})


def _run_inhouse(mesh: Mesh, study: StudySpec, materials: dict[int, Material], *, progress: ProgressFn | None,
                 cancel: Any, temperature: Any, temperatures: Mapping[str, Any] | None, notes: list[str],
                 carry: dict[str, Any]) -> ResultSet:
    """Run one of the in-house linear runners; ``carry`` takes what the confidence card can reuse (the stress
    error estimate), so that the card does not compute it again."""
    from fea.studies.assumptions import collect_assumptions
    from fea.studies.inhouse import Run

    started, t0 = _now(), time.perf_counter()
    study_type = StudyType(study.type)
    refuse_unhandled(study, "the in-house linear solver", handled=LINEAR_INPUTS)
    effective = study
    if study.contacts:  # every one of them is a bonded contact between faces that share nodes: nothing to add
        effective = study.model_copy(update={"contacts": []})
        notes = [*notes, f"{len(study.contacts)} bonded contact(s) join faces that share their nodes: the bodies "
                         "are already one mesh there, so nothing was added"]
    run = Run(mesh, effective, materials, progress=progress, cancel=cancel, temperature=temperature, temperatures=temperatures)
    run.notes.extend(notes)
    try:
        output = _inhouse_runner(study_type)(run)
        run.check_cancel()  # a cancel that arrived during the last stage still stops the run
    finally:
        run.release_gpu()

    carry["estimate"] = output.estimate
    solver = output.solver
    main = solver.main if solver is not None else None
    records = solver.records if solver is not None else []
    for record in records:
        for text in record["notes"]:
            run.note(f"linear solver: {text}")  # the solver names its own target and the tolerance asked for (fea.solvers.api)
        if record["notes_not_kept"]:
            run.note(f"linear solver: {record['notes_not_kept']} further notes of the same kinds were not kept")
    assembly_device = run.info.pop("assembly_device", None) or run.assembly_device_used
    solve_device = solver.device_of(main) if main is not None else "cpu"  # the card that ran it, not the setting
    on_gpu = [d for d in (solve_device, assembly_device) if d != "cpu"]
    backward = [r["backward_error"] for r in records if r["backward_error"] is not None]
    timings = {k: float(v) for k, v in run.timings.items()}
    timings["total"] = time.perf_counter() - t0
    provenance = Provenance(
        backend="inhouse-gpu" if on_gpu else "inhouse-cpu",
        linear_solver=main["backend"] if main is not None else None,
        precision=main["precision"] if main is not None else None,
        device=on_gpu[0] if on_gpu else "cpu",
        iterations=int(sum(r["iterations"] for r in records)) if records else None,
        residual=max((r["residual"] for r in records), default=None),
        n_nodes=mesh.n_nodes, n_elements=mesh.n_tets, n_dof=int(output.n_dof),
        timings=timings, versions=_versions(), started=started, finished=_now(), notes=list(run.notes),
        # further fields (the model allows them)
        study_type=study_type.value,
        fallback_from=main["fallback_from"] if main is not None else None,
        backward_error=max(backward) if backward else None,
        assembly_device=assembly_device, solve_device=solve_device,
        threads=_threads(study, main["threads"] if main is not None else None),
        integration=study.solver.integration,
        integration_points=run.info.pop("integration_points", None) or dict(run.rule),
        options=_json_safe(run.options_used),
        linear_systems=_json_safe([{k: v for k, v in r.items() if k != "notes"} for r in records]),
        peak_process_memory_bytes=_peak_memory(),
        **_json_safe(run.info),
    )
    summary = {"study_type": study_type.value, "backend": provenance.backend, "n_nodes": mesh.n_nodes,
               "n_elements": mesh.n_tets, "n_dof": int(output.n_dof), **output.summary}
    return ResultSet(
        study=study.model_dump(mode="json"), steps=output.steps, provenance=provenance, summary=_json_safe(summary),
        checks=output.checks,
        assumptions=collect_assumptions(study, mesh=mesh, materials=materials, provenance=provenance,
                                        modes_found=output.summary.get("n_modes") if study_type is StudyType.MODAL else None),
    )


# ---------------------------------------------------------------------------------------------------
# Runs handed to other pieces
# ---------------------------------------------------------------------------------------------------


def _run_ccx(mesh: Mesh, study: StudySpec, materials: dict[int, Material], *, workdir: Any,
             progress: ProgressFn | None, cancel: Any, temperatures: Mapping[str, Any] | None = None) -> ResultSet:
    run_ccx_study = _join("ccx")
    more = {} if temperatures is None else {"temperatures": temperatures}
    if workdir is not None:
        return run_ccx_study(mesh, study, materials, workdir=workdir, progress=progress, cancel=cancel, **more)
    with tempfile.TemporaryDirectory(prefix="fea_ccx_", ignore_cleanup_errors=True) as folder:
        return run_ccx_study(mesh, study, materials, workdir=folder, progress=progress, cancel=cancel, keep_files=False, **more)


def _ccx_stress_error(result: ResultSet, mesh: Mesh, study: StudySpec, materials: dict[int, Material]) -> Any:
    """The Zienkiewicz-Zhu estimate of a static CalculiX run, put on its last step as the in-house runner does; None without one."""
    from fea.studies.inhouse import ERROR_ESTIMATE

    step = result.steps[-1] if result.steps else None
    stress_ip = step.elem_fields.get("stress_ip") if step is not None else None
    if StudyType(study.type) not in (StudyType.STATIC, StudyType.THERMAL_STRESS) or stress_ip is None:
        return None
    if not study.solver.extra.get("error_estimate", ERROR_ESTIMATE) or not np.isfinite(stress_ip).all():
        return None  # the card says what a stress that is not finite means
    from fea.fem.error import zz_estimate

    estimate = zz_estimate(mesh, materials, stress_ip)
    step.elem_fields["stress_error"] = estimate.stress_error
    step.meta["stress_error_relative"] = result.summary["stress_error_relative"] = float(estimate.relative_error)
    return estimate


def _run_cooling(mesh: Mesh, study: StudySpec, materials: dict[int, Material], geometry: Any, *, workdir: Any,
                 progress: ProgressFn | None, cancel: Any) -> ResultSet:
    if geometry is None:
        raise InputError("an electronics cooling study needs the geometry model", code="geometry_missing",
                         hint="pass geometry=<the GeometryModel the mesh was made from> to run_study")
    return _join("cooling")(mesh, _as_inhouse(study), materials, geometry, workdir=workdir, progress=progress,
                            cancel=cancel)


def _note_for_the_card(result: ResultSet, mesh: Mesh, study: StudySpec, temperatures: Mapping[str, Any] | None) -> None:
    """Leave in the last step what the confidence card asks of the run and the study does not say, where the runner did not.

    ``BONDS_TIED``: CalculiX kept every bond as a ``*TIE`` and each tied nodes; its runner can have made them as tied contact by itself. ``CHANGE_RANGE``: the range of the
    temperature change that was passed to the solver, which tells whether it was even. The temperatures of another result are not in the study, and those in the result of
    CalculiX were read back from its file with 6 digits."""
    from fea.fem.loads import temperature_change_field
    from fea.studies.stress_error import BONDS_TIED, CHANGE_RANGE, change_ranges

    ties = _check_the_ties(result, mesh, study)
    if ties and all(tie.tied for tie in ties) and {row.get("method") for row in result.provenance.contact_methods} <= {"tie", "shared_nodes"}:
        result.steps[-1].meta[BONDS_TIED] = True
    if not result.steps or not temperatures or not any(isinstance(x, TemperatureFromResult) for x in study.loads) or CHANGE_RANGE in result.steps[-1].meta:
        return
    result.steps[-1].meta[CHANGE_RANGE] = change_ranges(mesh, temperature_change_field(mesh, study, stored=temperatures))


def _check_the_ties(result: ResultSet, mesh: Mesh, study: StudySpec) -> list[Any]:
    """What every bond that CalculiX wrote as a ``*TIE`` did (``fea.studies.bonds.TieState``), and a check on the result where one did not hold."""
    from fea.studies.bonds import bond_checks, tie_states

    methods = getattr(result.provenance, "contact_methods", None) or []
    if not result.steps or not any(row.get("method") == "tie" for row in methods):
        return []
    states = tie_states(mesh, study, methods, result.steps[-1].node_fields.get("displacement"))
    result.checks += bond_checks(states)
    return states


def _accepts(function: Any, name: str) -> bool:
    """Whether a callable takes the keyword ``name``."""
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    return name in parameters or any(p.kind is p.VAR_KEYWORD for p in parameters.values())


def _half(progress: ProgressFn, start: float) -> ProgressFn:
    """The 0..1 progress of one of two solves as its half of the whole."""
    return lambda fraction, message="": progress(None if fraction is None else start + 0.5 * min(max(float(fraction), 0.0), 1.0), message)


def _name_unused_settings(result: ResultSet, study: StudySpec, mesh: Mesh, mesh_asked: MeshRecipe | None) -> None:
    """Every setting of the study that this run did not use: one warning on the result (``settings_not_used``), and in the provenance.

    CalculiX's runner writes that check for its own settings; what is added here is the same for the in-house engines, and on
    every engine the mesh settings and the options of other study types. ``mesh_asked``: see ``run_study``."""
    from fea.studies.assumptions import mesh_settings_not_used, mesh_settings_text, settings_not_used

    p, meta = result.provenance, mesh.meta or {}
    named = dict((p.model_extra or {}).get(CHECK_UNUSED) or {})
    unused = settings_not_used(study, p, mesh_meta=meta)
    if mesh_asked is not None and (asked := mesh_settings_not_used(mesh_asked, meta)):
        unused |= asked
        result.assumptions.append(Assumption(text=mesh_settings_text(asked), source="engine", topic="mesh"))
    p.settings_not_used = unused
    if not unused:
        return
    p.notes += [f"{setting} was given and not used: {why}" for setting, why in unused.items() if setting not in named]
    who = "CalculiX" if p.backend.startswith("ccx") else "this run"
    check = Check(name=CHECK_UNUSED, status="warn", kind="note", details={"settings": unused},
                  message=f"given in the study and not used by {who}: " + "; ".join(f"{k} ({why})" for k, why in unused.items()))
    result.checks[:] = [*(c for c in result.checks if c.name != CHECK_UNUSED), check]


def _state_geometry(result: ResultSet, study: StudySpec, geometry: Any) -> None:
    """The unit the file was read in, its healing and its outside size among the assumptions, whichever engine built the result."""
    if not isinstance(geometry, GeometryModel):  # a caller may have the gate report alone, for the card
        return
    from fea.studies.assumptions import with_geometry

    result.assumptions = with_geometry(result.assumptions, geometry, stated=len(study.assumptions))


def _name_changed_code(result: ResultSet) -> None:
    """One warning when files of the program were edited after this process started: the run went by what was loaded before."""
    from fea.core.source import changed_since_start

    if changed := changed_since_start():
        shown = ", ".join(changed[:5]) + (f" and {len(changed) - 5} more" if len(changed) > 5 else "")
        result.checks.append(Check(
            name=CHECK_CODE, status="warn", kind="note", details={"files": changed},
            message=f"Files of the program were changed after it was started ({shown}). This run may have used them as they were before: a "
                    "constant changed in the code acts only after a restart of the engine."))


def _attach_card(result: ResultSet, mesh: Mesh, study: StudySpec, materials: dict[int, Material], *,
                 reuse: Mapping[str, Any] | None = None, **evidence: Any) -> None:
    """Build the confidence card; when that is not possible the result stays, with a note check that says why.

    ``evidence`` is what the caller has besides the run itself (``geometry``, ``mesh_report``, ``quality``, ``earlier``): each
    one that is not None goes to the card builder under its own name. ``reuse`` is what the run already computed
    and the card would compute again (``estimate``, the stress error estimate): it is handed over when the card
    builder takes that keyword, and the card is built without it otherwise.
    """
    t0 = time.perf_counter()
    try:
        card_for_result = _join("card")  # inside the guard: a card module that does not import is a failing card
        if card_for_result is None:
            result.checks.append(Check(
                name=CHECK_CARD, status="info", kind="note",
                message=f"The confidence card was not built: {_expected('card')} is not present. The checks "
                        "listed here are the run-level ones only.",
            ))
            return
        more = {name: value for name, value in evidence.items() if value is not None}
        more.update({name: value for name, value in (reuse or {}).items()
                     if value is not None and _accepts(card_for_result, name)})
        result.confidence = card_for_result(mesh, study, materials, result, **more)
    except JobCancelled:
        raise
    except Exception as exc:  # the solve is done: a failing card must not lose it
        log.exception("the confidence card could not be built")
        message = exc.message if isinstance(exc, FeaError) else f"{type(exc).__name__}: {exc}"
        result.checks.append(Check(name=CHECK_CARD, status="warn", kind="note",
                                   message=f"The confidence card could not be built: {message}"))
    result.provenance.timings["confidence"] = time.perf_counter() - t0


def _add_critical_load(result: ResultSet, study: StudySpec) -> None:
    """Put the load at the lowest buckling factor beside the factor: 90.1 times 500 N reads as 45 kN.

    ``critical_load_factor`` is the lowest factor for the loads as given, on either backend, and ``critical_load`` what
    ``fea.results.loads.critical_load`` says of the study at that factor; both are None without a positive factor.
    """
    from fea.studies.evidence import critical_load

    factors = [s.value for s in result.steps if s.kind == "buckling_mode" and s.value is not None and s.value > 0
               and not s.meta.get("reversed_load")]
    factor = min(factors) if factors else None
    result.summary.setdefault("critical_load_factor", factor)
    result.summary["critical_load"] = critical_load(study, factor)


#: Study types whose results hold temperatures.
_WITH_TEMPERATURES = (StudyType.THERMAL, StudyType.THERMAL_STRESS, StudyType.ELECTRONICS_COOLING)


def mesh_fingerprint(mesh: Mesh) -> str:
    """A short hash of the nodes and elements: two meshes with it in common take each other's nodal fields."""
    digest = hashlib.blake2b(np.ascontiguousarray(mesh.nodes, dtype=np.float64).tobytes(), digest_size=16)
    digest.update(np.ascontiguousarray(mesh.tets, dtype=np.int64).tobytes())
    return digest.hexdigest()


def _temperatures_of(result: ResultSet, load: TemperatureFromResult, mesh: Mesh, notes: list[str]) -> np.ndarray:
    """Nodal temperatures (K) of a finished result at the time a load asks for; refuses a result that does not fit."""
    from fea.fem.loads import stored_temperature

    name, kind = f"result '{load.result_id}'", str(result.study.get("type", "unknown"))
    if kind not in _WITH_TEMPERATURES:
        raise InputError(f"{name} is of a {kind} study, which has no temperatures", code="temperature_wrong_type",
                         hint="name the result of a thermal, thermal_stress or electronics_cooling study")
    made_on, size = result.provenance, (mesh.n_nodes, mesh.n_tets)
    print_there = getattr(made_on, "mesh_fingerprint", None)
    if (made_on.n_nodes, made_on.n_elements) != size or (print_there is not None and print_there != mesh_fingerprint(mesh)):
        raise InputError(f"{name} was made on another mesh ({made_on.n_nodes:,} nodes, {made_on.n_elements:,} elements) than this "
                         f"run ({size[0]:,} nodes, {size[1]:,} elements), so its temperatures do not fit",
                         code="temperature_mesh_mismatch", hint="run the thermal study on the mesh of this study")
    if print_there is None:
        notes.append(f"{name} does not say which mesh it was made on; its node and element counts fit this one")
    try:
        return stored_temperature(result.steps, load.time)
    except InputError as exc:
        raise InputError(f"{name}: {exc.message}", code=exc.code, hint=exc.hint) from exc


def _stored_temperatures(mesh: Mesh, study: StudySpec, temperatures: Mapping[str, Any] | None,
                         notes: list[str]) -> dict[str, Any] | None:
    """Nodal temperatures by result id for the study's ``temperature_result`` loads, from exactly the results they name."""
    loads = [x for x in study.loads if isinstance(x, TemperatureFromResult)]
    named = {x.result_id for x in loads}
    given = set(temperatures or {})
    if named - given and StudyType(study.type) is not StudyType.MODAL:  # a modal study leaves its loads out, and says so
        raise InputError(f"the study takes temperatures from result(s) {', '.join(sorted(named - given))}, which were not given",
                         code="temperature_missing",
                         hint="pass temperatures={result id: the stored ResultSet, or nodal temperatures in K}")
    if given - named:
        raise InputError(f"temperatures were given for result(s) {', '.join(sorted(given - named))}, which no load of the study names",
                         code="temperature_not_used", hint="leave them out, or add a load of kind 'temperature_result'")
    if not temperatures:
        return None
    return {x.result_id: _temperatures_of(value, x, mesh, notes) if isinstance(value := temperatures[x.result_id], ResultSet) else value
            for x in loads}


def _keep_partial(exc: FeaError, mesh: Mesh, study: StudySpec, materials: dict[int, Material], *,
                  notes: list[str], confidence: bool, evidence: Mapping[str, Any], mesh_asked: MeshRecipe | None = None) -> None:
    """Finish the partial ``ResultSet`` an error carries (``exc.partial``), so the caller can store it.

    The partial result gets the run's notes, a failed ``run_completed`` check that says where the run stopped
    and why (unless the piece that built it wrote one), and the confidence card. The error itself goes on
    unchanged; nothing here may replace it.
    """
    partial = getattr(exc, "partial", None)
    if not isinstance(partial, ResultSet):
        return
    try:
        for text in notes:
            if text not in partial.provenance.notes:
                partial.provenance.notes.append(text)
        if not any(check.name == CHECK_COMPLETED for check in partial.checks):
            partial.checks.append(_stopped_check(exc, partial))
        _check_the_ties(partial, mesh, study)
        _name_unused_settings(partial, study, mesh, mesh_asked)
        _state_geometry(partial, study, evidence.get("geometry"))
        _name_changed_code(partial)
        if confidence:
            _attach_card(partial, mesh, study, materials, **evidence)
    except Exception:  # the error on its way out is the one the caller must see
        log.exception("the partial result of a run that stopped early could not be completed")


def _stopped_check(exc: FeaError, partial: ResultSet) -> Check:
    """The failed check of a run that stopped before its end: how far it got, of what, and why."""
    summary = partial.summary or {}
    details = exc.details or {}
    reached = details.get("last_load_factor", details.get("time_reached", summary.get("reached")))
    quantity = ("load factor" if "last_load_factor" in details else "time" if "time_reached" in details
                else str(summary.get("reached_quantity") or "progress"))
    target = summary.get("target")
    unit = "s" if quantity == "time" else "1" if quantity == "load factor" else None
    if isinstance(reached, (int, float)) and math.isfinite(reached):
        of = f" of {float(target):.6g}" if isinstance(target, (int, float)) else ""
        where = f"at {quantity} {float(reached):.6g}{of}"
        value = float(reached)
    else:
        where, value = "before its end", None
    return Check(
        name=CHECK_COMPLETED, status="fail", value=value, unit=unit if value is not None else None,
        limit=float(target) if isinstance(target, (int, float)) and value is not None else None,
        message=f"The run stopped {where}: {exc.message.rstrip('.')}. The result holds what was reached up to there, not the "
                "answer to the study as it was asked.",
        details={"code": exc.code, "steps_kept": len(partial.steps)},
    )


# ---------------------------------------------------------------------------------------------------
# The same study with the other solver
# ---------------------------------------------------------------------------------------------------

#: Name of the check that says what a second solve with the other solver gave, or why there was none.
CHECK_SOLVERS = "solvers_compared"
SOLVER_NAMES = {"inhouse": "the in-house solver", "ccx": "CalculiX"}
#: Study types whose two results can be held against each other: a run in time has steps of its own in each solver.
COMPARED_TYPES = (StudyType.STATIC, StudyType.MODAL, StudyType.BUCKLING, StudyType.THERMAL, StudyType.THERMAL_STRESS, StudyType.NONLINEAR_STATIC)


def _two_solvers(result: ResultSet, mesh: Mesh, study: StudySpec, materials: dict[int, Material], name: str, solve: Callable[[str], ResultSet]) -> tuple[list[Any], Check]:
    """Solve the study again with the other solver; the differences as bands, and the check that says what came of it.

    ``solve(backend)`` makes the second result. When the other solver refuses the study or fails, there is no band and the
    check says which solver and why; the first result stands either way. Only a cancelled job ends the run.
    """
    other = "ccx" if name == "inhouse" else "inhouse"
    mine, theirs = SOLVER_NAMES[name], SOLVER_NAMES[other]

    def none(why: str, code: str) -> tuple[list[Any], Check]:
        return [], Check(name=CHECK_SOLVERS, status="warn", kind="note", details={"backend": other, "code": code, "compared": []},
                         message=f"A comparison of two solvers was asked for, and there is none: {theirs} {why.rstrip('. ')}. "
                                 f"The numbers are those of {mine} alone, and no band says how far the two are apart.")

    if StudyType(study.type) not in COMPARED_TYPES or study.thermal_options.transient:
        return none("was not run, because the steps of a run in time are not the same in both solvers", "solvers_not_compared")
    try:
        second = solve(other)
    except JobCancelled:
        raise
    except FeaError as exc:
        return none(f"gave no result ({exc.code}: {exc.message.rstrip('. ')})", exc.code)
    except Exception as exc:  # the first result is there: nothing about the second one may lose it
        log.exception("the second solver failed")
        return none(f"failed ({type(exc).__name__}: {exc})", "solver_failed")
    from fea.studies.evidence import solver_bands

    bands, missing = solver_bands(mesh, study, materials, result, second, mine, theirs)
    if not bands:
        return none(f"was run, and the two results hold nothing to compare ({missing.removeprefix('Not compared: ').rstrip('.') or 'no common number'})", "solvers_not_compared")
    parts = ", ".join(f"{b.quantity.replace('_', ' ')} {percent_text(b.band)}" for b in bands)
    return bands, Check(name=CHECK_SOLVERS, status="info", kind="note",
                        details={"backend": other, "compared": [b.quantity for b in bands], "differences": {b.quantity: b.band for b in bands},
                                 "seconds": second.provenance.timings.get("total")},
                        message=f"The same study was solved on the same mesh by {mine} and by {theirs}. Largest difference: {parts}. It is added to every "
                                f"error band that the card can give, and says nothing about the error of the mesh.{' ' + missing if missing else ''}")


# ---------------------------------------------------------------------------------------------------
# The call
# ---------------------------------------------------------------------------------------------------


def run_study(
    mesh: Mesh,
    study: StudySpec,
    materials: dict[int, Material],
    *,
    backend: str | None = None,
    workdir: Any = None,
    progress: ProgressFn | None = None,
    cancel: Any = None,
    confidence: bool = True,
    temperature: Any = None,
    temperatures: Mapping[str, Any] | None = None,
    geometry: Any = None,
    mesh_report: Mapping[str, Any] | None = None,
    quality: Any = None,
    earlier: Mapping[str, ResultSet] | None = None,
    mesh_asked: MeshRecipe | None = None,
    compare_solvers: bool = False,
) -> ResultSet:
    """Run a resolved study on a mesh and return the complete ``ResultSet``.

    ``materials`` maps body id to ``Material``. ``backend`` is "auto", "inhouse" or "ccx" (default: the
    study's ``solver.backend``). ``progress(fraction, message)`` is called between stages; ``cancel`` is a
    callable that returns true or raises ``JobCancelled`` (or a ``threading.Event``), polled between stages and
    inside long solves: a cancelled run raises ``JobCancelled`` and ends the solver workers it used (idle
    workers of other runs stay). A run that stops before its end (a limit load, an explicit run that goes
    unstable) raises the adapter's error with ``error.partial``, the ``ResultSet`` of what was reached: it
    carries a failed ``run_completed`` check and, with ``confidence``, the card, so it can be stored and shown.
    ``workdir`` is where CalculiX writes (a temporary folder when omitted). ``temperature`` gives a thermal
    stress study its nodal temperatures in K (one per node, or one number) in place of the thermal solve.
    ``temperatures`` holds, by result id, the stored thermal results that loads of kind ``temperature_result``
    name: each a ``ResultSet`` with its temperatures, read at the time the load asks for and refused when it is of
    another mesh or of a study without temperatures, or the nodal temperatures in K, taken as they are.
    ``geometry`` is the geometry model an electronics cooling study needs; the confidence card takes its
    geometry checks from it too. ``mesh_report`` (the stored mesh report with its ``usable`` verdict) and
    ``quality`` (a mesh quality report) are for the card alone. So is ``earlier``: finished results of the same study on
    coarser meshes of the same geometry, by result id (``fea.studies.evidence.stored_series`` finds them in a workspace).
    One of them gives the card a two-mesh band, two or more a mesh series; without them the card knows this mesh only.
    ``mesh_asked`` is for a caller that put the recipe of the mesh in place of ``study.mesh``: the mesh settings as the study
    was written, so that the result names those this mesh was not made with.
    ``compare_solvers`` solves the study a second time on the same mesh with the other solver (CalculiX, or the in-house one)
    and adds the difference of the two to the error bands of the card; when the other solver refuses the study, the card says
    which and why. The result returned is that of the first solver.
    ``confidence=False`` skips the card, and with it the comparison.
    """
    if not isinstance(study, StudySpec):
        study = StudySpec.model_validate(study)
    if not is_resolved(study):
        raise InputError("the study still has selectors that are not resolved to ids", code="study_not_resolved",
                         hint="resolve it against the geometry first: fea.core.study.resolve_study(study, geometry)")
    study_type = StudyType(study.type)
    if temperature is not None and study_type is not StudyType.THERMAL_STRESS:
        raise InputError(f"temperature= is used by a thermal stress study only, and this is a {study_type.value} study",
                         code="temperature_not_used", hint="leave temperature out")
    said: list[str] = []
    handed = temperatures  # as the caller gave them, for a second solver
    if compare_solvers and confidence and progress is not None:  # the first solve is the first half of the work
        told, progress = progress, _half(progress, 0.0)
    else:
        told = progress
    temperatures = _stored_temperatures(mesh, study, temperatures, said)
    _check_materials(mesh, materials)  # a body without a material is wrong on every backend
    name, cell, notes = _pick_backend(study, backend, mesh, materials, given_temperature=temperature is not None)
    notes = [*notes, *said]
    if cell.status != "yes":
        if cell.code == COOLING_REFUSED:  # the adapter raises its own error, with the exact reason and code
            _join("cooling")(mesh, _as_inhouse(study), materials, geometry, workdir=workdir, progress=progress,
                             cancel=cancel)
        raise _refuse(study_type, name, cell, notes)
    if cancel is not None and (cancel.is_set() if hasattr(cancel, "is_set") else False):
        raise JobCancelled("the run was cancelled before it started")
    if study_type is StudyType.MODAL and study.supports:
        notes = [*notes, PARTICIPATION_NOTES[name]]
    carry: dict[str, Any] = {}  # what the run leaves for the confidence card

    try:
        if name == "ccx":
            result = _run_ccx(mesh, study, materials, workdir=workdir, progress=progress, cancel=cancel,
                              temperatures=temperatures)
            carry["estimate"] = _ccx_stress_error(result, mesh, study, materials)
        elif study_type is StudyType.NONLINEAR_STATIC:
            more = {} if temperatures is None else {"temperatures": temperatures}
            result = _join("nonlinear")(mesh, study, materials, progress=progress, cancel=cancel, **more)
        elif study_type is StudyType.ELECTRONICS_COOLING:
            result = _run_cooling(mesh, study, materials, geometry, workdir=workdir, progress=progress, cancel=cancel)
        elif study_type in EXPLICIT_TYPES:
            result = _join("explicit")(mesh, _as_inhouse(study), materials, progress=progress, cancel=cancel)
        else:
            result = _run_inhouse(mesh, study, materials, progress=progress, cancel=cancel, temperature=temperature,
                                  temperatures=temperatures, notes=notes, carry=carry)
            notes = []
    except JobCancelled:
        raise  # a cancelled in-house run has ended the solver workers it used (``inhouse.Run.check_cancel``)
    except FeaError as exc:
        # a run that stopped early (a limit load, an unstable explicit step) carries what it reached
        _keep_partial(exc, mesh, study, materials, notes=notes, confidence=confidence, mesh_asked=mesh_asked,
                      evidence={"geometry": geometry, "mesh_report": mesh_report, "quality": quality})
        raise
    if study_type is StudyType.BUCKLING:
        _add_critical_load(result, study)
    _note_for_the_card(result, mesh, study, temperatures)
    if study_type in _WITH_TEMPERATURES:  # a later study that takes these temperatures can tell whether its mesh is this one
        result.provenance.mesh_fingerprint = mesh_fingerprint(mesh)
    for text in notes:  # the automatic choice, on results built by another piece
        if text not in result.provenance.notes:
            result.provenance.notes.append(text)
    _name_unused_settings(result, study, mesh, mesh_asked)
    _state_geometry(result, study, geometry)
    _name_changed_code(result)
    if confidence:
        compared = None
        if compare_solvers:
            bands, check = _two_solvers(result, mesh, study, materials, name, lambda other: run_study(
                mesh, study, materials, backend=other, progress=None if told is None else _half(told, 0.5), cancel=cancel, confidence=False,
                temperature=temperature, temperatures=handed, geometry=geometry))
            result.checks.append(check)
            compared = bands or None
        _attach_card(result, mesh, study, materials, bands=compared, geometry=geometry, mesh_report=mesh_report, quality=quality,
                     earlier=earlier or None, reuse=carry,
                     skip=None if temperature is None else (SYMMETRY,))  # temperatures handed in need not be symmetric
    if told is not None:
        told(1.0, "done")
    return result
