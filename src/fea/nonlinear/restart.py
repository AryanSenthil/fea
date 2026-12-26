"""Going on from a stopped run: what its stored result holds for that, and how a later run reads it back.

A run that stops before the full load raises ``ConvergenceError`` with the ``ResultSet`` of its converged increments
(``fea.nonlinear.study``), and the study runner stores that result like any other, as ``result.json`` and
``fields.vtkhdf`` in ``<workspace>/results/<result id>/`` (``fea.results.store``). No other file is written: the
state to go on from is in that result.

* Its last step is the last converged increment. Like every step it has the nodal ``displacement`` and the
  equivalent plastic strain at the integration points, ``plastic_strain_ip``.
* ``keep_state`` adds, for a plastic model, the plastic strain tensor at the integration points to that step
  (``RESTART_FIELD``), and returns the record for ``summary["restart"]``: the load factor of the state, the increment
  the run would have tried next when it ran out of increments (none when an increment did not converge; the
  continuation starts with the smaller of it and its own ``nonlinear.initial_increment``), its force scale, the material model, the
  integration points per element and one mark for each group of inputs that a continuation must share with it
  (``INPUT_GROUPS``). Where the run tied bonded contacts between separate meshes (``nl_tie_method``), the mark of the
  contacts also holds the tie plan (``tie_marks``: which nodes follow, and a hash of their weights), so a continuation
  with another tie method or another dependent side, or with a position tolerance that ties other nodes, is refused as
  one with other contacts. Where the run solved contacts that open or slide (``nl_contact_method``), that mark also holds how each was set
  up (``ContactSet.marks``: the side with the points, the stiffness, the reach, the slip limit and a hash of the points, and with friction the
  coefficient and the stick stiffness). Which points are closed, and how far they slid, follows from the displacement and is not stored. With
  friction one thing does not follow from it: the elastic slip of the points, which says what shear they carry. ``keep_state`` adds it to the
  last step (``CONTACT_FIELD``), and a stopped run with friction whose record does not name it is refused (``contact_state_missing``).
* A run with load histories (``fea.nonlinear.timeline``) adds the histories it used and the length of the event to the marks of its loads and
  supports, and its record has the study type and ``step_value``, the time of the state in s: the steps of such a run are
  known by their time, and the load factor of the record is the fraction of the event. A run without a history has the marks and
  the record it always had.
* ``read_state`` opens such a folder for a study that names it in ``solver.extra["nl_restart_from"]`` and returns the
  ``NonlinearState`` for ``solve_nonlinear(..., resume=True)``. It refuses by name what does not fit: a folder without
  a result, a result of another kind of run, a run that reached its end, a run under arc-length control, another
  mesh, other loads, supports, contacts, materials, model or integration rule, and a state that is damaged.

A result stores its fields as float32 unless it was saved with ``dtype="float64"``. The state read back is then the
stopped one to about seven digits, and ``read_state`` says which of the two it found.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from fea.core.errors import FeaError, InputError, NotFoundError, NotSupportedError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import StudySpec, StudyType
from fea.core.workspace import content_id
from fea.nonlinear.driver import NonlinearResult, NonlinearState
from fea.nonlinear.extras import RESTART_OPTION
from fea.nonlinear.models import PLASTIC_MODELS

#: Element field on the last step of a stopped run with a plastic model: the plastic strain tensor at the
#: integration points, (n_tets, n_ip, 6) in the order xx, yy, zz, xy, yz, zx (shear as e_ij).
RESTART_FIELD = "plastic_strain_tensor_ip"
#: Element field on the last step of a stopped run with friction: the elastic slip (m) of the contact points along the two directions in the
#: face, (n_tets, m, 2). The points stand in their order, m to an element, and zeros fill the rest: the shape is that of an element field, but
#: the values do not belong to the elements they stand at.
CONTACT_FIELD = "contact_elastic_slip_ip"
#: The groups of inputs a continued run must share with the run it goes on from, and what a refusal calls each.
INPUT_GROUPS = {"loads": "the loads", "supports": "the supports", "contacts": "the contacts", "materials": "the materials"}
#: Codes of the refusals of ``read_state``.
NOT_FOUND = "restart_not_found"
NOT_A_STOPPED_RUN = "restart_not_a_stopped_run"
NOTHING_LEFT = "restart_nothing_left"
FROM_ARC_LENGTH = "restart_from_arc_length_run"
NO_STATE = "restart_no_state"
MESH_MISMATCH = "restart_mesh_mismatch"
STUDY_MISMATCH = "restart_study_mismatch"
STATE_DAMAGED = "restart_state_damaged"
#: Code of a stopped run with friction that did not keep the state of it (that of the driver: ``fea.nonlinear.contact.STATE_MISSING``).
CONTACT_STATE_MISSING = "contact_state_missing"
#: Code of the refusal of a study that asks to go on from a stopped run and for arc-length control (``fea.nonlinear.study``).
WITH_ARC_LENGTH = "restart_with_arc_length"
#: Code of the refusal of a value of the option that is no folder name (``fea.nonlinear.study``).
BAD_FOLDER = "restart_folder_not_given"
#: The weights of a tie are of order 1 and go into the mark of the contacts rounded to this, so that their last digits,
#: which another machine may compute differently, do not make another tie of the same one. Mortar and collocation
#: weights of one joint differ by tenths. The step is a power of two (about 1e-6): the weights of regular meshes are
#: often fractions such as 7/128, which lie exactly between two steps of a decimal size and on a step of this one.
TIE_WEIGHT_STEP = 2.0**-20
#: A state at or above this load factor has nothing left to do.
_FULL_LOAD = 1.0 - 1.0e-12
_FROM_THE_START = f"take {RESTART_OPTION} out of solver.extra to run the study from the start"


def tie_marks(constraints: Any) -> list[dict[str, Any]] | None:
    """The tie plan of a run, for ``input_marks``: for every tie which nodes follow and a hash of their weights.

    ``constraints`` is the map the run holds its supports with. ``None`` when it holds no tie (a plain
    ``Constraints``, or the map of ``fea.fem.ties.build_tied_constraints`` for contacts that all share their nodes).
    Each entry names the contact, the method and the side that follows (from the report of the tie builder), the
    number of nodes that follow, a hash of their ids and a hash of the weights rounded to ``TIE_WEIGHT_STEP``.
    """
    ties = getattr(constraints, "ties", None)
    if not ties:
        return None
    reports = tuple(getattr(constraints, "reports", None) or ())
    out = []
    for k, tie in enumerate(ties):
        report = reports[k] if k < len(reports) else None
        weights = tie.weights  # CSR with one row per node that follows
        nodes = np.asarray(tie.dependent, dtype="<i8")
        row = np.repeat(np.arange(nodes.size, dtype="<i8"), np.diff(weights.indptr))
        steps = np.rint(np.asarray(weights.data, dtype=np.float64) / TIE_WEIGHT_STEP).astype("<i8")
        kept = steps != 0  # a weight that rounds to nothing is no part of the plan
        mark = hashlib.sha256()
        for part in (row[kept], np.asarray(weights.indices, dtype="<i8")[kept], steps[kept]):
            mark.update(part.tobytes())
        out.append({
            "contact": int(getattr(report, "index", k)), "method": str(getattr(report, "method", "")),
            "dependent": str(getattr(report, "dependent", "")), "n_nodes": int(nodes.size),
            "nodes": hashlib.sha256(nodes.tobytes()).hexdigest(), "weights": mark.hexdigest(),
        })
    return out


def input_marks(study: StudySpec, materials: Mapping[int, Material], load_rules: Mapping[str, Any],
                ties: list[dict[str, Any]] | None = None, history: Mapping[str, Any] | None = None,
                sliding: list[dict[str, Any]] | None = None) -> dict[str, str]:
    """One short hash for each group of ``INPUT_GROUPS``, of the inputs as the solver takes them.

    ``load_rules`` is what the adapter decides about the loads beyond their definition (what a pressure and a moment
    do when the part deforms, the stress-free temperature of a temperature field, the rules of the load integrals); it
    counts with the loads. ``materials`` are the materials given to the run, by body. ``ties`` is the tie plan of a run
    that ties bonded contacts between separate meshes (``tie_marks``); it counts with the contacts, and a run
    without a tie has the mark it had before ties existed. ``sliding`` is how the contacts that open or slide were set up
    (``fea.nonlinear.contact.ContactSet.marks``); it counts with the contacts too, and a run without one has the mark it
    had. ``history`` is what the load histories of an event add to the marks of the "loads" and of the "supports"
    (``Timeline.marks``); a run without one has the marks it had. Increments, tolerances, output and solver settings are in
    no group: a continuation may change them.
    """
    data = study.model_dump(mode="json")
    parts = {
        "loads": [data["loads"], dict(load_rules)],
        "supports": data["supports"],
        "contacts": [data["contacts"], list(ties)] if ties else data["contacts"],
        "materials": {str(int(body)): material.model_dump(mode="json") for body, material in sorted(materials.items())},
    }
    if sliding:
        parts["contacts"] = [data["contacts"], list(ties or []), {"sliding": list(sliding)}]
    for name, added in (history or {}).items():
        parts[name] = [parts[name], added]
    return {name: content_id(name, parts[name]) for name in INPUT_GROUPS}


def _packed(elastic: np.ndarray, n_tets: int) -> np.ndarray:
    """The elastic slip (n_points, 2) as the element field ``CONTACT_FIELD``."""
    out = np.zeros((n_tets, max(1, -(-len(elastic) // n_tets)), 2))
    out.reshape(-1, 2)[:len(elastic)] = elastic
    return out


def _unpacked(field: np.ndarray, n_points: int, n_tets: int) -> np.ndarray:
    """The elastic slip from ``CONTACT_FIELD``. Raises ``ValueError`` for a field that ``_packed`` did not make."""
    values = np.asarray(field, dtype=np.float64)
    if values.shape != (n_tets, max(1, -(-n_points // n_tets)), 2):
        raise ValueError(f"{CONTACT_FIELD} has the shape {values.shape}, which is not that of {n_points} points")
    values = values.reshape(-1, 2)
    if not np.isfinite(values).all() or values[n_points:].any():
        raise ValueError(f"{CONTACT_FIELD} does not hold the elastic slip of {n_points} points")
    return values[:n_points].copy()


def keep_state(nl: NonlinearResult, *, model: str, rule_points: int, marks: Mapping[str, str],
               event: tuple[str, float] | None = None, first_increment: tuple[float, bool] | None = None) -> tuple[dict[str, Any] | None, str]:
    """Put what a continuation needs on the result of a stopped run.

    Returns the record for ``summary["restart"]``, or ``None`` and the reason when this run cannot be continued.
    The last step of ``nl`` gets ``RESTART_FIELD`` when the model is plastic, and ``CONTACT_FIELD`` when a contact has friction.
    ``event`` is, for a run with load histories, the study type and the time of the state in s, which the last step gets as its value afterwards. ``first_increment`` says of such a run at which
    fraction of the event its first increment from time zero ended and whether the part yielded in it; the run that goes on may have other
    increments and cannot find that out.
    """
    if nl.summary.get("arc_length"):
        return None, "it followed its path by arc length, and only a run under load control can be continued"
    state = nl.state
    if not nl.steps or float(nl.steps[-1].value) != float(state.load_factor):
        return None, "no increment of it converged, so it left no state to go on from"
    field = None
    if model in PLASTIC_MODELS:
        field = RESTART_FIELD
        nl.steps[-1].elem_fields[field] = np.array(state.plastic_strain, dtype=np.float64)
    record = {
        "load_factor": float(state.load_factor),
        "next_increment": None if state.next_increment is None else float(state.next_increment),
        "force_scale": float(state.force_scale),  # N
        "plastic_strain_field": field,
        "model": model,
        "integration_points": int(rule_points),
        "inputs": dict(marks),
        "option": RESTART_OPTION,
    }
    if state.contact_elastic is not None:
        nl.steps[-1].elem_fields[CONTACT_FIELD] = _packed(state.contact_elastic, len(state.peeq))
        record["contact_elastic_field"], record["contact_points"] = CONTACT_FIELD, len(state.contact_elastic)
    if event is not None:
        record["study_type"], record["step_value"] = event[0], float(event[1])
        if first_increment is not None:
            record["first_increment"] = {"load_factor": float(first_increment[0]), "yielded": bool(first_increment[1])}
    return record, ""


def _other_mesh(there: Mapping[str, Any], mesh: Mesh) -> str:
    sizes = (there.get("n_nodes"), there.get("n_tets"))
    if sizes == (mesh.n_nodes, mesh.n_tets):
        return (f"both have {mesh.n_nodes:,} nodes and {mesh.n_tets:,} elements, but their coordinates, elements, bodies "
                "or face numbers differ")
    if all(isinstance(n, int) for n in sizes):
        return f"{sizes[0]:,} nodes and {sizes[1]:,} elements there, {mesh.n_nodes:,} and {mesh.n_tets:,} here"
    return f"this one has {mesh.n_nodes:,} nodes and {mesh.n_tets:,} elements"


def read_state(where: str | Path, mesh: Mesh, *, model: str, rule_points: int,
               marks: Mapping[str, str], study_type: str = StudyType.NONLINEAR_STATIC.value,
               contact_points: int | None = None) -> tuple[NonlinearState, dict[str, Any]]:
    """The state a stopped run left in the stored result ``where``, for a run of ``model`` on ``mesh`` to go on from.

    ``where`` is the folder of the result (``<workspace>/results/<result id>``). ``marks`` are the ``input_marks`` of
    the run that asks and ``study_type`` its type. ``contact_points`` is the number of its contact points when a
    contact has friction. Returns the state and what a note needs: ``load_factor``, ``folder``, ``result_id``, ``stored_as`` (the float type of the stored fields) and, for an event whose record has it, ``first_increment`` (see ``keep_state``). Raises ``NotFoundError``, ``InputError`` or
    ``NotSupportedError`` with one of the codes above when the result is not there or does not fit.
    """
    from fea.results import store, vtkhdf

    folder = Path(where).expanduser().absolute()
    info, fields = folder / store.RESULT_JSON, folder / store.FIELDS_FILE
    if not (info.is_file() and fields.is_file()):
        raise NotFoundError(
            f"{RESTART_OPTION}: there is no stored result in '{folder}'", code=NOT_FOUND,
            hint=f"name the folder of the stored result of the stopped run by its absolute path, <workspace>/results/<result id>; it holds "
                 f"{store.RESULT_JSON} and {store.FIELDS_FILE}")
    name = f"the result in '{folder}'"
    try:
        doc = vtkhdf.load_strict_json(info.read_text(encoding="utf-8"))
        known = doc.get("format") == store.RESULT_FORMAT and int(doc.get("format_version", 0)) <= store.RESULT_FORMAT_VERSION
        summary, there, storage = doc.get("summary") or {}, doc.get("mesh") or {}, doc.get("storage") or {}
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise InputError(f"{RESTART_OPTION}: {store.RESULT_JSON} of {name} cannot be read ({exc})", code=STATE_DAMAGED,
                         hint=f"the stored result is damaged; {_FROM_THE_START}") from exc
    if not known:
        raise InputError(f"{RESTART_OPTION}: {name} has the unsupported format {doc.get('format')!r} v{doc.get('format_version')}",
                         code="bad_result_file", hint="this result was written by a newer fea")

    kind, backend = summary.get("study_type"), str(summary.get("backend") or "")
    if kind not in (StudyType.NONLINEAR_STATIC.value, StudyType.QUASI_STATIC.value) or not backend.startswith("inhouse"):
        raise InputError(
            f"{RESTART_OPTION}: {name} is not of a nonlinear_static or quasi_static run of the in-house nonlinear solver: it is of a "
            f"{kind or 'unknown'} study on {backend or 'an unknown backend'}", code=NOT_A_STOPPED_RUN,
            hint="name the stored result of a run of this study that stopped before the full load")
    if summary.get("completed"):
        raise InputError(f"{RESTART_OPTION}: {name} is of a run that reached its end: nothing is left to continue",
                         code=NOTHING_LEFT, hint=_FROM_THE_START)
    record = summary.get("restart")
    if not isinstance(record, Mapping):
        if summary.get("arc_length"):
            raise NotSupportedError(
                f"{RESTART_OPTION}: {name} is of a run that followed its path by arc length, and such a run cannot be continued",
                code=FROM_ARC_LENGTH, hint=f"follow the path again from the start: {_FROM_THE_START}")
        raise NotSupportedError(
            f"{RESTART_OPTION}: {name} holds no state to go on from: it was stored before stopped runs kept one, or no "
            "increment of it converged", code=NO_STATE,
            hint=f"{_FROM_THE_START}; the stored result of a run that stops then holds the state")

    if there.get("content_hash") != mesh.content_hash():
        raise InputError(
            f"{RESTART_OPTION}: {name} was made on another mesh than this run: {_other_mesh(there, mesh)}", code=MESH_MISMATCH,
            hint=f"a run goes on on the mesh it stopped on: run this study on that mesh, or {_FROM_THE_START}",
            details={"n_nodes": [there.get("n_nodes"), mesh.n_nodes], "n_elements": [there.get("n_tets"), mesh.n_tets]})

    differs = []
    if kind != study_type:
        differs.append(f"the study type ('{kind}' there, '{study_type}' here)")
    if record.get("model") != model:
        differs.append(f"the material model ('{record.get('model')}' there, '{model}' here)")
    if record.get("integration_points") != int(rule_points):
        differs.append(f"the integration points per element ({record.get('integration_points')} there, {int(rule_points)} here)")
    stored = record.get("inputs") if isinstance(record.get("inputs"), Mapping) else {}
    groups = [group for group in INPUT_GROUPS if stored.get(group) != marks[group]]
    differs += [INPUT_GROUPS[group] for group in groups]
    if differs:
        raise InputError(
            f"{RESTART_OPTION}: {name} is of a run with other inputs than this study. What differs: {', '.join(differs)}",
            code=STUDY_MISMATCH,
            hint="a run goes on with the study type, loads and their histories, supports, contacts, materials, model and integration rule it stopped with; "
                 f"increments, tolerances and solver settings may change. Give this study those inputs, or {_FROM_THE_START}",
            details={"differs": [*(["study_type"] if kind != study_type else []), *(["model"] if record.get("model") != model else []),
                                 *(["integration_points"] if record.get("integration_points") != int(rule_points) else []), *groups]})

    slips = record.get("contact_elastic_field") if contact_points is not None else None
    if contact_points is not None and not slips:
        raise InputError(
            f"{RESTART_OPTION}: {name} is of a run with friction and does not hold the elastic slip of its contacts, so what shear they carried "
            "when it stopped is not known", code=CONTACT_STATE_MISSING, hint=_FROM_THE_START)

    tensor = record.get("plastic_strain_field")
    shape = (mesh.n_tets, int(rule_points))
    try:
        factor, force = float(record["load_factor"]), float(record.get("force_scale") or 0.0)
        value = float(record.get("step_value", factor))  # the time of an event; a record without it names the step by its load factor
        following = record.get("next_increment")
        following = None if following is None else float(following)
        step = vtkhdf.read_step(fields, -1, ["displacement", "plastic_strain_ip", *([str(tensor)] if tensor else []), *([str(slips)] if slips else [])])
        u = np.asarray(step.node_fields["displacement"], dtype=np.float64)
        peeq = np.asarray(step.elem_fields["plastic_strain_ip"], dtype=np.float64)
        plastic = np.asarray(step.elem_fields[str(tensor)], dtype=np.float64) if tensor else np.zeros((*shape, 6))
        if slips and record.get("contact_points") != contact_points:
            raise ValueError(f"it holds {record.get('contact_points')} contact points and this run has {contact_points}")
        elastic = _unpacked(step.elem_fields[str(slips)], int(contact_points), mesh.n_tets) if slips else None
    except (FeaError, OSError, KeyError, TypeError, ValueError) as exc:
        raise InputError(f"{RESTART_OPTION}: the state in {name} cannot be read ({getattr(exc, 'message', None) or exc!r})",
                         code=STATE_DAMAGED, hint=f"the stored result is damaged or was changed by hand; {_FROM_THE_START}") from exc
    whole = (u.shape == (mesh.n_nodes, 3) and peeq.shape == shape and plastic.shape == (*shape, 6)
             and all(np.isfinite(a).all() for a in (u, peeq, plastic)) and float(step.value) == value and 0.0 <= factor
             and (bool(tensor) or model not in PLASTIC_MODELS)
             and (following is None or following > 0.0) and force >= 0.0)
    if not whole:
        raise InputError(
            f"{RESTART_OPTION}: the last step of {name} is not the state its record describes (load factor {factor:.6g}, "
            f"{mesh.n_nodes:,} nodes, {shape[0]:,} elements with {shape[1]} integration points)", code=STATE_DAMAGED,
            hint=f"the stored result is damaged or was changed by hand; {_FROM_THE_START}")
    if factor >= _FULL_LOAD:
        raise InputError(f"{RESTART_OPTION}: {name} is of a run that reached the full load: nothing is left to continue",
                         code=NOTHING_LEFT, hint=_FROM_THE_START)
    state = NonlinearState(u.reshape(-1), plastic, peeq, load_factor=factor, next_increment=following, force_scale=force, contact_elastic=elastic)
    about = {"load_factor": factor, "folder": str(folder), "result_id": doc.get("result_id"),
             "stored_as": str(storage.get("float_dtype") or "unknown")}
    first = record.get("first_increment")  # a record from before it was kept does not have it
    if isinstance(first, Mapping) and isinstance(first.get("load_factor"), (int, float)) and 0.0 < first["load_factor"] <= factor:
        about["first_increment"] = {"load_factor": float(first["load_factor"]), "yielded": bool(first.get("yielded", True))}
    return state, about
