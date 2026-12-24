"""Shared by the results and render commands: open a stored result, pick a step, load a named field.

This module registers no command. It imports no NumPy, HDF5 or VTK at module level, because the engine and
``fea --help`` import every command module. A result is found by its id through ``fea.results.store``.
"""

from __future__ import annotations

import difflib
import logging
import math
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, WithJsonSchema

from fea.core.errors import InputError, NotFoundError
from fea.core.workspace import Workspace

if TYPE_CHECKING:
    import numpy as np

    from fea.core.materials import Material
    from fea.core.mesh import Mesh
    from fea.core.results import ResultSet, ResultStep
    from fea.results.query import PointLocator

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants
#: Meshes (with their point-location index) kept in memory between calls, so a second probe of the same result is quick.
MESH_CACHE_SIZE = 2
#: Ids or names listed in an error hint before "and N more".
MAX_LISTED = 60
#: Characters of the line that says what differs from the run before, in results.info and results.summary and in a
#: row of results.list, and of one difference in it.
DIFFERS_CHARS, DIFFERS_LIST_CHARS, DIFFERENCE_CHARS = 600, 200, 200
#: What ``diff_studies`` calls a change of the part or of what acts on it; the line names these before mesh and solver.
_PHYSICAL = ("Load", "Support", "Material", "Thermal condition", "Contact", "Geometry", "Study type", "Start velocity", "Rigid wall",
             "General contact", "Amplitude")
#: Characters of the main load in one line.
LOAD_CHARS = 120
#: Step kinds that are shapes without a physical amplitude.
MODE_KINDS = ("mode", "buckling_mode")
#: Nodal fields that are totals per node, not densities: they are summed over a face, never integrated.
NODAL_SUMS = ("reaction_heat",)
#: Node numbers named in a note about values that should not be missing.
MAX_NODES_NAMED = 10
#: Unit of ``ResultStep.value`` for each step kind.
STEP_VALUE_UNITS = {"static": "1", "increment": "1", "mode": "Hz", "buckling_mode": "1", "time": "s", "thermal": "1"}
#: Unit of a field integrated over an area or a volume, where a plain product would read badly.
_TIMES_AREA = {"Pa": "N", "W/m^2": "W", "1": "m^2", "m": "m^3"}
_TIMES_VOLUME = {"J/m^3": "J", "1": "m^3", "m": "m^4"}
#: Fields whose "1" is a length ratio; written as µm/m or % in text.
_STRAIN_BASES = ("strain", "plastic_strain")


# ------------------------------------------------------------ input types
def _length(value: Any) -> float:
    from fea.core.units import to_si  # imports pint and NumPy, so not at module level

    return to_si(value, "m")


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("must be a finite number")
    return value


#: The same schema text as ``fea.core.units.Length``, without importing pint at module level.
Length = Annotated[
    float, BeforeValidator(_length), AfterValidator(_finite),
    WithJsonSchema({"anyOf": [{"type": "number"}, {"type": "string"}],
                    "description": "A number in m, or text with units such as '2 mm'."}),
]
_Finite = Annotated[float, AfterValidator(_finite)]


def _three(item: dict[str, Any]) -> WithJsonSchema:
    """The schema of a list of three equal items. The generated one repeats the item three times in every tool list."""
    return WithJsonSchema({"type": "array", "items": item, "minItems": 3, "maxItems": 3})


Point = Annotated[tuple[Length, Length, Length], _three({"anyOf": [{"type": "number"}, {"type": "string"}]})]
Direction = Annotated[tuple[_Finite, _Finite, _Finite], _three({"type": "number"})]
FaceIds = Annotated[list[int], Field(min_length=1)]
BodyIds = Annotated[list[int], Field(min_length=1)]

STEP_DOC = ("Step number, counted from 0 as listed by results.info. Default: the last step; for a result that holds "
            "only mode shapes, the first mode.")
FIELD_DOC = ("Field name, e.g. 'stress.von_mises', 'displacement.magnitude', 'stress.p1', 'temperature', "
             "'safety_factor'. results.fields lists the names and units.")
FACES_DOC = "Only the nodes on these CAD face ids (as in geometry and results.info). Default: the whole model."
BODIES_DOC = "Only these body ids. Default: all bodies."


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResultArgs(Args):
    result_id: str = Field(description="Result id, e.g. 'res_3f9a1c2b7d'. results.list shows the stored results.")


class StepArgs(ResultArgs):
    step: int | None = Field(None, ge=0, description=STEP_DOC)


# ------------------------------------------------------------ shared outputs
class StepRef(BaseModel):
    """Which step the numbers belong to."""

    step: int = Field(description="Step number counted from 0; pass it as 'step' to any results or render command.")
    kind: str = Field(description="static, increment, time, thermal, mode or buckling_mode.")
    value: float | None = Field(description="Load factor, frequency, buckling load factor or time, in value_unit.")
    value_unit: str = Field(description="'1' for a factor, 'Hz' for a mode, 's' for a time.")
    label: str = Field("", description="The solver's name for the step.")


class RunFacts(BaseModel):
    """Which run a result is from, so that two results of one study can be told apart."""

    result_id: str
    created: str = Field(description="ISO 8601, UTC.")
    study_name: str | None
    study_type: str | None
    study_id: str | None = Field(description="The stored study it was run from; null when it was made without one.")
    revision: int | None = Field(description="The revision of that study that was run. study.get shows it, study.diff compares two.")
    note: str | None = Field(description="The note given to study.run.")
    load: str = Field(description="The main load and how many others there are, e.g. 'force 500 N in -X on face 4'; empty without one.")
    differs: str | None = Field(description=(
        "What this run has different from the run of the same study before it, 'compared_to'. null without a stored study."))
    compared_to: str | None = Field(description="result_id of the run before; null when this is the first one stored.")
    mesh_id: str | None
    fidelity: str | None = Field(description="How fine the mesh was made: its fidelity (quick, accurate), or the element size when one was given, e.g. '3 mm'. null when not recorded.")
    n_elements: int
    backend: str | None = Field(description="Which solver made it.")


class Singularity(BaseModel):
    """Whether a peak likely sits where elastic theory gives an unbounded value."""

    likely: bool = Field(description="True: treat the peak as not converged. False: no pattern found, which is not a proof.")
    reasons: list[str] = Field(description="Why the place is suspect, e.g. a sharp inner edge or the edge of a support.")
    advice: str
    limits: str = Field(description="What this check cannot see.")


class Spot(BaseModel):
    """One extreme value and where it is."""

    value: float | None = Field(description="In the unit given with the field.")
    text: str = Field(description="The value in an engineering unit, e.g. '245 MPa'.")
    node: int | None = Field(None, description="Node number (0-based); null for a field stored per element.")
    element: int | None = Field(None, description="Element number (0-based) for a field stored per element, else null.")
    coordinates: list[float] = Field(description="Undeformed position (x, y, z) in m.")
    faces: list[int] = Field(description="CAD faces the place lies on; empty when it is inside the part.")
    bodies: list[int]


# ------------------------------------------------------------ small helpers
def js(x: Any) -> Any:
    """``x`` as strict-JSON data: NumPy values become Python values; NaN and infinity become None."""
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, Mapping):
        return {str(k): js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [js(v) for v in x]
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    return x


def listed(items: Iterable[Any], limit: int = MAX_LISTED) -> str:
    """``a, b, c`` with a cut-off, for hints."""
    all_items = [str(i) for i in items]
    text = ", ".join(all_items[:limit])
    return f"{text} and {len(all_items) - limit} more" if len(all_items) > limit else text or "none"


def _scalars_first(names: list[str]) -> list[str]:
    """The field names with the scalars in front, each group in its old order: what a command that takes one number per place
    can be given comes first in its hint, before the vectors and tensors that it refuses."""
    from fea.results import derive

    return sorted(names, key=lambda n: derive.field_info(n)["shape"] != "scalar")


def spread(n: int, keep: int) -> list[int]:
    """At most ``keep`` of the positions 0 to n - 1, evenly spaced, the last one included."""
    if n <= keep:
        return list(range(n))
    return sorted({n - 1 - round(i * (n - 1) / max(keep - 1, 1)) for i in range(keep)})


def int_ranges(numbers: Iterable[int]) -> str:
    """``[0, 1, 2, 5]`` as ``'0-2, 5'``."""
    parts: list[list[int]] = []
    for n in sorted(set(numbers)):
        if parts and n == parts[-1][1] + 1:
            parts[-1][1] = n
        else:
            parts.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


def value_text(value: float | None, unit: str, name: str = "") -> str:
    """A value in an engineering unit, e.g. ``'245 MPa'``; ``'undefined'`` for NaN."""
    from fea.viz.style import format_value  # NumPy only; does not import VTK

    if value is None or not math.isfinite(value):
        return "undefined"
    if name.startswith("safety_factor"):  # the cap is a limit, not a value: 'above 1000'
        from fea.results.derive import safety_factor_text

        capped = safety_factor_text(float(value))
        if capped is not None:
            return capped
    if unit == "1" and name.split(".")[0] in _STRAIN_BASES:
        unit = "m/m"
    return format_value(float(value), unit)


def _bracketed(unit: str) -> str:
    return unit if unit.isalpha() else f"({unit})"


def unit_times_area(unit: str) -> str:
    return _TIMES_AREA.get(unit) or f"{_bracketed(unit)}*m^2"


def unit_times_volume(unit: str) -> str:
    return _TIMES_VOLUME.get(unit) or f"{_bracketed(unit)}*m^3"


# ------------------------------------------------------------ mesh cache
@dataclass
class _MeshEntry:
    mesh: Mesh
    _locator: PointLocator | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def locator(self) -> PointLocator:
        with self._lock:
            if self._locator is None:
                from fea.results.query import PointLocator

                self._locator = PointLocator(self.mesh)
            return self._locator


_MESHES: OrderedDict[tuple[str, int, int], _MeshEntry] = OrderedDict()
_MESHES_LOCK = threading.Lock()


def _mesh_entry(ws: Workspace, result_id: str) -> _MeshEntry:
    from fea.results import store

    path = store.fields_path(ws, result_id)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    with _MESHES_LOCK:
        entry = _MESHES.get(key)
        if entry is not None:
            _MESHES.move_to_end(key)
            return entry
    entry = _MeshEntry(store.load_mesh(ws, result_id))
    with _MESHES_LOCK:
        entry = _MESHES.setdefault(key, entry)  # another thread may have loaded it meanwhile
        _MESHES.move_to_end(key)
        while len(_MESHES) > MESH_CACHE_SIZE:
            _MESHES.popitem(last=False)
    return entry


def forget_mesh(ws: Workspace, result_id: str) -> None:
    """Drop the cached mesh of a result (it is being deleted)."""
    folder = str(ws.result_dir(result_id).resolve())
    with _MESHES_LOCK:
        for key in [k for k in _MESHES if k[0].startswith(folder)]:
            del _MESHES[key]


# ------------------------------------------------------------ fields read on demand
class _StepReader:
    """Reads one field of one step when asked and keeps only the arrays of the step in use."""

    def __init__(self, path: Any, on_step: Callable[[int], None] | None = None):
        self._path, self._on_step = path, on_step
        self._pos: int | None = None
        self._arrays: dict[tuple[str, str], np.ndarray] = {}
        self._manifest: dict[str, Any] | None = None  # parsed once; the file is not kept open, so a result can be deleted

    def get(self, pos: int, kind: str, name: str) -> np.ndarray:
        from fea.results.vtkhdf import read_manifest, read_step

        if pos != self._pos:
            if self._on_step is not None:
                self._on_step(pos)
            self._pos, self._arrays = pos, {}
        key = (kind, name)
        if key not in self._arrays:
            if self._manifest is None:
                self._manifest = read_manifest(self._path)
            self._arrays[key] = getattr(read_step(self._path, pos, [name], manifest=self._manifest), f"{kind}_fields")[name]
        return self._arrays[key]


class _LazyFields(Mapping):
    """A step's fields as a mapping that loads each array on first use."""

    def __init__(self, reader: _StepReader, pos: int, kind: str, names: Iterable[str]):
        self._reader, self._pos, self._kind, self._names = reader, pos, kind, tuple(names)

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self._names:
            raise KeyError(name)
        return self._reader.get(self._pos, self._kind, name)

    def __contains__(self, name: object) -> bool:
        return name in self._names

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


# ------------------------------------------------------------ one opened result
@dataclass
class NamedField:
    """The values of a named field on one step, with what they mean."""

    name: str
    label: str
    unit: str
    shape: str  # scalar, vector, tensor; ip_tensor or ip_scalar per integration point (``fea.results.derive``)
    location: Literal["node", "element"]
    description: str
    values: np.ndarray
    step: ResultStep  # holds the stored fields that were loaded
    ref: StepRef

    @property
    def per_point(self) -> bool:
        """True when each element has several values, one per integration point."""
        return self.shape.startswith("ip_")

    @property
    def relative(self) -> bool:
        return self.ref.kind in MODE_KINDS

    def text(self, value: float | None) -> str:
        return value_text(value, self.unit, self.name)


def existing_ids(ws: Workspace) -> list[str]:
    """Ids of the stored results, newest first."""
    from fea.results import store

    return [e["result_id"] for e in reversed(store.list_results(ws))]


def open_result(ws: Workspace, result_id: str) -> OpenResult:
    """Find a result in the workspace; an unknown id gives an error that lists the ids that exist."""
    from fea.results import store

    try:
        info = store.result_info(ws, result_id)
    except NotFoundError as exc:
        ids = existing_ids(ws)
        hint = f"stored results, newest first: {listed(ids)}" if ids else "this workspace holds no results yet; run a study first"
        raise NotFoundError(f"no result '{result_id}' in this workspace", code="unknown_result", hint=hint) from exc
    return OpenResult(ws, result_id, info)


class OpenResult:
    """A stored result: its record is in memory, arrays are read when needed."""

    def __init__(self, ws: Workspace, result_id: str, info: dict[str, Any]):
        self.ws, self.result_id, self.info = ws, result_id, info
        self.study: dict[str, Any] = info.get("study") or {}
        self._entry: _MeshEntry | None = None
        self._materials: tuple[dict[int, Material], list[str]] | None = None

    # ---- mesh and materials
    def _mesh_entry(self) -> _MeshEntry:
        if self._entry is None:
            self._entry = _mesh_entry(self.ws, self.result_id)
        return self._entry

    @property
    def mesh(self) -> Mesh:
        return self._mesh_entry().mesh

    def locator(self) -> PointLocator:
        return self._mesh_entry().locator()

    @property
    def materials(self) -> dict[int, Material]:
        """Material per body id, from the study stored with the result."""
        return self._load_materials()[0]

    @property
    def material_notes(self) -> list[str]:
        """What is missing for density or strength, in plain words."""
        return self._load_materials()[1]

    @property
    def strength_materials(self) -> dict[int, Material] | None:
        """The materials when every body has one (a safety factor needs that), else None."""
        materials = self.materials
        return materials if all(int(b) in materials for b in self.mesh.body_ids()) else None

    def strength_note(self, name: str) -> str:
        """Which strengths a safety factor used and where they come from."""
        attr = "ultimate_strength" if name.endswith("max_principal") else "yield_strength"
        rows = []
        for body, m in sorted(self.materials.items()):
            strength = getattr(m, attr)
            value = f"{attr.replace('_', ' ')} {value_text(strength, 'Pa')}" if strength is not None else f"no {attr.replace('_', ' ')}, so no safety factor"
            rows.append(f"body {body} {m.name}, {value} ({m.source})")
        return "strength used: " + listed(rows, 10)

    def _load_materials(self) -> tuple[dict[int, Material], list[str]]:
        if self._materials is None:
            self._materials = _materials_of(self.study, [int(b) for b in self.mesh.body_ids()])
        return self._materials

    # ---- steps
    @property
    def n_steps(self) -> int:
        return len(self.info["steps"])

    def pick_step(self, step: int | None) -> int:
        """The position to use: the one asked for, or the default (last physical step, else the first mode)."""
        steps = self.info["steps"]
        if not steps:
            raise NotFoundError(f"result '{self.result_id}' holds no steps", code="unknown_step")
        if step is None:
            physical = [k for k, s in enumerate(steps) if s["kind"] not in MODE_KINDS]
            return physical[-1] if physical else 0
        if not 0 <= step < len(steps):
            raise NotFoundError(
                f"result '{self.result_id}' has no step {step}", code="unknown_step",
                hint=f"steps are numbered 0 to {len(steps) - 1}: " + listed((step_text(self.step_ref(k)) for k in range(len(steps))), 12))
        return step

    def step_ref(self, pos: int) -> StepRef:
        s = self.info["steps"][pos]
        return StepRef(step=pos, kind=s["kind"], value=js(s["value"]), value_unit=STEP_VALUE_UNITS.get(s["kind"], "1"), label=s.get("label") or "")

    def bare_step(self, pos: int) -> ResultStep:
        """The step with its field names but no arrays: enough to ask which named fields it can give."""
        from fea.core.results import ResultStep

        s = self.info["steps"][pos]
        return ResultStep(index=pos, kind=s["kind"], value=s["value"], label=s.get("label") or "",
                          node_fields=dict.fromkeys(s["node_fields"]), elem_fields=dict.fromkeys(s["elem_fields"]), meta=dict(s.get("meta") or {}))

    def lazy_result(self, on_step: Callable[[int], None] | None = None) -> ResultSet:
        """The whole result with steps numbered by position; arrays are read on first use, one step in memory at a time.

        ``on_step(position)`` runs each time the reader moves to another step.
        """
        from fea.results import store

        reader = _StepReader(store.fields_path(self.ws, self.result_id), on_step)
        out = []
        for pos in range(self.n_steps):
            st = self.bare_step(pos)
            st.node_fields = _LazyFields(reader, pos, "node", st.node_fields)  # type: ignore[assignment]
            st.elem_fields = _LazyFields(reader, pos, "elem", st.elem_fields)  # type: ignore[assignment]
            out.append(st)
        result = store.load_result(self.ws, self.result_id, steps=[])
        result.steps = out
        return result

    # ---- fields
    def field_names(self, pos: int) -> list[str]:
        """Every field name that can be read on this step."""
        from fea.results import derive

        st = self.bare_step(pos)
        return derive.available_fields(st, materials=self.strength_materials)

    def field(self, name: str, pos: int, *, also: Iterable[str] = (), scalars_first: bool = False) -> NamedField:
        """A named field on a step. ``also`` names stored fields to load with it when the step has them. ``scalars_first``:
        the caller takes scalars only, so the hint for an unknown name lists those first."""
        from fea.results import derive, store

        bare = self.bare_step(pos)
        names = self.field_names(pos)
        if name not in names:
            raise self._unknown_field(name, pos, names, scalars_first=scalars_first)
        info = derive.field_info(name, step_kind=bare.kind)
        stored = [*bare.node_fields, *bare.elem_fields]
        wanted = [r for r in info["requires"] if r in stored] + [a for a in also if a in stored]
        step = store.load_result(self.ws, self.result_id, steps=[pos], fields=sorted(set(wanted))).steps[0]
        needs_materials = "materials" in info["requires"]
        values = derive.field(step, name, mesh=self.mesh if needs_materials else None, materials=self.materials if needs_materials else None)
        return NamedField(name=name, label=info["label"], unit=info["unit"], shape=info["shape"], location=info["location"],
                          description=info["description"], values=values, step=step, ref=self.step_ref(pos))

    def scalar(self, name: str, pos: int, *, also: Iterable[str] = ()) -> NamedField:
        """As ``field``, but refuse a vector or tensor and name its scalar parts."""
        f = self.field(name, pos, also=also, scalars_first=True)
        if f.shape != "scalar":
            parts = [n for n in self.field_names(pos) if n.startswith(f"{name}.")]
            what = "has several integration points per element" if f.per_point else f"is a {f.shape}"
            hint = f"use one of: {', '.join(parts)}" if parts else (
                f"use '{name.removesuffix('_ip')}', the values at the nodes, or results.sql after results.tables with include_ip true")
            raise InputError(f"'{name}' {what}; this needs one number per place", code="not_a_scalar", hint=hint)
        return f

    def _unknown_field(self, name: str, pos: int, names: list[str], *, scalars_first: bool = False) -> NotFoundError:
        from fea.results import derive

        if scalars_first:
            names = _scalars_first(names)
        ref = self.step_ref(pos)
        where = f"step {step_text(ref)} of result '{self.result_id}'"
        if name in derive.FIELDS:
            missing = [r for r in derive.FIELDS[name].requires if r not in [*self.bare_step(pos).node_fields, *self.bare_step(pos).elem_fields]]
            if name.startswith("safety_factor") and ref.kind in MODE_KINDS:
                why = "a mode shape has no physical amplitude, so it has no safety factor"
            elif missing == ["materials"] and self.strength_materials is None:
                why = "; ".join(self.material_notes) or "the stored study gives no materials"
            elif missing == ["materials"]:
                why = "the study's materials give no " + ("ultimate" if name.endswith("max_principal") else "yield") + " strength for it"
            else:
                why = f"it needs {', '.join(m for m in missing if m != 'materials')}, which was not stored for this step"
            message = f"'{name}' is not available on {where}: {why}"
            hint = f"available here: {listed(names)}"
        else:
            tail = [n for n in names if n.rsplit(".", 1)[-1] == name]
            close = tail or difflib.get_close_matches(name, names, n=3, cutoff=0.6)
            if scalars_first:
                close = _scalars_first(close)
            message = f"unknown field '{name}' for {where}"
            hint = (f"did you mean {' or '.join(repr(c) for c in close[:3])}? " if close else "") + f"available here: {listed(names)}"
        return NotFoundError(message, code="unknown_field", hint=hint)

    def undefined_heat_note(self, f: NamedField, nodes: Any) -> list[str]:
        """What NaN in ``reaction_heat`` at these nodes means: expected on the first time step, a defect on any other."""
        if f.name not in NODAL_SUMS or not len(nodes):
            return []
        first = next((k for k, s in enumerate(self.info["steps"]) if s["kind"] == "time"), None)
        if f.ref.step == first:
            return ["this is the first step of a transient, where a missing heat flow is expected: an imposed temperature jump has no finite one"]
        named = [int(n) for n in nodes]
        return [f"defect in the stored data: {f.name} should have a value at every node on this step, but it is missing at "
                f"{len(named)} (node {listed(named, MAX_NODES_NAMED)}); do not rely on the heat flows of this step"]

    # ---- buckling
    def buckling_load(self, pos: int) -> tuple[dict[str, Any], bool] | None:
        """The load at which this buckling mode says the part buckles (``fea.results.loads.critical_load``), and whether it
        is the critical one, that of the lowest positive factor. None for any other step, or without a load."""
        from fea.results.loads import critical_load

        ref = self.step_ref(pos)
        if ref.kind != "buckling_mode" or ref.value is None:
            return None
        load = critical_load(self.study, ref.value)
        positive = [s["value"] for s in self.info["steps"] if s["kind"] == "buckling_mode" and (s["value"] or 0.0) > 0]
        return (load, bool(positive) and ref.value == min(positive)) if load is not None else None

    # ---- selections
    def check_faces(self, faces: list[int] | None) -> list[int] | None:
        """The face ids, sorted and unique, or an error that lists the faces of the mesh."""
        if faces is None:
            return None
        have = {int(f) for f in self.mesh.face_ids()}
        missing = sorted(set(faces) - have)
        if missing:
            raise NotFoundError(f"the mesh of result '{self.result_id}' has no face {listed(missing)}", code="unknown_face",
                                hint=f"face ids: {int_ranges(have)}")
        return sorted(set(faces))

    def check_bodies(self, bodies: list[int] | None) -> list[int] | None:
        """The body ids, sorted and unique, or an error that lists the bodies of the mesh."""
        if bodies is None:
            return None
        have = {int(b) for b in self.mesh.body_ids()}
        missing = sorted(set(bodies) - have)
        if missing:
            raise NotFoundError(f"the mesh of result '{self.result_id}' has no body {listed(missing)}", code="unknown_body",
                                hint=f"body ids: {int_ranges(have)}")
        return sorted(set(bodies))

    # ---- judging a peak
    def singularity(self, node: int, step: ResultStep) -> Singularity:
        """Whether a peak at ``node`` likely sits on a singularity (a heuristic on the mesh and the study). For the node whose
        peak the stored confidence card graded, the card's verdict is repeated: it looked at the elements around the peak too."""
        from fea.results.query import card_peak_verdict, stress_at_singularity_note, with_card_verdict

        note = stress_at_singularity_note(self.mesh, node, study=self.study, reaction_force=step.node_fields.get("reaction_force"))
        note = with_card_verdict(note, card_peak_verdict(self.info.get("confidence") or (self.info.get("summary") or {}).get("confidence")))
        return Singularity(likely=note["likely_singular"], reasons=[r["text"] for r in note["reasons"]],
                           advice=note["advice"], limits=note["limits"])


def step_text(ref: StepRef) -> str:
    """``0 (static, load case 1)`` or ``2 (mode 3: 340 Hz)``: the solver's name for the step, and what it leaves out."""
    kind = ref.kind.replace("_", " ")
    bits = [ref.label] if ref.label else []
    if kind not in ref.label:
        bits.insert(0, kind)
    if ref.value is not None and (ref.value_unit != "1" or ref.kind in ("increment", "buckling_mode")):
        number = f"{ref.value:.6g}"
        if not re.search(rf"(?<![\d.]){re.escape(number)}(?![\d.]*\d)", ref.label):
            bits.append(f"{number} {ref.value_unit}" if ref.value_unit != "1" else f"load factor {number}")
    return f"{ref.step} ({', '.join(bits)})"


# ------------------------------------------------------------ which run it is
def mesh_name(recipe: Mapping[str, Any] | None) -> str | None:
    """What to call a mesh by the recipe it was made with: the element size when one was given ('3 mm'), else its fidelity."""
    recipe = recipe or {}
    size = recipe.get("size")
    if not isinstance(size, (int, float)):
        return recipe.get("fidelity")
    from fea.studies.describe import format_quantity

    return format_quantity(size, "length", 3)


def _run_record(info: Mapping[str, Any]) -> dict[str, Any]:
    """What study.run wrote down: study_id, study_revision, mesh_id, note; empty for a result made another way."""
    return (info.get("summary") or {}).get("run") or {}


def runs_of_study(ws: Workspace, study_id: str | None) -> list[dict[str, Any]]:
    """The stored results of one study, oldest first, as ``fea.results.store.list_results`` lists them."""
    from fea.results import store

    return [e for e in store.list_results(ws) if e["study_id"] == study_id] if study_id else []


def _short_difference(text: str) -> str:
    """``diff_studies`` says 'Load changed: Force: 500 N in -X ... -> Force: 1 kN in -X ...': say the common words once."""
    text = text.strip().rstrip(".")
    found = re.fullmatch(r"[\w ]+ changed: (.*?) -> (.*)", text, re.DOTALL)
    if found:
        a, b = found.group(1).split(), found.group(2).split()
        most = min(len(a), len(b))
        head = next((k for k in range(most) if a[k] != b[k]), most)
        tail = next((k for k in range(most - head) if a[-1 - k] != b[-1 - k]), most - head)
        if tail and len(a) - tail > 0 and a[-tail - 1][-1:].isdigit():  # '16 kN -> 32 kN', not '16 -> 32 kN'
            tail -= 1
        old, new = a[head:len(a) - tail], b[head:len(b) - tail]
        if head and old and new:
            text = " ".join([*a[:head], *old, "->", *new, *a[len(a) - tail:]])
    text = text.replace(" spread over ", " on ")
    return text if len(text) <= DIFFERENCE_CHARS else text[:DIFFERENCE_CHARS - 3] + "..."


def _differences(info: Mapping[str, Any], before: Mapping[str, Any]) -> list[str]:
    """What the second run did differently, from the study, mesh and solver stored with each result."""
    from pydantic import ValidationError

    from fea.commands._studyio import changes_in_words
    from fea.core.study import StudySpec

    try:
        out = changes_in_words(StudySpec.model_validate(before.get("study") or {}), StudySpec.model_validate(info.get("study") or {}))
    except (ValidationError, InputError) as exc:
        log.warning("the studies of %s and %s could not be compared: %s", before.get("result_id"), info.get("result_id"), exc)
        out = ["the stored studies could not be compared"]
    out = [_short_difference(t) for t in sorted(out, key=lambda t: not t.startswith(_PHYSICAL))]
    old, new = before["mesh"], info["mesh"]
    if (old["mesh_id"], old["content_hash"]) != (new["mesh_id"], new["content_hash"]):
        count = f" ({old['n_tets']:,} -> {new['n_tets']:,} elements)" if old["n_tets"] != new["n_tets"] else ""
        a, b = (mesh_name((i.get("study") or {}).get("mesh")) for i in (before, info))
        names = f" ({a} -> {b})" if a and b and a != b else ""
        out.append(f"mesh {old['mesh_id']} -> {new['mesh_id']}{names}{count}")
    a, b = ((i.get("provenance") or {}).get("backend") for i in (before, info))
    if a != b:
        out.append(f"solved by {a} -> {b}")
    return out


def _in_one_line(parts: list[str], limit: int) -> str:
    """The parts that fit, and how many do not."""
    text = "; ".join(parts)
    if len(text) <= limit:
        return text
    kept = 1
    while kept < len(parts) and len("; ".join(parts[:kept + 1])) <= limit - 40:
        kept += 1
    head = "; ".join(parts[:kept])
    head = head if len(head) <= limit else head[:limit - 3] + "..."
    return head + (f"; and {len(parts) - kept} more (study.diff lists them)" if len(parts) > kept else "")


def run_facts(ws: Workspace, info: Mapping[str, Any], *, runs: list[dict[str, Any]] | None = None,
              read: Callable[[str], dict[str, Any]] | None = None, limit: int = DIFFERS_CHARS) -> dict[str, Any]:
    """The fields of ``RunFacts`` for a result. A caller that has them already gives the ``runs`` of its study, oldest
    first, and a function that ``read``s the record of a result."""
    from fea.results import loads, store

    run, study = _run_record(info), info.get("study") or {}
    study_id = run.get("study_id")
    differs = before = None
    if study_id:
        ids = [e["result_id"] for e in (runs if runs is not None else runs_of_study(ws, study_id))]
        at = ids.index(info["result_id"]) if info["result_id"] in ids else len(ids)
        before = ids[at - 1] if at else None
        if before is None:
            differs = "first stored run of this study"
        else:
            try:
                changes = _differences(info, read(before) if read is not None else store.result_info(ws, before))
                differs = _in_one_line(changes, limit) if changes else "nothing: the same study, mesh and solver as the run before"
            except (NotFoundError, OSError):  # deleted since it was listed
                before = None
                differs = "the run before was deleted"
    load = loads.main_load(study)
    return {
        "result_id": info["result_id"], "created": info["created"], "study_name": study.get("name"), "study_type": study.get("type"),
        "study_id": study_id, "revision": run.get("study_revision"), "note": run.get("note") or None,
        "load": load if len(load) <= LOAD_CHARS else load[:LOAD_CHARS - 3] + "...", "differs": differs, "compared_to": before,
        "mesh_id": info["mesh"]["mesh_id"] or run.get("mesh_id"), "fidelity": mesh_name(study.get("mesh")) if run else None,
        "n_elements": info["mesh"]["n_tets"], "backend": (info.get("provenance") or {}).get("backend"),
    }


def run_line(info: Mapping[str, Any]) -> str:
    """Which run a picture shows, for the line under its title: ``Revision 3 · force 1 kN in -X on face 4 · quick mesh``."""
    from fea.results import loads

    run, study = _run_record(info), info.get("study") or {}
    fidelity = mesh_name(study.get("mesh")) if run else None
    load = loads.main_load(study)
    if load and study.get("type") == "buckling":  # not to be taken for the critical load in the title
        load = f"applied {load}"
    bits = [f"Revision {run['study_revision']}" if run.get("study_revision") else "",
            load if len(load) <= LOAD_CHARS else load[:LOAD_CHARS - 3] + "...", f"{fidelity} mesh" if fidelity else ""]
    text = " \u00b7 ".join(b for b in bits if b)
    return text[:1].upper() + text[1:]


def _materials_of(study: Mapping[str, Any], mesh_bodies: list[int]) -> tuple[dict[int, Material], list[str]]:
    """``{body id: material}`` from a stored study (a later assignment wins), and notes on what is missing."""
    from fea.core.materials import get_material

    out: dict[int, Material] = {}
    notes: list[str] = []
    for i, item in enumerate(study.get("materials") or []):
        selector = item.get("bodies") or {"by": "all"}
        by = selector.get("by")
        if by == "all":
            ids = mesh_bodies
        elif by == "id":
            ids = [int(b) for b in selector.get("ids", [])]
        else:
            notes.append(f"material assignment {i} selects bodies by '{by}', which the stored study did not resolve to ids; it was skipped")
            continue
        try:
            material = get_material(_as_material(item.get("material")))
        except (InputError, ValueError) as exc:
            notes.append(f"material assignment {i} could not be read: {getattr(exc, 'message', exc)}")
            continue
        out.update(dict.fromkeys(ids, material))
    missing = sorted(set(mesh_bodies) - set(out))
    if missing:
        notes.append(f"the stored study gives no material for body {listed(missing)}, so mass and safety factors that need it are left out")
    return out, notes


def _as_material(ref: Any) -> Any:
    from fea.core.materials import Material

    return Material(**ref) if isinstance(ref, Mapping) else ref
