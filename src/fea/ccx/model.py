"""Write the model part of a CalculiX input deck: nodes, C3D10 elements, sets, surfaces, materials, sections.

Node and element numbers are mesh indices plus one; set, surface and material names come from
``fea.ccx.names``; every value is SI (m, kg, s, N, Pa, K). The analysis steps are written by the step
writers and appended by ``write_deck``.

CalculiX 2.24 reads every real field with Fortran ``(f20.0)``: only the first 20 characters of a field count
(blanks do not). When the rest was part of the exponent the value changes without any message, ``-1.23...45e+02``
read as ``e+0`` for example; when the cut leaves something that is no number, CalculiX stops with an input error
(measured on both builds for node, load, boundary, step and material cards). So every real is written with at most
20 characters: exactly (it reads back as the same double) when a form that short exists, which covers every value of
at least 0.01 in size, else correctly rounded to the digits that fit, 14 or more. ``write_deck`` checks the step
text for the same limit. Lines stay within 132 characters.

Most of the formatting is vectorised with NumPy (digits are computed as integers and laid out in a byte matrix), so
a model of a million nodes is written in a few seconds.
"""

from __future__ import annotations

import io
import logging
import os
import re
import tempfile
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np

from fea.ccx import names
from fea.core.errors import InputError, MeshError
from fea.core.materials import Material, get_material
from fea.core.mesh import Mesh
from fea.core.study import StudySpec, StudyType

log = logging.getLogger(__name__)

#: CalculiX reads real fields with Fortran (f20.0): characters after the 20th are ignored (checked on 2.24).
REAL_FIELD_CHARS = 20
#: Significant digits every real gets at least (sign, ``d.ddddddddddddd``, exponent: exactly 20 characters).
REAL_DIGITS = 14
#: CalculiX input lines are at most 132 characters.
MAX_LINE_CHARS = 132
#: Most entries CalculiX accepts on one *NSET / *ELSET data line.
MAX_SET_ENTRIES = 16
#: CalculiX integer fields are at most 10 characters.
MAX_INT_CHARS = 10
#: Magnitudes below this are written as zero: an exponent below -99 does not fit the field.
FLUSH_TO_ZERO = 1e-99
#: Lines formatted per block; bounds the temporary memory on very large meshes.
BLOCK_LINES = 65_536
#: Study types whose materials get ``*PLASTIC`` when plasticity is on and the material has the data.
NONLINEAR_TYPES = frozenset({StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC, StudyType.DYNAMIC})

_POW10 = 10 ** np.arange(18, -1, -1, dtype=np.int64)  # 1e18 .. 1e0
_LONG_FIELD_RE = re.compile(rf"[^,=\n]{{{REAL_FIELD_CHARS + 1},}}")
_REAL_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][+-]?\d*)?")
_COMMA, _NEWLINE, _BLANK, _MINUS, _PLUS, _DOT, _E, _S, _ZERO = (ord(c) for c in ",\n -+.eS0")


@dataclass
class ModelInfo:
    """What ``write_model`` wrote: set and surface names, material mapping, counts and assumptions."""

    n_nodes: int = 0
    n_elements: int = 0
    face_ids: list[int] = field(default_factory=list)
    body_ids: list[int] = field(default_factory=list)
    node_sets: list[str] = field(default_factory=list)
    element_sets: list[str] = field(default_factory=list)
    surfaces: dict[str, int] = field(default_factory=dict)  # surface name -> element faces in it
    materials: dict[str, str] = field(default_factory=dict)  # deck material name -> Material.name
    body_material: dict[int, str] = field(default_factory=dict)  # body id -> deck material name
    plastic: dict[str, str] = field(default_factory=dict)  # deck material name -> "curve" | "perfectly_plastic"
    notes: list[str] = field(default_factory=list)  # assumptions and anything a reviewer should know
    path: str | None = None
    bytes_written: int = 0  # deck text, one byte per line end (a text stream may write two)
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe copy (body ids become text keys)."""
        out = asdict(self)
        out["body_material"] = {str(k): v for k, v in self.body_material.items()}
        return out


# --------------------------------------------------------------------------------------- formatting
_PAIRS = np.array([[_ZERO + i // 10, _ZERO + i % 10] for i in range(100)], dtype=np.uint8)


def _fixed_digits(values: np.ndarray, width: int) -> np.ndarray:
    """Zero-padded decimal digits of non-negative integers below ``10**width``, two digits per division."""
    v = values.astype(np.uint32 if width <= 9 else np.uint64)
    pairs = (width + 1) // 2
    out = np.empty((v.size, 2 * pairs), dtype=np.uint8)
    for k in range(pairs - 1, -1, -1):
        out[:, 2 * k : 2 * k + 2] = _PAIRS[v % 100]
        v //= 100
    return out[:, 2 * pairs - width :]


def format_ints(values: np.ndarray, width: int) -> np.ndarray:
    """Right-aligned, blank-padded decimal digits of non-negative integers as a ``(n, width)`` byte matrix."""
    v = np.asarray(values, dtype=np.int64).reshape(-1)
    if width > MAX_INT_CHARS:
        raise InputError(f"numbers with {width} digits do not fit CalculiX's {MAX_INT_CHARS}-character integer field")
    if v.size and (v.min() < 0 or v.max() >= 10**width):
        raise InputError(f"an id does not fit {width} digits")
    out = _fixed_digits(v, width)
    n_digits = np.maximum(np.searchsorted(_POW10[::-1], v, side="right"), 1)
    out[np.arange(width)[None, :] < (width - n_digits)[:, None]] = _BLANK
    return out


def format_reals(values: np.ndarray) -> np.ndarray:
    """Reals as a ``(n, 20)`` byte matrix, right-aligned: ``[-| ]d.ddddddddddddde[+|-]dd`` where these 14 digits
    are exact, else the text of ``real_text``."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(x).all():
        raise InputError("a value for the CalculiX deck is NaN or infinite")
    a = np.abs(x)
    a[a < FLUSH_TO_ZERO] = 0.0
    nz = a > 0.0
    e = np.zeros(x.shape, dtype=np.int64)
    e[nz] = np.floor(np.log10(a[nz])).astype(np.int64)
    scale = REAL_DIGITS - 1
    m = np.rint(a * 10.0 ** (scale - e))
    hi = m >= 10.0**REAL_DIGITS  # log10 rounded down one decade too few, or the mantissa rounded up to 10
    if hi.any():
        e[hi] += 1
        m[hi] = np.rint(a[hi] * 10.0 ** (scale - e[hi]))
    lo = nz & (m < 10.0**scale)
    if lo.any():
        e[lo] -= 1
        m[lo] = np.rint(a[lo] * 10.0 ** (scale - e[lo]))
    if e.size and np.abs(e).max() > 99:
        raise InputError("a value is too large for a CalculiX real field (|x| >= 1e100)")
    half = REAL_DIGITS // 2
    mi = m.astype(np.int64)
    upper, lower = np.divmod(mi, 10**half)
    out = np.empty((x.size, REAL_FIELD_CHARS), dtype=np.uint8)
    out[:, 0] = np.where((x < 0.0) & nz, _MINUS, _BLANK)
    out[:, 1:2] = _fixed_digits(upper // 10**(half - 1), 1)
    out[:, 2] = _DOT
    out[:, 3 : 2 + half] = _fixed_digits(upper % 10**(half - 1), half - 1)
    out[:, 2 + half : 3 + scale] = _fixed_digits(lower, half)
    out[:, 3 + scale] = _E
    out[:, 4 + scale] = np.where(e < 0, _MINUS, _PLUS)
    out[:, 5 + scale : 7 + scale] = _PAIRS[np.abs(e)]
    # m and 10**|scale - e| are exact for |scale - e| <= 22, so this is the double the text reads back as
    p = 10.0 ** np.abs(scale - e)
    exact = (np.abs(scale - e) <= 22) & (np.where(scale >= e, m / p, m * p) == a)
    rest = np.flatnonzero(~exact & nz)
    if rest.size:
        text = "".join([_fit(v).rjust(REAL_FIELD_CHARS) for v in x[rest].tolist()]).encode("ascii")
        out[rest] = np.frombuffer(text, np.uint8).reshape(-1, REAL_FIELD_CHARS)
    return out


def _fit(v: float) -> str:
    """The most precise text of a finite real in 20 characters."""
    text = repr(v)
    if len(text) <= REAL_FIELD_CHARS:
        return text
    if text.startswith(("0.", "-0.")) and len(text) == REAL_FIELD_CHARS + 1:
        return text.replace("0.", ".", 1)
    for digits in range(16, REAL_DIGITS - 2, -1):
        mantissa, _, exponent = f"{v:.{digits}e}".partition("e")
        text = f"{mantissa}e{int(exponent)}"
        if len(text) <= REAL_FIELD_CHARS:
            break
    return text


def real_text(value: float) -> str:
    """One real for a deck: the shortest exact form when it fits 20 characters, else correctly rounded to fit."""
    v = float(value)
    if not np.isfinite(v):
        raise InputError("a value for the CalculiX deck is NaN or infinite")
    return _fit(v if abs(v) >= FLUSH_TO_ZERO else 0.0)


def _join_columns(columns: list[np.ndarray]) -> bytes:
    """Byte matrices side by side, separated by commas, one line per row."""
    n = columns[0].shape[0]
    parts: list[np.ndarray] = []
    for i, col in enumerate(columns):
        if i:
            parts.append(np.full((n, 1), _COMMA, dtype=np.uint8))
        parts.append(col)
    parts.append(np.full((n, 1), _NEWLINE, dtype=np.uint8))
    return np.hstack(parts).tobytes()


def _digits(n: int) -> int:
    return len(str(max(int(n), 1)))


class _Sink:
    """Writes deck text to a binary or text stream and counts its bytes (before any newline translation)."""

    def __init__(self, stream: IO[Any]):
        self.stream = stream
        self.text = isinstance(stream, io.TextIOBase)
        self.n = 0

    def write(self, data: bytes | str) -> None:
        raw = data.encode("ascii") if isinstance(data, str) else data
        self.stream.write(raw.decode("ascii") if self.text else raw)
        self.n += len(raw)

    def card(self, line: str) -> None:
        if len(line) > MAX_LINE_CHARS:
            raise InputError(f"a deck line is longer than {MAX_LINE_CHARS} characters: {line[:60]}...")
        self.write(line + "\n")


@contextmanager
def _replacing(path: Path) -> Iterator[IO[bytes]]:
    """A new file next to ``path`` that takes its place when the block succeeds; an old deck survives a failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            yield fh
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


# ------------------------------------------------------------------------------------ deck sections
def _id_table(max_id: int) -> np.ndarray:
    """Text of every id 0..max_id, blank-padded to one width: ids are then formatted by a gather."""
    width = _digits(max_id)
    return format_ints(np.arange(max_id + 1, dtype=np.int64), width)


def _write_nodes(sink: _Sink, nodes: np.ndarray, ids: np.ndarray) -> None:
    sink.card(f"*NODE, NSET={names.ALL_NODES}")
    for start in range(0, len(nodes), BLOCK_LINES):
        block = nodes[start : start + BLOCK_LINES]
        xyz = format_reals(block.reshape(-1)).reshape(len(block), 3, REAL_FIELD_CHARS)
        sink.write(_join_columns([ids[start + 1 : start + 1 + len(block)], xyz[:, 0], xyz[:, 1], xyz[:, 2]]))


def _write_elements(sink: _Sink, mesh: Mesh, body: int, idx: np.ndarray, ids: np.ndarray) -> None:
    sink.card(f"*ELEMENT, TYPE=C3D10, ELSET={names.body_element_set(body)}")
    for start in range(0, len(idx), BLOCK_LINES):
        sel = idx[start : start + BLOCK_LINES]
        rows = np.empty((len(sel), 11), dtype=np.int64)
        rows[:, 0] = sel + 1
        rows[:, 1:] = mesh.tets[sel] + 1
        chars = ids[rows]
        sink.write(_join_columns([chars[:, k] for k in range(11)]))


def _write_id_lines(sink: _Sink, values: np.ndarray, ids: np.ndarray) -> None:
    """Data lines of a *NSET / *ELSET: 1-based ids, as many per line as the limits allow."""
    values = np.asarray(values, dtype=np.int64)
    if values.size == 0:
        return
    width = ids.shape[1]
    per = min(MAX_SET_ENTRIES, (MAX_LINE_CHARS + 1) // (width + 1))
    full = (len(values) // per) * per
    step = BLOCK_LINES * per
    for start in range(0, full, step):
        chars = ids[values[start : min(full, start + step)]].reshape(-1, per, width)
        sink.write(_join_columns([chars[:, k] for k in range(per)]))
    if full < len(values):
        sink.write(",".join(str(v) for v in values[full:].tolist()) + "\n")


def _write_set_names(sink: _Sink, entries: list[str]) -> None:
    """Data lines of an *ELSET made of other sets, within the entry and the line limit."""
    line: list[str] = []
    for entry in entries:
        if line and (len(line) == MAX_SET_ENTRIES or len(",".join([*line, entry])) > MAX_LINE_CHARS):
            sink.card(",".join(line))
            line = []
        line.append(entry)
    if line:
        sink.card(",".join(line))


def _write_surface(sink: _Sink, name: str, elems: np.ndarray, labels: np.ndarray, ids: np.ndarray) -> None:
    sink.card(f"*SURFACE, NAME={name}, TYPE=ELEMENT")
    for start in range(0, len(elems), BLOCK_LINES):
        e = elems[start : start + BLOCK_LINES]
        lab = np.empty((len(e), 2), dtype=np.uint8)
        lab[:, 0] = _S
        lab[:, 1] = labels[start : start + BLOCK_LINES] + _ZERO
        sink.write(_join_columns([ids[e], lab]))


# ---------------------------------------------------------------------------------------- materials
def _selector_bodies(selector: Any, mesh_bodies: list[int]) -> list[int]:
    by = getattr(selector, "by", None)
    if by == "all":
        return list(mesh_bodies)
    if by == "id":
        return sorted(int(b) for b in selector.ids)
    raise InputError(
        f"material assignment selects bodies by '{by}'",
        code="study_not_resolved",
        hint="resolve the study first (fea.core.study.resolve_study)",
    )


def _same(a: Material, b: Material) -> bool:
    return a.model_dump() == b.model_dump()


def _resolve_materials(
    mesh: Mesh, study: StudySpec, table: Mapping[int, Material] | None, notes: list[str]
) -> tuple[list[Material | None], dict[int, int]]:
    """Material per assignment and the assignment that owns each body (a later assignment wins)."""
    mesh_bodies = [int(b) for b in mesh.body_ids()]
    table = dict(table or {})
    owner: dict[int, int] = {}
    for i, assignment in enumerate(study.materials):
        ids = _selector_bodies(assignment.bodies, mesh_bodies)
        absent = sorted(set(ids) - set(mesh_bodies))
        if absent:
            notes.append(f"{names.material_name(i)}: assigned to bodies {absent} that have no elements in this mesh")
        for b in ids:
            if b in owner and b in mesh_bodies:
                notes.append(
                    f"body {b}: assignment {i + 1} replaces assignment {owner[b] + 1} (a later assignment wins)"
                )
            owner[b] = i
    missing = [b for b in mesh_bodies if b not in owner]
    if missing:
        raise InputError(
            f"bodies {missing} have no material assignment",
            code="material_missing",
            hint="add a material assignment for every body",
        )

    out: list[Material | None] = []
    for i, assignment in enumerate(study.materials):
        mine = [b for b in mesh_bodies if owner[b] == i]
        named: Material | None
        try:
            named = get_material(assignment.material)
        except InputError:
            named = None
        given = [table[b] for b in mine if b in table]
        if given:
            first = given[0]
            if any(not _same(first, m) for m in given[1:]):
                raise InputError(
                    f"bodies {mine} share material assignment {i + 1}, but the materials table gives them different materials",
                    code="material_conflict",
                    hint="split the assignment so each material has its own",
                )
            others = [b for b in mine if b not in table]
            if others and named is not None and not _same(first, named):
                raise InputError(
                    f"the materials table gives '{first.name}' for body(ies) {[b for b in mine if b in table]}, while "
                    f"body(ies) {others} of the same material assignment {i + 1} keep '{named.name}'",
                    code="material_conflict",
                    hint="give every body in the table, or split the assignment so each material has its own",
                )
            if others and named is None:
                notes.append(f"{names.material_name(i)}: body(ies) {others} are not in the materials table; they get "
                             f"'{first.name}' like the other bodies of assignment {i + 1}")
            if named is not None and not _same(first, named):
                notes.append(
                    f"{names.material_name(i)}: the study names '{named.name}', the materials table gives "
                    f"'{first.name}' with other values for bodies {mine}; the table was used"
                )
            out.append(first)
        elif named is not None:
            out.append(named)
        elif mine:
            get_material(assignment.material)  # raises the library's error with its hint
        else:
            notes.append(f"{names.material_name(i)}: unknown material and no body uses it; not written")
            out.append(None)
    return out, owner


def _material_lines(deck_name: str, mat: Material, study: StudySpec, info: ModelInfo) -> list[str]:
    r = real_text
    label = " ".join(mat.name.encode("ascii", "replace").decode("ascii").split())  # one line, whatever the name
    lines = [f"** {deck_name}: {label}"[:MAX_LINE_CHARS], f"*MATERIAL, NAME={deck_name}"]
    lines += ["*ELASTIC", f"{r(mat.youngs_modulus)},{r(mat.poisson_ratio)}"]
    lines += ["*DENSITY", r(mat.density)]
    if mat.thermal_expansion is not None:
        lines += [f"*EXPANSION, ZERO={r(mat.reference_temperature)}", r(mat.thermal_expansion)]
    if mat.conductivity is not None:
        lines += ["*CONDUCTIVITY", r(mat.conductivity)]
    if mat.specific_heat is not None:
        lines += ["*SPECIFIC HEAT", r(mat.specific_heat)]
    if study.type in NONLINEAR_TYPES and study.nonlinear.plasticity:
        if mat.plastic_curve:
            lines.append("*PLASTIC")
            lines += [f"{r(s)},{r(ep)}" for s, ep in mat.plastic_curve]
            info.plastic[deck_name] = "curve"
        elif mat.yield_strength is not None:
            lines += ["*PLASTIC", f"{r(mat.yield_strength)},0."]
            info.plastic[deck_name] = "perfectly_plastic"
            info.notes.append(
                f"{deck_name} ({mat.name}): no hardening curve, so perfectly plastic at the yield strength "
                f"{mat.yield_strength / 1e6:g} MPa (assumption)"
            )
        else:
            info.notes.append(f"{deck_name} ({mat.name}): no plastic curve or yield strength, so it stays elastic")
    return lines


# --------------------------------------------------------------------------------------- public API
def write_model(
    mesh: Mesh,
    study: StudySpec,
    materials: Mapping[int, Material] | None,
    stream_or_path: str | Path | IO[Any],
) -> ModelInfo:
    """Write nodes, C3D10 elements, sets, face surfaces, materials and sections; return what was written."""
    t0 = time.perf_counter()
    if isinstance(stream_or_path, (str, Path)):
        path = Path(stream_or_path)
        with _replacing(path) as fh:
            info = write_model(mesh, study, materials, fh)
        info.path = str(path)
        info.seconds = time.perf_counter() - t0
        return info

    mesh.validate()
    if mesh.n_tets == 0:
        raise MeshError("the mesh has no elements", code="empty_mesh")
    sink = _Sink(stream_or_path)
    info = ModelInfo(n_nodes=mesh.n_nodes, n_elements=mesh.n_tets)
    mats, owner = _resolve_materials(mesh, study, materials, info.notes)

    tiny = int(np.count_nonzero((mesh.nodes != 0.0) & (np.abs(mesh.nodes) < FLUSH_TO_ZERO)))
    if tiny:
        info.notes.append(f"{tiny} coordinates smaller than {FLUSH_TO_ZERO:g} m were written as zero")

    sink.card("** Model written by fea.ccx.model. Units: m, kg, s, N, Pa, K. Ids are mesh indices + 1.")
    sink.card(f"** Nodes {mesh.n_nodes}, C3D10 elements {mesh.n_tets}, mesh hash {mesh.content_hash()[:16]}")
    ids = _id_table(max(mesh.n_nodes, mesh.n_tets))
    _write_nodes(sink, mesh.nodes, ids)
    info.node_sets.append(names.ALL_NODES)

    body_ids = [int(b) for b in mesh.body_ids()]
    info.body_ids = body_ids
    order = np.argsort(mesh.tet_body, kind="stable")
    bounds = np.searchsorted(mesh.tet_body[order], body_ids + [body_ids[-1] + 1], side="left")
    for k, b in enumerate(body_ids):
        _write_elements(sink, mesh, b, np.sort(order[bounds[k] : bounds[k + 1]]), ids)
        info.element_sets.append(names.body_element_set(b))
    sink.card(f"*ELSET, ELSET={names.ALL_ELEMENTS}")
    _write_set_names(sink, [names.body_element_set(b) for b in body_ids])
    info.element_sets.append(names.ALL_ELEMENTS)

    face_ids = [int(f) for f in mesh.face_ids()]
    info.face_ids = face_ids
    tri_order = np.argsort(mesh.tri_face, kind="stable")
    tri_bounds = np.searchsorted(mesh.tri_face[tri_order], face_ids + [face_ids[-1] + 1 if face_ids else 0])
    for k, f in enumerate(face_ids):
        tris = np.sort(tri_order[tri_bounds[k] : tri_bounds[k + 1]])
        sink.card(f"*NSET, NSET={names.face_node_set(f)}")
        _write_id_lines(sink, np.unique(mesh.tris[tris]).astype(np.int64) + 1, ids)
        info.node_sets.append(names.face_node_set(f))
        elems = mesh.tri_tet[tris].astype(np.int64) + 1
        labels = mesh.tri_local[tris].astype(np.int64) + 1
        _write_surface(sink, names.face_surface(f), elems, labels, ids)
        info.surfaces[names.face_surface(f)] = int(len(tris))

    for i, mat in enumerate(mats):
        if mat is None:
            continue
        deck_name = names.material_name(i)
        for line in _material_lines(deck_name, mat, study, info):
            sink.card(line)
        info.materials[deck_name] = mat.name
    for b in body_ids:
        deck_name = names.material_name(owner[b])
        sink.card(f"*SOLID SECTION, ELSET={names.body_element_set(b)}, MATERIAL={deck_name}")
        info.body_material[b] = deck_name

    info.bytes_written = sink.n
    info.seconds = time.perf_counter() - t0
    log.debug("wrote CalculiX model: %d nodes, %d elements, %d bytes in %.2f s",
              mesh.n_nodes, mesh.n_tets, sink.n, info.seconds)
    return info


def _deck_text(text: str | Iterable[str], what: str) -> bytes:
    """Cards written elsewhere, checked against what CalculiX can read, ending with a line end."""
    text = text if isinstance(text, str) else "\n".join(text)
    try:
        raw = text.encode("ascii")
    except UnicodeEncodeError as exc:
        raise InputError(f"{what} contains characters CalculiX cannot read (ASCII only)") from exc
    for line in text.splitlines():
        if len(line) > MAX_LINE_CHARS:
            raise InputError(f"{what} has lines longer than {MAX_LINE_CHARS} characters: {line[:60]}...")
    for m in _LONG_FIELD_RE.finditer(text):
        number = "".join(m.group().split())
        line = text[text.rfind("\n", 0, m.start()) + 1 : m.end()]
        if len(number) > REAL_FIELD_CHARS and _REAL_RE.fullmatch(number) and not line.startswith("**"):
            raise InputError(
                f"{what} has a number of more than {REAL_FIELD_CHARS} characters: {line[:80]}",
                code="deck_number_too_long",
                hint=f"CalculiX reads the first {REAL_FIELD_CHARS} characters only, which can change the value by powers "
                     "of ten; write numbers with fea.ccx.model.real_text",
            )
    return raw if not raw or raw.endswith(b"\n") else raw + b"\n"


def write_deck(
    path: str | Path,
    mesh: Mesh,
    study: StudySpec,
    materials: Mapping[int, Material] | None,
    step_text: str | Iterable[str],
    *,
    model_cards: str | Iterable[str] = "",
) -> ModelInfo:
    """Write a complete ``.inp`` deck: the model, the model cards, then the step text from the step writers.

    ``model_cards`` are cards that need the model's sets and surfaces but must stand before the first ``*STEP``:
    initial conditions, amplitudes, contact pairs, equations, physical constants. The step text may still begin with
    such cards; ``model_cards`` come before them. A file already at ``path`` is replaced only when the whole new deck
    was written, so a failure leaves it as it was.
    """
    t0 = time.perf_counter()
    path = Path(path)
    if path.suffix.lower() != ".inp":
        raise InputError(f"a CalculiX deck must end in .inp, got '{path.name}'", hint="CalculiX runs 'jobname.inp'")
    cards = _deck_text(model_cards, "the model cards")
    if re.search(rb"(?im)^\s*\*\s*(?:end\s*)?step\b", cards):
        raise InputError("the model cards contain a step", hint="pass steps as step_text")
    tail = cards + _deck_text(step_text, "the step text")
    with _replacing(path) as fh:
        info = write_model(mesh, study, materials, fh)
        fh.write(tail)
    info.bytes_written += len(tail)
    info.path = str(path)
    info.seconds = time.perf_counter() - t0
    return info
