"""Parquet tables of a result, and a DuckDB connection with views over them for SQL questions.

Tables (one Parquet file each, zstd):

* ``nodes``: node, x, y, z (m).
* ``node_faces``: node, face (every CAD face a boundary node lies on). ``node_bodies``: node, body.
* ``elements``: element, body, n0..n9 (TET10 node ids).
* ``faces``: face, area (m^2), n_tris, n_nodes.
* ``steps``: step, position, kind, value, value_unit, label, meta. ``meta`` is the step's ``ResultStep.meta``
  as JSON text (``{}`` when empty), read in SQL as ``meta->>'$.converged'``; NaN and infinity in it become null.
* ``energy_history`` (when a dynamic run kept one): time (s), then one column per energy (J; ``balance_error`` columns have no
  unit), one row per record, in float64. It is recorded more often than the fields; join it to ``steps`` on ``steps.value = time``.
* ``node_results``: step, node, then one column per scalar field, named as the field with ``.`` -> ``_``
  (``stress.von_mises`` -> ``stress_von_mises``). One row per node and step; NULL where a step lacks the field.
  A stored node field that ``derive.FIELDS`` does not know comes after them under its own name: one column for a
  scalar, else one per component (``_x``, ``_y``, ``_z`` for three, ``_xx`` .. ``_zx`` for six, else its position).
  Its unit is null in ``tables.json``, because nobody stated one.
* ``element_results`` (when a step has element fields to write): step, element, then the element fields: one column
  for a scalar (``stress_error``), one per component otherwise. One row per element and step; NULL where a step
  lacks the field. Integration-point fields are large, so they are written only with ``include_ip=True``:
  ``stress_ip0_xx`` .. ``stress_ip3_zx``, ``strain_ip0_xx`` .., ``plastic_strain_ip0`` .. ``plastic_strain_ip3``.

``tables.json`` next to them maps the columns to their field name, unit and label: ``columns`` for
``node_results``, the geometry tables and ``energy_history``, ``element_columns`` for ``element_results``. ``include_ip`` says whether
integration-point fields were asked for, and ``not_tabulated`` lists every stored field that is in no table, with the
reason: those, and an unknown node field with more than ``MAX_UNKNOWN_COMPONENTS`` components or with a column name that
is taken. Read them with ``load_result``.

NaN (no value at that node or element) is written as NULL in every float column of ``node_results`` and
``element_results``, so ``max``, ``sum`` and ``avg`` skip it; infinity stays infinity. ``nan_as_null`` in
``tables.json`` lists the columns and steps where that happened, which tells such a NULL from a missing field.
The field file keeps the NaN.

``tables.json`` is written last and removed first, so tables without it are incomplete and ``open_tables`` refuses them.

Example: the ten highest von Mises nodes on face 7 in step 2::

    SELECT r.node, r.stress_von_mises FROM node_results r JOIN node_faces f USING (node)
    WHERE f.face = 7 AND r.step = 2 ORDER BY r.stress_von_mises DESC LIMIT 10
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from fea.core.errors import InputError, JobCancelled
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import FIELD_UNITS, STRESS_COMPONENTS, ResultSet
from fea.results import derive
from fea.results.vtkhdf import COMPONENT_NAMES, json_safe, warn_non_finite

log = logging.getLogger(__name__)

#: Parquet compression codec.
COMPRESSION = "zstd"
#: Threads DuckDB may use (the machine is shared).
DUCKDB_THREADS = 8
#: Most components of a node field without an entry in ``derive.FIELDS`` that get a column each.
MAX_UNKNOWN_COMPONENTS = 36
_STEP_UNITS = {"static": "1", "increment": "1", "mode": "Hz", "buckling_mode": "1", "time": "s", "thermal": "1"}
#: Written last, so its presence says that the tables are complete.
MANIFEST = "tables.json"
TABLES = ("nodes", "node_faces", "node_bodies", "elements", "faces", "steps", "energy_history", "node_results", "element_results")


def column_name(field_name: str) -> str:
    """SQL column name of a field name: ``stress.von_mises`` -> ``stress_von_mises``."""
    return field_name.replace(".", "_")


def _scalar_node_fields(result: ResultSet, materials) -> list[str]:
    names: list[str] = []
    for st in result.steps:
        for n in derive.available_fields(st, materials=materials):
            f = derive.FIELDS[n]
            if f.shape == "scalar" and f.location == "node" and n not in names:
                names.append(n)
    order = list(derive.FIELDS)
    return sorted(names, key=order.index)


class _Column(NamedTuple):
    """One column of a stored field: ``index`` picks it out of the field's trailing axes."""

    column: str
    field: str
    index: tuple[int, ...]
    shape: tuple[int, ...]  # the field's trailing axes
    component: str | None
    dtype: np.dtype


def _element_columns(result: ResultSet, n_tets: int, include_ip: bool) -> tuple[list[_Column], list[str]]:
    """The columns of ``element_results`` and the integration-point fields left out, in order of first appearance.

    Shape and type come from the first step that has a field, because reading a field may cost a file read.
    """
    fields: dict[str, tuple[tuple[int, ...], np.dtype]] = {}
    left_out: list[str] = []
    for st in result.steps:
        for name in st.elem_fields:
            if name in fields or name in left_out:
                continue
            if not include_ip and _is_ip_field(name):
                left_out.append(name)  # known from its name, so it is not even read
                continue
            a = np.asarray(st.elem_fields[name])
            _check_rows(name, a, (n_tets, *a.shape[1:]), st.index)
            if a.ndim > 2 and not include_ip:
                left_out.append(name)
            else:
                fields[name] = (a.shape[1:], a.dtype)
    out = []
    for name, (trailing, dtype) in fields.items():
        labels = COMPONENT_NAMES.get(name, ())
        for index in np.ndindex(*trailing):
            component = None
            column = column_name(name)
            if index:
                component = labels[index[-1]] if len(labels) == trailing[-1] else str(index[-1])
                if _is_ip_field(name) and len(index) == 1:  # one number per integration point
                    component = f"ip{index[0]}"
                    column = column.removesuffix("_ip")
                elif len(index) > 1:  # one tensor per integration point, numbered like store.export_vtu
                    component = f"ip{int(np.ravel_multi_index(index[:-1], trailing[:-1]))}_{component}"
                    column = column.removesuffix("_ip")
                column = f"{column}_{component}"
            out.append(_Column(column, name, index, trailing, component, dtype))
    columns = ["step", "element", *(c.column for c in out)]
    twice = sorted({c for c in columns if columns.count(c) > 1})
    if twice:
        raise InputError(f"element fields give the same table column twice: {', '.join(twice)}", code="bad_field_name",
                         hint="rename the element field")
    return out, left_out


def _unknown_node_columns(result: ResultSet, n_nodes: int, taken: list[str]) -> tuple[list[_Column], dict[str, str]]:
    """Columns for the node fields that ``derive.FIELDS`` does not know, and those left out with the reason.

    ``taken`` are the columns that ``node_results`` has already.
    """
    columns: list[_Column] = []
    left_out: dict[str, str] = {}
    used, seen = set(taken), set()
    for st in result.steps:
        for name in st.node_fields:
            if name in derive.FIELDS or name in seen:
                continue
            seen.add(name)
            a = np.asarray(st.node_fields[name])
            _check_rows(name, a, (n_nodes, *a.shape[1:]), st.index, "node")
            trailing = a.shape[1:]
            size = int(np.prod(trailing, dtype=np.int64))
            if size > MAX_UNKNOWN_COMPONENTS:
                left_out[name] = f"it has {size} components, more than the {MAX_UNKNOWN_COMPONENTS} that get a column each"
                continue
            if a.dtype.kind not in "fiub":
                left_out[name] = f"its type {a.dtype} is not a number"
                continue
            labels = {3: ("x", "y", "z"), 6: STRESS_COMPONENTS}.get(trailing[0]) if len(trailing) == 1 else None
            new = []
            for index in np.ndindex(*trailing):
                component = (labels[index[0]] if labels else "_".join(map(str, index))) if index else None
                new.append(_Column(column_name(name) + (f"_{component}" if component else ""), name, index, trailing, component, a.dtype))
            if clash := sorted({c.column for c in new} & used):
                left_out[name] = f"another field has the column {clash[0]}"
                continue
            used.update(c.column for c in new)
            columns += new
    return columns, left_out


def _is_ip_field(name: str) -> bool:
    return name in derive.FIELDS and derive.FIELDS[name].shape in ("ip_tensor", "ip_scalar")


def _check_rows(name: str, a: np.ndarray, expected: tuple[int, ...], step: int, place: str = "element") -> None:
    if a.shape != expected:
        raise InputError(f"{place} field {name!r} has shape {a.shape} in step {step}; expected {expected}",
                         code="field_shape", hint=f"one row per {'node' if place == 'node' else 'tetrahedron'}, and one shape across steps")


def _stored_part(a: Any, c: _Column, rows: int, step: int, place: str, target: Any) -> np.ndarray:
    """The values of one column on one step as the Arrow type ``target``, after checking that the field kept its shape and type."""
    v = np.asarray(a)
    _check_rows(c.field, v, (rows, *c.shape), step, place)
    if v.dtype.kind == "f" and c.dtype.kind != "f":
        raise InputError(f"{place} field {c.field!r} is {c.dtype} in one step and {v.dtype} in step {step}",
                         code="field_dtype", hint="a field keeps one type across steps")
    return np.ascontiguousarray(v[(slice(None), *c.index)]).astype(target.to_pandas_dtype())


def _column_record(c: _Column) -> dict[str, Any]:
    """What ``tables.json`` says about the column of a stored field."""
    return {"field": c.field, "component": c.component, "unit": FIELD_UNITS.get(c.field),
            "label": _field_label(c.field) + (f", {c.component}" if c.component else "")}


def _not_tabulated(result: ResultSet, nodal: Mapping[str, str], ip_fields: list[str]) -> list[dict[str, Any]]:
    """Every stored field that no table holds, with the steps that have it and why it was left out (``nodal``: field -> reason)."""
    ip = dict.fromkeys(ip_fields, "integration-point values are written only with include_ip=True")
    return [{"field": name, "location": location, "reason": reason, "steps": [int(s.index) for s in result.steps if name in getattr(s, attr)]}
            for reasons, location, attr in ((nodal, "node", "node_fields"), (ip, "element", "elem_fields"))
            for name, reason in reasons.items()]


class _NanAsNull:
    """Turns arrays into Arrow columns with NULL for NaN, and keeps the record of where that was done."""

    def __init__(self) -> None:
        self._found: dict[tuple[str, str], dict[str, Any]] = {}

    def column(self, a: np.ndarray, table: str, column: str, field: str, step: int) -> Any:
        import pyarrow as pa

        out = pa.array(a, from_pandas=True)  # NaN -> null; infinity is kept
        if out.null_count:
            entry = self._found.setdefault((table, column), {"table": table, "column": column, "field": field, "steps": [], "rows": []})
            entry["steps"].append(int(step))
            entry["rows"].append(int(out.null_count))
        return out

    def record(self) -> list[dict[str, Any]]:
        return list(self._found.values())


def _field_label(name: str) -> str:
    return derive.FIELDS[name].label if name in derive.FIELDS else name.replace("_", " ").capitalize()


def _pairs(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique (a, b) pairs sorted by a then b, as two int32 arrays."""
    if a.size == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    base = int(b.max()) + 1
    key = np.unique(a.astype(np.int64) * base + b.astype(np.int64))
    return (key // base).astype(np.int32), (key % base).astype(np.int32)


def write_tables(result: ResultSet, mesh: Mesh, directory: str | Path, *,
                 materials: Mapping[int, Material] | None = None, float32: bool = False,
                 include_ip: bool = False, progress: Callable[[float, str], None] | None = None,
                 cancel: Callable[[], Any] | None = None) -> dict[str, Any]:
    """Write the result as Parquet tables into ``directory``; returns file sizes (bytes) and timings (s).

    ``include_ip`` adds the integration-point fields (24 columns for ``stress_ip`` with 4 points per element).
    Stored fields that end up in no table are listed under ``not_tabulated``, here and in ``tables.json``. So are,
    under ``nan_as_null``, the columns where NaN was written as NULL: ``steps`` and, in the same order, ``rows``.

    ``progress(fraction, message)`` is called before each table and step with a fraction that never decreases, and
    with 1.0 at the end. ``cancel()`` is asked at the same places; when it returns true or raises ``JobCancelled``
    the run stops. A run that stops after it began to write removes every table in ``directory``, an older set
    included; write into a new directory and rename it to keep the older set until the new one is complete.
    """
    from fea.results.query import energy_history, energy_history_unit

    t0 = time.perf_counter()
    out = Path(directory)
    idx_steps = [int(s.index) for s in result.steps]
    if len(set(idx_steps)) != len(idx_steps):
        raise InputError("step indices must be unique to write tables")
    elem_columns, ip_left_out = _element_columns(result, mesh.n_tets, include_ip)
    energy = energy_history(result)
    names = _scalar_node_fields(result, materials)
    n, ne, n_steps = mesh.n_nodes, mesh.n_tets, len(result.steps)
    unknown, nodal_left_out = _unknown_node_columns(result, n, ["step", "node", *(column_name(x) for x in names)])
    work = _Progress(4 * n + 12 * ne + n_steps * n * (2 + len(names) + len(unknown)) + (n_steps * ne * (2 + len(elem_columns)) if elem_columns else 0),
                     progress, cancel)
    work.next("writing the mesh tables")  # a cancel that is already there leaves the directory as it is
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).unlink(missing_ok=True)  # from here on until it is written again, nothing trusts the directory
    try:
        _write_mesh_tables(result, mesh, out, work)
        _write_energy_history(energy, out, work)
        nulls = _NanAsNull()
        _write_node_results(result, mesh, out, names, unknown, materials, float32, nulls, work)
        _write_element_results(result, mesh, out, elem_columns, float32, nulls, work)
        work.next("finishing the tables")
        not_tabulated = _not_tabulated(result, nodal_left_out, ip_left_out)
        columns = {column_name(x): {"field": x, "unit": derive.FIELDS[x].unit, "label": derive.FIELDS[x].label} for x in names}
        columns.update({c.column: _column_record(c) for c in unknown})
        columns.update({"x": {"unit": "m"}, "y": {"unit": "m"}, "z": {"unit": "m"}, "area": {"unit": "m^2"}})
        for key in energy:
            columns.setdefault(column_name(key), {"unit": energy_history_unit(key)})
        element_columns = {c.column: _column_record(c) for c in elem_columns}
        manifest = {"format": "fea-tables", "version": 2, "n_nodes": n, "n_elements": ne,
                    "steps": idx_steps, "columns": columns, "element_columns": element_columns, "float32": float32,
                    "include_ip": include_ip, "not_tabulated": not_tabulated, "nan_as_null": nulls.record(),
                    "note": "mode-shape fields have no physical amplitude"}
        (out / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    except BaseException:
        _remove_tables(out)
        raise
    if progress is not None:
        progress(1.0, "tables written")
    files = {p.name: p.stat().st_size for p in sorted(out.glob("*.parquet"))}
    return {"directory": str(out), "files": files, "total_bytes": int(sum(files.values())), "rows": n * n_steps,
            "columns": [*names, *dict.fromkeys(c.field for c in unknown)], "not_tabulated": not_tabulated, "nan_as_null": nulls.record(),
            "seconds": time.perf_counter() - t0}


class _Progress:
    """Tells the caller how far the tables are and asks whether to stop. One unit of work is one value to write."""

    def __init__(self, total: int, progress: Callable[[float, str], None] | None, cancel: Callable[[], Any] | None) -> None:
        self._total, self._done = max(total, 1), 0
        self._progress, self._cancel = progress, cancel

    def next(self, message: str) -> None:
        """Call before each piece of work. Raises ``JobCancelled`` when the caller wants to stop."""
        if self._cancel is not None and self._cancel():
            raise JobCancelled("writing the result tables was cancelled")
        if self._progress is not None:
            self._progress(min(self._done / self._total, 1.0), message)

    def add(self, values: int) -> None:
        self._done += values


def _remove_tables(directory: Path) -> None:
    """Remove what an unfinished run left. A file that is in use stays, but without ``tables.json`` nothing trusts it."""
    for name in (MANIFEST, *(f"{t}.parquet" for t in TABLES)):
        try:
            (directory / name).unlink(missing_ok=True)
        except OSError as exc:
            log.warning("could not remove %s of an unfinished table export: %s", directory / name, exc)


def _write_mesh_tables(result: ResultSet, mesh: Mesh, out: Path, work: _Progress) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from fea.results.query import face_area

    non_finite: dict[str, str] = {}
    metas = [json.dumps(json_safe(s.meta, f"steps[{pos}].meta", non_finite), allow_nan=False)
             for pos, s in enumerate(result.steps)]
    warn_non_finite(f"tables in {out}", non_finite)

    def pairs(a: str, b: str, left: np.ndarray, right: np.ndarray) -> dict[str, np.ndarray]:
        return dict(zip((a, b), _pairs(left, right), strict=True))

    def faces() -> dict[str, np.ndarray]:
        ids = mesh.face_ids()
        return {
            "face": ids.astype(np.int32),
            "area": np.array([face_area(mesh, [int(f)]) for f in ids]),
            "n_tris": np.array([int((mesh.tri_face == f).sum()) for f in ids], dtype=np.int32),
            "n_nodes": np.array([mesh.face_nodes([int(f)]).size for f in ids], dtype=np.int32),
        }

    steps = result.steps
    tables: dict[str, tuple[int, Callable[[], dict[str, Any]]]] = {  # values to write (small tables count as none), content
        "nodes": (4 * mesh.n_nodes, lambda: {"node": np.arange(mesh.n_nodes, dtype=np.int32),
                                             "x": mesh.nodes[:, 0], "y": mesh.nodes[:, 1], "z": mesh.nodes[:, 2]}),
        "node_faces": (0, lambda: pairs("node", "face", mesh.tris.reshape(-1), np.repeat(mesh.tri_face, 6))),
        "node_bodies": (0, lambda: pairs("node", "body", mesh.tets.reshape(-1), np.repeat(mesh.tet_body, 10))),
        "elements": (12 * mesh.n_tets, lambda: {"element": np.arange(mesh.n_tets, dtype=np.int32), "body": mesh.tet_body,
                                                **{f"n{k}": mesh.tets[:, k] for k in range(10)}}),
        "faces": (0, faces),
        "steps": (0, lambda: {
            "step": np.array([int(s.index) for s in steps], dtype=np.int32),
            "position": np.arange(len(steps), dtype=np.int32),
            "kind": [s.kind for s in steps],
            "value": np.array([s.value for s in steps], dtype=np.float64),
            "value_unit": [_STEP_UNITS.get(s.kind, "") for s in steps],
            "label": [s.label for s in steps],
            "meta": pa.array(metas, type=pa.string()),
        }),
    }
    for name, (values, content) in tables.items():
        work.next("writing the mesh tables")
        pq.write_table(pa.table(content()), out / f"{name}.parquet", compression=COMPRESSION)
        work.add(values)


def _write_energy_history(energy: Mapping[str, np.ndarray], out: Path, work: _Progress) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = out / "energy_history.parquet"
    if not energy:
        path.unlink(missing_ok=True)
        return
    work.next("writing the energy history")
    pq.write_table(pa.table({column_name(k): pa.array(a, from_pandas=True) for k, a in energy.items()}), path, compression=COMPRESSION)


def _write_node_results(result: ResultSet, mesh: Mesh, out: Path, names: list[str], unknown: list[_Column],
                        materials: Mapping[int, Material] | None, float32: bool, nulls: _NanAsNull, work: _Progress) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = mesh.n_nodes
    ftype = pa.float32() if float32 else pa.float64()
    fdt = np.float32 if float32 else np.float64
    types = [ftype if c.dtype.kind == "f" else pa.from_numpy_dtype(c.dtype) for c in unknown]
    schema = pa.schema([("step", pa.int32()), ("node", pa.int32())] + [(column_name(x), ftype) for x in names]
                       + [(c.column, t) for c, t in zip(unknown, types, strict=True)])
    with pq.ParquetWriter(out / "node_results.parquet", schema, compression=COMPRESSION) as w:
        for pos, st in enumerate(result.steps):
            work.next(f"writing the node results of step {pos + 1} of {len(result.steps)}")
            avail = set(derive.available_fields(st, materials=materials))
            vals = derive.compute_fields(st, [x for x in names if x in avail], mesh=mesh, materials=materials)
            cols: dict[str, Any] = {"step": np.full(n, st.index, dtype=np.int32), "node": np.arange(n, dtype=np.int32)}
            for x in names:
                if x in vals:
                    cols[column_name(x)] = nulls.column(np.asarray(vals[x], dtype=fdt), "node_results", column_name(x), x, st.index)
                else:
                    cols[column_name(x)] = pa.nulls(n, type=ftype)
            for c, t in zip(unknown, types, strict=True):
                if c.field in st.node_fields:
                    part = _stored_part(st.node_fields[c.field], c, n, st.index, "node", t)
                    cols[c.column] = nulls.column(part, "node_results", c.column, c.field, st.index)
                else:
                    cols[c.column] = pa.nulls(n, type=t)
            w.write_table(pa.table(cols, schema=schema))
            work.add(n * (2 + len(names) + len(unknown)))


def _write_element_results(result: ResultSet, mesh: Mesh, out: Path, columns: list[_Column], float32: bool,
                           nulls: _NanAsNull, work: _Progress) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = out / "element_results.parquet"
    if not columns:
        path.unlink(missing_ok=True)
        return
    ne = mesh.n_tets
    ftype = pa.float32() if float32 else pa.float64()
    types = [ftype if c.dtype.kind == "f" else pa.from_numpy_dtype(c.dtype) for c in columns]
    schema = pa.schema([("step", pa.int32()), ("element", pa.int32())]
                       + [(c.column, t) for c, t in zip(columns, types, strict=True)])
    with pq.ParquetWriter(path, schema, compression=COMPRESSION) as w:
        for pos, st in enumerate(result.steps):
            work.next(f"writing the element results of step {pos + 1} of {len(result.steps)}")
            cols: dict[str, Any] = {"step": np.full(ne, st.index, dtype=np.int32), "element": np.arange(ne, dtype=np.int32)}
            for c, t in zip(columns, types, strict=True):
                if c.field not in st.elem_fields:
                    cols[c.column] = pa.nulls(ne, type=t)
                    continue
                part = _stored_part(st.elem_fields[c.field], c, ne, st.index, "element", t)
                cols[c.column] = nulls.column(part, "element_results", c.column, c.field, st.index)
            w.write_table(pa.table(cols, schema=schema))
            work.add(ne * (2 + len(columns)))


def open_tables(directory: str | Path, *, threads: int = DUCKDB_THREADS):
    """An in-memory DuckDB connection with one view per Parquet table in ``directory``."""
    import duckdb

    d = Path(directory)
    if not (d / "node_results.parquet").is_file() or not (d / MANIFEST).is_file():
        raise InputError(f"{d} holds no complete result tables", hint="write them with fea.results.tables.write_tables")
    con = duckdb.connect(":memory:")
    con.execute(f"SET threads TO {int(threads)}")
    for name in TABLES:
        path = d / f"{name}.parquet"
        if path.is_file():
            literal = path.resolve().as_posix().replace("'", "''")
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{literal}')")
    return con
