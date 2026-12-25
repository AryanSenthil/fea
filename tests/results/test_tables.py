"""Parquet round trip and SQL through DuckDB. Values must round-trip exactly (float64)."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from fea.core.errors import InputError, JobCancelled
from fea.core.geometry import FacesById
from fea.core.materials import get_material
from fea.core.results import Provenance, ResultSet, ResultStep
from fea.core.study import FixedTemperature, InternalHeat, MaterialAssignment, StudySpec, StudyType
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import thermal
from fea.results import derive, store, tables

MATS = {1: get_material("steel")}
ROOT = Path(__file__).resolve().parents[2]


def synthetic(mesh):
    """Three static steps with distinct analytic fields, plus a thermal-only step."""
    x, y, z = mesh.nodes.T
    steps = []
    for k in range(3):
        s = np.zeros((mesh.n_nodes, 6))
        s[:, 0] = 1e6 * (k + 1) * (1 + x + 2.1 * y + 3.3 * z + 0.37 * x * y + 0.011 * z * z)
        s[:, 3] = 2e5 * np.sin(3 * x + y)
        u = np.column_stack([1e-4 * (k + 1) * x * y, -2e-5 * z, 3e-5 * (x + k)])
        steps.append(ResultStep(index=k, kind="static", value=1.0 + k, label=f"case {k}",
                                node_fields={"displacement": u, "stress": s, "temperature": 300 + 10 * k + x},
                                elem_fields={"stress_error": np.full(mesh.n_tets, 0.01 * (k + 1))}))
    steps.append(ResultStep(index=3, kind="thermal", value=1.0, node_fields={"temperature": 400 - y}))
    return ResultSet(study={"name": "t", "type": "static"}, steps=steps, provenance=Provenance(backend="synthetic"))


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    mesh = box_mesh((1.0, 2.0, 3.0), (4, 4, 4))
    result = synthetic(mesh)
    d = tmp_path_factory.mktemp("tables")
    report = tables.write_tables(result, mesh, d, materials=MATS)
    return mesh, result, d, report


def test_files_and_round_trip(written):
    mesh, result, d, report = written
    for name in ("nodes", "node_faces", "node_bodies", "elements", "faces", "steps", "node_results", "element_results"):
        assert report["files"][f"{name}.parquet"] > 0
    nodes = pq.read_table(d / "nodes.parquet")
    np.testing.assert_array_equal(np.column_stack([nodes["x"], nodes["y"], nodes["z"]]), mesh.nodes)
    el = pq.read_table(d / "elements.parquet")
    np.testing.assert_array_equal(np.column_stack([el[f"n{k}"] for k in range(10)]), mesh.tets)
    res = pq.read_table(d / "node_results.parquet")
    assert res.num_rows == mesh.n_nodes * 4
    step = np.asarray(res["step"])
    for st in result.steps:
        sel = step == st.index
        for name in derive.available_fields(st, materials=MATS):
            f = derive.FIELDS[name]
            if f.shape != "scalar" or f.location != "node":
                continue
            col = np.asarray(res[tables.column_name(name)].to_numpy(zero_copy_only=False))[sel]
            np.testing.assert_array_equal(col, derive.field(st, name, mesh=mesh, materials=MATS))
    # the thermal step has no stress: NULL there
    vm = res["stress_von_mises"].to_numpy(zero_copy_only=False)
    assert np.isnan(vm[step == 3]).all()
    st = pq.read_table(d / "steps.parquet").to_pylist()
    assert [r["kind"] for r in st] == ["static"] * 3 + ["thermal"] and st[1]["value"] == 2.0
    manifest = json.loads((d / "tables.json").read_text())
    assert manifest["columns"]["stress_von_mises"]["unit"] == "Pa"
    assert manifest["columns"]["safety_factor"]["field"] == "safety_factor"


def test_sql_queries(written):
    mesh, result, d, _ = written
    con = tables.open_tables(d)
    face, step = BOX_FACES["z1"], 2
    t = time.perf_counter()
    rows = con.execute(
        "SELECT r.node, r.stress_von_mises FROM node_results r JOIN node_faces f USING (node) "
        "WHERE f.face = ? AND r.step = ? ORDER BY r.stress_von_mises DESC LIMIT 10", [face, step]).fetchall()
    dt = time.perf_counter() - t
    print(f"top-10 von Mises on a face: {dt * 1e3:.1f} ms")
    vm = derive.von_mises(result.steps[step].node_fields["stress"])
    on = mesh.face_nodes([face])
    expect = on[np.argsort(-vm[on], kind="stable")[:10]]
    assert [r[0] for r in rows] == expect.tolist()
    np.testing.assert_array_equal([r[1] for r in rows], vm[expect])

    # 2. largest displacement per step
    rows = con.execute("SELECT step, max(displacement_magnitude) FROM node_results GROUP BY step ORDER BY step").fetchall()
    for (s, v), st in zip(rows, result.steps, strict=True):
        assert s == st.index
        if "displacement" in st.node_fields:
            assert v == np.linalg.norm(st.node_fields["displacement"], axis=1).max()
        else:
            assert v is None

    # 3. mean temperature of the nodes with x > 0.5 in the thermal step, joined with coordinates
    (v,) = con.execute("SELECT avg(r.temperature) FROM node_results r JOIN nodes n USING (node) "
                       "WHERE n.x > 0.5 AND r.step = 3").fetchone()
    T = result.steps[3].node_fields["temperature"]
    assert v == pytest.approx(T[mesh.nodes[:, 0] > 0.5].mean(), rel=1e-14)

    # minimum safety factor and where, joined with faces
    (sf, node) = con.execute("SELECT safety_factor, node FROM node_results WHERE step = 2 "
                             "ORDER BY safety_factor ASC, node LIMIT 1").fetchone()
    ref = derive.safety_factor_field(result.steps[2], mesh, MATS)
    assert sf == ref.minimum and node == ref.node
    n_faces = dict(con.execute("SELECT face, count(*) FROM node_faces GROUP BY face").fetchall())
    assert n_faces == {int(f): int(mesh.face_nodes([int(f)]).size) for f in mesh.face_ids()}
    con.close()


def test_float32_and_errors(tmp_path):
    mesh = box_mesh(divisions=(1, 1, 1))
    result = synthetic(mesh)
    rep = tables.write_tables(result, mesh, tmp_path / "f32", float32=True)
    res = pq.read_table(tmp_path / "f32" / "node_results.parquet")
    assert str(res.schema.field("stress_von_mises").type) == "float"
    assert "safety_factor" not in rep["columns"]
    with pytest.raises(InputError):
        tables.open_tables(tmp_path / "empty")
    result.steps[1].index = 0
    with pytest.raises(InputError):
        tables.write_tables(result, mesh, tmp_path / "dup")


class ReadLog(dict):
    """A step's fields that note which arrays were asked for, as the commands' fields read from file do."""

    def __init__(self, fields, log):
        super().__init__(fields)
        self.log = log

    def __getitem__(self, name):
        self.log.append(name)
        return super().__getitem__(name)

    def items(self):
        raise AssertionError("items() would read every field")

    values = items


def test_ip_fields_only_on_request_and_left_out_fields_are_listed(tmp_path):
    mesh = box_mesh(divisions=(2, 1, 1))
    ne = mesh.n_tets
    rng = np.random.default_rng(5)
    result = synthetic(mesh)
    result.steps[1].elem_fields["stress_ip"] = rng.normal(size=(ne, 4, 6))
    result.steps[2].elem_fields["stress_ip"] = rng.normal(size=(ne, 4, 6))
    result.steps[1].elem_fields["plastic_strain_ip"] = rng.random((ne, 4))  # two axes only: known by its name
    result.steps[0].elem_fields["back_stress"] = np.zeros((ne, 4, 6))  # not a contract name, same kind of shape
    result.steps[0].node_fields["contact_pressure"] = np.zeros(mesh.n_nodes)
    result.steps[2].node_fields["magnetic_field"] = np.zeros((mesh.n_nodes, 3))
    result.steps[2].node_fields["velocity"] = velocity = rng.normal(size=(mesh.n_nodes, 3))  # a contract field: tabulated
    log: list[str] = []
    for st in result.steps:
        st.elem_fields = ReadLog(st.elem_fields, log)

    rep = tables.write_tables(result, mesh, tmp_path / "default")
    assert not {"stress_ip", "plastic_strain_ip"} & set(log)  # large and left out, so never read
    assert pq.read_schema(tmp_path / "default" / "element_results.parquet").names == ["step", "element", "stress_error"]
    manifest = json.loads((tmp_path / "default" / "tables.json").read_text())
    assert manifest["include_ip"] is False and manifest["not_tabulated"] == rep["not_tabulated"]
    got = {(e["field"], e["location"]): e["steps"] for e in manifest["not_tabulated"]}
    assert got == {("back_stress", "element"): [0], ("stress_ip", "element"): [1, 2], ("plastic_strain_ip", "element"): [1]}
    assert all("include_ip" in e["reason"] for e in manifest["not_tabulated"] if e["location"] == "element")
    node = pq.read_table(tmp_path / "default" / "node_results.parquet")
    at = np.asarray(node["step"]) == 2
    for k, c in enumerate("xyz"):
        np.testing.assert_array_equal(node[f"velocity_{c}"].to_numpy(zero_copy_only=False)[at], velocity[:, k])
    np.testing.assert_array_equal(node["velocity_magnitude"].to_numpy(zero_copy_only=False)[at], np.sqrt((velocity**2).sum(axis=1)))
    assert node["velocity_x"].null_count == 3 * mesh.n_nodes and manifest["columns"]["velocity_magnitude"]["unit"] == "m/s"

    rep = tables.write_tables(result, mesh, tmp_path / "ip", include_ip=True)
    table = pq.read_table(tmp_path / "ip" / "element_results.parquet")
    assert table.num_columns == 3 + 2 * 24 + 4 and table["stress_ip0_xx"].null_count == 2 * ne
    step = np.asarray(table["step"])
    col = table["stress_ip3_zx"].to_numpy(zero_copy_only=False)
    np.testing.assert_array_equal(col[step == 2], result.steps[2].elem_fields["stress_ip"][:, 3, 5])
    manifest = json.loads((tmp_path / "ip" / "tables.json").read_text())
    assert manifest["include_ip"] is True and manifest["not_tabulated"] == []
    assert manifest["element_columns"]["stress_ip3_zx"]["unit"] == "Pa"


def test_a_node_field_without_a_known_name_gets_columns_and_no_unit(tmp_path):
    """Before, such a field was stored but in no table, so SQL could not reach it."""
    mesh = box_mesh(divisions=(1, 1, 1))
    n = mesh.n_nodes
    rng = np.random.default_rng(3)
    stored = {"contact_pressure": rng.normal(size=n), "magnetic_field": rng.normal(size=(n, 3)), "back.stress": rng.normal(size=(n, 6)),
              "pair": rng.normal(size=(n, 2)), "zone": np.arange(n, dtype=np.int32)}
    stored["contact_pressure"][4] = np.nan
    left_out = {"huge": np.zeros((n, 37)), "magnetic": np.zeros(n), "magnetic.field_x": np.zeros(n)}
    steps = [ResultStep(0, "static", 1.0, node_fields={**stored, **left_out}), ResultStep(1, "static", 2.0, node_fields={"temperature": np.full(n, 300.0)})]
    rep = tables.write_tables(ResultSet(study={}, steps=steps, provenance=Provenance(backend="x")), mesh, tmp_path)
    table = pq.read_table(tmp_path / "node_results.parquet")
    columns = json.loads((tmp_path / "tables.json").read_text())["columns"]
    expected = {"contact_pressure": stored["contact_pressure"], "zone": stored["zone"], "pair_0": stored["pair"][:, 0], "pair_1": stored["pair"][:, 1],
                **{f"magnetic_field_{c}": stored["magnetic_field"][:, k] for k, c in enumerate("xyz")},
                **{f"back_stress_{c}": stored["back.stress"][:, k] for k, c in enumerate(("xx", "yy", "zz", "xy", "yz", "zx"))}}
    for name, values in expected.items():
        got = table[name].slice(0, n).to_numpy(zero_copy_only=False)
        np.testing.assert_array_equal(got, values, err_msg=name)
        assert table[name].slice(n).null_count == n and columns[name]["unit"] is None, name  # NULL on the step without it
    assert columns["back_stress_zx"]["field"] == "back.stress" and columns["back_stress_zx"]["component"] == "zx"
    assert set(stored) <= set(rep["columns"]) and rep["nan_as_null"]  # the NaN is NULL, and counted
    con = tables.open_tables(tmp_path)
    assert con.execute("SELECT count(contact_pressure), max(zone) FROM node_results WHERE step = 0").fetchone() == (n - 1, n - 1)
    con.close()
    # what still has no column says why
    why = {e["field"]: e["reason"] for e in rep["not_tabulated"]}
    assert set(why) == {"huge", "magnetic.field_x"} and "37 components" in why["huge"] and "magnetic_field_x" in why["magnetic.field_x"]


def test_only_ip_fields_means_no_element_table(tmp_path):
    mesh = box_mesh(divisions=(1, 1, 1))
    step = ResultStep(0, "static", 1.0, elem_fields={"stress_ip": np.zeros((mesh.n_tets, 4, 6))})
    res = ResultSet(study={}, steps=[step], provenance=Provenance(backend="x"))
    tables.write_tables(res, mesh, tmp_path, include_ip=True)
    assert (tmp_path / "element_results.parquet").is_file()
    rep = tables.write_tables(res, mesh, tmp_path)  # rewriting without them removes the table
    assert not (tmp_path / "element_results.parquet").exists() and "element_results.parquet" not in rep["files"]


def test_element_field_that_changes_shape_or_type_is_refused(tmp_path):
    mesh = box_mesh(divisions=(1, 1, 1))
    ne = mesh.n_tets
    for second, code in ((np.zeros((ne, 2)), "field_shape"), (np.zeros(ne + 1), "field_shape"), (np.full(ne, 0.5), "field_dtype")):
        steps = [ResultStep(0, "static", 1.0, elem_fields={"zone": np.arange(ne)}), ResultStep(1, "static", 1.0, elem_fields={"zone": second})]
        with pytest.raises(InputError) as err:
            tables.write_tables(ResultSet(study={}, steps=steps, provenance=Provenance(backend="x")), mesh, tmp_path)
        assert err.value.code == code


def test_nan_is_null_in_sql_and_recorded(tmp_path):
    """A real transient: the heat at the held nodes has no value in the first step, and SQL sums must skip it."""
    mesh = box_mesh(divisions=(3, 2, 2))
    ne = mesh.n_tets
    study = StudySpec(name="warm-up", type=StudyType.THERMAL, materials=[MaterialAssignment(material="steel")],
                      thermal=[FixedTemperature(faces=FacesById(ids=[BOX_FACES["x0"]]), temperature=400.0), InternalHeat(power=12.0)])
    run = thermal.solve_transient(thermal.assemble_thermal(mesh, study, MATS), thermal.assemble_capacity(mesh, MATS),
                                  initial=300.0, duration=20.0, dt=10.0)
    heat = [run.reaction_heat(i) for i in range(len(run.times))]
    held = mesh.face_nodes([BOX_FACES["x0"]])
    assert np.isnan(heat[0][held]).all() and np.isfinite(heat[1]).all()
    heat[0][held[:3]] = 7.0, -2.0, 1.5  # the free nodes are all zero; these make the sum that is left a real number
    stress = np.zeros((mesh.n_nodes, 6))
    stress[:, 0] = 1e6
    stress[5, 1] = np.nan  # one component: von Mises has no value there either, the other components have
    error = np.linspace(0.1, 0.2, ne)
    error[[0, 4]] = np.nan, np.inf
    steps = [ResultStep(index=i, kind="time", value=float(t), node_fields={"temperature": run.temperatures[i], "reaction_heat": heat[i]})
             for i, t in enumerate(run.times)]
    steps[1].node_fields["stress"] = stress
    steps[1].elem_fields["stress_error"] = error
    result = ResultSet(study=study.model_dump(mode="json"), steps=steps, provenance=Provenance(backend="inhouse-cpu"))
    before = [h.tobytes() for h in heat]
    rid = store.save_result(tmp_path, result, mesh, dtype="float64")

    for float32 in (False, True):
        d = tmp_path / f"tables{float32}"
        rep = tables.write_tables(store.load_result(tmp_path, rid), mesh, d, float32=float32)
        con = tables.open_tables(d)
        rows = con.execute("SELECT sum(reaction_heat), max(reaction_heat), avg(reaction_heat), count(reaction_heat) "
                           "FROM node_results GROUP BY step ORDER BY step").fetchall()
        for (total, top, mean, count), h in zip(rows, heat, strict=True):
            assert np.isfinite([total, top, mean]).all() and count == np.isfinite(h).sum()
            assert (total, top, mean) == pytest.approx((np.nansum(h), np.nanmax(h), np.nanmean(h)), rel=1e-6 if float32 else 1e-12)
        assert rows[0][0] == 6.5
        vm = con.execute("SELECT node, stress_von_mises FROM node_results WHERE step = 1 ORDER BY stress_von_mises DESC").fetchall()
        assert vm[-1] == (5, None) and vm[0][1] == pytest.approx(1e6)  # NaN used to sort as the largest
        assert con.execute("SELECT stress_xx FROM node_results WHERE step = 1 AND node = 5").fetchone() == (1e6,)
        assert con.execute("SELECT stress_error FROM element_results WHERE step = 1 AND element IN (0, 4) ORDER BY element").fetchall() == [
            (None,), (np.inf,)]  # infinity is a value and stays
        con.close()

        manifest = json.loads((d / "tables.json").read_text())
        assert manifest["nan_as_null"] == rep["nan_as_null"]
        got = {(e["table"], e["column"]): (e["field"], e["steps"], e["rows"]) for e in manifest["nan_as_null"]}
        assert got["node_results", "reaction_heat"] == ("reaction_heat", [0], [held.size - 3])
        assert got["node_results", "stress_von_mises"] == ("stress.von_mises", [1], [1])
        assert got["element_results", "stress_error"] == ("stress_error", [1], [1])
        # a step without the field is NULL as well, but nothing was undefined there
        assert ("node_results", "stress_xx") not in got and ("node_results", "temperature") not in got

    assert [h.tobytes() for h in heat] == before  # the arrays and the field file keep their NaN
    assert [s.node_fields["reaction_heat"].tobytes() for s in store.load_result(tmp_path, rid).steps] == before


def test_ip_shapes_are_named_apart():
    shapes = {name: derive.field_info(name)["shape"] for name in ("stress_ip", "strain_ip", "plastic_strain_ip")}
    assert shapes == {"stress_ip": "ip_tensor", "strain_ip": "ip_tensor", "plastic_strain_ip": "ip_scalar"}


# ------------------------------------------------------------------ progress and cancel
def test_progress_never_decreases_and_ends_at_one(tmp_path):
    mesh = box_mesh(divisions=(2, 2, 2))
    result = synthetic(mesh)
    seen, asked = [], []
    tables.write_tables(result, mesh, tmp_path / "a", materials=MATS, progress=lambda f, m: seen.append((f, m)),
                        cancel=lambda: asked.append(1))  # returns None: go on
    fractions = [f for f, _ in seen]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0 and all(b >= a for a, b in zip(fractions, fractions[1:], strict=False))
    assert all(0.0 < f < 1.0 for f, m in seen if "step 2 of 4" in m)
    messages = [m for _, m in seen]
    for k in range(4):  # asked and told before every step of both tables
        assert messages.count(f"writing the node results of step {k + 1} of 4") == 1
        assert messages.count(f"writing the element results of step {k + 1} of 4") == 1
    assert len(asked) == len(seen) - 1 >= 6 + 4 + 4  # the last report comes after the last question
    tables.write_tables(result, mesh, tmp_path / "b", materials=MATS)
    for f in sorted((tmp_path / "b").iterdir()):
        assert f.read_bytes() == (tmp_path / "a" / f.name).read_bytes()


def test_a_cancelled_run_leaves_nothing_to_trust(tmp_path):
    """Cancelled at every place it can be, in both ways, in a new directory and over a complete older set."""
    mesh = box_mesh(divisions=(1, 1, 1))
    result = synthetic(mesh)
    asked = []
    tables.write_tables(result, mesh, tmp_path / "count", cancel=lambda: asked.append(1))

    def cancel_at(k, *, by_raising):
        calls = iter(range(10**6))

        def cancel():
            if next(calls) < k:
                return False
            if by_raising:
                raise JobCancelled("the job was cancelled")
            return True
        return cancel

    for k in range(len(asked)):
        for by_raising in (False, True):
            new, old = tmp_path / f"new{k}{by_raising}", tmp_path / f"old{k}{by_raising}"
            tables.write_tables(result, mesh, old)
            before = {p.name: p.read_bytes() for p in old.iterdir()}
            for d in (new, old):
                with pytest.raises(JobCancelled):
                    tables.write_tables(result, mesh, d, include_ip=True, cancel=cancel_at(k, by_raising=by_raising))
            assert not new.exists() or not list(new.iterdir())
            if k == 0:  # nothing was written yet, so the older set is whole and stays
                assert {p.name: p.read_bytes() for p in old.iterdir()} == before
            else:
                assert not list(old.iterdir())
            with pytest.raises(InputError):
                tables.open_tables(new)
    tables.write_tables(result, mesh, old)  # the directory can be used again
    tables.open_tables(old).close()


def test_a_failed_or_killed_run_leaves_nothing_to_trust(tmp_path):
    mesh = box_mesh(divisions=(1, 1, 1))

    def fail(fraction, message):
        if "node results of step 2" in message:
            raise RuntimeError("stop here")
    with pytest.raises(RuntimeError, match="stop here"):
        tables.write_tables(synthetic(mesh), mesh, tmp_path / "failed", progress=fail)
    assert not list((tmp_path / "failed").iterdir())

    script = (f"import os, sys\nsys.path[:0] = [{str(ROOT / 'src')!r}, {str(ROOT / 'tests' / 'results')!r}]\n"
              "from fea.core.testing import box_mesh\nfrom fea.results import tables\nfrom test_tables import synthetic\n"
              "mesh = box_mesh(divisions=(1, 1, 1))\n"
              f"tables.write_tables(synthetic(mesh), mesh, {str(tmp_path / 'killed')!r},\n"
              "    progress=lambda f, m: os._exit(17) if 'finishing' in m else None)\n")
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 17, proc.stderr
    assert (tmp_path / "killed" / "node_results.parquet").is_file()  # readable, but not known to be complete
    with pytest.raises(InputError, match="no complete result tables"):
        tables.open_tables(tmp_path / "killed")
