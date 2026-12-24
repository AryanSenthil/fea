"""Result store: atomic save, load, list, delete and VTU export, on synthetic analytic fields."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from test_vtkhdf import analytic_steps

from fea.core.errors import FeaError, InputError, NotFoundError
from fea.core.results import Assumption, Check, Provenance, ResultSet
from fea.core.testing import box_mesh
from fea.results import store

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def mesh():
    return box_mesh(size=(2.0, 1.0, 0.5), divisions=(3, 2, 2))


@pytest.fixture(scope="module")
def result(mesh) -> ResultSet:
    return ResultSet(
        study={"name": "bracket", "kind": "static+modal", "loads": [{"face": 2, "force": [0, 0, -1000.0]}]},
        steps=analytic_steps(mesh, n_modes=2),
        provenance=Provenance(
            backend="inhouse-cpu", linear_solver="cholmod", precision="fp64", iterations=1, residual=3.2e-13,
            n_nodes=mesh.n_nodes, n_elements=mesh.n_tets, n_dof=mesh.n_dof,
            timings={"assemble": 0.12, "solve": 0.5}, versions={"fea": "0.0.1"},
            started="2026-12-21T10:00:00+00:00", finished="2026-12-21T10:00:01+00:00",
            notes=["synthetic"], gpu_name="none",  # extra keys are allowed on Provenance
        ),
        summary={"max_displacement_m": 1.5e-3, "max_von_mises_pa": 2.1e8, "frequencies_hz": [10.25, 40.25]},
        checks=[Check(name="residual", status="pass", message="ok", value=3.2e-13, limit=1e-8),
                Check(name="mesh_quality", status="warn", message="2 slivers")],
        assumptions=[Assumption(text="linear elastic", source="engine", topic="physics"),
                     Assumption(text="bolt preload ignored", source="owner", topic="load")],
    )


def test_save_load_round_trip(workspace, mesh, result):
    rid = store.save_result(workspace, result, mesh, mesh_id="mesh_abc")
    assert rid.startswith("res_")
    d = workspace.result_dir(rid)
    assert sorted(p.name for p in d.iterdir()) == ["fields.vtkhdf", "result.json"]
    back = store.load_result(workspace, rid)
    assert back.study == result.study
    assert back.summary == result.summary
    assert back.checks == result.checks
    assert back.assumptions == result.assumptions
    assert back.provenance == result.provenance
    assert back.provenance.model_extra == {"gpu_name": "none"}
    assert len(back.steps) == len(result.steps)
    for g, w in zip(back.steps, result.steps, strict=True):
        assert (g.index, g.kind, g.value, g.label) == (w.index, w.kind, w.value, w.label)
        for name, arr in w.node_fields.items():
            np.testing.assert_array_equal(g.node_fields[name], arr.astype(np.float32))
        for name, arr in w.elem_fields.items():
            np.testing.assert_array_equal(g.elem_fields[name], arr.astype(np.float32))
    assert store.load_mesh(workspace, rid).content_hash() == mesh.content_hash()


def test_float64_and_selective_load(workspace, mesh, result):
    rid = store.save_result(workspace, result, mesh, result_id="exact", dtype="float64")
    part = store.load_result(workspace, rid, steps=[2], fields=["displacement"])
    assert len(part.steps) == 1 and part.steps[0].label == "mode 2"
    np.testing.assert_array_equal(part.steps[0].node_fields["displacement"], result.steps[2].node_fields["displacement"])
    static = store.load_result(workspace, rid, steps=[0], fields=["stress", "stress_ip"])
    assert set(static.steps[0].node_fields) == {"stress"}
    np.testing.assert_array_equal(static.steps[0].elem_fields["stress_ip"], result.steps[0].elem_fields["stress_ip"])


def test_result_info_is_complete(workspace, mesh, result):
    rid = store.save_result(workspace, result, mesh, mesh_id="mesh_abc")
    info = store.result_info(workspace, rid)
    assert info["format"] == "fea-result" and info["format_version"] == store.RESULT_FORMAT_VERSION
    assert info["mesh"] == {"mesh_id": "mesh_abc", "path": "meshes/mesh_abc/mesh.h5", "content_hash": mesh.content_hash(),
                            "n_nodes": mesh.n_nodes, "n_tets": mesh.n_tets}
    assert [(s["kind"], s["value"], s["label"]) for s in info["steps"]] == [
        ("static", 1.0, "load case 1"), ("mode", 10.25, "mode 1"), ("mode", 40.25, "mode 2")]
    disp = info["fields"]["node_fields"]["displacement"]
    assert disp["shape"] == [mesh.n_nodes, 3] and disp["dtype"] == "float64" and disp["stored_dtype"] == "float32"
    assert disp["steps"] == [0, 1, 2]
    assert info["fields"]["node_fields"]["stress"]["components"] == ["xx", "yy", "zz", "xy", "yz", "zx"]
    assert info["fields"]["elem_fields"]["stress_ip"]["shape"] == [mesh.n_tets, 4, 6]
    assert info["fields"]["elem_fields"]["stress_ip"]["location"] == "extra"
    assert info["storage"]["size_bytes"] == store.fields_path(workspace, rid).stat().st_size
    assert len(info["storage"]["sha256"]) == 64


def test_list_and_delete(workspace, mesh, result):
    assert store.list_results(workspace) == []
    a = store.save_result(workspace, result, mesh, result_id="a1")
    b = store.save_result(workspace, result, mesh, result_id="b2", mesh_id="m")
    listed = store.list_results(workspace)
    assert {e["result_id"] for e in listed} == {a, b}
    entry = next(e for e in listed if e["result_id"] == b)
    assert entry["n_steps"] == 3 and entry["step_kinds"] == ["mode", "static"] and entry["mesh_id"] == "m"
    assert "displacement" in entry["node_fields"] and entry["backend"] == "inhouse-cpu"
    store.delete_result(workspace, a)
    assert [e["result_id"] for e in store.list_results(workspace)] == [b]
    assert not workspace.result_dir(a).exists()
    with pytest.raises(NotFoundError):
        store.delete_result(workspace, a)
    with pytest.raises(NotFoundError):
        store.load_result(workspace, a)


def test_the_list_names_the_study_and_keeps_the_order_of_runs(workspace, mesh, result):
    """Two runs of one study within a second are listed in the order they were made, with the revision each one used."""
    runs = [("zz", 1), ("aa", 2), ("mm", 3)]  # the ids say nothing about the order
    for rid, revision in runs:
        again = dataclasses.replace(result, summary={"run": {"study_id": "study_x", "study_revision": revision}})
        store.save_result(workspace, again, mesh, result_id=rid)
    store.save_result(workspace, result, mesh, result_id="bb")
    listed = store.list_results(workspace)
    assert [(e["result_id"], e["study_id"], e["study_revision"]) for e in listed] == [
        *((rid, "study_x", revision) for rid, revision in runs), ("bb", None, None)]
    assert listed == store.list_results(workspace)  # and again from what was read before
    store.delete_result(workspace, "aa")
    assert [e["result_id"] for e in store.list_results(workspace)] == ["zz", "mm", "bb"]


def test_ids_and_overwrite(workspace, mesh, result):
    store.save_result(workspace, result, mesh, result_id="same")
    with pytest.raises(InputError) as e:
        store.save_result(workspace, result, mesh, result_id="same")
    assert e.value.code == "result_exists"
    small = ResultSet(study={"name": "v2"}, steps=result.steps[:1], provenance=Provenance(backend="ccx-conda"))
    store.save_result(workspace, small, mesh, result_id="same", overwrite=True)
    assert store.result_info(workspace, "same")["study"] == {"name": "v2"}
    for bad in ("../x", ".hidden", "a/b", "", "x" * 200):
        with pytest.raises(InputError):
            store.save_result(workspace, result, mesh, result_id=bad)
    assert [e["result_id"] for e in store.list_results(workspace)] == ["same"]


def test_interrupted_save_is_never_listed(workspace, mesh, result, monkeypatch):
    """An exception after the field file is written but before the commit leaves nothing behind."""
    def boom(*a, **k):
        raise RuntimeError("simulated crash midway")

    monkeypatch.setattr(store, "_dump_json", boom)
    with pytest.raises(RuntimeError):
        store.save_result(workspace, result, mesh, result_id="crash")
    assert store.list_results(workspace) == []
    assert not workspace.result_dir("crash").exists()
    assert list((workspace.root / "results").iterdir()) == []


def test_killed_process_is_never_listed(workspace):
    """A process killed just before the commit rename leaves only a hidden partial directory."""
    script = textwrap.dedent(f"""
        import os, sys
        sys.path.insert(0, {str(ROOT / "src")!r})
        sys.path.insert(0, {str(ROOT / "tests" / "results")!r})
        from fea.core.results import Provenance, ResultSet
        from fea.core.testing import box_mesh
        from fea.results import store
        from test_vtkhdf import analytic_steps
        mesh = box_mesh(divisions=(2, 2, 2))
        res = ResultSet(study={{}}, steps=analytic_steps(mesh), provenance=Provenance(backend="x"))
        store._rename = lambda src, dst: os._exit(17)   # die with everything written but not committed
        store.save_result({str(workspace.root)!r}, res, mesh, result_id="killed")
    """)
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 17, proc.stderr
    leftovers = list((workspace.root / "results").iterdir())
    assert len(leftovers) == 1 and leftovers[0].name.startswith(".killed.")
    assert (leftovers[0] / "result.json").is_file()  # complete-looking contents, still not listed
    assert store.list_results(workspace) == []
    with pytest.raises(NotFoundError):
        store.result_info(workspace, "killed")
    assert store.clean_partial(workspace) == 1
    assert list((workspace.root / "results").iterdir()) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to rename a directory with an open file")
def test_delete_while_open_reports_busy(workspace, mesh, result, monkeypatch):
    import h5py

    monkeypatch.setattr(store, "RENAME_ATTEMPTS", 2)
    rid = store.save_result(workspace, result, mesh)
    with h5py.File(store.fields_path(workspace, rid), "r"):
        with pytest.raises(FeaError) as e:
            store.delete_result(workspace, rid)
        assert e.value.code == "result_busy"
    store.delete_result(workspace, rid)
    assert store.list_results(workspace) == []


def test_export_vtu(workspace, mesh, result, tmp_path):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

    rid = store.save_result(workspace, result, mesh)
    out = store.export_vtu(workspace, rid, 0, tmp_path / "step0.vtu")
    r = vtkXMLUnstructuredGridReader()
    r.SetFileName(str(out))
    r.Update()
    g = r.GetOutput()
    assert g.GetNumberOfPoints() == mesh.n_nodes and g.GetNumberOfCells() == mesh.n_tets
    assert set(vtk_to_numpy(g.GetCellTypes()).tolist()) == {24}
    np.testing.assert_array_equal(vtk_to_numpy(g.GetCells().GetConnectivityArray()).reshape(-1, 10), mesh.tets)
    pd = g.GetPointData()
    want = result.steps[0].node_fields
    for name in ("displacement", "stress", "strain", "temperature"):
        np.testing.assert_array_equal(vtk_to_numpy(pd.GetArray(name)), want[name].astype(np.float32))
    assert [pd.GetArray("stress").GetComponentName(i) for i in range(6)] == ["xx", "yy", "zz", "xy", "yz", "zx"]
    ip = g.GetCellData().GetArray("stress_ip")
    assert ip.GetNumberOfComponents() == 24 and ip.GetComponentName(7) == "ip1_yy"
    np.testing.assert_array_equal(vtk_to_numpy(ip), result.steps[0].elem_fields["stress_ip"].reshape(mesh.n_tets, 24).astype(np.float32))
    assert vtk_to_numpy(g.GetFieldData().GetArray("step_value")).tolist() == [1.0]
    mode = store.export_vtu(workspace, rid, -1, tmp_path / "mode.vtu")
    r.SetFileName(str(mode))
    r.Update()
    assert r.GetOutput().GetPointData().GetArray("stress") is None
    assert list(tmp_path.iterdir()) and not [p for p in tmp_path.iterdir() if p.name.startswith(".")]


def test_clean_partial_removes_unfinished_tables_and_nothing_else(workspace):
    """A killed ``results.tables`` worker leaves ``.tables.<hex>.partial`` inside the result it was exporting."""
    mesh = box_mesh(divisions=(1, 1, 1))
    res = ResultSet(study={}, steps=analytic_steps(mesh), provenance=Provenance(backend="x"))
    for name in ("one", "two"):
        store.save_result(workspace, res, mesh, result_id=name)
    one, two = workspace.result_dir("one"), workspace.result_dir("two")
    for d in (one / ".tables.0a1b2c3d.partial", one / ".tables.ffff0000.partial", two / ".tables.12345678.partial", one / "tables",
              two / ".other.partial", workspace.root / "results" / ".three.abcd.partial"):
        d.mkdir()
        (d / "node_results.parquet").write_bytes(b"x")
    assert store.clean_partial(workspace) == 4
    assert sorted(p.name for p in one.iterdir()) == ["fields.vtkhdf", "result.json", "tables"]
    assert (one / "tables" / "node_results.parquet").read_bytes() == b"x"
    assert sorted(p.name for p in two.iterdir()) == [".other.partial", "fields.vtkhdf", "result.json"]  # not a name the store knows
    assert sorted(r["result_id"] for r in store.list_results(workspace)) == ["one", "two"]
    assert store.clean_partial(workspace) == 0
