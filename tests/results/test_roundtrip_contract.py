"""``save_result`` then ``load_result`` gives back every field of the results contract (``fea.core.results``).

float64 storage must be exact, bit for bit. The default float32 storage must equal ``a.astype(float32)``.
Everything outside the field arrays must be equal in both cases.
"""

from __future__ import annotations

import json
import logging
import time
import zipfile
from datetime import date
from pathlib import Path

import h5py
import numpy as np
import pytest
from test_vtkhdf import analytic_fields

from fea.core.errors import InputError
from fea.core.materials import get_material
from fea.core.results import FIELD_UNITS, Assumption, Check, ConfidenceCard, Provenance, ResultSet, ResultStep
from fea.core.study import StudySpec
from fea.core.testing import BOX_FACES, box_mesh
from fea.results import field_info, load_mesh, load_result, read_step, result_info, save_result, store, vtkhdf

DATA = Path(__file__).parent / "data"
#: Loose limits for the 500k-node, 3-step case (measured alone on the build machine: see the printed line).
MAX_SAVE_S = 60.0
MAX_LOAD_S = 30.0


# ----------------------------------------------------------------------------- a realistic result
def static_fields(mesh, rng) -> dict[str, np.ndarray]:
    """A bar pulled along x with noise in every low bit, so nothing rounds nicely."""
    n = mesh.n_nodes
    e, nu, sig = 200e9, 0.3, 80e6
    stress = np.zeros((n, 6))
    stress[:, 0] = sig
    strain = np.zeros((n, 6))
    strain[:, :3] = sig / e * np.array([1.0, -nu, -nu])
    reaction = np.zeros((n, 3))
    on = mesh.face_nodes([BOX_FACES["x0"]])
    reaction[on, 0] = -sig / on.size
    fields = {"displacement": mesh.nodes * strain[0, :3], "stress": stress, "strain": strain, "reaction_force": reaction}
    return {k: v * (1.0 + 1e-3 * rng.standard_normal(v.shape)) for k, v in fields.items()}


def make_result(mesh) -> ResultSet:
    """A static step, three modes, a thermal and a dynamic step, with every optional part of the contract filled in."""
    rng = np.random.default_rng(11)
    n, ne = mesh.n_nodes, mesh.n_tets
    static = ResultStep(
        index=0, kind="static", value=1.0, label="service load", node_fields=static_fields(mesh, rng),
        elem_fields={"stress_ip": 80e6 * rng.standard_normal((ne, 4, 6)), "strain_ip": 4e-4 * rng.standard_normal((ne, 4, 6)),
                     "plastic_strain_ip": 1e-3 * rng.random((ne, 4)), "stress_error": rng.random(ne)},
        meta={"converged": True, "increments": 3, "cutbacks": 0, "contact": None},
    )
    modes = [
        ResultStep(
            index=k, kind="mode", value=101.7 * k**2, label=f"mode {k}",
            node_fields={"displacement": rng.standard_normal((n, 3))},
            meta={"participation_factor": {"x": 0.1 * k, "y": -1.0 / 3.0, "z": 1e-17}, "effective_mass": [0.1, 2.0 / 3.0, 0.0],
                  "direction": "y"},
        )
        for k in (1, 2, 3)
    ]
    heat = np.zeros(n)
    heat[mesh.face_nodes([BOX_FACES["x1"]])] = 12.5 / 7.0
    thermal = ResultStep(
        index=4, kind="thermal", value=1.0, label="steady heat",
        node_fields={"temperature": 293.15 + 50.0 * mesh.nodes[:, 0] + rng.random(n), "heat_flux": rng.standard_normal((n, 3)) * 1e4,
                     "reaction_heat": heat},
        meta={"iterations": 2, "flux_averaged_per_body": True},
    )
    dynamic = ResultStep(
        index=5, kind="time", value=1.0 / 3.0 * 1e-3, label="t = 0.333 ms",
        node_fields={"displacement": 1e-4 * rng.standard_normal((n, 3)), "velocity": 7.0 * rng.standard_normal((n, 3)),
                     "acceleration": 1e5 * rng.standard_normal((n, 3)), "plastic_strain": 1e-3 * rng.random(n)},
        meta={"kinetic": 1.0 / 7.0, "n_steps": 1234},
    )
    study = StudySpec(
        name="bracket", type="static", materials=[{"material": "steel"}],
        supports=[{"kind": "fixed", "faces": {"by": "id", "ids": [1]}}],
        loads=[{"kind": "force", "faces": {"by": "id", "ids": [2]}, "vector": [0, 0, -1000]}],
    )
    checks = [
        Check(name="backward_error", status="pass", message="solved to round-off", value=3.1e-16, limit=1e-12),
        Check(name="mesh_quality", status="warn", message="2 slivers", value=0.07, limit=0.1, unit="1",
              details={"elements": [4, 17], "centroids": [[0.1, 0.2, 1.0 / 3.0], [1.5, 0.5, 0.25]], "worst": {"id": 4, "note": None}}),
        Check(name="stress_band", status="info", message="stress band from one refinement", kind="error_band", value=0.12),
        Check(name="contact", status="info", message="no contact in this study", kind="note"),
    ]
    assumptions = [Assumption(text="linear elastic", source="engine", topic="physics"),
                   Assumption(text="bolt preload ignored", source="owner", topic="load")]
    return ResultSet(
        study=study.model_dump(mode="json"), steps=[static, *modes, thermal, dynamic],
        provenance=Provenance(
            backend="inhouse-gpu", linear_solver="cudss", precision="fp32-factor+fp64-pcg", device="GPU 1", iterations=4,
            residual=2.0 / 3.0 * 1e-12, n_nodes=n, n_elements=ne, n_dof=mesh.n_dof, timings={"assemble": 0.12, "solve": 0.5},
            versions={"fea": "0.0.1"}, started="2026-12-21T10:00:00+00:00", finished="2026-12-21T10:00:01+00:00",
            notes=["synthetic"], stiffness_rule_points=4, solver_stats={"nnz": 123456789012, "inertia": [0, 0, 9]},  # extra keys
        ),
        summary={"displacement_max": {"value": 1.0 / 3.0 * 1e-4, "unit": "m", "node": 7}, "frequencies_hz": [101.7, 406.8, 915.3],
                 "text": "Größe µm ≤ 1", "none": None, "flag": False, "big": 2**60,
                 "energy_history": {"time": [0.0, 1.0 / 3.0 * 1e-4, 1.0 / 3.0 * 1e-3], "kinetic": [1.0 / 3.0, 0.2, 1.0 / 7.0],
                                    "internal": [0.0, 2.0 / 15.0, 4.0 / 21.0], "balance_error": [0.0, 1e-17, 3e-16]}},
        checks=checks, assumptions=assumptions,
        confidence=ConfidenceCard(
            status="warn", fidelity="accurate", error_band={"stress": 0.12, "displacement": 0.01, "temperature": None},
            error_band_method={"stress": "ZZ estimate on one mesh", "displacement": "energy norm squared"},
            checks=checks[:2], assumptions=assumptions[:1],
            scope=["Bands cover the mesh only, not the loads or the material.", "No band for temperature."],
            other_errors={"temperature": [{"source": "film_coefficients", "text": "correlations scatter by ±20 %", "low": 341.0 + 1.0 / 3.0,
                                           "high": 356.7, "unit": "K"}, {"source": "contact", "text": "interface resistance not known"}],
                          "stress": []},
        ),
    )


def assert_same(got: ResultSet, want: ResultSet, dtype: str) -> None:
    """Every part of the contract, field arrays bit for bit after a cast to ``dtype``."""
    for name in ("study", "summary", "checks", "assumptions", "provenance", "confidence"):
        assert getattr(got, name) == getattr(want, name), name
    assert got.provenance.model_extra == want.provenance.model_extra
    assert len(got.steps) == len(want.steps)
    for g, w in zip(got.steps, want.steps, strict=True):
        assert (g.index, g.kind, g.value, g.label, g.meta) == (w.index, w.kind, w.value, w.label, w.meta)
        for kind in ("node_fields", "elem_fields"):
            gf, wf = getattr(g, kind), getattr(w, kind)
            assert list(gf) == list(wf)
            for name, arr in wf.items():
                assert gf[name].dtype == np.dtype(dtype) and gf[name].shape == arr.shape, name
                assert gf[name].tobytes() == arr.astype(dtype).tobytes(), name


@pytest.fixture(scope="module")
def mesh():
    return box_mesh(size=(2.0, 1.0, 0.5), divisions=(4, 3, 2))


@pytest.fixture(scope="module")
def result(mesh) -> ResultSet:
    return make_result(mesh)


# ----------------------------------------------------------------------------- round trip
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_everything_survives(workspace, mesh, result, dtype):
    rid = save_result(workspace, result, mesh, dtype=dtype)
    assert_same(load_result(workspace, rid), result, dtype)
    assert load_mesh(workspace, rid).content_hash() == mesh.content_hash()
    # a second save of what was loaded changes nothing more
    again = save_result(workspace, load_result(workspace, rid), mesh, dtype=dtype)
    assert_same(load_result(workspace, again), result, dtype)


def test_the_test_covers_the_contract(result):
    """Fails when the contract gains a field this file does not fill in, so the store cannot fall behind again."""
    assert set(vars(result)) == {"study", "steps", "provenance", "summary", "checks", "assumptions", "confidence"}
    assert set(vars(result.steps[0])) == {"index", "kind", "value", "label", "node_fields", "elem_fields", "meta"}
    assert all(s.meta for s in result.steps)
    stored = {name for s in result.steps for name in (*s.node_fields, *s.elem_fields)}
    assert stored == set(FIELD_UNITS)
    for model in (Check, ConfidenceCard, Assumption):
        filled = {f for obj in (*result.checks, *result.assumptions, result.confidence) if type(obj) is model
                  for f in model.model_fields if getattr(obj, f) not in (None, [], {})}
        assert filled == set(model.model_fields), model.__name__


def test_default_precision_is_float32_and_the_rest_float64(workspace, mesh, result):
    info = result_info(workspace, save_result(workspace, result, mesh))
    assert info["storage"]["float_dtype"] == vtkhdf.DEFAULT_FLOAT_DTYPE == "float32"
    for fields in info["fields"].values():
        assert {f["stored_dtype"] for f in fields.values()} == {"float32"}
        assert {f["dtype"] for f in fields.values()} == {"float64"}  # what the solver returned
    with h5py.File(store.fields_path(workspace, info["result_id"])) as f:
        assert f["VTKHDF/Points"].dtype == np.float64 and f["VTKHDF/FieldData/step_value"].dtype == np.float64


def test_float64_keeps_every_bit(workspace, mesh):
    """NaN payloads, signed zero, denormals and infinity in field arrays are data, not errors."""
    odd = np.zeros((mesh.n_nodes, 3))
    odd[0] = [np.nan, -0.0, 5e-324]
    odd[1] = [np.inf, -np.inf, np.nextafter(1.0, 2.0)]
    odd[2, 0] = np.frombuffer(np.uint64(0x7FF8_0000_DEAD_BEEF).tobytes(), dtype=np.float64)[0]
    ip = np.full((mesh.n_tets, 11, 6), np.pi)  # another rule size
    ip[-1, -1, -1] = np.nan
    res = ResultSet(study={}, provenance=Provenance(backend="x"),
                    steps=[ResultStep(0, "increment", 0.1, node_fields={"displacement": odd}, elem_fields={"stress_ip": ip})])
    back = load_result(workspace, save_result(workspace, res, mesh, dtype="float64"))
    assert back.steps[0].node_fields["displacement"].tobytes() == odd.tobytes()
    assert back.steps[0].elem_fields["stress_ip"].tobytes() == ip.tobytes()
    assert back.confidence is None and back.steps[0].meta == {} and back.steps[0].value == 0.1


def test_a_card_stored_before_other_errors_existed_loads(workspace, mesh, result):
    rid = save_result(workspace, result, mesh)
    path = workspace.result_dir(rid) / "result.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["confidence"].pop("other_errors") == result.confidence.other_errors
    path.write_text(json.dumps(doc), encoding="utf-8")
    card = load_result(workspace, rid, steps=[]).confidence
    assert card.other_errors == {} and card.scope == result.confidence.scope


def test_partial_load_and_info_carry_the_new_parts(workspace, mesh, result):
    rid = save_result(workspace, result, mesh)
    part = load_result(workspace, rid, steps=[2, -2], fields=["reaction_heat"])
    assert [s.meta for s in part.steps] == [result.steps[2].meta, result.steps[4].meta]
    assert part.steps[0].node_fields == {} and set(part.steps[1].node_fields) == {"reaction_heat"}
    assert part.confidence == result.confidence
    assert read_step(store.fields_path(workspace, rid), 3).meta == result.steps[3].meta
    info = result_info(workspace, rid)  # no field data read
    assert info["format_version"] == 2 and info["non_finite"] == {}
    assert [s["meta"] for s in info["steps"]] == [s.meta for s in result.steps]
    assert ConfidenceCard(**info["confidence"]) == result.confidence


def test_vtk_reads_the_file_and_sees_no_strings(workspace, mesh, result):
    """Step meta stays outside ``/VTKHDF``: VTK 9.7.2's reader crashes on temporal string field data."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkIOHDF import vtkHDFReader

    path = store.fields_path(workspace, save_result(workspace, result, mesh, dtype="float64"))
    strings = []
    with h5py.File(path) as f:
        f["VTKHDF"].visititems(lambda name, obj: strings.append(name) if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "OSU" else None)
        assert "participation_factor" in f["FEA/manifest"].asstr()[()]
    assert strings == []
    r = vtkHDFReader()
    r.SetFileName(str(path))
    r.UpdateInformation()
    assert r.GetNumberOfSteps() == 6
    r.SetStep(4)
    r.Update()
    got = vtk_to_numpy(r.GetOutputAsDataSet().GetPointData().GetArray("reaction_heat"))
    np.testing.assert_array_equal(got, result.steps[4].node_fields["reaction_heat"])
    r.SetStep(5)
    r.Update()
    velocity = r.GetOutputAsDataSet().GetPointData().GetArray("velocity")
    np.testing.assert_array_equal(vtk_to_numpy(velocity), result.steps[5].node_fields["velocity"])


def test_every_vector_and_tensor_of_the_contract_has_component_names():
    shapes = {name: field_info(name)["shape"] for name in FIELD_UNITS}
    assert {n for n, s in shapes.items() if s in ("vector", "tensor", "ip_tensor")} == set(vtkhdf.COMPONENT_NAMES)
    assert all(len(c) == (3 if shapes[n] == "vector" else 6) for n, c in vtkhdf.COMPONENT_NAMES.items())


# ----------------------------------------------------------------------------- what JSON cannot hold
def _reject_constant(token):
    raise AssertionError(f"{token} is not strict JSON")


def test_nan_and_infinity_are_stored_as_null_and_named(workspace, mesh, result, caplog):
    bad = make_result(mesh)
    bad.steps[1].meta["participation_factor"]["x"] = float("nan")
    bad.steps[1].meta["effective_mass"][2] = np.float32("inf")
    bad.steps[2].value = float("nan")
    bad.summary["frequencies_hz"][1] = float("-inf")
    bad.checks[1].details["worst"]["id"] = np.array([1.0, np.nan])
    bad.checks[0].value = float("nan")
    bad.confidence.error_band["stress"] = float("inf")
    bad.confidence.other_errors["temperature"][0]["high"] = float("nan")
    bad.provenance.timings["post"] = float("nan")
    bad.provenance.residual = float("nan")
    with caplog.at_level(logging.WARNING, logger="fea.results"):
        rid = save_result(workspace, bad, mesh)
    warned = [r.getMessage() for r in caplog.records]
    assert len(warned) == 1 and rid in warned[0] and "steps[1].meta.participation_factor.x (nan)" in warned[0]

    text = (workspace.result_dir(rid) / "result.json").read_text(encoding="utf-8")
    json.loads(text, parse_constant=_reject_constant)
    with h5py.File(store.fields_path(workspace, rid)) as f:
        json.loads(f["FEA/manifest"].asstr()[()], parse_constant=_reject_constant)
    assert result_info(workspace, rid)["non_finite"] == {
        "summary.frequencies_hz[1]": "-inf", "checks[0].value": "nan", "checks[1].details.worst.id[1]": "nan",
        "confidence.checks[0].value": "nan", "confidence.checks[1].details.worst.id[1]": "nan",  # the card holds the same checks
        "confidence.error_band.stress": "inf", "confidence.other_errors.temperature[0].high": "nan", "provenance.residual": "nan", "provenance.timings.post": "nan",
        "steps[1].meta.participation_factor.x": "nan", "steps[1].meta.effective_mass[2]": "inf", "steps[2].value": "nan",
    }
    back = load_result(workspace, rid)
    assert back.summary["frequencies_hz"] == [101.7, None, 915.3]
    assert back.checks[0].value is None and back.checks[1].details["worst"]["id"] == [1.0, None]
    assert back.confidence.error_band["stress"] is None  # the contract's word for "unknown"
    assert back.provenance.residual is None and set(back.provenance.timings) == {"assemble", "solve"}
    assert back.steps[1].meta["participation_factor"] == {"x": None, "y": -1.0 / 3.0, "z": 1e-17}
    assert np.isnan(back.steps[2].value)  # step values are HDF5 numbers, so NaN survives
    assert np.isnan(bad.steps[1].meta["participation_factor"]["x"])  # the caller's result is not edited


def test_direct_vtkhdf_write_follows_the_same_rule(tmp_path, mesh, caplog):
    step = ResultStep(0, "static", 1.0, meta={"a": float("nan"), "b": 2})
    with caplog.at_level(logging.WARNING, logger="fea.results"):
        path = vtkhdf.write_vtkhdf(tmp_path / "f.vtkhdf", mesh, [step])
    assert "steps[0].meta.a (nan)" in caplog.text
    assert read_step(path, 0).meta == {"a": None, "b": 2}


def test_near_json_values_are_converted(workspace, mesh):
    meta = {"np": np.float32(0.1), "n": np.int64(3), "ok": np.bool_(True), "arr": np.arange(3), "t": (1, 2), "s": {3, 1, 2},
            "path": Path("a") / "b", "day": date(2026, 12, 21), 7: "int key", "card": Assumption(text="x")}
    res = ResultSet(study={}, steps=[ResultStep(0, "static", 1.0, meta=meta)], provenance=Provenance(backend="x"))
    got = load_result(workspace, save_result(workspace, res, mesh)).steps[0].meta
    assert got == {"np": float(np.float32(0.1)), "n": 3, "ok": True, "arr": [0, 1, 2], "t": [1, 2], "s": [1, 2, 3],
                   "path": str(Path("a") / "b"), "day": "2026-12-21", "7": "int key",
                   "card": {"text": "x", "source": "default", "topic": "general"}}
    assert got["ok"] is True


@pytest.mark.parametrize(("part", "value", "where"), [
    ("meta", {"deep": [1, {"fn": print}]}, "steps[0].meta.deep[1].fn"),
    ("summary", {"z": 1 + 2j}, "summary.z"),
    ("summary", {(1, 2): 3}, "summary"),
    ("summary", {1: "a", "1": "b"}, "summary"),
    ("details", {"o": object()}, "checks[0].details.o"),
])
def test_what_json_cannot_hold_is_refused_before_anything_is_written(workspace, mesh, part, value, where):
    res = ResultSet(study={}, steps=[ResultStep(0, "static", 1.0)], provenance=Provenance(backend="x"))
    if part == "meta":
        res.steps[0].meta = value
    elif part == "summary":
        res.summary = value
    else:
        res.checks = [Check(name="c", status="pass", message="m", details=value)]
    with pytest.raises(InputError) as err:
        save_result(workspace, res, mesh)
    assert err.value.code == "not_json_safe" and err.value.message.startswith(where)
    assert list((workspace.root / "results").iterdir()) == []


# ----------------------------------------------------------------------------- older and newer files
def test_version_1_result_still_loads(workspace):
    """``data/result_v1.zip`` was written by the store before version 2 existed (no step meta, no confidence)."""
    d = workspace.result_dir("old_v1")
    d.mkdir()
    with zipfile.ZipFile(DATA / "result_v1.zip") as zf:
        assert '"format_version": 1' in zf.read("result.json").decode()
        zf.extractall(d)
    mesh = box_mesh(size=(2.0, 1.0, 0.5), divisions=(2, 1, 1))
    x, y, z = mesh.nodes.T
    u = np.column_stack([x * y, y * z, z * x]) * 0.0009765625
    s = np.column_stack([x, y, z, x * y, y * z, z * x]) * 1048576.0

    back = load_result(workspace, "old_v1")
    assert load_mesh(workspace, "old_v1").content_hash() == mesh.content_hash()
    assert [(st.index, st.kind, st.value, st.label, st.meta) for st in back.steps] == [
        (0, "static", 1.0, "load case 1", {}), (1, "mode", 12.5, "mode 1", {})]
    np.testing.assert_array_equal(back.steps[0].node_fields["displacement"], u)
    np.testing.assert_array_equal(back.steps[0].node_fields["stress"], s)
    np.testing.assert_array_equal(back.steps[1].node_fields["displacement"], 2.0 * u)
    np.testing.assert_array_equal(back.steps[0].elem_fields["stress_error"], np.arange(mesh.n_tets) / 64.0)
    np.testing.assert_array_equal(back.steps[0].elem_fields["stress_ip"], np.arange(mesh.n_tets * 24).reshape(-1, 4, 6) * 0.5)
    assert back.summary == {"max_displacement_m": 0.002, "not_a_number": None}  # version 1 wrote a bare NaN token
    assert back.checks[0].details == {"ids": [1, 2]} and back.assumptions[0].topic == "physics"
    assert back.provenance.model_extra == {"gpu_name": "none"} and back.confidence is None
    assert [e["result_id"] for e in store.list_results(workspace)] == ["old_v1"]
    # saving it again writes the current version
    new = save_result(workspace, back, mesh)
    assert result_info(workspace, new)["format_version"] == 2


def test_a_newer_version_is_refused(workspace, mesh, result):
    rid = save_result(workspace, result, mesh)
    path = workspace.result_dir(rid) / "result.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["format_version"] = store.RESULT_FORMAT_VERSION + 1
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(InputError) as err:
        load_result(workspace, rid)
    assert err.value.code == "bad_result_file" and "newer" in err.value.hint


# ----------------------------------------------------------------------------- tables
def test_tables_carry_meta_and_every_element_field(tmp_path, mesh, result):
    from fea.results import open_tables, write_tables

    write_tables(result, mesh, tmp_path, materials={1: get_material("steel")}, include_ip=True)
    with open_tables(tmp_path) as con:
        rows = con.execute("SELECT meta FROM steps ORDER BY position").fetchall()
        assert [json.loads(m) for (m,) in rows] == [s.meta for s in result.steps]
        got = con.execute("SELECT step, CAST(meta->>'$.participation_factor.y' AS DOUBLE) FROM steps WHERE kind = 'mode' ORDER BY step").fetchall()
        assert got == [(k, -1.0 / 3.0) for k in (1, 2, 3)]
        # every integration-point component is a column, exact in float64
        ip = result.steps[0].elem_fields["stress_ip"]
        for k in range(4):
            for c, comp in enumerate(("xx", "yy", "zz", "xy", "yz", "zx")):
                col = con.execute(f"SELECT stress_ip{k}_{comp} FROM element_results WHERE step = 0 ORDER BY element").fetchnumpy()
                np.testing.assert_array_equal(col[f"stress_ip{k}_{comp}"], ip[:, k, c])
        # as are the other integration-point fields; the plastic strain is one number per point
        assert con.execute("SELECT max(strain_ip2_yz), min(plastic_strain_ip3) FROM element_results").fetchone() == (
            result.steps[0].elem_fields["strain_ip"][:, 2, 4].max(), result.steps[0].elem_fields["plastic_strain_ip"][:, 3].min())
        err = con.execute("SELECT stress_error FROM element_results WHERE step = 0 ORDER BY element").fetchnumpy()["stress_error"]
        np.testing.assert_array_equal(err, result.steps[0].elem_fields["stress_error"])
        assert con.execute("SELECT count(*), count(stress_error), count(stress_ip3_zx) FROM element_results").fetchone() == (
            6 * mesh.n_tets, mesh.n_tets, mesh.n_tets)  # NULL in the steps without them
        heat = con.execute("SELECT reaction_heat FROM node_results WHERE step = 4 ORDER BY node").fetchnumpy()["reaction_heat"]
        np.testing.assert_array_equal(heat, result.steps[4].node_fields["reaction_heat"])
    manifest = json.loads((tmp_path / "tables.json").read_text(encoding="utf-8"))
    assert manifest["columns"]["reaction_heat"]["unit"] == FIELD_UNITS["reaction_heat"] == "W"
    assert manifest["columns"]["stress_von_mises"]["unit"] == "Pa" and manifest["columns"]["safety_factor"]["unit"] == "1"
    assert manifest["element_columns"]["stress_ip2_xy"] == {
        "field": "stress_ip", "component": "ip2_xy", "unit": "Pa", "label": "Integration-point stress, ip2_xy"}
    assert manifest["element_columns"]["plastic_strain_ip3"] == {
        "field": "plastic_strain_ip", "component": "ip3", "unit": "1", "label": "Integration-point plastic strain, ip3"}
    assert manifest["element_columns"]["stress_error"]["unit"] == "1"
    assert manifest["include_ip"] is True and manifest["not_tabulated"] == []


def test_tables_with_engine_specific_element_fields(tmp_path, mesh, caplog):
    """Fields the contract does not name keep their dtype and have no unit; NaN in meta becomes null."""
    from fea.results import open_tables, write_tables

    ne = mesh.n_tets
    steps = [ResultStep(0, "static", 1.0, elem_fields={"deleted": np.arange(ne) % 2 == 0, "zone": np.arange(ne, dtype=np.int64)},
                        meta={"x": float("nan")}),
             ResultStep(1, "static", 2.0, elem_fields={"axis": np.ones((ne, 3), dtype=np.float32) / 3})]
    res = ResultSet(study={}, steps=steps, provenance=Provenance(backend="x"))
    with caplog.at_level(logging.WARNING, logger="fea.results"):
        write_tables(res, mesh, tmp_path)
    assert "steps[0].meta.x" in caplog.text
    with open_tables(tmp_path) as con:
        assert con.execute("SELECT meta FROM steps ORDER BY step").fetchall() == [('{"x": null}',), ("{}",)]
        types = {r[0]: r[1] for r in con.execute("DESCRIBE element_results").fetchall()}
        assert types["deleted"] == "BOOLEAN" and types["zone"] == "BIGINT" and types["axis_2"] == "DOUBLE"
        assert con.execute("SELECT count(*) FILTER (deleted), max(zone), count(axis_0) FROM element_results").fetchone() == (
            (ne + 1) // 2, ne - 1, ne)
    manifest = json.loads((tmp_path / "tables.json").read_text(encoding="utf-8"))
    assert manifest["element_columns"]["zone"] == {"field": "zone", "component": None, "unit": None, "label": "Zone"}

    res.steps[0].elem_fields["element"] = np.zeros(ne)
    with pytest.raises(InputError) as err:
        write_tables(res, mesh, tmp_path)
    assert err.value.code == "bad_field_name"


# ----------------------------------------------------------------------------- size and speed
@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_500k_nodes_three_steps(workspace, dtype):
    """Prints save time, load time and file size (one run on a shared machine); the limits are only sanity bounds."""
    mesh = box_mesh(divisions=(39, 39, 39))  # 493,039 nodes, 355,914 TET10
    rng = np.random.default_rng(0)
    base = analytic_fields(mesh.nodes)
    base = {k: base[k] for k in ("displacement", "stress", "strain")} | {"reaction_force": static_fields(mesh, rng)["reaction_force"]}
    # 1e-6 relative noise, new in every step, so the low bits look like solver output and not like a formula
    steps = [ResultStep(k, "static", 1.0 + k, f"case {k}",
                        node_fields={n: (1.0 + k) * a * (1.0 + 1e-6 * rng.standard_normal(a.shape)) for n, a in base.items()},
                        elem_fields={"stress_error": rng.random(mesh.n_tets)}, meta={"case": k}) for k in range(3)]
    res = ResultSet(study={"name": "big"}, steps=steps, provenance=Provenance(backend="synthetic"))
    t = time.perf_counter()
    rid = save_result(workspace, res, mesh, dtype=dtype)
    t_save = time.perf_counter() - t
    t = time.perf_counter()
    back = load_result(workspace, rid)
    t_load = time.perf_counter() - t
    size = result_info(workspace, rid)["storage"]["size_bytes"]
    print(f"\n{mesh.n_nodes} nodes, {mesh.n_tets} TET10, 3 steps, {dtype}: save {t_save:.2f} s, load {t_load:.2f} s, "
          f"file {size / 1e6:.1f} MB")
    assert_same(back, res, dtype)
    assert t_save < MAX_SAVE_S and t_load < MAX_LOAD_S
