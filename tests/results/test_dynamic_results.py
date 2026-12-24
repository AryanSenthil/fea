"""A dynamic run through the store, the SQL tables, the queries and the summary: velocity, acceleration, energy history."""

import json

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.results import Provenance, ResultSet, ResultStep
from fea.core.testing import BOX_FACES, box_mesh
from fea.results import derive, energy_history, query, store, tables

L, W, H = 0.3, 0.04, 0.02
#: Turns about z through the origin at OMEGA(t) = OMEGA_1 sin(pi t / T), so speed grows with the distance from the axis.
T, OMEGA_1 = 0.02, 50.0
TIMES = np.linspace(0.0, T, 5)
R_MAX = np.hypot(L, W)  # the corner farthest from the axis
N_RECORDS = 5000


def spin(t: float) -> tuple[float, float]:
    """Angular velocity (rad/s) and angular acceleration (rad/s^2)."""
    return OMEGA_1 * np.sin(np.pi * t / T), OMEGA_1 * np.pi / T * np.cos(np.pi * t / T)


def energies(n: int) -> dict[str, list[float]]:
    t = np.linspace(0.0, T, n)
    kinetic = 3.0 * np.sin(np.pi * t / T) ** 2
    return {"time": t.tolist(), "kinetic": kinetic.tolist(), "external": (kinetic + 0.5 * t / T).tolist(),
            "balance_error": (1e-9 * t / T).tolist()}


@pytest.fixture(scope="module")
def mesh():
    return box_mesh((L, W, H), (6, 2, 2))


@pytest.fixture
def result(mesh):
    x, y, _ = mesh.nodes.T
    zero = np.zeros_like(x)
    steps = []
    for k, t in enumerate(TIMES):
        w, a = spin(t)
        steps.append(ResultStep(index=k, kind="time", value=float(t), label=f"t = {t:g} s", node_fields={
            "displacement": np.zeros((mesh.n_nodes, 3)), "velocity": np.column_stack([-w * y, w * x, zero]),
            "acceleration": np.column_stack([-a * y - w**2 * x, a * x - w**2 * y, zero])}))
    return ResultSet(study={"name": "spin", "type": "dynamic"}, steps=steps, provenance=Provenance(backend="inhouse-gpu"),
                     summary={"energy_history": energies(N_RECORDS)})


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_store_keeps_the_fields_and_the_whole_energy_history(tmp_path, mesh, result, dtype):
    back = store.load_result(tmp_path, store.save_result(tmp_path, result, mesh, dtype=dtype))
    for got, want in zip(back.steps, result.steps, strict=True):
        assert got.kind == "time" and got.value == want.value
        for name in ("velocity", "acceleration"):
            assert got.node_fields[name].tobytes() == want.node_fields[name].astype(dtype).tobytes()
    assert back.summary == result.summary  # every record, exact in both precisions
    record = energy_history(back)
    assert list(record) == ["time", "kinetic", "external", "balance_error"] and record["time"].size == N_RECORDS
    np.testing.assert_array_equal(record["kinetic"], result.summary["energy_history"]["kinetic"])


def test_queries_and_derived_fields(mesh, result):
    st = result.steps[1]
    w, _ = spin(st.value)
    speed = derive.field(st, "velocity.magnitude")
    np.testing.assert_allclose(speed, w * np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1]), rtol=1e-14)
    np.testing.assert_array_equal(derive.field(st, "acceleration.y"), st.node_fields["acceleration"][:, 1])
    assert derive.field_info("velocity.magnitude")["unit"] == "m/s" and derive.field_info("acceleration.x")["unit"] == "m/s^2"
    top = query.extreme(mesh, speed)
    assert top["value"] == pytest.approx(w * R_MAX, rel=1e-14) and top["coordinates"][:2] == pytest.approx([L, W])
    p = np.array([[0.11, 0.013, 0.007]])  # a linear field is interpolated exactly
    got = query.probe(mesh, st.node_fields["velocity"], p)[0]
    np.testing.assert_allclose(got, [-w * p[0, 1], w * p[0, 0], 0.0], atol=1e-12)
    # the mean over the end face x = L of v_y = w x is w L
    assert query.face_average(mesh, st.node_fields["velocity"][:, 1], [BOX_FACES["x1"]]) == pytest.approx(w * L, rel=1e-12)


def test_sql(tmp_path, mesh, result):
    result.summary["energy_history"]["external"][7] = None  # what a stored NaN comes back as
    rep = tables.write_tables(result, mesh, tmp_path)
    assert rep["not_tabulated"] == [] and rep["files"]["energy_history.parquet"] > 0
    with tables.open_tables(tmp_path) as con:
        rows = con.execute("SELECT step, max(velocity_magnitude), max(acceleration_magnitude) FROM node_results GROUP BY step ORDER BY step").fetchall()
        for (k, v, a), t in zip(rows, TIMES, strict=True):
            w, alpha = spin(t)
            assert (v, a) == pytest.approx((abs(w) * R_MAX, np.hypot(alpha, w**2) * R_MAX), rel=1e-12, abs=1e-12), k
        got = con.execute("SELECT * FROM energy_history ORDER BY time").fetchnumpy()
        assert list(got) == ["time", "kinetic", "external", "balance_error"]
        np.testing.assert_array_equal(got["kinetic"], result.summary["energy_history"]["kinetic"])
        assert con.execute("SELECT count(*), count(external) FROM energy_history").fetchone() == (N_RECORDS, N_RECORDS - 1)
        assert con.execute("SELECT time FROM energy_history ORDER BY kinetic DESC LIMIT 1").fetchone()[0] == pytest.approx(T / 2, rel=1e-3)
        assert con.execute("SELECT count(*) FROM steps s JOIN energy_history e ON s.value = e.time WHERE s.step IN (0, 4)").fetchone() == (2,)
    columns = json.loads((tmp_path / "tables.json").read_text())["columns"]
    assert [columns[c]["unit"] for c in ("time", "kinetic", "balance_error", "velocity_x")] == ["s", "J", "1", "m/s"]
    result.summary = {}  # rewritten for a result without a record: the old table must not stay
    assert "energy_history.parquet" not in tables.write_tables(result, mesh, tmp_path)["files"]
    assert not (tmp_path / "energy_history.parquet").exists()


def test_summary_gives_the_peak_speed_with_its_place_and_time(mesh, result):
    s = query.result_summary(result, mesh)
    json.dumps(s, allow_nan=False)
    v, a = s["velocity_max"], s["acceleration_max"]
    assert v["value"] == pytest.approx(OMEGA_1 * R_MAX, rel=1e-12) and v["unit"] == "m/s"
    assert v["step"] == 2 and v["time"] == TIMES[2] and v["coordinates"][:2] == pytest.approx([L, W])
    assert set(v["faces"]) >= {BOX_FACES["x1"], BOX_FACES["y1"]}
    assert a["unit"] == "m/s^2" and a["value"] == pytest.approx(max(np.hypot(al, w**2) for w, al in map(spin, TIMES)) * R_MAX, rel=1e-12)
    assert [row["velocity_max"] for row in s["steps"]] == pytest.approx([abs(spin(t)[0]) * R_MAX for t in TIMES], abs=1e-12)
    assert any("5 stored steps" in n for n in s["notes"])


def test_summary_keeps_the_energy_history_short(mesh, result):
    e = query.result_summary(result, mesh)["energy_history"]
    assert (e["n_records"], e["start"], e["end"], e["time_unit"]) == (N_RECORDS, 0.0, T, "s") and "energy_history" in e["note"]
    kinetic = e["energies"]["kinetic"]
    assert kinetic["unit"] == "J" and kinetic["first"] == 0.0 and kinetic["last"] == pytest.approx(0.0, abs=1e-12)
    assert kinetic["max"] == pytest.approx(3.0, rel=1e-6) and kinetic["max_time"] == pytest.approx(T / 2, rel=1e-3)
    assert e["energies"]["balance_error"] == {"unit": "1", "first": 0.0, "last": 1e-9, "min": 0.0, "min_time": 0.0, "max": 1e-9, "max_time": T}

    def size(n):
        result.summary["energy_history"] = energies(n)
        return len(json.dumps(query.result_summary(result, mesh)["energy_history"]))
    assert abs(size(20000) - size(20)) < 200  # characters: the digits differ, the number of values does not


def test_missing_and_malformed_energy_histories(mesh, result, tmp_path):
    result.summary = {}
    assert energy_history(result) == {} and "energy_history" not in query.result_summary(result, mesh)
    result.summary = {"energy_history": {"time": [], "kinetic": []}}
    assert energy_history(result) == {} and "energy_history" not in query.result_summary(result, mesh)
    result.summary = {"energy_history": {"time": [0.0, 1.0], "kinetic": [None, None]}}
    row = query.result_summary(result, mesh)["energy_history"]["energies"]["kinetic"]
    assert row == {"unit": "J", "first": None, "last": None}
    for bad in ([1.0, 2.0], {"kinetic": [1.0]}, {"time": [0.0, 1.0], "kinetic": [1.0]}, {"time": [0.0], "kinetic": ["a"]},
                {"time": [0.0], "kinetic": 3.0}, {"time": 0.0}, {"time": [[0.0]], "kinetic": [[1.0]]}):
        result.summary = {"energy_history": bad}
        with pytest.raises(InputError, match="energy history"):
            energy_history(result)
        s = query.result_summary(result, mesh)  # the other numbers are still given
        assert "energy_history" not in s and s["velocity_max"]["value"] > 0 and any("energy history skipped" in n for n in s["notes"])


def test_every_entry_the_explicit_engine_records_has_its_unit():
    """The engine's own list, so a new entry that is no energy is noticed here."""
    from fea.explicit.options import ENERGY_KEYS

    units = {k: query.energy_history_unit(k) for k in ENERGY_KEYS}
    assert {k for k, u in units.items() if u != "J"} == {"time"} | {k for k in ENERGY_KEYS if "error" in k}
    assert units["time"] == "s" and units["balance_error"] == "1"
