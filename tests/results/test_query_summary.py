"""result_summary on synthetic static, modal, buckling and thermal results. Tolerances stated inline."""

import dataclasses
import json

import numpy as np
import pytest

from fea.core.geometry import FacesById, FacesByName
from fea.core.materials import get_material
from fea.core.results import Provenance, ResultSet, ResultStep
from fea.core.study import (
    Amplitude,
    Convection,
    Fixed,
    FixedTemperature,
    ForceLoad,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    MaterialAssignment,
    Radiation,
    StudySpec,
    StudyType,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import thermal
from fea.fem.elemgeom import tri_geometry
from fea.fem.shape import tri_rule_degree
from fea.results import query, store

L, W, H = 1.0, 0.2, 0.1
E, NU = 210e9, 0.3
FORCE = 4.0e5  # N, axial: sigma = F / (W H) = 20 MPa


def consistent_nodal_traction(mesh, face_ids, traction):
    tri = mesh.face_tris(face_ids)
    pts, w = tri_rule_degree(4)
    N, wdA, _, _ = tri_geometry(mesh.nodes, mesh.tris[tri], pts, w)
    fa = np.einsum("qa,tq->ta", N, wdA)[..., None] * np.asarray(traction)[None, None, :]
    out = np.zeros((mesh.n_nodes, 3))
    np.add.at(out, mesh.tris[tri].reshape(-1), fa.reshape(-1, 3))
    return out


def bar():
    return box_mesh((L, W, H), (6, 2, 2))


def static_result(mesh):
    sig = FORCE / (W * H)
    eps = sig / E
    x, y, z = mesh.nodes.T
    u = np.column_stack([eps * x, -NU * eps * y, -NU * eps * z])
    n = mesh.n_nodes
    stress = np.zeros((n, 6))
    stress[:, 0] = sig
    strain = np.zeros((n, 6))
    strain[:, :3] = [eps, -NU * eps, -NU * eps]
    reaction = consistent_nodal_traction(mesh, [BOX_FACES["x0"]], [-sig, 0.0, 0.0])
    study = StudySpec(
        name="bar pull", type=StudyType.STATIC, materials=[MaterialAssignment(material="steel")],
        supports=[Fixed(faces=FacesById(ids=[BOX_FACES["x0"]]))],
        loads=[ForceLoad(faces=FacesById(ids=[BOX_FACES["x1"]]), vector=(FORCE, 0.0, 0.0))],
    ).model_dump(mode="json")
    step = ResultStep(index=1, kind="static", value=1.0, label="load case 1",
                      node_fields={"displacement": u, "stress": stress, "strain": strain, "reaction_force": reaction})
    return ResultSet(study=study, steps=[step], provenance=Provenance(backend="synthetic")), sig, eps


def test_static_summary():
    mesh = bar()
    result, sig, eps = static_result(mesh)
    steel = get_material("steel")
    s = query.result_summary(result, mesh, {1: steel})
    json.dumps(s, allow_nan=False)  # JSON-safe
    for key in ("mass", "displacement_max", "von_mises_max", "principal_max", "principal_min", "safety_factor_min",
                "reactions", "load_balance", "strain_energy", "steps", "notes"):
        assert key in s, key
    assert s["mass"] == {"value": pytest.approx(7850 * L * W * H, rel=1e-13), "unit": "kg"}
    d = s["displacement_max"]
    assert d["unit"] == "m" and d["step"] == 1
    assert d["value"] == pytest.approx(eps * np.sqrt(L**2 + (NU * W) ** 2 + (NU * H) ** 2), rel=1e-12)
    assert d["coordinates"] == pytest.approx([L, W, H])
    assert set(d["faces"]) == {BOX_FACES["x1"], BOX_FACES["y1"], BOX_FACES["z1"]}
    vm = s["von_mises_max"]
    assert vm["value"] == pytest.approx(sig, rel=1e-13) and vm["unit"] == "Pa"
    assert "likely_singular" in vm["singularity"]
    assert s["principal_max"]["value"] == pytest.approx(sig, rel=1e-13)
    assert s["principal_min"]["value"] == pytest.approx(0.0, abs=1e-6)
    sf = s["safety_factor_min"]
    assert sf["value"] == pytest.approx(250e6 / sig, rel=1e-13) and sf["unit"] == "1" and sf["strength"] == 250e6
    sup = s["reactions"]["supports"][0]
    assert sup["kind"] == "fixed" and sup["faces"] == [BOX_FACES["x0"]]
    np.testing.assert_allclose(sup["force"]["value"], [-FORCE, 0, 0], rtol=0, atol=1e-8 * FORCE)
    assert sup["force"]["unit"] == "N" and sup["moment"]["unit"] == "N*m"
    lb = s["load_balance"]
    assert lb["imbalance"] < 1e-12 and lb["unit"] == "N"
    assert s["strain_energy"]["value"] == pytest.approx(0.5 * sig * eps * L * W * H, rel=1e-12)
    assert s["strain_energy"]["unit"] == "J"
    assert not s["notes"]


def test_static_summary_flags_imbalance_and_skips_without_materials():
    mesh = bar()
    result, sig, _ = static_result(mesh)
    result.steps[0].node_fields["reaction_force"] *= 0.9
    s = query.result_summary(result, mesh)
    assert "mass" not in s and "safety_factor_min" not in s
    assert s["load_balance"]["imbalance"] == pytest.approx(0.1, rel=1e-10)
    assert any("do not balance" in n for n in s["notes"])


def test_reactions_that_only_push_against_each_other_are_no_imbalance():
    """A heated part without a load: what is left of its reactions is round-off, and was reported as an imbalance of 100 percent."""
    mesh = bar()
    result, sig, _ = static_result(mesh)
    result.study["loads"] = []
    ends = consistent_nodal_traction(mesh, [BOX_FACES["x0"]], [-sig, 0.0, 0.0]) + consistent_nodal_traction(mesh, [BOX_FACES["x1"]], [sig, 0.0, 0.0])
    ends[0, 1] += 1e-9 * FORCE
    result.steps[0].node_fields["reaction_force"] = ends
    s = query.result_summary(result, mesh)
    assert s["load_balance"]["imbalance"] is None and not any("balance the applied loads" in n for n in s["notes"])
    ends[0, 1] += 1e-3 * FORCE  # far above round-off: said as before
    s = query.result_summary(result, mesh)
    assert s["load_balance"]["imbalance"] == pytest.approx(1.0) and any("balance the applied loads" in n for n in s["notes"])


def test_modal_summary():
    mesh = bar()
    rng = np.random.default_rng(0)
    freqs = [112.5, 340.0, 702.25]
    steps = []
    for k, f in enumerate(freqs):
        shape = np.zeros((mesh.n_nodes, 3))
        shape[:, k] = np.sin(np.pi * mesh.nodes[:, 0] / L) + 0.01 * rng.random(mesh.n_nodes)
        steps.append(ResultStep(index=k + 1, kind="mode", value=f, label=f"mode {k + 1}", node_fields={"displacement": shape}))
    study = {"name": "bar modes", "type": "modal"}
    s = query.result_summary(ResultSet(study=study, steps=steps, provenance=Provenance(backend="synthetic")), mesh,
                             {1: get_material("steel")})
    json.dumps(s, allow_nan=False)
    assert s["frequencies"]["value"] == freqs and s["frequencies"]["unit"] == "Hz"
    assert [m["dominant_direction"] for m in s["frequencies"]["modes"]] == ["x", "y", "z"]
    assert s["frequencies"]["modes"][0]["largest_motion"]["scale"] == "relative"
    assert "von_mises_max" not in s and "displacement_max" not in s and "steps" not in s
    assert s["mass"]["value"] == pytest.approx(7850 * L * W * H, rel=1e-13)


def test_buckling_summary():
    mesh = bar()
    steps = [ResultStep(index=k, kind="buckling_mode", value=v, node_fields={"displacement": np.ones((mesh.n_nodes, 3))})
             for k, v in enumerate([-1.5, 2.0, 3.25])]
    s = query.result_summary(ResultSet(study={"type": "buckling"}, steps=steps, provenance=Provenance(backend="synthetic")), mesh)
    assert s["load_factors"]["value"] == [-1.5, 2.0, 3.25] and s["load_factors"]["critical"] == 2.0
    assert s["load_factors"]["unit"] == "1"
    assert any("negative" in n for n in s["notes"])


def test_thermal_summary_heat_balance():
    mesh = bar()
    k = 50.0
    T = 300.0 + 100.0 * mesh.nodes[:, 0]
    q = np.tile([-k * 100.0, 0.0, 0.0], (mesh.n_nodes, 1))
    study = StudySpec(name="bar conduction", type=StudyType.THERMAL, materials=[MaterialAssignment(material="steel")],
                      thermal=[InternalHeat(power=0.0)]).model_dump(mode="json")
    step = ResultStep(index=0, kind="thermal", value=1.0, node_fields={"temperature": T, "heat_flux": q})
    s = query.result_summary(ResultSet(study=study, steps=[step], provenance=Provenance(backend="synthetic")), mesh)
    json.dumps(s, allow_nan=False)
    assert s["temperature_max"]["value"] == pytest.approx(400.0) and s["temperature_max"]["unit"] == "K"
    assert s["temperature_min"]["value"] == pytest.approx(300.0) and s["temperature_min"]["coordinates"][0] == 0.0
    hb = s["heat_balance"]
    flows = {e["face"]: e["outflow"] for e in hb["outflow_by_face"]}
    assert flows[BOX_FACES["x0"]] == pytest.approx(k * 100.0 * W * H, rel=1e-12)  # heat leaves at the cold end
    assert flows[BOX_FACES["x1"]] == pytest.approx(-k * 100.0 * W * H, rel=1e-12)
    assert hb["imbalance"] < 1e-12 and hb["unit"] == "W"
    assert "von_mises_max" not in s


def test_summary_maxima_span_steps():
    mesh = bar()
    result, sig, _ = static_result(mesh)
    st0 = result.steps[0]
    st2 = ResultStep(index=2, kind="static", value=1.0, node_fields={k: v * 2.0 for k, v in st0.node_fields.items()})
    result.steps.append(st2)
    s = query.result_summary(result, mesh, {1: get_material("steel")})
    assert s["von_mises_max"]["step"] == 2 and s["von_mises_max"]["value"] == pytest.approx(2 * sig, rel=1e-13)
    assert s["safety_factor_min"]["step"] == 2
    assert [r["index"] for r in s["steps"]] == [1, 2]


# ------------------------------------------------------------------ heat balance from reaction_heat
STEEL = {1: get_material("steel")}


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def heat_study(*conditions, amplitudes=()):
    return StudySpec(name="hot box", type=StudyType.THERMAL, materials=[MaterialAssignment(material="steel")],
                     thermal=list(conditions), amplitudes=list(amplitudes))


ALL_KINDS = (
    FixedTemperature(faces=faces("x0"), temperature=400.0),
    HeatFlow(faces=faces("x1"), power=35.0),
    HeatFluxLoad(faces=faces("y0"), flux=-900.0),
    Convection(faces=faces("y1"), coefficient=40.0, ambient_temperature=290.0),
    Radiation(faces=faces("z1"), emissivity=0.8, ambient_temperature=280.0),
    InternalHeat(power=12.0),
    FixedTemperature(faces=faces("z0"), temperature=350.0),  # shares an edge with x0
)


def solved(mesh, study, *, surface_degree=thermal.SURFACE_RULE_DEGREE):
    """A real steady solve: the step's fields and the solver's own balance of the assembled equations."""
    system = thermal.assemble_thermal(mesh, study, STEEL, surface_degree=surface_degree)
    T = thermal.solve_steady(system)
    fields = {"temperature": T, "reaction_heat": thermal.reaction_heat(system, T), "heat_flux": thermal.heat_flux_nodal(mesh, STEEL, T)}
    return fields, thermal.heat_balance(system, T)


def summarise(mesh, study, fields, *, kind="thermal", value=1.0, backend="inhouse-cpu", meta=None):
    step = ResultStep(index=0, kind=kind, value=value, node_fields=fields, meta=meta or {})
    s = query.result_summary(ResultSet(study=study.model_dump(mode="json"), steps=[step], provenance=Provenance(backend=backend)), mesh)
    json.dumps(s, allow_nan=False)
    return s


def test_reaction_heat_closes_the_balance_with_every_kind_of_condition():
    """Against ``fem.thermal.heat_balance``, which works from the assembled matrices. Relative tolerance 1e-9."""
    mesh = bar()
    study = heat_study(*ALL_KINDS)
    fields, reference = solved(mesh, study)
    s = summarise(mesh, study, fields)
    hb = s["heat_balance"]
    assert hb["method"] == "reaction_heat" and s["steps"][0]["heat_balance"]["method"] == "reaction_heat"
    assert [(c["condition"], c["kind"]) for c in hb["conditions"]] == [(e["index"], e["kind"]) for e in reference.by_condition]
    for got, want in zip(hb["conditions"], reference.by_condition, strict=True):
        assert got["heat_in"] == pytest.approx(want["power"], rel=1e-9, abs=1e-9), got
    assert hb["imbalance"] < 1e-9 and abs(hb["residual"]) < 1e-7
    # the estimate from recovered fluxes is still there, under the same keys, and is much worse
    assert hb["recovered_flux_imbalance"] > 1e-4 and len(hb["outflow_by_face"]) == 6 and hb["generated"] == 12.0
    assert hb["net_outflow"] == pytest.approx(sum(e["outflow"] for e in hb["outflow_by_face"]))
    assert not any("balance" in n for n in s["notes"])


def test_reaction_heat_as_stored_and_without_heat_flux():
    """float32 fields, as loaded from disk, still close to 1e-5; without ``heat_flux`` the flux keys are empty."""
    mesh = bar()
    study = heat_study(*ALL_KINDS)
    fields, _ = solved(mesh, study)
    stored = {k: v.astype(np.float32) for k, v in fields.items() if k != "heat_flux"}
    hb = summarise(mesh, study, stored)["heat_balance"]
    assert hb["imbalance"] < 1e-5 and hb["outflow_by_face"] == [] and hb["net_outflow"] is None


def test_a_missing_condition_is_flagged():
    mesh = bar()
    fields, _ = solved(mesh, heat_study(*ALL_KINDS))
    s = summarise(mesh, heat_study(*ALL_KINDS[:5], ALL_KINDS[6]), fields)  # the study forgets the 12 W inside
    assert s["heat_balance"]["residual"] == pytest.approx(-12.0, rel=1e-6)
    assert any("does not balance the other thermal conditions" in n for n in s["notes"])
    # reactions on faces the study does not mention are reported, not dropped
    s = summarise(mesh, heat_study(*ALL_KINDS[1:6]), fields)
    assert s["heat_balance"]["conditions"][-1]["condition"] is None and s["heat_balance"]["imbalance"] < 1e-9


def test_radiation_balance_uses_the_face_rule_of_the_backend():
    """T^4 is not integrated exactly, so the sum closes only with the rule the solver used (3 points for CalculiX)."""
    mesh = box_mesh((L, W, H), (2, 1, 1))
    study = heat_study(FixedTemperature(faces=faces("x0"), temperature=1200.0), Radiation(faces=faces("y1", "x1"), emissivity=1.0, ambient_temperature=0.0))
    fields, _ = solved(mesh, study, surface_degree=thermal.CCX_SURFACE_RULE_DEGREE)
    assert summarise(mesh, study, fields, backend="ccx-multisolver")["heat_balance"]["imbalance"] < 1e-9
    assert summarise(mesh, study, fields, backend="inhouse-cpu")["heat_balance"]["imbalance"] > 1e-9


def test_radiation_balance_counts_the_view_factor():
    mesh = box_mesh((L, W, H), (2, 1, 1))
    radiation = Radiation(faces=faces("y1", "x1"), emissivity=0.8, ambient_temperature=300.0, view_factor=0.5)
    assert radiation.effective_emissivity == pytest.approx(1 / (0.2 / 0.8 + 1 / 0.5))
    # what a solver that applies the view factor finds: the same as a plain surface of the effective emissivity
    plain = Radiation(faces=radiation.faces, emissivity=radiation.effective_emissivity, ambient_temperature=300.0)
    hot = FixedTemperature(faces=faces("x0"), temperature=1200.0)
    fields, _ = solved(mesh, heat_study(hot, plain))
    s = summarise(mesh, heat_study(hot, radiation), fields)["heat_balance"]
    assert s["conditions"][1]["heat_in"] == pytest.approx(summarise(mesh, heat_study(hot, plain), fields)["heat_balance"]["conditions"][1]["heat_in"], rel=1e-12)
    assert s["imbalance"] < 1e-6


def test_no_heat_flow_gives_no_relative_imbalance():
    mesh = bar()
    study = heat_study(FixedTemperature(faces=faces("x0", "x1"), temperature=300.0))
    fields, _ = solved(mesh, study)
    s = summarise(mesh, study, fields)
    assert s["heat_balance"]["imbalance"] is None and s["notes"] == []


@pytest.mark.parametrize(("case", "reason"), [
    ("absent", "the step has no reaction_heat"),
    ("nan temperature", "not finite"),
    ("unresolved", "unresolved faces"),
    ("history", "load history 'ramp'"),
])
def test_fallback_to_the_recovered_flux_says_why(case, reason):
    mesh = bar()
    ramp = Amplitude(name="ramp", points=[(0.0, 0.0), (10.0, 1.0)])
    study = heat_study(ALL_KINDS[0], ALL_KINDS[3], HeatFlow(faces=faces("x1"), power=35.0, amplitude="ramp" if case == "history" else None),
                       amplitudes=[ramp])
    fields, _ = solved(mesh, study)
    exact = summarise(mesh, study, fields)["heat_balance"] if case != "history" else None
    if case == "absent":
        del fields["reaction_heat"]
    elif case == "nan temperature":
        fields["temperature"] = np.where(mesh.nodes[:, 0] < 0.5, fields["temperature"], np.nan)
    elif case == "unresolved":
        study.thermal[1] = study.thermal[1].model_copy(update={"faces": FacesByName(names=["top"])})
    s = summarise(mesh, study, fields)
    hb = s["heat_balance"]
    assert hb["method"] == "recovered_flux" and reason in hb["note"] and "conditions" not in hb
    assert set(hb) == {"outflow_by_face", "net_outflow", "generated", "unit", "imbalance", "method", "note", "recovered_flux_faces", "outflow_note"}
    if exact is not None:
        assert hb["imbalance"] == exact["recovered_flux_imbalance"]
    if case != "absent":  # nothing left to estimate from: no balance, and a note
        del fields["heat_flux"]
        s = summarise(mesh, study, fields)
        assert "heat_balance" not in s and any(n.startswith("heat balance skipped") and reason in n for n in s["notes"])


def test_load_history_is_applied_when_the_time_is_known():
    mesh = bar()
    ramp = Amplitude(name="ramp", points=[(0.0, 0.0), (10.0, 1.0)])
    study = heat_study(ALL_KINDS[0], HeatFlow(faces=faces("x1"), power=35.0, amplitude="ramp"), amplitudes=[ramp])
    system = thermal.assemble_thermal(mesh, study, STEEL, time=4.0)
    T = thermal.solve_steady(system)
    fields = {"temperature": T, "reaction_heat": thermal.reaction_heat(system, T)}
    hb = summarise(mesh, study, fields, meta={"time": 4.0})["heat_balance"]
    assert hb["conditions"][1]["heat_in"] == pytest.approx(14.0) and hb["imbalance"] < 1e-9


def test_transient_step_reports_stored_heat_instead_of_an_imbalance():
    """Backward Euler: heat in = C dT/dt summed over the body. Relative tolerance 1e-8."""
    mesh = bar()
    study = heat_study(ALL_KINDS[0], ALL_KINDS[3], ALL_KINDS[5])
    system = thermal.assemble_thermal(mesh, study, STEEL)
    C = thermal.assemble_capacity(mesh, STEEL)
    run = thermal.solve_transient(system, C, initial=300.0, duration=20.0, dt=5.0)
    fields = {"temperature": run.temperatures[-1], "reaction_heat": run.reaction_heat(-1)}
    s = summarise(mesh, study, fields, kind="time", value=20.0)
    hb = s["heat_balance"]
    stored = float((C @ (run.temperatures[-1] - run.temperatures[-2])).sum()) / run.dt
    assert stored > 1.0 and hb["stored"] == pytest.approx(stored, rel=1e-8)
    assert hb["imbalance"] is None and hb["method"] == "reaction_heat" and s["notes"] == []


def test_nan_reaction_heat_at_the_start_of_a_transient(tmp_path):
    """An imposed jump has no finite heat flow: NaN stays in the array, is left out of the sums, and is reported."""
    mesh = bar()
    study = heat_study(ALL_KINDS[0], ALL_KINDS[3], ALL_KINDS[5])
    system = thermal.assemble_thermal(mesh, study, STEEL)
    run = thermal.solve_transient(system, thermal.assemble_capacity(mesh, STEEL), initial=300.0, duration=20.0, dt=5.0)
    steps = [ResultStep(index=i, kind="time", value=float(t), node_fields={"temperature": run.temperatures[i], "reaction_heat": run.reaction_heat(i)})
             for i, t in enumerate(run.times)]
    on_face = mesh.face_nodes([BOX_FACES["x0"]])
    assert np.isnan(steps[0].node_fields["reaction_heat"][on_face]).all()
    result = ResultSet(study=study.model_dump(mode="json"), steps=steps, provenance=Provenance(backend="inhouse-cpu"))
    for dtype in ("float32", "float64"):  # stored and read back with its NaN, and nothing to warn about in the JSON
        rid = store.save_result(tmp_path, result, mesh, dtype=dtype)
        back = store.load_result(tmp_path, rid)
        assert back.steps[0].node_fields["reaction_heat"].tobytes() == steps[0].node_fields["reaction_heat"].astype(dtype).tobytes()
        assert store.result_info(tmp_path, rid)["non_finite"] == {}

        s = query.result_summary(back, mesh)
        json.dumps(s, allow_nan=False)
        first, last = s["steps"][0]["heat_balance"], s["steps"][-1]["heat_balance"]
        assert first["method"] == "reaction_heat" and first["nodes_without_value"] == on_face.size
        assert first["conditions"][0]["heat_in"] is None and first["conditions"][2]["heat_in"] == 12.0
        assert first["imbalance"] is None and first["stored"] is None and "NaN at" in first["note"]
        assert last["stored"] > 0.0 and "nodes_without_value" not in last
        assert len(s["notes"]) == 1 and "in step(s) 0:" in s["notes"][0]

    # extremes skip NaN; a condition that lost only some nodes keeps the sum of the others
    heat = run.reaction_heat(-1)
    heat[on_face[0]] = np.nan
    assert query.extreme(mesh, heat)["value"] == np.nanmax(heat)
    hb = summarise(mesh, study, {"temperature": run.temperatures[-1], "reaction_heat": heat}, kind="time", value=20.0)["heat_balance"]
    assert hb["conditions"][0]["nodes_without_value"] == 1
    assert hb["conditions"][0]["heat_in"] == pytest.approx(np.nansum(heat), rel=1e-12) and hb["stored"] is None


# ------------------------------------------------------------------ step meta
def test_solver_meta_passes_through_unchanged():
    """The keys the eigen solvers and the nonlinear driver write are all short, so none is touched."""
    mesh = bar()
    eigen = {"residual": 3e-12, "residual_floor": 1e-13, "converged": True, "generalized_mass": 1.0, "rigid": False,
             "participation": [0.1, -1.0 / 3.0, 0.0, 1e-9, 2.0, 0.5], "effective_mass": [0.01, 1.0 / 9.0, 0.0, 0.0, 4.0, 0.25]}
    increment = {"converged": True, "increment": 4, "iterations": 6, "iteration_limit": 16, "cut_backs": 1, "residual": 2.5e-7,
                 "yielding_points": 120, "negative_pivots": None, "model": "small-strain J2"}
    steps = [ResultStep(index=0, kind="increment", value=0.5, meta=increment), ResultStep(index=1, kind="mode", value=9.0, meta=eigen)]
    s = query.result_summary(ResultSet(study={}, steps=steps, provenance=Provenance(backend="x")), mesh)
    assert s["steps"][0]["meta"] == increment and s["frequencies"]["modes"][0]["meta"] == eigen


def test_step_meta_is_reported_and_bounded():
    mesh = bar()
    result, _, _ = static_result(mesh)
    n_max = query.SUMMARY_META_LIST_MAX
    result.steps[0].meta = {
        "converged": True, "at_limit": list(range(n_max)), "history": list(range(n_max + 1)), "table": [[1.0] * 6] * 4,
        "nested": {"ids": np.arange(500), "worst": np.float64(0.5), "none": float("nan")}, "text": "a" * 100,
    }
    mode = ResultStep(index=2, kind="mode", value=50.0, meta={"effective_mass": [0.1, 0.8, 0.0], "vector": [0.0] * 99})
    result.steps.append(mode)
    buckle = ResultStep(index=3, kind="buckling_mode", value=2.0, meta={"residual": 1e-9})
    result.steps.append(buckle)
    s = query.result_summary(result, mesh)
    json.dumps(s, allow_nan=False)
    row = s["steps"][0]
    assert row["meta"] == {"converged": True, "at_limit": list(range(n_max)), "nested": {"worst": 0.5, "none": None}, "text": "a" * 100}
    assert row["meta_skipped"] == {"history": n_max + 1, "table": 24, "nested.ids": 500}
    entry = s["frequencies"]["modes"][0]
    assert entry["meta"] == {"effective_mass": [0.1, 0.8, 0.0]} and entry["meta_skipped"] == {"vector": 99}
    assert s["load_factors"]["modes"][0]["meta"] == {"residual": 1e-9} and "meta_skipped" not in s["load_factors"]["modes"][0]
    result.steps[0].meta = {}
    assert "meta" not in query.result_summary(result, mesh)["steps"][0]


def test_heat_the_engine_put_in_itself_is_counted():
    """A cooling run records its films in the step; without them the study's own sources balance against nothing."""
    mesh = bar()
    fields, _ = solved(mesh, heat_study(*ALL_KINDS))
    study = heat_study(*ALL_KINDS[:5], ALL_KINDS[6])  # the study does not hold the 12 W inside ...
    assert summarise(mesh, study, fields)["heat_balance"]["residual"] == pytest.approx(-12.0, rel=1e-6)
    films = [{"source": "environment", "kind": "convection", "index": None, "ids": [3, 1], "power": 12.0},
             {"source": "study", "kind": "heat_flow", "index": 0, "ids": [2], "power": 99.0},  # counted from the study already
             {"source": "environment", "kind": "radiation", "index": None, "ids": [], "power": float("nan")}, "junk"]
    hb = summarise(mesh, study, fields, meta={"heat_balance": {"by_condition": films}})["heat_balance"]  # ... the engine does
    assert hb["imbalance"] < 1e-6 and abs(hb["residual"]) < 1e-5
    added = [r for r in hb["conditions"] if r.get("source") == "environment"]
    assert added == [{"condition": None, "kind": "convection", "source": "environment", "faces": [1, 3], "heat_in": 12.0}]
    for meta in ({"heat_balance": None}, {"heat_balance": {"by_condition": "text"}}, {"heat_balance": {"by_condition": [None]}}):
        assert summarise(mesh, study, fields, meta=meta)["heat_balance"]["residual"] == pytest.approx(-12.0, rel=1e-6)


def test_numbers_that_only_the_run_knows_are_in_the_summary():
    """They were in the stored file and in no answer."""
    mesh = bar()
    stored = {"heat_by_convection": 7.5, "heat_by_radiation": 2.5, "heat_by_own_conditions": {"convection": 1.5, "radiation": 0.0}}
    result = dataclasses.replace(static_result(mesh)[0], summary=stored)
    out = query.result_summary(result, mesh)
    assert out["heat_by_convection"] == {"value": 7.5, "unit": "W"} and out["heat_by_radiation"] == {"value": 2.5, "unit": "W"}
    assert out["heat_by_own_conditions"] == {"value": {"convection": 1.5, "radiation": 0.0}, "unit": "W"}
    peak = {"max_von_mises_over_time": 3e8, "max_von_mises_time": 2e-5, "max_von_mises_stored_times": 21, "time_steps": 1400}
    out = query.result_summary(dataclasses.replace(result, summary=peak), mesh)
    assert out["max_von_mises_over_time"] == {"value": 3e8, "unit": "Pa", "time": 2e-5, "stored_times": 21, "time_steps": 1400} and "heat_by_convection" not in out
    assert "max_von_mises_all_steps" not in out  # a run stored before the stress was followed at every step
    every = peak | {"max_von_mises_all_steps": 3.6e8, "max_von_mises_all_steps_time": 1.7e-5, "max_von_mises_all_steps_element": 12,
                    "max_von_mises_points_stored": 2.9e8}
    out = query.result_summary(dataclasses.replace(result, summary=every), mesh)
    # a run stored before the last record and the largest miss of one element were written down: those three are not defined
    assert out["max_von_mises_all_steps"] == {"value": 3.6e8, "unit": "Pa", "time": 1.7e-5, "until": None, "element": 12, "at_stored_times": 2.9e8,
                                              "missed_most": None, "missed_most_element": None, "time_steps": 1400}
    every |= {"max_von_mises_all_steps_until": 2e-5, "max_von_mises_missed": 8e7, "max_von_mises_missed_element": 40}
    out = query.result_summary(dataclasses.replace(result, summary=every), mesh)
    assert out["max_von_mises_all_steps"] == {"value": 3.6e8, "unit": "Pa", "time": 1.7e-5, "until": 2e-5, "element": 12, "at_stored_times": 2.9e8,
                                              "missed_most": 8e7, "missed_most_element": 40, "time_steps": 1400}
    assert out["max_von_mises_over_time"]["value"] == 3e8
    assert query.run_numbers({}) == {} and json.dumps(out, allow_nan=False)


def test_every_summary_with_a_peak_stress_says_where_it_was_read():
    """A static result has nodal stress only, and its summary said nothing about it."""
    mesh = bar()
    result = static_result(mesh)[0]
    out = query.result_summary(result, mesh)
    assert "peak_stress_source" not in (result.summary or {})
    assert out["peak_stress_source"] == "nodes" and out["von_mises_max"]["source"] == "nodes"
    at_points = query.result_summary(dataclasses.replace(result, summary={"peak_stress_source": "integration_points"}), mesh)
    assert at_points["peak_stress_source"] == at_points["von_mises_max"]["source"] == "integration_points"  # the engine's word stands
    thermal = summarise(mesh, heat_study(), {"temperature": np.full(mesh.n_nodes, 300.0)})
    assert "von_mises_max" not in thermal and "peak_stress_source" not in thermal  # no stress: nothing to name a source of


def test_the_wall_force_of_an_explicit_run_keeps_its_single_record_and_its_window():
    """The value is an average over a window: the summary says over how long, and what the largest single record was."""
    wall = {"value": 17842.5, "peak": 22683.6, "time": 1.744e-5, "wall": "floor", "window": 1.92e-6, "text": "Rigid wall 'floor' carried ..."}
    assert query.run_numbers({"wall_force_max": wall})["wall_force_max"] == {**wall, "unit": "N"}
    # a result stored before the fourth round has neither: they are None and not made up
    old = {"value": 22683.6, "time": 1.088e-5, "wall": "floor", "text": "Rigid wall 'floor' carried 22,680 N at most, ..."}
    assert query.run_numbers({"wall_force_max": old})["wall_force_max"] == {**old, "unit": "N", "peak": None, "window": None}
