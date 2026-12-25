"""``run_ccx_study`` against the results contract, the result store, its options and the nonlinear study types.

Also the additive changes in ``fea.ccx.steps_linear`` and ``fea.ccx.bc`` (buckling accuracy, amplitudes,
the derived temperature table). Helpers come from ``test_solve_linear``.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from test_solve_linear import (
    ALPHA,
    BAR,
    NU,
    SLIDE,
    STEEL,
    THREADS,
    TOL_DAT,
    TOL_FRD,
    TOL_JSON,
    B,
    E,
    H,
    L,
    assert_close,
    check,
    faces,
    run_dir,
    solve,
    study,
)
from test_steps_nonlinear_helpers import two_blocks

import fea.ccx
import fea.ccx.solve as solve_module
from fea.ccx import _reactions as rx
from fea.ccx import names, run_ccx_study
from fea.ccx.bc import (
    Cards,
    initial_temperature_cards,
    load_cards,
    support_cards,
    temperature_history_cards,
    thermal_cards,
)
from fea.ccx.dat import read_dat
from fea.ccx.frd import CCX_FIELDS, CONTACT_FIELDS
from fea.ccx.model import write_deck
from fea.ccx.runner import run_ccx
from fea.ccx.steps_linear import buckle_accuracy, build_steps, ignored_amplitudes
from fea.core.config import settings
from fea.core.errors import InputError, MeshError, NotSupportedError
from fea.core.geometry import FacesById, FacesByName
from fea.core.materials import Material
from fea.core.results import Assumption, Check, Provenance, ResultSet
from fea.core.study import (
    Amplitude,
    Contact,
    Convection,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    HeatFluxLoad,
    InternalHeat,
    MaterialAssignment,
    PressureLoad,
    Radiation,
    SolverOptions,
    StudySpec,
    TemperatureChange,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import thermal
from fea.results.store import load_result, save_result

#: Shape of every field of the contract after its leading node or element count.
NODE_SHAPES = {"displacement": (3,), "velocity": (3,), "temperature": (), "stress": (6,), "strain": (6,), "reaction_force": (3,),
               "reaction_heat": (), "heat_flux": (3,), "plastic_strain": (), **dict.fromkeys(CCX_FIELDS, ())}
ELEM_SHAPES = {"stress_ip": (4, 6)}
PLASTIC = Material(name="perfectly_plastic", youngs_modulus=200e9, poisson_ratio=0.3, density=7850.0,
                   yield_strength=250e6)


def assert_contract(result: ResultSet, mesh, spec: StudySpec) -> None:
    """Everything the results contract fixes that does not depend on the physics."""
    assert isinstance(result, ResultSet) and result.study == spec.model_dump(mode="json")
    assert [s.index for s in result.steps] == list(range(len(result.steps))) and result.steps
    for step in result.steps:
        assert step.kind in ("static", "mode", "buckling_mode", "increment", "time", "thermal")
        assert isinstance(step.value, float) and math.isfinite(step.value) and step.label
        for name, arr in step.node_fields.items():
            assert arr.shape == (mesh.n_nodes, *NODE_SHAPES[name]), name
            assert arr.dtype == np.float64 and arr.flags.c_contiguous, name
            # a contact field has no value (NaN) away from the contact, and is never infinite
            assert not np.isinf(arr).any() if name in CONTACT_FIELDS.values() else np.isfinite(arr).all(), name
        for name, arr in step.elem_fields.items():
            assert arr.shape == (mesh.n_tets, *ELEM_SHAPES[name]), name
            assert arr.dtype == np.float64 and np.isfinite(arr).all(), name
        json.dumps(step.meta, allow_nan=False)
        assert set(step.meta["sources"]) == set(step.node_fields) | set(step.elem_fields)
        assert set(step.meta["sources"].values()) <= {"json", "dat", "frd"}
    json.dumps(result.summary, allow_nan=False)
    assert result.summary["units"] == "SI" and result.summary["study_type"] == spec.type.value
    assert result.summary["n_steps"] == len(result.steps)
    assert all(isinstance(c, Check) for c in result.checks)
    assert all(isinstance(a, Assumption) for a in result.assumptions)
    p = result.provenance
    assert isinstance(p, Provenance) and p.precision == "fp64" and p.device == "cpu"
    assert (p.n_nodes, p.n_elements) == (mesh.n_nodes, mesh.n_tets)
    assert p.n_dof == (mesh.n_nodes if spec.type.value == "thermal" else 3 * mesh.n_nodes)
    assert {"check", "write", "solve", "read", "total"} <= set(p.timings)
    assert all(v >= 0.0 for v in p.timings.values())
    assert p.timings["total"] >= p.timings["write"] + p.timings["solve"] + p.timings["read"]
    assert datetime.fromisoformat(p.started) <= datetime.fromisoformat(p.finished)
    assert p.versions["calculix"].startswith("2.")
    assert any("extrapolation" in note for note in p.notes)
    json.dumps(p.model_dump(mode="json"), allow_nan=False)


# ============================================================================== the contract
@pytest.mark.ccx
def test_static_result_meets_the_contract():
    mesh = box_mesh((1.0, 0.1, 0.2), (6, 1, 2))
    spec = study("static", supports=[Fixed(faces=faces("x0"))],
                 loads=[PressureLoad(faces=faces("z1"), magnitude=2.0e4), Gravity()],
                 assumptions=["the bracket is welded to a rigid wall"])
    result = solve(spec, mesh, "contract_static")
    assert_contract(result, mesh, spec)
    step = result.steps[0]
    assert set(step.node_fields) == {"displacement", "stress", "strain", "reaction_force", "ccx_stress_error_percent"}
    assert set(step.elem_fields) == {"stress_ip"}
    p = result.provenance
    assert p.backend == "ccx-multisolver" and p.linear_solver.upper() == "MUMPS"
    extra = p.model_extra
    assert extra["threads"] == THREADS and extra["build"] == "multisolver" and extra["jobname"] == "job"
    assert extra["peak_memory_bytes"] > 0 and extra["frd_binary"] is False
    assert extra["field_sources"] == {"displacement": "json", "stress": "frd", "strain": "frd",
                                      "reaction_force": "json", "stress_ip": "dat", "ccx_stress_error_percent": "frd"}
    assert {"inp", "frd", "dat", "json", "log"} <= set(extra["files"])
    assert all(Path(path).is_file() for path in extra["files"].values())
    assert [c.name for c in result.checks[:2]] == ["ccx_run", "force_balance"]
    assert all(c.status == "pass" for c in result.checks if c.kind == "gate")
    summary = result.summary
    assert summary["completed"] is True
    assert {"max_displacement", "max_von_mises", "max_von_mises_ip", "reaction_total", "applied_total"} <= set(summary)
    assert summary["max_displacement"] == float(np.linalg.norm(step.node_fields["displacement"], axis=1).max())
    assert Assumption(text="the bracket is welded to a rigid wall", source="owner") in result.assumptions


def _typed_studies() -> dict[str, tuple[StudySpec, list[str], dict[str, set[str]]]]:
    fixed = [Fixed(faces=faces("x0"))]
    hot = [FixedTemperature(faces=faces("x0"), temperature=300.0),
           HeatFluxLoad(faces=faces("x1"), flux=2.0e3), InternalHeat(power=50.0)]
    structural = {"displacement", "stress", "strain", "reaction_force", "ccx_stress_error_percent"}
    return {
        "modal": (study("modal", supports=fixed, modal={"n_modes": 3}), ["mode"] * 3, {"mode": {"displacement"}}),
        "buckling": (study("buckling", supports=fixed, buckling={"n_modes": 2},
                           loads=[ForceLoad(faces=faces("x1"), vector=(-1.0e3, 0.0, 0.0))]),
                     ["static", "buckling_mode", "buckling_mode"],
                     {"static": structural, "buckling_mode": structural}),
        "thermal": (study("thermal", thermal=hot), ["thermal"],
                    {"thermal": {"temperature", "heat_flux", "reaction_heat"}}),
        "thermal_stress": (study("thermal_stress", supports=fixed, thermal=hot), ["thermal", "static"],
                           {"thermal": {"temperature", "heat_flux", "reaction_heat"},
                            "static": structural | {"temperature"}}),
    }


@pytest.mark.ccx
@pytest.mark.parametrize("kind", ["modal", "buckling", "thermal", "thermal_stress"])
def test_every_linear_type_meets_the_contract(kind):
    mesh = box_mesh((1.0, 0.05, 0.05), (8, 1, 1))
    spec, kinds, fields = _typed_studies()[kind]
    result = solve(spec, mesh, f"contract_{kind}")
    assert_contract(result, mesh, spec)
    assert [s.kind for s in result.steps] == kinds
    for step in result.steps:
        assert set(step.node_fields) == fields[step.kind], step.kind
        assert set(step.elem_fields) == ({"stress_ip"} if step.kind in ("static", "buckling_mode") else set())
        assert step.value > 0.0
    assert result.summary["completed"] is True
    assert all(c.status in ("pass", "info") for c in result.checks)


@pytest.mark.ccx
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_result_survives_the_store(workspace, dtype):
    """``save_result`` then ``load_result``: fields, step meta, checks with details, summary, provenance."""
    mesh = box_mesh((1.0, 0.05, 0.05), (8, 1, 1))
    for kind in ("modal", "thermal_stress"):
        spec, _, _ = _typed_studies()[kind]
        result = solve(spec, mesh, f"store_{kind}_{dtype}")
        result_id = save_result(workspace, result, mesh, result_id=f"res_{kind}", dtype=dtype)
        back = load_result(workspace, result_id)
        assert back.study == result.study and back.summary == result.summary
        assert [c.model_dump() for c in back.checks] == [c.model_dump() for c in result.checks]
        assert any(c.details for c in back.checks), "check details did not come back"
        assert back.assumptions == result.assumptions
        assert back.provenance.model_dump() == result.provenance.model_dump()
        assert len(back.steps) == len(result.steps)
        for got, want in zip(back.steps, result.steps, strict=True):
            assert (got.index, got.kind, got.value, got.label) == (want.index, want.kind, want.value, want.label)
            assert got.meta == want.meta and got.meta, "step meta did not come back"
            for a, b in ((got.node_fields, want.node_fields), (got.elem_fields, want.elem_fields)):
                assert set(a) == set(b)
                for name, arr in b.items():
                    np.testing.assert_array_equal(a[name], arr.astype(dtype))


# ================================================================================== options
@pytest.mark.ccx
@pytest.mark.parametrize("kind", ["static", "modal", "thermal"])
def test_binary_frd_gives_the_same_result(kind):
    """The binary .frd (chosen by node count for large models) forced on a small one, against ASCII."""
    mesh = box_mesh((1.0, 0.05, 0.05), (8, 1, 1))
    if kind == "static":
        base = study("static", supports=[Fixed(faces=faces("x0"))],
                     loads=[PressureLoad(faces=faces("y1"), magnitude=1.0e5), Gravity()])
    else:
        base = _typed_studies()[kind][0]
    # node printing off, so every nodal field of both runs comes from the .frd file
    off = {"ccx_node_print": False}
    ascii_run = solve(base.model_copy(update={"solver": SolverOptions(extra=off)}), mesh, f"frd_ascii_{kind}")
    binary = solve(base.model_copy(update={"solver": SolverOptions(extra={**off, "ccx_frd_binary": True})}), mesh,
                   f"frd_binary_{kind}")
    assert ascii_run.provenance.model_extra["frd_binary"] is False
    assert binary.provenance.model_extra["frd_binary"] is True
    assert any("binary" in note for note in binary.provenance.notes)
    assert len(binary.steps) == len(ascii_run.steps)
    for got, want in zip(binary.steps, ascii_run.steps, strict=True):
        assert (got.kind, got.label) == (want.kind, want.label)
        assert got.value == pytest.approx(want.value, rel=1e-9)
        assert set(got.node_fields) == set(want.node_fields)
        for name, arr in want.node_fields.items():
            if got.meta["sources"][name] == "frd":
                assert_close(got.node_fields[name], arr, TOL_FRD, scale=float(np.abs(arr).max()) or 1.0,
                             what=f"{kind} {name}: binary against ASCII .frd")


@pytest.mark.ccx
def test_output_switches():
    mesh = box_mesh(**BAR)
    base = study("static", supports=SLIDE, loads=[PressureLoad(faces=faces("x1"), magnitude=-2.0e6)])
    full = solve(base, mesh, "switch_full")
    switches = SolverOptions(extra={"ccx_ip_stress": False, "ccx_node_print": False})
    lean = solve(base.model_copy(update={"solver": switches}), mesh, "switch_lean")
    step = lean.steps[0]
    assert "stress_ip" not in step.elem_fields
    note = check(lean, "stress_ip_not_produced")
    assert note.kind == "note" and "ccx_ip_stress" in note.message
    assert not [c for c in full.checks if c.name == "stress_ip_not_produced"]
    assert step.meta["sources"]["displacement"] == "frd"
    assert_close(step.node_fields["displacement"], full.steps[0].node_fields["displacement"], TOL_FRD,
                 what="displacement from the .frd file against the JSON")
    # the reaction is still printed for the support nodes, so the balance keeps its 11 digits
    assert step.meta["sources"]["reaction_force"] == "json" and check(lean, "force_balance").value <= TOL_JSON
    assert "max_von_mises_ip" not in lean.summary and "max_von_mises" in lean.summary


@pytest.mark.ccx
def test_threads_progress_and_file_cleanup():
    mesh = box_mesh(**BAR)
    spec = study("static", supports=SLIDE, loads=[PressureLoad(faces=faces("x1"), magnitude=-2.0e6)],
                 solver={"threads": 2})
    seen: list[tuple[float | None, str]] = []
    folder = run_dir("threads_cleanup")
    result = run_ccx_study(mesh, spec, {1: STEEL}, workdir=folder, jobname="bar", keep_files=False,
                           progress=lambda fraction, message: seen.append((fraction, message)))
    assert result.provenance.model_extra["threads"] == 2  # from the study when the argument is not given
    assert result.provenance.model_extra["files"] == {}
    assert not folder.exists() or not list(folder.glob("bar.*"))
    fractions = [f for f, _ in seen if f is not None]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0 and fractions == sorted(fractions)
    assert check(result, "ccx_run").status == "pass"
    with pytest.raises(InputError) as err:
        run_ccx_study(mesh, spec, None, workdir=run_dir("threads_zero"), threads=0)
    assert err.value.code == "bad_threads"


@pytest.mark.ccx
def test_notes_for_what_is_ignored_or_one_sided():
    mesh = box_mesh(**BAR)
    mesh.meta["interfaces"] = [[BOX_FACES["x1"], 99]]  # as a multi-body mesh marks a face between two bodies
    spec = study("static", supports=SLIDE,
                 loads=[PressureLoad(faces=faces("x1"), magnitude=-2.0e6, amplitude="ramp")],
                 amplitudes=[Amplitude(name="ramp", points=[(0.0, 0.0), (1.0, 1.0)])],
                 thermal=[FixedTemperature(faces=faces("x0"), temperature=300.0)])
    result = solve(spec, mesh, "notes")
    for name, word in (("amplitudes_ignored", "ramp"), ("thermal_conditions_ignored", "ignored"),
                       ("load_on_interface_face", "own body")):
        note = check(result, name)
        assert note.kind == "note" and note.status == "info" and word in note.message, name
    # the full value was applied
    assert_close(result.steps[0].node_fields["reaction_force"].sum(axis=0), [-2.0e6 * B * H, 0.0, 0.0], TOL_JSON,
                 what="full load although an amplitude is named")


@pytest.mark.ccx
def test_buckling_under_a_load_that_does_not_compress_is_flagged():
    mesh = box_mesh((0.04, 0.04, 1.0), (1, 1, 6))
    spec = study("buckling", supports=[Fixed(faces=faces("z0"))], buckling={"n_modes": 1},
                 loads=[ForceLoad(faces=faces("z1"), vector=(0.0, 0.0, 1.0e4))])  # pulls
    result = solve(spec, mesh, "buckling_tension")
    warning = check(result, "buckling_factor_plausible")
    assert warning.status == "warn" and warning.value > warning.limit


# ================================================================ refused before anything is written
def _refused(spec, mesh, name: str, error, code: str, **kw):
    folder = run_dir(name)
    with pytest.raises(error) as err:
        run_ccx_study(mesh, spec, kw.pop("materials", None), workdir=folder, threads=THREADS, **kw)
    assert err.value.code == code, err.value
    assert not folder.exists(), "the work folder was created although the study was refused"
    return err.value


@pytest.mark.ccx
def test_bad_input_is_refused_before_anything_is_written():
    mesh = box_mesh(**BAR)
    pull = [PressureLoad(faces=faces("x1"), magnitude=-1.0e6)]
    by_name = study("static", supports=[Fixed(faces=FacesByName(names=["left"]))], loads=pull)
    _refused(by_name, mesh, "refused_selector", InputError, "study_not_resolved")
    no_face = study("static", supports=[Fixed(faces={"by": "id", "ids": [42]})], loads=pull)
    assert "42" in _refused(no_face, mesh, "refused_face", InputError, "unknown_face").message
    floating = study("static", supports=[Displacement(faces=faces("x0"), ux=0.0)], loads=pull)
    _refused(floating, mesh, "refused_unconstrained", InputError, "unconstrained")
    cold = Material(name="no_conductivity", youngs_modulus=1e9, poisson_ratio=0.3, density=1000.0)
    heat = [FixedTemperature(faces=faces("x0"), temperature=300.0)]
    _refused(study("thermal", thermal=heat, material=cold), mesh, "refused_property", InputError, "missing_property")
    no_expansion = study("static", supports=SLIDE, loads=[TemperatureChange(delta=10.0)], material=cold)
    _refused(no_expansion, mesh, "refused_expansion", InputError, "missing_property")
    flux_only = study("thermal", thermal=[HeatFluxLoad(faces=faces("x0"), flux=1.0e3)])
    _refused(flux_only, mesh, "refused_flux_only", InputError, "thermal_underconstrained")
    _refused(study("static", supports=SLIDE, loads=pull), mesh, "refused_build", InputError, "bad_build", build="gfortran")
    elsewhere = MaterialAssignment(bodies={"by": "id", "ids": [2]}, material=STEEL)  # the mesh has body 1 only
    unassigned = StudySpec(name="t", type="static", materials=[elsewhere], supports=SLIDE, loads=pull)
    _refused(unassigned, mesh, "refused_materials", InputError, "material_missing", materials={7: STEEL})
    inverted = box_mesh(**BAR)
    inverted.tets[3, [0, 1]] = inverted.tets[3, [1, 0]]
    _refused(study("static", supports=SLIDE, loads=pull), inverted, "refused_mesh", MeshError, "inverted_elements")


@pytest.mark.ccx
def test_study_types_without_a_calculix_path_say_what_is_missing():
    mesh = box_mesh(**BAR)
    heat = [FixedTemperature(faces=faces("x0"), temperature=300.0)]
    cooling = study("electronics_cooling", thermal=heat)
    _refused(cooling, mesh, "refused_cooling", NotSupportedError, "ccx_study_type_unsupported")


@pytest.mark.ccx
def test_transient_thermal_studies_that_cannot_run_are_refused_before_anything_is_written():
    """The transient thermal types run now; what they cannot do is said with the in-house codes where one exists."""
    mesh = box_mesh(**BAR)
    heat = [FixedTemperature(faces=faces("x0"), temperature=300.0)]
    on = {"transient": True}
    _refused(study("thermal", thermal=heat, thermal_options=on), mesh, "refused_no_time", InputError, "missing_transient")
    explicit = study("thermal", thermal=heat, thermal_options=on, transient={"duration": 10.0, "scheme": "explicit"})
    _refused(explicit, mesh, "refused_explicit_heat", NotSupportedError, "explicit_thermal")
    no_heat_capacity = Material(name="no_specific_heat", youngs_modulus=1e9, poisson_ratio=0.3, density=1000.0,
                                conductivity=10.0)
    stores_nothing = study("thermal", thermal=heat, thermal_options=on, transient={"duration": 10.0},
                           material=no_heat_capacity)
    _refused(stores_nothing, mesh, "refused_specific_heat", InputError, "missing_property")
    # CalculiX takes the initial temperature of a transient as the stress-free state (measured)
    offset = study("thermal_stress", supports=SLIDE, thermal=heat, transient={"duration": 10.0},
                   thermal_options={"transient": True, "initial_temperature": 320.0}, reference_temperature=293.15)
    err = _refused(offset, mesh, "refused_stress_free", NotSupportedError, "ccx_initial_not_stress_free")
    assert "320" in err.message and "293.15" in err.message and "reference_temperature" in err.hint


# ================================================== nonlinear static, quasi-static and dynamic studies
ROD = dict(size=(0.1, 0.01, 0.01), divisions=(4, 1, 1))
ROD_AREA = 1.0e-4


@pytest.mark.ccx
def test_nonlinear_static_with_large_deformation():
    """Increments up to load factor 1; the pressure follows the shrinking face, and the reaction with it."""
    mesh = box_mesh(**ROD)
    p = 1.0e8
    spec = study("nonlinear_static", supports=SLIDE, loads=[PressureLoad(faces=faces("x1"), magnitude=-p)])
    result = solve(spec, mesh, "nonlinear_static")
    assert_contract(result, mesh, spec)
    factors = [s.value for s in result.steps]
    assert all(s.kind == "increment" for s in result.steps) and len(factors) > 1
    assert factors == sorted(factors) and factors[-1] == 1.0
    assert result.summary["load_factors_reached"] == factors and result.summary["completed"] is True
    last = result.steps[-1]
    assert last.meta["converged"] is True and last.meta["time"] == 1.0 and last.meta["increments_total"] == len(factors)
    assert_close(last.elem_fields["stress_ip"][..., 0], np.full((mesh.n_tets, 4), p), 1e-5, what="true stress")
    nominal = p * ROD_AREA
    lost = 1.0 + float(last.node_fields["reaction_force"][:, 0].sum()) / nominal
    print(f"[measured] reaction is {lost:.3e} below the nominal load; 2 nu eps = {2 * NU * p / E:.3e}")
    assert lost == pytest.approx(2.0 * NU * p / E, rel=0.01)  # the loaded face has shrunk by 2 nu eps
    balance = check(result, "force_balance")
    assert balance.status == "pass" and balance.value < 1e-6
    for step in result.steps:  # the reaction follows the load factor
        assert float(step.node_fields["reaction_force"][:, 0].sum()) == pytest.approx(-step.value * nominal, rel=1e-3)


@pytest.mark.ccx
def test_nonlinear_static_of_a_linear_model_has_one_increment():
    mesh = box_mesh(**ROD)
    spec = study("nonlinear_static", supports=SLIDE, nonlinear={"large_deformation": False, "plasticity": False},
                 loads=[PressureLoad(faces=faces("x1"), magnitude=-1.0e8)])
    result = solve(spec, mesh, "nonlinear_static_linear")
    assert [(s.kind, s.value) for s in result.steps] == [("increment", 1.0)]
    assert_close(result.steps[0].node_fields["reaction_force"].sum(axis=0), [-1.0e8 * ROD_AREA, 0.0, 0.0], TOL_JSON,
                 what="reaction of the single increment")


@pytest.mark.ccx
@pytest.mark.parametrize("large", [False, True], ids=["linear", "large_deformation"])
def test_quasi_static_event_follows_its_amplitude(large):
    """One linear step per output time for a linear model, one step with time points otherwise."""
    mesh = box_mesh(**ROD)
    p = 1.0e8
    history = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.25)]
    spec = study("quasi_static", supports=SLIDE, amplitudes=[Amplitude(name="updown", points=history)],
                 nonlinear={"large_deformation": large, "plasticity": False},
                 transient={"duration": 2.0, "output_interval": 0.5},
                 loads=[PressureLoad(faces=faces("x1"), magnitude=-p, amplitude="updown")])
    result = solve(spec, mesh, f"quasi_static_{int(large)}")
    assert_contract(result, mesh, spec)
    times = [s.value for s in result.steps]
    assert all(s.kind == "time" for s in result.steps) and times == [0.5, 1.0, 1.5, 2.0]
    assert result.summary["times"] == times
    for step in result.steps:
        factor = float(np.interp(step.value, *zip(*history, strict=True)))
        total = step.node_fields["reaction_force"].sum(axis=0)
        assert total[0] == pytest.approx(-factor * p * ROD_AREA, rel=1e-3 if large else TOL_JSON)
        assert step.elem_fields["stress_ip"][..., 0].max() == pytest.approx(factor * p, rel=1e-5)
    assert check(result, "force_balance").status == "pass"


@pytest.mark.ccx
def test_dynamic_event_returns_time_steps():
    mesh = box_mesh(**ROD)
    spec = study("dynamic", supports=[Fixed(faces=faces("x0"))], transient={"duration": 1.0e-4, "output_interval": 2.0e-5},
                 nonlinear={"large_deformation": False, "plasticity": False},
                 loads=[PressureLoad(faces=faces("x1"), magnitude=-1.0e6)])
    result = solve(spec, mesh, "dynamic")
    assert_contract(result, mesh, spec)
    times = [s.value for s in result.steps]
    assert all(s.kind == "time" for s in result.steps)
    assert times == pytest.approx([2e-5, 4e-5, 6e-5, 8e-5, 1e-4], rel=1e-9)
    assert all(np.abs(s.node_fields["displacement"]).max() > 0.0 for s in result.steps)
    balance = check(result, "force_balance")  # with inertia this is no balance: reported, not judged
    assert balance.kind == "note" and "momentum" in balance.message
    assert check(result, "ccx_run").status == "pass"


@pytest.mark.ccx
def test_explicit_dynamic_event():
    """Explicit steps write nothing to the .sta file; results come every so many increments, near the interval."""
    mesh = box_mesh(**ROD)
    interval, duration = 2.0e-5, 1.0e-4
    spec = study("dynamic", supports=[Fixed(faces=faces("x0"))], nonlinear={"large_deformation": False, "plasticity": False},
                 transient={"duration": duration, "output_interval": interval, "scheme": "explicit"},
                 loads=[PressureLoad(faces=faces("x1"), magnitude=-1.0e6)])
    result = solve(spec, mesh, "dynamic_explicit")
    assert_contract(result, mesh, spec)
    times = [s.value for s in result.steps]
    print(f"[measured] explicit result times {times}, {result.provenance.model_extra['ccx_increments']} increments")
    assert all(s.kind == "time" for s in result.steps) and times[-1] == duration
    assert times == pytest.approx([interval * k for k in range(1, 6)], rel=1e-3)  # whole increments, not exact times
    extra = result.provenance.model_extra
    assert extra["ccx_increments"] > 100 and ".frd" in extra["ccx_increments_note"]
    assert check(result, "ccx_run").status == "pass" and check(result, "force_balance").kind == "note"
    assert all(np.abs(s.node_fields["displacement"]).max() > 0.0 for s in result.steps)


@pytest.mark.ccx
def test_frictionless_contact_between_two_blocks():
    """The upper block is held in z only by the contact: the study must run, and the load must pass through."""
    mesh = two_blocks()  # body 1 (faces 1-6) under body 2 (faces 7-12), meshes that do not match
    side, pressure = 0.02, 1.0e8
    spec = study("nonlinear_static", nonlinear={"large_deformation": False},
                 supports=[Frictionless(faces=FacesById(ids=[1, 7, 3, 9, 5]))],  # x0, y0 of both, z0 of the lower
                 loads=[PressureLoad(faces=FacesById(ids=[12]), magnitude=pressure)],
                 contacts=[Contact(kind="frictionless", faces_a=FacesById(ids=[6]), faces_b=FacesById(ids=[11]))])
    result = solve(spec, mesh, "contact_frictionless")
    assert_contract(result, mesh, spec)
    last = result.steps[-1]
    assert last.kind == "increment" and last.value == 1.0
    stress = last.elem_fields["stress_ip"]
    assert_close(stress[..., 2], np.full(stress.shape[:2], -pressure), 1e-5, what="uniform stress through the contact")
    assert np.abs(np.delete(stress, 2, axis=2)).max() <= 1e-5 * pressure
    bottom = mesh.face_nodes([5])
    assert_close(last.node_fields["reaction_force"][bottom].sum(axis=0), [0.0, 0.0, pressure * side * side], TOL_JSON,
                 scale=pressure * side * side, what="reaction under the lower block")
    balance = check(result, "force_balance")
    assert balance.status == "pass" and balance.value < TOL_JSON
    linear = spec.model_copy(update={"type": "static"})  # the linear steps take no contact
    with pytest.raises(NotSupportedError):
        run_ccx_study(mesh, linear, None, workdir=run_dir("contact_linear"), threads=THREADS)


@pytest.mark.ccx
def test_force_above_the_plastic_limit_returns_the_converged_increments():
    """CalculiX stops with "too many cutbacks" at the limit load: that is the answer, and it is not hidden."""
    mesh = box_mesh(**ROD)
    limit = PLASTIC.yield_strength * ROD_AREA
    spec = study("nonlinear_static", supports=SLIDE, material=PLASTIC,
                 loads=[ForceLoad(faces=faces("x1"), vector=(1.2 * limit, 0.0, 0.0))])
    folder = run_dir("over_the_limit")
    result = run_ccx_study(mesh, spec, None, workdir=folder, threads=THREADS)
    assert_contract(result, mesh, spec)
    run = check(result, "ccx_run")
    assert run.status == "fail" and run.kind == "gate" and "too many cutbacks" in run.message
    assert result.summary["completed"] is False and "too many cutbacks" in result.summary["stop_reason"]
    reached = result.summary["reached"]
    print(f"[measured] stopped at load factor {reached:.6f}; the limit load is at {1 / 1.2:.6f}")
    assert reached == pytest.approx(1.0 / 1.2, rel=2e-3) and reached <= 1.0 / 1.2 + 1e-6
    assert run.value == reached and run.limit == 1.0 and result.summary["reached_quantity"] == "load factor"
    factors = [s.value for s in result.steps]
    assert all(s.kind == "increment" and s.meta["converged"] for s in result.steps)
    assert factors == sorted(factors) and factors[-1] == pytest.approx(reached, rel=1e-6)
    # the block CalculiX writes at the stop is not a converged state and is left out
    assert run.details["unconverged_results_dropped"] == 1
    assert len(result.steps) == run.details["converged_increments"]
    last = result.steps[-1]
    assert last.elem_fields["stress_ip"][..., 0].max() <= PLASTIC.yield_strength * (1.0 + 1e-6)
    assert float(last.node_fields["reaction_force"][:, 0].sum()) == pytest.approx(-reached * 1.2 * limit, rel=1e-4)
    assert any("stopped early" in note for note in result.provenance.notes)
    assert (folder / "job.inp").is_file() and (folder / "job.log").is_file()


# =================================================== additive changes in steps_linear and bc (text)
def test_buckling_accuracy_comes_from_the_study():
    mesh = box_mesh((0.04, 0.04, 1.0), (1, 1, 4))
    column = dict(supports=[Fixed(faces=faces("z0"))], loads=[ForceLoad(faces=faces("z1"), vector=(0.0, 0.0, -1.0))])
    default = study("buckling", **column)
    assert buckle_accuracy(default) == 1e-6 and "*BUCKLE\n3, 1e-06\n" in build_steps(default, mesh, {1: STEEL})
    asked = study("buckling", buckling={"n_modes": 2, "accuracy": 1e-4}, **column)
    assert buckle_accuracy(asked) == 1e-4 and "*BUCKLE\n2, 0.0001\n" in build_steps(asked, mesh, {1: STEEL})
    extra = study("buckling", buckling={"accuracy": 1e-4}, solver={"extra": {"ccx_buckle_accuracy": 1e-3}}, **column)
    assert buckle_accuracy(extra) == 1e-3  # the older switch still wins
    for bad in ("tight", 0.0, -1e-6, float("nan")):
        with pytest.raises(InputError) as err:
            buckle_accuracy(study("buckling", solver={"extra": {"ccx_buckle_accuracy": bad}}, **column))
        assert err.value.code == "bad_buckle_accuracy"


def test_amplitudes_in_linear_steps_are_named_not_dropped_silently(caplog):
    mesh = box_mesh(**BAR)
    spec = study("static", supports=[*SLIDE, Displacement(faces=faces("x1"), ux=1e-4, amplitude="b")],
                 loads=[Gravity(amplitude="a")], thermal=[InternalHeat(power=1.0, amplitude="c")],
                 amplitudes=[Amplitude(name=n, points=[(0.0, 0.0), (1.0, 1.0)]) for n in "abc"])
    assert ignored_amplitudes(spec) == ["a", "b", "c"]
    assert ignored_amplitudes(study("static", supports=SLIDE, loads=[Gravity()])) == []
    with caplog.at_level("WARNING", logger="fea.ccx.steps_linear"):
        text = build_steps(spec, mesh, {1: STEEL})
    assert "AMPLITUDE" not in text
    assert any("a, b, c" in record.getMessage() for record in caplog.records)


def test_thermal_cards_pass_an_amplitude_through_for_transient_steps():
    mesh = box_mesh(**BAR)
    flux = HeatFluxLoad(faces=faces("x0"), flux=1.0e3, amplitude="ramp")
    assert thermal_cards(flux, mesh).step == "*DFLUX\nSF1, S, 1000.0\n"  # steady: the full value
    assert thermal_cards(flux, mesh, amplitudes={"ramp": "AMP1"}).step == "*DFLUX, AMPLITUDE=AMP1\nSF1, S, 1000.0\n"
    assert thermal_cards(flux, mesh, amplitude="A9", amplitudes={"ramp": "AMP1"}).step.startswith("*DFLUX, AMPLITUDE=A9\n")
    heat = InternalHeat(power=80.0, amplitude="ramp")
    assert thermal_cards(heat, mesh, amplitudes={"ramp": "AMP1"}).step.startswith("*DFLUX, AMPLITUDE=AMP1\n")
    with pytest.raises(InputError) as err:
        thermal_cards(flux, mesh, amplitudes={"other": "AMP1"})
    assert err.value.code == "unknown_amplitude"
    plain = HeatFluxLoad(faces=faces("x0"), flux=1.0e3)
    assert "AMPLITUDE" not in thermal_cards(plain, mesh, amplitudes={"ramp": "AMP1"}).step


def test_temperature_change_with_a_history_gets_a_derived_table():
    mesh = box_mesh(**BAR)
    t_ref, delta = 293.15, 100.0
    history = [(0.0, 0.0), (1.0, 0.5), (2.0, 1.0), (3.0, -0.2), (4.0, 0.0)]
    table = temperature_history_cards("TH1", history, reference_temperature=t_ref, delta=delta)
    lines = table.splitlines()
    assert lines[0] == "*AMPLITUDE, NAME=TH1" and len(lines) == 3  # three pairs on a line
    assert [len(line.split(",")) for line in lines[1:]] == [6, 4]
    numbers = [float(x) for line in lines[1:] for x in line.split(",")]
    assert numbers[0::2] == [t for t, _ in history]
    expect = [(t_ref + delta * f) / (t_ref + delta) for _, f in history]
    assert numbers[1::2] == pytest.approx(expect, rel=1e-15)
    assert all(len(x.strip()) <= 20 for line in lines[1:] for x in line.split(","))
    assert temperature_history_cards("T", history, reference_temperature=t_ref, delta=delta,
                                     total_time=True).startswith("*AMPLITUDE, NAME=T, TIME=TOTAL TIME\n")
    load = TemperatureChange(delta=delta)
    cards = load_cards(load, mesh, reference_temperature=t_ref, amplitude="TH1", history=history)
    assert cards.model == f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, {t_ref}\n" + table
    assert cards.step == f"*TEMPERATURE, AMPLITUDE=TH1\nNALL, {t_ref + delta}\n"
    # an amplitude without the history would scale the temperature itself: refused
    with pytest.raises(InputError) as err:
        load_cards(load, mesh, reference_temperature=t_ref, amplitude="TAMP1")
    assert err.value.code == "temperature_history_missing"
    assert load_cards(load, mesh, reference_temperature=t_ref).step == f"*TEMPERATURE\nNALL, {t_ref + delta}\n"
    # awkward numbers still fit a deck line of 132 characters
    odd = [(k / 7.0, 1.0 / (3.0 + k)) for k in range(7)]
    for line in temperature_history_cards("T", odd, reference_temperature=1000.0 / 3.0, delta=100.0 / 7.0).splitlines():
        assert len(line) <= 132, line
    with pytest.raises(InputError) as err:
        load_cards(load, mesh, reference_temperature=t_ref, history=history)
    assert err.value.code == "amplitude_name_missing"
    with pytest.raises(InputError) as err:
        load_cards(TemperatureChange(delta=-t_ref), mesh, reference_temperature=t_ref, amplitude="T", history=history)
    assert err.value.code == "bad_temperature"
    with pytest.raises(InputError) as err:
        temperature_history_cards("T", [(1.0, 0.0), (1.0, 1.0)], reference_temperature=t_ref, delta=delta)
    assert err.value.code == "amplitude_order"
    # other loads take the amplitude name as it is and ignore the history
    pressure = load_cards(PressureLoad(faces=faces("x1"), magnitude=5.0), mesh, amplitude="A1", history=history)
    assert pressure.model == "" and pressure.step == "*DSLOAD, AMPLITUDE=A1\nSF2, P, 5.0\n"


@pytest.mark.ccx
@pytest.mark.parametrize("derived", [True, False], ids=["derived_table", "plain_table"])
def test_temperature_history_in_calculix(derived):
    """Half of a 100 K change must give half the free expansion. The plain table does not (measured on 2.24)."""
    mesh = box_mesh(**BAR)
    t_ref, delta = 293.15, 100.0
    load = TemperatureChange(delta=delta)
    spec = study("static", supports=SLIDE, loads=[load], reference_temperature=t_ref)
    supports = support_cards(spec.supports, mesh)
    if derived:
        cards = load_cards(load, mesh, reference_temperature=t_ref, amplitude="TH1", history=[(0.0, 0.0), (1.0, 0.5)])
        model, strain = cards.model, 0.5 * ALPHA * delta  # +6.0e-4
    else:  # the card load_cards refuses to write: the study's own table on *TEMPERATURE
        plain = load_cards(load, mesh, reference_temperature=t_ref)
        cards = Cards(model=plain.model, step=plain.step.replace("*TEMPERATURE\n", "*TEMPERATURE, AMPLITUDE=TH1\n"))
        model = cards.model + "*AMPLITUDE, NAME=TH1\n0., 0., 1., 0.5\n"
        strain = ALPHA * (0.5 * (t_ref + delta) - t_ref)  # -1.16e-3: CalculiX scales the temperature itself
    text = (supports.model + model + "*STEP\n*STATIC\n" + supports.step + cards.step
            + f"*NODE PRINT, NSET={names.ALL_NODES}\nU\n*END STEP\n")
    folder = run_dir(f"temperature_history_{int(derived)}")
    folder.mkdir(parents=True)
    write_deck(folder / "job.inp", mesh, spec, {1: STEEL}, text)
    run = run_ccx(folder, "job", threads=THREADS)
    table = read_dat(run.outputs["dat"]).find("displacements", set_name=names.ALL_NODES)[-1]
    u = np.zeros((mesh.n_nodes, 3))
    u[table.ids[:, 0] - 1] = table.values
    far = int(np.argmax(mesh.nodes[:, 0]))
    print(f"[measured] {'derived' if derived else 'plain'} table: strain {u[far, 0] / L:.6e}")
    assert_close(u, strain * mesh.nodes, TOL_DAT, what="free expansion at half the change (.dat)")


# ======================================================================= a transient heat step
T_START, DT, DURATION = 300.0, 2.0, 10.0


def _transient_study() -> StudySpec:
    return study("thermal", thermal_options={"transient": True, "initial_temperature": T_START},
                 transient={"duration": DURATION, "initial_increment": DT},
                 thermal=[FixedTemperature(faces=faces("x0"), temperature=350.0),
                          HeatFluxLoad(faces=faces("y0"), flux=5.0e3), InternalHeat(power=200.0),
                          Convection(faces=faces("z0"), coefficient=40.0, ambient_temperature=290.0),
                          Radiation(faces=faces("z1"), emissivity=0.8, ambient_temperature=280.0)])


def _transient_text(spec: StudySpec, mesh, every: int = 1) -> str:
    """A handwritten ``*HEAT TRANSFER`` transient with fixed increments that can skip results (the writer cannot)."""
    cards = [thermal_cards(c, mesh) for c in spec.thermal]
    frequency = f", FREQUENCY={every}" if every > 1 else ""
    return ("".join(c.model for c in cards) + initial_temperature_cards(spec.thermal_options.initial_temperature)
            + f"*STEP, INC=200\n*HEAT TRANSFER, DIRECT\n{DT}, {DURATION}\n" + "".join(c.step for c in cards)
            + f"*NODE FILE{frequency}\nNT, RFL\n*EL FILE{frequency}\nHFL\n*END STEP\n")


def _inhouse_reaction(mesh, spec: StudySpec, temperature: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Heat the fixed temperature puts in over one backward-Euler increment, with CalculiX's integration rules."""
    system = thermal.assemble_thermal(mesh, spec, {1: STEEL}, surface_degree=thermal.CCX_SURFACE_RULE_DEGREE)
    capacity = thermal.assemble_capacity(mesh, {1: STEEL}, rule_points=rx.CCX_CAPACITY_RULE_POINTS)
    return thermal.reaction_heat(system, temperature, capacity=capacity, rate=(temperature - before) / DT)


@pytest.mark.ccx
def test_transient_heat_step_gets_the_stored_heat_back():
    """CalculiX's nodal heat leaves out C dT/dt; the reaction heat must hold it (in-house backward Euler)."""
    mesh = box_mesh((0.5, 0.2, 0.1), (6, 2, 1))
    spec = _transient_study()
    result = solve(spec, mesh, "transient_heat")
    assert_contract(result, mesh, spec)
    assert [(s.kind, s.value) for s in result.steps] == [("time", t) for t in (2.0, 4.0, 6.0, 8.0, 10.0)]
    assert result.summary["times"] == [2.0, 4.0, 6.0, 8.0, 10.0]
    held = rx.fixed_temperature_nodes(mesh, spec)
    before = np.full(mesh.n_nodes, T_START)  # the first increment starts from the deck's initial temperature
    for step in result.steps:
        temperature, q = step.node_fields["temperature"], step.node_fields["reaction_heat"]
        exact = _inhouse_reaction(mesh, spec, temperature, before)
        assert (np.delete(q, held) == 0.0).all()
        assert_close(q, exact, TOL_DAT, what=f"reaction heat at {step.value:g} s against the in-house backward Euler")
        left_out = float(rx.stored_heat(mesh, {1: STEEL}, (temperature - before) / DT)[held].sum())
        assert left_out > 0.1 * q.sum(), "the case must store heat at the held nodes to prove the correction"
        before = temperature
    print(f"[measured] last result: {q.sum():.3f} W put in, of which {left_out:.3f} W is stored at the held nodes")
    balance = check(result, "heat_balance")
    assert balance.status == "pass" and balance.limit == solve_module.TRANSIENT_HEAT_BALANCE_LIMIT
    assert balance.value < TOL_DAT and balance.details["transient"] is True and "stored" in balance.message
    summary = result.summary
    assert set(summary["applied_heat"]) == {"flux", "internal", "film", "radiation"}
    assert summary["reaction_heat_total"] + summary["applied_heat_total"] == pytest.approx(
        summary["stored_heat_total"], rel=1e-6)
    assert not [c for c in result.checks if c.name == "reaction_heat_not_produced"]


@pytest.mark.ccx
def test_transient_heat_without_the_increment_before_has_no_reaction_heat(monkeypatch):
    """Results every second increment: the rate of change is known only where the increment before was written."""
    mesh = box_mesh((0.5, 0.2, 0.1), (6, 2, 1))
    spec = _transient_study()
    monkeypatch.setattr(solve_module, "_step_text", lambda study_, mesh_, table, temperatures=None: _transient_text(study_, mesh_, 2))
    result = solve(spec, mesh, "transient_heat_every_2")
    assert [s.value for s in result.steps] == [4.0, 8.0, 10.0]  # increments 2, 4 and the last one, 5
    first, second, last = result.steps
    assert "reaction_heat" not in first.node_fields and "reaction_heat" not in second.node_fields
    note = check(result, "reaction_heat_not_produced")
    assert note.kind == "note" and note.details["results"] == 2
    exact = _inhouse_reaction(mesh, spec, last.node_fields["temperature"], second.node_fields["temperature"])
    assert_close(last.node_fields["reaction_heat"], exact, TOL_DAT, what="reaction heat of the last increment")
    assert check(result, "heat_balance").status == "pass"


@pytest.mark.ccx
def test_a_run_without_an_increment_count(monkeypatch):
    """The runner reports None when it cannot count increments (an explicit run without results on file)."""
    real_run = solve_module.run_ccx

    def run_without_count(job_dir, jobname, **kw):
        run = real_run(job_dir, jobname, **kw)
        run.increments, run.increments_note = None, "no result in the .frd file to count from"
        return run

    monkeypatch.setattr(solve_module, "run_ccx", run_without_count)
    mesh = box_mesh(**ROD)
    spec = study("nonlinear_static", supports=SLIDE, loads=[PressureLoad(faces=faces("x1"), magnitude=-1.0e8)])
    result = solve(spec, mesh, "no_increment_count")
    extra = result.provenance.model_extra
    assert extra["ccx_increments"] is None and "count" in extra["ccx_increments_note"]
    assert "increments_total" not in result.steps[-1].meta and result.steps[-1].value == 1.0


# ============================================================================ package surface
def test_package_surface_is_lazy():
    assert fea.ccx.__all__ == ["build_steps", "ip_stress", "read_ccx_json", "read_dat", "read_frd", "run_ccx",
                               "run_ccx_study", "to_result_steps", "write_deck"]
    for name in fea.ccx.__all__:
        assert callable(getattr(fea.ccx, name)) and name in dir(fea.ccx)
    assert fea.ccx.run_ccx_study is run_ccx_study and fea.ccx.build_steps is build_steps
    with pytest.raises(AttributeError):
        fea.ccx.no_such_name  # noqa: B018
    code = "import sys, fea.ccx; assert 'numpy' not in sys.modules and 'fea.ccx.solve' not in sys.modules"
    done = subprocess.run([sys.executable, "-c", code], cwd=settings().root / "src", capture_output=True, text=True,
                          timeout=120, check=False)
    assert done.returncode == 0, done.stderr
