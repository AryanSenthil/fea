"""The study adapter of the explicit engine: what it refuses, how it maps a study, its checks and the form of its result."""

import dataclasses
import json
import threading

import numpy as np
import pytest
from explicit_cases import dofs, material, quarter_cylinder, rotation

from fea.core.errors import InputError, JobCancelled, NotSupportedError, SolverError
from fea.core.geometry import BodiesAll, BodiesById, FacesById
from fea.core.mesh import Mesh
from fea.core.results import FIELD_UNITS, ResultSet
from fea.core.study import (
    Amplitude,
    Contact,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    MaterialAssignment,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TemperatureFromResult,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import (
    ENERGY_KEYS,
    ExplicitOptions,
    NodalLoad,
    PrescribedMotion,
    lumped_mass,
    run_explicit,
    run_explicit_study,
    supported,
)
from fea.explicit import study as adapter
from fea.explicit.study_plan import EXTRA_DEFAULTS, _history, option_names, plan_study
from fea.fem.loads import amplitude_factor, force_vector, pressure_vector

pytestmark = pytest.mark.gpu

X0, X1, Y0, Y1, Z0, Z1 = (BOX_FACES[name] for name in ("x0", "x1", "y0", "y1", "z0", "z1"))
STEEL = material(name="steel without Poisson", nu=0.0)
SOFT_STEEL = material(name="mild steel", yield_strength=250e6)
NODE_FIELDS = {"displacement": 3, "velocity": 3, "acceleration": 3, "stress": 6, "plastic_strain": None, "reaction_force": 3}

#: The bar of the closed-form checks: length, side, divisions along, pressure of the step load.
BAR_LENGTH, BAR_SIDE, BAR_DIVISIONS, BAR_PRESSURE = 1.0, 0.05, 40, 1.0e6
#: Arrival of the half height of the wave front at mid-length against L / (2 c) (measured: 1.8 % late).
ARRIVAL_TOL = 0.03
#: Velocity p / (rho c) and stress -p behind the front (measured: 0.08 % off), and the force -2 p A on the held end (0.09 %).
PLATEAU_TOL = 0.01
REACTION_TOL = 0.01


def assigned(mat, body=1):
    return MaterialAssignment(bodies=BodiesById(ids=[body]), material=mat)


def faces(*ids):
    return FacesById(ids=list(ids))


def block(divisions=(2, 1, 1)):
    return box_mesh((0.1, 0.05, 0.05), divisions)


def event(kind="dynamic", *, duration=1.0e-4, mat=STEEL, large=False, plastic=False, extra=None, solver=None, **fields) -> StudySpec:
    """A resolved study of one body; ``fields`` go to ``TransientOptions`` when it has them, else to the study."""
    timing = {key: fields.pop(key) for key in ("output_interval", "rayleigh_alpha", "rayleigh_beta", "scheme") if key in fields}
    transient = fields.pop("transient", TransientOptions(duration=duration, **{"scheme": "explicit", **timing}))
    return StudySpec(
        name="event", type=kind, materials=fields.pop("materials", [assigned(mat)]), transient=transient,
        nonlinear=NonlinearOptions(large_deformation=large, plasticity=plastic),
        solver=SolverOptions(extra=extra or {}, **(solver or {})), **fields)


def two_boxes(gap=0.01, joined=False) -> Mesh:
    """Two cubes of 20 mm side by side along x, bodies 1 and 2, faces 1..6 and 7..12; ``joined`` merges the nodes that coincide."""
    a = box_mesh((0.02, 0.02, 0.02), (2, 2, 2))
    b = box_mesh((0.02, 0.02, 0.02), (2, 2, 2), origin=(0.02 + gap, 0.0, 0.0), body=2)
    nodes = np.vstack([a.nodes, b.nodes])
    number = np.arange(len(nodes))
    if joined:
        _, first, number = np.unique(np.round(nodes * 1e9).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        nodes, number = nodes[first], number.reshape(-1)
    mesh = Mesh(
        nodes=nodes, tets=number[np.vstack([a.tets, b.tets + a.n_nodes])].astype(np.int32),
        tet_body=np.concatenate([a.tet_body, b.tet_body]), tris=number[np.vstack([a.tris, b.tris + a.n_nodes])].astype(np.int32),
        tri_face=np.concatenate([a.tri_face, b.tri_face + 6]), tri_tet=np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]),
        tri_local=np.concatenate([a.tri_local, b.tri_local]))
    mesh.validate()
    return mesh


def check(result: ResultSet, name: str):
    return next(c for c in result.checks if c.name == name)


# ------------------------------------------------------------------------------------------ refusals
PUSH = PressureLoad(faces=faces(X1), magnitude=1.0e5)
#: name -> (the study, the code of the refusal, words of the reason, the error ``run_explicit_study`` raises)
REFUSED = {
    "a static study": (lambda: event("static"), "study_type_not_supported", "static study", NotSupportedError),
    "implicit time integration": (lambda: event(scheme="implicit"), "implicit_scheme", "integrates explicitly", NotSupportedError),
    "stiffness damping": (lambda: event(rayleigh_beta=1e-7), "stiffness_damping_not_supported", "rayleigh_beta", NotSupportedError),
    "the CalculiX backend": (lambda: event(solver={"backend": "ccx"}), "backend_not_supported", "CalculiX", NotSupportedError),
    "another integration rule": (lambda: event(solver={"integration": "full"}), "integration_not_supported", "'full'", NotSupportedError),
    "an unknown option": (lambda: event(extra={"explicit_mass_scalling_dt": 1e-7}), "bad_option", "unknown option", InputError),
    "a bad option value": (lambda: event(extra={"explicit_dt_safety": 2.0}), "bad_option", "at most 1", InputError),
    "a start velocity in a slow event": (lambda: event("quasi_static", extra={"explicit_initial_velocity": [1.0, 0.0, 0.0]}),
                                         "initial_velocity_in_quasi_static", "no initial velocity", InputError),
    "a pressure asked to follow without large deformation": (lambda: event(loads=[PUSH], extra={"explicit_pressure": "follower"}),
                                                             "follower_pressure_not_supported", "large deformation is off", NotSupportedError),
    "the same by the field of the study": (lambda: event(loads=[PUSH]).model_copy(update={"nonlinear": NonlinearOptions(large_deformation=False, pressure="follower")}),
                                           "follower_pressure_not_supported", "nonlinear.pressure = 'follower'", NotSupportedError),
    "temperatures of a stored result": (lambda: event(loads=[TemperatureFromResult(result_id="heat", bodies=BodiesById(ids=[1]))]), "stored_temperature_not_supported",
                                        "is not handed stored results", NotSupportedError),
    "heat conditions": (lambda: event(thermal=[FixedTemperature(faces=faces(X0), temperature=300.0)]), "thermal_not_supported", "heat conditions",
                        NotSupportedError),
    "temperatures of another result": (lambda: event(temperature_from="some_result"), "thermal_not_supported", "temperature_from", NotSupportedError),
    "a displacement of nothing": (lambda: event(supports=[Displacement(faces=faces(X0))]), "empty_support", "no component", InputError),
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_study_the_engine_cannot_run_is_refused_with_the_reason(name):
    build, code, words, error = REFUSED[name]
    study = build()
    ok, reason = supported(study)
    assert not ok and words in reason
    assert [p.code for p in plan_study(study).problems] == [code]
    with pytest.raises(error) as info:
        run_explicit_study(block(), study, {1: STEEL})
    assert info.value.code == code and words in info.value.message


def test_supported_accepts_what_the_engine_runs():
    for study in (
        event(),
        event("quasi_static", supports=[Fixed(faces=faces(X0)), Displacement(faces=faces(X1), ux=1e-5)]),
        event(large=True, plastic=True, mat=SOFT_STEEL, rayleigh_alpha=50.0, loads=[Gravity(), ForceLoad(faces=faces(X1), vector=(1.0, 0.0, 0.0))]),
        event(large=True, loads=[PUSH]),  # with large deformation a pressure follows the surface
        event(large=True, loads=[PUSH], extra={"explicit_pressure": "follower"}),
        event(large=True, loads=[PUSH], extra={"explicit_pressure": "dead"}),
        event(loads=[PUSH]),  # without large deformation a pressure is a dead load on every engine
        event(extra={"some_other_engine_option": 3}),  # keys of other engines are left alone
    ):
        assert supported(study) == (True, "")
    assert supported(event().model_dump(mode="json")) == (True, "")  # a study as plain data
    assert set(option_names()) == set(EXTRA_DEFAULTS) and all(name.startswith("explicit_") for name in option_names())


def test_several_reasons_are_all_named():
    study = event(rayleigh_beta=1e-7, solver={"integration": "full"}, loads=[PUSH], extra={"explicit_pressure": "follower"})
    ok, reason = supported(study)
    assert not ok and reason.count(";") == 2
    with pytest.raises(NotSupportedError) as info:
        run_explicit_study(block(), study, {1: STEEL})
    assert info.value.code == "explicit_study_not_supported"
    assert info.value.details["codes"] == ["stiffness_damping_not_supported", "integration_not_supported", "follower_pressure_not_supported"]
    assert len(info.value.details["reasons"]) == 3


def test_what_only_the_mesh_or_the_materials_show_is_refused_at_the_run():
    mesh = block()
    materials = {1: STEEL}

    def refused(study, mesh, materials, code, words, error=NotSupportedError):
        assert supported(study)[0]  # the study alone does not show it
        ok, reason = supported(study, mesh=mesh, materials=materials)
        assert not ok and words in reason
        with pytest.raises(error) as info:
            run_explicit_study(mesh, study, materials)
        assert info.value.code == code

    sliding = event(supports=[Frictionless(faces=faces(X0))])
    assert supported(sliding, mesh=mesh, materials=materials) == (True, "")
    tilted = dataclasses.replace(mesh, nodes=mesh.nodes @ rotation((0.0, 0.0, 1.0), np.pi / 6).T)
    refused(sliding, tilted, materials, "frictionless_inclined", "inclined to the axes")
    refused(event(supports=[Frictionless(faces=faces(X1))]), quarter_cylinder(0.01, 0.02, 2, 2), materials, "frictionless_not_planar", "support 0")

    glued = event(materials=[assigned(STEEL, 1), assigned(STEEL, 2)], contacts=[Contact(kind="bonded", faces_a=faces(X1), faces_b=faces(6 + X0))])
    both = {1: STEEL, 2: STEEL}
    refused(glued, two_boxes(gap=0.0), both, "contact_not_supported", "do not share their nodes")
    assert supported(glued, mesh=two_boxes(gap=0.0, joined=True), materials=both) == (True, "")

    yielding = event(mat=SOFT_STEEL, plastic=True)  # plasticity on, large deformation off
    refused(yielding, mesh, {1: SOFT_STEEL}, "small_strain_plasticity_not_supported", "finite-strain")
    by_choice = event(mat=SOFT_STEEL, plastic=True, extra={"explicit_material_model": "linear"})
    assert supported(by_choice, mesh=mesh, materials={1: SOFT_STEEL}) == (True, "")

    clash = event(supports=[Fixed(faces=faces(X0)), Displacement(faces=faces(Y0), ux=1e-4)])  # the two faces share an edge
    refused(clash, mesh, materials, "conflicting_constraints", "different displacements", InputError)
    refused(event(supports=[Fixed(faces=faces(99))]), mesh, materials, "unknown_face", "99", InputError)
    refused(event(extra={"explicit_material_model": "j2"}), mesh, materials, "missing_yield", "no yield strength", InputError)
    refused(event(extra={"explicit_initial_velocity": {"7": [1.0, 0.0, 0.0]}}), mesh, materials, "unknown_body", "body id(s) [7]", InputError)

    with pytest.raises(InputError) as info:
        run_explicit_study(mesh, event(), {})
    assert info.value.code == "missing_material"
    with pytest.raises(InputError) as info:
        run_explicit_study(mesh, event(materials=[MaterialAssignment(bodies=BodiesAll(), material=STEEL)]), materials)
    assert info.value.code == "study_not_resolved"


# ------------------------------------------------------------------------------------------ the mapping
def test_the_adapter_gives_the_numbers_of_a_direct_run():
    mesh = block((6, 2, 2))
    duration = 1.0e-4
    pulse = Amplitude(name="pulse", points=[(0.0, 0.0), (2.0e-5, 1.0), (5.0e-5, 1.0), (5.0e-5, 0.3), (1.0e-4, 0.0)])
    ramp = Amplitude(name="ramp", points=[(0.0, 0.0), (1.0e-4, 1.0)])
    study = event(
        duration=duration, output_interval=duration / 5, rayleigh_alpha=3000.0, amplitudes=[pulse, ramp], solver={"precision": "double"},
        supports=[Fixed(faces=faces(X0)), Displacement(faces=faces(X1), ux=2.0e-6, amplitude="ramp")],
        loads=[ForceLoad(faces=faces(Y1), vector=(0.0, 4.0e3, 0.0), amplitude="pulse"), PressureLoad(faces=faces(Z1), magnitude=3.0e5),
               Gravity(acceleration=(0.0, 0.0, -9.81))])
    result = run_explicit_study(mesh, study, {1: STEEL})

    def table(amplitude):
        times, factors = np.array(amplitude.points).T
        return lambda t: float(np.interp(t, times, factors))

    grip = mesh.face_nodes(X1)
    direct = run_explicit(
        mesh, {1: STEEL}, duration=duration, output_interval=duration / 5, dtype="float64",
        f_ext=[NodalLoad(force_vector(mesh, [Y1], (0.0, 4.0e3, 0.0)).reshape(-1, 3), table(pulse)),
               NodalLoad(pressure_vector(mesh, [Z1], 3.0e5).reshape(-1, 3), None)],
        fixed_dofs=dofs(mesh.face_nodes(X0)), prescribed=[PrescribedMotion(dofs=3 * grip, amplitude=table(ramp), scale=np.full(grip.size, 2.0e-6))],
        options=ExplicitOptions(material_model={1: "linear"}, mass_damping=3000.0, body_acceleration=(0.0, 0.0, -9.81),
                                energy_interval=duration / 200, energy_min_steps=10))
    assert result.summary["time_steps"] == direct.n_steps and len(result.steps) == len(direct.steps) == 6
    for mine, theirs in zip(result.steps, direct.steps, strict=True):
        assert mine.value == theirs.value
        for field in NODE_FIELDS:
            assert np.array_equal(mine.node_fields[field], theirs.node_fields[field]), field
    assert np.abs(result.steps[-1].node_fields["reaction_force"]).max() > 100.0  # the comparison is not of zeros
    for key in ENERGY_KEYS:
        assert result.summary["energy_history"][key] == direct.energy[key].tolist()
    assert result.summary["models"] == {"1": "linear"} and result.summary["precision"] == "float64"
    assert result.summary["damping_alpha"] == 3000.0 and result.provenance.precision == "fp64"


def test_load_histories_follow_the_shared_rule():
    jump = Amplitude(name="jump", points=[(1.0, 0.0), (2.0, 1.0), (2.0, 3.0), (4.0, -1.0)])
    study = event(amplitudes=[jump], loads=[ForceLoad(faces=faces(X1), vector=(1.0, 0.0, 0.0), amplitude="jump")])
    fast = _history(study, "jump", None)
    for t in (-1.0, 0.0, 1.0, 1.5, 2.0 - 1e-12, 2.0, 2.0 + 1e-12, 3.3, 4.0, 9.0):
        assert fast(t) == amplitude_factor(study, "jump", t)
    assert _history(study, None, None) is None  # a dynamic event: the load acts in full from the start
    slow = _history(study, None, 2.0)  # a quasi-static event of 2 s: the load grows over it
    assert [slow(t) for t in (-1.0, 0.0, 0.5, 2.0, 3.0)] == [0.0, 0.0, 0.25, 1.0, 1.0]


def test_gravity_and_body_accelerations_move_a_free_body_without_straining_it():
    mesh = block()
    shake = Amplitude(name="shake", points=[(0.0, 0.0), (5.0e-5, 1.0), (1.0e-4, -1.0)])
    study = event(duration=1.0e-4, output_interval=2.5e-5, amplitudes=[shake], loads=[Gravity(acceleration=(0.0, 0.0, -9.81))],
                  extra={"explicit_body_acceleration": [{"acceleration": [30.0, 0.0, 0.0], "amplitude": "shake"}],
                         "explicit_material_model": {"1": "svk"}}, solver={"precision": "double"})
    result = run_explicit_study(mesh, study, {1: STEEL})
    assert result.summary["models"] == {"1": "svk"}
    for step in result.steps:
        expected = np.array([30.0 * amplitude_factor(study, "shake", step.value), 0.0, -9.81])
        assert np.abs(step.node_fields["acceleration"] - expected).max() < 1e-9
        assert np.abs(step.node_fields["reaction_force"]).max() == 0.0
    last = result.steps[-1].node_fields
    assert np.abs(last["displacement"][:, 2] + 0.5 * 9.81 * 1.0e-8).max() < 1e-15  # the fall of every node: g t^2 / 2
    assert np.abs(last["stress"]).max() < 1e-3  # Pa: a body that falls freely is not strained
    assert any("body acceleration" in a.text for a in result.assumptions)


def test_start_velocity_per_body_and_parts_that_pass_through_each_other(caplog):
    mesh = two_boxes(gap=0.01)
    study = event(duration=1.0e-3, materials=[assigned(STEEL, 1), assigned(STEEL, 2)], large=True,
                  extra={"explicit_initial_velocity": {"1": [50.0, 0.0, 0.0], "2": [-50.0, 0.0, 0.0]}})  # keys as JSON gives them
    with caplog.at_level("WARNING", logger="fea.explicit.study"):
        result = run_explicit_study(mesh, study, {1: STEEL, 2: STEEL})
    assert "2 parts that share no nodes" in caplog.text
    parts = check(result, "separate_parts")
    assert parts.status == "warn" and parts.details["parts"] == [[1], [2]] and "pass through each other" in parts.message
    assert "pass through each other" in result.provenance.notes[0]
    moved = result.steps[-1].node_fields["displacement"][:, 0]
    first = mesh.nodes[:, 0] < 0.025
    assert np.abs(moved[first] - 0.05).max() < 1e-9 and np.abs(moved[~first] + 0.05).max() < 1e-9  # 50 mm each: through one another
    assert np.abs(result.steps[-1].node_fields["stress"]).max() < 1.0  # Pa: they never touched
    assert "separate_parts" not in [c.name for c in run_explicit_study(block(), event(), {1: STEEL}).checks]
    with pytest.raises(InputError) as info:  # bodies that share nodes cannot start with different velocities
        run_explicit_study(two_boxes(gap=0.0, joined=True), study, {1: STEEL, 2: STEEL})
    assert info.value.code == "initial_velocity_conflict"


def test_a_start_velocity_is_left_out_where_a_support_holds():
    mesh = block((4, 2, 2))
    study = event(duration=2.0e-5, supports=[Frictionless(faces=faces(X0))], extra={"explicit_initial_velocity": [-3.0, 2.0, 0.0]})
    result = run_explicit_study(mesh, study, {1: STEEL})
    start = result.steps[0].node_fields["velocity"]
    wall = mesh.face_nodes(X0)
    assert np.all(start[wall, 0] == 0.0) and np.all(start[wall, 1] == 2.0)
    free = np.setdiff1d(np.arange(mesh.n_nodes), wall)
    assert np.all(start[free, 0] == -3.0)
    assert any("left out in the directions that supports hold" in note for note in result.provenance.notes)
    assert np.all(result.steps[-1].node_fields["displacement"][wall, 0] == 0.0)


# ------------------------------------------------------------------------------------------ closed form
@pytest.fixture(scope="module")
def bar():
    """A bar held at its far end and hit by a step pressure on the near end, run for two transit times."""
    mesh = box_mesh((BAR_LENGTH, BAR_SIDE, BAR_SIDE), (BAR_DIVISIONS, 2, 2))
    transit = BAR_LENGTH / np.sqrt(STEEL.youngs_modulus / STEEL.density)
    study = event(duration=2.0 * transit, output_interval=0.02 * transit, supports=[Fixed(faces=faces(X1))],
                  loads=[PressureLoad(faces=faces(X0), magnitude=BAR_PRESSURE)], assumptions=["The bar is struck squarely."])
    seen = []
    result = run_explicit_study(mesh, study, {1: STEEL}, progress=lambda fraction, message: seen.append((fraction, message)))
    return mesh, study, result, transit, seen


def test_bar_wave_arrives_on_time_and_leaves_the_plateau_behind(bar):
    mesh, _, result, transit, _ = bar
    speed = BAR_LENGTH / transit
    plateau = BAR_PRESSURE / (STEEL.density * speed)  # particle velocity behind the front: p / (rho c)
    middle = np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.5 * BAR_LENGTH))
    times = np.array([s.value for s in result.steps]) / transit
    velocity = np.array([s.node_fields["velocity"][middle, 0].mean() for s in result.steps])
    first = int(np.argmax(velocity >= 0.5 * plateau))
    arrival = np.interp(0.5 * plateau, velocity[first - 1 : first + 1], times[first - 1 : first + 1])
    assert abs(arrival / 0.5 - 1.0) < ARRIVAL_TOL
    assert np.abs(velocity[times < 0.4]).max() < 0.01 * plateau  # nothing moves before the front
    behind = (times > 0.7) & (times < 1.3)  # after the front has passed, before its reflection is back
    assert velocity[behind].mean() == pytest.approx(plateau, rel=PLATEAU_TOL)
    stress = np.array([s.node_fields["stress"][middle, 0].mean() for s in result.steps])
    assert stress[behind].mean() == pytest.approx(-BAR_PRESSURE, rel=PLATEAU_TOL)


def test_bar_reaction_force_is_zero_until_the_wave_arrives_and_twice_the_load_after(bar):
    mesh, _, result, transit, _ = bar
    load = BAR_PRESSURE * BAR_SIDE**2
    times = np.array([s.value for s in result.steps]) / transit
    reaction = np.array([s.node_fields["reaction_force"].sum(axis=0) for s in result.steps])
    assert np.abs(reaction[times < 0.7]).max() < 1e-6 * load  # the front is a few elements wide: it starts to arrive near 0.8
    after = (times > 1.2) & (times < 1.95)
    assert reaction[after, 0].mean() == pytest.approx(-2.0 * load, rel=REACTION_TOL)  # the support pushes back with twice the load
    assert np.abs(reaction[:, 1:]).max() < 0.05 * load  # sideways: zero in the closed form; the mesh is not mirror-symmetric (measured 2 %)
    held = np.zeros(mesh.n_nodes, dtype=bool)
    held[mesh.face_nodes(X1)] = True
    assert all(np.all(s.node_fields["reaction_force"][~held] == 0.0) for s in result.steps)
    # Newton's second law for the whole bar at every output time: sum of m a = load + reaction
    mass = lumped_mass(mesh, {1: STEEL})
    for step, r in zip(result.steps, reaction, strict=True):
        assert (mass @ step.node_fields["acceleration"][:, 0] - load - r[0]) / load == pytest.approx(0.0, abs=2e-4)
    start = result.steps[0].node_fields["acceleration"]  # at the first instant: the nodal load over the nodal mass, and nothing else
    pushed = pressure_vector(mesh, [X0], BAR_PRESSURE).reshape(-1, 3) / mass[:, None]
    assert np.all(start[held] == 0.0) and np.abs(start - pushed).max() < 1e-5 * np.abs(pushed).max()
    assert result.summary["reaction_force"] == pytest.approx(reaction[-1].tolist())


def test_result_has_the_form_the_platform_reads(bar):
    mesh, study, result, transit, _ = bar
    assert isinstance(result, ResultSet) and result.study == study.model_dump(mode="json")
    assert [s.kind for s in result.steps] == ["time"] * 101 and [s.index for s in result.steps] == list(range(101))
    assert result.steps[0].value == 0.0 and result.steps[-1].value == pytest.approx(2.0 * transit, rel=1e-12)
    for step in (result.steps[0], result.steps[-1]):
        assert set(step.node_fields) == set(NODE_FIELDS) and not step.elem_fields
        for name, width in NODE_FIELDS.items():
            assert name in FIELD_UNITS and step.node_fields[name].dtype == np.float64
            assert step.node_fields[name].shape == ((mesh.n_nodes,) if width is None else (mesh.n_nodes, width))
    summary = result.summary
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary  # plain data, nothing that is not a number
    assert summary["completed"] and summary["backend"] == "inhouse-gpu" and summary["engine"] == "explicit" and summary["study_type"] == "dynamic"
    assert summary["times"] == [s.value for s in result.steps] and summary["n_steps"] == 101 and summary["time_reached"] == summary["duration"]
    history = summary["energy_history"]
    assert list(history) == list(ENERGY_KEYS) and len({len(v) for v in history.values()}) == 1
    assert summary["energy_records"] == summary["energy_records_kept"] == len(history["time"]) > 100
    assert summary["energy_units"] == {key: adapter.ENERGY_UNITS[key] for key in ENERGY_KEYS}  # no contact, so no contact energies
    assert {k for k, unit in summary["energy_units"].items() if unit == "1"} == {"balance_error", "leapfrog_balance_error"}
    assert summary["energy_units"]["time"] == "s" and sum(unit == "J" for unit in summary["energy_units"].values()) == 10
    assert summary["mass"] == pytest.approx(STEEL.density * BAR_LENGTH * BAR_SIDE**2) and summary["mass_added"] == 0.0
    assert result.provenance.backend == "inhouse-gpu" and result.provenance.precision == "fp32" and result.provenance.device.startswith("cuda")
    assert result.provenance.n_nodes == mesh.n_nodes and result.provenance.n_dof == mesh.n_dof

    assert [c.name for c in result.checks] == ["energy_balance", "explicit_time_step", "mass_scaling"]
    energy = check(result, "energy_balance")
    assert energy.kind == "gate" and energy.status == "pass" and energy.value < energy.limit == adapter.ENERGY_BALANCE_PASS
    assert energy.value == summary["energy_balance_error"] and energy.details["records"] == summary["energy_records"]
    step = check(result, "explicit_time_step")
    assert step.status == "pass" and step.unit == "s" and step.details["time_steps"] == summary["time_steps"]
    assert check(result, "mass_scaling").status == "pass" and check(result, "mass_scaling").value == 0.0

    assert result.assumptions[0].text == "The bar is struck squarely." and result.assumptions[0].source == "owner"
    text = " ".join(a.text for a in result.assumptions)
    for words in ("integrated explicitly", "No contact", "linear elastic, small strain", "single precision"):
        assert words in text
    for words in ("Newton", "linear solver", "increments"):  # statements about settings an explicit run does not use
        assert words not in text


def test_progress_runs_from_zero_to_the_result(bar, monkeypatch):
    def checked(seen):
        fractions = [f for f, _ in seen]
        assert seen[0] == (0.0, "assembling loads and supports") and seen[-1] == (adapter.PROGRESS_SOLVE_END, "building the result")
        assert all(b >= a for a, b in zip(fractions, fractions[1:], strict=False))
        assert all(isinstance(message, str) and message for _, message in seen)
        return fractions

    checked(bar[4])
    monkeypatch.setattr("fea.explicit.solver.PROGRESS_PERIOD", 0.0)  # report after every stretch of steps, not four times a second
    seen = []
    run_explicit_study(block((4, 2, 2)), event(extra={"explicit_initial_velocity": [1.0, 0.0, 0.0]}), {1: STEEL},
                       progress=lambda fraction, message: seen.append((fraction, message)))
    inside = [f for f in checked(seen) if adapter.PROGRESS_SETUP < f < adapter.PROGRESS_SOLVE_END]
    assert len(inside) >= 3 and "step" in seen[len(seen) // 2][1]


# ------------------------------------------------------------------------------------------ cancel and early stops
def test_cancel_before_and_during_the_run():
    mesh = block((4, 2, 2))
    study = event(duration=1.0, extra={"explicit_initial_velocity": [1.0, 0.0, 0.0]})
    stop = threading.Event()
    stop.set()
    with pytest.raises(JobCancelled) as info:  # an event that is already set: nothing is run
        run_explicit_study(mesh, study, {1: STEEL}, cancel=stop)
    assert getattr(info.value, "partial", None) is None
    calls = []
    with pytest.raises(JobCancelled) as info:  # a function that says stop after a few looks
        run_explicit_study(mesh, study, {1: STEEL}, cancel=lambda: len(calls) >= 4 or calls.append(1) is not None)
    partial = info.value.partial
    assert isinstance(partial, ResultSet) and partial.summary["completed"] is False
    assert 0.0 < partial.summary["time_reached"] < 1.0 and partial.summary["reached_quantity"] == "time"
    assert check(partial, "run_completed").status == "fail" and info.value.details["completed"] is False
    assert len(partial.steps) >= 1 and partial.steps[0].value == 0.0


def test_a_run_that_stops_early_hands_back_what_it_computed():
    mesh = block((4, 2, 2))
    study = event(duration=2.0e-4, output_interval=2.0e-5, supports=[Fixed(faces=faces(X0))],
                  loads=[ForceLoad(faces=faces(X1), vector=(1.0e4, 0.0, 0.0))], extra={"explicit_energy_balance_limit": 1.0e-12})
    with pytest.raises(SolverError) as info:
        run_explicit_study(mesh, study, {1: STEEL})
    assert info.value.code == "energy_balance"
    partial = info.value.partial
    assert partial.summary["completed"] is False and partial.summary["stop_code"] == "energy_balance"
    assert partial.summary["time_reached"] == info.value.details["time_reached"] < 2.0e-4
    assert check(partial, "energy_balance").status == "fail" and check(partial, "run_completed").status == "fail"
    assert "stopped at" in check(partial, "run_completed").message
    assert partial.steps and json.dumps(partial.summary, allow_nan=False)


# ------------------------------------------------------------------------------------------ quasi-static events
def pull(steps, **extra):
    """A bar pulled by 0.1 % strain between sliding planes over one second."""
    mesh = box_mesh((0.2, 0.02, 0.02), (10, 1, 1))
    study = event("quasi_static", duration=1.0, mat=material(), extra={"explicit_quasi_static_steps": steps, **extra},
                  supports=[*(Frictionless(faces=faces(i)) for i in (X0, Y0, Z0)), Displacement(faces=faces(X1), ux=2.0e-4)])
    return mesh, run_explicit_study(mesh, study, {1: material()})


def test_a_slow_event_gives_the_static_answer_and_says_what_it_did_to_the_mass():
    mesh, result = pull(10_000)
    last = result.steps[-1].node_fields
    assert last["stress"][:, 0].mean() == pytest.approx(200.0e6, rel=1e-3)  # E times the strain
    assert np.abs(last["stress"][:, 0] / 200.0e6 - 1.0).max() < 5e-3
    assert last["reaction_force"][mesh.face_nodes(X0), 0].sum() == pytest.approx(-200.0e6 * 0.02**2, rel=5e-3)  # measured 0.3 % of ripple
    half = result.steps[len(result.steps) // 2]
    assert half.node_fields["displacement"][mesh.face_nodes(X1), 0].mean() == pytest.approx(1.0e-4, rel=1e-9)  # an untimed support grows over the event
    kinetic = check(result, "kinetic_energy_share")
    assert kinetic.status == "pass" and kinetic.value < 0.01 and kinetic.value == result.summary["kinetic_energy_share"]
    mass = check(result, "mass_scaling")
    assert mass.status == "info" and mass.kind == "note" and mass.value > 1.0e3 and "raised" in mass.message
    assert result.summary["mass_scaling_dt"] == pytest.approx(1.0e-4) and result.summary["mass_added"] > 0.0
    assert 10_000 <= result.summary["time_steps"] <= 12_000
    assert any("slow event is integrated in time with the mass raised" in a.text for a in result.assumptions)
    assert result.summary["study_type"] == "quasi_static"


def test_a_rushed_slow_event_fails_its_kinetic_energy_check():
    _, result = pull(100)
    kinetic = check(result, "kinetic_energy_share")
    assert kinetic.status == "fail" and kinetic.value > adapter.KINETIC_SHARE_FAIL and "more steps" in kinetic.message
    assert check(result, "energy_balance").status == "pass"  # the integration itself is sound: it is the event that is too fast


def test_mass_scaling_in_a_dynamic_event_is_a_gate():
    mesh = block((4, 2, 2))
    mesh.nodes[mesh.nodes[:, 0] > 0.075, 0] = 0.075 + 0.2 * (mesh.nodes[mesh.nodes[:, 0] > 0.075, 0] - 0.075)  # one thin layer
    plain = run_explicit_study(mesh, event(duration=2.0e-5), {1: STEEL})
    target = 3.0 * plain.summary["dt_max"]
    scaled = run_explicit_study(mesh, event(duration=2.0e-5, extra={"explicit_mass_scaling_dt": target}), {1: STEEL})
    mass = check(scaled, "mass_scaling")
    assert mass.kind == "gate" and mass.status == "warn" and mass.value > adapter.MASS_ADDED_WARN
    assert mass.value == pytest.approx(scaled.summary["mass_added"] / scaled.summary["mass"])
    assert scaled.summary["dt_initial"] == pytest.approx(target, rel=1e-3) and scaled.summary["mass_scaled_elements"] > 0
    assert plain.summary["dt_max"] < scaled.summary["dt_max"] <= target * (1.0 + 1e-9)
    assert any("Mass scaling added" in a.text for a in scaled.assumptions)


# ------------------------------------------------------------------------------------------ the energy record
def test_thinning_keeps_the_ends_and_the_extremes():
    count = 50_000
    rng = np.random.default_rng(0)
    record = {key: rng.normal(size=count) for key in ENERGY_KEYS}
    record["time"] = np.linspace(0.0, 1.0, count)
    record["balance_error"] = np.abs(record["balance_error"]) * 1e-4
    record["leapfrog_balance_error"] = np.abs(record["leapfrog_balance_error"]) * 1e-4
    record["balance_error"][12_345] = 0.04  # one record where each balance error peaks
    record["leapfrog_balance_error"][33_331] = 0.03
    thin = adapter.thin_energy_history(record)
    kept = len(thin["time"])
    assert kept <= adapter.MAX_ENERGY_HISTORY == 10_000 and kept > 9_900 and all(len(v) == kept for v in thin.values())
    assert thin["time"][0] == 0.0 and thin["time"][-1] == 1.0 and np.all(np.diff(thin["time"]) > 0.0)
    for key in ENERGY_KEYS:
        assert max(thin[key]) == record[key].max() and min(thin[key]) == record[key].min()
    where = thin["time"].index(record["time"][12_345])
    assert thin["balance_error"][where] == 0.04 and thin["kinetic"][where] == record["kinetic"][12_345]  # whole records are kept
    short = {key: values[:300] for key, values in record.items()}
    assert adapter.thin_energy_history(short) == {key: values.tolist() for key, values in short.items()}
    assert len(adapter.thin_energy_history(record, 40)["time"]) <= 40


def test_a_long_energy_record_is_thinned_in_the_summary_and_the_checks_use_all_of_it(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_ENERGY_HISTORY", 60)
    mesh = block((4, 2, 2))
    study = event(duration=1.0e-4, supports=[Fixed(faces=faces(X0))], loads=[ForceLoad(faces=faces(X1), vector=(1.0e4, 0.0, 0.0))],
                  extra={"explicit_energy_interval": 2.5e-7})
    result = run_explicit_study(mesh, study, {1: STEEL})
    summary = result.summary
    assert summary["energy_records"] == 401 and 50 <= summary["energy_records_kept"] <= 60
    history = summary["energy_history"]
    assert all(len(values) == summary["energy_records_kept"] for values in history.values())
    assert history["time"][0] == 0.0 and history["time"][-1] == pytest.approx(1.0e-4)
    energy = check(result, "energy_balance")
    assert energy.details["records"] == 401
    assert max(history["balance_error"]) == energy.details["plain_max"] and max(history["leapfrog_balance_error"]) == energy.details["leapfrog_max"]
    assert max(history["kinetic"]) == summary["peak_kinetic_energy"]
    assert any("holds" in note and "of the run's 401 records" in note for note in result.provenance.notes)


# ------------------------------------------------------------------------------------------ through the dispatcher
def test_the_platform_runs_a_dynamic_study_on_this_engine():
    run = pytest.importorskip("fea.studies.run")
    mesh = block((4, 2, 2))
    study = event(duration=5.0e-5, supports=[Fixed(faces=faces(X0))], extra={"explicit_initial_velocity": [0.0, 1.0, 0.0]})
    table = run.supported(study, mesh, {1: STEEL})
    assert table["dynamic"]["inhouse"].status == "yes"
    result = run.run_study(mesh, study, {1: STEEL}, confidence=False)
    assert result.provenance.backend == "inhouse-gpu" and result.summary["engine"] == "explicit"
    assert len(result.steps) == 21 and any("Results are kept every" in a.text and a.source == "default" for a in result.assumptions)
