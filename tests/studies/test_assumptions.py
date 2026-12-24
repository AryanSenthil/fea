"""The assumptions record: owner text verbatim, defaults named with their values, engine assumptions by type."""

from __future__ import annotations

import numpy as np

from fea.core.geometry import BodyInfo, FaceInfo, FacesById, GateReport, GeometryModel, HealingRecord
from fea.core.results import Assumption
from fea.core.study import (
    Amplitude,
    BucklingOptions,
    Contact,
    Convection,
    CoolingEnvironment,
    Fixed,
    ForceLoad,
    Gravity,
    HeatFlow,
    MaterialAssignment,
    MeshRecipe,
    ModalOptions,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies.assumptions import (
    DEFAULT_ASSUMPTIONS,
    ENGINE_ASSUMPTIONS,
    TOPICS,
    collect_assumptions,
    group_assumptions,
)
from fea.studies.confidence import build_card
from fea.studies.gates import healing_assumptions

TEXT = {e.key: e.text for e in ENGINE_ASSUMPTIONS}
MESH = box_mesh((0.2, 0.02, 0.02), (10, 2, 2))


def F(*ids):
    return FacesById(ids=list(ids))


def make(type_, **kw) -> StudySpec:
    base = dict(name="a", type=type_, materials=[MaterialAssignment(material="aluminum_6061_t6")],
                supports=[Fixed(faces=F(1))], loads=[ForceLoad(faces=F(2), vector=(0, 0, -100))])
    base.update(kw)
    return StudySpec(**base)


THERMAL = dict(supports=[], loads=[], thermal=[HeatFlow(faces=F(2), power="5 W"),
                                               Convection(faces=F(3, 4), coefficient=10.0, ambient_temperature="20 degC")])


def texts(rows: list[Assumption], source: str | None = None) -> list[str]:
    return [a.text for a in rows if source is None or a.source == source]


def test_owner_text_is_kept_verbatim_and_first():
    owner = ["The bolts are rigid; we only care about the bracket.", "support: the wall does not move",
             "  Loads are worst-case, from the 2025 test report.  "]
    rows = collect_assumptions(make("static", assumptions=owner), mesh=MESH)
    assert [a.text for a in rows[:3]] == owner
    assert [a.source for a in rows[:3]] == ["owner"] * 3
    assert [a.topic for a in rows[:3]] == ["general", "support", "general"]
    assert sum(a.source == "owner" for a in rows) == 3


def test_defaults_are_named_with_their_values():
    rows = collect_assumptions(make("thermal_stress", loads=[], thermal=THERMAL["thermal"]), mesh=MESH)
    d = texts(rows, "default")
    assert "The stress-free reference temperature is 20 °C (the default); thermal strain is measured from it." in d
    assert "Mesh fidelity is 'accurate' (the default)." in d
    assert "Linear solves aim for a relative residual of 1e-10 (the default)." in d
    assert any(t.startswith("Element integration is 'standard' (the default)") for t in d)
    assert any(t.startswith("Material 'aluminum 6061-T6' uses generic library values (E 68.9 GPa") and "α 23.6 µm/(m·K)" in t
               and "k 167 W/(m·K)" in t for t in d)
    assert "Self-weight is not included (no gravity load given)." in d
    # a value the study sets away from its default is an input, not an assumption
    set_ = collect_assumptions(make("thermal_stress", loads=[], thermal=THERMAL["thermal"], reference_temperature="25 degC",
                                    mesh=MeshRecipe(fidelity="quick")), mesh=MESH)
    d2 = texts(set_, "default")
    assert not any("reference temperature" in t for t in d2)
    assert not any("Mesh fidelity" in t for t in d2)


def test_default_gravity_direction_and_nonlinear_increments():
    rows = collect_assumptions(make("nonlinear_static", loads=[Gravity()]), mesh=MESH)
    d = texts(rows, "default")
    assert "loads[0] (gravity) uses the default 9.807 m/s² in -Z: 'down' is -Z of the CAD file's axes." in d
    assert "The first increment is 0.1 of the step (the default)." in d
    assert "At most 500 increments are taken (the default)." in d
    assert "Large deformation is on (the default)." in d
    assert not any("Self-weight" in t for t in d)


def test_lists_differ_by_study_type():
    static = texts(collect_assumptions(make("static"), mesh=MESH), "engine")
    modal = texts(collect_assumptions(make("modal", loads=[]), mesh=MESH), "engine")
    thermal = texts(collect_assumptions(make("thermal", **THERMAL), mesh=MESH), "engine")
    nonlin = texts(collect_assumptions(make("nonlinear_static", loads=[PressureLoad(faces=F(6), magnitude="1 MPa")]),
                                       mesh=MESH), "engine")
    for key in ("linear_elastic", "small_displacement", "dead_loads", "rigid_supports", "slow_loading", "one_load_case",
                "singularities", "no_residual_stress", "isothermal"):
        assert TEXT[key] in static, key
    for key in ("linear_elastic", "modal_undamped", "modal_no_loads", "rigid_supports", "eigen_lowest"):
        assert TEXT[key] in modal, key
    for key in ("slow_loading", "singularities", "dead_loads"):
        assert TEXT[key] not in modal, key
    for key in ("steady_state", "conduction_only", "no_radiation", "no_internal_heat", "temperature_independent"):
        assert TEXT[key] in thermal, key
    for key in ("linear_elastic", "no_residual_stress", "rigid_supports", "small_displacement"):
        assert TEXT[key] not in thermal, key
    for key in ("elastic_plastic", "large_deformation", "follower_pressure", "newton_increments"):
        assert TEXT[key] in nonlin, key
    for key in ("linear_elastic", "small_displacement", "dead_loads"):
        assert TEXT[key] not in nonlin, key
    assert len({tuple(x) for x in (static, modal, thermal, nonlin)}) == 4


def test_feature_conditional_rows():
    no_supports = texts(collect_assumptions(make("modal", supports=[], loads=[]), mesh=MESH), "engine")
    assert TEXT["free_free"] in no_supports and TEXT["rigid_supports"] not in no_supports
    nl_elastic = make("nonlinear_static", materials=[MaterialAssignment(material={
        "name": "x", "youngs_modulus": 7e10, "poisson_ratio": 0.3, "density": 2700.0})])
    rows = texts(collect_assumptions(nl_elastic, mesh=MESH), "engine")
    assert TEXT["elastic_no_yield_data"] in rows and TEXT["elastic_plastic"] not in rows
    transient = make("thermal", **THERMAL, thermal_options=ThermalOptions(transient=True),
                     transient=TransientOptions(duration=60.0))
    rows = collect_assumptions(transient, mesh=MESH)
    assert TEXT["transient_thermal"] in texts(rows) and TEXT["steady_state"] not in texts(rows)
    assert "The initial temperature is a uniform 20 °C (the default)." in texts(rows, "default")
    contact = make("nonlinear_static", contacts=[Contact(kind="frictional", faces_a=F(3), faces_b=F(4))])
    rows = collect_assumptions(contact, mesh=MESH)
    assert TEXT["penalty_contact"] in texts(rows, "engine")
    assert "contacts[0] uses the default friction coefficient 0." in texts(rows, "default")


def test_geometry_unit_and_healing_are_recorded():
    face = FaceInfo(id=1, body=1, surface_type="plane", area=1e-4, centroid=(0, 0, 0), bbox=(0, 0, 0, 0.01, 0.01, 0),
                    normal=(0, 0, -1))
    g = GeometryModel(id="g", name="bracket", source_path="b.step", source_sha256="0", length_unit="mm",
                      unit_scale_to_m=1e-3, bodies=[BodyInfo(id=1, volume=1e-6, centroid=(0, 0, 0), bbox=(0, 0, 0, 0.01, 0.01, 0.01),
                                                            face_ids=[1])],
                      faces=[face], gate=GateReport(passed=True, checks=[]), brep_path="b.brep", bbox=(0, 0, 0, 0.01, 0.01, 0.01),
                      healing=[HealingRecord(operation="sew", message="closed a 0.02 mm gap on face 1", where=[1],
                                             max_deviation=2e-5, within_tolerance=False),
                               HealingRecord(operation="merge", message="merged two coplanar faces", where=[1],
                                             max_deviation=1e-8, within_tolerance=True)])
    rows = collect_assumptions(make("static", supports=[Fixed(faces=F(1))], loads=[]), geometry=g)
    geo = [a for a in rows if a.topic == "geometry" and a.source == "engine"]
    assert geo[0].text == "Lengths in 'bracket' were read as mm (0.001 m per unit), as the file states."
    assert geo[1].text == "Geometry healing within tolerance (merge): merged two coplanar faces (largest change 0.01 µm)."
    # the change beyond tolerance is worded by the confidence card's own function, so the card lists it once
    assert geo[2] == healing_assumptions(g.healing)[0]
    assert "closed a 0.02 mm gap on face 1" in geo[2].text and len([a for a in geo if "gap" in a.text]) == 1


def test_timed_studies_say_what_the_solver_does_with_untimed_loads_and_increments():
    event = dict(transient=TransientOptions(duration=0.5))
    quasi = texts(collect_assumptions(make("quasi_static", **event), mesh=MESH), "default")
    dynamic = texts(collect_assumptions(make("dynamic", **event), mesh=MESH), "default")
    static_nl = texts(collect_assumptions(make("nonlinear_static"), mesh=MESH))
    assert "With no amplitude given, loads[0] ramps linearly from zero to its full size over the event." in quasi
    assert any(t.startswith("With no amplitude given, loads[0] acts at its full size from time zero") for t in dynamic)
    assert TEXT["proportional_loading"] in static_nl
    # a dynamic event does not use the step fractions, so they must not be claimed as assumptions
    assert "The first increment is 0.1 of the step (the default)." in quasi
    for t in dynamic:
        assert "The first increment is" not in t and "largest increment" not in t and "At most" not in t
    assert "The first time increment is chosen by the solver (none given)." in dynamic
    given = collect_assumptions(make("quasi_static", transient=TransientOptions(duration=0.5, initial_increment=0.01)), mesh=MESH)
    assert not any("The first increment is" in t for t in texts(given))
    explicit = texts(collect_assumptions(make("dynamic", transient=TransientOptions(duration=0.5, scheme="explicit")), mesh=MESH))
    assert TEXT["explicit_step"] in explicit and TEXT["numerical_damping"] not in explicit
    assert not any("first time increment" in t for t in explicit)
    # a history given for every load leaves nothing to assume about timing
    timed = make("dynamic", **event, amplitudes=[Amplitude(name="r", points=[(0, 0), (0.5, 1)])],
                 loads=[ForceLoad(faces=F(2), vector=(0, 0, -100), amplitude="r")])
    assert not any("no amplitude given" in t for t in texts(collect_assumptions(timed, mesh=MESH)))


def test_mesher_notes_and_guesses_are_recorded():
    m = box_mesh((0.2, 0.02, 0.02), (10, 2, 2))
    m.meta = {"mesher": "gmsh", "curved": True, "resolved": {"wall_thickness": 0.004, "wall_thickness_source": "estimated",
                                                             "size_source": "estimated_thickness"}}
    d = texts(collect_assumptions(make("static"), mesh=m), "default")
    assert ("The element size rests on an estimated wall thickness of 4 mm (2 x volume / surface area), not a measured one."
            in d)
    m.meta["resolved"]["size_source"] = "given"
    assert not any("estimated wall thickness" in t for t in texts(collect_assumptions(make("static"), mesh=m)))
    # a mesher that follows the surface only within an envelope says so itself, and the "nothing defeatured" row goes
    m.meta = {"mesher": "ftetwild", "curved": False, "envelope_m": 1e-4, "assumptions": ["Details below 0.1 mm may be lost."]}
    rows = collect_assumptions(make("static"), mesh=m)
    assert [a.topic for a in rows if a.text == "Details below 0.1 mm may be lost."] == ["mesh"]
    assert TEXT["geometry_as_meshed"] not in texts(rows)
    assert not any(t.startswith("Elements are curved") for t in texts(rows))


def test_the_confidence_card_takes_the_list():
    owner = ["The bolts are rigid."]
    rows = collect_assumptions(make("static", assumptions=owner), mesh=MESH)
    card = build_card(fidelity="accurate", assumptions=rows, owner_assumptions=owner, study_type="static")
    kept = [(a.text, a.source) for a in card.assumptions]
    assert [(a.text, a.source) for a in rows] == [k for k in kept if k in {(a.text, a.source) for a in rows}]
    assert kept.count(("The bolts are rigid.", "owner")) == 1


def test_grouping_and_sources_are_well_formed():
    rows = collect_assumptions(make("static", assumptions=["general note"], loads=[Gravity()]), mesh=MESH)
    assert {a.source for a in rows} == {"owner", "default", "engine"}
    assert all(a.topic in TOPICS for a in rows)
    groups = group_assumptions(rows)
    assert list(groups) == [t for t in TOPICS if t in groups]
    assert sum(len(v) for v in groups.values()) == len(rows)
    # deterministic
    assert [a.text for a in collect_assumptions(make("static"), mesh=MESH)] == \
           [a.text for a in collect_assumptions(make("static"), mesh=MESH)]


def test_every_option_with_a_default_is_recorded_or_excused():
    """A new option in the contract must get a row, or a reason here, so no default stays unspoken."""
    excused = {
        "mesh.min_size": "follows from the element size", "mesh.refinements": "nothing is assumed when none are given",
        "mesh.deterministic": "changes repeatability, not the model", "mesh.threads": "speed only", "mesh.extra": "mesher options",
        "solver.device": "speed only", "solver.threads": "speed only", "solver.ccx_build": "which program build runs",
        "solver.extra": "solver options", "modal.min_frequency": "stated with the highest frequency",
        "mesh.point_sizes": "nothing is assumed when none are given",
        "mesh.envelope": "the mesher that uses one states it with the mesh",
        "nonlinear.max_iterations": "an increment that needs more is cut or reported as not converged, never accepted",
        "nonlinear.arc_length": "how the load path is followed, not what is modelled",
        "nonlinear.load_stiffness": "how fast an increment converges, never where equilibrium lies",
        "transient.duration": "required, so never a default", "thermal_options.transient": "stated as steady or transient",
    }
    listed = {d.path for d in DEFAULT_ASSUMPTIONS}
    groups = {"mesh": MeshRecipe, "solver": SolverOptions, "modal": ModalOptions, "buckling": BucklingOptions,
              "nonlinear": NonlinearOptions, "transient": TransientOptions, "thermal_options": ThermalOptions,
              "environment": CoolingEnvironment}
    paths = {f"{g}.{f}" for g, model in groups.items() for f in model.model_fields}
    assert paths - listed - set(excused) == set()
    assert not (listed & set(excused)) and set(excused) <= paths


def test_multi_body_defaults():
    m = box_mesh((2.0, 1.0, 1.0), (4, 2, 2))
    cent = m.nodes[m.tets[:, :4]].mean(axis=1)
    m.tet_body = np.where(cent[:, 0] < 1.0, 1, 2).astype(np.int32)
    rows = collect_assumptions(make("static"), mesh=m)
    assert "Bodies that touch are meshed with shared nodes, which bonds them (the default)." in texts(rows, "default")
    assert "One material applies to all bodies (the default selector)." in texts(rows, "default")
    assert TEXT["touching_bonded"] in texts(rows, "engine")


# --------------------------------------------------------------------------------- electronics cooling
def cooling_rows(environment, type_="electronics_cooling", source=None):
    study = make(type_, supports=[], loads=[], thermal=[HeatFlow(faces=F(2), power="5 W")], environment=environment)
    return texts(collect_assumptions(study, mesh=MESH), source)


STATED = dict(air_temperature="40 degC", pressure="90 kPa", gravity=(0, -9.81, 0), velocity=(2, 0, 0), emissivity=0.9,
              surroundings_temperature="30 degC", fluid="water", faces=F(3, 4), critical_reynolds=1e5)


def test_every_cooling_default_is_an_assumption():
    d = "\n".join(cooling_rows(CoolingEnvironment(), source="default"))
    for words in ("cooled by air (the default)", "The air away from the part is at 20 °C (the default)",
                  "The air pressure is 101.3 kPa (the default", "Gravity is 9.807 m/s² in -Z (the default)", "The air is still",
                  "Radiation from the cooled faces is left out", "Every outer face without a thermal condition of its own is cooled"):
        assert d.count(words) == 1, words
    assert "surroundings" not in d  # nothing radiates, so what the part would radiate to is not an assumption
    d = "\n".join(cooling_rows(CoolingEnvironment(emissivity=0.9), source="default"))
    assert "radiates to surroundings at the air temperature" in d and "left out" not in d


def test_statements_about_air_are_not_made_about_water():
    d = "\n".join(cooling_rows(CoolingEnvironment(fluid="water"), source="default"))
    assert "The water away from the part is at 20 °C" in d and "The water is still" in d
    assert "altitude" not in d and "Radiation" not in d  # the model ignores water pressure, and water stops radiation


def test_a_stated_cooling_setting_is_not_a_default():
    rows = {d.path: d for d in DEFAULT_ASSUMPTIONS if d.path.startswith("environment.")}
    assert {p.split(".")[1] for p in rows} == set(STATED) == set(CoolingEnvironment.model_fields)
    assert cooling_rows(CoolingEnvironment(**STATED), source="default") == cooling_rows(None, source="default")
    for name, value in STATED.items():
        before = cooling_rows(CoolingEnvironment(emissivity=0.9), source="default")
        after = cooling_rows(CoolingEnvironment(**{"emissivity": 0.9, name: value}), source="default")
        # in water, the pressure is no longer an assumption either; in still air, no flow turns turbulent, so that number is
        # an assumption only once the air moves
        expect = {"emissivity": 0, "fluid": 2, "critical_reynolds": 0, "velocity": 0}.get(name, 1)
        assert len(before) - len(after) == expect, name
    fan = "\n".join(cooling_rows(CoolingEnvironment(velocity=(2, 0, 0)), source="default"))
    assert "turbulent at a Reynolds number of 500000 (the default)" in fan and "The air is still" not in fan
    stated = "\n".join(cooling_rows(CoolingEnvironment(velocity=(2, 0, 0), critical_reynolds=1e5), source="default"))
    assert "turbulent" not in stated


def test_what_the_cooling_estimate_implies():
    still = cooling_rows(CoolingEnvironment(), source="engine")
    assert {TEXT[k] for k in ("cooling_films", "cooling_open_air", "cooling_gaps", "cooling_face_sizes")} <= set(still)
    # statements that are true of a plain thermal study only
    assert not {TEXT[k] for k in ("no_fluid", "conduction_only", "no_radiation", "cooling_uniform_flow", "cooling_view")} & set(still)
    fan = cooling_rows(CoolingEnvironment(velocity=(2, 0, 0), emissivity=0.9), source="engine")
    assert {TEXT["cooling_uniform_flow"], TEXT["cooling_view"]} <= set(fan)
    other = cooling_rows(CoolingEnvironment(), type_="thermal")
    assert not any("air" in t.lower().split() for t in other) and TEXT["conduction_only"] in other and TEXT["no_radiation"] in other
