"""The text of the nonlinear, quasi-static and dynamic step cards, their options and input errors (no CalculiX run)."""

from __future__ import annotations

import math

import pytest
import test_steps_nonlinear_helpers as h

from fea.ccx import steps_nonlinear as sn
from fea.ccx.contact import ContactOptions
from fea.ccx.steps_nonlinear import NonlinearControls, NonlinearDeck, build_steps
from fea.core.errors import InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.study import (
    Amplitude,
    Contact,
    Displacement,
    Fixed,
    ForceLoad,
    NonlinearOptions,
    PressureLoad,
    TemperatureChange,
    TransientOptions,
)
from fea.core.testing import box_mesh

ELASTIC = Material(name="elastic", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0)
PLASTIC = Material(name="plastic", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, yield_strength=250e6)
MESH = box_mesh((0.1, 0.01, 0.01), (4, 1, 1))
FIXED = Fixed(faces=h.faces(1))
PULL = PressureLoad(faces=h.faces(2), magnitude=-1e6)


def study_of(study_type: str, material: Material = PLASTIC, **fields):
    fields.setdefault("supports", [FIXED])
    fields.setdefault("loads", [PULL])
    if study_type in ("quasi_static", "dynamic"):
        fields.setdefault("transient", TransientOptions(duration=2.0))
    return h.make_study(study_type, {1: material}, **fields), {1: material}


def build(study_type: str, material: Material = PLASTIC, *, controls=None, contact=None, **fields) -> NonlinearDeck:
    study, materials = study_of(study_type, material, **fields)
    return build_steps(study, MESH, materials, controls=controls, contact=contact)


# ---------------------------------------------------------------------------------- nonlinear static
def test_nonlinear_static_step_text():
    deck = build("nonlinear_static")
    assert deck.model_cards == ""
    assert deck.step_text == (
        "*STEP, NLGEOM, INC=500\n"
        "*STATIC\n"
        "0.1, 1.0, 1e-06, 1.0\n"
        "*BOUNDARY\nNF1, 1, 3\n"
        "*DSLOAD\nSF2, P, -1000000.0\n"
        "*NODE FILE\nU, RF\n"
        "*EL FILE\nS, E, PEEQ\n"
        "*NODE PRINT, NSET=NF1, TOTALS=ONLY\nRF\n"
        "*EL PRINT, ELSET=EALL, TOTALS=ONLY\nELSE\n"
        "*END STEP\n"
    )
    assert deck.text == deck.model_cards + deck.step_text


def test_increment_options_and_large_deformation_switch():
    options = NonlinearOptions(large_deformation=False, initial_increment=0.05, min_increment=1e-4, max_increment=0.2, max_increments=40)
    text = build("nonlinear_static", nonlinear=options).step_text
    assert text.startswith("*STEP, NLGEOM=NO, INC=40\n*STATIC\n0.05, 1.0, 0.0001, 0.2\n")
    with pytest.raises(InputError) as err:
        build("nonlinear_static", nonlinear=NonlinearOptions(initial_increment=0.5, max_increment=0.2))
    assert err.value.code == "bad_increments"


def test_plastic_strain_is_requested_only_when_there_is_plasticity():
    assert "S, E, PEEQ" in build("nonlinear_static").step_text
    assert "PEEQ" not in build("nonlinear_static", ELASTIC).step_text
    assert "PEEQ" not in build("nonlinear_static", nonlinear=NonlinearOptions(plasticity=False)).step_text


def test_controls_are_written_only_when_changed():
    assert "*CONTROLS" not in build("nonlinear_static").step_text
    controls = NonlinearControls(direct=True, output_frequency=5, ip_output=True, residual_tolerance=1e-4, max_iterations=30,
                                 max_cutbacks=8, line_search_min=0.5)
    text = build("nonlinear_static", controls=controls).step_text
    assert "*STATIC, DIRECT\n" in text
    assert "*CONTROLS, PARAMETERS=TIME INCREMENTATION\n4, 8, 9, 30, 10, 4, , 8, ,\n0.25, 0.5, 0.75, 0.85, , , 1.5,\n" in text
    assert "*CONTROLS, PARAMETERS=FIELD\n0.0001, 0.01, , , 0.02, 1e-05, 0.001, 1e-08\n" in text
    assert "LINE SEARCH" not in text  # line search exists for face-to-face contact only
    assert "*NODE FILE, FREQUENCY=5\n" in text and "*EL PRINT, ELSET=EALL, TOTALS=ONLY, FREQUENCY=5\n" in text
    assert "*EL PRINT, ELSET=EALL, FREQUENCY=5\nS, E, PEEQ\n" in text
    assert sn.controls_cards(controls, face_to_face_contact=True).endswith("*CONTROLS, PARAMETERS=LINE SEARCH\n, 1.01, 0.5, ,\n")


def test_controls_from_the_study():
    study, materials = study_of("nonlinear_static")
    study.solver.extra.update({"ccx_direct": True, "ccx_max_cutbacks": 9, "ccx_contact_type": "node_to_surface", "other": 1})
    controls = sn.nonlinear_controls(study)
    assert controls.direct and controls.max_cutbacks == 9 and controls.output_frames == sn.DEFAULT_OUTPUT_FRAMES
    assert "*STATIC, DIRECT\n" in build_steps(study, MESH, materials).step_text


@pytest.mark.parametrize("bad", [{"hht_alpha": 0.1}, {"hht_alpha": -0.5}, {"output_frequency": 0}, {"residual_tolerance": -1.0},
                                 {"max_iterations": 0}, {"dynamic_max_increment": 0.0}])
def test_bad_controls_are_refused(bad):
    with pytest.raises(InputError):
        NonlinearControls(**bad)


def test_nonlinear_static_takes_no_amplitudes():
    history = Amplitude(name="ramp", points=[(0.0, 0.0), (1.0, 1.0)])
    with pytest.raises(InputError) as err:
        build("nonlinear_static", loads=[PressureLoad(faces=h.faces(2), magnitude=-1e6, amplitude="ramp")], amplitudes=[history])
    assert err.value.code == "amplitude_in_static" and "quasi_static" in err.value.hint


def test_contact_cards_are_split_between_model_and_step():
    mesh = h.two_blocks()
    materials = {1: PLASTIC, 2: PLASTIC}
    study = h.make_study("nonlinear_static", materials, supports=[Fixed(faces=h.faces(5))],
                         loads=[PressureLoad(faces=h.faces(12), magnitude=1e6)],
                         contacts=[Contact(kind="frictional", faces_a=h.faces(6), faces_b=h.faces(11), friction=0.2)])
    deck = build_steps(study, mesh, materials, controls=NonlinearControls(line_search_max=2.0))
    assert "*CONTACT PAIR" in deck.model_cards and "*CONTACT PAIR" not in deck.step_text
    assert "*CONTACT FILE\nCDIS, CSTR\n*CONTACT PRINT, SLAVE=SF11, MASTER=SF6\nCF\n" in deck.step_text
    assert "*CONTROLS, PARAMETERS=LINE SEARCH\n, 2.0, 0.25, ,\n" in deck.step_text
    # node-to-face contact has no line search
    deck = build_steps(study, mesh, materials, controls=NonlinearControls(line_search_max=2.0),
                       contact=ContactOptions(type="node_to_surface"))
    assert "LINE SEARCH" not in deck.step_text


# ------------------------------------------------------------------------------------- amplitudes
def test_amplitude_cards():
    history = [Amplitude(name="up and down", points=[(0.0, 0.0), (0.7, 1.0), (2.0, 0.0)]),
               Amplitude(name="späte Last", points=[(0.0, 0.0), (0.25, 0.1), (0.5, 0.2), (1.0, 1.0), (2.0, 1.0)])]
    study, _ = study_of("quasi_static", amplitudes=history)
    assert sn.amplitude_cards(study) == (
        "** AMP1 = amplitude 'up and down'\n"
        "*AMPLITUDE, NAME=AMP1\n"
        "0.0, 0.0, 0.7, 1.0, 2.0, 0.0\n"
        "** AMP2 = amplitude 'sp?te Last'\n"
        "*AMPLITUDE, NAME=AMP2\n"
        "0.0, 0.0, 0.25, 0.1, 0.5, 0.2\n"
        "1.0, 1.0, 2.0, 1.0\n"
    )
    assert "*AMPLITUDE, NAME=AMP1, TIME=TOTAL TIME\n" in sn.amplitude_cards(study, total_time=True)
    assert sn.amplitude_name(0) == "AMP1"


@pytest.mark.parametrize(("points", "code"), [([], "empty_amplitude"), ([(0.0, 0.0), (1.0, 1.0), (1.0, 0.0)], "amplitude_order"),
                                              ([(-1.0, 0.0), (1.0, 1.0)], "amplitude_order")])
def test_bad_amplitudes(points, code):
    study, _ = study_of("quasi_static", amplitudes=[Amplitude(name="bad", points=points)])
    with pytest.raises(InputError) as err:
        sn.amplitude_cards(study)
    assert err.value.code == code


def test_output_times_merge_frames_and_amplitude_corners():
    history = Amplitude(name="hat", points=[(0.0, 0.0), (0.7, 1.0), (1.0, 0.5), (2.0, 0.0)])
    study, _ = study_of("quasi_static", amplitudes=[history], transient=TransientOptions(duration=2.0, output_interval=0.5))
    assert sn.output_times(study) == pytest.approx([0.5, 0.7, 1.0, 1.5, 2.0])
    study, _ = study_of("quasi_static", transient=TransientOptions(duration=2.0))
    assert sn.output_times(study) == pytest.approx([0.1 * k for k in range(1, 21)])
    assert sn.output_times(study, NonlinearControls(output_frames=4)) == pytest.approx([0.5, 1.0, 1.5, 2.0])
    study, _ = study_of("quasi_static", transient=TransientOptions(duration=1.0, output_interval=0.3))
    assert sn.output_times(study) == pytest.approx([0.3, 0.6, 0.9, 1.0])  # the end is always a frame
    assert sn.time_point_cards([0.5, 1.0]) == "*TIME POINTS, NAME=TPOUT\n0.5, 1.0\n"


# ------------------------------------------------------------------------------------ quasi-static
def test_quasi_static_event_of_a_nonlinear_model_is_one_step_with_time_points():
    history = Amplitude(name="hat", points=[(0.0, 0.0), (0.7, 1.0), (2.0, 0.0)])
    deck = build("quasi_static", amplitudes=[history], transient=TransientOptions(duration=2.0, initial_increment=0.3, output_interval=0.5),
                 loads=[PressureLoad(faces=h.faces(2), magnitude=-1e6, amplitude="hat")],
                 supports=[FIXED, Displacement(faces=h.faces(4), uy=1e-5, amplitude="hat")])
    assert deck.model_cards == (
        "** AMP1 = amplitude 'hat'\n*AMPLITUDE, NAME=AMP1\n0.0, 0.0, 0.7, 1.0, 2.0, 0.0\n"
        "*TIME POINTS, NAME=TPOUT\n0.5, 0.7, 1.0, 1.5, 2.0\n"
    )
    text = deck.step_text
    assert text.startswith("*STEP, NLGEOM, INC=500\n*STATIC\n0.3, 2.0, 2e-06, 2.0\n")
    assert text.count("*STEP") == 1
    assert "*DSLOAD, AMPLITUDE=AMP1\nSF2, P, -1000000.0\n" in text
    assert "*BOUNDARY, AMPLITUDE=AMP1\nNF4, 2, 2, 1e-05\n" in text
    for keyword in ("*NODE FILE", "*EL FILE", "*NODE PRINT, NSET=NF1, TOTALS=ONLY", "*EL PRINT, ELSET=EALL, TOTALS=ONLY"):
        assert f"{keyword}, TIME POINTS=TPOUT\n" in text
    assert sn.quasi_static_steps(*study_of("quasi_static")[:1], MESH, {1: PLASTIC}).startswith("*STEP, NLGEOM, INC=500\n*STATIC\n")


def test_quasi_static_default_increment_is_a_tenth_of_the_event():
    assert "*STATIC\n0.2, 2.0, 2e-06, 2.0\n" in build("quasi_static").step_text


def test_quasi_static_event_of_a_linear_model_is_one_linear_step_per_frame():
    history = Amplitude(name="hat", points=[(0.0, 0.0), (0.7, 1.0), (2.0, 0.0)])
    deck = build("quasi_static", ELASTIC, amplitudes=[history], nonlinear=NonlinearOptions(large_deformation=False),
                 transient=TransientOptions(duration=2.0, output_interval=0.5),
                 loads=[PressureLoad(faces=h.faces(2), magnitude=-1e6, amplitude="hat"), ForceLoad(faces=h.faces(4), vector=(0.0, 30.0, 0.0))])
    assert "*AMPLITUDE, NAME=AMP1, TIME=TOTAL TIME\n" in deck.model_cards
    assert "*AMPLITUDE, NAME=AMPRAMP, TIME=TOTAL TIME\n0., 0., 2.0, 1.\n" in deck.model_cards
    assert "*TIME POINTS" not in deck.model_cards
    steps = deck.step_text.split("*END STEP\n")[:-1]
    assert len(steps) == 5  # frames at 0.5, 0.7, 1.0, 1.5, 2.0
    assert [s.splitlines()[2] for s in steps] == ["0.5, 0.5", "0.2, 0.2", "0.3, 0.3", "0.5, 0.5", "0.5, 0.5"]
    assert all(s.startswith("*STEP, NLGEOM=NO\n*STATIC\n") and "*NODE FILE\nU, RF\n" in s for s in steps)
    assert "*DSLOAD, AMPLITUDE=AMP1\n" in steps[0] and "*CLOAD, AMPLITUDE=AMPRAMP\n" in steps[0]
    assert all("*DSLOAD" not in s and "*BOUNDARY" not in s for s in steps[1:])  # loads and supports stay in force


def test_what_counts_as_a_linear_model():
    small = NonlinearOptions(large_deformation=False)
    study, materials = study_of("quasi_static", ELASTIC, nonlinear=small)
    assert sn.is_linear_model(study, MESH, materials)
    assert not sn.is_linear_model(*_with_mesh(study_of("quasi_static", ELASTIC)))  # large deformation is on by default
    assert not sn.is_linear_model(*_with_mesh(study_of("quasi_static", PLASTIC, nonlinear=small)))
    assert sn.is_linear_model(*_with_mesh(study_of("quasi_static", PLASTIC, nonlinear=NonlinearOptions(large_deformation=False, plasticity=False))))
    mesh = h.two_blocks()
    both = {1: ELASTIC, 2: ELASTIC}
    for kind, linear in (("bonded", True), ("frictionless", False)):
        study = h.make_study("quasi_static", both, contacts=[Contact(kind=kind, faces_a=h.faces(6), faces_b=h.faces(11))],
                             transient=TransientOptions(duration=1.0), nonlinear=small)
        assert sn.is_linear_model(study, mesh, both) is linear
    assert not sn.is_linear_model(study, mesh, both, ContactOptions(bonded_method="tied_contact"))


def _with_mesh(study_and_materials):
    study, materials = study_and_materials
    return study, MESH, materials


def test_quasi_static_refusals():
    with pytest.raises(NotSupportedError, match="fixed increments"):
        build("quasi_static", controls=NonlinearControls(direct=True))
    with pytest.raises(NotSupportedError, match="implicitly"):
        build("quasi_static", transient=TransientOptions(duration=1.0, scheme="explicit"))
    study, materials = study_of("nonlinear_static")
    with pytest.raises(InputError) as err:
        sn.quasi_static_steps(study, MESH, materials)
    assert err.value.code == "no_transient"


def test_temperature_history_gets_its_own_table():
    """CalculiX scales the temperature; the table makes the change follow the amplitude (checked in the pipeline tests)."""
    history = Amplitude(name="heat", points=[(0.0, 0.0), (1.0, 1.0), (2.0, 0.5)])
    deck = build("quasi_static", amplitudes=[history], loads=[PULL, TemperatureChange(delta=100.0, amplitude="heat")])
    final = 293.15 + 100.0
    assert "*AMPLITUDE, NAME=AMPT2\n" in deck.model_cards
    table = deck.model_cards.split("*AMPLITUDE, NAME=AMPT2\n")[1].splitlines()[0]
    values = [float(x) for x in table.split(",")]
    assert values == pytest.approx([0.0, 293.15 / final, 1.0, 1.0, 2.0, (293.15 + 50.0) / final])
    assert "*TEMPERATURE, AMPLITUDE=AMPT2\n" in deck.step_text
    assert "*INITIAL CONDITIONS, TYPE=TEMPERATURE\n" in deck.model_cards
    # without an amplitude CalculiX ramps the temperature from its initial value by itself
    deck = build("quasi_static", loads=[TemperatureChange(delta=100.0)])
    assert "*TEMPERATURE\n" in deck.step_text and "AMPT" not in deck.model_cards


# ----------------------------------------------------------------------------------------- dynamic
def test_implicit_dynamic_step_text():
    deck = build("dynamic", transient=TransientOptions(duration=2e-4, initial_increment=1e-6, output_interval=5e-5, rayleigh_alpha=10.0))
    assert deck.model_cards == "*TIME POINTS, NAME=TPOUT\n5e-05, 0.0001, 0.00015, 0.0002\n*DAMPING, ALPHA=10.0, BETA=0.0\n"
    text = deck.step_text
    # INC: four times the increments the event needs at its initial size, plus two per time point
    increments = sn.DYNAMIC_INC_SAFETY * math.ceil(2e-4 / 1e-6) + 2 * 4
    assert text.startswith(f"*STEP, NLGEOM, INC={increments}\n*DYNAMIC, ALPHA=-0.05\n1e-06, 0.0002, 2e-10, 1e-06\n")
    assert "*NODE FILE, TIME POINTS=TPOUT\nU, V, RF\n" in text
    assert "*EL PRINT, ELSET=EALL, TOTALS=ONLY, TIME POINTS=TPOUT\nELSE, ELKE\n" in text
    assert "*DSLOAD\nSF2, P, -1000000.0\n" in text  # no amplitude: the full load from time zero
    assert sn.dynamic_steps(*study_of("dynamic")[:1], MESH, {1: PLASTIC}).startswith("*STEP, NLGEOM, INC=")


def test_implicit_dynamic_options():
    transient = TransientOptions(duration=1e-3)
    text = build("dynamic", transient=transient).step_text
    assert "*DYNAMIC, ALPHA=-0.05\n1e-05, 0.001, 1e-09, 1e-05\n" in text  # a hundred increments, none larger
    text = build("dynamic", transient=transient, controls=NonlinearControls(hht_alpha=-0.3, dynamic_max_increment=5e-5)).step_text
    assert "*DYNAMIC, ALPHA=-0.3\n1e-05, 0.001, 1e-09, 5e-05\n" in text
    deck = build("dynamic", transient=transient, controls=NonlinearControls(direct=True))
    assert "*DYNAMIC, DIRECT, ALPHA=-0.05\n1e-05, 0.001\n" in deck.step_text
    assert "*NODE FILE, FREQUENCY=5\n" in deck.step_text and "*TIME POINTS" not in deck.model_cards
    with pytest.raises(InputError) as err:
        build("dynamic", transient=TransientOptions(duration=1e-3, initial_increment=1.0))
    assert err.value.code == "bad_increments"


def test_explicit_dynamic_step_text():
    material = Material(name="steel", youngs_modulus=200e9, poisson_ratio=0.0, density=7800.0)
    transient = TransientOptions(duration=1e-4, output_interval=1e-5, scheme="explicit", rayleigh_alpha=5.0)
    study, materials = study_of("dynamic", material, transient=transient)
    estimate = sn.explicit_increment_estimate(MESH, materials)
    deck = build_steps(study, MESH, materials)
    assert deck.model_cards == "*DAMPING, ALPHA=5.0, BETA=0.0\n"
    lines = deck.step_text.splitlines()
    assert lines[0] == f"*STEP, NLGEOM, INC={sn.DYNAMIC_INC_SAFETY * math.ceil(1e-4 / estimate)}"
    assert lines[1] == "*DYNAMIC, EXPLICIT" and lines[2] == f"{sn._fmt(estimate)}, 0.0001"
    every = round(1e-5 / estimate)
    assert f"*NODE FILE, FREQUENCY={every}\nU, V, RF\n" in deck.step_text
    assert "*CONTROLS" not in deck.step_text
    # a smallest increment switches on CalculiX's selective mass scaling
    scaled = build_steps(study, MESH, materials, controls=NonlinearControls(explicit_min_increment=2e-7, explicit_output_every=10))
    assert scaled.step_text.splitlines()[2].endswith(", 0.0001, 2e-07") and "FREQUENCY=10\n" in scaled.step_text
    assert len(sn.explicit_notes()) >= 5


def test_wave_speed_and_transit_time():
    material = Material(name="steel", youngs_modulus=200e9, poisson_ratio=0.0, density=7800.0)
    assert sn.wave_speed(material) == pytest.approx(math.sqrt(200e9 / 7800.0))
    assert sn.wave_speed(ELASTIC) == pytest.approx(math.sqrt(200e9 * 0.7 / (1.3 * 0.4 * 7800.0)))
    transit = sn.element_transit_time(MESH, {1: material})
    # the smallest altitude of a tetrahedron cannot exceed the 0.01 m side of the bar
    assert 0.2 * 0.01 < transit * sn.wave_speed(material) <= 0.01
    double = box_mesh((0.2, 0.02, 0.02), (4, 1, 1))
    assert sn.element_transit_time(double, {1: material}) == pytest.approx(2.0 * transit)
    assert sn.explicit_increment_estimate(MESH, {1: material}) == pytest.approx(sn.EXPLICIT_STEP_FACTOR * transit)


def test_dynamic_refusals():
    study, materials = study_of("nonlinear_static")
    with pytest.raises(InputError) as err:
        sn.dynamic_steps(study, MESH, materials)
    assert err.value.code == "no_transient"
    with pytest.raises(InputError) as err:
        build("dynamic", transient=TransientOptions(duration=1e-3, rayleigh_alpha=-1.0))
    assert err.value.code == "bad_damping"


# ---------------------------------------------------------------------------------------- dispatch
@pytest.mark.parametrize("study_type", ["static", "modal", "buckling", "thermal", "thermal_stress"])
def test_other_study_types_are_not_supported(study_type):
    study = h.make_study(study_type, {1: ELASTIC}, supports=[FIXED])
    with pytest.raises(NotSupportedError) as err:
        build_steps(study, MESH, {1: ELASTIC})
    assert "steps_linear" in err.value.hint


def test_wrappers_return_the_step_text_of_build_steps():
    study, materials = study_of("nonlinear_static")
    assert sn.nonlinear_static_step(study, MESH, materials) == build_steps(study, MESH, materials).step_text
    study, materials = study_of("quasi_static")
    assert sn.quasi_static_steps(study, MESH, materials) == build_steps(study, MESH, materials).step_text
    study, materials = study_of("dynamic")
    assert sn.dynamic_steps(study, MESH, materials) == build_steps(study, MESH, materials).step_text


def test_missing_material_is_an_input_error():
    study, _ = study_of("nonlinear_static")
    with pytest.raises(InputError) as err:
        build_steps(study, MESH, {})
    assert err.value.code == "missing_material"


def test_describe():
    study, materials = study_of("dynamic", transient=TransientOptions(duration=1e-3, scheme="explicit"))
    info = sn.describe(study, MESH, materials)
    assert info["type"] == "dynamic" and info["scheme"] == "explicit" and info["plasticity"] and info["large_deformation"]
    assert info["explicit_increment_estimate"] == pytest.approx(sn.EXPLICIT_STEP_FACTOR * info["element_transit_time"])


def test_decks_fit_the_calculix_limits():
    """No line over 132 characters, no number over 20, ASCII only, even with awkward times."""
    history = Amplitude(name="odd", points=[(0.0, 0.0), (1.0 / 3.0, 1.0 / 7.0), (2.0 / 3.0, -1.0 / 9.0), (1.0, 1.0e-7 / 3.0)])
    decks = [
        build("quasi_static", amplitudes=[history], transient=TransientOptions(duration=1.0, output_interval=1.0 / 37.0),
              loads=[PressureLoad(faces=h.faces(2), magnitude=-1e6 / 3.0, amplitude="odd"), TemperatureChange(delta=100.0 / 3.0, amplitude="odd")]),
        build("quasi_static", ELASTIC, amplitudes=[history], nonlinear=NonlinearOptions(large_deformation=False),
              transient=TransientOptions(duration=1.0, output_interval=1.0 / 37.0),
              loads=[PressureLoad(faces=h.faces(2), magnitude=-1e6 / 3.0, amplitude="odd")]),
        build("dynamic", transient=TransientOptions(duration=1e-3 / 3.0, initial_increment=1e-6 / 3.0, output_interval=1e-5 / 7.0,
                                                    rayleigh_alpha=1.0 / 3.0, rayleigh_beta=1e-7 / 3.0)),
    ]
    for deck in decks:
        for line in deck.text.splitlines():
            assert len(line) <= 132 and line.isascii(), line
            if not line.startswith("*"):
                assert all(len(field.strip()) <= 20 for field in line.split(",")), line
