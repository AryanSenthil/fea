"""The refusal of a CalculiX run and the answer ``fea.ccx.solve.refusals`` gives before it are the same lines.

The codes are read from the source of the step writers and of the contact writer, so a writer that gains a refusal
fails here until the list before the run knows it and a study that meets it stands in ``CASES``. No CalculiX run.
"""

from __future__ import annotations

import ast
import copy
import inspect
import pickle

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h
from test_contact_cards import pair, study_with, welded
from test_new_inputs import ALU, T_REF, X0, X1, ids, study

from fea.ccx import bc, contact, steps_linear, steps_nonlinear
from fea.ccx import solve as solve_module
from fea.ccx.refusal import WRONG_WRITER, Refusal, raise_first
from fea.ccx.solve import HANDLED_INPUTS, SAID_BY_THE_CALLER, refusals, run_refusals
from fea.core.errors import InputError, NotSupportedError
from fea.core.study import Fixed, ModalOptions
from fea.core.testing import box_mesh
from fea.studies.run import LINEAR_INPUTS, supported

#: The modules that write the steps of a deck and refuse what CalculiX cannot do with a study.
WRITERS = (steps_linear, steps_nonlinear, contact)
BOX = box_mesh((0.1, 0.02, 0.02), (2, 1, 1))
FIX = {"kind": "fixed", "faces": ids(X0)}
PULL = {"kind": "force", "faces": ids(X1), "vector": [100.0, 0.0, 0.0]}
HOT = {"kind": "fixed_temperature", "faces": ids(X0), "temperature": 350.0}
WARM = {"kind": "temperature_change", "delta": 10.0}
RAMP = [{"name": "a", "points": [[0, 0], [1, 1]]}]
TOUCH = {"kind": "bonded", "faces_a": ids(X0), "faces_b": ids(X1)}
HELD = Fixed(faces=h.faces(1))  # a face of the lower one of the two blocks


def heating(start=T_REF, **transient):
    """The fields of a transient thermal study that starts at ``start`` K."""
    return {"thermal": [HOT], "thermal_options": {"transient": True, "initial_temperature": start},
            "transient": {"duration": 10.0, **transient}}


def one_body(kind="static", **fields):
    return study(kind, **fields), BOX, {1: ALU}


class LoadedModal(ModalOptions):
    """The modal options with the switch for the frequencies under load, until ``fea.core.study`` has it."""

    prestress: bool = True


def loaded_part(**fields):
    spec, mesh, materials = one_body("modal", supports=[FIX], **fields)
    return spec.model_copy(update={"modal": LoadedModal()}), mesh, materials


def two_bodies(contacts, **fields):
    spec, materials = study_with(contacts, **fields)
    return spec, h.two_blocks(), materials


#: Code of a refusal -> a study that meets it first, with its mesh and materials.
CASES = {
    "ccx_contact_in_linear_study": lambda: one_body(supports=[FIX], loads=[PULL], contacts=[TOUCH]),
    "ccx_thermal_load_in_buckling": lambda: one_body("buckling", supports=[FIX], loads=[PULL, WARM]),
    "ccx_thermal_load_in_prestress": lambda: loaded_part(loads=[PULL, WARM]),
    "prestress_nonlinear_state": lambda: loaded_part(loads=[PULL], nonlinear={"initial_increment": 0.05}),
    "explicit_thermal": lambda: one_body("thermal", **heating(scheme="explicit")),
    "ccx_temperature_from": lambda: one_body("thermal_stress", supports=[FIX], thermal=[HOT], temperature_from="earlier"),
    "ccx_temperature_change_on_field": lambda: one_body("thermal_stress", supports=[FIX], thermal=[HOT], loads=[WARM]),
    "ccx_initial_not_stress_free": lambda: one_body("thermal_stress", supports=[FIX], **heating(T_REF + 7.0)),
    "ccx_input_not_supported": lambda: one_body("nonlinear_static", supports=[FIX], loads=[PULL], nonlinear={"arc_length": True}),
    "temperature_histories": lambda: one_body("quasi_static", supports=[FIX], loads=[WARM, {**WARM, "amplitude": "a"}], amplitudes=RAMP,
                                              transient={"duration": 1.0}),
    "ccx_scheme_not_supported": lambda: one_body("quasi_static", supports=[FIX], loads=[PULL],
                                                 transient={"duration": 1.0, "scheme": "explicit"}),
    "ccx_direct_in_quasi_static": lambda: one_body("quasi_static", supports=[FIX], loads=[PULL], transient={"duration": 1.0},
                                                   solver={"extra": {"ccx_direct": True}}),
    "explicit_beta_damping": lambda: one_body("dynamic", supports=[FIX], loads=[PULL],
                                              transient={"duration": 1e-4, "scheme": "explicit", "rayleigh_beta": 1e-7}),
    "ccx_mortar_contact": lambda: two_bodies([pair()], extra={"ccx_contact_type": "mortar"}),
    "ccx_mortar_in_dynamics": lambda: two_bodies([pair()], study_type="dynamic",
                                                 extra={"ccx_contact_type": "mortar", "ccx_contact_allow_mortar": True}),
    "ccx_tied_contact_type": lambda: two_bodies([pair("bonded")], extra={"ccx_contact_type": "node_to_surface",
                                                                         "ccx_contact_bonded_method": "tied_contact"}),
}
#: Refusals that depend on the mesh: a bonded contact on shared nodes is not written, so without the mesh nothing is said.
NEEDS_THE_MESH = {"ccx_tied_contact_type"}
#: Studies the writers take, one per case family: nothing may be refused for them.
FINE = {
    "static": lambda: one_body(supports=[FIX], loads=[PULL, WARM]),
    "buckling": lambda: one_body("buckling", supports=[FIX], loads=[PULL]),
    "frequencies under load": lambda: loaded_part(loads=[PULL]),
    "transient thermal": lambda: one_body("thermal", **heating()),
    "thermal stress": lambda: one_body("thermal_stress", supports=[FIX], thermal=[HOT]),
    "transient thermal stress": lambda: one_body("thermal_stress", supports=[FIX], **heating()),
    "nonlinear static": lambda: one_body("nonlinear_static", supports=[FIX], loads=[PULL]),
    "quasi-static": lambda: one_body("quasi_static", supports=[FIX], loads=[WARM, WARM], transient={"duration": 1.0}),
    "explicit dynamics": lambda: one_body("dynamic", supports=[FIX], loads=[PULL],
                                          transient={"duration": 1e-4, "scheme": "explicit", "rayleigh_alpha": 5.0}),
    "contact pair": lambda: two_bodies([pair()], supports=[HELD]),
    "node-to-face pair in dynamics": lambda: two_bodies([pair()], study_type="dynamic", supports=[HELD],
                                                        extra={"ccx_contact_type": "node_to_surface"}),
    "tied contact": lambda: two_bodies([pair("bonded")], supports=[HELD], extra={"ccx_contact_bonded_method": "tied_contact"}),
}


def write(spec, mesh, materials):
    """The deck text from the step writer the run picks for this study."""
    return solve_module._step_text(spec, mesh, materials)


def codes_in(module) -> dict[str, list[int]]:
    """Code -> source lines, of every ``NotSupportedError(...)`` and ``Refusal(...)`` the module builds."""
    found: dict[str, list[int]] = {}
    for node in ast.walk(ast.parse(inspect.getsource(module))):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
        if name not in ("NotSupportedError", "Refusal"):
            continue
        where = f"{module.__name__}:{node.lineno}"
        given = [keyword.value for keyword in node.keywords if keyword.arg == "code"]
        assert given, f"{where}: a refusal without a code cannot be told from the others"
        if isinstance(given[0], ast.Constant):
            code = given[0].value
        else:  # a name of the module, such as WRONG_WRITER
            assert isinstance(given[0], ast.Name), f"{where}: the code must be a text or a constant of the module"
            code = getattr(module, given[0].id)
        assert isinstance(code, str) and code, where
        found.setdefault(code, []).append(node.lineno)
    return found


# ------------------------------------------------------------------------------- the source and the list
def test_every_refusal_of_the_writers_has_a_code_and_a_case():
    """A writer that gains a refusal fails here until ``CASES`` holds a study for it; the next test then asks the list."""
    in_source = {code: f"{module.__name__}:{lines[0]}" for module in WRITERS for code, lines in codes_in(module).items()}
    assert WRONG_WRITER in in_source  # handed a study of another writer: fea.ccx.solve picks the writer, so no run meets it
    missing = {code: where for code, where in in_source.items() if code not in CASES and code != WRONG_WRITER}
    assert not missing, f"refusals without a case in this file (and so not shown to be on the list before a run): {missing}"
    assert not set(CASES) - set(in_source), "cases for codes that no writer raises any more"
    assert len(in_source) >= 15  # the walk found them: 14 refusals and the wrong-writer code


@pytest.mark.parametrize("code", sorted(CASES))
def test_the_list_before_a_run_names_what_the_writer_raises(code):
    spec, mesh, materials = CASES[code]()
    with pytest.raises(NotSupportedError) as raised:
        write(spec, mesh, materials)
    assert raised.value.code == code
    exact = run_refusals(spec, mesh, materials)
    if code in NEEDS_THE_MESH:
        assert run_refusals(spec) == [] and refusals(spec) == [] and [r.code for r in refusals(spec, mesh, materials)] == [code]
    for listed in (exact,) if code in NEEDS_THE_MESH else (run_refusals(spec), exact):  # from the study alone, and with the model
        first = listed[0]
        assert isinstance(first, Refusal) and first.code == code and first.hint == raised.value.hint
        assert str(first) in raised.value.message  # the same words; refused inputs are joined into one message by the writer
    before = refusals(spec, mesh, materials)
    if code in SAID_BY_THE_CALLER:  # fea.studies.run states it with hints of its own; see the test below
        assert code not in [r.code for r in before]
    else:
        assert before[0].code == code and before[0] == listed[0] and before[0].hint


@pytest.mark.ccx
@pytest.mark.parametrize("code", sorted(set(CASES) - NEEDS_THE_MESH))  # the table is asked without the mesh
def test_the_support_table_says_no_for_it(code):
    """What ``fea.studies.run.supported`` answers for the same studies (it asks for the executable first)."""
    spec = CASES[code]()[0]
    cell = supported(spec)[spec.type.value]["ccx"]
    assert cell.status == "no", cell
    if code not in SAID_BY_THE_CALLER and code != "ccx_scheme_not_supported":  # these two it words itself
        assert str(refusals(spec)[0]) in cell.reason


@pytest.mark.parametrize("name", sorted(FINE))
def test_a_study_the_writers_take_is_not_refused(name):
    spec, mesh, materials = FINE[name]()
    assert run_refusals(spec) == [] and run_refusals(spec, mesh, materials) == [] and refusals(spec) == []
    text = write(spec, mesh, materials)
    assert "*STEP" in text and ("*CONTACT PAIR" in text) == bool(spec.contacts)


@pytest.mark.parametrize("kind", ["nonlinear_static", "dynamic"])
@pytest.mark.parametrize("type_", ["surface_to_surface", "node_to_surface", "mortar"])
def test_a_bonded_contact_on_shared_nodes_is_refused_nowhere(type_, kind):
    """Nothing is written for it, so no contact type stands in its way; the list without the mesh once refused such a study."""
    spec, materials = study_with([pair("bonded")], study_type=kind, supports=[HELD],
                                 extra={"ccx_contact_type": type_, "ccx_contact_bonded_method": "tied_contact"})
    mesh = welded(h.two_blocks(upper=(2, 2, 1)))
    assert refusals(spec) == [] and run_refusals(spec) == [] and run_refusals(spec, mesh, materials) == []
    text = write(spec, mesh, materials)
    assert "*STEP" in text and "*CONTACT PAIR" not in text
    if type_ != "surface_to_surface":  # off shared nodes the run refuses it, with its own code and hint
        apart = h.two_blocks()
        with pytest.raises(NotSupportedError) as raised:
            write(spec, apart, materials)
        assert raised.value.code == run_refusals(spec, apart, materials)[0].code and raised.value.hint


def test_a_study_that_is_wrong_on_any_backend_is_not_called_a_limit_of_calculix():
    """The writer raises an input error first, so the list says nothing."""
    spec, mesh, materials = one_body("nonlinear_static", supports=[FIX], loads=[WARM, {**WARM, "amplitude": "a"}], amplitudes=RAMP)
    with pytest.raises(InputError) as raised:
        write(spec, mesh, materials)
    assert raised.value.code == "amplitude_in_static" and run_refusals(spec, mesh, materials) == [] and run_refusals(spec) == []
    spec, materials = study_with([pair()], supports=[HELD], extra={"ccx_contact_type": "mortar"})
    mesh = welded(h.two_blocks(upper=(2, 2, 1)))
    with pytest.raises(InputError) as raised:
        write(spec, mesh, materials)
    assert raised.value.code == "conformal_interface" and run_refusals(spec, mesh, materials) == []


def test_the_refusals_of_the_card_writer_have_codes():
    """They depend on the mesh or on an input kind the contract does not have, so they are not on the list before a run."""
    assert set(codes_in(bc)) == {"ccx_support_kind", "ccx_oblique_displacement", "ccx_load_kind", "ccx_thermal_kind"}


def test_every_refusal_is_listed_not_only_the_first():
    twist = {"kind": "moment", "faces": ids(X1), "vector": [1.0, 0.0, 0.0]}
    spec = study("quasi_static", supports=[FIX], loads=[WARM, {**WARM, "amplitude": "a"}, twist], amplitudes=RAMP,
                 nonlinear={"load_stiffness": "none", "large_deformation": True}, transient={"duration": 1.0, "scheme": "explicit"},
                 solver={"extra": {"ccx_direct": True}})
    assert [r.code for r in refusals(spec)] == ["ccx_input_not_supported", "ccx_input_not_supported", "ccx_scheme_not_supported",
                                                "ccx_direct_in_quasi_static", "temperature_histories"]
    wall = study("dynamic", supports=[FIX], rigid_walls=[{"point": [0, 0, 0], "normal": [0, 0, 1]}],
                 transient={"duration": 1.0, "scheme": "explicit", "rayleigh_beta": 1e-7})
    assert [r.code for r in refusals(wall)] == ["input_not_supported", "explicit_beta_damping"]  # the run meets the first in its checks
    both = study("thermal_stress", supports=[FIX], loads=[WARM], temperature_from="earlier", contacts=[TOUCH], **heating(T_REF + 7.0, scheme="explicit"))
    assert [r.code for r in run_refusals(both)] == ["ccx_contact_in_linear_study", "explicit_thermal", "ccx_temperature_from",
                                                   "ccx_temperature_change_on_field", "ccx_initial_not_stress_free"]
    assert [r.code for r in refusals(both)] == [r.code for r in run_refusals(both)][1:]


def test_asking_does_not_fail_on_what_the_run_checks_later():
    """A wrong option or a selector that is not resolved yet is the business of the run's own checks, not of this list."""
    odd = study("quasi_static", supports=[FIX], transient={"duration": 1.0}, contacts=[TOUCH],
                solver={"extra": {"ccx_direct": "maybe", "ccx_contact_type": 7, "ccx_contact_allow_mortar": "yes", "ccx_nonsense": 1}})
    assert [r.code for r in refusals(odd)] == ["ccx_direct_in_quasi_static"]  # a value that is not false asks for it
    named = {"kind": "temperature_change", "delta": 5.0, "bodies": {"by": "name", "names": ["lid"]}}
    open_ = study("quasi_static", supports=[FIX], loads=[named, {**named, "amplitude": "a"}], amplitudes=RAMP, transient={"duration": 1.0})
    assert refusals(open_) == []
    assert refusals(study("modal", supports=[FIX])) == [] and refusals(study("thermal", thermal=[HOT])) == []


def test_a_refusal_is_its_text_with_the_code_and_the_hint_of_the_error():
    refusal = Refusal("it cannot do this", code="some_code", hint="do that")
    assert refusal == "it cannot do this" and "; ".join([refusal, "more"]) == "it cannot do this; more"
    for same in (copy.copy(refusal), copy.deepcopy(refusal), pickle.loads(pickle.dumps(refusal))):
        assert (same, same.code, same.hint) == ("it cannot do this", "some_code", "do that")
    error = refusal.error()
    assert isinstance(error, NotSupportedError) and (error.message, error.code, error.hint) == ("it cannot do this", "some_code", "do that")
    raise_first([])
    with pytest.raises(NotSupportedError) as raised:
        raise_first([refusal, Refusal("and not that", code="other")])
    assert raised.value.code == "some_code"


# ------------------------------------------------------------------------------- the routes a hint names
def test_the_stress_free_hint_names_only_routes_that_run():
    """Before, it sent the user to a thermal stress study on a stored field, which this path refuses (``ccx_temperature_from``)."""
    spec, mesh, materials = CASES["ccx_initial_not_stress_free"]()
    with pytest.raises(NotSupportedError) as raised:
        steps_linear.transient_thermal_steps(spec, mesh, materials)
    hint = raised.value.hint
    assert raised.value.code == "ccx_initial_not_stress_free" and "reference_temperature" in hint
    assert "'temperature_result'" in hint and "static study" in hint and "solver.backend 'inhouse'" in hint
    assert "thermal stress study on the field" not in hint
    # route 1: the two temperatures equal
    equal = spec.model_copy(update={"reference_temperature": spec.thermal_options.initial_temperature})
    assert run_refusals(equal) == [] and "*UNCOUPLED TEMPERATURE-DISPLACEMENT" in write(equal, mesh, materials)
    # route 2: a static study with the stored temperatures as a load, on CalculiX and in-house alike
    stored = study(supports=[FIX], loads=[{"kind": "temperature_result", "result_id": "earlier", "time": 4.0}])
    assert "loads.temperature_result" in HANDLED_INPUTS and "loads.temperature_result" in LINEAR_INPUTS
    assert run_refusals(stored) == []
    text = steps_linear.build_steps(stored, mesh, materials, temperatures={"earlier": np.linspace(300.0, 340.0, mesh.n_nodes)})
    assert "*TEMPERATURE" in text and "*STATIC" in text
    # route 3 is said to be the in-house backend's alone: this path refuses it, in the steady and in the transient writer
    for named in (study("thermal_stress", supports=[FIX], thermal=[HOT], temperature_from="earlier"),
                  study("thermal_stress", supports=[FIX], temperature_from="earlier", **heating())):
        assert [r.code for r in refusals(named)] == ["ccx_temperature_from"] and "inhouse" in refusals(named)[0].hint
        with pytest.raises(NotSupportedError) as raised:
            write(named, mesh, materials)
        assert raised.value.code == "ccx_temperature_from"
