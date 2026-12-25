"""The table of which engine takes which input is asked of the engines, complete, and changes only when somebody says so."""

import pytest

from fea.ccx.solve import HANDLED_INPUTS
from fea.core.study import ADDED_INPUTS, NONLINEAR_CONTROLS, StudyType, added_inputs
from fea.explicit.study_plan import FIELD_KEYS
from fea.nonlinear.study import HANDLED
from fea.studies.inputs import EXAMPLES, example, input_rows, table_markdown
from fea.studies.run import LINEAR_INPUTS

LINEAR, NONLINEAR, EXPLICIT, COOLING, CCX = ("the in-house linear solver", "the in-house nonlinear solver", "the in-house explicit solver",
                                            "the in-house cooling solver", "CalculiX")
#: Input -> engine -> the study types in which the engine refuses it by name. An engine that is not named takes it in every type
#: that the input has a meaning in and that the engine runs.
REFUSED = {
    "loads.temperature_linear": {CCX: {"buckling"}, EXPLICIT: {"quasi_static (explicit)", "dynamic (explicit)"}},
    "loads.temperature_result": {CCX: {"buckling"}, EXPLICIT: {"quasi_static (explicit)", "dynamic (explicit)"}},
    "rigid_walls": {CCX: {"quasi_static (implicit)", "dynamic (implicit)", "dynamic (explicit)"}},
    "general_contact": {CCX: {"quasi_static (implicit)", "dynamic (implicit)", "dynamic (explicit)"}},
    **{f"nonlinear.{name}": {CCX: {"dynamic (explicit)"}, EXPLICIT: {"quasi_static (explicit)", "dynamic (explicit)"}}
       for name in ("residual_tolerance", "correction_tolerance", "max_iterations")},
    "nonlinear.arc_length": {CCX: {"nonlinear_static"}},
    "nonlinear.load_stiffness": {CCX: {"nonlinear_static"}},
}


@pytest.fixture(scope="module")
def rows():
    return input_rows()


def test_every_added_input_has_an_example_that_uses_it_and_nothing_else():
    assert list(EXAMPLES) == list(ADDED_INPUTS)
    assert {n for n in ADDED_INPUTS if n.startswith("nonlinear.")} == {f"nonlinear.{n}" for n in NONLINEAR_CONTROLS}
    for name, (types, _) in EXAMPLES.items():
        for study_type in types:
            assert list(added_inputs(example(name, study_type))) == [name], (name, study_type)


def test_no_engine_lists_an_input_that_the_contract_does_not_have():
    """A renamed input would stay in an engine's list and be refused there without a hint of why."""
    for engine, handled in (("ccx", HANDLED_INPUTS), ("nonlinear", HANDLED), ("explicit", FIELD_KEYS), ("linear", LINEAR_INPUTS)):
        assert set(handled) <= set(ADDED_INPUTS), engine


@pytest.mark.parametrize("name", ADDED_INPUTS)
def test_who_refuses_what(rows, name):
    mine = [r for r in rows if r.name == name]
    refused: dict[str, set[str]] = {}
    for r in mine:
        assert r.status in ("yes", "no"), r
        if r.status == "no":
            assert r.reason, r
            refused.setdefault(r.engine, set()).add(r.study_type)
    assert refused == REFUSED.get(name, {})
    assert any(r.status == "yes" for r in mine), "no engine takes it at all"


def test_every_engine_is_in_the_table_and_the_text_has_every_row(rows):
    assert {r.engine for r in rows} == {LINEAR, NONLINEAR, EXPLICIT, COOLING, CCX}
    text = table_markdown().splitlines()
    assert len(text) == len(rows) + 2 and all(line.count("|") == 7 for line in text)
    assert not any(r.study_type == StudyType.MODAL.value and r.name.startswith("loads.") for r in rows)
