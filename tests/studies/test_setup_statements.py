"""What a result does not show by itself is stated with the study: supports on edges, the bounce of a loose part, a temperature without a unit."""

import re

import pytest

from fea.core.results import Provenance
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.explicit.extras import default_of
from fea.studies.assumptions import (
    ENGINE_ASSUMPTIONS,
    collect_assumptions,
    given_options,
)
from fea.studies.extras import option_tables
from fea.studies.preflight import check_study

F = {"by": "id", "ids": [1]}
EDGE = {"kind": "edge_displacement", "edges": {"faces_a": F, "faces_b": {"by": "id", "ids": [5]}}, "uz": 0.0}


def texts(kind="static", **more):
    if kind == "dynamic":
        more = {"transient": {"duration": 1e-3, "scheme": "explicit"}, **more}
    study = StudySpec.model_validate({"name": "s", "type": kind, "materials": [{"material": "steel"}], **more})
    return " ".join(a.text for a in collect_assumptions(study, mesh=box_mesh((1.0, 1.0, 0.1), (2, 2, 1))))


@pytest.mark.parametrize(("supports", "said"), [([EDGE], True), ([EDGE, {"kind": "fixed", "faces": F}], False), ([], False)])
def test_a_part_held_along_edges_only(supports, said):
    assert ("held along edges only" in texts("modal", supports=supports)) == said


def test_the_bounce_of_a_loose_part():
    wall = {"rigid_walls": [{"point": [0, 0, -0.01], "normal": [0, 0, 1]}], "initial_velocity": [{"velocity": [0, 0, -1]}]}
    said = "bounce of one loose part"
    assert said in texts("dynamic", **wall)
    assert said in texts("dynamic", **wall, solver={"extra": {"explicit_dt_safety": 0.45}})  # half the step does not cure the scatter
    assert said not in texts("dynamic", initial_velocity=wall["initial_velocity"])  # nothing to bounce on
    assert said not in texts("dynamic", **wall, supports=[{"kind": "fixed", "faces": F}])  # it is held


@pytest.mark.parametrize("share", [None, 0.8, 0.45])
def test_the_bounce_statement_does_not_stand_in_for_the_time_step_the_owner_gave(share):
    """A row that names an option takes the place of the owner's row for it, so the advice must not name the option."""
    study = StudySpec.model_validate({
        "name": "s", "type": "dynamic", "materials": [{"material": "steel"}], "transient": {"duration": 1e-3, "scheme": "explicit"},
        "rigid_walls": [{"point": [0, 0, -0.01], "normal": [0, 0, 1]}], "initial_velocity": [{"velocity": [0, 0, -1]}],
        "solver": {"extra": {} if share is None else {"explicit_dt_safety": share}}})
    rows = collect_assumptions(study, mesh=box_mesh((1.0, 1.0, 0.1), (2, 2, 1)))
    bounce = [a.text for a in rows if "bounce of one loose part" in a.text]
    assert len(bounce) == 1  # the figures in it are measured by test_loose_rebound.py
    assert "within 1 % for ten hits" in bounce[0] and "24 %" not in bounce[0] and "3.3 %" not in bounce[0]
    assert default_of("explicit_dt_safety") == 0.9
    if share is None:
        assert not any("solver.extra" in a.text for a in rows)  # nothing was given there
    given = [(a.source, a.text) for a in rows + given_options(study, "explicit", rows) if "explicit_dt_safety" in a.text]
    assert [source for source, _ in given] == ([] if share is None else ["owner"])
    assert all(text.startswith(f"solver.extra['explicit_dt_safety'] is {share} (as given; 0.9 by default)") for _, text in given)


def test_no_fixed_statement_hides_an_option_that_was_given():
    """The same for the options of every engine. The two rows of the reversed buckling loads are about their own option; neither is the owner's,
    so the row with the number that was asked for stands beside them."""
    keys = {key for table in option_tables().values() for key in table}
    naming = {(e.key, key) for e in ENGINE_ASSUMPTIONS for key in keys if re.search(rf"\b{re.escape(key)}\b", e.text)}
    assert "explicit_dt_safety" in keys
    assert naming == {("buckling_one_way", "buckling_negative_modes"), ("buckling_both_ways", "buckling_negative_modes")}
    assert not [e.key for e in ENGINE_ASSUMPTIONS if e.source == "owner" and any(key in e.text for key in keys)]


#: Values away from the default for options whose default does not say what they take.
VALUES = {"nl_rule_points": 15, "ccx_dynamic_max_increment": 3.21e-4, "small_system_dofs": 8000}
RUNS = [("linear", "static", {"integration": "full"}), ("linear", "buckling", {}), ("linear", "modal", {}), ("linear", "static", {"device": "gpu"}),
        ("nonlinear", "nonlinear_static", {"integration": "full"}), ("cooling", "electronics_cooling", {}), ("ccx", "static", {}), ("ccx", "dynamic", {}),
        ("ccx", "nonlinear_static", {}), ("ccx", "buckling", {})]


@pytest.mark.parametrize(("engine", "kind", "solver"), RUNS)
def test_every_option_given_is_stated_by_the_owner_or_said_not_to_be_used(engine, kind, solver):
    """One option at a time: advice or a reason that happens to name it does not take the place of its row."""
    missing = []
    for key, (default, meaning) in option_tables()[engine].items():
        if "older name of" in meaning:  # the row of its field gives it
            continue
        value = VALUES.get(key, not default if isinstance(default, bool) else 2 * default if isinstance(default, (int, float)) and default else 1)
        more = {"environment": {"fluid": "air"}} if kind == "electronics_cooling" else {}
        if kind == "dynamic":
            more = {"transient": {"duration": 1e-3, "scheme": "implicit"}}
        study = StudySpec.model_validate({"name": "s", "type": kind, "materials": [{"material": "steel"}], **more,
                                          "assumptions": [f"I set {key} by hand"], "solver": {**solver, "extra": {key: value}}})
        note = ["linear solver: the GPU was not used: small_system_dofs"] if solver.get("device") == "gpu" else []
        ran = Provenance(backend="ccx" if engine == "ccx" else "inhouse-cpu", linear_solver="superlu", precision="fp64", device="cpu", n_nodes=10, n_elements=5,
                         n_dof=30, notes=note, options={key: value})
        rows = [a for a in collect_assumptions(study, mesh=box_mesh((1.0, 1.0, 0.1), (2, 2, 1)), provenance=ran) if key in a.text and "by hand" not in a.text]
        stated = [a for a in rows if a.source == "owner" or f"'{key}'" in a.text.partition(" given and ")[0] and "not used: " in a.text]
        if len(stated) != 1:
            missing.append((key, value, [(a.source, a.text) for a in rows]))
    assert not missing


@pytest.mark.parametrize(("given", "read"), [(300, "300 K (26.85"), (400.0, "400 K (126.9"), ("26.3 degC", "299.45 K (26.3"), ("300 degC", None), ("80 degF", None), (293.15, None)])
def test_a_temperature_without_a_unit_is_shown_as_it_was_read(given, read):
    study = StudySpec.model_validate({"name": "s", "type": "thermal", "materials": [{"material": "steel"}], "thermal": [
        {"kind": "fixed_temperature", "faces": F, "temperature": given}, {"kind": "heat_flow", "faces": {"by": "id", "ids": [2]}, "power": 1.0}]})
    rows = [c for c in check_study(study, mesh=box_mesh((0.1, 0.1, 0.1), (1, 1, 1))) if c.name == "temperature_read_as_kelvin"]
    assert [c.status for c in rows] == (["info"] if read else [])
    if read:
        assert f"thermal[0].temperature = {read}" in rows[0].message and "if it was written without a unit" in rows[0].message
        assert f"If {read.partition(' K')[0]} K is right" in rows[0].hint and "degC" in rows[0].hint
        assert f"{read.partition(' K')[0]} degC" not in rows[0].hint  # the kelvin number is not offered as degrees
