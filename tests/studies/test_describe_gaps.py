"""Materials are grouped by value, and every input the contract gained is restated and named in a comparison.

A library entry is one shared, read-only object, so a caller who wants it for two bodies and takes a copy for
each holds two objects with the same values. Grouping by object identity listed that material twice.
The second half covers the inputs of 2026-12-23: an input that is not restated is one the owner cannot check.
"""

from __future__ import annotations

import inspect
import re

import numpy as np
import pytest

import fea.core.study as contract
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material, get_material
from fea.core.study import Fixed, ForceLoad, MaterialAssignment, StudySpec, added_inputs
from fea.core.testing import box_mesh
from fea.studies import describe
from fea.studies.assumptions import collect_assumptions
from fea.studies.describe import StudyFacts, describe_study, diff_studies, study_text


def two_bodies():
    """One conformal mesh of two unit boxes side by side along X: bodies 1 and 2."""
    mesh = box_mesh((2.0, 1.0, 1.0), (4, 2, 2))
    centre = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)
    mesh.tet_body = np.where(centre[:, 0] < 1.0, 1, 2).astype(np.int32)
    return mesh


MESH = two_bodies()
STEEL = get_material("steel")


def study(materials=None) -> StudySpec:
    return StudySpec(name="pair", type="static", materials=materials or [MaterialAssignment(material="steel")],
                     supports=[Fixed(faces=FacesById(ids=[1]))], loads=[ForceLoad(faces=FacesById(ids=[2]), vector=(0, 0, -100))])


def alloy(**kw) -> Material:
    return Material(**{"name": "alloy", "youngs_modulus": 70e9, "poisson_ratio": 0.33, "density": 2700.0, **kw})


def test_material_key_is_by_value():
    material_key = describe.material_key
    assert material_key(STEEL) == material_key(STEEL.model_copy()) == material_key(Material(**STEEL.model_dump()))
    assert material_key(STEEL) != material_key(STEEL.model_copy(update={"density": 7700.0}))
    assert material_key(STEEL) != material_key(STEEL.model_copy(update={"name": "steel, as delivered"}))


def test_equal_copies_passed_as_materials_are_one_entry():
    for given in ({1: STEEL.model_copy(), 2: STEEL.model_copy()}, {1: STEEL, 2: STEEL.model_copy()}, {1: STEEL, 2: STEEL}):
        facts = StudyFacts(study(), mesh=MESH, materials=given)
        entry, = facts.material_entries
        assert entry.bodies == [1, 2] and entry.material is given[1]
        assert facts.materials_in_use() == [given[1]]
        assert facts.material_bodies(given[2]) == [1, 2] and facts.material_bodies(STEEL.model_copy()) == [1, 2]
        assert facts.material_by_body == given  # each body still has the object it was given


def test_the_restatement_lists_an_equal_material_once():
    given = {1: STEEL.model_copy(), 2: STEEL.model_copy()}
    said = describe_study(study(), mesh=MESH, materials=given)
    row, = said["materials"]
    assert row["bodies"] == [1, 2] and "on bodies 1, 2." in row["text"]
    assert study_text(study(), mesh=MESH, materials=given).count("Material:") == 1


def test_materials_that_differ_stay_apart():
    given = {1: STEEL.model_copy(), 2: STEEL.model_copy(update={"density": 7700.0})}
    facts = StudyFacts(study(), mesh=MESH, materials=given)
    assert [e.bodies for e in facts.material_entries] == [[1], [2]]
    assert len(facts.materials_in_use()) == 2
    assert facts.material_bodies(given[1]) == [1] and facts.material_bodies(given[2]) == [2]
    assert facts.material_bodies(alloy()) == []


def test_equal_inline_materials_of_two_assignments_are_one_material_in_use():
    assignments = [MaterialAssignment(bodies=BodiesById(ids=[b]), material=alloy()) for b in (1, 2)]
    facts = StudyFacts(study(assignments), mesh=MESH)
    assert [e.index for e in facts.material_entries] == [0, 1]  # the study's own two assignments stay as written
    assert len(facts.materials_in_use()) == 1
    assert facts.material_bodies(assignments[0].material) == [1, 2]
    # a library name and an inline copy of that entry are the same material too
    mixed = [MaterialAssignment(bodies=BodiesById(ids=[1]), material="steel"),
             MaterialAssignment(bodies=BodiesById(ids=[2]), material=STEEL.model_copy())]
    assert len(StudyFacts(study(mixed), mesh=MESH).materials_in_use()) == 1


def test_the_assumptions_record_names_a_generic_material_once():
    given = {1: STEEL.model_copy(), 2: STEEL.model_copy()}
    generic = [a.text for a in collect_assumptions(study(), mesh=MESH, materials=given) if "generic" in a.text.lower()]
    assert len(generic) == 1, generic


# ------------------------------------------------------------------------------- the inputs added on 2026-12-23
ONE, TWO = {"by": "id", "ids": [1]}, {"by": "id", "ids": [2]}
TIP = {"kind": "force", "faces": TWO, "vector": [0, 0, -100]}


def grown(**kw) -> StudySpec:
    return StudySpec(**{"name": "grown", "type": "static", "materials": [{"material": "steel"}], "supports": [{"kind": "fixed", "faces": ONE}],
                        "loads": [TIP], **kw})


def event(**kw) -> StudySpec:
    return grown(**{"type": "dynamic", "transient": {"duration": 0.01, "scheme": "explicit"}, **kw})


def shine(**kw) -> StudySpec:
    return grown(type="thermal", supports=[], loads=[], thermal=[{"kind": "heat_flow", "faces": TWO, "power": 5.0}, {
        "kind": "radiation", "emissivity": 0.9, "ambient_temperature": 293, "faces": ONE, **kw}])


def joined(**kw) -> StudySpec:
    """A thermal study with a contact between two faces; ``kw`` goes into the contact."""
    return grown(type="thermal", supports=[], loads=[], contacts=[{"faces_a": ONE, "faces_b": TWO, **kw}],
                 thermal=[{"kind": "heat_flow", "faces": TWO, "power": 5.0}, {"kind": "fixed_temperature", "faces": ONE, "temperature": 293}])


#: input: (study without it, study with it, words the restatement must hold)
NEW = {
    "moment": (grown, lambda: grown(loads=[TIP, {"kind": "moment", "faces": TWO, "vector": [0, 12, 0]}]), ("12 N·m",)),
    "linear temperature": (grown, lambda: grown(loads=[TIP, {"kind": "temperature_linear", "temperature": "80 degC", "gradient": [100, 0, 0]}]), ("80 °C", "100 K/m")),
    "temperature from a result": (grown, lambda: grown(loads=[TIP, {"kind": "temperature_result", "result_id": "res_7"}]), ("res_7",)),
    "edge support": (grown, lambda: grown(supports=[{"kind": "fixed", "faces": ONE}, {"kind": "edge_displacement", "uz": 0, "edges": {
        "faces_a": TWO, "faces_b": {"by": "id", "ids": [5]}}}]), ("edge", "face 5")),
    "view factor": (shine, lambda: shine(view_factor=0.4), ("view factor", "0.4")),
    "contact conductance": (joined, lambda: joined(conductance="5 kW/(m^2*K)"), ("contact conductance", "5000 W")),
    "start velocity": (event, lambda: event(initial_velocity=[{"velocity": [5, 0, 0]}]), ("5 m/s",)),
    "rigid wall": (event, lambda: event(rigid_walls=[{"point": [2.5, 0, 0], "normal": [-1, 0, 0], "friction": 0.3}]), ("wall", "0.3")),
    "general contact": (event, lambda: event(general_contact={"friction": 0.25}), ("contact", "0.25")),
    "point sizes": (grown, lambda: grown(mesh={"point_sizes": [{"point": [0, 0, 0], "size": 0.003, "radius": 0.01}]}), ("3 mm", "10 mm")),
    "envelope": (grown, lambda: grown(mesh={"envelope": 2e-4}), ("0.2 mm",)),
    **{f"nonlinear.{name}": (lambda: grown(type="nonlinear_static"), lambda name=name, value=value: grown(type="nonlinear_static", nonlinear={name: value}), (words,))
       for name, value, words in (("residual_tolerance", 0.002, "0.002"), ("correction_tolerance", 0.003, "0.003"), ("max_iterations", 17, "17"),
                                  ("arc_length", True, "arc length"), ("load_stiffness", "none", "none"), ("pressure", "dead", "dead"))},
}


@pytest.mark.parametrize("name", NEW)
def test_a_new_input_is_restated_and_named_in_a_comparison(name):
    without, given, words = NEW[name]
    said = " ".join(study_text(given(), mesh=MESH).split())
    before = " ".join(study_text(without(), mesh=MESH).split())
    for word in words:
        assert word.lower().replace("-", " ") in said.lower().replace("-", " "), said
    assert said != before
    changes = diff_studies(without(), given())
    assert changes and all(changes), name
    assert not diff_studies(given(), given())


def test_every_added_input_has_a_case_above():
    """``added_inputs`` is the contract's own list: an input that it gains needs a row in NEW."""
    used = {key for _, given, _ in NEW.values() for key in added_inputs(given())}
    listed = set(re.findall(r'"((?:loads|supports|thermal|environment|contacts)\.[a-z_]+|initial_velocity|rigid_walls|general_contact)"',
                            inspect.getsource(added_inputs)))
    listed |= {f"nonlinear.{name}" for name in contract.NONLINEAR_CONTROLS}
    # the pattern still finds them (it did not know the prefix 'contacts', so the conductance of a contact needed no row)
    assert {"loads.moment", "supports.edge_displacement", "thermal.view_factor", "rigid_walls", "contacts.conductance"} <= listed
    assert listed - {"environment.critical_reynolds"} == used  # that one is restated in test_describe.py


def test_every_nonlinear_control_has_words():
    assert set(describe._CONTROL_WORDS) == set(contract.NONLINEAR_CONTROLS)
