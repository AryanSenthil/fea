"""``run_study`` and the pre-run check on a thermal study whose parts are meshed apart: heat across its contacts, what the
result says about them, and what each engine refuses by name.

The interface term itself is held against closed forms in tests/fem/test_thermal_contact.py. Here the closed form is two
slabs in series, which is linear in each slab, so the elements hold it to round-off. Each limit below is named with what
was measured.
"""

from __future__ import annotations

import numpy as np
import pytest

from fea.core.errors import InputError, NotSupportedError
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.mesh import Mesh
from fea.core.study import (
    Contact,
    Convection,
    Fixed,
    FixedTemperature,
    HeatFluxLoad,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies.describe import item_text
from fea.studies.preflight import blocking, check_study
from fea.studies.run import run_study, supported

STEEL, ALUMINIUM = get_material("steel"), get_material("aluminum_6061_t6")
MATERIALS = {1: STEEL, 2: ALUMINIUM}
#: A steel slab (body 1, faces 1 to 6) with an aluminium slab on top (body 2, faces 7 to 12), each with its own mesh.
WIDTH, LOWER, UPPER = 0.05, 0.02, 0.03  # m
BOTTOM, JOINT_LOWER, JOINT_UPPER, TOP = 5, 6, 11, 12
T_FIXED, FLUX, CONDUCTANCE = 300.0, 2.0e4, 5000.0  # K, W/m^2, W/(m^2 K)
EXACT_RTOL = 1e-10  # relative; face temperatures, jumps and heat flows of slabs in series, through a linear solve: measured 1.3e-15 to 1.8e-12
JUMP_RTOL = 1e-8  # the jump of perfect contact, 0.013 K, as the difference of two temperatures near 311 K: measured 5.2e-12
AREA_RTOL = 1e-12  # the area over which two flat faces lie against each other: measured 1.6e-15


def F(*ids: int) -> FacesById:
    return FacesById(ids=list(ids))


@pytest.fixture(scope="module")
def mesh() -> Mesh:
    """The two slabs touch at z = LOWER and share no nodes: 3 x 3 cells against 4 x 5, so their triangles do not match."""
    a, b = box_mesh((WIDTH, WIDTH, LOWER), (3, 3, 2)), box_mesh((WIDTH, WIDTH, UPPER), (4, 5, 3), (0.0, 0.0, LOWER), 2)
    n, t = a.n_nodes, a.n_tets
    return Mesh(nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + n]), tet_body=np.r_[a.tet_body, b.tet_body],
                tris=np.vstack([a.tris, b.tris + n]), tri_face=np.r_[a.tri_face, b.tri_face + 6],
                tri_tet=np.r_[a.tri_tet, b.tri_tet + t], tri_local=np.r_[a.tri_local, b.tri_local])


def joint(**kw) -> Contact:
    return Contact(faces_a=F(JOINT_LOWER), faces_b=F(JOINT_UPPER), **kw)


def study(*contacts: Contact, kind: str = "thermal", **kw) -> StudySpec:
    parts = [MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL), MaterialAssignment(bodies=BodiesById(ids=[2]), material=ALUMINIUM)]
    base = dict(name="two slabs", type=kind, materials=parts, contacts=list(contacts),
                thermal=[FixedTemperature(faces=F(BOTTOM), temperature=T_FIXED), HeatFluxLoad(faces=F(TOP), flux=FLUX)])
    return StudySpec(**{**base, **kw})


def checks(result) -> dict[str, str]:
    return {c.name: c.status for c in result.checks}


# ------------------------------------------------------------------ what runs
def test_two_slabs_meshed_apart_are_slabs_in_series(mesh):
    """The far face is ``q (L1/k1 + 1/h + L2/k2)`` above the held one and the joint jumps by ``q / h`` = 4 K; the 50 W that
    cross are listed, and are in none of the sums. Measured: 3.6e-14 for the face, 7.4e-13 for the jump, the heat that
    crosses and the heat balance."""
    result = run_study(mesh, study(joint(conductance=CONDUCTANCE)), MATERIALS, confidence=False)
    assert result.provenance.backend == "inhouse-cpu"
    T = result.steps[0].node_fields["temperature"]
    rise = FLUX * (LOWER / STEEL.conductivity + 1.0 / CONDUCTANCE + UPPER / ALUMINIUM.conductivity)
    assert T[mesh.face_nodes([TOP])] == pytest.approx(T_FIXED + rise, rel=EXACT_RTOL)
    row, = result.steps[0].meta["contacts"]
    assert row["temperature_b"] - row["temperature_a"] == pytest.approx(FLUX / CONDUCTANCE, rel=EXACT_RTOL)
    assert (row["conductance"], row["basis"], row["kind"]) == (CONDUCTANCE, "given", "bonded")
    assert row["heat"] == pytest.approx(-FLUX * WIDTH**2, rel=EXACT_RTOL)  # from the lower slab to the upper: the heat flows down
    assert result.summary["heat_by_contact"] == [{"contact": 0, "faces_a": [JOINT_LOWER], "faces_b": [JOINT_UPPER], "heat": row["heat"]}]
    assert result.summary["heat_in"] == pytest.approx(FLUX * WIDTH**2, rel=EXACT_RTOL) and result.summary["heat_imbalance_relative"] < EXACT_RTOL
    assert checks(result) == {"solver_residual": "pass", "thermal_balance": "pass", "thermal_contact": "pass", "separate_parts": "pass"}
    said = {a.text: a.source for a in result.assumptions if a.topic == "contact"}
    given = next(text for text in said if text.startswith("contacts[0] (bonded) passes heat with the conductance given, 5000 W/(m^2 K)"))
    assert said[given] == "owner" and "25 cm^2: 100 % of the first and 100 % of the second" in given
    assert not any("conduct heat perfectly" in text for text in said)  # the general remark would contradict the resistance given
    assert result.study["contacts"][0]["conductance"] == CONDUCTANCE  # the result keeps the study as it was given


def test_a_bonded_contact_between_two_meshes_is_perfect_contact(mesh):
    """Was refused ('the in-house path has no tie between separate meshes'). The jump the large conductance leaves is
    stated in the assumptions and listed in the step: a 500th of the temperature difference across one element of the
    steel slab (its triangles have legs of a third of the width), 0.0133 K of an 11.6 K rise here. Measured: the jump is
    that closed form to 5.2e-12, the heat that crosses the power to 1.8e-12, the highest temperature right to 2.4e-14."""
    result = run_study(mesh, study(joint()), MATERIALS, confidence=False)
    row, = result.steps[0].meta["contacts"]
    assert row["basis"] == "perfect contact" and row["heat"] == pytest.approx(-FLUX * WIDTH**2, rel=EXACT_RTOL)
    jump = row["temperature_b"] - row["temperature_a"]
    assert jump == pytest.approx(FLUX / row["conductance"], rel=JUMP_RTOL)
    assert jump == pytest.approx(FLUX * (WIDTH / 3) / STEEL.conductivity / 500.0, rel=JUMP_RTOL)
    rise = FLUX * (LOWER / STEEL.conductivity + UPPER / ALUMINIUM.conductivity)
    assert result.summary["max_temperature"] == pytest.approx(T_FIXED + rise + jump, rel=EXACT_RTOL)
    said = [a.text for a in result.assumptions if a.topic == "contact" and a.source == "engine"]
    assert any("perfect thermal contact between two meshes that share no nodes" in text and "500 times" in text for text in said)
    assert supported(study(joint()), mesh)["thermal"]["inhouse"].status == "yes"


def test_a_contact_that_can_part_runs_with_its_conductance(mesh):
    sliding = study(joint(kind="frictionless", conductance=CONDUCTANCE))
    assert supported(sliding, mesh)["thermal"]["inhouse"].status == "yes" and not blocking(check_study(sliding, mesh=mesh))
    result = run_study(mesh, sliding, MATERIALS, confidence=False)
    assert result.steps[0].meta["contacts"][0]["kind"] == "frictionless"
    assert any("taken as closed wherever the faces touch" in a.text for a in result.assumptions)


def test_in_time_every_step_lists_the_heat_that_crosses(mesh):
    """Both slabs start at 300 K, the flux warms the upper one, and heat crosses down into the lower one: more with every
    step, and never more than the 50 W that enter. Measured: 0, 9.1, 16.7, 22.4 and 26.9 W at 0, 10, 20, 30 and 40 s."""
    spec = study(joint(conductance=CONDUCTANCE), thermal_options=ThermalOptions(transient=True, initial_temperature=T_FIXED),
                 transient=TransientOptions(duration=40.0, initial_increment=10.0))
    result = run_study(mesh, spec, MATERIALS, confidence=False)
    crossed = [-step.meta["contacts"][0]["heat"] for step in result.steps]
    assert len(crossed) == 5 and crossed[0] == pytest.approx(0.0, abs=1e-9)
    assert all(a < b for a, b in zip(crossed, crossed[1:], strict=False)) and crossed[-1] < FLUX * WIDTH**2
    assert checks(result)["thermal_contact"] == "pass"
    assert "at the end of the run" in next(c for c in result.checks if c.name == "thermal_contact").message


def test_parts_that_touch_with_no_contact_exchange_no_heat_and_the_result_says_so(mesh):
    """Each slab then has its temperatures from its own conditions: the lower one stays at the temperature it is held at,
    and the upper one gives all its heat to its own film, ``q / h`` = 400 K above the air. The result must not say that
    touching bodies conduct heat perfectly (it did), and it names the faces that lie against each other."""
    film = Convection(faces=F(TOP), coefficient=50.0, ambient_temperature=T_FIXED)
    result = run_study(mesh, study(thermal=[*study().thermal, film]), MATERIALS, confidence=False)
    T = result.steps[0].node_fields["temperature"]
    assert T[mesh.face_nodes([JOINT_LOWER])] == pytest.approx(T_FIXED, rel=EXACT_RTOL)
    assert T[mesh.face_nodes([TOP])] == pytest.approx(T_FIXED + FLUX / 50.0, rel=EXACT_RTOL)
    found = next(c for c in result.checks if c.name == "separate_parts")
    assert found.status == "warn" and found.details["groups_without_heat_exchange"] == 2
    (pair,) = found.details["touching_without_contact"]
    assert pair["faces"] == [JOINT_LOWER, JOINT_UPPER] and pair["area"] == pytest.approx(WIDTH**2, rel=AREA_RTOL)
    said = [a.text for a in result.assumptions if a.topic == "contact"]
    assert found.message in said and "face 6 and face 11 (25 cm^2)" in found.message and "No heat crosses there." in found.message
    assert not any("conduct heat perfectly" in text for text in said)
    # with the contact the heat goes down into the held slab (the hottest point is 11.3 K above it, not 400 K), and the
    # general remark stands again
    joined = run_study(mesh, study(joint(), thermal=[*study().thermal, film]), MATERIALS, confidence=False)
    assert checks(joined)["separate_parts"] == "pass" and joined.summary["max_temperature"] < T_FIXED + 15.0
    assert any("conduct heat perfectly" in a.text for a in joined.assumptions)


def test_only_the_engine_remark_is_withdrawn_and_a_statement_of_the_owner_stays(mesh):
    """Two slabs apart with no contact: the engine's remark that touching bodies conduct heat perfectly does not hold and
    is withdrawn, by its key. A statement of the owner in the very same words is the owner's: it stays, as every
    statement of the owner does (it was dropped with the engine's). A key that names no remark is an error."""
    from fea.studies.assumptions import collect_assumptions

    words = "Touching bodies conduct heat perfectly: no contact resistance."
    film = Convection(faces=F(TOP), coefficient=50.0, ambient_temperature=T_FIXED)
    result = run_study(mesh, study(thermal=[*study().thermal, film], assumptions=[words, "the pad is 0.2 mm thick."]), MATERIALS,
                       confidence=False)
    said = [(a.text, a.source) for a in result.assumptions]
    assert [row for row in said if row[0] == words] == [(words, "owner")] and ("the pad is 0.2 mm thick.", "owner") in said
    listed = [a.text for a in collect_assumptions(study(), mesh=mesh, materials=MATERIALS)]
    without = [a.text for a in collect_assumptions(study(), mesh=mesh, materials=MATERIALS, withdrawn=["perfect_thermal_contact"])]
    assert words in listed and without == [text for text in listed if text != words]
    with pytest.raises(ValueError, match="no engine assumption has the key perfect_contact"):
        collect_assumptions(study(), mesh=mesh, materials=MATERIALS, withdrawn=["perfect_contact"])


def test_a_contact_is_put_in_words_with_its_conductance():
    assert item_text(joint(conductance="5 kW/(m^2*K)")) == "Bonded contact: face 6 against face 11, passing heat with a contact conductance of 5000 W/(m²·K)"
    assert item_text(joint()) == "Bonded contact: face 6 against face 11"  # as before


@pytest.mark.parametrize(("value", "limit"), [(2.0e-4, 1.0), ("5000 W/(mm^2*K)", 1.0e7)])
def test_a_conductance_no_joint_has_is_named_before_the_run(mesh, value, limit):
    """A resistance typed where the conductance belongs, and a value per square metre given per square millimetre: both
    far outside what joints have (an air gap of 1 mm about 26 W/(m^2 K), a soldered joint about 1e6). A usual value is
    not remarked on."""
    found = [c for c in check_study(study(joint(conductance=value)), mesh=mesh) if c.name == "contact_conductance_range"]
    assert [(c.status, c.subject, c.limit) for c in found] == [("warn", "contacts[0].conductance", limit)]
    assert "not a resistance and not a conductivity" in found[0].hint
    assert "contact_conductance_range" not in {c.name for c in check_study(study(joint(conductance=CONDUCTANCE)), mesh=mesh)}


def test_one_mesh_has_no_check_on_separate_parts():
    one = box_mesh((WIDTH, WIDTH, LOWER), (2, 2, 1))
    spec = StudySpec(name="one", type="thermal", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                     thermal=[FixedTemperature(faces=F(5), temperature=T_FIXED), HeatFluxLoad(faces=F(6), flux=FLUX)])
    assert checks(run_study(one, spec, {1: STEEL}, confidence=False)) == {"solver_residual": "pass", "thermal_balance": "pass"}


# ------------------------------------------------------------------ what is refused, by name
def test_a_contact_that_can_part_must_give_its_conductance(mesh):
    loose = study(joint(kind="frictionless"))
    for known in (None, mesh):  # the study alone shows it
        cell = supported(loose, known)["thermal"]["inhouse"]
        assert (cell.status, cell.code, cell.setup_error) == ("no", "contact_conductance_missing", True)
        assert "contact 0 is frictionless and gives no conductance" in cell.reason and "contacts[0]" in cell.hint
    with pytest.raises(InputError) as caught:
        run_study(mesh, loose, MATERIALS)
    assert caught.value.code == "contact_conductance_missing"
    failed = blocking(check_study(loose, mesh=mesh))
    assert [(c.name, c.subject) for c in failed] == [("backend_support", "contacts[0]")] and "gives no conductance" in failed[0].message


def test_faces_that_do_not_touch_are_refused(mesh):
    apart = study(Contact(faces_a=F(JOINT_LOWER), faces_b=F(TOP)))  # the two tops
    with pytest.raises(InputError, match="do not lie against each other") as caught:
        run_study(mesh, apart, MATERIALS)
    assert caught.value.code == "contact_faces_apart" and caught.value.details == {"contact": 0, "faces_a": [JOINT_LOWER], "faces_b": [TOP]}
    failed = blocking(check_study(apart, mesh=mesh))  # the pre-run check looks at the mesh and says the same
    assert [(c.name, c.subject, c.faces) for c in failed] == [("backend_support", "contacts[0]", [JOINT_LOWER, TOP])]
    assert not blocking(check_study(study(joint()), mesh=mesh))  # the faces that do touch are not held up


def test_a_conductance_between_faces_that_share_their_nodes_is_refused():
    """One mesh has one temperature at a node: a conductance there could only be left out, so it is refused."""
    one = box_mesh((WIDTH, WIDTH, LOWER), (2, 2, 1))
    spec = StudySpec(name="one", type="thermal", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                     thermal=[FixedTemperature(faces=F(5), temperature=T_FIXED), HeatFluxLoad(faces=F(6), flux=FLUX)],
                     contacts=[Contact(faces_a=F(2), faces_b=F(2), conductance=CONDUCTANCE)])
    cell = supported(spec, one)["thermal"]["inhouse"]
    assert (cell.status, cell.code) == ("no", "contact_on_shared_nodes") and "share 15 of 15 nodes" in cell.reason
    with pytest.raises(InputError) as caught:
        run_study(one, spec, {1: STEEL})
    assert caught.value.code == "contact_on_shared_nodes" and "conformal_interfaces false" in caught.value.hint


def test_calculix_refuses_a_contact_conductance_by_name(mesh):
    """Its deck writer has no gap conductance, and it names the input it cannot use (it also takes no contact at all in a
    thermal step, which is said after it)."""
    from fea.ccx.solve import refusals

    asked = study(joint(conductance=CONDUCTANCE), solver=SolverOptions(backend="ccx"))
    assert refusals(asked) == ["it cannot use a thermal contact conductance"]
    assert refusals(study(joint())) == []
    item = next(c for c in check_study(asked, mesh=mesh) if c.name == "backend_support" and c.subject == "contacts[0].conductance")
    assert item.status == "fail" and "CalculiX" in item.message and "a thermal contact conductance" in item.message


@pytest.mark.ccx
def test_a_run_on_calculix_with_a_contact_conductance_stops_before_calculix_starts(mesh):
    with pytest.raises(NotSupportedError, match="CalculiX cannot run this study as asked: it cannot use a thermal contact conductance") as caught:
        run_study(mesh, study(joint(conductance=CONDUCTANCE), solver=SolverOptions(backend="ccx")), MATERIALS)
    assert caught.value.code == "ccx_input_not_supported"


def test_the_in_house_thermal_stress_study_refuses_a_contact_conductance_by_name():
    """Its heat solve could use one only between separate meshes, and its stress solve has no tie between those."""
    one = box_mesh((WIDTH, WIDTH, LOWER), (2, 2, 1))
    spec = StudySpec(name="one", type="thermal_stress", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                     supports=[Fixed(faces=F(1))], thermal=[FixedTemperature(faces=F(5), temperature=T_FIXED), HeatFluxLoad(faces=F(6), flux=FLUX)],
                     contacts=[Contact(faces_a=F(2), faces_b=F(2), conductance=CONDUCTANCE)])
    cell = supported(spec, one)["thermal_stress"]["inhouse"]
    assert (cell.status, cell.code) == ("no", "input_not_supported")
    assert cell.reason == "the in-house linear solver cannot use a thermal contact conductance"
    with pytest.raises(NotSupportedError, match="a thermal contact conductance"):
        run_study(one, spec, {1: STEEL}, backend="inhouse")
