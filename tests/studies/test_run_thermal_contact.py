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
# Limits of round-off, each about ten times what was measured.
EXACT_RTOL = 2e-11  # relative; face temperatures, jumps and heat flows of slabs in series, through a linear solve: measured 2e-16 to 1.8e-12
JUMP_RTOL = 2e-11  # the jump of perfect contact, 0.016 K, as the difference of two temperatures near 311 K: measured 1.2e-12 and 2.9e-12
AREA_RTOL = 2e-14  # the area over which two flat faces lie against each other: measured 1.6e-15
STORED_RTOL = 5e-12  # in time, the heat that crosses in a step against the power less what the slab stored: measured 5.3e-13 of the power
START_ATOL = 3e-12  # W, the heat across a contact while both sides are at one temperature: measured 2.8e-13
IN_PLANE = 1e-16  # m, the distance found between two faces at the same height of 20 mm: measured 6.9e-18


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
    stated in the assumptions and listed in the step: a 250th of the temperature difference across one element of the
    steel slab, which is 10 mm deep (two elements through its 20 mm), so 0.016 K of an 11.6 K rise here. The aluminium
    slab has elements of the same depth and conducts better, so the steel sets it. Measured: the jump is that closed
    form to 1.2e-12, the heat that crosses the power to 1.2e-12, the highest temperature right to 2e-16."""
    result = run_study(mesh, study(joint()), MATERIALS, confidence=False)
    row, = result.steps[0].meta["contacts"]
    assert row["basis"] == "perfect contact" and row["heat"] == pytest.approx(-FLUX * WIDTH**2, rel=EXACT_RTOL)
    jump = row["temperature_b"] - row["temperature_a"]
    assert jump == pytest.approx(FLUX / row["conductance"], rel=JUMP_RTOL)
    assert jump == pytest.approx(FLUX * (LOWER / 2) / STEEL.conductivity / 250.0, rel=JUMP_RTOL)  # 0.016 K
    rise = FLUX * (LOWER / STEEL.conductivity + UPPER / ALUMINIUM.conductivity)
    assert result.summary["max_temperature"] == pytest.approx(T_FIXED + rise + jump, rel=EXACT_RTOL)
    said = [a.text for a in result.assumptions if a.topic == "contact" and a.source == "engine"]
    assert any("perfect thermal contact between two meshes that share no nodes" in text and "250 times" in text
               and "a temperature jump of a 250th of the difference across one such element" in text for text in said)
    assert supported(study(joint()), mesh)["thermal"]["inhouse"].status == "yes"


#: On the card the solve is a factorisation in single precision refined to a relative residual of 1e-10, and what that
#: leaves differs from run to run. Each limit is ten times the largest of what two runs gave.
GPU_SAME_ANSWER = 2e-10  # K, the temperatures of the card against the CPU's: measured 1.5e-11 and 1.6e-11
GPU_HEAT_RTOL = 1.2e-10  # the heat that crosses against the power, and the jump against flux / conductance: measured 2.8e-12 to 1.2e-11
GPU_FACE_RTOL = 5e-13  # the far face against the closed form: measured 2.5e-14 and 3.2e-14


@pytest.mark.gpu
def test_a_thermal_study_with_a_contact_is_solved_on_the_gpu_as_on_the_cpu():
    """Two slabs 100 x 100 x 10 mm, 32 x 32 cells against 28 x 28, bonded where they touch: 52 318 unknowns, enough for the
    solver on the card. Its matrix is assembled on the card and gets the interface term, with the conductance of perfect
    contact (3.75e6 W/(m^2 K)) in it. Measured: the card's temperatures are the CPU's to 1.6e-11 K, the far face is the
    closed form of slabs in series to 3.2e-14, and all 200 W cross (to 1.1e-11). 7 s on the card, 4 to 7 s on the CPU."""
    width, layer = 0.1, 0.01
    a, b = box_mesh((width, width, layer), (32, 32, 3)), box_mesh((width, width, layer), (28, 28, 3), (0.0, 0.0, layer), 2)
    two = Mesh(nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + a.n_nodes]), tet_body=np.r_[a.tet_body, b.tet_body],
               tris=np.vstack([a.tris, b.tris + a.n_nodes]), tri_face=np.r_[a.tri_face, b.tri_face + 6],
               tri_tet=np.r_[a.tri_tet, b.tri_tet + a.n_tets], tri_local=np.r_[a.tri_local, b.tri_local])
    assert two.n_nodes == 52_318
    gpu, cpu = (run_study(two, study(joint(), solver=SolverOptions(device=device)), MATERIALS, confidence=False) for device in ("gpu", "cpu"))
    assert (gpu.provenance.backend, gpu.provenance.linear_solver) == ("inhouse-gpu", "cudss")
    assert gpu.provenance.assembly_device.startswith("cuda") and gpu.provenance.solve_device.startswith("cuda")
    assert (cpu.provenance.backend, cpu.provenance.solve_device) == ("inhouse-cpu", "cpu")
    T = gpu.steps[0].node_fields["temperature"]
    np.testing.assert_allclose(T, cpu.steps[0].node_fields["temperature"], rtol=0.0, atol=GPU_SAME_ANSWER)
    row, = gpu.steps[0].meta["contacts"]
    assert row["basis"] == "perfect contact" and row["conductance"] == pytest.approx(250.0 * STEEL.conductivity / (layer / 3), rel=AREA_RTOL)
    assert row["heat"] == pytest.approx(-FLUX * width**2, rel=GPU_HEAT_RTOL)
    assert row["temperature_b"] - row["temperature_a"] == pytest.approx(FLUX / row["conductance"], rel=GPU_HEAT_RTOL)
    rise = FLUX * (layer / STEEL.conductivity + 1.0 / row["conductance"] + layer / ALUMINIUM.conductivity)
    assert T[two.face_nodes([TOP])] == pytest.approx(T_FIXED + rise, rel=GPU_FACE_RTOL)
    assert checks(gpu) == checks(cpu) == {"solver_residual": "pass", "thermal_balance": "pass", "thermal_contact": "pass", "separate_parts": "pass"}


def test_a_contact_that_can_part_runs_with_its_conductance(mesh):
    sliding = study(joint(kind="frictionless", conductance=CONDUCTANCE))
    assert supported(sliding, mesh)["thermal"]["inhouse"].status == "yes" and not blocking(check_study(sliding, mesh=mesh))
    result = run_study(mesh, sliding, MATERIALS, confidence=False)
    assert result.steps[0].meta["contacts"][0]["kind"] == "frictionless"
    assert any("taken as closed wherever the faces touch" in a.text for a in result.assumptions)


def test_in_time_every_step_lists_the_heat_that_crosses(mesh):
    """Both slabs start at 300 K, the flux warms the upper one, and heat crosses down into the lower one. The upper slab
    has the 50 W of the flux and the joint and nothing else, so in a backward-Euler step the heat that crosses at the
    end of the step is the 50 W less what the slab stored over the step. That holds the size of the heat listed and the
    time it belongs to. Measured: 9.12, 16.69, 22.38 and 26.86 W at 10, 20, 30 and 40 s, each to 5.3e-13 of the 50 W,
    and 2.8e-13 W at the start, where both slabs are at one temperature."""
    from fea.fem.thermal import assemble_capacity

    dt = 10.0
    spec = study(joint(conductance=CONDUCTANCE), thermal_options=ThermalOptions(transient=True, initial_temperature=T_FIXED),
                 transient=TransientOptions(duration=4 * dt, initial_increment=dt))
    result = run_study(mesh, spec, MATERIALS, confidence=False)
    crossed = [-step.meta["contacts"][0]["heat"] for step in result.steps]
    assert len(crossed) == 5 and crossed[0] == pytest.approx(0.0, abs=START_ATOL)
    capacity, upper = assemble_capacity(mesh, MATERIALS), np.unique(mesh.tets[mesh.tet_body == 2])
    stored = [float((capacity[upper] @ (b.node_fields["temperature"] - a.node_fields["temperature"])).sum()) / dt
              for a, b in zip(result.steps, result.steps[1:], strict=False)]
    power = FLUX * WIDTH**2
    assert crossed[1:] == pytest.approx([power - s for s in stored], rel=0.0, abs=STORED_RTOL * power)
    assert crossed[1:] == pytest.approx([9.12, 16.69, 22.38, 26.86], abs=0.005)  # the figures themselves, to what is printed
    assert [step.value for step in result.steps] == pytest.approx([0.0, 10.0, 20.0, 30.0, 40.0])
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
    # the rule for what lies against what is named, and what was found against it: the two faces are in one plane
    assert found.message.endswith("closer than 0.1 of an element size, measured along the normal.")
    assert found.details["gap_limit_share"] == 0.1 and 0.0 <= pair["largest_gap"] < IN_PLANE and "apart" not in found.message
    assert "cavity" not in found.message  # no fluid cools these parts, so a cavity between them changes nothing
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
    assert "do not lie against each other anywhere" in failed[0].message
    assert not blocking(check_study(study(joint()), mesh=mesh))  # the faces that do touch are not held up
    # The table of what each engine runs does not make the search for the interface, and says so in the cell: it is
    # 'yes' here, the run refuses, and the pre-run check has said why.
    cell = supported(apart, mesh)["thermal"]["inhouse"]
    assert cell.status == "yes" and cell.reason == (
        "the in-house solver of the platform runs it. Whether the faces of its contacts lie against each other is not looked at here: "
        "the run looks, and the pre-run check when it has the mesh, and both refuse a contact whose faces do not")
    assert supported(study(), mesh)["thermal"]["inhouse"].reason == "the in-house solver of the platform runs it"  # no contact: as before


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
    # A contact that can part on shared nodes is refused for the shared nodes. It was refused for the conductance it does
    # not give, and giving one led to this refusal.
    parting = spec.model_copy(update={"contacts": [Contact(kind="frictionless", faces_a=F(2), faces_b=F(2))]})
    cell = supported(parting, one)["thermal"]["inhouse"]
    assert (cell.status, cell.code) == ("no", "contact_on_shared_nodes") and "contact 0 is frictionless, and its two sides share 15 of 15 nodes" in cell.reason
    assert supported(parting)["thermal"]["inhouse"].code == "contact_conductance_missing"  # the study alone shows only this
    with pytest.raises(InputError) as caught:
        run_study(one, parting, {1: STEEL})
    assert caught.value.code == "contact_on_shared_nodes"


def test_two_contacts_on_the_same_faces_are_named_before_the_run(mesh):
    """The conductances of two contacts on the same faces add up. Beside a bonded contact with no conductance, which is
    perfect contact, nothing is left of the 5000 W/(m^2 K) the other one gives: the joint jumps by 0.0159 K where
    ``q / h`` is 4 K, and the assumptions still state the 5000. Nothing said so before the run; the check now fails,
    and the check of the run warns. Two conductances are two paths side by side, 2.5 K here: a warning."""
    cancelled = study(joint(conductance=CONDUCTANCE), joint())
    found, = blocking(check_study(cancelled, mesh=mesh))
    assert (found.name, found.subject, found.faces) == ("contact_on_same_faces", "contacts[1]", [JOINT_LOWER, JOINT_UPPER])
    assert "contacts[0] and contacts[1] both join face 6 and face 11" in found.message
    assert "nothing is left of the 5000 W/(m^2 K) that contacts[0] gives" in found.message and "contacts[0] if the joint has a resistance" in found.hint
    assert "contact_on_same_faces" in [c.name for c in blocking(check_study(cancelled))]  # the study alone shows it
    assert found.final is False  # a run past this check works, as the next lines show: it is offered
    result = run_study(mesh, cancelled, MATERIALS, confidence=False)
    given, perfect = result.steps[0].meta["contacts"]
    jump = given["temperature_b"] - given["temperature_a"]
    assert jump == pytest.approx(FLUX / (CONDUCTANCE + perfect["conductance"]), rel=JUMP_RTOL)  # measured 2.9e-12
    assert jump == pytest.approx(0.0159, abs=1e-4)  # the figure itself, to what is printed
    said = next(c for c in result.checks if c.name == "thermal_contact")
    assert said.status == "warn" and "contacts[1] is perfect contact" in said.message

    added = study(joint(conductance=CONDUCTANCE), Contact(faces_a=F(JOINT_UPPER), faces_b=F(JOINT_LOWER), conductance=3000.0))  # the sides swapped
    warned, = (c for c in check_study(added, mesh=mesh) if c.name == "contact_on_same_faces")
    assert (warned.status, warned.value) == ("warn", 8000.0) and "5000 + 3000 = 8000 W/(m^2 K)" in warned.message
    assert not blocking(check_study(added, mesh=mesh))
    row = run_study(mesh, added, MATERIALS, confidence=False).steps[0].meta["contacts"][0]
    assert row["temperature_b"] - row["temperature_a"] == pytest.approx(FLUX / 8000.0, rel=EXACT_RTOL)  # 2.5 K

    twice, = (c for c in check_study(study(joint(), Contact(faces_a=F(JOINT_LOWER), faces_b=F(JOINT_UPPER, TOP))), mesh=None) if c.name == "contact_on_same_faces")
    assert twice.status == "warn" and "one perfect thermal contact" in twice.message
    assert "contact_on_same_faces" not in {c.name for c in check_study(study(joint(conductance=CONDUCTANCE)), mesh=mesh)}


def test_parts_that_touch_with_no_contact_are_named_before_the_run(mesh):
    """The run warns of faces that lie against each other with no contact (its check on the parts). The pre-run check of
    a thermal study said nothing; it now names the pair. A body that nothing gives a temperature level is told of the
    contact as a way out (it was told that it 'touches no other body here', against the body it lies on)."""
    film = Convection(faces=F(TOP), coefficient=50.0, ambient_temperature=T_FIXED)
    own_levels = study(thermal=[*study().thermal, film])
    found, = (c for c in check_study(own_levels, mesh=mesh, materials=MATERIALS) if c.name == "thermal_separate_parts")
    assert (found.status, found.faces) == ("warn", [JOINT_LOWER, JOINT_UPPER]) and "face 6 and face 11 (2500 mm²)" in found.message
    assert "No heat crosses there" in found.message and "give the study a contact between those faces" in found.hint
    assert not blocking(check_study(own_levels, mesh=mesh, materials=MATERIALS))
    for spec, known in ((own_levels, None), (study(joint(), thermal=own_levels.thermal), mesh)):  # nothing without the mesh, or with the contact
        assert "thermal_separate_parts" not in {c.name for c in check_study(spec, mesh=known, materials=MATERIALS)}
    # the upper slab with heat and no level of its own
    level, = (c for c in blocking(check_study(study(), mesh=mesh, materials=MATERIALS)) if c.name == "thermal_body_level")
    assert "Nothing sets the temperature of body 2: it shares no nodes with another body, no contact joins it to one" in level.message
    assert "give the study a contact between the faces that touch (the in-house solver passes heat across it)" in level.hint
    assert not blocking(check_study(study(joint()), mesh=mesh, materials=MATERIALS))  # the way named


def test_without_a_mesh_the_recipe_says_that_a_conductance_will_meet_shared_nodes(mesh):
    """mesh.conformal_interfaces is true by default: faces that touch then share their nodes, and there a conductance (or
    a contact that can part) is refused. The check said nothing until the mesh was made, so the owner meshed, was
    refused and had to mesh again. With the mesh at hand the mesh itself is asked, and the recipe is not."""
    from fea.core.study import MeshRecipe

    given = study(joint(conductance=CONDUCTANCE))
    assert given.mesh.conformal_interfaces is True
    found, = blocking(check_study(given))
    assert (found.name, found.subject, found.faces) == ("backend_support", "contacts[0]", [JOINT_LOWER, JOINT_UPPER])
    assert "gives a conductance of 5000 W/(m^2 K), and mesh.conformal_interfaces is true" in found.message
    assert found.hint.startswith("Set mesh.conformal_interfaces to false, so that each side has its own nodes.")
    apart = given.model_copy(update={"mesh": MeshRecipe(conformal_interfaces=False)})
    assert not blocking(check_study(apart))  # the way the hint names
    assert not blocking(check_study(study(joint())))  # a bonded contact with no conductance is one piece on shared nodes
    assert not blocking(check_study(given, mesh=mesh))  # this mesh has its own nodes on each side, whatever the recipe says
    parting = blocking(check_study(study(joint(kind="frictionless"))))  # two things to change, both said
    assert [c.subject for c in parting] == ["contacts[0]", "contacts[0]"]
    assert "gives no conductance" in parting[0].message and "is frictionless, a contact that can part, and mesh.conformal_interfaces is true" in parting[1].message


def test_calculix_refuses_a_contact_conductance_by_name(mesh):
    """Its deck writer has no gap conductance, and it names the input it cannot use (it also takes no contact at all in a
    thermal step, which is said after it)."""
    from fea.ccx.solve import refusals

    asked = study(joint(conductance=CONDUCTANCE), solver=SolverOptions(backend="ccx"))
    assert refusals(asked) == ["it cannot use a thermal contact conductance"]
    assert refusals(study(joint())) == []
    item, = (c for c in check_study(asked, mesh=mesh) if c.name == "backend_support")  # one finding for the one contact
    assert (item.status, item.subject) == ("fail", "contacts[0].conductance")
    assert "CalculiX" in item.message and "a thermal contact conductance" in item.message
    assert item.hint == "Set solver.backend to 'inhouse', which takes this study, or change the input."
    assert not blocking(check_study(asked.model_copy(update={"solver": SolverOptions(backend="inhouse")}), mesh=mesh))  # the way named works


def test_the_check_of_a_thermal_study_on_calculix_names_the_solver_that_passes_heat_across_a_contact(mesh):
    """CalculiX takes no contact in a thermal step. The pre-run check said that 'no engine here' takes one and that 'the
    in-house solver joins bodies through shared nodes only', and its hint was to mesh again: the in-house solver runs
    the study as it is. Each contact gets one finding, and what its hint names is checked here to be taken."""
    on_ccx = SolverOptions(backend="ccx")
    bonded, = blocking(check_study(study(joint(), solver=on_ccx), mesh=mesh))
    assert (bonded.name, bonded.subject) == ("backend_support", "contacts[0]")
    assert bonded.message.startswith("contacts[0] is a bonded contact and solver.backend is 'ccx'. CalculiX takes a contact only in its "
                                     "nonlinear steps, so it refuses this thermal study.")
    assert "no engine" not in bonded.message and "shared nodes only" not in bonded.message
    assert bonded.hint == ("Set solver.backend to 'auto' or 'inhouse': the in-house solver passes heat across this contact, as perfect "
                           "thermal contact where the two sides have their own nodes, and as one piece where they share them.")
    for backend in ("auto", "inhouse"):
        assert not blocking(check_study(study(joint(), solver=SolverOptions(backend=backend)), mesh=mesh))
    # a contact that can part and gives no conductance: the in-house solver refuses that too, so the hint says what to give first
    parting, = blocking(check_study(study(joint(kind="frictionless"), solver=on_ccx), mesh=mesh))
    assert "The in-house solver passes heat across a contact, but not across this one as it is: it is frictionless and gives no conductance" in parting.message
    assert parting.hint.startswith("Give the contact a conductance") and parting.hint.endswith("Then set solver.backend to 'auto' or 'inhouse'.")
    assert not blocking(check_study(study(joint(kind="frictionless", conductance=CONDUCTANCE)), mesh=mesh))
    # the table of what each engine runs says the same
    row = supported(study(joint(kind="frictionless"), solver=on_ccx), mesh)["thermal"]
    assert row["ccx"].hint == ("give the contact a conductance and use solver.backend 'auto' or 'inhouse': the in-house solver passes heat "
                               "across a contact that can part with the conductance it gives. Or make it bonded for perfect thermal contact")
    assert supported(study(joint(), solver=on_ccx), mesh)["thermal"]["ccx"].hint == (
        "use solver.backend 'auto' or 'inhouse': the in-house solver passes heat across a bonded contact, as perfect thermal contact "
        "where the two sides have their own nodes, and as one piece where they share them")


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
    # CalculiX refuses it too, by the same name: what the description of the field says of a thermal stress study holds
    from fea.ccx.solve import refusals

    assert refusals(spec) == ["it cannot use a thermal contact conductance"]
    assert "every solver refuses it by name for now" in Contact.model_fields["conductance"].description
    with pytest.raises(NotSupportedError, match="a thermal contact conductance"):
        run_study(one, spec, {1: STEEL}, backend="inhouse")



def test_the_check_of_a_thermal_stress_study_names_the_conductance_as_the_field_to_change(mesh):
    """The in-house thermal stress runner does not use a contact conductance. The check named solver.backend as the place
    to change, which no backend satisfies; it now names the field. On two meshes apart the contact itself is refused as
    well (the stress solve has no tie between separate meshes), which is its own finding."""
    spec = study(joint(conductance=CONDUCTANCE), kind="thermal_stress", supports=[Fixed(faces=F(BOTTOM))])
    for known in (None, mesh):
        named = [c for c in blocking(check_study(spec, mesh=known)) if c.name == "backend_support" and c.subject == "contacts[0].conductance"]
        assert len(named) == 1 and "solver.backend" not in {c.subject for c in blocking(check_study(spec, mesh=known))}
        assert "would run on the in-house solver" in named[0].message and "it does not take a thermal contact conductance" in named[0].message
        assert named[0].hint == "Remove or change that input: no engine here can do it in this study as it stands."
    tie, = (c for c in blocking(check_study(spec, mesh=mesh)) if c.subject == "contacts[0]")
    assert "a bonded contact between faces that do not share their nodes" in tie.message
    with pytest.raises(NotSupportedError) as caught:
        run_study(mesh, spec, MATERIALS)
    assert caught.value.code == "contact_not_supported"
