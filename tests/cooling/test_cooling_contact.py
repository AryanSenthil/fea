"""Cooling studies of parts that are meshed apart: heat across their contacts, and no cooling where they touch.

Two boxes are stacked, each with its own mesh, so they share no nodes and their triangles do not match where they touch.
The figures in the comments and docstrings were measured on these meshes.
"""

import numpy as np
import pytest
from cooling_parts import block_part
from cooling_stacks import Z0, Z1, apart, box_part, face, stack

from fea.cooling.study import run_cooling_study, supported
from fea.core.errors import InputError
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import (
    Contact,
    CoolingEnvironment,
    HeatFlow,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)

thermal = pytest.importorskip("fea.fem.thermal")
pytest.importorskip("fea.studies.inhouse")
from fea.fem.thermal_contact import CAVITY_NOT_FOUND, PERFECT_CONTACT_FACTOR  # noqa: E402

TA = 293.15
ALUMINIUM, STEEL = get_material("aluminum_6061_t6"), get_material("steel")
MATERIALS = {1: ALUMINIUM, 2: STEEL}
#: An aluminium block (body 1, coarse) with a steel block on top (body 2, finer); 5 W enter through the bottom.
WIDTH, LOWER, UPPER, POWER = 0.05, 0.02, 0.03, 5.0
COARSE, FINE = (3, 3, 2), (4, 5, 3)
CONDUCTANCE = 800.0  # W/(m^2 K), a dry joint between metals
FLUX = POWER / WIDTH**2
TOP, BOTTOM, JOINT = face(2, Z1), face(1, Z0), (face(1, Z1), face(2, Z0))

# Limits of round-off, each about ten times what was measured.
EXACT = 3e-10  # relative, for what is exact in theory through a film iteration that ends in a solve to round-off: measured 1e-12 to 2.1e-11
AREA_RTOL = 1e-13  # areas cut on flat faces, with abs=0.0 so that this is the limit in force: measured 5e-16 to 8.1e-15
STORED_RTOL = 1.5e-10  # heat that crosses in a time step against the heat the far part stored in it: measured 1.3e-11 of the largest
JUMP_ATOL = 7e-9  # K, the jump a bonded contact leaves against the stack that shares its nodes: measured 6.6e-10
AIR_ATOL = 2.5e-9  # K, a part that gets no heat against the air temperature: measured 2.3e-10
START_ATOL = 5e-13  # W, the heat across a contact while both sides are at one temperature: measured 4.4e-14


def faces(*ids) -> FacesById:
    return FacesById(ids=list(ids))


def study_of(contacts=(), environment=None, **more) -> StudySpec:
    parts = [MaterialAssignment(bodies=BodiesById(ids=[1]), material="aluminum_6061_t6"),
             MaterialAssignment(bodies=BodiesById(ids=[2]), material="steel")]
    return StudySpec(type="electronics_cooling", name="stack", materials=parts, thermal=[HeatFlow(faces=faces(BOTTOM), power=POWER)],
                     environment=environment or CoolingEnvironment(), contacts=list(contacts), **more)


def joint(**more) -> Contact:
    return Contact(faces_a=faces(JOINT[0]), faces_b=faces(JOINT[1]), **more)


def films(result, step: int = 0) -> dict[int, dict]:
    return {row["face"]: row for row in result.steps[step].meta["films"]}


def checks(result) -> dict[str, str]:
    return {c.name: c.status for c in result.checks}


@pytest.fixture(scope="module")
def parts():
    return stack(WIDTH, (LOWER, UPPER), [COARSE, FINE])


# ------------------------------------------------------------------ two slabs in series under a film
def test_two_slabs_meshed_apart_are_slabs_in_series(parts):
    """Only the top of the upper block is cooled, so the heat goes straight up: the cooled face is ``q / h_film`` above the
    air, and the heated face ``q (L2/k2 + 1/h_c + L1/k1)`` above that, with a jump of ``q / h_c`` = 2.5 K at the joint.
    Measured against that, with the film coefficient the run reports: 1.7e-12 for both faces (437.27 K and 441.21 K) and
    2.3e-12 for the jump and for the 5 W that cross."""
    mesh, model = parts
    r = run_cooling_study(mesh, study_of([joint(conductance=CONDUCTANCE)], CoolingEnvironment(faces=faces(TOP))), MATERIALS, model)
    T = r.steps[0].node_fields["temperature"]
    cooled = TA + FLUX / films(r)[TOP]["film_coefficient"]
    heated = cooled + FLUX * (UPPER / STEEL.conductivity + 1.0 / CONDUCTANCE + LOWER / ALUMINIUM.conductivity)
    assert T[mesh.face_nodes([TOP])] == pytest.approx(cooled, rel=EXACT, abs=0.0)
    assert T[mesh.face_nodes([BOTTOM])] == pytest.approx(heated, rel=EXACT, abs=0.0)
    row, = r.steps[0].meta["contacts"]
    assert row["temperature_a"] - row["temperature_b"] == pytest.approx(FLUX / CONDUCTANCE, rel=EXACT, abs=0.0)
    assert row["heat"] == pytest.approx(POWER, rel=EXACT, abs=0.0) and row["conductance"] == CONDUCTANCE and row["basis"] == "given"
    assert row["area"] == pytest.approx(WIDTH**2, rel=AREA_RTOL, abs=0.0) and row["matched_share_a"] == pytest.approx(1.0, rel=AREA_RTOL, abs=0.0)
    # the heat that crosses stays inside the model: it is listed, and it is in none of the sums
    assert r.summary["heat_by_contact"] == [{"contact": 0, "faces_a": [JOINT[0]], "faces_b": [JOINT[1]], "heat": row["heat"]}]
    assert r.summary["heat_in"] == pytest.approx(POWER, rel=EXACT, abs=0.0) and r.summary["heat_out"] == pytest.approx(POWER, rel=EXACT, abs=0.0)
    # parts that are meshed apart and touch could close a cavity between them, which is not found yet: a check of its own
    # says so, and the one on the parts passes, because the contact joins all that touches
    assert checks(r) == {"solver_residual": "pass", "thermal_balance": "pass", "film_iteration": "pass", "film_correlations": "pass",
                         "film_uncertainty": "pass", "thermal_contact": "pass", "separate_parts": "pass", "cavity_between_parts": "warn"}
    found = next(c for c in r.checks if c.name == "separate_parts")
    assert found.details["touching_without_contact"] == [] and found.details["groups_without_heat_exchange"] == 1
    cavity = next(c for c in r.checks if c.name == "cavity_between_parts")
    assert CAVITY_NOT_FOUND in cavity.message and "in 1 place (25 cm^2 in all)" in cavity.message
    assert CAVITY_NOT_FOUND not in found.message
    said = [a.text for a in r.assumptions if a.topic == "contact"]
    assert cavity.message in said and found.message not in said
    assert any("passes heat with the conductance given, 800 W/(m^2 K)" in text and "25 cm^2" in text for text in said)
    assert not any("conduct heat perfectly" in text for text in said)  # a resistance was given


def test_a_bonded_contact_between_two_meshes_is_the_stack_that_shares_its_nodes(parts):
    """With no conductance a bonded contact is perfect contact. The same two blocks in one mesh that shares its nodes at
    the joint give the same temperatures but for the jump the large conductance leaves: ``q`` over 250 times the
    conductance of one element of the steel side (50 W/(m K) over its depth of 10 mm), 1.6e-3 K here. Measured: the
    cooled faces agree to 1.5e-12, and the heated faces differ by that jump to 6.6e-10 K."""
    mesh, model = parts
    only_top = CoolingEnvironment(faces=faces(TOP))
    r = run_cooling_study(mesh, study_of([joint()], only_top), MATERIALS, model)
    row, = r.steps[0].meta["contacts"]
    assert row["basis"] == "perfect contact" and row["heat"] == pytest.approx(POWER, rel=EXACT, abs=0.0)
    one, one_model = block_part(*(np.linspace(0.0, WIDTH, 4),) * 2, [0.0, LOWER / 2, LOWER, LOWER + UPPER / 2, LOWER + UPPER],
                                np.broadcast_to(np.array([1, 1, 2, 2]), (3, 3, 4)))
    top = max(f.id for f in one_model.faces if f.normal[2] > 0.99)
    bottom = next(f.id for f in one_model.faces if f.normal[2] < -0.99 and f.body == 1)
    shared = run_cooling_study(one, study_of(environment=CoolingEnvironment(faces=faces(top))).model_copy(
        update={"thermal": [HeatFlow(faces=faces(bottom), power=POWER)]}), MATERIALS, one_model)
    jump = FLUX / row["conductance"]
    assert jump == pytest.approx(FLUX * (UPPER / FINE[2]) / STEEL.conductivity / PERFECT_CONTACT_FACTOR, rel=EXACT, abs=0.0)  # 1.6e-3 K
    assert PERFECT_CONTACT_FACTOR == 250.0 and "contacts" not in shared.steps[0].meta
    T, T_shared = (x.steps[0].node_fields["temperature"] for x in (r, shared))
    assert T[mesh.face_nodes([TOP])].mean() == pytest.approx(T_shared[one.face_nodes([top])].mean(), rel=EXACT, abs=0.0)
    assert T[mesh.face_nodes([BOTTOM])].mean() - T_shared[one.face_nodes([bottom])].mean() == pytest.approx(jump, abs=JUMP_ATOL)
    said = [a.text for a in r.assumptions if a.topic == "contact"]
    assert any("perfect thermal contact between two meshes that share no nodes" in text and "250 times" in text for text in said)


# ------------------------------------------------------------------ faces that touch are not cooled
def test_faces_that_touch_are_not_cooled(parts):
    """Every outer face is cooled but the heated one and the two that lie against each other. The areas in contact with
    the air are those of the eight side walls and the top (to 2.4e-15); the joint has none, with a contact or without.
    With the contact, the 3.31 W that cross are what the upper block gives off (to 3e-12). Without it the upper block stays
    at the air temperature (to 2.3e-10 K) and the lower one is 66 K warmer than with it."""
    mesh, model = parts
    with_joint = run_cooling_study(mesh, study_of([joint(conductance=CONDUCTANCE)]), MATERIALS, model)
    without = run_cooling_study(mesh, study_of(), MATERIALS, model)
    walls = {**{face(1, k): WIDTH * LOWER for k in (1, 2, 3, 4)}, **{face(2, k): WIDTH * UPPER for k in (1, 2, 3, 4)}, TOP: WIDTH**2}
    for r in (with_joint, without):
        assert {i: row["area"] for i, row in films(r).items()} == pytest.approx(walls, rel=AREA_RTOL, abs=0.0)
        assert any("Not cooled, because another body covers them: faces 6, 11." in a.text for a in r.assumptions)
        assert r.summary["heat_by_convection"] == pytest.approx(POWER, rel=EXACT, abs=0.0)
    assert with_joint.steps[0].meta["contacts"][0]["heat"] == pytest.approx(
        sum(sum(films(with_joint)[i][kind] for kind in ("convection", "radiation")) for i in films(with_joint) if i > 6), rel=EXACT, abs=0.0)

    # without a contact no heat crosses: the upper block stays at the air temperature, and the check names the place
    check = next(c for c in without.checks if c.name == "separate_parts")
    assert check.status == "warn" and "face 6 and face 11 (25 cm^2)" in check.message and "not cooled there" in check.message
    assert check.details["bodies"] == [[1], [2]] and check.details["groups_without_heat_exchange"] == 2
    (pair,) = check.details["touching_without_contact"]
    assert pair["faces"] == [6, 11] and pair["area"] == pytest.approx(WIDTH**2, rel=AREA_RTOL, abs=0.0)
    assert without.summary["min_temperature"] == pytest.approx(TA, abs=AIR_ATOL) and "contacts" not in without.steps[0].meta
    assert without.summary["max_temperature"] > with_joint.summary["max_temperature"] + 10.0  # all 5 W leave by the lower block alone
    said = [a.text for a in without.assumptions if a.topic == "contact"]
    assert check.message in said and not any("conduct heat perfectly" in text for text in said)
    joined = next(c for c in with_joint.checks if c.name == "separate_parts")
    assert joined.status == "pass" and joined.details["touching_without_contact"] == [] and "No heat crosses there" not in joined.message
    # the status of the check on the parts tells the study that lacks a contact from the one that has it; the cavity warns in both
    assert checks(without)["cavity_between_parts"] == checks(with_joint)["cavity_between_parts"] == "warn"


def test_a_small_part_on_a_large_one_leaves_the_rest_of_the_face_to_the_air():
    """A 20 mm block on a 50 mm one, off its grid lines: 16 % of the large top is covered. The area of that face in
    contact with the air is the rest to 1.8e-15, the small block's foot has none, and the heat that crosses the contact is
    the 1.38 W the small block gives off (to 2e-12). A triangle of the large top that the small block covers in part is
    cooled over its open share, spread evenly over the triangle."""
    small, at = 0.02, (0.013, 0.017)
    mesh, model = apart([box_part((WIDTH, WIDTH, LOWER), COARSE), box_part((small, small, UPPER), (2, 3, 2), (*at, LOWER))])
    r = run_cooling_study(mesh, study_of([joint(conductance=CONDUCTANCE)]), MATERIALS, model)
    rows = films(r)
    assert rows[JOINT[0]]["area"] == pytest.approx(WIDTH**2 - small**2, rel=AREA_RTOL, abs=0.0) and JOINT[1] not in rows
    assert any(f"Face {JOINT[0]} is 16 % covered by another body: only the open part is cooled" in a.text for a in r.assumptions)
    row, = r.steps[0].meta["contacts"]
    assert (row["area"], row["matched_share_a"], row["matched_share_b"]) == pytest.approx((small**2, small**2 / WIDTH**2, 1.0), rel=AREA_RTOL, abs=0.0)
    given_off = sum(rows[i]["convection"] + rows[i]["radiation"] for i in rows if i > 6)
    assert row["heat"] == pytest.approx(given_off, rel=EXACT, abs=0.0) and 0.0 < given_off < POWER
    assert r.summary["heat_by_convection"] == pytest.approx(POWER, rel=EXACT, abs=0.0)
    parts_found = next(c for c in r.checks if c.name == "separate_parts")
    assert checks(r)["thermal_contact"] == "pass" and parts_found.details["touching_without_contact"] == []
    assert parts_found.status == "pass" and checks(r)["cavity_between_parts"] == "warn"


def test_radiation_and_a_contact_are_solved_together(parts):
    """With an emissivity the equations are no longer linear, and the contact is in every Newton step: the heat balance
    closes (measured 7e-12), and the heat across the joint is what the upper block radiates and convects away (to 4e-11).
    2.03 W of the 5 W leave by radiation."""
    mesh, model = parts
    r = run_cooling_study(mesh, study_of([joint()], CoolingEnvironment(emissivity=0.85)), MATERIALS, model)
    rows = films(r)
    given_off = sum(rows[i]["convection"] + rows[i]["radiation"] for i in rows if i > 6)
    assert r.summary["heat_by_radiation"] > 0.5 and r.summary["heat_imbalance_relative"] < EXACT
    assert r.steps[0].meta["contacts"][0]["heat"] == pytest.approx(given_off, rel=EXACT, abs=0.0)
    assert checks(r)["thermal_balance"] == "pass" and checks(r)["thermal_contact"] == "pass"


# ------------------------------------------------------------------ in time
def test_in_time_the_heat_that_crosses_is_the_heat_the_far_part_stores(parts):
    """Only the lower block is cooled, so the upper one is insulated but for the joint: in every backward-Euler step the
    heat that crosses the contact at the end of the step is the heat the upper block stored over it. Measured: 1.3e-11 of
    the largest flow (3.34 W), over 10 steps of 60 s. The joint is listed in every step, and the run ends with the checks
    of a steady one."""
    mesh, model = parts
    lower_walls = faces(*(face(1, k) for k in (1, 2, 3, 4)))
    n_steps, dt = 10, 60.0
    spec = study_of([joint(conductance=CONDUCTANCE)], CoolingEnvironment(faces=lower_walls), thermal_options=ThermalOptions(transient=True, initial_temperature=TA),
                    transient=TransientOptions(duration=n_steps * dt, initial_increment=dt), solver=SolverOptions(extra={"film_band": False}))
    r = run_cooling_study(mesh, spec, MATERIALS, model)
    capacity = thermal.assemble_capacity(mesh, MATERIALS)
    upper = np.unique(mesh.tets[mesh.tet_body == 2])
    stored = [float((capacity[upper] @ (b.node_fields["temperature"] - a.node_fields["temperature"])).sum()) / dt
              for a, b in zip(r.steps, r.steps[1:], strict=False)]
    crossed = [step.meta["contacts"][0]["heat"] for step in r.steps[1:]]
    assert len(crossed) == n_steps and r.steps[0].meta["contacts"][0]["heat"] == pytest.approx(0.0, abs=START_ATOL)  # one temperature at the start
    assert crossed == pytest.approx(stored, rel=STORED_RTOL, abs=STORED_RTOL * max(crossed))
    assert crossed[0] < crossed[1] < crossed[2] and 0.5 < crossed[-1] < POWER  # the joint warms up
    assert [step.meta["heat_balance"]["by_contact"][0]["heat"] for step in r.steps[1:]] == crossed
    assert r.summary["heat_by_contact"][0]["heat"] == crossed[-1] and r.summary["energy_imbalance_relative"] < EXACT
    assert checks(r) == {"solver_residual": "pass", "thermal_balance": "pass", "film_iteration": "pass", "film_correlations": "pass",
                         "thermal_contact": "pass", "separate_parts": "pass", "cavity_between_parts": "warn"}
    assert "at the end of the run" in next(c for c in r.checks if c.name == "thermal_contact").message


# ------------------------------------------------------------------ what lies against what
def test_the_outer_faces_of_two_thin_sheets_stay_cooled():
    """Two sheets 100 x 100 x 1 mm, one on the other and bonded there (a lap joint). On 33 mm triangles their outer
    faces are 2 mm apart, 0.06 of the triangle size: they were taken to lie against each other, lost their cooling, and
    the sheets ran at 88.5 degC. The two faces look away from each other and do not touch: both are cooled over all
    of their 100 cm^2 (to 5e-15), and the hottest point is at 36.88 degC, as on 8 mm triangles (36.90 degC)."""
    width, thickness = 0.1, 0.001
    hottest = []
    for cells in (3, 12):
        mesh, model = apart([box_part((width, width, thickness), (cells, cells, 1)),
                             box_part((width, width, thickness), (cells + 1, cells + 1, 1), (0.0, 0.0, thickness))])
        spec = StudySpec(type="electronics_cooling", name="lap", materials=[MaterialAssignment(bodies=BodiesById(ids=[1, 2]), material="aluminum_6061_t6")],
                         thermal=[HeatFlow(faces=faces(face(1, 1)), power=2.0)], environment=CoolingEnvironment(), contacts=[joint()])
        r = run_cooling_study(mesh, spec, {1: ALUMINIUM, 2: ALUMINIUM}, model)
        rows = films(r)
        assert JOINT[0] not in rows and JOINT[1] not in rows
        assert (rows[BOTTOM]["area"], rows[TOP]["area"]) == pytest.approx((width**2, width**2), rel=AREA_RTOL, abs=0.0)
        assert r.steps[0].meta["contacts"][0]["area"] == pytest.approx(width**2, rel=AREA_RTOL, abs=0.0)
        hottest.append(r.summary["max_temperature"] - 273.15)
    assert hottest == pytest.approx([36.88, 36.90], abs=0.01)


def test_a_cavity_that_parts_meshed_apart_close_is_not_found_and_the_result_says_so():
    """A cup with a pocket 20 x 20 x 20 mm and a lid on it. In one mesh that shares its nodes the pocket is found to be
    closed, and its four walls and its floor are not cooled. With the lid meshed apart and bonded to the rim the pocket
    is not found: its walls and floor are cooled as if open to the air (0.42 of the 3 W leave there, and the hottest
    point is 3.6 K lower). That is wrong, and until such cavities are found the result says it: the check on the parts
    warns, and the sentence is among the assumptions. This test holds the statement; it must change with the fix."""
    grid = np.linspace(0.0, 0.06, 4)
    cup = np.ones((3, 3, 2), dtype=int)
    cup[1, 1, 1] = 0
    one_piece = np.ones((3, 3, 3), dtype=int)
    one_piece[1, 1, 1], one_piece[:, :, 2] = 0, 2

    def solved(mesh, model, contacts):
        bottom = next(f.id for f in model.faces if f.body == 1 and f.normal[2] < -0.99 and abs(f.centroid[2]) < 1e-9)
        pocket = [f.id for f in model.faces if f.body == 1 and 0.019 < f.centroid[0] < 0.041 and 0.019 < f.centroid[1] < 0.041
                  and 0.009 < f.centroid[2] < 0.029]
        spec = StudySpec(type="electronics_cooling", name="cup", materials=[MaterialAssignment(bodies=BodiesById(ids=[1, 2]), material="aluminum_6061_t6")],
                         thermal=[HeatFlow(faces=faces(bottom), power=3.0)], environment=CoolingEnvironment(), contacts=contacts)
        return run_cooling_study(mesh, spec, {1: ALUMINIUM, 2: ALUMINIUM}, model), pocket

    shared, pocket = solved(*block_part(grid, grid, [0.0, 0.01, 0.03, 0.04], one_piece), [])
    assert len(pocket) == 5 and not set(pocket) & set(films(shared))
    assert any("Not cooled, because they line a closed cavity" in a.text for a in shared.assumptions)
    assert not {"separate_parts", "cavity_between_parts"} & set(checks(shared))
    assert not any(CAVITY_NOT_FOUND in a.text for a in shared.assumptions)

    mesh, model = apart([block_part(grid, grid, [0.0, 0.01, 0.03], cup), box_part((0.06, 0.06, 0.01), (4, 4, 1), (0.0, 0.0, 0.03))])
    rim = next(f.id for f in model.faces if f.body == 1 and f.normal[2] > 0.99 and abs(f.centroid[2] - 0.03) < 1e-9)
    lid = next(f.id for f in model.faces if f.body == 2 and f.normal[2] < -0.99)
    r, pocket = solved(mesh, model, [Contact(faces_a=faces(rim), faces_b=faces(lid))])
    rows = films(r)
    assert set(pocket) <= set(rows)  # the defect that is stated: the pocket is cooled
    assert sum(rows[i]["convection"] + rows[i]["radiation"] for i in pocket) == pytest.approx(0.42, abs=0.01)
    found = next(c for c in r.checks if c.name == "separate_parts")
    assert found.status == "pass" and found.details["touching_without_contact"] == []
    cavity = next(c for c in r.checks if c.name == "cavity_between_parts")
    assert cavity.status == "warn" and CAVITY_NOT_FOUND in cavity.message and "The temperatures are then too low." in cavity.message
    assert [(a.source, a.topic, a.text) for a in r.assumptions if CAVITY_NOT_FOUND in a.text] == [("engine", "contact", cavity.message)]
    assert any("conduct heat perfectly" in a.text for a in r.assumptions)  # the parts do exchange heat: that remark stands


def test_a_gap_that_counts_as_covering_is_named_with_its_width():
    """Two plates 0.5 mm apart with no contact. On 16.7 mm triangles the gap is 0.03 of the element size, so the two
    faces count as lying against each other and are not cooled; on 4.2 mm triangles it is 0.12, and they are cooled as
    the walls of a gap. Which of the two a real gap gets depends on the mesh, so the first result names the rule and
    the 0.5 mm it found, in the check on the parts and beside the faces it did not cool."""
    said = {}
    for cells in (3, 12):
        mesh, model = apart([box_part((WIDTH, WIDTH, 0.01), (cells, cells, 1)),
                             box_part((WIDTH, WIDTH, 0.01), (cells + 1, cells + 1, 1), (0.0, 0.0, 0.0105))])
        spec = StudySpec(type="electronics_cooling", name="gap", materials=[MaterialAssignment(bodies=BodiesById(ids=[1, 2]), material="aluminum_6061_t6")],
                         thermal=[HeatFlow(faces=faces(BOTTOM), power=2.0)], environment=CoolingEnvironment())
        r = run_cooling_study(mesh, spec, {1: ALUMINIUM, 2: ALUMINIUM}, model)
        said[cells] = (set(JOINT) & set(films(r)), next(c for c in r.checks if c.name == "separate_parts"), [a.text for a in r.assumptions])
    cooled, found, texts = said[3]
    assert not cooled and "face 6 and face 11 (25 cm^2, up to 0.5 mm apart)" in found.message
    assert "whether they count as lying against each other depends on the element size" in found.message
    (pair,) = found.details["touching_without_contact"]
    assert pair["largest_gap"] == pytest.approx(0.0005, rel=AREA_RTOL, abs=0.0) and pair["largest_gap_share"] == pytest.approx(0.03, rel=AREA_RTOL, abs=0.0)
    assert found.details["gap_limit_share"] == 0.1
    rule = "closer than 0.1 of an element size, measured along the normal"
    assert any(text.startswith("Parts that are meshed apart cover each other where their faces lie against each other.") and rule in text
               and "the largest distance found is 0.5 mm, between face 6 and face 11" in text for text in texts)
    cooled, found, texts = said[12]
    assert cooled == set(JOINT) and found.details["touching_without_contact"] == []
    assert "No faces of different parts were found to lie against each other." in found.message and rule in found.message
    assert not any("cover each other" in text for text in texts)


def test_a_bonded_contact_that_lists_one_face_more_than_the_shared_interface_adds_nothing():
    """A chip on a board in one mesh that shares its nodes, and a bonded contact that names the chip's bottom and one
    of its side walls against the board's top: 25 of the 35 nodes of that side are shared. The bodies conduct as one
    piece there already and the side wall touches nothing, so the contact adds nothing: the temperatures are those of
    the run without it to the last bit, no contact is listed, and a note says why. (It was held as a perfect contact
    'between two meshes that share no nodes', with 0 W across.)"""
    body = np.zeros((5, 5, 2), dtype=int)
    body[:, :, 0], body[1:3, 1:3, 1] = 1, 2
    mesh, model = block_part(np.linspace(0.0, WIDTH, 6), np.linspace(0.0, WIDTH, 6), [0.0, 0.01, 0.02], body)
    by_normal = {(f.body, tuple(round(v) for v in f.normal)): f.id for f in model.faces}
    board_top, board_bottom, chip_bottom, chip_side = (by_normal[key] for key in ((1, (0, 0, 1)), (1, (0, 0, -1)), (2, (0, 0, -1)), (2, (-1, 0, 0))))
    listed = Contact(faces_a=faces(chip_bottom, chip_side), faces_b=faces(board_top))

    def run(contacts):
        spec = study_of(contacts).model_copy(update={"thermal": [HeatFlow(faces=faces(board_bottom), power=POWER)]})
        return run_cooling_study(mesh, spec, MATERIALS, model)

    plain, with_contact = run([]), run([listed])
    assert np.array_equal(with_contact.steps[0].node_fields["temperature"], plain.steps[0].node_fields["temperature"])
    assert "contacts" not in with_contact.steps[0].meta and checks(with_contact) == checks(plain)
    assert not any("share no nodes" in a.text for a in with_contact.assumptions)
    assert any("contact 0 (bonded) joins faces that share their nodes" in note and "nothing was added" in note for note in with_contact.provenance.notes)
    system = thermal.assemble_thermal(mesh, study_of([listed]).model_copy(update={"thermal": []}), MATERIALS)
    assert system.contacts == [] and abs(system.K - thermal.assemble_thermal(mesh, study_of().model_copy(update={"thermal": []}), MATERIALS).K).max() == 0.0


def test_a_statement_of_the_owner_in_the_words_of_the_engine_stays(parts):
    """Two parts with no contact exchange no heat, so the engine's remark that touching bodies conduct heat perfectly is
    taken out. The same sentence written by the owner is the owner's, and stays on the result."""
    mesh, model = parts
    words = "Touching bodies conduct heat perfectly: no contact resistance."
    r = run_cooling_study(mesh, study_of(assumptions=[words]), MATERIALS, model)
    assert [(a.text, a.source) for a in r.assumptions if a.text == words] == [(words, "owner")]


# ------------------------------------------------------------------ refusals
def test_a_contact_that_cannot_be_honoured_is_refused_by_name(parts):
    mesh, model = parts
    loose = study_of([joint(kind="frictionless")])
    assert supported(loose) == (False, "contact 0 is frictionless and gives no conductance: faces that can part are not in perfect thermal "
                                       "contact, so nothing says how much heat crosses them")
    with pytest.raises(InputError, match="gives no conductance") as e:
        run_cooling_study(mesh, loose, MATERIALS, model)
    assert e.value.code == "contact_conductance_missing" and "contacts[0]" in e.value.hint
    # with a conductance a contact that can part runs: it is taken as closed where the faces touch
    closed = run_cooling_study(mesh, study_of([joint(kind="frictionless", conductance=CONDUCTANCE)]), MATERIALS, model)
    assert any("taken as closed wherever the faces touch" in a.text for a in closed.assumptions)

    with pytest.raises(InputError, match="do not lie against each other") as e:  # the two tops
        run_cooling_study(mesh, study_of([Contact(faces_a=faces(face(1, Z1)), faces_b=faces(TOP))]), MATERIALS, model)
    assert e.value.code == "contact_faces_apart"

    one, one_model = block_part(*(np.linspace(0.0, WIDTH, 4),) * 2, [0.0, LOWER, LOWER + UPPER], np.broadcast_to(np.array([1, 2]), (3, 3, 2)))
    up = next(f.id for f in one_model.faces if f.normal[2] > 0.99 and f.body == 1)
    down = next(f.id for f in one_model.faces if f.normal[2] < -0.99 and f.body == 2)
    low = next(f.id for f in one_model.faces if f.normal[2] < -0.99 and f.body == 1)
    on_shared = study_of([Contact(faces_a=faces(up), faces_b=faces(down), conductance=CONDUCTANCE)]).model_copy(
        update={"thermal": [HeatFlow(faces=faces(low), power=POWER)]})
    assert supported(on_shared) == (True, "")  # the study alone does not show it; the nodes of the mesh do
    with pytest.raises(InputError, match="share 49 of 49 nodes") as e:
        run_cooling_study(one, on_shared, MATERIALS, one_model)
    assert e.value.code == "contact_on_shared_nodes" and "conformal_interfaces false" in e.value.hint
    assert e.value.hint.endswith("or leave the conductance out: bodies that share their nodes conduct as one piece")
    # a contact that can part and gives no conductance, on shared nodes: the first way named is one that runs
    can_part = on_shared.model_copy(update={"contacts": [Contact(kind="frictionless", faces_a=faces(up), faces_b=faces(down))]})
    with pytest.raises(InputError, match="is frictionless, and its two sides share 49 of 49 nodes") as e:
        run_cooling_study(one, can_part, MATERIALS, one_model)
    assert e.value.code == "contact_on_shared_nodes" and e.value.hint.startswith("contacts[0]: make the contact bonded: ")
    assert "leave the conductance out" not in e.value.hint  # it gives none
    bonded = on_shared.model_copy(update={"contacts": [Contact(faces_a=faces(up), faces_b=faces(down))]})
    assert run_cooling_study(one, bonded, MATERIALS, one_model).summary["heat_in"] == pytest.approx(POWER, rel=EXACT, abs=0.0)

    # two faces of one body: a mistake in the study, as in a thermal study, and not a limit of the cooling engine
    with pytest.raises(InputError, match="which are both faces of body 1") as e:
        run_cooling_study(mesh, study_of([Contact(faces_a=faces(BOTTOM), faces_b=faces(face(1, Z1)), conductance=CONDUCTANCE)]), MATERIALS, model)
    assert e.value.code == "contact_same_body" and "name faces of two different bodies" in e.value.hint
