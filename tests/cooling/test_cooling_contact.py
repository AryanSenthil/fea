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

TA = 293.15
ALUMINIUM, STEEL = get_material("aluminum_6061_t6"), get_material("steel")
MATERIALS = {1: ALUMINIUM, 2: STEEL}
#: An aluminium block (body 1, coarse) with a steel block on top (body 2, finer); 5 W enter through the bottom.
WIDTH, LOWER, UPPER, POWER = 0.05, 0.02, 0.03, 5.0
COARSE, FINE = (3, 3, 2), (4, 5, 3)
CONDUCTANCE = 800.0  # W/(m^2 K), a dry joint between metals
FLUX = POWER / WIDTH**2
TOP, BOTTOM, JOINT = face(2, Z1), face(1, Z0), (face(1, Z1), face(2, Z0))

# Limits, each with what was measured.
EXACT = 1e-9  # relative, for what is exact in theory through a film iteration that ends in a solve to round-off: measured 2e-12 to 4e-11
AREA_RTOL = 1e-12  # areas cut on flat faces: measured 2.4e-15
STORED_RTOL = 1e-9  # heat that crosses in a time step against the heat the far part stored in it: measured 7.5e-12 of the largest
JUMP_ATOL = 1e-7  # K, the jump a bonded contact leaves against the stack that shares its nodes: measured 2.2e-9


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
    assert T[mesh.face_nodes([TOP])] == pytest.approx(cooled, rel=EXACT)
    assert T[mesh.face_nodes([BOTTOM])] == pytest.approx(heated, rel=EXACT)
    row, = r.steps[0].meta["contacts"]
    assert row["temperature_a"] - row["temperature_b"] == pytest.approx(FLUX / CONDUCTANCE, rel=EXACT)
    assert row["heat"] == pytest.approx(POWER, rel=EXACT) and row["conductance"] == CONDUCTANCE and row["basis"] == "given"
    assert row["area"] == pytest.approx(WIDTH**2, rel=AREA_RTOL) and row["matched_share_a"] == pytest.approx(1.0, rel=AREA_RTOL)
    # the heat that crosses stays inside the model: it is listed, and it is in none of the sums
    assert r.summary["heat_by_contact"] == [{"contact": 0, "faces_a": [JOINT[0]], "faces_b": [JOINT[1]], "heat": row["heat"]}]
    assert r.summary["heat_in"] == pytest.approx(POWER, rel=EXACT) and r.summary["heat_out"] == pytest.approx(POWER, rel=EXACT)
    assert checks(r) == {"solver_residual": "pass", "thermal_balance": "pass", "film_iteration": "pass", "film_correlations": "pass",
                         "film_uncertainty": "pass", "thermal_contact": "pass", "separate_parts": "pass"}
    said = [a.text for a in r.assumptions if a.topic == "contact"]
    assert any("passes heat with the conductance given, 800 W/(m^2 K)" in text and "25 cm^2" in text for text in said)
    assert not any("conduct heat perfectly" in text for text in said)  # a resistance was given


def test_a_bonded_contact_between_two_meshes_is_the_stack_that_shares_its_nodes(parts):
    """With no conductance a bonded contact is perfect contact. The same two blocks in one mesh that shares its nodes at
    the joint give the same temperatures but for the jump the large conductance leaves: ``q`` over 500 times the
    conductance of one element of the steel side, 8.9e-4 K here. Measured: the cooled faces agree to 5e-12, and the heated
    faces differ by that jump to 2.2e-9 K."""
    mesh, model = parts
    only_top = CoolingEnvironment(faces=faces(TOP))
    r = run_cooling_study(mesh, study_of([joint()], only_top), MATERIALS, model)
    row, = r.steps[0].meta["contacts"]
    assert row["basis"] == "perfect contact" and row["heat"] == pytest.approx(POWER, rel=EXACT)
    one, one_model = block_part(*(np.linspace(0.0, WIDTH, 4),) * 2, [0.0, LOWER / 2, LOWER, LOWER + UPPER / 2, LOWER + UPPER],
                                np.broadcast_to(np.array([1, 1, 2, 2]), (3, 3, 4)))
    top = max(f.id for f in one_model.faces if f.normal[2] > 0.99)
    bottom = next(f.id for f in one_model.faces if f.normal[2] < -0.99 and f.body == 1)
    shared = run_cooling_study(one, study_of(environment=CoolingEnvironment(faces=faces(top))).model_copy(
        update={"thermal": [HeatFlow(faces=faces(bottom), power=POWER)]}), MATERIALS, one_model)
    jump = FLUX / row["conductance"]
    assert 0.0 < jump < 1e-3 and "contacts" not in shared.steps[0].meta
    T, T_shared = (x.steps[0].node_fields["temperature"] for x in (r, shared))
    assert T[mesh.face_nodes([TOP])].mean() == pytest.approx(T_shared[one.face_nodes([top])].mean(), rel=EXACT)
    assert T[mesh.face_nodes([BOTTOM])].mean() - T_shared[one.face_nodes([bottom])].mean() == pytest.approx(jump, abs=JUMP_ATOL)
    said = [a.text for a in r.assumptions if a.topic == "contact"]
    assert any("perfect thermal contact between two meshes that share no nodes" in text and "500 times" in text for text in said)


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
        assert {i: row["area"] for i, row in films(r).items()} == pytest.approx(walls, rel=AREA_RTOL)
        assert any("Not cooled, because another body covers them: faces 6, 11." in a.text for a in r.assumptions)
        assert r.summary["heat_by_convection"] == pytest.approx(POWER, rel=EXACT)
    assert with_joint.steps[0].meta["contacts"][0]["heat"] == pytest.approx(
        sum(sum(films(with_joint)[i][kind] for kind in ("convection", "radiation")) for i in films(with_joint) if i > 6), rel=EXACT)

    # without a contact no heat crosses: the upper block stays at the air temperature, and the check names the place
    check = next(c for c in without.checks if c.name == "separate_parts")
    assert check.status == "warn" and "face 6 and face 11 (25 cm^2)" in check.message and "not cooled there" in check.message
    assert check.details["bodies"] == [[1], [2]] and check.details["groups_without_heat_exchange"] == 2
    (pair,) = check.details["touching_without_contact"]
    assert pair["faces"] == [6, 11] and pair["area"] == pytest.approx(WIDTH**2, rel=AREA_RTOL)
    assert without.summary["min_temperature"] == pytest.approx(TA, abs=1e-6) and "contacts" not in without.steps[0].meta
    assert without.summary["max_temperature"] > with_joint.summary["max_temperature"] + 10.0  # all 5 W leave by the lower block alone
    said = [a.text for a in without.assumptions if a.topic == "contact"]
    assert check.message in said and not any("conduct heat perfectly" in text for text in said)
    assert next(c for c in with_joint.checks if c.name == "separate_parts").status == "pass"


def test_a_small_part_on_a_large_one_leaves_the_rest_of_the_face_to_the_air():
    """A 20 mm block on a 50 mm one, off its grid lines: 16 % of the large top is covered. The area of that face in
    contact with the air is the rest to 1.8e-15, the small block's foot has none, and the heat that crosses the contact is
    the 1.38 W the small block gives off (to 2e-12). A triangle of the large top that the small block covers in part is
    cooled over its open share, spread evenly over the triangle."""
    small, at = 0.02, (0.013, 0.017)
    mesh, model = apart([box_part((WIDTH, WIDTH, LOWER), COARSE), box_part((small, small, UPPER), (2, 3, 2), (*at, LOWER))])
    r = run_cooling_study(mesh, study_of([joint(conductance=CONDUCTANCE)]), MATERIALS, model)
    rows = films(r)
    assert rows[JOINT[0]]["area"] == pytest.approx(WIDTH**2 - small**2, rel=AREA_RTOL) and JOINT[1] not in rows
    assert any(f"Face {JOINT[0]} is 16 % covered by another body: only the open part is cooled" in a.text for a in r.assumptions)
    row, = r.steps[0].meta["contacts"]
    assert (row["area"], row["matched_share_a"], row["matched_share_b"]) == pytest.approx((small**2, small**2 / WIDTH**2, 1.0), rel=AREA_RTOL)
    given_off = sum(rows[i]["convection"] + rows[i]["radiation"] for i in rows if i > 6)
    assert row["heat"] == pytest.approx(given_off, rel=EXACT) and 0.0 < given_off < POWER
    assert r.summary["heat_by_convection"] == pytest.approx(POWER, rel=EXACT)
    assert checks(r)["thermal_contact"] == "pass" and checks(r)["separate_parts"] == "pass"


def test_radiation_and_a_contact_are_solved_together(parts):
    """With an emissivity the equations are no longer linear, and the contact is in every Newton step: the heat balance
    closes (measured 7e-12), and the heat across the joint is what the upper block radiates and convects away (to 4e-11).
    2.03 W of the 5 W leave by radiation."""
    mesh, model = parts
    r = run_cooling_study(mesh, study_of([joint()], CoolingEnvironment(emissivity=0.85)), MATERIALS, model)
    rows = films(r)
    given_off = sum(rows[i]["convection"] + rows[i]["radiation"] for i in rows if i > 6)
    assert r.summary["heat_by_radiation"] > 0.5 and r.summary["heat_imbalance_relative"] < EXACT
    assert r.steps[0].meta["contacts"][0]["heat"] == pytest.approx(given_off, rel=EXACT)
    assert checks(r)["thermal_balance"] == "pass" and checks(r)["thermal_contact"] == "pass"


# ------------------------------------------------------------------ in time
def test_in_time_the_heat_that_crosses_is_the_heat_the_far_part_stores(parts):
    """Only the lower block is cooled, so the upper one is insulated but for the joint: in every backward-Euler step the
    heat that crosses the contact at the end of the step is the heat the upper block stored over it. Measured: 7.5e-12 of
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
    assert len(crossed) == n_steps and r.steps[0].meta["contacts"][0]["heat"] == pytest.approx(0.0, abs=1e-9)  # one temperature at the start
    assert crossed == pytest.approx(stored, rel=STORED_RTOL, abs=STORED_RTOL * max(crossed))
    assert crossed[0] < crossed[1] < crossed[2] and 0.5 < crossed[-1] < POWER  # the joint warms up
    assert [step.meta["heat_balance"]["by_contact"][0]["heat"] for step in r.steps[1:]] == crossed
    assert r.summary["heat_by_contact"][0]["heat"] == crossed[-1] and r.summary["energy_imbalance_relative"] < EXACT
    assert checks(r) == {"solver_residual": "pass", "thermal_balance": "pass", "film_iteration": "pass", "film_correlations": "pass",
                         "thermal_contact": "pass", "separate_parts": "pass"}
    assert "at the end of the run" in next(c for c in r.checks if c.name == "thermal_contact").message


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
