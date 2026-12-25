"""Contact cards through CalculiX: two stacked blocks whose meshes do not match across the interface.

Body 1 (faces 1-6, 2 x 2 x 1 divisions) lies under body 2 (faces 7-12, 3 x 3 x 1 divisions); the interface
is face 6 against face 11. Pressing them together with sliding supports is a patch test: the exact answer
is a uniform stress.
"""

from __future__ import annotations

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h

from fea.ccx.contact import ContactOptions, plan_contacts
from fea.ccx.steps_nonlinear import NonlinearControls, build_steps
from fea.core.materials import Material
from fea.core.study import (
    Amplitude,
    Contact,
    Displacement,
    Fixed,
    ForceLoad,
    Frictionless,
    NonlinearOptions,
    PressureLoad,
    TransientOptions,
)
from fea.core.testing import box_mesh

pytestmark = pytest.mark.ccx

E = 200e9
SIDE, HEIGHT = 0.02, 0.01  # m, each block
AREA = SIDE * SIDE
PRESSURE = 100e6  # Pa
FRICTION = 0.3
#: Uniform stress of the patch test (measured: equal to seven printed digits).
PATCH_TOL = 1e-5
#: Contact force totals against the applied load.
FORCE_TOL = 1e-4
#: Sliding force against friction times normal force (measured: 0.14 % low, the slip is not parallel everywhere).
SLIDE_TOL = 5e-3
#: A tied interface against one block meshed in one piece (measured: 0.3 % with *TIE, 0.8 % with tied contact).
BOND_TOL = 0.02
#: Stress error at a *TIE interface between meshes that do not match (measured: -17 % to +9 %).
TIE_STRESS_TOL = 0.25

BOTTOM, LOWER_TOP, UPPER_BOTTOM, TOP = 5, 6, 11, 12
SLIDING = Frictionless(faces=h.faces(1, 7, 3, 9, BOTTOM))  # x0 and y0 of both blocks, z0 of the lower one
SMALL = NonlinearOptions(large_deformation=False)
INTERFACE_PRINT = "".join(f"*NODE PRINT, NSET={h.names.face_node_set(f)}\nU\n" for f in (LOWER_TOP, UPPER_BOTTOM, TOP))
CONTACT_PRINT = "*CONTACT PRINT\nCDIS, CSTR\n"


def steel(poisson: float = 0.3) -> Material:
    return Material(name="steel", youngs_modulus=E, poisson_ratio=poisson, density=7800.0)


def contact(kind: str, friction: float = 0.0) -> Contact:
    return Contact(kind=kind, faces_a=h.faces(LOWER_TOP), faces_b=h.faces(UPPER_BOTTOM), friction=friction)


def solve(job: str, material: Material, *, mesh=None, extra: str = INTERFACE_PRINT, options: ContactOptions | None = None,
          controls: NonlinearControls | None = None, study_type: str = "nonlinear_static", expect_ok: bool = True, **fields):
    mesh = mesh if mesh is not None else h.two_blocks()
    materials = {int(b): material for b in mesh.body_ids()}
    study = h.make_study(study_type, materials, nonlinear=SMALL, **fields)
    deck = build_steps(study, mesh, materials, controls=controls or NonlinearControls(ip_output=True), contact=options)
    run = h.run_deck(h.full_deck(mesh, materials, study, deck, extra_step=extra), job)
    if expect_ok:
        assert run.ok, run.stdout[-2000:]
    return mesh, study, deck, run


def mean_u(run, face: int, component: int) -> float:
    return float(run.last("displacements", h.names.face_node_set(face)).data[:, 1 + component].mean())


# ------------------------------------------------------------------------------------- frictionless
@pytest.mark.parametrize("dependent", [None, "a"], ids=["finer side dependent", "coarser side dependent"])
def test_frictionless_blocks_pass_the_patch_test(dependent):
    options = ContactOptions(dependent=dependent)
    mesh, study, deck, run = solve(
        f"contact_frictionless_{dependent or 'rule'}", steel(), options=options, extra=INTERFACE_PRINT + CONTACT_PRINT,
        supports=[SLIDING], loads=[PressureLoad(faces=h.faces(TOP), magnitude=PRESSURE)], contacts=[contact("frictionless")],
    )
    plan = plan_contacts(study, mesh, {1: steel(), 2: steel()}, options)[0]
    assert plan.dependent == (dependent or "b")  # by the rule: body 2 has the finer mesh
    assert f"{plan.dependent_surface}, {plan.independent_surface}\n" in deck.model_cards

    stress = h.ip_values(run.last("stresses"))
    assert stress[:, 2] == pytest.approx(-PRESSURE, rel=PATCH_TOL)  # uniform in both blocks
    assert np.abs(np.delete(stress, 2, axis=1)).max() <= PATCH_TOL * PRESSURE

    totals = h.contact_totals(run.last("statistics"))
    assert abs(totals["normal"]) == pytest.approx(PRESSURE * AREA, rel=FORCE_TOL)
    assert totals["shear"] <= FORCE_TOL * PRESSURE * AREA
    pressure = run.last("contact stress").data[:, -3]
    assert pressure == pytest.approx(PRESSURE, rel=1e-3)  # uniform contact pressure, equal to the applied one

    # the normal displacement is continuous up to the penalty overclosure p / K
    overclosure = mean_u(run, LOWER_TOP, 2) - mean_u(run, UPPER_BOTTOM, 2)
    assert overclosure == pytest.approx(PRESSURE / plan.normal_stiffness, rel=1e-2)
    compression = 2.0 * HEIGHT * PRESSURE / E
    assert overclosure < 2e-3 * compression
    assert -mean_u(run, TOP, 2) == pytest.approx(compression + overclosure, rel=1e-5)
    for face in (LOWER_TOP, UPPER_BOTTOM):
        uz = run.last("displacements", h.names.face_node_set(face)).data[:, 3]
        assert np.ptp(uz) <= 1e-6 * compression  # each side stays flat
    print(f"\n{run.summary()}; szz {stress[:, 2].min():.7e}..{stress[:, 2].max():.7e} Pa; overclosure {overclosure:.3e} m")


def test_a_contact_side_made_of_several_faces_runs():
    """Side a is the top of the lower block plus one of its side faces, written as one combined surface."""
    several = Contact(kind="frictionless", faces_a=h.faces(LOWER_TOP, 2), faces_b=h.faces(UPPER_BOTTOM))
    _, _, deck, run = solve("contact_combined_surface", steel(), supports=[SLIDING],
                            loads=[PressureLoad(faces=h.faces(TOP), magnitude=PRESSURE)], contacts=[several])
    assert "*SURFACE, NAME=CS1A, TYPE=ELEMENT\n" in deck.model_cards and "SF11, CS1A\n" in deck.model_cards
    assert h.ip_values(run.last("stresses"))[:, 2] == pytest.approx(-PRESSURE, rel=PATCH_TOL)
    assert abs(h.contact_totals(run.last("statistics"))["normal"]) == pytest.approx(PRESSURE * AREA, rel=FORCE_TOL)


def test_gap_closes_and_then_carries_load():
    gap, push = 1e-6, 3e-6  # m
    mesh = h.two_blocks(gap=gap)
    mesh, study, _, run = solve(
        "contact_gap", steel(0.0), mesh=mesh,
        supports=[SLIDING, Displacement(faces=h.faces(TOP), uz=-push)], contacts=[contact("frictionless")],
    )
    stiffness = plan_contacts(study, mesh, {1: steel(0.0), 2: steel(0.0)})[0].normal_stiffness
    # two springs in series: the blocks (E / 2h per area) and the penalty
    exact = (push - gap) / (2.0 * HEIGHT / E + 1.0 / stiffness)
    assert h.ip_values(run.last("stresses"))[:, 2] == pytest.approx(-exact, rel=1e-4)
    # at the first increment (10 % of the push) the gap is still open and nothing is stressed
    first = run.find("stresses")[0]
    assert first.time * push < gap and np.abs(h.ip_values(first)).max() <= 1e-6 * exact


def test_contact_force_follows_the_load_history_of_an_event():
    history = Amplitude(name="press", points=[(0.0, 0.0), (1.0, 1.0), (2.0, 0.5)])
    _, _, deck, run = solve(
        "contact_event", steel(), study_type="quasi_static", extra="",
        supports=[SLIDING], loads=[PressureLoad(faces=h.faces(TOP), magnitude=PRESSURE, amplitude="press")],
        contacts=[contact("frictionless")], amplitudes=[history],
        transient=TransientOptions(duration=2.0, output_interval=0.5),
    )
    assert "*CONTACT PRINT, TIME POINTS=TPOUT, SLAVE=" in deck.step_text
    blocks = run.find("statistics")
    assert [b.time for b in blocks] == pytest.approx([0.5, 1.0, 1.5, 2.0])
    for block in blocks:
        factor = np.interp(block.time, [0.0, 1.0, 2.0], [0.0, 1.0, 0.5])
        assert abs(h.contact_totals(block)["normal"]) == pytest.approx(factor * PRESSURE * AREA, rel=FORCE_TOL)


# ----------------------------------------------------------------------------------------- friction
def test_shear_below_the_slip_limit_sticks():
    shear = 0.5 * FRICTION * PRESSURE * AREA
    mesh, study, _, run = solve(
        "contact_stick", steel(0.0), extra=INTERFACE_PRINT + CONTACT_PRINT, supports=[Fixed(faces=h.faces(BOTTOM))],
        loads=[PressureLoad(faces=h.faces(TOP), magnitude=PRESSURE), ForceLoad(faces=h.faces(TOP), vector=(shear, 0.0, 0.0))],
        contacts=[contact("frictional", FRICTION)],
    )
    plan = plan_contacts(study, mesh, {1: steel(0.0), 2: steel(0.0)})[0]
    totals = h.contact_totals(run.last("statistics"))
    assert abs(totals["force"][0]) == pytest.approx(shear, rel=FORCE_TOL)  # the interface carries the whole shear
    assert abs(totals["force"][2]) == pytest.approx(PRESSURE * AREA, rel=FORCE_TOL)
    stress = run.last("contact stress").data
    assert (np.hypot(stress[:, -2], stress[:, -1]) <= FRICTION * stress[:, -3] * (1.0 + 1e-6)).all()  # inside the cone
    # the slip is the elastic stick slip, shear traction over stick slope, and not a rigid slide
    slip = np.abs(run.last("relative contact displacement").data[:, -2]).mean()
    stick_slip = shear / AREA / plan.stick_slope
    assert 0.5 * stick_slip < slip < 3.0 * stick_slip
    assert mean_u(run, TOP, 0) < 2e-5  # m: the upper block stays where it is
    print(f"\n{run.summary()}; mean slip {slip:.3e} m (shear traction / stick slope {stick_slip:.3e} m)")


def test_pushing_the_block_sideways_slides_it_at_friction_times_normal_force():
    push = 20e-6  # m, far more than the stick slip of 3e-7 m
    _, _, _, run = solve(
        "contact_slide", steel(0.0), extra=INTERFACE_PRINT + CONTACT_PRINT,
        supports=[Fixed(faces=h.faces(BOTTOM)), Displacement(faces=h.faces(7), ux=push)],
        loads=[PressureLoad(faces=h.faces(TOP), magnitude=PRESSURE)], contacts=[contact("frictional", FRICTION)],
    )
    limit = FRICTION * PRESSURE * AREA
    totals = h.contact_totals(run.last("statistics"))
    assert abs(totals["force"][0]) == pytest.approx(limit, rel=SLIDE_TOL)
    assert totals["shear"] == pytest.approx(limit, rel=1e-3)  # sum of the traction sizes
    reaction = run.last("total force", h.names.face_node_set(BOTTOM)).data[0]
    assert abs(reaction[0]) == pytest.approx(limit, rel=SLIDE_TOL)
    stress = run.last("contact stress").data
    ratio = np.hypot(stress[:, -2], stress[:, -1]) / stress[:, -3]
    assert ratio == pytest.approx(FRICTION, rel=1e-4)  # every contact point is on the friction cone
    slip = np.abs(run.last("relative contact displacement").data[:, -2]).mean()
    assert slip > 0.25 * push
    print(f"\n{run.summary()}; sliding force {abs(totals['force'][0]):.2f} N (friction x normal force {limit:.2f} N)")


def test_shear_force_above_the_slip_limit_has_no_static_answer():
    """Force control past the slip limit: the block would fly off. CalculiX gives up with 'too many cutbacks'."""
    shear = 1.2 * FRICTION * PRESSURE * AREA
    _, _, deck, run = solve(
        "contact_overload", steel(0.0), expect_ok=False, extra="", supports=[Fixed(faces=h.faces(BOTTOM))],
        loads=[PressureLoad(faces=h.faces(TOP), magnitude=PRESSURE), ForceLoad(faces=h.faces(TOP), vector=(shear, 0.0, 0.0))],
        contacts=[contact("frictional", FRICTION)],
        controls=NonlinearControls(max_cutbacks=1), options=ContactOptions(max_iterations=20),  # fail fast
    )
    assert "*CONTROLS, PARAMETERS=TIME INCREMENTATION" in deck.step_text and "*CONTROLS, PARAMETERS=CONTACT" in deck.step_text
    assert not run.ok and "too many cutbacks" in run.stdout
    assert "ia =            1" in run.stdout and "itf2f =           20" in run.stdout  # CalculiX took the controls


# ------------------------------------------------------------------------------------------- bonded
def monolithic_top_shift(force: float) -> float:
    """Sideways shift of the top of one block of both heights, meshed in one piece, under a shear force."""
    mesh = box_mesh((SIDE, SIDE, 2.0 * HEIGHT), (3, 3, 2))
    _, _, _, run = solve("contact_monolithic", steel(0.0), mesh=mesh, extra=f"*NODE PRINT, NSET={h.names.face_node_set(6)}\nU\n",
                         supports=[Fixed(faces=h.faces(5))], loads=[ForceLoad(faces=h.faces(6), vector=(force, 0.0, 0.0))])
    return mean_u(run, 6, 0)


@pytest.mark.parametrize("method", ["tie", "tied_contact"])
def test_bonded_blocks_transmit_tension(method):
    options = ContactOptions(bonded_method=method)
    _, _, deck, run = solve(
        f"contact_bonded_tension_{method}", steel(), options=options,
        supports=[SLIDING], loads=[PressureLoad(faces=h.faces(TOP), magnitude=-PRESSURE)], contacts=[contact("bonded")],
    )
    assert ("*TIE, NAME=TIE1, POSITION TOLERANCE=" in deck.model_cards) == (method == "tie")
    assert deck.model_cards.count(", ADJUST=NO\n") == (method == "tie")
    assert ("PRESSURE-OVERCLOSURE=TIED" in deck.model_cards) == (method == "tied_contact")
    stretch = 2.0 * HEIGHT * PRESSURE / E
    reaction = run.last("total force", h.names.face_node_set(BOTTOM)).data[0]
    assert -reaction[2] == pytest.approx(PRESSURE * AREA, rel=1e-6)  # the lower block's support holds the pull
    assert mean_u(run, TOP, 2) == pytest.approx(stretch, rel=5e-3)
    stress = h.ip_values(run.last("stresses"))[:, 2]
    error = np.abs(stress / PRESSURE - 1.0).max()
    if method == "tie":
        # node-to-face constraints between meshes that do not match do not pass the patch test
        assert error <= TIE_STRESS_TOL
        # the sliding supports touch the interface: CalculiX leaves those degrees of freedom out of the tie
        assert "no tied constraint is generated" in run.stdout
        assert run.n_increments == 1  # the model stayed linear
    else:
        assert error <= PATCH_TOL
    print(f"\n{method}: {run.summary()}; szz/p {stress.min() / PRESSURE:.4f}..{stress.max() / PRESSURE:.4f}; "
          f"top {mean_u(run, TOP, 2):.5e} m (exact {stretch:.5e})")


@pytest.mark.parametrize("method", ["tie", "tied_contact"])
def test_bonded_blocks_transmit_shear_like_one_block(method):
    force = 1000.0  # N
    _, _, _, run = solve(
        f"contact_bonded_shear_{method}", steel(0.0), options=ContactOptions(bonded_method=method),
        supports=[Fixed(faces=h.faces(BOTTOM))], loads=[ForceLoad(faces=h.faces(TOP), vector=(force, 0.0, 0.0))],
        contacts=[contact("bonded")],
    )
    reaction = run.last("total force", h.names.face_node_set(BOTTOM)).data[0]
    assert -reaction[0] == pytest.approx(force, rel=1e-6)
    reference = monolithic_top_shift(force)
    assert mean_u(run, TOP, 0) == pytest.approx(reference, rel=BOND_TOL)
    print(f"\n{method}: top shift {mean_u(run, TOP, 0):.5e} m, one block {reference:.5e} m")
