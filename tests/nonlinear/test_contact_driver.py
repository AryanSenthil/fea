"""Contact inside the Newton driver: gaps that close and open, histories, plasticity, ties, curved faces, and runs without a contact."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import contact_cases as cc
import history_cases as hc
import numpy as np
import pytest
import scipy
import tie_nl_cases as tc
from nonlinear_helpers import faces, pressure_vector, traction_vector

from fea.core.study import Contact, Displacement, Fixed, Frictionless
from fea.core.testing import box_mesh
from fea.fem import ties
from fea.nonlinear.contact import CLOSING_BAND, ContactSet
from fea.nonlinear.driver import NewtonControls
from fea.nonlinear.follower import FollowerPressure
from fea.nonlinear.history import LoadHistory, PiecewiseLinear

#: Against a hand value of springs in series, relative; the stress of a body that contact alone holds, over the pressure.
SERIES_TOL, HELD_TOL = 1.0e-9, 1.0e-9
#: A plastic history against the one-dimensional answer, relative to the yield stress.
HISTORY_TOL = 1.0e-6
#: Rings against Lame, medium mesh: displacement of the bore, nodal contact pressure.
BORE_TOL, JOINT_TOL = 5.0e-3, 3.0e-2
#: Once the set of closed points stays, the residual falls at least with this power.
RATE = 1.5
TOP = 12


def on_top(mesh, model: str, pressure: float, *top: int) -> dict:
    """A pressure as the model takes it for an exact uniform answer: dead with small deformation, following the face with large."""
    if model == "linear_elastic":
        return {"f_ext": sum(pressure_vector(mesh, face, pressure) for face in top)}
    return {"follower": [FollowerPressure(mesh, [(list(top), pressure)])]}


def closed_sets(contacts: ContactSet) -> list[np.ndarray]:
    """The closed points of every evaluation with a tangent, as the run goes on."""
    seen, evaluate = [], contacts.evaluate

    def watched(u, *, tangent, closing=False):
        ev = evaluate(u, tangent=tangent, closing=closing)
        if tangent:
            seen.append(ev.closed)
        return ev

    contacts.evaluate = watched
    return seen


# ------------------------------------------------------------------------------------------------ gaps
@pytest.mark.parametrize("following", ["a", "b"])
def test_a_gap_closed_by_a_displacement_is_springs_in_series(following):
    """Without lateral strain: two bars and the contact stiffness in series behind the gap."""
    gap, push = 5e-6, 2e-5
    material = cc.plain(cc.E)
    mesh = tc.two_blocks(gap=gap)
    spec = cc.study([Fixed(faces=faces(5)), Displacement(faces=faces(TOP), ux=0.0, uy=0.0, uz=-push)], materials={1: material, 2: material})
    contacts = cc.contact_set(mesh, spec, following=following)
    result = cc.run(mesh, spec, contacts=contacts, steps=cc.steps_of(0.2))
    assert contacts.closing_evaluations == 0 and result.summary["contact"]["held_by_contact"] == []
    give = 2 * tc.HEIGHT / cc.E + 1.0 / contacts.plans[0].stiffness
    for step in result.steps:
        want = max(0.0, step.value * push - gap) / give
        assert np.abs(cc.stress_of(step)[:, 2, 2] + want).max() <= SERIES_TOL * (want or push / give)
        assert step.meta["contacts"][0]["max_pressure"] == pytest.approx(want, rel=SERIES_TOL)
    assert result.steps[0].meta["contacts"][0]["status"] == "open" and result.steps[-1].meta["contacts"][0]["status"] == "closed"


@pytest.mark.parametrize("gap", [0.0, 1e-5, 1e-3])
@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_a_gap_closed_by_a_force_on_a_body_that_contact_alone_holds(model, gap):
    mesh = tc.two_blocks(gap=gap)
    result = cc.run(mesh, cc.guided(), model=model, **on_top(mesh, model, cc.P, TOP))
    assert result.summary["contact"]["held_by_contact"] == ["body 2: translation along z"]
    assert cc.off_uniform(result.steps[-1], cc.P) < HELD_TOL
    assert (result.summary["contact"]["closing_evaluations"] > 0) == (gap > 0.0)


@pytest.mark.parametrize("gaps", [(0.0, 0.0), (0.0, 1e-5), (1e-5, 0.0), (1e-5, 3e-5), (3e-4, 1e-6)])
def test_a_stack_of_three_blocks_closes_whichever_gap_is_open(gaps):
    """One closed contact does not switch off the help for the other."""
    mesh = cc.stack(*gaps)
    spec = cc.study([Frictionless(faces=faces(1, 7, 13, 3, 9, 15, 5))], [cc.touching((6,), (11,)), cc.touching((12,), (17,))],
                    {body: cc.STEEL for body in (1, 2, 3)})
    result = cc.run(mesh, spec, f_ext=pressure_vector(mesh, 18, cc.P), steps=cc.steps_of(0.25))
    assert result.summary["cuts"] == 0
    assert cc.off_uniform(result.steps[-1], cc.P) < HELD_TOL
    assert [row["contact"] for row in result.steps[-1].meta["contacts"]] == [0, 1]


@pytest.mark.parametrize("angle", [-1e-3, -1e-2, -3e-2])
def test_a_block_that_lies_at_an_angle_comes_down_flat(angle):
    """Contact alone holds one translation and two rotations. By hand: the whole load crosses the joint, and every point is closed."""
    mesh, held = cc.tilted(angle)
    result = cc.run(mesh, cc.study([Fixed(faces=faces(5))]), f_ext=traction_vector(mesh, TOP, (0.0, 0.0, -5e7)), steps=cc.steps_of(0.25),
                    fixed_dofs=held, fixed_values=np.zeros(held.size))
    row, = result.steps[-1].meta["contacts"]
    print(f"\nangle {angle}: iterations {[r.iterations for r in result.reports]}, cuts {result.summary['cuts']}, help "
          f"{result.summary['contact']['closing_evaluations']}")
    assert result.summary["cuts"] == 0
    assert row["force_b"][2] == pytest.approx(5e7 * tc.SIDE**2, rel=1e-8)
    assert row["n_closed"] == row["n_points"]


def test_the_help_for_the_first_touch_is_not_in_the_residual():
    """With an open gap: no force, a stiffness on the band next to the smallest gap alone, and only when it is asked for."""
    mesh, spec = tc.two_blocks(gap=1e-5), cc.guided()
    contacts = cc.contact_set(mesh, spec)
    zero = np.zeros(mesh.n_dof)
    assert contacts.evaluate(zero, tangent=True, closing=True).closing_force is None  # nothing says yet what the supports hold
    cc.run(mesh, spec, contacts=contacts, f_ext=pressure_vector(mesh, TOP, cc.P))
    ev = contacts.evaluate(zero, tangent=True, closing=True)
    assert ev.helped and not ev.force.any() and not ev.closed.any()
    plan, = contacts.plans
    assert ev.closing_force.reshape(-1, 3)[tc.body_nodes(mesh, 2), 2].sum() == pytest.approx(plan.stiffness * 1e-5 * tc.SIDE**2, rel=1e-9)
    assert not contacts.evaluate(zero, tangent=True).helped and not contacts.evaluate(zero, tangent=False, closing=True).helped
    down = np.zeros((mesh.n_nodes, 3))
    down[tc.body_nodes(mesh, 2), 2] = -1e-5 - CLOSING_BAND * plan.edge
    assert not contacts.evaluate(down, tangent=True, closing=True).helped


# ------------------------------------------------------------------------------------------- histories
@pytest.mark.parametrize("model", ["linear_elastic", "j2_small"])
def test_close_hold_open_and_close_again(model):
    """Two held blocks: the push goes up, rests, goes back through the gap and comes again farther. One axis, by hand."""
    gap = 5e-6
    mesh = tc.two_blocks(gap=gap)
    material = cc.STEEL if model == "linear_elastic" else tc.HARDENING
    at, push = (0.0, 0.3, 0.5, 0.8, 1.0), np.array([0.0, 4.0e-5, 4.0e-5, -1.0e-5, 6.0e-5])
    if model == "linear_elastic":
        push = push / 2
    share = PiecewiseLinear(at, push / push[-1])
    spec = cc.guided(Displacement(faces=faces(TOP), uz=-push[-1]), materials={1: material, 2: material})
    contacts = cc.contact_set(mesh, spec)
    u0 = np.asarray(cc.supports_of(mesh, spec).u0)
    seen = closed_sets(contacts)
    result = cc.run(mesh, spec, model=model, contacts=contacts, steps=cc.steps_of(0.1),
                    history=LoadHistory(points=at[1:-1], turns=at[1:-1], held=lambda t: share(t) * u0))
    want, plastic = cc.uniaxial_joint(push, gap, 2 * tc.HEIGHT, contacts.plans[0].stiffness)
    if model == "linear_elastic":
        assert not plastic.any()
    else:
        assert plastic[1] > 1e-4 and plastic[-1] > plastic[1]
    worst = 0.0
    for t, p, ep in zip(at[1:], want[1:], plastic[1:], strict=True):
        step = next(s for s in result.steps if s.value == t)
        worst = max(worst, np.abs(cc.stress_of(step) + p * np.outer([0, 0, 1], [0, 0, 1])).max() / cc.SY,
                    np.abs(step.elem_fields["plastic_strain_ip"] - ep).max() / 1e-3)
        row, = step.meta["contacts"]
        assert row["status"] == ("closed" if p > 0.0 else "open") and row["max_pressure"] == pytest.approx(p, abs=HISTORY_TOL * cc.SY)
    print(f"\n{model}: off by {worst:.1e} of the yield stress; iterations {[r.iterations for r in result.reports]}, cuts {result.summary['cuts']}")
    assert worst < HISTORY_TOL
    counts = np.array([s.sum() for s in seen])
    assert set(counts.tolist()) == {0, contacts.n_points}  # all or nothing on flat faces
    assert np.count_nonzero(np.diff(counts)) >= 3  # it closed, opened and closed
    assert contacts.closing_evaluations == 0  # both blocks are held: nothing pulls the gap shut
    assert result.summary["cuts"] == 0


def test_a_body_that_contact_alone_holds_yields_like_the_bar_by_hand():
    """The rank rule beside plasticity: a gap closed by a force that goes past yield, back to a tenth and up again."""
    mesh = tc.two_blocks(gap=1e-5)
    share = PiecewiseLinear([0.0, 0.4, 0.7, 1.0], [0.0, 1.0, 0.1, 1.1])
    load = pressure_vector(mesh, TOP, 1.0)
    spec = cc.guided(materials={1: tc.HARDENING, 2: tc.HARDENING})
    result = cc.run(mesh, spec, model="j2_small", f_ext=lambda t: share(t) * 1.2 * cc.SY * load, steps=cc.steps_of(0.1),
                    history=LoadHistory(points=(0.4, 0.7), turns=(0.4, 0.7)))
    for step in result.steps:
        p = share(step.value) * 1.2 * cc.SY
        top = 1.2 * cc.SY * (share(step.value) if step.value <= 0.4 else max(1.0, share(step.value) if step.value > 0.7 else 0.0))
        assert cc.off_uniform(step, p) * p < HISTORY_TOL * cc.SY
        assert np.abs(step.elem_fields["plastic_strain_ip"] - max(0.0, top - cc.SY) / cc.H).max() < HISTORY_TOL
    print(f"\niterations {[r.iterations for r in result.reports]}, cuts {result.summary['cuts']}")
    assert result.summary["cuts"] == 0


def test_heat_closes_a_gap_between_fixed_ends():
    gap, strain, material = 2e-6, 5e-4, cc.plain(cc.E)
    mesh = tc.two_blocks(gap=gap)
    spec = cc.study([Frictionless(faces=faces(*cc.GUIDES, TOP))], materials={1: material, 2: material})
    contacts = cc.contact_set(mesh, spec)
    result = cc.run(mesh, spec, contacts=contacts, steps=cc.steps_of(0.25), thermal_strain=np.full(mesh.n_tets, strain))
    want = (2 * tc.HEIGHT * strain - gap) / (2 * tc.HEIGHT / cc.E + 1.0 / contacts.plans[0].stiffness)
    assert np.abs(cc.stress_of(result.steps[-1])[:, 2, 2] / -want - 1.0).max() < SERIES_TOL


# ------------------------------------------------------------------------------------------- beside ties
def blocks_side_by_side():
    """A long block below, two blocks on it that are tied to each other: the nodes at the lower edge of the tie are in contact too."""
    a, h = 0.02, 0.01
    return tc.merge_meshes([
        box_mesh((2 * a, a, h), (5, 3, 1), body=1), tc.shift_faces(box_mesh((a, a, h), (2, 2, 1), origin=(0, 0, h), body=2), 6),
        tc.shift_faces(box_mesh((a, a, h), (3, 4, 2), origin=(a, 0, h), body=3), 12)])


@pytest.mark.parametrize("following", ["a", "b"])
@pytest.mark.parametrize("dependent", ["a", "b"])
@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_nodes_that_are_tied_and_in_contact_pass_a_uniform_pressure(model, dependent, following):
    mesh = blocks_side_by_side()
    spec = cc.study([Frictionless(faces=faces(1, 7, 3, 9, 15, 5))], [cc.touching((6,), (11, 17)), Contact(kind="bonded", faces_a=faces(8), faces_b=faces(13))],
                    {body: cc.STEEL for body in (1, 2, 3)})
    spec = spec.model_copy(update={"solver": spec.solver.model_copy(update={"extra": {"nl_tie_method": "mortar", "nl_tie_dependent": dependent}})})
    result = cc.run(mesh, spec, model=model, contact_options={"following": following}, **on_top(mesh, model, cc.P, 12, 18))
    assert result.summary["tie"]["n_dependent_dofs"] > 0
    off = cc.off_uniform(result.steps[-1], cc.P)
    print(f"\n{model}: {off:.1e}, iterations {[r.iterations for r in result.reports]}")
    assert off < HELD_TOL
    assert result.steps[-1].meta["contacts"][0]["contact"] == 0
    constraints = cc.supports_of(mesh, spec)
    assert [report.index for report in constraints.reports] == [1]  # the tie keeps its number in the study
    assert ties.unsupported(spec, mesh).code == "contact_not_supported" and ties.unsupported(spec, mesh, sliding_elsewhere=True) is None


def test_a_tie_elsewhere_and_a_gap_that_a_force_closes():
    """Blocks 1 and 2 are tied, block 3 falls on block 2: the tangent on the fixed pattern goes through the tie, and the set changes."""
    mesh = cc.stack(0.0, 1e-5)
    spec = cc.study([Frictionless(faces=faces(1, 7, 13, 3, 9, 15, 5))], [cc.touching((12,), (17,)), Contact(kind="bonded", faces_a=faces(6), faces_b=faces(11))],
                    {body: cc.STEEL for body in (1, 2, 3)})
    spec = spec.model_copy(update={"solver": spec.solver.model_copy(update={"extra": {"nl_tie_method": "mortar"}})})
    result = cc.run(mesh, spec, f_ext=pressure_vector(mesh, 18, cc.P))
    assert result.summary["contact"]["held_by_contact"] == ["body 3: translation along z"] and result.summary["contact"]["closing_evaluations"] > 0
    assert cc.off_uniform(result.steps[-1], cc.P) < HELD_TOL


# ------------------------------------------------------------------------------------------- curved faces
@pytest.mark.parametrize("following", ["a", "b"])
def test_rings_pressed_from_the_bore_are_one_cylinder(following):
    mesh = cc.rings((4, 16, 4), (4, 24, 6))
    spec = cc.study([Frictionless(faces=faces(*cc.PLANES))], [cc.touching((cc.INNER_SIDE,), (cc.OUTER_SIDE,))])
    result = cc.run(mesh, spec, f_ext=pressure_vector(mesh, cc.BORE_FACE, cc.P), steps=cc.steps_of(1.0), contact_options={"following": following},
                    controls=NewtonControls(element_device="cpu", threads=4))
    want, last = cc.lame(cc.P), result.steps[-1]
    bore = np.linalg.norm(result.u[mesh.face_nodes(cc.BORE_FACE)], axis=1)
    pressure = last.node_fields["contact_pressure"]
    row, = last.meta["contacts"]
    off_bore, off_joint = np.abs(bore / want.bore - 1.0).max(), np.nanmax(np.abs(pressure / want.joint - 1.0))
    print(f"\nfollowing {following}: bore {off_bore:.2e}, nodal pressure {off_joint:.2e}, roughness {row['roughness']:.3f}, iterations "
          f"{[r.iterations for r in result.reports]}")
    assert off_bore < BORE_TOL and off_joint < JOINT_TOL
    assert np.isfinite(pressure[mesh.face_nodes(cc.INNER_SIDE if following == "a" else cc.OUTER_SIDE)]).all()


def round_off(mesh, contacts: ContactSet, u: np.ndarray) -> float:
    """How much of the contact force changes when the places of the nodes move by one unit in their last digit, relative.

    A residual below this says nothing about the convergence. Measured: 1e-11 for the two blocks, 2e-13 for the rings."""
    rng, base = np.random.default_rng(0), contacts.evaluate(u, tangent=False).force
    ulp = np.spacing(np.abs(mesh.nodes.ravel() + u.ravel()))
    moved = [contacts.evaluate(u.ravel() + ulp * rng.integers(-1, 2, ulp.size), tangent=False).force for _ in range(8)]
    return max(float(np.linalg.norm(force - base)) for force in moved) / float(np.linalg.norm(base))


def rate(mesh, contacts: ContactSet, **more) -> tuple[list[float], list[int]]:
    """The powers with which the residual falls in one increment wherever the set stayed, and how many points changed before."""
    seen = closed_sets(contacts)
    tight = NewtonControls(element_device="cpu", threads=1, residual_tolerance=1e-11, linear_bypass=1e-30)
    result = cc.run(mesh, model="svk", contacts=contacts, steps=cc.steps_of(1.0), controls=tight, **more)
    noise = round_off(mesh, contacts, result.u)
    report, = result.reports
    residuals, sets = report.residuals[1:], seen[1:]  # after the predictor, one for every evaluation with a tangent but the starting one
    assert len(sets) == len(residuals) and report.line_search_steps == 0
    changed = [int(np.count_nonzero(a != b)) for a, b in zip(sets, sets[1:], strict=False)]
    powers = [float(np.log(after) / np.log(before)) for before, after, n in zip(residuals[:-1], residuals[1:], changed, strict=True)
              if n == 0 and before < 1e-1 and after > noise]
    print(f"\nresiduals {[f'{r:.1e}' for r in residuals]}, changed {changed}, powers {[f'{p:.2f}' for p in powers]}, round-off {noise:.1e}")
    return powers, changed


def test_the_residual_falls_fast_on_curved_faces():
    """Large deformation: the matrix is the derivative of the force, so Newton converges with a quadratic law."""
    mesh = cc.rings((2, 6, 1), (2, 9, 1))
    spec = cc.study([Frictionless(faces=faces(*cc.PLANES))], [cc.touching((cc.INNER_SIDE,), (cc.OUTER_SIDE,))])
    powers, _ = rate(mesh, cc.contact_set(mesh, spec, finite=True), spec=spec, follower=[FollowerPressure(mesh, [([cc.BORE_FACE], 50 * cc.P)])])
    assert powers and min(powers) >= RATE


def test_the_residual_falls_fast_once_the_set_stays():
    """A block that stands on one edge falls flat and is pushed over again, so that a part of the joint opens: the set changes first."""
    mesh, held = cc.tilted(-1e-3)
    spec = cc.study([Fixed(faces=faces(5))])
    contacts = cc.contact_set(mesh, spec, finite=True, slip_limit=0.3)  # it turns about its edge, which slides
    powers, changed = rate(mesh, contacts, spec=spec, f_ext=traction_vector(mesh, TOP, (2.4e7, 0.0, -5e7)), fixed_dofs=held, fixed_values=np.zeros(held.size))
    assert sum(n > 0 for n in changed) >= 2
    assert powers and min(powers) >= RATE


def test_a_prescribed_displacement_beside_the_edge_of_a_contact():
    """The upper block is held on two side faces down to the joint, so the nodes on the rim of the contact have prescribed values."""
    push, material = 1e-5, cc.plain(cc.E)
    mesh = tc.two_blocks()
    spec = cc.study([Fixed(faces=faces(5)), Displacement(faces=faces(7, 8), ux=0.0, uy=0.0, uz=-push), Displacement(faces=faces(TOP), uz=-push)],
                    materials={1: material, 2: material})
    result = cc.run(mesh, spec, steps=cc.steps_of(0.5))
    row, = result.steps[-1].meta["contacts"]
    reaction = result.steps[-1].node_fields["reaction_force"]
    lower, upper = (reaction[tc.body_nodes(mesh, body)].sum(axis=0) for body in (1, 2))
    assert np.allclose(lower, np.negative(row["force"]), rtol=1e-9, atol=1e-9 * abs(row["force"][2]))
    assert np.allclose(upper, np.negative(row["force_b"]), rtol=1e-9, atol=1e-9 * abs(row["force"][2]))
    half = cc.run(mesh, spec, steps=cc.steps_of(1.0))
    assert np.abs(half.u - result.u).max() < 1e-10 * np.abs(result.u).max()


@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_a_pressure_on_a_face_that_is_also_in_contact(model):
    """The whole top of the large block carries a pressure, under the small block too. The walls keep its area, so by hand the base
    carries the pressure on that area and the load of the small block, and the contact carries the load of the small block alone."""
    mesh = cc.small_on_large()
    spec = cc.study([Frictionless(faces=faces(1, 2, 3, 4, 5)), Displacement(faces=faces(TOP), ux=0.0, uy=0.0)])
    load = pressure_vector(mesh, TOP, cc.P)
    on_face = 0.3 * cc.P
    more = {"f_ext": load + pressure_vector(mesh, 6, on_face)} if model == "linear_elastic" else {
        "f_ext": load, "follower": [FollowerPressure(mesh, [([6], on_face)])]}
    result = cc.run(mesh, spec, model=model, **more)
    row, = result.steps[-1].meta["contacts"]
    small, large = cc.P * 0.01**2, on_face * 0.02**2
    base = result.steps[-1].node_fields["reaction_force"][mesh.face_nodes(5), 2].sum()
    print(f"\n{model}: contact {abs(row['force'][2] / -small - 1.0):.1e}, base {abs(base / (small + large) - 1.0):.1e}")
    assert row["force"][2] == pytest.approx(-small, rel=SERIES_TOL)
    assert base == pytest.approx(small + large, rel=SERIES_TOL)


# ------------------------------------------------------------------------------------- restart, reports
def test_a_stopped_run_goes_on_from_its_displacement_alone():
    from fea.core.errors import ConvergenceError

    mesh, spec = tc.two_blocks(gap=1e-5), cc.guided()
    load = pressure_vector(mesh, TOP, cc.P)
    whole = cc.run(mesh, spec, model="svk", f_ext=load, steps=cc.steps_of(0.2))
    with pytest.raises(ConvergenceError) as info:
        cc.run(mesh, spec, model="svk", f_ext=load, steps=cc.steps_of(0.2, max_increments=2))
    rest = cc.run(mesh, spec, model="svk", f_ext=load, steps=cc.steps_of(0.2), initial_state=info.value.partial.state, resume=True)
    assert np.abs(rest.u - whole.u).max() < 1e-10 * np.abs(whole.u).max()


def test_the_run_says_what_the_contact_did():
    mesh, spec = tc.two_blocks(gap=1e-5), cc.guided()
    result = cc.run(mesh, spec, f_ext=pressure_vector(mesh, TOP, cc.P))
    summary = result.summary["contact"]
    json.dumps(result.summary)
    json.dumps([step.meta for step in result.steps])
    n = summary["n_points"]
    assert summary["contacts"] == result.steps[-1].meta["contacts"] and summary["contacts"][0]["n_points"] == n
    assert result.reports[-1].n_closed == n and result.reports[-1].n_changed == 0
    assert result.increment_history()[0]["n_closed"] == n
    assert summary["contacts"][0]["force"] == pytest.approx([0.0, 0.0, -cc.P * tc.SIDE**2], abs=1e-6)


# ------------------------------------------------------------------------------------- without a contact
@pytest.mark.parametrize("name", list(cc.RECORDED_RUNS))
def test_a_run_without_a_contact_is_what_it_was(name):
    """Against the numbers recorded before the driver knew about contacts (``made`` in the file says how)."""
    stored = json.loads((Path(__file__).parent / "contact_records.json").read_text(encoding="ascii"))
    want, result = stored["runs"][name], cc.RECORDED_RUNS[name]()
    got = json.loads(json.dumps(hc.record_of(result)))
    assert "contact" not in result.summary and "contacts" not in result.steps[-1].meta and "contact_pressure" not in result.steps[-1].node_fields
    assert got["increments"] == want["increments"]
    if {"processor": platform.processor(), "numpy": np.__version__, "scipy": scipy.__version__} == stored["machine"]:
        assert got["sha256"] == want["sha256"] and got["picked"] == want["picked"]
        return
    for field, values in want["picked"].items():  # another machine: its last digits differ
        a = np.array([float.fromhex(v) for _, v in values])
        b = np.array([float.fromhex(v) for _, v in got["picked"][field]])
        assert np.abs(a - b).max() <= 1e-14 * np.abs(a).max(), field
