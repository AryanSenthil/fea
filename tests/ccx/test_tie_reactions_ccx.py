"""Reactions where a support holds nodes of a bonded contact written as ``*TIE``: they must be what the supports carry.

CalculiX's ``RF`` at a held node lacks the share that comes in through the tie. ``fea.ccx._reactions.tie_reaction`` puts it
back with the equations of CalculiX, recovered from the displacements of the run. Judged here by three things that share no
code with it: the balance with the applied load, force and moment; the reactions of the in-house tie on the same mesh; and,
where the two engines make different equations, the weights read off separate CalculiX runs (``recovered_weights``).
"""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h
import tie_parity_cases as pc

from fea.ccx import _reactions as rx
from fea.ccx import run_ccx_study
from fea.ccx import solve as solve_module
from fea.ccx.contact import ContactPlan, contact_cards, plan_contacts
from fea.ccx.runner import CcxRun
from fea.core.errors import InputError, NotSupportedError
from fea.core.study import Fixed, ForceLoad, Frictionless, PressureLoad, TransientOptions
from fea.core.testing import box_mesh
from fea.fem.loads import assemble_loads
from fea.fem.shape import tri6_shape
from fea.fem.ties import plan_ties
from fea.studies.run import run_study

BALANCE_TOL = 1e-8  # of the load, force and moment (gate of the plan)
PARITY_TOL = 1e-6  # against the in-house tie, node by node (gate of the plan)
LOAD = (200.0, 50.0, 400.0)  # N
SUPPORTS = {
    "fixed base": [Fixed(faces=h.faces(pc.BASE))],
    "clamp across": [Fixed(faces=h.faces(1, 7))],
    "sliding planes": [Frictionless(faces=h.faces(1, 7, 3, 9, 5))],
}
CUTTING = ["clamp across", "sliding planes"]


def tied(held, side, *, study_type="nonlinear_static", load=LOAD, large=False, extra=None, **fields):
    """The study of two bonded blocks for the CalculiX path, and its linear twin for the in-house tie."""
    supports = SUPPORTS[held] if isinstance(held, str) else held
    loads = fields.pop("loads", None) or [ForceLoad(faces=h.faces(pc.TOP), vector=load)]
    study = pc.tied_study(study_type, supports=supports, loads=loads, extra={"ccx_contact_dependent": side, **(extra or {})}, **fields)
    study.nonlinear.large_deformation = large
    twin = pc.tied_study(supports=supports, loads=loads, extra={"tie_method": "collocation", "tie_dependent": side})
    return study, twin


def check(result, name):
    return next(c for c in result.checks if c.name == name)


def imbalance(mesh, study, step, *, moved=False, factor=1.0) -> tuple[float, float]:
    """Force and moment of load plus reaction: shares of the load, and of the load times the size of the part."""
    f = factor * assemble_loads(mesh, study, pc.materials_of(study)).reshape(-1, 3)
    rest = f + step.node_fields["reaction_force"]
    at = mesh.nodes + (step.node_fields["displacement"] if moved else 0.0)
    size = float(np.linalg.norm(f.sum(axis=0)))
    length = float(np.linalg.norm(np.ptp(mesh.nodes, axis=0)))
    return float(np.linalg.norm(rest.sum(axis=0)) / size), float(np.linalg.norm(np.cross(at, rest).sum(axis=0)) / (size * length))


def turned(mesh, angle):
    """The mesh turned about z."""
    c, s = np.cos(angle), np.sin(angle)
    return replace(mesh, nodes=mesh.nodes @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]))


def couple(mesh, study, result, side, folder) -> tuple[np.ndarray, np.ndarray, tuple]:
    """The moment (3,) that load and reactions must be left with, the internal forces of the run, and the equations of CalculiX.

    A tie hands the force of a node to the point it is tied to. Where that point is not the place of the node (a gap, or a node
    put on an edge) the two make a couple that no support carries: the offset crossed with the force, summed over the tied
    nodes. The points come from the weights read off separate runs of CalculiX, the forces from the printed ``RF``."""
    free = pc.tied_study(extra={"tie_method": "collocation", "tie_dependent": side})
    slave, master, weights, _ = pc.recovered_weights(mesh, free, folder)
    internal = np.zeros((mesh.n_nodes, 3))
    for table in solve_module.read_ccx_json(result.provenance.files["json"]).tables:
        if table.name == "forces" and not table.total and table.set_name in ("NSUPPORT", solve_module.TIE_NODES):
            internal[table.ids[:, 0] - 1] = table.values
    applied = assemble_loads(mesh, study, pc.materials_of(study)).reshape(-1, 3)
    free_nodes = ~np.isin(slave, mesh.face_nodes(list(study.supports[0].faces.ids)))  # a held node is no part of the tie
    offset = weights[free_nodes] @ mesh.nodes[master] - mesh.nodes[slave[free_nodes]]
    force = (internal - applied)[slave[free_nodes]]
    return np.cross(offset, force).sum(axis=0), internal, (slave, master, weights)


def moment_off(mesh, study, step, want=0.0) -> float:
    """How far the moment of load and reactions is from ``want``, as a share of the load times the size of the part."""
    f = assemble_loads(mesh, study, pc.materials_of(study)).reshape(-1, 3)
    got = np.cross(mesh.nodes, f + step.node_fields["reaction_force"]).sum(axis=0)
    return float(np.linalg.norm(got - want) / (np.linalg.norm(f.sum(axis=0)) * np.linalg.norm(np.ptp(mesh.nodes, axis=0))))


# ------------------------------------------------------------------------------------------- through the product
@pytest.mark.ccx
@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("held", list(SUPPORTS))
@pytest.mark.parametrize("divisions", [((2, 2, 1), (3, 3, 1)), ((3, 3, 1), (5, 5, 1))], ids=["2:3", "3:5"])
def test_reactions_balance_the_load_and_agree_with_the_in_house_tie(tmp_path, divisions, held, side):
    """Before: 186.5 N of 200 N with the clamp, and 0.1 % missing with the sliding planes."""
    mesh = h.two_blocks(lower=divisions[0], upper=divisions[1])
    study, twin = tied(held, side)
    result = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path)
    step, ours = result.steps[-1], pc.solve_tied(mesh, twin)
    force, moment = imbalance(mesh, study, step)
    nodal = pc.apart(step.node_fields["reaction_force"], ours.reaction)
    print(f"\n[measured] {held}, side {side}: force {force:.1e}, moment {moment:.1e}, nodal reaction apart {nodal:.1e}")
    assert force <= BALANCE_TOL and moment <= BALANCE_TOL and nodal <= PARITY_TOL
    assert np.allclose(result.summary["reaction_total"], np.negative(LOAD), rtol=0.0, atol=BALANCE_TOL * 450.0)
    balance = check(result, "force_balance")
    assert balance.status == "pass" and balance.limit == solve_module.FORCE_BALANCE_LIMIT
    names = [c.name for c in result.checks]
    assert ("tie_reactions" in names) == (held in CUTTING)  # nothing is said where no held node is part of the joint
    if held in CUTTING:
        said = check(result, "tie_reactions")
        assert said.status == "pass" and said.value <= BALANCE_TOL and said.details["nodes_on_an_edge"] == 0
        assert any("weights of CalculiX's own equations" in note for note in result.provenance.notes)


@pytest.mark.ccx
@pytest.mark.parametrize("held", CUTTING)
def test_the_balance_check_flags_reactions_without_the_forces_of_the_tie(tmp_path, monkeypatch, held):
    """The reactions as they were: the check must not pass them. Before, the limit of a study with nothing nonlinear in it was that
    of a nonlinear one (5e-3), and the 0.1 % missing at the sliding planes passed."""
    monkeypatch.setattr(solve_module, "_tie_points", lambda *args: None)
    mesh = h.two_blocks()
    study, _ = tied(held, "a")
    result = run_study(mesh, study, pc.materials_of(study), backend="ccx", workdir=tmp_path)
    balance = check(result, "force_balance")
    card = next(c for c in result.confidence.checks if c.name == "equilibrium")
    assert card.status == "fail"  # the confidence card has it under its own name
    print(f"\n[measured] {held}: {balance.value:.2e} of the load missing, limit {balance.limit:.0e}")
    assert balance.status == "fail" and balance.value > 5e-4


@pytest.mark.ccx
@pytest.mark.parametrize("side", ["a", "b"])
def test_a_support_along_an_oblique_plane_that_cuts_the_joint(tmp_path, side):
    """The two blocks turned by 25 degrees: the sliding planes are equations, which use up one component of a tied node."""
    mesh = turned(h.two_blocks(), np.radians(25.0))
    study, twin = tied("sliding planes", side)
    result = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path)
    force, moment = imbalance(mesh, study, result.steps[-1])
    ours, reaction = pc.solve_tied(mesh, twin), result.steps[-1].node_fields["reaction_force"]
    size = np.abs(ours.reaction).max()
    displacement = pc.apart(result.steps[-1].node_fields["displacement"], ours.u)
    joint = np.isin(np.arange(mesh.n_nodes), mesh.face_nodes([pc.LOWER_TOP, pc.UPPER_BOTTOM]))
    nodal = np.abs(reaction - ours.reaction).max(axis=1) / size
    total = np.abs(reaction.sum(axis=0) - ours.reaction.sum(axis=0)).max() / size
    print(f"\n[measured] oblique, side {side}: force {force:.1e}, moment {moment:.1e}, displacement apart {displacement:.1e}, reaction apart: "
          f"in sum {total:.1e}, away from the joint {nodal[~joint].max():.1e}, on it {nodal[joint].max():.1e}")
    assert force <= BALANCE_TOL and moment <= BALANCE_TOL and displacement <= PARITY_TOL
    assert total <= PARITY_TOL and nodal[~joint].max() <= PARITY_TOL
    # at the joint both sides are held in the same plane, so how the two nodes share that force is not determined: the
    # in-house tie takes the direction of the plane's normal out of a tied node, CalculiX one global component
    assert nodal[joint].max() < 0.05


#: Joints of ``pc.irregular`` in which CalculiX puts at least one node on an edge of a facet.
ON_AN_EDGE = {(0, "b"), (1, "a"), (2, "a"), (2, "b"), (5, "a"), (7, "b")}


@pytest.mark.ccx
@pytest.mark.parametrize(("seed", "side"), [(seed, side) for seed in range(8) for side in "ab"])
def test_irregular_meshes_where_calculix_puts_nodes_on_an_edge(tmp_path, seed, side):
    """The in-face band: in some of these joints CalculiX ties a node to a point on an edge and the in-house tie does not, so
    the judge is the balance and the weights read off separate runs of CalculiX. A node that is tied to a point beside it leaves a
    couple in CalculiX's own answer: the moment is that couple (``couple``), to the gate of the plan."""
    mesh = pc.irregular(seed)
    study, _ = tied("clamp across", side)
    result = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path / "run")
    step, said = result.steps[-1], check(result, "tie_reactions")
    assert [row["method"] for row in result.provenance.contact_methods] == ["tie"] and "tied_nodes" not in {c.name for c in result.checks}
    want_moment, internal, (slave, master, weights) = couple(mesh, study, result, side, tmp_path / "weights")
    force, plain_moment = imbalance(mesh, study, step)
    moment = moment_off(mesh, study, step, want_moment)
    # the reactions by hand: the printed RF less the load, handed over by CalculiX's own weights
    held = np.zeros(mesh.n_nodes, dtype=bool)
    held[mesh.face_nodes([1, 7])] = True
    applied = assemble_loads(mesh, study, pc.materials_of(study)).reshape(-1, 3)
    want = np.where(np.isin(np.arange(mesh.n_nodes), np.r_[slave, master]) | held, 1.0, 0.0)[:, None] * (internal - applied)
    moving = np.where(held[slave][:, None], 0.0, want[slave])
    want[slave] -= moving
    want[master] += weights.T @ moving
    want[~held] = 0.0
    nodal = pc.apart(step.node_fields["reaction_force"], want)
    print(f"\n[measured] seed {seed}, side {side}: force {force:.1e}, moment {plain_moment:.1e}, off the couple {moment:.1e}, nodal {nodal:.1e}, "
          f"left over {said.value:.1e}, {said.details['nodes_on_an_edge']} nodes on an edge")
    assert force <= BALANCE_TOL and moment <= BALANCE_TOL and nodal <= PARITY_TOL
    assert said.status == "pass" and said.details["nodes_unexplained"] == 0
    assert (said.details["nodes_on_an_edge"] > 0) == ((seed, side) in ON_AN_EDGE)
    assert (plain_moment > 100.0 * BALANCE_TOL) == ((seed, side) in ON_AN_EDGE)  # the couple is there
    assert plain_moment <= 1e-5  # and it is small
    if (seed, side) in ON_AN_EDGE:  # the plain collocation weights: they do not explain the result, and the check would say so
        sides = ([pc.LOWER_TOP], [pc.UPPER_BOTTOM])
        points = rx.tie_points(mesh, [sides if side == "a" else sides[::-1]])
        keep = ~points.moved
        plain = replace(points, **{name: getattr(points, name)[keep] for name in ("node", "columns", "weights", "moved", "distance")})
        got, left = rx.tie_reaction(internal, applied, step.node_fields["displacement"], rx.support_map(mesh, study.supports), plain, digits=11)
        warned = solve_module._tie_check(left, float(np.linalg.norm(LOAD)), 0.0, said.limit)
        print(f"[measured] with collocation weights: nodal {pc.apart(got, want):.1e}, left over {left.left / np.linalg.norm(LOAD):.1e}, "
              f"{left.n_unexplained} nodes not explained")
        assert left.n_unexplained == said.details["nodes_on_an_edge"] and left.left / np.linalg.norm(LOAD) > said.limit
        assert warned.status == "warn"


@pytest.mark.ccx
@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("held", ["fixed base", "clamp across"])
@pytest.mark.parametrize("gap", [1.0e-8, 1.0e-6, 1.0e-5, 1.0e-4])
@pytest.mark.parametrize("divisions", [((2, 2, 1), (3, 3, 1)), ((3, 3, 1), (5, 5, 1))], ids=["2:3", "3:5"])
def test_the_joint_across_a_gap_is_that_of_the_in_house_tie(tmp_path, divisions, gap, held, side):
    """Before, CalculiX moved the nodes of a gap, and the product ran the study again as a stiff contact, which pulled the gap shut."""
    mesh = h.two_blocks(lower=divisions[0], upper=divisions[1], gap=gap)
    study, twin = tied(held, side)
    result = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path)
    assert [row["method"] for row in result.provenance.contact_methods] == ["tie"]
    assert not {"tied_nodes", "bonded_gap_closed"} & {c.name for c in result.checks}
    step, ours = result.steps[-1], pc.solve_tied(mesh, twin)
    displacement = pc.apart(step.node_fields["displacement"], ours.u)
    nodal, stress = pc.apart(step.node_fields["reaction_force"], ours.reaction), pc.apart(step.elem_fields["stress_ip"], ours.stress)
    print(f"\n[measured] gap {gap:.0e}, {held}, side {side}: displacement {displacement:.1e}, nodal reaction {nodal:.1e}, stress {stress:.1e}")
    assert displacement <= PARITY_TOL and nodal <= PARITY_TOL and stress <= PARITY_TOL
    assert imbalance(mesh, study, step)[0] <= BALANCE_TOL


@pytest.mark.ccx
@pytest.mark.parametrize("held", ["fixed base", "clamp across"])
def test_the_moment_left_over_across_a_gap_is_the_couple_of_the_tie(tmp_path, held):
    mesh = h.two_blocks(gap=1.0e-4)
    study, _ = tied(held, "b")
    result = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path / "run")
    if held == "fixed base":  # by hand: the whole load crosses the gap, and the tied nodes lie straight above their points
        want = np.cross([0.0, 0.0, -1.0e-4], np.negative(LOAD))
    else:
        want = couple(mesh, study, result, "b", tmp_path / "weights")[0]
    plain, moment = moment_off(mesh, study, result.steps[-1]), moment_off(mesh, study, result.steps[-1], want)
    print(f"\n[measured] {held}: moment {plain:.1e}, off the couple {moment:.1e}")
    assert plain > 1e-4 and moment <= BALANCE_TOL


@pytest.mark.ccx
@pytest.mark.parametrize("held", ["fixed base", "clamp across"])
@pytest.mark.parametrize("gap", [1.0e-6, 1.0e-5, 1.0e-3])
def test_the_product_warns_when_tied_contact_pulled_a_gap_shut(tmp_path, gap, held):
    """Tied contact is there for a study that asks for it by name: the force balance passes, and the answer is that of closing the gap. Only
    this check says so."""
    mesh = h.two_blocks(gap=gap)
    study, twin = tied(held, "b", extra={"ccx_contact_bonded_method": "tied_contact"})
    twin.solver.extra["tie_position_tolerance"] = 2.0 * gap
    result = run_study(mesh, study, pc.materials_of(study), backend="ccx", workdir=tmp_path)
    assert [row["method"] for row in result.provenance.contact_methods] == ["tied_contact"]
    said, ours = check(result, "bonded_gap_closed"), np.abs(pc.solve_tied(mesh, twin).stress).max()
    stress = np.abs(result.steps[-1].elem_fields["stress_ip"]).max()
    print(f"\n[measured] gap {gap:.0e}, {held}: largest stress {stress / ours:.2f} times that of the tie, gap found {said.value:.6e}")
    assert check(result, "force_balance").status == "pass"
    assert said.status == "warn" and said.value == pytest.approx(gap, rel=1e-6) and said.details["max_displacement"] == result.summary["max_displacement"]
    assert held == "fixed base" or stress > 2.0 * ours


@pytest.mark.ccx
def test_the_product_does_not_speak_of_a_gap_where_there_is_none(tmp_path):
    """Two sides that lie on each other, with meshes that do not match: tied contact pulls nothing shut."""
    mesh = pc.irregular(0)
    study, _ = tied("clamp across", "b", extra={"ccx_contact_bonded_method": "tied_contact"})
    result = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path)
    assert [row["method"] for row in result.provenance.contact_methods] == ["tied_contact"]
    assert "bonded_gap_closed" not in {c.name for c in result.checks}


# ------------------------------------------------------------------------------------------- which nodes are tied
def default_tolerance(cell: float) -> float:
    """2.5 % of the edge of an equilateral triangle as large as half a square cell."""
    return 0.025 * float(np.sqrt(4.0 * (cell**2 / 2.0) / np.sqrt(3.0)))


@pytest.mark.ccx
@pytest.mark.parametrize(("key", "share"), [(None, 1.0), (None, 0.99), ("ccx_contact_tie_position_tolerance", 1.0), ("nl_tie_position_tolerance", 1.0)])
def test_a_gap_inside_the_position_tolerance_is_tied_by_both_engines(tmp_path, key, share):
    """A gap of just the tolerance is inside it for both: CalculiX alone would leave the joint open there by round-off."""
    tolerance = default_tolerance(pc.SIDE / 3) if key is None else 1.0e-3
    mesh = h.two_blocks(gap=share * tolerance)
    study, twin = tied("fixed base", "b", extra={} if key is None else {key: tolerance})
    if key is not None:
        twin.solver.extra["tie_position_tolerance"] = tolerance
    pairing, plan = plan_ties(mesh, twin)[0], plan_contacts(study, mesh)[0]
    assert np.array_equal(pairing.nodes, plan.tie_nodes[plan.tie_distance <= plan.tie_tolerance]) and pairing.nodes.size == 49
    result = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path)
    apart = pc.apart(result.steps[-1].node_fields["displacement"], pc.solve_tied(mesh, twin).u)
    print(f"\n[measured] {key or 'default'}, gap {share:g} of the tolerance: displacement apart {apart:.1e}")
    assert apart <= PARITY_TOL and "tied_nodes" not in {c.name for c in result.checks}
    assert result.provenance.contact_methods[0]["tie_tolerance"] == plan.tie_tolerance
    assert not any("tie_position_tolerance" in name for name in getattr(result.provenance, "settings_not_used", None) or {})


@pytest.mark.parametrize("key", [None, "ccx_contact_tie_position_tolerance", "nl_tie_position_tolerance"])
def test_a_gap_outside_the_position_tolerance_is_refused_by_both_engines(tmp_path, key):
    """CalculiX would only warn, solve two loose bodies and end as if all were well (measured: a displacement of 8e8 m)."""
    tolerance = default_tolerance(pc.SIDE / 3) if key is None else 1.0e-5
    mesh = h.two_blocks(gap=1.001 * tolerance)
    study, twin = tied("fixed base", "b", extra={} if key is None else {key: tolerance})
    if key is not None:
        twin.solver.extra["tie_position_tolerance"] = tolerance
    with pytest.raises(NotSupportedError) as theirs:
        plan_ties(mesh, twin)
    with pytest.raises(InputError) as ours:
        run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path)
    assert (theirs.value.code, ours.value.code) == ("tie_faces_apart", "contact_gap")
    assert "nothing would be tied" in ours.value.message and "ccx_contact_tie_position_tolerance" in ours.value.hint
    assert ours.value.details["nearest"] == pytest.approx(1.001 * tolerance, rel=1e-9) and not list(tmp_path.rglob("*.frd"))


@pytest.mark.ccx
def test_a_wedge_gap_is_tied_as_far_as_the_tolerance_reaches_and_the_result_says_so(tmp_path):
    """The upper block tilted so that the gap grows from nothing to twice the tolerance."""
    tolerance = default_tolerance(pc.SIDE / 3)
    mesh = h.two_blocks()
    x, up = mesh.nodes.copy(), np.unique(mesh.tets[mesh.tet_body == 2])
    x[up, 2] += 2.0 * tolerance * x[up, 0] / pc.SIDE
    mesh = replace(mesh, nodes=x)
    study, twin = tied("fixed base", "b")
    result = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path)
    said, n_tied = check(result, "tied_nodes"), plan_ties(mesh, twin)[0].nodes.size
    apart = pc.apart(result.steps[-1].node_fields["displacement"], pc.solve_tied(mesh, twin).u)
    print(f"\n[measured] wedge: {n_tied} of 49 nodes tied, displacement apart {apart:.1e}")
    assert n_tied == 28 and said.status == "warn" and said.value == 49 - n_tied and "bonded in part only" in said.message
    assert said.details["ties"][0]["within_tolerance"] == n_tied and apart <= PARITY_TOL


@pytest.mark.ccx
def test_a_node_that_calculix_leaves_out_of_the_tie_fails_the_result(tmp_path, monkeypatch):
    """A card with a smaller tolerance than the study's: CalculiX ties fewer nodes than were counted on, and ends as if all were well."""
    tolerance = default_tolerance(pc.SIDE / 3)
    mesh = h.two_blocks()
    x, up = mesh.nodes.copy(), np.unique(mesh.tets[mesh.tet_body == 2])
    x[up, 2] += 0.9 * tolerance * x[up, 0] / pc.SIDE
    mesh, write = replace(mesh, nodes=x), solve_module.write_deck
    study, _ = tied("fixed base", "b")

    def smaller(path, mesh, study, table, text, **more):
        text, n = re.subn(r"POSITION TOLERANCE=[^,]+", f"POSITION TOLERANCE={0.5 * tolerance:.6e}", text)
        assert n == 1
        return write(path, mesh, study, table, text, **more)

    monkeypatch.setattr(solve_module, "write_deck", smaller)
    result = run_study(mesh, study, pc.materials_of(study), backend="ccx", workdir=tmp_path)
    said = check(result, "tied_nodes")
    # the columns of nodes at x = 4/6, 5/6 and 6/6 of the side stand higher than 5/9 of it
    assert said.status == "fail" and said.value == 21 and "contacts[0]" in said.message and said.details["ties"][0]["left_out"] == 21


def test_a_node_left_out_of_one_tie_counts_beside_another_that_does_not_reach_it():
    """CalculiX speaks once for each tie of a node it leaves out. A node of two ties that lies outside the tolerance of one is
    lost only when it is said once more than that; where the card names nodes, it is not asked about the others at all."""
    mesh = h.two_blocks()
    nodes = np.array([3, 4, 5])
    near = ContactPlan(0, "bonded", "tie", tie_tolerance=1.0, tie_nodes=nodes, tie_distance=np.zeros(3))
    far = ContactPlan(1, "bonded", "tie", tie_tolerance=1.0, tie_nodes=nodes, tie_distance=np.array([0.0, np.inf, np.inf]))

    def said(plans, *numbers):
        warnings = [f"*WARNING in gentiedmpc: no tied MPC generated for node {n + 1} no opposite master face found" for n in numbers]
        return solve_module._tied_nodes_check(plans, mesh, CcxRun("job", "", "", "", [], 1, warnings=warnings))

    assert said([near, far], 4, 5) is None and said([near]) is None and said([], 4) is None
    assert said([near, far], 4, 4, 5).status == "fail" and said([near, far], 4, 4, 5).value == 1
    assert said([near, replace(far, tie_by_nodes=True)], 4).value == 1


@pytest.mark.ccx
def test_nodes_that_do_not_lie_on_the_other_side_are_no_fault(tmp_path):
    """A small block on the middle of a big one with the big one dependent: most of its nodes have nothing to follow, none near by."""
    low = box_mesh((0.02, 0.02, 0.01), (6, 6, 1), body=1)
    mesh = h.merge_meshes([low, h.shift_faces(box_mesh((0.01, 0.01, 0.01), (2, 2, 1), origin=(0.005, 0.005, 0.01), body=2), 6)])
    study, twin = tied("fixed base", "a")
    plan = plan_contacts(study, mesh)[0]
    assert np.isinf(plan.tie_distance).sum() > 100 and not plan.tie_by_nodes
    result = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path)
    apart = pc.apart(result.steps[-1].node_fields["displacement"], pc.solve_tied(mesh, twin).u)
    print(f"\n[measured] small block on a big one: displacement apart {apart:.1e}")
    assert apart <= PARITY_TOL and "tied_nodes" not in {c.name for c in result.checks}


@pytest.mark.ccx
def test_a_node_just_outside_the_other_side_is_tied_by_neither(tmp_path, monkeypatch):
    """The lower block reaches out from under the upper one by 1e-5 m, 0.2 % of a facet edge. Given the faces, CalculiX ties the row of
    nodes outside as well (its in-face tolerance is 0.4 %); the card names the nodes that lie on the other side."""
    mesh = pc.irregular(3)  # no other node lies near an edge of the upper facets
    x, up = mesh.nodes.copy(), np.unique(mesh.tets[mesh.tet_body == 2])
    x[up, 0] += 1.0e-5 * (1.0 - x[up, 0] / pc.SIDE)  # the outlines still meet at the other end
    mesh = replace(mesh, nodes=x)
    study, twin = tied("fixed base", "a")
    pairing, plan = plan_ties(mesh, twin)[0], plan_contacts(study, mesh)[0]
    inside = plan.tie_distance <= plan.tie_tolerance
    assert np.array_equal(pairing.nodes, plan.tie_nodes[inside]) and 0 < (~inside).sum() < inside.sum()
    cards = contact_cards(study, mesh)[0]
    assert "*SURFACE, NAME=TN1, TYPE=NODE\n" in cards and cards.endswith("ADJUST=NO\nTN1, SF11\n")
    ours = pc.solve_tied(mesh, twin).u
    result = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path / "nodes")
    write = solve_module.write_deck
    monkeypatch.setattr(solve_module, "write_deck", lambda path, mesh, study, table, text, **more: write(
        path, mesh, study, table, text.replace("ADJUST=NO\nTN1, SF11\n", "ADJUST=NO\nSF6, SF11\n"), **more))
    by_faces = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path / "faces")
    apart, faces_apart = (pc.apart(r.steps[-1].node_fields["displacement"], ours) for r in (result, by_faces))
    print(f"\n[measured] overhang: {(~inside).sum()} nodes outside, displacement apart {apart:.1e}, with the faces on the card {faces_apart:.1e}")
    assert apart <= PARITY_TOL < 1e-3 < faces_apart and "tied_nodes" not in {c.name for c in result.checks}


@pytest.mark.ccx
@pytest.mark.parametrize("side", ["a", "b"])
def test_a_node_that_follows_a_node_that_follows(tmp_path, side):
    """Block C stands beside A and B, B on A: a node of C follows nodes of B on the edge of the joint, which follow A.
    No node of C lies at the height of that joint, where it could be taken to sit on either block."""
    a = box_mesh((0.02, 0.02, 0.01), (2, 2, 1), body=1)
    b = box_mesh((0.02, 0.02, 0.01), (2, 3, 1), origin=(0.0, 0.0, 0.01), body=2)
    c = box_mesh((0.01, 0.02, 0.018), (1, 5, 3), origin=(0.02, 0.0, 0.0), body=3)
    mesh = h.merge_meshes([a, h.shift_faces(b, 6), h.shift_faces(c, 12)])
    contacts = [pc.Contact(kind="bonded", faces_a=h.faces(6), faces_b=h.faces(11)),
                pc.Contact(kind="bonded", faces_a=h.faces(2, 8), faces_b=h.faces(13))]
    supports, loads = [Fixed(faces=h.faces(3, 9, 15))], [ForceLoad(faces=h.faces(12), vector=LOAD)]

    def study(kind, extra):
        out = h.make_study(kind, {k: pc.STEEL for k in (1, 2, 3)}, supports=supports, loads=loads, contacts=contacts)
        out.nonlinear.large_deformation = False
        out.solver.extra.update(extra)
        return out

    if side == "a":  # A and B follow C, B's edge follows both: only the first tie takes it
        contacts[1] = pc.Contact(kind="bonded", faces_a=h.faces(13), faces_b=h.faces(2, 8))
    spec = study("nonlinear_static", {"ccx_contact_dependent": "b"})
    result = run_ccx_study(mesh, spec, pc.materials_of(spec), workdir=tmp_path)
    force, moment = imbalance(mesh, spec, result.steps[-1])
    said = check(result, "tie_reactions")
    print(f"\n[measured] three blocks, side {side}: force {force:.1e}, moment {moment:.1e}, left over {said.value:.1e}")
    assert force <= BALANCE_TOL and moment <= BALANCE_TOL and said.status == "pass"
    if side == "b":
        ours = pc.solve_tied(mesh, study("static", {"tie_method": "collocation", "tie_dependent": "b"}))
        nodal = pc.apart(result.steps[-1].node_fields["reaction_force"], ours.reaction)
        print(f"[measured] nodal reaction apart from the in-house tie {nodal:.1e}")
        assert nodal <= PARITY_TOL


@pytest.mark.ccx
@pytest.mark.parametrize("case", ["large deformation", "plastic", "pressure history"])
def test_nonlinear_and_quasi_static_runs(tmp_path, case):
    """Every result of the run, against the balance limit of a nonlinear study: CalculiX stops iterating that far from balance."""
    mesh = h.two_blocks()
    if case == "pressure history":
        study, _ = tied("clamp across", "b", study_type="quasi_static", loads=[PressureLoad(faces=h.faces(pc.TOP), magnitude=1e6)],
                        transient=TransientOptions(duration=1.0))
    else:
        material = pc.HARDENING if case == "plastic" else pc.STEEL
        study, _ = tied("clamp across", "b", load=(20000.0, 5000.0, 40000.0), large=case != "plastic", material=material)
        study.nonlinear.plasticity = case == "plastic"
    result = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path)
    linear = result.provenance.linear_model
    limit = BALANCE_TOL if linear else solve_module.NONLINEAR_FORCE_BALANCE_LIMIT
    for step in result.steps:
        force, moment = imbalance(mesh, study, step, moved=case == "large deformation", factor=float(step.value))
        print(f"\n[measured] {case} at {step.value:g}: force {force:.1e}, moment {moment:.1e}")
        assert force <= limit and moment <= limit
    said = check(result, "tie_reactions")
    print(f"[measured] left over {said.value:.1e}, unexplained {said.details['nodes_unexplained']}; force_balance limit "
          f"{check(result, 'force_balance').limit:.0e}")
    assert said.status == "pass" and said.details["nodes_unexplained"] == 0
    assert linear == (case == "pressure history") and check(result, "force_balance").status == "pass"


@pytest.mark.ccx
def test_a_result_without_the_prints_is_read_from_the_frd_file(tmp_path, monkeypatch):
    """The printed tables lost: six digits of force and displacement are left."""
    study, twin = tied("clamp across", "a", extra={"ccx_node_print": False})
    mesh = h.two_blocks()
    find = solve_module._find
    monkeypatch.setattr(solve_module, "_find", lambda source, name, *rest: None if name == "forces" else find(source, name, *rest))
    result = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path)
    step = result.steps[-1]
    assert step.meta["sources"]["reaction_force"] == step.meta["sources"]["displacement"] == "frd"
    force, _ = imbalance(mesh, study, step)
    nodal = pc.apart(step.node_fields["reaction_force"], pc.solve_tied(mesh, twin).reaction)
    print(f"\n[measured] from the .frd file: force {force:.1e}, nodal reaction apart {nodal:.1e}")
    assert force <= 1e-4 and nodal <= 1e-4 and check(result, "tie_reactions").details["nodes_unexplained"] == 0


# ------------------------------------------------------------------------------------------- the pieces, without CalculiX
def pieces(mesh, study, twin):
    ours = pc.solve_tied(mesh, twin)
    plan = plan_contacts(study, mesh)[0]
    sides = {"a": [pc.LOWER_TOP], "b": [pc.UPPER_BOTTOM]}
    points = rx.tie_points(mesh, [(sides[plan.dependent], sides["b" if plan.dependent == "a" else "a"])])
    internal = np.asarray(ours.K @ ours.u.ravel()).reshape(-1, 3)
    applied = assemble_loads(mesh, twin, pc.materials_of(twin)).reshape(-1, 3)
    return ours, points, internal, applied, rx.support_map(mesh, study.supports)


@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("held", CUTTING)
def test_the_hand_over_against_the_in_house_reactions(held, side):
    mesh = h.two_blocks()
    ours, points, internal, applied, supports = pieces(mesh, *tied(held, side))
    got, left = rx.tie_reaction(internal, applied, ours.u, supports, points, digits=11)
    assert pc.apart(got, ours.reaction) <= 1e-10 and left.left <= 1e-9 * left.scale and left.n_unexplained == left.n_moved == 0
    # without it a share is missing
    assert pc.apart(rx.reaction_force(internal, applied, supports), ours.reaction) > 1e-3
    # what is not on the joint or a support is not read
    hidden = np.full_like(internal, np.nan)
    known = np.union1d(points.nodes, supports.nodes)
    hidden[known] = internal[known]
    assert np.array_equal(rx.tie_reaction(hidden, applied, ours.u, supports, points, digits=11)[0], got)


def test_displacements_that_no_point_explains_are_counted():
    mesh = h.two_blocks()
    ours, points, internal, applied, supports = pieces(mesh, *tied("clamp across", "b"))
    pulled = np.setdiff1d(mesh.face_nodes(pc.UPPER_BOTTOM), supports.nodes)[4]
    u = ours.u.copy()
    u[pulled] += 1e-3 * np.abs(u).max()
    _, left = rx.tie_reaction(internal, applied, u, supports, points, digits=11)
    assert left.n_unexplained == 1 and left.unexplained > 0.0
    said = solve_module._tie_check(left, 450.0, 0.0, 1e-6)
    assert said.status == "warn" and "can be wrong" in said.message and said.value > said.limit
    assert solve_module._tie_check(left, 0.0, 0.0, 1e-6).kind == "note"


def test_candidate_points_lie_on_the_other_side_and_name_both_places_near_an_edge():
    shift = 1.0e-5
    mesh = pc.overhanging(shift)
    points = rx.tie_points(mesh, [([pc.LOWER_TOP], [pc.UPPER_BOTTOM])])
    place = np.einsum("ca,cai->ci", points.weights, mesh.nodes[points.columns])
    assert np.allclose(np.linalg.norm(place - mesh.nodes[points.node], axis=1), points.distance, atol=1e-15)
    assert np.abs(points.weights.sum(axis=1) - 1.0).max() < 1e-12 and np.abs(place[:, 2] - pc.HEIGHT).max() < 1e-15
    assert set(points.node) == set(mesh.face_nodes(pc.LOWER_TOP))  # the row outside too
    assert points.distance[~points.moved].max() < 1e-12 and np.isclose(points.distance[points.moved], shift).any()
    outside = np.flatnonzero(np.abs(mesh.nodes[:, 0]) < 1e-12)
    assert points.moved[np.isin(points.node, outside)].all()


def test_the_nearest_point_of_a_curved_facet():
    """A facet of a parabola z = x^2: the nearest point of a node above a point of it along the normal is that point."""
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]])
    facet = np.column_stack([xy, 0.2 * xy[:, 0] ** 2])[None]
    at = np.array([[0.3, 0.4]])
    point = np.einsum("na,nai->ni", tri6_shape(at), facet)
    normal = np.array([[-0.4 * at[0, 0], 0.0, 1.0]])
    found = rx._nearest_on_facet(point + 0.01 * normal, facet, np.full((1, 2), 1.0 / 3.0), np.eye(2)[None])
    assert np.abs(found - at).max() < 1e-10


def test_the_supports_say_which_components_a_tie_cannot_use():
    mesh = h.two_blocks()
    held = rx.support_map(mesh, SUPPORTS["clamp across"])
    assert np.array_equal(held.taken, held.mask)
    oblique = rx.support_map(turned(mesh, np.radians(25.0)), SUPPORTS["sliding planes"])
    rank = np.rint(np.trace(oblique.projector, axis1=1, axis2=2))
    assert np.array_equal(oblique.taken[oblique.nodes].sum(axis=1), rank)  # one component for each direction held
    assert (oblique.mask & ~oblique.taken).any()
