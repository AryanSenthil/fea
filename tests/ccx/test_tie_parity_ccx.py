"""Ties between meshes that do not match: the in-house engine against ``*TIE`` of CalculiX 2.24.

``tie_method`` 'collocation' is meant to be the twin of ``*TIE``. The first tests show that both make the same equations
and name the two places where they do not (nodes CalculiX moves, nodes close to an edge of the other side); the decks
of all other tests keep away from both, so they compare one and the same discrete problem. The gates are those of the
plan (research/synthesis/stream-1-tie-design.md, package 7). Mortar weights are another formulation: they are compared
once, loosely, and that is no parity.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h
import tie_parity_cases as pc

from fea.ccx.contact import contact_cards, plan_contacts
from fea.ccx.frd import read_frd
from fea.core.study import Fixed, ForceLoad, Frictionless, NonlinearOptions, PressureLoad
from fea.core.testing import box_mesh
from fea.fem.assembly import assemble_mass
from fea.fem.geometric import assemble_geometric_stiffness
from fea.fem.loads import assemble_loads
from fea.fem.ties import plan_ties, tie_relation
from fea.nonlinear.study import run_nonlinear_study
from fea.solvers import eigen

#: The plan's gate for displacement, reaction resultant, stress, frequency and load factor.
PARITY_TOL = 1e-6
#: The plan's gate for the equivalent plastic strain.
PLASTIC_TOL = 1e-5
#: The plan's gate for J2 with NLGEOM (two finite-strain models) and for mortar against ``*TIE`` (two formulations).
LOOSE_TOL = 0.02
#: CalculiX ties a node that lies beside a facet by less than its in-face tolerance and puts it onto the edge;
#: ``POSITION TOLERANCE`` does not change that. Its log gives 4.0141e-5 m for the right triangles with legs of 0.01 m of
#: ``pc.overhanging``: this share of a leg. It is no fixed share of an edge on other meshes (0.446 % of the shortest and
#: 0.372 % of the next edge were seen on cells of 6 by 5 mm). The guard of the other tests asks for twice this share of the
#: mean edge of the other side, which was enough on the meshes here; a mesh with stretched facets needs its own look.
IN_FACE_SHARE = 0.0040141181
COLLOCATION = {"tie_method": "collocation"}
FIXED_BASE = Fixed(faces=h.faces(pc.BASE))
BASE_CARDS = "*BOUNDARY\nNF5, 1, 3\n"
SHEAR = (200.0, 50.0, 0.0)  # N
#: Supports by name: those of the study, their cards, and the (face, direction) pairs they hold.
SUPPORTS = {
    "base": ([FIXED_BASE], BASE_CARDS, [(5, d) for d in range(3)]),
    "cut by a clamp": ([Fixed(faces=h.faces(1, 7))], "*BOUNDARY\nNF1, 1, 3\nNF7, 1, 3\n", [(f, d) for f in (1, 7) for d in range(3)]),
    "cut by sliding planes": ([Frictionless(faces=h.faces(1, 7, 3, 9, 5))], "*BOUNDARY\nNF1, 1\nNF7, 1\nNF3, 2\nNF9, 2\nNF5, 3\n",
                              [(1, 0), (7, 0), (3, 1), (9, 1), (5, 2)]),
}


def weights_of(mesh, study, slave, master) -> tuple[np.ndarray, np.ndarray]:
    """Our weights on the nodes of both sides, a row of zeros for a node that does not follow, and which nodes follow."""
    relation = tie_relation(mesh, plan_ties(mesh, study)[0])
    full = np.zeros((slave.size, master.size))
    full[np.searchsorted(slave, relation.dependent)] = relation.weights.toarray()[:, master]
    return full, np.isin(slave, relation.dependent)


# --------------------------------------------------------------------------------------- the same equations
@pytest.mark.ccx
@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("which", ["2:3", "3:5", "irregular"])
def test_calculix_makes_the_collocation_relation_of_a_tie(tmp_path, which, side):
    """The weights read off CalculiX's own answers, node by node, against ``collocation_weights``."""
    mesh = {"2:3": lambda: h.two_blocks(), "3:5": lambda: h.two_blocks(lower=(3, 3, 1), upper=(5, 5, 1)),
            "irregular": lambda: pc.irregular(6)}[which]()
    study = pc.tied_study(extra={**COLLOCATION, "tie_dependent": side})
    assert pc.edge_clearance(mesh, study) > 2.0 * IN_FACE_SHARE  # no node where CalculiX would move it onto an edge
    slave, master, theirs, run = pc.recovered_weights(mesh, study, tmp_path)
    ours, follows = weights_of(mesh, study, slave, master)
    assert follows.all() and run.left_out == 0
    off = np.abs(theirs - ours).max()
    print(f"\n{which}, side {side} follows: {slave.size} nodes, largest difference of a weight {off:.1e}")
    assert off <= PARITY_TOL


@pytest.mark.ccx
def test_where_calculix_ties_a_node_beside_an_edge_and_we_do_not(tmp_path):
    """A known difference, held here so that a change on either side is seen. The dependent face reaches out from under the
    other one by ``shift``. Within its in-face tolerance CalculiX ties the nodes outside all the same, and it takes a node
    that is ``shift`` beside an inner edge for one on that edge, which moves a weight by 4 s (1 - s), s = shift / edge."""
    edge = pc.SIDE / 2.0
    study = pc.tied_study(extra={**COLLOCATION, "tie_dependent": "a"})
    for shift, inside in ((1.0e-5, True), (3.9e-5, True), (6.0e-5, False)):
        assert (shift < IN_FACE_SHARE * edge) == inside
        mesh = pc.overhanging(shift)
        slave, master, theirs, run = pc.recovered_weights(mesh, study, tmp_path / f"{shift:.0e}")
        said = re.findall(r"in-face tolerance:\s*(\S+)", run.log)  # printed when a node is left out
        assert bool(said) != inside and all(float(value) == pytest.approx(IN_FACE_SHARE * edge, rel=1e-6) for value in said)
        ours, follows = weights_of(mesh, study, slave, master)
        tied = np.abs(theirs.sum(axis=1) - 1.0) < 1e-6
        off = np.abs(theirs - ours)[follows].max()
        print(f"\nshift {shift:.1e} m: we tie {follows.sum()}, CalculiX {tied.sum()} of {slave.size}; a weight differs by {off:.3e}")
        assert follows.sum() == 72 and tied.sum() == (81 if inside else 72)
        assert np.array_equal(slave[~follows], slave[mesh.nodes[slave, 0] < 0.5 * shift])  # the row that hangs out
        s = shift / edge
        assert off == pytest.approx(4.0 * s * (1.0 - s), rel=1e-6) if inside else off <= PARITY_TOL


@pytest.mark.ccx
def test_no_node_is_moved_with_adjust_no(tmp_path):
    """The coordinates in CalculiX's result file: as written with ``ADJUST=NO``, on the other face without it. With no gap the
    parameter changes nothing; over a gap only the deck that has it is our problem."""
    for gap in (0.0, 1.0e-5):
        mesh = h.two_blocks(gap=gap)
        study = pc.tied_study(supports=[FIXED_BASE], loads=[ForceLoad(faces=h.faces(pc.TOP), vector=SHEAR)], extra=COLLOCATION)
        load = assemble_loads(mesh, study, pc.materials_of(study))
        ours = pc.solve_tied(mesh, study)
        for adjust in (False, True):
            folder = tmp_path / f"{gap:.0e}_{adjust}"
            cards = pc.step("*STATIC", BASE_CARDS, pc.load_cards(load), pc.output_cards(), "*NODE FILE\nU\n")
            run = pc.run_ccx(folder, pc.deck(mesh, study, cards, tie=pc.tie_card(mesh, study, adjust=adjust)))
            assert run.ok, run.log[-2000:]
            frd = read_frd(folder / "tie.frd")
            moved = np.abs(frd.coords[np.argsort(frd.node_ids)][: mesh.n_nodes] - mesh.nodes).max()
            off = pc.apart(run.nodal("displacements", mesh.n_nodes), ours.u)
            print(f"\ngap {gap:.0e} m, adjust {adjust}: a node moved by {moved:.1e} m, displacement apart {off:.1e}")
            if adjust and gap:
                assert moved == pytest.approx(gap, rel=1e-2) and off > 1e-4
            else:
                assert moved <= 1e-7 and off <= PARITY_TOL  # the file holds six digits of a coordinate


# -------------------------------------------------------------------------------------------------- static
@pytest.mark.ccx
@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("held", list(SUPPORTS))
@pytest.mark.parametrize("load_case", ["shear", "bending"])
def test_static_parity(tmp_path, load_case, held, side):
    """Displacement, stress at every integration point and the reactions, node by node and in sum."""
    mesh = h.two_blocks()
    supports, cards, pairs = SUPPORTS[held]
    study = pc.tied_study(supports=supports, loads=[ForceLoad(faces=h.faces(pc.TOP), vector=SHEAR)],
                          extra={**COLLOCATION, "tie_dependent": side})
    load = assemble_loads(mesh, study, pc.materials_of(study)) if load_case == "shear" else pc.bending_load(mesh, pc.TOP, 2.0)
    ours = pc.solve_tied(mesh, study, load)
    run = pc.run_ccx(tmp_path, pc.deck(mesh, study, pc.step("*STATIC", cards, pc.load_cards(load), pc.output_cards(points="S"))))
    assert run.ok, run.log[-2000:]

    held_dof = np.zeros((mesh.n_nodes, 3), dtype=bool)
    for face, direction in pairs:
        held_dof[mesh.face_nodes(face), direction] = True
    plan = plan_ties(mesh, study)[0]
    # both leave a dof that a support holds out of the tie, and the same ones
    assert run.left_out == held_dof[plan.nodes].sum() == 3 * plan.nodes.size - ours.constraints.n_tied_dofs

    displacement = pc.apart(run.nodal("displacements", mesh.n_nodes), ours.u)
    stress = pc.apart(run.stress(mesh), ours.stress)

    # RF of CalculiX is K u, so RF - load is what supports and tie put in together. At a held node that others follow the
    # share of the tie has to come off: the forces at the tied dofs, handed over by CalculiX's own weights.
    rest = run.nodal("forces", mesh.n_nodes) - load.reshape(-1, 3)
    free = pc.tied_study(extra=dict(study.solver.extra))
    slave, master, weights, _ = pc.recovered_weights(mesh, free, tmp_path / "weights")
    reaction = rest.copy()
    reaction[slave] -= np.where(held_dof[slave], 0.0, rest[slave])
    reaction[master] += weights.T @ np.where(held_dof[slave], 0.0, rest[slave])
    size = np.abs(ours.reaction).max()
    nodal = np.abs(reaction - ours.reaction).max() / size
    resultant = np.abs(reaction.sum(axis=0) - ours.reaction.sum(axis=0)).max() / size
    if held == "base":  # no held node is part of the joint: the prints alone are the reactions
        nodes = mesh.face_nodes(pc.BASE)
        assert np.abs(rest[nodes].sum(axis=0) - ours.reaction.sum(axis=0)).max() <= PARITY_TOL * size
    print(f"\n{load_case}, {held}, side {side}: displacement {displacement:.1e}, stress {stress:.1e}, nodal reaction {nodal:.1e}, "
          f"resultant {resultant:.1e}; {run.left_out} dofs left to the supports")
    assert displacement <= PARITY_TOL and stress <= PARITY_TOL and nodal <= PARITY_TOL and resultant <= PARITY_TOL


@pytest.mark.ccx
@pytest.mark.parametrize("side", ["a", "b"])
def test_static_parity_on_irregular_meshes(tmp_path, side):
    mesh = pc.irregular(6)
    study = pc.tied_study(supports=[FIXED_BASE], loads=[ForceLoad(faces=h.faces(pc.TOP), vector=(200.0, 50.0, 400.0))],
                          extra={**COLLOCATION, "tie_dependent": side})
    assert pc.edge_clearance(mesh, study) > 2.0 * IN_FACE_SHARE
    ours = pc.solve_tied(mesh, study)
    load = assemble_loads(mesh, study, pc.materials_of(study))
    run = pc.run_ccx(tmp_path, pc.deck(mesh, study, pc.step("*STATIC", BASE_CARDS, pc.load_cards(load), pc.output_cards(points="S"))))
    assert run.ok, run.log[-2000:]
    displacement, stress = pc.apart(run.nodal("displacements", mesh.n_nodes), ours.u), pc.apart(run.stress(mesh), ours.stress)
    print(f"\nirregular, side {side}: displacement {displacement:.1e}, stress {stress:.1e}")
    assert displacement <= PARITY_TOL and stress <= PARITY_TOL


# ---------------------------------------------------------------------------------------- the dependent side
def small_on_big():
    """A small block on the middle of a big one whose mesh is the finer: face 6 lies only partly on face 11."""
    low = box_mesh((0.02, 0.02, 0.01), (6, 6, 1), body=1)
    up = box_mesh((0.01, 0.01, 0.01), (2, 2, 1), origin=(0.005, 0.005, 0.01), body=2)
    return h.merge_meshes([low, h.shift_faces(up, 6)])


def like_meshes():
    """The small block of ``small_on_big`` on a big one with elements of the same size."""
    low = box_mesh((0.02, 0.02, 0.01), (4, 4, 1), body=1)
    up = box_mesh((0.01, 0.01, 0.01), (2, 2, 1), origin=(0.005, 0.005, 0.01), body=2)
    return h.merge_meshes([low, h.shift_faces(up, 6)])


@pytest.mark.parametrize(("mesh", "supports", "swapped_names", "expected"), [
    (lambda: h.two_blocks(), [FIXED_BASE], False, "b"),  # the finer mesh follows
    (lambda: h.two_blocks(), [FIXED_BASE], True, "a"),  # the same faces named the other way round
    (lambda: h.two_blocks(lower=(3, 3, 1), upper=(2, 2, 1)), [FIXED_BASE], False, "a"),
    (lambda: h.two_blocks(), [Fixed(faces=h.faces(7))], False, "a"),  # a support on the finer side: the other one follows
    (lambda: h.two_blocks(), SUPPORTS["cut by sliding planes"][0], False, "b"),  # supports on both: the finer mesh again
    (like_meshes, [FIXED_BASE], False, "b"),  # equally fine: the smaller face follows
    (lambda: h.two_blocks(upper=(2, 2, 1)), [FIXED_BASE], False, "a"),  # alike: side a
    (small_on_big, [FIXED_BASE], False, "a"),
])
@pytest.mark.parametrize("study_type", ["static", "nonlinear_static"])
def test_both_engines_choose_the_same_dependent_side(study_type, mesh, supports, swapped_names, expected):
    mesh = mesh()
    a, b = (11, 6) if swapped_names else (6, 11)
    prefix = "nl_tie_" if study_type == "nonlinear_static" else "tie_"
    extra = {"ccx_contact_bonded_method": "tie", f"{prefix}method": "collocation"}
    study = pc.tied_study(study_type, supports=supports, a=a, b=b, extra=extra)
    theirs, ours = plan_contacts(study, mesh)[0], plan_ties(mesh, study)[0]
    assert theirs.method == "tie" and ours.method == "collocation"
    assert theirs.dependent == ours.dependent == expected and theirs.reason == ours.reason
    follows, leads = f"SF{ours.faces_dependent[0]}", f"SF{ours.faces_independent[0]}"
    assert (theirs.dependent_surface, theirs.independent_surface) == (follows, leads)
    # the product's card and the card of the decks here name the same slave and master
    assert f"\n{follows}, {leads}\n" in contact_cards(study, mesh)[0] and f"\n{follows}, {leads}\n" in pc.tie_card(mesh, study)


def test_mortar_may_take_the_other_side_where_the_chosen_one_is_not_covered():
    """The one case where the default method does not follow the rule both engines share: it says so in its plan."""
    study = pc.tied_study(supports=[FIXED_BASE], extra={"ccx_contact_bonded_method": "tie"})
    mesh = small_on_big()
    ours = plan_ties(mesh, study)[0]
    assert plan_contacts(study, mesh)[0].dependent == "a"
    assert ours.method == "mortar" and ours.dependent == "b" and ours.swapped and ours.notes
    assert plan_ties(h.two_blocks(), study)[0].swapped is False


# -------------------------------------------------------------------------------------------------- mortar
@pytest.mark.ccx
@pytest.mark.parametrize(("lower", "upper"), [((2, 2, 4), (3, 3, 6)), ((3, 3, 6), (2, 2, 4))])
def test_mortar_against_the_tie_of_calculix_is_a_loose_check_between_two_formulations(tmp_path, lower, upper):
    """A cantilever of two tied halves. This is no parity: the two ties have different weights."""
    mesh = pc.column(0.01, 0.05, lower, upper)
    study = pc.tied_study(supports=[FIXED_BASE], loads=[ForceLoad(faces=h.faces(pc.TOP), vector=(100.0, 0.0, 0.0))])
    assert plan_ties(mesh, study)[0].method == "mortar"
    load = assemble_loads(mesh, study, pc.materials_of(study))
    run = pc.run_ccx(tmp_path, pc.deck(mesh, study, pc.step("*STATIC", BASE_CARDS, pc.load_cards(load), pc.output_cards())))
    assert run.ok, run.log[-2000:]
    tip = mesh.face_nodes(pc.TOP)
    theirs = run.nodal("displacements", mesh.n_nodes)[tip, 0].mean()
    ours = pc.solve_tied(mesh, study).u[tip, 0].mean()
    print(f"\n{lower} under {upper}: tip displacement, mortar over *TIE {ours / theirs - 1.0:+.2e}")
    assert abs(ours / theirs - 1.0) <= LOOSE_TOL
    assert abs(ours / theirs - 1.0) > PARITY_TOL  # and they are two formulations


# ------------------------------------------------------------------------------------ frequency and buckling
@pytest.mark.ccx
@pytest.mark.parametrize("side", ["a", "b"])
def test_frequency_parity(tmp_path, side):
    """CalculiX 2.24 takes ``*TIE`` in a ``*FREQUENCY`` step. Its mass matrix has 4 integration points; ours is made with the
    same rule here (the product's own has 15 points: with it the first frequency is 1.1e-6 away and the eighth 2.2e-4)."""
    mesh = pc.column(0.01, 0.05, (2, 2, 4), (3, 3, 6))
    study = pc.tied_study("modal", supports=[FIXED_BASE], extra={**COLLOCATION, "tie_dependent": side})
    cards = pc.step("*FREQUENCY", "8\n", BASE_CARDS)
    run = pc.run_ccx(tmp_path / "tied", pc.deck(mesh, study, cards))
    assert run.ok, run.log[-2000:]
    theirs = run.json.modes[0].frequency
    ours = pc.solve_tied(mesh, study, np.zeros(mesh.n_dof))
    mass = assemble_mass(mesh, pc.materials_of(study), rule_points=4)
    reduce = ours.constraints.reduce_matrix
    result = eigen.modal(reduce(ours.K), reduce(mass), 8, solver="superlu", tol=1e-12, directions=None)
    off = np.abs(theirs / result.frequencies - 1.0)
    print(f"\nside {side}: frequencies {np.array2string(result.frequencies[:5], precision=2)} Hz, relative difference "
          f"{off[:5].max():.1e} (first five), {off.max():.1e} (eight)")
    assert off[:5].max() <= PARITY_TOL
    # without the card the upper half is loose: it is the tie that was compared
    loose = pc.run_ccx(tmp_path / "loose", pc.deck(mesh, study, cards, tie=""))
    assert loose.ok and loose.json.modes[0].frequency[5] < 1e-3 * theirs[0]


@pytest.mark.ccx
@pytest.mark.parametrize("side", ["a", "b"])
def test_buckling_parity(tmp_path, side):
    """CalculiX 2.24 takes ``*TIE`` in a ``*BUCKLE`` step as well."""
    mesh = pc.column(0.01, 0.05, (2, 2, 4), (3, 3, 6))
    study = pc.tied_study("buckling", supports=[FIXED_BASE], loads=[PressureLoad(faces=h.faces(pc.TOP), magnitude=1e6)],
                          extra={**COLLOCATION, "tie_dependent": side})
    load = assemble_loads(mesh, study, pc.materials_of(study))
    run = pc.run_ccx(tmp_path, pc.deck(mesh, study, pc.step("*BUCKLE", "3, 1.E-6\n", BASE_CARDS, pc.load_cards(load))))
    assert run.ok, run.log[-2000:]
    ours = pc.solve_tied(mesh, study)
    reduce = ours.constraints.reduce_matrix
    result = eigen.buckling(reduce(ours.K), reduce(assemble_geometric_stiffness(mesh, ours.stress)), 3, solver="superlu", tol=1e-12)
    off = np.abs(run.json.buckling[0].factor / result.load_factors - 1.0)
    print(f"\nside {side}: first load factor {result.load_factors[0]:.4f}, relative difference {off[0]:.1e} (three: {off.max():.1e})")
    assert off[0] <= PARITY_TOL


# ----------------------------------------------------------------------------------------------- nonlinear
def nonlinear_study(mesh, *, load, increment: float, large: bool, extra: dict, material=pc.HARDENING, bodies=2):
    """A nonlinear_static study on a fixed base; Newton goes on to round-off, so the comparison measures the problem."""
    options = NonlinearOptions(large_deformation=large, plasticity=material is pc.HARDENING, initial_increment=increment,
                               max_increment=increment, correction_tolerance=1e-10)
    fields = {"supports": [FIXED_BASE], "loads": [ForceLoad(faces=h.faces(pc.TOP if bodies == 2 else 6), vector=load)], "nonlinear": options}
    if bodies == 2:
        study = pc.tied_study("nonlinear_static", material=material, **fields)
    else:
        study = h.make_study("nonlinear_static", {1: material}, **fields)
    study.solver.device = "cpu"
    study.solver.extra.update({"nl_linear_bypass": 1e-30, **extra})
    return study


def both_nonlinear(folder, mesh, study, *, increment: float, large: bool, tie: str | None = None):
    """Our result's last step and the CalculiX run of the same increments."""
    materials = pc.materials_of(study)
    last = run_nonlinear_study(mesh, study, materials).steps[-1]
    load = assemble_loads(mesh, study, materials)
    plastic = study.nonlinear.plasticity
    cards = pc.step("*STATIC, DIRECT", f"{increment}, 1.\n", pc.TIGHT, BASE_CARDS, pc.load_cards(load),
                    pc.output_cards(points="S, PEEQ" if plastic else "S"), head=f", NLGEOM{'' if large else '=NO'}, INC=100")
    run = pc.run_ccx(folder, pc.deck(mesh, study, cards, tie=tie, plasticity=plastic))
    assert run.ok, run.log[-2000:]
    return last, run


@pytest.mark.ccx
@pytest.mark.parametrize("side", ["a", "b"])
def test_small_strain_plasticity_parity(tmp_path, side):
    """J2 with linear hardening, pulled and sheared past yield in five increments that both take."""
    mesh = h.two_blocks()
    pull = pc.SY * pc.SIDE**2
    study = nonlinear_study(mesh, load=(0.3 * pull, 0.0, 1.3 * pull), increment=0.2, large=False,
                            extra={"nl_tie_method": "collocation", "nl_tie_dependent": side})
    last, run = both_nonlinear(tmp_path, mesh, study, increment=0.2, large=False)
    strain = last.elem_fields["plastic_strain_ip"]
    displacement = pc.apart(run.nodal("displacements", mesh.n_nodes), last.node_fields["displacement"])
    plastic = pc.apart(run.plastic_strain(mesh), strain)
    print(f"\nside {side}: displacement {displacement:.1e}, equivalent plastic strain {plastic:.1e} (largest strain {strain.max():.4f})")
    assert strain.max() > 0.01 and displacement <= PARITY_TOL and plastic <= PLASTIC_TOL


@pytest.mark.ccx
def test_plasticity_with_nlgeom_agrees_as_well_across_a_tie_as_in_one_mesh(tmp_path):
    """Two finite-strain models, so the plan's gate is 2 %. One block without a joint shows where the difference comes from."""
    pull = pc.SY * pc.SIDE**2
    load = (0.3 * pull, 0.0, 1.3 * pull)
    apart = {}
    for name, mesh, bodies in (("tied", h.two_blocks(), 2), ("one mesh", box_mesh((pc.SIDE, pc.SIDE, 2.0 * pc.HEIGHT), (3, 3, 2)), 1)):
        extra = {"nl_tie_method": "collocation"} if bodies == 2 else {}
        study = nonlinear_study(mesh, load=load, increment=0.2, large=True, extra=extra, bodies=bodies)
        last, run = both_nonlinear(tmp_path / name.replace(" ", "_"), mesh, study, increment=0.2, large=True, tie=None if bodies == 2 else "")
        apart[name] = pc.apart(run.nodal("displacements", mesh.n_nodes), last.node_fields["displacement"])
    print(f"\nNLGEOM with plasticity, displacement apart: {apart}")
    assert max(apart.values()) <= LOOSE_TOL


@pytest.mark.ccx
@pytest.mark.parametrize("side", ["a", "b"])
def test_parity_at_large_rotations_of_an_elastic_column(tmp_path, side):
    """With the same material law (St. Venant-Kirchhoff, what CalculiX uses for ``*ELASTIC`` with ``NLGEOM``) the tie agrees as
    closely as in a linear study, where the tip moves by a sixth of the length."""
    mesh = pc.column(0.01, 0.05, (2, 2, 4), (3, 3, 6))
    study = nonlinear_study(mesh, load=(8000.0, 0.0, 0.0), increment=0.25, large=True, material=pc.STEEL,
                            extra={"nl_tie_method": "collocation", "nl_tie_dependent": side, "nl_model": "svk"})
    last, run = both_nonlinear(tmp_path, mesh, study, increment=0.25, large=True)
    u = last.node_fields["displacement"]
    linear = pc.solve_tied(mesh, pc.tied_study(supports=study.supports, loads=study.loads, extra={**COLLOCATION, "tie_dependent": side})).u
    displacement, stress = pc.apart(run.nodal("displacements", mesh.n_nodes), u), pc.apart(run.stress(mesh), last.elem_fields["stress_ip"])
    print(f"\nside {side}: displacement {displacement:.1e}, stress {stress:.1e}; the linear answer is {pc.apart(linear, u):.1%} away")
    assert pc.apart(linear, u) > 0.05 and displacement <= PARITY_TOL and stress <= PARITY_TOL
