"""Heat across faces that touch without shared nodes: the interface term against closed forms.

Two blocks are meshed apart and put against each other, so each has its own nodes where they touch and the triangles
of the two do not match. The figures in the comments and docstrings were measured on these meshes. What counts as
touching is held by test_thermal_contact_rules.py.
"""

import math

import numpy as np
import pyamg
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from stacked_blocks import (
    X1,
    Z0,
    Z1,
    contact,
    face,
    faces,
    join,
    material,
    nodes_of,
    reshaped,
    stack,
    study,
    with_bodies,
)

from fea.core.errors import InputError
from fea.core.testing import box_mesh
from fea.fem import thermal as th
from fea.fem import thermal_contact as tc

# The two blocks: a square footprint, the lower one coarse and the upper one finer, with triangles that do not match.
WIDTH, LOWER, UPPER = 0.05, 0.02, 0.03  # m
COARSE, FINE = (3, 3, 2), (4, 5, 3)
K_LOWER, K_UPPER = 50.0, 20.0  # W/(m K)
T_FIXED, FLUX, CONDUCTANCE = 300.0, 2.0e4, 5000.0  # K, W/m^2, W/(m^2 K)

# Limits, each with what was measured. A relative limit is given to pytest.approx with abs=0.0: without it pytest also
# accepts 1e-12 absolute, which is far more than the limit on an area in m^2.
ROUND_OFF = 2e-13  # relative; areas, patch test fields and matrix sums that are exact in theory: measured 1e-16 to 1.7e-14
EXACT_HEAT = 1e-11  # relative; jumps, resistances and heat flows of a uniform flux, through a linear solve: measured 2e-15 to 1.7e-12
SWAP_RTOL = 1e-13  # the matrix with the sides swapped, relative to its largest entry: measured 0, flat and curved
PERFECT_ERROR_FACTOR = 1.25  # error with a bonded contact over that of one mesh, on the two meshes and at twice their divisions: measured 1.000 to 1.100
COST_RTOL = 5e-4  # a measured ratio of two errors against its figure: the figures are rounded to four decimals (5e-5), and the two solves agree in all four
FAST_SOLVE_RTOL = 1e-13  # residual at which conjugate gradients stop, relative to the right-hand side
PERFECT_CONDITION_FACTOR = 60.0  # condition number with a bonded contact over that of one mesh: measured 42.3
LUMPED_RTOL = 2e-3  # two bodies in time against the backward-Euler closed form of two lumps: measured 5.8e-4 (Biot number 3.8e-4)
STEP_ORDER = (0.9, 1.1)  # order in the time step: measured 1.00 and 0.99
ENERGY_RTOL = 4e-11  # heat kept by two insulated bodies over a run in time: measured 4.1e-12 (the linear solves leave 2e-12)
OVERLAP_RTOL = 2e-4  # a part at one temperature on a partial overlap against P / (h A): measured 4.0e-5 and 8.1e-5


MATERIALS = {1: material(K_LOWER), 2: material(K_UPPER)}


def blocks(lower=COARSE, upper=FINE):
    """The lower block (body 1) with the upper one (body 2) on top; they touch on ``face(1, Z1)`` and ``face(2, Z0)``."""
    return stack(WIDTH, (LOWER, UPPER), [lower, upper])


def through(mesh, contacts, materials=MATERIALS):
    """A uniform flux into the top of the upper block, the bottom of the lower one held: system and temperatures."""
    spec = study([{"kind": "fixed_temperature", "faces": faces(face(1, Z0)), "temperature": T_FIXED},
                  {"kind": "heat_flux", "faces": faces(face(2, Z1)), "flux": FLUX}], contacts)
    system = th.assemble_thermal(mesh, spec, materials)
    return system, th.solve_steady(system)


def series(mesh, jump: float, k_lower: float = K_LOWER, k_upper: float = K_UPPER) -> np.ndarray:
    """Temperatures of two slabs in series under the flux, with a jump at the interface: the closed form at every node."""
    z = mesh.nodes[:, 2]
    exact = T_FIXED + FLUX * z / k_lower
    upper = nodes_of(mesh, 2)
    exact[upper] = T_FIXED + FLUX * LOWER / k_lower + jump + FLUX * (z[upper] - LOWER) / k_upper
    return exact


# ------------------------------------------------------------------ the interface itself
def test_the_area_where_two_meshes_touch_is_exact_on_flat_faces():
    """Triangles are cut along triangles, so the area that conducts is the overlap itself: all of both faces, all of a
    small face inside a large one, and the rectangle a shifted block shares. Relative errors measured: 2.0e-15, 2.4e-15, 2.0e-15."""
    whole = tc.find_interface(blocks(), [face(1, Z1)], [face(2, Z0)])
    assert whole.matched_a == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0) and whole.matched_b == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0)
    assert whole.share_a == pytest.approx(1.0, rel=ROUND_OFF, abs=0.0) and whole.share_b == pytest.approx(1.0, rel=ROUND_OFF, abs=0.0)

    small, at = 0.023, (0.011, 0.017)  # a small block that lies inside the top of the lower one, off its grid lines
    inside = join([box_mesh((WIDTH, WIDTH, LOWER), COARSE), box_mesh((small, small, UPPER), (2, 3, 1), origin=(*at, LOWER))])
    part = tc.find_interface(inside, [face(1, Z1)], [face(2, Z0)])
    assert part.area == pytest.approx(small**2, rel=ROUND_OFF, abs=0.0)
    assert part.share_a == pytest.approx(small**2 / WIDTH**2, rel=ROUND_OFF, abs=0.0) and part.share_b == pytest.approx(1.0, rel=ROUND_OFF, abs=0.0)

    shift = (0.031, -0.004)  # the same block hanging over two edges of the lower one
    over = join([box_mesh((WIDTH, WIDTH, LOWER), COARSE), box_mesh((small, small, UPPER), (2, 3, 1), origin=(*shift, LOWER))])
    shared = (WIDTH - shift[0]) * (small + shift[1])
    hanging = tc.find_interface(over, [face(1, Z1)], [face(2, Z0)])
    assert hanging.matched_a == pytest.approx(shared, rel=ROUND_OFF, abs=0.0) and hanging.matched_b == pytest.approx(shared, rel=ROUND_OFF, abs=0.0)
    assert hanging.share_b == pytest.approx(shared / small**2, rel=ROUND_OFF, abs=0.0)

    # no heat is added where nothing is in front: the nodes of the lower face outside the overlap have empty rows
    x = inside.nodes[inside.face_nodes([face(1, Z1)])]
    outside = inside.face_nodes([face(1, Z1)])[(x[:, 0] < at[0] - WIDTH / 3) | (x[:, 1] < at[1] - WIDTH / 3)]
    assert outside.size and abs(part.G[outside]).sum() == 0.0


def test_the_matrix_is_the_integral_of_the_squared_jump():
    """``T G T`` is the integral of ``(T_a - T_b)^2`` over the interface, here for ``T_a = x^2`` and ``T_b = y``, which the
    elements hold exactly: ``W^6/5 - W^5/3 + W^4/3``. Measured relative error 2.0e-15. The matrix is symmetric to the last
    bit, its rows sum to zero (it adds no heat; measured 5.5e-16 of the largest entry) and it has no negative eigenvalue
    (measured: lowest -2.9e-20 of 1.3e-4)."""
    mesh = blocks()
    interface = tc.find_interface(mesh, [face(1, Z1)], [face(2, Z0)])
    T = np.where(np.isin(np.arange(mesh.n_nodes), nodes_of(mesh, 1)), mesh.nodes[:, 0] ** 2, mesh.nodes[:, 1])
    exact = WIDTH**6 / 5.0 - WIDTH**5 / 3.0 + WIDTH**4 / 3.0
    assert T @ (interface.G @ T) == pytest.approx(exact, rel=ROUND_OFF, abs=0.0)
    G = interface.G.toarray()
    assert abs(G - G.T).max() == 0.0
    assert abs(G.sum(axis=1)).max() <= ROUND_OFF * abs(G).max()
    values = np.linalg.eigvalsh(G)
    assert values.min() >= -ROUND_OFF * values.max()
    # two bodies each at one temperature, one kelvin apart: the heat that crosses is the conductance times the area
    apart = np.isin(np.arange(mesh.n_nodes), nodes_of(mesh, 1)).astype(float)
    assert CONDUCTANCE * (apart @ (interface.G @ apart)) == pytest.approx(CONDUCTANCE * WIDTH**2, rel=ROUND_OFF, abs=0.0)


def curved(mesh, inner: float = 0.04, angle: float = 1.2):
    """The stack bent into a piece of a thick ring about the y axis: x becomes the angle and z the distance from the axis,
    so the interface is a piece of a cylinder of radius ``inner + LOWER`` that both meshes only approximate."""
    def bend(x: np.ndarray) -> np.ndarray:
        turn, r = angle * x[:, 0] / WIDTH, inner + x[:, 2]
        return np.column_stack([r * np.sin(turn), x[:, 1], r * np.cos(turn)])

    return reshaped(mesh, bend)


def test_which_side_is_called_a_makes_no_difference():
    """Both sides are cut along the other and the two results averaged. On a curved interface the two sides measure
    slightly different areas (here 1.8e-5 apart, relative), so one pass alone would depend on the order; the average does
    not: the matrix with the sides swapped is the same to the last bit here, and the heat changes sign only."""
    for mesh in (blocks(), curved(blocks())):
        ab = tc.find_interface(mesh, [face(1, Z1)], [face(2, Z0)])
        ba = tc.find_interface(mesh, [face(2, Z0)], [face(1, Z1)])
        assert abs(ab.G - ba.G).max() <= SWAP_RTOL * abs(ab.G).max()
        assert ab.area == pytest.approx(ba.area, rel=ROUND_OFF, abs=0.0)
        assert (ab.matched_a, ab.matched_b) == pytest.approx((ba.matched_b, ba.matched_a), rel=ROUND_OFF, abs=0.0)
        T = 300.0 + 40.0 * np.random.default_rng(1).random(mesh.n_nodes)
        heat = [tc.ThermalContact(0, "bonded", i, CONDUCTANCE, False).heat(T) for i in (ab, ba)]
        assert heat[0] == pytest.approx(-heat[1], rel=EXACT_HEAT, abs=0.0) and abs(heat[0]) > 1.0
    bent = tc.find_interface(curved(blocks()), [face(1, Z1)], [face(2, Z0)])
    assert 1e-7 < abs(bent.matched_a - bent.matched_b) / bent.area < 1e-4  # the two sides do differ, so the average is needed


def test_heat_that_leaves_one_side_enters_the_other():
    """For any temperatures the rows of the two sides sum to the same heat with opposite signs, and that is the heat the
    contact reports. Measured: they differ by 6e-16 of the heat (a random field, 374 W across)."""
    mesh = blocks()
    interface = tc.find_interface(mesh, [face(1, Z1)], [face(2, Z0)])
    joint = tc.ThermalContact(0, "bonded", interface, CONDUCTANCE, False)
    T = 300.0 + 40.0 * np.random.default_rng(0).random(mesh.n_nodes)
    T[nodes_of(mesh, 2)] -= 30.0
    rows = joint.K @ T
    out_of_a, into_b = rows[nodes_of(mesh, 1)].sum(), -rows[nodes_of(mesh, 2)].sum()
    assert out_of_a == pytest.approx(into_b, rel=ROUND_OFF, abs=0.0) and joint.heat(T) == pytest.approx(out_of_a, rel=ROUND_OFF, abs=0.0)
    assert out_of_a > 100.0


# ------------------------------------------------------------------ the patch test and two slabs in series
def test_a_uniform_flux_crosses_two_meshes_that_do_not_match_exactly():
    """The patch test. Two slabs in series with a contact conductance ``h``: the temperature is linear in each, jumps by
    ``q / h`` at the interface, and the far face is ``q (L1/k1 + 1/h + L2/k2)`` above the held one. The elements hold all
    of that, and cutting the triangles keeps it exact between meshes that do not match: the largest error at a node is
    3.9e-12 K of 342 K, the jump is 4 K to 1.4e-13, the resistance is right to 9e-14, and the 50 W that cross are reported
    to 1.5e-13."""
    mesh = blocks()
    system, T = through(mesh, [contact(face(1, Z1), face(2, Z0), conductance=CONDUCTANCE)])
    jump = FLUX / CONDUCTANCE
    assert np.abs(T - series(mesh, jump)).max() <= ROUND_OFF * T.max()
    joint, = system.contacts
    row = joint.record(T)
    assert not joint.perfect and row["basis"] == "given" and row["conductance"] == CONDUCTANCE
    assert row["temperature_b"] - row["temperature_a"] == pytest.approx(jump, rel=EXACT_HEAT, abs=0.0)
    top = mesh.face_nodes([face(2, Z1)])
    resistance = LOWER / K_LOWER + 1.0 / CONDUCTANCE + UPPER / K_UPPER
    assert (T[top] - T_FIXED) / FLUX == pytest.approx(resistance, rel=EXACT_HEAT, abs=0.0)
    balance = th.heat_balance(system, T)
    crossing, = balance.by_contact
    assert crossing["power"] == pytest.approx(-FLUX * WIDTH**2, rel=EXACT_HEAT, abs=0.0)  # from the lower block to the upper: the heat goes down
    assert balance.power_in == pytest.approx(FLUX * WIDTH**2, rel=EXACT_HEAT, abs=0.0) and balance.relative < EXACT_HEAT  # the contact is in none of the sums
    assert (row["matched_share_a"], row["matched_share_b"]) == pytest.approx((1.0, 1.0), rel=ROUND_OFF, abs=0.0)


def test_a_contact_that_can_part_conducts_where_the_faces_touch():
    """A frictionless contact with a conductance is the same term: the faces are taken as closed where they touch in the mesh."""
    mesh = blocks()
    _, bonded = through(mesh, [contact(face(1, Z1), face(2, Z0), conductance=CONDUCTANCE)])
    system, T = through(mesh, [{**contact(face(2, Z0), face(1, Z1), conductance=CONDUCTANCE), "kind": "frictionless"}])
    assert np.abs(T - bonded).max() <= ROUND_OFF * T.max() and system.contacts[0].kind == "frictionless"
    assert th.heat_balance(system, T).by_contact[0]["power"] == pytest.approx(FLUX * WIDTH**2, rel=EXACT_HEAT, abs=0.0)  # from the upper block now


def test_a_bonded_contact_is_perfect_contact_to_a_stated_jump():
    """A bonded contact with no conductance is held by ``PERFECT_CONTACT_FACTOR`` (250) times the conductance of one
    element of the side where that is smaller: ``k / depth``, with the depth of the elements normal to the interface.
    Under a uniform flux the temperatures stay linear, and the jump that is left is a 250th of the temperature
    difference across one element at the interface. Both are taken from the solved temperatures here: the upper block
    (k = 20, three elements over 30 mm) has 10 K across each element, and the jump is 0.04 K of a 38 K rise (the ratio
    is 250 to 9.8e-13; the linear fields hold to 1.7e-14 of the temperature)."""
    mesh = blocks()
    system, T = through(mesh, [contact(face(1, Z1), face(2, Z0))])
    joint, = system.contacts
    assert joint.perfect and joint.record(T)["basis"] == "perfect contact"
    z, upper = mesh.nodes[:, 2], np.isin(np.arange(mesh.n_nodes), nodes_of(mesh, 2))
    at_joint, one_up = upper & (np.abs(z - LOWER) < 1e-12), upper & (np.abs(z - (LOWER + UPPER / FINE[2])) < 1e-12)
    across_one_element = T[one_up].mean() - T[at_joint].mean()
    jump = T[at_joint].mean() - T[mesh.face_nodes([face(1, Z1)])].mean()
    assert across_one_element == pytest.approx(10.0, rel=EXACT_HEAT, abs=0.0)  # K: the flux times 10 mm over 20 W/(m K)
    assert jump == pytest.approx(across_one_element / tc.PERFECT_CONTACT_FACTOR, rel=EXACT_HEAT, abs=0.0)
    assert jump == pytest.approx(0.04, rel=EXACT_HEAT, abs=0.0)  # K
    assert np.abs(T - series(mesh, jump)).max() <= ROUND_OFF * T.max()
    assert tc.element_depth(mesh, mesh.face_tris([face(2, Z0)])) == pytest.approx(UPPER / FINE[2], rel=ROUND_OFF, abs=0.0)


def test_perfect_contact_is_set_by_the_side_whose_elements_conduct_less():
    """Which side sets the conductance is decided by ``k / depth``, not by the conductivity alone. Here the lower block
    conducts less (k = 20 against 50) but has thin elements, 2.5 mm deep, and the upper block is one element of 30 mm:
    one element of the upper block conducts less (1667 against 8000 W/(m^2 K)), so it sets the value. The jump is a
    250th of the 12 K across that one element, from the solved temperatures (to 1.2e-12); by the conductivity alone it
    would be 4.8 times smaller."""
    mesh = stack(WIDTH, (LOWER, UPPER), [(3, 3, 8), (4, 5, 1)])
    k_lower, k_upper = 20.0, 50.0
    system, T = through(mesh, [contact(face(1, Z1), face(2, Z0))], {1: material(k_lower), 2: material(k_upper)})
    top, bottom = T[mesh.face_nodes([face(2, Z1)])].mean(), T[mesh.face_nodes([face(2, Z0)])].mean()
    jump = bottom - T[mesh.face_nodes([face(1, Z1)])].mean()
    assert top - bottom == pytest.approx(FLUX * UPPER / k_upper, rel=EXACT_HEAT, abs=0.0)  # 12 K across the one element
    assert jump == pytest.approx((top - bottom) / tc.PERFECT_CONTACT_FACTOR, rel=EXACT_HEAT, abs=0.0)
    assert system.contacts[0].conductance == pytest.approx(tc.PERFECT_CONTACT_FACTOR * k_upper / UPPER, rel=ROUND_OFF, abs=0.0)


def test_a_bonded_contact_over_bodies_of_different_conductivity_is_held_pair_by_pair():
    """A copper block and a plastic block side by side, 10 mm apart, with an aluminium plate on both: one bonded contact
    names the tops of both blocks. One conductance for all of it, set by the plastic, would let the heat that goes
    through the copper jump as well (a rise of 21.2 K). The contact is held as two interfaces, each with the conductance
    of its own pair of bodies (4.2e6 and 4250 W/(m^2 K)), and the temperatures are those of two contacts written out
    one by one: the same to the last bit here, with a rise of 9.12 K. 49.94 of the 50 W cross to the copper."""
    copper, plastic, aluminium = material(385.0), material(0.17), material(167.0)
    mesh = join([box_mesh((0.02, WIDTH, LOWER), (2, 5, 2)), box_mesh((0.02, WIDTH, LOWER), (2, 5, 2), origin=(0.03, 0.0, 0.0)),
                 box_mesh((WIDTH, WIDTH, UPPER), (5, 5, 3), origin=(0.0, 0.0, LOWER))])
    materials = {1: copper, 2: plastic, 3: aluminium}
    conditions = [{"kind": "fixed_temperature", "faces": faces(face(1, Z0), face(2, Z0)), "temperature": T_FIXED},
                  {"kind": "heat_flux", "faces": faces(face(3, Z1)), "flux": FLUX}]

    def solved(contacts):
        system = th.assemble_thermal(mesh, study(conditions, contacts), materials)
        return system, th.solve_steady(system)

    both_tops = {"kind": "bonded", "faces_a": faces(face(1, Z1), face(2, Z1)), "faces_b": faces(face(3, Z0))}
    system, T = solved([both_tops])
    one_by_one, T_one_by_one = solved([contact(face(1, Z1), face(3, Z0)), contact(face(2, Z1), face(3, Z0))])
    assert [(c.index, c.pieces, c.interface.bodies_a, c.interface.bodies_b) for c in system.contacts] == [(0, 2, (1,), (3,)), (0, 2, (2,), (3,))]
    assert [c.conductance for c in system.contacts] == pytest.approx([c.conductance for c in one_by_one.contacts], rel=ROUND_OFF, abs=0.0)
    depth = LOWER / 2.0  # of the elements of the blocks; those of the plate are as deep
    assert [c.conductance for c in system.contacts] == pytest.approx(
        [tc.PERFECT_CONTACT_FACTOR * 167.0 / depth, tc.PERFECT_CONTACT_FACTOR * 0.17 / depth], rel=ROUND_OFF, abs=0.0)
    assert np.abs(T - T_one_by_one).max() <= ROUND_OFF * T.max()
    assert T.max() - T_FIXED == pytest.approx(9.12, abs=0.01)
    heats = [c.heat(T) for c in system.contacts]
    assert sum(heats) == pytest.approx(-FLUX * WIDTH**2, rel=EXACT_HEAT, abs=0.0) and heats[0] == pytest.approx(-49.94, abs=0.01)
    assert [(row["index"], row["faces_a"]) for row in th.heat_balance(system, T).by_contact] == [(0, [face(1, Z1)]), (0, [face(2, Z1)])]
    assert any("held as 2 interfaces, one per pair of bodies" in note for note in system.notes)
    first, second = tc.statements(system.contacts)
    assert "here from body 1 to body 3" in first.text and "here from body 2 to body 3" in second.text
    check = tc.contact_check(system.contacts, T)
    assert check.status == "pass" and "contacts[0] (body 1 to body 3): -49.94 W" in check.message
    # one conductance for the whole contact, that of the plastic: what the contact must not be
    alike, T_alike = solved([{**both_tops, "conductance": system.contacts[1].conductance}])
    assert T_alike.max() - T_FIXED > 2.0 * (T.max() - T_FIXED)  # measured 21.2 K against 9.12 K


#: What perfect contact costs: the largest nodal error with a bonded contact over that of one mesh that shares its
#: nodes, at one, two, three and four times the divisions of the two meshes of this file, by the conductivities of the
#: lower and of the upper block, W/(m K). Measured; a figure above ``PERFECT_ERROR_FACTOR`` is held as it is.
COST_REFINED = {
    (50.0, 50.0): (1.0675, 1.0059, 1.0099, 1.1587),
    (50.0, 20.0): (1.0058, 1.0137, 1.1199, 1.6686),
    (50.0, 5.0): (1.0134, 1.0233, 1.4138, 2.2825),
    (5.0, 50.0): (1.0080, 1.1005, 1.4720, 2.1431),
    (200.0, 0.5): (1.0174, 1.0284, 1.6251, 2.6773),
    (0.5, 200.0): (0.9998, 1.0939, 1.6222, 2.4668),
}
PAIRS = tuple(COST_REFINED)


def wave(x: np.ndarray, upper: np.ndarray | bool = False, ratio: float = 1.0) -> np.ndarray:
    """A temperature field that solves conduction in the two blocks with perfect contact and is no polynomial:
    ``cos(pi x / W)`` across, ``cosh`` and ``sinh`` of ``pi z / W`` along the stack. ``ratio`` is ``k_lower / k_upper``."""
    p = math.pi / WIDTH
    below = np.cosh(p * x[:, 2])
    above = np.cosh(p * LOWER) * np.cosh(p * (x[:, 2] - LOWER)) + ratio * np.sinh(p * LOWER) * np.sinh(p * (x[:, 2] - LOWER))
    return 300.0 + 10.0 * np.cos(p * x[:, 0]) * np.where(upper, above, below)


def wave_error(mesh, materials, joint_matrix=None, held=(face(1, Z0), face(2, Z1)), condition: bool = False,
               fast: bool = False) -> tuple[float, float]:
    """Largest nodal error (K) against ``wave`` with its values held on the two ends, and, when asked for, the condition
    number of the equations. Nodes that two bodies share lie on the joint, where the two halves of ``wave`` agree.
    ``fast`` solves by conjugate gradients with algebraic multigrid: the direct solve takes two minutes for one case at
    four times the divisions and this one 3 s, and the ratios of the two agree in all four decimals (24 cases)."""
    upper = np.isin(np.arange(mesh.n_nodes), nodes_of(mesh, 2))
    exact = wave(mesh.nodes, upper, materials[1].conductivity / materials[2].conductivity)
    K = th.assemble_conductivity(mesh, materials)
    if joint_matrix is not None:
        K = sp.csr_matrix(K + joint_matrix)
    fixed = mesh.face_nodes(list(held))
    free = np.setdiff1d(np.arange(mesh.n_nodes), fixed)
    T = exact.copy()
    reduced, rhs = sp.csc_matrix(K[free][:, free]), -K[free][:, fixed] @ exact[fixed]
    if fast:
        A = sp.csr_matrix(reduced)
        T[free], failed = spla.cg(A, rhs, x0=exact[free], rtol=FAST_SOLVE_RTOL, atol=0.0, maxiter=2000,
                                  M=pyamg.smoothed_aggregation_solver(A).aspreconditioner())
        assert not failed
    else:
        T[free] = spla.spsolve(reduced, rhs)
    return float(np.abs(T - exact).max()), float(np.linalg.cond(reduced.toarray())) if condition else math.nan


def one_mesh(divisions) -> object:
    """The whole stack as one mesh: the lower block is body 1 and the upper one body 2, and they share their nodes."""
    whole = box_mesh((WIDTH, WIDTH, LOWER + UPPER), divisions)
    above = whole.nodes[whole.tets[:, :4]].mean(axis=1)[:, 2] > LOWER
    return with_bodies(whole, np.where(above, 2, 1))


def test_what_perfect_contact_by_a_large_conductance_costs():
    """The price of holding a bonded contact by a large conductance and not by a constraint, on a field that is no
    polynomial, against one mesh of the whole stack in which the two bodies share their nodes (with the finer
    divisions across, and as many layers).

    * Accuracy, as the largest nodal error over that of the one mesh, for the six pairs of conductivities of ``PAIRS``
      on the two meshes of this file and on both at twice the divisions: 1.067 and 1.006 (50/50), 1.006 and 1.014
      (50/20), 1.013 and 1.023 (50/5), 1.008 and 1.100 (5/50), 1.017 and 1.028 (200/0.5), 1.000 and 1.094 (0.5/200),
      each held to its figure (``COST_REFINED``). On finer meshes it falls behind one mesh:
      ``test_perfect_contact_falls_behind_one_mesh_as_both_are_refined``.
    * The factor is a compromise, held from both sides: twice the value gives 1.35 for 50/50 on the coarser meshes (the
      two sides are then tied too stiffly for two meshes that do not match), and four tenths of it gives 1.76 for
      200/0.5 on the finer ones (the jump it leaves is then seen). At 4e5 times the value the error is 6.9 and 6.0 times
      that of one mesh for 50/50.
    * Conditioning: the condition number of the equations for 50/50 on the coarser meshes is 42 times that of one mesh.
    """
    for k_lower, k_upper in PAIRS:
        materials = {1: material(k_lower), 2: material(k_upper)}
        for refine in (1, 2):
            lower, upper = (tuple(refine * n for n in d) for d in (COARSE, FINE))
            mesh = blocks(lower, upper)
            interface = tc.find_interface(mesh, [face(1, Z1)], [face(2, Z0)])
            perfect = tc.perfect_conductance(mesh, materials, interface)
            equal, coarse = k_lower == k_upper, refine == 1
            alone, condition_alone = wave_error(one_mesh((upper[0], upper[1], lower[2] + upper[2])), materials, held=(Z0, Z1),
                                                condition=equal and coarse)
            joined, condition = wave_error(mesh, materials, perfect * interface.G, condition=equal and coarse)
            assert joined <= PERFECT_ERROR_FACTOR * alone, (k_lower, k_upper, refine, joined / alone)
            assert joined / alone == pytest.approx(COST_REFINED[k_lower, k_upper][refine - 1], rel=COST_RTOL, abs=0.0)
            if equal:
                stiff, _ = wave_error(mesh, materials, 4.0e5 * perfect * interface.G)
                assert stiff > 3.0 * alone, (refine, stiff / alone)
            if equal and coarse:
                twice, _ = wave_error(mesh, materials, 2.0 * perfect * interface.G)
                assert twice > PERFECT_ERROR_FACTOR * alone, twice / alone
                assert condition <= PERFECT_CONDITION_FACTOR * condition_alone, condition / condition_alone
                assert condition > 10.0 * condition_alone  # the cost is real: it is stated, not hidden
            if (k_lower, k_upper) == (200.0, 0.5) and not coarse:
                soft, _ = wave_error(mesh, materials, 0.4 * perfect * interface.G)
                assert soft > PERFECT_ERROR_FACTOR * alone, soft / alone


#: Order with which the error falls from three to four times the divisions, with a bonded contact, by pair; one mesh
#: has 2.91 to 2.92 for all six.
ORDER_JOINED = {(50.0, 50.0): 2.44, (50.0, 20.0): 1.53, (50.0, 5.0): 1.26, (5.0, 50.0): 1.60, (200.0, 0.5): 1.19, (0.5, 200.0): 1.45}
ORDER_ALONE = 2.915
ORDER_ATOL = 0.01  # the figures above are rounded to two decimals; one mesh was measured at 2.909 to 2.923


@pytest.mark.slow
def test_perfect_contact_falls_behind_one_mesh_as_both_are_refined():
    """Perfect contact by a large conductance does not converge like one mesh. The jump it leaves falls with the element
    size, and the error of one mesh with nearly its cube (order 2.91 to 2.92), so as both are refined the bonded contact
    falls behind. Measured as the largest nodal error over that of one mesh, at three and at four times the divisions:
    1.010 and 1.159 (50/50), 1.120 and 1.669 (50/20), 1.414 and 2.283 (50/5), 1.472 and 2.143 (5/50), 1.625 and 2.677
    (200/0.5), 1.622 and 2.467 (0.5/200). Four of the six pairs are above 1.25 at three times and five at four times:
    these are misses of that limit, held here as they are. The error itself still falls at every step (for 200/0.5:
    86.3, 11.9, 5.84 and 4.15 K), from three to four times with an order of 1.19 to 2.44.

    Takes 34 s: the 48 solves are by conjugate gradients with multigrid (``wave_error``)."""
    above = {3: 0, 4: 0}
    for (k_lower, k_upper), measured in COST_REFINED.items():
        materials = {1: material(k_lower), 2: material(k_upper)}
        joined, alone = [], []
        for refine in (1, 2, 3, 4):
            lower, upper = (tuple(refine * n for n in d) for d in (COARSE, FINE))
            mesh = blocks(lower, upper)
            interface = tc.find_interface(mesh, [face(1, Z1)], [face(2, Z0)])
            perfect = tc.perfect_conductance(mesh, materials, interface)
            alone.append(wave_error(one_mesh((upper[0], upper[1], lower[2] + upper[2])), materials, held=(Z0, Z1), fast=True)[0])
            joined.append(wave_error(mesh, materials, perfect * interface.G, fast=True)[0])
            assert joined[-1] / alone[-1] == pytest.approx(measured[refine - 1], rel=COST_RTOL, abs=0.0), (k_lower, k_upper, refine)
            if refine in above:
                above[refine] += joined[-1] > PERFECT_ERROR_FACTOR * alone[-1]
        assert all(finer < coarser for coarser, finer in zip(joined, joined[1:], strict=False))  # it still converges
        order_joined, order_alone = (math.log(e[2] / e[3]) / math.log(4.0 / 3.0) for e in (joined, alone))
        assert order_alone == pytest.approx(ORDER_ALONE, abs=ORDER_ATOL), (k_lower, k_upper, order_alone)
        assert order_joined == pytest.approx(ORDER_JOINED[k_lower, k_upper], abs=ORDER_ATOL), (k_lower, k_upper, order_joined)
    assert above == {3: 4, 4: 5}


#: Layers of the lower and of the upper block for elements that get flatter at the joint.
FLAT_LAYERS = ((2, 3), (4, 6), (8, 12), (16, 24))
#: Flat elements at a perfect contact, two blocks of 50 W/(m K), by the divisions across of the lower and of the upper
#: block: for each of ``FLAT_LAYERS`` the flatness (``perfect_basis``; here the width of the coarser triangles over the
#: depth of the elements), the largest nodal error over that of one mesh, and that error in K. Measured.
FLAT_EQUAL = {
    ((3, 3), (4, 5)): ((5 / 3, 1.0675, 0.4888), (10 / 3, 2.1058, 0.5716), (20 / 3, 3.8021, 0.7918), (40 / 3, 6.4429, 1.2856)),
    ((2, 2), (3, 3)): ((2.5, 2.3773, 2.2243), (5.0, 5.6326, 3.1826), (10.0, 8.2166, 4.0646), (20.0, 10.2314, 4.7675)),
}
#: Pairs of conductivities for the figures that the warning of flat elements gives.
FLAT_PAIRS = ((50.0, 50.0), (50.0, 35.0), (50.0, 25.0), (50.0, 12.0), (50.0, 5.0), (25.0, 50.0), (12.0, 50.0), (5.0, 50.0),
              (200.0, 0.5), (0.5, 200.0))
#: The least and the largest error over that of one mesh, by flatness from .. to: ``FLAT_PAIRS`` on the two pairs of
#: meshes of ``FLAT_EQUAL`` with 2 and 3 layers and with 8 and 12. Measured; these are the figures of the warning.
FLAT_BANDS = {(0.0, 1.25): (0.9904, 1.3863), (1.6, 1.75): (0.9998, 1.8347), (2.4, 2.5): (1.5513, 2.5777), (10.0, 10.0): (2.8597, 9.2810)}


def flat_case(across, layers, k_lower: float, k_upper: float) -> tuple[float, float, float]:
    """Flatness, error over that of one mesh, and the error in K, with ``layers`` of elements in the two blocks."""
    lower, upper = (*across[0], layers[0]), (*across[1], layers[1])
    materials = {1: material(k_lower), 2: material(k_upper)}
    mesh = blocks(lower, upper)
    interface = tc.find_interface(mesh, [face(1, Z1)], [face(2, Z0)])
    perfect, _, flat = tc.perfect_basis(mesh, materials, interface)
    alone, _ = wave_error(one_mesh((upper[0], upper[1], lower[2] + upper[2])), materials, held=(Z0, Z1), fast=True)
    joined, _ = wave_error(mesh, materials, perfect * interface.G, fast=True)
    return flat, joined / alone, joined


def test_flat_elements_at_a_perfect_contact_tie_two_meshes_too_stiffly():
    """The conductance that stands for perfect contact is set by the depth of the elements at the joint, so elements
    that are flatter than wide are tied more stiffly than two meshes that do not match can follow. With two blocks of
    one material and more and more layers, the error is 1.07, 2.1, 3.8 and 6.4 times that of one mesh at 1.7, 3.3, 6.7
    and 13 times as wide as deep, and it grows as layers are added (0.49, 0.57, 0.79, 1.29 K) where that of one mesh
    falls; coarser across (2 by 2 on 3 by 3) it is 2.4, 5.6, 8.2 and 10.2 times at 2.5, 5, 10 and 20. What counts is
    the side with the wider triangles: over ten pairs of conductivities the error stays within 0.99 to 1.39 times that
    of one mesh up to a flatness of 1.25, and is 1.55 to 2.58 times at 2.5 and 2.86 to 9.28 times at 10. These are
    held as measured: nothing is cured here. The check on the contacts warns above ``FLAT_ELEMENTS_WARN`` (2), and the
    statement of the contact says it; a contact with a conductance of its own is not touched by this."""
    for across, measured in FLAT_EQUAL.items():
        errors = []
        for layers, (flatness, ratio, error) in zip(FLAT_LAYERS, measured, strict=True):
            flat, found, kelvin = flat_case(across, layers, 50.0, 50.0)
            assert flat == pytest.approx(flatness, rel=ROUND_OFF, abs=0.0)
            assert found == pytest.approx(ratio, rel=COST_RTOL, abs=0.0), (across, layers)
            assert kelvin == pytest.approx(error, rel=COST_RTOL, abs=0.0), (across, layers)
            errors.append(kelvin)
        assert all(more > fewer for fewer, more in zip(errors, errors[1:], strict=False))  # more layers, a larger error
    seen = {band: [] for band in FLAT_BANDS}
    for across in FLAT_EQUAL:
        for layers in (FLAT_LAYERS[0], FLAT_LAYERS[2]):
            for k_lower, k_upper in FLAT_PAIRS:
                flat, found, _ = flat_case(across, layers, k_lower, k_upper)
                for low, high in FLAT_BANDS:
                    if low * (1.0 - ROUND_OFF) <= flat <= high * (1.0 + ROUND_OFF):
                        seen[low, high].append(found)
    assert [len(found) for found in seen.values()] == [13, 7, 6, 5]
    for band, found in seen.items():
        assert (min(found), max(found)) == pytest.approx(FLAT_BANDS[band], rel=COST_RTOL, abs=0.0), band

    equal = {1: material(50.0), 2: material(50.0)}
    joint = contact(face(1, Z1), face(2, Z0))
    system, T = through(blocks((3, 3, 2), (4, 5, 3)), [joint], equal)  # 1.67 times as wide as deep
    assert system.contacts[0].record(T)["flatness"] == pytest.approx(5 / 3, rel=ROUND_OFF, abs=0.0)
    assert tc.contact_check(system.contacts, T).status == "pass" and "flat" not in tc.statement(system.contacts[0])
    flat_mesh = blocks((3, 3, 4), (4, 5, 6))  # 3.33 times
    system, T = through(flat_mesh, [joint], equal)
    words = ("The elements at contacts[0] are flat for perfect contact: its conductance, which is set by the depth of the elements, "
             "is 3.33 times what the width of the triangles of the coarser side would give")
    figures = "1.6 to 2.6 times its error at 2.5 and 2.9 to 9.3 times at 10, where up to 1.25 gave no more than 1.4 times"
    check = tc.contact_check(system.contacts, T)
    assert check.status == "warn" and words in check.message and figures in check.message
    assert "Give the contact a conductance, mesh the bodies with shared nodes, or use elements about as deep as wide" in check.message
    assert words in tc.statement(system.contacts[0]) and system.contacts[0].record(T)["flatness"] == pytest.approx(10 / 3, rel=ROUND_OFF, abs=0.0)
    system, T = through(flat_mesh, [{**joint, "conductance": CONDUCTANCE}], equal)
    assert tc.contact_check(system.contacts, T).status == "pass" and "flatness" not in system.contacts[0].record(T)


# ------------------------------------------------------------------ elements of unlike depth at a perfect contact
SHEET = 0.0005  # m: a sheet with one element through, beside a block with elements of 10 mm
K_SOFT, K_PLATE = 3.0, 167.0  # W/(m K)


def sheet_beside_a_block():
    """A block (body 1) and a sheet 0.5 mm thick (body 2) side by side, 10 mm apart, their tops level, and a plate
    (body 3) on both: the mesh, and its temperatures for a list of contacts and the materials of the bodies."""
    mesh = join([box_mesh((0.02, WIDTH, LOWER), (2, 5, 2)), box_mesh((0.02, WIDTH, SHEET), (2, 5, 1), origin=(0.03, 0.0, LOWER - SHEET)),
                 box_mesh((WIDTH, WIDTH, UPPER), (5, 5, 3), origin=(0.0, 0.0, LOWER))])
    conditions = [{"kind": "fixed_temperature", "faces": faces(face(1, Z0), face(2, Z0)), "temperature": T_FIXED},
                  {"kind": "heat_flux", "faces": faces(face(3, Z1)), "flux": FLUX}]

    def solved(contacts, materials, of=mesh):
        system = th.assemble_thermal(of, study(conditions, contacts), materials)
        return system, th.solve_steady(system)

    return mesh, solved


def at_the_sheet(mesh, T) -> float:
    """The temperature difference across the sheet's one element over the jump on top of it, both as means over the
    area where the sheet and the plate touch."""
    joint = tc.find_interface(mesh, [face(2, Z1)], [face(3, Z0)])
    sheet, plate = float(joint.side_a @ T) / joint.area, float(joint.side_b @ T) / joint.area
    return (sheet - T_FIXED) / (plate - sheet)


def test_bodies_of_one_side_with_elements_of_unlike_depth_get_a_conductance_each():
    """One bonded contact names the tops of a block and of a thin sheet of the same material. One conductance for both
    would be set by the mean depth of their elements (5.25 mm; the sheet's one element is 0.5 mm), and the jump on the
    sheet would be a 23.8th of the difference across it, not the 250th that is stated: 142,857 W/(m^2 K), a rise of
    14.97 K. The contact is held as two interfaces, one per pair of bodies (75,000 and 1,500,000 W/(m^2 K)), the
    temperatures are those of two contacts written out one by one to the last bit, the jump on the sheet is a 250th
    (to 1.7e-12) and the rise is 14.68 K. The sheet's elements are 20 times as wide as deep, which the check warns of."""
    mesh, solved = sheet_beside_a_block()
    materials = {1: material(K_SOFT), 2: material(K_SOFT), 3: material(K_PLATE)}
    both_tops = {"kind": "bonded", "faces_a": faces(face(1, Z1), face(2, Z1)), "faces_b": faces(face(3, Z0))}
    system, T = solved([both_tops], materials)
    one_by_one, T_one_by_one = solved([contact(face(1, Z1), face(3, Z0)), contact(face(2, Z1), face(3, Z0))], materials)
    assert [(c.index, c.pieces, c.interface.bodies_a, c.interface.bodies_b) for c in system.contacts] == [(0, 2, (1,), (3,)), (0, 2, (2,), (3,))]
    assert [c.conductance for c in system.contacts] == pytest.approx(
        [tc.PERFECT_CONTACT_FACTOR * K_SOFT / (LOWER / 2.0), tc.PERFECT_CONTACT_FACTOR * K_SOFT / SHEET], rel=ROUND_OFF, abs=0.0)
    assert np.abs(T - T_one_by_one).max() <= ROUND_OFF * T.max()  # measured 0
    assert at_the_sheet(mesh, T) == pytest.approx(tc.PERFECT_CONTACT_FACTOR, rel=EXACT_HEAT, abs=0.0)  # measured to 1.7e-12
    assert T.max() - T_FIXED == pytest.approx(14.68, abs=0.01)
    assert any("differ in conductivity or in the depth of their elements at the faces: it is held as 2 interfaces" in note
               for note in system.notes)
    assert "here from body 2 to body 3 (the contact joins bodies that differ in conductivity or in the depth of their elements" in (
        tc.statement(system.contacts[1]))
    assert [c.record(T)["jump_share"] for c in system.contacts] == pytest.approx([1.0 / tc.PERFECT_CONTACT_FACTOR] * 2, rel=ROUND_OFF, abs=0.0)
    check = tc.contact_check(system.contacts, T)
    assert check.status == "warn" and "The elements at contacts[0] (body 2 to body 3) are flat for perfect contact" in check.message
    assert system.contacts[1].record(T)["flatness"] == pytest.approx(0.01 / SHEET, rel=ROUND_OFF, abs=0.0)
    # one conductance for the whole contact, from the mean depth: what the contact must not be
    mean_depth = tc.element_depth(mesh, mesh.face_tris([face(1, Z1), face(2, Z1)]))
    assert mean_depth == pytest.approx((LOWER / 2.0 + SHEET) / 2.0, rel=ROUND_OFF, abs=0.0)
    alike, T_alike = solved([{**both_tops, "conductance": tc.PERFECT_CONTACT_FACTOR * K_SOFT / mean_depth}], materials)
    assert at_the_sheet(mesh, T_alike) == pytest.approx(23.81, abs=0.01) and T_alike.max() - T_FIXED == pytest.approx(14.97, abs=0.01)


def test_the_statement_names_the_shallowest_element_where_one_body_has_elements_of_unlike_depth():
    """Within one body there is one conductance, set by the mean depth of its elements at the interface. The block and
    the sheet of the test above as ONE body: the conductance is 142,857 W/(m^2 K), and the jump on the sheet is a 23.8th
    of the difference across it (250 over the 10.5 times that its element is shallower than the mean, to 8e-14). The
    statement and the record say so; where all elements are as deep they say a 250th and no more."""
    mesh, solved = sheet_beside_a_block()
    as_one = with_bodies(mesh, np.where(mesh.tet_body == 3, 2, 1))
    system, T = solved([{"kind": "bonded", "faces_a": faces(face(1, Z1), face(2, Z1)), "faces_b": faces(face(3, Z0))}],
                       {1: material(K_SOFT), 2: material(K_PLATE)}, as_one)
    joint, = system.contacts
    shallower = (LOWER / 2.0 + SHEET) / 2.0 / SHEET  # 10.5
    assert joint.pieces == 1 and joint.conductance == pytest.approx(tc.PERFECT_CONTACT_FACTOR * K_SOFT * 2.0 / (LOWER / 2.0 + SHEET), rel=ROUND_OFF, abs=0.0)
    assert joint.shallowest == pytest.approx(shallower, rel=ROUND_OFF, abs=0.0)
    assert at_the_sheet(as_one, T) == pytest.approx(tc.PERFECT_CONTACT_FACTOR / shallower, rel=EXACT_HEAT, abs=0.0)  # measured to 8e-14
    assert joint.record(T)["jump_share"] == pytest.approx(shallower / tc.PERFECT_CONTACT_FACTOR, rel=ROUND_OFF, abs=0.0)
    text = tc.statement(joint)
    assert "a temperature jump of a 250th of the difference across one such element is left. That depth is the mean over the interface: " \
           "the shallowest element there is 10.5 times less deep, and across it the jump is a 23.8th of the difference." in text
    even, _ = through(blocks(), [contact(face(1, Z1), face(2, Z0))])
    assert "That depth is the mean" not in tc.statement(even.contacts[0]) and even.contacts[0].shallowest == pytest.approx(1.0, rel=ROUND_OFF, abs=0.0)
    assert even.contacts[0].record(th.solve_steady(even))["jump_share"] == pytest.approx(1.0 / tc.PERFECT_CONTACT_FACTOR, rel=ROUND_OFF, abs=0.0)


# ------------------------------------------------------------------ a curved interface
RING_INNER, RING_ANGLE = 0.04, 1.2  # m, rad


def ring_heat(refine: int) -> tuple[float, float]:
    """Relative errors of a ring made of two rings meshed apart: of the area where they touch, and of the heat that flows
    from the inner wall to the outer one through a contact conductance, against conduction in a thick tube."""
    lower, upper = (tuple(refine * n for n in d) for d in (COARSE, FINE))
    mesh = curved(blocks(lower, upper), RING_INNER, RING_ANGLE)
    r0, r1, r2 = RING_INNER, RING_INNER + LOWER, RING_INNER + LOWER + UPPER
    hot, cold = 350.0, 300.0
    spec = study([{"kind": "fixed_temperature", "faces": faces(face(1, Z0)), "temperature": hot},
                  {"kind": "fixed_temperature", "faces": faces(face(2, Z1)), "temperature": cold}],
                 [contact(face(1, Z1), face(2, Z0), conductance=CONDUCTANCE)])
    system = th.assemble_thermal(mesh, spec, MATERIALS)
    T = th.solve_steady(system)
    span = RING_ANGLE * WIDTH  # angle times the length along the axis
    resistance = math.log(r1 / r0) / (K_LOWER * span) + 1.0 / (CONDUCTANCE * r1 * span) + math.log(r2 / r1) / (K_UPPER * span)
    heat = system.contacts[0].heat(T)
    return abs(system.contacts[0].interface.area / (r1 * span) - 1.0), abs(heat * resistance / (hot - cold) - 1.0)


def test_a_curved_interface_converges_with_the_mesh():
    """On a piece of a cylinder the two meshes are two different approximations of the same surface, so nothing is exact
    any more. The area that conducts is off by 1.7e-5 and then 1.1e-6 (order 4.0); the heat through two rings with a
    contact conductance between them, against the closed form of a thick tube, by 3.4e-5 and then 2.3e-6 (order 3.9).
    The limits are twice what was measured for the area, and 1.5 and 1.7 times for the heat."""
    coarse, fine = ring_heat(1), ring_heat(2)
    assert coarse[0] < 3.5e-5 and fine[0] < 2.2e-6 and math.log2(coarse[0] / fine[0]) > 3.0
    assert coarse[1] < 5e-5 and fine[1] < 4e-6 and math.log2(coarse[1] / fine[1]) > 3.0


# ------------------------------------------------------------------ in time
def two_lumps(n_steps: int, duration: float = 200.0) -> tuple[float, float, float]:
    """Two blocks at 350 K and 300 K, insulated outside, that exchange heat through a contact conductance.

    Their conductivity is so high that each stays at one temperature (Biot number 3.8e-4), so they are two lumps:
    the difference decays as ``exp(-t / tau)`` with ``tau = C1 C2 / ((C1 + C2) h A)``, and in backward-Euler steps as
    ``(1 + dt / tau)^-n``. Returns the mean difference at the end, and those two closed forms.
    """
    conducting = {1: material(4.0e4, rho=2700.0, c=900.0), 2: material(4.0e4, rho=8000.0, c=500.0)}
    mesh = blocks((2, 2, 1), (3, 3, 2))
    conductance = 500.0
    spec = study([], [contact(face(1, Z1), face(2, Z0), conductance=conductance)])
    system = th.assemble_thermal(mesh, spec, conducting)
    capacity = th.assemble_capacity(mesh, conducting)
    start = np.full(mesh.n_nodes, 350.0)
    start[nodes_of(mesh, 2)] = 300.0
    run = th.solve_transient(system, capacity, initial=start, duration=duration, dt=duration / n_steps)
    heat = [float(capacity[nodes_of(mesh, b)].sum()) for b in (1, 2)]  # J/K of each block
    T = run.temperatures[-1]
    mean = [float((capacity[nodes_of(mesh, b)] @ T).sum()) / heat[k] for k, b in enumerate((1, 2))]
    tau = heat[0] * heat[1] / ((heat[0] + heat[1]) * conductance * WIDTH**2)
    dt = duration / n_steps
    assert heat[0] * mean[0] + heat[1] * mean[1] == pytest.approx(heat[0] * 350.0 + heat[1] * 300.0, rel=ENERGY_RTOL, abs=0.0)  # no heat is lost
    return mean[0] - mean[1], 50.0 * (1.0 + dt / tau) ** -n_steps, 50.0 * math.exp(-duration / tau)


def test_two_bodies_exchange_heat_in_time_as_two_lumps_do():
    """Against the backward-Euler closed form the difference left after 200 s (2.9 time constants of 69.2 s) is right to
    5.8e-4: that is the Biot number, the blocks not being quite uniform. Against the exponential the error halves with the
    time step (0.0117, 0.0059, 0.0029 of the start difference for 20, 40 and 80 steps: orders 1.00 and 0.99), as backward
    Euler must."""
    errors = []
    for n_steps in (20, 40, 80):
        found, stepped, exact = two_lumps(n_steps)
        assert found == pytest.approx(stepped, rel=LUMPED_RTOL, abs=0.0)
        errors.append(abs(found - exact) / 50.0)
    orders = [math.log2(a / b) for a, b in zip(errors, errors[1:], strict=False)]
    assert all(STEP_ORDER[0] < order < STEP_ORDER[1] for order in orders), orders
    assert errors[-1] < 0.004


# ------------------------------------------------------------------ what is refused, and what needs nothing
def test_a_contact_that_cannot_be_honoured_is_refused_by_name():
    mesh = blocks()
    held = [{"kind": "fixed_temperature", "faces": faces(face(1, Z0)), "temperature": T_FIXED}]
    cases = [
        ({**contact(face(1, Z1), face(2, Z0)), "kind": "frictionless"}, "contact_conductance_missing", "frictionless and gives no conductance"),
        ({**contact(face(1, Z1), face(2, Z0)), "kind": "frictional", "friction": 0.3}, "contact_conductance_missing", "frictional"),
        (contact(face(1, Z1), face(2, Z1)), "contact_faces_apart", "do not lie against each other"),  # top of one, top of the other
        (contact(face(1, X1), face(2, X1)), "contact_faces_apart", "do not lie against each other"),  # side by side, not face to face
        (contact(face(1, Z1), face(1, X1), conductance=CONDUCTANCE), "contact_on_shared_nodes", "share 7 of 35 nodes"),  # one mesh there
        # faces that share nodes and can part, with no conductance: the shared nodes are what is wrong, and are said first
        ({**contact(face(1, Z1), face(1, X1)), "kind": "frictionless"}, "contact_on_shared_nodes", "is frictionless, and its two sides share 7"),
    ]
    for joint, code, words in cases:
        with pytest.raises(InputError, match=words) as e:
            th.assemble_thermal(mesh, study(held, [joint]), MATERIALS)
        assert e.value.code == code and "contacts[0]" in e.value.hint and "contact 0" in e.value.message
        assert tc.refusal(study(held, [joint]), mesh) is None or tc.refusal(study(held, [joint]), mesh)[0] == code
    # judged without the mesh, only what the study itself shows is refused
    assert tc.refusal(study(held, [cases[0][0]]))[0] == "contact_conductance_missing"
    assert tc.refusal(study(held, [cases[2][0]])) is None and tc.refusal(study(held, [cases[4][0]])) is None
    assert tc.refusal(study(held, [cases[5][0]]))[0] == "contact_conductance_missing"  # all that the study alone shows
    # the way out of shared nodes is said for what the contact says: no step that is refused next, none already taken
    own_nodes, one_piece = "mesh the bodies with mesh.conformal_interfaces false, so that each side has its own nodes", "conduct as one piece"
    on_an_edge = contact(face(1, Z1), face(1, X1))
    hints = [tc.refusal(study(held, [joint]), mesh)[2] for joint in (
        {**on_an_edge, "conductance": CONDUCTANCE}, {**on_an_edge, "conductance": CONDUCTANCE, "kind": "frictionless"},
        {**on_an_edge, "kind": "frictionless"})]
    assert hints[0] == f"contacts[0]: {own_nodes}, or leave the conductance out: bodies that share their nodes {one_piece}"
    assert hints[1] == f"contacts[0]: {own_nodes}, or leave the conductance out and make the contact bonded: bodies that share their nodes {one_piece}"
    assert hints[2] == (f"contacts[0]: make the contact bonded: bodies that share their nodes {one_piece}. Or {own_nodes}, and give the "
                        "contact a conductance, which a contact that can part needs")
    # and with the mesh the faces are looked at only when asked
    apart = study(held, [cases[2][0]]).contacts[0]
    assert tc.contact_refusal(apart, mesh) is None and tc.contact_refusal(apart, mesh, touching=True)[0] == "contact_faces_apart"


def test_a_bonded_contact_on_shared_nodes_adds_nothing():
    """Faces that share all their nodes are one mesh: the system is the one without the contact, and a note says so."""
    mesh = box_mesh((WIDTH, WIDTH, LOWER), COARSE)
    conditions = [{"kind": "fixed_temperature", "faces": faces(Z0), "temperature": T_FIXED}, {"kind": "heat_flux", "faces": faces(Z1), "flux": FLUX}]
    plain = th.assemble_thermal(mesh, study(conditions, []), {1: material(K_LOWER)})
    bonded = th.assemble_thermal(mesh, study(conditions, [contact(X1, X1)]), {1: material(K_LOWER)})
    assert not bonded.contacts and abs(bonded.K - plain.K).max() == 0.0
    assert any("share their nodes" in note for note in bonded.notes)


def test_a_body_held_only_through_a_contact_is_not_floating():
    """Without the contact the upper block has a flux and nothing that fixes its level; the contact ties it to the lower one."""
    mesh = blocks()
    conditions = [{"kind": "fixed_temperature", "faces": faces(face(1, Z0)), "temperature": T_FIXED},
                  {"kind": "heat_flux", "faces": faces(face(2, Z1)), "flux": FLUX}]
    assert th.assemble_thermal(mesh, study(conditions, []), MATERIALS).floating_bodies == [2]
    joined = th.assemble_thermal(mesh, study(conditions, [contact(face(1, Z1), face(2, Z0))]), MATERIALS)
    assert joined.floating_bodies == [] and joined.contact_links().shape[1] == 2


def test_the_statement_says_what_was_assumed():
    mesh = blocks()
    system, T = through(mesh, [contact(face(1, Z1), face(2, Z0)), ])
    perfect, = tc.statements(system.contacts)
    assert perfect.source == "engine" and perfect.topic == "contact"
    assert "perfect thermal contact" in perfect.text and "250 times" in perfect.text and "100 % of the first" in perfect.text
    assert "a temperature jump of a 250th of the difference across one such element is left" in perfect.text
    assert "within 60 degrees of opposed and are closer than 0.1 of an element size, measured along the normal" in perfect.text
    system, T = through(mesh, [{**contact(face(1, Z1), face(2, Z0), conductance=CONDUCTANCE), "kind": "frictionless"}])
    given, = tc.statements(system.contacts)
    assert given.source == "owner" and "5000 W/(m^2 K)" in given.text and "taken as closed" in given.text and "25 cm^2" in given.text
    check = tc.contact_check(system.contacts, T)
    assert check.status == "pass" and check.name == tc.CHECK_CONTACT and "-50 W" in check.message
    assert check.details["contacts"][0]["heat"] == pytest.approx(-FLUX * WIDTH**2, rel=EXACT_HEAT, abs=0.0)


def test_parts_that_share_no_nodes_are_found_and_what_joins_them_is_said():
    """Three blocks stacked, each with its own mesh. With no contact each is on its own and both joints are named; one
    contact leaves two groups and one joint; two contacts leave nothing to warn of. One mesh has no such check. The
    warning is for faces that lie against each other with no contact. Parts that touch nothing are stated: with no
    warning in a thermal study, where each has its own conditions, and with one in a cooling study, where nothing else
    tells a part that stands alone. A cavity between the parts is another check, with its own name."""
    mesh = stack(WIDTH, (LOWER, UPPER, 0.01), [COARSE, FINE, (2, 2, 1)])
    groups, part = tc.separate_groups(mesh)
    assert groups == [[1], [2], [3]] and np.array_equal(part + 1, mesh.tet_body)
    one_block = box_mesh((WIDTH, WIDTH, LOWER), COARSE)
    assert tc.separate_groups(one_block)[0] == [[1]] and tc.parts_check(one_block, []) is None

    lower = contact(face(1, Z1), face(2, Z0))
    upper = contact(face(2, Z1), face(3, Z0), conductance=800.0)

    def found(*contacts):
        return tc.parts_check(mesh, tc.assemble_contacts(mesh, study([], list(contacts)), {**MATERIALS, 3: MATERIALS[1]})[0])

    alone = found()
    assert alone.status == "warn" and alone.details["groups_without_heat_exchange"] == 3
    assert [row["faces"] for row in alone.details["touching_without_contact"]] == [[face(1, Z1), face(2, Z0)], [face(2, Z1), face(3, Z0)]]
    for row in alone.details["touching_without_contact"]:
        assert row["area"] == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0)
    assert "They are 3 parts that exchange no heat with each other" in alone.message and "not cooled" not in alone.message
    one = found(lower)
    assert one.status == "warn" and one.details["groups_without_heat_exchange"] == 2
    assert [row["faces"] for row in one.details["touching_without_contact"]] == [[face(2, Z1), face(3, Z0)]]
    assert "through 1 contact of the study" in one.message and "They form 2 groups" in one.message
    both = found(lower, upper)
    assert both.status == "pass" and both.details == {"bodies": [[1], [2], [3]], "groups_without_heat_exchange": 1, "gap_limit_share": 0.1,
                                                      "touching_without_contact": []}
    rule = ("Faces count as lying against each other where they face each other within 60 degrees of opposed and are closer than 0.1 of "
            "an element size, measured along the normal.")
    assert both.message == f"The mesh is in 3 parts that share no nodes. Heat passes between them through 2 contacts of the study. {rule}"
    assert alone.message.endswith(rule) and one.message.endswith(rule)
    cooled = tc.parts_check(mesh, [], cooled=True)  # the cooling study's wording
    assert "each is cooled on its own" in cooled.message and "and they are not cooled there" in cooled.message
    assert cooled.message.endswith(rule) and tc.CAVITY_NOT_FOUND not in cooled.message

    # parts that touch nothing: the upper block 10 mm above the lower one, each with its own conditions
    apart = join([box_mesh((WIDTH, WIDTH, LOWER), COARSE), box_mesh((WIDTH, WIDTH, UPPER), FINE, origin=(0.0, 0.0, LOWER + 0.01))])
    said = "They are 2 parts that exchange no heat with each other: each has its temperatures from its own conditions alone."
    alone = tc.parts_check(apart, [])
    assert alone.status == "pass" and said in alone.message and alone.details["groups_without_heat_exchange"] == 2
    assert "No faces of different parts were found to lie against each other." in alone.message
    in_a_fluid = tc.parts_check(apart, [], cooled=True)
    assert in_a_fluid.status == "warn" and "each is cooled on its own" in in_a_fluid.message
    # before a run the same check is made from the faces alone, in the same words
    _, touching, gaps = tc.touching_shares(mesh, part[mesh.tri_tet])
    joints = {"none": [], "one": [([face(1, Z1)], [face(2, Z0)])], "both": [([face(1, Z1)], [face(2, Z0)]), ([face(3, Z0)], [face(2, Z1)])]}
    for name, after in (("none", found()), ("one", one), ("both", both)):
        before = tc.parts_before_a_run(mesh, joints[name], groups=groups, touching=touching, gaps=gaps)
        assert (before.status, before.message, before.details) == (after.status, after.message, after.details)
    # a contact that names a face which lies against nothing joins nothing
    idle = tc.parts_before_a_run(mesh, [([face(1, Z1)], [face(2, Z0)]), ([face(1, Z0)], [face(3, Z1)])], groups=groups, touching=touching)
    assert idle.details["groups_without_heat_exchange"] == 2
    # the cavity: its own check, whenever parts lie against each other
    cavity = tc.cavity_check(touching)
    assert cavity.name == tc.CHECK_CAVITY == "cavity_between_parts" and cavity.status == "warn"
    assert "lie against each other in 2 places (50 cm^2 in all)" in cavity.message and tc.CAVITY_NOT_FOUND in cavity.message
    assert [row["faces"] for row in cavity.details["touching"]] == [[face(1, Z1), face(2, Z0)], [face(2, Z1), face(3, Z0)]]
    assert tc.cavity_check({}) is None


def test_three_slabs_meshed_apart_are_three_slabs_in_series():
    """The same three blocks solved, with a conductance at each joint: under a uniform flux the top face is
    ``q (L1/k1 + 1/h1 + L2/k2 + 1/h2 + L3/k3)`` = 71 K above the held bottom (to 2.8e-14), and all of the 50 W cross
    each joint (to 8.4e-14). The second contact names the upper block first, so its heat has the other sign."""
    heights, conductances = (LOWER, UPPER, 0.01), (5000.0, 800.0)
    mesh = stack(WIDTH, heights, [COARSE, FINE, (2, 2, 1)])
    spec = study([{"kind": "fixed_temperature", "faces": faces(face(1, Z0)), "temperature": T_FIXED},
                  {"kind": "heat_flux", "faces": faces(face(3, Z1)), "flux": FLUX}],
                 [contact(face(1, Z1), face(2, Z0), conductance=conductances[0]), contact(face(3, Z0), face(2, Z1), conductance=conductances[1])])
    system = th.assemble_thermal(mesh, spec, {**MATERIALS, 3: MATERIALS[1]})
    T = th.solve_steady(system)
    rise = FLUX * (LOWER / K_LOWER + 1.0 / conductances[0] + UPPER / K_UPPER + 1.0 / conductances[1] + heights[2] / K_LOWER)
    assert T[mesh.face_nodes([face(3, Z1)])] - T_FIXED == pytest.approx(rise, rel=EXACT_HEAT, abs=0.0) and rise == pytest.approx(71.0, rel=ROUND_OFF, abs=0.0)
    assert [joint.heat(T) for joint in system.contacts] == pytest.approx([-FLUX * WIDTH**2, FLUX * WIDTH**2], rel=EXACT_HEAT, abs=0.0)
    assert system.floating_bodies == [] and tc.parts_check(mesh, system.contacts).status == "pass"


def test_the_patch_test_holds_along_no_axis_and_on_triangles_that_match():
    """The stack turned by three angles and moved, so that the interface lies along no axis: the area is right to 6.7e-16
    and the uniform flux crosses to 3.7e-15 of the temperature. With the same divisions on both sides every cut runs
    along a side of the other triangle: area to 2.0e-15, temperatures to 3.7e-15."""
    a, b, c = 0.7, -0.4, 1.1  # rad, about x, y and z
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])
    about_y = np.array([[math.cos(b), 0.0, math.sin(b)], [0.0, 1.0, 0.0], [-math.sin(b), 0.0, math.cos(b)]])
    about_z = np.array([[math.cos(c), -math.sin(c), 0.0], [math.sin(c), math.cos(c), 0.0], [0.0, 0.0, 1.0]])
    turn = about_z @ about_y @ about_x
    flat = blocks()
    turned = reshaped(flat, lambda x: x @ turn.T + np.array([0.3, -0.2, 0.1]))
    joint = [contact(face(1, Z1), face(2, Z0), conductance=CONDUCTANCE)]
    cases = [(turned, flat)] + [(same, same) for same in (stack(WIDTH, (LOWER, UPPER), [d, d]) for d in ((3, 3, 2), (4, 4, 2)))]
    for mesh, as_stacked in cases:
        interface = tc.find_interface(mesh, [face(1, Z1)], [face(2, Z0)])
        assert interface.area == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0)
        assert (interface.share_a, interface.share_b) == pytest.approx((1.0, 1.0), rel=ROUND_OFF, abs=0.0)
        _, T = through(mesh, joint)
        assert np.abs(T - series(as_stacked, FLUX / CONDUCTANCE)).max() <= ROUND_OFF * T.max()


def test_two_bodies_that_share_their_nodes_and_a_third_on_a_contact():
    """Two slabs in one mesh (bodies 1 and 2 share their nodes) and a third meshed apart on top of them. The mesh is in
    two parts, [[1, 2], [3]]; without a contact the third body floats and the joint is named, with one the top face is
    ``q (L1/k1 + L2/k2 + 1/h + L3/k3)`` above the held bottom (to 4.3e-13) and nothing is left to warn of. A bonded
    contact is set by the elements of body 2, the one that lies at the joint, not by body 1."""
    heights, conductivities = (0.01, 0.01, 0.03), (50.0, 20.0, 80.0)
    below = box_mesh((WIDTH, WIDTH, heights[0] + heights[1]), (3, 3, 2))
    joined = join([below, box_mesh((WIDTH, WIDTH, heights[2]), FINE, origin=(0.0, 0.0, heights[0] + heights[1]))])
    body = np.full(joined.n_tets, 3)
    body[:below.n_tets] = np.where(below.nodes[below.tets[:, :4]].mean(axis=1)[:, 2] < heights[0], 1, 2)
    mesh = with_bodies(joined, body)
    materials = {i + 1: material(k) for i, k in enumerate(conductivities)}
    conditions = [{"kind": "fixed_temperature", "faces": faces(face(1, Z0)), "temperature": T_FIXED},
                  {"kind": "heat_flux", "faces": faces(face(2, Z1)), "flux": FLUX}]
    assert tc.separate_groups(mesh)[0] == [[1, 2], [3]]
    apart = th.assemble_thermal(mesh, study(conditions, []), materials)
    assert apart.floating_bodies == [3]
    loose = tc.parts_check(mesh, [])
    assert loose.status == "warn" and loose.details["bodies"] == [[1, 2], [3]] and loose.details["groups_without_heat_exchange"] == 2
    assert [row["faces"] for row in loose.details["touching_without_contact"]] == [[face(1, Z1), face(2, Z0)]]

    system = th.assemble_thermal(mesh, study(conditions, [contact(face(1, Z1), face(2, Z0), conductance=CONDUCTANCE)]), materials)
    T = th.solve_steady(system)
    rise = FLUX * (heights[0] / conductivities[0] + heights[1] / conductivities[1] + 1.0 / CONDUCTANCE + heights[2] / conductivities[2])
    assert T[mesh.face_nodes([face(2, Z1)])] - T_FIXED == pytest.approx(rise, rel=EXACT_HEAT, abs=0.0)
    assert system.floating_bodies == [] and (system.contacts[0].interface.bodies_a, system.contacts[0].interface.bodies_b) == ((2,), (3,))
    held = tc.parts_check(mesh, system.contacts)
    assert held.status == "pass" and held.details["bodies"] == [[1, 2], [3]] and held.details["groups_without_heat_exchange"] == 1
    bonded = th.assemble_thermal(mesh, study(conditions, [contact(face(1, Z1), face(2, Z0))]), materials)
    assert bonded.contacts[0].conductance == pytest.approx(tc.PERFECT_CONTACT_FACTOR * conductivities[1] / heights[1], rel=ROUND_OFF, abs=0.0)


def test_a_part_that_overlaps_another_in_part_passes_heat_over_the_overlap_alone():
    """A small block that hangs over two edges of a large one, both of a material that conducts so well that each is
    at one temperature. The heat of the small block can only leave through the 3.61 cm^2 they share, so its top is
    ``P / (h A)`` above the held bottom of the large one: 58.6 K at 500 W/(m^2 K) and 29.3 K at 1000. Measured 4.0e-5 and
    8.1e-5 above that, which is the conduction in the two blocks (their Biot number); the whole footprint of the small
    block instead of the overlap would give 0.68 of it."""
    small, shift = 0.023, (0.031, -0.004)
    mesh = join([box_mesh((WIDTH, WIDTH, LOWER), COARSE), box_mesh((small, small, UPPER), (2, 3, 1), origin=(*shift, LOWER))])
    shared = (WIDTH - shift[0]) * (small + shift[1])
    conducting = {1: material(4.0e5), 2: material(4.0e5)}
    for conductance in (500.0, 1000.0):
        _, T = through(mesh, [contact(face(1, Z1), face(2, Z0), conductance=conductance)], conducting)
        rise = FLUX * small**2 / (conductance * shared)
        assert T[mesh.face_nodes([face(2, Z1)])].mean() - T_FIXED == pytest.approx(rise, rel=OVERLAP_RTOL, abs=0.0)


def test_a_contact_of_which_little_touches_is_said_and_is_no_warning():
    """A long strip that crosses a small block: under half of both faces lie against the other side (1/5 of the block's
    top, 1/4 of the strip's foot). The check says so and gives the least share, but it does not warn: these are the
    faces that touch, and a CAD face cannot be named smaller. It warned once, on every lap joint."""
    strip = box_mesh((0.2, 0.01, 0.01), (8, 1, 1), origin=(-0.075, 0.02, LOWER))
    mesh = join([box_mesh((WIDTH, WIDTH, LOWER), COARSE), strip])
    held = [{"kind": "fixed_temperature", "faces": faces(face(1, Z0)), "temperature": T_FIXED},
            {"kind": "heat_flux", "faces": faces(face(2, Z1)), "flux": 100.0}]
    system = th.assemble_thermal(mesh, study(held, [contact(face(1, Z1), face(2, Z0))]), MATERIALS)
    T = th.solve_steady(system)
    interface = system.contacts[0].interface
    assert (interface.share_a, interface.share_b) == pytest.approx((0.05 * 0.01 / WIDTH**2, 0.25), rel=ROUND_OFF, abs=0.0)  # measured 4.4e-16
    check = tc.contact_check(system.contacts, T)
    assert check.status == "pass" and "(20 % of the first, 25 % of the second)" in check.message
    assert ("Less than 50 % of both sides of contacts[0] lie against the other side. That is so for faces that overlap in part; if "
            "more of them touches in the model, the faces named are not the ones that touch.") in check.message
    assert check.value == pytest.approx(0.25, rel=ROUND_OFF, abs=0.0) and check.limit == tc.MATCHED_SHARE_WARN  # measured 4.4e-16
