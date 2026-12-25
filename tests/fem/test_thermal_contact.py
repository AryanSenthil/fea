"""Heat across faces that touch without shared nodes: the interface term against closed forms.

Two blocks are meshed apart and put against each other, so each has its own nodes where they touch and the triangles
of the two do not match. The figures in the comments and docstrings were measured on these meshes.
"""

import math

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from stacked_blocks import X1, Z0, Z1, face, join, nodes_of, reshaped, stack

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.fem import thermal as th
from fea.fem import thermal_contact as tc

# The two blocks: a square footprint, the lower one coarse and the upper one finer, with triangles that do not match.
WIDTH, LOWER, UPPER = 0.05, 0.02, 0.03  # m
COARSE, FINE = (3, 3, 2), (4, 5, 3)
K_LOWER, K_UPPER = 50.0, 20.0  # W/(m K)
T_FIXED, FLUX, CONDUCTANCE = 300.0, 2.0e4, 5000.0  # K, W/m^2, W/(m^2 K)

# Limits, each with what was measured.
ROUND_OFF = 1e-12  # relative; areas, patch test fields and matrix sums that are exact in theory: measured 3e-16 to 1.1e-14
EXACT_HEAT = 1e-10  # relative; jumps, resistances and heat flows of the patch test, through a linear solve: measured 6e-16 to 1.7e-13
SWAP_RTOL = 1e-13  # the matrix with the sides swapped, relative to its largest entry: measured 0, flat and curved
PERFECT_ERROR_FACTOR = 1.25  # error with a bonded contact over the error of one mesh of the finer divisions: measured 1.14 and 1.005
PERFECT_CONDITION_FACTOR = 100.0  # condition number with a bonded contact over that of one mesh: measured 50.7
LUMPED_RTOL = 2e-3  # two bodies in time against the backward-Euler closed form of two lumps: measured 5.8e-4 (Biot number 3.8e-4)
STEP_ORDER = (0.9, 1.1)  # order in the time step: measured 1.00 and 0.99
ENERGY_RTOL = 1e-10  # heat kept by two insulated bodies over a run in time: measured 4e-12 (the linear solves leave 2e-12)


def material(k: float, rho: float = 2000.0, c: float = 900.0) -> Material:
    return Material(name=f"k{k:g}", youngs_modulus=1e9, poisson_ratio=0.3, density=rho, conductivity=k, specific_heat=c)


MATERIALS = {1: material(K_LOWER), 2: material(K_UPPER)}


def faces(*ids: int) -> dict:
    return {"by": "id", "ids": list(ids)}


def contact(a: int, b: int, **more) -> dict:
    return {"kind": "bonded", "faces_a": faces(a), "faces_b": faces(b), **more}


def study(thermal: list, contacts: list, **more) -> StudySpec:
    return StudySpec(name="t", type="thermal", materials=[{"material": "steel"}], thermal=thermal, contacts=contacts, **more)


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
    assert whole.matched_a == pytest.approx(WIDTH**2, rel=ROUND_OFF) and whole.matched_b == pytest.approx(WIDTH**2, rel=ROUND_OFF)
    assert whole.share_a == pytest.approx(1.0, rel=ROUND_OFF) and whole.share_b == pytest.approx(1.0, rel=ROUND_OFF)

    small, at = 0.023, (0.011, 0.017)  # a small block that lies inside the top of the lower one, off its grid lines
    inside = join([box_mesh((WIDTH, WIDTH, LOWER), COARSE), box_mesh((small, small, UPPER), (2, 3, 1), origin=(*at, LOWER))])
    part = tc.find_interface(inside, [face(1, Z1)], [face(2, Z0)])
    assert part.area == pytest.approx(small**2, rel=ROUND_OFF)
    assert part.share_a == pytest.approx(small**2 / WIDTH**2, rel=ROUND_OFF) and part.share_b == pytest.approx(1.0, rel=ROUND_OFF)

    shift = (0.031, -0.004)  # the same block hanging over two edges of the lower one
    over = join([box_mesh((WIDTH, WIDTH, LOWER), COARSE), box_mesh((small, small, UPPER), (2, 3, 1), origin=(*shift, LOWER))])
    shared = (WIDTH - shift[0]) * (small + shift[1])
    hanging = tc.find_interface(over, [face(1, Z1)], [face(2, Z0)])
    assert hanging.matched_a == pytest.approx(shared, rel=ROUND_OFF) and hanging.matched_b == pytest.approx(shared, rel=ROUND_OFF)
    assert hanging.share_b == pytest.approx(shared / small**2, rel=ROUND_OFF)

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
    assert T @ (interface.G @ T) == pytest.approx(exact, rel=ROUND_OFF)
    G = interface.G.toarray()
    assert abs(G - G.T).max() == 0.0
    assert abs(G.sum(axis=1)).max() <= ROUND_OFF * abs(G).max()
    values = np.linalg.eigvalsh(G)
    assert values.min() >= -ROUND_OFF * values.max()
    # two bodies each at one temperature, one kelvin apart: the heat that crosses is the conductance times the area
    apart = np.isin(np.arange(mesh.n_nodes), nodes_of(mesh, 1)).astype(float)
    assert CONDUCTANCE * (apart @ (interface.G @ apart)) == pytest.approx(CONDUCTANCE * WIDTH**2, rel=ROUND_OFF)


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
        assert ab.area == pytest.approx(ba.area, rel=ROUND_OFF)
        assert (ab.matched_a, ab.matched_b) == pytest.approx((ba.matched_b, ba.matched_a), rel=ROUND_OFF)
        T = 300.0 + 40.0 * np.random.default_rng(1).random(mesh.n_nodes)
        heat = [tc.ThermalContact(0, "bonded", i, CONDUCTANCE, False).heat(T) for i in (ab, ba)]
        assert heat[0] == pytest.approx(-heat[1], rel=EXACT_HEAT) and abs(heat[0]) > 1.0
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
    assert out_of_a == pytest.approx(into_b, rel=ROUND_OFF) and joint.heat(T) == pytest.approx(out_of_a, rel=ROUND_OFF)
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
    assert row["temperature_b"] - row["temperature_a"] == pytest.approx(jump, rel=EXACT_HEAT)
    top = mesh.face_nodes([face(2, Z1)])
    resistance = LOWER / K_LOWER + 1.0 / CONDUCTANCE + UPPER / K_UPPER
    assert (T[top] - T_FIXED) / FLUX == pytest.approx(resistance, rel=EXACT_HEAT)
    balance = th.heat_balance(system, T)
    crossing, = balance.by_contact
    assert crossing["power"] == pytest.approx(-FLUX * WIDTH**2, rel=EXACT_HEAT)  # from the lower block to the upper: the heat goes down
    assert balance.power_in == pytest.approx(FLUX * WIDTH**2, rel=EXACT_HEAT) and balance.relative < EXACT_HEAT  # the contact is in none of the sums
    assert (row["matched_share_a"], row["matched_share_b"]) == pytest.approx((1.0, 1.0), rel=ROUND_OFF)


def test_a_contact_that_can_part_conducts_where_the_faces_touch():
    """A frictionless contact with a conductance is the same term: the faces are taken as closed where they touch in the mesh."""
    mesh = blocks()
    _, bonded = through(mesh, [contact(face(1, Z1), face(2, Z0), conductance=CONDUCTANCE)])
    system, T = through(mesh, [{**contact(face(2, Z0), face(1, Z1), conductance=CONDUCTANCE), "kind": "frictionless"}])
    assert np.abs(T - bonded).max() <= ROUND_OFF * T.max() and system.contacts[0].kind == "frictionless"
    assert th.heat_balance(system, T).by_contact[0]["power"] == pytest.approx(FLUX * WIDTH**2, rel=EXACT_HEAT)  # from the upper block now


def element_size(mesh, side: int) -> float:
    """The size the perfect contact takes for a face: the root of twice the mean area of its triangles."""
    area, _ = mesh.tri_areas_normals(mesh.face_tris([side]))
    return math.sqrt(2.0 * area.mean())


def test_a_bonded_contact_is_perfect_contact_to_a_stated_jump():
    """A bonded contact with no conductance is held by ``PERFECT_CONTACT_FACTOR`` (500) times the conductance of one
    element, ``k / size``, of the side where that is smaller. Under a uniform flux the temperatures stay linear and the
    jump left is exactly the flux over that conductance: a 500th of the temperature difference across one element of that
    side. Here 0.0224 K of a 38 K rise; the linear fields hold to 1.5e-11 K."""
    mesh = blocks()
    system, T = through(mesh, [contact(face(1, Z1), face(2, Z0))])
    joint, = system.contacts
    per_side = [K_LOWER / element_size(mesh, face(1, Z1)), K_UPPER / element_size(mesh, face(2, Z0))]
    assert joint.perfect and joint.conductance == pytest.approx(tc.PERFECT_CONTACT_FACTOR * min(per_side), rel=1e-12)
    jump = FLUX / joint.conductance
    assert np.abs(T - series(mesh, jump)).max() <= ROUND_OFF * T.max()
    across_one_element = FLUX / min(per_side)  # the temperature difference the flux makes across one element of that side
    assert jump == pytest.approx(across_one_element / tc.PERFECT_CONTACT_FACTOR, rel=1e-12)
    assert jump < 1e-3 * (T.max() - T_FIXED)
    assert system.contacts[0].record(T)["basis"] == "perfect contact"


def wave(x: np.ndarray, upper: np.ndarray | bool = False, ratio: float = 1.0) -> np.ndarray:
    """A temperature field that solves conduction in the two blocks with perfect contact and is no polynomial:
    ``cos(pi x / W)`` across, ``cosh`` and ``sinh`` of ``pi z / W`` along the stack. ``ratio`` is ``k_lower / k_upper``."""
    p = math.pi / WIDTH
    below = np.cosh(p * x[:, 2])
    above = np.cosh(p * LOWER) * np.cosh(p * (x[:, 2] - LOWER)) + ratio * np.sinh(p * LOWER) * np.sinh(p * (x[:, 2] - LOWER))
    return 300.0 + 10.0 * np.cos(p * x[:, 0]) * np.where(upper, above, below)


def wave_error(mesh, materials, joint_matrix=None, held=(face(1, Z0), face(2, Z1))) -> tuple[float, float]:
    """Largest nodal error (K) against ``wave`` with its values held on the two ends, and the condition number of the equations."""
    upper = np.isin(np.arange(mesh.n_nodes), nodes_of(mesh, 2)) if 2 in mesh.body_ids() else False
    exact = wave(mesh.nodes, upper, materials[1].conductivity / materials[max(materials)].conductivity)
    K = th.assemble_conductivity(mesh, materials)
    if joint_matrix is not None:
        K = sp.csr_matrix(K + joint_matrix)
    fixed = mesh.face_nodes(list(held))
    free = np.setdiff1d(np.arange(mesh.n_nodes), fixed)
    T = exact.copy()
    reduced = sp.csc_matrix(K[free][:, free])
    T[free] = spla.spsolve(reduced, -K[free][:, fixed] @ exact[fixed])
    return float(np.abs(T - exact).max()), float(np.linalg.cond(reduced.toarray())) if mesh.n_nodes < 2000 else math.nan


def test_what_perfect_contact_by_a_large_conductance_costs():
    """The price of holding a bonded contact by a large conductance and not by a constraint, on a field that is no
    polynomial (one material, so that one mesh of the whole stack can be compared).

    * Accuracy: the largest nodal error is 0.521 K with the contact against 0.458 K for one mesh (factor 1.14); with both
      meshes at twice the divisions 0.0630 K against 0.0627 K (factor 1.005). It converges with the mesh like one mesh does.
    * Conditioning: the condition number of the equations is 8254 against 163 for one mesh, a factor of 50.7.
    * A far larger factor is worse, not better: at 1e8 times the element conductance the two sides must agree point by
      point, which two different meshes cannot, and the error is 3.16 K and 0.375 K (6.9 and 6.0 times that of one mesh).
    """
    same = {1: material(K_LOWER), 2: material(K_LOWER)}
    for refine, measured in ((1, 1.14), (2, 1.00)):
        lower, upper = (tuple(refine * n for n in d) for d in (COARSE, FINE))
        mesh = blocks(lower, upper)
        interface = tc.find_interface(mesh, [face(1, Z1)], [face(2, Z0)])
        perfect = tc.perfect_conductance(mesh, same, interface)
        one = box_mesh((WIDTH, WIDTH, LOWER + UPPER), (upper[0], upper[1], lower[2] + upper[2]))
        alone, condition_alone = wave_error(one, {1: same[1]}, held=(Z0, Z1))
        joined, condition = wave_error(mesh, same, perfect * interface.G)
        assert joined <= PERFECT_ERROR_FACTOR * alone, (refine, joined / alone, measured)
        stiff, _ = wave_error(mesh, same, 1e8 / tc.PERFECT_CONTACT_FACTOR * perfect * interface.G)
        assert stiff > 3.0 * alone, (refine, stiff / alone)
        if refine == 1:
            assert condition <= PERFECT_CONDITION_FACTOR * condition_alone, condition / condition_alone
            assert condition > 10.0 * condition_alone  # the cost is real: it is stated, not hidden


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
    contact conductance between them, against the closed form of a thick tube, by 2.4e-5 and then 2.0e-6 (order 3.6).
    The limits are twice what was measured."""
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
    assert heat[0] * mean[0] + heat[1] * mean[1] == pytest.approx(heat[0] * 350.0 + heat[1] * 300.0, rel=ENERGY_RTOL)  # no heat is lost
    return mean[0] - mean[1], 50.0 * (1.0 + dt / tau) ** -n_steps, 50.0 * math.exp(-duration / tau)


def test_two_bodies_exchange_heat_in_time_as_two_lumps_do():
    """Against the backward-Euler closed form the difference left after 200 s (2.9 time constants of 69.2 s) is right to
    5.8e-4: that is the Biot number, the blocks not being quite uniform. Against the exponential the error halves with the
    time step (0.0117, 0.0059, 0.0029 of the start difference for 20, 40 and 80 steps: orders 1.00 and 0.99), as backward
    Euler must."""
    errors = []
    for n_steps in (20, 40, 80):
        found, stepped, exact = two_lumps(n_steps)
        assert found == pytest.approx(stepped, rel=LUMPED_RTOL)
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
    ]
    for joint, code, words in cases:
        with pytest.raises(InputError, match=words) as e:
            th.assemble_thermal(mesh, study(held, [joint]), MATERIALS)
        assert e.value.code == code and "contacts[0]" in e.value.hint and "contact 0" in e.value.message
        assert tc.refusal(study(held, [joint]), mesh) is None or tc.refusal(study(held, [joint]), mesh)[0] == code
    # judged without the mesh, only what the study itself shows is refused
    assert tc.refusal(study(held, [cases[0][0]]))[0] == "contact_conductance_missing"
    assert tc.refusal(study(held, [cases[2][0]])) is None and tc.refusal(study(held, [cases[4][0]])) is None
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
    assert "perfect thermal contact" in perfect.text and "500 times" in perfect.text and "100 % of the first" in perfect.text
    system, T = through(mesh, [{**contact(face(1, Z1), face(2, Z0), conductance=CONDUCTANCE), "kind": "frictionless"}])
    given, = tc.statements(system.contacts)
    assert given.source == "owner" and "5000 W/(m^2 K)" in given.text and "taken as closed" in given.text and "25 cm^2" in given.text
    check = tc.contact_check(system.contacts, T)
    assert check.status == "pass" and check.name == tc.CHECK_CONTACT and "-50 W" in check.message
    assert check.details["contacts"][0]["heat"] == pytest.approx(-FLUX * WIDTH**2, rel=EXACT_HEAT)


def test_parts_that_share_no_nodes_are_found_and_what_joins_them_is_said():
    """Three blocks stacked, each with its own mesh. With no contact each is on its own and both joints are named; one
    contact leaves two groups and one joint; two contacts leave nothing to warn of. One mesh has no such check."""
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
        assert row["area"] == pytest.approx(WIDTH**2, rel=ROUND_OFF)
    assert "They are 3 parts that exchange no heat with each other" in alone.message and "not cooled" not in alone.message
    one = found(lower)
    assert one.status == "warn" and one.details["groups_without_heat_exchange"] == 2
    assert [row["faces"] for row in one.details["touching_without_contact"]] == [[face(2, Z1), face(3, Z0)]]
    assert "through 1 contact of the study" in one.message and "They form 2 groups" in one.message
    both = found(lower, upper)
    assert both.status == "pass" and both.details == {"bodies": [[1], [2], [3]], "groups_without_heat_exchange": 1, "touching_without_contact": []}
    assert both.message == "The mesh is in 3 parts that share no nodes. Heat passes between them through 2 contacts of the study."
    cooled = tc.parts_check(mesh, [], cooled=True)  # the cooling study's wording
    assert "each is cooled on its own" in cooled.message and "and they are not cooled there" in cooled.message


def test_a_contact_of_which_little_touches_is_a_warning():
    """A long strip that crosses a small block: under half of both faces lie against the other side, so the check asks
    whether the right faces were named. A small face that lies wholly on a large one is no warning."""
    strip = box_mesh((0.2, 0.01, 0.01), (8, 1, 1), origin=(-0.075, 0.02, LOWER))
    mesh = join([box_mesh((WIDTH, WIDTH, LOWER), COARSE), strip])
    held = [{"kind": "fixed_temperature", "faces": faces(face(1, Z0)), "temperature": T_FIXED},
            {"kind": "heat_flux", "faces": faces(face(2, Z1)), "flux": 100.0}]
    system = th.assemble_thermal(mesh, study(held, [contact(face(1, Z1), face(2, Z0))]), MATERIALS)
    T = th.solve_steady(system)
    interface = system.contacts[0].interface
    assert (interface.share_a, interface.share_b) == pytest.approx((0.05 * 0.01 / WIDTH**2, 0.25), rel=1e-9)
    check = tc.contact_check(system.contacts, T)
    assert check.status == "warn" and "check that the faces named are the ones that touch" in check.message
    assert check.value == pytest.approx(0.25, rel=1e-9) and check.limit == tc.MATCHED_SHARE_WARN
