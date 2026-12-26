"""The contract between the explicit solver and a contact object (``fea.explicit.contact_contract``), held against the
code: the calls, the state and the record of the contact module in both schemes and of the two stand-ins of the tests,
and what ``run_explicit`` takes from a contact object that notes what it is asked for. The names of the calls, of the
state arrays and of the record keys are read from the contract and not written here a second time: one that changes in
the code or in the contract and not in both fails.
"""

import dataclasses
import functools
import inspect
import math

import numpy as np
import pytest
from contact_fake import FakeContact
from explicit_cases import dofs, material
from impact_cases import WallContact
from test_contact_support import Particles, body_nodes, steel, two_boxes

from fea.core.errors import NotSupportedError, SolverError
from fea.core.gpu import warp
from fea.core.mesh import Mesh
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import (
    CONTACT_ENERGY_KEYS,
    ContactSetup,
    ExplicitOptions,
    PrescribedMotion,
    lumped_mass,
    run_explicit,
    stable_time_step,
)
from fea.explicit import contact_contract as contract
from fea.explicit import contact_kernels as CK
from fea.explicit import kernels as K
from fea.explicit.contact import (
    SCHEMES,
    ContactOptions,
    ExplicitContact,
    RigidWall,
    SurfacePair,
    build_contact,
)
from fea.explicit.options import CONTACT_HISTORY_KEYS

MAT = material()
SIDE, GAP = 0.02, 1.0e-5
A_BOTTOM, B_BOTTOM, B_TOP = 5, 11, 12  # CAD faces: z0 of the first box, z0 and z1 of the second
PAIR = SurfacePair([A_BOTTOM], [B_TOP], friction=0.3)
BELT = RigidWall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), velocity=(0.5, 0.0, 0.0), friction=0.3, faces=[B_BOTTOM])
GRAVITY = 2.0e6  # m/s^2: strong, so that the masses on the wall press on it within a few steps
#: Keys of the record the solver reads only to say why it stops a run whose search missed: the contract gives them no place
#: in the result.
STOP_REASONS = tuple(key for key, row in contract.RECORD_KEYS.items() if not row.goes_to and row.without != contract.NOT_READ)


def stacked():
    """A small box just above a wider one that lies on a rigid wall, moved sideways so that no nodes line up."""
    return two_boxes((SIDE,) * 3, (2, 2, 2), (0.0031, 0.0047, SIDE + GAP), (1.6 * SIDE, 1.6 * SIDE, SIDE), (3, 3, 2), (0.0, 0.0, 0.0))


def falling(scheme: str, chunk: int = 8, metre: float = 1.0, kilogram: float = 1.0, second: float = 1.0, held: int = 0) -> Particles:
    """The loose masses of ``stacked``: the upper ones fly into the lower ones at a slant, the lower ones are pressed on a wall
    that moves sideways under them. One surface pair and one wall, both with friction.

    ``metre``, ``kilogram`` and ``second``: the numbers that stand for the three in the units the scene is given in (1: SI units).
    ``held``: the bits of the dofs in which the upper masses keep their start velocity, as on a support that moves."""
    mesh = stacked()
    mesh = Mesh(nodes=mesh.nodes * metre, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
                tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    upper = body_nodes(mesh, 1)
    v0, fixed = np.zeros((mesh.n_nodes, 3)), np.zeros(mesh.n_nodes, np.int32)
    v0[upper], fixed[upper] = np.array((40.0, -25.0, -90.0)) * metre / second, held
    one = steel(youngs_modulus=200e9 * kilogram / (metre * second**2), density=7800.0 * kilogram / metre**3)
    belt = dataclasses.replace(BELT, velocity=tuple(c * metre / second for c in BELT.velocity))
    return Particles(mesh, {1: one, 2: one}, pairs=[PAIR], walls=[belt], velocity=v0, gravity=(0.0, 0.0, -GRAVITY * metre / second**2),
                     chunk=chunk, held=fixed, options=ContactOptions(scheme=scheme))


def stand_in(kind: str):
    """One of the two stand-ins of the tests, on the processor, as a builder of the tests would make it."""
    mesh = box_mesh((SIDE,) * 3, (1, 1, 1))
    if kind == "FakeContact":
        return FakeContact(mesh.n_nodes, "float64", "cpu")
    return WallContact(mesh, point=(0.0, 0.0, 1.0e-6), normal=(0.0, 0.0, 1.0), device="cpu", dtype="float64",
                       mass=lumped_mass(mesh, {1: MAT}), stable_dt=stable_time_step(mesh, {1: MAT}))


def contact_object(kind: str):
    return falling(kind).contact if kind in SCHEMES else stand_in(kind)


KINDS = [*SCHEMES, "FakeContact", "WallContact"]


def calls_of(protocol) -> dict[str, list[str]]:
    """The calls a protocol of the contract lists, each with the names of its arguments."""
    return {name: list(inspect.signature(value).parameters)[1:] for name, value in vars(protocol).items()
            if inspect.isfunction(value) and not name.startswith("_")}


def names_of(protocol) -> set[str]:
    """Every attribute and call a protocol of the contract lists."""
    return set(protocol.__annotations__) | set(calls_of(protocol))


def read_by_the_solver() -> set[str]:
    return {key for key, row in contract.RECORD_KEYS.items() if row.without != contract.NOT_READ}


# ------------------------------------------------------------------------------------- the three contact objects
@pytest.mark.parametrize("kind", KINDS)
def test_a_contact_object_has_the_calls_of_the_contract_with_its_arguments(kind):
    made = contact_object(kind)
    assert isinstance(made, contract.ContactObject) and isinstance(made, contract.WithStepLimit)
    # only the contact module's object takes stiffness damping into its step: the contract says so
    assert isinstance(made, contract.WithStiffnessDamping) == isinstance(made, ExplicitContact)
    for protocol in (contract.ContactObject, contract.WithStepLimit, contract.WithStiffnessDamping):
        if isinstance(made, protocol):
            for name, arguments in calls_of(protocol).items():
                assert list(inspect.signature(getattr(made, name)).parameters) == arguments, name
    assert isinstance(made.state, list) and any(array is made.force for array in made.state)
    notes = made.report["notes"] if isinstance(made.report, dict) else made.report.notes
    assert isinstance(notes, list)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_contact_module_keeps_in_state_the_arrays_the_contract_names(scheme):
    made = falling(scheme).contact
    held = [name for array in made.state for name, value in vars(made).items() if value is array]
    assert held == list(contract.EXPLICIT_CONTACT_STATE)
    assert made.report.scheme == scheme and isinstance(made.report.to_dict(), dict)


@pytest.mark.parametrize("kind", KINDS)
def test_the_record_has_the_keys_of_the_contract(kind):
    made = contact_object(kind)
    seen = made.record()
    if kind in SCHEMES:  # the contact module writes every key, in the order of the contract
        assert list(seen) == list(contract.RECORD_KEYS)
    else:  # a stand-in may leave out what the solver has a value for
        assert set(seen) <= set(contract.RECORD_KEYS)
        assert {key for key, row in contract.RECORD_KEYS.items() if row.without == contract.NEEDED} <= set(seen)
    walls, pairs = (1, 1) if kind in SCHEMES else (int(kind == "WallContact"), 0)  # ``falling`` has one of each
    for key, value in seen.items():
        row = contract.RECORD_KEYS[key]
        if row.unit in ("N", "N s"):  # one row of three components per wall or pair
            assert np.shape(value) == (walls if key.startswith("wall") else pairs, 3), key
        else:
            assert np.ndim(value) == 0 and math.isfinite(value), key
            assert isinstance(value, int if row.unit == "count" else float), key


#: Other units for one scene: the numbers that stand for a metre, a kilogram and a second when lengths are counted in quarter
#: metres, masses in 1/1024 kg and times in eighths of a second. Powers of two, so that the two runs do the same arithmetic but
#: for the exponents, and such that no two units of the contract change by the same factor (m 4, N 64, J 256, N s 512).
METRE, KILOGRAM, SECOND = 4.0, 1024.0, 8.0


@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_values_of_the_record_change_with_the_units_of_the_scene_as_the_units_of_the_contract_say(scheme):
    """What holds the units of ``RECORD_KEYS``. A value in joules is a number of kg m^2 / s^2: when the same scene is given in
    other units of length, mass and time, the number changes by the powers of the three that the contract writes for its unit.
    A key with a wrong unit in the contract changes by another factor than the contract says."""
    factor = {unit: METRE**m * KILOGRAM**kg * SECOND**s for unit, (m, kg, s) in contract.UNITS.items()}
    with_dimension = [unit for unit, powers in contract.UNITS.items() if any(powers)]
    assert len({factor[unit] for unit in with_dimension}) == len(with_dimension) and 1.0 not in {factor[unit] for unit in with_dimension}
    assert {row.unit for row in contract.RECORD_KEYS.values()} == set(contract.UNITS)
    steps, seen = 6, []  # after six steps pair and wall carry force, and friction and the moving wall have done work
    for units in ((1.0, 1.0, 1.0), (METRE, KILOGRAM, SECOND)):
        p = falling(scheme, 8, *units, held=1)  # the upper masses keep their speed along x: the friction on them does work on held dofs
        dt = 0.9 * p.contact.limit_dt(p.stable_dt)
        p.run(dt, steps)
        seen.append((dt, p.contact.record()))
    (dt_si, si), (dt_other, other) = seen
    assert dt_other == SECOND * dt_si
    for key, row in contract.RECORD_KEYS.items():
        if row.unit != "count":  # a value of zero would hold no unit
            assert np.abs(si[key]).max() > 0.0, key
        # measured: the same bits in both schemes; the room is for a sum that is one day taken in another order
        np.testing.assert_allclose(other[key], factor[row.unit] * np.asarray(si[key]), rtol=1e-9, atol=0.0, err_msg=key)


# ------------------------------------------------------------------------------------------------ the rollback
#: Steps a run goes on after the chunk that was taken twice, in turn, with a look after each: 10 and 40 steps after that chunk.
#: What was restored wrongly may show only when a contact that was passed over closes again.
LATER = (10, 30)


def tilting(scheme: str, chunk: int = 4) -> Particles:
    """The loose masses of the lower box alone, started 30 micrometres behind a wall that moves sideways, the overlap taken as an
    offset, and turning about the middle of the box: on one half they back out, and the depth they carry without force shrinks
    in every step; on the other they go deeper, and the wall and its friction take hold of them."""
    mesh = box_mesh((1.6 * SIDE, 1.6 * SIDE, SIDE), (3, 3, 2))
    wall = RigidWall((0.0, 0.0, 3.0e-5), (0.0, 0.0, 1.0), velocity=(0.5, 0.0, 0.0), friction=0.3, faces=[A_BOTTOM])
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[:, 2] = 200.0 * (mesh.nodes[:, 0] - 0.8 * SIDE)
    return Particles(mesh, walls=[wall], velocity=v0, chunk=chunk, options=ContactOptions(scheme=scheme, initial_penetration="offset"))


SCENES = {"falling": falling, "tilting": tilting}
#: Scene, scheme and steps of a chunk. ``falling`` with four steps: the pair opens in the chunk that is taken twice. With ten
#: steps and "points": contact points on the wall are closed where the chunk is cut and open one step later. ``tilting``: the
#: offset of a start overlap on the wall shrinks in the chunk that is taken twice.
ROLLBACKS = [("falling", "nodes", 4), ("falling", "points", 4), ("falling", "points", 10), ("tilting", "nodes", 4), ("tilting", "points", 4)]


def taken_back(scene: str, scheme: str, chunk: int, detour: bool, left_out: str = ""):
    """Two chunks of a scene and ``LATER`` more steps. With ``detour`` the second chunk is taken twice, as the solver repeats a
    chunk: copy the state, run the chunk, copy the state back, ``begin_chunk`` and the same steps again. ``left_out`` names one
    array of the contact object's ``state`` that is not copied. Returns displacement, velocity, nodal force and record after the
    second chunk and after each count of ``LATER``."""
    p = SCENES[scene](scheme, chunk)
    made, wp = p.contact, p.wp
    dt = 0.9 * made.limit_dt(p.stable_dt)
    p.run(dt, chunk)
    if detour:
        kept = [array for array in made.state if not (left_out and array is getattr(made, left_out))]
        assert len(kept) == len(made.state) - bool(left_out)
        state = [p.u, p.v, p.acc, p.scal, *kept]  # the integrator's own arrays stand for the solver's
        backup = [wp.clone(array) for array in state]
        p.run(dt, chunk)
        assert not np.array_equal(p.u.numpy(), backup[0].numpy())  # the chunk that is taken back did move things
        for array, saved in zip(state, backup, strict=True):
            wp.copy(array, saved)
    seen = []
    for steps in (chunk, *LATER):
        p.run(dt, steps)
        seen.append((p.u.numpy().copy(), p.velocities(), p.forces(), made.record()))
    return seen


@functools.cache
def never_taken_back(scene: str, scheme: str, chunk: int):
    return taken_back(scene, scheme, chunk, False)


def traces(straight, repeated) -> list[str]:
    """What a run with a chunk taken back has that the run without the detour has not: the fields and record keys whose bits
    differ, with the steps after the cut at which they do."""
    out = []
    for steps, a, b in zip(np.cumsum(LATER), straight[1:], repeated[1:], strict=True):
        out += [f"{name} {steps} steps on" for name, x, y in zip(("displacement", "velocity", "force"), a, b, strict=False) if not np.array_equal(x, y)]
        out += [f"{key} {steps} steps on" for key, value in a[3].items() if not np.array_equal(value, b[3][key])]
    a, b = straight[0], repeated[0]
    out += [name for name, x, y in zip(("displacement", "velocity", "force"), a, b, strict=False) if not np.array_equal(x, y)]
    return out + [key for key, value in a[3].items() if not np.array_equal(value, b[3][key])]


@pytest.mark.parametrize("scheme, chunk, opens", [("nodes", 4, False), ("points", 4, False), ("points", 10, True)])
def test_the_scenes_of_the_rollback_are_not_idle(scheme, chunk, opens):
    """What the cases below rest on. Where the chunk is cut both surfaces and the wall carry force; in the chunk that is taken
    twice friction takes energy out and the moving wall puts some in. ``opens``: a contact on the wall is closed where the
    chunk is cut and open one step later (with four steps the pair is closed there instead, and opens in the repeat)."""
    p = falling(scheme, chunk)
    made = p.contact
    dt = 0.9 * made.limit_dt(p.stable_dt)
    p.run(dt, chunk)
    at_the_cut, wall_before, pair_before = made.record(), made.w_stat.numpy().copy(), made.s_stat.numpy().copy()
    p.run(dt, 1)
    assert bool(((wall_before == CK.ACTIVE) & (made.w_stat.numpy() == CK.OPEN)).any()) == opens
    assert (pair_before == CK.ACTIVE).any() and (wall_before == CK.ACTIVE).any() and at_the_cut["active"] > 80
    seen = never_taken_back("falling", scheme, chunk)[0][3]
    assert seen["active"] > 20 and seen["missed"] == 0 and seen["friction"] > at_the_cut["friction"] > 0.0
    assert seen["wall_work"] > 0.0 and np.abs(seen["pair_impulse"]).max() > 0.0 and np.abs(seen["wall_impulse"]).max() > 0.0


@pytest.mark.parametrize("scheme", SCHEMES)
def test_in_the_scene_with_a_start_overlap_the_offset_on_the_wall_shrinks_in_the_chunk_that_is_taken_twice(scheme):
    p = tilting(scheme)
    made = p.contact
    dt = 0.9 * made.limit_dt(p.stable_dt)
    assert made.report.initial_penetration_count == made.nwe and made.w_off.numpy().min() == pytest.approx(3.0e-5, rel=1e-12)
    p.run(dt, p.chunk)
    at_the_cut, offset = made.record(), made.w_off.numpy().copy()
    assert at_the_cut["wall_force"][0, 2] > 1.0e4 and at_the_cut["friction"] > 0.0 and at_the_cut["wall_work"] > 0.0  # N, J
    for _ in range(p.chunk):  # in every step of the chunk that is taken twice: smaller where the masses back out, never zero
        p.run(dt, 1)
        shrunk = made.w_off.numpy() < offset
        assert 0.4 * made.nwe < shrunk.sum() < made.nwe and made.w_off.numpy().min() > 2.0e-5
        offset = made.w_off.numpy().copy()


#: Why ``falling`` is run with ten steps and "points": ``w_stat`` was once not in ``state``. With "points" the kernel of the walls
#: (``wall_points``) passes over a point that is open and was open in the step before, so a point that opened in the first step
#: of the repeat kept the stick spring and the force it was restored with. Measured then, each against the run without the
#: detour, with ``w_stat`` left out of what is copied back: at the end of the repeated chunk the stored energy of the record
#: 3.4e-3 too high and the work of the wall 8.4e-3, displacement, velocity and nodal forces still the same bits; 10 steps on,
#: with 40 of those points closed again, the nodal force off by 5.4 N of 2140 N and the displacement by 8.5e-9 m of 1.1e-3 m;
#: 40 steps on by 8.5 N of 2220 N and 1.4e-7 m of 2.5e-3 m. That is why the cases below look again ``LATER``.
@pytest.mark.parametrize("scene, scheme, chunk", ROLLBACKS)
def test_a_chunk_that_is_taken_back_with_the_state_leaves_no_trace(scene, scheme, chunk):
    """``state`` holds everything a later step or a record reads again: the bits after a chunk that was taken back and repeated,
    and those of the steps that follow, are the bits of a run that never took the detour."""
    assert traces(never_taken_back(scene, scheme, chunk), taken_back(scene, scheme, chunk, True)) == []


@pytest.mark.parametrize("name", list(contract.EXPLICIT_CONTACT_STATE))
def test_every_array_of_the_state_is_missed_when_it_is_not_taken_back(name):
    """The scenes above use every array the contract lists: with any one of them left out of what is copied back, the run of
    at least one scene differs from the run without the detour. An array that no scene misses would be one whose place in
    ``state`` nothing here holds (as it was with the offset on a wall before ``tilting``)."""
    missed_by = [case for case in ROLLBACKS if traces(never_taken_back(*case), taken_back(*case, True, name))]
    assert missed_by, name


# ------------------------------------------------------------------------------------------------ the time step
def test_the_slots_of_the_control_array_are_those_of_the_kernels():
    assert (contract.SCAL_TIME, contract.SCAL_DT, contract.SCAL_DT_LAST, contract.SCAL_DT_CHUNK) == (
        K.SCAL_TIME, K.SCAL_DT, K.SCAL_DT_LAST, K.SCAL_DT_CHUNK)
    assert sorted(value for name, value in vars(contract).items() if name.startswith("SCAL_")) == [0, 1, 2, 3]


@pytest.mark.parametrize("kind", KINDS)
def test_step_lowers_the_bound_by_the_rule_of_the_contract_and_writes_no_other_slot(kind):
    wp, factor, penalty = warp(cpu_only=True), 0.9, 0.2
    mesh = box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0, 0.0, -1.0e-6))  # the bottom face starts a micrometre behind the wall
    mass, stable = lumped_mass(mesh, {1: steel()}), stable_time_step(mesh, {1: steel()})
    floor = RigidWall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), penalty=penalty)
    if kind in SCHEMES:
        made = build_contact(mesh, {1: steel()}, walls=[floor], device="cpu", dtype="float64", mass=mass, stable_dt=stable, step_factor=factor,
                             options=ContactOptions(scheme=kind, initial_penetration="allow"))
    elif kind == "WallContact":
        made = WallContact(mesh, point=floor.point, normal=floor.normal, device="cpu", dtype="float64", mass=mass, stable_dt=stable,
                           step_factor=factor, penalty=penalty)
    else:
        made = FakeContact(mesh.n_nodes, "float64", "cpu", k=penalty * (2.0 / stable) ** 2 * mass.min(), mass_min=mass.min())
    u = wp.zeros(mesh.n_nodes, dtype=wp.vec3d, device="cpu")
    v = wp.zeros(mesh.n_nodes, dtype=wp.vec3d, device="cpu")
    elements = factor * stable  # what the element kernel leaves in the slot: the bound of the elements, bulk viscosity in it
    before = np.array([1.5e-6, 1.0e-8, elements, 0.7 * elements])
    scal = wp.array(before, dtype=wp.float64, device="cpu")
    made.begin_chunk(u, v, 1.0e-8, 1)
    made.step(u, v, scal)
    after = scal.numpy()
    others = [contract.SCAL_TIME, contract.SCAL_DT, contract.SCAL_DT_CHUNK]
    assert np.array_equal(after[others], before[others])
    # Omega^2 over the element frequency squared: the penalty for a node on a wall; with "points" what the device counted
    ratio = max(made.record()["frequency_ratio"], made.frequency_floor) if kind == "points" else penalty
    if kind == "FakeContact":  # its springs have no damping: the contract names it as the one that leaves the factor out
        rule = 1.0 / math.sqrt(1.0 / elements**2 + ratio / stable**2)
    else:
        rule = 1.0 / math.sqrt(1.0 / elements**2 + ratio / (factor * stable) ** 2)
        assert rule == pytest.approx(factor * stable / math.sqrt(1.0 + ratio), rel=1e-12)  # step_factor * 2 / sqrt(omega_e^2 + Omega^2)
    assert after[contract.SCAL_DT_LAST] == pytest.approx(rule, rel=2e-5)  # the device counts the frequency in whole units, rounded up
    assert after[contract.SCAL_DT_LAST] < elements
    assert made.limit_dt(elements) == pytest.approx(rule, rel=2e-5)  # the same rule on the host
    made.step(u, v, scal)  # a second step never raises it
    assert scal.numpy()[contract.SCAL_DT_LAST] <= after[contract.SCAL_DT_LAST]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_step_of_the_contact_module_raises_the_bound_by_no_more_than_rounding(scheme):
    """The one case in which ``step`` does not lower the bound: a frequency floor of zero by the options, and nothing in contact.
    The rule then adds nothing, and the bound comes back from it a few units in the last place higher or lower."""
    wp = warp(cpu_only=True)
    mesh = box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0, 0.0, 1.0e-3))  # a millimetre above the wall: nothing touches
    mass, stable = lumped_mass(mesh, {1: steel()}), stable_time_step(mesh, {1: steel()})
    u = wp.zeros(mesh.n_nodes, dtype=wp.vec3d, device="cpu")
    v = wp.zeros(mesh.n_nodes, dtype=wp.vec3d, device="cpu")

    def changes(floor, damping):
        """What 300 calls of ``step`` leave of bounds between 0.05 and 1 of the stable step, as shares of each less one."""
        made = build_contact(mesh, {1: steel()}, walls=[RigidWall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))], device="cpu", dtype="float64",
                             mass=mass, stable_dt=stable, step_factor=0.9, options=ContactOptions(scheme=scheme, frequency_floor=floor))
        if damping:
            made.set_stiffness_damping(damping * stable)
        made.begin_chunk(u, v, 1.0e-8, 1)
        rng, out = np.random.default_rng(3), []
        for _ in range(300):
            before = stable * rng.uniform(0.05, 1.0)
            scal = wp.array(np.array([0.0, 1.0e-8, before, 1.0]), dtype=wp.float64, device="cpu")
            made.step(u, v, scal)
            out.append(scal.numpy()[contract.SCAL_DT_LAST] / before - 1.0)
        return np.array(out)

    # Measured in both schemes, the largest raise and the largest fall of 300 calls as shares of the bound: 2.2e-16 and 2.2e-16
    # without stiffness damping, 4.4e-16 and 3.3e-16 with a damping of 0.3 stable steps, 6.7e-16 and 7.8e-16 with 30 (in 4000
    # calls, not repeated here, up to 8.9e-16 up).
    for damping in (0.0, 0.3, 30.0):
        left = changes(0.0, damping)
        assert left.max() < 8.0e-15 and left.min() > -8.0e-15
        assert (left > 0.0).any()  # it does happen: "never raises" would not be true of this case
    # With the floor the contact module sets itself every call lowers the bound, by far more than rounding. Measured, the
    # least of 300 calls: 8.1e-5 of the bound with "nodes" and 1.3e-4 with "points" (1.6e-3 and 2.6e-3 with the damping); of
    # 4000 calls, not repeated here, 7.8e-5 with "nodes". It is least where the bound is shortest, here 0.05 of the stable step.
    for damping in (0.0, 0.3):
        assert changes(None, damping).max() < -1.0e-5


# ------------------------------------------------------------------------------- what the solver asks for, and when
class Read(dict):
    """A record that notes which of its keys are read."""

    def __init__(self, values, read: set):
        super().__init__(values)
        self.read = read

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)


class Noting:
    """A contact object that notes what it is asked for and hands the asking on to the one it stands in front of."""

    def __init__(self, inner, given: dict):
        self.__dict__.update(inner=inner, given=given, asked=[], calls=[], arrays=[], read=set())

    def __getattr__(self, name):
        self.asked.append(name)
        value = getattr(self.inner, name)  # a call the inner object does not have is still noted as asked for
        if not callable(value):
            return value

        def noted(*arguments):
            self.calls.append((name, *(a for a in arguments if isinstance(a, int | float))))
            self.arrays += [a for a in arguments if not isinstance(a, int | float)]
            out = value(*arguments)
            return Read(out, self.read) if name == "record" else out

        return noted


#: The key that stops a run when it is above zero, and the key whose largest value the notes of the result name.
MISSED, RELEASED = "missed", "released"


def marks() -> dict:
    """A value of its own for every key of the record that the solver hands on as it is: a number in the unit the contract
    gives, or one row of three for a force or an impulse."""
    out = {}
    for n, (key, row) in enumerate(contract.RECORD_KEYS.items(), start=1):
        if row.goes_to and row.without != contract.NEEDED and key != MISSED:
            out[key] = [[n + 0.25, n + 0.5, n + 0.75]] if row.unit in ("N", "N s") else n if row.unit == "count" else n * 1.0e-9
    return out


class Marked(FakeContact):
    """The springs of ``FakeContact`` with a record that has every key the solver reads, each with a value of its own."""

    MARKS = marks()
    missed = 0

    def record(self):
        return super().record() | self.MARKS | dict.fromkeys(STOP_REASONS, 0) | {MISSED: self.missed, STOP_REASONS[0]: self.missed}


class Missing(Marked):
    missed = 2


class Bare(FakeContact):
    """A record with the keys the run cannot do without, and no other."""

    def record(self):
        return {key: value for key, value in super().record().items() if contract.RECORD_KEYS[key].without == contract.NEEDED}


class Unexplained(Bare):
    """The needed keys and a search that missed: the record gives none of the reasons for it."""

    missed = 2

    def record(self):
        return super().record() | {MISSED: self.missed}


def without(key: str):
    """``Marked`` with one key of its record left out."""
    class Short(Marked):
        def record(self):
            return {name: value for name, value in super().record().items() if name != key}

    return Short


def block():
    return box_mesh((0.1, 0.05, 0.05), (2, 1, 1))


def noting(made: list, cls=FakeContact, **setup) -> ContactSetup:
    """A set-up whose builder notes the keywords it is called with and returns a ``Noting`` in front of a stand-in."""
    def build(mesh, materials, **given):
        made.append(Noting(cls(mesh.n_nodes, given["dtype"], given["device"], k=2.0e4, mass_min=float(np.min(given["mass"]))), given))
        return made[-1]

    return ContactSetup(builder=build, **setup)


DEVICES = ["cpu", pytest.param(None, marks=pytest.mark.gpu)]
COMMON = dict(duration=2.0e-5, initial_velocity=(0.5, 0.0, 0.0), output_interval=1.0e-5, dtype="float64")


def test_the_builder_is_called_with_the_keywords_of_the_contract():
    mesh, b1 = block(), 0.1
    fixed, moved = mesh.face_nodes(BOX_FACES["x0"]), mesh.face_nodes(BOX_FACES["x1"])
    push = PrescribedMotion(dofs(moved, (0,)), lambda t: 1.0e-6 + 0.01 * t, scale=2.0)
    pairs, walls, made = [SurfacePair([1], [2])], [RigidWall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))], []
    common = dict(duration=1.0e-6, output_interval=1.0e-6, dtype="float64", device="cpu", fixed_dofs=dofs(fixed, (1, 2)), prescribed=push,
                  options=ExplicitOptions(bulk_viscosity_linear=b1))
    run_explicit(mesh, {1: MAT}, contact=noting(made, pairs=pairs, walls=walls), **common)
    given = made[0].given
    assert tuple(given) == contract.BUILDER_KEYWORDS
    assert given["pairs"] == tuple(pairs) and given["walls"] == tuple(walls) and given["dtype"] == "float64" and given["device"].is_cpu
    np.testing.assert_allclose(given["mass"], lumped_mass(mesh, {1: MAT}), rtol=1e-12)
    assert given["stable_dt"] == pytest.approx(stable_time_step(mesh, {1: MAT}), rel=1e-12)  # 2 / omega_max: no safety factor, no damping
    assert given["step_factor"] == pytest.approx(math.sqrt(1.0 + b1 * b1) - b1, rel=1e-15)
    bits = np.zeros(mesh.n_nodes, np.int32)
    bits[fixed], bits[moved] = 6, 1  # y and z fixed on one face, x moved on the other
    assert given["held"].dtype == np.int32 and np.array_equal(given["held"], bits)
    start = np.zeros((mesh.n_nodes, 3))
    start[moved, 0] = 2.0e-6  # the prescribed motion does not start at zero
    assert np.array_equal(given["displacement"], start)
    # the options of the set-up come as one more keyword, and only when there are any
    run_explicit(mesh, {1: MAT}, contact=noting(made, options="the options of the set-up"), **common)
    assert tuple(made[1].given) == (*contract.BUILDER_KEYWORDS, "options") and made[1].given["options"] == "the options of the set-up"


@pytest.mark.parametrize("device", DEVICES)
def test_a_run_asks_a_contact_object_for_what_the_contract_lists_in_its_order(device):
    made = []
    result = run_explicit(block(), {1: MAT}, contact=noting(made, Marked), device=device, **COMMON)
    seen = made[0]
    assert set(seen.asked) == names_of(contract.ContactObject)
    # force and state are taken once, before the first call; the report when the result is made
    assert seen.asked[:2] == ["force", "state"] and seen.asked.count("force") == seen.asked.count("state") == 1
    assert seen.asked[-1] == "report" and seen.asked.count("report") == 1
    # the same three arrays in every call: displacement, velocity and the control array
    assert len({id(array) for array in seen.arrays}) == 3 and {array.shape for array in seen.arrays} == {(4,), (block().n_nodes,)}
    calls = list(seen.calls)
    on_card = result.device != "cpu"
    start = [("begin_chunk", 0.0, 0), ("step",)] + [("step",)] * on_card + [("record",)]  # on a card the step is recorded once
    assert calls[: len(start)] == start
    steps = chunks = records = 0
    rest = calls[len(start):]
    while rest:
        name, dt, n = rest.pop(0)
        assert name == "begin_chunk" and dt > 0.0 and n >= 1
        chunks, steps = chunks + 1, steps + n
        body = 0 if on_card else n  # on a card the recorded step is played back: the body of ``step`` does not run again
        assert rest[:body] == [("step",)] * body
        rest = rest[body:]
        if rest and rest[0] == ("record",):  # between two chunks only
            records, rest = records + 1, rest[1:]
    assert steps == result.n_steps and result.rollbacks == 0 and chunks >= 2
    assert records + 1 == len(result.energy["time"]) and records >= 2


def test_the_solver_reads_from_the_record_the_keys_the_contract_says_it_reads():
    made = []
    result = run_explicit(block(), {1: MAT}, contact=noting(made, Marked), device="cpu", **COMMON)
    with pytest.raises(SolverError) as stopped:
        run_explicit(block(), {1: MAT}, contact=noting(made, Missing), device="cpu", **COMMON)
    assert stopped.value.code == "contact_search" and stopped.value.details[STOP_REASONS[0]] == Missing.missed
    assert made[0].read == read_by_the_solver() - set(STOP_REASONS)
    assert made[0].read | made[1].read == read_by_the_solver()
    # and puts each where the contract says: every record of the run has the value the contact object gave
    energy, history = [], []
    for key, row in contract.RECORD_KEYS.items():
        place, _, name = row.goes_to.partition(": ")
        if not place:
            assert key in STOP_REASONS or row.without == contract.NOT_READ
            continue
        got = {"energy": result.energy, "contact": result.contact}[place][name]
        (energy if place == "energy" else history).append(name)
        if key in Marked.MARKS:  # all but the work of the springs, which changes from record to record, and the count that stops a run
            assert len(got) == len(result.energy["time"]) and all(np.array_equal(value, Marked.MARKS[key]) for value in got), key
    assert tuple(energy) == CONTACT_ENERGY_KEYS and {"time", *history} == set(CONTACT_HISTORY_KEYS)
    assert result.contact["impulse_every_step"] is True
    assert any(f"{Marked.MARKS[RELEASED]} node(s) went deeper" in note for note in result.notes)  # the largest ``released`` is named


class Asked:
    """A report that is an object, and notes which of its attributes are read."""

    def __init__(self, **values):
        self.__dict__.update(_values=values, _asked=[])

    def __getattr__(self, name):  # only what is not in ``__dict__`` comes here: every name of ``values``, and any other
        if name.startswith("_"):
            raise AttributeError(name)
        self._asked.append(name)
        if name not in self._values:
            raise AttributeError(name)
        return self._values[name]


def reporting(cls, report):
    """The stand-in ``cls`` with the given report."""
    def start(self, *arguments, **keywords):
        cls.__init__(self, *arguments, **keywords)
        self.report = report

    return type("Reporting", (cls,), {"__init__": start})


@pytest.mark.parametrize("scheme, wording", [("points", "contact point(s)"), ("nodes", "node(s)"), (None, "node(s)")])
def test_the_solver_reads_of_a_report_the_attributes_the_contract_names(scheme, wording):
    assert "points" in SCHEMES
    said = "a sentence of the contact object"
    report = Asked(notes=[said]) if scheme is None else Asked(notes=[said], scheme=scheme)
    result = run_explicit(block(), {1: MAT}, contact=noting([], reporting(Marked, report)), device="cpu", **COMMON)
    assert set(report._asked) == set(contract.REPORT_ATTRIBUTES)
    assert said in result.notes and result.contact["report"] is report
    # the record of ``Marked`` has contacts deeper than the cut-off depth: the note on them takes its wording from the scheme
    assert [note for note in result.notes if "went deeper" in note] == [
        f"{Marked.MARKS[RELEASED]} {wording} went deeper than the contact's cut-off depth and got no force: they are passing through a surface."]
    # without any such contact the scheme is not looked for
    report = Asked(notes=[said], scheme="points")
    result = run_explicit(block(), {1: MAT}, contact=noting([], reporting(Bare, report)), device="cpu", **COMMON)
    assert report._asked == ["notes"] and said in result.notes and not any("went deeper" in note for note in result.notes)


def test_of_a_report_that_is_a_dict_the_solver_reads_the_notes_alone():
    said, read = "a sentence of the contact object", set()
    report = Read({"notes": [said], "scheme": "points"}, read)
    result = run_explicit(block(), {1: MAT}, contact=noting([], reporting(Marked, report)), device="cpu", **COMMON)
    assert read == {"notes"} and said in result.notes and result.contact["report"] is report
    assert any(f"{Marked.MARKS[RELEASED]} node(s) went deeper" in note for note in result.notes)  # the key ``scheme`` of a dict is not read


def test_the_last_record_is_in_the_meta_of_every_stored_step_as_the_contract_says():
    result = run_explicit(block(), {1: MAT}, contact=noting([], Marked), device="cpu", **COMMON)
    energies = [row.goes_to.partition(": ")[2] for row in contract.RECORD_KEYS.values() if row.goes_to.startswith("energy: ")]
    assert len(result.steps) == 3 and tuple(energies) == CONTACT_ENERGY_KEYS
    for step in result.steps:
        at = int(np.flatnonzero(result.energy["time"] == step.value)[0])  # a stored step is a record too
        for name in energies:
            assert step.meta[name] == result.energy[name][at], name
        assert step.meta["contact_work"] != 0.0 or at == 0  # the springs of the stand-in have done work by then
        assert tuple(step.meta["contact"]) == contract.STORED_STEP_KEYS
        for key in contract.STORED_STEP_KEYS:
            value = step.meta["contact"][key]
            assert isinstance(value, list) == (contract.RECORD_KEYS[key].unit == "N"), key  # the forces as lists
            assert np.array_equal(value, Marked.MARKS[key]), key


def test_a_record_with_the_needed_keys_alone_is_enough_and_the_solver_takes_what_the_contract_says():
    made = []
    result = run_explicit(block(), {1: MAT}, contact=noting(made, Bare), device="cpu", **COMMON)
    assert made[0].read == read_by_the_solver() - set(STOP_REASONS)  # it asked for the others, and went without
    for key, row in contract.RECORD_KEYS.items():
        place, _, name = row.goes_to.partition(": ")
        if not place or row.without == contract.NEEDED:
            continue
        got, records = {"energy": result.energy, "contact": result.contact}[place][name], len(result.energy["time"])
        if row.without == "0":  # one zero for every record
            assert np.shape(got) == (records,) and not np.any(got), key
        elif row.without == "no rows":
            assert np.shape(got) == (records, 0, 3), key
        else:  # an impulse: summed from forces that have no rows here, and the result says that it was not summed in every step
            assert row.without == contract.FROM_FORCES and key in contract.IMPULSES, key
            assert np.shape(got) == (records, 0, 3) and result.contact["impulse_every_step"] is False

    # and a key the contract calls needed is one the run does not do without: every other key is there, and it stops
    needed = [key for key, row in contract.RECORD_KEYS.items() if row.without == contract.NEEDED]
    assert needed
    for key in needed:
        with pytest.raises(KeyError, match=key):
            run_explicit(block(), {1: MAT}, contact=noting([], without(key)), device="cpu", **COMMON)


def test_a_run_that_stops_for_a_missed_contact_takes_a_reason_the_record_leaves_out_as_the_contract_says():
    """The keys the solver reads only to say why it stops have no place in a result, so the run above does not show what
    is taken without them. The error of the stop does: it has each of them in its details."""
    made = []
    with pytest.raises(SolverError) as stopped:
        run_explicit(block(), {1: MAT}, contact=noting(made, Unexplained), device="cpu", **COMMON)
    assert stopped.value.code == "contact_search" and stopped.value.details[MISSED] == Unexplained.missed
    assert STOP_REASONS and made[0].read == read_by_the_solver()  # it asked for every one of them, and went without
    for key in STOP_REASONS:
        assert contract.RECORD_KEYS[key].without == "0", key
        assert stopped.value.details[key] == 0 and isinstance(stopped.value.details[key], int), key


class Pushing(FakeContact):
    """The springs of ``FakeContact`` with a record of one wall and one pair: forces that grow from record to record, and
    impulses that are not what those forces add up to. ``left_out`` names one key the record goes without: in every record, or
    in the one record ``only_in`` counts from 1."""

    left_out, only_in = "", 0
    FORCES = {key: np.array([[1.0 * n, -2.0 * n, 0.25]]) for n, key in enumerate(contract.IMPULSES.values(), start=1)}
    GIVEN = {key: np.array([[10.0 * n, 0.5, -3.0]]) for n, key in enumerate(contract.IMPULSES, start=1)}

    def record(self):
        self.records = getattr(self, "records", 0) + 1
        forces = {key: self.records * row for key, row in self.FORCES.items()}
        short = self.left_out if self.only_in in (0, self.records) else ""
        return {key: value for key, value in (super().record() | forces | self.GIVEN).items() if key != short}


@pytest.mark.parametrize("left_out, only_in", [("", 0), *((key, 0) for key in contract.IMPULSES), (next(iter(contract.IMPULSES)), 2)])
def test_the_solver_takes_the_two_impulses_from_the_record_together_or_not_at_all(left_out, only_in):
    short = type("Short", (Pushing,), {"left_out": left_out, "only_in": only_in})  # one key out of every record, or of the second alone
    result = run_explicit(block(), {1: MAT}, contact=noting([], short), device="cpu", **COMMON)
    time = result.contact["time"]
    assert len(time) >= 3 and result.contact["impulse_every_step"] is (not left_out)
    assert {key for key, row in contract.RECORD_KEYS.items() if row.without == contract.FROM_FORCES} == set(contract.IMPULSES)
    for key, force in contract.IMPULSES.items():
        seen, pushed = result.contact[key], result.contact[force]
        assert all(np.array_equal(pushed[i], (i + 1) * Pushing.FORCES[force]) for i in range(len(time)))  # the forces as they were given
        if not left_out:  # both impulses in every record: each as the contact object gave it
            assert all(np.array_equal(value, Pushing.GIVEN[key]) for value in seen), key
            continue
        # one is missing: both are summed from the forces at the records by the trapezoid rule, also the one that was given
        summed = np.zeros((1, 3))
        assert np.array_equal(seen[0], summed), key
        for i in range(1, len(time)):
            summed = summed + 0.5 * (pushed[i] + pushed[i - 1]) * (time[i] - time[i - 1])
            np.testing.assert_allclose(seen[i], summed, rtol=1e-12, err_msg=key)  # measured: the same bits
        assert np.abs(seen[-1] - Pushing.GIVEN[key]).min() > 0.4  # N s: nowhere near what the contact object gave


def test_a_wall_impulse_is_taken_from_a_record_whose_pair_impulse_has_no_rows():
    class WallsOnly(Pushing):
        def record(self):
            return super().record() | dict.fromkeys(list(contract.IMPULSES.items())[1], np.zeros((0, 3)))

    result = run_explicit(block(), {1: MAT}, contact=noting([], WallsOnly), device="cpu", **COMMON)
    of_walls, of_pairs = contract.IMPULSES
    assert result.contact["impulse_every_step"] is True and result.contact[of_pairs].shape == (len(result.contact["time"]), 0, 3)
    assert all(np.array_equal(value, Pushing.GIVEN[of_walls]) for value in result.contact[of_walls])


def test_stiffness_damping_brings_one_more_call_before_the_first_chunk():
    mesh, beta, made = block(), 1.0e-8, []

    def build(mesh, materials, **given):
        made.append(Noting(build_contact(mesh, materials, **given), given))
        return made[-1]

    setup = ContactSetup(walls=(RigidWall((0.0, 0.0, -1.0e-3), (0.0, 0.0, 1.0)),), builder=build)
    common = dict(duration=1.0e-6, output_interval=1.0e-6, dtype="float64", device="cpu")
    run_explicit(mesh, {1: MAT}, contact=setup, options=ExplicitOptions(stiffness_damping=beta), **common)
    assert made[0].asked[:3] == ["set_stiffness_damping", "set_stiffness_damping", "force"]  # looked for, then called
    assert made[0].calls[:2] == [("set_stiffness_damping", beta), ("begin_chunk", 0.0, 0)]
    assert set(made[0].asked) == names_of(contract.ContactObject) | names_of(contract.WithStiffnessDamping)
    run_explicit(mesh, {1: MAT}, contact=setup, **common)
    assert "set_stiffness_damping" not in made[1].asked  # without that damping the call is not looked for
    # a contact object without the call is refused in such a run, by name, before anything else is asked of it
    with pytest.raises(NotSupportedError) as refused:
        run_explicit(mesh, {1: MAT}, contact=noting(made), options=ExplicitOptions(stiffness_damping=beta), **common)
    assert refused.value.code == "contact_stiffness_damping" and made[2].asked == ["set_stiffness_damping"]
