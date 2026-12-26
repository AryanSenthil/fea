"""The contract between the explicit solver and a contact object (``fea.explicit.contact_contract``), held against the
code: the calls, the state and the record of the contact module in both schemes and of the two stand-ins of the tests,
and what ``run_explicit`` takes from a contact object that notes what it is asked for. The names of the calls, of the
state arrays and of the record keys are read from the contract and not written here a second time: one that changes in
the code or in the contract and not in both fails.
"""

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


def falling(scheme: str, chunk: int = 8) -> Particles:
    """The loose masses of ``stacked``: the upper ones fly into the lower ones at a slant, the lower ones are pressed on a wall
    that moves sideways under them. One surface pair and one wall, both with friction."""
    mesh = stacked()
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[body_nodes(mesh, 1)] = (40.0, -25.0, -90.0)
    return Particles(mesh, pairs=[PAIR], walls=[BELT], velocity=v0, gravity=(0.0, 0.0, -GRAVITY), chunk=chunk,
                     options=ContactOptions(scheme=scheme))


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


# ------------------------------------------------------------------------------------------------ the rollback
#: Steps after the chunk that was taken twice at which a run is looked at again: what was restored wrongly may show only when a
#: contact that was passed over closes again.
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
#: detour: at the end of the repeated chunk the stored energy of the record 3.4e-3 too high and the work of the wall 8.4e-3,
#: displacement, velocity and nodal forces still the same bits; 10 steps on, with 40 of those points closed again, the nodal
#: force off by 5.4 N of 2140 N and the displacement by 8.5e-9 m of 1.1e-3 m; 30 steps on by 11 N of 2030 N and 7.9e-8 m. That
#: is why the cases below look again ``LATER``.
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


def test_a_record_with_the_needed_keys_alone_is_enough_and_the_solver_takes_what_the_contract_says():
    made = []
    result = run_explicit(block(), {1: MAT}, contact=noting(made, Bare), device="cpu", **COMMON)
    assert made[0].read == read_by_the_solver() - set(STOP_REASONS)  # it asked for the others, and went without
    for key, row in contract.RECORD_KEYS.items():
        place, _, name = row.goes_to.partition(": ")
        if not place or row.without == contract.NEEDED:
            continue
        got = {"energy": result.energy, "contact": result.contact}[place][name]
        if row.without == "0":
            assert not np.any(got), key
        elif row.without == "no rows":
            assert got.shape == (len(result.energy["time"]), 0, 3), key
        else:  # an impulse is then summed from the forces at the records, and the result says so
            assert row.without == f"summed from {key.replace('impulse', 'force')} at the records"
            assert got.shape == (len(result.energy["time"]), 0, 3) and result.contact["impulse_every_step"] is False

    # and a key the contract calls needed is one the run does not do without: every other key is there, and it stops
    needed = [key for key, row in contract.RECORD_KEYS.items() if row.without == contract.NEEDED]
    assert needed
    for key in needed:
        with pytest.raises(KeyError, match=key):
            run_explicit(block(), {1: MAT}, contact=noting([], without(key)), device="cpu", **COMMON)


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
