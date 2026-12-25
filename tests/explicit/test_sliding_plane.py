"""Frictionless supports on flat faces of any direction: nodes of the explicit engine that slide in a plane fixed in space.

The engine against itself with the same block square to the axes (where the support is a held component); against the
closed forms of a confined block and of a block on a slope; the bookkeeping of nodes in several planes; and the
``Frictionless`` support of a study on an inclined face.
"""

import dataclasses
import math

import numpy as np
import pytest
from explicit_cases import face_traction, material, rotation

from fea.core.errors import InputError
from fea.core.geometry import BodiesById, FacesById
from fea.core.study import (
    Amplitude,
    Displacement,
    ForceLoad,
    Frictionless,
    MaterialAssignment,
    NonlinearOptions,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import (
    ExplicitOptions,
    PrescribedMotion,
    SlidingPlane,
    lumped_mass,
    run_explicit,
    run_explicit_study,
    supported,
)
from fea.explicit.solver import _sliding

pytestmark = pytest.mark.gpu

E, NU, RHO = 200e9, 0.3, 7800.0
MAT = material(E=E, nu=NU, rho=RHO)
#: The modulus of a strain in one direction with none across it, lambda + 2 mu.
CONFINED = E * (1.0 - NU) / ((1.0 + NU) * (1.0 - 2.0 * NU))
NO_VISCOSITY = {"bulk_viscosity_linear": 0.0, "bulk_viscosity_quadratic": 0.0}
X0, X1, Y0, Y1, Z0, Z1 = (BOX_FACES[name] for name in ("x0", "x1", "y0", "y1", "z0", "z1"))
AXES = np.eye(3)
#: A turn that leaves no face of a box square to an axis.
TURN = rotation((1.0, 2.0, -0.5), np.deg2rad(37.0))

#: The tilted block against the square one, over the largest value of each field (measured, double precision:
#: displacement 2e-15, velocity 3e-13, reaction force 1.5e-13, acceleration 3e-12; single: 1e-7, 4e-6, 2e-6, 7e-5).
SAME_TOL = {"float64": 1e-10, "float32": 5e-4}
#: Motion along the normal of a plane over the largest motion, and the part of a support force that is not along the
#: normal over the force (measured: 9e-16 in double precision; in single 1e-10 for the motion, 2e-16 for the force).
ON_PLANE_TOL = {"float64": 1e-13, "float32": 1e-8}
#: The confined block at rest against its closed form: displacement field, support forces, work and strain energy
#: (measured: 5e-13 in double precision, 1.3e-7 in single).
CONFINED_TOL = {"float64": 1e-10, "float32": 5e-6}
#: The block on the slope: place and speed of the centre of mass along the slope (measured: 5e-15 in double precision,
#: 1.2e-8 in single), and the support force once the ringing has died away (measured: 1e-8 and 4e-7).
SLOPE_TOL = {"float64": 1e-12, "float32": 2e-7}
SLOPE_FORCE_TOL = {"float64": 1e-6, "float32": 1e-5}


def tilted(mesh, turn=TURN):
    return dataclasses.replace(mesh, nodes=mesh.nodes @ turn.T)


def smooth_field(mesh):
    x = mesh.nodes / np.ptp(mesh.nodes, axis=0).max()
    return np.column_stack([np.sin(2 * x[:, 1]) + x[:, 2] ** 2, np.cos(3 * x[:, 0]) * x[:, 2], x[:, 0] * x[:, 1] + np.sin(x[:, 2])])


# ------------------------------------------------------------------------------------------ the bookkeeping
def test_the_planes_of_a_node_leave_what_it_is_free_to_do():
    """One plane leaves a node its plane, two planes their line, three nothing; a held component counts as a plane square
    to its axis, and a plane given twice counts once."""
    n1 = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    n2 = np.array([0.0, math.sin(1.0), math.cos(1.0)])
    mask = np.zeros(8, np.int32)
    mask[5], mask[6] = 4, 1  # node 5: z is fixed; node 6: x follows a prescribed motion
    moved = np.full((8, 3), -1, np.int32)
    moved[6, 0] = 0
    planes = [SlidingPlane(nodes=[0, 1, 2, 5], normal=3.0 * n1), SlidingPlane(nodes=[1, 2, 0, 0], normal=-n1), SlidingPlane(nodes=[1, 2], normal=n2),
              SlidingPlane(nodes=[2], normal=[0.3, -0.2, 0.9]), SlidingPlane(nodes=[6], normal=[0.0, 1.0, 1.0])]
    nodes, keep = _sliding(8, planes, mask, moved)
    assert nodes.tolist() == [0, 1, 5, 6] and mask.tolist() == [0, 0, 7, 0, 0, 4, 1, 0]  # node 2 has nothing left: it is fixed
    line = np.cross(n1, n2) / np.linalg.norm(np.cross(n1, n2))
    assert np.allclose(keep[0], np.eye(3) - np.outer(n1, n1), rtol=0.0, atol=1e-15)
    assert np.allclose(keep[1], np.outer(line, line), rtol=0.0, atol=1e-15)
    assert np.allclose(keep[2], np.outer([1.0, -1.0, 0.0], [1.0, -1.0, 0.0]) / 2.0, rtol=0.0, atol=1e-15)  # along the plane, and not in z
    assert np.allclose(keep[3], [[1.0, 0.0, 0.0], [0.0, 0.5, -0.5], [0.0, -0.5, 0.5]], rtol=0.0, atol=1e-15)  # the moved x is left alone
    for matrix in keep:  # each is a projection
        assert np.allclose(matrix @ matrix, matrix, rtol=0.0, atol=1e-15) and np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-15)
    assert _sliding(8, None, mask, moved)[0].size == 0


def test_what_a_sliding_plane_cannot_be_is_refused():
    mesh = box_mesh((0.1, 0.08, 0.06), (1, 1, 1))
    on = mesh.face_nodes(X0)

    def run(**given):
        return run_explicit(mesh, {1: MAT}, duration=1e-6, output_interval=1e-6, **given)

    for plane, words in ((SlidingPlane(nodes=on, normal=(0.0, 0.0, 0.0)), "not all zero"), (SlidingPlane(nodes=on, normal=(1.0, float("nan"), 0.0)), "finite"),
                         (SlidingPlane(nodes=on, normal=(1.0, 0.0)), "three"), (SlidingPlane(nodes=[mesh.n_nodes], normal=(1.0, 0.0, 0.0)), "outside"),
                         ("x0", "SlidingPlane records")):
        with pytest.raises(InputError, match=words):
            run(sliding=plane)
    # a prescribed motion across the plane contradicts it; one within the plane goes with it
    pushed = PrescribedMotion(dofs=3 * on, amplitude=lambda t: t, scale=1.0)
    with pytest.raises(InputError) as info:
        run(sliding=SlidingPlane(nodes=on, normal=(1.0, 1.0, 0.0)), prescribed=pushed)
    assert info.value.code == "sliding_plane_prescribed"
    assert run(sliding=SlidingPlane(nodes=on, normal=(0.0, 1.0, 1.0)), prescribed=pushed).n_steps > 0


# ------------------------------------------------------------------------------------------ against the block square to the axes
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("model", ["linear", "neo_hookean"])
def test_a_tilted_block_moves_as_the_same_block_square_to_the_axes(model, dtype):
    """A block that slides on two of its faces, loaded on a third and started with a velocity field. Square to the axes
    the supports are held components (the engine's fixed dofs); turned by 37 degrees about a skew axis they are sliding
    planes, and every result must be the turned result of the square block. The nodes of the edge the two faces share
    are in both planes and slide along the edge."""
    mesh = box_mesh((0.1, 0.08, 0.06), (3, 2, 2))
    on_x, on_y = mesh.face_nodes(X0), mesh.face_nodes(Y0)
    load = face_traction(mesh, X1, (-4.0e7, 2.0e7, 1.0e7))
    start = 2.0 * smooth_field(mesh)
    start[on_x, 0] = 0.0
    start[on_y, 1] = 0.0
    still = run_explicit(mesh, {1: MAT}, duration=1e-9, output_interval=1e-9, dtype="float64", options=ExplicitOptions(material_model=model, **NO_VISCOSITY))
    dt, steps = 0.8 * still.stable_dt_estimate, 400
    options = ExplicitOptions(material_model=model, dt_fixed=dt, **NO_VISCOSITY)
    square = run_explicit(mesh, {1: MAT}, duration=steps * dt, f_ext=load, fixed_dofs=np.concatenate([3 * on_x, 3 * on_y + 1]), initial_velocity=start,
                          output_interval=steps * dt / 4.0, dtype=dtype, options=options)
    planes = [SlidingPlane(nodes=on_x, normal=TURN @ AXES[0]), SlidingPlane(nodes=on_y, normal=-5.0 * (TURN @ AXES[1]))]  # any length, either side
    turned = run_explicit(tilted(mesh), {1: MAT}, duration=steps * dt, f_ext=load @ TURN.T, sliding=planes, initial_velocity=start @ TURN.T,
                          output_interval=steps * dt / 4.0, dtype=dtype, options=options)
    assert turned.n_steps == square.n_steps == steps
    for name in ("displacement", "velocity", "acceleration", "reaction_force"):
        expect = np.array([s.node_fields[name] for s in square.steps])
        found = np.array([s.node_fields[name] @ TURN for s in turned.steps])  # turned back
        assert np.abs(found - expect).max() / np.abs(expect).max() < SAME_TOL[dtype], name
    for key in ("kinetic", "strain", "external"):
        assert np.allclose(turned.energy[key], square.energy[key], rtol=10.0 * SAME_TOL[dtype], atol=0.0), key
    # on the planes: no motion along the normal, and a support force that has nothing but the normal
    last = turned.steps[-1].node_fields
    normal = TURN @ AXES[0]
    assert np.abs(last["displacement"][on_x] @ normal).max() / np.abs(last["displacement"]).max() < ON_PLANE_TOL[dtype]
    assert np.abs(last["velocity"][on_x] @ normal).max() / np.abs(last["velocity"]).max() < ON_PLANE_TOL[dtype]
    alone = np.setdiff1d(on_x, on_y)  # the nodes that are in this plane only
    force = last["reaction_force"][alone]
    assert np.abs(force).max() > 0.0 and np.abs(force - np.outer(force @ normal, normal)).max() / np.abs(force).max() < ON_PLANE_TOL[dtype]
    free = np.setdiff1d(np.arange(mesh.n_nodes), np.union1d(on_x, on_y))
    assert not last["reaction_force"][free].any()
    if model == "linear":  # the supports do no work: the energy of the scheme stays what it was
        assert turned.energy["leapfrog_balance_error"].max() < 100.0 * ON_PLANE_TOL[dtype]


def test_a_motion_within_the_plane_is_followed_while_the_node_stays_on_the_plane():
    """A face that slides on its plane and is dragged along it by a prescribed motion, tilted about the axis of that
    motion: the same as a face square to x with x held and z moved."""
    turn = rotation((0.0, 0.0, 1.0), np.deg2rad(30.0))
    mesh = box_mesh((0.1, 0.08, 0.06), (3, 2, 2))
    on = mesh.face_nodes(X0)
    duration = 2.0e-5

    def drag(t):
        return 1.0e-5 * math.sin(math.pi * t / duration) ** 2

    def run(mesh, **held):
        return run_explicit(mesh, {1: MAT}, duration=duration, prescribed=PrescribedMotion(dofs=3 * on + 2, amplitude=drag, scale=1.0),
                            output_interval=duration / 4.0, dtype="float64", options=ExplicitOptions(**NO_VISCOSITY), **held)

    square = run(mesh, fixed_dofs=3 * on)
    turned = run(tilted(mesh, turn), sliding=SlidingPlane(nodes=on, normal=turn @ AXES[0]))
    for name in ("displacement", "velocity", "reaction_force"):
        expect = np.array([s.node_fields[name] for s in square.steps])
        found = np.array([s.node_fields[name] @ turn for s in turned.steps])
        assert np.abs(found - expect).max() / np.abs(expect).max() < SAME_TOL["float64"], name
    moved = turned.steps[2].node_fields["displacement"][on]
    assert np.allclose(moved[:, 2], drag(turned.steps[2].value), rtol=1e-12, atol=0.0) and np.abs(moved @ (turn @ AXES[0])).max() < 1e-18


# ------------------------------------------------------------------------------------------ against closed forms
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_confined_block_rests_on_the_stretch_of_the_confined_modulus(dtype):
    """A tilted block whose four sides and bottom slide on their planes, pulled at the top by a traction p that is there
    at once, with critical mass damping in its first mode. It can only strain along its axis, so it comes to rest with
    the stretch p L / (lambda + 2 mu). The bottom carries the whole force, each side the pressure nu / (1 - nu) p that
    keeps it from narrowing, and the damping took half the work."""
    length, side, p = 0.1, 0.05, 3.0e7
    mesh = box_mesh((length, side, side), (6, 2, 2))
    planes = [SlidingPlane(nodes=mesh.face_nodes(face), normal=TURN @ AXES[axis]) for face, axis in ((X0, 0), (Y0, 1), (Y1, 1), (Z0, 2), (Z1, 2))]
    first = 0.5 * math.pi * math.sqrt(CONFINED / RHO) / length  # the first frequency along the axis, rad/s
    duration = 34.0 / first  # exp(-34) is left
    result = run_explicit(tilted(mesh), {1: MAT}, duration=duration, f_ext=face_traction(mesh, X1, (p, 0.0, 0.0)) @ TURN.T, sliding=planes,
                          output_interval=duration, dtype=dtype, options=ExplicitOptions(mass_damping=2.0 * first, **NO_VISCOSITY))
    last, energy = result.steps[-1].node_fields, result.energy
    force, stretch = p * side**2, p * length / CONFINED
    moved = last["displacement"] @ TURN  # in the axes of the block
    assert np.abs(moved - np.outer(mesh.nodes[:, 0], [stretch / length, 0.0, 0.0])).max() / stretch < CONFINED_TOL[dtype]
    held = last["reaction_force"] @ TURN
    assert held[mesh.face_nodes(X0), 0].sum() == pytest.approx(-force, rel=CONFINED_TOL[dtype])
    squeeze = NU / (1.0 - NU) * p * length * side  # what a side carries: it keeps the block from narrowing, so it pulls outwards
    assert held[mesh.face_nodes(Y0), 1].sum() == pytest.approx(-squeeze, rel=CONFINED_TOL[dtype])
    assert held[mesh.face_nodes(Z1), 2].sum() == pytest.approx(squeeze, rel=CONFINED_TOL[dtype])
    assert energy["external"][-1] == pytest.approx(force * stretch, rel=CONFINED_TOL[dtype])
    assert energy["strain"][-1] == pytest.approx(0.5 * force * stretch, rel=CONFINED_TOL[dtype])
    # the loss to mass damping is added up step by step from the velocity of the half step: 7e-5 off at this step
    assert energy["damping"][-1] == pytest.approx(0.5 * force * stretch, rel=1e-3)
    assert energy["kinetic"][-1] < 1e-12 * force * stretch


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_block_on_a_slope_slides_with_g_sin_and_presses_with_g_cos(dtype):
    """A block whose bottom slides on a plane tilted by 25 degrees, under gravity: the support has no force along the
    slope, so the centre of mass goes down the slope with g sin(theta), exactly, while the block rings on the plane.
    Stiffness damping calms the ringing and leaves the slide alone; the support then carries m g cos(theta), and the
    block has sagged onto the plane by about rho g cos(theta) h^2 / (3 E), the sag of a column under its own weight."""
    theta, g = np.deg2rad(25.0), np.array([0.0, 0.0, -9.81])
    turn = rotation((0.0, 1.0, 0.0), theta)
    normal = turn @ AXES[2]
    mesh = box_mesh((0.03, 0.02, 0.02), (3, 2, 2))
    mass = lumped_mass(mesh, {1: MAT})
    first = 0.5 * math.pi * math.sqrt(E / RHO) / 0.02  # the block ringing on the plane, rad/s
    duration = 30.0 / (0.5 * first)
    result = run_explicit(tilted(mesh, turn), {1: MAT}, duration=duration, sliding=SlidingPlane(nodes=mesh.face_nodes(Z0), normal=normal),
                          output_interval=duration / 4.0, dtype=dtype,
                          options=ExplicitOptions(body_acceleration=g, stiffness_damping=1.0 / first, **NO_VISCOSITY))
    along = g - (g @ normal) * normal  # the part of gravity along the slope
    assert np.linalg.norm(along) == pytest.approx(9.81 * math.sin(theta), rel=1e-12)
    in_plane = np.eye(3) - np.outer(normal, normal)
    for step in result.steps[1:]:
        centre = (mass[:, None] * step.node_fields["displacement"]).sum(axis=0) / mass.sum()
        speed = (mass[:, None] * step.node_fields["velocity"]).sum(axis=0) / mass.sum()
        assert np.abs(in_plane @ centre - 0.5 * along * step.value**2).max() / np.linalg.norm(0.5 * along * step.value**2) < SLOPE_TOL[dtype]
        assert np.abs(in_plane @ speed - along * step.value).max() / np.linalg.norm(along * step.value) < SLOPE_TOL[dtype]
    held = result.steps[-1].node_fields["reaction_force"].sum(axis=0)
    assert held @ normal == pytest.approx(mass.sum() * 9.81 * math.cos(theta), rel=SLOPE_FORCE_TOL[dtype])
    assert np.linalg.norm(held - (held @ normal) * normal) < ON_PLANE_TOL["float64"] * np.linalg.norm(held)
    # the sag of the centre of mass: 1.7 % less than that of a column that is free to widen at its foot, which this one,
    # held flat on the plane, is not quite
    sag = -(centre @ normal) / (RHO * 9.81 * math.cos(theta) * 0.02**2 / (3.0 * E))
    assert sag == pytest.approx(0.983, abs=0.005)
    assert result.energy["balance_error"].max() < 1e-5  # measured: 5e-7


# ------------------------------------------------------------------------------------------ the study
def event(vector, **fields) -> StudySpec:
    faces = lambda *ids: FacesById(ids=list(ids))  # noqa: E731
    fields.setdefault("supports", [Frictionless(faces=faces(X0)), Frictionless(faces=faces(Y0))])
    return StudySpec(
        name="sliding", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="steel")],
        loads=[ForceLoad(faces=faces(X1), vector=tuple(float(x) for x in vector))],
        transient=TransientOptions(scheme="explicit", duration=4.0e-5, output_interval=1.0e-5), nonlinear=NonlinearOptions(large_deformation=False),
        solver=SolverOptions(precision="double", extra=fields.pop("extra", {})), **fields)


def test_a_frictionless_support_on_an_inclined_face_runs_as_a_study():
    """``Frictionless`` on a flat face of any direction: the study of a tilted block gives the turned results of the
    study of the block square to the axes (where the support is a held component)."""
    mesh = box_mesh((0.1, 0.05, 0.05), (4, 2, 2))
    push = np.array([-3.0e4, 1.0e4, 2.0e4])
    square = run_explicit_study(mesh, event(push), {1: MAT})
    study = event(TURN @ push)
    assert supported(study, mesh=tilted(mesh), materials={1: MAT}) == (True, "")
    turned = run_explicit_study(tilted(mesh), study, {1: MAT})
    assert len(turned.steps) == len(square.steps) == 5
    for name in ("displacement", "reaction_force"):
        expect = np.array([s.node_fields[name] for s in square.steps])
        found = np.array([s.node_fields[name] @ TURN for s in turned.steps])
        assert np.abs(found - expect).max() / np.abs(expect).max() < 1e-6, name  # the two runs choose their steps from their own sums
    assert np.allclose(np.asarray(turned.summary["reaction_force"]) @ TURN, square.summary["reaction_force"], rtol=1e-6, atol=1e-6 * np.linalg.norm(push))
    on = mesh.face_nodes(X0)
    assert np.abs(turned.steps[-1].node_fields["displacement"][on] @ (TURN @ AXES[0])).max() < 1e-18


def test_a_start_velocity_into_an_inclined_support_is_left_out_and_said():
    mesh = box_mesh((0.1, 0.05, 0.05), (2, 1, 1))
    study = event((0.0, 0.0, 0.0), supports=[Frictionless(faces=FacesById(ids=[X0]))], extra={"explicit_initial_velocity": [3.0, 0.0, 0.0]})
    result = run_explicit_study(tilted(mesh), study, {1: MAT})
    assert any("left out in the directions that supports hold" in note for note in result.provenance.notes)
    normal = TURN @ AXES[0]
    first = result.steps[0].node_fields["velocity"]
    on = mesh.face_nodes(X0)
    assert np.abs(first[on] @ normal).max() < 1e-15
    assert np.allclose(first[on], [3.0, 0.0, 0.0] - 3.0 * normal[0] * normal, rtol=0.0, atol=1e-14)
    off = np.setdiff1d(np.arange(mesh.n_nodes), on)
    assert np.array_equal(first[off], np.tile([3.0, 0.0, 0.0], (off.size, 1)))


def test_a_support_that_moves_a_sliding_face_off_its_plane_is_an_input_error():
    mesh = box_mesh((0.1, 0.05, 0.05), (2, 1, 1))
    about_z = rotation((0.0, 0.0, 1.0), np.deg2rad(30.0))
    faces = FacesById(ids=[X0])
    across = event((0.0, 0.0, 0.0), supports=[Frictionless(faces=faces), Displacement(faces=faces, ux=1.0e-5)])
    ok, reason = supported(across, mesh=tilted(mesh, about_z), materials={1: MAT})
    assert not ok and "two supports ask for different displacements" in reason
    with pytest.raises(InputError) as info:
        run_explicit_study(tilted(mesh, about_z), across, {1: MAT})
    assert info.value.code == "conflicting_constraints"
    # along the plane the two go together (the face is tilted about z, and moved in z over the time of the event)
    within = event((0.0, 0.0, 0.0), supports=[Frictionless(faces=faces), Displacement(faces=faces, uz=1.0e-5, amplitude="ramp")],
                   amplitudes=[Amplitude(name="ramp", points=[(0.0, 0.0), (4.0e-5, 1.0)])])
    assert supported(within, mesh=tilted(mesh, about_z), materials={1: MAT}) == (True, "")
    moved = run_explicit_study(tilted(mesh, about_z), within, {1: MAT}).steps[-1].node_fields["displacement"][mesh.face_nodes(X0)]
    assert np.allclose(moved[:, 2], 1.0e-5, rtol=1e-12, atol=0.0) and np.abs(moved @ (about_z @ AXES[0])).max() < 1e-18
