"""Moment loads, temperature fields, start velocities and body means against closed forms.

The straight-sided box holds any quadratic displacement exactly, so for pure bending and for free expansion under a
linear temperature the test is ``K u_exact = f`` to round-off: no solve, no mesh error to argue about.
"""

import numpy as np
import pytest

from fea.core.errors import InputError, MeshError, NotSupportedError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import ResultStep
from fea.core.study import StudySpec
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import loads
from fea.fem.assembly import assemble_mass, assemble_stiffness
from fea.fem.recovery import strain_stress_ip
from fea.studies.run import run_study

E, NU, ALPHA, RHO, T_REF = 70e9, 0.33, 23e-6, 2700.0, 293.15
ALU = Material(name="alu", youngs_modulus=E, poisson_ratio=NU, density=RHO, thermal_expansion=ALPHA)
X0, X1 = BOX_FACES["x0"], BOX_FACES["x1"]
#: Two sums of the same quadrature, or a state the elements hold exactly.
ROUND_OFF = 1e-10
#: Hollow shaft with 24 curved elements round the circle, twist against closed form (measured 4.2e-4; 4.8e-3 with
#: 12 and 9.7e-5 with 36, so it falls by more than ``TWIST_GAIN`` from 12 to 24).
TWIST_TOL, TWIST_GAIN = 1e-3, 8.0


def ids(*n):
    return {"by": "id", "ids": list(n)}


def study(kind="static", **changes) -> StudySpec:
    base = {"name": "s", "type": kind, "materials": [{"material": ALU.model_dump(), "bodies": ids(1)}], "reference_temperature": T_REF}
    if kind == "dynamic":
        base["transient"] = {"duration": 1.0}
    return StudySpec.model_validate({**base, **changes})


def two_boxes(gap: float) -> Mesh:
    """Two unit boxes along x, bodies 1 and 2: sharing the nodes between them at ``gap`` 0, apart otherwise."""
    a, b = box_mesh((1, 1, 1), (2, 2, 2)), box_mesh((1, 1, 1), (2, 2, 2), origin=(1.0 + gap, 0, 0), body=2)
    nodes = np.vstack([a.nodes, b.nodes])
    if gap == 0.0:
        nodes, new = np.unique(np.round(nodes, 12), axis=0, return_inverse=True)
        new = new.ravel()
    else:
        new = np.arange(len(nodes))
    shift = len(a.nodes)
    mesh = Mesh(nodes, np.vstack([new[a.tets], new[b.tets + shift]]), np.concatenate([a.tet_body, b.tet_body]),
                np.vstack([new[a.tris], new[b.tris + shift]]), np.concatenate([a.tri_face, b.tri_face + 6]),
                np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]), np.concatenate([a.tri_local, b.tri_local]))
    mesh.validate()
    return mesh


def hollow_shaft(r_in=0.03, r_out=0.05, length=0.2, refine=1) -> Mesh:
    """A tube about z with curved elements: a box wrapped round, with its two end planes merged. Ends are 5 and 6."""
    box = box_mesh((1.0, 1.0, length), (refine, 12 * refine, 5 * refine))
    r, a = r_in + (r_out - r_in) * box.nodes[:, 0], 2 * np.pi * box.nodes[:, 1]
    x = np.column_stack([r * np.cos(a), r * np.sin(a), box.nodes[:, 2]])
    _, first, new = np.unique(np.round(x, 10), axis=0, return_index=True, return_inverse=True)
    keep = ~np.isin(box.tri_face, (BOX_FACES["y0"], BOX_FACES["y1"]))
    mesh = Mesh(x[first], new.ravel()[box.tets], box.tet_body, new.ravel()[box.tris[keep]], box.tri_face[keep], box.tri_tet[keep],
                box.tri_local[keep], meta={"curved": True})
    mesh.validate()
    return mesh


# ------------------------------------------------------------------------------------------------ moment
@pytest.mark.parametrize("faces", [(6,), (5, 6), (2,), (2, 6)])
def test_a_moment_adds_no_force_and_its_own_moment_about_any_point(faces):
    mesh, M = hollow_shaft(), np.array([3.0, -40.0, 7.0])  # flat ends (5, 6) and the curved outside (2)
    f = loads.moment_vector(mesh, faces, M)
    for about in ((0, 0, 0), (0.3, -2.0, 11.0)):
        force, moment = loads.resultant(mesh, f, about)
        assert np.abs(force).max() < ROUND_OFF * np.abs(f).max() * 100 and np.allclose(moment, M, rtol=0, atol=1e-9 * np.linalg.norm(M))
    away = np.setdiff1d(np.arange(mesh.n_nodes), mesh.face_nodes(list(faces)))
    assert not f.reshape(-1, 3)[away].any()


def test_a_moment_on_a_beam_end_is_the_linear_bending_stress():
    """Pure bending: ``u = k (-x y, x^2/2 + nu (y^2 - z^2)/2, nu y z)`` with ``k = M/(E I)`` meets ``K u = f`` exactly."""
    L, h, b, M = 0.5, 0.06, 0.04, 250.0
    mesh = box_mesh((L, h, b), (6, 3, 2), origin=(0, -h / 2, -b / 2))
    x, y, z = mesh.nodes.T
    k = M / (E * b * h**3 / 12)
    u = k * np.column_stack([-x * y, 0.5 * x**2 + 0.5 * NU * (y**2 - z**2), NU * y * z])
    spec = study(loads=[{"kind": "moment", "faces": ids(X1), "vector": [0, 0, M]}, {"kind": "moment", "faces": ids(X0), "vector": [0, 0, -M]}])
    f = loads.assemble_loads(mesh, spec, {1: ALU})
    assert np.abs(assemble_stiffness(mesh, {1: ALU}) @ u.ravel() - f).max() < ROUND_OFF * np.abs(f).max() * 10
    _, stress = strain_stress_ip(mesh, {1: ALU}, u.ravel())
    assert np.abs(stress[..., 0]).max() == pytest.approx(M * h / 2 / (b * h**3 / 12), rel=0.2)  # points lie inside the edge


def test_a_moment_twists_a_shaft_as_closed_form():
    """Hollow round shaft held at one end: twist ``M L / (G J)``, and the load is the exact torsion traction."""
    r_in, r_out, L, M = 0.03, 0.05, 0.2, 800.0
    twist_exact = M * L / (E / (2 * (1 + NU)) * 0.5 * np.pi * (r_out**4 - r_in**4))
    spec = study(supports=[{"kind": "fixed", "faces": ids(5)}], loads=[{"kind": "moment", "faces": ids(6), "vector": [0, 0, M]}],
                 solver={"device": "cpu"})
    errors = []
    for refine in (1, 2):
        mesh = hollow_shaft(r_in, r_out, L, refine)
        result = run_study(mesh, spec, {1: ALU}, confidence=False)
        end = mesh.face_nodes(6)
        x, u = mesh.nodes[end], result.steps[0].node_fields["displacement"][end]
        twist = (x[:, 0] * u[:, 1] - x[:, 1] * u[:, 0]) / (x[:, 0] ** 2 + x[:, 1] ** 2)
        errors.append(np.abs(twist / twist_exact - 1).max())
        assert result.summary["applied_moment"] == pytest.approx([0, 0, M], abs=1e-6 * M)
    assert errors[1] < TWIST_TOL and errors[0] > TWIST_GAIN * errors[1]
    assert np.abs(u[:, 2]).max() < 1e-3 * np.abs(u).max()  # a round section does not warp


def test_a_moment_follows_its_amplitude_and_refuses_faces_without_width():
    mesh = box_mesh()
    spec = study(loads=[{"kind": "moment", "faces": ids(X1), "vector": [1, 2, 3], "amplitude": "a"}], amplitudes=[{"name": "a", "points": [[0, 0], [2, 1]]}])
    full, half = (loads.assemble_loads(mesh, spec, {1: ALU}, time=t) for t in (2.0, 1.0))
    assert np.allclose(half, 0.5 * full) and full.any()
    with pytest.raises(InputError, match="three finite"):
        loads.moment_vector(mesh, X1, (0, 0, np.inf))
    thin = box_mesh((1.0, 1.0, 1e-7), (1, 1, 1))
    with pytest.raises(MeshError, match="no width"):
        loads.moment_vector(thin, X1, (0, 1, 0))


# ------------------------------------------------------------------------------------- temperature fields
def test_a_linear_temperature_expands_a_free_body_without_stress():
    """Gradient g along x: ``u = a (T0 x + g (x^2 - y^2 - z^2)/2, (T0 + g x) y, (T0 + g x) z)`` and no stress at all."""
    mesh, T0, g = box_mesh((0.2, 0.1, 0.05), (4, 3, 2)), 30.0, 400.0
    spec = study(loads=[{"kind": "temperature_linear", "point": [0.1, 5, 5], "temperature": T_REF + T0 + 0.1 * g, "gradient": [g, 0, 0]}])
    change = loads.temperature_change_field(mesh, spec)
    x, y, z = mesh.nodes.T
    assert np.allclose(change, T0 + g * x, rtol=0, atol=1e-10)
    u = ALPHA * np.column_stack([T0 * x + 0.5 * g * (x**2 - y**2 - z**2), (T0 + g * x) * y, (T0 + g * x) * z]).ravel()
    f = loads.assemble_loads(mesh, spec, {1: ALU}, load_field_change=change)
    assert np.abs(assemble_stiffness(mesh, {1: ALU}) @ u - f).max() < ROUND_OFF * np.abs(f).max() * 10
    _, stress = strain_stress_ip(mesh, {1: ALU}, u, delta_t_nodal=change)
    assert np.abs(stress).max() < 1e-9 * E * ALPHA * np.abs(change).max()


def test_a_uniform_field_is_the_uniform_change_and_adds_to_the_other_loads():
    mesh = box_mesh()
    field = study(loads=[{"kind": "temperature_linear", "temperature": T_REF + 50}, {"kind": "temperature_change", "delta": 7}])
    plain = study(loads=[{"kind": "temperature_change", "delta": 57}])
    f = loads.assemble_loads(mesh, field, {1: ALU}, load_field_change=loads.temperature_change_field(mesh, field))
    assert np.allclose(f, loads.assemble_loads(mesh, plain, {1: ALU}), rtol=1e-12, atol=1e-6)
    assert loads.temperature_change_field(mesh, plain) is None


def test_a_field_is_never_left_out_without_a_word():
    mesh = box_mesh()
    spec = study(supports=[{"kind": "fixed", "faces": ids(X0)}], loads=[{"kind": "temperature_linear", "temperature": 350}])
    with pytest.raises(NotSupportedError, match="temperature field"):
        loads.assemble_loads(mesh, spec, {1: ALU})
    stored = study(loads=[{"kind": "temperature_result", "result_id": "res_7"}])
    with pytest.raises(InputError, match="res_7"):
        loads.temperature_change_field(mesh, stored)
    T = 300.0 + mesh.nodes[:, 2]
    assert np.array_equal(loads.temperature_change_field(mesh, stored, stored={"res_7": T}), T - T_REF)
    with pytest.raises(InputError, match="one finite value per node"):
        loads.temperature_change_field(mesh, stored, stored={"res_7": T[:-1]})  # another mesh
    twice = study(loads=[{"kind": "temperature_result", "result_id": "res_7", "bodies": ids(1), "time": t} for t in (1.0, 2.0)])
    with pytest.raises(NotSupportedError, match="more than one time"):
        loads.temperature_change_field(mesh, twice, stored={"res_7": T})
    with pytest.raises(InputError, match="absolute zero"):
        loads.temperature_change_field(mesh, study(loads=[{"kind": "temperature_linear", "temperature": 10, "gradient": [0, 0, -20]}]))


def test_joined_bodies_need_one_temperature_at_their_shared_nodes():
    one = {"kind": "temperature_linear", "temperature": 350, "bodies": ids(2)}
    with pytest.raises(NotSupportedError, match="shares .* node"):
        loads.temperature_change_field(two_boxes(0.0), study(loads=[one]))
    apart = two_boxes(0.5)
    change = loads.temperature_change_field(apart, study(loads=[one]))
    second = np.unique(apart.tets[apart.body_tets(2)])
    assert np.allclose(change[second], 350 - T_REF) and not np.delete(change, second).any()


def test_temperatures_of_a_stored_result_at_a_time():
    def step(k, t, kind="time"):
        return ResultStep(index=k, kind=kind, value=t, node_fields={"temperature": np.array([t, 10.0 * t])})

    steps = [step(0, 0.0), step(1, 1.0), step(2, 3.0)]
    assert np.array_equal(loads.stored_temperature(steps), [3.0, 30.0])
    assert np.allclose(loads.stored_temperature(steps, 1.5), [1.5, 15.0]) and np.allclose(loads.stored_temperature(steps, 3.0), [3, 30])
    assert np.array_equal(loads.stored_temperature(steps, 0.0), [0, 0])
    for bad, word in ((4.0, "covers"), (-1.0, "covers")):
        with pytest.raises(InputError, match=word):
            loads.stored_temperature(steps, bad)
    with pytest.raises(InputError, match="steady"):
        loads.stored_temperature([step(0, 1.0, "thermal")], 0.5)
    with pytest.raises(InputError, match="no temperatures"):
        loads.stored_temperature([ResultStep(index=0, kind="static", value=1.0)])


# ------------------------------------------------------------------------- start velocity and body mean
def test_start_velocity_has_the_momentum_and_energy_of_a_rigid_body():
    """Box a x b x c spinning about its centre: ``E = m v^2/2 + w I w/2`` with ``I_z = m (a^2 + b^2)/12``."""
    a, b, c, v, w = 0.3, 0.2, 0.1, np.array([4.0, 0, -3.0]), 50.0
    mesh = box_mesh((a, b, c), (3, 2, 2), origin=(5, 5, 5))
    spec = study("dynamic", initial_velocity=[{"velocity": v.tolist(), "angular_velocity": [0, 0, w]}])
    field = loads.initial_velocity_field(mesh, spec, {1: ALU})
    m = RHO * a * b * c
    M = assemble_mass(mesh, {1: ALU})
    ones = np.tile(np.eye(3), (mesh.n_nodes, 1))
    assert ones.T @ (M @ field.ravel()) == pytest.approx(m * v, rel=1e-10, abs=1e-9)
    assert 0.5 * field.ravel() @ (M @ field.ravel()) == pytest.approx(0.5 * m * v @ v + 0.5 * m * (a * a + b * b) / 12 * w * w, rel=1e-10)
    assert loads.body_mean(mesh, {1: ALU}, field) == pytest.approx(v, rel=1e-10, abs=1e-9)
    about = study("dynamic", initial_velocity=[{"angular_velocity": [0, 0, w], "about": [5, 5, 5]}])
    corner = np.argmin(np.linalg.norm(mesh.nodes - 5, axis=1))
    assert np.allclose(loads.initial_velocity_field(mesh, about, {1: ALU})[corner], 0.0, atol=1e-9)
    assert loads.initial_velocity_field(mesh, study("dynamic"), {1: ALU}) is None


def test_bodies_start_on_their_own_and_shared_nodes_must_agree():
    apart, joined = two_boxes(0.5), two_boxes(0.0)
    mats = {1: ALU, 2: ALU}
    one = study("dynamic", initial_velocity=[{"bodies": ids(2), "velocity": [0, 0, -5]}])
    v = loads.initial_velocity_field(apart, one, mats)
    assert np.allclose(loads.body_mean(apart, mats, v, [2]), [0, 0, -5]) and np.allclose(loads.body_mean(apart, mats, v, [1]), 0)
    assert np.allclose(loads.body_mean(apart, mats, v), [0, 0, -2.5])
    with pytest.raises(InputError, match="different velocity"):
        loads.initial_velocity_field(joined, one, mats)
    both = study("dynamic", initial_velocity=[{"bodies": ids(1), "velocity": [0, 0, -5]}, {"bodies": ids(2), "velocity": [0, 0, -5]}])
    assert np.allclose(loads.initial_velocity_field(joined, both, mats), [0, 0, -5])
    twice = study("dynamic", initial_velocity=[{"velocity": [1, 0, 0]}, {"bodies": ids(2), "velocity": [1, 0, 0]}])
    with pytest.raises(InputError, match="two start velocities"):
        loads.initial_velocity_field(apart, twice, mats)


def test_a_body_mean_weighs_by_mass():
    mesh, heavy = two_boxes(0.5), ALU.model_copy(update={"density": 3 * RHO})
    mean = loads.body_mean(mesh, {1: ALU, 2: heavy}, mesh.nodes)
    assert mean == pytest.approx([(0.5 + 3 * 2.0) / 4, 0.5, 0.5], rel=1e-12)
    assert loads.body_mean(mesh, {1: ALU, 2: heavy}, mesh.nodes[:, 0], [2]) == pytest.approx(2.0, rel=1e-12)
    with pytest.raises(InputError, match="no body"):
        loads.body_mean(mesh, {1: ALU, 2: heavy}, mesh.nodes, [9])
    with pytest.raises(InputError, match="one row per node"):
        loads.body_mean(mesh, {1: ALU, 2: heavy}, mesh.nodes[:-1])
