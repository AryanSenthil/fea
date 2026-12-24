"""The same contact on the card and on the processor, in single and double precision, and run after run."""

import numpy as np
import pytest
from test_contact_support import Particles, body_nodes, merge, placed, rotation, two_boxes

from fea.core.testing import box_mesh
from fea.explicit.contact import ContactOptions, RigidWall, SurfacePair
from fea.explicit.contact_surface import exterior_faces

pytestmark = pytest.mark.gpu

SIDE = 0.02
A_BOTTOM, B_TOP = 5, 12
ALLOW = ContactOptions(initial_penetration="allow")
STEPS = 60
# largest difference from the double-precision result on the processor, relative to the largest value (measured: 2.4e-6 and
# 4e-6 in single precision, 0 and 1.6e-13 in double)
TOLERANCE = {"float32": (1.0e-5, 2.0e-5), "float64": (1.0e-12, 1.0e-11)}


def run(device, dtype):
    """A tilted block hits another at a slant, with friction, both over a floor, and leaves again: the forces at the start, the
    velocities and the sums at the end."""
    upper = placed(box_mesh((SIDE,) * 3, (3, 3, 2)), rotation("x", 0.03) @ rotation("y", 0.02), shift=(0.0041, 0.0063, 0.0))
    upper = placed(upper, shift=(0.0, 0.0, SIDE - 3.0e-5 - upper.nodes[:, 2].min()))
    mesh = merge([upper, box_mesh((1.6 * SIDE, 1.6 * SIDE, SIDE), (5, 5, 2))])
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[body_nodes(mesh, 1)] = (40.0, -25.0, -90.0)
    faces = exterior_faces(mesh)
    p = Particles(mesh, pairs=[SurfacePair(faces[:6], faces[6:], friction=0.3)], walls=[RigidWall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), friction=0.1)],
                  velocity=v0, options=ALLOW, device=device, dtype=dtype)
    start, first = p.forces(), p.contact.record()
    assert first["active"] > 0
    p.run(0.9 * p.contact.limit_dt(p.stable_dt), STEPS)
    return start, p.velocities(), p.contact.record()


@pytest.fixture(scope="module")
def reference():
    return run("cpu", "float64")


@pytest.mark.parametrize("device", ["cpu", None])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_card_and_processor_agree_in_both_precisions(reference, device, dtype):
    start, velocity, seen = run(device, dtype)
    of_force, of_velocity = TOLERANCE[dtype]
    assert np.abs(reference[0]).max() > 0.0 and reference[2]["friction"] > 0.0
    np.testing.assert_allclose(start, reference[0], rtol=0.0, atol=of_force * np.abs(reference[0]).max())
    np.testing.assert_allclose(velocity, reference[1], rtol=0.0, atol=of_velocity * np.abs(reference[1]).max())
    assert seen["active"] == reference[2]["active"] and seen["missed"] == 0
    assert seen["friction"] == pytest.approx(reference[2]["friction"], rel=10.0 * of_velocity)
    np.testing.assert_allclose(seen["pair_impulse"], reference[2]["pair_impulse"], rtol=0.0, atol=10.0 * of_velocity * np.abs(reference[2]["pair_impulse"]).max())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_repeat_on_the_card_gives_the_same_bits_with_thousands_of_contacts(dtype):
    # the forces are summed in whole numbers, so the order in which the card adds them does not matter
    mesh = two_boxes((0.3, 0.3, 0.01), (30, 30, 1), (0.0013, 0.0021, 0.01 - 1.0e-6), (0.31, 0.31, 0.01), (25, 25, 1), (0.0, 0.0, 0.0))
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[body_nodes(mesh, 1)] = (2.0, 1.0, -1.0)
    runs = []
    for _ in range(3):
        p = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP], friction=0.2)], velocity=v0, options=ALLOW, device=None, dtype=dtype)
        first = p.contact.record()
        p.run(0.9 * p.contact.limit_dt(p.stable_dt), 40)
        runs.append((p.forces(), p.velocities(), p.u.numpy(), p.contact.record()))
        assert first["active"] > 6000 and first["missed"] == 0
    for other in runs[1:]:
        assert all(np.array_equal(a, b) for a, b in zip(runs[0][:3], other[:3], strict=True))
        assert all(np.array_equal(runs[0][3][key], other[3][key]) for key in runs[0][3])
