"""Geometric stiffness: stress input that does not have six components must be refused, not broadcast."""

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.testing import box_mesh
from fea.fem.geometric import assemble_geometric_stiffness, element_geometric_stiffness, stress_tensor
from fea.fem.shape import TET10_NODES


@pytest.mark.parametrize("bad", [np.full((4, 1), 1e6), np.full((1, 4, 1), 1e6), np.float64(1e6), np.full(1, 1e6), np.full((4, 3), 1e6)])
def test_element_stress_needs_six_components(bad):
    """A (nq, 1) array used to be spread over all six components, shear included."""
    with pytest.raises(InputError):
        element_geometric_stiffness(TET10_NODES, bad)


def test_assembly_stress_needs_six_components():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    for bad in (1e6, np.full(1, 1e6), np.full((mesh.n_tets, 4, 1), 1e6), np.full((mesh.n_tets, 1, 1), 1e6), np.full((4, 1), 1e6)):
        with pytest.raises(InputError):
            assemble_geometric_stiffness(mesh, bad)
    with pytest.raises(InputError):
        stress_tensor(np.float64(1.0))


def test_valid_shapes_still_broadcast():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    s = np.array([1e6, -2e6, 3e6, 4e5, -5e5, 6e5])
    full = assemble_geometric_stiffness(mesh, np.broadcast_to(s, (mesh.n_tets, 4, 6)))
    for shape in ((6,), (1, 6), (4, 6), (1, 1, 6), (mesh.n_tets, 1, 6), (1, 4, 6)):
        got = assemble_geometric_stiffness(mesh, np.broadcast_to(s, shape))
        assert abs(got - full).max() == 0.0
    one = element_geometric_stiffness(TET10_NODES, s)
    assert np.array_equal(element_geometric_stiffness(TET10_NODES, np.broadcast_to(s, (4, 6))), one)
    assert np.array_equal(element_geometric_stiffness(TET10_NODES, np.broadcast_to(s, (1, 4, 6))), one)


def test_unknown_rule_size_is_an_input_error():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    with pytest.raises(InputError):
        assemble_geometric_stiffness(mesh, np.zeros(6), rule_points=5)
    with pytest.raises(InputError):
        element_geometric_stiffness(TET10_NODES, np.zeros(6), rule_points=5)


def test_a_stress_array_that_can_be_read_two_ways_is_refused():
    """24 elements and the 24-point rule: (24, 6) could be one stress per element or one per point. Before the rule
    it was read as per point without a word, 81 % off what a per-element stress gives."""
    import numpy as np
    import pytest

    from fea.core.errors import InputError
    from fea.fem.geometric import _stress_at_points

    s = np.ones((24, 6))
    with pytest.raises(InputError) as caught:
        _stress_at_points(s, 24, 24)
    assert caught.value.code == "ambiguous_stress_shape"
    assert _stress_at_points(s[:, None, :], 24, 24).shape == (24, 24, 6)  # per element, said outright
    assert _stress_at_points(np.ones((24, 24, 6)), 24, 24).shape == (24, 24, 6)
    assert _stress_at_points(np.ones((4, 6)), 24, 4).shape == (24, 4, 6)  # per point, no second reading
    assert _stress_at_points(np.ones((1, 6)), 1, 1).shape == (1, 1, 6)  # one element, one point: both readings agree
