"""Body loads on a mesh that cannot be mapped, and two silent wrong answers found beside it (2026-12-22).

The first case is the NaN hole reported by the element-maths fix: ``det.min() <= 0`` is False for NaN, so a
coordinate that is not a number went through the body loads and came out as NaN forces.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from fea.core.errors import InputError, MeshError
from fea.core.materials import get_material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.study import Amplitude, StudySpec
from fea.core.testing import box_mesh
from fea.fem import loads
from fea.fem.elemgeom import tet_jacobian_det
from fea.fem.shape import TET10_NODES, tet10_grad, tet_rule

STEEL = {1: get_material("steel")}


def reference_tet(nodes: np.ndarray) -> Mesh:
    """One tetrahedron on the given ten nodes; not validated, so a broken coordinate gets as far as the loads."""
    tets = np.arange(10, dtype=np.int32)[None]
    tris, tri_tet, tri_local = boundary_tris(tets)
    return Mesh(nodes=nodes, tets=tets, tet_body=np.array([1], dtype=np.int32), tris=tris,
                tri_face=np.ones(len(tris), dtype=np.int32), tri_tet=tri_tet, tri_local=tri_local)


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")  # NumPy's own notice of the infinity
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_body_loads_refuse_a_coordinate_that_is_not_finite(bad):
    nodes = TET10_NODES.copy()
    nodes[0, 0] = bad
    mesh = reference_tet(nodes)
    calls = (
        lambda: loads._jacobian(mesh.nodes, mesh.tets, tet10_grad(tet_rule(4)[0])),
        lambda: loads.gravity_vector(mesh, STEEL, (0.0, 0.0, -9.81)),
        lambda: loads.thermal_load_vector(mesh, STEEL, 50.0),
    )
    for call in calls:
        with pytest.raises(MeshError) as err:
            call()
        assert err.value.code == "nonfinite_geometry" and "1 elements" in str(err.value)


def test_body_loads_still_name_inverted_elements_and_leave_good_ones_alone():
    box = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    points, weights = tet_rule(15)
    _, det = loads._jacobian(box.nodes, box.tets, tet10_grad(points))
    wdet, _ = tet_jacobian_det(box.nodes, box.tets, points, weights)
    np.testing.assert_allclose(det * weights, wdet, rtol=1e-13)
    assert abs(loads.gravity_vector(box, STEEL, (0.0, 0.0, -9.81)).reshape(-1, 3)[:, 2].sum() / (-9.81 * STEEL[1].density) - 1.0) < 1e-12

    flipped = box.tets.copy()
    flipped[:2] = flipped[:2][:, [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]]  # two elements turned inside out
    with pytest.raises(MeshError) as err:
        loads._jacobian(box.nodes, flipped, tet10_grad(points))
    assert err.value.code == "inverted_elements" and str(err.value).startswith("2 elements")
    # both kinds at once: the broken coordinate is the first thing to fix, the inverted ones are counted too
    nodes = box.nodes.copy()
    lonely = np.setdiff1d(flipped[-1], flipped[:-1])  # nodes of the last element only, if it has any
    target = int(lonely[0]) if lonely.size else int(flipped[-1, 0])
    nodes[target, 1] = np.nan
    with pytest.raises(MeshError) as err:
        loads._jacobian(nodes, flipped, tet10_grad(points))
    assert err.value.code == "nonfinite_geometry"
    assert loads._jacobian(box.nodes, box.tets[:0], tet10_grad(points))[1].shape == (0, 15)  # no elements: nothing to check


def test_a_temperature_change_on_no_body_is_refused_like_a_load_on_no_face():
    """It used to apply nothing and say nothing; a force on no face has always raised ``no_faces``."""
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))

    def study(bodies):
        return StudySpec(name="t", type="static", materials=[{"material": "steel"}], supports=[{"kind": "fixed", "faces": {"by": "id", "ids": [1]}}],
                         loads=[{"kind": "temperature_change", "delta": 50.0, "bodies": bodies}])

    for call in (lambda: loads.uniform_temperature_change(mesh, study({"by": "id", "ids": []})),
                 lambda: loads.assemble_loads(mesh, study({"by": "id", "ids": []}), STEEL)):
        with pytest.raises(InputError) as err:
            call()
        assert err.value.code == "no_bodies"
    np.testing.assert_array_equal(loads.uniform_temperature_change(mesh, study({"by": "id", "ids": [1]})), np.full(mesh.n_tets, 50.0))
    np.testing.assert_array_equal(loads.uniform_temperature_change(mesh, study({"by": "all"})), np.full(mesh.n_tets, 50.0))


def test_amplitude_integral_with_the_limits_reversed_is_minus_the_integral():
    """Points (0, 0), (1, 1), jump to (1, 3), (2, 3): the integral from 0 to 2 is 1/2 + 3 = 7/2 exactly. From 2 to
    0 it used to come out as -3 (the value before the jump was taken at the wrong end)."""
    history = Amplitude(name="a", points=[[0.0, 0.0], [1.0, 1.0], [1.0, 3.0], [2.0, 3.0]])
    exact = float(Fraction(1, 2) + 3)
    assert loads.amplitude_integral(history, 0.0, 2.0) == pytest.approx(exact, rel=1e-15)
    assert loads.amplitude_integral(history, 2.0, 0.0) == pytest.approx(-exact, rel=1e-15)
    assert loads.amplitude_integral(history, 1.5, 0.5) == pytest.approx(-(float(Fraction(3, 8)) + 1.5), rel=1e-15)
    assert loads.amplitude_integral(history, 1.0, 1.0) == 0.0
    swing = Amplitude(name="b", points=[[0.0, -1.0], [2.0, 1.0]])  # |v| over 0..2 is two triangles of area 1/2
    assert loads.amplitude_integral(swing, 0.0, 2.0, magnitude=True) == pytest.approx(1.0, rel=1e-15)
    assert loads.amplitude_integral(swing, 2.0, 0.0, magnitude=True) == pytest.approx(-1.0, rel=1e-15)
    assert loads.amplitude_integral(swing, 2.0, 0.0) == pytest.approx(0.0, abs=1e-15)
