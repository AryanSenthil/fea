"""Surface and body loads on curved TET10 geometry: a quarter of a thick cylinder.

The mesh is a ``box_mesh`` whose nodes (corner and mid-edge alike) are moved onto cylinders:
x -> radius, y -> angle (0 to 90 degrees, plus an optional twist along z), z -> z. Face 2 (``x1``) is the
outer quarter cylinder, face 1 the inner one. Quadratic geometry follows a circle to fourth order in the
angle one element spans, so areas and volumes converge as 1/n^4; the measured constants are asserted below.
"""

import numpy as np
import pytest

from fea.core.materials import get_material
from fea.core.mesh import Mesh
from fea.core.testing import box_mesh
from fea.fem import loads

R_IN, R_OUT, HEIGHT = 0.6, 1.0, 0.5
PRESSURE = 2.5e5
AREA_OUT = 0.5 * np.pi * R_OUT * HEIGHT
VOLUME = 0.25 * np.pi * (R_OUT**2 - R_IN**2) * HEIGHT
STEEL = get_material("steel")
RTOL = 1e-12


def quarter_cylinder(n_theta: int, twist: float = 0.0) -> Mesh:
    """A quarter of a thick cylinder with ``n_theta`` elements over 90 degrees; ``twist`` is rad per metre of z."""
    box = box_mesh((1.0, 1.0, HEIGHT), (1, n_theta, max(1, n_theta // 2)))
    radius = R_IN + (R_OUT - R_IN) * box.nodes[:, 0]
    theta = 0.5 * np.pi * box.nodes[:, 1] + twist * box.nodes[:, 2]
    nodes = np.column_stack([radius * np.cos(theta), radius * np.sin(theta), box.nodes[:, 2]])
    mesh = Mesh(nodes, box.tets, box.tet_body, box.tris, box.tri_face, box.tri_tet, box.tri_local, meta={"curved": True})
    mesh.validate()
    return mesh


def test_nodes_lie_on_the_cylinder():
    mesh = quarter_cylinder(4)
    on_face = mesh.face_nodes(2)
    assert np.allclose(np.hypot(*mesh.nodes[on_face, :2].T), R_OUT, rtol=0.0, atol=1e-15)
    assert on_face.size > np.unique(mesh.tris[mesh.face_tris(2), :3]).size  # mid-edge nodes moved too


def test_area_converges_at_fourth_order():
    """Relative area error is -(dtheta^4)/960 for an element spanning dtheta; 2.4e-5 at 4 elements per 90 degrees."""
    errors = {n: loads.face_area(quarter_cylinder(n), 2) / AREA_OUT - 1.0 for n in (2, 4, 8, 16)}
    for n, err in errors.items():
        dtheta = 0.5 * np.pi / n
        assert err < 0.0  # chords and parabolas cut inside the circle
        assert err == pytest.approx(-(dtheta**4) / 960.0, rel=0.12)
    assert abs(errors[4]) < 3e-5 and abs(errors[16]) < 1e-7
    rate = np.log2(errors[4] / errors[8])
    assert 3.9 < rate < 4.1


def test_area_quadrature_is_converged():
    """On a curved TRI6 the area integrand is a square root: degree 2 is not enough, degree 6 and 8 agree."""
    mesh = quarter_cylinder(2)
    a2, a6, a8 = (loads.face_area(mesh, 2, degree=d) for d in (2, 6, 8))
    assert abs(a6 - a8) < 1e-6 * a8
    assert abs(a2 - a8) > 1e-4 * a8


def test_traction_total_is_traction_times_discrete_area():
    mesh = quarter_cylinder(4)
    t = np.array([1.0e5, -4.0e4, 2.5e5])
    area = loads.face_area(mesh, 2)
    force, _ = loads.resultant(mesh, loads.traction_vector(mesh, 2, t))
    assert np.abs(force - area * t).max() <= RTOL * area * np.abs(t).max()
    total = np.array([120.0, 0.0, -45.0])
    force, _ = loads.resultant(mesh, loads.force_vector(mesh, 2, total))
    assert np.abs(force - total).max() <= RTOL * np.abs(total).max()
    assert np.abs(force - total).max() < np.abs(area / AREA_OUT - 1.0) * 120.0  # exact, unlike the area


@pytest.mark.parametrize("n", [1, 2, 4])
def test_pressure_resultant_on_the_quarter_cylinder_is_exact(n):
    """Force = -p * (projected area R*H on the x and y planes); moment about the axis is zero.

    The resultant of a uniform pressure depends only on the boundary curves of the face. Here the straight
    edges are exact and the two arcs are copies of each other, so even one element gives round-off accuracy.
    """
    mesh = quarter_cylinder(n)
    scale = PRESSURE * R_OUT * HEIGHT
    force, moment = loads.resultant(mesh, loads.pressure_vector(mesh, 2, PRESSURE))
    assert np.abs(force - np.array([-scale, -scale, 0.0])).max() <= RTOL * scale
    assert abs(moment[2]) <= RTOL * scale * R_OUT
    # the inner face is pushed outwards
    force, _ = loads.resultant(mesh, loads.pressure_vector(mesh, 1, PRESSURE))
    inner = PRESSURE * R_IN * HEIGHT
    assert np.abs(force - np.array([inner, inner, 0.0])).max() <= RTOL * scale


def test_pressure_resultant_on_a_twisted_patch_converges_at_fourth_order():
    """With helical side edges the boundary is only approximated: 2.8e-6 relative error at 4 elements, rate 4."""
    twist = 1.2
    s, c = np.sin(twist * HEIGHT), np.cos(twist * HEIGHT)
    exact = -PRESSURE * R_OUT / twist * np.array([s + c - 1.0, 1.0 - c + s, 0.0])
    errors = {}
    for n in (2, 4, 8):
        mesh = quarter_cylinder(n, twist)
        force, moment = loads.resultant(mesh, loads.pressure_vector(mesh, 2, PRESSURE))
        errors[n] = np.linalg.norm(force - exact) / np.linalg.norm(exact)
        assert abs(moment[2]) <= RTOL * PRESSURE * R_OUT**2 * HEIGHT  # pressure on a cylinder has no moment about its axis
    assert errors[2] < 6e-5 and errors[4] < 4e-6 and errors[8] < 2.5e-7
    assert 3.9 < np.log2(errors[4] / errors[8]) < 4.1


@pytest.mark.parametrize("twist", [0.0, 1.2])
def test_pressure_on_a_closed_curved_surface_sums_to_zero(twist):
    mesh = quarter_cylinder(3, twist)
    force, moment = loads.resultant(mesh, loads.pressure_vector(mesh, [1, 2, 3, 4, 5, 6], PRESSURE))
    scale = PRESSURE * R_OUT * HEIGHT
    assert np.abs(force).max() <= RTOL * scale and np.abs(moment).max() <= RTOL * scale


def test_pressure_rule_is_exact_at_degree_four():
    """N_a times the area vector is a quartic on a curved TRI6, so degrees 4 and 8 agree and degree 2 does not."""
    mesh = quarter_cylinder(2, 1.2)
    p2, p4, p8 = (loads.pressure_vector(mesh, 2, PRESSURE, degree=d) for d in (2, 4, 8))
    assert np.abs(p4 - p8).max() <= 1e-13 * np.abs(p8).max()
    assert np.abs(p2 - p8).max() > 1e-4 * np.abs(p8).max()


def test_weight_of_the_curved_body():
    """Weight uses the mesh volume: -4.9e-5 relative to the true sector at 4 elements per 90 degrees, rate 4."""
    g = 9.80665
    errors = {}
    for n in (4, 8):
        mesh = quarter_cylinder(n)
        force, _ = loads.resultant(mesh, loads.gravity_vector(mesh, {1: STEEL}, (0.0, 0.0, -g)))
        assert abs(force[0]) + abs(force[1]) <= RTOL * abs(force[2])
        errors[n] = force[2] / (-STEEL.density * g * VOLUME) - 1.0
    assert -6e-5 < errors[4] < 0.0 and 3.9 < np.log2(errors[4] / errors[8]) < 4.1


def test_body_rules_are_exact_on_curved_elements():
    """Degree 5 integrates a curved TET10 body force exactly; the 4-point rule does not."""
    mesh = quarter_cylinder(2, 1.2)
    g2, g5, g6 = (loads.gravity_vector(mesh, {1: STEEL}, (0.0, 0.0, -1.0), degree=d) for d in (2, 5, 6))
    assert np.abs(g5 - g6).max() <= 1e-13 * np.abs(g6).max()
    assert np.abs(g2 - g6).max() > 1e-3 * np.abs(g6).max()
    t5, t6 = (loads.thermal_load_vector(mesh, {1: STEEL}, 40.0, degree=d) for d in (5, 6))
    assert np.abs(t5 - t6).max() <= 1e-13 * np.abs(t6).max()
