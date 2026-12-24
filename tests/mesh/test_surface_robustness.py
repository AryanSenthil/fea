"""Surface queries and checks where rounding, orientation or bad input used to give wrong answers."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.mesh import surface as surface_module
from fea.mesh.surface import (
    SurfaceLocator,
    Tessellation,
    closest_point_on_triangles,
    enclosed_volume,
    surface_checks,
    winding_numbers,
)

TET_V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
TET_T = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
CUBE_V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
CUBE_T = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                   [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
CUBE_F = np.repeat(np.arange(1, 7), 2)  # z0, z1, y0, x1, y1, x0


def _cube(size=1.0, center=(0.0, 0.0, 0.0), inward=False):
    v = (CUBE_V - 0.5) * size + np.asarray(center)
    return v, (CUBE_T[:, [0, 2, 1]] if inward else CUBE_T)


def _join(*parts, body_faces=None) -> Tessellation:
    """One tessellation from separate closed pieces; each piece's faces get their own ids."""
    v = np.vstack([p[0] for p in parts])
    offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    t = np.vstack([p[1] + o for p, o in zip(parts, offsets, strict=True)])
    f = np.concatenate([CUBE_F + 6 * k for k in range(len(parts))])
    return Tessellation(v, t, f, body_faces=body_faces or [])


# ------------------------------------------------------------------------------- volume
def test_volume_of_a_small_body_far_from_the_origin():
    v = TET_V * 2.0**-7 + 2.0**20  # exact in float64
    assert enclosed_volume(v, TET_T) == pytest.approx(2.0**-21 / 6, rel=1e-14)
    checks = surface_checks(Tessellation(v, TET_T, np.arange(1, 5)))
    assert checks["volume_m3"] == pytest.approx(2.0**-21 / 6, rel=1e-14) and checks["outward"]


def test_a_shared_face_does_not_count_in_the_total_volume():
    """Two unit cubes that share the face x = 1 as one CAD face, owned by the first."""
    v = np.vstack([CUBE_V, CUBE_V + [1, 0, 0]])
    remap = np.arange(16)
    remap[[8, 11, 12, 15]] = [1, 2, 5, 6]
    own = CUBE_F != 6
    tess = Tessellation(v, np.vstack([CUBE_T, remap[CUBE_T[own] + 8]]), np.concatenate([CUBE_F, CUBE_F[own] + 6]),
                        body_faces=[np.arange(1, 7), np.array([7, 8, 9, 10, 11, 4])],
                        body_face_signs=[np.ones(6), np.array([1, 1, 1, 1, 1, -1])])
    checks = surface_checks(tess)
    assert [b["volume_m3"] for b in checks["bodies"]] == pytest.approx([1.0, 1.0], rel=1e-14)
    assert checks["volume_m3"] == pytest.approx(2.0, rel=1e-14)
    assert checks["outward"] and all(b["closed"] for b in checks["bodies"])


# ------------------------------------------------------------------------------- outward
def test_outward_needs_a_closed_consistently_oriented_surface():
    flipped = TET_T.copy()
    flipped[0] = [0, 1, 2]
    for tris in (flipped, TET_T[1:], TET_T[:0]):
        checks = surface_checks(Tessellation(TET_V, tris, np.arange(1, 1 + len(tris))))
        assert not checks["outward"], tris
    assert not surface_checks(Tessellation(TET_V, TET_T[:0], []))["bodies"][0]["closed"]  # nothing is not closed
    assert not surface_checks(Tessellation(TET_V, TET_T[:, [0, 2, 1]], np.arange(1, 5)))["outward"]  # inside out
    assert surface_checks(Tessellation(TET_V, TET_T, np.arange(1, 5)))["outward"]


@pytest.mark.parametrize(("pieces", "outward"), [
    ([_cube(4), _cube(2, inward=True)], True),  # a cavity: its wall faces into it
    ([_cube(4), _cube(2)], False),  # the same wall the wrong way round; the net volume is positive
    ([_cube(4), _cube(2, inward=True), _cube(1)], True),  # an island inside the cavity
    ([_cube(4), _cube(2, inward=True), _cube(1, inward=True)], False),
    ([_cube(4), _cube(1, center=(9, 0, 0))], True),  # two separate lumps
    ([_cube(4), _cube(1, center=(9, 0, 0), inward=True)], False),
])
def test_outward_judges_every_shell_by_its_nesting(pieces, outward):
    checks = surface_checks(_join(*pieces))
    body = checks["bodies"][0]
    assert body["closed"] and body["consistently_oriented"] and body["volume_m3"] > 0
    assert checks["outward"] is outward and body["outward"] is outward


# ------------------------------------------------------------------------------ body ids
@pytest.mark.parametrize("body_id", [0, -1, 3])
def test_body_ids_outside_the_range_are_refused(body_id):
    tess = _join(_cube(), _cube(center=(3, 0, 0)), body_faces=[np.arange(1, 7), np.arange(7, 13)])
    for call in (tess.body_surface, tess.body_triangles):
        with pytest.raises(InputError, match="1 to 2"):
            call(body_id)
    assert len(tess.body_surface(2)) == 12


# ------------------------------------------------------------------------- closest point
def test_a_point_inside_a_thin_triangle_is_on_it():
    h = 2.0**-30
    p = np.array([[0.75, h / 4, 0]])
    closest = closest_point_on_triangles(p, np.zeros((1, 3)), np.array([[1.0, 0, 0]]), np.array([[1.0, h, 0]]))
    assert np.array_equal(closest, p)


def _exact_distance(p, a, b, c) -> float:
    """Distance from a point to a triangle, from rational arithmetic on the float64 coordinates."""
    p, a, b, c = ([Fraction(float(v)) for v in x] for x in (p, a, b, c))
    sub = lambda x, y: [i - j for i, j in zip(x, y, strict=True)]  # noqa: E731
    dot = lambda x, y: sum(i * j for i, j in zip(x, y, strict=True))  # noqa: E731
    best = None
    for s, e in ((a, b), (b, c), (c, a)):
        d = sub(e, s)
        t = min(max(dot(sub(p, s), d) / dot(d, d), Fraction(0)), Fraction(1))
        r = sub(p, [i + t * j for i, j in zip(s, d, strict=True)])
        best = dot(r, r) if best is None else min(best, dot(r, r))
    ab, ac, ap = sub(b, a), sub(c, a), sub(p, a)
    g11, g12, g22, r1, r2 = dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ab, ap), dot(ac, ap)
    det = g11 * g22 - g12 * g12
    if det > 0:
        v, w = (g22 * r1 - g12 * r2) / det, (g11 * r2 - g12 * r1) / det
        if v >= 0 and w >= 0 and v + w <= 1:
            r = [x - v * y - w * z for x, y, z in zip(ap, ab, ac, strict=True)]
            best = min(best, dot(r, r))
    return float(best) ** 0.5


def test_closest_points_on_thin_triangles_against_exact_arithmetic():
    rng = np.random.default_rng(4)
    n = 900
    q, _ = np.linalg.qr(rng.standard_normal((n, 3, 3)))
    height = 10.0 ** rng.uniform(-14, 0, n)
    foot = rng.choice([0.0, 0.5, 1.0], n) + 0.05 * rng.standard_normal(n)  # needles and caps
    a, b = np.zeros((n, 3)), np.tile([1.0, 0, 0], (n, 1))
    c = np.column_stack([foot, height, np.zeros(n)])
    bary = rng.dirichlet(np.ones(3), n)
    p = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c
    p[:, 2] += rng.choice([0.0, 1e-9, 1e-3, 1.0], n)
    p[::7] += rng.normal(size=p[::7].shape)
    a, b, c, p = (np.einsum("nij,nj->ni", q, x) for x in (a, b, c, p))
    got = np.linalg.norm(closest_point_on_triangles(p, a, b, c) - p, axis=1)
    want = np.array([_exact_distance(*x) for x in zip(p, a, b, c, strict=True)])
    assert (got >= want - 1e-15).all()  # the point returned lies on the triangle
    # a cap's plane is known to about eps / height and its interior is height / 2 from an edge: 1e-8 at worst
    print(f"\nthin triangles: largest error {np.abs(got - want).max():.2e} of the edge length")
    assert np.abs(got - want).max() < 1e-8


# ---------------------------------------------------------------------------- locator
@pytest.mark.parametrize("spacing", [0.0, -1.0, np.nan, np.inf])
def test_a_spacing_that_is_not_a_positive_length_is_refused(spacing):
    with pytest.raises(InputError, match="spacing"):
        SurfaceLocator(TET_V, TET_T, spacing=spacing)


def test_vertices_that_are_not_finite_are_refused():
    v = TET_V.copy()
    v[3, 2] = np.nan  # no edge length ever compares below the spacing: this used to split for ever
    with pytest.raises(InputError, match="NaN"):
        SurfaceLocator(v, TET_T)


def test_splitting_stops_at_the_resolution_of_the_coordinates_and_at_the_sample_limit(monkeypatch):
    points = np.random.default_rng(0).uniform(-0.5, 1.5, size=(200, 3))
    exact = SurfaceLocator(TET_V, TET_T).nearest(points)[0]
    # at 2^40 the doubles are 2^-12 apart: a triangle of that size can hardly be split
    tiny = SurfaceLocator(TET_V * 2.0**-12 + 2.0**40, TET_T, spacing=2.0**-20)
    assert len(tiny.samples) <= 16 and tiny.cover > 2.0**-20
    monkeypatch.setattr(surface_module, "LOCATOR_MAX_SAMPLES", 1000)
    coarse = SurfaceLocator(TET_V, TET_T, spacing=1e-9)
    assert len(coarse.samples) <= 1000 + 2 * len(TET_T)
    np.testing.assert_allclose(coarse.nearest(points)[0], exact, rtol=0, atol=1e-15)


def test_the_locator_does_not_follow_later_changes_of_the_callers_arrays():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 10], [1, 0, 10], [0, 1, 10.0]])
    t = np.array([[0, 1, 2], [3, 4, 5]])
    locator = SurfaceLocator(v, t, spacing=2.0)
    query = np.array([[1 / 3, 1 / 3, 10.0]])
    v[3:, 2] = 1.0
    t[1] = [0, 1, 2]
    dist, tri, _ = locator.nearest(query)
    assert dist[0] == pytest.approx(0.0, abs=1e-15) and tri[0] == 1
    with pytest.raises(ValueError):
        locator.vertices[0, 0] = 5.0


# ---------------------------------------------------------------------------- winding
def test_winding_number_on_a_face_is_a_half_not_a_side():
    v = np.array([[1, 1, -2], [-2, 1, 1], [1, -2, 1], [1, 1, 1.0]])
    t = TET_T if enclosed_volume(v, TET_T) > 0 else TET_T[:, [0, 2, 1]]
    inward = np.ones(3) / np.sqrt(3.0)  # the face through the first three corners is x + y + z = 0
    offsets = np.array([-1e-12, -(2.0**-56), 0.0, 2.0**-56, 1e-12])
    w = winding_numbers(offsets[:, None] * inward, v, t)
    np.testing.assert_allclose(w, [0, 0.5, 0.5, 0.5, 1], atol=1e-12)
    # a point on a face of a cube, on an edge line outside it, and next to it at 1e-13 of its size
    w = winding_numbers(np.array([[0.3, 0.4, 0.0], [0.5, 0.0, 2.0], [0.3, 0.4, -1e-13], [0.3, 0.4, 1e-13]]), CUBE_V, CUBE_T)
    np.testing.assert_allclose(w, [0.5, 0, 0, 1], atol=1e-12)


# -------------------------------------------------------------------- OpenCascade shapes
def test_reported_weld_gap_covers_vertices_merged_by_distance():
    pytest.importorskip("OCP")
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    from test_surface_shapes import MM, box

    from fea.mesh.surface import tessellate

    builder, comp = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(comp)
    builder.Add(comp, box(20, 20, 20))
    builder.Add(comp, box(20, 20, 20, origin=(20.003, 0.004, 0.0)))  # corners 5 um from the first box's
    for weld in (True, False):
        tess = tessellate(comp, MM, weld=weld, weld_tolerance=0.01 * MM)
        assert tess.n_vertices == 12
        assert tess.meta["weld_max_gap_m"] == pytest.approx(0.005 * MM, rel=1e-6)  # 3-4-5 triangle
    assert tessellate(comp, MM).meta["weld_max_gap_m"] <= 1e-12


def test_cad_volumes_follow_the_models_body_order(tmp_path):
    pytest.importorskip("OCP")
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    from test_surface_shapes import MM, box, model_from_shape

    from fea.mesh.surface import tessellate_model

    builder, comp = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(comp)
    builder.Add(comp, box(10, 10, 10))
    builder.Add(comp, box(20, 20, 20, origin=(40, 0, 0)))
    model = model_from_shape(comp, tmp_path, "two_sizes")
    swapped = model.model_copy(update={"bodies": model.bodies[::-1]})
    for m, order in ((model, [1000, 8000]), (swapped, [8000, 1000])):
        tess = tessellate_model(m)
        assert tess.body_volume_cad == pytest.approx(np.array(order) * MM**3, rel=1e-9)
        assert max(b["volume_rel_error"] for b in surface_checks(tess)["bodies"]) < 1e-9
        assert tess.body_faces[0].tolist() == sorted(m.bodies[0].face_ids)


def test_a_mirrored_part_is_still_outward():
    pytest.importorskip("OCP")
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
    from test_surface_shapes import MM, tube

    from fea.mesh.surface import tessellate

    mirror = gp_Trsf()
    mirror.SetMirror(gp_Ax2(gp_Pnt(100, 0, 0), gp_Dir(1, 0, 0)))
    checks = surface_checks(tessellate(BRepBuilderAPI_Transform(tube(), mirror, True).Shape(), MM))
    assert checks["closed"] and checks["outward"] and checks["volume_m3"] > 0
