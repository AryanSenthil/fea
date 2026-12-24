"""Tessellation, surface checks and nearest-point queries (fea.mesh.surface)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("OCP")

from test_surface_shapes import MM, SHAPES, box, model_from_shape, tube  # noqa: E402

from fea.core.errors import GeometryError  # noqa: E402
from fea.mesh.surface import (  # noqa: E402
    SurfaceLocator,
    Tessellation,
    closest_point_on_triangles,
    edge_report,
    surface_checks,
    tessellate,
    tessellate_model,
    winding_numbers,
)

UNIT_CUBE_V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
UNIT_CUBE_T = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])


def _brute_distances(points, vertices, triangles):
    """Exact distance of every point to every triangle, (n_points, n_triangles)."""
    n, m = len(points), len(triangles)
    p = np.repeat(points, m, axis=0)
    a, b, c = (np.tile(vertices[triangles[:, k]], (n, 1)) for k in range(3))
    return np.linalg.norm(closest_point_on_triangles(p, a, b, c) - p, axis=1).reshape(n, m)


# ------------------------------------------------------------------ point queries
def test_closest_point_never_worse_than_dense_sampling():
    rng = np.random.default_rng(0)
    n = 1500
    a, b, c = rng.normal(size=(3, n, 3))
    p = 2.0 * rng.normal(size=(n, 3))
    d = np.linalg.norm(closest_point_on_triangles(p, a, b, c) - p, axis=1)
    k = 120
    u, v = np.meshgrid(np.linspace(0, 1, k), np.linspace(0, 1, k))
    inside = (u + v) <= 1.0
    u, v = u[inside], v[inside]
    sampled = np.empty(n)
    for s in range(0, n, 400):
        pts = a[s:s + 400, None] + (b - a)[s:s + 400, None] * u[None, :, None] + (c - a)[s:s + 400, None] * v[None, :, None]
        sampled[s:s + 400] = np.linalg.norm(pts - p[s:s + 400, None], axis=2).min(axis=1)
    # exact distance is a lower bound of the sampled one, and close to it (grid step 1/119 of the edges)
    assert (d <= sampled + 1e-12).all()
    assert np.median(sampled - d) < 1e-2


def test_closest_point_on_degenerate_triangles():
    p = np.array([[0.5, 1.0, 0.0], [3.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    a = np.zeros((3, 3))
    b = np.array([[1.0, 0, 0]] * 3)
    c = np.array([[2.0, 0, 0]] * 3)  # collinear: a segment from 0 to 2 on x
    cp = closest_point_on_triangles(p, a, b, c)
    np.testing.assert_allclose(cp, [[0.5, 0, 0], [2.0, 0, 0], [0.2, 0, 0]], atol=1e-15)
    point = closest_point_on_triangles(p, a, a, a)  # all three corners equal
    np.testing.assert_allclose(point, np.zeros((3, 3)), atol=0)


def test_locator_is_exact_against_brute_force():
    rng = np.random.default_rng(1)
    vertices = rng.uniform(size=(300, 3))
    tris = rng.integers(0, 300, size=(400, 3))
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    locator = SurfaceLocator(vertices, tris, spacing=0.08)
    queries = rng.uniform(-0.5, 1.5, size=(1500, 3))
    dist, tri, closest = locator.nearest(queries)
    brute = _brute_distances(queries, vertices, tris)
    np.testing.assert_allclose(dist, brute.min(axis=1), rtol=0, atol=1e-14)
    assert (brute[np.arange(len(queries)), tri] <= brute.min(axis=1) + 1e-14).all()
    np.testing.assert_allclose(np.linalg.norm(closest - queries, axis=1), dist, atol=1e-14)
    # every triangle within the slack is returned
    slack = 0.05
    pairs = locator.near(queries, slack=slack)
    got = set(zip(pairs.query.tolist(), pairs.tri.tolist(), strict=True))
    want = set(zip(*np.nonzero(brute <= brute.min(axis=1)[:, None] + slack), strict=True))
    want = {(int(q), int(t)) for q, t in want}
    assert want <= got
    assert all(brute[q, t] <= brute[q].min() + slack + 1e-12 for q, t in got)


def test_winding_numbers_and_volume_of_a_cube():
    w = winding_numbers(np.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5], [0.999, 0.2, 0.7], [1.001, 0.2, 0.7]]),
                        UNIT_CUBE_V, UNIT_CUBE_T)
    np.testing.assert_allclose(w, [1, 0, 1, 0], atol=1e-9)
    tess = Tessellation(UNIT_CUBE_V, UNIT_CUBE_T, np.repeat(np.arange(1, 7), 2))
    checks = surface_checks(tess)
    assert checks["closed"] and checks["consistently_oriented"] and checks["outward"]
    assert checks["volume_m3"] == pytest.approx(1.0, abs=1e-15)
    assert checks["euler_characteristic"] == 2


def test_surface_checks_find_holes_and_flips():
    holed = Tessellation(UNIT_CUBE_V, UNIT_CUBE_T[1:], np.repeat(np.arange(1, 7), 2)[1:])
    checks = surface_checks(holed)
    assert not checks["closed"] and checks["n_boundary_edges"] == 3
    flipped = UNIT_CUBE_T.copy()
    flipped[0] = flipped[0, [0, 2, 1]]
    report = edge_report(flipped)
    assert report["n_inconsistent_edges"] == 3 and report["n_boundary_edges"] == 0


# -------------------------------------------------------------------- tessellation
@pytest.mark.parametrize("name", sorted(SHAPES))
def test_tessellation_is_closed_manifold_and_outward(name):
    build, exact_mm3 = SHAPES[name]
    tess = tessellate(build(), MM, linear_deflection=0.01 * MM, relative=False)
    checks = surface_checks(tess)
    assert checks["closed"], checks
    assert checks["edge_manifold"] and checks["consistently_oriented"]
    assert checks["n_degenerate_triangles"] == 0
    assert checks["outward"]
    assert all(b["closed"] and b["consistently_oriented"] and b["volume_m3"] > 0 for b in checks["bodies"])
    # every triangle has a valid face id and every CAD face has triangles
    assert tess.tri_face.min() >= 1 and tess.tri_face.max() == tess.n_faces
    assert checks["faces_without_triangles"] == []
    # the CAD volume from the B-rep is the exact one
    assert tess.body_volume_cad.sum() == pytest.approx(exact_mm3 * MM**3, rel=1e-9)
    assert tess.meta["weld_max_gap_m"] <= 1e-12
    # the edges close in Euler's formula: genus 0 per body, except the tube and plate (genus 1)
    genus = {"tube": 1, "plate_with_hole": 1}.get(name, 0)
    assert checks["euler_characteristic"] == tess.n_bodies * (2 - 2 * genus)


def test_box_normals_point_away_from_the_centre():
    tess = tessellate(box(), MM)
    areas, normals = tess.areas_normals()
    centroid = tess.vertices[tess.triangles].mean(axis=1)
    centre = np.array([20.0, 15.0, 10.0]) * MM
    assert (np.einsum("ij,ij->i", centroid - centre, normals) > 0).all()
    np.testing.assert_allclose(np.abs(normals).max(axis=1), 1.0, atol=1e-12)  # axis-aligned facets


def test_tube_normals_are_radial_outward_and_inward():
    tess = tessellate(tube(), MM, linear_deflection=0.05 * MM, relative=False)
    _, normals = tess.areas_normals()
    centroid = tess.vertices[tess.triangles].mean(axis=1)
    radial = centroid[:, :2] / np.linalg.norm(centroid[:, :2], axis=1)[:, None]
    r = np.linalg.norm(centroid[:, :2], axis=1)
    side = np.abs(normals[:, 2]) < 1e-9
    outer = side & (r > 25 * MM)
    inner = side & (r < 25 * MM)
    assert outer.sum() > 0 and inner.sum() > 0
    assert (np.einsum("ij,ij->i", normals[outer, :2], radial[outer]) > 0.99).all()
    assert (np.einsum("ij,ij->i", normals[inner, :2], radial[inner]) < -0.99).all()
    caps = ~side
    np.testing.assert_allclose(np.abs(normals[caps, 2]), 1.0, atol=1e-12)
    top = caps & (centroid[:, 2] > 20 * MM)
    assert (normals[top, 2] > 0).all() and (normals[caps & ~top, 2] < 0).all()


@pytest.mark.parametrize("name", ["tube", "plate_with_hole"])
def test_volume_and_face_areas_converge(name):
    build, exact_mm3 = SHAPES[name]
    shape = build()
    rows = []
    for deflection_mm in (0.3, 0.1, 0.03, 0.01, 0.003):
        tess = tessellate(shape, MM, linear_deflection=deflection_mm * MM, angular_deflection=1.0, relative=False)
        checks = surface_checks(tess)
        vol_err = abs(checks["volume_m3"] - exact_mm3 * MM**3) / (exact_mm3 * MM**3)
        rows.append((deflection_mm, tess.n_triangles, vol_err, checks["face_area_max_rel_error"]))
    print(f"\n{name}: deflection_mm, n_triangles, volume rel error, max face-area rel error")
    for row in rows:
        print(f"  {row[0]:6.3f} {row[1]:7d} {row[2]:.3e} {row[3]:.3e}")
    vol = np.array([r[2] for r in rows])
    area = np.array([r[3] for r in rows])
    assert (np.diff(vol) < 0).all() and (np.diff(area) < 0).all()
    # chord error is second order in the facet angle, so the errors scale with the deflection:
    # 100x smaller deflection -> at least 30x smaller error
    assert vol[-1] < vol[0] / 30 and area[-1] < area[0] / 30
    assert vol[-1] < 5e-5 and area[-1] < 1e-4


def test_planar_faces_are_exact_at_any_deflection():
    tess = tessellate(box(), MM, linear_deflection=0.5, relative=True)
    checks = surface_checks(tess)
    np.testing.assert_allclose(checks["face_area_m2"], checks["face_area_cad_m2"], rtol=1e-12)
    assert checks["volume_m3"] == pytest.approx(24000 * MM**3, rel=1e-12)


def test_face_ids_follow_the_original_shapes_map_order():
    from OCP.BRepGProp import BRepGProp
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp

    shape = SHAPES["plate_with_hole"][0]()
    tess = tessellate(shape, MM, linear_deflection=0.01 * MM, relative=False)
    fmap = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
    areas, _ = tess.areas_normals()
    centroids = tess.vertices[tess.triangles].mean(axis=1)
    for fid in range(1, fmap.Size() + 1):
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(fmap.FindKey(fid), props)
        sel = tess.tri_face == fid
        assert props.Mass() * MM**2 == pytest.approx(tess.face_area_cad[fid - 1], rel=1e-12)
        centre = (centroids[sel] * areas[sel, None]).sum(axis=0) / areas[sel].sum()
        np.testing.assert_allclose(centre, np.array(props.CentreOfMass().Coord()) * MM, atol=0.05 * MM)


def test_input_shape_is_not_modified_and_reruns_are_identical():
    from OCP.BRep import BRep_Tool
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    shape = tube()
    first = tessellate(shape, MM, linear_deflection=0.02 * MM, relative=False)
    second = tessellate(shape, MM, linear_deflection=0.02 * MM, relative=False)
    assert np.array_equal(first.vertices, second.vertices)
    assert np.array_equal(first.triangles, second.triangles)
    assert np.array_equal(first.tri_face, second.tri_face)
    fmap = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
    assert all(BRep_Tool.Triangulation_s(TopoDS.Face(fmap.FindKey(i)), TopLoc_Location()) is None
               for i in range(1, fmap.Size() + 1))
    coarse = tessellate(shape, MM, linear_deflection=0.5 * MM, relative=False)
    assert coarse.n_triangles < first.n_triangles  # not reusing a finer cached triangulation


def test_without_welding_the_faces_are_separate():
    tess = tessellate(box(), MM, weld=False)
    checks = surface_checks(tess)
    assert tess.n_vertices == 24 and checks["n_boundary_edges"] == 24 and not checks["closed"]
    healed = tessellate(box(), MM, weld=False, weld_tolerance=1e-9)
    assert healed.n_vertices == 8 and surface_checks(healed)["closed"]


def test_two_bodies_have_their_own_surfaces():
    tess = tessellate(SHAPES["two_boxes"][0](), MM)
    assert tess.n_bodies == 2 and tess.n_faces == 12
    assert [sorted(f.tolist()) for f in tess.body_faces] == [list(range(1, 7)), list(range(7, 13))]
    checks = surface_checks(tess)
    assert [b["volume_m3"] for b in checks["bodies"]] == pytest.approx([8000 * MM**3] * 2, rel=1e-12)


def test_tessellate_model_reads_the_brep(tmp_path):
    shape = SHAPES["l_shape"][0]()
    model = model_from_shape(shape, tmp_path, "l")
    tess = tessellate_model(model, linear_deflection=0.01 * MM, relative=False)
    direct = tessellate(shape, MM, linear_deflection=0.01 * MM, relative=False)
    assert np.allclose(tess.vertices, direct.vertices) and np.array_equal(tess.tri_face, direct.tri_face)
    assert tess.meta["model_id"] == model.id
    assert tess.body_volume_cad[0] == pytest.approx(model.bodies[0].volume, rel=1e-12)
    broken = model.model_copy(update={"faces": model.faces[:-1]})
    with pytest.raises(GeometryError) as err:
        tessellate_model(broken)
    assert err.value.code == "face_count_mismatch"


def test_empty_shape_is_rejected():
    from OCP.TopoDS import TopoDS_Shape

    with pytest.raises(GeometryError):
        tessellate(TopoDS_Shape(), MM)
