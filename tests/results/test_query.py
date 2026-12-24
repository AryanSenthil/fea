"""Queries: extremes, probes, face and volume integrals, resultants, mass. Tolerances stated per test."""

import time

import numpy as np
import pytest

from fea.core.errors import InputError, MeshError
from fea.core.materials import get_material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem.elemgeom import tri_geometry
from fea.fem.shape import tet10_shape, tri_rule_degree
from fea.results import query

SIZE = (1.0, 2.0, 3.0)


def quad_field(x):
    x, y, z = x[..., 0], x[..., 1], x[..., 2]
    return 1 + 2 * x - y + 0.5 * z + x * y - 3 * z**2 + y * z + 0.25 * x**2


def curved_mesh(divisions=(3, 3, 3), amp=0.04):
    """A box whose midside nodes are pushed by a smooth field, so every element is curved."""
    m = box_mesh(SIZE, divisions)
    nodes = m.nodes.copy()
    mid = np.unique(m.tets[:, 4:])
    x = nodes[mid] / np.asarray(SIZE)
    h = np.asarray(SIZE) / np.asarray(divisions)
    disp = amp * h * np.column_stack([np.sin(2.1 * x[:, 1] + 0.3) * np.cos(1.7 * x[:, 2]),
                                      np.sin(1.9 * x[:, 2] + 0.5) * np.cos(2.3 * x[:, 0]),
                                      np.sin(2.7 * x[:, 0] + 0.1) * np.cos(1.3 * x[:, 1])])
    nodes[mid] += disp
    c = Mesh(nodes=nodes, tets=m.tets, tet_body=m.tet_body, tris=m.tris, tri_face=m.tri_face, tri_tet=m.tri_tet,
             tri_local=m.tri_local, meta={**m.meta, "curved": True})
    c.validate()
    return c


def random_interior_points(mesh, n, rng, margin=0.02):
    """Random points inside random elements: physical point, element and reference coordinates."""
    tet = rng.integers(0, mesh.n_tets, n)
    b = rng.dirichlet(np.ones(4), n) * (1 - 4 * margin) + margin
    xi = b[:, 1:]
    N = tet10_shape(xi)
    x = np.einsum("ka,kai->ki", N, mesh.nodes[mesh.tets[tet]])
    return x, tet, xi, N


# ------------------------------------------------------------------- probe
def test_probe_straight_reproduces_quadratic_field():
    mesh = box_mesh(SIZE, (4, 4, 4))
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 1, size=(5000, 3)) * np.asarray(SIZE)
    v = query.probe(mesh, quad_field(mesh.nodes), pts)
    np.testing.assert_allclose(v, quad_field(pts), rtol=0, atol=1e-10)


def test_probe_curved_reproduces_isoparametric_field():
    mesh = curved_mesh()
    assert not query.straight_elements(mesh).any()
    rng = np.random.default_rng(1)
    x, tet, xi, N = random_interior_points(mesh, 5000, rng)
    f = quad_field(mesh.nodes)
    expect = np.einsum("ka,ka->k", N, f[mesh.tets[tet]])
    loc = query.PointLocator(mesh)
    where = loc.locate(x)
    assert where.found.all()
    v = loc.interpolate(f, where)
    np.testing.assert_allclose(v, expect, rtol=0, atol=1e-10)
    # vector fields too
    vec = np.column_stack([f, 2 * f, -f])
    vv = query.probe(mesh, vec, x[:100], locator=loc)
    np.testing.assert_allclose(vv, expect[:100, None] * [1, 2, -1], rtol=0, atol=1e-10)


def test_probe_outside_is_nan_and_reported():
    mesh = curved_mesh(divisions=(2, 2, 2))
    pts = np.array([[0.5, 1.0, 1.5], [-0.5, 1.0, 1.5], [0.5, 1.0, 3.5], [5.0, 5.0, 5.0], [0.5, 2.6, 1.0]])
    v, outside = query.probe(mesh, quad_field(mesh.nodes), pts, return_outside=True)
    assert np.isfinite(v[0])
    assert np.isnan(v[1:]).all()
    assert outside.tolist() == [1, 2, 3, 4]


def test_probe_100k_points_time():
    mesh = box_mesh(SIZE, (20, 20, 20))
    loc = query.PointLocator(mesh)
    rng = np.random.default_rng(2)
    pts = rng.uniform(0, 1, size=(100_000, 3)) * np.asarray(SIZE)
    t = time.perf_counter()
    v = query.probe(mesh, quad_field(mesh.nodes), pts, locator=loc)
    dt = time.perf_counter() - t
    print(f"probe 100k points on {mesh.n_tets} TET10: {dt:.3f} s")
    np.testing.assert_allclose(v, quad_field(pts), rtol=0, atol=1e-10)
    assert dt < 10.0


def test_sample_line():
    mesh = box_mesh(SIZE, (3, 3, 3))
    out = query.sample_line(mesh, quad_field(mesh.nodes), (0.1, 0.1, 0.1), (0.9, 1.9, 2.9), 21)
    np.testing.assert_allclose(out["values"], quad_field(out["points"]), rtol=0, atol=1e-10)
    assert out["distance"][-1] == pytest.approx(np.linalg.norm([0.8, 1.8, 2.8]), rel=1e-14)
    beyond = query.sample_line(mesh, quad_field(mesh.nodes), (0.5, 1.0, 1.5), (0.5, 1.0, 4.5), 7)
    assert beyond["outside"].tolist() == [4, 5, 6]


# --------------------------------------------------------------- extremes
def test_extreme_and_top_n():
    mesh = box_mesh(SIZE, (2, 2, 2))
    f = mesh.nodes.sum(axis=1)
    e = query.extreme(mesh, f)
    assert e["value"] == pytest.approx(6.0) and e["coordinates"] == [1.0, 2.0, 3.0]
    assert e["faces"] == [BOX_FACES["x1"], BOX_FACES["y1"], BOX_FACES["z1"]] and e["bodies"] == [1]
    e = query.extreme(mesh, f, faces=[BOX_FACES["x0"]])
    assert e["coordinates"] == [0.0, 2.0, 3.0]
    e = query.extreme(mesh, f, kind="min")
    assert e["value"] == 0.0 and e["coordinates"] == [0.0, 0.0, 0.0]
    e = query.extreme(mesh, f - 5.5, kind="abs_max")
    assert e["value"] == pytest.approx(-5.5)
    top = query.top_n(mesh, f, 5)
    assert [t["rank"] for t in top] == [1, 2, 3, 4, 5]
    vals = [t["value"] for t in top]
    assert vals == sorted(vals, reverse=True) and vals[0] == pytest.approx(6.0)
    spaced = query.top_n(mesh, f, 3, min_separation=1.0)
    pts = np.array([t["coordinates"] for t in spaced])
    assert len(spaced) == 3
    assert min(np.linalg.norm(pts[i] - pts[j]) for i in range(3) for j in range(i + 1, 3)) > 1.0
    g = f.copy()
    g[0] = np.nan
    assert query.extreme(mesh, g, kind="min")["node"] != 0
    with pytest.raises(InputError):
        query.extreme(mesh, f[:-1])
    with pytest.raises(MeshError):
        query.extreme(mesh, f, faces=[99])


def test_deformed_extent():
    mesh = box_mesh(SIZE, (2, 2, 2))
    u = 0.01 * mesh.nodes
    d = query.deformed_extent(mesh, u)
    np.testing.assert_allclose(d["size"], 1.01 * np.asarray(SIZE), rtol=1e-14)
    np.testing.assert_allclose(d["size_change"], 0.01 * np.asarray(SIZE), rtol=1e-12)


# --------------------------------------------------------------- integrals
def test_face_integrals_of_linear_and_quadratic_fields():
    mesh = box_mesh(SIZE, (3, 4, 5))
    lin = lambda x: 2 + 3 * x[:, 0] - x[:, 1] + 4 * x[:, 2]  # noqa: E731
    f = lin(mesh.nodes)
    # face x1: x = 1, area 6, centroid (1, 1, 1.5)
    assert query.face_area(mesh, [BOX_FACES["x1"]]) == pytest.approx(6.0, rel=1e-14)
    c = np.array([[1.0, 1.0, 1.5]])
    assert query.face_integral(mesh, f, [BOX_FACES["x1"]]) == pytest.approx(6.0 * lin(c)[0], rel=1e-13)
    assert query.face_average(mesh, f, [BOX_FACES["x1"]]) == pytest.approx(lin(c)[0], rel=1e-13)
    # two faces at once: z0 (area 2, centroid (0.5, 1, 0)) and z1
    both = query.face_integral(mesh, f, [BOX_FACES["z0"], BOX_FACES["z1"]])
    assert both == pytest.approx(2.0 * lin(np.array([[0.5, 1, 0]]))[0] + 2.0 * lin(np.array([[0.5, 1, 3]]))[0], rel=1e-13)
    # quadratic: integral of y^2 over z0 = 1 * 2^3 / 3
    assert query.face_integral(mesh, mesh.nodes[:, 1] ** 2, [BOX_FACES["z0"]]) == pytest.approx(8.0 / 3.0, rel=1e-13)
    # vector field integrates componentwise
    vec = np.column_stack([f, 2 * f, np.ones(mesh.n_nodes)])
    np.testing.assert_allclose(query.face_integral(mesh, vec, [BOX_FACES["x1"]]), [6 * lin(c)[0], 12 * lin(c)[0], 6.0], rtol=1e-13)


def test_face_flux_signs():
    mesh = box_mesh(SIZE, (2, 2, 2))
    q = np.tile([5.0, -2.0, 1.0], (mesh.n_nodes, 1))
    assert query.face_flux(mesh, q, [BOX_FACES["x1"]]) == pytest.approx(5.0 * 6.0, rel=1e-13)
    assert query.face_flux(mesh, q, [BOX_FACES["x0"]]) == pytest.approx(-5.0 * 6.0, rel=1e-13)
    assert query.face_flux(mesh, q, [BOX_FACES["y1"]]) == pytest.approx(-2.0 * 3.0, rel=1e-13)
    total = query.face_flux(mesh, q, mesh.face_ids())
    assert abs(total) < 1e-12  # a uniform field has zero net flux


def consistent_nodal_traction(mesh, face_ids, traction):
    """Nodal forces F_a = integral of N_a t dA (what a solver's reaction would hold)."""
    tri = mesh.face_tris(face_ids)
    pts, w = tri_rule_degree(4)
    N, wdA, _, _ = tri_geometry(mesh.nodes, mesh.tris[tri], pts, w)
    fa = np.einsum("qa,tq->ta", N, wdA)[..., None] * np.asarray(traction)[None, None, :]
    out = np.zeros((mesh.n_nodes, 3))
    np.add.at(out, mesh.tris[tri].reshape(-1), fa.reshape(-1, 3))
    return out


@pytest.mark.parametrize("curved", [False, True])
def test_face_resultant_of_uniform_traction(curved):
    mesh = curved_mesh(divisions=(2, 2, 2)) if curved else box_mesh(SIZE, (3, 3, 3))
    t = np.array([1.0e5, -2.0e5, 3.0e5])
    face = BOX_FACES["z1"]
    r = consistent_nodal_traction(mesh, [face], t)
    about = np.array([0.3, -0.2, 0.7])
    res = query.face_resultant(mesh, r, [face], about=about)
    # same rule as the nodal loads: on a curved TRI6 face dA is not polynomial, so rules differ by ~1e-7
    area = query.face_area(mesh, [face], degree=4)
    first = query.face_integral(mesh, mesh.nodes, [face], degree=4)  # integral of x dA
    np.testing.assert_allclose(res["force"], area * t, rtol=1e-12)
    np.testing.assert_allclose(res["moment"], np.cross(first - area * about, t), rtol=1e-11, atol=1e-6)
    if not curved:
        assert area == pytest.approx(2.0, rel=1e-14)
        np.testing.assert_allclose(res["moment"], 2.0 * np.cross([0.5, 1.0, 3.0] - about, t), rtol=1e-12)
    assert res["force_unit"] == "N" and res["n_nodes"] == mesh.face_nodes([face]).size


def test_volume_integrals_straight():
    mesh = box_mesh(SIZE, (3, 3, 3))
    assert query.volume(mesh) == pytest.approx(6.0, rel=1e-14)
    x, y, z = mesh.nodes.T
    assert query.volume_integral(mesh, x) == pytest.approx(6.0 * 0.5, rel=1e-13)
    assert query.volume_integral(mesh, x * y) == pytest.approx(0.5 * 2.0 * 3.0, rel=1e-13)
    assert query.volume_integral(mesh, z**2) == pytest.approx(1 * 2 * 9.0, rel=1e-13)
    assert query.volume_average(mesh, 2 + x - y) == pytest.approx(2 + 0.5 - 1.0, rel=1e-13)
    elem = np.full(mesh.n_tets, 3.0)
    assert query.volume_integral(mesh, elem, location="element") == pytest.approx(18.0, rel=1e-13)


def test_volume_curved_matches_divergence_theorem():
    """V = 1/3 of the surface integral of x.n: two independent exact quadratures on curved TET10/TRI6."""
    mesh = curved_mesh()
    vol = query.volume(mesh)
    surf = query.face_flux(mesh, mesh.nodes, mesh.face_ids(), degree=6) / 3.0
    assert vol == pytest.approx(surf, rel=1e-12)
    assert abs(vol - 6.0) > 1e-6  # the curving really moved the boundary
    # integral of a nodal field equals the probe-free isoparametric integral computed by brute force
    f = quad_field(mesh.nodes)
    from fea.fem.elemgeom import tet_geometry
    from fea.fem.shape import tet_rule

    pts, w = tet_rule(24)
    _, wdet, _ = tet_geometry(mesh.nodes, mesh.tets, pts, w)
    ref = np.einsum("eq,qa,ea->", wdet, tet10_shape(pts), f[mesh.tets])
    assert query.volume_integral(mesh, f) == pytest.approx(ref, rel=1e-12)


def two_body_mesh():
    a = box_mesh((1.0, 1.0, 1.0), (2, 2, 2), body=1)
    b = box_mesh((2.0, 1.0, 0.5), (2, 2, 1), origin=(3.0, 0.0, 0.0), body=2)
    off = a.n_nodes
    return Mesh(nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + off]),
                tet_body=np.concatenate([a.tet_body, b.tet_body]), tris=np.vstack([a.tris, b.tris + off]),
                tri_face=np.concatenate([a.tri_face, b.tri_face + 6]),
                tri_tet=np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]), tri_local=np.concatenate([a.tri_local, b.tri_local]))


def test_mass_centroid_inertia_two_bodies():
    mesh = two_body_mesh()
    mesh.validate()
    steel, alu = get_material("steel"), get_material("aluminum_6061_t6")
    out = query.mass_and_centroid(mesh, {1: steel, 2: alu})
    m1, m2 = steel.density * 1.0, alu.density * 1.0
    c1, c2 = np.array([0.5, 0.5, 0.5]), np.array([4.0, 0.5, 0.25])
    assert out["mass"] == pytest.approx(m1 + m2, rel=1e-13)
    assert out["volume"] == pytest.approx(2.0, rel=1e-13)
    c = (m1 * c1 + m2 * c2) / (m1 + m2)
    np.testing.assert_allclose(out["centroid"], c, rtol=1e-13)

    def box_inertia(m, dims, ctr):
        a, b, h = dims
        own = m / 12.0 * np.diag([b * b + h * h, a * a + h * h, a * a + b * b])
        d = ctr - c
        return own + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))

    expect = box_inertia(m1, (1, 1, 1), c1) + box_inertia(m2, (2, 1, 0.5), c2)
    np.testing.assert_allclose(out["inertia"], expect, rtol=1e-12, atol=1e-9 * np.abs(expect).max())
    assert [b["body"] for b in out["bodies"]] == [1, 2]
    assert out["bodies"][1]["mass"] == pytest.approx(m2, rel=1e-13)
    with pytest.raises(InputError):
        query.mass_and_centroid(mesh, {1: steel})


# ------------------------------------------------------------ singularities
def l_shaped_mesh():
    """An L-shaped extrusion: [0,2]x[0,2]x[0,1] minus the quadrant x>1, y>1. Faces tagged by plane."""
    m = box_mesh((2.0, 2.0, 1.0), (4, 4, 2))
    cen = m.nodes[m.tets[:, :4]].mean(axis=1)
    keep = ~((cen[:, 0] > 1.0) & (cen[:, 1] > 1.0))
    tets = m.tets[keep]
    tris, tri_tet, tri_local = boundary_tris(tets)
    c = m.nodes[tris[:, :3]].mean(axis=1)
    face = np.zeros(len(tris), dtype=np.int32)
    tol = 1e-9
    face[np.abs(c[:, 0]) < tol] = 1
    face[np.abs(c[:, 0] - 2) < tol] = 2
    face[np.abs(c[:, 1]) < tol] = 3
    face[np.abs(c[:, 1] - 2) < tol] = 4
    face[np.abs(c[:, 2]) < tol] = 5
    face[np.abs(c[:, 2] - 1) < tol] = 6
    face[(np.abs(c[:, 0] - 1) < tol) & (c[:, 1] > 1)] = 7  # re-entrant wall facing +x
    face[(np.abs(c[:, 1] - 1) < tol) & (c[:, 0] > 1)] = 8  # re-entrant wall facing +y
    assert face.min() > 0
    mesh = Mesh(nodes=m.nodes, tets=tets, tet_body=m.tet_body[keep], tris=tris, tri_face=face, tri_tet=tri_tet, tri_local=tri_local)
    mesh.validate()
    return mesh


def node_at(mesh, p):
    return int(np.argmin(np.linalg.norm(mesh.nodes - np.asarray(p), axis=1)))


def test_singularity_reentrant_edge():
    mesh = l_shaped_mesh()
    note = query.stress_at_singularity_note(mesh, node_at(mesh, (1, 1, 0.5)))
    assert note["likely_singular"]
    r = note["reasons"][0]
    assert r["code"] == "reentrant_edge" and r["faces"] == [7, 8] and r["angle_deg"] == pytest.approx(90.0)
    convex = query.stress_at_singularity_note(mesh, node_at(mesh, (0, 0, 0.5)))
    assert not convex["likely_singular"]
    flat = query.stress_at_singularity_note(mesh, node_at(mesh, (0.5, 0, 0.5)))
    assert not flat["likely_singular"] and "limits" in flat


def test_singularity_support_and_load_edges():
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    study = {"supports": [{"kind": "fixed", "faces": {"by": "id", "ids": [1]}}],
             "loads": [{"kind": "pressure", "faces": {"by": "id", "ids": [6]}, "magnitude": 1e6}]}
    edge = query.stress_at_singularity_note(mesh, node_at(mesh, (0, 0.5, 0)), study=study)
    assert [r["code"] for r in edge["reasons"]] == ["support_edge"]
    inner = query.stress_at_singularity_note(mesh, node_at(mesh, (0, 0.5, 0.5)), study=study)
    assert inner["reasons"] == [] and not inner["likely_singular"]  # inside a support the stress is bounded
    load = query.stress_at_singularity_note(mesh, node_at(mesh, (0.5, 0, 1)), study=study)
    assert load["reasons"] == []  # the edge of a pressure: the stress jumps there and stays bounded
    free = query.stress_at_singularity_note(mesh, node_at(mesh, (0.5, 0.5, 0.5)), study=study)
    assert not free["likely_singular"]
    r = np.zeros((mesh.n_nodes, 3))
    n = node_at(mesh, (1, 0.5, 0.5))
    r[n] = [1.0, 0, 0]
    cn = query.stress_at_singularity_note(mesh, n, reaction_force=r)
    assert cn["reasons"] == [] and "this node is held" in cn["limits"]  # without the study the supports are not known
