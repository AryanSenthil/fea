"""Wall-thickness maps: closed-form checks on plates, hollow boxes, T-junctions, spheres and cylinders."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.testing import box_mesh
from fea.mesh.thickness import (
    ELEMENTS_THROUGH_THICKNESS,
    SIZE_CAP_DIAGONAL_DIVISOR,
    STATUS,
    _sample_pattern,
    suggest_element_size,
    surface_from_mesh,
    thickness_map,
    thin_region_report,
    wall_thickness_summary,
)

MM = 1e-3


# ------------------------------------------------------------------------------------------ shapes
def grid_solid(xs, ys, zs, occ):
    """Closed outward surface of a union of grid cells. Face id = 1000 * (box face code) + plane index."""
    g = [np.asarray(v, dtype=np.float64) for v in (xs, ys, zs)]
    occ = np.asarray(occ, dtype=bool)
    nx, ny, nz = occ.shape
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    V = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    def vid(ijk):
        return (ijk[..., 0] * (ny + 1) + ijk[..., 1]) * (nz + 1) + ijk[..., 2]

    tris, fids = [], []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        pad = np.pad(occ, [(1, 1) if ax == a else (0, 0) for ax in range(3)])
        before = np.take(pad, range(0, occ.shape[a] + 1), axis=a)
        after = np.take(pad, range(1, occ.shape[a] + 2), axis=a)
        for positive, mask in ((True, before & ~after), (False, after & ~before)):
            base = np.argwhere(mask)
            if not len(base):
                continue
            eb, ec = np.eye(3, dtype=np.int64)[b], np.eye(3, dtype=np.int64)[c]
            quad = np.stack([base, base + eb, base + eb + ec, base + ec], axis=1)
            if not positive:
                quad = quad[:, ::-1]
            q = vid(quad)
            tris += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
            code = 2 * a + (2 if positive else 1)
            fid = 1000 * code + base[:, a]
            fids += [fid, fid]
    return V, np.vstack(tris), np.concatenate(fids)


def icosphere(radius: float, level: int):
    t = (1.0 + math.sqrt(5.0)) / 2.0
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
         (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, dtype=np.float64) / np.linalg.norm(v) for v in V]
    for _ in range(level):
        cache: dict[tuple[int, int], int] = {}

        def mid(i, j, cache=cache):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = V[i] + V[j]
                V.append(m / np.linalg.norm(m))
                cache[key] = len(V) - 1
            return cache[key]

        newF = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            newF += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = newF
    V = radius * np.array(V)
    T = np.array(F, dtype=np.int64)
    vol = np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum()
    return V, (T if vol > 0 else T[:, [0, 2, 1]])


def cylinder(radius: float, length: float, n_theta: int, n_z: int):
    th = 2.0 * np.pi * np.arange(n_theta) / n_theta
    z = np.linspace(0.0, length, n_z + 1)
    ring = np.column_stack([radius * np.cos(th), radius * np.sin(th)])
    side = np.column_stack([np.tile(ring, (n_z + 1, 1)), np.repeat(z, n_theta)])
    V = np.vstack([side, [[0, 0, 0], [0, 0, length]]])
    cb, ct = len(side), len(side) + 1

    def v(i, j):
        return j * n_theta + i % n_theta

    T, F = [], []
    for j in range(n_z):
        for i in range(n_theta):
            T += [(v(i, j), v(i + 1, j), v(i + 1, j + 1)), (v(i, j), v(i + 1, j + 1), v(i, j + 1))]
            F += [1, 1]
    for i in range(n_theta):
        T += [(cb, v(i + 1, 0), v(i, 0)), (ct, v(i, n_z), v(i + 1, n_z))]
        F += [2, 3]
    return V, np.array(T, dtype=np.int64), np.array(F, dtype=np.int64)


def hollow_box():
    """50 x 40 x 30 mm box, 5 mm walls except a 1.5 mm wall at x = 50 mm."""
    xs, ys, zs = np.array([0, 5, 48.5, 50]) * MM, np.array([0, 5, 35, 40]) * MM, np.array([0, 5, 25, 30]) * MM
    occ = np.ones((3, 3, 3), dtype=bool)
    occ[1, 1, 1] = False
    return grid_solid(xs, ys, zs, occ)


def t_junction():
    """Base 60 x 20 x 4 mm with a 4 mm rib 30 mm tall on top, centred at x = 30 mm."""
    xs, ys, zs = np.array([0, 28, 32, 60]) * MM, np.array([0, 20]) * MM, np.array([0, 4, 34]) * MM
    occ = np.zeros((3, 1, 2), dtype=bool)
    occ[:, 0, 0] = True
    occ[1, 0, 1] = True
    return grid_solid(xs, ys, zs, occ)


def plate_surface():
    return surface_from_mesh(box_mesh((0.1, 0.1, 0.002), (10, 10, 1)))


# ------------------------------------------------------------------------------------------ tests
@pytest.mark.parametrize("spt", [1, 4])
def test_plate_two_mm_exact(spt):
    V, T, F = plate_surface()
    tm = thickness_map(V, T, face_ids=F, samples_per_triangle=spt, device="numpy")
    big = np.isin(F[tm.sample_triangle], [5, 6])
    assert np.all(tm.status == STATUS["central"])
    assert np.max(np.abs(tm.thickness[big] / 0.002 - 1.0)) <= 1e-6
    assert abs(tm.min_thickness / 0.002 - 1.0) <= 1e-6
    assert tm.thinnest()["face_id"] in (5, 6)
    side = ~big
    assert np.allclose(tm.thickness[side], 0.1, rtol=1e-9)  # rays from the rim run across the plate
    assert tm.n_rays == len(T) * spt * 7
    faces = tm.face_summaries()
    assert faces[5]["min_m"] == pytest.approx(0.002, rel=1e-6) and faces[5]["area_m2"] == pytest.approx(0.01, rel=1e-12)
    assert tm.percentile(50) == pytest.approx(0.002, rel=1e-6)
    assert tm.info["closed"] and not tm.info["flipped_orientation"]
    assert tm.info["enclosed_volume_m3"] == pytest.approx(0.1 * 0.1 * 0.002, rel=1e-12)


def test_plate_sphere_method():
    V, T, F = plate_surface()
    tm = thickness_map(V, T, face_ids=F, device="numpy", method="sphere")
    big = np.isin(F[tm.sample_triangle], [5, 6])
    assert np.all(tm.status[big] == STATUS["ball"])
    assert np.max(np.abs(tm.thickness[big] / 0.002 - 1.0)) <= 1e-9
    # rim strips: the ball is pinched by the large faces (edge ball), so the ray value is kept
    assert np.all(tm.status[~big] == STATUS["edge_ball"])
    assert np.all(tm.thickness <= tm.ray_thickness * (1 + 1e-12))


def test_hollow_box_finds_thin_wall():
    V, T, F = hollow_box()
    tm = thickness_map(V, T, face_ids=F, device="numpy")
    assert tm.info["closed"] and tm.info["n_inconsistent_edges"] == 0
    assert tm.min_thickness == pytest.approx(1.5 * MM, rel=1e-9)
    th = tm.thinnest()
    x, y, z = th["point_m"]
    assert min(abs(x - 48.5 * MM), abs(x - 50 * MM)) < 1e-12
    assert 5 * MM < y < 35 * MM and 5 * MM < z < 25 * MM
    assert th["opposite_m"][0] == pytest.approx(48.5 * MM if x > 49 * MM else 50 * MM, abs=1e-12)
    # the other walls read 5 mm where they face the cavity
    inner_x0 = F[tm.sample_triangle] == 2001  # cavity face at x = 5 mm, normal +x
    assert np.allclose(tm.thickness[inner_x0], 5 * MM, rtol=1e-9)

    regions = thin_region_report(tm, element_size=1.0 * MM)
    assert len(regions) == 2  # the cavity face and the outer face over the cavity
    for r in regions:
        assert r["min_thickness_m"] == pytest.approx(1.5 * MM, rel=1e-9)
        assert r["elements_through"] == pytest.approx(1.5, rel=1e-9)
    assert {tuple(r["face_ids"]) for r in regions} == {(1002,), (2003,)}  # cavity face x = 48.5 mm, outer face x = 50 mm
    assert thin_region_report(tm, element_size=0.5 * MM) == []
    json.dumps(regions)


def test_t_junction_sphere_beats_ray():
    V, T, F = t_junction()
    tm = thickness_map(V, T, face_ids=F, samples_per_triangle=9, device="numpy", method="sphere")
    p = tm.points
    bottom = F[tm.sample_triangle] == 5000
    under_rib = bottom & (p[:, 0] > 28 * MM) & (p[:, 0] < 32 * MM) & (p[:, 1] > 3 * MM) & (p[:, 1] < 17 * MM)
    assert under_rib.sum() >= 6
    x = p[under_rib, 0]
    r_exact = (np.minimum((x - 28 * MM) ** 2, (x - 32 * MM) ** 2) + (4 * MM) ** 2) / (8 * MM)
    assert np.all(tm.status[under_rib] == STATUS["ball"])
    assert np.max(np.abs(tm.thickness[under_rib] / (2 * r_exact) - 1.0)) <= 1e-9
    assert np.allclose(tm.ray_thickness[under_rib], 34 * MM, rtol=1e-9)  # the ray runs up the rib
    away = bottom & ((p[:, 0] < 24 * MM) | (p[:, 0] > 36 * MM)) & (p[:, 1] > 3 * MM) & (p[:, 1] < 17 * MM)
    assert away.any() and np.allclose(tm.thickness[away], 4 * MM, rtol=1e-9)
    assert np.all(tm.thickness[tm.valid] <= tm.ray_thickness[tm.valid] * (1 + 1e-12))


def test_cylinder_chord_closed_form():
    R, L, n = 10 * MM, 40 * MM, 64
    V, T, F = cylinder(R, L, n, 8)
    tm = thickness_map(V, T, face_ids=F, device="numpy")
    sf = F[tm.sample_triangle]
    chord = 2 * R * math.cos(math.pi / n)  # flat facets: the chord between parallel opposite facets
    assert np.max(np.abs(tm.thickness[sf == 1] / chord - 1.0)) <= 1e-9
    assert np.max(np.abs(tm.thickness[sf != 1] / L - 1.0)) <= 1e-9
    faceting = 1.0 - math.cos(math.pi / n)  # vs the true diameter 2R: 1.2e-3 at n = 64
    assert np.max(np.abs(tm.thickness[sf == 1] / (2 * R) - 1.0)) <= faceting * (1 + 1e-6)


def test_sphere_chord_within_faceting():
    R = 10 * MM
    V, T = icosphere(R, 3)
    tm = thickness_map(V, T, device="numpy")
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    n = np.cross(B - A, C - A)
    r_in = np.min(np.abs(np.einsum("ij,ij->i", n / np.linalg.norm(n, axis=1)[:, None], A)))
    faceting = 1.0 - r_in / R
    err = np.abs(tm.thickness / (2 * R) - 1.0)
    assert np.all(tm.valid)
    assert err.max() <= faceting, (err.max(), faceting)
    ball = thickness_map(V, T, device="numpy", method="sphere")
    assert np.abs(ball.thickness / (2 * R) - 1.0).max() <= faceting


def test_open_surface_reports_misses():
    m = box_mesh((0.1, 0.1, 0.002), (10, 10, 1))
    keep = m.tri_face != 6  # drop the top face
    tm = thickness_map(m.nodes, m.tris[keep, :3], face_ids=m.tri_face[keep], device="numpy")
    assert not tm.info["closed"] and tm.info["n_boundary_edges"] == 40
    bottom = m.tri_face[keep][tm.sample_triangle] == 5
    assert np.all(tm.status[bottom] == STATUS["miss"]) and np.all(np.isnan(tm.thickness[bottom]))
    s = wall_thickness_summary(tm)
    assert s["status_counts"]["miss"] == int(bottom.sum())
    json.dumps(s)


def test_inward_surface_is_flipped():
    V, T, F = hollow_box()
    ref = thickness_map(V, T, face_ids=F, device="numpy")
    tm = thickness_map(V, T[:, [0, 2, 1]], face_ids=F, device="numpy")
    assert tm.info["flipped_orientation"] and tm.info["enclosed_volume_m3"] > 0
    np.testing.assert_allclose(tm.thickness, ref.thickness, rtol=1e-12)


def test_ring_rescues_a_leaking_ray():
    m = box_mesh((0.01, 0.01, 0.01), (10, 10, 1))
    V, T, F = surface_from_mesh(m)
    bottom = np.flatnonzero(F == 5)
    c = V[T[bottom]].mean(axis=1)
    hole = bottom[np.argmin(np.linalg.norm(c[:, :2] - 0.005, axis=1))]
    keep = np.arange(len(T)) != hole
    tm = thickness_map(V, T[keep], face_ids=F[keep], device="numpy")
    ring = tm.status == STATUS["ring"]
    assert ring.sum() >= 1
    assert np.all(F[keep][tm.sample_triangle[ring]] == 6)
    assert np.allclose(tm.thickness[ring], 0.01, rtol=1e-12)  # ring depths projected on the normal
    single = thickness_map(V, T[keep], face_ids=F[keep], device="numpy", cone_rays=1)
    assert np.all(single.status[ring] == STATUS["miss"])


def test_misoriented_triangle_is_detected():
    m = box_mesh((0.01, 0.01, 0.01), (4, 4, 4))
    V, T, F = surface_from_mesh(m)
    T = T.copy()
    bad = np.flatnonzero(F == 6)[3]
    T[bad] = T[bad, [0, 2, 1]]
    tm = thickness_map(V, T, face_ids=F, device="numpy")
    assert tm.info["n_inconsistent_edges"] == 3
    own = tm.sample_triangle == bad
    assert np.all(tm.status[own] == STATUS["miss"])  # its inward normal points out of the part


def test_split_quadratic_surface():
    m = box_mesh((0.1, 0.1, 0.002), (5, 5, 1))
    V, T, F = surface_from_mesh(m, split_quadratic=True)
    assert len(T) == 4 * m.n_tris
    tm = thickness_map(V, T, face_ids=F, device="numpy", cone_rays=1)
    a = tm.weights.sum()
    assert a == pytest.approx(2 * (0.1 * 0.1 + 2 * 0.1 * 0.002), rel=1e-12)
    assert tm.min_thickness == pytest.approx(0.002, rel=1e-9)


def test_sample_pattern():
    for n in (1, 4, 9, 16):
        pat = _sample_pattern(n)
        assert pat.shape == (n, 2)
        assert np.allclose(pat.mean(axis=0), 1 / 3)
        assert np.all(pat > 0) and np.all(pat.sum(axis=1) < 1)
    with pytest.raises(InputError):
        _sample_pattern(3)


def test_bad_inputs():
    V, T, F = plate_surface()
    with pytest.raises(InputError):
        thickness_map(V, T, method="voxel")
    with pytest.raises(InputError):
        thickness_map(V, T[:, :2])
    with pytest.raises(InputError):
        thickness_map(V, T + len(V))
    with pytest.raises(InputError):
        thickness_map(V, T, face_ids=F[:-1])
    with pytest.raises(InputError):
        thickness_map(V, T, device="tpu")


def test_suggest_element_size():
    V, T, F = plate_surface()
    tm = thickness_map(V, T, face_ids=F, device="numpy", cone_rays=1)
    acc = suggest_element_size(tm)
    assert acc == pytest.approx(0.002 / ELEMENTS_THROUGH_THICKNESS["accurate"], rel=1e-9)
    assert suggest_element_size(tm, fidelity="quick") == pytest.approx(0.002 / ELEMENTS_THROUGH_THICKNESS["quick"], rel=1e-9)
    assert suggest_element_size(tm, elements_through_thickness=4, fidelity="custom") == pytest.approx(0.0005, rel=1e-9)
    with pytest.raises(InputError):
        suggest_element_size(tm, fidelity="custom")
    # a chunky cube is capped by its size, not its thickness
    cube = surface_from_mesh(box_mesh((0.1, 0.1, 0.1), (2, 2, 2)))
    tc = thickness_map(*cube[:2], device="numpy", cone_rays=1)
    cap = tc.bbox_diagonal / SIZE_CAP_DIAGONAL_DIVISOR["accurate"]
    assert suggest_element_size(tc) == pytest.approx(cap, rel=1e-12)


def test_summary_is_json_safe():
    V, T, F = hollow_box()
    tm = thickness_map(V, T, face_ids=F, device="numpy", method="sphere")
    s = wall_thickness_summary(tm)
    text = json.dumps(s, allow_nan=False)
    assert s["min_m"] == pytest.approx(1.5 * MM, rel=1e-9)
    assert set(s["percentiles_m"]) == {"p1", "p5", "p50", "p95"}
    assert "1002" in s["faces"] and s["faces"]["1002"]["min_m"] == pytest.approx(1.5 * MM, rel=1e-9)
    assert s["n_rays"] == tm.n_rays > 0 and s["time_s"] > 0
    assert len(text) > 100


def test_deterministic():
    V, T, F = hollow_box()
    a = thickness_map(V, T, face_ids=F, device="numpy", method="sphere")
    b = thickness_map(V, T, face_ids=F, device="numpy", method="sphere")
    assert np.array_equal(a.thickness, b.thickness, equal_nan=True) and np.array_equal(a.status, b.status)


# ------------------------------------------------------------------------------------------ GPU
def _cases():
    yield "plate", plate_surface()
    yield "hollow_box", hollow_box()
    yield "t_junction", t_junction()
    V, T = icosphere(10 * MM, 2)
    yield "sphere", (V, T, None)
    yield "cylinder", cylinder(10 * MM, 40 * MM, 32, 4)


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["ray", "sphere"])
def test_gpu_matches_numpy(method):
    for name, (V, T, F) in _cases():
        ref = thickness_map(V, T, face_ids=F, device="numpy", method=method, samples_per_triangle=4)
        gpu = thickness_map(V, T, face_ids=F, device="cuda", method=method, samples_per_triangle=4)
        assert gpu.device.startswith("cuda")
        assert np.array_equal(ref.status, gpu.status), name
        ok = ref.valid
        rel = np.max(np.abs(gpu.thickness[ok] / ref.thickness[ok] - 1.0))
        assert rel <= 1e-6, (name, rel)


@pytest.mark.gpu
def test_gpu_plate_two_mm_exact():
    V, T, F = plate_surface()
    tm = thickness_map(V, T, face_ids=F, device="cuda", samples_per_triangle=9)
    big = np.isin(F[tm.sample_triangle], [5, 6])
    assert np.max(np.abs(tm.thickness[big] / 0.002 - 1.0)) <= 1e-6
    assert tm.min_thickness == pytest.approx(0.002, rel=1e-6)
    assert {"bvh_build", "ray_cast"} <= set(tm.timings)


@pytest.mark.gpu
def test_gpu_fine_sphere_chord():
    R = 10 * MM
    V, T = icosphere(R, 5)  # 20480 triangles
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    n = np.cross(B - A, C - A)
    faceting = 1.0 - np.min(np.abs(np.einsum("ij,ij->i", n / np.linalg.norm(n, axis=1)[:, None], A))) / R
    for method in ("ray", "sphere"):
        tm = thickness_map(V, T, device="cuda", method=method)
        err = np.abs(tm.thickness / (2 * R) - 1.0)
        assert np.all(tm.valid) and err.max() <= faceting, (method, err.max(), faceting)


@pytest.mark.slow
def test_warp_cpu_matches_numpy():
    V, T, F = hollow_box()
    ref = thickness_map(V, T, face_ids=F, device="numpy", method="sphere")
    cpu = thickness_map(V, T, face_ids=F, device="cpu", method="sphere")
    assert np.array_equal(ref.status, cpu.status)
    np.testing.assert_allclose(cpu.thickness, ref.thickness, rtol=1e-6)


def torus(R: float, r: float, nu: int, nv: int):
    u, v = np.meshgrid(2 * np.pi * np.arange(nu) / nu, 2 * np.pi * np.arange(nv) / nv, indexing="ij")
    X = np.column_stack([((R + r * np.cos(v)) * np.cos(u)).ravel(), ((R + r * np.cos(v)) * np.sin(u)).ravel(),
                         (r * np.sin(v)).ravel()])
    i, j = (a.ravel() for a in np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij"))
    a, b = i * nv + j, ((i + 1) % nu) * nv + j
    c, d = ((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv
    return X, np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])


@pytest.mark.gpu
@pytest.mark.slow
def test_speed_1m_rays_500k_triangles():
    V, T = torus(0.05, 0.01, 500, 500)  # 500k triangles, tube diameter 20 mm
    thickness_map(V, T, device="cuda", cone_rays=1)  # warm-up: kernel load, allocator
    tm = thickness_map(V, T, device="cuda", cone_rays=2)  # 500k samples x 2 rays = 1M rays
    assert tm.n_rays == 1_000_000
    gpu_s = tm.timings["bvh_build"] + tm.timings["ray_cast"]
    print(f"\n1M rays / 500k tris: build {tm.timings['bvh_build'] * 1e3:.1f} ms, cast {tm.timings['ray_cast'] * 1e3:.1f} ms, "
          f"whole map {tm.time_s:.3f} s")
    assert gpu_s < 1.0  # plan target (measurement 18), GPU part
    assert abs(tm.min_thickness / 0.02 - 1) < 1e-3 and np.all(tm.valid)
