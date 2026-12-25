"""The pure parts of the Gmsh path: signature matching, Gmsh-to-contract conversion, surface integrals.

Nothing here starts Gmsh; ``fea.mesh.gmsh_worker`` only imports it inside ``run_job``.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from fea.core.errors import MeshError, NotSupportedError
from fea.core.mesh import GMSH_TO_VTK_TET10, TET_EDGES, Mesh
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem.elemgeom import tet_geometry, tri_geometry
from fea.fem.shape import tet_rule_degree, tri_rule_degree
from fea.mesh import generate, tetwild
from fea.mesh.generate import surface_measures, to_contract, triangle_keys
from fea.mesh.gmsh_worker import WorkerFailure, match_signatures
from fea.mesh.surface import Tessellation

MATCH = {"model_size": 100.0, "rel_tol": 1e-4, "bbox_rel_tol": 1e-2, "ambiguity_ratio": 0.1}


def _sig(key, value, measure, centroid, bbox=None):
    c = np.asarray(centroid, dtype=float)
    return {key: value, "measure": measure, "centroid": c.tolist(), "bbox": list(bbox) if bbox else [*(c - 1), *(c + 1)]}


def _box_faces():
    """Signatures of the six faces of a 100 x 60 x 10 box, ids 1..6."""
    dims = (100.0, 60.0, 10.0)
    out = []
    for axis in range(3):
        area = np.prod([d for i, d in enumerate(dims) if i != axis])
        for side in (0.0, dims[axis]):
            c = [d / 2 for d in dims]
            c[axis] = side
            lo, hi = [0.0, 0.0, 0.0], list(dims)
            lo[axis] = hi[axis] = side
            out.append(_sig("id", len(out) + 1, float(area), c, lo + hi))
    return out


def test_importing_the_worker_module_does_not_load_gmsh():
    assert "gmsh" not in sys.modules


def test_match_finds_a_permutation_with_noise_below_the_tolerance():
    cad = _box_faces()
    rng = np.random.default_rng(0)
    order = rng.permutation(6)
    found = []
    for tag, k in enumerate(order, start=11):
        c = cad[k]
        found.append({"tag": tag, "measure": c["measure"] * (1 + 2e-5), "centroid": [v + 1e-3 for v in c["centroid"]],
                      "bbox": [v + 1e-7 for v in c["bbox"]]})
    got = match_signatures(cad, found, dim=2, what="face", **MATCH)
    assert got == {tag: int(k) + 1 for tag, k in enumerate(order, start=11)}


def test_match_fails_loudly_on_a_count_mismatch_and_on_a_changed_face():
    cad = _box_faces()
    found = [{"tag": c["id"], **{k: c[k] for k in ("measure", "centroid", "bbox")}} for c in cad]
    with pytest.raises(WorkerFailure) as err:
        match_signatures(cad, found[:5], dim=2, what="face", **MATCH)
    assert err.value.code == "geometry_mismatch" and "5 faces" in err.value.message
    found[2] = {**found[2], "measure": found[2]["measure"] * 1.01}  # 1 % off: 100 times the tolerance
    with pytest.raises(WorkerFailure) as err:
        match_signatures(cad, found, dim=2, what="face", **MATCH)
    assert err.value.code == "geometry_mismatch" and "matches nothing" in err.value.message


def test_match_uses_the_bounding_box_only_to_break_a_tie():
    # a disc and a cylinder band with the same area and centroid differ only by their boxes
    cad = [_sig("id", 1, 50.0, (0, 0, 5), (-4, -4, 5, 4, 4, 5)), _sig("id", 2, 50.0, (0, 0, 5), (-2, -2, 3, 2, 2, 7))]
    found = [_sig("tag", 7, 50.0, (0, 0, 5), (-2, -2, 3, 2, 2, 7)), _sig("tag", 8, 50.0, (0, 0, 5), (-4, -4, 5, 4, 4, 5))]
    assert match_signatures(cad, found, dim=2, what="face", **MATCH) == {7: 2, 8: 1}
    # identical in every respect: ambiguous, so it must fail rather than guess
    twins = [_sig("id", 1, 50.0, (0, 0, 5)), _sig("id", 2, 50.0, (0, 0, 5))]
    with pytest.raises(WorkerFailure, match="equally well"):
        match_signatures(twins, [_sig("tag", 7, 50.0, (0, 0, 5)), _sig("tag", 8, 50.0, (0, 0, 5))], dim=2, what="face", **MATCH)


def test_match_keeps_coincident_faces_of_two_bodies_apart_by_their_body():
    # the touching faces of two boxes share area, centroid and box; only the owning body tells them apart
    cad = [_sig("id", 2, 400.0, (20, 10, 10)), _sig("id", 7, 400.0, (20, 10, 10))]
    found = [_sig("tag", 2, 400.0, (20, 10, 10)), _sig("tag", 7, 400.0, (20, 10, 10))]
    got = match_signatures(cad, found, dim=2, what="face", allowed=[{7}, {2}], **MATCH)
    assert got == {2: 7, 7: 2}


def _as_gmsh(mesh: Mesh, flip_every: int = 3):
    """Undo the contract on a valid mesh: Gmsh node order, and some elements left-handed."""
    tets = mesh.tets.astype(np.int64).copy()
    swap = np.array([0, 2, 1, 3, 6, 5, 4, 7, 9, 8])
    tets[::flip_every] = tets[::flip_every][:, swap]
    inverse = np.argsort(GMSH_TO_VTK_TET10)
    return tets[:, inverse]


def test_to_contract_restores_order_handedness_and_parent_consistent_triangles():
    ref = box_mesh((2.0, 1.0, 1.0), (4, 2, 2))
    out = to_contract(ref.nodes, _as_gmsh(ref), ref.tet_body, ref.tris[:, :3], ref.tri_face,
                      {f: [f] for f in BOX_FACES.values()}, dict.fromkeys(BOX_FACES.values(), 1))
    assert int(out.pop("n_flipped")) == len(range(0, ref.n_tets, 3))
    mesh = Mesh(nodes=ref.nodes, tet_body=ref.tet_body, **out)
    mesh.validate()
    assert (mesh.corner_volumes() > 0).all()
    # mid-edge nodes sit on the contract's edges
    x = mesh.nodes[mesh.tets]
    mid = 0.5 * (x[:, TET_EDGES[:, 0]] + x[:, TET_EDGES[:, 1]])
    assert np.abs(x[:, 4:] - mid).max() < 1e-15
    # same tagged surface as the reference: every (sorted nodes, face id) pair appears once in both
    key = lambda m: sorted((tuple(sorted(t)), int(f)) for t, f in zip(m.tris.tolist(), m.tri_face.tolist(), strict=True))  # noqa: E731
    assert key(mesh) == key(ref)
    assert (np.diff(mesh.tri_face) >= 0).all()  # grouped by CAD face
    # outward normals: flat-triangle normals of the +x face point along +x
    _, n = mesh.tri_areas_normals(mesh.face_tris(BOX_FACES["x1"]))
    assert np.allclose(n, (1.0, 0.0, 0.0))


def test_a_mesh_with_more_corner_nodes_than_fit_into_one_number_gives_the_same_arrays(monkeypatch):
    """From 2.6 million corner nodes on, the triangles are matched another way; here a small mesh goes both ways."""
    ref = box_mesh((3.0, 2.0, 2.0), (3, 2, 2))
    args = (ref.nodes, _as_gmsh(ref), ref.tet_body, ref.tris[:, :3], ref.tri_face, {i: [i] for i in BOX_FACES.values()}, dict.fromkeys(BOX_FACES.values(), 1))
    packed = to_contract(*args)
    monkeypatch.setattr(generate, "PACKED_CORNERS", 1)
    wide = to_contract(*args)
    assert packed.keys() == wide.keys()
    for name in packed:
        assert np.array_equal(packed[name], wide[name]), name


def test_triangle_keys_tell_triangles_apart_beyond_the_old_limit():
    """With ten million corners the product of three numbers passes 2^64 and two triangles could get one key."""
    n = 10_000_000
    rng = np.random.default_rng(4)
    some = rng.integers(n - 2_000, n, size=(4_000, 3))
    some = some[(np.diff(np.sort(some, axis=1), axis=1) > 0).all(axis=1)]
    turned = some[:, [2, 0, 1]]
    a, b = triangle_keys(n, some, turned)
    assert np.array_equal(a, b)  # the order of the corners does not matter
    assert len(np.unique(a)) == len(np.unique(np.sort(some, axis=1), axis=0))
    # a pair of triangles that the single number does not tell apart: n * n * c0 + n * c1 + c2 wraps around at 2^64
    c0, rest = divmod(2**64, n * n)
    twins = np.array([[0, 5, 6], [c0, 5 + (rest // n), 6 + rest % n]], dtype=np.int64)
    assert (int(twins[1] @ [n * n, n, 1]) - int(twins[0] @ [n * n, n, 1])) % 2**64 == 0
    assert (twins < n).all() and (np.diff(twins, axis=1) > 0).all()
    (keys,) = triangle_keys(n, twins)
    assert keys[0] != keys[1]


def test_more_nodes_than_32_bits_count_are_refused_by_name():
    """Beyond the 32-bit node numbers a cast would wrap a number round to another node. The array here takes no memory."""
    ref = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    args = (_as_gmsh(ref), ref.tet_body, ref.tris[:, :3], ref.tri_face, {i: [i] for i in BOX_FACES.values()}, dict.fromkeys(BOX_FACES.values(), 1))
    assert generate.MOST_NODES == 2**31 - 1
    with pytest.raises(NotSupportedError, match="2,147,483,648 nodes; more than 2,147,483,647") as err:
        to_contract(np.broadcast_to(np.zeros(3), (2**31, 3)), *args)
    assert err.value.code == "mesh_too_large" and "larger element size" in err.value.hint
    generate.check_node_numbers(2**31 - 1)


def test_the_fallback_mesher_refuses_too_many_nodes_too(monkeypatch):
    ref = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    corners, tets = np.unique(ref.tets[:, :4], return_inverse=True)
    monkeypatch.setattr(tetwild, "_pytetwild", lambda: None)
    monkeypatch.setattr(tetwild, "_run_tetwild", lambda *args, **options: (ref.nodes[corners], tets.reshape(-1, 4).astype(np.int64)))
    monkeypatch.setattr(generate, "MOST_NODES", ref.n_nodes - 1)
    job = {"size_m": 1.0, "envelope_m": 1e-3, "threads": 1, "size_targets": [], "point_targets": [], "stop_energy": 10.0, "max_iterations": 80, "coarsen": False}
    with pytest.raises(NotSupportedError, match=f"the mesh has {ref.n_nodes} nodes") as err:
        tetwild._mesh_surface(Tessellation(ref.nodes, ref.tris[:, :3], ref.tri_face, n_faces=6), job, lambda fraction, message: None)
    assert err.value.code == "mesh_too_large"


def test_to_contract_emits_an_interface_triangle_once_per_side():
    a = box_mesh((1.0, 1.0, 1.0), (2, 2, 2), body=1)
    b = box_mesh((1.0, 1.0, 1.0), (2, 2, 2), origin=(1.0, 0.0, 0.0), body=2)
    # weld b onto a at x = 1 (both are the same structured split, so the interface matches node for node)
    nodes = np.vstack([a.nodes, b.nodes])
    _, first, inverse = np.unique(np.round(nodes, 9), axis=0, return_index=True, return_inverse=True)
    nodes, remap = nodes[np.sort(first)], np.argsort(np.argsort(first))[inverse.ravel()]
    tets = np.vstack([remap[a.tets], remap[b.tets + a.n_nodes]])
    body = np.concatenate([a.tet_body, b.tet_body])
    # surface 1..6 = body 1's faces, 11..16 = body 2's; the shared plane is surface 2 carrying faces 2 and 11
    surf_a, surf_b = a.tri_face.copy(), b.tri_face + 10
    keep_b = surf_b != 11
    corners = np.vstack([remap[a.tris[:, :3]], remap[b.tris[keep_b][:, :3] + a.n_nodes]])
    surface = np.concatenate([surf_a, surf_b[keep_b]])
    surface_faces = {s: [s] for s in (1, 3, 4, 5, 6, 12, 13, 14, 15, 16)} | {2: [2, 11]}
    face_body = dict.fromkeys(range(1, 7), 1) | dict.fromkeys(range(11, 17), 2)
    gmsh_tets = tets[:, np.argsort(GMSH_TO_VTK_TET10)]
    out = to_contract(nodes, gmsh_tets, body, corners, surface, surface_faces, face_body)
    out.pop("n_flipped")
    mesh = Mesh(nodes=nodes, tet_body=body, **out)
    mesh.validate()
    left, right = mesh.face_tris(2), mesh.face_tris(11)
    assert len(left) == len(right) == 8
    assert set(mesh.tet_body[mesh.tri_tet[left]]) == {1} and set(mesh.tet_body[mesh.tri_tet[right]]) == {2}
    assert np.array_equal(mesh.face_nodes(2), mesh.face_nodes(11))
    assert np.allclose(mesh.tri_areas_normals(left)[1], (1, 0, 0)) and np.allclose(mesh.tri_areas_normals(right)[1], (-1, 0, 0))
    areas, volumes = surface_measures(mesh)
    assert volumes == pytest.approx({1: 1.0, 2: 1.0}, rel=1e-13)
    assert areas[2] == pytest.approx(1.0, rel=1e-13) and areas[11] == pytest.approx(1.0, rel=1e-13)


def test_to_contract_refuses_untagged_outside_faces_and_orphan_triangles():
    ref = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    faces, bodies = {f: [f] for f in BOX_FACES.values()}, dict.fromkeys(BOX_FACES.values(), 1)
    keep = ref.tri_face != 3
    with pytest.raises(MeshError, match="outside faces"):
        to_contract(ref.nodes, _as_gmsh(ref), ref.tet_body, ref.tris[keep][:, :3], ref.tri_face[keep], faces, bodies)
    far = [int(np.flatnonzero(np.isclose(ref.nodes, p).all(axis=1))[0]) for p in ((0, 0, 0), (1, 0, 0), (0, 1, 1))]
    orphan = np.vstack([ref.tris[:, :3], [far]])  # three box corners: no tetrahedron has that face
    with pytest.raises(MeshError, match="no parent"):
        to_contract(ref.nodes, _as_gmsh(ref), ref.tet_body, orphan, np.append(ref.tri_face, 1), faces, bodies)
    with pytest.raises(MeshError, match="does not own"):
        to_contract(ref.nodes, _as_gmsh(ref), ref.tet_body, ref.tris[:, :3], ref.tri_face, faces, dict.fromkeys(BOX_FACES.values(), 2))


def _bulged(mesh: Mesh) -> Mesh:
    """Curve a box mesh by a smooth map, so its elements are genuinely quadratic."""
    x = mesh.nodes
    warped = x + 0.05 * np.column_stack([np.sin(2.0 * x[:, 1]) * x[:, 2], x[:, 0] * x[:, 2] ** 2, np.cos(1.5 * x[:, 0]) * x[:, 1]])
    return Mesh(nodes=warped, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
                tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)


def test_surface_measures_agree_with_the_fem_seam_on_a_curved_mesh():
    mesh = _bulged(box_mesh((1.0, 0.8, 0.6), (4, 3, 3)))
    areas, volumes = surface_measures(mesh)
    points, weights = tet_rule_degree(4)
    _, wdet, _ = tet_geometry(mesh.nodes, mesh.tets, points, weights)
    # the divergence-theorem volume is exact for quadratic triangles: it equals the element-wise integral
    assert volumes[1] == pytest.approx(float(wdet.sum()), rel=1e-12)
    points, weights = tri_rule_degree(8)
    for face in BOX_FACES.values():
        _, wda, _, _ = tri_geometry(mesh.nodes, mesh.tris[mesh.face_tris(face)], points, weights)
        # |J| is not a polynomial on a curved triangle; the 6-point rule agrees with a 16-point rule to 1e-6
        assert areas[face] == pytest.approx(float(wda.sum()), rel=1e-6)


def test_to_contract_refuses_an_element_whose_corners_alone_are_inverted():
    # A flat element whose fourth corner sits just below the base (corner volume < 0) while the mid-edge
    # nodes of its three upper edges bulge upward, so the curved element itself is right-handed.
    eps, bulge = 0.01, 0.1
    corners = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.3, 0.3, -eps)])
    mids = 0.5 * (corners[TET_EDGES[:, 0]] + corners[TET_EDGES[:, 1]])
    mids[3:, 2] = bulge  # edges (0,3), (1,3), (2,3)
    nodes = np.vstack([corners, mids])
    tet = np.arange(10)[None, :]
    from fea.fem.shape import tet10_grad

    centre = np.linalg.det(np.einsum("ai,aj->ij", nodes, tet10_grad(np.array([[0.25, 0.25, 0.25]]))[0]))
    corner_volume = np.linalg.det(corners[1:] - corners[0]) / 6.0
    assert centre > 0 and corner_volume < 0
    gmsh_tet = tet[:, np.argsort(GMSH_TO_VTK_TET10)]
    with pytest.raises(MeshError) as err:
        to_contract(nodes, gmsh_tet, np.ones(1, dtype=np.int32), np.array([[0, 1, 2]]), np.array([1]), {1: [1]}, {1: 1})
    # renumbering it as "left-handed" would have hidden the problem and turned the curved element inside out
    assert err.value.code == "invalid_elements" and "corner nodes" in err.value.message
