"""fTetWild fallback mesher (fea.mesh.tetwild): validity, envelope, face tags, bodies, dirty input."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest
from test_surface_shapes import MM, SHAPES, box, model_from_shape, plate_with_hole, tube

from fea.core.errors import InputError
from fea.core.geometry import FacesById, FacesByPlane
from fea.core.mesh import Mesh
from fea.core.study import LocalSize, MeshRecipe
from fea.geometry import fixtures
from fea.geometry.importer import read_step
from fea.mesh.quality import quality_checks
from fea.mesh.surface import SurfaceLocator, Tessellation, tessellate
from fea.mesh.tetwild import generate_mesh_tetwild

#: Target edge length of the routine test meshes, as a fraction of the bounding-box diagonal.
TEST_SIZE_REL = 0.1


def _diag(model) -> float:
    return float(np.linalg.norm(np.subtract(model.bbox[3:], model.bbox[:3])))


@pytest.fixture(scope="module")
def meshed(tmp_path_factory):
    """Mesh each test shape once (through the GeometryModel path), on demand."""
    cache: dict[str, dict] = {}
    folder = tmp_path_factory.mktemp("breps")

    def get(name: str) -> dict:
        if name not in cache:
            shape = SHAPES[name][0]()
            model = model_from_shape(shape, folder, name)
            calls: list[tuple[float | None, str]] = []
            t0 = time.perf_counter()
            mesh = generate_mesh_tetwild(model, MeshRecipe(size=TEST_SIZE_REL * _diag(model)),
                                         progress=lambda f, m: calls.append((f, m)))
            elapsed = time.perf_counter() - t0
            tess = tessellate(shape, MM, linear_deflection=0.01 * MM, relative=False)
            cache[name] = {"model": model, "mesh": mesh, "tess": tess, "time": elapsed, "progress": calls}
            meta = mesh.meta
            print(f"\n{name}: {elapsed:.2f} s, {mesh.n_tets} tets, {mesh.n_nodes} nodes; envelope "
                  f"{meta['envelope_m'] * 1e3:.4f} mm; hausdorff {meta['hausdorff']['max_m'] * 1e3:.4f} mm; "
                  f"volume rel diff {meta['volume']['relative_difference']:+.2e} "
                  f"(bound {meta['volume']['tolerance_bound_rel']:.2e}); ambiguous "
                  f"{meta['face_tagging']['ambiguous_fraction']:.4f}")
        return cache[name]

    return get


NAMES = sorted(SHAPES)


@pytest.mark.parametrize("name", NAMES)
def test_mesh_is_valid_straight_tet10(meshed, name):
    mesh = meshed(name)["mesh"]
    mesh.validate()
    assert mesh.n_tets > 100
    x = mesh.nodes
    for k, (i, j) in enumerate([(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]):
        np.testing.assert_allclose(x[mesh.tets[:, 4 + k]], 0.5 * (x[mesh.tets[:, i]] + x[mesh.tets[:, j]]), atol=1e-15)
    assert mesh.meta["curved"] is False and mesh.meta["deterministic"] is False
    assert mesh.meta["mesher"] == "ftetwild"
    json.dumps(mesh.meta)  # JSON-safe


@pytest.mark.parametrize("name", NAMES)
def test_volume_within_the_envelope_bound(meshed, name):
    item = meshed(name)
    volume = item["mesh"].meta["volume"]
    exact = SHAPES[name][1] * MM**3
    assert volume["cad_m3"] == pytest.approx(exact, rel=1e-9)
    assert volume["mesh_m3"] == pytest.approx(item["mesh"].corner_volumes().sum(), rel=1e-12)
    assert volume["within_bound"] is True
    assert abs(volume["mesh_m3"] - exact) <= volume["tolerance_bound_m3"]


@pytest.mark.parametrize("name", NAMES)
def test_surface_stays_within_the_envelope(meshed, name):
    meta = meshed(name)["mesh"].meta
    envelope = meta["envelope_m"]
    assert envelope == pytest.approx(1e-3 * _diag(meshed(name)["model"]), rel=1e-12)
    # fTetWild guarantees the mesh-to-input direction; the CAD tessellation itself is within its deflection
    assert meta["hausdorff"]["mesh_to_cad_m"] <= envelope * (1 + 1e-6)
    assert meta["hausdorff"]["cad_to_mesh_m"] <= 2 * envelope
    assert meta["tessellation"]["deflection_m"] <= 0.25 * envelope * (1 + 1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_every_cad_face_receives_triangles(meshed, name):
    item = meshed(name)
    mesh, model = item["mesh"], item["model"]
    assert sorted(set(mesh.tri_face.tolist())) == [f.id for f in model.faces]
    assert mesh.meta["face_tagging"]["faces_without_triangles"] == []
    assert mesh.meta["face_tagging"]["outside_envelope_fraction"] == 0.0
    assert mesh.meta["face_tagging"]["ambiguous_fraction"] <= 0.05


@pytest.mark.parametrize("name", NAMES)
def test_planar_faces_are_tagged_exactly(meshed, name):
    """Every triangle on a planar face carries its tag, and none is tilted, except for a sliver at an edge: fTetWild may lower a corner
    by the envelope there, which tilts a triangle only two envelopes high a good deal. The plane is still the right face up to
    45 degrees (cos 0.707), where the face on the other side of a right-angled edge fits as well. A sliver with a corner farther
    than one envelope from the plane goes to the other face, whatever its normal (1 of 61 meshes had some, up to 1.14 envelopes).
    Only where the corners are not all within one envelope of any single face does the normal decide: such a sliver may be up to two off.

    Every run differs. On the tube the worst cosine was below 0.99 in 6 of 164 meshes and below 0.9 in 2 (0.84 and 0.76); where it was measured
    (0.84), the two tilted slivers were 6e-5 of the area of their face. On the other parts it was 0.9988 or more in 12 meshes each."""
    item = meshed(name)
    mesh, tess, model = item["mesh"], item["tess"], item["model"]
    tol = mesh.meta["envelope_m"]
    x = mesh.nodes[mesh.tris[:, :3]]
    centroid = x.mean(axis=1)
    area, normal = mesh.tri_areas_normals()
    _, cad_normal = tess.areas_normals()
    worst_alignment = 1.0
    for face in model.faces:
        if face.surface_type != "plane":
            continue
        sel = tess.face_triangles(face.id)
        n = cad_normal[sel[0]]
        offset = float(n @ tess.vertices[tess.triangles[sel[0], 0]])
        tagged = mesh.tri_face == face.id
        # every triangle tagged with this face lies on its plane and faces the same way
        alignment = normal[tagged] @ n
        off = np.abs(x[tagged] @ n - offset).max(axis=1)
        assert (off[alignment > 0.9] <= tol).all() and (off <= 2.0 * tol).all()
        for corners in x[tagged][off > tol]:
            for other in model.faces:
                surface = SurfaceLocator(tess.vertices, tess.triangles[tess.face_triangles(other.id)])
                assert surface.nearest(corners)[0].max() > tol, f"face {other.id} is within the envelope of every corner"
        assert area[tagged][alignment <= 0.9].sum() < 1e-3 * area[tagged].sum()
        worst_alignment = min(worst_alignment, float(alignment.min()))
        # every triangle on the plane, facing the same way, inside the face's box, carries this tag
        lo, hi = np.asarray(face.bbox[:3]) - tol, np.asarray(face.bbox[3:]) + tol
        on_plane = ((np.abs(x @ n - offset) <= tol).all(axis=1) & (normal @ n > 0.999)
                    & ((centroid >= lo) & (centroid <= hi)).all(axis=1))
        assert on_plane.sum() > 0
        assert (mesh.tri_face[on_plane] == face.id).all()
    print(f"\n{name}: worst normal alignment of a planar-face triangle {worst_alignment:.6f}")
    assert worst_alignment > 0.7


def test_a_sliver_at_the_rim_gets_the_face_its_corners_are_on():
    """Three corners 1.03, 0.54 and 0.93 envelopes below the end of the tube and 0.27, 0.83 and 0.37 off its wall, as in one of 61 meshes. Its
    normal is nearer to that of the end (0.75 against 0.66), but one corner is farther from the end than fTetWild may move it."""
    from fea.mesh.tetwild import _tag_faces

    tess = tessellate(tube(), MM, linear_deflection=0.001 * MM, relative=False)
    eps, top, wall = 0.1 * MM, 40 * MM, 30 * MM
    areas, normals = tess.areas_normals()
    face_of = {name: int(tess.tri_face[np.argmax(score)]) for name, score in (
        ("end", normals[:, 2]), ("wall", normals[:, 0] * (tess.vertices[tess.triangles].mean(axis=1)[:, 0] > 0.9 * wall)))}

    def tag(below, inside, along):
        a = np.asarray(along) * eps / wall
        r = wall - np.asarray(inside) * eps
        nodes = np.column_stack([r * np.cos(a), r * np.sin(a), top - np.asarray(below) * eps])
        normal = np.cross(nodes[1] - nodes[0], nodes[2] - nodes[0])
        order = [0, 1, 2] if normal[2] > 0 else [0, 2, 1]
        normal *= np.sign(normal[2]) / np.linalg.norm(normal)
        chosen, stats = _tag_faces(nodes, np.array([order]), tess, SurfaceLocator(tess.vertices, tess.triangles), eps, tess.deflection)
        assert stats["ambiguous_fraction"] == 1.0
        return int(chosen[0]), normal

    # the same triangle twice: as it was, and a little higher, where the end is within reach of every corner and the normal decides
    corners = {"inside": (0.27, 0.83, 0.37), "along": (0.0, 0.2, 3.0)}
    face, normal = tag((1.03, 0.54, 0.93), **corners)
    assert normal[2] > normal[0] > 0.6  # by its normal alone it would go to the end
    assert face == face_of["wall"]
    assert tag((0.99, 0.50, 0.89), **corners)[0] == face_of["end"]


def tagged(tess, eps, nodes, normal):
    """Face id and normal of one triangle, turned so that it faces ``normal``."""
    from fea.mesh.tetwild import _tag_faces

    nodes = np.asarray(nodes, dtype=float)
    own = np.cross(nodes[1] - nodes[0], nodes[2] - nodes[0])
    order = [0, 1, 2] if own @ normal > 0 else [0, 2, 1]
    chosen, _ = _tag_faces(nodes, np.array([order]), tess, SurfaceLocator(tess.vertices, tess.triangles), eps, tess.deflection)
    return int(chosen[0]), own * np.sign(own @ normal) / np.linalg.norm(own)


@pytest.mark.parametrize(("size", "envelope"), [((100, 60, 0.15), 0.1166), ((60, 40, 0.0933), 0.0721)])
def test_no_triangle_of_a_thin_sheet_gets_the_face_it_points_against(size, envelope):
    """The sheet is 1.29 envelopes thick. A sliver that spans it has corners 1.286, 0.643 and 1.286 envelopes from the top and 0, 0.643 and 0 from the
    bottom, so the corners name the bottom while the triangle faces up."""
    tess, eps, t = tessellate(box(*size), MM), envelope * MM, size[2] * MM
    _, normals = tess.areas_normals()
    middle, up = np.array([size[0] / 2, size[1] / 2, 0.0]) * MM, np.array([0.0, 0.0, 1.0])
    rng = np.random.default_rng(1)
    slivers = [[(0, 0, 0), (0.3 * eps, 1.2 * eps, t / 2), (2 * eps, 0, 0)]]
    slivers += [np.column_stack([rng.uniform(-3, 3, (3, 2)) * eps, rng.uniform(0, t, 3)]) for _ in range(300)]
    for shape in slivers:
        height = np.mean([corner[2] for corner in shape])
        for facing in [side for side, off in ((up, t - height), (-up, height)) if off <= 1.08 * eps]:  # no farther off than in a real mesh
            face, normal = tagged(tess, eps, middle + np.asarray(shape), facing)
            assert normals[tess.face_triangles(face)[0]] @ normal > 0.0


@pytest.mark.parametrize("height", [0.3, 0.6, 0.9])
def test_a_flat_sliver_across_two_faces_in_one_plane_stays_on_that_plane(height):
    """The top of a block is split at x = 20 mm. A sliver that lies in it along the rim, from x = 10 to 30 mm, has a corner far from each half, and all
    three near the wall that it stands across."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse

    whole = tessellate(BRepAlgoAPI_Fuse(box(20, 30, 20), box(20, 30, 20, origin=(20, 0, 0))).Shape(), MM)  # joined, its flat sides stay split
    assert whole.n_faces == 10
    _, normals = whole.areas_normals()
    wall = np.unique(whole.tri_face[normals[:, 1] < -0.9])
    whole.tri_face[whole.tri_face == wall[1]] = wall[0]  # the wall below the rim is one face
    eps = 0.1 * MM
    face, normal = tagged(whole, eps, np.array([(10, 0, 20), (30, 0, 20), (20, height * 0.1, 20)]) * MM, (0, 0, 1))
    assert np.allclose(normals[whole.face_triangles(face)[0]], normal) and normal[2] == pytest.approx(1.0)


def test_progress_and_timings_are_reported(meshed):
    item = meshed("box")
    fractions = [f for f, _ in item["progress"]]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0 and fractions == sorted(fractions)
    timings = item["mesh"].meta["timings_s"]
    assert {"tessellate", "tetwild", "tet10", "face_tags", "bodies", "checks", "total"} <= set(timings)
    assert item["mesh"].meta["model_id"] == item["model"].id


def test_two_separate_bodies_are_assigned(meshed):
    mesh = meshed("two_boxes")["mesh"]
    centroid = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)
    assert set(mesh.body_ids().tolist()) == {1, 2}
    assert np.array_equal(mesh.tet_body == 1, centroid[:, 0] < 30 * MM)
    assert mesh.meta["bodies"]["uncertain_fraction"] == 0.0


def test_mesh_round_trips_through_hdf5(meshed, tmp_path):
    mesh = meshed("l_shape")["mesh"]
    back = Mesh.load(mesh.save(tmp_path / "m.h5"))
    assert back.content_hash() == mesh.content_hash()
    assert back.meta["envelope_m"] == mesh.meta["envelope_m"]


# ------------------------------------------------------------ assemblies and dirt
def _shaft_in_tube():
    from OCP.BRep import BRep_Builder
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.TopoDS import TopoDS_Compound

    builder = BRep_Builder()
    comp = TopoDS_Compound()
    builder.MakeCompound(comp)
    builder.Add(comp, BRepPrimAPI_MakeCylinder(10.0, 40.0).Shape())
    builder.Add(comp, tube(ro=20.0, ri=10.0, h=40.0))
    return comp


def test_nested_bodies_are_assigned_by_winding_number():
    tess = tessellate(_shaft_in_tube(), MM)
    mesh = generate_mesh_tetwild(tess, MeshRecipe(size=8 * MM))
    mesh.validate()
    bodies = mesh.meta["bodies"]
    assert bodies["winding_evaluations"] > 0  # the shaft lies inside the tube's bounding box
    assert mesh.meta["interface_triangles_withheld"] > 0  # the r = 10 mm wall came twice
    r = np.linalg.norm(mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, :2], axis=1)
    expected = np.where(r < 10 * MM, 1, 2)
    wrong = mesh.tet_body != expected
    per_body = bodies["volume_per_body_m3"]
    print(f"\nshaft in tube: {mesh.n_tets} tets, {int(wrong.sum())} assigned against their centroid radius; "
          f"body volumes {per_body[1] * 1e9:.1f}, {per_body[2] * 1e9:.1f} mm^3")
    assert wrong.sum() <= 0.002 * mesh.n_tets
    # both bodies survive fTetWild's inside test; each within (envelope + chord) x its own area
    slack = mesh.meta["envelope_m"] + tess.deflection
    areas = [tess.face_area_cad[f - 1].sum() for f in tess.body_faces]
    for body, exact in ((1, np.pi * 10.0**2 * 40.0), (2, np.pi * (20.0**2 - 10.0**2) * 40.0)):
        assert abs(per_body[body] - exact * MM**3) <= slack * areas[body - 1]


def test_stacked_boxes_keep_both_bodies():
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    builder = BRep_Builder()
    comp = TopoDS_Compound()
    builder.MakeCompound(comp)
    builder.Add(comp, box(40, 30, 20))
    builder.Add(comp, box(30, 20, 4, origin=(5, 5, 20)))  # a flat plate resting on the block
    tess = tessellate(comp, MM)
    mesh = generate_mesh_tetwild(tess, MeshRecipe(size=4 * MM))
    mesh.validate()
    per_body = mesh.meta["bodies"]["volume_per_body_m3"]
    print(f"\nstacked boxes: body volumes {per_body[1] * 1e9:.1f} (24000), {per_body[2] * 1e9:.1f} (2400) mm^3")
    assert per_body[1] == pytest.approx(24000 * MM**3, rel=2e-3)
    assert per_body[2] == pytest.approx(2400 * MM**3, rel=2e-2)
    z = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 2]
    assert np.array_equal(mesh.tet_body == 2, z > 20 * MM)


def _soup(*parts: Tessellation) -> Tessellation:
    """Concatenate surfaces without welding: a triangle soup with one body per part."""
    vertices, triangles, faces, body_faces = [], [], [], []
    v_off = f_off = 0
    for t in parts:
        vertices.append(t.vertices)
        triangles.append(t.triangles + v_off)
        faces.append(t.tri_face + f_off)
        body_faces.append(np.arange(1, t.n_faces + 1) + f_off)
        v_off += t.n_vertices
        f_off += t.n_faces
    return Tessellation(np.vstack(vertices), np.vstack(triangles), np.concatenate(faces), n_faces=f_off,
                        body_faces=body_faces)


def test_overlapping_boxes_soup_meshes_as_their_union():
    soup = _soup(tessellate(box(30, 20, 20), MM), tessellate(box(30, 20, 20, origin=(15, 0, 0)), MM))
    mesh = generate_mesh_tetwild(soup, MeshRecipe(size=4 * MM))
    mesh.validate()
    union = 45 * 20 * 20 * MM**3
    volume = mesh.meta["volume"]
    assert abs(volume["mesh_m3"] - union) <= volume["tolerance_bound_m3"]
    assert volume["bodies_overlap"] is True and volume["within_bound"] is None
    # the two faces buried inside the other box get no triangles; the rest do
    assert mesh.meta["face_tagging"]["faces_without_triangles"] == [2, 7]
    assert mesh.meta["bodies"]["overlap_fraction"] > 0.2
    print(f"\noverlap soup: {mesh.n_tets} tets, ambiguous {mesh.meta['face_tagging']['ambiguous_fraction']:.3f}"
          f", overlap fraction {mesh.meta['bodies']['overlap_fraction']:.3f}")


def test_surface_with_a_gap_still_meshes():
    tess = tessellate(box(40, 30, 20), MM)
    vertices, triangles = tess.vertices.copy(), tess.triangles.copy()
    top = tess.tri_face == 6  # z = 20 mm
    ids = np.unique(triangles[top])
    moved = vertices[ids]
    moved = moved.mean(axis=0) + 0.98 * (moved - moved.mean(axis=0))  # shrink the lid: a 0.3-0.4 mm slit
    remap = np.arange(len(vertices))
    remap[ids] = len(vertices) + np.arange(len(ids))
    triangles[top] = remap[triangles[top]]
    gappy = Tessellation(np.vstack([vertices, moved]), triangles, tess.tri_face, n_faces=6)
    mesh = generate_mesh_tetwild(gappy, MeshRecipe(size=4 * MM))
    mesh.validate()
    assert mesh.meta["volume"]["mesh_m3"] == pytest.approx(24000 * MM**3, rel=5e-3)
    assert sorted(set(mesh.tri_face.tolist())) == [1, 2, 3, 4, 5, 6]
    tagging = mesh.meta["face_tagging"]
    assert tagging["outside_envelope_fraction"] > 0  # the closed slit is reported, not hidden
    print(f"\ngap: {mesh.n_tets} tets, volume rel diff "
          f"{mesh.meta['volume']['mesh_m3'] / (24000 * MM**3) - 1:+.2e}, outside-envelope fraction "
          f"{tagging['outside_envelope_fraction']:.3f}, mesh-to-input {mesh.meta['hausdorff']['mesh_to_cad_m'] * 1e3:.3f} mm")


# ------------------------------------------------------- sizes, refinement, reruns
def test_two_sizes_time_and_counts():
    """Every run differs: in 12 pairs of meshes half the size gave 3.1 to 5.1 times the elements (mean 4.3, standard deviation 0.58), so
    the mean of four pairs is judged, and every pair against a wider limit."""
    tess = tessellate(SHAPES["l_shape"][0](), MM)
    rows = []
    for rel in 4 * (0.1, 0.05):
        t0 = time.perf_counter()
        mesh = generate_mesh_tetwild(tess, MeshRecipe(size=rel * tess.diagonal()))
        rows.append((rel, time.perf_counter() - t0, mesh.n_tets, mesh.n_nodes, mesh.meta["timings_s"]["tetwild"]))
    print("\nL-shape: size/diag, total s, tets, TET10 nodes, fTetWild s")
    for row in rows:
        print(f"  {row[0]:.2f} {row[1]:6.2f} {row[2]:7d} {row[3]:7d} {row[4]:6.2f}")
    ratios = [fine[2] / coarse[2] for coarse, fine in zip(rows[::2], rows[1::2], strict=True)]
    assert np.mean(ratios) > 3 and min(ratios) > 2.5, ratios


@pytest.mark.parametrize("name", NAMES)
def test_clean_shapes_raise_no_warning_and_pass_the_quality_gate(meshed, name):
    mesh = meshed(name)["mesh"]
    assert mesh.meta["warnings"] == []
    assert mesh.meta["curved"] is False
    assert [c.message for c in quality_checks(mesh) if c.status == "fail"] == []


#: Broken fixture -> (warnings it must raise, CAD faces that get no triangles).
BROKEN = {
    "open_shell": (("invented surface", "mesh volume differs"), 0),
    "self_intersecting": (("invented surface", "not in the mesh", "no mesh triangles", "mesh volume differs"), 1),
    "zero_thickness_wall": (("not in the mesh", "no mesh triangles"), 1),
    "sliver_face": (("no mesh triangles",), 1),
    "tiny_edge": ((), 0),
    "non_manifold_edge": ((), 0),
    "two_bodies_unexpected": ((), 0),
}


@pytest.mark.parametrize("name", sorted(BROKEN))
def test_broken_parts_mesh_and_say_what_was_lost(tmp_path, caplog, name):
    data = read_step(fixtures.build(name, tmp_path).step_path)
    mesh = generate_mesh_tetwild(tessellate(data.shape, data.unit_scale_to_m), MeshRecipe(deterministic=False))
    phrases, n_missing = BROKEN[name]
    warnings = mesh.meta["warnings"]
    assert len(warnings) == len(phrases), warnings
    for phrase, text in zip(phrases, warnings, strict=True):
        assert phrase in text
        assert text in caplog.messages
        assert text in mesh.meta["assumptions"]
    assert len(mesh.meta["face_tagging"]["faces_without_triangles"]) == n_missing


def test_output_is_not_deterministic():
    """The module docstring says reruns differ; if this starts failing, fTetWild became reproducible."""
    tess = tessellate(SHAPES["l_shape"][0](), MM)
    recipe = MeshRecipe(size=0.1 * tess.diagonal(), threads=1)
    hashes = {generate_mesh_tetwild(tess, recipe).content_hash() for _ in range(2)}
    assert len(hashes) == 2


def test_refinement_on_a_face_shrinks_its_elements(meshed, tmp_path):
    item = meshed("plate_with_hole")
    model = item["model"]
    hole = next(f.id for f in model.faces if f.surface_type == "cylinder")

    def mean_edge(mesh):
        x = mesh.nodes[mesh.tris[mesh.face_tris(hole)][:, :3]]
        return float(np.linalg.norm(np.roll(x, 1, axis=1) - x, axis=2).mean())

    size = TEST_SIZE_REL * _diag(model)
    refined = generate_mesh_tetwild(
        model, MeshRecipe(size=size, refinements=[LocalSize(faces=FacesById(ids=[hole]), size=2 * MM)]))
    refined.validate()
    base, fine = mean_edge(item["mesh"]), mean_edge(refined)
    print(f"\nhole edge length: {base * 1e3:.2f} mm without, {fine * 1e3:.2f} mm with a 2 mm refinement")
    assert refined.meta["sizing_field"] is True
    # Every run differs. Measured over 100 runs each: refined 2.273 mm (standard deviation 0.023, 2.21 to 2.33);
    # not refined 3.85 mm (0.24, 2.93 to 4.03). The bound is 14 standard deviations above the refined mean and
    # below every unrefined run, so it fails when the refinement is ignored and not on an unlucky mesh.
    assert fine < 1.3 * 2 * MM and fine < base


def test_unresolved_refinement_is_rejected():
    tess = tessellate(plate_with_hole(), MM)
    recipe = MeshRecipe(refinements=[LocalSize(faces=FacesByPlane(normal=(0, 0, 1)), size=1 * MM)])
    with pytest.raises(InputError):
        generate_mesh_tetwild(tess, recipe)


def test_elements_per_circle_refines_the_hole(meshed):
    item = meshed("plate_with_hole")
    model = item["model"]
    hole = next(f for f in model.faces if f.surface_type == "cylinder")
    mesh = generate_mesh_tetwild(model, MeshRecipe(size=TEST_SIZE_REL * _diag(model), elements_per_circle=24))
    x = mesh.nodes[mesh.tris[mesh.face_tris(hole.id)][:, :3]]
    edge = float(np.linalg.norm(np.roll(x, 1, axis=1) - x, axis=2).mean())
    target = 2 * np.pi * hole.radius / 24
    print(f"\nelements_per_circle=24: hole edge {edge * 1e3:.2f} mm, target {target * 1e3:.2f} mm")
    # 100 runs: 2.403 mm (standard deviation 0.042, 2.33 to 2.55) for a target of 2.618 mm; without it at least
    # 2.93 mm. The bound is 7 standard deviations above the mean (1.6 times the target let an unrefined mesh pass).
    assert mesh.meta["sizing_field"] is True and edge < 1.03 * target
