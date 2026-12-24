"""Face pictures: every face numbered, labels legible and never overlapping, hidden faces reported."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

pytest.importorskip("vtkmodules")
from PIL import Image  # noqa: E402

from fea.core.errors import InputError  # noqa: E402
from fea.core.mesh import Mesh  # noqa: E402
from fea.core.testing import box_mesh  # noqa: E402
from fea.viz import faces  # noqa: E402

BOX = ((0.2, 0.1, 0.05), (8, 4, 2))


def quarter_cylinder(ri=0.03, ro=0.05, length=0.08, div=(3, 10, 6)) -> Mesh:
    """A box mapped onto a quarter of a thick-walled tube; mid-nodes sit on the true arcs (curved TET10).

    Faces: 1 inner cylinder (r = ri), 2 outer cylinder (r = ro), 3 plane y = 0, 4 plane x = 0, 5 z = 0, 6 z = length.
    """
    m = box_mesh((1.0, 1.0, 1.0), div)
    u, v, w = m.nodes.T
    r, th = ri + u * (ro - ri), v * np.pi / 2
    nodes = np.column_stack([r * np.cos(th), r * np.sin(th), w * length])
    out = Mesh(nodes=nodes, tets=m.tets, tet_body=m.tet_body, tris=m.tris, tri_face=m.tri_face, tri_tet=m.tri_tet,
               tri_local=m.tri_local)
    out.validate()
    return out


def box_with_tiny_face() -> Mesh:
    """A box graded hard toward the corner (0, 0, top); the corner triangle of the top face becomes face 7."""
    m = box_mesh((1.0, 1.0, 1.0), (8, 8, 4))
    corners = np.unique(m.tets[:, :4])
    nodes = m.nodes.copy()
    x, y, z = nodes[corners].T
    nodes[corners] = np.column_stack([0.2 * x**4, 0.1 * y**4, 0.05 * (1 - (1 - z) ** 4)])
    for k, (a, b) in enumerate([(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]):
        nodes[m.tets[:, 4 + k]] = 0.5 * (nodes[m.tets[:, a]] + nodes[m.tets[:, b]])
    tri_face = m.tri_face.copy()
    top = np.flatnonzero(tri_face == 6)
    cen = nodes[m.tris[top, :3]].mean(axis=1)
    tri_face[top[np.argmin(cen[:, 0] + cen[:, 1])]] = 7
    out = Mesh(nodes=nodes, tets=m.tets, tet_body=m.tet_body, tris=m.tris, tri_face=tri_face, tri_tet=m.tri_tet,
               tri_local=m.tri_local)
    out.validate()
    return out


def _image(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _assert_picture(path, size):
    img = _image(path)
    assert img.shape == (size[1], size[0], 3)
    assert img.std() > 20.0  # not blank
    assert len(np.unique(img.reshape(-1, 3), axis=0)) > 50


def _no_overlap(labels):
    for a, b in itertools.combinations(labels, 2):
        A, B = a.box, b.box
        assert A[2] <= B[0] or B[2] <= A[0] or A[3] <= B[1] or B[3] <= A[1], (a, b)


# ------------------------------------------------------------------------------- units
@pytest.mark.parametrize(
    ("value", "quantity", "text"),
    [(1500.0, "force", "1.50 kN"), (-1000.0, "force", "-1.00 kN"), (2e6, "pressure", "2.00 MPa"),
     (200e9, "pressure", "200 GPa"), (5e-3, "area", "5000 mm²"), (0.02, "area", "20000 mm²"), (0.25, "area", "0.250 m²"),
     (0.012, "length", "12.0 mm"), (293.15, "temperature", "20.0 °C"), (9.80665, "acceleration", "9.81 m/s²"),
     (1e-3, "volume", "1000 cm³"), (25.0, "film_coefficient", "25.0 W/(m²·K)"), (0.0, "force", "0 N")],
)
def test_format_quantity(value, quantity, text):
    assert faces.format_quantity(value, quantity) == text


def test_format_vector_shares_one_unit():
    assert faces.format_vector((0.0, 0.0, -1000.0), "force") == "(0, 0, -1.00) kN"
    assert faces.format_vector((-10000.0, 1e-12, -1077.0), "force") == "(-10.0, 0, -1.08) kN"
    with pytest.raises(InputError):
        faces.format_quantity(1.0, "furlongs")


# --------------------------------------------------------------------------- colours
def test_touching_faces_get_different_colours():
    for mesh in (box_mesh(*BOX), quarter_cylinder()):
        colors, clashes = faces.face_colors(mesh)
        adj = faces.face_adjacency(mesh)
        assert clashes == 0
        assert all(colors[a] != colors[b] for a, nb in adj.items() for b in nb)
        assert set(colors.values()) <= set(faces.FACE_PALETTE)
    # a box has 6 faces and 5 colours: all five are used
    assert len(set(faces.face_colors(box_mesh(*BOX))[0].values())) == 5


def test_colours_do_not_depend_on_the_mesh_density():
    for coarse, fine in ((box_mesh(BOX[0], (4, 2, 1)), box_mesh(BOX[0], (12, 6, 4))),
                         (quarter_cylinder(), quarter_cylinder(div=(4, 16, 9)))):
        assert faces.face_colors(coarse) == faces.face_colors(fine)


def test_views_say_above_or_below():
    assert faces.describe_direction(faces.view_direction("iso")[1]) == "from +X -Y +Z (above)"
    assert faces.describe_direction(faces.view_direction("iso_below")[1]) == "from -X -Y -Z (below)"
    assert faces.describe_direction(faces.view_direction("front")[1]) == "from -Y"


# ------------------------------------------------------------------------ render_faces
def test_render_faces_box(tmp_path):
    mesh = box_mesh(*BOX)
    size = (1024, 768)
    a = faces.render_faces(mesh, tmp_path / "a.png", size=size)
    b = faces.render_faces(mesh, tmp_path / "b.png", size=size)
    _assert_picture(a.path, size)
    assert np.array_equal(_image(a.path), _image(b.path)), "two runs must give the same picture"
    view = a.views[0]
    # iso looks from +X -Y +Z: it shows x1 (2), y0 (3) and z1 (6)
    assert view.visible == [2, 3, 6]
    assert a.not_visible == [1, 4, 5] == view.hidden
    assert sorted(lab.face for lab in view.labels) == [2, 3, 6]
    assert all(not lab.leader for lab in view.labels)  # big faces carry their number on the face
    _no_overlap(view.labels)
    for lab in view.labels:
        x0, y0, x1, y1 = lab.box
        assert 0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]
    assert "Not visible in this view: 1, 4, 5." in a.legend
    assert a.to_dict()["visibility"]["2"] == ["iso"]


def test_on_face_labels_sit_on_their_face():
    """Every on-face label box covers only pixels of its own face, also on curved and concave faces."""
    mesh = quarter_cylinder()
    surf = faces.mesh_surface(mesh)
    assert surf.curved
    w, h = 800, 600
    for view in ("iso", "iso_below"):
        with faces.Scene(w, h) as scene:
            scene.add(surf.shape(), cell_rgb=np.zeros((len(surf.face), 3), np.uint8), ids=surf.face)
            frame = scene.render(faces.fit_camera(surf.points, view, w, h))
        canvas = faces.Canvas(w, h)
        placer = faces.Placer(frame.ids_out())
        labels, sub, hidden, unl = faces.label_faces(canvas, frame, surf, placer, [1, 2, 3, 4, 5, 6], ox=0, oy=0, px=16)
        ids = frame.ids_out()
        assert not unl
        assert sorted([lab.face for lab in labels] + hidden) == [1, 2, 3, 4, 5, 6]
        _no_overlap(labels)
        for lab in labels:
            x0, y0, x1, y1 = lab.box
            if lab.leader:
                ax, ay = lab.anchor
                assert ids[ay, ax] == lab.face
            else:
                assert np.all(ids[y0:y1, x0:x1] == lab.face), (view, lab)


def test_render_faces_subset_and_errors(tmp_path):
    mesh = box_mesh(*BOX)
    info = faces.render_faces(mesh, tmp_path / "s.png", face_ids=[2, 5], size=(640, 480))
    assert set(info.visibility) == {2, 5}
    assert info.visibility[2] == ["iso"] and info.visibility[5] == []
    with pytest.raises(InputError) as exc:
        faces.render_faces(mesh, tmp_path / "x.png", face_ids=[42])
    assert exc.value.code == "unknown_face"
    with pytest.raises(InputError):
        faces.render_faces(mesh, tmp_path / "x.png", view="sideways")


# ------------------------------------------------------------------------ face sheet
def test_face_sheet_shows_every_box_face(tmp_path):
    mesh = box_mesh(*BOX)
    size = (1200, 900)
    info = faces.render_face_sheet(mesh, tmp_path / "sheet.png", size=size)
    _assert_picture(info.path, size)
    assert sorted(info.visibility) == [1, 2, 3, 4, 5, 6]
    assert all(len(v) == 2 for v in info.visibility.values())  # tetrahedral views: each side in two views
    assert info.not_visible == []
    assert all(info.data["labelled"][str(f)] for f in range(1, 7))
    for v in info.views:
        _no_overlap(v.labels)


def test_face_sheet_reports_a_tiny_face(tmp_path):
    mesh = box_with_tiny_face()
    area = mesh.tri_areas_normals(np.flatnonzero(mesh.tri_face == 7))[0].sum()
    assert area < 1e-9  # under 1 mm^2 on a 200 x 100 x 50 mm box
    info = faces.render_face_sheet(mesh, tmp_path / "tiny.png", size=(1200, 900))
    assert sorted(info.visibility) == [1, 2, 3, 4, 5, 6, 7]
    assert info.visibility[7], "the tiny face is in front in the views from above"
    labelled = [lab for v in info.views for lab in v.labels if lab.face == 7]
    assert labelled and all(lab.leader for lab in labelled)
    subpixel_views = [v.name for v in info.views if 7 in v.subpixel]
    assert subpixel_views, "smaller than a pixel: found by the depth test"
    for v in info.views:
        _no_overlap(v.labels)


def test_face_sheet_curved_part(tmp_path):
    info = faces.render_face_sheet(quarter_cylinder(), tmp_path / "q.png", size=(1000, 750))
    assert info.not_visible == []
    assert sorted(info.visibility) == [1, 2, 3, 4, 5, 6]


# ------------------------------------------------------------------------- highlight
def test_highlight_picks_a_view_showing_the_selection(tmp_path):
    mesh = box_mesh(*BOX)
    info = faces.highlight_faces(mesh, [1, 5], tmp_path / "h.png", size=(800, 600))
    _assert_picture(info.path, (800, 600))
    assert len(info.views) == 1
    assert info.visibility == {1: [info.views[0].name], 5: [info.views[0].name]}
    assert info.not_visible == []
    assert info.data["area"] == pytest.approx(0.1 * 0.05 + 0.2 * 0.1)
    # opposite faces cannot share one view: two panels
    two = faces.highlight_faces(mesh, [5, 6], tmp_path / "h2.png", size=(800, 600), caption="top and bottom?")
    assert len(two.views) == 2 and two.not_visible == []
    assert two.legend[0] == "top and bottom?"


def test_auto_view_prefers_an_oblique_view():
    """The top face alone shows most area straight from above, but an oblique view explains the part better."""
    assert faces.choose_views(box_mesh(*BOX), [6]) == ["iso"]
    # a weight can pull the choice: face 1 (x = 0) and face 2 (x = 0.2) never share a view
    assert faces.choose_views(box_mesh(*BOX), [1, 2], max_views=1, weights={1: 2.0, 2: 1.0}) == ["iso_back"]


def test_highlight_is_deterministic(tmp_path):
    mesh = quarter_cylinder()
    a = faces.highlight_faces(mesh, [1], tmp_path / "a.png", size=(640, 480))
    b = faces.highlight_faces(mesh, [1], tmp_path / "b.png", size=(640, 480))
    assert np.array_equal(_image(a.path), _image(b.path))


def test_highlight_numbers_the_other_faces_in_grey(tmp_path):
    mesh = box_mesh(*BOX)
    info = faces.highlight_faces(mesh, [2], tmp_path / "h.png", size=(800, 600), view="iso")
    chosen = [lab.face for lab in info.views[0].labels if not lab.muted]
    others = [lab.face for lab in info.views[0].labels if lab.muted]
    assert chosen == [2] and others == [3, 6]
    _no_overlap(info.views[0].labels)
    plain = faces.highlight_faces(mesh, [2], tmp_path / "p.png", size=(800, 600), view="iso", label_others=False)
    assert [lab.face for lab in plain.views[0].labels] == [2]


# ------------------------------------------------------------- a CAD part before meshing
@pytest.fixture(scope="module")
def bracket(tmp_path_factory):
    """The l_bracket test part: its written facts and its CAD surface, read back from the STEP file."""
    pytest.importorskip("OCP")
    fixtures = pytest.importorskip("fea.geometry.fixtures")
    importer = pytest.importorskip("fea.geometry.importer")
    surface = pytest.importorskip("fea.mesh.surface")
    part = fixtures.build("l_bracket", tmp_path_factory.mktemp("bracket"))
    step = importer.read_step(part.step_path)
    return part, step, surface.tessellate(step.shape, step.unit_scale_to_m)


def test_cad_surface_highlights_the_named_face(bracket, tmp_path):
    """Highlight each named face of a STEP part; the coloured pixels must sit where the CAD facts put the face."""
    part, step, tess = bracket
    ids = {name: f for f, name in step.face_names.items()}
    assert set(part.named_faces) <= set(ids)
    color = np.array(faces._rgb(faces.HIGHLIGHT), dtype=float)
    checked = 0
    for name, fact in part.named_faces.items():
        f = ids[name]
        info = faces.highlight_faces(tess, [f], tmp_path / f"{name}.png", size=(900, 700), label_others=False)
        assert info.data["area"] == pytest.approx(fact.area, rel=1e-6), name
        assert info.not_visible == [], name
        if fact.faces[0].surface_type != "plane" or len(info.views) != 1:
            continue  # part of a bore is hidden, so its visible pixels are not centred on the face
        view = info.views[0]
        surf = faces.mesh_surface(tess)
        x0, y0, x1, y1 = view.region
        head = int(round(1.7 * faces.font_px(900, 700)))  # the caption strip above the view
        cam = faces.fit_camera(surf.points, view.name, x1 - x0, y1 - y0 - head)
        px, py, _ = cam.project(np.array(fact.centroid))
        img = _image(info.path)[y0 + head:y1, x0:x1].astype(float)
        hue = img / np.maximum(img.sum(axis=2, keepdims=True), 1.0)
        mask = np.abs(hue - color / color.sum()).max(axis=2) < 0.03
        yy, xx = np.nonzero(mask)
        assert len(yy) > 50, name
        # holes and the part itself may cover some of the face, and the label sits near its middle: a loose bound
        assert abs(xx.mean() - px[0]) < 0.06 * (x1 - x0) and abs(yy.mean() - py[0]) < 0.06 * (y1 - y0), name
        checked += 1
    assert checked >= 2


def test_cad_surface_face_pictures(bracket, tmp_path):
    part, _, tess = bracket
    info = faces.render_face_sheet(tess, tmp_path / "sheet.png")
    assert sorted(info.visibility) == list(range(1, part.face_count + 1))
    for v in info.views:
        _no_overlap(v.labels)
    colors, clashes = faces.face_colors(tess)
    assert clashes == 0 and len(colors) == part.face_count
    # a flat face is reported visible only in views from its outer side (no silhouette slivers of rear faces)
    area, normal = faces.face_integrals(tess)
    for v in info.views:
        for f in v.visible:
            if np.linalg.norm(normal[f]) > 0.999 * area[f]:
                assert normal[f] @ np.array(v.direction) > 0, (v.name, f)
    one = faces.render_faces(tess, tmp_path / "faces.png")
    assert set(one.visibility) == set(info.visibility)


# --------------------------------------------------------------------------- many faces, long headings
LONG = "Bracket_for_the_pump_with_the_long_file_name_revision_17_final_checked.step: " + "bolt holes of the lower flange, " * 6


def many_faces(nx=16, ny=12) -> Mesh:
    """A plate whose top is cut into ``nx`` x ``ny`` equal faces, ids from 6; the sides and the bottom are larger."""
    m = box_mesh((0.16, 0.12, 0.05), (nx, ny, 1))
    top = m.tri_face == 6
    x, y, _ = m.nodes[m.tris[top, :3]].mean(axis=1).T
    m.tri_face[top] = 6 + np.floor(x / 0.01).astype(int) + nx * np.floor(y / 0.01).astype(int)
    return m


def cut_off(path) -> int:
    """Rows with ink in the last columns: text that runs over the edge. The rules of the layout do run to the edge."""
    edge = np.asarray(Image.open(path).convert("L"))[:, -3:]
    return int(((edge < 200) & ~((edge > 185) & (edge < 200))).any(axis=1).sum())


def test_only_so_many_faces_get_a_number(tmp_path):
    from fea.mesh.surface import Tessellation

    mesh = many_faces()
    small = list(range(6, 6 + 16 * 12))
    for part in (mesh, Tessellation(mesh.nodes, mesh.tris[:, :3], mesh.tri_face)):
        info = faces.highlight_faces(part, small, tmp_path / "h.png", size=(640, 480))
        numbers = {lab.face for v in info.views for lab in v.labels}
        assert len(info.not_numbered) == len(small) - faces.MAX_LABELS and numbers <= set(small) - set(info.not_numbered)
        said = f"Only {faces.MAX_LABELS} of {len(small)} faces carry a number: more would hide the part."
        assert said in info.notes and said in info.legend
        assert info.data["faces"] == small and set(info.views[0].visible) >= set(small)  # the record still knows all of them
        assert "and 180 more" in info.title and cut_off(info.path) == 0
    # of equal faces, some all over the part are taken and not the first ones
    x, y = (np.array(sorted(set(small) - set(info.not_numbered))) - 6) % 16, (np.array(sorted(set(small) - set(info.not_numbered))) - 6) // 16
    assert np.histogram2d(x, y, bins=(4, 3), range=((0, 16), (0, 12)))[0].min() >= 1


def test_the_limit_can_be_set_and_named_faces_are_all_numbered(tmp_path):
    mesh = many_faces()
    n = len(np.unique(mesh.tri_face))
    for draw in (faces.render_faces, faces.render_face_sheet):
        info = draw(mesh, tmp_path / "a.png", size=(640, 480))
        shown = n - len(info.not_visible)
        assert len(info.not_numbered) == shown - faces.MAX_LABELS and not set(info.not_numbered) & {1, 2, 3, 4, 5}  # the largest have one
        assert len(info.visibility) == n and any("carry a number" in line for line in info.notes)
        assert len(draw(mesh, tmp_path / "a.png", size=(640, 480), max_labels=5).not_numbered) == shown - 5
        named = draw(mesh, tmp_path / "a.png", size=(640, 480), face_ids=range(1, 61))  # the caller has chosen
        assert named.not_numbered == [] and not any("carry a number" in line for line in named.notes)
    assert faces.render_faces(mesh, tmp_path / "a.png", labels=False, size=(640, 480)).not_numbered == []
    few = faces.highlight_faces(mesh, [1, 7], tmp_path / "a.png", size=(640, 480), max_labels=10)
    assert len({lab.face for v in few.views for lab in v.labels}) <= 10 and few.not_numbered == []


@pytest.mark.parametrize("size", [(640, 480), (1280, 960)])
def test_a_long_heading_is_not_cut_off(tmp_path, size):
    mesh = box_mesh(*BOX)
    info = faces.render_faces(mesh, tmp_path / "a.png", caption=LONG, size=size, view="top")
    assert info.title == LONG == info.legend[0] and cut_off(info.path) == 0
    assert info.legend[1] == "View top, from +Z (above): 6 faces, 1 visible, 5 hidden."  # what the heading says without a caption
    assert cut_off(faces.highlight_faces(mesh, [1, 6], tmp_path / "b.png", caption=LONG, size=size).path) == 0
    usual = faces.render_faces(mesh, tmp_path / "c.png", size=size, view="top")
    assert usual.title == "CAD faces, view top, from +Z (above): 6 faces, 1 visible, 5 hidden" and cut_off(usual.path) == 0


def test_wrapping_breaks_a_word_that_is_too_wide():
    canvas = faces.Canvas(200, 100)
    lines = canvas.wrap("a " + "x" * 60 + " b", 14, 100.0)
    assert "".join(lines).replace(" ", "") == "a" + "x" * 60 + "b" and max(canvas.text_size(line, 14)[0] for line in lines) <= 100.0


# --------------------------------------------------------------------- numbers only where they can be seen
def numbers(info) -> set[int]:
    return {lab.face for v in info.views for lab in v.labels}


def test_a_hidden_face_uses_up_no_number(tmp_path):
    """From above, the four sides and the bottom are hidden. They are the largest faces and once took all five numbers."""
    mesh = many_faces()
    n = len(np.unique(mesh.tri_face))
    for info in (faces.render_faces(mesh, tmp_path / "a.png", view="top", size=(640, 480), max_labels=5),
                 faces.highlight_faces(mesh, range(1, n + 1), tmp_path / "b.png", view="top", size=(640, 480), max_labels=5)):
        assert info.not_visible == [1, 2, 3, 4, 5]
        assert len(numbers(info)) == 5 and not numbers(info) & {1, 2, 3, 4, 5}
        assert info.notes == [f"Only 5 of {n} faces carry a number: more would hide the part."]
        assert set(info.not_numbered) == set(range(6, n + 1)) - numbers(info)  # the hidden ones are listed as such, not here
    # a limit that covers what is seen leaves nothing out, whatever is hidden
    all_seen = faces.render_faces(mesh, tmp_path / "c.png", face_ids=[1, 2, 3, 4, 5, 6, 90], view="top", size=(640, 480), max_labels=2)
    assert numbers(all_seen) == {6, 90} and all_seen.not_numbered == [] and all_seen.notes == []


def test_a_sheet_numbers_faces_that_some_view_shows(tmp_path):
    mesh = many_faces()
    info = faces.render_face_sheet(mesh, tmp_path / "a.png", views=["top", "right"], extra_views=0, size=(960, 480), max_labels=6)
    assert info.not_visible == [1, 3, 4, 5]  # face 2 (x = 0.16) is seen from the right
    assert 2 in numbers(info) and len(numbers(info)) == 6
    for v in info.views:
        assert {lab.face for lab in v.labels} <= set(v.visible)


def test_the_note_counts_the_numbers_that_are_drawn(tmp_path):
    """In a small picture there is no room for all of the 150 numbers allowed."""
    mesh = many_faces()
    info = faces.render_faces(mesh, tmp_path / "a.png", view="top", size=(320, 240), max_labels=150)
    n = len(np.unique(mesh.tri_face))
    assert info.views[0].unlabelled and len(numbers(info)) == 150 - len(info.views[0].unlabelled)
    assert info.notes == [f"Only {len(numbers(info))} of {n} faces carry a number: more would hide the part."]


# ----------------------------------------------------------------------------------------- many faces, cheaply
def test_areas_and_visibility_are_worked_out_once_for_all_faces(tmp_path, monkeypatch):
    """Per face, these took a minute for 480 holes: the passes over the part may not grow with the number of faces."""
    mesh = many_faces()
    small = list(range(6, 6 + 16 * 12))
    calls = {"areas": 0, "normals": 0}
    integrals, normals = faces.face_integrals, faces.Surface.tri_area_normal
    monkeypatch.setattr(faces, "face_integrals", lambda m: calls.update(areas=calls["areas"] + 1) or integrals(m))
    monkeypatch.setattr(faces.Surface, "tri_area_normal", lambda self: calls.update(normals=calls["normals"] + 1) or normals(self))
    faces.choose_views(mesh, small)
    assert calls == {"areas": 0, "normals": len(faces.AUTO_VIEWS)}
    calls.update(areas=0, normals=0)
    faces.highlight_faces(mesh, small, tmp_path / "a.png", view="bottom", size=(320, 240))
    assert calls["areas"] == 1 and calls["normals"] <= 3


def test_visibility_of_many_faces_is_that_of_each():
    """Seen from the side at a few pixels, some of the small faces on top are in front and own no pixel."""
    mesh = many_faces()
    surf = faces.mesh_surface(mesh)
    every = np.unique(mesh.tri_face).tolist()
    found = 0
    with faces.Scene(24, 18, ids_only=True) as scene:
        scene.add(surf.shape(), ids=surf.face)
        for view in ("iso", "iso_below", (1.0, 0.2, 0.05)):
            frame = scene.render(faces.fit_camera(surf.points, view, 24, 18))
            together = faces._subpixel_anchors(frame, surf, every)
            assert together == {f: p for f in every for p in faces._subpixel_anchors(frame, surf, [f]).values()}
            assert 5 not in together or view == "iso_below"  # the bottom
            found += len(set(together) - set(frame.face_pixels()))
    assert found > 0 and faces._subpixel_anchors(frame, surf, []) == {}
