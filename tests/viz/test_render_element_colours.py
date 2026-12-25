"""One colour per element: every side and every section of an element shows that element's own value, and no neighbour's."""

import numpy as np
import pytest
from PIL import Image

from fea.core.errors import InputError
from fea.core.testing import BOX_FACES, box_mesh
from fea.viz import render

SIZE = (900, 600)
OPTIONS = {"title": "t", "unit": "1", "size": SIZE, "annotate_extremes": False, "per_element": True}


@pytest.fixture(scope="module")
def plate():
    return box_mesh((1.0, 0.4, 0.1), (10, 4, 2))


def is_high(info, points) -> np.ndarray:
    """Whether each place is drawn in the colour of the top of the scale (yellow) or of its bottom (dark violet), in shade or light."""
    return high_in(info.path, info.cameras[0], points)


def high_in(path, camera, points) -> np.ndarray:
    image = np.asarray(Image.open(path).convert("RGB")).astype(int)
    px = render._project(camera, (0, 0, *SIZE), points)
    r, g, b = image[SIZE[1] - 1 - np.floor(px[:, 1]).astype(int), np.floor(px[:, 0]).astype(int)].T
    high, low = (g > 2 * b) & (r > 2 * b), b > 1.5 * g
    assert (high ^ low).all(), "a colour that is neither end of the scale"
    return high


def test_the_sides_of_one_element_are_the_only_ones_in_its_colour(plate, tmp_path):
    top = np.flatnonzero(plate.tri_face == BOX_FACES["z1"])
    middle = plate.nodes[plate.tris[top, 3:]].mean(axis=1)
    chosen = int(plate.tri_tet[top[np.argmin(np.linalg.norm(middle - (0.45, 0.25, 0.1), axis=1))]])
    values = np.zeros(plate.n_tets)
    values[chosen] = 7.0
    info = render.render_field(plate, values, tmp_path / "p.png", view="top", **OPTIONS)
    np.testing.assert_array_equal(is_high(info, middle), plate.tri_tet[top] == chosen)
    corners = plate.nodes[plate.tris[top, :3]]
    for k in range(3):  # close to each corner too: nothing is blended over the element
        np.testing.assert_array_equal(is_high(info, 0.7 * corners[:, k] + 0.3 * corners.mean(axis=1)), plate.tri_tet[top] == chosen)
    assert info.data_range == (0.0, 7.0) and render.ELEMENT_NOTE in info.notes


def test_the_extreme_is_an_element_and_is_marked_on_its_side(plate, tmp_path):
    tri = int(np.flatnonzero(plate.tri_face == BOX_FACES["z1"])[11])
    values = np.linspace(0.0, 1.0, plate.n_tets)
    values[plate.tri_tet[tri]] = 5.0
    info = render.render_field(plate, values, tmp_path / "p.png", view="top", **{**OPTIONS, "annotate_extremes": True})
    top = next(e for e in info.extremes if e.kind == "max")
    assert (top.node, top.element, top.value, top.where) == (None, int(plate.tri_tet[tri]), 5.0, "visible")
    assert top.position == pytest.approx(tuple(plate.nodes[plate.tris[tri, 3:]].mean(axis=0)))
    sheet = render.render_views(plate, values, tmp_path / "s.png", views=("top", "front"), **{**OPTIONS, "annotate_extremes": True})
    assert next(e for e in sheet.extremes if e.kind == "max").element == int(plate.tri_tet[tri])


def section_middles(mesh, x: float) -> tuple[np.ndarray, np.ndarray]:
    """The elements that the plane at ``x`` cuts, and the mean of the corners of each section."""
    ids, middles = [], []
    for e, tet in enumerate(mesh.nodes[mesh.tets[:, :4]]):
        ends = [(tet[i], tet[j]) for i in range(4) for j in range(i) if (tet[i, 0] - x) * (tet[j, 0] - x) < 0]
        if ends:
            ids.append(e)
            middles.append(np.mean([a + (x - a[0]) / (b[0] - a[0]) * (b - a) for a, b in ends], axis=0))
    return np.array(ids), np.array(middles)


def test_a_cut_shows_each_element_in_its_own_colour(plate, tmp_path):
    x = 0.537
    ids, middles = section_middles(plate, x)
    values = np.zeros(plate.n_tets)
    high = ids[:: 3]
    values[high] = 1.0
    info = render.render_field(plate, values, tmp_path / "p.png", view="right", clip=((x, 0.2, 0.05), (1.0, 0.0, 0.0)), **OPTIONS)
    np.testing.assert_array_equal(is_high(info, middles), np.isin(ids, high))
    assert len(ids) > 40


def test_the_colours_move_with_the_deformed_shape(plate, tmp_path):
    top = np.flatnonzero(plate.tri_face == BOX_FACES["z1"])
    values = np.zeros(plate.n_tets)
    values[plate.tri_tet[top[::4]]] = 1.0
    u = np.zeros_like(plate.nodes)
    u[:, 1] = 0.3 * plate.nodes[:, 0]
    info = render.render_field(plate, values, tmp_path / "p.png", view="top", displacement=u, deformation_scale=1.0, **OPTIONS)
    middle = (plate.nodes + u)[plate.tris[top, 3:]].mean(axis=1)
    np.testing.assert_array_equal(is_high(info, middle), values[plate.tri_tet[top]] == 1.0)


def test_every_frame_of_an_animation_has_the_colours_of_its_own_step(plate, tmp_path):
    """Two elements that share an edge take turns: both sides of the edge keep the colour of their own element."""
    top = np.flatnonzero(plate.tri_face == BOX_FACES["z1"])
    middle = plate.nodes[plate.tris[top, 3:]].mean(axis=1)
    first = int(np.argmin(np.linalg.norm(middle - (0.45, 0.25, 0.1), axis=1)))
    shared = [len(np.intersect1d(plate.tris[top[first], :3], plate.tris[t, :3])) for t in top]
    second = next(k for k, n in enumerate(shared) if n == 2 and plate.tri_tet[top[k]] != plate.tri_tet[top[first]])
    edge = plate.nodes[np.intersect1d(plate.tris[top[first], :3], plate.tris[top[second], :3])].mean(axis=0)
    beside = np.array([0.8 * edge + 0.2 * middle[first], 0.8 * edge + 0.2 * middle[second]])
    owners = plate.tri_tet[top[[first, second]]]
    u = np.zeros_like(plate.nodes)

    def load(k):
        values = np.zeros(plate.n_tets)
        values[owners[k]] = 7.0 - k
        return values, u

    options = {k: v for k, v in OPTIONS.items() if k != "annotate_extremes"}
    info = render.render_step_frames(plate, load, ["a", "b"], tmp_path / "f", view="top", gif=False, apng=False, bands=None, **options)
    for k, path in enumerate(info.frames):
        np.testing.assert_array_equal(high_in(path, info.camera, middle), plate.tri_tet[top] == owners[k])
        np.testing.assert_array_equal(high_in(path, info.camera, beside), [k == 0, k == 1])
    assert info.frame_ranges == [(0.0, 7.0), (0.0, 6.0)] and info.value_range == (0.0, 7.0) and render.ELEMENT_NOTE in info.notes
    gap = render.render_step_frames(plate, lambda k: (np.where(np.arange(plate.n_tets) == owners[0], np.nan, k + 1.0), None), ["a", "b"], tmp_path / "g",
                                    gif=False, apng=False, **options)
    assert any("In 2 of 2 frames" in n and "in some elements" in n for n in gap.notes)
    with pytest.raises(InputError) as e:
        render.render_step_frames(plate, lambda k: (np.zeros(plate.n_nodes), None), ["a", "b"], tmp_path / "h", **options)
    assert e.value.code == "bad_field_shape"


def test_only_the_chosen_part_is_judged_and_a_wrong_shape_is_refused(plate, tmp_path):
    values = np.arange(plate.n_tets, dtype=float)
    side = np.flatnonzero(plate.tri_face == BOX_FACES["x1"])
    info = render.render_field(plate, values, tmp_path / "p.png", faces=[BOX_FACES["x1"]], **OPTIONS)
    owners = plate.tri_tet[side]
    assert info.data_range == (float(owners.min()), float(owners.max()))
    with pytest.raises(InputError) as e:
        render.render_field(plate, np.zeros(plate.n_nodes), tmp_path / "q.png", **OPTIONS)
    assert e.value.code == "bad_field_shape"
