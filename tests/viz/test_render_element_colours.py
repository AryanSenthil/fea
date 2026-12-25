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
    image = np.asarray(Image.open(info.path).convert("RGB")).astype(int)
    px = render._project(info.cameras[0], (0, 0, *SIZE), points)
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


def test_only_the_chosen_part_is_judged_and_a_wrong_shape_is_refused(plate, tmp_path):
    values = np.arange(plate.n_tets, dtype=float)
    side = np.flatnonzero(plate.tri_face == BOX_FACES["x1"])
    info = render.render_field(plate, values, tmp_path / "p.png", faces=[BOX_FACES["x1"]], **OPTIONS)
    owners = plate.tri_tet[side]
    assert info.data_range == (float(owners.min()), float(owners.max()))
    with pytest.raises(InputError) as e:
        render.render_field(plate, np.zeros(plate.n_nodes), tmp_path / "q.png", **OPTIONS)
    assert e.value.code == "bad_field_shape"
