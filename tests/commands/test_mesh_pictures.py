"""``mesh.render``: what is drawn, what is said about it, and what the numbers beside it are compared with."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from mesh_shop import (
    LOOSE_NAMES,
    MCP_CHARS,
    MCP_PICTURE_BYTES,
    arrays,
    bring_in_loosely,
    chars,
    go,
    make_shop,
)

import fea.commands.mesh as mesh_commands
from fea.core.errors import InputError


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return make_shop(tmp_path_factory.mktemp("mesh_pictures"), ("two_plate_assembly", "stepped_shaft"))


def _pixels(image) -> np.ndarray:
    pil = pytest.importorskip("PIL.Image")
    with pil.open(image.path) as im:
        assert im.format == "PNG" and im.size == (image.width, image.height)
        return np.asarray(im.convert("RGB"), dtype=np.int16)


def _coloured(pixels: np.ndarray) -> float:
    """Share of the picture area (left three quarters, without heading and caption) that is clearly blue."""
    h, w, _ = pixels.shape
    view = pixels[int(0.06 * h): int(0.8 * h), : int(0.74 * w)]
    return float((view[..., 2] - view[..., 0] > 40).mean())


def test_a_plain_picture_shows_the_mesh_in_grey(shop, can_render):
    out = go(shop.ws, "mesh.render", mesh_id=shop.meshes["two_plate_assembly"])
    (image,) = out.images
    path = Path(image.path)
    assert path.is_file() and path.stat().st_size < MCP_PICTURE_BYTES and path.is_relative_to(shop.ws.mesh_dir(out.mesh_id))
    assert _coloured(_pixels(image)) < 0.005 and out.colour_by is None and out.marked == [] and out.value_range is None
    made = shop.made["two_plate_assembly"]
    assert f"{made.counts.elements:,} elements" in out.description and "from +X -Y +Z" in out.description
    assert any(f"{made.counts.interface_triangles:,} triangles between joined bodies" in n for n in out.notes)
    assert out.usable == "yes" and chars(out) < 3000


def test_quality_colours_and_marks_are_the_real_values(shop, can_render):
    from fea.mesh.quality import element_measures

    m = arrays(shop, "stepped_shaft")
    for measure, worst_first in (("scaled_jacobian_curved", 1), ("aspect_ratio", -1)):
        out = go(shop.ws, "mesh.render", mesh_id=shop.meshes["stepped_shaft"], colour_by=measure, mark_worst=5, views=["iso", "front"])
        values = element_measures(m)[measure]
        order = np.argsort(worst_first * values, kind="stable")[:5]
        assert [k.value for k in out.marked] == pytest.approx(values[order].tolist(), rel=2e-3) and [k.rank for k in out.marked] == [1, 2, 3, 4, 5]
        assert out.value_range == pytest.approx((values.min(), values.max()), rel=2e-3)
        for k in out.marked:
            assert values[k.element] == pytest.approx(k.value, rel=2e-3)
            assert k.position == pytest.approx(m.nodes[m.tets[k.element, :4]].mean(axis=0).tolist(), abs=1e-3)
            assert set(k.seen_in) <= {"iso", "front"}
        assert len({i.path for i in out.images}) == 2 and all(_coloured(_pixels(i)) > 0.05 for i in out.images)
        assert chars(out) < MCP_CHARS


def test_a_cut_opens_the_part_and_says_from_where_it_shows(shop, can_render):
    mesh_id, m = shop.meshes["stepped_shaft"], arrays(shop, "stepped_shaft")
    out = go(shop.ws, "mesh.render", mesh_id=mesh_id, clip="-y", colour_by="scaled_jacobian_curved", mark_worst=4, views=["iso", "back"])
    y = m.nodes[m.tets[:, :4], 1].mean(axis=1)
    lo, hi = m.nodes[:, 1].min(), m.nodes[:, 1].max()
    gone = y < 0.5 * (lo + hi)  # '-y' takes the -y half away, seen by the iso view (from +X -Y +Z) but not from the back
    assert any(f"{int(gone.sum()):,} of {m.n_tets:,} elements" in n for n in out.notes)
    assert all(not gone[k.element] for k in out.marked) and len(out.marked) == 4 and "elements left" in out.description
    facing = [n for n in out.notes if "faces away" in n]
    assert len(facing) == 1 and "back view" in facing[0] and "clip='y'" in facing[0] and "iso" not in facing[0]
    whole = go(shop.ws, "mesh.render", mesh_id=mesh_id, clip="z", clip_origin=[0, 0, "0.05 m"])
    assert not any("faces away" in n for n in whole.notes) and not np.array_equal(_pixels(whole.images[0]), _pixels(out.images[0]))


@pytest.mark.parametrize("args", [{"clip": "x", "clip_origin": ["1 m", 0, 0]}, {"clip_origin": [0, 0, 0]}, {"views": ["iso", "iso"]}, {"views": ["sideways"]},
                                  {"colour_by": "beauty"}, {"width": 10}, {"views": []}])
def test_wrong_picture_arguments_are_refused(shop, args):
    with pytest.raises(InputError):
        go(shop.ws, "mesh.render", mesh_id=shop.meshes["stepped_shaft"], **args)


def test_the_cut_surface_faces_the_camera_or_not():
    towards = np.array([1.0, -1.0, 1.0]) / 3**0.5  # the iso view
    assert [mesh_commands._facing(c, towards) > mesh_commands.CUT_VISIBLE for c in ("x", "-x", "y", "-y", "z", "-z")] == [True, False, False, True, True, False]


def test_only_the_outside_is_drawn_and_a_cut_closes_the_surface(shop):
    """Without a cut the drawn triangles are the outer skin; with one, those of the elements that are left."""
    from fea.core.mesh import boundary_tris

    m, args = arrays(shop, "two_plate_assembly"), mesh_commands.RenderArgs(mesh_id="mesh_x")
    drawn, kept = mesh_commands._drawn_surface(m, m.meta, args)
    assert kept is None and drawn.n_tets == m.n_tets and drawn.n_tris == shop.made["two_plate_assembly"].counts.outer_triangles < m.n_tris
    drawn, kept = mesh_commands._drawn_surface(m, m.meta, args.model_copy(update={"clip": "x"}))
    assert drawn.n_tris == len(boundary_tris(m.tets[kept])[0]) and set(np.unique(drawn.tri_tet)) <= set(np.flatnonzero(kept))
    corner = m.tets[drawn.tri_tet]  # every drawn triangle belongs to the element it names
    assert all(set(t[:3]) <= set(c[:4]) for t, c in zip(drawn.tris[::17].tolist(), corner[::17].tolist(), strict=True))


def test_a_picture_of_a_part_with_looser_limits_says_so(tmp_path, workspace, can_render):
    gid = bring_in_loosely(workspace, tmp_path)
    mesh_id = go(workspace, "mesh.generate", geometry_id=gid, fidelity="quick").mesh_id
    out = go(workspace, "mesh.render", mesh_id=mesh_id)
    assert out.usable == "yes" and any(", ".join(LOOSE_NAMES) in n for n in out.notes)
