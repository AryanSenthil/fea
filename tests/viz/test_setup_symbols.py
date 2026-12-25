"""The symbols of a moment and of general contact: at the load's place, along its axis, turning the right way, and in the picture."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("vtkmodules")
from test_setup import BOX, drop, make_study, quarter_cylinder  # noqa: E402

from fea.core.study import StudySpec  # noqa: E402
from fea.core.testing import box_mesh  # noqa: E402
from fea.viz import faces, setup, units  # noqa: E402

Image = pytest.importorskip("PIL.Image")
ISO = np.array([1.0, -1.0, 1.0]) / 3**0.5
RED = np.array(faces._rgb(setup.COLORS["moment"]), dtype=int)


def at(*ids: int) -> dict:
    return {"by": "id", "ids": list(ids)}


def moment(face: int, vector) -> dict:
    return {"kind": "moment", "faces": at(face), "vector": list(vector)}


def symbols(mesh, study, view=ISO) -> dict:
    surf = faces.mesh_surface(mesh)
    return {tag: (kind, shape, starts) for tag, kind, shape, starts in setup._symbols(mesh, setup.setup_summary(mesh, study), surf.size, surf.center, view)}


def drawn(info) -> tuple[np.ndarray, faces.Camera, tuple[int, int]]:
    """The picture, the camera it was drawn with (for points of the part) and the corner of the view."""
    x0, y0, x1, y1 = info.views[0].region
    record = info.cameras[0]
    towards = np.subtract(record.position, record.focal_point)
    towards = towards / np.linalg.norm(towards)
    up = np.asarray(record.view_up)
    camera = faces.Camera(direction=towards, up=up, right=np.cross(up, towards), focal=np.asarray(record.focal_point), scale=2 * record.parallel_scale / (y1 - y0),
                          width=x1 - x0, height=y1 - y0, name=record.view, distance=1.0)
    return np.asarray(Image.open(info.path).convert("RGB")).astype(int), camera, (x0, y0)


def is_red(pixels: np.ndarray) -> np.ndarray:
    """Pixels of the solid symbol, lit or in shade; the pale tint of the loaded face is not one."""
    return (pixels[..., 0] > 110) & (pixels[..., 1] < 0.45 * pixels[..., 0]) & (pixels[..., 2] < 0.45 * pixels[..., 0])


# ------------------------------------------------------------------------------------------------ geometry
@pytest.mark.parametrize(("face", "normal", "middle"), [(2, (1, 0, 0), (0.2, 0.05, 0.025)), (6, (0, 0, 1), (0.1, 0.05, 0.05)), (3, (0, -1, 0), (0.1, 0.0, 0.025))])
@pytest.mark.parametrize("vector", [(5, 0, 0), (0, -3, 0), (0, 0, 7e3), (1, 2, -2)])
def test_a_moment_stands_on_its_face_and_points_along_its_axis(face, normal, middle, vector):
    mesh = box_mesh(*BOX)
    size = faces.mesh_surface(mesh).size
    ((kind, shape, starts),) = symbols(mesh, make_study(loads=[moment(face, vector)])).values()
    axis = np.asarray(vector) / np.linalg.norm(vector)
    n = np.asarray(normal, dtype=float)
    out = (shape.points - middle) @ n
    assert kind == "moment" and out.min() == pytest.approx(0.01 * size)  # clear of the face, whichever way the axis points
    tail, tip, _ = starts
    assert np.allclose(tip - tail, setup.MOMENT_AXIS_LENGTH * size * axis)
    beside = 0.5 * (tail + tip) - middle
    # above the middle of the face, to within an element
    assert np.linalg.norm(beside - (beside @ n) * n) < 0.03 and 0 < beside @ n < 0.12 * size


@pytest.mark.parametrize("axis", [(1, 0, 0), (0, 0, -1), (0.6, 0.0, 0.8)])
def test_the_curved_arrow_turns_by_the_right_hand_rule(axis):
    axis = np.asarray(axis, dtype=float)
    front = np.cross(axis, [0.0, 1.0, 0.0])
    shape = setup._curved_arrow(axis, front, 1.0)
    middles = shape.points.reshape(-1, 16, 3).mean(axis=1)  # one per ring, from the tail to the tip
    assert np.allclose(np.linalg.norm(middles, axis=1), setup.MOMENT_RADIUS) and np.allclose(middles @ axis, 0.0, atol=1e-12)
    turns = np.cross(middles[1:-1], middles[2:]) @ axis
    assert (turns > -1e-12).all() and (turns > 1e-5).sum() == len(turns) - 1  # about +axis from tail to tip; it only widens where the head starts
    thick = np.linalg.norm(shape.points.reshape(-1, 16, 3) - middles[:, None], axis=2).max(axis=1)
    assert thick[-1] == pytest.approx(0.0) and thick.argmax() > len(thick) // 2 and thick.max() == pytest.approx(setup.MOMENT_HEAD)  # the head is at the end
    assert middles[thick.argmax():].mean(axis=0) @ front > 0.8 * setup.MOMENT_RADIUS  # on the side of the viewer


def test_a_moment_looked_at_along_its_axis_and_one_of_zero_size():
    mesh = box_mesh(*BOX)
    _, shape, _ = symbols(mesh, make_study(loads=[moment(2, (4, 0, 0))]), view=np.array([1.0, 0.0, 0.0]))["L1"]
    assert np.isfinite(shape.points).all()
    study = make_study(loads=[moment(2, (0, 0, 0))])
    assert symbols(mesh, study) == {} and "L1 has zero magnitude" in setup.setup_summary(mesh, study)["warnings"]


def test_a_moment_on_a_curved_face_is_outside_the_part():
    mesh = quarter_cylinder()
    _, shape, _ = symbols(mesh, make_study(loads=[moment(2, (0, 0, 3))], supports=[]))["L1"]
    assert np.hypot(shape.points[:, 0], shape.points[:, 1]).min() > 0.05


# ------------------------------------------------------------------------------------------------ in the picture
@pytest.mark.parametrize(("vector", "sense"), [((40, 0, 0), 1), ((-40, 0, 0), -1)])
def test_a_moment_is_in_the_picture_with_its_value(tmp_path, vector, sense):
    """Seen along its axis: a ring around the middle of the face, open on one side, with the thick head at the end it turns to."""
    mesh = box_mesh(*BOX)
    info = setup.render_setup(mesh, make_study(loads=[moment(2, vector)]), tmp_path / "m.png", view="right")
    pixels, camera, (x0, y0) = drawn(info)
    _, _, starts = symbols(mesh, make_study(loads=[moment(2, vector)]), view=np.array([1.0, 0.0, 0.0]))["L1"]
    x, y, _ = camera.project(starts[:1])
    cx, cy, r = x0 + float(x[0]), y0 + float(y[0]), setup.MOMENT_RADIUS * faces.mesh_surface(mesh).size / camera.scale
    turn = np.radians(np.arange(0, 360, 2))  # counter-clockwise on the screen

    def red_at(radius: float) -> np.ndarray:
        return is_red(pixels[np.round(cy - radius * np.sin(turn)).astype(int), np.round(cx + radius * np.cos(turn)).astype(int)])

    on, wide = red_at(r), red_at(r + 0.6 * setup.MOMENT_HEAD / setup.MOMENT_RADIUS * r)
    assert 0.6 < on.mean() < 0.85  # 275 of 360 degrees, less what the leader of the tag covers
    head = np.angle(np.exp(1j * turn[wide]).mean())
    ahead, behind = (np.interp((head + sense * s * np.radians(60)) % (2 * np.pi), turn, on) for s in (1, -1))
    assert ahead < 0.5 < behind  # beyond the head there is nothing, behind it the arrow it belongs to
    assert "L1" in info.data["tags_drawn"] and setup._tag_text(info.data["summary"]["loads"][0]) == "L1 40.0 N\N{MIDDLE DOT}m"


def test_moments_have_a_display_unit():
    assert [units.format_quantity(v, "moment") for v in (0.0, 0.02, 5.0, 7e3)] == [f"{t}\N{MIDDLE DOT}{m}" for t, m in (("0 N", "m"), ("20.0 N", "mm"), ("5.00 N", "m"), ("7.00 kN", "m"))]


def two_boxes():
    """Two separate boxes in one mesh, body 1 on the left and body 2 on the right with faces 7 to 12."""
    import dataclasses

    a = box_mesh((0.05, 0.05, 0.05), (2, 2, 2))
    n = a.n_nodes
    return dataclasses.replace(a, nodes=np.vstack([a.nodes, a.nodes + [0.1, 0, 0]]), tets=np.vstack([a.tets, a.tets + n]), tet_body=np.r_[a.tet_body, a.tet_body + 1],
                               tris=np.vstack([a.tris, a.tris + n]), tri_face=np.r_[a.tri_face, a.tri_face + 6], tri_tet=np.r_[a.tri_tet, a.tri_tet + a.n_tets],
                               tri_local=np.r_[a.tri_local, a.tri_local])


@pytest.mark.parametrize("bodies", [{"by": "all"}, at(2)])
def test_general_contact_is_a_line_around_its_bodies(tmp_path, bodies):
    mesh = two_boxes()
    both = {"by": "id", "ids": [1, 2]}
    study = StudySpec.model_validate({**drop().model_dump(), "materials": [{"material": "steel", "bodies": both}],
                                      "general_contact": {"friction": 0.25, "bodies": both if bodies["by"] == "all" else bodies}})
    info = setup.render_setup(mesh, study, tmp_path / "g.png", view="front")
    plain = setup.render_setup(mesh, drop(), tmp_path / "p.png", view="front")
    assert info.cameras == plain.cameras
    (pixels, camera, (x0, y0)), (before, _, _) = drawn(info), drawn(plain)
    gap = sum(setup.CONTACT_SKIN_PX) / 2
    for left, has in ((0.0, bodies["by"] == "all"), (0.1, True)):  # a third of the way up the left side of each box, just outside
        x, y, _ = camera.project(np.array([[left, 0.0, 0.017]]))
        row, col = round(y0 + float(y[0])), round(x0 + float(x[0]) - gap)
        spot = np.s_[row, col - 1:col + 2]
        assert (pixels[spot].sum(axis=1).min() < 200) == has and before[spot].sum(axis=1).min() > 700
    assert info.data["tags_drawn"] == ["G1"] and info.data["tags_not_drawn"] == [] and not any("not drawn" in line for line in info.legend)
    assert setup._tag_text(info.data["summary"]["events"][0]) == "G1 contact, friction 0.25"
