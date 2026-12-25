"""Gaps between flat faces of any direction: a part turned in space, leaning walls, and what is left open."""

import math
import time

import numpy as np
import pytest
from cooling_models import box_model, cylinder_face, model_of
from cooling_parts import (
    block_part,
    faces_with,
    pin_in_a_pocket,
    plate_fin_part,
    reshaped,
    rotation,
    turned,
    turned_air,
)

from fea.cooling import Environment, Surface, conditions_for_faces, film_coefficient
from fea.cooling import correlations as corr
from fea.cooling import gaps as gaps_module
from fea.cooling.gaps import (
    MAX_GAP_VARIATION,
    MAX_LEAN_DEG,
    find_gaps,
    outlines,
    overlap_area,
    rows_across,
    wall_directions,
)

FINS = {"width": 0.05, "length": 0.08, "height": 0.02, "thickness": 0.002, "count": 5, "base": 0.004}
#: Turns of a part: a quarter turn that keeps it square to the axes, turns about one axis, about a skew axis, and two in a row.
ROTATIONS = {
    "quarter turn about z": rotation((0, 0, 1), 90.0),
    "30 deg about z": rotation((0, 0, 1), 30.0),
    "40 deg about x": rotation((1, 0, 0), 40.0),
    "73 deg about a skew axis": rotation((1, 2, 3), 73.0),
    "two turns": rotation((0, 1, 0), -110.0) @ rotation((3, -1, 2), 17.0),
}
#: Gravity and air stream as the part square to the axes sees them; they are turned with the part.
AIR = {
    "still air, fins upright": {},
    "still air, fins on their side": {"gravity": (-9.80665, 0.0, 0.0)},
    "still air, gravity askew": {"gravity": (-3.0, -5.0, -7.0), "emissivity": 0.9},
    "wind along x": {"velocity": (3.0, 0.0, 0.0)},
    "wind along y": {"velocity": (0.0, 3.0, 0.0)},
    "wind askew": {"velocity": (1.0, 2.0, 0.5), "emissivity": 0.8},
    "slow wind along x": {"velocity": (0.3, 0.0, 0.0)},
}


def stepped_slot():
    """A slot with a step in it: the upper part is twice as wide as the lower, so the step covers half of its bottom."""
    body = np.ones((4, 3, 4), dtype=int)
    body[1:3, :, 2:] = 0
    body[1, :, 1] = 0
    return block_part(np.linspace(0, 0.04, 5), np.linspace(0, 0.06, 4), np.linspace(0, 0.04, 5), body)


def bonded_fins():
    """Four fins, each a body of its own, on a base."""
    body = np.zeros((7, 2, 3), dtype=int)
    body[:, :, 0] = 1
    for k, i in enumerate((0, 2, 4, 6)):
        body[i, :, 1:] = 2 + k
    return block_part(np.linspace(0, 0.035, 8), [0, 0.03, 0.06], [0, 0.004, 0.012, 0.02], body)


def rib_in_a_channel():
    """A U channel with a low rib in the middle."""
    body = np.ones((5, 3, 3), dtype=int)
    body[1:4, :, 1:] = 0
    body[2, :, 1] = 1
    return block_part(np.linspace(0, 0.05, 6), np.linspace(0, 0.06, 4), np.linspace(0, 0.03, 4), body)


PARTS = {
    "five fins": lambda: plate_fin_part(**FINS),
    "short tall fins": lambda: plate_fin_part(**{**FINS, "length": 0.05, "height": 0.03}),
    "stepped slot": stepped_slot,
    "pin in a pocket": pin_in_a_pocket,
    "bonded fins": bonded_fins,
    "rib in a channel": rib_in_a_channel,
}


# ------------------------------------------------------------------ the shape of a face
def square(side=1.0, angle=0.0, at=(0.0, 0.0), *, clockwise=False):
    """The border of a square about ``at``: (4, 2, 2), anticlockwise unless asked otherwise (a hole runs the other way)."""
    c, s = math.cos(angle), math.sin(angle)
    corners = 0.5 * side * np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) @ np.array([(c, s), (-s, c)]) + np.array(at)
    if clockwise:
        corners = corners[::-1]
    return np.stack((corners, np.roll(corners, -1, axis=0)), axis=1)


def clipped(subject, clip):
    """Area of a convex polygon inside another one: Sutherland and Hodgman's clipping, then the shoelace formula."""
    out = [tuple(p) for p in subject]
    for a, b in zip(clip, np.roll(clip, -1, axis=0), strict=True):
        inside = lambda p, a=a, b=b: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0.0  # noqa: E731
        points, out = out, []
        for p, q in zip(points, points[1:] + points[:1], strict=True):
            if inside(p) != inside(q):
                t = ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / ((b[1] - a[1]) * (q[0] - p[0]) - (b[0] - a[0]) * (q[1] - p[1]))
                cut = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
                out += [cut] if inside(p) else [cut, q]
            elif inside(q):
                out.append(q)
        if not out:
            return 0.0
    x, y = np.array(out).T
    return 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))


def test_overlap_of_two_outlines_against_closed_forms():
    one = square()
    assert overlap_area(one, one) == pytest.approx(1.0, abs=1e-15)  # borders that lie on each other; measured: exact
    assert overlap_area(one, square(at=(0.25, 0.5))) == pytest.approx(0.75 * 0.5, abs=1e-15)  # measured: exact
    assert overlap_area(one, square(at=(1.0, 0.0))) == 0.0  # they touch along a side
    assert overlap_area(one, square(at=(3.0, 0.2))) == 0.0
    # two unit squares about one point, turned against each other by an angle, share 2 / (1 + sin + cos): an octagon at 45 deg
    assert overlap_area(one, square(angle=math.pi / 4)) == pytest.approx(2.0 * (math.sqrt(2.0) - 1.0), abs=1e-15)  # measured 2.2e-16
    for angle in (0.1, 0.5, 1.0, 1.3):
        assert overlap_area(one, square(angle=angle)) == pytest.approx(2.0 / (1.0 + math.sin(angle) + math.cos(angle)), abs=1e-15)  # measured 3.3e-16
    # a frame (a square with a square hole) and a plate: only what lies on the frame counts
    frame = np.concatenate((square(3.0), square(1.0, clockwise=True)))
    assert overlap_area(frame, frame) == pytest.approx(8.0, abs=1e-14)
    assert overlap_area(frame, square(1.0)) == pytest.approx(0.0, abs=1e-15)  # the plate lies in the window
    assert overlap_area(frame, square(2.0)) == pytest.approx(3.0, abs=1e-14)
    assert overlap_area(square(2.0, at=(1.0, 0.0)), frame) == pytest.approx(1.5 * 2.0 - 0.5, abs=1e-14)  # it reaches over the edge, and covers half the window
    assert overlap_area(frame, square(2.0, angle=math.pi / 4)) == pytest.approx(4.0 - 1.0, abs=1e-14)  # a square on its corner, the window inside it


def test_overlap_of_convex_outlines_agrees_with_clipping():
    """An independent way to the same area: clip one polygon by the sides of the other (Sutherland and Hodgman)."""
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(200):
        polygons = []
        for _ in range(2):
            angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, rng.integers(3, 9)))
            polygons.append(np.column_stack((np.cos(angles), np.sin(angles))) * rng.uniform(0.3, 1.5) + rng.uniform(-0.8, 0.8, 2))
        a, b = (np.stack((p, np.roll(p, -1, axis=0)), axis=1) for p in polygons)
        worst = max(worst, abs(overlap_area(a, b) - clipped(*polygons)))
    assert worst < 1e-13  # measured 8.3e-16 (areas of order 1)


def test_the_outline_of_a_face_is_measured_on_the_mesh():
    """An L-shaped wall, and a wall with a window, cut into triangles by the mesh: border, area and sizes come back."""
    body = np.ones((1, 3, 3), dtype=int)
    body[0, 1:, 1:] = 0  # an L: 30 mm along y and z, legs 10 mm wide
    mesh, model = block_part([0, 0.002], np.linspace(0, 0.03, 4), np.linspace(0, 0.03, 4), body)
    face = faces_with(model, (1, 0, 0))[0]
    for matrix in (np.eye(3), ROTATIONS["73 deg about a skew axis"]):
        shape = outlines(*reversed(turned(mesh, model, matrix)))[0][face]
        assert shape.measured and len(shape.border) == 6 and len(shape.corners) == 5  # six straight sides; the hull cuts the inner corner
        assert shape.area == pytest.approx(5e-4, rel=1e-12)  # five cells of 1 cm^2; measured 2.2e-16
        assert shape.normal == pytest.approx(matrix @ (1.0, 0.0, 0.0), abs=1e-12)
        assert shape.extent(matrix @ (0.0, 1.0, 0.0)) == pytest.approx(0.03, rel=1e-12)
        assert shape.extent(matrix @ (0.0, 0.0, 1.0)) == pytest.approx(0.03, rel=1e-12)
        assert shape.extent(matrix @ (0.0, 1.0, 1.0) / math.sqrt(2.0)) == pytest.approx(0.04 / math.sqrt(2.0), rel=1e-12)  # across the cut corner
        assert sorted(shape.high - shape.low) == pytest.approx([0.03, 0.03], rel=1e-12) and not shape.fills
    body = np.ones((1, 3, 4), dtype=int)
    body[0, 1, 1:3] = 0  # a window of 10 mm by 20 mm in a wall of 30 mm by 40 mm
    mesh, model = block_part([0, 0.002], np.linspace(0, 0.03, 4), np.linspace(0, 0.04, 5), body)
    face = faces_with(model, (1, 0, 0))[0]
    matrix = ROTATIONS["two turns"]
    shape = outlines(*reversed(turned(mesh, model, matrix)))[0][face]
    assert len(shape.border) == 8 and len(shape.corners) == 4 and not shape.fills
    assert shape.area == pytest.approx(0.03 * 0.04 - 0.01 * 0.02, rel=1e-12)
    # the sides of the smallest rectangle lie along the edges of the wall, wherever those point
    assert sorted(shape.high - shape.low) == pytest.approx([0.03, 0.04], rel=1e-12)
    assert sorted(abs(float(axis @ (matrix @ (0.0, 1.0, 0.0)))) for axis in shape.axes) == pytest.approx([0.0, 1.0], abs=1e-12)


# ------------------------------------------------------------------ a part turned in space
@pytest.mark.parametrize("part", PARTS)
@pytest.mark.parametrize("turn", ROTATIONS)
def test_a_turned_part_has_the_same_gaps(part, turn):
    """The main test: the same faces pair up across gaps of the same width, closed on the same sides, however the part is turned."""
    mesh, model = PARTS[part]()
    matrix = ROTATIONS[turn]
    straight, askew = find_gaps(model, mesh), find_gaps(*reversed(turned(mesh, model, matrix)))
    assert straight and sorted(askew) == sorted(straight)
    assert not askew.unknown and not askew.left_open and not straight.left_open
    for i, gap in straight.items():
        other = askew[i]
        assert (other.wall, other.across) == (gap.wall, gap.across)
        assert other.width == pytest.approx(gap.width, rel=1e-12)  # measured 7.3e-15 at most over all parts and turns
        assert other.view_factor == pytest.approx(gap.view_factor, rel=1e-12)  # measured 6.7e-15
        assert other.lean == 0.0 and other.variation == 0.0
        assert sorted(np.round(other.closed, 9).tolist()) == sorted(np.round(np.array(gap.closed).reshape(-1, 3) @ matrix.T, 9).tolist())
    turned_model = turned(mesh, model, matrix)[1]
    for direction in wall_directions(model, straight):  # the rows of fin tips that the wind crosses
        rows, turned_rows = rows_across(model, straight, direction), rows_across(turned_model, askew, matrix @ direction)
        assert sorted(turned_rows) == sorted(rows)
        for i, row in rows.items():
            assert turned_rows[i] == pytest.approx(row, abs=1e-12)  # m; measured 1.4e-17


@pytest.mark.parametrize("part", PARTS)
@pytest.mark.parametrize("turn", ROTATIONS)
def test_a_turned_part_has_the_same_film_coefficients(part, turn):
    """Gravity and the air stream are turned with the part: every face keeps its film coefficient, its uncertainty and its cautions."""
    mesh, model = PARTS[part]()
    matrix = ROTATIONS[turn]
    turned_mesh, turned_model = turned(mesh, model, matrix)
    ids = [f.id for f in model.faces]
    for given in AIR.values():
        straight = conditions_for_faces(model, ids, turned_air(Environment, np.eye(3), **given), surface_temperature_guess=330.0, mesh=mesh)
        askew = conditions_for_faces(turned_model, ids, turned_air(Environment, matrix, **given), surface_temperature_guess=330.0, mesh=turned_mesh)
        assert sorted(askew.films) == sorted(straight.films)
        for i, film in straight.films.items():
            other = askew.films[i]
            assert other.coefficient == pytest.approx(film.coefficient, rel=1e-11)  # measured 2.0e-14 at most over all parts, turns and air
            assert other.uncertainty == film.uncertainty and other.regime == film.regime and other.flags == film.flags
        radiated = {c.faces.ids[0]: c.effective_emissivity for c in straight.conditions if c.kind == "radiation"}
        turned_radiated = {c.faces.ids[0]: c.effective_emissivity for c in askew.conditions if c.kind == "radiation"}
        assert turned_radiated == pytest.approx(radiated, rel=1e-11)  # measured 6.9e-15


def test_a_part_square_to_the_axes_gets_the_same_gaps_from_the_mesh_as_from_bounding_boxes():
    mesh, model = plate_fin_part(width=0.1, length=0.1, height=0.03, thickness=0.0015, count=15, base=0.005, along=2, up=2)
    boxes, measured = find_gaps(model), find_gaps(model, mesh)
    assert len(boxes) == 28 + 14 and sorted(measured) == sorted(boxes)
    assert not any(shape.measured for shape in boxes.outlines.values()) and all(shape.measured for shape in measured.outlines.values())
    for i, gap in boxes.items():
        assert (measured[i].wall, measured[i].across, measured[i].closed) == (gap.wall, gap.across, gap.closed)
        assert measured[i].width == pytest.approx(gap.width, rel=1e-12)  # measured 2.5e-15
        assert measured[i].view_factor == pytest.approx(gap.view_factor, rel=1e-12)  # measured 2.4e-15


# ------------------------------------------------------------------ cases built by hand
def two_plates(shift, *, distance=0.006, length=0.04, height=0.03, thickness=0.002):
    """Two plates of the same size that face each other across x, the second moved along y by ``shift``."""
    ys = sorted({0.0, shift, length, shift + length})
    body = np.zeros((3, len(ys) - 1, 1), dtype=int)
    for j, y in enumerate(ys[:-1]):
        body[0, j, 0] = 1 if y < length else 0
        body[2, j, 0] = 2 if y >= shift else 0
    mesh, model = block_part([0.0, thickness, thickness + distance, 2 * thickness + distance], ys, [0.0, height], body)
    return mesh, model, (faces_with(model, (1, 0, 0), at=thickness)[0], faces_with(model, (-1, 0, 0), at=thickness + distance)[0])


@pytest.mark.parametrize("turn", [None, "30 deg about z", "73 deg about a skew axis"])
@pytest.mark.parametrize("share", [1.0, 0.75, 0.5, 0.45, 0.0, -0.5])
def test_two_plates_at_a_known_distance_and_overlap(turn, share):
    """Each plate lies in a gap when the other covers at least half of it; exactly half counts. The gap is as wide as the
    plates are apart, open on all four sides, and as long as the part of the plates that face each other."""
    distance, length, height = 0.006, 0.04, 0.03
    mesh, model, (one, other) = two_plates((1.0 - share) * length)
    if turn:
        mesh, model = turned(mesh, model, ROTATIONS[turn])
    gaps = find_gaps(model, mesh)
    assert not gaps.left_open and not gaps.unknown
    if share < 0.5:  # too little of each lies in front of the other, or nothing at all: both stay open faces
        assert gaps == {}
        return
    assert sorted(gaps) == sorted((one, other))
    open_on_all_sides = [(1, 0), (1, 1), (2, 0), (2, 1)]
    for i, j in ((one, other), (other, one)):
        assert (gaps[i].wall, gaps[i].across, gaps[i].closed) == (i, j, ())
        assert gaps[i].width == pytest.approx(distance, rel=1e-12)  # measured 8.9e-16; the view factor 1.3e-15
        assert gaps[i].view_factor == pytest.approx(corr.box_opening_view_factor((distance, share * length, height), open_on_all_sides), rel=1e-12)


@pytest.mark.parametrize("turn", [None, "40 deg about x", "two turns"])
def test_three_fins_make_two_channels(turn):
    sizes = {"width": 0.026, "length": 0.05, "height": 0.02, "thickness": 0.002, "count": 3, "base": 0.004}
    mesh, model = plate_fin_part(**sizes)
    spacing = (0.026 - 3 * 0.002) / 2
    left, middle_left = faces_with(model, (1, 0, 0), at=0.002)[0], faces_with(model, (-1, 0, 0), at=0.002 + spacing)[0]
    middle_right, right = faces_with(model, (1, 0, 0), at=0.004 + spacing)[0], faces_with(model, (-1, 0, 0), at=0.026 - 0.002)[0]
    floors = faces_with(model, (0, 0, 1), at=0.004)
    matrix = ROTATIONS[turn] if turn else np.eye(3)
    if turn:
        mesh, model = turned(mesh, model, matrix)
    gaps = find_gaps(model, mesh)
    assert len(floors) == 2 and sorted(gaps) == sorted((left, middle_left, middle_right, right, *floors))  # the outer faces, tips and ends stay open
    for i, j in ((left, middle_left), (middle_left, left), (middle_right, right), (right, middle_right)):
        assert (gaps[i].wall, gaps[i].across) == (i, j)
        assert gaps[i].width == pytest.approx(spacing, rel=1e-12)  # measured 5.6e-16
        assert np.array(gaps[i].closed) == pytest.approx((matrix @ (0.0, 0.0, 1.0))[None, :], abs=1e-12)  # the base closes them below
        assert gaps[i].view_factor == pytest.approx(corr.view_factor_fin_channel(spacing, 0.02, 0.05), rel=1e-6)
    assert {frozenset((gaps[i].wall, gaps[i].across)) for i in floors} == {frozenset((left, middle_left)), frozenset((middle_right, right))}


@pytest.mark.parametrize("turn", [None, "73 deg about a skew axis"])
@pytest.mark.parametrize("fin_height, wall_in_a_gap", [(0.012, False), (0.018, True)])
def test_a_fin_that_faces_a_wall_partly(turn, fin_height, wall_in_a_gap):
    """A low fin in front of a wall of 30 mm: the wall covers the fin, so the fin lies in a gap. The fin covers 40 % or
    60 % of the wall: with less than half the wall stays an open face."""
    spacing, base, wall_height = 0.005, 0.004, 0.03
    body = np.zeros((3, 2, 3), dtype=int)
    body[:, :, 0], body[0, :, 1], body[2, :, 1:] = 1, 1, 1
    mesh, model = block_part([0.0, 0.002, 0.002 + spacing, 0.004 + spacing], [0.0, 0.02, 0.04], [0.0, base, base + fin_height, base + wall_height], body)
    fin, wall = faces_with(model, (1, 0, 0), at=0.002)[0], faces_with(model, (-1, 0, 0), at=0.002 + spacing)[0]
    floor = faces_with(model, (0, 0, 1), at=base)[0]
    if turn:
        mesh, model = turned(mesh, model, ROTATIONS[turn])
    gaps = find_gaps(model, mesh)
    assert sorted(gaps) == sorted((fin, floor, wall) if wall_in_a_gap else (fin, floor))
    for i in gaps:
        assert gaps[i].width == pytest.approx(spacing, rel=1e-12) and len(gaps[i].closed) == 1
    assert (gaps[fin].wall, gaps[fin].across) == (fin, wall) and gaps[floor].wall in (fin, wall)


def test_a_window_in_a_wall_is_seen_on_the_mesh_and_not_in_a_bounding_box():
    """A plate stands in front of the window of a frame and is just as large: nothing faces it. Only the mesh shows that."""
    body = np.zeros((3, 3, 3), dtype=int)
    body[0], body[0, 1, 1], body[2, 1, 1] = 1, 0, 2
    grid = np.linspace(0, 0.03, 4)
    mesh, model = block_part([0.0, 0.002, 0.006, 0.008], grid, grid, body)
    plate, frame = faces_with(model, (-1, 0, 0), at=0.006)[0], faces_with(model, (1, 0, 0), at=0.002)[0]
    assert plate in find_gaps(model)  # the bounding box of the frame has no window
    for matrix in (np.eye(3), ROTATIONS["73 deg about a skew axis"]):
        gaps = find_gaps(*reversed(turned(mesh, model, matrix)))
        assert plate not in gaps and frame not in gaps
    body[2] = 2  # now the plate is as large as the frame: eight ninths of it face the frame, and it covers the frame
    mesh, model = block_part([0.0, 0.002, 0.006, 0.008], grid, grid, body)
    plate, frame = faces_with(model, (-1, 0, 0), at=0.006)[0], faces_with(model, (1, 0, 0), at=0.002)[0]
    gaps = find_gaps(*reversed(turned(mesh, model, ROTATIONS["two turns"])))
    assert (gaps[plate].across, gaps[frame].across) == (frame, plate) and gaps[plate].width == pytest.approx(0.004, rel=1e-12)


def test_a_side_covered_by_exactly_half_is_closed_wherever_the_part_lies():
    """The step covers half of the bottom of the upper slot. Whether that counts must not hang on the last digit of a
    coordinate: with a plain comparison of the two areas, 140 of 200 shifted copies of this part came out closed and
    60 open."""
    mesh, model = stepped_slot()
    walls = faces_with(model, (-1, 0, 0), at=0.03) + faces_with(model, (1, 0, 0), at=0.01)
    step = faces_with(model, (0, 0, 1), at=0.02)[0]
    rng = np.random.default_rng(1)
    for _ in range(40):
        shift = rng.uniform(-1.0, 1.0, 3)
        moved_mesh, moved = reshaped(mesh, model, lambda x, shift=shift: x + shift)
        for gaps in (find_gaps(moved), find_gaps(moved, moved_mesh)):
            assert all(gaps[i].closed == ((0.0, 0.0, 1.0),) for i in walls) and gaps[step].wall in walls


# ------------------------------------------------------------------ walls that lean
def fins_with_draft(angle, *, width=0.022, height=0.05, thickness=0.004, base=0.005):
    """Two fins whose facing walls lean away from each other by ``angle`` degrees in all: the gap is ``width`` at the
    base and widens upward. Returns the part and the two walls."""
    mesh, model = plate_fin_part(width=width + 2 * thickness, length=0.08, height=height, thickness=thickness, count=2, base=base, up=2, along=2)
    walls = faces_with(model, (1, 0, 0), at=thickness)[0], faces_with(model, (-1, 0, 0), at=thickness + width)[0]
    middle, slope = thickness + width / 2, math.tan(math.radians(angle / 2)) / (width / 2)

    def lean(x):
        out = x.copy()
        out[:, 0] = middle + (x[:, 0] - middle) * (1.0 + slope * np.maximum(x[:, 2] - base, 0.0))
        return out

    return (*reshaped(mesh, model, lean), walls)


def mean_gap(angle, width, height):
    """Looking square at a wall that leans by half of ``angle``: the mean distance to the other wall over the part of
    the wall that the other one covers, and the share by which the distance varies about it.

    The walls are x = -(w/2 + z tan a) and x = +(w/2 + z tan a). A line square to the first one, from the point at
    the slant length s, meets the second after (w + 2 s sin a) cos a / cos 2a. The second wall covers the first from
    its foot up to s1 = H cos 2a / cos a - w sin a.
    """
    a = math.radians(angle / 2)
    covered = height * math.cos(2 * a) / math.cos(a) - width * math.sin(a)
    return (width + covered * math.sin(a)) * math.cos(a) / math.cos(2 * a), covered * math.sin(a) / (width + covered * math.sin(a))


@pytest.mark.parametrize("angle", [0.0, 2.0, 6.0, 9.9])
def test_walls_that_lean_within_the_limit_make_a_channel_of_their_mean_distance(angle):
    assert angle < MAX_LEAN_DEG
    mesh, model, walls = fins_with_draft(angle)
    gaps = find_gaps(model, mesh)
    width, variation = mean_gap(angle, 0.022, 0.05)
    assert sorted(gaps) == sorted((*walls, faces_with(model, (0, 0, 1), at=0.005)[0])) and not gaps.left_open
    for i, j in (walls, walls[::-1]):
        assert (gaps[i].wall, gaps[i].across) == (i, j) and len(gaps[i].closed) == 1  # the base still closes the gap below
        assert gaps[i].width == pytest.approx(width, rel=1e-12)  # 22.0, 22.9, 24.6 and 26.4 mm; measured 2.2e-16
        assert gaps[i].variation == pytest.approx(variation, abs=1e-12)  # 0, 3.8, 10.4 and 15.7 %; measured 1.1e-16
        assert gaps[i].lean == pytest.approx(angle, abs=1e-9)  # degrees; measured 2.0e-15


@pytest.mark.parametrize("angle", [10.1, 20.0, 29.0])
def test_walls_that_lean_beyond_the_limit_stay_open_faces_and_the_result_says_so(angle):
    assert MAX_LEAN_DEG < angle < gaps_module.FACING_LIMIT_DEG
    mesh, model, walls = fins_with_draft(angle)
    gaps = find_gaps(model, mesh)
    assert gaps == {}
    assert sorted((pair.face, pair.across, pair.reason) for pair in gaps.left_open) == sorted(((walls[0], walls[1], "angle"), (walls[1], walls[0], "angle")))
    assert all(pair.angle == pytest.approx(angle, abs=1e-9) for pair in gaps.left_open)
    cooled = conditions_for_faces(model, list(walls), Environment(), surface_temperature_guess=330.0, mesh=mesh)
    said = [a.text for a in cooled.general_assumptions if "lean" in a.text]
    assert said == [f"Faces {min(walls)} and {max(walls)} face each other, but lean more than 10 deg from parallel (up to {angle:.0f} deg): "
                    "they are not taken as the walls of a channel and are cooled as open faces, which is too much cooling if the gap "
                    "between them is narrow."]
    assert all("channel" not in c.name for film in cooled.films.values() for c in film.correlations)


def test_walls_too_far_from_parallel_to_face_each_other_are_not_named():
    mesh, model, _ = fins_with_draft(31.0)
    gaps = find_gaps(model, mesh)
    assert gaps == {} and gaps.left_open == []


@pytest.mark.parametrize("width, channel", [(0.0036, True), (0.0033, False)])
def test_a_gap_whose_width_varies_by_more_than_half_of_its_mean_stays_open(width, channel):
    """Walls at 8 degrees to each other, 50 mm high. Starting 3.6 mm apart the distance varies by 49 % about its mean,
    starting 3.3 mm apart by 51 %."""
    mesh, model, walls = fins_with_draft(8.0, width=width)
    gaps = find_gaps(model, mesh)
    mean, variation = mean_gap(8.0, width, 0.05)
    assert (variation <= MAX_GAP_VARIATION) == channel and abs(variation - MAX_GAP_VARIATION) < 0.015
    if channel:
        assert gaps[walls[0]].width == pytest.approx(mean, rel=1e-12) and gaps[walls[0]].variation == pytest.approx(variation, abs=1e-12)
        return
    assert gaps == {} and sorted((pair.face, pair.reason) for pair in gaps.left_open) == [(min(walls), "width"), (max(walls), "width")]
    assert gaps.left_open[0].variation == pytest.approx(variation, abs=1e-12)
    said = [a.text for a in conditions_for_faces(model, list(walls), Environment(), surface_temperature_guess=330.0, mesh=mesh).general_assumptions]
    assert any("so that the distance between them varies by more than 50 % about its mean" in text for text in said)


@pytest.mark.parametrize("angle", [10.0, 25.0])
def test_fins_that_lean_together_keep_parallel_walls(angle):
    """Both fins lean the same way, as on a skewed extrusion: the walls stay parallel, the gap is the distance square
    to them, and the base still closes it."""
    width, thickness, base = 0.022, 0.004, 0.005
    mesh, model = plate_fin_part(width=width + 2 * thickness, length=0.08, height=0.05, thickness=thickness, count=2, base=base, up=2, along=2)
    walls = faces_with(model, (1, 0, 0), at=thickness)[0], faces_with(model, (-1, 0, 0), at=thickness + width)[0]
    slope = math.tan(math.radians(angle))
    mesh, model = reshaped(mesh, model, lambda x: np.column_stack((x[:, 0] + slope * np.maximum(x[:, 2] - base, 0.0), x[:, 1:])))
    gaps = find_gaps(model, mesh)
    assert sorted(gaps) == sorted((*walls, faces_with(model, (0, 0, 1), at=base)[0]))
    for i in walls:
        assert gaps[i].width == pytest.approx(width * math.cos(math.radians(angle)), rel=1e-12)  # measured 3.3e-16
        assert gaps[i].lean == 0.0 and gaps[i].variation == 0.0 and len(gaps[i].closed) == 1


def test_the_film_in_a_leaning_gap_is_that_of_its_mean_width_with_a_larger_uncertainty():
    mesh, model, walls = fins_with_draft(6.0)
    width, variation = mean_gap(6.0, 0.022, 0.05)
    cooled = conditions_for_faces(model, [f.id for f in model.faces], Environment(velocity=(0.0, 3.0, 0.0)), surface_temperature_guess=330.0, mesh=mesh)
    film = cooled.films[walls[0]]
    assert [c.name for c in film.correlations] == ["parallel-fin channel, Teertstra et al."]
    told = [a.text for a in cooled.assumptions if a.text.startswith(f"Face {walls[0]},")]
    assert len(told) == 1 and f"{1000 * width:.3g} mm from face {walls[1]}, whose walls lean at 6.0 deg to each other" in told[0]
    assert film.uncertainty == pytest.approx(corr.UNCERTAINTY["fin_channel_forced"][0] + variation**2, abs=1e-12)  # 10 % + 1.1 %
    assert "the walls of this gap lean: its width varies by 10 % about the mean, which was used" in film.flags
    said = [a.text for a in cooled.general_assumptions if "lean" in a.text]
    assert len(said) == 1 and "3 of them lie in gaps whose walls lean, by up to 6.0 deg to each other: the mean width of such a gap was used" in said[0]
    mesh, model, walls = fins_with_draft(0.0)
    upright = conditions_for_faces(model, [walls[0]], Environment(velocity=(0.0, 3.0, 0.0)), surface_temperature_guess=330.0, mesh=mesh)
    assert not any("lean" in flag for flag in upright.films[walls[0]].flags)
    assert upright.films[walls[0]].uncertainty == corr.UNCERTAINTY["fin_channel_forced"][0]


@pytest.mark.parametrize("air, height", [("still", 0.03), ("still", 0.15), ("1 m/s", 0.03), ("10 m/s", 0.03)])
def test_the_mean_width_of_a_leaning_gap_is_off_by_less_than_the_uncertainty_added_for_it(air, height):
    """Cut a gap whose width varies evenly by the share v about its mean into strips, each cooled as a gap of its own
    width. The mean of the strips differs from the value at the mean width by at most v^2, which the model adds to the
    uncertainty. In a narrow gap in still air the film coefficient goes with the cube of the width, and the mean of
    the cube over an even spread is (1 + v^2) times the cube of the mean: that is where the bound is met."""
    environment = Environment() if air == "still" else Environment(velocity=(0.0, float(air.split()[0]), 0.0))

    def film(width):
        wall = Surface(normal=(1, 0, 0), area=height * 0.1, perimeter=2 * (height + 0.1), height=height, flow_length=0.1, gap=width)
        return film_coefficient(wall, environment, surface_temperature=330.0).coefficient

    for share in (0.1, 0.3, MAX_GAP_VARIATION):
        off = []
        for mean in np.geomspace(0.0005, 0.02, 25):
            widths = mean * (1.0 + share * np.linspace(-1.0, 1.0, 101))
            off.append(np.trapezoid([film(w) for w in widths], widths) / (widths[-1] - widths[0]) / film(mean) - 1.0)
        # measured at v = 0.5: still air -16 % to +25.0 % (30 mm high) and -13 % to +25.0 % (150 mm); 1 m/s -5.1 % to +0.8 %; 10 m/s -5.6 % to +0.9 %
        assert max(np.abs(off)) <= share**2 * (1.0 + 1e-3)
        if air == "still":
            # the cube law of the narrow gap; measured 2.0e-4 above v^2, which is the error of the trapezoid rule with 101 strips
            assert max(off) == pytest.approx(share**2, rel=2e-3)


# ------------------------------------------------------------------ what is left open, and said
def test_without_the_mesh_faces_askew_to_the_axes_stay_open_and_the_result_says_so():
    mesh, model = plate_fin_part(**FINS)
    walls = [i for i in find_gaps(model) if find_gaps(model)[i].wall == i]
    mesh, model = turned(mesh, model, ROTATIONS["73 deg about a skew axis"])
    ids = [f.id for f in model.faces]
    blind = find_gaps(model)
    assert blind == {} and sorted(blind.unknown) == ids
    environment = turned_air(Environment, ROTATIONS["73 deg about a skew axis"])
    without = conditions_for_faces(model, ids, environment, surface_temperature_guess=330.0)
    assert [a.text for a in without.general_assumptions if "square" in a.text] == [
        f"{len(ids)} flat faces are not square to the coordinate axes, and without the mesh of the part their shape is not known: "
        "no gaps were looked for at them, and they are cooled as open faces, which is too much cooling for fins."]
    assert any("bounding boxes" in a.text for a in without.general_assumptions)
    with_mesh = conditions_for_faces(model, ids, environment, surface_temperature_guess=330.0, mesh=mesh)
    said = [a.text for a in with_mesh.general_assumptions]
    assert not any("not square" in text or "bounding boxes" in text for text in said)
    assert "The lengths of flat faces are measured on the mesh, across the whole face in the direction that counts; cut-outs are ignored. " \
           "Their perimeters are those of the smallest rectangle around each face." in said
    assert "12 flat faces that face each other across a gap are treated as channels." in said
    # as open faces the walls of these 10 mm channels are given 3 % more cooling in still air than in their gaps (measured 1.031)
    assert all(without.films[i].coefficient > 1.02 * with_mesh.films[i].coefficient for i in walls)
    # and with the wind along the fins the mesh brings the channel formula in place of that of a plate in the open
    windy = turned_air(Environment, ROTATIONS["73 deg about a skew axis"], velocity=(0.0, 3.0, 0.0))
    without = conditions_for_faces(model, walls, windy, surface_temperature_guess=330.0)
    with_mesh = conditions_for_faces(model, walls, windy, surface_temperature_guess=330.0, mesh=mesh)
    assert all("channel" not in c.name for film in without.films.values() for c in film.correlations)
    assert all([c.name for c in film.correlations] == ["parallel-fin channel, Teertstra et al."] for film in with_mesh.films.values())


def test_gaps_at_curved_faces_are_not_looked_for_and_the_result_says_so():
    faces = [*box_model(0.05, 0.05, 0.01).faces, cylinder_face(7, 0.003, 0.02), cylinder_face(8, 0.003, 0.02)]
    cooled = conditions_for_faces(model_of(faces), [1, 2, 7, 8], Environment(), surface_temperature_guess=330.0)
    assert [a.text for a in cooled.general_assumptions if "curved" in a.text] == [
        "Gaps are looked for between flat faces only: the 2 curved faces are cooled as if alone in open air, which is too much cooling "
        "where they stand close together (pins, round fins, curved walls)."]


# ------------------------------------------------------------------ cost
def pin_field(n):
    """n by n square pins of 2 mm on a base, 2 mm apart: 5 n^2 + 6 flat faces."""
    grid = np.arange(2 * n) * 0.002
    body = np.zeros((2 * n - 1, 2 * n - 1, 3), dtype=int)
    body[:, :, 0] = 1
    body[::2, ::2, 1:] = 1
    return block_part(grid, grid, [0.0, 0.002, 0.006, 0.01], body)


def test_the_search_does_not_go_through_every_pair_of_faces():
    """The largest part of these tests: 900 pins, 4386 faces, 28 796 triangles on the surface.

    The pairs of faces that are laid over each other grow with the number of faces. The faces a question is put to,
    after they have been sorted by where they lie, are those in line with a face: here the pins of a few rows, so
    their number for one face grows with the pins in a row and not with the pins of the part.
    """
    counts = {}
    for n in (15, 30):
        mesh, model = pin_field(n)
        seen = {"pairs": 0, "asked": 0}
        shared, facing = gaps_module._Search.shared, gaps_module._Search.beside

        def count_shared(self, i, j, shared=shared, seen=seen):
            seen["pairs"] += 1
            return shared(self, i, j)

        def count_beside(self, name, some, i, facing=facing, seen=seen):
            out = facing(self, name, some, i)
            seen["asked"] += out.size
            return out

        gaps_module._Search.shared, gaps_module._Search.beside = count_shared, count_beside
        try:
            start = time.perf_counter()
            gaps = find_gaps(model, mesh)
            seconds = time.perf_counter() - start
        finally:
            gaps_module._Search.shared, gaps_module._Search.beside = shared, facing
        # every pin wall that faces another pin, and the base between them: the mesh shows the holes that the pins make in it
        assert len(gaps) == 4 * n * (n - 1) + 1
        counts[n] = len(model.faces), seen["pairs"], seen["asked"], seconds
    faces, pairs, asked, seconds = counts[30]
    assert faces == 4386 and counts[15][0] == 1071
    assert pairs <= faces and counts[15][1] <= counts[15][0]  # measured 3480 pairs for 4386 faces, 840 for 1071: 0.8 a face
    # measured 112 a face for 4386 faces (3.7 times the 30 pins of a row) and 52 a face for 1071 (3.5 times 15); every
    # face that looks the other way would be 870 and 210 a face
    assert asked <= 5 * 30 * faces and counts[15][2] <= 5 * 15 * counts[15][0]
    # measured 5.0 to 5.9 s on a shared machine (1.1 to 1.4 ms a face; 1.0 to 1.2 s for the 1071 faces); the limit only
    # catches a search that has gone back to asking every face about every other
    assert seconds < 60.0
