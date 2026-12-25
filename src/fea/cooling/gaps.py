"""Gaps between parallel faces of a CAD model: fin channels, slots and walls that face each other.

A face in a narrow gap is cooled less than one in open air, and it mostly sees its neighbour instead of the
surroundings. This module finds such gaps from the face list alone (normals and bounding boxes), so it only
considers flat faces that are square to the coordinate axes within ``AXIS_TOLERANCE_DEG``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from fea.cooling.correlations import box_opening_view_factor
from fea.core.geometry import GeometryModel

#: Faces within this angle of a coordinate plane take part; bounding boxes say little about others.
AXIS_TOLERANCE_DEG = 5.0
#: A face lies in a gap when one facing face covers at least this share of it.
MIN_OVERLAP = 0.5
#: A side of a gap counts as closed when faces cover at least this share of it.
MIN_CLOSED = 0.5
#: A closing face may stand off from the end of the walls by this share of the gap (room for a fillet).
CLOSING_TOLERANCE = 0.25


@dataclass(frozen=True)
class Gap:
    """The gap a face lies in. For the floor of a fin channel ``wall`` is one of the two fins."""

    width: float  # m, between the walls
    wall: int  # face id of a wall; the face itself unless it is a floor
    across: int  # face id of the wall opposite ``wall``
    closed: tuple[tuple[float, float, float], ...]  # outward normals of the faces that close its sides
    view_factor: float  # share of the walls' view that leaves through the open sides
    #: Walls that give off heat. ``find_gaps`` sees shapes only and says 2; whoever knows that one wall gets no heat sets 1.
    heated_walls: Literal[1, 2] = 2


def find_gaps(model: GeometryModel) -> dict[int, Gap]:
    """The gap each face lies in, by face id. Faces in open air are left out."""
    limit = math.cos(math.radians(AXIS_TOLERANCE_DEG))
    planes = [f for f in model.faces if f.normal is not None and f.area > 0.0 and max(map(abs, f.normal)) >= limit]
    if len(planes) < 2:
        return {}
    ids = [f.id for f in planes]
    normal = np.array([f.normal for f in planes])
    axis = np.argmax(np.abs(normal), axis=1)
    rows = np.arange(len(planes))
    sign = np.sign(normal[rows, axis])
    position = np.array([f.centroid for f in planes])[rows, axis]
    box = np.array([f.bbox for f in planes])
    low, high = box[:, :3], box[:, 3:]
    tolerance = 1e-6 * float(np.linalg.norm(high.max(axis=0) - low.min(axis=0)))

    def overlap(lo: np.ndarray, hi: np.ndarray, across: int) -> np.ndarray:
        """Area each face shares with the rectangle lo..hi, looking along the axis ``across``."""
        shared = np.clip(np.minimum(high, hi) - np.maximum(low, lo), 0.0, None)
        return np.prod(np.delete(shared, across, axis=1), axis=1)

    gaps: dict[int, Gap] = {}
    floors: dict[int, dict[frozenset[int], tuple[float, Gap]]] = defaultdict(dict)
    for i in rows:
        a = int(axis[i])
        shared = overlap(low[i], high[i], a)
        distance = (position - position[i]) * sign[i]
        facing = (axis == a) & (sign == -sign[i]) & (distance > tolerance) & (shared >= MIN_OVERLAP * shared[i]) & (shared > 0.0)
        if not facing.any():
            continue
        j = int(np.flatnonzero(facing)[np.argmin(distance[facing])])
        width = float(distance[j])
        lo, hi = np.maximum(low[i], low[j]), np.minimum(high[i], high[j])
        lo[a], hi[a] = sorted((position[i], position[j]))
        size = hi - lo
        closed: list[tuple[float, float, float]] = []
        open_sides: list[tuple[int, int]] = []
        touching: list[tuple[int, float]] = []
        for b in (k for k in range(3) if k != a):
            for end, edge in enumerate((lo[b], hi[b])):
                inward = 1.0 if end == 0 else -1.0
                near = np.abs(position - edge) <= max(tolerance, CLOSING_TOLERANCE * width)
                cover = overlap(lo, hi, b) * ((axis == b) & (sign == inward) & near)
                if cover.sum() >= MIN_CLOSED * float(np.prod(np.delete(size, b))):
                    closed.append(tuple(inward if k == b else 0.0 for k in range(3)))
                    touching += [(int(f), float(cover[f])) for f in np.flatnonzero(cover)]
                else:
                    open_sides.append((b, end))
        gap = Gap(width, ids[i], ids[j], tuple(closed), box_opening_view_factor(tuple(float(x) for x in size), open_sides))
        gaps[ids[i]] = gap
        for f, area in touching:
            floors[f].setdefault(frozenset((ids[i], ids[j])), (area, gap))
    for f, found in floors.items():
        own = float(np.prod(np.delete(high[f] - low[f], axis[f])))
        _, gap = max(found.values(), key=lambda item: item[0])
        mine = gaps.get(ids[f])
        if sum(area for area, _ in found.values()) >= MIN_OVERLAP * own and (mine is None or mine.width > gap.width):
            gaps[ids[f]] = gap
    return gaps


def rows_across(model: GeometryModel, gaps: Mapping[int, Gap], axis: int) -> dict[int, tuple[float, float]]:
    """Open faces that lie in a row with gaps between them along ``axis``, such as the tips of fins: face id -> (start, end) of its row, m.

    Air that blows along ``axis`` passes over the openings of these gaps from one face to the next. A gap wider than its walls
    are long is open air and ends the row.
    """
    known = {f.id: f for f in model.faces}
    planes = [f for f in model.faces if f.normal is not None and f.area > 0.0 and f.id not in gaps]
    walls = [(known[i], known[g.across], g) for i, g in gaps.items()
             if g.wall == i and int(np.argmax(np.abs(known[i].normal))) == axis and known[i].normal[axis] > 0.0]
    if not planes or not walls:
        return {}
    normal = np.array([f.normal for f in planes])
    box = np.array([f.bbox for f in planes])
    low, high = box[:, :3], box[:, 3:]
    row = {k: (float(low[k, axis]), float(high[k, axis])) for k in range(len(planes))}
    member = {k: {k} for k in row}  # the faces of each face's row, shared by all of them
    joined: set[int] = set()
    for wall, across, gap in walls:
        a, b = np.array(wall.bbox), np.array(across.bbox)
        lo, hi = np.maximum(a[:3], b[:3]), np.minimum(a[3:], b[3:])
        start, end = wall.centroid[axis], across.centroid[axis]
        near = CLOSING_TOLERANCE * gap.width  # room for a rounded edge, as for the sides of a gap
        others = [k for k in range(3) if k != axis]
        if gap.width >= max(float(hi[k] - lo[k]) for k in others):
            continue
        for c, e in (others, others[::-1]):  # the gap opens along c; the faces beside it run along e
            shared = np.minimum(high[:, e], hi[e]) - np.maximum(low[:, e], lo[e])
            along = shared >= MIN_OVERLAP * np.minimum(high[:, e] - low[:, e], hi[e] - lo[e])
            for sign, edge in ((-1.0, lo[c]), (1.0, hi[c])):
                level = along & (normal[:, c] * sign > 0.99) & (np.abs(0.5 * (low[:, c] + high[:, c]) - edge) <= near)
                before = np.flatnonzero(level & (np.abs(high[:, axis] - start) <= near))
                after = np.flatnonzero(level & (np.abs(low[:, axis] - end) <= near))
                if not (before.size and after.size):
                    continue
                together = set().union(*(member[int(k)] for k in (*before, *after)))
                joined |= together
                extent = (min(row[k][0] for k in together), max(row[k][1] for k in together))
                for k in together:
                    member[k], row[k] = together, extent
    return {planes[k].id: row[k] for k in joined}
