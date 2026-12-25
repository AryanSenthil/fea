"""Gaps between flat faces that face each other: fin channels, slots and walls, whatever their direction in space.

A face in a narrow gap is cooled less than one in open air, and it mostly sees its neighbour instead of the
surroundings. Two flat faces are the walls of a gap when

* they face each other and are parallel within ``MAX_LEAN_DEG`` (fins with draft lean by a few degrees),
* the far one covers at least ``MIN_OVERLAP`` of the near one, looking square at the near one, and no nearer flat
  face does (that is what "nothing between them" means here),
* the distance between them, over the part they share, stays within ``MAX_GAP_VARIATION`` of its mean. That mean is
  the width of the gap.

The shape of a face is taken from the surface mesh: the border of its triangles, in the face's own plane. Nothing
refers to the coordinate axes, so a part may be turned any way in the CAD model. Without a mesh only the face list
is known (normals and bounding boxes), and a bounding box describes a face only when the face is square to the
coordinate axes within ``AXIS_TOLERANCE_DEG``: other flat faces are then left in open air and listed in the answer.

Not built: gaps at curved faces (between pins, between round walls), and a body with curved or steeply tilted faces
that stands between two walls. Curved faces take no part, and are cooled as open faces.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from fea.cooling.correlations import box_opening_view_factor
from fea.core.geometry import FaceInfo, GeometryModel
from fea.core.mesh import Mesh

#: Without a mesh, faces within this angle of a coordinate plane take part; bounding boxes say little about others.
AXIS_TOLERANCE_DEG = 5.0
#: A face lies in a gap when one facing face covers at least this share of it.
MIN_OVERLAP = 0.5
#: A side of a gap counts as closed when faces cover at least this share of it.
MIN_CLOSED = 0.5
#: A closing face may stand off from the end of the walls by this share of the gap (room for a fillet).
CLOSING_TOLERANCE = 0.25
#: Two faces are the walls of a channel when they are parallel within this angle. Draft makes cast and moulded fins
#: lean by 1 to 3 degrees a side, so by up to about 6 degrees to each other; the limit leaves room above that.
MAX_LEAN_DEG = 10.0
#: ... and when the distance between them, over the part they share, stays within this share of its mean. Where the
#: width varies by the share v about its mean, the film coefficient of the mean width differs from the mean of the
#: film coefficients of all the widths by up to v^2: 25 % at this limit. The model adds that to the uncertainty.
MAX_GAP_VARIATION = 0.5
#: Faces that face each other at more than ``MAX_LEAN_DEG`` and up to this angle are named in the answer as left
#: open. Beyond it two faces do not face each other at all (a chamfer, the sides of a wide V). A face also closes
#: a side of a gap only when it looks into the gap within this angle of square to that side (the floor under fins
#: that lean).
FACING_LIMIT_DEG = 30.0
#: Round-off allowed where areas and distances are compared, relative: a face covered by exactly half counts as
#: covered by half wherever the part lies and however it is turned.
ROUND_OFF = 1e-9

_COS_FACING = math.cos(math.radians(FACING_LIMIT_DEG))
#: Two faces are parallel, not leaning, when the cosine of the angle between them differs from 1 by less than this.
_PARALLEL = 1e-12
#: Directions tried for the smallest rectangle around a face whose border is a long curve.
_MAX_DIRECTIONS = 256
#: Faces count as one set of parallel faces when their normals agree to 6 decimals; a cosine taken with the
#: direction of the set instead of the face's own is off by less than this.
_SET_SLACK = 1e-5
#: Sets of faces up to this size are gone through one by one; larger ones are first cut down by where the faces lie.
_FEW = 32
#: Sizes, each twice the one before, that the faces of a set are sorted into to find the ones near a place.
_SIZES = 6
#: Pairs of border pieces looked at in one go where two outlines are laid over each other.
_MAX_PAIRS = 2_000_000
_NONE = np.zeros(0, dtype=np.int64)


@dataclass(frozen=True)
class Gap:
    """The gap a face lies in. For the floor of a fin channel ``wall`` is one of the two fins."""

    width: float  # m, between the walls: the mean over the part they share
    wall: int  # face id of a wall; the face itself unless it is a floor
    across: int  # face id of the wall opposite ``wall``
    closed: tuple[tuple[float, float, float], ...]  # outward normals of the faces that close its sides
    view_factor: float  # share of the walls' view that leaves through the open sides
    lean: float = 0.0  # degrees between the two walls; 0 = parallel
    variation: float = 0.0  # largest departure of the distance between the walls from ``width``, as a share of it
    #: Walls that give off heat. ``find_gaps`` sees shapes only and says 2; whoever knows that one wall gets no heat sets 1.
    heated_walls: Literal[1, 2] = 2


@dataclass(frozen=True)
class LeftOpen:
    """Two faces that face each other and are cooled as open faces all the same, and why."""

    face: int
    across: int  # the nearest face it faces
    angle: float  # degrees between the two
    variation: float  # largest departure of the distance between them from its mean, as a share of the mean
    reason: Literal["angle", "width"]  # beyond ``MAX_LEAN_DEG``, or beyond ``MAX_GAP_VARIATION``


def _along(points: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Points (..., 3) as coordinates along the rows of ``axes``: (..., len(axes)). One product, however many points."""
    return (points.reshape(-1, 3) @ axes.T).reshape(*points.shape[:-1], len(axes))


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Cross product of two vectors (``numpy.cross`` is slow for one pair)."""
    return np.array([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])


@dataclass(frozen=True, eq=False)
class Outline:
    """A flat face in its own plane: its border, the smallest rectangle around it, and a sphere that holds it."""

    normal: np.ndarray  # (3,) unit, out of the body
    origin: np.ndarray  # (3,) a point of the face
    axes: np.ndarray  # (2, 3) unit vectors in the plane, along the sides of the smallest rectangle around the face
    border: np.ndarray  # (m, 2, 3) start and end of each straight piece of the border, holes included
    corners: np.ndarray  # (h, 3) corners of the convex hull
    area: float  # m^2
    centre: np.ndarray  # (3,) middle of the face
    measured: bool  # True: taken from the mesh. False: the bounding box of a face square to the axes

    @cached_property
    def position(self) -> float:
        """Where the plane lies along its normal, m."""
        return float(self.origin @ self.normal)

    @cached_property
    def _sides(self) -> tuple[np.ndarray, np.ndarray]:
        along = self.corners @ self.axes.T
        return along.min(axis=0), along.max(axis=0)

    @property
    def low(self) -> np.ndarray:
        """Lower corner of the rectangle around the face, as coordinates along ``axes`` (``x @ axis``), m."""
        return self._sides[0]

    @property
    def high(self) -> np.ndarray:
        return self._sides[1]

    @cached_property
    def rectangle(self) -> np.ndarray:
        """The four corners of the smallest rectangle around the face, (4, 3)."""
        (u0, v0), (u1, v1) = self.low.tolist(), self.high.tolist()
        return self.position * self.normal + np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)]) @ self.axes

    @cached_property
    def radius(self) -> float:
        """Of the sphere about ``centre`` that holds the face, m."""
        away = self.corners - self.centre
        return math.sqrt(float(np.einsum("ij,ij->i", away, away).max()))

    @cached_property
    def fills(self) -> bool:
        """Whether the face is the whole rectangle around it."""
        return self.area >= float(np.prod(self.high - self.low)) * (1.0 - ROUND_OFF)

    @cached_property
    def flat(self) -> np.ndarray:
        """The border along ``axes``: (m, 2, 2)."""
        return _along(self.border, self.axes)

    def extent(self, direction: np.ndarray) -> float:
        """Length of the face along a direction, m: between the two lines square to it that the face just fits in."""
        along = self.corners @ direction
        return float(along.max() - along.min())


class Gaps(dict[int, Gap]):
    """The answer of ``find_gaps``: the gap by face id, with what the search knew and what it left open."""

    def __init__(self, outlines: Mapping[int, Outline] | None = None, unknown: Sequence[int] = ()) -> None:
        super().__init__()
        self.outlines: dict[int, Outline] = dict(outlines or {})  # the flat faces that were searched
        #: Flat faces whose shape is not known (no mesh, and not square to the axes): not searched, so open faces.
        self.unknown: tuple[int, ...] = tuple(unknown)
        self.left_open: list[LeftOpen] = []
        self._rows: dict[tuple[float, ...], dict[int, tuple[float, float]]] = {}
        self._directions: list[np.ndarray] | None = None


# ------------------------------------------------------------------ the shape of a flat face
def overlap_area(a: np.ndarray, b: np.ndarray) -> float:
    """Area that two outlines in one plane share. Each is (m, 2, 2): start and end of the straight pieces of its
    border, holes included, all wound one way round.

    The area of a polygon is the signed sum, over the pieces of its border, of the area between the piece and a base
    line below it. So the area two polygons share is the signed sum, over pairs of pieces, of the area that lies
    under both: the integral of the lower of two straight lines. No crossing point has to be sorted, and borders
    that touch or lie on each other need no special case.
    """
    if len(a) == 0 or len(b) == 0:
        return 0.0
    low_a, high_a = np.minimum(a[:, 0, 0], a[:, 1, 0]), np.maximum(a[:, 0, 0], a[:, 1, 0])
    low_b, high_b = np.minimum(b[:, 0, 0], b[:, 1, 0]), np.maximum(b[:, 0, 0], b[:, 1, 0])
    # a piece that lies wholly to the left or the right of the other outline has nothing under it and that outline
    a = a[(high_a > low_b.min()) & (low_a < high_b.max())]
    b = b[(high_b > low_a.min()) & (low_b < high_a.max())]
    if len(a) == 0 or len(b) == 0:
        return 0.0
    base = min(float(a[:, :, 1].min()), float(b[:, :, 1].min()))
    step = max(1, _MAX_PAIRS // len(b))
    return abs(sum(_under_both(a[k:k + step], b, base) for k in range(0, len(a), step)))


def _under_both(a: np.ndarray, b: np.ndarray, base: float) -> float:
    """Signed sum, over the pairs of one piece of each border, of the area above ``base`` that lies under both."""
    ax, ay, bx, by = a[:, :, 0], a[:, :, 1] - base, b[:, :, 0], b[:, :, 1] - base
    left = np.maximum(np.minimum(ax[:, 0], ax[:, 1])[:, None], np.minimum(bx[:, 0], bx[:, 1])[None, :])
    right = np.minimum(np.maximum(ax[:, 0], ax[:, 1])[:, None], np.maximum(bx[:, 0], bx[:, 1])[None, :])
    i, j = np.nonzero(right > left)
    if i.size == 0:
        return 0.0
    left, span = left[i, j], (right - left)[i, j]

    def heights(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A border piece at the left and the right end of the span."""
        slope = (y[:, 1] - y[:, 0]) / (x[:, 1] - x[:, 0])
        at = y[:, 0] + slope * (left - x[:, 0])
        return at, at + slope * span

    a0, a1 = heights(ax[i], ay[i])
    b0, b1 = heights(bx[j], by[j])
    under = 0.5 * span * (a0 + a1)  # under the first line ...
    over0, over1 = np.maximum(a0 - b0, 0.0), np.maximum(a1 - b1, 0.0)  # ... less where it runs above the second
    crossing = (a0 - b0) * (a1 - b1) < 0.0
    share = np.where(crossing, (a0 - b0) / np.where(crossing, (a0 - b0) - (a1 - b1), 1.0), 1.0)  # of the span before they cross
    under -= 0.5 * span * (over0 * np.where(crossing, share, 1.0) + over1 * np.where(crossing, 1.0 - share, 1.0))
    sign = np.sign(ax[i, 0] - ax[i, 1]) * np.sign(bx[j, 0] - bx[j, 1])
    return float(sign @ under)


def _hull(points: np.ndarray) -> np.ndarray:
    """Indices of the corners of the convex hull of points in a plane, in order round it (Andrew's monotone chain)."""
    order = np.lexsort((points[:, 1], points[:, 0]))
    p = points[order].tolist()
    limit = 1e-12 * float(np.ptp(points, axis=0).max()) ** 2  # a turn smaller than this is no corner

    def chain(indices: range) -> list[int]:
        out: list[int] = []
        for k in indices:
            while len(out) >= 2:
                (x0, y0), (x1, y1), (x2, y2) = p[out[-2]], p[out[-1]], p[k]
                if (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1) > limit:
                    break
                out.pop()
            out.append(k)
        return out

    lower, upper = chain(range(len(p))), chain(range(len(p) - 1, -1, -1))
    return order[np.array(lower[:-1] + upper[:-1])]


def _rectangle_direction(hull: np.ndarray) -> np.ndarray:
    """Direction of one side of the smallest rectangle around a convex polygon. A side of it lies along a side of the polygon."""
    edge = hull[np.arange(1, len(hull) + 1) % len(hull)] - hull
    length = np.hypot(edge[:, 0], edge[:, 1])
    edge = edge[length > 0.0] / length[length > 0.0][:, None]
    if len(edge) > _MAX_DIRECTIONS:
        edge = edge[:: -(-len(edge) // _MAX_DIRECTIONS)]
    one, other = hull @ edge.T, hull @ np.column_stack((-edge[:, 1], edge[:, 0])).T
    sides = one.max(axis=0) - one.min(axis=0), other.max(axis=0) - other.min(axis=0)
    area = sides[0] * sides[1]
    smallest = np.flatnonzero(area <= area.min() * (1.0 + ROUND_OFF))
    return edge[smallest[np.argmin((sides[0] + sides[1])[smallest])]]  # of equal ones, the one with the shortest border


def _in_order(*axes: np.ndarray) -> np.ndarray:
    """Axes turned to point in the positive sense of the coordinate each is nearest to, in the order of those coordinates.

    It only names the sides of a rectangle. For a face square to the coordinate axes they are x, y, z in that order.
    """
    named = []
    for axis in axes:
        k = int(np.argmax(np.abs(axis)))
        named.append((k, (-axis if axis[k] < 0.0 else axis) + 0.0))
    return np.array([axis for _, axis in sorted(named, key=lambda item: item[0])])


def _straight_pieces(x: np.ndarray, start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Join the pieces of borders that follow each other in one straight line.

    ``start`` and ``end`` are rows of ``x``, the points of the borders (a point belongs to one border). Returns the
    pieces that start where a border turns, as a mask, with the points where each joined piece starts and ends.
    """
    n = len(x)
    pieces = np.arange(start.size)
    leaves, enters = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    leaves[start], enters[end] = pieces, pieces  # the piece that leaves a point, and the one that enters it
    way = x[end] - x[start]
    length = np.sqrt(np.einsum("ij,ij->i", way, way))
    way = way / np.where(length > 0.0, length, 1.0)[:, None]
    before, after = way[enters], way[leaves]
    turn = np.cross(before, after)
    through = ((np.bincount(start, minlength=n) == 1) & (np.bincount(end, minlength=n) == 1)
               & (np.einsum("ij,ij->i", turn, turn) <= ROUND_OFF**2) & (np.einsum("ij,ij->i", before, after) > 0.0))
    kept = ~through[start]
    if not through.any():
        return kept, start, end
    onward = np.arange(n)
    onward[through] = end[leaves[through]]
    for _ in range(int(math.log2(n)) + 2):  # each round doubles the number of points passed through
        onward = onward[onward]
    return kept, start[kept], onward[end[kept]]


def _outline(x: np.ndarray, first: np.ndarray, last: np.ndarray, normal: np.ndarray, area: float, centre: np.ndarray) -> Outline:
    """The outline of a flat face from the straight pieces of its border (rows of ``x``) and what its triangles sum to."""
    turns = np.unique(np.concatenate((first, last)))  # the points where the border changes direction
    p = x[turns]
    k = int(np.argmin(np.abs(normal)))
    a = np.eye(3)[k] - normal[k] * normal
    a /= math.sqrt(float(a @ a))
    b = _cross(normal, a)
    flat = (p - centre) @ np.array([a, b]).T
    hull = _hull(flat)
    d = _rectangle_direction(flat[hull])
    return Outline(normal=normal, origin=p[hull[0]], axes=_in_order(d[0] * a + d[1] * b, d[0] * b - d[1] * a),
                   border=np.stack((x[first], x[last]), axis=1), corners=p[hull], area=area, centre=centre, measured=True)


def _measured(model: GeometryModel, mesh: Mesh) -> dict[int, Outline]:
    """The outline of every flat face that has triangles in the mesh, by face id."""
    flat = np.array([f.id for f in model.faces if f.normal is not None and f.area > 0.0], dtype=np.int64)
    on = np.isin(mesh.tri_face, flat)
    if not on.any():
        return {}
    tris, face = mesh.tris[on, :3].astype(np.int64), mesh.tri_face[on].astype(np.int64)
    x = mesh.nodes[tris]
    twice = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])  # twice the area of a triangle, along its outward normal
    weight, middle, n = np.linalg.norm(twice, axis=1), x.mean(axis=1), int(face.max()) + 1
    summed = np.column_stack([np.bincount(face, weights=twice[:, k], minlength=n) for k in range(3)])
    total = np.bincount(face, weights=weight, minlength=n)
    centre = np.column_stack([np.bincount(face, weights=weight * middle[:, k], minlength=n) for k in range(3)])
    # a side that only one triangle of the face has lies on the border of the face
    start, end, owner = tris.ravel(), tris[:, [1, 2, 0]].ravel(), np.repeat(face, 3)
    low, high = np.minimum(start, end), np.maximum(start, end)
    order = np.lexsort((high, low, owner))
    key = np.column_stack((owner, low, high))[order]
    new = np.ones(order.size, dtype=bool)
    new[1:] = (key[1:] != key[:-1]).any(axis=1)
    group = np.cumsum(new) - 1
    border = order[np.bincount(group)[group] == 1]
    if border.size == 0:
        return {}
    start, end, owner = start[border], end[border], owner[border]  # in the order of the faces
    # a point of a border is a node as it belongs to one face: the borders of all faces are straightened in one go
    nodes = len(mesh.nodes)
    point, where = np.unique(np.concatenate((owner * nodes + start, owner * nodes + end)), return_inverse=True)
    x = mesh.nodes[point % nodes]
    kept, first, last = _straight_pieces(x, where[: start.size], where[start.size:])
    owner = owner[kept]
    faces = np.flatnonzero(np.diff(owner)) + 1
    out: dict[int, Outline] = {}
    for i, a, b in zip(owner[np.concatenate(([0], faces))].tolist() if owner.size else (), np.split(first, faces), np.split(last, faces), strict=False):
        size = float(np.linalg.norm(summed[i]))
        if total[i] > 0.0 and size > 0.0:
            out[i] = _outline(x, a, b, summed[i] / size, 0.5 * float(total[i]), centre[i] / total[i])
    return out


def _boxed(face: FaceInfo) -> Outline | None:
    """The outline of a face square to the coordinate axes, from its bounding box. None for a face that is not."""
    n = np.asarray(face.normal, dtype=np.float64)
    a = int(np.argmax(np.abs(n)))
    if abs(n[a]) < math.cos(math.radians(AXIS_TOLERANCE_DEG)):
        return None
    normal = np.zeros(3)
    normal[a] = math.copysign(1.0, n[a])
    low, high = np.array(face.bbox[:3], dtype=np.float64), np.array(face.bbox[3:], dtype=np.float64)
    low[a] = high[a] = face.centroid[a]
    u, v = (k for k in range(3) if k != a)
    corners = np.array([low, low, high, high])
    corners[1, u], corners[3, u] = high[u], low[u]
    return Outline(normal=normal, origin=0.5 * (low + high), axes=np.eye(3)[[u, v]], border=np.stack((corners, np.roll(corners, -1, axis=0)), axis=1),
                   corners=corners, area=float((high[u] - low[u]) * (high[v] - low[v])), centre=0.5 * (low + high), measured=False)


def outlines(model: GeometryModel, mesh: Mesh | None = None) -> tuple[dict[int, Outline], tuple[int, ...]]:
    """The outline of every flat face whose shape is known, by face id, and the ids of the flat faces whose shape is not.

    With a mesh the shape is that of the face's triangles. A flat face that has none there, and every flat face
    without a mesh, is known only if it is square to the coordinate axes: then it is taken as its bounding box.
    """
    measured = {} if mesh is None else _measured(model, mesh)
    shapes: dict[int, Outline] = {}
    unknown: list[int] = []
    for f in model.faces:
        if f.normal is None or f.area <= 0.0:
            continue
        shape = measured.get(f.id) or _boxed(f)
        if shape is None:
            unknown.append(f.id)
        else:
            shapes[f.id] = shape
    return shapes, tuple(unknown)


def _shapes(model: GeometryModel, gaps: Mapping[int, Gap]) -> dict[int, Outline]:
    """The outlines a set of gaps was found on; those of the bounding boxes for gaps that carry none."""
    known = getattr(gaps, "outlines", None)
    return outlines(model)[0] if known is None else known


# ------------------------------------------------------------------ finding gaps
def _comes_first(a: tuple[float, float, int], b: tuple[float, float, int]) -> bool:
    """Of two faces that face a wall (distance, shared area, number): the nearer; if equally near the one that covers more; then the lower number."""
    if abs(a[0] - b[0]) > ROUND_OFF * max(abs(a[0]), abs(b[0])):
        return a[0] < b[0]
    if abs(a[1] - b[1]) > ROUND_OFF * max(a[1], b[1]):
        return a[1] > b[1]
    return a[2] < b[2]


class _Search:
    """The outlines of a part side by side, for questions about all of them at once.

    A question is first asked of whole sets of parallel faces, then of where the faces of those sets lie, so that
    it does not go through every face of the part: the work grows with the number of faces, not with its square.
    """

    def __init__(self, shapes: Mapping[int, Outline]) -> None:
        self.ids = list(shapes)
        self.shapes = [shapes[i] for i in self.ids]
        self.normal = np.array([s.normal for s in self.shapes])
        self.centre = np.array([s.centre for s in self.shapes])
        self.radius = np.array([s.radius for s in self.shapes])
        self.origin = np.array([s.origin for s in self.shapes])
        self.rectangle = np.array([s.rectangle for s in self.shapes])
        corners = np.concatenate([s.corners for s in self.shapes])
        self.tolerance = 1e-6 * float(np.linalg.norm(corners.max(axis=0) - corners.min(axis=0)))
        self.reach = float(np.abs(corners).max())  # the farthest coordinate: positions are known to round-off times this
        self.directions, group = np.unique(np.round(self.normal, 6) + 0.0, axis=0, return_inverse=True)
        self.group = group.ravel()
        order = np.argsort(self.group, kind="stable")
        self.members = np.split(order, np.cumsum(np.bincount(self.group))[:-1])
        self._sets: dict[bytes, np.ndarray] = {}
        self._beside: dict[tuple[bytes, int], tuple[np.ndarray, list[tuple[cKDTree, np.ndarray, float]]]] = {}
        self._levels: dict[tuple[bytes, bytes], tuple[np.ndarray, np.ndarray]] = {}

    def towards(self, direction: np.ndarray, cosine: float) -> tuple[bytes | None, np.ndarray]:
        """Numbers of the outlines whose normal lies within an angle (given by its cosine) of a direction, in rising
        order; and a name for them when they are whole sets of parallel faces (None otherwise)."""
        along = self.directions @ direction
        whole = along >= cosine + _SET_SLACK
        doubtful = np.flatnonzero((along >= cosine - _SET_SLACK) & ~whole)
        if doubtful.size == 0:
            name = whole.tobytes()
            if name not in self._sets:
                sets = np.flatnonzero(whole)
                self._sets[name] = np.sort(np.concatenate([self.members[g] for g in sets])) if sets.size else _NONE
            return name, self._sets[name]
        some = np.concatenate([self.members[g] for g in doubtful])  # a set at the limit: each of its faces is asked
        some = some[self.normal[some] @ direction >= cosine]
        return None, np.sort(np.concatenate([some, *(self.members[g] for g in np.flatnonzero(whole))]))

    def beside(self, name: bytes, some: np.ndarray, i: int) -> np.ndarray:
        """Of a named set of outlines, those whose middle lies near enough to the line through outline ``i`` along its
        normal for the two to share anything, looking along that normal."""
        key = (name, int(self.group[i]))
        if key not in self._beside:
            d = self.directions[key[1]] / np.linalg.norm(self.directions[key[1]])
            k = int(np.argmin(np.abs(d)))
            u = np.eye(3)[k] - d[k] * d
            u /= np.linalg.norm(u)
            plane = np.array([u, _cross(d, u)])
            at, radius = self.centre[some] @ plane.T, self.radius[some]
            size = np.clip(np.floor(np.log2(radius / radius.max())) + _SIZES, 0, _SIZES).astype(np.int64)
            self._beside[key] = plane, [(cKDTree(at[size == s]), some[size == s], float(radius[size == s].max())) for s in np.unique(size)]
        plane, trees = self._beside[key]
        at, reach = plane @ self.centre[i], self.radius[i] + _SET_SLACK * self.reach
        return np.sort(np.concatenate([members[tree.query_ball_point(at, reach + largest)] for tree, members, largest in trees]))

    def level(self, name: bytes, some: np.ndarray, axis: np.ndarray, edge: float, near: float) -> np.ndarray:
        """Of a named set of outlines, those whose middle lies within ``near`` of ``edge`` along ``axis``."""
        d = np.round(axis, 6) + 0.0
        key = (name, d.tobytes())
        if key not in self._levels:
            at = self.centre[some] @ d
            order = np.argsort(at, kind="stable")
            self._levels[key] = some[order], at[order]
        members, at = self._levels[key]
        reach = near + _SET_SLACK * self.reach
        first, last = np.searchsorted(at, (edge - reach, edge + reach))
        return np.sort(members[first:last])

    def facing(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """The outlines that may face outline ``i``, and for each a distance it cannot be nearer than, nearest first."""
        me = self.shapes[i]
        name, some = self.towards(-me.normal, _COS_FACING)
        if name is not None and some.size > _FEW:
            some = self.beside(name, some, i)
        if some.size == 0:
            return _NONE, np.zeros(0)
        cosine = -(self.normal[some] @ me.normal)
        # from the middle of this face, along its normal, to the plane of the other; over the face it differs by its radius times the slope
        ahead = np.einsum("ij,ij->i", self.origin[some] - me.centre, self.normal[some]) / -cosine
        slack = me.radius * np.sqrt(np.maximum(0.0, 1.0 - cosine * cosine)) / cosine
        seen = _along(self.rectangle[some], me.axes)  # the rectangle around each, looking square at this face
        near = (ahead + slack > self.tolerance) & ((seen.max(axis=1) > me.low) & (seen.min(axis=1) < me.high)).all(axis=1)
        some, least = some[near], (ahead - slack)[near]
        order = np.argsort(least, kind="stable")
        return some[order], least[order]

    def shared(self, i: int, j: int) -> tuple[float, np.ndarray, np.ndarray]:
        """Area of outline ``i`` that ``j`` covers, looking square at ``i``, and the rectangle around both along the axes of ``i``."""
        a, b = self.shapes[i], self.shapes[j]
        seen = b.corners @ a.axes.T
        reach = seen.min(axis=0), seen.max(axis=0)
        low, high = np.maximum(a.low, reach[0]), np.minimum(a.high, reach[1])
        if not (high > low).all():
            return 0.0, low, high
        if a.fills and b.area * abs(float(a.normal @ b.normal)) >= float(np.prod(reach[1] - reach[0])) * (1.0 - ROUND_OFF):
            return float(np.prod(high - low)), low, high  # two rectangles with sides along the same axes
        return overlap_area(a.flat, _along(b.border, a.axes)), low, high

    def distance(self, i: int, j: int, low: np.ndarray, high: np.ndarray) -> tuple[float, float, float, float]:
        """From outline ``i``, square to it, to the plane of ``j`` over the rectangle low..high: the mean, the least and the
        largest distance, and where the far end of the gap lies along the normal of ``i``."""
        a, b = self.shapes[i], self.shapes[j]
        cosine = float(a.normal @ b.normal)
        if cosine <= -1.0 + _PARALLEL:
            far = float(b.origin @ a.normal)
            return far - a.position, far - a.position, far - a.position, far
        at = np.array([(x, y) for x in (low[0], high[0]) for y in (low[1], high[1])]) @ a.axes + a.position * a.normal
        away = (b.origin - at) @ b.normal / cosine
        mean = float(away.mean())
        return mean, float(away.min()), float(away.max()), a.position + mean

    def nearest(self, i: int) -> tuple[int, np.ndarray, np.ndarray, tuple[float, float, float, float]] | None:
        """The nearest outline that faces outline ``i`` and covers enough of it: its number, the rectangle the two
        share along the axes of ``i``, and the distances of ``distance``. None when nothing does."""
        me = self.shapes[i]
        need = MIN_OVERLAP * me.area * (1.0 - ROUND_OFF)
        best, rank = None, (math.inf, 0.0, -1)
        for j, least in zip(*(v.tolist() for v in self.facing(i)), strict=True):
            if least > rank[0] * (1.0 + ROUND_OFF):
                break
            area, low, high = self.shared(i, j)
            if area <= 0.0 or area < need:
                continue
            away = self.distance(i, j, low, high)
            if away[0] > self.tolerance and (best is None or _comes_first((away[0], area, j), rank)):
                best, rank = (j, low, high, away), (away[0], area, j)
        return best

    def cover(self, inward: np.ndarray, axis: np.ndarray, edge: float, near: float, frame: np.ndarray,
              low: np.ndarray, high: np.ndarray) -> list[tuple[int, float]]:
        """The faces that close one side of a gap: (number, area of the side each covers).

        The side lies at ``edge`` along ``axis`` and is the rectangle low..high along the two rows of ``frame``;
        a closing face looks along ``inward`` within ``FACING_LIMIT_DEG`` and lies within ``near`` of the side.
        """
        name, some = self.towards(inward, _COS_FACING)
        if name is not None and some.size > _FEW:
            some = self.level(name, some, axis, edge, near)
        some = some[np.abs(self.centre[some] @ axis - edge) <= near]
        if some.size:
            middle, r = self.centre[some] @ frame.T, self.radius[some][:, None]
            some = some[((middle + r > low) & (middle - r < high)).all(axis=1)]
        out = []
        for k in some.tolist():
            shape = self.shapes[k]
            seen = shape.corners @ frame.T
            reach = seen.min(axis=0), seen.max(axis=0)
            both = np.minimum(reach[1], high) - np.maximum(reach[0], low)
            if not (both > 0.0).all():
                continue
            if shape.area * abs(float(shape.normal @ inward)) >= float(np.prod(reach[1] - reach[0])) * (1.0 - ROUND_OFF):
                area = float(np.prod(both))
            else:
                side = np.array([low, (high[0], low[1]), high, (low[0], high[1])])
                area = overlap_area(_along(shape.border, frame), np.stack((side, side[[1, 2, 3, 0]]), axis=1))
            if area > 0.0:
                out.append((k, area))
        return out

    def sides(self, i: int, low: np.ndarray, high: np.ndarray, width: float, far: float,
              ) -> tuple[list[tuple[float, float, float]], list[tuple[int, int]], list[tuple[int, float]]]:
        """The four sides of the gap in front of outline ``i``: the outward normals of the faces that close a side, the
        sides that are open as (axis 1 or 2, end 0 or 1), and the closing faces with the area each covers."""
        me = self.shapes[i]
        near, size = max(self.tolerance, CLOSING_TOLERANCE * width), high - low
        closed: list[tuple[float, float, float]] = []
        open_sides: list[tuple[int, int]] = []
        touching: list[tuple[int, float]] = []
        for k in (0, 1):
            other = 1 - k
            frame = np.array([me.normal, me.axes[other]])
            for end, edge in enumerate((low[k], high[k])):
                inward = (me.axes[k] if end == 0 else -me.axes[k]) + 0.0
                cover = self.cover(inward, me.axes[k], float(edge), near, frame, np.array([me.position, low[other]]),
                                   np.array([far, high[other]]))
                if sum(area for _, area in cover) >= MIN_CLOSED * width * float(size[other]) * (1.0 - ROUND_OFF):
                    closed.append(tuple(inward.tolist()))
                    touching += cover
                else:
                    open_sides.append((k + 1, end))
        return closed, open_sides, touching


def _view_factor(shape: Outline, width: float, size: np.ndarray, open_sides: list[tuple[int, int]]) -> float:
    """Share of the view of a gap's walls that leaves through its open sides. The gap is a box along the normal of
    the wall and its two axes; it is handed on in the order of the coordinates those three are nearest to, so that a
    part square to the axes is described as x, y, z."""
    nearest = [int(np.argmax(np.abs(t))) for t in (shape.normal, *shape.axes)]
    if sorted(nearest) != [0, 1, 2]:
        nearest = [0, 1, 2]
    lengths = [0.0, 0.0, 0.0]
    for k, length in zip(nearest, (width, float(size[0]), float(size[1])), strict=True):
        lengths[k] = length
    return box_opening_view_factor(tuple(lengths), [(nearest[k], end) for k, end in open_sides])


def find_gaps(model: GeometryModel, mesh: Mesh | None = None) -> Gaps:
    """The gap each face lies in, by face id. Faces in open air are left out.

    Pass the mesh of the part: the shape of each flat face is then taken from its triangles, and faces of any
    direction are searched. Without it only faces square to the coordinate axes are (``Gaps.unknown`` lists the
    rest). ``Gaps.left_open`` lists the faces that face another one too far from parallel to be a channel.
    """
    shapes, unknown = outlines(model, mesh)
    found = Gaps(shapes, unknown)
    if len(shapes) < 2:
        return found
    search = _Search(shapes)
    ids = search.ids
    floors: dict[int, dict[frozenset[int], tuple[float, Gap]]] = defaultdict(dict)
    for i, shape in enumerate(search.shapes):
        pair = search.nearest(i)
        if pair is None:
            continue
        j, low, high, (width, least, most, far) = pair
        turn = _cross(shape.normal, search.shapes[j].normal)
        angle = 0.0 if least == most else math.degrees(math.atan2(math.sqrt(float(turn @ turn)), -float(shape.normal @ search.shapes[j].normal)))
        variation = max(most - width, width - least) / width
        if angle > MAX_LEAN_DEG or variation > MAX_GAP_VARIATION:
            found.left_open.append(LeftOpen(ids[i], ids[j], angle, variation, "angle" if angle > MAX_LEAN_DEG else "width"))
            continue
        closed, open_sides, touching = search.sides(i, low, high, width, far)
        gap = Gap(width, ids[i], ids[j], tuple(closed), _view_factor(shape, width, high - low, open_sides), angle, variation)
        found[ids[i]] = gap
        for k, area in touching:
            floors[k].setdefault(frozenset((ids[i], ids[j])), (area, gap))
    for k, covers in floors.items():
        top = max(area for area, _ in covers.values())
        # the gap that covers most of it; of gaps that cover it equally the narrowest, which holds the air back most;
        # of equally narrow ones the first. Equal means equal within round-off, so that turning the part changes nothing
        level = [g for area, g in covers.values() if area >= top * (1.0 - ROUND_OFF)]
        narrowest = min(g.width for g in level)
        gap = next(g for g in level if g.width <= narrowest * (1.0 + ROUND_OFF))
        mine = found.get(ids[k])
        enough = sum(area for area, _ in covers.values()) >= MIN_OVERLAP * search.shapes[k].area * (1.0 - ROUND_OFF)
        if enough and (mine is None or mine.width > gap.width * (1.0 + ROUND_OFF)):  # a wall of a gap as wide stays a wall
            found[ids[k]] = gap
    found.left_open = [pair for pair in found.left_open if pair.face not in found]
    return found


# ------------------------------------------------------------------ rows of faces with gaps between them
def wall_directions(model: GeometryModel, gaps: Mapping[int, Gap]) -> list[np.ndarray]:
    """The directions in which the gaps are crossed: one unit vector for each set of walls parallel within ``MAX_LEAN_DEG``."""
    cached = getattr(gaps, "_directions", None)
    if cached is not None:
        return cached
    shapes = _shapes(model, gaps)
    out: list[np.ndarray] = []
    for i, gap in gaps.items():
        if gap.wall == i and i in shapes and not any(abs(float(shapes[i].normal @ d)) >= math.cos(math.radians(MAX_LEAN_DEG)) for d in out):
            out.append(_in_order(shapes[i].normal)[0])
    if isinstance(gaps, Gaps):
        gaps._directions = out
    return out


def rows_across(model: GeometryModel, gaps: Mapping[int, Gap], axis: int | Sequence[float]) -> dict[int, tuple[float, float]]:
    """Open faces that lie in a row with gaps between them along a direction, such as the tips of fins: face id -> (start, end) of its row, m.

    ``axis`` is the direction, as a vector or as the number of a coordinate axis; start and end are measured along
    it. Air that blows that way passes over the openings of these gaps from one face to the next. A gap wider than
    its walls are long is open air and ends the row.
    """
    if isinstance(axis, (int, np.integer)):
        direction = np.eye(3)[int(axis)]
    else:
        direction = np.asarray(axis, dtype=np.float64) / float(np.linalg.norm(axis))
    cache = getattr(gaps, "_rows", None)
    key = tuple(direction.tolist())
    if cache is None:
        return _rows(model, gaps, direction)
    if key not in cache:
        cache[key] = _rows(model, gaps, direction)
    return cache[key]


def _rows(model: GeometryModel, gaps: Mapping[int, Gap], direction: np.ndarray) -> dict[int, tuple[float, float]]:
    shapes = _shapes(model, gaps)
    planes = [f for f in model.faces if f.normal is not None and f.area > 0.0 and f.id not in gaps]
    walls = [(shapes[i], shapes[g.across], g) for i, g in gaps.items()
             if g.wall == i and i in shapes and g.across in shapes and float(shapes[i].normal @ direction) >= math.cos(math.radians(MAX_LEAN_DEG))]
    if not planes or not walls:
        return {}
    points, normal = [], []
    for f in planes:  # what is known of an open face: its outline on the mesh, or else the corners of its bounding box
        shape = shapes.get(f.id)
        if shape is not None and shape.measured:
            points.append(shape.corners)
            normal.append(shape.normal)
        else:
            box = np.array(f.bbox).reshape(2, 3)
            points.append(np.array([[box[i, 0], box[j, 1], box[k, 2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]))
            normal.append(np.asarray(f.normal, dtype=np.float64))
    first = np.cumsum([0, *(len(p) for p in points[:-1])])
    points, normal = np.concatenate(points), np.array(normal)

    def spans(along: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where every open face starts and ends along a direction."""
        at = points @ along
        return np.minimum.reduceat(at, first), np.maximum.reduceat(at, first)

    start_of, end_of = spans(direction)
    row = {k: (float(start_of[k]), float(end_of[k])) for k in range(len(planes))}
    member = {k: {k} for k in row}  # the faces of each face's row, shared by all of them
    joined: set[int] = set()
    seen: dict[bytes, tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]] = {}  # the open faces along the axes of a wall
    for wall, across, gap in walls:
        reach = across.corners @ wall.axes.T
        lo, hi = np.maximum(wall.low, reach.min(axis=0)), np.minimum(wall.high, reach.max(axis=0))
        if gap.width >= float((hi - lo).max()) * (1.0 - ROUND_OFF):
            continue
        start, end = float(wall.origin @ direction), float(across.origin @ direction)
        near = CLOSING_TOLERANCE * gap.width  # room for a rounded edge, as for the sides of a gap
        if wall.axes.tobytes() not in seen:
            seen[wall.axes.tobytes()] = [spans(axis) for axis in wall.axes], normal @ wall.axes.T
        span, looks = seen[wall.axes.tobytes()]
        for c, e in ((0, 1), (1, 0)):  # the gap opens along c; the faces beside it run along e
            (low_c, high_c), (low_e, high_e) = span[c], span[e]
            shared = np.minimum(high_e, hi[e]) - np.maximum(low_e, lo[e])
            along = shared >= MIN_OVERLAP * np.minimum(high_e - low_e, hi[e] - lo[e])
            for sign, edge in ((-1.0, lo[c]), (1.0, hi[c])):
                level = along & (looks[:, c] * sign > 0.99) & (np.abs(0.5 * (low_c + high_c) - edge) <= near)
                before = np.flatnonzero(level & (np.abs(end_of - start) <= near))
                after = np.flatnonzero(level & (np.abs(start_of - end) <= near))
                if not (before.size and after.size):
                    continue
                together = set().union(*(member[int(k)] for k in (*before, *after)))
                joined |= together
                extent = (min(row[k][0] for k in together), max(row[k][1] for k in together))
                for k in together:
                    member[k], row[k] = together, extent
    return {planes[k].id: row[k] for k in joined}
