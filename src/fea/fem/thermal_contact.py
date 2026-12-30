"""Heat across the faces where two bodies touch without sharing nodes.

Two bodies that are meshed apart have their own nodes on the faces where they touch, and conduction alone passes no
heat from one to the other. A conductance ``h_c`` [W/(m^2 K)] between face set A and face set B adds the energy term

    integral over the interface of  h_c (T_a - T_b) (v_a - v_b) dA

to the conduction equations: the heat flux from A to B is ``h_c (T_a - T_b)`` at every point where the two lie against
each other. Its matrix is symmetric and positive semi-definite, and each of its rows sums to zero, so it moves heat
between the two sides and adds none.

How the interface is integrated. The meshes of the two sides do not match, so the triangles of one side are cut along
the triangles of the other: every piece lies in one triangle of A and in one of B, and both temperatures are polynomials
on it. The cut is made in the reference triangle of the side that is cut, where its own outline is three straight
lines whatever the shape of its sides, and every point of a piece is paired with the point of the other side that lies
on the normal through it. A rule of degree 4 on the pieces integrates the term exactly where both triangles are flat
with straight sides, which is why a uniform heat flux crosses two non-matching meshes without any error (the patch
test). A rule on whole triangles with the points projected onto the other side does not: the temperature of the other
side has kinks inside a triangle, and the heat is then shared out wrongly among its nodes.

Triangles with a curved side (the round rim of a flat face) and triangles on a curved face. The outline of the other
side is followed along its curved sides, ``CURVED_EDGE_PIECES`` chords to a side, and both reference points are found
on the curved TRI6 maps by Newton's method. That is not exact: two meshes round the same circle with different
parabolas, and the lines of one mesh are curves in the reference triangle of the other. What is left falls fast with
the mesh; tests/fem/test_thermal_contact.py holds the figures (a washer with a round rim, rings on a cylinder).

Which side is cut. Both: once the triangles of A are cut along those of B and once the other way round, and the two
results are averaged. On flat faces with straight sides the two are the same. Elsewhere each measures the area on its
own side, and the average does not depend on which side is called A.

What counts as touching (``GAP_TOLERANCE``, ``OPPOSED_ANGLE_COSINE``, ``BEHIND_SHARE``). A piece conducts where the
two sides face each other and the other side lies close in front of this one, measured along the normal, or behind it
by no more than the meshes of two touching faces can overlap. Whether two curved faces face each other is judged at
the points that are paired, with the normals of the curved surfaces there: the flat triangles through the corners of
two coarse elements that lie on each other can be turned against each other by more than the rule allows. Two faces
that look away from each other (the outer faces of two thin sheets, or two faces of one thin body) therefore do not
touch, however thin the sheets are. Where
two other surfaces lie in front of a point, the nearer one is its partner: a face does not touch another through a
third part that lies between them. Area that faces the other side within reach of its triangles and is left out by
these rules is counted and reported (``Interface.left_out``, ``Interface.screened``), as is the largest distance
between the two sides where they count as touching (``Interface.largest_gap``).

A bonded contact with no conductance is perfect thermal contact. It is enforced by a large conductance,
``PERFECT_CONTACT_FACTOR`` times the conductance of one element of the less conducting side (``perfect_conductance``),
not by a constraint; that constant says what it costs.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import chain
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import TET_FACES, Mesh
from fea.core.results import Assumption, Check
from fea.core.study import StudySpec
from fea.fem.shape import tri6_grad, tri6_shape, tri_rule_degree

log = logging.getLogger(__name__)

#: Two triangles are taken to touch where the one lies in front of the other, along the normal, by less than this
#: share of the size of the larger of the two (the square root of twice its area, the leg of a right triangle of that
#: area). The distance is measured along the normal of the triangle that is cut, between the two points paired on
#: it, so it is the distance of the two surfaces there and not the offset of two meshes along a curved face. Faces
#: that touch in the CAD model lie far closer than this in the mesh; what was found is stated in every result
#: (``Interface.largest_gap``). The limit is a share of the element size, so a real gap of a fixed width can count as
#: touching on a coarse mesh and as open on a fine one. A suggestion for the owner to review.
GAP_TOLERANCE = 0.1
#: Two surfaces face each other at a point when the cosine of the angle between their outward normals there is below
#: minus this (within 60 degrees of opposed). The normals are those of the curved surfaces at the two points that are
#: paired, not those of the flat triangles through the corners: with four or five elements round a circle the flat
#: normals of two triangles that lie on each other differ by more than 60 degrees from opposed, and their curved
#: normals by a few degrees (tests/fem/test_thermal_contact_rules.py holds rings that are turned against each other).
OPPOSED_ANGLE_COSINE = 0.5
#: Before anything is cut, pairs of triangles are sorted out by the normals of their flat corner triangles. A pair is
#: kept when those are within the 60 degrees plus this many times the angle by which the curved normals of the two
#: triangles turn away from their flat ones (``_Triangles.turn``, taken at the nodes and the middle), so that no pair
#: is dropped of which some points face each other. More than 1 because the turn is taken at seven points only.
TURN_MARGIN = 1.1
#: A curved normal that differs from the flat one by less than this (1 minus the cosine) is the flat one: the triangle
#: is flat, whatever its sides do in its plane, and its pairs are sorted out by the 60 degrees alone.
FLAT_NORMAL = 1e-12
#: A face that lies BEHIND the triangle that is cut (inside its body) still touches it when it is behind by no more
#: than ``GAP_TOLERANCE`` of the triangle size and no more than this share of the depth of the elements behind the two
#: triangles (the height of each tetrahedron over its surface triangle). Two meshes of one curved face overlap by a
#: small part of an element; two faces that are back to back are at least the sum of those two depths apart.
BEHIND_SHARE = 0.5
#: A distance between two faces below this share of the triangle size is round-off.
GAP_ROUND_OFF = 1e-9
#: Two meshes of one round face do not lie on each other between their nodes. What that explains of a distance
#: between them is ``_off_the_arc`` of the two triangles, times this; the rest is a distance in the model, and is
#: warned of. Measured on rings turned against each other, the largest distance was 0.50 to 0.79 of the formula with
#: four to forty-eight elements round the circle, 0.99 with three against twelve and 1.72 with three against four.
CURVED_SLACK = 2.0
#: A side of a triangle whose mid-side node lies off the middle of its chord by less than this share of the triangle
#: size is straight.
STRAIGHT_SHARE = 1e-10
#: When a triangle with a curved side or a curved map is cut along another, every side of the other's outline near
#: it is followed in this many parts (``_curved_polygon``).
CURVED_EDGE_PIECES = 4
#: Newton's method on a curved TRI6 map stops when the point is met to this share of the triangle size, or after
#: ``NEWTON_STEPS`` steps. A point that is not met then is left out and counted (``Interface.left_out``).
NEWTON_TOLERANCE = 1e-12
NEWTON_STEPS = 12
#: A corner of a curved outline this near a side of the reference triangle it is cut along lies on that side. Two
#: curved triangles on the same six node positions (coincident round faces of two parts, meshed apart, can get the
#: same triangles) have their outlines on each other: measured, the corners were 4.4e-16 off, on either side.
ON_THE_SIDE = 10.0 * NEWTON_TOLERANCE
#: The cut of a curved triangle starts in a window that is wider than the triangle by this share of its size.
WINDOW_MARGIN = 0.01
#: A point may be paired with a point this far outside the reference triangle of the other side (in its area
#: coordinates): the chords that follow a curved side leave slivers of that width at most.
PARTNER_REACH = 0.1
#: A bonded contact with no conductance gets this many times the conductance of one element of the less conducting
#: side, ``k / depth`` with the depth of the elements normal to the interface (``perfect_conductance``). What that
#: costs is held by tests/fem/test_thermal_contact.py, which states the measured figures:
#: * the temperature jump it leaves is the heat flux over that conductance: a 1/``PERFECT_CONTACT_FACTOR`` of the
#:   temperature difference across an element of the mean depth at the interface. Where the elements of one body
#:   are not all as deep, the jump is a larger share of the difference across the shallow ones, and the statement of
#:   every result gives that share for its own mesh. Bodies of one side with elements of unlike depth get a
#:   conductance each: a sheet of 0.5 mm beside a block of 20 mm under one contact would otherwise be left with a
#:   jump of a 24th of the difference across the sheet;
#: * the condition number of the conduction matrix grows with it;
#: * the error of a temperature field that is no polynomial is 1.00 to 1.10 times that of one mesh that shares its
#:   nodes, for six pairs of conductivities (equal, and up to 400 to 1 either way) on the two meshes of the test and at
#:   twice their divisions. It does not fall with the mesh as that of one mesh does: the jump falls with the element
#:   size and the error of one mesh with nearly its cube, so at three times the divisions the ratio is 1.01 to 1.63
#:   and at four times 1.16 to 2.68 (the error itself still falls);
#: * elements that are flatter than wide at the interface are tied too stiffly, because the conductance is set by
#:   their depth: with equal conductivities and elements 1.7, 3.3, 6.7 and 13 times as wide as deep the error is 1.07,
#:   2.1, 3.8 and 6.4 times that of one mesh, and it grows as layers are added (0.49, 0.57, 0.79, 1.29 K). What counts
#:   is the side with the wider triangles (``perfect_basis``): flat elements on the finer side alone did nothing in
#:   the cases measured. The check on the contacts warns above ``FLAT_ELEMENTS_WARN``;
#: * the value is a compromise: twice as much gives more than 1.25 times the error of one mesh on one of those cases,
#:   and four tenths of it on another.
PERFECT_CONTACT_FACTOR = 250.0
#: Flatness of the elements at a perfect contact (``perfect_basis``; for two sides of one material: their width over
#: their depth) above which the check on the contacts warns. Measured on ten pairs of conductivities and two pairs
#: of meshes, as the error over that of one mesh: 0.99 to 1.39 up to a flatness of 1.25, 1.00 to 1.84 at 1.6 to 1.75,
#: 1.55 to 2.6 at 2.4 to 2.5, and 2.9 to 9.3 at 10. A suggestion for the owner to review.
FLAT_ELEMENTS_WARN = 2.0
#: A cut piece smaller than this share of its triangle is rounding, and is left out.
MIN_PIECE_SHARE = 1e-12
#: Degree of the rule on a cut piece: exact for the product of two TRI6 shape functions on a flat piece.
PIECE_RULE_DEGREE = 4
#: Pairs of triangles cut at a time, to bound memory. The pairs of one triangle are kept together, so one triangle
#: that lies against very many small ones is cut with all of them at once.
PAIR_CHUNK = 100_000
#: Triangles whose partners are looked up at a time, which bounds the lists of candidates.
SEARCH_BLOCK = 20_000
#: Pairs of a point and a piece of a nearer surface that are compared at a time.
SCREEN_CHUNK = 50_000
#: Depths of the elements at a perfect contact count as unlike beyond this share. Bodies of one side whose mean
#: depths differ by more get a conductance each (``_by_body``), and the statement names the shallowest element of an
#: interface when it is shallower than the mean by more.
UNEVEN_DEPTH = 0.01
#: A contact of which less than this share of both sides found a partner is named in the check on the contacts. No
#: warning: faces that overlap in part are like that with the right faces named.
MATCHED_SHARE_WARN = 0.5
#: Area of a contact that was left out, as a share of its conducting area, above which the check warns.
LEFT_OUT_ROUND_OFF = 1e-9
#: Name of the check that reports the contacts of a run.
CHECK_CONTACT = "thermal_contact"
#: Name of the check on parts of the mesh that share no nodes.
CHECK_PARTS = "separate_parts"
#: At most this many pairs of faces are named in a message.
MAX_PAIRS_IN_TEXT = 12

_TINY = 1e-300
#: The cosine below which the turn of a curved triangle is not followed further when a distance is judged.
_STEEPEST = 0.1
#: In the tree that finds the pieces a point lies in, the reference triangles of two triangles are this far apart:
#: more than any piece reaches. And the classes of reach of the pieces span no more than this many factors of two.
_APART, _REACH_CLASSES = 4.0, 12
#: A partner larger than a triangle by more than this share widens the search over the triangle (``_farther``).
_WIDER = 1e-9
#: Reference coordinates farther than this from a triangle are no place to begin Newton's method on it.
_FAR_START = 4.0
#: The reference triangle as three half planes ``a r + b s + c >= 0``.
_UNIT_TRIANGLE = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-1.0, -1.0, 1.0))
#: Columns of a corner of an outline that is being cut (``_half_planes`` with ``outline``), after its two coordinates:
#: where on the outline the corner lies (0 to 3: the side of the triangle and how far along it), where the side that
#: starts at the corner ends, whether the corner lies on the outline, whether that side follows the outline.
_AT, _SIDE_ENDS, _ON, _FOLLOWS = 2, 3, 4, 5
#: Where the normal of a curved triangle is compared with that of its flat corner triangle: the six nodes and the middle.
_TURN_POINTS = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5), (1.0 / 3.0, 1.0 / 3.0)])


def _outline(pieces: int) -> np.ndarray:
    """Shape functions (3 * pieces, 6) at points that walk round the reference triangle, ``pieces`` to a side."""
    corner = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    step = np.arange(pieces)[:, None] / pieces
    return tri6_shape(np.vstack([corner[k] + step * (corner[(k + 1) % 3] - corner[k]) for k in range(3)]))


# ------------------------------------------------------------------ cutting triangles along triangles
def _half_planes(corners: np.ndarray, count: np.ndarray, planes: Sequence[tuple[Any, Any, Any]],
                 outline: bool = False, on_the_line: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """What m polygons have in common with half planes: ``corners`` (m, room, 2 or more) with ``count`` (m,) corners each.

    A half plane is ``(a, b, c)``, numbers or arrays (m,): the side where ``a x + b y + c >= 0`` is kept. Each cuts in
    turn (Sutherland and Hodgman), which is right for any polygon as long as what it is cut along is convex. Returns
    the corners and their number; fewer than three means nothing is left. The room of what is handed back is that of
    the polygon with the most corners, which can be more than was handed in: a cut adds a corner each time the
    polygon leaves the half plane and comes back.

    A corner for which ``a x + b y + c`` is within ``on_the_line`` of zero lies on the line and is kept. Without it a
    polygon whose side runs along the line, to round-off on either side of it, gets a corner at every change of sign.

    With ``outline`` every corner has four more columns that say where it lies on the outline that was handed in
    (``_curved_polygon``): where on that outline the corner is, where the side that starts at it ends, whether the
    corner lies on the outline, and whether the side that starts at it follows the outline. A corner made where a
    side of the outline is cut lies on the outline, as far along it as along the side that was cut; the side from
    where the polygon leaves a half plane to where it comes back runs along the cut and does not follow the outline.
    """
    m = corners.shape[0]
    rows = np.arange(m)
    for a, b, c in planes:
        a, b, c = (np.broadcast_to(np.asarray(v, dtype=np.float64), (m,))[:, None] for v in (a, b, c))
        inside = a * corners[..., 0] + b * corners[..., 1] + c  # (m, room), positive inside
        if on_the_line > 0.0:
            inside = np.where(np.abs(inside) <= on_the_line, 0.0, inside)
        k = np.arange(corners.shape[1])[None, :]
        is_in = (k < count[:, None]) & (inside >= 0.0)
        after = np.take_along_axis(inside, np.where(k + 1 < count[:, None], k + 1, 0), axis=1) >= 0.0
        # every corner that stays and every side that crosses the line gives a corner: the room is counted, not guessed
        room = max(corners.shape[1], int((is_in.sum(axis=1) + ((k < count[:, None]) & ((inside >= 0.0) != after)).sum(axis=1)).max(initial=0)))
        kept = np.zeros((m, room, corners.shape[2]))
        n_kept = np.zeros(m, dtype=np.int64)

        def put(which: np.ndarray, points: np.ndarray, kept=kept, n_kept=n_kept) -> None:
            kept[rows[which], n_kept[which]] = points
            n_kept[which] += 1

        for k in range(int(count.max(initial=0))):
            live = k < count
            nxt = np.where(k + 1 < count, k + 1, 0)
            here, there = inside[:, k], inside[rows, nxt]
            stays = live & (here >= 0.0)
            crosses = live & ((here >= 0.0) != (there >= 0.0))
            t = here[crosses] / (here[crosses] - there[crosses])
            this = corners[:, k].copy()
            new = this[crosses] + t[:, None] * (corners[rows[crosses], nxt[crosses]] - this[crosses])
            if outline:
                begins, ends, follows = this[crosses, _AT], this[crosses, _SIDE_ENDS], this[crosses, _FOLLOWS]
                comes_back = here[crosses] < 0.0
                new[:, _AT] = begins + t * (ends - begins)
                new[:, _SIDE_ENDS] = ends  # coming back in, the new corner starts the rest of the side that was cut
                new[:, _ON] = follows
                new[:, _FOLLOWS] = np.where(comes_back, follows, 0.0)
                leaves = np.flatnonzero(crosses)[~comes_back]
                this[leaves, _SIDE_ENDS] = new[~comes_back, _AT]  # the side of the corner that stays now ends at the cut
            put(stays, this[stays])
            put(crosses, new)
        corners, count = kept, n_kept
    return corners, count


def _reference(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Reference coordinates (r, s) of plane points (m, k, 2) in straight triangles with corners (m, 3, 2)."""
    e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    det = np.where(det == 0.0, _TINY, det)[:, None]
    d = points - corners[:, None, 0]
    r = (d[..., 0] * e2[:, None, 1] - d[..., 1] * e2[:, None, 0]) / det
    s = (d[..., 1] * e1[:, None, 0] - d[..., 0] * e1[:, None, 1]) / det
    return np.stack([r, s], axis=-1)


def _invert(target: np.ndarray, nodes: np.ndarray, start: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference coordinates at which curved TRI6 maps in a plane reach given points, by Newton's method.

    ``target`` (m, k, 2) are the points, ``nodes`` (m, 6, 2) the six nodes of each map in the same plane, ``start``
    (m, k, 2) where to begin (the answer for a triangle with straight sides) and ``scale`` (m,) the size of each
    triangle. Returns the coordinates and, for every point, whether it was met (``NEWTON_TOLERANCE``).
    """
    m, k = target.shape[:2]
    ref = start.copy()
    limit = (NEWTON_TOLERANCE * scale)[:, None]
    met = np.zeros((m, k), dtype=bool)
    for step in range(NEWTON_STEPS + 1):
        flat = ref.reshape(-1, 2)
        at = np.einsum("mkn,mni->mki", tri6_shape(flat).reshape(m, k, 6), nodes)
        miss = target - at
        met = np.linalg.norm(miss, axis=2) <= limit
        if met.all() or step == NEWTON_STEPS:
            break
        slope = np.einsum("mknd,mni->mkid", tri6_grad(flat).reshape(m, k, 6, 2), nodes)  # d(point i) / d(coordinate d)
        det = slope[..., 0, 0] * slope[..., 1, 1] - slope[..., 0, 1] * slope[..., 1, 0]
        det = np.where(np.abs(det) < _TINY, _TINY, det)
        with np.errstate(over="ignore", invalid="ignore"):  # a map seen edge-on has no slope to divide by: such a point is not met
            move = np.stack([(slope[..., 1, 1] * miss[..., 0] - slope[..., 0, 1] * miss[..., 1]) / det,
                             (slope[..., 0, 0] * miss[..., 1] - slope[..., 1, 0] * miss[..., 0]) / det], axis=-1)
        ref = ref + np.clip(np.where(met[..., None] | ~np.isfinite(move), 0.0, move), -1.0, 1.0)
    return ref, met


def _off_the_arc(rise: np.ndarray, half_chord: np.ndarray) -> np.ndarray:
    """How far a parabola through three points of a circular arc lies from the arc at most.

    ``rise`` is how far the middle point lies from the chord of the two ends and ``half_chord`` half its length. A
    side of a TRI6 triangle whose three nodes lie on a circle of radius R is such a parabola: at the parameter t (-1
    to 1) it is at the radius R sqrt(1 - (rise / R)^2 t^2 (1 - t^2)), so it lies inside the circle by rise^2 / (8 R) at
    most, and R = (half_chord^2 + rise^2) / (2 rise). Two meshes of one round face differ by no more than the sum of
    this for their two triangles, measured along the normal of the face.
    """
    return rise**3 / (4.0 * np.maximum(half_chord**2 + rise**2, _TINY))


@dataclass(eq=False)
class _Triangles:
    """Surface triangles as the search and the cut need them."""

    index: np.ndarray  # (nt,) rows of ``mesh.tris``
    tris: np.ndarray  # (nt, 6) node numbers
    x: np.ndarray  # (nt, 6, 3) their coordinates
    normal: np.ndarray  # (nt, 3) unit outward normal of the flat corner triangle
    area: np.ndarray  # (nt,) of the flat corner triangle
    middle: np.ndarray  # (nt, 3)
    reach: np.ndarray  # (nt,) largest distance of a node from the middle
    size: np.ndarray  # (nt,) square root of twice the area
    depth: np.ndarray  # (nt,) height of the tetrahedron behind the triangle, normal to it
    bulge: np.ndarray  # (nt,) how far the curved triangle can lie from the round surface its nodes are on (``_off_the_arc``)
    bent: np.ndarray  # (nt,) True when a side is not straight (``STRAIGHT_SHARE``)
    turn: np.ndarray  # (nt,) rad, the largest angle between the normal of the curved surface and ``normal``; flat: 0
    label: np.ndarray  # (nt,) one number per piece of solid: triangles with the same number are never compared

    @classmethod
    def of(cls, mesh: Mesh, index: np.ndarray, label: np.ndarray) -> _Triangles:
        """The triangles ``index`` of a mesh; ``label`` (n_tets,) numbers the piece of solid of every tetrahedron."""
        index = np.asarray(index, dtype=np.int64)
        tris = mesh.tris[index].astype(np.int64)
        x = mesh.nodes[tris]
        cross = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        twice = np.linalg.norm(cross, axis=1)
        normal = cross / np.where(twice > 0.0, twice, 1.0)[:, None]
        area = 0.5 * twice
        size = np.sqrt(twice)
        middle = x[:, :3].mean(axis=1)
        reach = np.linalg.norm(x - middle[:, None], axis=2).max(axis=1) if len(x) else np.zeros(0)
        off = x[:, 3:] - 0.5 * (x[:, :3] + x[:, [1, 2, 0]])  # mid-side nodes from the middles of their chords
        bent = np.linalg.norm(off, axis=2).max(axis=1, initial=0.0) > STRAIGHT_SHARE * size
        chord = 0.5 * np.linalg.norm(x[:, [1, 2, 0]] - x[:, :3], axis=2)
        bulge = _off_the_arc(np.abs(np.einsum("tki,ti->tk", off, normal)), chord).max(axis=1, initial=0.0)
        turn = np.zeros(len(index))
        if bent.any():
            slope = tri6_grad(_TURN_POINTS)  # (7, 6, 2)
            curved = np.cross(np.einsum("qn,tni->tqi", slope[..., 0], x[bent]), np.einsum("qn,tni->tqi", slope[..., 1], x[bent]))
            length = np.linalg.norm(curved, axis=2)
            cosine = (np.einsum("tqi,ti->tq", curved, normal[bent]) / np.where(length > 0.0, length, 1.0)).min(axis=1)
            turn[bent] = np.where(cosine >= 1.0 - FLAT_NORMAL, 0.0, np.arccos(np.clip(cosine, -1.0, 1.0)))
        tet = mesh.tri_tet[index].astype(np.int64)
        c = mesh.nodes[mesh.tets[tet, :4]]
        volume = np.abs(np.linalg.det(c[:, 1:] - c[:, :1])) / 6.0 if len(c) else np.zeros(0)
        depth = 3.0 * volume / np.where(area > 0.0, area, 1.0)
        return cls(index, tris, x, normal, area, middle, reach, size, depth, bulge, bent, turn, np.asarray(label)[tet])

    def __len__(self) -> int:
        return len(self.index)

    def with_more(self, other: _Triangles) -> _Triangles:
        """These triangles followed by those of ``other``."""
        return _Triangles(*(np.concatenate([getattr(self, name), getattr(other, name)]) for name in self.__dataclass_fields__))


@dataclass(eq=False)
class _Pieces:
    """Integration points on the pieces that triangles of one set (s) have in common with triangles of another (o)."""

    s: np.ndarray  # (np,) triangle of the first set each piece lies in
    o: np.ndarray  # (np,) triangle of the other set
    weight: np.ndarray  # (np, nq) m^2, measured on the first set; zero where the two do not count as touching
    shape_s: np.ndarray  # (np, nq, 6) shape functions of the first set's triangle at the points
    shape_o: np.ndarray  # (np, nq, 6) of the other's, at the points paired with them
    gap: np.ndarray  # (np, nq) m, how far the other side lies in front of the first along its normal; behind: negative
    left_out: np.ndarray  # (np,) m^2 of the piece that the rules of touching leave out
    screened: np.ndarray  # (np,) m^2 of the piece that lies behind a nearer surface
    nearest_miss: np.ndarray  # (np,) m, the smallest distance between the two sides where area was left out; else infinite
    size: np.ndarray  # (np,) m, the size of the larger of the two triangles
    slack: np.ndarray  # (np,) m, the distance between the two that their curved shape explains (``_off_the_arc``)


#: Triangles of one class of reach for the search: their numbers, a tree of their middles, the largest reach and area.
_Class = tuple[np.ndarray, cKDTree, float, float]


def _classes(b: _Triangles) -> list[_Class]:
    """The triangles of ``b`` in classes of reach, each a factor of two wide and each with its own tree."""
    smallest = max(float(b.reach.min()), _TINY)
    octave = np.floor(np.log2(np.maximum(b.reach, smallest) / smallest)).astype(np.int64)
    classes = []
    for c in np.unique(octave):
        members = np.flatnonzero(octave == c)
        classes.append((members, cKDTree(b.middle[members]), float(b.reach[members].max()), float(b.area[members].max())))
    return classes


def _found(tree: cKDTree, members: np.ndarray, block: np.ndarray, middle: np.ndarray, radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The members of a class within ``radius`` (one per point) of the points ``middle``, as pairs (entry of ``block``, member)."""
    found = tree.query_ball_point(middle, radius)
    counts = np.fromiter((len(f) for f in found), dtype=np.int64, count=len(found))
    total = int(counts.sum())
    return np.repeat(block, counts), members[np.fromiter(chain.from_iterable(found), dtype=np.int64, count=total)]


def _candidates(a: _Triangles, b: _Triangles, classes: list[_Class] | None = None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Pairs (i of a, j of b) of triangles within reach of each other, for one block of ``a`` at a time.

    The triangles of ``b`` are sorted into classes of reach (``_classes``), and a class is searched with its own
    largest reach: one large triangle somewhere does not widen the search for all the others. ``a`` is searched
    ``SEARCH_BLOCK`` triangles at a time, which bounds the lists the trees hand back.
    """
    if not len(a) or not len(b):
        return
    classes = _classes(b) if classes is None else classes
    for begin in range(0, len(a), SEARCH_BLOCK):
        block = np.arange(begin, min(begin + SEARCH_BLOCK, len(a)))
        found_i, found_j = [], []
        for members, tree, reach, area in classes:
            radius = a.reach[block] + reach + GAP_TOLERANCE * np.sqrt(2.0 * np.maximum(a.area[block], area))
            i, j = _found(tree, members, block, a.middle[block], radius)
            if len(i):
                found_i.append(i)
                found_j.append(j)
        if found_i:
            yield np.concatenate(found_i), np.concatenate(found_j)


def _farther(a: _Triangles, b: _Triangles, classes: list[_Class], wide: np.ndarray, front: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (i, j of b) for the triangles ``wide`` of ``a``: what lies over them up to ``front`` (one distance each)
    along their normals and was not within reach by its own size (``_candidates``).

    A small triangle counts as touching a large one up to a tenth of the large one's size. A small triangle of a third
    part can lie between the two, farther from the first than a tenth of their own small size: it has to be seen to
    hide the large one. The room over each triangle, as wide as the two reaches and from one reach of the other
    behind it to ``front`` and one reach before it, is searched with balls along the normal.
    """
    found_i, found_j = [], []
    for members, tree, reach, area in classes:
        near = GAP_TOLERANCE * np.sqrt(2.0 * np.maximum(a.area[wide], area))
        some = front > near  # else the first search went far enough for this class
        if not some.any():
            continue
        i, far = wide[some], front[some]
        across = a.reach[i] + reach
        steps = np.ceil((far + 2.0 * reach) / across).astype(np.int64)
        step = (far + 2.0 * reach) / steps  # no more than ``across``
        row = np.repeat(np.arange(len(i)), steps)
        k = np.arange(len(row)) - np.repeat(np.cumsum(steps) - steps, steps)
        height = -reach + (k + 0.5) * step[row]
        centre = a.middle[i[row]] + height[:, None] * a.normal[i[row]]
        more_i, more_j = _found(tree, members, i[row], centre, np.hypot(across[row], 0.5 * step[row]))
        if len(more_i):
            offset = b.middle[more_j] - a.middle[more_i]
            along = np.einsum("ij,ij->i", offset, a.normal[more_i])
            beside = np.linalg.norm(offset - along[:, None] * a.normal[more_i], axis=1)
            limit = GAP_TOLERANCE * np.sqrt(2.0 * np.maximum(a.area[more_i], b.area[more_j]))
            wanted = np.zeros(len(a))
            wanted[i] = far
            keep = ((beside <= a.reach[more_i] + b.reach[more_j]) & (along >= -b.reach[more_j]) & (along <= wanted[more_i] + b.reach[more_j])
                    & (np.linalg.norm(offset, axis=1) > a.reach[more_i] + b.reach[more_j] + limit))  # the first search has the others
            pairs = np.unique(np.column_stack([more_i[keep], more_j[keep]]), axis=0)  # two balls can find the same one
            found_i.append(pairs[:, 0])
            found_j.append(pairs[:, 1])
    if not found_i:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(found_i), np.concatenate(found_j)


def _near(a: _Triangles, b: _Triangles) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Pairs (i of a, j of b) of triangles that may touch, or lie between two that do: of different pieces of solid,
    close enough and such that some of their points can face each other. One block of ``a`` at a time, sorted by i,
    so that all the pairs of a triangle come together.

    Two flat triangles face each other or not as a whole, and are sorted out here by ``OPPOSED_ANGLE_COSINE``. Where a
    triangle is curved the rule is applied at the points, after the cut (``_cut``); here such a pair is kept when the
    flat normals are within the 60 degrees plus what the curved normals of the two can turn (``TURN_MARGIN``).

    A triangle that may touch a larger one counts as touching it farther off than its own size allows, so what lies
    over it up to that distance is paired with it as well (``_farther``): a third part there is nearer.
    """
    opposed = float(np.arccos(OPPOSED_ANGLE_COSINE))

    def facing(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        turn = a.turn[i] + b.turn[j]
        cosine = np.where(turn > 0.0, np.cos(np.minimum(opposed + TURN_MARGIN * turn, np.pi)), OPPOSED_ANGLE_COSINE)
        return (a.label[i] != b.label[j]) & (np.einsum("ij,ij->i", a.normal[i], b.normal[j]) < -cosine)

    if not len(a) or not len(b):
        return
    classes = _classes(b)
    for i, j in _candidates(a, b, classes):
        keep = facing(i, j)
        i, j = i[keep], j[keep]
        reach = a.reach[i] + b.reach[j] + GAP_TOLERANCE * np.sqrt(2.0 * np.maximum(a.area[i], b.area[j]))
        keep = np.linalg.norm(a.middle[i] - b.middle[j], axis=1) <= reach
        i, j = i[keep], j[keep]
        largest = np.zeros(len(a))
        np.maximum.at(largest, i, b.size[j])
        wide = np.flatnonzero(largest > a.size * (1.0 + _WIDER))
        if wide.size:
            more_i, more_j = _farther(a, b, classes, wide, GAP_TOLERANCE * largest[wide])
            keep = facing(more_i, more_j)
            i, j = np.concatenate([i, more_i[keep]]), np.concatenate([j, more_j[keep]])
        order = np.argsort(i, kind="stable")
        yield i[order], j[order]


@dataclass(eq=False)
class _Cut:
    """What ``_cut`` hands on: integration points per fan triangle, and the cut polygon of every pair."""

    s: np.ndarray  # (nf,)
    o: np.ndarray  # (nf,)
    pair: np.ndarray  # (nf,) the pair each fan triangle belongs to (a row of ``polygon``)
    ref: np.ndarray  # (nf, nq, 2) reference coordinates in the triangle of s
    full: np.ndarray  # (nf, nq) m^2 on s, before any rule
    touching: np.ndarray  # (nf, nq) the point passes the rules of touching
    in_front: np.ndarray  # (nf, nq) the other surface faces the point from in front of it, at whatever distance
    shape_s: np.ndarray
    shape_o: np.ndarray
    gap: np.ndarray  # (nf, nq)
    size: np.ndarray  # (nf,)
    slack: np.ndarray  # (nf,)
    pair_s: np.ndarray  # (m,) triangle of s of every pair
    pair_o: np.ndarray  # (m,)
    polygon: np.ndarray  # (m, room, 2) the piece of every pair in the reference triangle of s
    corners: np.ndarray  # (m,) how many corners it has


def _curved_polygon(plane_s: np.ndarray, plane_o: np.ndarray, size_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The outline of triangles of o in the reference triangles of s, when a side or a map of the pair is curved.

    ``plane_s`` and ``plane_o`` (m, 6, 2) are the six nodes of both in the plane of the corners of s. Returns the
    polygons (m, room, 2) in the reference coordinates of s, their numbers of corners, and whether every corner was
    met on the curved map of s. The steps:

    * the outline of o through its corners and mid-side nodes is cut down, in the plane, to a window round the
      triangle of s: the map of s is only inverted near the triangle, where it has one answer;
    * every side of what is left is divided into ``CURVED_EDGE_PIECES`` parts, and the points that lie on the outline
      of o are put onto its curved sides, so that the outline is followed closely where it matters, however large
      the triangle of o is;
    * the points are taken to the reference triangle of s by Newton's method.

    Each corner carries where on the outline of o it lies and the marks of ``_half_planes``: a corner of the window,
    or a point on a side that runs along the window, is not moved.
    """
    m = len(plane_s)
    polygon = np.zeros((m, 6, 6))
    polygon[:, :6, :2] = np.einsum("kn,mni->mki", _outline(2), plane_o)
    polygon[:, :6, _AT] = 0.5 * np.arange(6)
    polygon[:, :6, _SIDE_ENDS] = 0.5 * np.arange(1, 7)
    polygon[:, :6, _ON] = polygon[:, :6, _FOLLOWS] = 1.0
    count = np.full(m, 6, dtype=np.int64)
    # the window: three half planes, each pushed out as far as its side of s bulges, and by what a chord of o can be off
    chord_o = np.linalg.norm(plane_o[:, 3:] - 0.5 * (plane_o[:, :3] + plane_o[:, [1, 2, 0]]), axis=2).max(axis=1)
    margin = WINDOW_MARGIN * size_s + 0.5 * chord_o
    window = []
    for k in range(3):
        start, edge = plane_s[:, k], plane_s[:, (k + 1) % 3] - plane_s[:, k]
        length = np.linalg.norm(edge, axis=1)
        a, b = -edge[:, 1] / length, edge[:, 0] / length  # the normal of the side that points into the triangle
        out = -(a * (plane_s[:, 3 + k, 0] - start[:, 0]) + b * (plane_s[:, 3 + k, 1] - start[:, 1]))
        window.append((a, b, np.maximum(out, 0.0) + margin - (a * start[:, 0] + b * start[:, 1])))
    polygon, count = _half_planes(polygon, count, window, outline=True)
    top = int(count.max(initial=0))
    if top < 3:
        return np.zeros((m, 3, 2)), np.zeros(m, dtype=np.int64), np.ones(m, dtype=bool)
    k = np.arange(top)[None, :]
    start = polygon[:, :top]
    end = np.take_along_axis(start, np.where(k + 1 < count[:, None], k + 1, 0)[:, :, None], axis=1)
    part = (np.arange(CURVED_EDGE_PIECES) / CURVED_EDGE_PIECES)[None, None, :]
    points = top * CURVED_EDGE_PIECES
    straight = (start[:, :, None, :2] + part[..., None] * (end - start)[:, :, None, :2]).reshape(m, points, 2)
    at = (start[:, :, None, _AT] + part * (start[..., _SIDE_ENDS] - start[..., _AT])[:, :, None]).reshape(m, points)
    # the first point of a side is its corner; the others lie on the side
    on_outline = np.concatenate([start[:, :, None, _ON], np.repeat(start[:, :, None, _FOLLOWS], CURVED_EDGE_PIECES - 1, axis=2)], axis=2)
    on_outline = on_outline.reshape(m, points) > 0.5
    count = count * CURVED_EDGE_PIECES
    side = np.clip(np.floor(at), 0.0, 2.0).astype(np.int64)
    corner = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    on_side = corner[side] + (at - side)[..., None] * (corner[(side + 1) % 3] - corner[side])
    curved = np.einsum("mkn,mni->mki", tri6_shape(on_side.reshape(-1, 2)).reshape(m, points, 6), plane_o)
    polygon = np.where(on_outline[..., None], curved, straight)
    polygon, met = _invert(polygon, plane_s, _reference(polygon, plane_s[:, :3]), size_s)
    return polygon, count, (met | (np.arange(polygon.shape[1])[None, :] >= count[:, None])).all(axis=1)


def _cut(s: _Triangles, o: _Triangles, i: np.ndarray, j: np.ndarray, curved: bool) -> _Cut | None:
    """Cut triangles ``i`` of ``s`` along triangles ``j`` of ``o`` and put integration points on the pieces.

    ``curved``: follow curved sides and curved maps (needed when a triangle of a pair is ``bent``); without it the
    triangles are taken as flat with straight sides, which is then exact.
    """
    m = len(i)
    if m == 0:
        return None
    points, weights = tri_rule_degree(PIECE_RULE_DEGREE)
    nq = len(weights)
    # a frame in the plane of the corners of each triangle of s: its first side, and the normal turned onto it
    origin = s.x[i, 0]
    e1 = s.x[i, 1] - origin
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    normal = s.normal[i]
    e2 = np.cross(normal, e1)

    def flat(x: np.ndarray, rows: slice | np.ndarray = slice(None)) -> tuple[np.ndarray, np.ndarray]:
        """In-plane coordinates (.., 2) and heights along the normal of points (m, k, 3)."""
        d = x - origin[rows, None]
        return (np.stack([np.einsum("mki,mi->mk", d, e1[rows]), np.einsum("mki,mi->mk", d, e2[rows])], axis=-1),
                np.einsum("mki,mi->mk", d, normal[rows]))

    plane_s, _ = flat(s.x[i])
    plane_o, height_o = flat(o.x[j])
    if curved:
        polygon, count, found = _curved_polygon(plane_s, plane_o, s.size[i])
    else:
        polygon = _reference(plane_o[:, :3], plane_s[:, :3])
        count = np.full(m, 3, dtype=np.int64)
        found = np.ones(m, dtype=bool)
    # a curved outline comes from Newton's method: where it runs along a side of s it lies on it to round-off only
    polygon, count = _half_planes(polygon, count, _UNIT_TRIANGLE, on_the_line=ON_THE_SIDE if curved else 0.0)

    # a fan of triangles from the first corner of every polygon; a polygon that is not convex gets pieces of both signs
    pair, first, second, third = [], [], [], []
    for k in range(1, int(count.max(initial=0)) - 1):
        has = np.flatnonzero(count > k + 1)
        pair.append(has)
        first.append(polygon[has, 0])
        second.append(polygon[has, k])
        third.append(polygon[has, k + 1])
    if not pair:
        return None
    pair = np.concatenate(pair)
    first, e, f = np.concatenate(first), np.concatenate(second), np.concatenate(third)
    e, f = e - first, f - first
    signed = 0.5 * (e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])
    whole = np.bincount(pair, weights=signed, minlength=m)
    real = (np.abs(whole)[pair] > MIN_PIECE_SHARE * 0.5) & (np.abs(signed) > MIN_PIECE_SHARE * 0.5)
    pair, first, e, f = pair[real], first[real], e[real], f[real]
    if not pair.size:
        return None
    share = signed[real] * np.sign(whole)[pair]  # of the reference triangle; positive unless the polygon turns inward
    ref = first[:, None] + points[None, :, 0, None] * e[:, None] + points[None, :, 1, None] * f[:, None]  # (nf, nq, 2)
    nf = len(pair)
    si, oj = i[pair], j[pair]
    shape_s = tri6_shape(ref.reshape(-1, 2)).reshape(nf, nq, 6)
    at = np.einsum("pqn,pni->pqi", shape_s, s.x[si])  # the points on the surface of s
    in_plane, height_s = flat(at, pair)
    paired = np.ones((nf, nq), dtype=bool)
    if curved:
        slope = tri6_grad(ref.reshape(-1, 2)).reshape(nf, nq, 6, 2)
        out_s = np.cross(np.einsum("pqn,pni->pqi", slope[..., 0], s.x[si]), np.einsum("pqn,pni->pqi", slope[..., 1], s.x[si]))
        stretch = np.linalg.norm(out_s, axis=2)
        # where to begin on the other triangle: its flat answer, or its middle when it is seen edge-on from this one
        with np.errstate(over="ignore", invalid="ignore"):
            begin = _reference(in_plane, plane_o[pair, :3])
        begin = np.where(np.isfinite(begin) & (np.abs(begin) <= _FAR_START), begin, 1.0 / 3.0)
        partner, paired = _invert(in_plane, plane_o[pair], begin, o.size[oj])
        paired &= found[pair, None] & (np.minimum(partner.min(axis=2), 1.0 - partner.sum(axis=2)) >= -PARTNER_REACH)
        # the two surfaces face each other at a point or not: their own normals there, not those of the flat triangles
        slope = tri6_grad(partner.reshape(-1, 2)).reshape(nf, nq, 6, 2)
        out_o = np.cross(np.einsum("pqn,pni->pqi", slope[..., 0], o.x[oj]), np.einsum("pqn,pni->pqi", slope[..., 1], o.x[oj]))
        length = stretch * np.linalg.norm(out_o, axis=2)
        facing = np.einsum("pqi,pqi->pq", out_s, out_o) < -OPPOSED_ANGLE_COSINE * np.where(length > 0.0, length, np.inf)
    else:
        partner = _reference(in_plane, plane_o[pair, :3])
        stretch = (2.0 * s.area[si])[:, None]
        facing = np.ones((nf, nq), dtype=bool)  # two flat triangles: settled before the cut (``_near``)
    shape_o = tri6_shape(partner.reshape(-1, 2)).reshape(nf, nq, 6)
    # area that does not face the other side is not there for it; a point with no partner stays, and is counted as left out
    full = np.where(facing | ~paired, (2.0 * share)[:, None] * weights[None, :] * stretch, 0.0)
    gap = np.einsum("pqn,pn->pq", shape_o, height_o[pair]) - height_s
    size = np.maximum(s.size[si], o.size[oj])
    front = GAP_TOLERANCE * size
    behind = np.minimum(front, BEHIND_SHARE * np.minimum(s.depth[si], o.depth[oj]))
    in_front = paired & facing & (gap >= -behind[:, None])
    touching = in_front & (gap <= front[:, None])
    # what the curved shape of the two triangles explains of a distance: it is measured along the flat normal of s,
    # which makes it longer where the surface is turned against that normal
    slack = CURVED_SLACK * (s.bulge[si] + o.bulge[oj]) / np.maximum(np.cos(s.turn[si]), _STEEPEST)
    return _Cut(si, oj, pair, ref, full, touching, in_front, shape_s, shape_o, gap, size, slack, i, j, polygon, count)


def _inside(points: np.ndarray, polygon: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Whether points (r, nq, 2) lie in polygons (r, room, 2) of ``count`` (r,) corners: an odd number of crossings."""
    room = polygon.shape[1]
    k = np.arange(room)[None, :]
    nxt = np.where(k + 1 < count[:, None], k + 1, 0)
    end = np.take_along_axis(polygon, nxt[:, :, None], axis=1)
    live = (k < count[:, None])[:, None, :]
    px, py = points[..., 0, None], points[..., 1, None]  # (r, nq, 1)
    ax, ay, bx, by = polygon[:, None, :, 0], polygon[:, None, :, 1], end[:, None, :, 0], end[:, None, :, 1]
    rise = by - ay
    crossing = ((ay > py) != (by > py)) & (px < ax + (py - ay) * (bx - ax) / np.where(rise == 0.0, 1.0, rise))
    return (crossing & live).sum(axis=2) % 2 == 1


def _nearer_surfaces(cuts: list[_Cut], label_o: np.ndarray) -> list[np.ndarray]:
    """For every integration point of every cut, whether another surface lies nearer in front of it.

    Pieces of one triangle of s that belong to different pieces of solid can lie over each other: a pad between two
    blocks, seen from one block, covers the other block. A point of a piece is then taken by the nearer surface:
    it is marked here when a piece of another solid holds it and that piece lies nearer than the point's own partner
    (its mean distance against the distance at the point, by more than round-off). The nearer surface hides by its
    distance alone: whether it counts as touching the triangle itself, by the sizes of those two, does not matter, or
    the two sides of a contact would disagree about a part between them when their elements differ in size. Only
    triangles of s with more than one piece of solid in front are looked at, so two parts that touch cost nothing.
    """
    marks = [np.zeros(c.touching.shape, dtype=bool) for c in cuts]
    room = max(c.polygon.shape[1] for c in cuts)
    # every pair of every cut: its triangle of s, the solid of its partner, its polygon and its mean distance
    pair_s, pair_label, polygon, corners, distance, has = [], [], [], [], [], []
    for c in cuts:
        m = len(c.pair_s)
        counted = np.where(c.in_front, np.abs(c.full), 0.0)
        area = np.bincount(c.pair, weights=counted.sum(axis=1), minlength=m)
        far = np.bincount(c.pair, weights=(counted * np.abs(c.gap)).sum(axis=1), minlength=m)
        pair_s.append(c.pair_s)
        pair_label.append(label_o[c.pair_o])
        polygon.append(np.pad(c.polygon, ((0, 0), (0, room - c.polygon.shape[1]), (0, 0))))
        corners.append(c.corners)
        has.append(area > 0.0)
        distance.append(far / np.where(area > 0.0, area, 1.0))
    pair_s, pair_label, polygon, corners, distance, has = (np.concatenate(v) for v in (pair_s, pair_label, polygon, corners, distance, has))
    solids = np.unique(np.column_stack([pair_s[has], pair_label[has]]), axis=0)
    triangle, met = np.unique(solids[:, 0], return_counts=True)
    contested = triangle[met > 1]
    if not contested.size:
        return marks
    near = np.flatnonzero(has & np.isin(pair_s, contested))  # the pieces that may take points from others
    # Where each of them lies in the reference triangle of its s: the middle of its corners and how far they reach
    # from it. A point is compared only with the pieces whose middle is within their reach of it, found with a tree
    # per class of reach (as ``_candidates`` does), so a triangle cut into many pieces costs what its pieces
    # overlap, not every piece against every other.
    live = np.arange(room)[None, :] < corners[near][:, None]
    middle = np.where(live[..., None], polygon[near], 0.0).sum(axis=1) / corners[near][:, None]
    reach = np.where(live, np.linalg.norm(polygon[near] - middle[:, None], axis=2), 0.0).max(axis=1)
    spot = np.column_stack([_APART * np.searchsorted(contested, pair_s[near]), middle])
    smallest = max(float(reach.min()), float(reach.max()) * 2.0**-_REACH_CLASSES, _TINY)
    octave = np.floor(np.log2(np.maximum(reach, smallest) / smallest)).astype(np.int64)
    classes = []
    for k in np.unique(octave):
        members = np.flatnonzero(octave == k)
        classes.append((near[members], cKDTree(spot[members]), float(reach[members].max())))
    for c, mark in zip(cuts, marks, strict=True):
        fan, q = np.nonzero(c.touching & np.isin(c.s, contested)[:, None])  # only a point that touches can be taken
        if not fan.size:
            continue
        point = c.ref[fan, q]
        at = np.column_stack([_APART * np.searchsorted(contested, c.s[fan]), point])
        far, round_off, own = np.abs(c.gap[fan, q]), GAP_ROUND_OFF * c.size[fan], label_o[c.o[fan]]
        for begin in range(0, len(fan), SEARCH_BLOCK):
            points = cKDTree(at[begin:begin + SEARCH_BLOCK])
            for pieces, tree, radius in classes:
                found = tree.sparse_distance_matrix(points, radius, output_type="ndarray")
                k, p = begin + found["j"], pieces[found["i"]]
                keep = (pair_label[p] != own[k]) & (distance[p] + round_off[k] < far[k])
                k, p = k[keep], p[keep]
                for lo in range(0, len(k), SCREEN_CHUNK):
                    kk, pp = k[lo:lo + SCREEN_CHUNK], p[lo:lo + SCREEN_CHUNK]
                    hit = _inside(point[kk, None, :], polygon[pp], corners[pp])[:, 0]
                    mark[fan[kk[hit]], q[kk[hit]]] = True
    return marks


def _runs(i: np.ndarray, limit: int) -> Iterator[tuple[int, int]]:
    """Ranges of a sorted array of at least ``limit`` entries each (the last may be shorter) that end where it changes."""
    change = np.append(np.flatnonzero(np.diff(i)) + 1, len(i))
    begin = 0
    while begin < len(i):
        end = int(change[min(np.searchsorted(change, begin + limit), len(change) - 1)])
        yield begin, end
        begin = end


def _pieces(s: _Triangles, o: _Triangles) -> Iterator[_Pieces]:
    """Cut the triangles of ``s`` along those of ``o`` and put integration points on the pieces, some pairs at a time."""
    for i_all, j_all in _near(s, o):
        for begin, end in _runs(i_all, PAIR_CHUNK):
            i, j = i_all[begin:end], j_all[begin:end]
            curved = s.bent[i] | o.bent[j]
            cuts = [c for c in (_cut(s, o, i[~curved], j[~curved], False), _cut(s, o, i[curved], j[curved], True)) if c is not None]
            if not cuts:
                continue
            for c, nearer in zip(cuts, _nearer_surfaces(cuts, o.label), strict=True):
                weight = np.where(c.touching & ~nearer, c.full, 0.0)
                yield _Pieces(c.s, c.o, weight, c.shape_s, c.shape_o, c.gap, np.where(c.touching, 0.0, c.full).sum(axis=1),
                              np.where(c.touching & nearer, c.full, 0.0).sum(axis=1),
                              np.where(c.touching, np.inf, np.abs(c.gap)).min(axis=1), c.size, c.slack)


# ------------------------------------------------------------------ the interface of two face sets
@dataclass(eq=False)
class Interface:
    """Where two face sets lie against each other, integrated: all a conductance needs but its value."""

    n: int  # nodes of the mesh
    faces_a: tuple[int, ...]
    faces_b: tuple[int, ...]
    G: sp.csr_matrix  # (n, n) m^2: int (N_a - N_b)(N_a - N_b) dA; times a conductance it is the matrix of the term
    side_a: np.ndarray  # (n,) m^2: int N_a dA over the area that found a partner
    side_b: np.ndarray  # (n,) m^2: int N_b dA over the same area
    area_a: float  # m^2 of all the triangles of side a
    area_b: float
    matched_a: float  # m^2 of side a that lies against side b, measured on a
    matched_b: float  # m^2 of side b that lies against side a, measured on b
    links: np.ndarray  # (m, 2) a node of a and a node of b for every pair of triangles that touch
    #: Triangles of the mesh (rows of ``mesh.tris``) on side a, and on side b, that found a partner.
    tri_a: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    tri_b: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    #: Area (m^2, measured on a and on b) that faces the other side within reach of its triangles and is not
    #: counted: farther in front than ``GAP_TOLERANCE``, or farther behind than ``BEHIND_SHARE`` allows.
    left_out_a: float = 0.0
    left_out_b: float = 0.0
    #: Area (m^2) that would count but lies behind a nearer surface of another part.
    screened_a: float = 0.0
    screened_b: float = 0.0
    #: Largest distance (m) between the two sides where they count as touching, and the same as a share of the size
    #: of the larger triangle there (to be read against ``GAP_TOLERANCE``).
    largest_gap: float = 0.0
    gap_share: float = 0.0
    #: The largest such share after taking off what the curved shape of the two triangles explains (how far their
    #: mid-side nodes lie out of the planes of their corners): above ``GAP_ROUND_OFF`` the faces are really apart.
    open_share: float = 0.0
    #: Smallest distance (m) between the two sides where area was left out; infinite when none was.
    nearest_left_out: float = float("inf")
    #: The bodies of the mesh on each side.
    bodies_a: tuple[int, ...] = ()
    bodies_b: tuple[int, ...] = ()
    #: Area (m^2) of the triangles handed in for side a, and for side b, that is no surface: two bodies share their
    #: nodes there (``inner_triangles``). It is in none of the other figures.
    inner_a: float = 0.0
    inner_b: float = 0.0

    @property
    def area(self) -> float:
        """Area that conducts, m^2: the mean of what the two sides measure (the same on flat faces)."""
        return 0.5 * (self.matched_a + self.matched_b)

    @property
    def touches(self) -> bool:
        """Both sides found area that lies against the other. One side alone is no contact: where a part between the
        two hides them from each other, it hides them from both sides."""
        return min(self.matched_a, self.matched_b) > 0.0

    @property
    def left_out(self) -> float:
        """Area left out by the rules of touching, m^2: the mean of what the two sides measure."""
        return 0.5 * (self.left_out_a + self.left_out_b)

    @property
    def screened(self) -> float:
        """Area that lies behind a nearer surface of another part, m^2: the mean of what the two sides measure."""
        return 0.5 * (self.screened_a + self.screened_b)

    @property
    def share_a(self) -> float:
        """Share of the area of side a that lies against side b. Never above 1: the pieces and the whole triangles
        are two integration rules for the same area, and on triangles that are not flat they differ a little."""
        return min(1.0, self.matched_a / self.area_a) if self.area_a > 0.0 else 0.0

    @property
    def share_b(self) -> float:
        return min(1.0, self.matched_b / self.area_b) if self.area_b > 0.0 else 0.0


def _scatter(n: int, conn: np.ndarray, blocks: np.ndarray) -> sp.csr_matrix:
    m = conn.shape[1]
    rows = np.broadcast_to(conn[:, :, None], (len(conn), m, m)).ravel()
    cols = np.broadcast_to(conn[:, None, :], (len(conn), m, m)).ravel()
    return sp.coo_matrix((blocks.ravel(), (rows, cols)), shape=(n, n)).tocsr()


def solid_labels(mesh: Mesh) -> np.ndarray:
    """One number per tetrahedron for the piece of solid it is in: a body, within a part of the mesh that shares nodes."""
    part = separate_groups(mesh)[1].astype(np.int64)
    body = mesh.tet_body.astype(np.int64)
    return part * (int(body.max(initial=0)) + 1) + body


def _curved_areas(x: np.ndarray) -> np.ndarray:
    """Areas (m^2) of TRI6 triangles with node coordinates (nt, 6, 3), integrated over their curved surface."""
    points, weights = tri_rule_degree(PIECE_RULE_DEGREE)
    slope = tri6_grad(points)
    t1, t2 = np.einsum("qn,tni->tqi", slope[..., 0], x), np.einsum("qn,tni->tqi", slope[..., 1], x)
    return np.linalg.norm(np.cross(t1, t2), axis=2) @ weights


def inner_triangles(mesh: Mesh) -> np.ndarray:
    """Which rows of ``mesh.tris`` are no surface (n_tris, bool): their three corners are a face of two tetrahedra.

    Where two bodies share their nodes, the face between them is in ``mesh.tris``: once per side for a conformal
    interface, once, on the lower body, for a face glued in the CAD file. Either way there is solid on both sides of
    it: nothing lies against such a triangle, no fluid touches it, and what lies beyond it is another body's affair.
    """
    out = np.zeros(mesh.n_tris, dtype=bool)
    bodies = mesh.body_ids()
    if bodies.size < 2:
        return out
    used = np.zeros(mesh.n_nodes, dtype=np.int64)
    for b in bodies:
        used[np.unique(mesh.tets[mesh.tet_body == b, :4])] += 1
    shared = np.flatnonzero(used > 1)
    if shared.size == 0:
        return out
    number = np.full(mesh.n_nodes, -1, dtype=np.int64)
    number[shared] = np.arange(shared.size)

    def keys(corners: np.ndarray) -> np.ndarray:
        """One number per triangle of shared nodes; -1 when a corner is not shared."""
        c = np.sort(number[corners], axis=-1)
        return np.where(c[..., 0] < 0, -1, (c[..., 0] * shared.size + c[..., 1]) * shared.size + c[..., 2])

    near = mesh.tets[(number[mesh.tets[:, :4]] >= 0).sum(axis=1) >= 3]
    found, count = np.unique(keys(near[:, TET_FACES[:, :3]]).ravel(), return_counts=True)
    return np.isin(keys(mesh.tris[:, :3]), found[(count == 2) & (found >= 0)])


def _bystanders(mesh: Mesh, tri_a: np.ndarray, tri_b: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """Surface triangles on neither side that lie near the two sides: what could sit between them."""
    both = np.concatenate([tri_a, tri_b])
    rest = np.setdiff1d(np.flatnonzero(~inner), both)
    if not both.size or not rest.size:
        return rest[:0]
    x = mesh.nodes[mesh.tris[both, :3]]
    low, high = x.min(axis=(0, 1)), x.max(axis=(0, 1))
    pad = float(np.linalg.norm(x.max(axis=1) - x.min(axis=1), axis=1).max())  # no gap that counts is wider than a triangle
    y = mesh.nodes[mesh.tris[rest, :3]]
    return rest[((y.max(axis=1) >= low - pad) & (y.min(axis=1) <= high + pad)).all(axis=1)]


def _interface(mesh: Mesh, tri_a: np.ndarray, tri_b: np.ndarray, label: np.ndarray | None = None,
               inner: np.ndarray | None = None) -> Interface:
    """Integrate the interface of two sets of surface triangles (rows of ``mesh.tris``) that share no nodes there.

    Every other surface triangle near the two sides is looked at as well: where a third part lies between them, the
    nearer surface is the partner and the area behind it is not matched (``Interface.screened``). Triangles with
    solid on both sides (``inner_triangles``) are no surface: they take no part, on either side or between, and their
    area is handed back (``Interface.inner_a``, ``inner_b``).
    """
    from fea.fem import thermal

    n = mesh.n_nodes
    label = solid_labels(mesh) if label is None else label
    inner = inner_triangles(mesh) if inner is None else inner
    tri = [np.asarray(tri_a, dtype=np.int64), np.asarray(tri_b, dtype=np.int64)]
    buried = [float(_curved_areas(mesh.nodes[mesh.tris[t[inner[t]]]]).sum()) for t in tri]
    tri = [t[~inner[t]] for t in tri]
    sides = [_Triangles.of(mesh, t, label) for t in tri]
    others = _Triangles.of(mesh, _bystanders(mesh, *tri, inner), label)
    G = sp.csr_matrix((n, n))
    integral = [np.zeros(n), np.zeros(n)]
    matched, left_out, screened = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
    largest_gap = gap_share = open_share = 0.0
    nearest_left_out = float("inf")
    links = []
    met = [np.zeros(len(t), dtype=bool) for t in tri]
    for turn in (0, 1):
        s, partner = sides[turn], sides[1 - turn]
        for p in _pieces(s, partner.with_more(others)):
            mine = p.o < len(partner)  # the rest are other parts, here only for what they hide
            if not mine.any():
                continue
            ps, po, weight, shape_s, shape_o = p.s[mine], p.o[mine], p.weight[mine], p.shape_s[mine], p.shape_o[mine]
            left_out[turn] += float(p.left_out[mine].sum())
            screened[turn] += float(p.screened[mine].sum())
            nearest_left_out = min(nearest_left_out, float(p.nearest_miss[mine].min()))
            apart = np.abs(p.gap[mine])
            counted = weight != 0.0
            used = counted.any(axis=1)
            if not used.any():
                continue
            ps, po, weight, shape_s, shape_o, apart, counted = ps[used], po[used], weight[used], shape_s[used], shape_o[used], apart[used], counted[used]
            size, slack = p.size[mine][used][:, None], p.slack[mine][used][:, None]
            largest_gap = max(largest_gap, float(apart[counted].max()))
            gap_share = max(gap_share, float((apart / size)[counted].max()))
            open_share = max(open_share, float((np.maximum(apart - slack, 0.0) / size)[counted].max()))
            met[turn][ps] = True
            met[1 - turn][po] = True
            jump = np.concatenate([shape_s, -shape_o], axis=2)  # (np, nq, 12): T_s - T_o at the points
            conn = np.hstack([s.tris[ps], partner.tris[po]])
            G = G + _scatter(n, conn, np.einsum("pq,pqi,pqj->pij", weight, jump, jump))
            integral[turn] += np.bincount(s.tris[ps].ravel(), weights=np.einsum("pq,pqi->pi", weight, shape_s).ravel(), minlength=n)
            integral[1 - turn] += np.bincount(partner.tris[po].ravel(), weights=np.einsum("pq,pqi->pi", weight, shape_o).ravel(), minlength=n)
            matched[turn] += float(weight.sum())
            links.append(np.column_stack([s.tris[ps, 0], partner.tris[po, 0]])[:, ::1 if turn == 0 else -1])
    G = thermal._symmetric_global(0.5 * G)
    links = np.unique(np.vstack(links), axis=0) if links else np.zeros((0, 2), dtype=np.int64)
    faces = [tuple(int(f) for f in np.unique(mesh.tri_face[t])) for t in tri]
    bodies = [tuple(int(b) for b in np.unique(mesh.tet_body[mesh.tri_tet[t]])) for t in tri]
    return Interface(
        n, faces[0], faces[1], G, 0.5 * integral[0], 0.5 * integral[1], float(_curved_areas(sides[0].x).sum()),
        float(_curved_areas(sides[1].x).sum()), matched[0], matched[1], links.astype(np.int64), tri[0][met[0]], tri[1][met[1]],
        left_out[0], left_out[1], screened[0], screened[1], largest_gap, gap_share, open_share, nearest_left_out, bodies[0], bodies[1],
        buried[0], buried[1])


def find_interface(mesh: Mesh, faces_a: Sequence[int], faces_b: Sequence[int]) -> Interface:
    """Integrate the interface of two face sets of a mesh that share no nodes there (see the module text).

    Nothing is refused here: face sets that do not touch give an interface of no area.
    """
    ids_a, ids_b = [int(i) for i in faces_a], [int(i) for i in faces_b]
    face = _interface(mesh, mesh.face_tris(ids_a), mesh.face_tris(ids_b))
    face.faces_a, face.faces_b = tuple(ids_a), tuple(ids_b)
    return face


class Gap(NamedTuple):
    """The largest distance found between two faces where they count as touching."""

    largest: float  # m
    share: float  # of the size of the larger triangle there, to be read against ``GAP_TOLERANCE``
    open_share: float  # the same after what the curved shape of the triangles explains; above ``GAP_ROUND_OFF``: really apart


def touching_shares(mesh: Mesh, part: np.ndarray,
                    candidates: np.ndarray | None = None) -> tuple[np.ndarray, dict[tuple[int, int], float], dict[tuple[int, int], Gap]]:
    """Where parts of a mesh that share no nodes lie against each other.

    ``part`` (n_tris,) labels the part every surface triangle belongs to; only triangles of different parts are
    reported, and where two other surfaces lie in front of a triangle the nearer one counts. ``candidates`` marks the
    triangles to look at (default: all that are a surface, see ``inner_triangles``). Returns the share (n_tris,) of
    each triangle's area that lies against a
    triangle of another part, the area (m^2) per pair of CAD faces ``(face, other face)`` with the lower id first,
    and for the same pairs the largest distance found between the two faces (``Gap``).
    """
    share = np.zeros(mesh.n_tris)
    which = np.flatnonzero(~inner_triangles(mesh) if candidates is None else candidates)
    if which.size == 0 or np.unique(part[which]).size < 2:
        return share, {}, {}
    body = mesh.tet_body.astype(np.int64)
    solid = np.zeros(mesh.n_tets, dtype=np.int64)
    solid[mesh.tri_tet] = np.asarray(part, dtype=np.int64) * (int(body.max()) + 1) + body[mesh.tri_tet]
    t = _Triangles.of(mesh, which, solid)
    own = np.asarray(part)[which]
    covered = np.zeros(which.size)
    pairs: dict[tuple[int, int], float] = {}
    gaps: dict[tuple[int, int], Gap] = {}
    for p in _pieces(t, t):
        apart = own[p.s] != own[p.o]  # two bodies of one part are compared only for what they hide
        if not apart.any():
            continue
        weight = p.weight[apart]
        area = weight.sum(axis=1)
        covered += np.bincount(p.s[apart], weights=area, minlength=which.size)
        face_s, face_o = mesh.tri_face[which[p.s[apart]]], mesh.tri_face[which[p.o[apart]]]
        far = np.where(weight != 0.0, np.abs(p.gap[apart]), 0.0)
        size, slack = p.size[apart][:, None], p.slack[apart][:, None]
        seen = np.column_stack([far.max(axis=1), (far / size).max(axis=1), (np.maximum(far - slack, 0.0) / size).max(axis=1)])
        both, inverse = np.unique(np.column_stack([face_s, face_o]), axis=0, return_inverse=True)
        total = np.bincount(inverse.reshape(-1), weights=area, minlength=len(both))
        worst = np.zeros((len(both), 3))
        np.maximum.at(worst, inverse.reshape(-1), seen)
        for (fs, fo), value, gap in zip(both.tolist(), total, worst, strict=True):
            key = (min(fs, fo), max(fs, fo))
            if value > 0.0:
                old = gaps.get(key, Gap(0.0, 0.0, 0.0))
                gaps[key] = Gap(*(max(a, float(b)) for a, b in zip(old, gap, strict=True)))
            if fs < fo and value > 0.0:  # every pair of triangles is met twice, once from each side
                pairs[key] = pairs.get(key, 0.0) + float(value)
    whole = _curved_areas(t.x)
    share[which] = np.clip(covered / np.where(whole > 0.0, whole, 1.0), 0.0, 1.0)
    return share, pairs, {key: gaps[key] for key in pairs}


# ------------------------------------------------------------------ the contacts of a study
@dataclass(eq=False)
class ThermalContact:
    """One contact of a study as the conduction equations hold it.

    A bonded contact with no conductance whose side holds bodies that differ in conductivity, or in the depth of
    their elements at the interface, is held as several of these, one per pair of bodies, each with its own
    conductance (``pieces`` says how many).
    """

    index: int  # position in ``StudySpec.contacts``
    kind: str  # bonded, frictionless or frictional
    interface: Interface
    conductance: float  # W/(m^2 K), the value in the equations
    perfect: bool  # True: a bonded contact with no conductance given, held by ``perfect_conductance``
    pieces: int = 1  # interfaces that this contact of the study is held as
    #: For perfect contact, what the conductance means on this mesh (``perfect_basis``): how many times shallower
    #: than the mean the shallowest element at the interface is, and how flat the elements of the coarser side are.
    shallowest: float = 1.0
    flat: float = 0.0
    #: Faces that the contact of the study names and of which no area lies against the other side (``idle_faces``).
    idle: tuple[int, ...] = ()

    @property
    def K(self) -> sp.csr_matrix:
        """The matrix this contact adds to the conduction matrix, W/K."""
        return self.conductance * self.interface.G

    def heat(self, temperature: np.ndarray) -> float:
        """Heat (W) that crosses from faces_a to faces_b at these temperatures; negative when it goes the other way."""
        return self.conductance * float((self.interface.side_a - self.interface.side_b) @ temperature)

    @property
    def name(self) -> str:
        """The contact as a message names it, with its two bodies when the contact of the study is held in pieces."""
        if self.pieces == 1:
            return f"contacts[{self.index}]"
        return (f"contacts[{self.index}] ({_bodies_text(self.interface.bodies_a)} to {_bodies_text(self.interface.bodies_b)})")

    def record(self, temperature: np.ndarray | None = None) -> dict[str, Any]:
        """The contact as a result holds it (plain numbers), with the heat that crosses when temperatures are given.

        ``largest_gap`` (m) is the largest distance found between the two sides where they count as touching and
        ``largest_gap_share`` the same as a share of the element size, to be read against ``gap_limit_share``.
        ``left_out`` (m^2) faces the other side within reach of its triangles and lies too far apart to count;
        ``screened`` (m^2) lies behind a nearer part; ``inside_a_part`` (m^2) of the faces named is no surface, because
        two bodies share their nodes there. For perfect contact, ``jump_share`` is the temperature jump as a share of
        the difference across the shallowest element at the interface, on the side that sets the conductance, and
        ``flatness`` how flat the elements of the coarser side are (``perfect_basis``).
        """
        face = self.interface
        row: dict[str, Any] = {
            "contact": self.index, "kind": self.kind, "faces_a": list(face.faces_a), "faces_b": list(face.faces_b),
            "bodies_a": list(face.bodies_a), "bodies_b": list(face.bodies_b),
            "conductance": float(self.conductance), "basis": "perfect contact" if self.perfect else "given",
            "area": float(face.area), "matched_share_a": float(face.share_a), "matched_share_b": float(face.share_b),
            "largest_gap": float(face.largest_gap), "largest_gap_share": float(face.gap_share), "gap_limit_share": GAP_TOLERANCE,
            "left_out": float(face.left_out), "screened": float(face.screened), "inside_a_part": float(face.inner_a + face.inner_b),
        }
        if self.perfect:
            row.update(jump_share=self.shallowest / PERFECT_CONTACT_FACTOR, flatness=float(self.flat))
        if temperature is not None and face.area > 0.0:
            mean_a, mean_b = float(face.side_a @ temperature) / face.area, float(face.side_b @ temperature) / face.area
            row.update(heat=self.heat(temperature), temperature_a=mean_a, temperature_b=mean_b)
        return row


def _names(ids: Sequence[int]) -> str:
    ids = sorted(ids)
    return f"{'face' if len(ids) == 1 else 'faces'} {', '.join(map(str, ids))}"


def _bodies_text(ids: Sequence[int]) -> str:
    ids = sorted(ids)
    return f"{'body' if len(ids) == 1 else 'bodies'} {', '.join(map(str, ids))}"


def _length_text(length: float) -> str:
    return f"{length * 1e3:.3g} mm"


def _shared(mesh: Mesh, faces_a: Sequence[int], faces_b: Sequence[int]) -> tuple[int, int]:
    """How many nodes two face sets share, and how many the smaller of the two has."""
    a, b = mesh.face_nodes(list(faces_a)), mesh.face_nodes(list(faces_b))
    return int(np.intersect1d(a, b, assume_unique=True).size), int(min(a.size, b.size))


def _bodies(mesh: Mesh, faces: Sequence[int]) -> list[int]:
    """The bodies whose surface the faces are."""
    return [int(b) for b in np.unique(mesh.tet_body[mesh.tri_tet[mesh.face_tris(list(faces))]])]


def touching_rule() -> str:
    """What counts as touching, as one sentence for a message (no full stop)."""
    angle = float(np.degrees(np.arccos(OPPOSED_ANGLE_COSINE)))
    return (f"Faces count as lying against each other where they face each other within {angle:.3g} degrees of opposed and are closer "
            f"than {GAP_TOLERANCE:g} of an element size, measured along the normal")


def _gap_text(largest: float, share: float) -> str:
    """The largest distance found between two faces that count as touching, in words (no full stop)."""
    if share <= GAP_ROUND_OFF:
        return "no distance between them was found"
    return f"the largest distance found between them is {_length_text(largest)}, {100.0 * share:.2g} % of an element size"


def contact_refusal(contact: Any, mesh: Mesh | None = None, faces_a: Sequence[int] | None = None, faces_b: Sequence[int] | None = None, *,
                    touching: bool = False, found: list[Interface] | None = None) -> tuple[str, str, str] | None:
    """Why the heat across one contact cannot be worked out, as (code, what is wrong with it, hint), or None.

    The second entry goes on after the name of the contact ("contact 0 ..."). Without the mesh only the contact itself
    is judged; ``faces_a`` and ``faces_b`` are its face ids when the caller has settled them (default: those of the
    contact, if they are ids). With ``touching`` the faces are also looked at: they must lie against each other
    somewhere, with no other part between them. What is looked at, in this order:

    * Faces that share nodes are one mesh there, and the temperature cannot jump: a conductance, or a contact that
      can part, has no meaning on them and is refused, not left out without a word (``contact_on_shared_nodes``).
    * Two faces of one body, or a body with faces on both sides of the contact (one contact over two joints of a
      stack): heat inside a body is conducted by its elements (``contact_same_body``).
    * A contact that can part (frictionless or frictional) has no perfect thermal contact: it must give a
      conductance (``contact_conductance_missing``). This is all that can be said without the mesh.
    * With ``touching``: ``contact_faces_apart``, or ``contact_faces_covered`` when another part lies between. The
      interface that was worked out for this is appended to ``found``, for a caller that goes on with it
      (``faces_remarks``).
    """
    missing = None
    if contact.kind != "bonded" and contact.conductance is None:
        missing = ("contact_conductance_missing",
                   f"is {contact.kind} and gives no conductance: faces that can part are not in perfect thermal contact, so nothing says "
                   "how much heat crosses them",
                   "give the contact a conductance, the heat flow per area and per kelvin across the joint (1 over its contact resistance), "
                   "or make it bonded for perfect thermal contact")
    if faces_a is None or faces_b is None:
        if getattr(contact.faces_a, "by", None) != "id" or getattr(contact.faces_b, "by", None) != "id":
            return missing
        faces_a, faces_b = contact.faces_a.ids, contact.faces_b.ids
    if mesh is None or not len(faces_a) or not len(faces_b):
        return missing
    common, smaller = _shared(mesh, faces_a, faces_b)
    if common and (contact.conductance is not None or contact.kind != "bonded"):
        what = f"gives a conductance of {contact.conductance:g} W/(m^2 K)" if contact.conductance is not None else f"is {contact.kind}"
        # the way out depends on what the contact says: no hint names a step that is refused next, or one already taken
        own_nodes = "mesh the bodies with mesh.conformal_interfaces false, so that each side has its own nodes"
        one_piece = "bodies that share their nodes conduct as one piece"
        if contact.conductance is None:
            hint = (f"make the contact bonded: {one_piece}. Or {own_nodes}, and give the contact a conductance, which a contact that "
                    "can part needs")
        elif contact.kind == "bonded":
            hint = f"{own_nodes}, or leave the conductance out: {one_piece}"
        else:
            hint = f"{own_nodes}, or leave the conductance out and make the contact bonded: {one_piece}"
        return ("contact_on_shared_nodes",
                f"{what}, and its two sides share {common} of {smaller} nodes: they are one mesh there, so the temperature cannot differ "
                "across it", hint)
    both = sorted(set(_bodies(mesh, faces_a)) & set(_bodies(mesh, faces_b)))
    if both and common < smaller:
        mine_a, mine_b = ([int(f) for f in side if both[0] in _bodies(mesh, [f])] for side in (faces_a, faces_b))
        if len(mine_a) == len(faces_a) and len(mine_b) == len(faces_b):
            return ("contact_same_body",
                    f"joins {_names(faces_a)} and {_names(faces_b)}, which are both faces of body {both[0]}: heat inside a body is "
                    "conducted by its own elements, and a contact between two of its faces would be a second path that is not there",
                    "name faces of two different bodies, or remove the contact")
        # other bodies are named as well, as in one contact for two joints of a stack: said as it is, with the way out
        return ("contact_same_body",
                f"joins {_names(faces_a)} and {_names(faces_b)}, and body {both[0]} has faces on both sides ({_names(mine_a)} on the "
                f"first, {_names(mine_b)} on the second): the two sides of one contact must belong to different bodies, because heat "
                "inside a body is conducted by its own elements",
                "give each joint a contact of its own: one contact for each pair of bodies that touch, with faces of the one body on "
                "its first side and faces of the other on its second")
    if missing is not None:
        return missing
    if touching and common < smaller:
        face = find_interface(mesh, faces_a, faces_b)
        if found is not None:
            found.append(face)
        if not face.touches:
            return _apart(face)
    return None


def _apart(face: Interface) -> tuple[str, str, str]:
    """The refusal of a contact whose faces do not touch, or touch only through another part."""
    for mine, other, inner, area in ((face.faces_a, face.faces_b, face.inner_a, face.area_a), (face.faces_b, face.faces_a, face.inner_b, face.area_b)):
        if inner > 0.0 and not area > 0.0:
            return ("contact_faces_covered",
                    f"joins {_names(face.faces_a)} and {_names(face.faces_b)}, but {_names(mine)} {'lies' if len(mine) == 1 else 'lie'} "
                    f"inside a part over all of {'its' if len(mine) == 1 else 'their'} area ({_area_text(inner)}): the bodies on the two "
                    "sides share their nodes there, so there is solid on both sides and nothing lies against it. Heat passes through the "
                    "body that lies in front, not from the one face to the other",
                    f"name the outer face of the body that lies in front instead, the one that lies against {_names(other)}")
    if face.screened > 0.0:
        return ("contact_faces_covered",
                f"joins {_names(face.faces_a)} and {_names(face.faces_b)}, which face each other, but another part lies between them "
                f"over all of that area ({_area_text(face.screened)}): heat passes through that part, not from the one face to the other",
                "give the study one contact between each of the two faces and the part that lies between them instead")
    seen = (f" (where one lies over the other they are at least {_length_text(face.nearest_left_out)} apart)"
            if np.isfinite(face.nearest_left_out) else "")
    return ("contact_faces_apart",
            f"joins {_names(face.faces_a)} and {_names(face.faces_b)}, which do not lie against each other anywhere{seen}, so no heat can "
            "cross",
            f"name the faces that touch: faces count as touching where they face each other and lie closer than {GAP_TOLERANCE:g} of an "
            "element size, measured along the normal, with no other part between them")


def refusal(study: StudySpec, mesh: Mesh | None = None) -> tuple[str, str, str] | None:
    """Why the heat across a contact of this study cannot be worked out, as (code, reason, hint), or None.

    The first contact that ``contact_refusal`` refuses, named. Whether the faces touch is not looked at here: that
    takes the interface itself, which ``assemble_contacts`` works out and refuses by name.
    """
    for k, c in enumerate(study.contacts):
        problem = contact_refusal(c, mesh)
        if problem is not None:
            code, what, hint = problem
            return code, f"contact {k} {what}", f"contacts[{k}]: {hint}"
    return None


def element_depth(mesh: Mesh, tri: np.ndarray) -> float:
    """Mean depth (m), normal to the surface, of the tetrahedra behind surface triangles (rows of ``mesh.tris``).

    Three times the volume of a tetrahedron over the area of its surface triangle is its height over that triangle;
    the mean is weighted with the areas.
    """
    corners = mesh.nodes[mesh.tets[mesh.tri_tet[tri], :4]]
    volume = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0
    area, _ = mesh.tri_areas_normals(tri)
    return float(3.0 * volume.sum() / area.sum())


def perfect_conductance(mesh: Mesh, materials: dict[int, Material], interface: Interface) -> float:
    """The conductance (W/(m^2 K)) that stands for perfect contact across an interface.

    ``PERFECT_CONTACT_FACTOR`` times ``k / depth`` of the side where that is smaller: ``k`` the lowest conductivity of
    the bodies on that side and ``depth`` the mean depth, normal to the interface, of the elements behind its triangles
    that found a partner (``element_depth``). ``k / depth`` is the conductance of one element across the interface, so
    under a heat flux the jump left is a ``PERFECT_CONTACT_FACTOR``-th of the temperature difference across that
    element. One value for the whole interface, so a uniform flux crosses it with a uniform jump.
    """
    return perfect_basis(mesh, materials, interface)[0]


def perfect_basis(mesh: Mesh, materials: dict[int, Material], interface: Interface) -> tuple[float, float, float]:
    """``perfect_conductance`` with what it means on this mesh: (conductance, shallowest, flat).

    ``shallowest``: the mean depth of the elements at the interface, on the side that sets the conductance, over the
    depth of the shallowest of them. The jump left is that many ``PERFECT_CONTACT_FACTOR``-ths of the temperature
    difference across the shallowest element; 1 when all are as deep. ``flat``: how stiffly the conductance ties the
    side with the wider triangles, the one that follows the other mesh least: the conductance times the mean width of
    its triangles over its conductivity, over ``PERFECT_CONTACT_FACTOR``. When that side sets the conductance, as it
    does for two sides of one material, this is the width of its triangles over the depth of its elements.
    """
    from fea.fem import thermal

    per_side = []
    for tri in (interface.tri_a, interface.tri_b):
        bodies = np.unique(mesh.tet_body[mesh.tri_tet[tri]])
        k = min(thermal._conductivity(thermal._material_of(materials, int(body))) for body in bodies)
        corners = mesh.nodes[mesh.tets[mesh.tri_tet[tri], :4]]
        volume = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0
        area, _ = mesh.tri_areas_normals(tri)
        mean = float(3.0 * volume.sum() / area.sum())  # ``element_depth``
        width = float((np.sqrt(2.0 * area) * area).sum() / area.sum())
        per_side.append((k / mean, mean / float((3.0 * volume / area).min()), width, k))
    value = PERFECT_CONTACT_FACTOR * min(side[0] for side in per_side)
    shallowest = min(per_side, key=lambda side: side[0])[1]
    _, _, width, k = max(per_side, key=lambda side: (side[2], 1.0 / side[3]))  # the coarser side
    return value, shallowest, value * width / k / PERFECT_CONTACT_FACTOR


def idle_faces(mesh: Mesh, faces_a: Sequence[int], faces_b: Sequence[int], interfaces: Sequence[Interface],
               inner: np.ndarray | None = None) -> tuple[int, ...]:
    """The faces a contact names of which no area lies against the other side: no heat crosses them.

    A face counts when it is a surface with nodes of its own: one that lies inside a part (``inner_triangles``), or
    whose nodes all belong to the other side (one mesh with it), is not listed. ``interfaces`` are those the contact
    is held as.
    """
    inner = inner_triangles(mesh) if inner is None else inner
    out = []
    for ids, others, side in ((faces_a, faces_b, "tri_a"), (faces_b, faces_a, "tri_b")):
        other_nodes = mesh.face_nodes([int(i) for i in others])
        met = {int(f) for face in interfaces for f in np.unique(mesh.tri_face[getattr(face, side)])}
        for f in ids:
            tri = mesh.face_tris([int(f)])
            own = tri[~inner[tri] & ~np.isin(mesh.tris[tri], other_nodes).all(axis=1)]
            if own.size and int(f) not in met:
                out.append(int(f))
    return tuple(sorted(set(out)))


def idle_on_bodies(mesh: Mesh, contacts: Sequence[ThermalContact], bodies: Sequence[int]) -> list[tuple[str, tuple[int, ...]]]:
    """(The name of a contact of the study, its faces of ``bodies`` that lie against nothing of its other side), for
    every contact that has such faces: what a refusal says of bodies that no heat reaches (``idle_faces``)."""
    wanted, out = {int(b) for b in bodies}, {}
    for c in contacts:
        faces = tuple(f for f in c.idle if wanted & {int(b) for b in mesh.tet_body[mesh.tri_tet[mesh.face_tris([f])]]})
        if faces:
            out[f"contacts[{c.index}]"] = faces
    return list(out.items())


def _by_body(mesh: Mesh, materials: dict[int, Material], face: Interface, tri_a: np.ndarray,
             tri_b: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """The two sides of an interface sorted into pairs of bodies, when the bodies of a side do not conduct alike.

    That is when they differ in conductivity, or when the elements of one are deeper at the interface than those of
    another by more than ``UNEVEN_DEPTH``: one conductance for a thin sheet and a thick block would be set by their
    mean depth, and the jump at the sheet would be a far larger share of the difference across it than stated.
    """
    from fea.fem import thermal

    def differ(bodies: Sequence[int], tri: np.ndarray) -> bool:
        if len(bodies) < 2:
            return False
        k = [thermal._conductivity(thermal._material_of(materials, body)) for body in bodies]
        if len(set(k)) > 1:
            return True
        of = mesh.tet_body[mesh.tri_tet[tri]]  # of the triangles that found a partner: a body may have none
        depth = [element_depth(mesh, tri[of == body]) for body in bodies if (of == body).any()]
        return len(depth) > 1 and max(depth) > (1.0 + UNEVEN_DEPTH) * min(depth)

    if not differ(face.bodies_a, face.tri_a) and not differ(face.bodies_b, face.tri_b):
        return None
    body_a, body_b = mesh.tet_body[mesh.tri_tet[tri_a]], mesh.tet_body[mesh.tri_tet[tri_b]]
    return [(tri_a[body_a == p], tri_b[body_b == q]) for p in face.bodies_a for q in face.bodies_b]


def assemble_contacts(mesh: Mesh, study: StudySpec, materials: dict[int, Material]) -> tuple[list[ThermalContact], list[str]]:
    """The contacts of a resolved study that need an interface term, and notes on those that need none.

    Triangles whose nodes all belong to the other side are one mesh with it already and are left out; a bonded
    contact of which nothing else touches adds nothing. Any other contact is integrated over the area where its faces
    lie against each other; a bonded one with no conductance gets ``perfect_conductance``, one value per pair of
    bodies when a side holds bodies that differ in conductivity or in the depth of their elements there. Raises
    ``InputError`` by name for a contact that cannot be honoured (``refusal``), for one whose faces do not touch
    anywhere, and for one whose faces touch only through another part that lies between them.
    """
    problem = refusal(study, mesh)
    if problem is not None:
        code, reason, hint = problem
        raise InputError(f"the heat across a contact cannot be worked out: {reason}", code=code, hint=hint)
    contacts: list[ThermalContact] = []
    notes: list[str] = []
    label = inner = None
    for k, c in enumerate(study.contacts):
        for side in (c.faces_a, c.faces_b):
            if getattr(side, "by", None) != "id":
                raise InputError(f"contact {k} uses a '{getattr(side, 'by', '?')}' face selector", code="unresolved_selector",
                                 hint="resolve the study (fea.core.study.resolve_study) before assembling")
        ids_a, ids_b = [int(i) for i in c.faces_a.ids], [int(i) for i in c.faces_b.ids]
        tri_a, tri_b = mesh.face_tris(ids_a), mesh.face_tris(ids_b)
        common, smaller = _shared(mesh, ids_a, ids_b)
        one_mesh = 0
        if common:
            nodes_a, nodes_b = mesh.face_nodes(ids_a), mesh.face_nodes(ids_b)
            own_a, own_b = ~np.isin(mesh.tris[tri_a], nodes_b).all(axis=1), ~np.isin(mesh.tris[tri_b], nodes_a).all(axis=1)
            one_mesh = int((~own_a).sum() + (~own_b).sum())
            tri_a, tri_b = tri_a[own_a], tri_b[own_b]
        label = solid_labels(mesh) if label is None else label
        inner = inner_triangles(mesh) if inner is None else inner
        whole = _interface(mesh, tri_a, tri_b, label, inner)
        whole.faces_a, whole.faces_b = tuple(ids_a), tuple(ids_b)
        if not whole.touches:
            if one_mesh:
                notes.append(f"contact {k} (bonded) joins faces that share their nodes: the bodies are one mesh there and conduct as one "
                             "piece, and nothing else of the faces named lies against each other, so nothing was added")
                continue
            code, what, hint = _apart(whole)
            raise InputError(f"the heat across a contact cannot be worked out: contact {k} {what}", code=code, hint=f"contacts[{k}]: {hint}",
                             details={"contact": k, "faces_a": ids_a, "faces_b": ids_b})
        perfect = c.conductance is None
        sides = _by_body(mesh, materials, whole, tri_a, tri_b) if perfect else None
        found = [whole] if sides is None else [face for face in (_interface(mesh, a, b, label, inner) for a, b in sides) if face.touches]
        idle = idle_faces(mesh, ids_a, ids_b, found, inner)
        for face in found:
            value, shallowest, flat = perfect_basis(mesh, materials, face) if perfect else (float(c.conductance), 1.0, 0.0)
            contacts.append(ThermalContact(k, c.kind, face, value, perfect, len(found), shallowest, flat, idle))
        if len(found) > 1:
            notes.append(f"contact {k} (bonded, no conductance given) joins bodies that differ in conductivity or in the depth of their "
                         f"elements at the faces: it is held as {len(found)} interfaces, one per pair of bodies, each with the conductance "
                         "that stands for perfect contact between those two")
        if common:
            notes.append(f"contact {k} joins faces that share {common} of {smaller} nodes: where the nodes are shared the bodies conduct "
                         "as one piece, and the rest is joined across the two meshes")
    return contacts, notes


# ------------------------------------------------------------------ what a result says
def _area_text(area: float) -> str:
    return f"{area * 1e4:.4g} cm^2" if area < 1.0 else f"{area:.4g} m^2"


def _flat_text(contact: ThermalContact) -> str:
    """What flat elements at a perfect contact do, as two sentences for a message."""
    return (f"The elements at {contact.name} are flat for perfect contact: its conductance, which is set by the depth of the "
            f"elements, is {contact.flat:.3g} times what the width of the triangles of the coarser side would give (for two sides of one "
            "material, the elements are that many times as wide as deep). The more that is, the more stiffly two meshes that do not "
            "match are tied, and the error near the joint grows: measured against one mesh that shares its nodes, 1.6 to 2.6 times "
            "its error at 2.5 and 2.9 to 9.3 times at 10, where up to 1.25 gave no more than 1.4 times.")


def statement(contact: ThermalContact) -> str:
    """What was assumed about the heat across one contact, in one paragraph for the list of assumptions."""
    face = contact.interface
    where = (f"{_names(face.faces_a)} and {_names(face.faces_b)} lie against each other over {_area_text(face.area)}: "
             f"{100.0 * face.share_a:.3g} % of the first and {100.0 * face.share_b:.3g} % of the second. Heat crosses only there. "
             f"{touching_rule()}; {_gap_text(face.largest_gap, face.gap_share)}")
    between = "" if contact.pieces == 1 else (f", here from {_bodies_text(face.bodies_a)} to {_bodies_text(face.bodies_b)} (the contact "
                                               "joins bodies that differ in conductivity or in the depth of their elements and is held "
                                               f"as {contact.pieces} interfaces)")
    if contact.perfect:
        uneven = ""
        if contact.shallowest > 1.0 + UNEVEN_DEPTH:
            uneven = (f" That depth is the mean over the interface: the shallowest element there is {contact.shallowest:.3g} times less "
                      f"deep, and across it the jump is a {PERFECT_CONTACT_FACTOR / contact.shallowest:.3g}th of the difference.")
        flat = ""
        if contact.flat > FLAT_ELEMENTS_WARN:
            flat = f" {_flat_text(contact)}"
        return (f"contacts[{contact.index}] (bonded, no conductance given) is perfect thermal contact between two meshes that share no "
                f"nodes{between}. It is held by a conductance of {contact.conductance:.4g} W/(m^2 K), {PERFECT_CONTACT_FACTOR:g} times "
                "that of one element of the less conducting side (its conductivity over the depth of the elements at the interface), so a "
                f"temperature jump of a {PERFECT_CONTACT_FACTOR:g}th of the difference across one such element is left.{uneven}{flat} "
                f"{where}.")
    closed = "" if contact.kind == "bonded" else (f" The contact is {contact.kind}: it is taken as closed wherever the faces touch in "
                                                   "the mesh, whatever the load does to it.")
    return (f"contacts[{contact.index}] ({contact.kind}) passes heat with the conductance given, {contact.conductance:.4g} W/(m^2 K), the "
            f"same over the whole area: it does not change with pressure or temperature.{closed} {where}.")


def statements(contacts: Sequence[ThermalContact]) -> list[Assumption]:
    """The rows for a result's list of assumptions, one per interface of a contact."""
    return [Assumption(text=statement(c), source="engine" if c.perfect else "owner", topic="contact") for c in contacts]


def contact_records(contacts: Sequence[ThermalContact], temperature: np.ndarray | None = None) -> list[dict[str, Any]]:
    """One plain row per interface of a contact for a result step (``ThermalContact.record``)."""
    return [c.record(temperature) for c in contacts]


def step_meta(contacts: Sequence[ThermalContact], temperature: np.ndarray) -> dict[str, Any]:
    """What a result step's ``meta`` holds about the contacts, under ``contacts``; nothing when there are none."""
    return {"contacts": contact_records(contacts, temperature)} if contacts else {}


def same_faces(contacts: Sequence[ThermalContact]) -> list[tuple[ThermalContact, ThermalContact, tuple[int, int]]]:
    """Pairs of contacts of the study that join the same two faces, each with one such pair of faces.

    Their terms add up: two conductances in parallel. A perfect contact beside a conductance given leaves nothing of
    the conductance.
    """
    out = []
    joined = [{frozenset((a, b)) for a in c.interface.faces_a for b in c.interface.faces_b} for c in contacts]
    for first in range(len(contacts)):
        for second in range(first + 1, len(contacts)):
            both = joined[first] & joined[second]
            if both and contacts[first].index != contacts[second].index:
                out.append((contacts[first], contacts[second], tuple(sorted(min(both, key=sorted)))))
    return out


def faces_remarks(interfaces: Sequence[tuple[str, Interface]], idle: Sequence[tuple[str, Sequence[int]]] = ()) -> list[str]:
    """What the faces of contacts were found to do that is a warning, one sentence per kind; no temperatures needed.

    ``interfaces`` are (the name of a contact, its interface), ``idle`` (the name of a contact, the faces it names of
    which nothing lies against the other side, see ``idle_faces``). The check on the contacts of a run is made of
    these sentences (``contact_check``), and the check before a run says the same ones.
    """
    lost, hidden, open_gaps, buried = [], [], [], []
    for name, face in interfaces:
        if face.left_out > LEFT_OUT_ROUND_OFF * face.area:
            lost.append(f"{_area_text(face.left_out)} of {name}, at least {_length_text(face.nearest_left_out)} apart")
        if face.screened > LEFT_OUT_ROUND_OFF * face.area:
            hidden.append(f"{_area_text(face.screened)} of {name}")
        if face.open_share > GAP_ROUND_OFF:
            open_gaps.append(f"{name} (up to {_length_text(face.largest_gap)})")
        if face.inner_a + face.inner_b > 0.0:
            buried.append(f"{_area_text(face.inner_a + face.inner_b)} of {name}")
    unused = [f"{_names(ids)} of {name}" for name, ids in idle if len(ids)]
    remarks = []
    if unused:
        remarks.append(f"Faces named in a contact lie against nothing of its other side, and no heat crosses them: {'; '.join(unused)}.")
    if lost:
        remarks.append(f"Area that faces the other side within reach of its triangles lies too far from it to count as touching, and "
                       f"passes no heat: {'; '.join(lost)}. If those faces touch in the model, the mesh is too coarse there.")
    if hidden:
        remarks.append(f"Area of the faces named lies behind a nearer part and passes no heat through that contact: {'; '.join(hidden)}.")
    if open_gaps:
        remarks.append(f"The faces are apart where they count as touching: {', '.join(open_gaps)}. That is more than round-off and more "
                       "than the curved shape of the elements explains: if it is a gap in the model, whether it counts as touching "
                       f"depends on the element size (the limit is {GAP_TOLERANCE:g} of it).")
    if buried:
        remarks.append(f"Area of the faces named lies inside a part, where two bodies share their nodes, and is no surface: "
                       f"{'; '.join(buried)}. Nothing lies against it, and it takes no part in the contact.")
    return remarks


def contact_check(contacts: Sequence[ThermalContact], temperature: np.ndarray, when: str = "") -> Check:
    """What crossed each contact at these temperatures, and what the faces were found to do.

    Said without a warning: that less than ``MATCHED_SHARE_WARN`` of both sides of a contact lie against the other
    side. Two faces that overlap in part (a lap joint, a strip across a block) are like that with the right faces
    named, and a CAD face cannot be named smaller; ``value`` is the least such share of the contacts.

    A warning
    * when a face that a contact names lies against nothing of the other side (``idle_faces``);
    * when area that faces the other side was left out by the rules of touching, or lies behind a nearer part;
    * when area of the faces named lies inside a part (two bodies share their nodes there) and is no surface;
    * when the elements at a perfect contact are flat (``perfect_basis``) beyond ``FLAT_ELEMENTS_WARN``;
    * when the faces are apart where they count as touching by more than round-off and more than the curved shape of
      their triangles explains: whether they count then depends on the element size;
    * when two contacts join the same faces.
    ``when`` says which state the temperatures are, for a run in time (" at the end of the run").
    """
    parts, doubts, flat = [], [], []
    least = 1.0
    for c in contacts:
        face, row = c.interface, c.record(temperature)
        best = max(face.share_a, face.share_b)
        least = min(least, best)
        parts.append(f"{c.name}: {row['heat']:.4g} W{when} from {_names(face.faces_a)} to {_names(face.faces_b)} over "
                     f"{_area_text(face.area)} ({100.0 * face.share_a:.3g} % of the first, {100.0 * face.share_b:.3g} % of the second), at "
                     f"{c.conductance:.4g} W/(m^2 K){' for perfect contact' if c.perfect else ''}; "
                     f"{_gap_text(face.largest_gap, face.gap_share)}.")
        if best < MATCHED_SHARE_WARN:
            doubts.append(c.name)
        if c.perfect and c.flat > FLAT_ELEMENTS_WARN:
            flat.append(c)
    said = []  # no warning
    if doubts:
        said.append(f"Less than {100.0 * MATCHED_SHARE_WARN:g} % of both sides of {' and '.join(doubts)} lie against the other side. "
                    "That is so for faces that overlap in part; if more of them touches in the model, the faces named are not the ones "
                    "that touch.")
    idle = {c.index: c.idle for c in contacts}  # the interfaces of one contact of the study carry the same list
    remarks = faces_remarks([(c.name, c.interface) for c in contacts], [(f"contacts[{index}]", ids) for index, ids in idle.items()])
    for c in flat:
        remarks.append(f"{_flat_text(c)} Give the contact a conductance, mesh the bodies with shared nodes, or use elements about as "
                       "deep as wide at the joint.")
    for first, second, (face_a, face_b) in same_faces(contacts):
        cancels = (f" {(first if first.perfect else second).name} is perfect contact, which leaves nothing of the conductance the other "
                   "gives.") if first.perfect != second.perfect else ""
        remarks.append(f"{first.name} and {second.name} both join face {face_a} and face {face_b}: their conductances add up there."
                       f"{cancels}")
    return Check(name=CHECK_CONTACT, kind="note", status="warn" if remarks else "pass", value=float(least), limit=MATCHED_SHARE_WARN, unit="1",
                 message="Heat crosses between meshes that share no nodes, where the faces of a contact lie against each other. "
                         + " ".join(parts + said + remarks) + f" {touching_rule()}.",
                 details={"contacts": contact_records(contacts, temperature)})


# ------------------------------------------------------------------ parts that share no nodes
#: What a cooling study does not find yet, said in its result whenever parts that are meshed apart lie against each other.
CAVITY_NOT_FOUND = ("A cavity that parts meshed apart close between them is not found: its walls are cooled as if they were open to "
                    "the fluid.")
#: The check that says so. It has its own name, so that the check on the parts warns of a missing contact alone.
CHECK_CAVITY = "cavity_between_parts"


def separate_groups(mesh: Mesh) -> tuple[list[list[int]], np.ndarray]:
    """The parts of a mesh that share no node with each other: the body ids of each, and the part of every tetrahedron."""
    corners = mesh.tets[:, :4].astype(np.int64)
    rows, cols = np.repeat(corners[:, 0], 3), corners[:, 1:].ravel()
    graph = sp.coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))
    _, part = np.unique(csgraph.connected_components(graph, directed=False)[1][corners[:, 0]], return_inverse=True)
    part = part.reshape(-1)
    return [sorted({int(b) for b in mesh.tet_body[part == k]}) for k in range(int(part.max()) + 1 if part.size else 0)], part


def parts_check(mesh: Mesh, contacts: Sequence[ThermalContact], *, groups: list[list[int]] | None = None,
                touching: dict[tuple[int, int], float] | None = None, gaps: dict[tuple[int, int], Gap] | None = None,
                cooled: bool = False) -> Check | None:
    """What a run did with parts of the mesh that share no nodes; None when the mesh is one part.

    Heat passes between such parts through the contacts alone. A warning where two of them lie against each other
    with no contact: no heat crosses there. Parts that exchange no heat with the others are always stated. In a
    thermal study that is no warning: each part has its own conditions there, and one that has none is refused
    (``unanchored_thermal``). In a cooling study (``cooled``) it is one, as it was before contacts were taken: every
    part is cooled by the fluid, so nothing else tells a heat sink that stands alone. The message names the rule for
    what lies against each other and the largest distance found for every pair.

    ``groups`` (the body ids of each part), ``touching`` (the area over which two faces of different parts lie
    against each other) and ``gaps`` (the largest distance found between them), as ``touching_shares`` gives them, are
    worked out here unless the caller has them already. ``cooled``: a fluid cools the parts, and the message says what
    the finding means for that. A cavity that the parts close between them is another check (``cavity_check``).
    """
    part = None
    if groups is None:
        groups, part = separate_groups(mesh)
    if len(groups) <= 1:
        return None
    if touching is None:
        if part is None:
            part = separate_groups(mesh)[1]
        _, touching, gaps = touching_shares(mesh, part[mesh.tri_tet])
    gaps = gaps or {}
    of_body = {body: k for k, group in enumerate(groups) for body in group}
    island = list(range(len(groups)))  # parts that a contact joins get the same number

    def root(k: int) -> int:
        while island[k] != k:
            k = island[k]
        return k

    joined: set[frozenset[int]] = set()
    for c in contacts:
        face = c.interface
        joined |= {frozenset((a, b)) for a in face.faces_a for b in face.faces_b}
        sides = [of_body[int(b)] for tri in (face.tri_a, face.tri_b) for b in np.unique(mesh.tet_body[mesh.tri_tet[tri]])]
        for k in sides[1:]:
            island[root(k)] = root(sides[0])
    islands = len({root(k) for k in range(len(groups))})
    loose = sorted((pair, area) for pair, area in touching.items() if frozenset(pair) not in joined)
    text = f"The mesh is in {len(groups)} parts that share no nodes."
    if contacts:
        many = len({c.index for c in contacts})
        text += f" Heat passes between them through {many} contact{'s' if many > 1 else ''} of the study."
    if islands > 1:
        text += (f" {'They form' if contacts else 'They are'} {islands} {'groups' if contacts else 'parts'} that exchange no heat with "
                 f"each other: each {'is cooled on its own' if cooled else 'has its temperatures from its own conditions alone'}.")
    if loose:
        def one(pair: tuple[int, int], area: float) -> str:
            gap = gaps.get(pair)
            apart = f", up to {_length_text(gap.largest)} apart" if gap is not None and gap.share > GAP_ROUND_OFF else ""
            return f"face {pair[0]} and face {pair[1]} ({area * 1e4:.3g} cm^2{apart})"

        shown = "; ".join(one(pair, area) for pair, area in loose[:MAX_PAIRS_IN_TEXT])
        more = f" and {len(loose) - MAX_PAIRS_IN_TEXT} more pairs" if len(loose) > MAX_PAIRS_IN_TEXT else ""
        text += (f" These faces lie against each other with no contact between them: {shown}{more}. No heat crosses there"
                 f"{', and they are not cooled there' if cooled else ''}. Give the study a contact between them if heat passes.")
        if any(gaps.get(pair) is not None and gaps[pair].open_share > GAP_ROUND_OFF for pair, _ in loose):
            text += (" Where a distance is given the faces are apart in the mesh by more than round-off: if that is a gap in the model, "
                     "whether they count as lying against each other depends on the element size.")
    if not touching:
        text += " No faces of different parts were found to lie against each other."
    text += f" {touching_rule()}."

    def row(pair: tuple[int, int], area: float) -> dict[str, Any]:
        gap = gaps.get(pair, Gap(0.0, 0.0, 0.0))
        return {"faces": list(pair), "area": float(area), "largest_gap": float(gap.largest), "largest_gap_share": float(gap.share)}

    return Check(name=CHECK_PARTS, kind="note", status="warn" if loose or (cooled and islands > 1) else "pass", message=text,
                 details={"bodies": groups, "groups_without_heat_exchange": islands, "gap_limit_share": GAP_TOLERANCE,
                          "touching_without_contact": [row(pair, area) for pair, area in loose]})


def parts_before_a_run(mesh: Mesh, joints: Sequence[tuple[Sequence[int], Sequence[int]]], *, groups: list[list[int]],
                       touching: dict[tuple[int, int], float], gaps: dict[tuple[int, int], Gap] | None = None,
                       cooled: bool = False) -> Check | None:
    """``parts_check`` for a study that has not run: the same finding in the same words, from the faces alone.

    ``joints`` are the face ids of the two sides of every contact that the solver will take. A contact joins two
    parts where area of its faces was found to lie against each other (``touching``, as ``touching_shares`` gives
    it): naming a face that touches nothing joins nothing, as in the run.
    """
    stand_ins = []
    for index, (ids_a, ids_b) in enumerate(joints):
        met = [(a, b) for a in ids_a for b in ids_b if (min(a, b), max(a, b)) in touching]
        tri_a, tri_b = (np.flatnonzero(np.isin(mesh.tri_face, sorted({pair[side] for pair in met}))) for side in (0, 1))
        interface = SimpleNamespace(faces_a=tuple(ids_a), faces_b=tuple(ids_b), tri_a=tri_a, tri_b=tri_b)
        stand_ins.append(SimpleNamespace(index=index, interface=interface))
    return parts_check(mesh, stand_ins, groups=groups, touching=touching, gaps=gaps, cooled=cooled)


def cavity_check(touching: dict[tuple[int, int], float]) -> Check | None:
    """What a cooling study does not look for where parts that share no nodes lie against each other; None when none do.

    Two such parts can close a cavity between them (a lid on a cup). The search for what the fluid reaches goes part by
    part, so the walls of that cavity are cooled as if open, and the temperatures come out too low. Whether there is a
    cavity is not known here: the warning stands for every cooling study whose parts touch, under its own name.
    """
    if not touching:
        return None
    places = len(touching)
    text = (f"Parts of the mesh that share no nodes lie against each other in {places} place{'s' if places > 1 else ''} "
            f"({_area_text(sum(touching.values()))} in all). {CAVITY_NOT_FOUND} The temperatures are then too low. If these parts close "
            "no cavity, nothing follows from this; if they do, mesh them with shared nodes (mesh.conformal_interfaces), where a closed "
            "cavity is found.")
    return Check(name=CHECK_CAVITY, kind="note", status="warn", message=text,
                 details={"touching": [{"faces": list(pair), "area": float(area)} for pair, area in sorted(touching.items())]})


__all__ = [
    "BEHIND_SHARE",
    "CAVITY_NOT_FOUND",
    "CHECK_CAVITY",
    "CHECK_CONTACT",
    "CHECK_PARTS",
    "FLAT_ELEMENTS_WARN",
    "GAP_ROUND_OFF",
    "GAP_TOLERANCE",
    "MATCHED_SHARE_WARN",
    "OPPOSED_ANGLE_COSINE",
    "PERFECT_CONTACT_FACTOR",
    "Gap",
    "Interface",
    "ThermalContact",
    "assemble_contacts",
    "cavity_check",
    "contact_check",
    "contact_refusal",
    "contact_records",
    "element_depth",
    "faces_remarks",
    "find_interface",
    "idle_faces",
    "idle_on_bodies",
    "inner_triangles",
    "parts_before_a_run",
    "parts_check",
    "perfect_basis",
    "perfect_conductance",
    "refusal",
    "same_faces",
    "separate_groups",
    "solid_labels",
    "statement",
    "statements",
    "step_meta",
    "touching_rule",
    "touching_shares",
]
