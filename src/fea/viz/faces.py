"""Pictures of the CAD faces of a mesh: every face coloured and numbered, sheets of views, selection checks.

A vision model reads these pictures to pick faces and to check a setup, so the rules are: the number on a
face is always its CAD face id, labels never overlap, a face too small for its number gets a leader line,
and a face hidden in a view is listed under the picture instead of being labelled in mid-air.

Every function takes a ``Mesh`` or, before anything is meshed, the CAD surface as a
``fea.mesh.surface.Tessellation`` (``tessellate_model(geometry)``); face ids and colours are the same for both.

How a view is made: VTK renders off-screen at ``SUPERSAMPLE`` times the output size, twice with the same
camera. The id pass draws flat colours that encode the face id (no lighting, no anti-aliasing), so every pixel
says which face it shows; the shaded pass is the picture. Labels, outlines and legends are drawn with Pillow
on the supersampled picture, which is then reduced to the output size with a box filter. The same input
gives the same image. Fonts, lights and neutral colours are those of ``fea.viz.style``, so these pictures
look like the result pictures.

Face colours come from the validated categorical palette of the ``dataviz`` guidance: the five slots that
pass its all-pairs checks on a white surface (blue, aqua, yellow, green, red; worst normal-vision
Delta E 17.2, worst protan/deutan Delta E 8.3, OKLab x100). Faces that touch get different colours
(DSATUR colouring of the face adjacency graph), so the number, not the colour, identifies a face.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fea.core.errors import InputError
from fea.core.geometry import GeometryModel
from fea.core.mesh import Mesh
from fea.viz import card, style
from fea.viz import info as records
from fea.viz.info import LabelInfo, RenderInfo, ViewInfo
from fea.viz.units import format_number, format_quantity, format_vector  # noqa: F401 - setup.py and callers take them from here

if TYPE_CHECKING:
    from fea.mesh.surface import Tessellation

log = logging.getLogger(__name__)


def _hex(rgb) -> str:
    return "#" + "".join(f"{round(255 * c):02x}" for c in rgb)


# ------------------------------------------------------------------ defaults the owner may change
DEFAULT_SIZE = (1280, 960)  # px; review-06 s3.3 suggests 1024x768 as the cheapest useful size for Claude
SHEET_SIZE = (1600, 1200)  # px, a 2 x 2 sheet of 800 x 600 views
SUPERSAMPLE = 2  # render and draw at this multiple, then box-filter down (anti-aliasing)
MAX_LABELS = 40  # face numbers in one picture; more take up to a minute to place and hide the part
ID_LIST_MAX = 30  # face ids written out in a note, before "and 12 more"
TITLE_ID_LIST_MAX = 12  # the same in a heading
TITLE_SHRINK = 0.75  # a long heading may shrink to this fraction of its size before it is wrapped
FIT_MARGIN = 0.07  # empty fraction of the view kept on each side of the part (room for leader labels)
FONT_FRACTION = 0.024  # label font height as a fraction of the shorter side of a view
FONT_MIN_PX, FONT_MAX_PX = 14, 22
CURVED_TOLERANCE = 1e-6  # mid-node offset from the chord, fraction of the model size, that counts as curved
SUBPIXEL_DEPTH_TOLERANCE = 2e-3  # fraction of the model size: a sub-pixel face this close to the visible surface is visible
MAX_EXTRA_VIEWS = 2  # face sheet: views added toward faces the standard views miss
EXTRA_VIEW_SPREAD = 0.7  # cosine: one extra view also serves unseen faces whose normal is this close
AUTO_VIEW_SIZE = (320, 240)  # px, id-only renders used to choose a view
AUTO_VIEW_SLIVER = 0.15  # a face counts as shown when a view shows this fraction of the most any view shows of it
FEATURE_ANGLE = 30.0  # degrees: sharper edges are shaded as edges, flatter ones as one smooth surface
VERTICAL_WORD_MIN = 0.2  # |z| of the view direction from which a caption says "above" or "below"

# ------------------------------------------------------------------------------- colours (hex)
SURFACE = "#ffffff"  # picture background
INK = _hex(style.TEXT)  # text and outlines
INK_SECONDARY = _hex(style.TEXT_MUTED)
PANEL_RULE = "#c2c2c2"
FACE_PALETTE = ("#257de0", "#00b894", "#f2a600", "#008a17", "#ec4647")
PART_GREY = _hex(style.SURFACE_PLAIN)  # neutral part
PALE_GREY = "#e3e3e3"  # the part behind a selection
HIGHLIGHT = "#ec4647"  # the selected faces
AXIS_COLORS = tuple(_hex(c) for c in style.AXIS_COLORS)  # x, y, z; the letters carry identity

#: Value written into the id buffer for arrows and other symbols (not a face).
SYMBOL_ID = 0xFFFFFE

_Z = (0.0, 0.0, 1.0)
_Y = (0.0, 1.0, 0.0)
#: Named views: direction from the part toward the camera, and the screen-up hint.
VIEWS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "iso": ((1.0, -1.0, 1.0), _Z),
    "iso_back": ((-1.0, 1.0, 1.0), _Z),
    "iso_below": ((-1.0, -1.0, -1.0), _Z),
    "iso_below_back": ((1.0, 1.0, -1.0), _Z),
    "iso_left": ((-1.0, -1.0, 1.0), _Z),
    "iso_right_back": ((1.0, 1.0, 1.0), _Z),
    "iso_opposite": ((-1.0, 1.0, -1.0), _Z),
    "iso_below_front": ((1.0, -1.0, -1.0), _Z),
    "front": ((0.0, -1.0, 0.0), _Z),
    "back": ((0.0, 1.0, 0.0), _Z),
    "right": ((1.0, 0.0, 0.0), _Z),
    "left": ((-1.0, 0.0, 0.0), _Z),
    "top": ((0.0, 0.0, 1.0), _Y),
    "bottom": ((0.0, 0.0, -1.0), _Y),
}
#: Four views from alternate corners of a cube (a tetrahedral set): each side of a box appears in two of them.
SHEET_VIEWS = ("iso", "iso_back", "iso_below", "iso_below_back")
#: Candidate views when a picture chooses its own view, in order of preference on ties.
AUTO_VIEWS = ("iso", "iso_back", "iso_left", "iso_right_back", "iso_below_front", "iso_below", "iso_opposite",
              "iso_below_back", "front", "back", "right", "left", "top", "bottom")

ViewSpec = str | tuple[float, float, float]


# ================================================================================ fonts
@lru_cache(maxsize=64)
def _font(px: int, bold: bool = False):
    path = style.font_file(bold)
    if path is None:
        return ImageFont.load_default(size=px)
    return ImageFont.truetype(str(path), px)


def font_px(width: int, height: int) -> int:
    """Label font height for a view of this size (output pixels)."""
    return int(min(FONT_MAX_PX, max(FONT_MIN_PX, round(FONT_FRACTION * min(width, height)))))


def _rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def _encode(ids: np.ndarray) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.int64)
    return np.stack([ids & 255, (ids >> 8) & 255, (ids >> 16) & 255], axis=-1).astype(np.uint8)


def _decode(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.int32)
    return img[..., 0] | (img[..., 1] << 8) | (img[..., 2] << 16)


# ============================================================================== surface
@dataclass
class TriShape:
    """A triangle shape to draw: points (n, 3) in metres and triangles (m, 3)."""

    points: np.ndarray
    tris: np.ndarray


@dataclass
class Surface:
    """Display triangles of a mesh's tagged surface, with the CAD face of each."""

    points: np.ndarray  # (n, 3) surface nodes
    tris: np.ndarray  # (m, 3) display triangles into ``points``
    src: np.ndarray  # (m,) row of ``mesh.tris`` each display triangle comes from
    face: np.ndarray  # (m,) CAD face id
    curved: bool
    size: float  # bounding-box diagonal, m
    center: np.ndarray

    def shape(self) -> TriShape:
        return TriShape(self.points, self.tris)

    def tri_area_normal(self) -> tuple[np.ndarray, np.ndarray]:
        x = self.points[self.tris]
        n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        a = np.linalg.norm(n, axis=1)
        return 0.5 * a, n / np.where(a > 0, a, 1.0)[:, None]


def _corner_tris(part: Mesh | Tessellation) -> np.ndarray:
    """Corner nodes (m, 3) of the surface triangles of a mesh or a CAD tessellation."""
    tris = part.tris[:, :3] if isinstance(part, Mesh) else part.triangles
    return tris.astype(np.int64)


def mesh_surface(mesh: Mesh | Tessellation, subdivide: bool | None = None) -> Surface:
    """Build display triangles; curved TRI6 faces are split once through their mid-nodes."""
    if len(mesh.tri_face) == 0:
        raise InputError("the part has no surface triangles to draw", code="empty_surface")
    if not isinstance(mesh, Mesh):  # a CAD tessellation is drawn as it is
        used, inverse = np.unique(mesh.triangles, return_inverse=True)
        points = mesh.vertices[used]
        lo, hi = points.min(axis=0), points.max(axis=0)
        return Surface(points=points, tris=inverse.reshape(-1, 3).astype(np.int64), src=np.arange(len(mesh.triangles)),
                       face=mesh.tri_face.astype(np.int64), curved=True, size=float(np.linalg.norm(hi - lo)) or 1.0,
                       center=0.5 * (lo + hi))
    lo, hi = mesh.bbox()
    size = float(np.linalg.norm(hi - lo)) or 1.0
    x = mesh.nodes[mesh.tris]
    chord = 0.5 * (x[:, [0, 1, 2]] + x[:, [1, 2, 0]])
    curved = bool(np.linalg.norm(x[:, 3:6] - chord, axis=2).max() > CURVED_TOLERANCE * size)
    if subdivide is None:
        subdivide = curved
    t = mesh.tris
    if subdivide:
        sub = np.stack([t[:, [0, 3, 5]], t[:, [3, 1, 4]], t[:, [5, 4, 2]], t[:, [3, 4, 5]]], axis=1).reshape(-1, 3)
        src = np.repeat(np.arange(mesh.n_tris), 4)
    else:
        sub = t[:, :3]
        src = np.arange(mesh.n_tris)
    used, inverse = np.unique(sub, return_inverse=True)
    return Surface(points=mesh.nodes[used], tris=inverse.reshape(-1, 3).astype(np.int64), src=src,
                   face=mesh.tri_face[src].astype(np.int64), curved=curved, size=size, center=0.5 * (lo + hi))


def face_adjacency(mesh: Mesh | Tessellation) -> dict[int, set[int]]:
    """CAD faces that share an edge of the surface triangles."""
    corners = _corner_tris(mesh)
    edges = np.sort(np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]]), axis=1)
    faces = np.tile(mesh.tri_face, 3)
    order = np.lexsort((faces, edges[:, 1], edges[:, 0]))
    e, f = edges[order], faces[order]
    same = (e[1:] == e[:-1]).all(axis=1) & (f[1:] != f[:-1])
    adj: dict[int, set[int]] = {int(i): set() for i in np.unique(mesh.tri_face)}
    for a, b in zip(f[:-1][same], f[1:][same], strict=True):
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))
    return adj


def face_colors(mesh: Mesh | Tessellation, palette: tuple[str, ...] = FACE_PALETTE) -> tuple[dict[int, str], int]:
    """Colour each CAD face so touching faces differ (DSATUR). Returns the colours and the number of clashes.

    Only the face ids and which faces touch matter, so the same part gets the same colours at any mesh density.
    """
    adj = face_adjacency(mesh)
    color: dict[int, int] = {}
    clashes = 0
    remaining = set(adj)
    while remaining:
        # most distinct neighbour colours first, then most neighbours, then smallest id
        f = min(remaining, key=lambda k: (-len({color[n] for n in adj[k] if n in color}), -len(adj[k]), k))
        used = [color[n] for n in adj[f] if n in color]
        free = [i for i in range(len(palette)) if i not in used]
        if free:  # the least-used free colour, so small models show as many colours as possible
            color[f] = min(free, key=lambda i: (sum(1 for c in color.values() if c == i), i))
        else:
            color[f] = min(range(len(palette)), key=lambda i: (used.count(i), i))
            clashes += 1
        remaining.discard(f)
    return {f: palette[i] for f, i in sorted(color.items())}, clashes


def face_integrals(mesh: Mesh | Tessellation) -> tuple[dict[int, float], dict[int, np.ndarray]]:
    """Area and integral of the outward normal of each CAD face.

    On a mesh, by TRI6 quadrature of the mesh's own surface: the normal integral is exact for it, the area of
    a curved face is accurate to the quadrature. A tessellation gives the CAD area where it carries one.
    """
    faces = np.unique(mesh.tri_face)
    idx = np.searchsorted(faces, mesh.tri_face)
    if isinstance(mesh, Mesh):
        from fea.fem.elemgeom import tri_geometry
        from fea.fem.shape import tri_rule_degree

        pts, w = tri_rule_degree(4)
        area = np.zeros(mesh.n_tris)
        nA = np.zeros((mesh.n_tris, 3))
        for k in range(0, mesh.n_tris, 100_000):
            sl = slice(k, k + 100_000)
            _, wdA, normal, _ = tri_geometry(mesh.nodes, mesh.tris[sl], pts, w)
            area[sl] = wdA.sum(axis=1)
            nA[sl] = np.einsum("tq,tqi->ti", wdA, normal)
    else:
        x = mesh.vertices[mesh.triangles]
        nA = 0.5 * np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        area = np.linalg.norm(nA, axis=1)
    a = np.bincount(idx, weights=area, minlength=len(faces))
    if not isinstance(mesh, Mesh) and mesh.face_area_cad is not None:
        a = np.asarray(mesh.face_area_cad, dtype=np.float64)[faces - 1]
    v = np.stack([np.bincount(idx, weights=nA[:, i], minlength=len(faces)) for i in range(3)], axis=1)
    return {int(f): float(a[i]) for i, f in enumerate(faces)}, {int(f): v[i] for i, f in enumerate(faces)}


# =============================================================================== camera
def view_direction(view: ViewSpec) -> tuple[str, np.ndarray, np.ndarray]:
    """Name, unit direction toward the camera and screen-up hint of a named view or a direction."""
    if isinstance(view, str):
        if view not in VIEWS:
            raise InputError(f"unknown view '{view}'", code="unknown_view", hint=f"one of: {', '.join(VIEWS)}, or a direction (x, y, z)")
        d, up = VIEWS[view]
        name = view
    else:
        d = tuple(float(c) for c in view)
        if len(d) != 3 or not np.isfinite(d).all() or np.linalg.norm(d) == 0:
            raise InputError(f"a view direction needs three finite numbers, not all zero; got {view}", code="unknown_view")
        name = "(" + ", ".join(format_number(c, 2) for c in d) + ")"
        up = _Y if abs(d[2]) > 0.9 * np.linalg.norm(d) else _Z
    d = np.asarray(d, dtype=np.float64)
    return name, d / np.linalg.norm(d), np.asarray(up, dtype=np.float64)


def describe_direction(d: np.ndarray) -> str:
    """'from +X -Y +Z (above)' for a direction toward the camera."""
    parts = []
    for axis, c in zip("XYZ", d, strict=True):
        if abs(c) > 0.2:
            parts.append(("+" if c > 0 else "-") + axis)
    height = " (above)" if d[2] > VERTICAL_WORD_MIN else " (below)" if d[2] < -VERTICAL_WORD_MIN else ""
    return "from " + " ".join(parts) + height


@dataclass
class Camera:
    """A parallel-projection camera fitted to points; maps world points to output pixels of one view."""

    direction: np.ndarray  # unit, part -> camera
    up: np.ndarray
    right: np.ndarray
    focal: np.ndarray
    scale: float  # world length per output pixel
    width: int
    height: int
    name: str
    distance: float  # camera to focal point

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixel x, pixel y (top-down) and 'toward' (larger is nearer the camera) of world points."""
        rel = np.atleast_2d(pts) - self.focal
        return (self.width / 2 + rel @ self.right / self.scale,
                self.height / 2 - rel @ self.up / self.scale,
                rel @ self.direction)

    def record(self) -> records.Camera:
        """This camera as it is stored with a picture; ``fea.viz.render`` accepts it as a view."""
        def three(v) -> tuple[float, float, float]:
            return float(v[0]), float(v[1]), float(v[2])

        return records.Camera(view=self.name, position=three(self.focal + self.distance * self.direction), focal_point=three(self.focal),
                              view_up=three(self.up), parallel_scale=float(0.5 * self.height * self.scale))

    def screen_vector(self, v) -> np.ndarray:
        """Screen (x right, y down) components of a world direction."""
        v = np.asarray(v, dtype=np.float64)
        return np.array([v @ self.right, -(v @ self.up)])


def fit_camera(points: np.ndarray, view: ViewSpec, width: int, height: int, margin: float = FIT_MARGIN) -> Camera:
    """Aim a parallel camera along ``view`` so the points fill the view with ``margin`` on each side."""
    name, d, up_hint = view_direction(view)
    right = np.cross(-d, up_hint)
    if np.linalg.norm(right) < 1e-9:  # looking along the up hint
        right = np.cross(-d, _Y if abs(up_hint[1]) < 0.9 else _Z)
    right /= np.linalg.norm(right)
    up = np.cross(d, right)
    pts = np.atleast_2d(points)
    c0 = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    rel = pts - c0
    xs, ys, zs = rel @ right, rel @ up, rel @ d
    ew, eh = float(xs.max() - xs.min()), float(ys.max() - ys.min())
    size = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) or 1.0
    focal = c0 + right * 0.5 * (xs.max() + xs.min()) + up * 0.5 * (ys.max() + ys.min())
    usable = 1.0 - 2.0 * margin
    scale = max(ew / (width * usable), eh / (height * usable), 1e-12 * size)
    distance = 2.0 * size + float(np.abs(zs).max())
    return Camera(direction=d, up=up, right=right, focal=focal, scale=scale, width=width, height=height,
                  name=name, distance=distance)


# ================================================================================ scene
@dataclass
class Frame:
    """The two passes of one view at ``SUPERSAMPLE`` times the output size."""

    shaded: np.ndarray  # (H, W, 3) uint8
    ids: np.ndarray  # (H, W) int32: face id, SYMBOL_ID, or 0 for background
    toward: np.ndarray  # (H, W) float: 'toward' coordinate of the visible surface, -inf for background
    camera: Camera

    def ids_out(self) -> np.ndarray:
        """The id buffer sampled at output resolution."""
        s = SUPERSAMPLE
        return self.ids[s // 2::s, s // 2::s]

    def face_pixels(self) -> dict[int, float]:
        """Visible area of each face in output pixels."""
        ids = self.ids[(self.ids > 0) & (self.ids != SYMBOL_ID)]
        if ids.size == 0:
            return {}
        counts = np.bincount(ids)
        nz = np.flatnonzero(counts)
        return {int(f): float(counts[f]) / SUPERSAMPLE**2 for f in nz}


def _vtk():
    """The VTK modules used here (importing them registers the OpenGL back end; no PyVista, which is slow to import)."""
    import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
    from vtkmodules import vtkCommonCore, vtkCommonDataModel, vtkFiltersCore, vtkRenderingCore
    from vtkmodules.util import numpy_support

    style.vtk_messages_to_stderr()
    return vtkCommonCore, vtkCommonDataModel, vtkFiltersCore, vtkRenderingCore, numpy_support


class Scene:
    """One off-screen window that renders an id pass and a shaded pass of the same objects."""

    def __init__(self, width: int, height: int, *, ids_only: bool = False, asked: tuple[int, int] | None = None, smallest: int = card.SMALLEST_FACES):
        """``asked``: the size of the picture this view is a part of, and ``smallest``: the shortest side its command takes (``card.require_room``)."""
        _, _, _, rc, _ = _vtk()
        self.width, self.height = width, height
        self.ss = 1 if ids_only else SUPERSAMPLE
        card.require_room(self.ss * width, self.ss * height, card.free_bytes(), asked=asked or (width, height), smallest=smallest,
                          resizable=not ids_only)  # an id-only size is not the caller's
        self.ids_only = ids_only
        self.window = rc.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetMultiSamples(0)  # blended edge pixels would corrupt the id pass
        self.window.SetSize(self.ss * width, self.ss * height)
        self.renderer = rc.vtkRenderer()
        self.renderer.AutomaticLightCreationOff()
        for pos, intensity in style.LIGHTS:
            light = rc.vtkLight()
            light.SetLightTypeToCameraLight()
            light.SetPosition(*pos)
            light.SetFocalPoint(0.0, 0.0, 0.0)
            light.SetIntensity(intensity)
            self.renderer.AddLight(light)
        self.window.AddRenderer(self.renderer)
        self._shaded: list = []
        self._ids: list = []

    def _actor(self, shape: TriShape, rgb: np.ndarray, *, lit: bool, smooth: bool, cull: bool = False):
        """An actor whose cells have the given (n, 3) uint8 colours."""
        core, dm, fc, rc, ns = _vtk()
        points = core.vtkPoints()
        points.SetData(ns.numpy_to_vtk(np.ascontiguousarray(shape.points, dtype=np.float64), deep=True))
        n = len(shape.tris)
        cells = dm.vtkCellArray()
        cells.SetData(ns.numpy_to_vtk(np.arange(0, 3 * (n + 1), 3, dtype=np.int64), deep=True, array_type=core.VTK_ID_TYPE),
                      ns.numpy_to_vtk(np.ascontiguousarray(shape.tris, dtype=np.int64).ravel(), deep=True,
                                      array_type=core.VTK_ID_TYPE))
        poly = dm.vtkPolyData()
        poly.SetPoints(points)
        poly.SetPolys(cells)
        poly.GetCellData().SetScalars(ns.numpy_to_vtk(np.ascontiguousarray(rgb, dtype=np.uint8), deep=True))
        if smooth and lit:
            normals = fc.vtkPolyDataNormals()
            normals.SetInputData(poly)
            normals.SetFeatureAngle(FEATURE_ANGLE)
            normals.SplittingOn()
            normals.ConsistencyOff()
            normals.AutoOrientNormalsOff()
            normals.Update()
            poly = normals.GetOutput()
        mapper = rc.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.SetScalarModeToUseCellData()
        mapper.SetColorModeToDirectScalars()
        actor = rc.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetBackfaceCulling(cull)
        if lit:
            prop.SetAmbient(style.AMBIENT)
            prop.SetDiffuse(style.DIFFUSE)
            prop.SetSpecular(style.SPECULAR)
            if smooth:
                prop.SetInterpolationToGouraud()
            else:
                prop.SetInterpolationToFlat()
        else:
            prop.LightingOff()
        self.renderer.AddActor(actor)
        return actor

    def add(self, shape: TriShape, *, cell_rgb: np.ndarray | None = None, color: str | None = None, ids=None,
            smooth: bool = False, solid: bool = True) -> None:
        """Add a shape. ``ids`` is one id or one per triangle; ``cell_rgb`` (n, 3) uint8 or ``color`` for the picture.

        ``solid`` shapes are closed with outward triangles (the mesh contract), so in the id pass a face counts
        as visible only where it faces the camera, not where its rear edge peeks out along the silhouette.
        """
        n = len(shape.tris)
        id_arr = np.broadcast_to(np.asarray(ids, dtype=np.int64), (n,))
        self._ids.append(self._actor(shape, _encode(id_arr), lit=False, smooth=False, cull=solid))
        if self.ids_only:
            return
        if cell_rgb is None:
            cell_rgb = np.broadcast_to(np.array(_rgb(color or PART_GREY), dtype=np.uint8), (n, 3))
        self._shaded.append(self._actor(shape, cell_rgb, lit=True, smooth=smooth))

    def _snap(self, background: str) -> np.ndarray:
        """Render the visible actors; (H, W, 3) uint8, top row first."""
        core, _, _, _, ns = _vtk()
        self.renderer.SetBackground(*(c / 255.0 for c in _rgb(background)))
        self.renderer.ResetCameraClippingRange()
        self.window.Render()
        w, h = self.window.GetSize()
        buf = core.vtkUnsignedCharArray()
        self.window.GetPixelData(0, 0, w - 1, h - 1, 0, buf, 0)
        return ns.vtk_to_numpy(buf).reshape(h, w, 3)[::-1]

    def render(self, cam: Camera) -> Frame:
        """Render both passes with this camera."""
        core, _, _, _, ns = _vtk()
        vc = self.renderer.GetActiveCamera()
        vc.SetFocalPoint(*cam.focal)
        vc.SetPosition(*(cam.focal + cam.direction * cam.distance))
        vc.SetViewUp(*cam.up)
        vc.ParallelProjectionOn()
        vc.SetParallelScale(cam.scale * cam.height / 2.0)
        for a in self._shaded:
            a.SetVisibility(False)
        for a in self._ids:
            a.SetVisibility(True)
        ids = _decode(self._snap("#000000"))
        W, H = self.ss * self.width, self.ss * self.height
        zb = core.vtkFloatArray()
        self.window.GetZbufferData(0, 0, W - 1, H - 1, zb)
        z = ns.vtk_to_numpy(zb).reshape(H, W)[::-1]
        near, far = vc.GetClippingRange()
        toward = cam.distance - (near + z.astype(np.float64) * (far - near))
        toward[ids == 0] = -np.inf
        if self.ids_only:
            shaded = np.zeros((H, W, 3), np.uint8)
        else:
            for a in self._ids:
                a.SetVisibility(False)
            for a in self._shaded:
                a.SetVisibility(True)
            shaded = self._snap(SURFACE).copy()
        return Frame(shaded=shaded, ids=ids, toward=toward, camera=cam)

    def close(self) -> None:
        self.window.Finalize()

    def __enter__(self) -> Scene:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ========================================================================= overlays (2x)
def outline_mask(ids: np.ndarray, *, by: np.ndarray | None = None) -> np.ndarray:
    """Pixels on a boundary between different ids (faces, background, symbols). ``by`` remaps ids first."""
    lab = ids if by is None else by
    m = np.zeros(lab.shape, dtype=bool)
    dx = lab[:, 1:] != lab[:, :-1]
    dy = lab[1:, :] != lab[:-1, :]
    m[:, 1:] |= dx
    m[:, :-1] |= dx
    m[1:, :] |= dy
    m[:-1, :] |= dy
    return m


def blend(img: np.ndarray, mask: np.ndarray, color: str, alpha: float) -> None:
    """Paint ``color`` over the masked pixels of an (H, W, 3) uint8 image, in place."""
    c = np.asarray(_rgb(color), dtype=np.float32)
    sel = img[mask].astype(np.float32)
    img[mask] = np.clip(sel * (1.0 - alpha) + c * alpha + 0.5, 0, 255).astype(np.uint8)


class Canvas:
    """A picture drawn at ``SUPERSAMPLE`` times its output size; coordinates are output pixels."""

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.s = SUPERSAMPLE
        self.img = Image.new("RGB", (self.s * width, self.s * height), SURFACE)
        self.draw = ImageDraw.Draw(self.img)

    def paste(self, rgb: np.ndarray, x: int, y: int) -> None:
        self.img.paste(Image.fromarray(np.ascontiguousarray(rgb)), (self.s * x, self.s * y))

    def text_size(self, text: str, px: int, bold: bool = False) -> tuple[float, float]:
        x0, y0, x1, y1 = _font(self.s * px, bold).getbbox(text)
        return (x1 - x0) / self.s, (y1 - y0) / self.s

    def text(self, x: float, y: float, text: str, px: int, *, bold: bool = False, fill: str = INK,
             anchor: str = "la") -> None:
        self.draw.text((self.s * x, self.s * y), text, font=_font(self.s * px, bold), fill=fill, anchor=anchor)

    def wrap(self, text: str, px: int, width: float, bold: bool = False) -> list[str]:
        """Split text into lines no wider than ``width`` output pixels, at spaces; a word that is wider is broken."""
        words, lines, cur = text.split(" "), [], ""
        for w in words:
            trial = w if not cur else cur + " " + w
            if self.text_size(trial, px, bold)[0] <= width:
                cur = trial
                continue
            if cur:
                lines.append(cur)
            while len(w) > 1 and self.text_size(w, px, bold)[0] > width:
                n = next(k for k in range(len(w) - 1, 0, -1) if k == 1 or self.text_size(w[:k], px, bold)[0] <= width)
                lines.append(w[:n])
                w = w[n:]
            cur = w
        if cur:
            lines.append(cur)
        return lines or [""]

    def rect(self, box, *, fill: str | None = None, outline: str | None = None, width: float = 1.0,
             radius: float = 0.0) -> None:
        b = [self.s * v for v in box]
        w = max(1, round(self.s * width))
        if radius > 0:
            self.draw.rounded_rectangle(b, radius=self.s * radius, fill=fill, outline=outline, width=w)
        else:
            self.draw.rectangle(b, fill=fill, outline=outline, width=w)

    def line(self, pts, *, fill: str = INK, width: float = 1.0) -> None:
        self.draw.line([(self.s * x, self.s * y) for x, y in pts], fill=fill, width=max(1, round(self.s * width)),
                       joint="curve")

    def dashed(self, p, q, *, fill: str, width: float, dash: float = 6.0) -> None:
        (x0, y0), (x1, y1) = p, q
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / dash))
        for k in range(0, n, 2):
            a, b = k / n, min(1.0, (k + 1) / n)
            self.line([(x0 + a * (x1 - x0), y0 + a * (y1 - y0)), (x0 + b * (x1 - x0), y0 + b * (y1 - y0))],
                      fill=fill, width=width)

    def dot(self, x: float, y: float, r: float, *, fill: str = INK, ring: str | None = SURFACE,
            ring_width: float = 1.5) -> None:
        s = self.s
        if ring:
            R = r + ring_width
            self.draw.ellipse([s * (x - R), s * (y - R), s * (x + R), s * (y + R)], fill=ring)
        self.draw.ellipse([s * (x - r), s * (y - r), s * (x + r), s * (y + r)], fill=fill)

    def ring(self, x: float, y: float, r: float, *, color: str, width: float = 2.0) -> None:
        s = self.s
        self.draw.ellipse([s * (x - r), s * (y - r), s * (x + r), s * (y + r)], outline=color,
                          width=max(1, round(s * width)))

    def arrow2d(self, p, q, *, fill: str, width: float = 2.0, head: float = 8.0) -> None:
        """A flat arrow from p to q (output pixels)."""
        (x0, y0), (x1, y1) = p, q
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-6:
            return
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        h = min(head, 0.6 * L)
        bx, by = x1 - ux * h, y1 - uy * h
        self.line([(x0, y0), (bx, by)], fill=fill, width=width)
        s = self.s
        pts = [(x1, y1), (bx - uy * h * 0.45, by + ux * h * 0.45), (bx + uy * h * 0.45, by - ux * h * 0.45)]
        self.draw.polygon([(s * a, s * b) for a, b in pts], fill=fill)

    def save(self, path: str | Path) -> Path:
        out = self.img.reduce(self.s) if self.s > 1 else self.img
        return style.save_png(out, path)


# ============================================================================ placement
LABEL_GAP = 3  # px kept free between labels
VIEW_EDGE_GAP = 6  # px kept free between a label and the border of its view
LABEL_INSET = 3  # px kept between an on-face label and the edge of its face
LEADER_RADII = (1.0, 1.5, 2.2, 3.2, 4.5, 6.5)  # candidate distances, in label half-diagonals plus LEADER_MIN_PX
LEADER_ANGLES = 16
LEADER_MIN_PX = 14
CENTER_PULL = 0.02  # on-face labels: px of depth traded for 1 px nearer the visible centroid
LEADER_COSTS = {"on_part": 4.0, "distance": 1.0, "crosses_label": 25.0, "crosses_leader": 6.0, "covers_point": 60.0}


def _seg_cross(p, q, r, s) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2, d3, d4 = orient(r, s, p), orient(r, s, q), orient(p, q, r), orient(p, q, s)
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0)


def _seg_hits_box(p, q, b) -> bool:
    x0, y0, x1, y1 = b
    for t in np.linspace(0.0, 1.0, 24):
        x, y = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


def _box_edge_point(b, p) -> tuple[float, float]:
    """The point of box ``b`` nearest to ``p``."""
    return min(max(p[0], b[0]), b[2]), min(max(p[1], b[1]), b[3])


class Placer:
    """Places label boxes in one view so that none overlap; coordinates are output pixels of the view."""

    def __init__(self, ids: np.ndarray, reserved=()):
        self.h, self.w = ids.shape
        fg = (ids != 0).astype(np.int64)
        self._fg = np.zeros((self.h + 1, self.w + 1), np.int64)
        self._fg[1:, 1:] = fg.cumsum(0).cumsum(1)
        self.boxes: list[tuple[int, int, int, int]] = [tuple(int(v) for v in b) for b in reserved]
        self.segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self.points: list[tuple[float, float]] = []  # points no label may cover (other faces' anchors)

    def _fg_fraction(self, b) -> float:
        x0, y0, x1, y1 = (int(np.clip(v, 0, lim)) for v, lim in zip(b, (self.w, self.h, self.w, self.h), strict=True))
        if x1 <= x0 or y1 <= y0:
            return 0.0
        s = self._fg[y1, x1] - self._fg[y0, x1] - self._fg[y1, x0] + self._fg[y0, x0]
        return float(s) / ((x1 - x0) * (y1 - y0))

    def free(self, b) -> bool:
        e = VIEW_EDGE_GAP
        if b[0] < e or b[1] < e or b[2] > self.w - e or b[3] > self.h - e:
            return False
        g = LABEL_GAP
        return not any(b[0] < c[2] + g and c[0] < b[2] + g and b[1] < c[3] + g and c[1] < b[3] + g for c in self.boxes)

    def add(self, b, segment=None) -> None:
        self.boxes.append(tuple(int(v) for v in b))
        if segment is not None:
            self.segments.append(segment)

    def inside(self, mask: np.ndarray, x0: int, y0: int, bw: int, bh: int):
        """A free box ``bw`` x ``bh`` wholly inside ``mask`` (a crop at x0, y0), as central as possible."""
        from scipy.ndimage import distance_transform_edt

        nh, nw = bh + 2 * LABEL_INSET, bw + 2 * LABEL_INSET
        mh, mw = mask.shape
        if mh < nh or mw < nw:
            return None
        S = np.zeros((mh + 1, mw + 1), np.int64)
        S[1:, 1:] = mask.astype(np.int64).cumsum(0).cumsum(1)
        win = S[nh:, nw:] - S[:-nh, nw:] - S[nh:, :-nw] + S[:-nh, :-nw]
        ok = win == nh * nw
        if not ok.any():
            return None
        edt = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        # deep enough is enough: among spots with room to spare, take the one nearest the visible centroid
        yy, xx = np.nonzero(mask)
        cy, cx = yy.mean(), xx.mean()
        cap = 0.75 * math.hypot(nw, nh)
        rr, cc = np.mgrid[0: ok.shape[0], 0: ok.shape[1]]
        dist = np.hypot(rr + nh / 2 - cy, cc + nw / 2 - cx)
        depth = np.minimum(edt[nh // 2: nh // 2 + ok.shape[0], nw // 2: nw // 2 + ok.shape[1]], cap)
        score = np.where(ok, depth - CENTER_PULL * dist, -np.inf)
        order = np.argsort(-score, axis=None, kind="stable")
        for k in order[:400]:
            if not np.isfinite(score.flat[k]):
                break
            r, c = divmod(int(k), ok.shape[1])
            b = (x0 + c + LABEL_INSET, y0 + r + LABEL_INSET, x0 + c + LABEL_INSET + bw, y0 + r + LABEL_INSET + bh)
            if self.free(b):
                return b
        return None

    def near(self, anchor, bw: int, bh: int, own=None):
        """The cheapest free box near ``anchor`` for a leader label, or None when the view is full."""
        ax, ay = anchor
        base = 0.5 * math.hypot(bw, bh) + LEADER_MIN_PX
        best = None
        for f in LEADER_RADII:
            r = base * f
            for j in range(LEADER_ANGLES):
                t = math.pi / 4 + 2 * math.pi * j / LEADER_ANGLES
                cx, cy = ax + r * math.cos(t), ay - r * math.sin(t)
                b = (round(cx - bw / 2), round(cy - bh / 2), round(cx - bw / 2) + bw, round(cy - bh / 2) + bh)
                if not self.free(b):
                    continue
                q = _box_edge_point(b, anchor)
                cost = LEADER_COSTS["on_part"] * self._fg_fraction(b) + LEADER_COSTS["distance"] * f
                if any(_seg_hits_box(anchor, q, c) for c in self.boxes):
                    cost += LEADER_COSTS["crosses_label"]
                if any(_seg_cross(anchor, q, s0, s1) for s0, s1 in self.segments):
                    cost += LEADER_COSTS["crosses_leader"]
                if any(b[0] <= px <= b[2] and b[1] <= py <= b[3] for px, py in self.points if (px, py) != own):
                    cost += LEADER_COSTS["covers_point"]
                if best is None or cost < best[0] - 1e-12:
                    best = (cost, b, (anchor, q))
        return None if best is None else (best[1], best[2])


def label_box_size(canvas: Canvas, text: str, px: int) -> tuple[int, int]:
    """Output-pixel size of a label box for this text."""
    tw, _ = canvas.text_size(text, px, bold=True)
    _, th = canvas.text_size("0123456789", px, bold=True)
    return int(math.ceil(tw + 0.7 * px)), int(math.ceil(th + 0.55 * px))


def draw_label(canvas: Canvas, box, text: str, px: int, *, ox: int = 0, oy: int = 0, border: str = INK,
               border_width: float = 1.2, leader=None, leader_color: str = INK, text_color: str = INK,
               hollow: bool = False, ring_radius: float = 0.0) -> None:
    """Draw a label box (and its leader) at view offset (ox, oy).

    The leader ends in a dot, an open dot (``hollow``), or at a ring of ``ring_radius`` drawn by the caller.
    """
    x0, y0, x1, y1 = box
    if leader is not None:
        (ax, ay), (qx, qy) = leader
        away = math.hypot(qx - ax, qy - ay)
        if ring_radius > 0.0 and away > ring_radius:
            ax, ay = ax + (qx - ax) * ring_radius / away, ay + (qy - ay) * ring_radius / away
        canvas.line([(ox + ax, oy + ay), (ox + qx, oy + qy)], fill=SURFACE, width=3.4)
        canvas.line([(ox + ax, oy + ay), (ox + qx, oy + qy)], fill=leader_color, width=1.6)
        if ring_radius == 0.0:
            canvas.dot(ox + ax, oy + ay, 3.4 if hollow else 2.8, fill=leader_color)
        if hollow:
            canvas.dot(ox + ax, oy + ay, 1.9, fill=SURFACE, ring=None)
    canvas.rect((ox + x0, oy + y0, ox + x1, oy + y1), fill=SURFACE, outline=border, width=border_width, radius=3)
    canvas.text(ox + 0.5 * (x0 + x1), oy + 0.5 * (y0 + y1), text, px, bold=True, anchor="mm", fill=text_color)


def _face_regions(ids: np.ndarray, faces) -> dict[int, tuple[slice, slice]]:
    """Bounding slices of each face's pixels in an id image."""
    from scipy.ndimage import find_objects

    faces = [int(f) for f in faces]
    if not faces:
        return {}
    lut = np.zeros(int(max(faces)) + 2, dtype=np.int32)
    lut[faces] = np.arange(1, len(faces) + 1)
    safe = np.where((ids > 0) & (ids < len(lut)), ids, 0)
    compact = lut[safe]
    objs = find_objects(compact, max_label=len(faces))
    return {f: o for f, o in zip(faces, objs, strict=True) if o is not None}


def _subpixel_anchors(frame: Frame, surf: Surface, faces) -> dict[int, tuple[float, float]]:
    """For each of ``faces`` that is in front but too small to own a pixel: an output-pixel point where it is.

    Of the triangles of a face that look at the camera and lie at the visible surface, the largest gives the point.
    All faces are done at once: a part has hundreds, and each view asks for those it does not show.
    """
    cam = frame.camera
    areas, normals = surf.tri_area_normal()
    rows = np.flatnonzero(np.isin(surf.face, np.fromiter(faces, dtype=np.int64)) & (normals @ cam.direction > 0.0))
    if rows.size == 0:
        return {}
    x, y, toward = cam.project(surf.points[surf.tris[rows]].mean(axis=1))
    H, W = frame.ids.shape
    r, c = np.floor(y * SUPERSAMPLE).astype(np.int64), np.floor(x * SUPERSAMPLE).astype(np.int64)
    inside = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    rows, x, y, toward, r, c = (v[inside] for v in (rows, x, y, toward, r, c))
    surface = np.full(rows.size, -np.inf)  # the nearest surface among the pixel and its eight neighbours
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            surface = np.maximum(surface, frame.toward[np.clip(r + dr, 0, H - 1), np.clip(c + dc, 0, W - 1)])
    front = np.flatnonzero(toward >= surface - (SUBPIXEL_DEPTH_TOLERANCE * surf.size + 2.0 * cam.scale))
    front = front[np.argsort(-areas[rows[front]], kind="stable")]
    face, first = np.unique(surf.face[rows[front]], return_index=True)
    return {int(f): (float(x[k]), float(y[k])) for f, k in zip(face, front[first], strict=True)}


def label_faces(canvas: Canvas, frame: Frame, surf: Surface, placer: Placer, faces, *, ox: int, oy: int,
                px: int, text_of=None, border_of=None,
                muted: bool = False) -> tuple[list[LabelInfo], list[int], list[int], list[int]]:
    """Label the given faces in one view. ``muted`` draws small grey ids, only where they fit on the face.

    Returns ``(labels, subpixel, hidden, unlabelled)``. On-face labels are placed first, each wholly inside its
    face's visible pixels at the most interior spot; faces too small for that get a leader label in the
    cheapest free spot nearby (preferably over the background). Nothing overlaps.
    """
    text_of = text_of or (lambda f: str(f))
    border_of = border_of or (lambda f: INK)
    ids = frame.ids_out()
    pix = frame.face_pixels()
    faces = [int(f) for f in faces]
    regions = _face_regions(ids, faces)
    labels: list[LabelInfo] = []
    subpixel: list[int] = []
    hidden: list[int] = []
    unlabelled: list[int] = []
    pending: list[tuple[int, tuple[float, float]]] = []
    tiny = {} if muted else _subpixel_anchors(frame, surf, [f for f in faces if f not in pix])
    for f in faces:
        text = text_of(f)
        bw, bh = label_box_size(canvas, text, px)
        if f in regions:
            sl = regions[f]
            mask = ids[sl] == f
            box = placer.inside(mask, sl[1].start, sl[0].start, bw, bh)
            if box is not None:
                placer.add(box)
                cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
                labels.append(LabelInfo(text, f, (ox + box[0], oy + box[1], ox + box[2], oy + box[3]),
                                        (ox + int(cx), oy + int(cy)), False, muted))
                draw_label(canvas, box, text, px, ox=ox, oy=oy, border=PANEL_RULE if muted else border_of(f),
                           text_color=INK_SECONDARY if muted else INK)
                continue
            if muted:
                continue
            from scipy.ndimage import distance_transform_edt

            edt = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
            r, c = np.unravel_index(int(np.argmax(edt)), edt.shape)
            pending.append((f, (sl[1].start + c + 0.5, sl[0].start + r + 0.5)))
        elif muted:
            continue
        elif f in pix:  # pixels only at the supersampled resolution
            yy, xx = np.nonzero(frame.ids == f)
            k = len(yy) // 2
            pending.append((f, ((xx[k] + 0.5) / SUPERSAMPLE, (yy[k] + 0.5) / SUPERSAMPLE)))
        else:
            if f not in tiny:
                hidden.append(f)
                continue
            subpixel.append(f)
            pending.append((f, tiny[f]))
    placer.points.extend(a for _, a in pending)
    for f, anchor in pending:
        text = text_of(f)
        bw, bh = label_box_size(canvas, text, px)
        res = placer.near(anchor, bw, bh, own=anchor)
        if res is None:
            unlabelled.append(f)
            continue
        box, seg = res
        placer.add(box, seg)
        labels.append(LabelInfo(text, f, (ox + box[0], oy + box[1], ox + box[2], oy + box[3]),
                                (ox + int(anchor[0]), oy + int(anchor[1])), True))
        draw_label(canvas, box, text, px, ox=ox, oy=oy, border=border_of(f), leader=seg)
    return labels, subpixel, hidden, unlabelled


#: The origin of the axis cross from the left edge of its view: the axis (30), and beyond its tip the letter of an axis that points left.
TRIAD_INSET = 50


def draw_triad(canvas: Canvas, cam: Camera, x: float, y: float, length: float = 30.0, px: int = 13) -> tuple:
    """Axis triad with its origin at (x, y); returns the box it occupies (output pixels)."""
    for k, (name, color) in enumerate(zip("XYZ", AXIS_COLORS, strict=True)):
        e = np.zeros(3)
        e[k] = 1.0
        v = cam.screen_vector(e)
        n = float(np.hypot(*v))
        if n < 0.2:  # nearly along the line of sight
            toward = e @ cam.direction > 0
            canvas.ring(x, y, 6.0, color=color, width=1.6)
            if toward:
                canvas.dot(x, y, 1.8, fill=color, ring=None)
            else:
                canvas.line([(x - 4, y - 4), (x + 4, y + 4)], fill=color, width=1.4)
                canvas.line([(x - 4, y + 4), (x + 4, y - 4)], fill=color, width=1.4)
            canvas.text(x + 9, y - 9, name + (" (toward you)" if toward else " (away)"), px, bold=True, fill=color)
            continue
        q = (x + length * v[0], y + length * v[1])
        canvas.arrow2d((x, y), q, fill=color, width=2.0, head=7.0)
        canvas.text(q[0] + 7 * v[0] / n, q[1] + 7 * v[1] / n, name, px, bold=True, fill=color, anchor="mm")
    r = length + 16
    return (int(x - r), int(y - r), int(x + r), int(y + r))


def _check_faces(mesh: Mesh | Tessellation, face_ids) -> list[int]:
    have = set(int(f) for f in np.unique(mesh.tri_face))
    ids = sorted({int(f) for f in np.atleast_1d(np.asarray(face_ids, dtype=np.int64))})
    missing = [f for f in ids if f not in have]
    if missing:
        raise InputError(f"the part has no face(s) {missing}", code="unknown_face",
                         hint=f"face ids in this part: {sorted(have)[:50]}")
    if not ids:
        raise InputError("no faces given", code="unknown_face")
    return ids


def _face_names(geometry: GeometryModel | None, faces, *, describe: bool = False) -> dict[int, str]:
    """Face name and, with ``describe``, the geometry engine's plain-language description."""
    if geometry is None:
        return {}
    known = [int(f) for f in faces if 1 <= f <= len(geometry.faces)]
    desc: dict[int, str] = {}
    if describe and known:
        try:
            from fea.geometry.select import describe_faces
        except ImportError:  # the geometry engine is optional for pictures
            describe_faces = None
        if describe_faces is not None:
            desc = {int(d["id"]): str(d.get("description") or "") for d in describe_faces(geometry, known)}
    out = {}
    for f in known:
        parts = [p for p in (geometry.face(f).name, desc.get(f)) if p]
        if parts:
            out[f] = ": ".join(str(p) for p in parts)
    return out


def _id_list(ids, most: int = ID_LIST_MAX) -> str:
    ids = list(ids)
    more = f" and {len(ids) - most} more" if len(ids) > most else ""
    return ", ".join(str(i) for i in ids[:most]) + more if ids else "none"


def _to_number(mesh: Mesh | Tessellation, area: dict[int, float], faces: list[int], limit: int) -> list[int]:
    """The faces that get a number when only ``limit`` may: the largest; of equal ones, some spread over the part."""
    if len(faces) <= limit:
        return list(faces)
    if limit <= 0:
        return []
    size = {f: float(f"{area[f]:.3g}") for f in faces}  # equal holes differ in the last digits
    last = sorted(size.values(), reverse=True)[limit - 1]
    chosen, equal = [f for f in faces if size[f] > last], [f for f in faces if size[f] == last]
    ids, of = np.unique(mesh.tri_face, return_inverse=True)
    middle = (mesh.nodes if isinstance(mesh, Mesh) else mesh.vertices)[_corner_tris(mesh)].mean(axis=1)
    centre = np.column_stack([np.bincount(of, weights=middle[:, k]) for k in range(3)]) / np.bincount(of)[:, None]
    at = centre[np.searchsorted(ids, equal)]
    gap = np.full(len(equal), np.inf)  # distance of each to the nearest one chosen
    while len(chosen) < limit:
        k = int(np.argmax(gap))
        chosen.append(equal[k])
        gap = np.minimum(gap, np.linalg.norm(at - at[k], axis=1))
    return sorted(chosen)


def _numbered_note(views: list[ViewInfo], faces: list[int], left_out: list[int]) -> list[str]:
    """Said in the picture and in its record when the limit left faces out: how many of ``faces`` really have a number."""
    if not left_out:
        return []
    drawn = {lab.face for v in views for lab in v.labels} & {*faces}
    return [f"Only {len(drawn)} of {len(faces)} faces carry a number: more would hide the part."]


# ============================================================================ layouts
@dataclass
class _Layout:
    title: tuple[int, int, int, int]
    view: tuple[int, int, int, int]
    side: tuple[int, int, int, int] | None
    notes: tuple[int, int, int, int] | None


def _title_lines(canvas: Canvas, title: str, px: int) -> tuple[int, list[str]]:
    """Font size and lines of a heading: smaller when it is long, and wrapped when that is not enough."""
    room = canvas.width - 1.4 * px
    smallest = max(FONT_MIN_PX, round(TITLE_SHRINK * (px + 2)))
    for size in range(px + 2, smallest - 1, -1):
        if canvas.text_size(title, size, True)[0] <= room:
            return size, [title]
    return smallest, canvas.wrap(title, smallest, room, True)


def _layout(canvas: Canvas, px: int, notes: list[str], side_width: int = 0, title: str = "") -> tuple[_Layout, list[str]]:
    """The areas of a picture. ``title``: the heading, or one at least as long, when its height is needed."""
    W, H = canvas.width, canvas.height
    size, heading = _title_lines(canvas, title, px)
    title_h = int(round(2.1 * px if len(heading) == 1 else 1.3 * size * len(heading) + 0.7 * px))
    note_px = max(FONT_MIN_PX - 1, px - 3)
    lines: list[str] = []
    for n in notes:
        lines.extend(canvas.wrap(n, note_px, W - 2 * px))
    notes_h = int(round(len(lines) * 1.4 * note_px + 0.8 * px)) if lines else 0
    view = (0, title_h, W - side_width, H - notes_h)
    side = (W - side_width, title_h, W, H - notes_h) if side_width else None
    note_box = (0, H - notes_h, W, H) if notes_h else None
    return _Layout((0, 0, W, title_h), view, side, note_box), lines


def _draw_title(canvas: Canvas, lay: _Layout, title: str, px: int) -> None:
    x0, y0, x1, y1 = lay.title
    size, lines = _title_lines(canvas, title, px)
    for k, line in enumerate(lines):
        canvas.text(x0 + 0.7 * px, 0.5 * (y0 + y1) + 1.3 * size * (k - 0.5 * (len(lines) - 1)), line, size, bold=True, anchor="lm")
    canvas.line([(x0, y1 - 0.5), (x1, y1 - 0.5)], fill=PANEL_RULE, width=1.0)


def _draw_notes(canvas: Canvas, lay: _Layout, lines: list[str], px: int) -> None:
    if lay.notes is None:
        return
    x0, y0, x1, _ = lay.notes
    note_px = max(FONT_MIN_PX - 1, px - 3)
    canvas.line([(x0, y0 + 0.5), (x1, y0 + 0.5)], fill=PANEL_RULE, width=1.0)
    y = y0 + 0.4 * px
    for line in lines:
        canvas.text(x0 + 0.7 * px, y, line, note_px)
        y += 1.4 * note_px


# ===================================================================== the face pictures
def _face_rgb(surf: Surface, colors: dict[int, str], default: str = PALE_GREY) -> np.ndarray:
    lut = {f: _rgb(c) for f, c in colors.items()}
    d = _rgb(default)
    uniq, inv = np.unique(surf.face, return_inverse=True)
    table = np.array([lut.get(int(f), d) for f in uniq], dtype=np.uint8)
    return table[inv]


def _render_view(scene: Scene, surf: Surface, cam: Camera) -> Frame:
    frame = scene.render(cam)
    edges = outline_mask(frame.ids)
    blend(frame.shaded, edges, INK, 0.85)
    return frame


def _note_room(lay: _Layout, px: int) -> int:
    """Lines that fit into the area for notes."""
    return 0 if lay.notes is None else max(1, int((lay.notes[3] - lay.notes[1]) / (1.4 * max(FONT_MIN_PX - 1, px - 3))))


def _cut(lines: list[str], room: int) -> list[str]:
    """The first ``room`` lines; the last one says when there are more."""
    return lines if len(lines) <= room else [*lines[: room - 1], "... more in the returned data"]


@dataclass
class _Shot:
    """One rendered view, before anything is written on it."""

    frame: Frame
    pixels: dict[int, float]  # visible area of each face, output pixels
    subpixel: set[int]  # faces of interest in front but smaller than a pixel

    def shows(self, faces) -> list[int]:
        return [f for f in faces if f in self.pixels or f in self.subpixel]


def _shoot(scene: Scene, surf: Surface, view: ViewSpec, w: int, h: int, faces) -> _Shot:
    """Render a view and find out which of ``faces`` it shows."""
    frame = _render_view(scene, surf, fit_camera(surf.points, view, w, h))
    pixels = frame.face_pixels()
    return _Shot(frame, pixels, set(_subpixel_anchors(frame, surf, [f for f in faces if f not in pixels])))


def _header_height(px: int) -> int:
    return int(round(1.7 * px))


def _view_panel(canvas: Canvas, shot: _Shot, surf: Surface, region, faces, px: int, *, numbered, header: bool = False,
                border_of=None, others=()) -> tuple[ViewInfo, records.Camera]:
    """Put a rendered view into ``region`` of the canvas and number its faces; returns what it shows, and its camera.

    ``numbered``: those of ``faces`` that get a number where this view shows them. ``others`` are faces to number in
    muted grey, for orientation, where there is room on the face.
    """
    x0, y0, x1, y1 = region
    head_h = _header_height(px) if header else 0
    h = y1 - y0 - head_h
    frame, cam = shot.frame, shot.frame.camera
    canvas.paste(frame.shaded, x0, y0 + head_h)
    oy = y0 + head_h
    triad_box = (2, h - 86, TRIAD_INSET + 52, h - 4)
    draw_triad(canvas, cam, x0 + TRIAD_INSET, oy + h - 44, px=max(FONT_MIN_PX - 1, px - 4))
    placer = Placer(frame.ids_out(), reserved=[triad_box])
    labs, _, _, unl = label_faces(canvas, frame, surf, placer, shot.shows(numbered), ox=x0, oy=oy, px=px, border_of=border_of)
    if len(others):
        labs = labs + label_faces(canvas, frame, surf, placer, others, ox=x0, oy=oy, px=max(FONT_MIN_PX, px - 4), muted=True)[0]
    if header:
        canvas.text(x0 + 0.6 * px, y0 + 0.5 * head_h, f"{cam.name}: {describe_direction(cam.direction)}",
                    max(FONT_MIN_PX, px - 1), bold=True, anchor="lm")
    own = {int(f) for f in np.unique(surf.face)}
    return ViewInfo(name=cam.name, direction=tuple(float(c) for c in cam.direction), up=tuple(float(c) for c in cam.up),
                    region=(x0, y0, x1, y1), face_pixels={f: p for f, p in shot.pixels.items() if f in own}, subpixel=sorted(shot.subpixel),
                    hidden=sorted({*faces} - {*shot.shows(faces)}), labels=labs, unlabelled=sorted(unl)), cam.record()


def render_faces(mesh: Mesh | Tessellation, path: str | Path, *, face_ids=None, labels: bool = True, view: ViewSpec = "iso",
                 size: tuple[int, int] = DEFAULT_SIZE, geometry: GeometryModel | None = None, caption: str | None = None,
                 max_labels: int | None = None) -> RenderInfo:
    """Draw every CAD face (or ``face_ids``) in its own colour with its id; hidden faces are listed below.

    ``caption`` replaces the heading; what the heading says otherwise then stands in the notes. ``max_labels`` limits the
    numbers; default: ``MAX_LABELS``, or all of ``face_ids`` when they are given. ``not_numbered`` lists the faces left out.
    """
    t0 = time.perf_counter()
    W, H = (int(v) for v in size)
    all_faces = [int(f) for f in np.unique(mesh.tri_face)]
    faces = all_faces if face_ids is None else _check_faces(mesh, face_ids)
    surf = mesh_surface(mesh)
    colors, clashes = face_colors(mesh)
    names = _face_names(geometry, faces, describe=True)
    canvas = Canvas(W, H)
    px = font_px(W, H)
    side_w = int(min(0.3 * W, max(canvas.text_size(f"{f}  {n}", px - 3)[0] for f, n in names.items()) + 2.5 * px)) if names else 0
    limit = max_labels if max_labels is not None else MAX_LABELS if face_ids is None else len(faces)

    def heading(name: str, direction, visible: int, hidden: int) -> str:
        return f"view {name}, {describe_direction(np.asarray(direction))}: {len(faces)} faces, {visible} visible, {hidden} hidden"

    owner = f"{geometry.name}: " if geometry is not None else ""
    # heading and notes depend on the render; lay out for a heading at least as long and two lines of notes, then fill them
    longest = caption or f"{owner}CAD faces, {heading(*view_direction(view)[:2], len(faces), len(faces))}"
    lay, _ = _layout(canvas, px, ["x"] * (2 + (labels and len(faces) > limit) + (caption is not None)), side_w, longest)
    rgb = _face_rgb(surf, {f: colors[f] for f in faces})
    with Scene(lay.view[2] - lay.view[0], lay.view[3] - lay.view[1], asked=(W, H)) as scene:
        scene.add(surf.shape(), cell_rgb=rgb, ids=surf.face, smooth=surf.curved)
        shot = _shoot(scene, surf, view, lay.view[2] - lay.view[0], lay.view[3] - lay.view[1], faces)
    shown = shot.shows(faces) if labels else []
    numbered = _to_number(mesh, face_integrals(mesh)[0] if len(shown) > limit else {}, shown, limit)
    info, camera = _view_panel(canvas, shot, surf, lay.view, faces, px, numbered=numbered)
    not_numbered = sorted({*shown} - {*numbered})
    left_out = _numbered_note([info], faces, not_numbered)
    said = heading(info.name, info.direction, len(info.visible), len(info.hidden))
    notes = [
        *([f"{said[0].upper()}{said[1:]}."] if caption else []), *left_out,
        f"Not visible in this view: {_id_list(info.hidden)}." if info.hidden else "Every face listed is visible in this view.",
    ]
    if info.subpixel:
        notes.append(f"Smaller than a pixel here (leader only): {_id_list(info.subpixel)}.")
    if info.unlabelled:
        notes.append(f"Visible but no room for a label: {_id_list(info.unlabelled)}; see the face sheet.")
    _, note_lines = _layout(canvas, px, notes, side_w)
    _draw_notes(canvas, lay, _cut(note_lines, _note_room(lay, px)), px)
    title = caption or f"{owner}CAD faces, {said}"
    _draw_title(canvas, lay, title, px)
    legend = [title, *note_lines]
    if names and lay.side is not None:
        legend.extend(_draw_names(canvas, lay.side, names, px, info.visible))
    canvas.save(path)
    visibility = {f: ([info.name] if f in info.visible else []) for f in faces}
    return RenderInfo(path=str(path), kind="faces", width=W, height=H, title=title, views=[info], cameras=[camera], visibility=visibility,
                      not_visible=sorted(info.hidden), not_numbered=not_numbered,
                      legend=legend, seconds=time.perf_counter() - t0,
                      notes=[*left_out, *([f"{clashes} pairs of touching faces share a colour"] if clashes else [])],
                      data={"colors": {str(f): colors[f] for f in faces}, "names": {str(k): v for k, v in names.items()}})


def _draw_names(canvas: Canvas, side, names: dict[int, str], px: int, visible=()) -> list[str]:
    """Side panel: face id and name or description, faces visible in the view first, wrapped to the panel."""
    x0, y0, x1, y1 = side
    canvas.line([(x0 + 0.5, y0), (x0 + 0.5, y1)], fill=PANEL_RULE, width=1.0)
    vis = set(visible)
    items = sorted(names.items(), key=lambda kv: (kv[0] not in vis, kv[0]))
    y = y0 + 0.6 * px
    for lpx in range(max(FONT_MIN_PX - 1, px - 3), FONT_MIN_PX - 2, -1):  # shrink the text until every row fits
        lh = 1.3 * lpx
        indent = canvas.text_size("0000", lpx, True)[0]
        width = x1 - x0 - 1.2 * px - indent
        if y + 1.6 * lpx + sum(lh * len(canvas.wrap(n, lpx, width)) + 0.25 * lpx for _, n in items) + lh <= y1:
            break
    canvas.text(x0 + 0.6 * px, y, "Faces", lpx, bold=True)
    y += 1.6 * lpx
    out = ["Faces:"]
    for k, (f, n) in enumerate(items):
        lines = canvas.wrap(n, lpx, width)
        if y + lh * (len(lines) + 1) > y1:
            line = f"... {len(items) - k} more (in the returned data)"
            canvas.text(x0 + 0.6 * px, y, line, lpx, fill=INK_SECONDARY)
            out.append(line)
            break
        canvas.text(x0 + 0.6 * px, y, f"{f}", lpx, bold=True, fill=INK if f in vis else INK_SECONDARY)
        for line in lines:
            canvas.text(x0 + 0.6 * px + indent, y, line, lpx, fill=INK if f in vis else INK_SECONDARY)
            y += lh
        y += 0.25 * lpx
        out.append(f"{f}: {n}")
    return out


def _grid(n: int) -> tuple[int, int]:
    cols = math.ceil(math.sqrt(n))
    return cols, math.ceil(n / cols)


def _extra_views(surf: Surface, unseen: list[int], limit: int) -> list[tuple[float, float, float]]:
    """Directions toward faces no standard view shows: each face's mean outward normal."""
    areas, normals = surf.tri_area_normal()
    cand = []
    for f in unseen:
        sel = surf.face == f
        a = areas[sel]
        v = (a[:, None] * normals[sel]).sum(axis=0)
        if np.linalg.norm(v) > 0.3 * a.sum():  # a closed face (a bore) has no single outward direction
            cand.append((float(a.sum()), f, v / np.linalg.norm(v)))
    cand.sort(key=lambda c: (-c[0], c[1]))
    out: list[np.ndarray] = []
    for _, _, v in cand:
        if len(out) >= limit:
            break
        if all(v @ u < EXTRA_VIEW_SPREAD for u in out):
            out.append(v)
    return [tuple(float(c) for c in v) for v in out]


def _faces_seen(scene: Scene, surf: Surface, views, w: int, h: int, faces) -> set[int]:
    seen: set[int] = set()
    for v in views:
        frame = scene.render(fit_camera(surf.points, v, w, h))
        seen |= set(frame.face_pixels())
        seen |= set(_subpixel_anchors(frame, surf, [f for f in faces if f not in seen]))
    return seen


def render_face_sheet(mesh: Mesh | Tessellation, path: str | Path, *, views=SHEET_VIEWS, size: tuple[int, int] = SHEET_SIZE,
                      geometry: GeometryModel | None = None, extra_views: int = MAX_EXTRA_VIEWS,
                      face_ids=None, max_labels: int | None = None) -> RenderInfo:
    """A sheet of views so every face is labelled in at least one; reports which views show which faces.

    ``max_labels`` limits the faces that get a number; default: ``MAX_LABELS``, or all of ``face_ids`` when they are given.
    ``not_numbered`` of the record lists the faces left out.

    When the standard views miss a face, up to ``extra_views`` views are added along the mean outward
    normal of the missed faces. Faces that no view shows (for example inside a bore) are listed.
    """
    t0 = time.perf_counter()
    W, H = (int(v) for v in size)
    faces = [int(f) for f in np.unique(mesh.tri_face)] if face_ids is None else _check_faces(mesh, face_ids)
    surf = mesh_surface(mesh)
    colors, clashes = face_colors(mesh)
    rgb = _face_rgb(surf, colors)
    canvas = Canvas(W, H)
    views = list(views)
    cols, rows = _grid(len(views))
    px0 = font_px(W // cols, H // rows)
    limit = max_labels if max_labels is not None else MAX_LABELS if face_ids is None else len(faces)

    def heading(n_views: int) -> str:
        return (f"{geometry.name}: " if geometry is not None else "") + f"Face sheet: {len(faces)} faces in {n_views} views"

    lay, _ = _layout(canvas, px0, ["x"] * (2 + (len(faces) > limit)), title=heading(len(views) + max(0, extra_views)))
    vw, vh = lay.view[2] - lay.view[0], lay.view[3] - lay.view[1]
    if extra_views > 0:
        with Scene(*AUTO_VIEW_SIZE, ids_only=True) as probe:
            probe.add(surf.shape(), ids=surf.face)
            seen = _faces_seen(probe, surf, views, *AUTO_VIEW_SIZE, faces)
            unseen = [f for f in faces if f not in seen]
            views += _extra_views(surf, unseen, extra_views) if unseen else []
        cols, rows = _grid(len(views))
    pw, ph = vw // cols, vh // rows
    px = font_px(pw, ph)
    infos: list[ViewInfo] = []
    cameras: list[records.Camera] = []
    with Scene(pw, ph - _header_height(px), asked=(W, H)) as scene:
        scene.add(surf.shape(), cell_rgb=rgb, ids=surf.face, smooth=surf.curved)
        shots = [_shoot(scene, surf, v, pw, ph - _header_height(px), faces) for v in views]
    seen_faces = [f for f in faces if any(s.shows([f]) for s in shots)]
    numbered = _to_number(mesh, face_integrals(mesh)[0] if len(seen_faces) > limit else {}, seen_faces, limit)
    for k, shot in enumerate(shots):
        r, c = divmod(k, cols)
        region = (lay.view[0] + c * pw, lay.view[1] + r * ph, lay.view[0] + (c + 1) * pw, lay.view[1] + (r + 1) * ph)
        info, camera = _view_panel(canvas, shot, surf, region, faces, px, numbered=numbered, header=True)
        infos.append(info)
        cameras.append(camera)
    not_numbered = sorted({*seen_faces} - {*numbered})
    left_out = _numbered_note(infos, faces, not_numbered)
    for k in range(1, cols):
        x = lay.view[0] + k * pw
        canvas.line([(x, lay.view[1]), (x, lay.view[1] + rows * ph)], fill=PANEL_RULE, width=1.0)
    for k in range(1, rows):
        y = lay.view[1] + k * ph
        canvas.line([(lay.view[0], y), (lay.view[0] + cols * pw, y)], fill=PANEL_RULE, width=1.0)
    visibility = {f: [i.name for i in infos if f in i.visible] for f in faces}
    labelled = {f: [i.name for i in infos if any(lab.face == f for lab in i.labels)] for f in faces}
    nowhere = [f for f in faces if not visibility[f]]
    unlabelled = [f for f in numbered if visibility[f] and not labelled[f]]
    notes = [*left_out, f"Visible in no view: {_id_list(nowhere)}." if nowhere else "Every face is visible in at least one view."]
    if unlabelled:
        notes.append(f"Visible but never labelled (too crowded): {_id_list(unlabelled)}.")
    names = _face_names(geometry, faces)
    if names:
        notes.append("Names: " + "; ".join(f"{f} {n}" for f, n in sorted(names.items())))
    _, note_lines = _layout(canvas, px0, notes)
    note_lines = _cut(note_lines, _note_room(lay, px0))
    _draw_notes(canvas, lay, note_lines, px0)
    title = heading(len(infos))
    _draw_title(canvas, lay, title, px0)
    canvas.save(path)
    return RenderInfo(path=str(path), kind="face_sheet", width=W, height=H, title=title, views=infos, cameras=cameras, visibility=visibility,
                      not_visible=nowhere, not_numbered=not_numbered, legend=[title, *note_lines],
                      seconds=time.perf_counter() - t0,
                      notes=[*left_out, *([f"{clashes} pairs of touching faces share a colour"] if clashes else [])],
                      data={"labelled": {str(f): v for f, v in labelled.items()}, "unlabelled": unlabelled,
                            "colors": {str(f): colors[f] for f in faces}, "names": {str(k): v for k, v in names.items()}})


def choose_views(mesh: Mesh | Tessellation, face_ids, *, candidates=AUTO_VIEWS, max_views: int = 2,
                 weights: dict[int, float] | None = None) -> list[str]:
    """Pick the fewest candidate views (at most ``max_views``) that show the most of the given faces.

    A view scores the summed ``weights`` (default 1) of the faces it shows by more than a sliver. On a tie an
    oblique view beats a straight one (in a straight view the arrows and edges along it are seen end-on), then
    the larger visible area wins, then the earlier candidate.
    """
    faces = _check_faces(mesh, face_ids)
    surf = mesh_surface(mesh)
    scores = []
    with Scene(*AUTO_VIEW_SIZE, ids_only=True) as probe:
        probe.add(surf.shape(), ids=surf.face)
        for v in candidates:
            cam = fit_camera(surf.points, v, *AUTO_VIEW_SIZE)
            frame = probe.render(cam)
            pix = frame.face_pixels()
            pixel_area = cam.scale**2  # views differ in zoom: compare m^2, not pixels
            shown = {f: pix.get(f, 0.0) * pixel_area for f in faces}
            shown.update(dict.fromkeys(_subpixel_anchors(frame, surf, [f for f in faces if f not in pix]), 1e-3 * pixel_area))
            scores.append((v, shown))
    most = {f: max(shown[f] for _, shown in scores) for f in faces}
    oblique = {v: bool(np.count_nonzero(np.abs(view_direction(v)[1]) > 0.2) == 3) for v, _ in scores}
    wt = weights or {}
    chosen: list[str] = []
    left = set(faces)
    while left and len(chosen) < max_views:
        best = max(scores, key=lambda s: (sum(wt.get(f, 1.0) for f in left if s[1][f] > AUTO_VIEW_SLIVER * most[f]),
                                          oblique[s[0]], sum(s[1][f] for f in left)))
        if not any(best[1][f] > 0 for f in left):
            break
        chosen.append(best[0])
        left -= {f for f in left if best[1][f] > 0}
    return chosen or [candidates[0]]


def highlight_faces(mesh: Mesh | Tessellation, face_ids, path: str | Path, *, caption: str | None = None,
                    view: ViewSpec = "auto", size: tuple[int, int] = DEFAULT_SIZE,
                    geometry: GeometryModel | None = None, color: str = HIGHLIGHT,
                    label_others: bool = True, max_labels: int = MAX_LABELS) -> RenderInfo:
    """The chosen faces in a strong colour on a pale grey part, numbered, to confirm a selection.

    ``view="auto"`` picks the view that shows the most of the selection and adds a second view when one
    view cannot show every chosen face. ``label_others`` numbers the other visible faces in muted grey. At most
    ``max_labels`` faces get a number, the chosen ones first; ``not_numbered`` lists the chosen ones left out.
    """
    t0 = time.perf_counter()
    W, H = (int(v) for v in size)
    faces = _check_faces(mesh, face_ids)
    views = choose_views(mesh, faces) if view == "auto" else [view]
    surf = mesh_surface(mesh)
    rgb = _face_rgb(surf, {f: color for f in faces}, default=PALE_GREY)
    canvas = Canvas(W, H)
    px = font_px(W // len(views), H)
    title = caption or f"Selected face{'s' if len(faces) > 1 else ''} {_id_list(faces, TITLE_ID_LIST_MAX)}: is this the selection you mean?"
    lay, _ = _layout(canvas, px, ["x"] * (2 + (len(faces) > max_labels)), title=title)
    vw, vh = lay.view[2] - lay.view[0], lay.view[3] - lay.view[1]
    pw = vw // len(views)
    infos: list[ViewInfo] = []
    cameras: list[records.Camera] = []
    with Scene(pw, vh - _header_height(px), asked=(W, H)) as scene:
        scene.add(surf.shape(), cell_rgb=rgb, ids=surf.face, smooth=surf.curved)
        shots = [_shoot(scene, surf, v, pw, vh - _header_height(px), faces) for v in views]
    areas = face_integrals(mesh)[0]
    seen_faces = [f for f in faces if any(s.shows([f]) for s in shots)]
    numbered = _to_number(mesh, areas, seen_faces, max_labels)
    rest = sorted({f for s in shots for f in s.pixels} - {*faces}) if label_others else []
    others = _to_number(mesh, areas, rest, max_labels - len(numbered))
    for k, shot in enumerate(shots):
        region = (lay.view[0] + k * pw, lay.view[1], lay.view[0] + (k + 1) * pw, lay.view[3])
        info, camera = _view_panel(canvas, shot, surf, region, faces, px, numbered=numbered, header=True, border_of=lambda f: color, others=others)
        infos.append(info)
        cameras.append(camera)
    not_numbered = sorted({*seen_faces} - {*numbered})
    left_out = _numbered_note(infos, faces, not_numbered)
    if len(views) > 1:
        x = lay.view[0] + pw
        canvas.line([(x, lay.view[1]), (x, lay.view[3])], fill=PANEL_RULE, width=1.0)
    area = float(sum(areas[f] for f in faces))
    names = _face_names(geometry, faces, describe=True)
    named = "; ".join(f"{f} {n}" for f, n in sorted(names.items()))
    visibility = {f: [i.name for i in infos if f in i.visible] for f in faces}
    nowhere = [f for f in faces if not visibility[f]]
    notes = [*left_out, f"{len(faces)} face{'s' if len(faces) > 1 else ''}, total area {format_quantity(area, 'area')}"
             + (f" ({named})" if named else "") + "."]
    if nowhere:
        notes.append(f"Not visible in any view shown: {_id_list(nowhere)}.")
    _, note_lines = _layout(canvas, px, notes)
    _draw_notes(canvas, lay, _cut(note_lines, _note_room(lay, px)), px)
    _draw_title(canvas, lay, title, px)
    canvas.save(path)
    return RenderInfo(path=str(path), kind="highlight", width=W, height=H, title=title, views=infos, cameras=cameras, visibility=visibility,
                      not_visible=nowhere, not_numbered=not_numbered, notes=left_out, legend=[title, *note_lines], seconds=time.perf_counter() - t0,
                      data={"faces": faces, "area": area, "names": {str(k): v for k, v in names.items()}})
