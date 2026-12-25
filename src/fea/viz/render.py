"""Off-screen pictures of results: PNG files that the owner and a vision model read the same way.

Every picture carries a title, a legend in engineering units whose range is the data range, markers at
the maximum and minimum, a note on the deformation scale, and an orientation triad (z up). Rendering
uses VTK directly, off-screen; on Windows that is an OpenGL (WGL) context on the GPU that drives the
display, so it needs a logged-in user session but no visible window.

Views use parallel projection. Standard views: ``iso`` looks from (+x, -y, +z); ``iso_back`` from
(-x, +y, +z); ``front`` from -y; ``back`` from +y; ``right`` from +x; ``left`` from -x; ``top`` from +z;
``bottom`` from -z.
"""

from __future__ import annotations

import itertools
import logging
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import numpy as np

from fea.core.errors import InputError
from fea.core.mesh import Mesh
from fea.viz import card, style
from fea.viz.grid import (
    SurfaceArrays,
    cad_edge_segments,
    element_edge_segments,
    linear_tets,
    point_normals,
    select_tris,
    selected_nodes,
    surface_arrays,
)
from fea.viz.info import Camera, Extreme, FramesInfo, RenderInfo, ViewInfo

__all__ = [
    "VIEWS", "Camera", "Extreme", "FramesInfo", "RenderInfo", "render_field", "render_mode_frames", "render_step_frames",
    "render_vectors", "render_views",
]

log = logging.getLogger(__name__)

#: Automatic deformation scale: the largest displacement is drawn at about this fraction of the model
#: size (the largest side of the bounding box). The factor is rounded down to 1, 2 or 5 x 10^k and is
#: never below 1, so a large-deformation result is drawn at true scale.
AUTO_DEFORMATION_FRACTION = 0.10
#: Displacements smaller than this fraction of the model size count as zero (no deformed shape).
ZERO_DISPLACEMENT_FRACTION = 1e-12
#: Empty border kept around the model inside its area, as a fraction of that area.
FIT_PADDING = 0.07
#: Arrows: the longest is this fraction of the model size; the shortest drawn is this fraction of the
#: longest (colour carries the magnitude); at most this many arrows; vectors below this fraction of the
#: largest are not drawn.
ARROW_LENGTH_FRACTION = 0.12
ARROW_MIN_LENGTH_FRACTION = 0.25
DEFAULT_MAX_ARROWS = 300
#: A component of a vector sum smaller than this fraction of the sum of magnitudes is shown as 0.
SUM_ZERO_FRACTION = 1e-12
VECTOR_ZERO_FRACTION = 1e-6
#: Extremes: values within this fraction of the range count as tied; up to this many tied nodes are
#: tried to find one visible in the view; a ray from a node towards the camera must clear the surface
#: by this fraction of the model size to count as blocked.
EXTREME_TIE_FRACTION = 1e-9
EXTREME_MAX_CANDIDATES = 16
EXTREME_RAY_EPS = 1e-6
#: A node is seen when the surface drawn next to it in the picture is the one it lies on. "Next to it": this many
#: points on a circle of this radius (px) around it. "The one it lies on": the front-most surface there is at most
#: this many radii nearer to or further from the viewer (along a contour line the depth of a steep surface is constant).
SEEN_PROBES = 16
SEEN_PROBE_RADIUS_PX = 1.0
SEEN_DEPTH_RADII = 5.0
SEEN_MIN_PROBES = 3  # fewer places on the circle that show the surface at the point: a sliver thinner than half a pixel
#: Smallest marker ring radius in pixels, so markers stay visible in small pictures.
MIN_MARKER_RADIUS_PX = 6
#: Written in a picture of an element field that is not smoothed to the nodes.
ELEMENT_NOTE = "One colour per element: the values are those of the elements, not averaged at the nodes."
#: Fields whose dimensionless unit is a length ratio: drawn in µm/m or % instead of as a bare number.
STRAIN_FIELDS = ("strain", "plastic_strain")
#: Step kinds whose displacement is a shape without a physical amplitude.
MODE_KINDS = ("mode", "buckling_mode")
#: An animation over the steps of a result: most frames, and most pixels a side. Every frame is kept as a file and packed twice.
MAX_STEP_FRAMES = 60
MAX_STEP_FRAME_PIXELS = 1600
#: How long the last frame of such an animation stands before it starts again (ms), so that the end can be read.
LAST_FRAME_MS = 1500
#: Default views of a 2 x 2 sheet: two opposite isometric views see five of the six sides.
SHEET_VIEWS = ("iso", "iso_back", "front", "top")

#: Direction from the model towards the camera, and the screen-up direction.
VIEWS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "iso": ((1.0, -1.0, 1.0), (0.0, 0.0, 1.0)),
    "iso_back": ((-1.0, 1.0, 1.0), (0.0, 0.0, 1.0)),
    "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "back": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "bottom": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
}
VIEW_CAPTIONS = {
    "iso": "Isometric (from +x, -y, +z)", "iso_back": "Isometric (from -x, +y, +z)", "front": "Front (from -y)",
    "back": "Back (from +y)", "right": "Right (from +x)", "left": "Left (from -x)", "top": "Top (from +z)",
    "bottom": "Bottom (from -z)",
}


# =============================================================================== VTK plumbing
def _vtk():
    """Import the VTK modules rendering needs (registers the OpenGL and FreeType factories)."""
    import vtkmodules.vtkRenderingFreeType  # noqa: F401
    import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
    from vtkmodules import vtkCommonCore, vtkCommonDataModel, vtkFiltersCore, vtkRenderingCore
    from vtkmodules.util import numpy_support

    style.vtk_messages_to_stderr()
    return vtkCommonCore, vtkCommonDataModel, vtkFiltersCore, vtkRenderingCore, numpy_support


def _id_array(a: np.ndarray):
    _, _, _, _, ns = _vtk()
    from vtkmodules.vtkCommonCore import VTK_ID_TYPE

    return ns.numpy_to_vtk(np.ascontiguousarray(a, dtype=np.int64), deep=True, array_type=VTK_ID_TYPE)


def _cells(conn: np.ndarray):
    """A vtkCellArray of equal-size cells from an (n, k) connectivity array."""
    _, dm, _, _, _ = _vtk()
    conn = np.asarray(conn, dtype=np.int64)
    n, k = conn.shape
    cells = dm.vtkCellArray()
    cells.SetData(_id_array(np.arange(0, (n + 1) * k, k)), _id_array(conn.ravel()))
    return cells


def _polydata(points: np.ndarray, *, triangles=None, lines=None, scalars=None, normals=None, colors=None):
    core, dm, _, _, ns = _vtk()
    poly = dm.vtkPolyData()
    pts = core.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(points, dtype=np.float64), deep=True))
    poly.SetPoints(pts)
    if triangles is not None:
        poly.SetPolys(_cells(triangles))
    if lines is not None:
        poly.SetLines(_cells(lines))
    if scalars is not None:
        arr = ns.numpy_to_vtk(np.ascontiguousarray(scalars, dtype=np.float64), deep=True)
        arr.SetName("values")
        poly.GetPointData().SetScalars(arr)
    if normals is not None:
        arr = ns.numpy_to_vtk(np.ascontiguousarray(normals, dtype=np.float32), deep=True)
        arr.SetName("Normals")
        poly.GetPointData().SetNormals(arr)
    if colors is not None:  # per-cell RGB 0..1
        arr = ns.numpy_to_vtk(np.ascontiguousarray(np.round(np.asarray(colors) * 255), dtype=np.uint8), deep=True)
        arr.SetName("colors")
        poly.GetCellData().SetScalars(arr)
    return poly


def _text_property(px: int, *, bold: bool = False, color=style.TEXT, justify: str = "left", vjust: str = "bottom"):
    core, _, _, rc, _ = _vtk()
    p = rc.vtkTextProperty()
    font = style.font_file(bold)
    if font is not None:
        p.SetFontFamily(core.VTK_FONT_FILE)
        p.SetFontFile(str(font))
    else:
        p.SetFontFamilyToArial()
        p.SetBold(bold)
    p.SetFontSize(int(px))
    p.SetColor(*color)
    p.SetJustification({"left": 0, "center": 1, "right": 2}[justify])
    p.SetVerticalJustification({"bottom": 0, "center": 1, "top": 2}[vjust])
    return p


def _text_size(text: str, px: int, bold: bool = False) -> tuple[int, int]:
    """Width and height in pixels of one line of text."""
    _, _, _, rc, _ = _vtk()
    bb = [0, 0, 0, 0]
    rc.vtkTextRenderer.GetInstance().GetBoundingBox(_text_property(px, bold=bold), text, bb, 72)
    return bb[1] - bb[0] + 1, bb[3] - bb[2] + 1


#: The space between a number and its unit.
_UNIT_GAP = re.compile(r"(?<=\d) (?=[A-Za-zµ°%])")


def _wrap(text: str, px: int, bold: bool, width: int, max_lines: int = 3) -> list[str]:
    """Greedy word wrap to ``width`` pixels. A number and its unit ("45.04 kN") stay on one line."""
    lines: list[str] = []
    for para in _UNIT_GAP.sub("\N{NO-BREAK SPACE}", text).split("\n"):
        line = ""
        for word in para.split(" "):
            trial = f"{line} {word}".strip()
            if line and _text_size(trial, px, bold)[0] > width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip() + " ..."
    return [line.replace("\N{NO-BREAK SPACE}", " ") for line in lines]


class _Canvas:
    """An off-screen render window with a white back layer, 3D view layers and a top 2D layer."""

    def __init__(self, width: int, height: int):
        _, _, _, rc, _ = _vtk()
        self.w, self.h = int(width), int(height)
        samples = card.samples_for(self.w, self.h, style.MULTISAMPLES)  # first: it refuses a picture that does not fit
        rw = rc.vtkRenderWindow()
        rw.SetOffScreenRendering(1)
        rw.SetSize(self.w, self.h)
        rw.SetMultiSamples(samples)
        self.notes: list[str] = []
        if samples < style.MULTISAMPLES:
            self.notes.append("The graphics card is nearly full, so the edges in this picture are drawn less smoothly.")
        rw.SetDPI(72)
        rw.SetNumberOfLayers(3)
        rw.SetAlphaBitPlanes(0)
        self.window = rw
        self.back = rc.vtkRenderer()
        self.back.SetLayer(0)
        self.back.SetBackground(*style.BACKGROUND)
        rw.AddRenderer(self.back)
        self.top = rc.vtkRenderer()
        self.top.SetLayer(2)
        self.top.SetInteractive(0)
        rw.AddRenderer(self.top)
        self.views: list[Any] = []

    def px(self, size: float) -> int:
        return style.px(size, self.h)

    def add_view(self, x0: int, y0: int, x1: int, y1: int):
        """A 3D renderer over the pixel box (x0, y0)-(x1, y1), origin bottom-left."""
        _, _, _, rc, _ = _vtk()
        r = rc.vtkRenderer()
        r.SetLayer(1)
        r.SetViewport(x0 / self.w, y0 / self.h, x1 / self.w, y1 / self.h)
        r.AutomaticLightCreationOff()
        for pos, intensity in style.LIGHTS:
            light = rc.vtkLight()
            light.SetLightTypeToCameraLight()
            light.SetPosition(*pos)
            light.SetFocalPoint(0.0, 0.0, 0.0)
            light.SetIntensity(intensity)
            r.AddLight(light)
        self.window.AddRenderer(r)
        self.views.append(r)
        return r

    def text(self, s: str, x: float, y: float, px: int, *, bold=False, color=style.TEXT, justify="left", vjust="bottom", layer="back"):
        _, _, _, rc, _ = _vtk()
        actor = rc.vtkTextActor()
        actor.SetInput(s)
        actor.SetTextProperty(_text_property(px, bold=bold, color=color, justify=justify, vjust=vjust))
        actor.SetDisplayPosition(int(round(x)), int(round(y)))
        (self.back if layer == "back" else self.top).AddViewProp(actor)
        return actor

    def shape2d(self, points: np.ndarray, *, lines=None, triangles=None, color=style.TEXT, width: float = 1.0,
                opacity: float = 1.0, cell_colors=None, layer="top"):
        _, _, _, rc, _ = _vtk()
        pts3 = np.column_stack([np.asarray(points, dtype=np.float64), np.zeros(len(points))])
        poly = _polydata(pts3, triangles=triangles, lines=lines, colors=cell_colors)
        mapper = rc.vtkPolyDataMapper2D()
        mapper.SetInputData(poly)
        if cell_colors is not None:
            mapper.SetScalarModeToUseCellData()
            mapper.SetColorModeToDirectScalars()
        else:
            mapper.ScalarVisibilityOff()
        actor = rc.vtkActor2D()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*color)
        prop.SetLineWidth(width)
        prop.SetOpacity(opacity)
        (self.back if layer == "back" else self.top).AddViewProp(actor)
        return actor

    def render(self) -> None:
        self.window.Render()

    def image(self) -> np.ndarray:
        """The rendered picture as (h, w, 3) uint8, top row first."""
        _, _, _, rc, ns = _vtk()
        self.window.Render()
        grab = rc.vtkWindowToImageFilter()
        grab.SetInput(self.window)
        grab.SetInputBufferTypeToRGB()
        grab.ReadFrontBufferOff()
        grab.ShouldRerenderOff()
        grab.Update()
        img = grab.GetOutput()
        w, h, _ = img.GetDimensions()
        arr = ns.vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h, w, -1)
        return np.ascontiguousarray(arr[::-1, :, :3])

    def close(self) -> None:
        self.window.Finalize()


def _write_png(image: np.ndarray, path: Path) -> None:
    from PIL import Image

    style.save_png(Image.fromarray(image), path)


def _mesh_actor(renderer, points, triangles, *, scalars=None, lut=None, display_range=None, color=style.SURFACE_PLAIN,
                normals=None, opacity: float = 1.0):
    """A shaded surface; coloured through ``lut`` when ``scalars`` are given."""
    _, _, _, rc, _ = _vtk()
    if normals is None:
        normals = point_normals(points, triangles)
    poly = _polydata(points, triangles=triangles, scalars=scalars, normals=normals)
    mapper = rc.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    if scalars is not None:
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(*display_range)
        mapper.SetScalarModeToUsePointData()
        mapper.SetColorModeToMapScalars()
        mapper.SetInterpolateScalarsBeforeMapping(1)
        mapper.ScalarVisibilityOn()
    else:
        mapper.ScalarVisibilityOff()
    actor = rc.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*color)
    prop.SetAmbient(style.AMBIENT)
    prop.SetDiffuse(style.DIFFUSE)
    prop.SetSpecular(style.SPECULAR)
    prop.SetInterpolationToGouraud()
    prop.SetOpacity(opacity)
    renderer.AddActor(actor)
    return actor


def _lines_actor(renderer, a: np.ndarray, b: np.ndarray, *, color, width: float):
    """Line segments from points ``a`` to ``b`` (k, 3), drawn on top of coincident surfaces."""
    _, _, _, rc, _ = _vtk()
    k = len(a)
    if k == 0:
        return None
    pts = np.empty((2 * k, 3))
    pts[0::2], pts[1::2] = a, b
    poly = _polydata(pts, lines=np.arange(2 * k).reshape(k, 2))
    mapper = rc.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.ScalarVisibilityOff()
    mapper.SetResolveCoincidentTopologyToPolygonOffset()
    mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-1.0, -4.0)
    actor = rc.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*color)
    prop.SetLineWidth(width)
    prop.LightingOff()
    renderer.AddActor(actor)
    return actor


def _lookup_table(colors: np.ndarray, lo: float, hi: float):
    core, _, _, _, _ = _vtk()
    lut = core.vtkLookupTable()
    lut.SetNumberOfTableValues(len(colors))
    for i, c in enumerate(colors):
        lut.SetTableValue(i, float(c[0]), float(c[1]), float(c[2]), 1.0)
    lut.SetTableRange(lo, hi)
    lut.SetNanColor(*style.NAN_COLOR, 1.0)
    lut.SetUseBelowRangeColor(0)
    lut.SetUseAboveRangeColor(0)
    return lut


# =============================================================================== field and model
@dataclass
class _Field:
    si_unit: str
    unit: style.DisplayUnit
    label: str
    data_lo: float
    data_hi: float
    lo: float  # colour range, SI
    hi: float
    cmap: str
    bands: int | None
    colors: np.ndarray  # table entries (bands or 256, 3)
    imax: int  # place of the maximum (over the judged places): a node, or an element or side as ``_Places`` numbers them
    imin: int
    notes: list[str] = field(default_factory=list)
    ceiling: float | None = None  # values from here up are a limit and not a value (the cap of a safety factor)

    @property
    def display_range(self) -> tuple[float, float]:
        a, b = self.unit.to_display([self.lo, self.hi])
        return float(a), float(b)

    def lut(self):
        a, b = self.display_range
        return _lookup_table(self.colors, a, b)

    def fmt(self, value_si: float) -> str:
        """A value in the legend's unit, or in its own unit when it is tiny there (81.6 Pa, not 8.16e-05 MPa)."""
        if self.ceiling is not None and value_si >= self.ceiling:
            return f"above {self.ceiling:g}"
        shown = float(self.unit.to_display(value_si))
        if self.unit.offset == 0.0 and shown != 0.0 and abs(shown) < 1e-2:
            return style.format_value(value_si, self.si_unit)
        return style.format_value(value_si, self.si_unit, unit=self.unit)


def _field_unit_label(name: str, step_kind: str | None) -> tuple[str, str]:
    """SI unit and legend label of a derived-field name, or of a stored field that has no derived entry."""
    from fea.core.results import FIELD_UNITS
    from fea.results.derive import FIELDS, field_info

    if name not in FIELDS and name in FIELD_UNITS:
        unit, label = FIELD_UNITS[name], name.replace("_", " ").capitalize()
    else:
        info = field_info(name, step_kind=step_kind)  # raises InputError for an unknown name
        unit, label = info["unit"], info["label"]
        if info.get("scale") == "relative":  # a mode shape: "relative" or "unit (note)"; say so in the label
            unit, _, note = unit.partition(" (")
            label = f"{label} ({note.rstrip(')') or 'relative'})"
            return ("" if unit == "relative" else unit), label
    if name.partition(".")[0] in STRAIN_FIELDS and style.canonical_unit(unit) == "":
        unit = "m/m"
    return unit, label


def _resolve_unit_label(unit: str | None, label: str | None, field_name: str | None, step_kind: str | None,
                        title: str) -> tuple[str, str]:
    """The unit and label to draw with: explicit values first, then those of ``field_name``; label falls back to title."""
    if field_name is not None and (unit is None or label is None):
        known_unit, known_label = _field_unit_label(field_name, step_kind)
        unit = known_unit if unit is None else unit
        label = label or known_label
    if unit is None:
        raise InputError("the picture needs a unit", code="missing_unit",
                         hint="pass unit= (SI, e.g. 'Pa'; '1' for none) or field= (e.g. 'stress.von_mises')")
    return unit, label or title


def _ceiling(field_name: str | None) -> float | None:
    """The cap of a safety factor field: a value there says "at least this much", so it is written "above 1000". None for other fields."""
    from fea.results.derive import SAFETY_FACTOR_CAP

    return SAFETY_FACTOR_CAP if field_name and field_name.startswith("safety_factor") else None


def _prepare_field(values: np.ndarray, judged: np.ndarray, *, unit: str, label: str, value_range, colormap, bands,
                   ceiling: float | None = None) -> _Field:
    """Ranges, display unit and colours of a node field judged on the node ids ``judged``."""
    v = values[judged]
    ok = np.isfinite(v)
    if not ok.any():
        raise InputError("the field has no finite value on the shown part", code="empty_field")
    jv = judged[ok]
    imax, imin = int(jv[np.argmax(v[ok])]), int(jv[np.argmin(v[ok])])
    data_lo, data_hi = float(values[imin]), float(values[imax])
    notes: list[str] = []
    safety = colormap == style.SAFETY
    if safety:  # its limits are what it is for, so nothing may move them
        if ceiling is None:
            raise InputError(f"the colour map '{style.SAFETY}' is for safety factors only", code="colormap_needs_safety_factor",
                             hint=f"for this field use one of: {', '.join(style.COLORMAP_KIND)}")
        if value_range is not None:
            raise InputError(f"the colour map '{style.SAFETY}' has a fixed range, {style.SAFETY_RANGE[0]:g} to {style.SAFETY_RANGE[1]:g}",
                             code="bad_range", hint="leave out value_range, or name another colour map")
        lo, hi = style.SAFETY_RANGE
        bands = len(style.SAFETY_COLORS)
        notes.append(style.SAFETY_NOTE)
    elif value_range is not None:
        lo, hi = (float(x) for x in value_range)
        if not hi > lo:
            raise InputError("value_range must be (low, high) with high > low", code="bad_range")
        notes.append("Colour scale fixed; values beyond it take the end colours.")
    else:
        lo, hi = data_lo, data_hi
    if hi == lo:  # a uniform field still needs a colour range
        pad = abs(lo) * 1e-6 or 1e-30
        lo, hi = lo - pad, hi + pad
        notes.append("The field is uniform.")
    disp = style.display_unit(unit, max(abs(lo), abs(hi)))
    if bands is not None and not 2 <= bands <= style.MAX_BANDS:
        raise InputError(f"bands must be from 2 to {style.MAX_BANDS}, or None for a continuous scale; got {bands}", code="bad_bands")
    dlo, dhi = (float(x) for x in disp.to_display([lo, hi]))
    # a diverging map centres on zero in SI and in display units alike (only temperature has an offset)
    centre_shift = float(disp.to_display(0.0))
    cmap = style.SAFETY if safety else style.pick_colormap(lo, hi, colormap)
    colors = np.array(style.SAFETY_COLORS) if safety else style.band_colors(cmap, dlo - centre_shift, dhi - centre_shift, bands or 256)
    return _Field(si_unit=unit, unit=disp, label=label, data_lo=data_lo, data_hi=data_hi, lo=lo, hi=hi, cmap=cmap,
                  bands=bands, colors=colors, imax=imax, imin=imin, notes=notes, ceiling=ceiling)


def _model_size(mesh: Mesh) -> float:
    lo, hi = mesh.bbox()
    return float(np.max(hi - lo)) or 1.0


def _scale_text(scale: float) -> str:
    return f"{scale:g}" if scale >= 1e-3 else f"{scale:.3g}"


def _mode_note(scale: float, *, auto: bool) -> str:
    return f"Mode shape drawn ×{style.format_number(scale)}{' to make it visible' if auto else ''}; its amplitude has no physical meaning."


def _deformation(mesh: Mesh, displacement, deformation_scale, step_kind: str | None = None) -> tuple[np.ndarray | None, float | None, str]:
    """Scaled displacement per node, the scale, and the note written in the picture.

    A mode shape has no physical amplitude: its automatic scale may be below 1, and the note gives no displacement.
    """
    if displacement is None or deformation_scale in (None, 0, 0.0):
        return None, None, ""
    u = np.asarray(displacement, dtype=np.float64)
    if u.shape != (mesh.n_nodes, 3):
        raise InputError(f"displacement must have shape ({mesh.n_nodes}, 3), got {u.shape}", code="bad_field_shape")
    umag = np.linalg.norm(u, axis=1)
    umax = float(np.nanmax(umag)) if umag.size else 0.0
    size = _model_size(mesh)
    if step_kind in MODE_KINDS and umax > 0.0:
        auto = deformation_scale == "auto"
        scale = style.round_down_nice(AUTO_DEFORMATION_FRACTION * size / umax) if auto else float(deformation_scale)
        return np.nan_to_num(u) * scale, scale, _mode_note(scale, auto=auto)
    if not umax > ZERO_DISPLACEMENT_FRACTION * size:
        return None, None, "No visible displacement; undeformed shape drawn."
    umax_text = style.format_value(umax, "m")
    if deformation_scale == "auto":
        scale = max(1.0, style.round_down_nice(AUTO_DEFORMATION_FRACTION * size / umax))
        if scale == 1.0:
            note = f"Deformed shape at true scale (×1); largest displacement {umax_text}."
        else:
            note = (f"Deformed shape ×{_scale_text(scale)} (auto: largest displacement {umax_text} drawn at about "
                    f"{AUTO_DEFORMATION_FRACTION:.0%} of the model size {style.format_value(size, 'm')}).")
    else:
        scale = float(deformation_scale)
        note = f"Deformed shape ×{_scale_text(scale)}; largest displacement {umax_text}."
    return np.nan_to_num(u) * scale, scale, note


def _parse_view(view) -> tuple[str, np.ndarray, np.ndarray] | Camera:
    if isinstance(view, Camera):
        return view
    if isinstance(view, dict):
        if "position" in view:
            return Camera(**{"view": "custom", **view})
        d = np.asarray(view.get("direction"), dtype=np.float64)
        up = np.asarray(view.get("view_up", (0.0, 0.0, 1.0)), dtype=np.float64)
        return _direction_view("custom", d, up)
    if isinstance(view, str):
        if view not in VIEWS:
            raise InputError(f"unknown view '{view}'", code="unknown_view", hint=f"views: {', '.join(VIEWS)}")
        d, up = VIEWS[view]
        return view, np.asarray(d, dtype=np.float64), np.asarray(up, dtype=np.float64)
    d = np.asarray(view, dtype=np.float64)
    if d.shape != (3,):
        raise InputError("view must be a name, a direction (dx, dy, dz) towards the camera, or a camera")
    return _direction_view("custom", d, np.array([0.0, 0.0, 1.0]))


def _direction_view(name: str, d: np.ndarray, up: np.ndarray) -> tuple[str, np.ndarray, np.ndarray]:
    if not np.linalg.norm(d) > 0:
        raise InputError("a view direction must not be zero")
    d = d / np.linalg.norm(d)
    if abs(float(np.dot(d, up / max(np.linalg.norm(up), 1e-300)))) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    return name, d, up


def _basis(camera: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Screen right, screen up and the direction of projection of a camera."""
    pos, foc = np.asarray(camera.position), np.asarray(camera.focal_point)
    dop = foc - pos
    dop /= np.linalg.norm(dop)
    right = np.cross(dop, np.asarray(camera.view_up))
    right /= np.linalg.norm(right)
    up = np.cross(right, dop)
    return right, up, dop


def _fit_camera(name: str, d: np.ndarray, up: np.ndarray, points: np.ndarray, viewport: tuple[int, int, int, int],
                area: tuple[int, int, int, int]) -> Camera:
    """A camera looking along -d that fits ``points`` inside the pixel box ``area`` of the ``viewport``."""
    x0, y0, x1, y1 = viewport
    ax0, ay0, ax1, ay1 = area
    centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
    radius = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0))) or 1.0
    tmp = Camera(view=name, position=tuple(centre + d * radius), focal_point=tuple(centre), view_up=tuple(up), parallel_scale=1.0)
    right, sup, _ = _basis(tmp)
    rel = points - centre
    u, v = rel @ right, rel @ sup
    w_world, h_world = max(float(np.ptp(u)), 1e-12 * radius), max(float(np.ptp(v)), 1e-12 * radius)
    aw, ah = (ax1 - ax0) * (1 - 2 * FIT_PADDING), (ay1 - ay0) * (1 - 2 * FIT_PADDING)
    k = min(aw / w_world, ah / h_world)  # pixels per metre
    uc, vc = 0.5 * (u.min() + u.max()), 0.5 * (v.min() + v.max())
    # put the model centre at the area centre: shift the focal point against the offset
    fu = uc - (0.5 * (ax0 + ax1) - 0.5 * (x0 + x1)) / k
    fv = vc - (0.5 * (ay0 + ay1) - 0.5 * (y0 + y1)) / k
    focal = centre + fu * right + fv * sup
    return Camera(view=name, position=tuple(focal + d * 4.0 * radius), focal_point=tuple(focal), view_up=tuple(sup),
                  parallel_scale=(y1 - y0) / (2.0 * k))


def _apply_camera(renderer, camera: Camera, points: np.ndarray) -> None:
    cam = renderer.GetActiveCamera()
    cam.ParallelProjectionOn()
    cam.SetFocalPoint(*camera.focal_point)
    cam.SetPosition(*camera.position)
    cam.SetViewUp(*camera.view_up)
    cam.SetParallelScale(camera.parallel_scale)
    # clipping range from the distances of the scene along the view direction
    _, _, dop = _basis(camera)
    depth = (points - np.asarray(camera.position)) @ dop
    span = float(np.ptp(depth)) + 1e-9
    cam.SetClippingRange(max(1e-9, float(depth.min()) - 0.05 * span), float(depth.max()) + 0.05 * span)


def _project(camera: Camera, viewport: tuple[int, int, int, int], points: np.ndarray) -> np.ndarray:
    """Pixel coordinates (origin bottom-left) of world points under a parallel camera."""
    x0, y0, x1, y1 = viewport
    right, up, _ = _basis(camera)
    rel = np.atleast_2d(points) - np.asarray(camera.focal_point)
    k = (y1 - y0) / (2.0 * camera.parallel_scale)
    return np.column_stack([0.5 * (x0 + x1) + (rel @ right) * k, 0.5 * (y0 + y1) + (rel @ up) * k])


def _pixel(camera: Camera, viewport: tuple[int, int, int, int]) -> float:
    """The length (m) that one pixel of a view stands for."""
    return 2.0 * camera.parallel_scale / (viewport[3] - viewport[1])


def _hidden_by(p: np.ndarray, camera: Camera, tri_pts: np.ndarray, size: float, pixel: float) -> np.ndarray:
    """The triangles that hide the point ``p`` from the camera; none when the picture shows the point.

    A ray from the point is not enough: on a face seen edge-on it runs along the face and meets nothing, although the
    picture has another surface there. So the front-most surface is also looked up on a circle of a pixel around it.
    """
    right, up, dop = _basis(camera)
    r = SEEN_PROBE_RADIUS_PX * pixel
    rel = tri_pts - p
    a, b = rel @ right, rel @ up  # screen coordinates of the corners, (t, 3)
    close = np.flatnonzero((a.min(axis=1) <= r) & (a.max(axis=1) >= -r) & (b.min(axis=1) <= r) & (b.max(axis=1) >= -r))
    a, b, depth = a[close], b[close], rel[close] @ dop
    det = (b[:, 1] - b[:, 2]) * (a[:, 0] - a[:, 2]) + (a[:, 2] - a[:, 1]) * (b[:, 0] - b[:, 2])
    seen = np.abs(det) > 1e-9 * r * r  # the others are edge-on and cover nothing
    close, a, b, depth, det = close[seen], a[seen], b[seen], depth[seen], det[seen]
    if not close.size:
        return close
    ang = 2.0 * np.pi * (np.arange(SEEN_PROBES) + 0.5) / SEEN_PROBES
    x, y = np.r_[0.0, r * np.cos(ang)], np.r_[0.0, r * np.sin(ang)]  # the point itself, then the circle
    dx, dy = x[:, None] - a[:, 2], y[:, None] - b[:, 2]
    w0 = ((b[:, 1] - b[:, 2]) * dx + (a[:, 2] - a[:, 1]) * dy) / det
    w1 = ((b[:, 2] - b[:, 0]) * dx + (a[:, 0] - a[:, 2]) * dy) / det
    w2 = 1.0 - w0 - w1
    at = np.where(np.minimum(np.minimum(w0, w1), w2) >= -1e-9, w0 * depth[:, 0] + w1 * depth[:, 1] + w2 * depth[:, 2], np.inf)
    first = at.argmin(axis=1)
    front = at[np.arange(len(x)), first]  # negative: nearer to the viewer than the point; infinite: nothing drawn there
    limit = SEEN_DEPTH_RADII * r
    blocked = front < -limit
    blocked[0] = front[0] < -EXTREME_RAY_EPS * size
    if not blocked[0] and np.count_nonzero(np.abs(front[1:]) <= limit) >= SEEN_MIN_PROBES:
        blocked[:] = False
    return close[first[blocked]]


@dataclass
class _Values:
    """The field of one picture and the places its range and extremes are judged on.

    A node field has one value per node. A field per element drawn with one colour each has a value for every place an
    extreme can be marked at: the ids after the nodes are the elements (their middle), and those after them the triangles
    of ``mesh.tris`` (the middle of an element's side on the surface). A node has no value then.
    """

    values: np.ndarray
    judged: np.ndarray  # ids, sides on the drawn surface first
    per_element: np.ndarray | None = None  # (n_tets,) the field itself, when each element has one colour

    def owner(self, mesh: Mesh, place: int) -> dict[str, int | None]:
        """The node or the element behind an id."""
        if place < mesh.n_nodes:
            return {"node": place}
        k = place - mesh.n_nodes
        return {"node": None, "element": k if k < mesh.n_tets else int(mesh.tri_tet[k - mesh.n_tets])}


def _picture_values(mesh: Mesh, values, per_element: bool, *, faces, bodies) -> _Values:
    if not per_element:
        return _Values(_check_values(mesh, values), selected_nodes(mesh, faces=faces, bodies=bodies))
    v = np.asarray(values, dtype=np.float64)
    if v.shape != (mesh.n_tets,):
        raise InputError(f"expected an element field of shape {(mesh.n_tets,)}, got {v.shape}", code="bad_field_shape")
    sides = select_tris(mesh, faces=faces, bodies=bodies)
    inside = np.zeros(0, dtype=np.int64) if faces is not None else np.arange(mesh.n_tets) if bodies is None else mesh.body_tets(bodies)
    return _Values(np.r_[np.full(mesh.n_nodes, np.nan), v, v[mesh.tri_tet]],
                   np.r_[mesh.n_nodes + mesh.n_tets + sides, mesh.n_nodes + inside], per_element=v)


@dataclass
class _Scene:
    """Geometry of one picture, shared by all its views."""

    mesh: Mesh
    surf: SurfaceArrays
    disp: np.ndarray | None  # scaled displacement per node
    points: np.ndarray  # drawn surface points
    triangles: np.ndarray
    scalars: np.ndarray | None  # display values per drawn point
    normals: np.ndarray
    clip_plane: tuple[np.ndarray, np.ndarray] | None = None
    cut_points: np.ndarray | None = None  # drawn cut face
    cut_triangles: np.ndarray | None = None
    cut_scalars: np.ndarray | None = None
    cut_edges: np.ndarray | None = None  # (k, 2, 3) segments along the cut outline
    clip_note: str = ""
    per_element: bool = False  # one colour per element: extremes are at the places that ``_Values`` numbers after the nodes
    cut_places: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # element -> middle of its section and its displacement

    def place(self, ids: np.ndarray) -> np.ndarray:
        """Undeformed positions of nodes, or of the elements and sides that ``_Values`` numbers after them."""
        return self._at(ids, self.mesh.nodes, 0)

    def drawn(self, ids: np.ndarray) -> np.ndarray:
        x = self.place(ids)
        return x if self.disp is None else x + self._at(ids, self.disp, 1)

    def _at(self, ids: np.ndarray, nodal: np.ndarray, which: int) -> np.ndarray:
        ids = np.asarray(ids)
        if not self.per_element:
            return nodal[ids]
        n, ne = self.mesh.n_nodes, self.mesh.n_tets
        out = np.empty((len(ids), 3))
        for i, k in enumerate(ids.tolist()):
            if k < n:
                out[i] = nodal[k]
            elif k >= n + ne:  # the middle of the four flat triangles that a side is drawn with
                out[i] = nodal[self.mesh.tris[k - n - ne, 3:]].mean(axis=0)
            else:
                out[i] = self.cut_places[k - n][which] if k - n in self.cut_places else nodal[self.mesh.tets[k - n, :4]].mean(axis=0)
        return out

    @cached_property
    def surface_nodes(self) -> np.ndarray:
        """Sorted mesh nodes on the drawn outer surface (before any cut), or the places on it when each element has one colour."""
        if self.per_element:
            return self.mesh.n_nodes + self.mesh.n_tets + np.sort(self.surf.tri_index)
        return np.unique(self.surf.node_id)

    @property
    def n_triangles(self) -> int:
        return int(len(self.triangles) + (0 if self.cut_triangles is None else len(self.cut_triangles)))

    def all_points(self) -> np.ndarray:
        if self.cut_points is not None and len(self.cut_points):
            return np.vstack([self.points, self.cut_points])
        return self.points

    @cached_property
    def triangles_xyz(self) -> np.ndarray:
        """Corner coordinates of every drawn triangle, cut face included (n, 3, 3)."""
        return self.all_triangles_xyz()

    def all_triangles_xyz(self) -> np.ndarray:
        tri = self.points[self.triangles]
        if self.cut_points is not None and self.cut_triangles is not None and len(self.cut_triangles):
            tri = np.vstack([tri, self.cut_points[self.cut_triangles]])
        return tri


def _parse_clip(mesh: Mesh, clip) -> tuple[np.ndarray, np.ndarray] | None:
    """(origin, unit normal) of a clip plane; the side the normal points to is removed."""
    if clip is None:
        return None
    lo, hi = mesh.bbox()
    centre = 0.5 * (lo + hi)
    axes = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    if isinstance(clip, str):
        sign = -1.0 if clip.startswith("-") else 1.0
        key = clip.lstrip("+-").lower()
        if key not in axes:
            raise InputError(f"unknown clip '{clip}'", code="bad_clip", hint="use 'x', '-y', ..., or {'origin': ..., 'normal': ...}")
        return centre, sign * np.asarray(axes[key])
    if isinstance(clip, dict):
        origin = np.asarray(clip.get("origin", centre), dtype=np.float64)
        normal = np.asarray(clip["normal"], dtype=np.float64)
    else:
        origin, normal = (np.asarray(c, dtype=np.float64) for c in clip)
    if normal.shape != (3,) or origin.shape != (3,) or not np.linalg.norm(normal) > 0:
        raise InputError("clip needs an origin (3,) and a non-zero normal (3,)", code="bad_clip")
    return origin, normal / np.linalg.norm(normal)


def _clip_note(origin: np.ndarray, normal: np.ndarray) -> str:
    axis = int(np.argmax(np.abs(normal)))
    if abs(normal[axis]) > 0.9999:
        name = "xyz"[axis]
        where = style.format_value(float(origin[axis]), "m")
        side = ">" if normal[axis] > 0 else "<"
        return f"Cut by the plane {name} = {where}; the part where {name} {side} {where} is removed."
    n = ", ".join(f"{c:.2f}" for c in normal)
    return f"Cut by a plane through the model; the side the normal ({n}) points to is removed."


def _clip_scene(scene: _Scene, values_display: np.ndarray | None, plane: tuple[np.ndarray, np.ndarray], point_node: np.ndarray) -> None:
    """Cut the surface and the volume in the undeformed shape, then deform what is left. ``point_node``: the node behind each drawn point."""
    _, dm, fc, _, ns = _vtk()
    origin, normal = plane
    mesh = scene.mesh
    vplane = dm.vtkPlane()
    vplane.SetOrigin(*origin)
    vplane.SetNormal(*normal)
    disp = scene.disp if scene.disp is not None else np.zeros((mesh.n_nodes, 3))

    def warp_and_values(poly):
        pts = ns.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64) if poly.GetNumberOfPoints() else np.zeros((0, 3))
        pd = poly.GetPointData()
        d = ns.vtk_to_numpy(pd.GetArray("disp")) if poly.GetNumberOfPoints() else np.zeros((0, 3))
        val = ns.vtk_to_numpy(pd.GetArray("values")).astype(np.float64) if pd.HasArray("values") and poly.GetNumberOfPoints() else None
        nrm = pd.GetArray("normals")
        nrm = ns.vtk_to_numpy(nrm).astype(np.float64) if nrm is not None and poly.GetNumberOfPoints() else None
        return pts + d, _triangles_of(poly), val, nrm

    # 1) the outer surface, clipped (keeps the side where the plane function is negative)
    poly = _polydata(mesh.nodes[point_node], triangles=scene.triangles)
    _attach(poly, "disp", disp[point_node])
    _attach(poly, "normals", scene.normals)  # of the drawn (deformed) surface
    if values_display is not None:
        _attach(poly, "values", scene.scalars)
    clipper = fc.vtkClipPolyData()
    clipper.SetLocator(dm.vtkNonMergingPointLocator())  # keeps the points split per CAD face
    clipper.SetInputData(poly)
    clipper.SetClipFunction(vplane)
    clipper.InsideOutOn()
    clipper.Update()
    pts, tris, vals, nrm = warp_and_values(clipper.GetOutput())
    scene.points, scene.triangles, scene.scalars = pts, tris, vals
    if nrm is None or not len(nrm):
        nrm = np.zeros((len(pts), 3))
    scene.normals = nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-300)[:, None]

    # 2) the cut face: only tetrahedra that straddle the plane are split and sliced
    dist = (mesh.nodes - origin) @ normal
    dt = dist[mesh.tets]
    straddle = np.flatnonzero((dt.min(axis=1) <= 0.0) & (dt.max(axis=1) >= 0.0))
    if straddle.size:
        _, _, _, _, _ = _vtk()
        from vtkmodules.vtkCommonDataModel import VTK_TETRA

        sub = linear_tets(mesh, straddle)

        def section(used: np.ndarray, local: np.ndarray, values: np.ndarray | None, apart: bool):
            from vtkmodules.vtkCommonCore import vtkPoints

            grid = dm.vtkUnstructuredGrid()
            p = vtkPoints()
            p.SetData(ns.numpy_to_vtk(np.ascontiguousarray(mesh.nodes[used]), deep=True))
            grid.SetPoints(p)
            grid.SetCells(VTK_TETRA, _cells(local.reshape(-1, 4)))
            _attach(grid, "disp", disp[used])
            if values is not None:
                _attach(grid, "values", values)
            cutter = fc.vtkCutter()
            if apart:
                cutter.SetLocator(dm.vtkNonMergingPointLocator())
            cutter.SetInputData(grid)
            cutter.SetCutFunction(vplane)
            cutter.GenerateTrianglesOn()
            cutter.Update()
            return cutter.GetOutput()

        used, local = np.unique(sub, return_inverse=True)
        nodal = None if values_display is None or scene.per_element else values_display[used]
        cpts, ctris, cvals, _ = warp_and_values(section(used, local, nodal, False))
        scene.cut_points, scene.cut_triangles, scene.cut_scalars = cpts, ctris, cvals
        if len(ctris):
            pair = np.sort(ctris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
            uniq, counts = np.unique(pair, axis=0, return_counts=True)
            rim = uniq[counts == 1]
            scene.cut_edges = np.stack([cpts[rim[:, 0]], cpts[rim[:, 1]]], axis=1)
        if scene.per_element and len(ctris):  # again with the elements kept apart, so that no point takes the colour of a neighbour
            place = np.repeat(np.arange(len(straddle), dtype=np.float64), sub.size // len(straddle))
            poly = section(sub.ravel(), np.arange(sub.size), place, True)
            flat = ns.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
            moved = ns.vtk_to_numpy(poly.GetPointData().GetArray("disp"))
            row = np.rint(ns.vtk_to_numpy(poly.GetPointData().GetArray("values"))).astype(np.int64)
            scene.cut_points, scene.cut_triangles, scene.cut_scalars = flat + moved, _triangles_of(poly), values_display[straddle[row]]
            corners = scene.cut_triangles.ravel()
            count = np.bincount(row[corners], minlength=len(straddle))
            behind = 1e-9 * float(np.ptp(mesh.nodes, axis=0).max()) * normal  # a hair inside what is kept, so that it is not "cut away"
            middle, shift = (np.column_stack([np.bincount(row[corners], weights=a[corners, k], minlength=len(straddle)) for k in range(3)])
                             / np.maximum(count, 1)[:, None] for a in (flat, moved))
            scene.cut_places = {int(straddle[i]): (middle[i] - behind, shift[i]) for i in np.flatnonzero(count)}
    scene.clip_plane = plane
    scene.clip_note = _clip_note(origin, normal)


def _triangles_of(poly) -> np.ndarray:
    """The polygons of a vtkPolyData as triangles (fan split), (t, 3) int64."""
    _, _, _, _, ns = _vtk()
    if not poly.GetNumberOfPolys():
        return np.zeros((0, 3), dtype=np.int64)
    polys = poly.GetPolys()
    off = ns.vtk_to_numpy(polys.GetOffsetsArray()).astype(np.int64)
    conn = ns.vtk_to_numpy(polys.GetConnectivityArray()).astype(np.int64)
    sizes = np.diff(off)
    out = []
    for k in np.unique(sizes):
        if k < 3:
            continue
        starts = off[:-1][sizes == k]
        for j in range(1, k - 1):  # fan (0, j, j + 1)
            out.append(np.column_stack([conn[starts], conn[starts + j], conn[starts + j + 1]]))
    return np.vstack(out) if out else np.zeros((0, 3), dtype=np.int64)


def _attach(data, name: str, values: np.ndarray) -> None:
    _, _, _, _, ns = _vtk()
    arr = ns.numpy_to_vtk(np.ascontiguousarray(values, dtype=np.float64), deep=True)
    arr.SetName(name)
    data.GetPointData().AddArray(arr)


def _build_scene(mesh: Mesh, *, faces, bodies, disp: np.ndarray | None, values_display: np.ndarray | None, clip, per_element: bool = False) -> _Scene:
    """``values_display`` holds one value per node, or with ``per_element`` one per element, which then has one colour."""
    surf = surface_arrays(mesh, faces=faces, bodies=bodies)
    pts = surf.points if disp is None else surf.points + disp[surf.node_id]
    normals = point_normals(pts, surf.triangles)
    node, triangles = surf.node_id, surf.triangles
    if per_element:  # every triangle gets points of its own, so that its colour ends at its edge
        corners = triangles.ravel()
        pts, normals, node = pts[corners], normals[corners], node[corners]
        triangles = np.arange(corners.size).reshape(-1, 3)
        scalars = np.repeat(values_display[mesh.tri_tet[surf.tri_index]], corners.size // len(surf.tri_index))
    else:
        scalars = None if values_display is None else values_display[node]
    scene = _Scene(mesh=mesh, surf=surf, disp=disp, points=pts, triangles=triangles, scalars=scalars, normals=normals, per_element=per_element)
    plane = _parse_clip(mesh, clip)
    if plane is not None:
        _clip_scene(scene, values_display, plane, node)
    return scene


def _draw_scene(renderer, scene: _Scene, fld: _Field | None, *, show_edges: bool, show_undeformed: bool,
                surface_color=style.SURFACE_PLAIN, height: int) -> None:
    """Add the part, its CAD edges, optional mesh edges, the undeformed outline and the cut face."""
    lut = fld.lut() if fld is not None else None
    drange = fld.display_range if fld is not None else None
    if len(scene.triangles):
        _mesh_actor(renderer, scene.points, scene.triangles, scalars=scene.scalars, lut=lut, display_range=drange,
                    normals=scene.normals, color=surface_color)
    if scene.cut_triangles is not None and len(scene.cut_triangles):
        _mesh_actor(renderer, scene.cut_points, scene.cut_triangles, scalars=scene.cut_scalars, lut=lut,
                    display_range=drange, color=surface_color)
    seg = cad_edge_segments(scene.mesh, scene.surf.tri_index)
    a, b = scene.drawn(seg[:, 0]), scene.drawn(seg[:, 1])
    keep = _keep_segments(scene, seg)
    _lines_actor(renderer, a[keep], b[keep], color=style.CAD_EDGE, width=style.px(style.CAD_EDGE_WIDTH_PX, height))
    if show_edges:
        es = element_edge_segments(scene.mesh, scene.surf.tri_index)
        keep_e = _keep_segments(scene, es)
        _lines_actor(renderer, scene.drawn(es[keep_e, 0]), scene.drawn(es[keep_e, 1]), color=style.MESH_EDGE,
                     width=max(1.0, style.MESH_EDGE_WIDTH_PX * height / style.REFERENCE_HEIGHT))
    if scene.cut_edges is not None:
        _lines_actor(renderer, scene.cut_edges[:, 0], scene.cut_edges[:, 1], color=style.CUT_EDGE,
                     width=style.px(style.CAD_EDGE_WIDTH_PX, height))
    if show_undeformed and scene.disp is not None:
        x = scene.mesh.nodes
        _lines_actor(renderer, x[seg[keep, 0]], x[seg[keep, 1]], color=style.UNDEFORMED_EDGE,
                     width=max(1.0, style.UNDEFORMED_EDGE_WIDTH_PX * height / style.REFERENCE_HEIGHT))


def _keep_segments(scene: _Scene, seg: np.ndarray) -> np.ndarray:
    """Segments not removed by the clip plane (both ends on the kept side, undeformed)."""
    if scene.clip_plane is None:
        return np.ones(len(seg), dtype=bool)
    origin, normal = scene.clip_plane
    d = (scene.mesh.nodes[seg] - origin) @ normal  # (k, 2)
    return (d <= 0.0).all(axis=1)


# =============================================================================== 2D decorations
def _header(canvas: _Canvas, title: str, lines: list[str], subtitle: str = "") -> int:
    """Title, the caller's subtitle and the other lines at the top left; returns the height used."""
    m = canvas.px(style.MARGIN_PX)
    tpx, spx = canvas.px(style.TITLE_PX), canvas.px(style.SUBTITLE_PX)
    y = canvas.h - m
    for line in _wrap(title, tpx, True, canvas.w - 2 * m, max_lines=2):
        canvas.text(line, m, y, tpx, bold=True, vjust="top")
        y -= round(tpx * style.LINE_SPACING)
    y -= round(0.25 * spx)
    for text in [subtitle, *lines] if subtitle else lines:
        for line in _wrap(text, spx, False, canvas.w - 2 * m, max_lines=2):
            canvas.text(line, m, y, spx, color=style.TEXT, vjust="top")
            y -= round(spx * style.LINE_SPACING)
    return canvas.h - y


def _legend(canvas: _Canvas, fld: _Field, top: int, bottom_limit: int) -> int:
    """Colour legend at the right edge; returns its left x."""
    m = canvas.px(style.MARGIN_PX)
    lpx, tpx = canvas.px(style.LEGEND_LABEL_PX), canvas.px(style.LEGEND_TITLE_PX)
    bar_w = canvas.px(style.LEGEND_BAR_WIDTH_PX)
    a, b = fld.display_range
    n_int = fld.bands if fld.bands is not None and fld.bands <= 12 else 5
    decimals = style.label_decimals(a, b, n_int)
    values = a + (b - a) * np.arange(n_int + 1) / n_int
    labels = [style.format_label(x, decimals) for x in values]
    label_w = max(_text_size(s, lpx)[0] for s in labels)
    gap = canvas.px(8)
    col_w = bar_w + gap + label_w
    title_lines = _wrap(fld.label, tpx, True, max(col_w, canvas.px(170)), max_lines=3)
    if fld.unit.symbol:
        title_lines.append(f"[{fld.unit.symbol}]")
    col_w = max(col_w, max(_text_size(s, tpx, True)[0] for s in title_lines))
    x0 = canvas.w - m - col_w
    y = top
    for s in title_lines:
        canvas.text(s, x0, y, tpx, bold=True, vjust="top")
        y -= round(tpx * style.LINE_SPACING)
    bar_top = y - canvas.px(10)
    bar_h = min(round(style.LEGEND_HEIGHT_FRACTION * canvas.h), bar_top - bottom_limit)
    bar_bottom = bar_top - bar_h
    n = len(fld.colors)
    ys = bar_bottom + bar_h * np.arange(n + 1) / n
    quads = np.array([[[x0, ys[i]], [x0 + bar_w, ys[i]], [x0 + bar_w, ys[i + 1]], [x0, ys[i + 1]]] for i in range(n)])
    pts = quads.reshape(-1, 2)
    tris = np.array([[4 * i, 4 * i + 1, 4 * i + 2] for i in range(n)] + [[4 * i, 4 * i + 2, 4 * i + 3] for i in range(n)])
    canvas.shape2d(pts, triangles=tris, cell_colors=np.vstack([fld.colors, fld.colors]), layer="back")
    frame = np.array([[x0, bar_bottom], [x0 + bar_w, bar_bottom], [x0 + bar_w, bar_top], [x0, bar_top]], dtype=float)
    canvas.shape2d(frame, lines=np.array([[0, 1], [1, 2], [2, 3], [3, 0]]), color=style.LEGEND_FRAME, width=1.0, layer="back")
    tick = canvas.px(6)
    for x, s in zip(values, labels, strict=True):
        yy = bar_bottom + bar_h * (x - a) / (b - a)
        canvas.shape2d(np.array([[x0 + bar_w, yy], [x0 + bar_w + tick, yy]]), lines=np.array([[0, 1]]),
                       color=style.LEGEND_FRAME, width=1.0, layer="back")
        canvas.text(s, x0 + bar_w + gap, yy, lpx, vjust="center")
    return x0


def _triad(canvas: _Canvas, camera: Camera, origin_px: tuple[float, float], length: float, label_px: int) -> None:
    """Orientation triad: the x, y, z axes projected with the camera, drawn in 2D on top.

    An axis along the view direction is written with a circled dot (towards the viewer) or circled
    cross (away from the viewer).
    """
    right, up, dop = _basis(camera)
    ox, oy = origin_px
    order = np.argsort([-np.dot(e, dop) for e in np.eye(3)])  # axes pointing away from the viewer first
    width = max(2, canvas.px(3) * length / canvas.px(style.TRIAD_PX))
    for i in order:
        e = np.eye(3)[i]
        dx, dy = float(e @ right), float(e @ up)
        name = "xyz"[i].upper()
        norm = math.hypot(dx, dy)
        if norm <= 0.15:  # along the view direction
            mark = "⊗" if float(e @ dop) > 0 else "⊙"
            canvas.text(f"{mark}{name}", ox - canvas.px(6), oy - canvas.px(6), label_px, bold=True, justify="right",
                        vjust="top", layer="top")
            continue
        tip = np.array([ox + length * dx, oy + length * dy])
        canvas.shape2d(np.array([[ox, oy], tip]), lines=np.array([[0, 1]]), color=style.AXIS_COLORS[i], width=width)
        ux, uy = dx / norm, dy / norm
        h, w = 0.16 * length, 0.08 * length
        base = tip - h * np.array([ux, uy])
        head = np.array([tip, base + w * np.array([-uy, ux]), base - w * np.array([-uy, ux])])
        canvas.shape2d(head, triangles=np.array([[0, 1, 2]]), color=style.AXIS_COLORS[i])
        lab = tip + 0.6 * label_px * np.array([ux, uy])
        canvas.text(name, lab[0], lab[1], label_px, bold=True, justify="center", vjust="center", layer="top")
    r = max(2, round(0.045 * length))
    ang = np.linspace(0, 2 * np.pi, 13)[:-1]
    disc = np.column_stack([ox + r * np.cos(ang), oy + r * np.sin(ang)])
    canvas.shape2d(np.vstack([[ox, oy], disc]), triangles=np.array([[0, 1 + j, 1 + (j + 1) % 12] for j in range(12)]),
                   color=style.TEXT)


def _corner_triad(canvas: _Canvas, camera: Camera, viewport, scale: float = 1.0) -> tuple[float, float, float, float]:
    """The triad in the bottom-left corner of a viewport, with room for the letter of an axis that points left or down.
    Returns the box it takes, which the labels of the extremes keep clear of."""
    length = canvas.px(style.TRIAD_PX) * scale
    lpx = canvas.px(style.LEGEND_LABEL_PX if scale >= 0.9 else style.NOTE_PX)
    off = length + max(canvas.px(14), 1.2 * lpx + 2)  # the letter's middle is 0.6 of its height beyond the tip
    _triad(canvas, camera, (viewport[0] + off, viewport[1] + off), length, lpx)
    return viewport[0], viewport[1], viewport[0] + 2 * off, viewport[1] + 2 * off


def _ring(canvas: _Canvas, x: float, y: float, r: float, color, width: float) -> None:
    ang = np.linspace(0, 2 * np.pi, 33)[:-1]
    pts = np.column_stack([x + r * np.cos(ang), y + r * np.sin(ang)])
    canvas.shape2d(pts, lines=np.array([[j, (j + 1) % 32] for j in range(32)]), color=color, width=width)


def _label_box(canvas: _Canvas, text: str, x: float, y: float, px: int, *, justify: str, vjust: str) -> tuple[float, float, float, float]:
    """A framed label whose anchor corner is (x, y); returns its box (x0, y0, x1, y1)."""
    w, h = _text_size(text, px)
    pad = canvas.px(5)
    bw, bh = w + 2 * pad, h + 2 * pad
    bx0 = {"left": x, "center": x - bw / 2, "right": x - bw}[justify]
    by0 = {"bottom": y, "center": y - bh / 2, "top": y - bh}[vjust]
    return bx0, by0, bx0 + bw, by0 + bh


def _draw_label(canvas: _Canvas, text: str, box: tuple[float, float, float, float], px: int) -> None:
    bx0, by0, bx1, by1 = box
    quad = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]])
    canvas.shape2d(quad, triangles=np.array([[0, 1, 2], [0, 2, 3]]), color=style.LABEL_BOX, opacity=style.LABEL_BOX_OPACITY)
    canvas.shape2d(quad, lines=np.array([[0, 1], [1, 2], [2, 3], [3, 0]]), color=style.LABEL_FRAME, width=1.0)
    canvas.text(text, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), px, justify="center", vjust="center", layer="top")


def _overlap(a, b, gap: float) -> bool:
    return not (a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1])


def _where(scene: _Scene, camera: Camera | None, node: int, tri_xyz: np.ndarray, size: float, surface_nodes: np.ndarray, pixel: float) -> str:
    """Whether a view shows a node, and if not, why: it is on the far side (or on a face seen edge-on), inside the
    part, behind the cut face, or in the part that the cut removed."""
    if scene.clip_plane is not None and float((scene.place(np.array([node]))[0] - scene.clip_plane[0]) @ scene.clip_plane[1]) > 0:
        return "cut away"
    if camera is None:
        return "visible"
    blockers = _hidden_by(scene.drawn(np.array([node]))[0], camera, tri_xyz, size, pixel)
    if not blockers.size:
        return "visible"
    if blockers.max() >= len(scene.triangles):  # the triangles of the cut face come after those of the outer surface
        return "behind the cut"
    return "far side" if node in surface_nodes else "inside"


def _extreme_candidates(values: np.ndarray, judged: np.ndarray, node: int, surface_nodes: np.ndarray) -> np.ndarray:
    """Nodes tied with the extreme at ``node`` (within ``EXTREME_TIE_FRACTION`` of the range), surface nodes first."""
    v = values[judged]
    span = float(np.nanmax(v) - np.nanmin(v))
    tied = judged[np.abs(v - values[node]) <= EXTREME_TIE_FRACTION * span]
    on_surface = np.isin(tied, surface_nodes)
    order = np.r_[tied[on_surface], tied[~on_surface]]
    if len(order) > EXTREME_MAX_CANDIDATES:  # spread the candidates over the tied set
        order = order[np.linspace(0, len(order) - 1, EXTREME_MAX_CANDIDATES).astype(int)]
    return np.r_[node, order[order != node]] if node in tied else order


def _locate_extreme(scene: _Scene, camera: Camera | None, candidates: np.ndarray, pixel: float) -> tuple[int, str]:
    """The first candidate visible in the view, else the first one, with where it is."""
    tri_xyz = scene.triangles_xyz
    size = float(np.ptp(scene.all_points(), axis=0).max()) or 1.0
    surface_nodes = scene.surface_nodes
    first: tuple[int, str] | None = None
    for node in candidates:
        where = _where(scene, camera, int(node), tri_xyz, size, surface_nodes, pixel)
        if where == "visible":
            return int(node), where
        if first is None:
            first = (int(node), where)
    assert first is not None
    return first


def _marker_radius(height: int) -> int:
    """Marker ring radius in pixels, never below ``MIN_MARKER_RADIUS_PX``."""
    return max(MIN_MARKER_RADIUS_PX, style.px(style.MARKER_RADIUS_PX, height))


def _mark_extremes(canvas: _Canvas, scene: _Scene, camera: Camera, viewport, area, marks: list[tuple[str, int, str, str]],
                   model_centre_px: np.ndarray, triad, *, short: bool = False) -> None:
    """Rings at extreme nodes with framed labels and leaders. ``marks``: (kind, node, value text, where). ``triad``: the box
    of the axis cross, which no label may cover."""
    lpx = canvas.px(style.MARKER_LABEL_PX)
    r = _marker_radius(canvas.h)
    off = max(canvas.px(style.LABEL_OFFSET_PX), 2 * r + 4)
    boxes: list[tuple[float, float, float, float]] = []
    for kind, node, value_text, where in marks:
        if where == "cut away":
            continue  # the header says so; the point is not in the picture
        p = scene.drawn(np.array([node]))[0]
        xy = _project(camera, viewport, p[None, :])[0]
        text = kind if short else f"{kind} {value_text}"
        if where != "visible":
            text += f" ({where})"
        direction = xy - model_centre_px
        direction = direction / (np.linalg.norm(direction) or 1.0)
        sx = 1.0 if direction[0] >= 0 else -1.0
        sy = 1.0 if direction[1] >= -0.2 else -1.0
        anchor = xy + np.array([sx, sy]) * off / math.sqrt(2)
        box = _label_box(canvas, text, anchor[0], anchor[1], lpx, justify="left" if sx > 0 else "right",
                         vjust="bottom" if sy > 0 else "top")
        box = _clamp_box(box, area)
        if _overlap(box, triad, 0):
            right, up = triad[2] - box[0], triad[3] - box[1]
            box = _clamp_box((box[0] + right, box[1], box[2] + right, box[3]) if right < up else (box[0], box[1] + up, box[2], box[3] + up), area)
        for other in boxes:  # keep labels apart
            if _overlap(box, other, canvas.px(4)):
                h = box[3] - box[1] + canvas.px(6)
                shift = -h if box[1] <= other[1] else h
                box = _clamp_box((box[0], box[1] + shift, box[2], box[3] + shift), area)
        boxes.append(box)
        cx = min(max(xy[0], box[0]), box[2])
        cy = min(max(xy[1], box[1]), box[3])
        lead = np.array([cx, cy]) - xy
        dist = float(np.linalg.norm(lead))
        if dist > r:
            start = xy + lead / dist * r
            seg = np.array([start, [cx, cy]])
            canvas.shape2d(seg, lines=np.array([[0, 1]]), color=style.MARKER_HALO, width=canvas.px(4))
            canvas.shape2d(seg, lines=np.array([[0, 1]]), color=style.MARKER, width=canvas.px(1.5))
        visible = where == "visible"
        _ring(canvas, xy[0], xy[1], r, style.MARKER_HALO, max(3.0, canvas.px(5)))
        _ring(canvas, xy[0], xy[1], r, style.MARKER, max(2.0, canvas.px(2)) if visible else 1.0)
        if visible:
            _ring(canvas, xy[0], xy[1], max(1, r // 4), style.MARKER, max(2.0, canvas.px(2)))
        _draw_label(canvas, text, box, lpx)


def _clamp_box(box, area):
    bx0, by0, bx1, by1 = box
    ax0, ay0, ax1, ay1 = area
    dx = max(0.0, ax0 - bx0) - max(0.0, bx1 - ax1)
    dy = max(0.0, ay0 - by0) - max(0.0, by1 - ay1)
    return bx0 + dx, by0 + dy, bx1 + dx, by1 + dy


def _footer(canvas: _Canvas, text: str) -> None:
    m = canvas.px(style.MARGIN_PX)
    canvas.text(text, canvas.w - m, m, canvas.px(style.NOTE_PX), color=style.TEXT_MUTED, justify="right")


def _mesh_note(mesh: Mesh, view: str) -> str:
    return f"{mesh.n_nodes:,} nodes · {mesh.n_tets:,} tetrahedra (TET10) · {view} view, parallel projection"


# =============================================================================== public functions
def _check_size(size) -> tuple[int, int]:
    w, h = (int(s) for s in size)
    if not (64 <= w <= 4096 and 64 <= h <= 4096):
        raise InputError("size must be between 64 and 4096 pixels per side")
    return w, h


def _check_values(mesh: Mesh, values, n_comp: int | None = None) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    shape = (mesh.n_nodes,) if n_comp is None else (mesh.n_nodes, n_comp)
    if v.shape != shape:
        raise InputError(f"expected a node field of shape {shape}, got {v.shape}", code="bad_field_shape")
    return v


def _field_header(fld: _Field, values: np.ndarray, judged: np.ndarray, scene: _Scene) -> str:
    """'label: max .., min ..', noting an extreme that lies only inside the part or only in the removed part."""
    surface_nodes = scene.surface_nodes
    parts = []
    for kind, node, value in (("max", fld.imax, fld.data_hi), ("min", fld.imin, fld.data_lo)):
        cands = _extreme_candidates(values, judged, node, surface_nodes)
        note = ""
        if scene.clip_plane is not None:
            origin, normal = scene.clip_plane
            if np.all((scene.place(cands) - origin) @ normal > 0):
                note = " (in the removed part)"
        elif not np.isin(cands, surface_nodes).any():
            note = " (inside the part)"
        parts.append(f"{kind} {fld.fmt(value)}{note}")
    return f"{fld.label}: " + ", ".join(parts)


def _sub_lines(fld: _Field, values: np.ndarray, judged: np.ndarray, scene: _Scene, deform_note: str,
               show_undeformed: bool, faces, bodies) -> list[str]:
    """Subtitle lines: field extremes, deformation, cut, colour-scale notes, selection."""
    lines = [_field_header(fld, values, judged, scene)]
    if deform_note:
        lines.append(deform_note + (" Grey lines: undeformed shape." if show_undeformed and scene.disp is not None else ""))
    if scene.clip_note:
        lines.append(scene.clip_note)
    lines += fld.notes
    if faces is not None or bodies is not None:
        lines.append(_selection_note(faces, bodies))
    return lines


def _extreme_marks(fld: _Field, values: np.ndarray, judged: np.ndarray, scene: _Scene, camera: Camera, viewport) -> list[tuple[str, int, str, str]]:
    """(kind, node, value text, where) for the max and min, preferring a tied node visible in this view."""
    surface_nodes = scene.surface_nodes
    marks = []
    for kind, node0, value in (("max", fld.imax, fld.data_hi), ("min", fld.imin, fld.data_lo)):
        node, where = _locate_extreme(scene, camera, _extreme_candidates(values, judged, node0, surface_nodes), _pixel(camera, viewport))
        marks.append((kind, node, fld.fmt(value), where))
    return marks


def _scene_centre_px(scene: _Scene, camera: Camera, viewport) -> np.ndarray:
    pts = scene.all_points()
    return _project(camera, viewport, 0.5 * (pts.min(0) + pts.max(0)))[0]


def _model_area(canvas: _Canvas, header_h: int, legend_x0: int) -> tuple[int, int, int, int]:
    """Pixel box for the model in a single view: left of the legend, under the header."""
    m = canvas.px(style.MARGIN_PX)
    return (m, m + canvas.px(30), legend_x0 - 2 * m, canvas.h - header_h - canvas.px(6))


def render_field(
    mesh: Mesh,
    values,
    path,
    *,
    title: str,
    subtitle: str = "",
    unit: str | None = None,
    label: str | None = None,
    field: str | None = None,
    step_kind: str | None = None,
    displacement=None,
    deformation_scale: float | Literal["auto"] | None = "auto",
    view: Any = "iso",
    clip: Any = None,
    show_edges: bool = False,
    show_undeformed: bool = True,
    annotate_extremes: bool = True,
    value_range: tuple[float, float] | None = None,
    colormap: str | None = None,
    bands: int | None = style.DEFAULT_BANDS,
    size: tuple[int, int] = (1280, 960),
    faces=None,
    bodies=None,
    per_element: bool = False,
) -> RenderInfo:
    """Draw a scalar node field (SI, ``unit``) on the outer surface and write a PNG to ``path``.

    Give ``unit`` (and ``label``), or the name of the field the values hold, e.g. ``field="stress.von_mises"``:
    unit and label then come from ``fea.results.derive.field_info`` or, for stored fields, ``FIELD_UNITS``.
    Pass ``step_kind=step.kind`` with ``field`` so a mode shape is labelled as relative, not in metres.
    ``subtitle`` is a line of the caller's own right under the title, e.g. which run and which load the picture shows.
    ``view`` is a name from ``VIEWS``, a direction (dx, dy, dz) from the model towards the camera, or a
    ``Camera`` (reused exactly). ``clip`` is ``"x"``, ``"-y"``, ..., ``(origin, normal)`` or
    ``{"origin": ..., "normal": ...}``; the side the normal points to is removed and the cut face shows
    the field inside. The legend spans the data range over the shown nodes unless ``value_range`` is set.
    ``colormap`` is a name from ``style.COLORMAPS`` (default: by the sign of the field) and ``bands`` the number of equal
    colour steps, None for a continuous scale. The map ``safety_factor`` brings its own range and bands.
    With ``per_element`` the values are one per element and each element is drawn in one colour, unsmoothed; an extreme then
    names its ``element`` and is marked at the middle of the element's side on the surface, or of its section in a cut.
    """
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    w, h = _check_size(size)
    picked = _picture_values(mesh, values, per_element, faces=faces, bodies=bodies)
    v, judged = picked.values, picked.judged
    unit, label = _resolve_unit_label(unit, label, field, step_kind, title)
    fld = _prepare_field(v, judged, unit=unit, label=label, value_range=value_range, colormap=colormap, bands=bands, ceiling=_ceiling(field))
    if per_element:
        fld.notes.append(ELEMENT_NOTE)
    disp, scale, deform_note = _deformation(mesh, displacement, deformation_scale, step_kind)
    scene = _build_scene(mesh, faces=faces, bodies=bodies, disp=disp, values_display=fld.unit.to_display(picked.per_element if per_element else v), clip=clip,
                         per_element=per_element)
    timings["scene"] = time.perf_counter() - t0

    canvas = _Canvas(w, h)
    try:
        header_h = _header(canvas, title, _sub_lines(fld, v, judged, scene, deform_note, show_undeformed, faces, bodies), subtitle)
        legend_x0 = _legend(canvas, fld, canvas.h - header_h - canvas.px(10), canvas.px(60))
        area = _model_area(canvas, header_h, legend_x0)
        viewport = (0, 0, w, h)
        renderer = canvas.add_view(*viewport)
        _draw_scene(renderer, scene, fld, show_edges=show_edges, show_undeformed=show_undeformed, height=h)
        camera = _camera_for(view, scene, viewport, area)
        _apply_camera(renderer, camera, scene.all_points())
        triad = _corner_triad(canvas, camera, viewport)
        _footer(canvas, _mesh_note(mesh, camera.view))
        extremes: list[Extreme] = []
        if annotate_extremes:
            marks = _extreme_marks(fld, v, judged, scene, camera, viewport)
            _mark_extremes(canvas, scene, camera, viewport, area, marks, _scene_centre_px(scene, camera, viewport), triad)
            for kind, node, text, where in marks:
                extremes.append(Extreme(kind=kind, value=float(v[node]), text=f"{kind} {text}", **picked.owner(mesh, node),
                                        position=tuple(float(c) for c in scene.place(np.array([node]))[0]), where=where))
        timings["setup"] = time.perf_counter() - t0 - timings["scene"]
        image = canvas.image()
        timings["render"] = time.perf_counter() - t0 - timings["scene"] - timings["setup"]
    finally:
        canvas.close()
    path = Path(path)
    _write_png(image, path)
    timings["png"] = time.perf_counter() - t0 - sum(timings.values())
    log.debug("render_field wrote %s in %.3f s (%s)", path, time.perf_counter() - t0, timings)
    return RenderInfo(
        path=str(path), kind="field", width=w, height=h, title=title, subtitle=subtitle, unit=unit, display_unit=fld.unit.symbol,
        value_range=(fld.lo, fld.hi), data_range=(fld.data_lo, fld.data_hi), display_range=fld.display_range,
        colormap=fld.cmap, bands=fld.bands, deformation_scale=scale, deformation_note=deform_note, cameras=[camera],
        views=[_view_info(camera, viewport, h)],
        extremes=extremes, n_triangles=scene.n_triangles, seconds=time.perf_counter() - t0, timings=timings,
        notes=[*fld.notes, *canvas.notes],
    )


def _selection_note(faces, bodies) -> str:
    parts = []
    if faces is not None:
        parts.append("faces " + ", ".join(str(int(f)) for f in np.atleast_1d(faces)))
    if bodies is not None:
        parts.append("bodies " + ", ".join(str(int(b)) for b in np.atleast_1d(bodies)))
    return "Showing only " + " and ".join(parts) + "."


def _view_info(camera: Camera, viewport: tuple[int, int, int, int], height: int) -> ViewInfo:
    """The record of one view; ``viewport`` is measured from the bottom of the picture, the record from the top."""
    _, up, away = _basis(camera)
    x0, y0, x1, y1 = viewport
    return ViewInfo(name=camera.view, direction=tuple(float(-c) for c in away), up=tuple(float(c) for c in up),
                    region=(x0, height - y1, x1, height - y0))


def _camera_for(view, scene: _Scene, viewport, area) -> Camera:
    parsed = _parse_view(view)
    if isinstance(parsed, Camera):
        return parsed
    name, d, up = parsed
    return _fit_camera(name, d, up, scene.all_points(), viewport, area)


def render_views(
    mesh: Mesh,
    values,
    path,
    *,
    title: str,
    subtitle: str = "",
    unit: str | None = None,
    label: str | None = None,
    field: str | None = None,
    step_kind: str | None = None,
    views: Sequence[Any] = SHEET_VIEWS,
    displacement=None,
    deformation_scale: float | Literal["auto"] | None = "auto",
    clip: Any = None,
    show_edges: bool = False,
    show_undeformed: bool = True,
    annotate_extremes: bool = True,
    value_range: tuple[float, float] | None = None,
    colormap: str | None = None,
    bands: int | None = style.DEFAULT_BANDS,
    size: tuple[int, int] = (1280, 960),
    faces=None,
    bodies=None,
    per_element: bool = False,
) -> RenderInfo:
    """Several views of one field on one sheet (2 x 2 for four views) with one shared legend.

    ``unit``, ``label``, ``field``, ``step_kind``, ``per_element`` and ``subtitle`` work as in ``render_field``.
    Each panel marks the max and min; with tied extremes it marks a tied node visible in that panel.
    ``RenderInfo.extremes`` reports each extreme once, as visible if any panel shows it.
    """
    t0 = time.perf_counter()
    w, h = _check_size(size)
    views = list(views)
    if not 1 <= len(views) <= 4:
        raise InputError("render_views takes one to four views")
    picked = _picture_values(mesh, values, per_element, faces=faces, bodies=bodies)
    v, judged = picked.values, picked.judged
    unit, label = _resolve_unit_label(unit, label, field, step_kind, title)
    fld = _prepare_field(v, judged, unit=unit, label=label, value_range=value_range, colormap=colormap, bands=bands, ceiling=_ceiling(field))
    if per_element:
        fld.notes.append(ELEMENT_NOTE)
    disp, scale, deform_note = _deformation(mesh, displacement, deformation_scale, step_kind)
    scene = _build_scene(mesh, faces=faces, bodies=bodies, disp=disp, values_display=fld.unit.to_display(picked.per_element if per_element else v), clip=clip,
                         per_element=per_element)
    canvas = _Canvas(w, h)
    cameras: list[Camera] = []
    shown: list[ViewInfo] = []
    found: dict[str, list[tuple[int, str]]] = {"max": [], "min": []}
    try:
        header_h = _header(canvas, title, _sub_lines(fld, v, judged, scene, deform_note, show_undeformed, faces, bodies), subtitle)
        m = canvas.px(style.MARGIN_PX)
        gap = canvas.px(style.PANEL_GAP_PX)
        legend_x0 = _legend(canvas, fld, canvas.h - header_h - canvas.px(10), canvas.px(60))
        gx0, gy0, gx1, gy1 = m, m + canvas.px(22), legend_x0 - 2 * m, canvas.h - header_h - canvas.px(4)
        cols = 1 if len(views) == 1 else 2
        rows = 1 if len(views) <= 2 else 2
        pw, ph = (gx1 - gx0 - (cols - 1) * gap) / cols, (gy1 - gy0 - (rows - 1) * gap) / rows
        cpx = canvas.px(style.PANEL_CAPTION_PX)
        for i, view in enumerate(views):
            r, c = divmod(i, cols)
            x0 = int(round(gx0 + c * (pw + gap)))
            y1 = int(round(gy1 - r * (ph + gap)))
            x1, y0 = int(round(x0 + pw)), int(round(y1 - ph))
            viewport = (x0, y0, x1, y1)
            area = (x0 + canvas.px(4), y0 + canvas.px(4), x1 - canvas.px(4), y1 - round(cpx * 1.6))
            renderer = canvas.add_view(*viewport)
            _draw_scene(renderer, scene, fld, show_edges=show_edges, show_undeformed=show_undeformed, height=h)
            camera = _camera_for(view, scene, viewport, area)
            _apply_camera(renderer, camera, scene.all_points())
            cameras.append(camera)
            shown.append(_view_info(camera, viewport, h))
            frame = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
            canvas.shape2d(frame, lines=np.array([[0, 1], [1, 2], [2, 3], [3, 0]]), color=style.UNDEFORMED_EDGE, width=1.0)
            caption = VIEW_CAPTIONS.get(camera.view, "Custom view")
            canvas.text(caption, x0 + canvas.px(8), y1 - canvas.px(6), cpx, bold=True, vjust="top", layer="top")
            triad = _corner_triad(canvas, camera, viewport, scale=0.6)
            if annotate_extremes:
                marks = _extreme_marks(fld, v, judged, scene, camera, viewport)
                _mark_extremes(canvas, scene, camera, viewport, area, marks, _scene_centre_px(scene, camera, viewport), triad, short=True)
                for kind, node, _, where in marks:
                    found[kind].append((node, where))
        _footer(canvas, f"{mesh.n_nodes:,} nodes · {mesh.n_tets:,} tetrahedra (TET10) · parallel projection")
        image = canvas.image()
    finally:
        canvas.close()
    extremes: list[Extreme] = []
    for kind, value in (("max", fld.data_hi), ("min", fld.data_lo)):
        if found[kind]:
            node, where = next((f for f in found[kind] if f[1] == "visible"), found[kind][0])
            extremes.append(Extreme(kind=kind, value=float(value), text=f"{kind} {fld.fmt(value)}", **picked.owner(mesh, node),
                                    position=tuple(float(x) for x in scene.place(np.array([node]))[0]), where=where))
    path = Path(path)
    _write_png(image, path)
    return RenderInfo(
        path=str(path), kind="views", width=w, height=h, title=title, subtitle=subtitle, unit=unit, display_unit=fld.unit.symbol,
        value_range=(fld.lo, fld.hi), data_range=(fld.data_lo, fld.data_hi), display_range=fld.display_range,
        colormap=fld.cmap, bands=fld.bands, deformation_scale=scale, deformation_note=deform_note, cameras=cameras, views=shown,
        extremes=extremes, n_triangles=scene.n_triangles, seconds=time.perf_counter() - t0, notes=[*fld.notes, *canvas.notes],
    )


class _Watched:
    """The pictures of ``items``, opened one at a time by ``load``. ``step`` is called before each, on every pass over them."""

    def __init__(self, items: Sequence[Any], load: Callable[[Any], Any], step: Callable[[], None]):
        self._items, self._load, self._step = items, load, step

    def __iter__(self):
        for item in self._items:
            self._step()
            yield self._load(item)


def _write_animations(directory: Path, stem: str, items: Sequence[Any], load: Callable[[Any], Any], *, gif: bool, apng: bool,
                      duration: int | list[int], step: Callable[[], None]) -> tuple[Path | None, Path | None]:
    """Pack frames (``load`` makes a Pillow image of an item) into ``<stem>.gif`` and an animated ``<stem>.png``."""
    from PIL import Image

    gif_path = apng_path = None
    if gif:
        gif_path = directory / f"{stem}.gif"
        pal = [f.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in _Watched(items, load, step)]
        pal[0].save(gif_path, save_all=True, append_images=pal[1:], duration=duration, loop=0, optimize=False)
    if apng:
        apng_path = directory / f"{stem}.png"
        step()
        load(items[0]).save(apng_path, format="PNG", save_all=True, append_images=_Watched(items[1:], load, step), duration=duration, loop=0,
                            compress_level=style.PNG_COMPRESS_LEVEL)
    return gif_path, apng_path


def render_mode_frames(
    mesh: Mesh,
    mode_shape,
    directory,
    *,
    n_frames: int = 12,
    title: str = "Mode shape",
    subtitle: str = "",
    deformation_scale: float | Literal["auto"] = "auto",
    view: Any = "iso",
    show_undeformed: bool = True,
    colormap: str | None = None,
    bands: int | None = style.DEFAULT_BANDS,
    size: tuple[int, int] = (1024, 768),
    faces=None,
    bodies=None,
    gif: bool = True,
    apng: bool = True,
    frame_ms: int = 90,
    on_frame: Callable[[int, int], None] | None = None,
) -> FramesInfo:
    """PNG frames of one period of a mode shape, plus an animated GIF and APNG (Pillow, no extra package).

    Frame k shows ``scale * cos(2 pi k / n) * mode_shape``, coloured by the displacement magnitude at
    that instant relative to the largest in the mode (mode shapes have no absolute size). ``subtitle`` is a line of the
    caller's own right under the title.

    ``on_frame(done, total)`` is called before each frame is drawn, and before each is packed into an animation, with
    the number of these steps done so far. Whatever it raises stops the work at once (a cancelled job raises there);
    the files written until then stay in ``directory``.
    """
    t0 = time.perf_counter()
    w, h = _check_size(size)
    if n_frames < 2:
        raise InputError("n_frames must be at least 2")
    card.require_room(w, h, card.free_bytes())  # before the folder is made
    u = _check_values(mesh, mode_shape, 3)
    umag = np.linalg.norm(u, axis=1)
    umax = float(umag.max())
    if not umax > 0:
        raise InputError("the mode shape is zero everywhere", code="empty_field")
    size_m = _model_size(mesh)
    if deformation_scale == "auto":
        amp = AUTO_DEFORMATION_FRACTION * size_m / umax
    else:
        amp = float(deformation_scale)
    phases = np.cos(2.0 * np.pi * np.arange(n_frames) / n_frames)
    rel = umag / umax
    fld = _prepare_field(rel, selected_nodes(mesh, faces=faces, bodies=bodies), unit="", label="|u| / max |u|",
                         value_range=(0.0, 1.0), colormap=colormap or style.SEQUENTIAL, bands=bands)
    fld.notes.clear()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    surf = surface_arrays(mesh, faces=faces, bodies=bodies)
    envelope = np.vstack([surf.points + amp * u[surf.node_id], surf.points - amp * u[surf.node_id]])
    note = _mode_note(amp, auto=deformation_scale == "auto") + " Colour: motion relative to the largest in the mode."
    n_steps = n_frames * (1 + bool(gif) + bool(apng))
    done = itertools.count()

    def step() -> None:
        k = min(next(done), n_steps - 1)  # the writer of the animated PNG goes over the frames more than once
        if on_frame is not None:
            on_frame(k, n_steps)

    canvas = _Canvas(w, h)
    paths: list[str] = []
    images: list[np.ndarray] = []
    try:
        header_h = _header(canvas, title, [note], subtitle)
        m = canvas.px(style.MARGIN_PX)
        legend_x0 = _legend(canvas, fld, canvas.h - header_h - canvas.px(10), canvas.px(60))
        area = (m, m + canvas.px(30), legend_x0 - 2 * m, canvas.h - header_h - canvas.px(6))
        viewport = (0, 0, w, h)
        renderer = canvas.add_view(*viewport)
        parsed = _parse_view(view)
        camera = parsed if isinstance(parsed, Camera) else _fit_camera(*parsed, envelope, viewport, area)
        _apply_camera(renderer, camera, envelope)
        _corner_triad(canvas, camera, viewport)
        _footer(canvas, _mesh_note(mesh, camera.view))
        seg = cad_edge_segments(mesh, surf.tri_index)
        if show_undeformed:
            _lines_actor(renderer, mesh.nodes[seg[:, 0]], mesh.nodes[seg[:, 1]], color=style.UNDEFORMED_EDGE,
                         width=max(1.0, style.UNDEFORMED_EDGE_WIDTH_PX * h / style.REFERENCE_HEIGHT))
        lut = fld.lut()
        actors: list[Any] = []
        for k, c in enumerate(phases):
            step()
            for a in actors:
                renderer.RemoveActor(a)
            disp = c * amp * u
            pts = surf.points + disp[surf.node_id]
            scal = np.abs(c) * rel[surf.node_id]
            actors = [
                _mesh_actor(renderer, pts, surf.triangles, scalars=scal, lut=lut, display_range=(0.0, 1.0)),
                _lines_actor(renderer, mesh.nodes[seg[:, 0]] + disp[seg[:, 0]], mesh.nodes[seg[:, 1]] + disp[seg[:, 1]],
                             color=style.CAD_EDGE, width=style.px(style.CAD_EDGE_WIDTH_PX, h)),
            ]
            img = canvas.image()
            p = directory / f"frame_{k:03d}.png"
            _write_png(img, p)
            paths.append(str(p))
            images.append(img)
    finally:
        canvas.close()
    from PIL import Image

    gif_path, apng_path = _write_animations(directory, "mode", images, Image.fromarray, gif=gif, apng=apng, duration=frame_ms, step=step)
    return FramesInfo(frames=paths, gif=str(gif_path) if gif_path else None, apng=str(apng_path) if apng_path else None,
                      width=w, height=h, deformation_scale=float(amp), camera=camera, seconds=time.perf_counter() - t0, notes=canvas.notes)


def _open_frame(path: str):
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB")


def render_step_frames(
    mesh: Mesh,
    load: Callable[[int], tuple[Any, Any]],
    captions: Sequence[str],
    directory,
    *,
    title: str,
    subtitle: str = "",
    unit: str | None = None,
    label: str | None = None,
    field: str | None = None,
    step_kind: str | None = None,
    deformation_scale: float | Literal["auto"] | None = "auto",
    view: Any = "iso",
    show_edges: bool = False,
    show_undeformed: bool = True,
    value_range: tuple[float, float] | None = None,
    colormap: str | None = None,
    bands: int | None = style.DEFAULT_BANDS,
    size: tuple[int, int] = (800, 600),
    faces=None,
    bodies=None,
    gif: bool = True,
    apng: bool = True,
    frame_ms: int = 200,
    per_element: bool = False,
    on_frame: Callable[[int, int], None] | None = None,
) -> FramesInfo:
    """A scalar field over the steps of a result: one PNG per step, an animated GIF and an animated PNG (Pillow, no extra package).

    ``load(k)`` gives the values of frame k (SI, one per node; with ``per_element`` one per element, each drawn in one
    colour) and its displacement, or None for the undeformed shape; it is called twice per frame, so that only one step is in memory at a time. ``captions[k]`` says which step frame k shows; it is written
    above the part with the largest and smallest value of that step. Colours, deformation factor and camera are the same in
    all frames: the legend spans the values of all of them unless ``value_range`` is set, and the automatic factor is
    that of the largest displacement. The last frame stands for ``LAST_FRAME_MS``. At most ``MAX_STEP_FRAMES`` frames of at
    most ``MAX_STEP_FRAME_PIXELS`` a side. The other options are those of ``render_field``, ``on_frame`` that of
    ``render_mode_frames``.
    """
    t0 = time.perf_counter()
    w, h = _check_size(size)
    n = len(captions)
    if n < 2:
        raise InputError(f"an animation needs at least 2 frames, got {n}", code="too_few_frames")
    if n > MAX_STEP_FRAMES:
        raise InputError(f"an animation holds at most {MAX_STEP_FRAMES} frames, got {n}", code="too_many_frames", hint="leave out steps in between")
    if max(w, h) > MAX_STEP_FRAME_PIXELS:
        raise InputError(f"a frame of an animation is at most {MAX_STEP_FRAME_PIXELS} pixels a side, got {w} x {h}", code="frame_too_large",
                         hint="ask for a smaller size; a single picture may be larger")
    card.require_room(w, h, card.free_bytes())  # before every step is read
    unit, label = _resolve_unit_label(unit, label, field, step_kind, title)
    surf = surface_arrays(mesh, faces=faces, bodies=bodies)
    n_steps = n * (2 + bool(gif) + bool(apng))
    done = itertools.count()

    def step() -> None:
        k = min(next(done), n_steps - 1)
        if on_frame is not None:
            on_frame(k, n_steps)

    # first pass: what all frames together span
    ranges: list[tuple[float, float] | None] = []
    undefined = 0
    largest, u_largest = 0.0, None
    u_lo = u_hi = np.zeros((len(surf.points), 3))
    for k in range(n):
        step()
        values, u = load(k)
        picked = _picture_values(mesh, values, per_element, faces=faces, bodies=bodies)
        v = picked.values[picked.judged]
        ok = np.isfinite(v)
        undefined += not ok.all()
        ranges.append((float(v[ok].min()), float(v[ok].max())) if ok.any() else None)
        if u is not None:
            u = np.nan_to_num(_check_values(mesh, u, 3))
            most = float(np.linalg.norm(u, axis=1).max())
            if u_largest is None or most > largest:
                largest, u_largest = most, u
            u_lo, u_hi = np.minimum(u_lo, u[surf.node_id]), np.maximum(u_hi, u[surf.node_id])
    known = [r for r in ranges if r is not None]
    if not known:
        raise InputError("the field has no finite value on the shown part in any frame", code="empty_field")
    ends = np.array([min(r[0] for r in known), max(r[1] for r in known)])
    fld = _prepare_field(ends, np.arange(2), unit=unit, label=label, value_range=value_range, colormap=colormap, bands=bands, ceiling=_ceiling(field))
    if per_element:
        fld.notes.append(ELEMENT_NOTE)
    _, scale, note = _deformation(mesh, u_largest, deformation_scale)
    if scale is not None:
        note += " The same factor in every frame."
    envelope = surf.points if scale is None else np.vstack([surf.points + scale * u_lo, surf.points + scale * u_hi])
    lines = [note + (" Grey lines: undeformed shape." if show_undeformed and scale is not None else "")] if note else []
    lines += fld.notes
    if faces is not None or bodies is not None:
        lines.append(_selection_note(faces, bodies))
    said = [f"{caption}: " + (f"max {fld.fmt(r[1])}, min {fld.fmt(r[0])}" if r is not None else "no defined value")
            for caption, r in zip(captions, ranges, strict=True)]

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    canvas = _Canvas(w, h)
    try:
        header_h = _header(canvas, title, lines, subtitle)
        m, spx = canvas.px(style.MARGIN_PX), canvas.px(style.SUBTITLE_PX)
        wrapped = [_wrap(text, spx, True, w - 2 * m, max_lines=2) for text in said]
        captions_drawn = []
        for _ in range(max(len(rows) for rows in wrapped)):  # the lines that change; their room is the same in every frame
            captions_drawn.append(canvas.text("", m, h - header_h, spx, bold=True, vjust="top"))
            header_h += round(spx * style.LINE_SPACING)
        legend_x0 = _legend(canvas, fld, h - header_h - canvas.px(10), canvas.px(60))
        viewport = (0, 0, w, h)
        renderer = canvas.add_view(*viewport)
        parsed = _parse_view(view)
        camera = parsed if isinstance(parsed, Camera) else _fit_camera(*parsed, envelope, viewport, _model_area(canvas, header_h, legend_x0))
        _apply_camera(renderer, camera, envelope)
        _corner_triad(canvas, camera, viewport)
        _footer(canvas, _mesh_note(mesh, camera.view))
        for k in range(n):
            step()
            values, u = load(k)
            disp = None if scale is None or u is None else scale * np.nan_to_num(np.asarray(u, dtype=np.float64))
            shown = fld.unit.to_display(np.asarray(values, dtype=np.float64))  # its shape was checked in the first pass
            scene = _build_scene(mesh, faces=faces, bodies=bodies, disp=disp, values_display=shown, clip=None, per_element=per_element)
            renderer.RemoveAllViewProps()
            _draw_scene(renderer, scene, fld, show_edges=show_edges, show_undeformed=show_undeformed, height=h)
            for i, actor in enumerate(captions_drawn):
                actor.SetInput(wrapped[k][i] if i < len(wrapped[k]) else "")
            path = directory / f"frame_{k:03d}.png"
            _write_png(canvas.image(), path)
            paths.append(str(path))
    finally:
        canvas.close()
    duration = [frame_ms] * (n - 1) + [max(frame_ms, LAST_FRAME_MS)]
    gif_path, apng_path = _write_animations(directory, "steps", paths, _open_frame, gif=gif, apng=apng, duration=duration, step=step)
    notes = [*fld.notes, *canvas.notes]
    if undefined:
        notes.append(f"In {undefined} of {n} frames the field has no defined value {'in some elements' if per_element else 'at some nodes'}; they are drawn grey and left out of the range.")
    return FramesInfo(
        frames=paths, gif=str(gif_path) if gif_path else None, apng=str(apng_path) if apng_path else None, width=w, height=h,
        deformation_scale=scale, deformation_note=note, camera=camera, display_unit=fld.unit.symbol, value_range=(fld.lo, fld.hi),
        data_range=(fld.data_lo, fld.data_hi), frame_ranges=ranges, colormap=fld.cmap, bands=fld.bands, notes=notes,
        seconds=time.perf_counter() - t0)


def _arrow_template(sides: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Unit arrow along +x as (axial fraction, radius kind, angle) points and triangles.

    Radius kind 0: on the axis; 1: shaft radius; 2: head radius. Shaft 0..0.7, head 0.7..1.
    """
    ang = 2 * np.pi * np.arange(sides) / sides
    pts: list[tuple[float, int, float]] = []
    tris: list[tuple[int, int, int]] = []

    def ring(c, kind):
        start = len(pts)
        pts.extend((c, kind, a) for a in ang)
        return start

    def centre(c):
        pts.append((c, 0, 0.0))
        return len(pts) - 1

    s0, s1 = ring(0.0, 1), ring(0.7, 1)  # shaft side
    for j in range(sides):
        jn = (j + 1) % sides
        tris += [(s0 + j, s0 + jn, s1 + jn), (s0 + j, s1 + jn, s1 + j)]
    b, c0 = ring(0.0, 1), centre(0.0)  # shaft bottom cap
    tris += [(c0, b + (j + 1) % sides, b + j) for j in range(sides)]
    h0, c1 = ring(0.7, 2), centre(0.7)  # head base
    tris += [(c1, h0 + (j + 1) % sides, h0 + j) for j in range(sides)]
    hs, tip = ring(0.7, 2), centre(1.0)  # head cone
    tris += [(hs + j, hs + (j + 1) % sides, tip) for j in range(sides)]
    return np.array(pts, dtype=np.float64), np.array(tris, dtype=np.int64)


def _arrows(base: np.ndarray, direction: np.ndarray, length: np.ndarray, r_shaft: float, r_head: float):
    """Arrow triangles: points (n*p, 3), triangles, and the arrow index of each point."""
    tmpl, ttri = _arrow_template()
    n, p = len(base), len(tmpl)
    helper = np.where(np.abs(direction[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    e1 = np.cross(direction, helper)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(direction, e1)
    radius = np.array([0.0, r_shaft, r_head])[tmpl[:, 1].astype(int)]
    ca, sa = np.cos(tmpl[:, 2]) * radius, np.sin(tmpl[:, 2]) * radius
    pts = (base[:, None, :] + (tmpl[:, 0][None, :, None] * length[:, None, None]) * direction[:, None, :]
           + ca[None, :, None] * e1[:, None, :] + sa[None, :, None] * e2[:, None, :])
    tris = (ttri[None, :, :] + (np.arange(n) * p)[:, None, None]).reshape(-1, 3)
    return pts.reshape(-1, 3), tris, np.repeat(np.arange(n), p)


def _thin(points: np.ndarray, magnitude: np.ndarray, max_count: int, size: float) -> np.ndarray:
    """Indices of at most ``max_count`` points, spread out: the largest per cell of a coarsening grid."""
    idx = np.arange(len(points))
    if len(idx) <= max_count:
        return idx
    cell = size / max(1.0, max_count ** (1.0 / 3.0))
    lo = points.min(axis=0)
    while True:
        key = np.floor((points - lo) / cell).astype(np.int64)
        order = np.lexsort((-magnitude, key[:, 2], key[:, 1], key[:, 0]))
        ks = key[order]
        first = np.r_[True, np.any(ks[1:] != ks[:-1], axis=1)]
        keep = np.sort(order[first])
        if len(keep) <= max_count:
            return keep
        cell *= 1.25


def render_vectors(
    mesh: Mesh,
    vectors,
    path,
    *,
    title: str,
    subtitle: str = "",
    unit: str | None = None,
    label: str | None = None,
    field: str | None = None,
    step_kind: str | None = None,
    view: Any = "iso",
    max_arrows: int = DEFAULT_MAX_ARROWS,
    show_sum: bool = False,
    annotate_extremes: bool = True,
    value_range: tuple[float, float] | None = None,
    colormap: str | None = None,
    bands: int | None = style.DEFAULT_BANDS,
    size: tuple[int, int] = (1280, 960),
    faces=None,
    bodies=None,
) -> RenderInfo:
    """Arrows for a node vector field (reaction force, heat flux) at surface nodes, thinned evenly.

    ``unit``, ``label``, ``field`` (a vector name, e.g. ``"heat_flux"``), ``step_kind`` and ``subtitle`` work as in
    ``render_field``.
    Arrows start at their node when they point out of the part and end at it when they point in, so
    none hides inside the solid. Length grows with magnitude from ``ARROW_MIN_LENGTH_FRACTION`` of the
    longest; colour gives the magnitude, legend 0 to the largest magnitude.
    """
    t0 = time.perf_counter()
    w, h = _check_size(size)
    vec = np.nan_to_num(_check_values(mesh, vectors, 3))
    unit, label = _resolve_unit_label(unit, label, field, step_kind, title)
    surf = surface_arrays(mesh, faces=faces, bodies=bodies)
    nodes = np.unique(surf.node_id)
    mag_all = np.linalg.norm(vec, axis=1)
    vmax = float(mag_all[nodes].max()) if nodes.size else 0.0
    cand = nodes[mag_all[nodes] > VECTOR_ZERO_FRACTION * vmax] if vmax > 0 else nodes[:0]
    size_m = _model_size(mesh)
    # outward normal per node: mean of its surface point normals
    pn = point_normals(surf.points, surf.triangles)
    nsum = np.zeros((mesh.n_nodes, 3))
    for k in range(3):
        nsum[:, k] = np.bincount(surf.node_id, weights=pn[:, k], minlength=mesh.n_nodes)
    shown = cand[_thin(mesh.nodes[cand], mag_all[cand], max_arrows, size_m)] if cand.size else cand
    rng = value_range if value_range is not None else ((0.0, vmax) if vmax > 0 else None)
    mags = mag_all.copy()
    fld = _prepare_field(mags, shown if shown.size else nodes, unit=unit, label=f"{label} (magnitude)", value_range=rng,
                         colormap=colormap or style.SEQUENTIAL, bands=bands)
    fld.notes = [n for n in fld.notes if not n.startswith("Colour scale fixed")] if value_range is None else fld.notes
    canvas = _Canvas(w, h)
    try:
        sub = [f"{len(shown):,} of {len(cand):,} non-zero vectors drawn (thinned evenly); largest {fld.fmt(vmax)}."]
        if show_sum:
            total = vec.sum(axis=0)
            total[np.abs(total) <= SUM_ZERO_FRACTION * mag_all.sum()] = 0.0  # round-off, not a force
            sub.append(f"Sum over all nodes: {style.format_vector(total, unit)}")
        header_h = _header(canvas, title, sub, subtitle)
        m = canvas.px(style.MARGIN_PX)
        legend_x0 = _legend(canvas, fld, canvas.h - header_h - canvas.px(10), canvas.px(60))
        area = (m, m + canvas.px(30), legend_x0 - 2 * m, canvas.h - header_h - canvas.px(6))
        viewport = (0, 0, w, h)
        renderer = canvas.add_view(*viewport)
        scene = _Scene(mesh=mesh, surf=surf, disp=None, points=surf.points, triangles=surf.triangles, scalars=None, normals=pn)
        _draw_scene(renderer, scene, None, show_edges=False, show_undeformed=False, height=h)
        all_pts = surf.points
        if shown.size:
            lmax = ARROW_LENGTH_FRACTION * size_m
            mag = mag_all[shown]
            length = lmax * (ARROW_MIN_LENGTH_FRACTION + (1 - ARROW_MIN_LENGTH_FRACTION) * mag / vmax)
            direction = vec[shown] / mag[:, None]
            inward = np.einsum("ij,ij->i", direction, nsum[shown]) < 0
            base = mesh.nodes[shown] - np.where(inward, length, 0.0)[:, None] * direction
            apts, atris, owner = _arrows(base, direction, length, 0.03 * lmax, 0.075 * lmax)
            _mesh_actor(renderer, apts, atris, scalars=fld.unit.to_display(mag[owner]), lut=fld.lut(), display_range=fld.display_range)
            all_pts = np.vstack([surf.points, apts])
        parsed = _parse_view(view)
        camera = parsed if isinstance(parsed, Camera) else _fit_camera(*parsed, all_pts, viewport, area)
        _apply_camera(renderer, camera, all_pts)
        triad = _corner_triad(canvas, camera, viewport)
        _footer(canvas, _mesh_note(mesh, camera.view))
        extremes: list[Extreme] = []
        if annotate_extremes and shown.size:
            imax = int(shown[np.argmax(mag_all[shown])])
            centre_px = _project(camera, viewport, 0.5 * (all_pts.min(0) + all_pts.max(0)))[0]
            where = _where(scene, camera, imax, scene.triangles_xyz, size_m, scene.surface_nodes, _pixel(camera, viewport))
            _mark_extremes(canvas, scene, camera, viewport, area, [("max", imax, fld.fmt(mag_all[imax]), where)], centre_px, triad)
            extremes.append(Extreme(kind="max", value=float(mag_all[imax]), text=f"max {fld.fmt(mag_all[imax])}", node=imax,
                                    position=tuple(float(x) for x in mesh.nodes[imax]), where=where))
        image = canvas.image()
    finally:
        canvas.close()
    path = Path(path)
    _write_png(image, path)
    data = mag_all[shown] if shown.size else np.zeros(1)
    return RenderInfo(
        path=str(path), kind="vectors", width=w, height=h, title=title, subtitle=subtitle, unit=unit, display_unit=fld.unit.symbol,
        value_range=(fld.lo, fld.hi), data_range=(float(data.min()), float(data.max())), display_range=fld.display_range,
        colormap=fld.cmap, bands=fld.bands, deformation_scale=None, cameras=[camera],
        views=[_view_info(camera, viewport, h)], extremes=extremes,
        n_triangles=int(len(surf.triangles)), seconds=time.perf_counter() - t0, notes=[*fld.notes, *canvas.notes],
    )
