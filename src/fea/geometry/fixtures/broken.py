"""Broken parts for the geometry gate. Each carries one defect, confirmed here with OCP (millimetres)."""

from __future__ import annotations

from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Check, BRepAlgoAPI_Splitter
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Sewing
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_SHELL
from OCP.TopoDS import TopoDS_Shell, TopoDS_Solid

from fea.core.errors import GeometryError

from . import _occ as o
from .model import BuiltPart
from .parts_structural import cantilever_bar, require, thin_wall_box

SEWING_TOLERANCE = 1e-6  # mm, for stitching the non-manifold part


def _fail(what: str) -> GeometryError:
    return GeometryError(f"broken fixture did not get its defect: {what}", code="fixture_build_failed")


def _bar_names(shape, length: float, width: float, height: float, skip: tuple[str, ...] = ()) -> dict:
    names = {
        "fixed": o.planes(shape, (-1, 0, 0), 0.0),
        "load": o.planes(shape, (1, 0, 0), length),
        "front": o.planes(shape, (0, -1, 0), width / 2),
        "back": o.planes(shape, (0, 1, 0), width / 2),
        "bottom": o.planes(shape, (0, 0, -1), height / 2),
    }
    return {k: v for k, v in names.items() if k not in skip and v}


def open_shell(length: float, width: float, height: float) -> BuiltPart:
    """The cantilever bar with its ``load`` face removed, still written as a solid (STEP says CLOSED_SHELL)."""
    bar = cantilever_bar(length, width, height)
    missing = o.one(bar.face_names["load"], "load")
    builder = BRep_Builder()
    shell = TopoDS_Shell()
    builder.MakeShell(shell)
    for f in o.faces(bar.shape):
        if not f.IsSame(missing):
            builder.Add(shell, f)
    solid = TopoDS_Solid()
    builder.MakeSolid(solid)
    builder.Add(solid, shell)
    free = o.free_edges(solid)
    if len(free) != 4:
        raise _fail(f"expected 4 free edges, found {len(free)}")
    names = {k: v for k, v in bar.face_names.items() if k != "load"}
    return BuiltPart(
        solid,
        names,
        {"bar": [solid]},
        None,
        "no closed form: the shell is open, so OCCT's volume integral is meaningless",
        fault_measured={"free_edges": float(len(free)), "valid": float(o.is_valid(solid))},
    )


def two_bodies_unexpected(length: float, width: float, height: float, slot: float) -> BuiltPart:
    """The cantilever bar cut clean through by a slot at mid-length: two bodies where one is expected."""
    require(0 < slot < length, "slot must be positive and shorter than the bar")
    bar = cantilever_bar(length, width, height)
    s = o.cut(bar.shape, o.box(length / 2 - slot / 2, -width, -height, length / 2 + slot / 2, width, height))
    parts = o.solids(s)
    if len(parts) != 2:
        raise _fail(f"expected 2 solids, found {len(parts)}")
    names = _bar_names(s, length, width, height)
    names["top"] = o.planes(s, (0, 0, 1), height / 2)
    vol = (length - slot) * width * height
    return BuiltPart(
        s,
        names,
        {"bar": parts},
        vol,
        "closed form (L-slot)*w*h over both pieces",
        fault_measured={"body_count": 2.0, "expected_body_count": 1.0},
    )


def sliver_face(length: float, width: float, height: float, step: float) -> BuiltPart:
    """The cantilever bar with the far half of its top raised by ``step``: a strip face ``step`` wide."""
    require(0 < step < height, "step must be positive and below the bar height")
    L, w, h = length, width, height
    s = o.fuse(
        o.box(0, -w / 2, -h / 2, L, w / 2, h / 2), o.box(L / 2, -w / 2, -h / 2, L, w / 2, h / 2 + step)
    )
    sliver = o.one(o.planes(s, (-1, 0, 0), -L / 2), "sliver")
    area, _ = o.area_and_centroid(sliver)
    strip_width = 2 * area / o.perimeter(sliver)
    if strip_width > 2 * step:
        raise _fail(f"sliver face is {strip_width} wide")
    names = _bar_names(s, L, w, h) | {
        "top": o.planes(s, (0, 0, 1), h / 2),
        "top_raised": o.planes(s, (0, 0, 1), h / 2 + step),
        "sliver": [sliver],
    }
    vol = L * w * h + (L / 2) * w * step
    return BuiltPart(
        s,
        names,
        {"bar": [s]},
        vol,
        "closed form L*w*h + L/2*w*step",
        fault_measured={
            "sliver_width": strip_width,
            "sliver_area": area,
            "min_edge_length": min(o.edge_length(e) for e in o.edges(s)),
        },
    )


def tiny_edge(length: float, width: float, height: float, edge_length: float) -> BuiltPart:
    """The cantilever bar with one long edge split ``edge_length`` from its end: a tiny edge, no tiny face."""
    require(0 < edge_length < length, "edge_length must be positive and shorter than the bar")
    bar = cantilever_bar(length, width, height)
    vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(edge_length, -width / 2, -height / 2)).Vertex()
    splitter = BRepAlgoAPI_Splitter()
    splitter.SetArguments(o._shape_list([bar.shape]))
    splitter.SetTools(o._shape_list([vertex]))
    splitter.SetRunParallel(False)
    splitter.Build()
    s = splitter.Shape()
    shortest = min(o.edge_length(e) for e in o.edges(s))
    if abs(shortest - edge_length) > 1e-3 * edge_length:
        raise _fail(f"shortest edge is {shortest}, wanted {edge_length}")
    names = _bar_names(s, length, width, height) | {"top": o.planes(s, (0, 0, 1), height / 2)}
    solid = o.solids(s)
    return BuiltPart(
        s,
        names,
        {"bar": solid},
        length * width * height,
        "closed form L*w*h",
        fault_measured={"min_edge_length": shortest, "valid": float(o.is_valid(s))},
    )


def self_intersecting(size: float, height: float) -> BuiltPart:
    """A prism on a bow-tie profile: its side faces cross along a line and its caps have crossing wires."""
    require(size > 0 and height > 0, "size and height must be positive")
    a = size
    profile = o.polygon_face([(0, 0, 0), (a, 0.4 * a, 0), (a, 0, 0), (0, 0.2 * a, 0)])
    s = o.prism(profile, (0, 0, height))
    check = BRepAlgoAPI_Check(s)
    valid, bop_valid = o.is_valid(s), bool(check.IsValid())
    if valid or bop_valid:
        raise _fail("OCCT still calls the bow-tie valid")
    names = {
        "bottom": o.planes(s, (0, 0, -1), 0.0) + o.planes(s, (0, 0, 1), 0.0),
        "top": o.planes(s, (0, 0, 1), height) + o.planes(s, (0, 0, -1), -height),
    }
    # the two lobes have opposite orientation, so OCCT's signed volume is their difference
    lobe_small, lobe_big = 0.5 * (0.2 * a) * (a / 3), 0.5 * (0.4 * a) * (2 * a / 3)
    vol = abs(lobe_big - lobe_small) * height
    return BuiltPart(
        s,
        names,
        {"bowtie": [s]},
        vol,
        "signed volume of the two lobes (they cancel in part)",
        fault_measured={"valid": float(valid), "bop_check_valid": float(bop_valid)},
    )


def inch_units(length: float, width: float, height: float) -> BuiltPart:
    """A correct cantilever bar (sized in mm) written with its coordinates in inches."""
    bar = cantilever_bar(length, width, height)
    factor = 1 / 25.4
    s = o.scaled(bar.shape, factor)
    names = _bar_names(s, length * factor, width * factor, height * factor) | {
        "top": o.planes(s, (0, 0, 1), height * factor / 2)
    }
    vol = length * width * height * factor**3
    return BuiltPart(
        s,
        names,
        {"bar": [s]},
        vol,
        "closed form L*w*h in cubic inches",
        unit="inch",
        fault_measured={"mm_per_file_unit": 25.4},
    )


def wrong_scale(length: float, width: float, height: float) -> BuiltPart:
    """The cantilever bar modelled in metres (numbers 1000x smaller) but labelled millimetres."""
    factor = 1e-3
    bar = cantilever_bar(length * factor, width * factor, height * factor)
    return BuiltPart(
        bar.shape,
        bar.face_names,
        bar.body_names,
        bar.volume_exact,
        "closed form L*w*h of the numbers as written (1e9 x too small in volume)",
        fault_measured={"true_size_over_read_size": 1000.0},
    )


def zero_thickness_wall(length: float, width: float, height: float, wall: float) -> BuiltPart:
    """The thin-wall box whose x-max wall has zero thickness: a sheet face standing in the opening."""
    L, W, H, t = length, width, height, wall
    box = thin_wall_box(L, W, H, t, None)
    s = o.cut(box.shape, o.box(t, t, t, L + 1.0, W - t, H + 1.0))  # remove the x-max wall
    sheet = o.polygon_face([(L, t, t), (L, W - t, t), (L, W - t, H), (L, t, H)])
    s = o.general_fuse([s, sheet])
    loose = o.faces_outside_solids(s)
    if len(loose) != 1:
        raise _fail(f"expected one face outside the solid, found {len(loose)}")
    names = {"bottom": o.planes(s, (0, 0, -1), 0.0), "floor": o.planes(s, (0, 0, 1), t), "zero_wall": loose}
    vol = L * W * H - (L - t) * (W - 2 * t) * (H - t)
    return BuiltPart(
        s,
        names,
        {"enclosure": o.solids(s)},
        vol,
        "closed form L*W*H - (L-t)*(W-2t)*(H-t); the sheet adds no volume",
        fault_measured={
            "faces_outside_solids": float(len(loose)),
            "free_edges": float(len(o.free_edges(s))),
            "non_manifold_edges": float(len(o.non_manifold_edges(s))),
        },
    )


def non_manifold_edge(size: float) -> BuiltPart:
    """Two cubes that share one edge, stitched into a single solid: that edge bounds four faces."""
    require(size > 0, "size must be positive")
    a = size
    cubes = [o.box(0, 0, 0, a, a, a), o.box(a, a, 0, 2 * a, 2 * a, a)]
    sewing = BRepBuilderAPI_Sewing(SEWING_TOLERANCE)
    sewing.SetNonManifoldMode(True)
    for f in o.faces(cubes[0]) + o.faces(cubes[1]):
        sewing.Add(f)
    sewing.Perform()
    shell = sewing.SewedShape()
    if shell.ShapeType() != TopAbs_SHELL:
        raise _fail(f"sewing gave a {shell.ShapeType()}, not one shell")
    builder = BRep_Builder()
    solid = TopoDS_Solid()
    builder.MakeSolid(solid)
    builder.Add(solid, shell)
    bad = o.non_manifold_edges(solid)
    if len(bad) != 1:
        raise _fail(f"expected one non-manifold edge, found {len(bad)}")
    names = {"bottom": o.planes(solid, (0, 0, -1), 0.0), "top": o.planes(solid, (0, 0, 1), a)}
    return BuiltPart(
        solid,
        names,
        {"cubes": [solid]},
        2 * a**3,
        "closed form 2*a^3",
        fault_measured={"non_manifold_edges": float(len(bad)), "valid": float(o.is_valid(solid))},
    )
