"""Good parts, part 2: closed-form benchmarks and multi-body parts (millimetres)."""

from __future__ import annotations

import math

from . import _occ as o
from .model import BuiltPart
from .parts_structural import require

_Z = (0.0, 0.0, 1.0)


def plate_with_hole(
    length: float, width: float, thickness: float, hole_diameter: float, symmetry: str
) -> BuiltPart:
    """Plate centred on the origin with a central through hole along z (Kirsch); ``symmetry`` is full or quarter."""
    L, W, t, d = length, width, thickness, hole_diameter
    require(min(L, W, t, d) > 0, "plate and hole dimensions must be positive")
    require(d < min(L, W), "the hole must be smaller than the plate")
    require(symmetry in ("full", "quarter"), "symmetry must be 'full' or 'quarter'")
    hole = o.cylinder((0, 0, -1.0), _Z, d / 2, t + 2.0)
    if symmetry == "full":
        s = o.cut(o.box(-L / 2, -W / 2, 0, L / 2, W / 2, t), hole)
        names = {
            "fixed": o.planes(s, (-1, 0, 0), L / 2),
            "load": o.planes(s, (1, 0, 0), L / 2),
            "side_1": o.planes(s, (0, -1, 0), W / 2),
            "side_2": o.planes(s, (0, 1, 0), W / 2),
        }
        vol, note = L * W * t - math.pi * (d / 2) ** 2 * t, "closed form L*W*t - pi*d^2/4*t"
    else:
        s = o.cut(o.box(0, 0, 0, L / 2, W / 2, t), hole)
        names = {
            "sym_x": o.planes(s, (-1, 0, 0), 0.0),
            "sym_y": o.planes(s, (0, -1, 0), 0.0),
            "load": o.planes(s, (1, 0, 0), L / 2),
            "side": o.planes(s, (0, 1, 0), W / 2),
        }
        vol, note = (L * W * t - math.pi * (d / 2) ** 2 * t) / 4, "closed form (L*W*t - pi*d^2/4*t)/4"
    names |= {
        "top": o.planes(s, _Z, t),
        "bottom": o.planes(s, (0, 0, -1), 0.0),
        "hole": o.cylinders(s, d / 2),
    }
    return BuiltPart(s, names, {"plate": [s]}, vol, note)


def thick_cylinder(inner_radius: float, outer_radius: float, length: float, symmetry: str) -> BuiltPart:
    """Hollow cylinder along z (Lame); ``symmetry`` is full or quarter (the x >= 0, y >= 0 sector)."""
    ri, ro, L = inner_radius, outer_radius, length
    require(0 < ri < ro and L > 0, "need 0 < inner_radius < outer_radius and a positive length")
    require(symmetry in ("full", "quarter"), "symmetry must be 'full' or 'quarter'")
    bore = o.cylinder((0, 0, -1.0), _Z, ri, L + 2.0)
    if symmetry == "full":
        s = o.cut(o.cylinder((0, 0, 0), _Z, ro, L), bore)
        names: dict = {}
        factor = 1.0
    else:
        s = o.cut(o.cylinder((0, 0, 0), _Z, ro, L, math.pi / 2, xdir=(1, 0, 0)), bore)
        names = {"sym_x": o.planes(s, (-1, 0, 0), 0.0), "sym_y": o.planes(s, (0, -1, 0), 0.0)}
        factor = 0.25
    names |= {
        "inner": o.cylinders(s, ri),
        "outer": o.cylinders(s, ro),
        "end_1": o.planes(s, (0, 0, -1), 0.0),
        "end_2": o.planes(s, _Z, L),
    }
    vol = factor * math.pi * (ro**2 - ri**2) * L
    return BuiltPart(s, names, {"cylinder": [s]}, vol, "closed form pi*(ro^2-ri^2)*L (x 1/4 for the quarter)")


def fillet_ring_volume(radius: float, fillet: float) -> float:
    """Volume a concave fillet of radius ``fillet`` adds where a shoulder meets a shaft of ``radius`` (Pappus)."""
    a = fillet
    area = a * a * (1 - math.pi / 4)
    centroid = radius + a * (10 - 3 * math.pi) / (12 - 3 * math.pi)
    return 2 * math.pi * centroid * area


def stepped_shaft(
    large_diameter: float,
    small_diameter: float,
    large_length: float,
    small_length: float,
    fillet_radius: float,
) -> BuiltPart:
    """Two coaxial cylinders along z with a fillet at the shoulder; the large end is at z = 0."""
    R, r, L1, L2, a = large_diameter / 2, small_diameter / 2, large_length, small_length, fillet_radius
    require(0 < r < R and L1 > 0 and L2 > 0, "need 0 < small < large diameter and positive lengths")
    require(0 <= a < min(R - r, L2), "fillet_radius must be below the step height and the small length")
    s = o.fuse(o.cylinder((0, 0, 0), _Z, R, L1), o.cylinder((0, 0, L1), _Z, r, L2))
    if a > 0:
        edge = o.circle_edges(s, r, where=lambda c: abs(c[2] - L1) < 1e-6)
        require(len(edge) == 1, "could not find the shoulder edge to fillet")
        s = o.fillet(s, a, edge)
    names = {
        "fixed": o.planes(s, (0, 0, -1), 0.0),
        "load": o.planes(s, _Z, L1 + L2),
        "shoulder": o.planes(s, _Z, L1),
        "large_surface": o.cylinders(s, R),
        "small_surface": o.cylinders(s, r),
    }
    if a > 0:
        names["fillet"] = o.of_type(s, "torus")
    vol = math.pi * R * R * L1 + math.pi * r * r * L2 + (fillet_ring_volume(r, a) if a > 0 else 0.0)
    note = "closed form pi*R^2*L1 + pi*r^2*L2 + fillet ring 2*pi*(r + a*(10-3pi)/(12-3pi))*a^2*(1-pi/4)"
    return BuiltPart(s, names, {"shaft": [s]}, vol, note)


def heat_sink(
    base_length: float,
    base_width: float,
    base_thickness: float,
    fin_count: int,
    fin_thickness: float,
    fin_height: float,
) -> BuiltPart:
    """Base plate with ``fin_count`` parallel full-length fins along x; the outer fins are flush with the sides."""
    L, W, tb, n, ft, fh = base_length, base_width, base_thickness, fin_count, fin_thickness, fin_height
    require(min(L, W, tb, ft, fh) > 0, "heat sink dimensions must be positive")
    require(isinstance(n, int) and n >= 2, "fin_count must be a whole number >= 2")
    pitch = (W - ft) / (n - 1)
    require(pitch > ft, "fins too thick for their count; they would merge")
    ys = [i * pitch for i in range(n)]
    s = o.fuse(o.box(0, 0, 0, L, W, tb), *[o.box(0, y, tb, L, y + ft, tb + fh) for y in ys])
    inner_side = lambda c: 1e-6 < c[1] < W - 1e-6  # noqa: E731
    names = {
        "base_bottom": o.planes(s, (0, 0, -1), 0.0),
        "base_top": o.planes(s, _Z, tb),
        "fin_tops": o.planes(s, _Z, tb + fh),
        "fin_sides": o.planes(s, (0, -1, 0), where=inner_side) + o.planes(s, (0, 1, 0), where=inner_side),
        "end_1": o.planes(s, (-1, 0, 0), 0.0),
        "end_2": o.planes(s, (1, 0, 0), L),
        "side_1": o.planes(s, (0, -1, 0), 0.0),
        "side_2": o.planes(s, (0, 1, 0), W),
    }
    vol = L * W * tb + n * L * ft * fh
    return BuiltPart(s, names, {"heat_sink": [s]}, vol, "closed form L*W*tb + n*L*fin_t*fin_h")


def two_plate_assembly(
    length: float, width: float, thickness_1: float, thickness_2: float, lap: float, gap: float
) -> BuiltPart:
    """Two plates as two bodies in a lap joint; ``gap`` > 0 leaves a gap, < 0 makes them overlap."""
    L, W, t1, t2 = length, width, thickness_1, thickness_2
    require(min(L, W, t1, t2) > 0, "plate dimensions must be positive")
    require(0 < lap < L, "lap must be between 0 and length")
    require(gap > -min(t1, t2), "an overlap deeper than a plate is not a lap joint")
    z2 = t1 + gap
    p1 = o.box(0, 0, 0, L, W, t1)
    p2 = o.box(L - lap, 0, z2, 2 * L - lap, W, z2 + t2)
    names = {
        "fixed": o.planes(p1, (-1, 0, 0), 0.0),
        "p1_bottom": o.planes(p1, (0, 0, -1), 0.0),
        "contact_1": o.planes(p1, _Z, t1),
        "p1_end": o.planes(p1, (1, 0, 0), L),
        "p1_side_1": o.planes(p1, (0, -1, 0), 0.0),
        "p1_side_2": o.planes(p1, (0, 1, 0), W),
        "load": o.planes(p2, (1, 0, 0), 2 * L - lap),
        "p2_top": o.planes(p2, _Z, z2 + t2),
        "contact_2": o.planes(p2, (0, 0, -1), -z2),
        "p2_end": o.planes(p2, (-1, 0, 0), -(L - lap)),
        "p2_side_1": o.planes(p2, (0, -1, 0), 0.0),
        "p2_side_2": o.planes(p2, (0, 1, 0), W),
    }
    vol = L * W * (t1 + t2)
    note = "closed form L*W*(t1+t2), the sum over both bodies (an overlap is counted twice, as OCCT does)"
    return BuiltPart(o.compound([p1, p2]), names, {"plate_1": [p1], "plate_2": [p2]}, vol, note)
