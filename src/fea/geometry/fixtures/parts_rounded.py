"""Good parts, part 3: solids with a sphere, whose poles STEP does not store (millimetres).

A sphere's surface coordinates collapse to a point at its two poles. A STEP file says nothing there, so a
reader has to put the point back; one that does not gets a wrong volume or an invalid solid. The parts put
a pole inside a face, on an edge and in a corner.
"""

from __future__ import annotations

import math

from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

from . import _occ as o
from .model import BuiltPart
from .parts_structural import require

_Z = (0.0, 0.0, 1.0)
#: cut -> (lower corner of the box kept, as multiples of the radius; fraction of the ball left)
_CUTS = {
    "none": ((-2, -2, -2), 1.0),
    "pole_inside": ((-2, -2, 0), 0.5),
    "poles_on_rim": ((0, -2, -2), 0.5),
    "pole_on_corner": ((0, 0, 0), 0.125),
}


def _ball(radius: float):
    return BRepPrimAPI_MakeSphere(radius).Shape()  # centred on the origin, poles on the z axis


def ball_cut(radius: float, cut: str) -> BuiltPart:
    """A ball about the origin with its poles on z: whole, z >= 0, x >= 0, or the octant with x, y, z >= 0."""
    require(radius > 0, "the radius must be positive")
    require(cut in _CUTS, f"cut must be one of {sorted(_CUTS)}")
    low, fraction = _CUTS[cut]
    s = _ball(radius)
    if cut != "none":
        s = o.unwrap(BRepAlgoAPI_Common(s, o.box(*(c * radius for c in low), 2 * radius, 2 * radius, 2 * radius)).Shape())
    names = {"ball": o.of_type(s, "sphere")}
    names |= {
        f"cut_{axis}": o.planes(s, tuple(-1.0 if i == k else 0.0 for i in range(3)), 0.0) for k, axis in enumerate("xyz") if low[k] == 0
    }
    vol = fraction * 4.0 / 3.0 * math.pi * radius**3
    return BuiltPart(s, names, {"ball": [s]}, vol, "closed form 4/3*pi*r^3 (x 1/2 or 1/8 for the cut ball)")


def domed_pin(radius: float, length: float) -> BuiltPart:
    """A pin along z from z = -length to 0 with a half-ball end on top; fixed at the flat end."""
    require(0 < radius < length, "need a positive radius and a pin longer than its radius")
    s = o.fuse(o.cylinder((0, 0, -length), _Z, radius, length), _ball(radius))
    names = {"fixed": o.planes(s, (0, 0, -1), length), "side": o.cylinders(s, radius), "dome": o.of_type(s, "sphere")}
    vol = math.pi * radius**2 * length + 2.0 / 3.0 * math.pi * radius**3
    return BuiltPart(s, names, {"pin": [s]}, vol, "closed form pi*r^2*L + 2/3*pi*r^3")
