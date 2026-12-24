"""The NAFEMS elliptic quarter annulus (LE1 and LE10 plan shape), extruded along z (mm).

Inner ellipse (x/2000)^2 + (y/1000)^2 = 1, outer (x/3250)^2 + (y/2750)^2 = 1, first quadrant.
Points (NAFEMS letters): A (0, 1000) and D (2000, 0) on the inner ellipse, B (0, 2750) and C (3250, 0) on the outer.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

from build123d import Align, Ellipse, Face, Rectangle, extrude

from fea.core.errors import GeometryError

from ._geom import ellipse_quarter_perimeter, name_faces, plane, single_solid, write_named_step
from .base import FaceFact, GeometryFacts

INNER = (2000.0, 1000.0)
OUTER = (3250.0, 2750.0)
#: Keys of the face-name mapping: inner, outer, x0 (face AB), y0 (face CD), bottom, top.
SIDES = ("inner", "outer", "x0", "y0", "bottom", "top")


def _on_ellipse(semi: tuple[float, float]):
    def pred(f: Face) -> bool:
        if f.geom_type.name == "PLANE":
            return False
        p = f.position_at(0.5, 0.5)
        return abs((p.X / semi[0]) ** 2 + (p.Y / semi[1]) ** 2 - 1.0) < 1e-6

    return pred


def _solid(z0: float, z1: float):
    section = (Ellipse(*OUTER) - Ellipse(*INNER)) & Rectangle(4000, 4000, align=(Align.MIN, Align.MIN))
    return single_solid(extrude(section, amount=z1 - z0).translate((0, 0, z0)))


def _split_outer(solid, z: float, face):
    """Split one face of ``solid`` along the outer ellipse arc at height ``z`` (no other face changes)."""
    from build123d import Solid
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.BRepFeat import BRepFeat_SplitShape
    from OCP.gp import gp_Ax2, gp_Dir, gp_Elips, gp_Pnt
    from OCP.TopoDS import TopoDS

    ellipse = gp_Elips(gp_Ax2(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)), *OUTER)
    splitter = BRepFeat_SplitShape(solid.wrapped)
    splitter.Add(BRepBuilderAPI_MakeEdge(ellipse, 0.0, math.pi / 2).Edge(), face.wrapped)
    splitter.Build()
    if not splitter.IsDone():
        raise GeometryError("could not split the outer face", code="case_geometry")
    return Solid(TopoDS.Solid(splitter.Shape()))


def write(out_dir: Path, stem: str, z0: float, z1: float, names: Mapping[str, str], body: str,
          split_z: float | None = None, split_names: tuple[str, str] | None = None) -> Path:
    """Write the quarter annulus from z0 to z1.

    With ``split_z`` only the outer face is split at that height by the outer ellipse arc; its halves are
    named ``split_names`` (lower, upper) and the edge between them is the LE10 mid-plane line.
    """
    solid = _solid(z0, z1)
    outer_rule = _on_ellipse(OUTER)
    if split_z is not None:
        if not (z0 < split_z < z1 and split_names):
            raise GeometryError("split_z must lie inside the part and split_names must be given", code="case_geometry")
        solid = _split_outer(solid, split_z, next(f for f in solid.faces() if outer_rule(f)))
    rules = {
        names["inner"]: _on_ellipse(INNER),
        names["x0"]: plane((-1, 0, 0), 0.0),
        names["y0"]: plane((0, -1, 0), 0.0),
        names["bottom"]: plane((0, 0, -1), -z0),
        names["top"]: plane((0, 0, 1), z1),
    }
    if split_z is None:
        rules[names["outer"]] = outer_rule
    else:
        lo, hi = split_names
        rules[lo] = lambda f: outer_rule(f) and f.center().Z < split_z
        rules[hi] = lambda f: outer_rule(f) and f.center().Z > split_z
    return write_named_step(out_dir, stem, {body: solid}, name_faces(solid, rules))


def facts(z0: float, z1: float, names: Mapping[str, str], body: str, points: Mapping[str, tuple[float, float, float]],
          split_z: float | None = None, split_names: tuple[str, str] | None = None) -> GeometryFacts:
    """Closed-form volume (pi/4 (ao bo - ai bi) t) and face areas (complete elliptic integrals)."""
    t = z1 - z0
    (ai, bi), (ao, bo) = INNER, OUTER
    plan = math.pi / 4 * (ao * bo - ai * bi)
    faces = [
        FaceFact(name=names["inner"], count=1, area=ellipse_quarter_perimeter(ai, bi) * t, surface="other"),
        FaceFact(name=names["x0"], count=1, area=(bo - bi) * t, surface="plane", normal=(-1.0, 0.0, 0.0)),
        FaceFact(name=names["y0"], count=1, area=(ao - ai) * t, surface="plane", normal=(0.0, -1.0, 0.0)),
        FaceFact(name=names["bottom"], count=1, area=plan, surface="plane", normal=(0.0, 0.0, -1.0)),
        FaceFact(name=names["top"], count=1, area=plan, surface="plane", normal=(0.0, 0.0, 1.0)),
    ]
    perimeter = ellipse_quarter_perimeter(ao, bo)
    if split_z is None:
        faces.append(FaceFact(name=names["outer"], count=1, area=perimeter * t, surface="other"))
    else:
        lo, hi = split_names
        faces += [FaceFact(name=lo, count=1, area=perimeter * (split_z - z0), surface="other"),
                  FaceFact(name=hi, count=1, area=perimeter * (z1 - split_z), surface="other")]
    return GeometryFacts(volume=plan * t, bodies={body: plan * t}, faces=faces, points=dict(points),
                         formula="pi/4 (3250 * 2750 - 2000 * 1000) * t")
