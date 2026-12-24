"""STEP files leave the surface-coordinate part of a shape open; the reader has to work it out without moving anything.

The parts have a pole of a sphere inside a face, on an edge or in a corner, or a surface that closes on itself. Each is
written the way OpenCascade writes it and the way most other CAD systems do, without curves in surface coordinates.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("OCP")

import test_importer_parts as parts  # noqa: E402
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut  # noqa: E402
from OCP.BRepCheck import BRepCheck_Analyzer  # noqa: E402
from OCP.BRepPrimAPI import (  # noqa: E402
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt  # noqa: E402
from OCP.Interface import Interface_Static  # noqa: E402
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID  # noqa: E402

from fea.core.config import OCCT_STATIC_LOCK  # noqa: E402
from fea.core.workspace import Workspace  # noqa: E402
from fea.geometry import gate, importer, store  # noqa: E402
from fea.geometry.fixtures.catalog import _resolve_params, catalog  # noqa: E402

INLINE = gate.GateOptions(isolation="inline")
R = 50.0


def fixture_shape(name, **params):
    spec = catalog()[name]
    part = spec.builder(**_resolve_params(spec, params))
    return part.shape, part.volume_exact


def drilled_ball(offset: float):
    """A ball with a 10 mm radius hole along z; at offset 0 the hole takes both poles away, else both stay inside the face."""
    drill = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(offset, 0.0, -100.0), gp_Dir(0.0, 0.0, 1.0)), 10.0, 200.0).Shape()
    volume = 4.0 / 3.0 * math.pi * (R**2 - 10.0**2) ** 1.5 if offset == 0 else None  # the napkin-ring formula
    return BRepAlgoAPI_Cut(BRepPrimAPI_MakeSphere(R).Shape(), drill).Shape(), volume


CASES = {
    "whole ball": lambda: fixture_shape("ball_cut", cut="none"),
    "hemisphere, pole inside": lambda: fixture_shape("ball_cut", cut="pole_inside"),
    "hemisphere, poles on the rim": lambda: fixture_shape("ball_cut", cut="poles_on_rim"),
    "octant, pole on a corner": lambda: fixture_shape("ball_cut", cut="pole_on_corner"),
    "domed pin": lambda: fixture_shape("domed_pin"),
    "ball drilled through its poles": lambda: drilled_ball(0.0),
    "cone with its tip": lambda: (BRepPrimAPI_MakeCone(20.0, 0.0, 40.0).Shape(), math.pi * 20.0**2 * 40.0 / 3.0),
    "torus": lambda: (BRepPrimAPI_MakeTorus(40.0, 10.0).Shape(), 2.0 * math.pi**2 * 40.0 * 10.0**2),
    "plate with one hole": lambda: (parts.plate_with_hole(), (100.0 * 50.0 - math.pi * 8.0**2) * 10.0),
    "stepped shaft": lambda: (parts.stepped_shaft(), parts.stepped_shaft_volume()),
}


def write(shape, path, *, surface_curves: bool):
    with OCCT_STATIC_LOCK:
        importer.STEPCAFControl_Controller.Init_s()
        old = Interface_Static.IVal_s("write.surfacecurve.mode")
        try:
            assert Interface_Static.SetIVal_s("write.surfacecurve.mode", int(surface_curves))
            parts.write_step(shape, path)
        finally:
            Interface_Static.SetIVal_s("write.surfacecurve.mode", old)
    assert surface_curves or "PCURVE" not in path.read_text()
    return path


def volume(shape) -> float:
    return sum(gate.volume_of(s) for s in gate.items(importer.shape_map(shape, TopAbs_SOLID)))


@pytest.mark.parametrize("surface_curves", [True, False], ids=["with surface curves", "without"])
@pytest.mark.parametrize("name", list(CASES))
def test_the_part_comes_in_right(name, surface_curves, tmp_path):
    shape, exact = CASES[name]()
    assert volume(shape) == pytest.approx(exact, rel=1e-9)  # the part itself is what the formula says
    path = write(shape, tmp_path / "part.step", surface_curves=surface_curves)
    model = store.import_step(path, Workspace(tmp_path / "ws").ensure(), gate_options=INLINE)
    assert model.gate.passed, gate.summarize(model.gate)
    assert sum(b.volume for b in model.bodies) == pytest.approx(exact * 1e-9, rel=1e-9)
    assert all(h.within_tolerance and h.applied and h.max_deviation <= 1e-12 for h in model.healing)


def test_a_repair_moves_no_outline_and_is_listed(tmp_path):
    shape, _ = fixture_shape("domed_pin")
    data = importer.read_step(write(shape, tmp_path / "pin.step", surface_curves=False))
    assert data.repairs == "parametric" and data.repaired_faces
    assert not BRepCheck_Analyzer(data.strict_shape).IsValid() and BRepCheck_Analyzer(data.shape).IsValid()
    before, after = (gate.items(importer.shape_map(s, TopAbs_FACE)) for s in (data.strict_shape, data.shape))
    for old, new in zip(before, after, strict=True):
        a, b = (sum(gate.length_of(e) for e in importer.outline_edges(f)) for f in (old, new))
        assert a == pytest.approx(b, rel=1e-12)
    (message,) = [m for m in data.messages if m.stage == "repair"]
    assert message.level == "info" and f"{len(data.repaired_faces)} face(s)" in message.text


def test_the_seam_step_is_only_taken_when_the_first_is_not_enough(tmp_path):
    """A hole beside both poles of a slanted ball: the seam of the sphere has to be put in where the file has none."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax1, gp_Trsf

    turn = gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0)), math.radians(37.0))
    ball = BRepBuilderAPI_Transform(BRepPrimAPI_MakeSphere(R).Shape(), turn, True).Shape()
    drill = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, -100.0), gp_Dir(0.0, 0.0, 1.0)), 10.0, 200.0).Shape()
    path = write(BRepAlgoAPI_Cut(ball, drill).Shape(), tmp_path / "slanted.step", surface_curves=True)
    assert not BRepCheck_Analyzer(importer.read_step(path, repairs="parametric").shape).IsValid()
    data = importer.read_step(path)
    assert data.repairs == "seam" and BRepCheck_Analyzer(data.shape).IsValid()
    assert volume(data.shape) == pytest.approx(4.0 / 3.0 * math.pi * (R**2 - 10.0**2) ** 1.5, rel=1e-5)
    model = store.import_step(path, Workspace(tmp_path / "ws").ensure(), gate_options=INLINE)
    assert model.gate.passed and all(h.within_tolerance for h in model.healing)


def test_a_part_the_reader_cannot_get_right_does_not_pass(tmp_path):
    """A hole beside the poles of an upright ball: OpenCascade misreads it with every setting, so the gate has to stop it."""
    shape, _ = drilled_ball(25.0)
    model = store.import_step(write(shape, tmp_path / "off.step", surface_curves=True), Workspace(tmp_path / "ws").ensure(), gate_options=INLINE)
    right = sum(b.volume for b in model.bodies) == pytest.approx(volume(shape) * 1e-9, rel=1e-3)
    assert right == model.gate.passed
