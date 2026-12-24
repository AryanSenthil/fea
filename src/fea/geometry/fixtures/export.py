"""Write STEP files whose faces and bodies carry names, through OCCT's XCAF document (OCP only).

build123d 0.14.0's ``export_step`` writes the product name but drops face labels (checked in
``tests/geometry/test_fixtures_export.py``), so names go on XCAF sub-shape labels here and the
writer is asked to emit them (``write.stepcaf.subshapes.name``). Faces come out as
``ADVANCED_FACE('<name>', ...)`` and bodies as ``MANIFOLD_SOLID_BREP('<name>', ...)``, the same
places SolidCraft writes them, so the engine's import path sees what real files carry.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from OCP.APIHeaderSection import APIHeaderSection_MakeHeader
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as _ShapeMap
from OCP.IFSelect import IFSelect_ReturnStatus
from OCP.Interface import Interface_Static
from OCP.Message import Message, Message_Gravity
from OCP.ShapeUpgrade import ShapeUpgrade_RemoveLocations
from OCP.Standard import Standard_NoSuchObject
from OCP.STEPCAFControl import STEPCAFControl_Controller, STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_StepModelType
from OCP.TCollection import TCollection_ExtendedString, TCollection_HAsciiString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_COMPOUND
from OCP.TopoDS import TopoDS_Shape
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool

from fea.core.errors import GeometryError, InputError, UnitError

from ._occ import compound, solids

log = logging.getLogger(__name__)

# file unit name -> (OCCT write.step.unit value, metres per unit)
LENGTH_UNITS: dict[str, tuple[str, float]] = {
    "mm": ("MM", 1e-3),
    "cm": ("CM", 1e-2),
    "m": ("M", 1.0),
    "um": ("UM", 1e-6),
    "inch": ("INCH", 0.0254),
    "in": ("INCH", 0.0254),
    "ft": ("FT", 0.3048),
}
STEP_SCHEMA = "AP242DIS"  # SolidCraft writes AP242 too
FIXED_TIMESTAMP = "2026-01-01T00:00:00"  # fixed so two writes of the same shape give the same bytes
ORIGINATING_SYSTEM = "fea test fixtures"

_LOCK = threading.Lock()  # OCCT's Interface_Static parameters are process-global


def _as_topods(obj: Any, what: str) -> TopoDS_Shape:
    """Accept an OCP shape or anything wrapping one (a build123d shape has ``.wrapped``)."""
    if isinstance(obj, TopoDS_Shape):
        shape = obj
    elif isinstance(getattr(obj, "wrapped", None), TopoDS_Shape):
        shape = obj.wrapped
    else:
        raise InputError(f"{what} is not an OpenCascade shape (got {type(obj).__name__})")
    if shape.IsNull():
        raise InputError(f"{what} is an empty shape")
    return shape


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else [value]


@contextmanager
def _statics(values: Mapping[str, str]) -> Iterator[None]:
    """Set OCCT static parameters for one write, then put the old values back."""
    old = {key: Interface_Static.CVal_s(key) for key in values}
    try:
        for key, val in values.items():
            if not Interface_Static.SetCVal_s(key, val):
                raise GeometryError(
                    f"OCCT rejected the STEP writer setting {key}={val}", code="step_write_failed"
                )
        yield
    finally:
        for key, val in old.items():
            Interface_Static.SetCVal_s(key, val)


@contextmanager
def _quiet() -> Iterator[None]:
    """Silence OCCT's console statistics during a write."""
    printers = list(Message.DefaultMessenger_s().Printers())
    old = [p.GetTraceLevel() for p in printers]
    try:
        for p in printers:
            p.SetTraceLevel(Message_Gravity.Message_Fail)
        yield
    finally:
        for p, level in zip(printers, old, strict=True):
            p.SetTraceLevel(level)


def _resolve(
    names: Mapping[str, Any], kind: str, mapper: Callable[[TopoDS_Shape], TopoDS_Shape]
) -> dict[str, list[TopoDS_Shape]]:
    """Check the names and map each named sub-shape onto the private copy that gets written."""
    out: dict[str, list[TopoDS_Shape]] = {}
    seen = _ShapeMap()
    for name, items in names.items():
        if not isinstance(name, str) or not name.strip():
            raise InputError(f"{kind} names must be non-empty text, got {name!r}")
        subs = [_as_topods(item, f"{kind} '{name}'") for item in _as_list(items)]
        if kind == "body":  # a compound given as a body stands for the solids in it
            subs = [x for sub in subs for x in (solids(sub) if sub.ShapeType() == TopAbs_COMPOUND else [sub])]
        for sub in subs:
            if seen.Contains(sub):
                raise InputError(
                    f"a {kind} was given two names; STEP holds one name per {kind}",
                    hint=f"check the {kind} named '{name}'",
                )
            seen.Add(sub)
            try:
                out.setdefault(name, []).append(mapper(sub))
            except Standard_NoSuchObject as exc:
                raise GeometryError(
                    f"{kind} '{name}' is not part of the shape being written",
                    code="step_write_failed",
                    hint="pass faces and bodies taken from the shape itself",
                ) from exc
    return out


def _label(shape_tool, root_label, named: dict[str, list[TopoDS_Shape]]) -> None:
    for name, subs in named.items():
        for sub in subs:
            label = shape_tool.AddSubShape(root_label, sub)
            if label.IsNull():
                raise GeometryError(f"OCCT refused a sub-shape label for '{name}'", code="step_write_failed")
            TDataStd_Name.Set_s(label, TCollection_ExtendedString(name, True))


def write_step(
    shape: Any,
    path: str | Path,
    *,
    face_names: Mapping[str, Any] | None = None,
    body_names: Mapping[str, Any] | None = None,
    unit: str = "mm",
) -> Path:
    """Write ``shape`` (coordinates in ``unit``) to an AP242 STEP file with named faces and bodies.

    ``face_names`` and ``body_names`` map a name to one sub-shape or a list of them (a compound
    given as a body names each solid in it). The file's length unit is ``unit`` and coordinates are
    written unscaled. A shape that is not a compound is wrapped in one, so a lone body is still a
    named ``MANIFOLD_SOLID_BREP``. The product is named after the body when there is exactly one
    named body and one solid, else after the file's stem.
    """
    key = unit.strip().lower()
    if key not in LENGTH_UNITS:
        raise UnitError(f"unknown STEP length unit '{unit}'", hint=f"use one of {sorted(LENGTH_UNITS)}")
    step_unit, metres_per_unit = LENGTH_UNITS[key]
    root = _as_topods(shape, "shape")
    if root.ShapeType() != TopAbs_COMPOUND:
        root = compound([root])  # a flat compound, so a single body still gets its own named sub-shape
    # Write a private copy with every sub-shape location baked into its geometry: OCCT's writer
    # drops the name of a face that carries its own location (the far cap of a prism, for example).
    copier = BRepBuilderAPI_Copy(root, True, False)
    baker = ShapeUpgrade_RemoveLocations()
    baker.SetRemoveLevel(TopAbs_COMPOUND)  # the default keeps the root's first-level locations
    baker.Remove(copier.Shape())

    def mapper(sub: TopoDS_Shape) -> TopoDS_Shape:
        return baker.ModifiedShape(copier.ModifiedShape(sub))  # raises if sub is not in the shape

    bodies = _resolve(body_names or {}, "body", mapper)
    faces = _resolve(face_names or {}, "face", mapper)
    root = baker.GetResult()
    product = Path(path).stem
    if len(bodies) == 1 and len(solids(root)) == 1:
        product = next(iter(bodies))  # OCCT's reader returns a lone solid bare, named by its product
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    XCAFApp_Application.GetApplication_s().InitDocument(doc)
    XCAFDoc_DocumentTool.SetLengthUnit_s(doc, metres_per_unit)
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    shape_tool.SetAutoNaming_s(False)
    root_label = shape_tool.AddShape(root, False)
    TDataStd_Name.Set_s(root_label, TCollection_ExtendedString(product, True))
    _label(shape_tool, root_label, bodies)
    _label(shape_tool, root_label, faces)

    with _LOCK:
        STEPCAFControl_Controller.Init_s()
        settings = {
            "write.stepcaf.subshapes.name": "On",
            "write.step.unit": step_unit,
            "write.step.schema": STEP_SCHEMA,
        }
        with _statics(settings), _quiet():
            writer = STEPCAFControl_Writer()
            writer.SetNameMode(True)
            writer.SetColorMode(False)
            writer.SetLayerMode(False)
            if not writer.Transfer(doc, STEPControl_StepModelType.STEPControl_AsIs):
                raise GeometryError(
                    f"OCCT could not translate the shape for {out.name}", code="step_write_failed"
                )
            header = APIHeaderSection_MakeHeader(writer.Writer().Model())  # after Transfer: keeps the schema
            if not header.IsDone():
                raise GeometryError(f"OCCT made no STEP header for {out.name}", code="step_write_failed")
            header.SetName(TCollection_HAsciiString(out.name))
            header.SetTimeStamp(TCollection_HAsciiString(FIXED_TIMESTAMP))
            header.SetOriginatingSystem(TCollection_HAsciiString(ORIGINATING_SYSTEM))
            status = writer.Write(str(out))
    if status != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise GeometryError(
            f"OCCT could not write {out}", code="step_write_failed", details={"status": str(status)}
        )
    log.debug("wrote %s (%s, %d named faces)", out, key, sum(len(v) for v in faces.values()))
    return out.resolve()
