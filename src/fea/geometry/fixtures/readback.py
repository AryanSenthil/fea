"""Read a fixture STEP back with ``STEPCAFControl_Reader`` (names on) so tests can check what was written.

This is a verification helper for fixtures, not the engine's importer: it applies OCCT's default
shape processing and does no gating.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as _ShapeMap
from OCP.collections import Sequence_TCollection_AsciiString, Sequence_TDF_Label
from OCP.IFSelect import IFSelect_ReturnStatus
from OCP.STEPCAFControl import STEPCAFControl_Controller, STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopoDS import TopoDS_Face, TopoDS_Shape
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_LengthUnit

from fea.core.errors import GeometryError

from . import _occ
from .export import _LOCK, _quiet, _statics

# STEP unit names as OCCT reports them -> our short names
_UNIT_NAMES = {
    "MM": "mm",
    "MILLIMETRE": "mm",
    "CM": "cm",
    "CENTIMETRE": "cm",
    "M": "m",
    "METRE": "m",
    "INCH": "inch",
    "FOOT": "ft",
    "FT": "ft",
    "UM": "um",
    "MICROMETRE": "um",
}


@dataclass
class ReadBack:
    """What came back from a STEP file: shapes in the document's length unit, and their names."""

    shape: TopoDS_Shape
    file_unit: str  # length unit written in the file, e.g. "mm" or "inch"
    unit_scale_to_m: float  # metres per unit of the returned shapes
    product_names: list[str]
    named: list[tuple[str, TopoDS_Shape]] = field(default_factory=list)  # every named sub-shape

    def face_names(self) -> dict[str, list[TopoDS_Face]]:
        """Named faces grouped by name."""
        out: dict[str, list[TopoDS_Face]] = {}
        for name, s in self.named:
            if s.ShapeType() == TopAbs_FACE:
                out.setdefault(name, []).append(s)
        return out

    def body_names(self) -> dict[str, list[TopoDS_Shape]]:
        """Named non-face sub-shapes (solids, or shells for broken parts) grouped by name."""
        out: dict[str, list[TopoDS_Shape]] = {}
        for name, s in self.named:
            if s.ShapeType() != TopAbs_FACE:
                out.setdefault(name, []).append(s)
        return out

    def unnamed_faces(self) -> list[TopoDS_Face]:
        """Faces of the shape that carry no name."""
        named = _ShapeMap()
        for _, s in self.named:
            named.Add(s)
        return [f for f in _occ.faces(self.shape) if not named.Contains(f)]


def _name(label) -> str | None:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return None


def read_step(path: str | Path) -> ReadBack:
    """Read a STEP file with names, sub-shape names and units, using OCCT's default processing."""
    path = Path(path)
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    XCAFApp_Application.GetApplication_s().InitDocument(doc)
    with _LOCK:
        STEPCAFControl_Controller.Init_s()
        with _statics({"read.stepcaf.subshapes.name": "On"}), _quiet():
            reader = STEPCAFControl_Reader()
            reader.SetNameMode(True)
            if reader.ReadFile(str(path)) != IFSelect_ReturnStatus.IFSelect_RetDone:
                raise GeometryError(f"OCCT could not read {path}", code="step_read_failed")
            if not reader.Transfer(doc):
                raise GeometryError(f"OCCT could not transfer {path}", code="step_read_failed")
            lengths = Sequence_TCollection_AsciiString()
            reader.Reader().FileUnits(
                lengths, Sequence_TCollection_AsciiString(), Sequence_TCollection_AsciiString()
            )
    units = {lengths.Value(i).ToCString().upper() for i in range(1, lengths.Length() + 1)}
    if len(units) != 1:
        raise GeometryError(
            f"{path.name} has {len(units)} length units: {sorted(units)}", code="step_read_failed"
        )
    raw_unit = units.pop()
    file_unit = _UNIT_NAMES.get(raw_unit, raw_unit.lower())

    unit_attr = XCAFDoc_LengthUnit()
    if not doc.Main().Root().FindAttribute(XCAFDoc_LengthUnit.GetID_s(), unit_attr):
        raise GeometryError(f"{path.name}: the reader set no document length unit", code="step_read_failed")
    scale = unit_attr.GetUnitValue()

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    free = Sequence_TDF_Label()
    shape_tool.GetFreeShapes(free)
    roots, products, named = [], [], []
    for i in range(1, free.Length() + 1):
        label = free.Value(i)
        root = shape_tool.GetShape_s(label)
        roots.append(root)
        products.append(_name(label) or "")
        if root.ShapeType() == TopAbs_SOLID and _name(label):
            named.append((_name(label), root))  # a lone body comes back bare, named by its product
        subs = Sequence_TDF_Label()
        shape_tool.GetSubShapes_s(label, subs)
        for j in range(1, subs.Length() + 1):
            sub = subs.Value(j)
            name = _name(sub)
            if name is not None:
                named.append((name, shape_tool.GetShape_s(sub)))
    root = roots[0] if len(roots) == 1 else _occ.compound(roots)
    return ReadBack(
        shape=root, file_unit=file_unit, unit_scale_to_m=scale, product_names=products, named=named
    )
