"""Read a STEP file into an OpenCascade shape, raw (no healing) or with the reader's default healing.

The gate judges the raw read: the OpenCascade STEP reader normally runs ShapeFix while it translates,
which would hide defects. ``read_step`` switches every fix off; ``read_step_default`` leaves them on
so the two can be compared. Both keep the shape in the file's own length unit and report the scale
to metres, and both return body and face names keyed by the ids used everywhere else:
1-based positions in ``TopExp.MapShapes_s`` order.

One exception is made, and reported. A STEP file need not say how an edge runs in the coordinates of the
surface it lies on (most CAD systems leave that out), it stores nothing at the pole of a sphere or the
tip of a cone, and the direction of a loop on a surface that closes on itself is open to reading.
OpenCascade's translator leaves all three to its fix pass, so with every fix off a correct file with one
drilled hole or one rounded end can read as an invalid shape. When the strict read is invalid,
``read_step`` reads again with only the parameter-space repairs in ``PARAMETRIC_REPAIRS`` on, then with
``SEAM_REPAIRS`` as well, and takes the first read that is valid. A repaired read is used only if every
face kept its outline (checked by length, see ``outline_edges``), and the faces it differs on are listed.
"""

from __future__ import annotations

import codecs
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from OCP.BRep import BRep_Tool
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.collections import DataMap_TCollection_AsciiString_TCollection_AsciiString as _StringMap
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
from OCP.collections import Sequence_TDF_Label
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPCAFControl import STEPCAFControl_Controller, STEPCAFControl_Reader
from OCP.STEPConstruct import STEPConstruct_UnitContext
from OCP.StepData import StepData_Factors
from OCP.StepShape import StepShape_FacetedBrep, StepShape_ManifoldSolidBrep
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_ShapeEnum, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.UnitsMethods import UnitsMethods_LengthUnit
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

from fea.core.config import OCCT_STATIC_LOCK
from fea.core.errors import GeometryError, NotFoundError, NotSupportedError

log = logging.getLogger(__name__)

#: Length units by their size in metres, for the short label stored with a model.
UNIT_LABELS: dict[float, str] = {
    1e-9: "nm",
    1e-6: "um",
    1e-3: "mm",
    1e-2: "cm",
    1e-1: "dm",
    1.0: "m",
    1e3: "km",
    0.0254: "inch",
    0.3048: "ft",
    0.9144: "yd",
    2.54e-5: "mil",
    2.54e-8: "uin",
}
#: Two unit sizes are the same unit when they agree to this relative tolerance.
UNIT_MATCH_REL_TOL = 1e-9
#: Used when a file declares no length unit at all (the STEP default is not defined; OpenCascade assumes mm).
ASSUMED_UNIT_SCALE_TO_M = 1e-3
#: File name endings of the older exchange format, which has no reader here.
IGES_SUFFIXES = (".igs", ".iges")
#: The text of a file that is not UTF-8 is read in this code page (Western European Windows), under a warning.
ASSUMED_CODEPAGE = "CP1252"

# Every switch of the reader's built-in "FixShape" pass. Bound to "0" (do not fix) for the raw read.
_FIX_SWITCHES = (
    "FixFreeShellMode", "FixFreeFaceMode", "FixFreeWireMode", "FixSameParameterMode", "FixSolidMode",
    "FixShellOrientationMode", "CreateOpenSolidMode", "FixShellMode", "FixFaceOrientationMode", "FixFaceMode",
    "FixWireMode", "FixOrientationMode", "FixAddNaturalBoundMode", "FixMissingSeamMode", "FixSmallAreaWireMode",
    "RemoveSmallAreaFaceMode", "FixIntersectingWiresMode", "FixLoopWiresMode", "FixSplitFaceMode",
    "AutoCorrectPrecisionMode", "ModifyTopologyMode", "ModifyGeometryMode", "ClosedWireMode", "PreferencePCurveMode",
    "FixReorderMode", "FixSmallMode", "FixConnectedMode", "FixEdgeCurvesMode", "FixDegeneratedMode", "FixLackingMode",
    "FixSelfIntersectionMode", "RemoveLoopMode", "FixReversed2dMode", "FixRemovePCurveMode", "FixRemoveCurve3dMode",
    "FixAddPCurveMode", "FixAddCurve3dMode", "FixSeamMode", "FixShiftedMode", "FixEdgeSameParameterMode",
    "FixNotchedEdgesMode", "FixTailMode", "FixSelfIntersectingEdgeMode", "FixIntersectingEdgesMode",
    "FixNonAdjacentIntersectingEdgesMode", "FixVertexPositionMode", "FixVertexToleranceMode",
)  # fmt: skip

#: The reader-side fixes the raw read may use first, and only when the strict read is invalid: the walk down
#: to the wires, a missing curve in surface coordinates, the shift of such curves on surfaces that close on
#: themselves, the zero-length edge at the pole of a sphere or the tip of a cone, and the direction of
#: boundary loops (``ClosedWireMode`` lets the last edge of a loop be compared with the first). None of
#: them moves an edge or a surface.
PARAMETRIC_REPAIRS = (
    "FixSolidMode", "FixShellMode", "FixFaceMode", "FixWireMode",
    "FixEdgeCurvesMode", "FixAddPCurveMode", "FixShiftedMode", "FixDegeneratedMode", "ClosedWireMode",
    "FixOrientationMode",
)  # fmt: skip
#: Added when those are not enough (a sphere drilled through away from its poles): the seam a closed surface
#: is cut along is put in where the file has none, or its dangling part is taken out. A seam lies inside
#: the face and is not part of its outline.
SEAM_REPAIRS = ("FixMissingSeamMode", "FixAddNaturalBoundMode", "FixNotchedEdgesMode")
#: A face counts as changed by the repairs when its signed area moved by more than this fraction.
REPAIR_AREA_REL_TOL = 1e-9
#: A repaired read is only used when the outline of every face kept its length to this fraction.
OUTLINE_LENGTH_REL_TOL = 1e-6

_REPAIR_SETS = {"none": (), "parametric": PARAMETRIC_REPAIRS, "seam": PARAMETRIC_REPAIRS + SEAM_REPAIRS}

MessageLevel = Literal["info", "warning", "fail"]
ReadRepairs = Literal["auto", "none", "parametric", "seam"]
_ReadMode = Literal["none", "parametric", "seam", "default"]


@dataclass(frozen=True)
class ReaderMessage:
    """One message from the STEP reader: where it arose (load or transfer), how bad, and the text."""

    stage: Literal["load", "transfer", "units", "names", "repair"]
    level: MessageLevel
    text: str

    def __str__(self) -> str:
        return f"{self.stage} {self.level}: {self.text}"


@dataclass
class StepData:
    """What one read of a STEP file produced."""

    path: Path
    shape: TopoDS_Shape  # in the file's own length unit
    length_unit: str  # short label, e.g. "mm" or "inch"
    unit_scale_to_m: float
    face_names: dict[int, str]  # face id -> name
    body_names: dict[int, str]  # body id -> name
    messages: list[ReaderMessage] = field(default_factory=list)
    healed_on_read: bool = False  # True for read_step_default
    repairs: _ReadMode = "none"  # which reader-side fixes were on
    repaired_faces: list[int] = field(default_factory=list)  # faces the repairs changed
    strict_shape: TopoDS_Shape | None = None  # the every-fix-off shape, kept when the repairs replaced it
    assumed_codepage: str | None = None  # set when the file's text is not UTF-8, so its names were read in this code page
    schema: str | None = None  # FILE_SCHEMA, e.g. "AUTOMOTIVE_DESIGN ..." (AP214) or "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF ..."
    uncertainty: float | None = None  # the file's length uncertainty, in file units
    unit_declared: bool = True
    read_seconds: float = 0.0

    @property
    def fails(self) -> list[ReaderMessage]:
        """The reader messages that say part of the file could not be read or translated."""
        return [m for m in self.messages if m.level == "fail"]


def read_step(path: str | Path, *, repairs: ReadRepairs = "auto") -> StepData:
    """Read a STEP file as it describes the shape, with no healing.

    ``repairs="none"`` switches every reader-side fix off. ``"parametric"`` allows only
    ``PARAMETRIC_REPAIRS``, ``"seam"`` those and ``SEAM_REPAIRS``. ``"auto"`` (the default) reads strictly
    and falls back to the repairs only when the strict shape is invalid, listing the faces they changed.
    """
    path = Path(path)
    if repairs in ("parametric", "seam"):
        return _read(path, repairs)
    strict = _read(path, "none")
    if repairs == "none":
        return strict
    strict_check = BRepCheck_Analyzer(strict.shape, True)
    if strict_check.IsValid():
        return strict
    first: tuple[StepData, list[int]] | None = None
    for mode in ("parametric", "seam"):
        repaired = _read(path, mode)
        repaired_check = BRepCheck_Analyzer(repaired.shape, True)
        changed = _faces_changed(strict.shape, strict_check, repaired.shape, repaired_check)
        if not changed or not _outlines_kept(strict.shape, repaired.shape):
            continue  # no difference, or more than a difference in parameter space: not usable
        if repaired_check.IsValid():
            return _with_repairs(strict, repaired, changed)
        if first is None:
            first = (repaired, changed)
    # still invalid: the file has a real defect; show it with the parameter-space part settled where that helped
    return strict if first is None else _with_repairs(strict, *first)


def _with_repairs(strict: StepData, repaired: StepData, changed: list[int]) -> StepData:
    """The repaired read, with what it changed noted and the strict shape kept for comparison."""
    repaired.repaired_faces = changed
    repaired.strict_shape = strict.shape
    repaired.read_seconds += strict.read_seconds
    listed = ", ".join(str(i) for i in changed[:12]) + (f" and {len(changed) - 12} more" if len(changed) > 12 else "")
    repaired.messages.append(
        ReaderMessage(
            "repair",
            "info",
            f"the reader worked out how the boundary loops of {len(changed)} face(s) ({listed}) run on their surfaces, "
            "which the file leaves open; edges and surfaces are those of the file",
        )
    )
    return repaired


def read_step_default(path: str | Path) -> StepData:
    """Read a STEP file the way OpenCascade does by default, with its ShapeFix pass on (for comparison)."""
    return _read(Path(path), "default")


def _signed_area(face: TopoDS_Shape) -> float:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return props.Mass()


def _faces_changed(
    strict: TopoDS_Shape, strict_check: BRepCheck_Analyzer, repaired: TopoDS_Shape, repaired_check: BRepCheck_Analyzer
) -> list[int]:
    """Ids of the faces the repairs changed; empty when the two reads cannot be matched face by face."""
    before, after = shape_map(strict, TopAbs_FACE), shape_map(repaired, TopAbs_FACE)
    if before.Extent() != after.Extent():
        return []
    changed = []
    for i in range(1, before.Extent() + 1):
        a, b = _signed_area(before.FindKey(i)), _signed_area(after.FindKey(i))
        moved = abs(a - b) > REPAIR_AREA_REL_TOL * max(abs(a), abs(b))
        if moved or (not strict_check.IsValid(before.FindKey(i)) and repaired_check.IsValid(after.FindKey(i))):
            changed.append(i)
    return changed


def _outlines_kept(strict: TopoDS_Shape, repaired: TopoDS_Shape) -> bool:
    """True when both reads hold the same bodies, shells and faces and every face kept the length of its outline."""
    for kind in (TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE):
        if shape_map(strict, kind).Extent() != shape_map(repaired, kind).Extent():
            return False
    before, after = shape_map(strict, TopAbs_FACE), shape_map(repaired, TopAbs_FACE)
    for i in range(1, before.Extent() + 1):
        a, b = _outline_length(before.FindKey(i)), _outline_length(after.FindKey(i))
        if abs(a - b) > OUTLINE_LENGTH_REL_TOL * max(a, b):
            return False
    return True


def outline_edges(face: TopoDS_Shape) -> list[TopoDS_Shape]:
    """The edges that bound a face: those it uses once, so neither a seam (used twice) nor the point at a pole."""
    uses: dict[int, int] = {}
    edges = ShapeMap()
    explorer = TopExp_Explorer(face, TopAbs_EDGE)
    while explorer.More():
        edge = explorer.Current()
        if not BRep_Tool.Degenerated_s(TopoDS.Edge(edge)):
            index = edges.Add(edge)
            uses[index] = uses.get(index, 0) + 1
        explorer.Next()
    return [edges.FindKey(i) for i, n in uses.items() if n == 1]


def _outline_length(face: TopoDS_Shape) -> float:
    total = 0.0
    for edge in outline_edges(face):
        props = GProp_GProps()
        BRepGProp.LinearProperties_s(edge, props)
        total += props.Mass()
    return total


# ----------------------------------------------------------------------------- ids
def shape_map(shape: TopoDS_Shape, kind: TopAbs_ShapeEnum) -> ShapeMap:
    """Sub-shapes of one kind in the order that defines their 1-based ids."""
    m = ShapeMap()
    if not shape.IsNull():
        TopExp.MapShapes_s(shape, kind, m)
    return m


# ----------------------------------------------------------------------------- reading
def _read(path: Path, mode: _ReadMode) -> StepData:
    if not path.is_file():
        raise NotFoundError(f"no STEP file at {path}", hint="check the path")
    if path.suffix.lower() in IGES_SUFFIXES:
        raise NotSupportedError(
            f"{path.name} is an IGES file, and only STEP files can be imported",
            code="iges_not_supported",
            hint="export the part as STEP (AP242 or AP214): it also keeps the solid bodies, which IGES files often hold as loose surfaces",
        )
    started = time.perf_counter()
    messages: list[ReaderMessage] = []
    codepage = None if _is_utf8(path) else ASSUMED_CODEPAGE
    if codepage:
        messages.append(
            ReaderMessage("names", "warning", f"the file's text is not UTF-8, as STEP asks for; it was read as {codepage}, so letters outside ASCII can be wrong")
        )
    with OCCT_STATIC_LOCK:  # Interface_Static values are process-wide
        STEPCAFControl_Controller.Init_s()
        old_names = Interface_Static.IVal_s("read.stepcaf.subshapes.name")
        Interface_Static.SetIVal_s("read.stepcaf.subshapes.name", 1)
        old_codepage = Interface_Static.CVal_s("read.step.codepage")
        try:
            if codepage and not Interface_Static.SetCVal_s("read.step.codepage", codepage):
                raise GeometryError(f"OpenCascade does not know the code page {codepage}", code="step_unreadable", hint="re-export the file from CAD")
            reader = STEPCAFControl_Reader()
            reader.SetNameMode(True)
            reader.SetColorMode(False)
            reader.SetLayerMode(False)
            reader.SetGDTMode(False)
            reader.SetMatMode(False)
            status = reader.ReadFile(str(path))
            messages += _check_messages(reader.ChangeReader().WS().ModelCheckList(), "load")
            if status != IFSelect_RetDone:
                detail = "; ".join(m.text for m in messages if m.level == "fail")[:500]
                raise GeometryError(
                    f"{path.name} could not be read as a STEP file ({status.name})" + (f": {detail}" if detail else ""),
                    code="step_unreadable",
                    hint="re-export the file from CAD",
                    details={"status": status.name},
                )
            scale, uncertainty, solid_names, unit_messages = _scan_entities(reader)
            messages += unit_messages
            declared = scale is not None
            if scale is None:
                scale = ASSUMED_UNIT_SCALE_TO_M
            if mode != "default":
                # The reader keeps its fix settings on the transfer actor, which exists only after
                # ReadFile; set before that they are silently lost.
                reader.SetShapeFixParameters(_fix_parameters(_REPAIR_SETS[mode]))
            doc = _new_document()
            # Keep the file's own length unit: with the document unit equal to the file unit nothing is scaled.
            XCAFDoc_DocumentTool.SetLengthUnit_s(doc, scale, UnitsMethods_LengthUnit.UnitsMethods_LengthUnit_Meter)
            transferred = reader.Transfer(doc)
            transient = reader.ChangeReader().WS().TransferReader().TransientProcess()
            messages += _check_messages(transient.CheckList(False), "transfer")
        finally:
            Interface_Static.SetIVal_s("read.stepcaf.subshapes.name", old_names)
            Interface_Static.SetCVal_s("read.step.codepage", old_codepage)

    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    shape = tool.GetOneShape()
    if not transferred or shape.IsNull():
        raise GeometryError(
            f"{path.name} holds no geometry that could be translated",
            code="step_empty",
            hint="export solid bodies (not only sketches, meshes or annotations)",
            details={"messages": [str(m) for m in messages][:20]},
        )
    face_names, body_names = _collect_names(tool, shape, solid_names)
    return StepData(
        path=path,
        shape=shape,
        length_unit=unit_label(scale),
        unit_scale_to_m=scale,
        face_names=face_names,
        body_names=body_names,
        messages=messages,
        healed_on_read=mode == "default",
        repairs=mode,
        assumed_codepage=codepage,
        schema=_file_schema(path),
        uncertainty=uncertainty,
        unit_declared=declared,
        read_seconds=time.perf_counter() - started,
    )


def _new_document() -> TDocStd_Document:
    doc = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    XCAFApp_Application.GetApplication_s().InitDocument(doc)
    return doc


def _fix_parameters(switched_on: tuple[str, ...]) -> _StringMap:
    """The reader's fix settings with every switch off except those named."""
    params = _StringMap()
    for name in _FIX_SWITCHES:
        value = "1" if name in switched_on else "0"
        params.Bind(TCollection_AsciiString(f"FixShape.{name}"), TCollection_AsciiString(value))
    return params


def _check_messages(iterator, stage: Literal["load", "transfer"]) -> list[ReaderMessage]:
    """Flatten an OpenCascade check list into messages, deduplicated and in a stable order."""
    seen: dict[tuple[str, str], int] = {}
    iterator.Start()
    while iterator.More():
        check = iterator.Value()
        number = iterator.Number()
        where = f" (entity #{number})" if number > 0 else ""
        for i in range(1, check.NbFails() + 1):
            seen.setdefault(("fail", check.CFail(i) + where), len(seen))
        for i in range(1, check.NbWarnings() + 1):
            seen.setdefault(("warning", check.CWarning(i) + where), len(seen))
        iterator.Next()
    return [ReaderMessage(stage, level, text) for (level, text) in seen]  # type: ignore[arg-type]


def _scan_entities(reader: STEPCAFControl_Reader) -> tuple[float | None, float | None, list[str], list[ReaderMessage]]:
    """One pass over the file's entities: length unit in metres, length uncertainty, names of solid entities.

    The unit factor is computed from the unit entities (SI prefix or conversion factor), not from the
    unit's name, so "INCH", "inch" and a custom conversion-based unit all come out right. The names
    are those written on ``MANIFOLD_SOLID_BREP`` (and faceted B-rep) entities, in file order.
    """
    model = reader.ChangeReader().StepModel()
    found: dict[float, float | None] = {}  # scale -> uncertainty, in file order
    solid_names: list[str] = []
    for i in range(1, model.NbEntities() + 1):
        entity = model.Value(i)
        if isinstance(entity, (StepShape_ManifoldSolidBrep, StepShape_FacetedBrep)):
            name = entity.Name()
            solid_names.append(name.ToCString().strip() if name is not None else "")
            continue
        get_units = getattr(entity, "GlobalUnitAssignedContext", None)
        if get_units is None:
            continue
        context = STEPConstruct_UnitContext()
        context.ComputeFactors(get_units(), StepData_Factors())
        if not context.LengthDone():
            continue
        scale = _snap_unit(context.LengthFactor() * 1e-3)  # the factor is relative to millimetres
        uncertainty = None
        get_uncertainty = getattr(entity, "GlobalUncertaintyAssignedContext", None)
        if get_uncertainty is not None:
            context.ComputeTolerance(get_uncertainty())
            if context.HasUncertainty():
                uncertainty = context.Uncertainty()
        if scale not in found or (found[scale] is None and uncertainty is not None):
            found[scale] = uncertainty
    messages: list[ReaderMessage] = []
    if not found:
        messages.append(ReaderMessage("units", "warning", "the file declares no length unit; millimetres were assumed"))
        return None, None, solid_names, messages
    scale = next(iter(found))
    if len(found) > 1:
        others = ", ".join(unit_label(s) for s in list(found)[1:])
        messages.append(
            ReaderMessage("units", "warning", f"the file mixes length units ({unit_label(scale)} and {others}); everything was converted to {unit_label(scale)}")
        )
    return scale, found[scale], solid_names, messages


def _snap_unit(scale: float) -> float:
    for known in UNIT_LABELS:
        if abs(scale - known) <= UNIT_MATCH_REL_TOL * known:
            return known
    return scale


def unit_label(scale_to_m: float) -> str:
    """A short name for a length unit given its size in metres, e.g. 0.0254 -> "inch"."""
    snapped = _snap_unit(scale_to_m)
    return UNIT_LABELS.get(snapped, f"{scale_to_m:g} m")


_SCHEMA = re.compile(rb"FILE_SCHEMA\s*\(\s*\(\s*'([^']*)'", re.IGNORECASE)


def _file_schema(path: Path) -> str | None:
    with open(path, "rb") as f:
        head = f.read(8192)
    match = _SCHEMA.search(head)
    return match.group(1).decode("ascii", "replace").strip() if match else None


def _is_utf8(path: Path) -> bool:
    """Whether every byte of a file is UTF-8 text (plain ASCII is). Older exporters write names in the code page of their machine."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        with open(path, "rb") as f:
            while block := f.read(1 << 20):
                decoder.decode(block)
            decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return False
    return True


# ----------------------------------------------------------------------------- names
def _label_name(label: TDF_Label) -> str | None:
    attribute = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attribute):
        text = attribute.Get().ToExtString().strip()
        return text or None
    return None


def _collect_names(tool: XCAFDoc_ShapeTool, shape: TopoDS_Shape, solid_entity_names: list[str]) -> tuple[dict[int, str], dict[int, str]]:
    """Names of faces and solids by id, from the XCAF tree the reader built.

    A solid takes its own name when the file names it (``MANIFOLD_SOLID_BREP('name')``), otherwise the
    name of the product it belongs to. Faces only ever take their own name.

    The reader drops the solid's own name when a product holds exactly one solid (it makes no
    sub-label for it). For a file with one solid entity and one solid that name is put back here;
    in an assembly of single-solid products the product name is used instead.
    """
    faces, solids = shape_map(shape, TopAbs_FACE), shape_map(shape, TopAbs_SOLID)
    face_names: dict[int, str] = {}
    own_body_names: dict[int, str] = {}
    product_body_names: dict[int, str] = {}

    def visit(label: TDF_Label, location: TopLoc_Location, instance_name: str | None, depth: int) -> None:
        if depth > 64:
            return
        if XCAFDoc_ShapeTool.IsReference_s(label):
            referred = TDF_Label()
            if XCAFDoc_ShapeTool.GetReferredShape_s(label, referred):
                placed = location.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(label))
                visit(referred, placed, _label_name(label) or instance_name, depth + 1)
            return
        if XCAFDoc_ShapeTool.IsAssembly_s(label):
            components = Sequence_TDF_Label()
            XCAFDoc_ShapeTool.GetComponents_s(label, components, False)
            for i in range(1, components.Length() + 1):
                visit(components.Value(i), location, None, depth + 1)
            return
        product_name = _label_name(label) or instance_name
        part = XCAFDoc_ShapeTool.GetShape_s(label)
        if part.IsNull():
            return
        part = part.Moved(location)
        if product_name:
            explorer = TopExp_Explorer(part, TopAbs_SOLID)
            while explorer.More():
                index = solids.FindIndex(explorer.Current())
                if index:
                    product_body_names.setdefault(index, product_name)
                explorer.Next()
        subs = Sequence_TDF_Label()
        XCAFDoc_ShapeTool.GetSubShapes_s(label, subs)
        for i in range(1, subs.Length() + 1):
            name = _label_name(subs.Value(i))
            sub = XCAFDoc_ShapeTool.GetShape_s(subs.Value(i))
            if not name or sub.IsNull():
                continue
            sub = sub.Moved(location)
            if sub.ShapeType() == TopAbs_FACE:
                index = faces.FindIndex(sub)
                if index:
                    face_names.setdefault(index, name)
            elif sub.ShapeType() == TopAbs_SOLID:
                index = solids.FindIndex(sub)
                if index:
                    own_body_names.setdefault(index, name)

    free = Sequence_TDF_Label()
    tool.GetFreeShapes(free)
    for i in range(1, free.Length() + 1):
        visit(free.Value(i), TopLoc_Location(), None, 0)
    if solids.Extent() == 1 and len(solid_entity_names) == 1 and solid_entity_names[0]:
        own_body_names.setdefault(1, solid_entity_names[0])
    body_names = {**product_body_names, **own_body_names}
    return dict(sorted(face_names.items())), dict(sorted(body_names.items()))
