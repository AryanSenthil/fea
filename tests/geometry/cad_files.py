"""Take a CAD file through the whole import gate, and write the hardest STEP files that can be made without a CAD system.

This file holds helpers only (no tests); ``test_cad_files.py`` uses them on the files written here and on the files of a
folder of real exports. ``run_file`` goes through the stages read, heal, names, check and mesh and says for each what
came out, so that one run shows everything that is wrong with a file and not only the first thing.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import test_importer_parts as parts
from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert, BRepBuilderAPI_Transform
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeTorus
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.Interface import Interface_Static
from OCP.STEPCAFControl import STEPCAFControl_Controller, STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool

from fea.core.config import OCCT_STATIC_LOCK
from fea.core.errors import FeaError, SelectionError
from fea.core.geometry import FacesByName, GeometryModel
from fea.core.study import MeshRecipe
from fea.core.workspace import Workspace
from fea.geometry import importer, select, store

CAD_SUFFIXES = (".step", ".stp", ".igs", ".iges")
STAGES = ("read", "heal", "names", "check", "mesh")
#: A coarse mesh of curved elements must hold the volume of the part to this fraction.
MESH_VOLUME_REL_TOL = 0.01
#: A volume or a name list given in the file beside a real export: relative agreement of the volume.
EXPECTED_VOLUME_REL_TOL = 1e-3
EXPECTED_KEYS = {"bodies", "faces", "volume_m3", "face_names", "may_simulate"}
MESH_TIME_LIMIT_S = 600.0


# --------------------------------------------------------------------------- the gate, stage by stage
@dataclass
class Report:
    """What each stage of the import gate said about one file. ``stages``: name -> (passed, text)."""

    path: Path
    stages: dict[str, tuple[bool, str]] = field(default_factory=dict)
    model: GeometryModel | None = None

    @property
    def passed(self) -> bool:
        return set(self.stages) == set(STAGES) and all(ok for ok, _ in self.stages.values())

    def text(self) -> str:
        lines = [f"{self.path.name}: {'passed' if self.passed else 'NOT passed'}"]
        for name in STAGES:
            ok, said = self.stages.get(name, (False, "not reached"))
            lines.append(f"  {name:<6} {'ok' if ok else 'FAIL' if name in self.stages else '-':<5} {said}")
        return "\n".join(lines)


def expected_of(path: Path) -> dict[str, Any]:
    """What is known about a file: ``part.json`` beside ``part.step``, with any of ``EXPECTED_KEYS``. Empty without one."""
    beside = path.with_suffix(".json")
    if not beside.is_file():
        return {}
    known = json.loads(beside.read_text(encoding="utf-8-sig"))
    wrong = set(known) - EXPECTED_KEYS
    assert not wrong, f"{beside.name} has unknown entries {sorted(wrong)}; known are {sorted(EXPECTED_KEYS)}"
    return known


def run_file(path: Path, workspace: Workspace, expected: dict[str, Any] | None = None) -> Report:
    """Read, heal, name, check and coarsely mesh one file. An engine error ends the run and is that stage's text."""
    expected = expected or {}
    report = Report(path)
    stage = "read"
    try:
        raw = importer.read_step(path)
        report.stages["read"] = _read_stage(raw)
        stage = "heal"
        model = store.import_step(path, workspace, heal="report", expect_bodies=expected.get("bodies"))
        note = next((c for c in model.gate.checks if c.code == "healing" and c.details and c.details.get("would_pass")), None)
        if not model.gate.passed and note is not None and "approval" not in note.message:  # what a user may do without asking
            model = store.import_step(path, workspace, heal="apply", expect_bodies=expected.get("bodies"))
        report.model = model
        log = json.loads((workspace.geometry_dir(model.id) / store.IMPORT_LOG_NAME).read_text(encoding="utf-8"))
        report.stages["heal"] = _heal_stage(model, log)
        stage = "names"
        report.stages["names"] = _names_stage(raw, model, expected)
        stage = "check"
        report.stages["check"] = _check_stage(model, expected)
        stage = "mesh"
        if model.gate.passed:
            report.stages["mesh"] = _mesh_stage(model)
        elif expected.get("may_simulate") is False:
            report.stages["mesh"] = (True, "not meshed: the file is known to be broken")
    except FeaError as exc:
        report.stages[stage] = (False, f"{exc.code}: {exc.message}" + (f" ({exc.hint})" if exc.hint else ""))
    return report


def _read_stage(raw: importer.StepData) -> tuple[bool, str]:
    said = "; ".join(m.text for m in raw.messages if m.level != "info")[:400]
    return not raw.fails, f"unit {raw.length_unit}, schema {raw.schema}, {raw.read_seconds:.1f} s, reader fixes: {raw.repairs}" + (f"; {said}" if said else "")


def _heal_stage(model: GeometryModel, log: dict[str, Any]) -> tuple[bool, str]:
    """Nothing may be changed without a record: what the reader and the repair did must be what the model lists."""
    made = [h for h in model.healing if h.applied]
    touched = sorted(log["reader"]["repaired_faces"])
    recorded = sorted(i for h in made if h.operation.startswith("reader_") for i in h.where)
    repaired = [h for h in made if not h.operation.startswith("reader_")]
    silent = touched != recorded or log["healing"]["applied"] != bool(repaired)
    text = "; ".join(f"{h.operation}{'' if h.applied else ' (not applied)'} on {len(h.where)} face(s)" for h in model.healing) or "nothing changed"
    return not silent, ("CHANGED WITHOUT A RECORD: " if silent else "") + text


def _names_stage(raw: importer.StepData, model: GeometryModel, expected: dict[str, Any]) -> tuple[bool, str]:
    """Every name of the file is on a face, can be selected (or is refused as ambiguous), and has a rule that agrees with it."""
    want, got = set(raw.face_names.values()), {f.name for f in model.faces if f.name}
    told = next((set(c.details["names"]) for c in model.gate.checks if c.code == select.NAMES_CHANGED_CODE), set())
    problems = [f"lost without a word {sorted(want - got - told)}"] if want - got - told else []
    missing = set(expected.get("face_names", ())) - got
    if missing:
        problems.append(f"expected and not in the file {sorted(missing)}")
    agreed = ambiguous = 0
    for name in sorted(got - told):
        try:
            ids = select.resolve_faces(model, FacesByName(names=[name]))
        except SelectionError as exc:
            if "ambiguous" not in exc.message:
                problems.append(exc.message)
            ambiguous += 1
            continue
        rules = [r for r in select.suggest_selectors(model, ids[0], include_name=False) if r.by != "id"] if len(ids) == 1 else []
        if rules:
            check = select.cross_check(model, FacesByName(names=[name]), rules[0])
            agreed += check.status == "pass"
            if check.status != "pass":
                problems.append(check.message)
    text = f"{len(got)} face name(s), {agreed} held against a rule, {ambiguous} on more than one body"
    return not problems, text + "".join(f"; {p}" for p in problems)


def _check_stage(model: GeometryModel, expected: dict[str, Any]) -> tuple[bool, str]:
    problems = []
    may = expected.get("may_simulate", True)
    if model.gate.passed != may:
        problems += [f"{c.code}: {c.message}" for c in model.gate.checks if c.severity == "fail" and not c.passed] or ["passed, and the file is known to be broken"]
    if "faces" in expected and len(model.faces) != expected["faces"]:
        problems.append(f"{len(model.faces)} faces, expected {expected['faces']}")
    volume = settled_volume(model)
    if "volume_m3" in expected and abs(volume - expected["volume_m3"]) > EXPECTED_VOLUME_REL_TOL * abs(expected["volume_m3"]):
        problems.append(f"volume {volume:.6g} m^3, expected {expected['volume_m3']:.6g}")
    warned = [c.code for c in model.gate.checks if c.severity == "warn" and not c.passed]
    text = f"{len(model.bodies)} bodies, {len(model.faces)} faces, {volume:.6g} m^3; warnings: {', '.join(warned) or 'none'}"
    return not problems, text + "".join(f"; {p[:300]}" for p in problems)


def _mesh_stage(model: GeometryModel) -> tuple[bool, str]:
    from fea.mesh.generate import generate_mesh, surface_measures

    mesh = generate_mesh(model, MeshRecipe(fidelity="quick"), timeout=MESH_TIME_LIMIT_S)
    mesh.validate()
    _, volumes = surface_measures(mesh)
    off = abs(sum(volumes.values()) / settled_volume(model) - 1.0)
    unmeshed = sorted({f.id for f in model.faces} - set(mesh.face_ids().tolist()))
    text = f"{mesh.n_tets} elements, volume off by {off:.1e}" + (f", no triangles on faces {unmeshed[:10]}" if unmeshed else "")
    return off <= MESH_VOLUME_REL_TOL and not unmeshed, text


def settled_volume(model: GeometryModel) -> float:
    """Volume of the part, with the settled figures of ``settled_measures`` where the import states them."""
    details = next((c.details for c in model.gate.checks if c.code == store.SETTLED_MEASURES_CODE), None)
    return sum(details["volumes_m3"].values()) if details else sum(b.volume for b in model.bodies)


# --------------------------------------------------------------------------- files as real exporters write them
def nurbs(shape):
    """The same part with every surface and curve written as a B-spline, as some exporters do."""
    return BRepBuilderAPI_NurbsConvert(shape, True).Shape()


def placed(dx=0.0, dy=0.0, dz=0.0, angle=0.0, axis=(0.0, 0.0, 1.0)) -> gp_Trsf:
    turn, move = gp_Trsf(), gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(*axis)), angle)
    move.SetTranslation(gp_Vec(dx, dy, dz))
    return move.Multiplied(turn)


def moved(shape, where: gp_Trsf):
    return BRepBuilderAPI_Transform(shape, where, True).Shape()


def write_assembly(path: Path, products: list[tuple[str, Any, dict[int, str], list[gp_Trsf]]], *, unit: str = "MM", schema: str = "AP214IS") -> Path:
    """An assembly whose products are written once and placed several times: ``(name, shape, face names, placements)``."""
    doc = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    XCAFApp_Application.GetApplication_s().InitDocument(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def call(label, name: str) -> None:
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(name, True))

    root = tool.NewShape()
    call(root, "assembly")
    for name, shape, face_names, places in products:
        label = tool.AddShape(shape, False)
        call(label, name)
        faces = parts.shape_map(shape)
        for index, face_name in face_names.items():
            call(tool.AddSubShape(label, faces.FindKey(index)), face_name)
        for k, where in enumerate(places, start=1):
            call(tool.AddComponent(root, label, TopLoc_Location(where)), f"{name}:{k}")
    tool.UpdateAssemblies()
    with OCCT_STATIC_LOCK:
        STEPCAFControl_Controller.Init_s()
        keys = ("write.step.unit", "write.step.schema")
        old = [Interface_Static.CVal_s(k) for k in keys]
        old_names = Interface_Static.IVal_s("write.stepcaf.subshapes.name")
        try:
            assert Interface_Static.SetCVal_s(keys[0], unit) and Interface_Static.SetCVal_s(keys[1], schema)
            Interface_Static.SetIVal_s("write.stepcaf.subshapes.name", 1)
            writer = STEPCAFControl_Writer()
            writer.SetNameMode(True)
            assert writer.Transfer(doc, STEPControl_AsIs)
            writer.Write(str(path))
        finally:
            for key, value in zip(keys, old, strict=True):
                Interface_Static.SetCVal_s(key, value)
            Interface_Static.SetIVal_s("write.stepcaf.subshapes.name", old_names)
    assert path.stat().st_size > 0
    return path


def with_face_name(path: Path, out: Path, old: str, new: bytes) -> Path:
    """Replace a face name byte for byte: exporters differ in how they write letters outside ASCII."""
    data = path.read_bytes()
    assert data.count(b"'" + old.encode() + b"'") == 1
    out.write_bytes(data.replace(b"'" + old.encode() + b"'", b"'" + new + b"'"))
    return out


def with_rounded_points(path: Path, out: Path, decimals: int) -> Path:
    """Write every point with few decimals, so that corners no longer lie exactly on their edges and surfaces."""

    def short(m: re.Match) -> str:
        return m.group(1) + ",".join(f"{float(x):.{decimals}f}" for x in m.group(2).split(",")) + ")"

    text, n = re.subn(r"(CARTESIAN_POINT\s*\('[^']*',\s*\()([^)]*)\)", short, path.read_text(encoding="utf-8"))
    assert n > 10
    out.write_text(text, encoding="utf-8")
    return out


PLATE_VOLUME_M3 = (100.0 * 50.0 - math.pi * 8.0**2) * 10.0 * 1e-9
UMLAUT = "Fl\u00e4che \u00d810"
KANJI = "\u5727\u529b\u9762"


def _plate(folder: Path, stem: str, **kw) -> Path:
    return parts.write_step(parts.plate_with_hole(), folder / f"{stem}.step", face_names={1: "press"}, **kw)


def hard_files(folder: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    """Name -> (file, what must come out)."""
    folder.mkdir(parents=True, exist_ok=True)
    plate = {"bodies": 1, "faces": 7, "volume_m3": PLATE_VOLUME_M3}
    out: dict[str, tuple[Path, dict[str, Any]]] = {}
    for unit in ("INCH", "M", "CM", "FT"):
        out[f"unit_{unit.lower()}"] = (_plate(folder, f"unit_{unit}", unit=unit), {**plate, "face_names": ["press"]})

    base = _plate(folder, "base")
    for key, name, written in (
        ("name_utf8", UMLAUT, UMLAUT.encode("utf-8")),
        ("name_step_codes", UMLAUT, rb"Fl\X2\00E4\X0\che \X2\00D8\X0\10"),  # what the STEP standard asks for
        ("name_step_letters", UMLAUT, rb"Fl\S\dche \S\X10"),  # ISO 8859-1 letters the older way
        ("name_kanji", KANJI, KANJI.encode("utf-8")),
        ("name_ansi", UMLAUT, UMLAUT.encode("cp1252")),  # not allowed, and still written
        ("name_quote", "it's", b"it''s"),
    ):
        out[key] = (with_face_name(base, folder / f"{key}.step", "press", written), {**plate, "face_names": [name]})
    unusual = folder / f"Teil_{KANJI} (1).STP"
    unusual.write_bytes(base.read_bytes())
    out["file_name"] = (unusual, plate)

    block, small = parts.box(40, 20, 10), parts.plate_with_hole(60, 60, 8, 6)
    small_volume = (60.0 * 60.0 - math.pi * 36.0) * 8.0
    places = [placed(), placed(100, 0, 0, math.pi / 2), placed(0, 100, 0, 0.7, (1, 1, 0))]
    out["assembly"] = (
        write_assembly(folder / "assembly.step", [("Halter", block, {1: UMLAUT}, places), ("Platte", small, {1: "seat"}, [placed(0, 0, -50)])], unit="INCH"),
        {"bodies": 4, "faces": 25, "volume_m3": (3 * 8000.0 + small_volume) * 1e-9, "face_names": [UMLAUT, "seat"]},
    )
    shaft, ball = parts.stepped_shaft_volume() * 1e-9, parts.sphere_volume(20.0) * 1e-9
    torus = 2.0 * math.pi**2 * 30.0 * 8.0**2 * 1e-9
    for key, shape, faces, volume in (
        ("splines_shaft", nurbs(parts.stepped_shaft()), 6, shaft),
        ("splines_plate", nurbs(parts.plate_with_hole()), 7, PLATE_VOLUME_M3),
        ("splines_ball", nurbs(BRepPrimAPI_MakeSphere(20.0).Shape()), 1, ball),
        ("splines_torus", nurbs(BRepPrimAPI_MakeTorus(30.0, 8.0).Shape()), 1, torus),
        ("seam_ball", BRepPrimAPI_MakeSphere(20.0).Shape(), 1, ball),
        ("seam_torus", BRepPrimAPI_MakeTorus(30.0, 8.0).Shape(), 1, torus),
        ("seam_cone", BRepPrimAPI_MakeCone(20.0, 0.0, 30.0).Shape(), 2, math.pi * 400.0 * 10.0 * 1e-9),
    ):
        out[key] = (parts.write_step(shape, folder / f"{key}.step"), {"bodies": 1, "faces": faces, "volume_m3": volume})

    turned = parts.write_step(moved(parts.plate_with_hole(), placed(3.3, 4.7, 1.9, 0.7, (1, 2, 3))), folder / "turned.step", face_names={1: "press"})
    for decimals in (5, 4, 3, 2):  # at 2 the edges move by some 9 um, more than the reader may settle without the owner
        loose = with_rounded_points(turned, folder / f"rounded_{decimals}_points.step", decimals)
        out[f"rounded_{decimals}"] = (parts.set_step_uncertainty(loose, folder / f"rounded_{decimals}.step", 10.0**-decimals), {**plate, "face_names": ["press"], "may_simulate": decimals > 2})
    return out
