"""Render commands: pictures of a stored result, with the facts needed to describe them unseen.

Pictures go to ``results/<result id>/renders/``. The file name comes from the arguments, so asking for the
same picture again replaces the file instead of adding one. A small ``.json`` file beside each picture of a field says
which field it shows and what its colours span, so that the picture of another run can be compared with it. In the engine service the short commands draw in the render
helper process, so VTK never loads there; a job, ``LocalEngine`` and a script draw where they run (``fea.viz.helper``).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator

from fea.commands._resultio import (
    BODIES_DOC,
    FIELD_DOC,
    MODE_KINDS,
    BodyIds,
    Direction,
    FaceIds,
    NamedField,
    OpenResult,
    Point,
    ResultArgs,
    StepArgs,
    StepRef,
    int_ranges,
    js,
    listed,
    open_result,
    run_line,
    runs_of_study,
    spread,
    step_text,
    value_text,
)
from fea.core.errors import InputError
from fea.core.workspace import content_id
from fea.engine.registry import Context, ImageOutput, command
from fea.viz.helper import run_picture

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants (the owner may change them)
#: Default picture size; the renderer accepts 64 to 4096 pixels a side.
PICTURE_SIZE = (1280, 960)
MIN_PIXELS, MAX_PIXELS = 64, 4096
#: Animations are smaller: a GIF above 3 MB is not shown to an MCP client.
ANIMATION_SIZE = (800, 600)
ANIMATION_FRAMES = 12
#: Most mode shapes animated by one job; also the most pictures an MCP reply carries (``fea.interfaces.mcp``).
MAX_ANIMATED_MODES = 6
#: An animation over time or load steps: frames unless asked for otherwise, most frames, most pixels a side (the limits of
#: ``fea.viz.render``) and how long a frame stands (ms).
STEP_FRAMES = 24
MAX_STEP_FRAMES = 60
MAX_STEP_FRAME_PIXELS = 1600
STEP_FRAME_MS = 200
#: Step kinds that follow each other, so that they can be played: the times of an event and the load steps of a nonlinear run.
SEQUENCE_KINDS = ("time", "increment")
#: Stored times that differ by more than this fraction in their spacing are called unevenly spaced.
UNEVEN_SPACING = 0.01
#: An answer carries its pictures as text, a third larger than the files, and a default MCP client takes 1 MB in one piece.
#: When the animations of one answer are larger than this together (bytes), each mode shows its first frame and the GIFs are
#: named by their paths.
INLINE_ANIMATION_BYTES = 700_000
#: A view shows a cut face when the face is turned towards the camera by at least this (the cosine of the angle between the
#: direction to the camera and the direction the cut face looks in: 0.2 is about 12 degrees from edge-on).
CUT_FACING = 0.2

#: Equal colour steps unless asked for otherwise, and the most (the limits of ``fea.viz.style``).
DEFAULT_BANDS, MAX_BANDS = 10, 64
#: The colour map that a safety factor gets by itself.
SAFETY_MAP = "safety_factor"

#: Two colour ranges are the same when their ends differ by less than this fraction of what they span.
SAME_RANGE = 1e-4

#: Frames left by a killed job are removed by the next one when their process is gone, or after this time (s).
FRAMES_ABANDONED_S = 6 * 3600.0

RENDERS_DIR = "renders"

View = Literal["iso", "iso_back", "front", "back", "right", "left", "top", "bottom"]
Clip = Literal["x", "-x", "y", "-y", "z", "-z"]
ColorMap = Literal["viridis", "cividis", "coolwarm", "turbo"]
FieldColorMap = Literal["viridis", "cividis", "coolwarm", "turbo", "safety_factor"]
ElementColours = Literal["smoothed", "flat"]
Bands = Annotated[int, Field(ge=2, le=MAX_BANDS)] | Literal["continuous"]

VIEW_DOC = ("Where the camera stands: iso (+x, -y, +z), iso_back (-x, +y, +z), front (-y), back (+y), right (+x), "
            "left (-x), top (+z) or bottom (-z).")
COLORMAP_DOC = ("Colours of the values: viridis (dark to light), cividis (the same for colour-blind readers), coolwarm (blue to red, grey at "
                "zero) or turbo (rainbow).")
COLORMAP_DEFAULT = " Default: coolwarm for a field with both signs, else viridis."
SAFETY_DOC = (" safety_factor, for safety factors only: red below 1, orange from 1 to 1.5, grey above, on a fixed range of 0 to 3; it takes no "
              "bands and no value_range. Default: safety_factor for a safety factor drawn without bands and value_range, coolwarm for a field with both signs, else viridis.")
BANDS_DOC = f"Number of equal colour steps, 2 to {MAX_BANDS}, or 'continuous' for a smooth scale. Default: {DEFAULT_BANDS}."
SCALE_DOC = ("Factor on the drawn displacement. 'auto' makes the largest one about 10 % of the model size, never below true scale "
             "except for a mode shape, which has none; 1 is true scale; 0 draws the undeformed shape. The answer states the factor.")

ELEMENT_DOC = ("For a field stored per element, such as stress_error: 'smoothed' averages it at the nodes, which flattens its peaks; 'flat' gives each "
               "element one colour, its own value. A field per node takes only 'smoothed'.")


# ------------------------------------------------------------------------------------ shared inputs


class CameraSpec(BaseModel):
    """A parallel-projection camera. Pass one from an earlier answer to get exactly the same framing."""

    view: str = "custom"
    position: Direction = Field(description="Camera position, m.")
    focal_point: Direction = Field(description="Point it looks at, m.")
    view_up: Direction = Field(description="Direction that is up in the picture.")
    parallel_scale: float = Field(gt=0, description="Half the height of the view, m.")


class SizeArgs(StepArgs):
    width: int = Field(PICTURE_SIZE[0], ge=MIN_PIXELS, le=MAX_PIXELS, description="Pixels.")
    height: int = Field(PICTURE_SIZE[1], ge=MIN_PIXELS, le=MAX_PIXELS, description="Pixels.")
    title: str | None = Field(None, max_length=200, description="Heading written in the picture. Default: study name and step.")
    value_range: tuple[float, float] | None = Field(None, description=(
        "Fixed colour range (low, high) in the field's SI unit, to compare pictures. Default: the range of the field on the shown part."))
    faces: FaceIds | None = Field(None, description="Draw only these CAD face ids. Default: the whole outer surface.")
    bodies: BodyIds | None = Field(None, description=BODIES_DOC)
    colormap: ColorMap | None = Field(None, description=COLORMAP_DOC + " Default: viridis.")
    bands: Bands | None = Field(None, description=BANDS_DOC)


def _safety_map_alone(args: Any) -> None:
    """The limits of the safety factor map are what it is for: nothing that would move them is taken with it."""
    if args.colormap != SAFETY_MAP:
        return
    if not args.field.startswith("safety_factor"):
        raise ValueError(f"colormap '{SAFETY_MAP}' is for safety factors only, and field is '{args.field}'")
    if given := [name for name in ("bands", "value_range") if getattr(args, name) is not None]:
        raise ValueError(f"colormap '{SAFETY_MAP}' has fixed limits: leave out {' and '.join(given)}, or name another colour map")


class FieldPictureArgs(SizeArgs):
    field: str = Field(description=FIELD_DOC + " Must be a scalar.")
    colormap: FieldColorMap | None = Field(None, description=COLORMAP_DOC + SAFETY_DOC)
    deformation_scale: float | Literal["auto"] = Field("auto", description=SCALE_DOC)
    clip: Clip | None = Field(None, description=(
        "Cut the part to see inside: 'x' removes the +x half, '-x' the -x half, and so on. The cut face shows the field."))
    clip_origin: Point | None = Field(None, description="Point the cut goes through: numbers in m, or text with units. Default: the middle of the model.")
    clip_normal: Direction | None = Field(None, description="For a slanted cut, in place of 'clip': the side this direction points to is removed.")
    show_edges: bool = Field(False, description="Draw the element edges.")
    element_colours: ElementColours = Field("smoothed", description=ELEMENT_DOC)

    @model_validator(mode="after")
    def _one_cut(self):
        if self.clip is not None and self.clip_normal is not None:
            raise ValueError("give clip or clip_normal, not both")
        if self.clip_origin is not None and self.clip is None and self.clip_normal is None:
            raise ValueError("clip_origin needs clip or clip_normal")
        if self.clip_normal is not None and not any(self.clip_normal):
            raise ValueError("clip_normal must not be zero")
        _safety_map_alone(self)
        return self


# ----------------------------------------------------------------------------------- shared outputs


class ShownExtreme(BaseModel):
    """A maximum or minimum marked in the picture."""

    kind: Literal["max", "min"]
    value: float
    text: str = Field(description="As written in the picture.")
    node: int | None = Field(description="null in a picture with one colour per element.")
    element: int | None = Field(None, description="The element, in such a picture.")
    position: list[float] = Field(description="Undeformed position (x, y, z) in m; for an element the middle of its side in the picture, or of the element.")
    where: str = Field(description=(
        "visible, or why the picture does not show the place: far side (or a face seen edge-on), inside, behind the cut, or cut away."))


class OtherPicture(BaseModel):
    """The latest picture of the same field and step from another run of the same study."""

    result_id: str
    revision: int | None = Field(description="The revision of the study that this run used.")
    path: str
    colour_range: tuple[float, float] = Field(description="What its colours span, SI. Pass it as 'value_range' to draw with exactly its colours.")
    colour_range_text: str
    field_range: tuple[float, float] = Field(description="What its values span, SI.")
    colormap: str = Field(description="Its colour map.")
    bands: int | None = Field(description="Its number of colour steps; null for a smooth scale.")
    same_colours: bool = Field(description="True: a colour means the same value in both pictures. False: do not compare them by colour.")
    range_for_both: tuple[float, float] = Field(description="Covers the values of both runs. Draw both with it as 'value_range' to compare them by colour.")


class PictureOutput(BaseModel):
    """A picture and what it shows."""

    result_id: str
    step: StepRef
    field: str
    label: str
    unit: str = Field(description="SI unit of the numbers below, as in results.fields; '1' is dimensionless.")
    image: ImageOutput
    subtitle: str = Field(description="The line under the title: the revision of the study, its main load and how fine the mesh is (its fidelity, or the element size it was made with).")
    description: str = Field(description="What the picture shows, in words, for a reader who cannot see it.")
    field_range: tuple[float, float] = Field(description="Smallest and largest value on the shown part, SI.")
    field_range_text: str = Field(description="The same in engineering units.")
    colour_range: tuple[float, float] = Field(description="What the colour legend spans, SI.")
    display_unit: str = Field(description="Unit written in the legend, e.g. MPa, or µm/m for a strain.")
    colormap: str = Field(description="The colour map used.")
    bands: int | None = Field(description="Number of equal colour steps; null for a smooth scale.")
    deformation_scale: float | None = Field(description="Factor on the drawn displacement; null when the undeformed shape is drawn.")
    deformation_rule: str = Field(description="How that factor was chosen.")
    views: list[str]
    cameras: list[CameraSpec] = Field(description="Pass one as 'camera' to render.field to get the same framing.")
    extremes: list[ShownExtreme]
    other_run: OtherPicture | None = Field(description=(
        "The same picture of the run before (or of the nearest other run of the study that has one), and how to draw both with the same colours. null without one."))
    notes: list[str]


# --------------------------------------------------------------------------------------- rendering


def _file(res: OpenResult, stem: str, args: BaseModel) -> Path:
    """A path in the result's renders folder that depends only on the command and its arguments."""
    folder = res.ws.result_dir(res.result_id) / RENDERS_DIR
    folder.mkdir(exist_ok=True)
    return folder / f"{_safe(stem)}_{content_id('v', args.model_dump(mode='json'))}.png"


def _title(res: OpenResult, ref: StepRef, title: str | None = None) -> str:
    if title:
        return title
    text = f"{res.study.get('name') or res.result_id}: step {step_text(ref)}"
    found = res.buckling_load(ref.step)
    if found is not None:
        load, critical = found
        if load["value"] is not None:
            text += f", {'critical load' if critical else 'load'} {load['short']}"
        elif len(load["loads"]) > 1:  # no single number; the description has each of them
            text += f" on all {len(load['loads'])} loads together"
    return text + (", no physical amplitude" if ref.kind in MODE_KINDS else "")


def _buckles_at(res: OpenResult, ref: StepRef) -> str:
    """The load of a buckling mode in a sentence; '' for any other step."""
    found = res.buckling_load(ref.step)
    if found is None:
        return ""
    load, critical = found
    return f" {'Critical load' if critical else 'This mode buckles at'}: {load['text']}."


def _safe(stem: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")


def _show_record(res: OpenResult, f: NamedField, info: Any, args: SizeArgs) -> dict[str, Any]:
    """What the file beside a picture says: enough to know whether another picture shows the same thing."""
    return js({"field": f.name, "step": f.ref.step, "step_kind": f.ref.kind, "last_step": f.ref.step == res.n_steps - 1,
               "arrows": info.kind == "vectors", "faces": sorted(args.faces) if args.faces else None,
               "bodies": sorted(args.bodies) if args.bodies else None, "colour_range": list(info.value_range), "field_range": list(info.data_range),
               "colormap": info.colormap, "bands": info.bands, "flat": _is_flat(args)})


def _is_flat(args: Any) -> bool:
    """True when each element gets one colour."""
    return getattr(args, "element_colours", None) == "flat"


def _write_record(path: Path, record: dict[str, Any]) -> None:
    """Write the file beside a picture in one step. The picture stands without it, so a failure is only logged."""
    partial = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        partial.write_text(json.dumps(record, indent=1, allow_nan=False), encoding="utf-8")
        os.replace(partial, path)
    except OSError as exc:  # another thread draws the same picture, or a scanner holds the file
        log.warning("%s was not written, so later pictures are not compared with this one: %s", path.name, exc)
        partial.unlink(missing_ok=True)


def _outward(lo: float, hi: float) -> tuple[float, float]:
    """The range widened to round numbers, about four digits of what it spans."""
    if not hi > lo:
        return lo, hi
    unit = 10.0 ** (math.floor(math.log10(hi - lo)) - 3)
    return float(f"{math.floor(lo / unit) * unit:.12g}"), float(f"{math.ceil(hi / unit) * unit:.12g}")


def _usual_colours(lo: float, hi: float) -> tuple[str, int]:
    """The map and bands of a picture for which nobody chose any, and which is not one of a safety factor."""
    from fea.viz.style import pick_colormap

    return pick_colormap(lo, hi), DEFAULT_BANDS


def _other_run(res: OpenResult, f: NamedField, shown: dict[str, Any]) -> OtherPicture | None:
    """The newest picture of the same field, step and part of the model from another run of the study: the run before this
    one, else an earlier one, else a later one. Mode shapes have no scale of their own to compare."""
    if f.relative:
        return None
    runs = runs_of_study(res.ws, ((res.info.get("summary") or {}).get("run") or {}).get("study_id"))
    at = next((k for k, e in enumerate(runs) if e["result_id"] == res.result_id), len(runs))
    for e in [*reversed(runs[:at]), *runs[at + 1:]]:
        folder = res.ws.result_dir(e["result_id"]) / RENDERS_DIR
        found = [(p.stat().st_mtime_ns, p) for p in folder.glob(f"{_safe(f.name)}_step*.json")] if folder.is_dir() else []
        for _, path in sorted(found, reverse=True):
            image = path.with_suffix(".png")
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
                same = all(old[k] == shown[k] for k in ("field", "step_kind", "arrows", "faces", "bodies")) and old.get("flat", False) == shown["flat"]
                if not same or not (old["step"] == shown["step"] or old["last_step"] and shown["last_step"]) or not image.is_file():
                    continue
                colours, values = tuple(map(float, old["colour_range"])), tuple(map(float, old["field_range"]))
                usual = _usual_colours(*colours)  # what a picture was drawn with before its record named them
                colormap, bands = str(old.get("colormap", usual[0])), old.get("bands", usual[1])
            except (OSError, ValueError, KeyError, TypeError):  # removed meanwhile, or not one of ours
                continue
            lo, hi = shown["colour_range"]
            near = SAME_RANGE * (max(colours[1], hi) - min(colours[0], lo))
            both = _outward(min(values[0], shown["field_range"][0]), max(values[1], shown["field_range"][1]))
            return OtherPicture(result_id=e["result_id"], revision=e["study_revision"], path=str(image), colour_range=colours,
                                colour_range_text=f"{f.text(colours[0])} to {f.text(colours[1])}", field_range=values, colormap=colormap, bands=bands,
                                same_colours=abs(colours[0] - lo) <= near and abs(colours[1] - hi) <= near and (colormap, bands) == (shown["colormap"], shown["bands"]),
                                range_for_both=both)
    return None


def _colours_text(colormap: str, bands: int | None) -> str:
    return f"colour map {colormap} " + (f"in {bands} bands" if bands is not None else "without bands")


def _colour_note(f: NamedField, other: OtherPicture, shown: dict[str, Any]) -> str:
    """How the colours of this picture and of the one from another run compare, and how to make them the same."""
    which = f"the picture of {f.name} from run {other.result_id}" + (f" (revision {other.revision})" if other.revision else "")
    if other.same_colours:
        return f"colours mean the same as in {which}: both span {other.colour_range_text}"

    ours, theirs = (shown["colormap"], shown["bands"]), (other.colormap, other.bands)
    ours_chosen, theirs_chosen = ours != _usual_colours(*shown["colour_range"]), theirs != _usual_colours(*other.colour_range)

    def holds(colours: Any, values: Any) -> bool:
        return colours[0] <= values[0] and values[1] <= colours[1]

    if holds(other.colour_range, shown["field_range"]):
        again, (lo, hi), like = "this one again", other.colour_range, theirs
    elif holds(shown["colour_range"], other.field_range):
        again, (lo, hi), like = "that one again", shown["colour_range"], ours
    else:
        again, (lo, hi), like = "both", other.range_for_both, ours if ours_chosen or not theirs_chosen else theirs
    if SAFETY_MAP in (ours[0], theirs[0]):  # only one of them has it, since its range is fixed: the other one follows
        again = "that one again" if ours[0] == SAFETY_MAP else "this one again"
        how = f"draw {again} with colormap '{SAFETY_MAP}', without bands and value_range"
    else:
        how = f"draw {again} with value_range [{lo:.10g}, {hi:.10g}]"
        if ours_chosen or theirs_chosen:
            how += f", colormap '{like[0]}' and bands {like[1] if like[1] is not None else 'continuous'!r}"
        how += f" ({f.unit})"
    maps = "" if ours == theirs else f" with {_colours_text(*theirs)}, and this one has {_colours_text(*ours)}"
    return (f"do not compare the colours with {which}: that one spans {other.colour_range_text}{maps}{'; this one spans' if maps else ', this one'} "
            f"{f.text(shown['colour_range'][0])} to {f.text(shown['colour_range'][1])}. For the same colours {how}")


def _node_scalar(res: OpenResult, name: str, step: int | None) -> tuple[NamedField, Any, list[str]]:
    """The field, its value at each node, and notes on how it was prepared."""
    f = res.scalar(name, res.pick_step(step), also=("displacement", "reaction_force"))
    import numpy as np

    if f.location == "node":
        bad = np.flatnonzero(~np.isfinite(f.values))
        return f, f.values, _undefined_note(len(bad), f, "they are drawn grey and left out of the range") + res.undefined_heat_note(f, bad)

    mesh = res.mesh
    weight = np.repeat(np.abs(mesh.corner_volumes()), 10)
    nodes = mesh.tets.reshape(-1)
    total = np.bincount(nodes, weights=weight * np.repeat(np.asarray(f.values, dtype=np.float64), 10), minlength=mesh.n_nodes)
    share = np.bincount(nodes, weights=weight, minlength=mesh.n_nodes)
    values = np.divide(total, share, out=np.full(mesh.n_nodes, np.nan), where=share > 0)
    return f, values, [f"{f.name} is stored per element; the picture shows its volume-weighted average at each node, so its peaks "
                       "are smoothed. results.extreme gives the element values, and element_colours 'flat' of render.field, render.views and render.animation draws them."]


def _picture_scalar(res: OpenResult, args: FieldPictureArgs | RenderAnimationArgs, step: int | None) -> tuple[NamedField, Any, list[str], bool]:
    """The field on a step, its values, notes, and whether the values are one per element (a flat colour each) or one per node."""
    if not _is_flat(args):
        return *_node_scalar(res, args.field, step), False
    f = res.scalar(args.field, res.pick_step(step), also=("displacement",))
    if f.location != "element":
        raise InputError(f"'{f.name}' has a value at every node, not one per element", code="not_an_element_field",
                         hint="leave out element_colours; 'flat' is for fields stored per element, which results.fields shows with location 'element'")
    import numpy as np

    bad = int((~np.isfinite(f.values)).sum())
    return f, f.values, [f"{f.name} has no defined value in {bad} of {len(f.values)} elements; they are drawn grey and left out of the range"] if bad else [], True


def _undefined_note(n: int, f: NamedField, treated: str) -> list[str]:
    return [f"{f.name} has no defined value at {n} of {len(f.values)} nodes of the model; {treated}"] if n else []


def _colours(args: Any) -> dict[str, Any]:
    """The colour map and bands for the renderer. A safety factor for which nothing was chosen gets the map with its limits."""
    name = args.colormap
    if name is None and args.field.startswith("safety_factor") and args.bands is None and args.value_range is None:
        name = SAFETY_MAP
    return {"colormap": name, "bands": None if args.bands == "continuous" else args.bands or DEFAULT_BANDS}


def _options(res: OpenResult, args: SizeArgs) -> dict[str, Any]:
    return {"size": (args.width, args.height), "value_range": args.value_range, "subtitle": run_line(res.info), **_colours(args),
            "faces": res.check_faces(args.faces), "bodies": res.check_bodies(args.bodies)}


def _cut(res: OpenResult, args: FieldPictureArgs) -> tuple[dict[str, Any] | None, str]:
    """The clip plane for the renderer, and the cut in words ('' without one)."""
    if args.clip is None and args.clip_normal is None:
        return None, ""
    lo, hi = res.mesh.bbox()
    origin = list(args.clip_origin) if args.clip_origin is not None else js(0.5 * (lo + hi))
    at = f"through ({', '.join(value_text(c, 'm') for c in origin)})"
    if args.clip_normal is not None:
        return {"origin": origin, "normal": args.clip_normal}, f"Cut by a plane {at}; the side towards {args.clip_normal} is removed."
    sign, axis = (-1.0 if args.clip.startswith("-") else 1.0), args.clip.lstrip("-")  # type: ignore[union-attr]
    normal = [sign * (a == axis) for a in "xyz"]
    return {"origin": origin, "normal": normal}, f"Cut by a plane across {axis} {at}; the {'-' if sign < 0 else '+'}{axis} side is removed."


def _facing(direction: Any, normal: Any) -> float:
    """How far a cut face (which looks along ``normal``, into the removed side) is turned towards a camera in ``direction``: 1 straight on, 0 edge-on, negative from behind."""
    d, n = [float(x) for x in direction], [float(x) for x in normal]
    size = math.sqrt(sum(x * x for x in d)) * math.sqrt(sum(x * x for x in n))
    return sum(a * b for a, b in zip(d, n, strict=True)) / size if size else 0.0


def _view_of_cut(normal: Any) -> Any:
    """A view that shows the cut face: the first isometric view that looks at it, else straight at it."""
    from fea.viz.render import VIEWS

    for name in ("iso", "iso_back"):
        if _facing(VIEWS[name][0], normal) >= CUT_FACING:
            return name
    for direction in ((1.0, -1.0, -1.0), (-1.0, 1.0, -1.0)):  # the same two from below
        if _facing(direction, normal) >= CUT_FACING:
            return direction
    return tuple(float(x) for x in normal)


def _view_words(view: Any) -> str:
    return f"view '{view}'" if isinstance(view, str) else f"direction ({', '.join(f'{x:g}' for x in view)})"


def _cut_view(view: Any, direction: Any, cut: dict[str, Any] | None, chosen: bool) -> tuple[Any, list[str]]:
    """The view to draw a cut part from, and a note. A view the caller did not choose is turned to the cut face when it
    would look at it from behind; a chosen one is kept, and the note says that it hides the cut face and which view shows it."""
    if cut is None or _facing(direction, cut["normal"]) >= CUT_FACING:
        return view, []
    better = _view_of_cut(cut["normal"])
    if chosen:
        return view, [f"the cut face cannot be seen in this picture: it is turned away from the camera. {_view_words(better)[:1].upper()}{_view_words(better)[1:]} shows it."]
    return better, [f"the picture is drawn from {_view_words(better)} and not from the default view '{view}', which would look at the cut face from behind; "
                    "give 'view' to choose another side"]


def _field_options(res: OpenResult, args: FieldPictureArgs, f: NamedField) -> dict[str, Any]:
    return {"field": f.name, "step_kind": f.ref.kind, "displacement": f.step.node_fields.get("displacement"),
            "deformation_scale": args.deformation_scale, "clip": _cut(res, args)[0], "show_edges": args.show_edges}


def _seen_from(views: list[str]) -> str:
    from fea.viz.render import VIEW_CAPTIONS

    return ", ".join(f"{v} {VIEW_CAPTIONS[v][VIEW_CAPTIONS[v].index('('):]}" if v in VIEW_CAPTIONS else "a chosen direction" for v in views)


def _picture(res: OpenResult, f: NamedField, info: Any, notes: list[str], args: SizeArgs, *, cut: str = "", values: str = "") -> PictureOutput:
    """The command's answer from the renderer's record of what it drew. Writes the file that says what the colours span."""
    lo, hi = info.data_range
    range_text = f"{f.text(lo)} to {f.text(hi)}"
    views = [c.view for c in info.cameras]
    notes = [*notes, *info.notes]
    scale, rule = info.deformation_scale, info.deformation_note
    if f.relative:
        notes.append("a mode shape has no physical amplitude: colours and deformation show the pattern, not a size")
    elif f.name.startswith("safety_factor"):
        notes.append(res.strength_note(f.name))
    peak = next((e for e in info.extremes if e.kind == ("min" if f.name.startswith("safety_factor") else "max")), None)
    if peak is not None and not f.relative and f.location == "node" and f.name.split(".")[0] in ("stress", "strain", "safety_factor"):
        singular = res.singularity(peak.node, f.step)
        if singular.likely:
            notes.append(f"the {peak.kind} likely sits on a singularity ({'; '.join(singular.reasons)}): {singular.advice}")
    shown = _show_record(res, f, info, args)
    _write_record(Path(info.path).with_suffix(".json"), shown)
    other = _other_run(res, f, shown)
    if other is not None:
        notes.append(_colour_note(f, other, shown))
    marks = "; ".join(f"{e.text} at ({', '.join(value_text(c, 'm') for c in e.position)}), "
                      f"{e.where if e.where in ('visible', 'cut away') else f'not visible ({e.where})'}" for e in info.extremes)
    values = values or ("Values on the part before the cut" if cut else "Values on the shown part")
    description = (f"{f.label} on step {step_text(f.ref)}, seen from {_seen_from(views)}." + (f" Run: {info.subtitle}." if info.subtitle else "")
                   + f"{_buckles_at(res, f.ref)} {values} run from {range_text}."
                   + (f" Marked: {marks}." if marks else "") + (f" {cut}" if cut else "") + (f" {rule}" if rule else " The undeformed shape is drawn."))
    return PictureOutput(
        result_id=res.result_id, step=f.ref, field=f.name, label=f.label, unit=f.unit,
        image=ImageOutput(path=info.path, width=info.width, height=info.height, caption=f"{info.title}. {f.label}: {range_text}."),
        subtitle=info.subtitle, description=description, field_range=(lo, hi), field_range_text=range_text, colour_range=info.value_range,
        display_unit=info.display_unit, colormap=info.colormap, bands=info.bands, deformation_scale=scale, deformation_rule=rule or "Undeformed shape.", views=views,
        cameras=[CameraSpec(**c.model_dump()) for c in info.cameras],
        extremes=[ShownExtreme(**js(e.model_dump())) for e in info.extremes], other_run=other, notes=notes)


# -------------------------------------------------------------------------------------------- field


class RenderFieldArgs(FieldPictureArgs):
    view: View = Field("iso", description=VIEW_DOC)
    direction: Direction | None = Field(None, description="Any other view: direction from the model towards the camera. Replaces 'view'.")
    camera: CameraSpec | None = Field(None, description="Exact framing from an earlier answer's 'cameras'. Replaces 'view' and 'direction'.")


@command("render.field", summary="Picture of a field on the deformed part, with the range, the extremes and a description in words.",
         input=RenderFieldArgs, output=PictureOutput, read_only=False, destructive=False, idempotent=True, tags=("render",))
def render_field(ctx: Context, args: RenderFieldArgs) -> PictureOutput:
    """Colours show the field on the outer surface or on a cut; max and min are marked. The answer states the deformation
    factor, whether each extreme can be seen from this side, and what limits the reading. For several sides at once use
    render.views; for arrows use render.vectors."""
    from fea.viz.info import Camera
    from fea.viz.render import VIEWS

    res = open_result(ctx.workspace, args.result_id)
    f, values, notes, flat = _picture_scalar(res, args, args.step)
    view: Any = args.view
    towards = VIEWS[args.view][0]
    if args.camera is not None:
        view = Camera(**args.camera.model_dump())
        towards = [p - q for p, q in zip(args.camera.position, args.camera.focal_point, strict=True)]
    elif args.direction is not None:
        view = towards = args.direction
    cut, cut_text = _cut(res, args)
    chosen = args.camera is not None or args.direction is not None or "view" in args.model_fields_set
    view, turned = _cut_view(view, towards, cut, chosen)
    options = {**_options(res, args), **_field_options(res, args, f), "view": view, "per_element": flat}
    name = view if isinstance(view, str) else "custom"
    path = _file(res, f"{f.name}_step{f.ref.step}_{name}", args)
    info = run_picture("render_field", res.mesh, values, path, title=_title(res, f.ref, args.title), check_cancelled=ctx.check_cancelled, **options)
    return _picture(res, f, info, [*notes, *turned], args, cut=cut_text)


# -------------------------------------------------------------------------------------------- views


class RenderViewsArgs(FieldPictureArgs):
    views: list[View] = Field(["iso", "iso_back", "front", "top"], min_length=1, max_length=4, description="One to four views. " + VIEW_DOC)


@command("render.views", summary="One sheet with up to four views of a field, sharing one colour legend.",
         input=RenderViewsArgs, output=PictureOutput, read_only=False, destructive=False, idempotent=True, tags=("render",))
def render_views(ctx: Context, args: RenderViewsArgs) -> PictureOutput:
    """A good first look: the default sheet shows five of the six sides, so a peak is seldom hidden. An extreme counts as
    visible when any of the views shows it."""
    from fea.viz.render import VIEWS

    res = open_result(ctx.workspace, args.result_id)
    f, values, notes, flat = _picture_scalar(res, args, args.step)
    options = {**_options(res, args), **_field_options(res, args, f), "views": args.views, "per_element": flat}
    cut, cut_text = _cut(res, args)
    if cut is not None and not any(_facing(VIEWS[v][0], cut["normal"]) >= CUT_FACING for v in args.views):
        better = _view_words(_view_of_cut(cut["normal"]))
        notes = [*notes, f"the cut face cannot be seen in any of these views: it is turned away from them. {better[:1].upper()}{better[1:]} of render.field shows it."]
    path = _file(res, f"{f.name}_step{f.ref.step}_sheet", args)
    info = run_picture("render_views", res.mesh, values, path, title=_title(res, f.ref, args.title), check_cancelled=ctx.check_cancelled, **options)
    return _picture(res, f, info, notes, args, cut=cut_text)


# ------------------------------------------------------------------------------------------ vectors


#: The stored vector fields; velocity and acceleration come from dynamic studies.
VECTOR_FIELDS = ("reaction_force", "heat_flux", "displacement", "velocity", "acceleration")


class RenderVectorsArgs(SizeArgs):
    field: str = Field(description="A vector field: " + ", ".join(f"'{n}'" for n in VECTOR_FIELDS) + ".")
    view: View = Field("iso", description=VIEW_DOC)
    max_arrows: int = Field(300, ge=1, le=5000, description="Most arrows to draw; they are thinned evenly over the surface.")


@command("render.vectors", summary="Picture of a vector field as arrows on the surface: reaction forces, heat flux, displacement, velocity or acceleration.",
         input=RenderVectorsArgs, output=PictureOutput, read_only=False, destructive=False, idempotent=True, tags=("render",))
def render_vectors(ctx: Context, args: RenderVectorsArgs) -> PictureOutput:
    """Colour gives the magnitude; length only helps the eye. For reaction_force the sum over all nodes is written in the
    picture and given in notes. field_range is the range of magnitudes over the drawn arrows."""
    import numpy as np

    res = open_result(ctx.workspace, args.result_id)
    f = res.field(args.field, res.pick_step(args.step))
    if f.shape != "vector":
        vectors = [n for n in res.field_names(f.ref.step) if n in VECTOR_FIELDS]
        raise InputError(f"'{f.name}' is not a vector", code="not_a_vector", hint=f"vector fields here: {listed(vectors)}; for a scalar use render.field")
    summed = f.name == "reaction_force"
    defined = np.isfinite(f.values).all(axis=1)
    vectors = np.where(defined[:, None], f.values, 0.0)
    options = {**_options(res, args), "field": f.name, "step_kind": f.ref.kind, "view": args.view, "max_arrows": args.max_arrows, "show_sum": summed}
    path = _file(res, f"{f.name}_step{f.ref.step}_arrows_{args.view}", args)
    info = run_picture("render_vectors", res.mesh, vectors, path, title=_title(res, f.ref, args.title), check_cancelled=ctx.check_cancelled, **options)
    notes = ["arrows start at their node when they point out of the part and end at it when they point in",
             *_undefined_note(int((~defined).sum()), f, "no arrow is drawn there")]
    if summed:
        notes.append(f"sum over all nodes: ({', '.join(value_text(float(c), 'N') for c in f.values.sum(axis=0))})")
    return _picture(res, f, info, notes, args, values="Magnitudes of the drawn arrows")


# -------------------------------------------------------------------------------------------- modes


class RenderModesArgs(ResultArgs):
    steps: list[int] | None = Field(None, min_length=1, max_length=MAX_ANIMATED_MODES, description=(
        f"Step numbers of the mode shapes to animate, as in results.info. Default: the first {MAX_ANIMATED_MODES} modes of the result."))
    n_frames: int = Field(ANIMATION_FRAMES, ge=4, le=60, description="Frames in one period of the motion.")
    view: View = Field("iso", description=VIEW_DOC)
    width: int = Field(ANIMATION_SIZE[0], ge=MIN_PIXELS, le=MAX_PIXELS, description="Pixels.")
    height: int = Field(ANIMATION_SIZE[1], ge=MIN_PIXELS, le=MAX_PIXELS, description="Pixels.")
    colormap: ColorMap | None = Field(None, description=COLORMAP_DOC + " Default: viridis.")
    bands: Bands | None = Field(None, description=BANDS_DOC)


class ModeAnimation(BaseModel):
    step: StepRef = Field(description="Its value is the frequency in Hz, or the load factor of a buckling mode.")
    animation: ImageOutput = Field(description=(
        "The picture shown with the answer: the animated GIF of one period, or its first frame when the animations of this answer are "
        f"larger than {INLINE_ANIMATION_BYTES // 1000} kB together ('still' says which)."))
    still: bool = Field(description="True: 'animation' is the first frame, the shape at full deflection, and the GIF is at 'gif_path'.")
    gif_path: str = Field(description="The animated GIF of one period, on disk.")
    apng_path: str = Field(description="The same animation as an animated PNG with full colours.")
    frames_dir: str = Field(description="Folder with the single frames frame_000.png, frame_001.png ...; the first is the shape at full deflection.")
    n_frames: int
    description: str
    largest_motion_at: list[float] = Field(description="Undeformed position (x, y, z) in m of the node that moves most.")


class RenderModesOutput(BaseModel):
    result_id: str
    modes: list[ModeAnimation]
    notes: list[str]


@contextmanager
def _all_or_nothing(folder: Path) -> Iterator[Path]:
    """A folder to write into; its files move to ``folder`` when the block ends well and vanish when it does not.

    A killed job cannot clean up, so folders left by dead processes are removed here first.
    """
    for left in folder.parent.glob(".*.partial"):
        if _abandoned(left):
            shutil.rmtree(left, ignore_errors=True)
    partial = folder.with_name(f".{folder.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.partial")
    partial.mkdir(parents=True)
    try:
        yield partial
        folder.mkdir(exist_ok=True)
        for file in sorted(partial.iterdir()):
            os.replace(file, folder / file.name)
    finally:
        shutil.rmtree(partial, ignore_errors=True)


def _abandoned(partial: Path) -> bool:
    import psutil

    owner = partial.name.split(".")[-3]
    try:
        return not (owner.isdigit() and psutil.pid_exists(int(owner))) or time.time() - partial.stat().st_mtime > FRAMES_ABANDONED_S
    except OSError:  # removed meanwhile
        return False


@command("render.modes", summary="Animate mode or buckling shapes: a GIF, an animated PNG and the single frames for each.",
         input=RenderModesArgs, output=RenderModesOutput, long_running=True, read_only=False, destructive=False, idempotent=True, tags=("render",))
def render_modes(ctx: Context, args: RenderModesArgs) -> RenderModesOutput:
    """A job, a few seconds per mode; returns one animation per mode, at most 6. Colour is the displacement relative to the
    largest in the mode. A mode shape has no physical amplitude: the drawn size is chosen so that the motion can be seen."""
    import numpy as np

    res = open_result(ctx.workspace, args.result_id)
    modes = [k for k in range(res.n_steps) if res.step_ref(k).kind in MODE_KINDS]
    if not modes:
        raise InputError(f"result '{res.result_id}' holds no mode shapes", code="no_modes",
                         hint="run a modal or buckling study; for time and load steps use render.animation, for one step render.field")
    chosen = list(dict.fromkeys(args.steps)) if args.steps is not None else modes[:MAX_ANIMATED_MODES]
    for k in chosen:
        res.pick_step(k)
        if k not in modes:
            raise InputError(f"step {step_text(res.step_ref(k))} is not a mode shape", code="not_a_mode", hint=f"mode shapes are steps {listed(modes)}")
    out: list[ModeAnimation] = []
    stills: list[ImageOutput] = []
    drawn: dict[str, None] = {}  # what the renderer has to say, each once
    for i, k in enumerate(chosen):
        ctx.check_cancelled()
        ref = res.step_ref(k)
        what = f"animating step {step_text(ref)}, {i + 1} of {len(chosen)}"
        ctx.progress(i / len(chosen), what)
        f = res.field("displacement", k)
        folder = _file(res, f"mode_step{k}_{args.view}", args.model_copy(update={"steps": [k]})).with_suffix("")
        title = _title(res, ref)

        def on_frame(done: int, total: int, i: int = i, what: str = what) -> None:
            ctx.check_cancelled()
            ctx.progress((i + done / total) / len(chosen), what)

        with _all_or_nothing(folder) as partial:
            info = run_picture("render_mode_frames", res.mesh, f.values, partial, n_frames=args.n_frames, title=title, subtitle=run_line(res.info), view=args.view,
                               size=(args.width, args.height), colormap=args.colormap, bands=None if args.bands == "continuous" else args.bands or DEFAULT_BANDS,
                               on_frame=on_frame)
        drawn.update(dict.fromkeys(info.notes))
        node = int(np.argmax((np.asarray(f.values) ** 2).sum(axis=1)))
        place = js(res.mesh.nodes[node])
        what = f"frequency {value_text(ref.value, 'Hz')}" if ref.kind == "mode" else f"buckling at load factor {ref.value:.6g}"
        description = (f"One period of mode shape step {k}, {what}, seen from {args.view}.{_buckles_at(res, ref)} The largest motion is at "
                       f"({', '.join(value_text(c, 'm') for c in place)}).")
        gif = str(folder / Path(info.gif).name)
        stills.append(ImageOutput(path=str(folder / Path(info.frames[0]).name), width=info.width, height=info.height,
                                  caption=f"Mode shape step {k}, {what}: the shape at full deflection (the first frame of the animation)."))
        out.append(ModeAnimation(step=ref, apng_path=str(folder / Path(info.apng).name), frames_dir=str(folder), n_frames=len(info.frames), description=description, largest_motion_at=place,
                                 still=False, gif_path=gif,
                                 animation=ImageOutput(path=gif, mime_type="image/gif", width=info.width, height=info.height, caption=f"Mode shape step {k}, {what}.")))
    ctx.check_cancelled()
    ctx.progress(1.0, "animations written")
    notes = ["a mode shape has no physical amplitude; the drawn size is chosen so that the motion can be seen", *drawn]
    together = sum(Path(m.gif_path).stat().st_size for m in out)
    if together > INLINE_ANIMATION_BYTES:
        out = [m.model_copy(update={"animation": still, "still": True}) for m, still in zip(out, stills, strict=True)]
        notes.append(f"the {len(out)} animations are {together / 1e6:.1f} MB together, more than the {INLINE_ANIMATION_BYTES // 1000} kB an answer shows: "
                     "each mode shows its first frame, the shape at full deflection, and its animation is the file at gif_path (apng_path has full colours)")
    if args.steps is None and len(modes) > len(chosen):
        notes.append(f"only the first {len(chosen)} of {len(modes)} mode shapes were animated; name others with 'steps'")
    return RenderModesOutput(result_id=res.result_id, modes=out, notes=notes)


# ---------------------------------------------------------------------------------------- animation


class RenderAnimationArgs(ResultArgs):
    field: str = Field(description=FIELD_DOC + " Must be a scalar.")
    steps: list[int] | None = Field(None, min_length=2, max_length=MAX_STEP_FRAMES, description=(
        "Step numbers to play, one frame each, as in results.info; they are played in their stored order. Default: up to 'max_frames' steps spread "
        "evenly over the result, the first and the last included."))
    max_frames: int = Field(STEP_FRAMES, ge=2, le=MAX_STEP_FRAMES, description="Most frames when 'steps' is left out.")
    frame_ms: int = Field(STEP_FRAME_MS, ge=20, le=5000, description="How long each frame stands, ms. The last one stands longer.")
    view: View = Field("iso", description=VIEW_DOC)
    width: int = Field(ANIMATION_SIZE[0], ge=MIN_PIXELS, le=MAX_STEP_FRAME_PIXELS, description="Pixels.")
    height: int = Field(ANIMATION_SIZE[1], ge=MIN_PIXELS, le=MAX_STEP_FRAME_PIXELS, description="Pixels.")
    title: str | None = Field(None, max_length=200, description="Heading written in the picture. Default: study name and field.")
    value_range: tuple[float, float] | None = Field(None, description=(
        "Fixed colour range (low, high) in the field's SI unit. Default: the range of the field over all frames."))
    colormap: FieldColorMap | None = Field(None, description=COLORMAP_DOC + SAFETY_DOC)
    bands: Bands | None = Field(None, description=BANDS_DOC)
    deformation_scale: float | Literal["auto"] = Field("auto", description=(
        "Factor on the drawn displacement, the same in every frame. 'auto' makes the largest one of all frames about 10 % of the model size, never "
        "below true scale; 1 is true scale; 0 draws the undeformed shape."))
    faces: FaceIds | None = Field(None, description="Draw only these CAD face ids. Default: the whole outer surface.")
    bodies: BodyIds | None = Field(None, description=BODIES_DOC)
    show_edges: bool = Field(False, description="Draw the element edges.")
    element_colours: ElementColours = Field("smoothed", description=ELEMENT_DOC)

    @model_validator(mode="after")
    def _colours_fit(self):
        _safety_map_alone(self)
        return self


class AnimationFrame(BaseModel):
    """What one frame shows."""

    step: int
    value: float | None = Field(description="Time in s, or load factor.")
    field_range: tuple[float, float] | None = Field(description="Smallest and largest value on the shown part at this step, SI. null where none is defined.")


class AnimationOutput(BaseModel):
    """A field played over the steps of a result."""

    result_id: str
    field: str
    label: str
    unit: str = Field(description="SI unit of the numbers below; '1' is dimensionless.")
    animation: ImageOutput = Field(description=(
        f"The picture shown with the answer: the animated GIF, or its last frame when the GIF is larger than {INLINE_ANIMATION_BYTES // 1000} kB ('still' says which)."))
    still: bool = Field(description="True: 'animation' is the last frame, and the GIF is at 'gif_path'.")
    gif_path: str = Field(description="The animated GIF, on disk.")
    apng_path: str = Field(description="The same animation as an animated PNG with full colours.")
    frames_dir: str = Field(description="Folder with the single frames frame_000.png, frame_001.png ..., in the order of 'frames'.")
    frames: list[AnimationFrame]
    description: str = Field(description="What the animation shows, in words, for a reader who cannot see it.")
    field_range: tuple[float, float] = Field(description="Smallest and largest value over all frames, SI.")
    colour_range: tuple[float, float] = Field(description="What the colour legend spans in every frame, SI.")
    display_unit: str = Field(description="Unit written in the legend.")
    colormap: str = Field(description="The colour map used.")
    bands: int | None = Field(description="Number of equal colour steps; null for a smooth scale.")
    deformation_scale: float | None = Field(description="Factor on the drawn displacement in every frame; null when the undeformed shape is drawn.")
    notes: list[str]


def _played(res: OpenResult, args: RenderAnimationArgs) -> tuple[list[int], list[str]]:
    """The steps to play, in their stored order, and notes on what was left out."""
    kinds = [s["kind"] for s in res.info["steps"]]
    sequence = [k for k, kind in enumerate(kinds) if kind in SEQUENCE_KINDS]
    if len(sequence) < 2:
        modes = any(kind in MODE_KINDS for kind in kinds)
        raise InputError(f"result '{res.result_id}' has no time or load steps to play", code="no_sequence",
                         hint="render.modes animates its mode shapes" if modes else "an animation needs a transient, dynamic or nonlinear study with at least two stored steps; "
                                                                                    "for one step use render.field")
    if args.steps is not None:
        chosen = sorted({res.pick_step(k) for k in args.steps})
        if other := [k for k in chosen if k not in sequence]:
            raise InputError(f"step {step_text(res.step_ref(other[0]))} is not a time or load step", code="not_in_sequence", hint=f"such steps are {int_ranges(sequence)}")
        if len({kinds[k] for k in chosen}) > 1:
            raise InputError("the steps mix times and load steps, which do not follow each other", code="not_in_sequence", hint="name steps of one kind")
        if len(chosen) < 2:
            raise InputError("an animation needs at least two different steps", code="too_few_frames", hint=f"time and load steps are {int_ranges(sequence)}")
        return chosen, []
    same = [k for k in sequence if kinds[k] == kinds[sequence[-1]]]
    having = [k for k in same if args.field in res.field_names(k)]
    if not having:
        res.scalar(args.field, same[-1])  # says why, and what there is
    if len(having) < 2:
        raise InputError(f"'{args.field}' is stored on {len(having)} step of result '{res.result_id}', and an animation needs two", code="no_sequence",
                         hint="results.fields lists the fields of a step")
    notes = [f"{len(same) - len(having)} of {len(same)} steps do not hold {args.field} and are left out"] if len(having) < len(same) else []
    chosen = [having[i] for i in spread(len(having), args.max_frames)]
    if len(chosen) < len(having):
        notes.append(f"{len(chosen)} of {len(having)} steps are played, spread evenly; 'max_frames' (up to {MAX_STEP_FRAMES}) or 'steps' shows others")
    return chosen, notes


def _uneven(values: list[float | None]) -> bool:
    gaps = [b - a for a, b in zip(values, values[1:], strict=False) if a is not None and b is not None]
    return bool(gaps) and max(gaps) - min(gaps) > UNEVEN_SPACING * max(abs(g) for g in gaps)


@command("render.animation", summary="Animate a field over the time or load steps of a result: a GIF, an animated PNG and the single frames.",
         input=RenderAnimationArgs, output=AnimationOutput, long_running=True, read_only=False, destructive=False, idempotent=True, tags=("render",))
def render_animation(ctx: Context, args: RenderAnimationArgs) -> AnimationOutput:
    """A job, for transient, dynamic and nonlinear results. Colours, deformation factor and camera are the same in all frames, so
    a change in the picture is a change in the part. Each frame names its step and its largest and smallest value. For mode shapes use render.modes."""
    res = open_result(ctx.workspace, args.result_id)
    chosen, notes = _played(res, args)
    faces, bodies = res.check_faces(args.faces), res.check_bodies(args.bodies)
    refs = [res.step_ref(k) for k in chosen]
    f, _, about, flat = _picture_scalar(res, args, chosen[-1])
    if f.location == "element" and not flat:
        notes += about

    def load(i: int) -> tuple[Any, Any]:
        at, values, _, _ = _picture_scalar(res, args, chosen[i])
        return values, at.step.node_fields.get("displacement")

    def on_frame(done: int, total: int) -> None:
        ctx.check_cancelled()
        ctx.progress(done / total, f"animating {f.name} over {len(chosen)} steps")

    title = args.title or f"{res.study.get('name') or res.result_id}: {f.label} over {'time' if refs[-1].kind == 'time' else 'the load steps'}"
    folder = _file(res, f"{f.name}_animation_{args.view}", args).with_suffix("")
    with _all_or_nothing(folder) as partial:
        info = run_picture("render_step_frames", res.mesh, load, [f"Step {step_text(r)}" for r in refs], partial, title=title, subtitle=run_line(res.info),
                           field=f.name, step_kind=f.ref.kind, deformation_scale=args.deformation_scale, view=args.view, show_edges=args.show_edges,
                           value_range=args.value_range, size=(args.width, args.height), faces=faces, bodies=bodies, frame_ms=args.frame_ms, per_element=flat,
                           on_frame=on_frame, **_colours(args))
    ctx.progress(1.0, "animation written")
    if _uneven([r.value for r in refs]):
        notes.append(f"every frame stands equally long, but the steps are not evenly spaced in {'time' if refs[-1].kind == 'time' else 'load'}: read the "
                     f"{'time' if refs[-1].kind == 'time' else 'load factor'} written in each frame, not the speed of the motion")
    notes += info.notes
    if f.name.startswith("safety_factor"):
        notes.append(res.strength_note(f.name))
    lo, hi = info.data_range
    known = [(r, span) for r, span in zip(refs, info.frame_ranges, strict=True) if span is not None]
    top, low = max(known, key=lambda x: x[1][1])[0], min(known, key=lambda x: x[1][0])[0]
    description = (f"{f.label} on {len(refs)} steps, from step {step_text(refs[0])} to step {step_text(refs[-1])}, seen from {_seen_from([args.view])}."
                   + (f" Run: {run_line(res.info)}." if run_line(res.info) else "")
                   + f" The largest value is {f.text(hi)}, on step {step_text(top)}; the smallest is {f.text(lo)}, on step {step_text(low)}."
                   + f" {info.deformation_note or 'The undeformed shape is drawn.'}")
    gif = folder / Path(info.gif).name
    caption = f"{title}, step {refs[0].step} to {refs[-1].step}: {f.text(lo)} to {f.text(hi)}."
    size = {"width": info.width, "height": info.height}
    shown = ImageOutput(path=str(gif), mime_type="image/gif", caption=caption, **size)
    still = gif.stat().st_size > INLINE_ANIMATION_BYTES
    if still:
        shown = ImageOutput(path=str(folder / Path(info.frames[-1]).name), caption=f"{caption} The last frame, step {step_text(refs[-1])}.", **size)
        notes.append(f"the animation is {gif.stat().st_size / 1e6:.1f} MB, more than the {INLINE_ANIMATION_BYTES // 1000} kB an answer shows: the picture is its last "
                     "frame, and the animation is the file at gif_path (apng_path has full colours)")
    return AnimationOutput(
        result_id=res.result_id, field=f.name, label=f.label, unit=f.unit, animation=shown, still=still, gif_path=str(gif),
        apng_path=str(folder / Path(info.apng).name), frames_dir=str(folder), description=description, field_range=(lo, hi), colour_range=info.value_range,
        frames=[AnimationFrame(step=r.step, value=r.value, field_range=span) for r, span in zip(refs, info.frame_ranges, strict=True)],
        display_unit=info.display_unit, colormap=info.colormap, bands=info.bands, deformation_scale=info.deformation_scale, notes=notes)
