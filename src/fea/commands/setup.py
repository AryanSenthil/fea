"""The set-up picture: a study drawn on the meshed part, for the owner to confirm before it runs.

Supports, loads, thermal conditions and contacts are drawn on the faces they act on and listed with their values, with the
start velocities and rigid walls of an event.
The picture is drawn by the render helper (``fea.viz.run_picture``), so the engine service never loads VTK; this is a
short command, called on the engine's own thread. Pictures go to ``studies/<study id>/renders/`` under a name made
from the arguments, so the same picture asked again replaces the file.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fea.commands import _studyio as store
from fea.commands._geometryio import clip, counted
from fea.commands._resultio import listed
from fea.core.errors import InputError, SelectionError
from fea.core.study import StudyType
from fea.core.workspace import content_id
from fea.engine.registry import Context, ImageOutput, command

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants (the owner may change them)
PICTURE_SIZE = (1280, 960)
MIN_PIXELS, MAX_PIXELS = 320, 4096
MAX_VIEWS = 4
RENDERS_DIR = "renders"
#: Characters of the listed conditions and of the notes in one answer.
LEGEND_CHARS, NOTES_CHARS = 5_000, 2_500
#: The view from the other side of each view, for the second picture that is added when the first hides a condition.
OPPOSITE = {"iso": "iso_opposite", "iso_back": "iso_below_front", "iso_left": "iso_below_back", "iso_right_back": "iso_below",
            "front": "back", "right": "left", "top": "bottom"}
OPPOSITE.update({b: a for a, b in list(OPPOSITE.items())})

SetupView = Literal["auto", "iso", "iso_back", "iso_below", "iso_below_back", "iso_left", "iso_right_back", "iso_opposite", "iso_below_front",
                    "front", "back", "right", "left", "top", "bottom"]
VIEW_DOC = ("Where the camera stands, one picture each. auto: the view that shows the most supported and loaded faces. From above: iso (+x, -y), "
            "iso_back (-x, +y), iso_left (-x, -y), iso_right_back (+x, +y). From below: iso_below (-x, -y), iso_below_back (+x, +y), iso_opposite (-x, +y), "
            "iso_below_front (+x, -y). Straight on: front (-y), back (+y), right (+x), left (-x), top (+z), bottom (-z).")


class RenderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    study_id: str = Field(description="Study id, e.g. 'study_3f9a1c2b7d'. study.list shows the stored ones.")
    mesh_id: str | None = Field(None, description="The mesh to draw on (mesh.list). May be left out when the study's geometry has exactly one mesh.")
    views: list[SetupView] | None = Field(None, min_length=1, max_length=MAX_VIEWS, description=(
        "Default: the view that shows the most supported and loaded faces, and a second picture from the other side when the first hides a condition. "
        + VIEW_DOC))
    width: int = Field(PICTURE_SIZE[0], ge=MIN_PIXELS, le=MAX_PIXELS, description="Pixels.")
    height: int = Field(PICTURE_SIZE[1], ge=MIN_PIXELS, le=MAX_PIXELS, description="Pixels.")

    @model_validator(mode="after")
    def _once(self):
        if self.views is not None and len(set(self.views)) != len(self.views):
            raise ValueError("a view is named twice")
        return self


class SetupPicture(BaseModel):
    """Pictures of a study on the part and what they show."""

    study_id: str
    revision: int = Field(description="The revision of the study that was drawn.")
    mesh_id: str
    description: str = Field(description="What the pictures show, in words, for a reader who cannot see them.")
    images: list[ImageOutput]
    conditions: list[str] = Field(description="Every support (S), load (L), thermal condition (T), contact (C), start velocity (V), rigid wall (W) and general contact (G) with its tag in the picture and its values.")
    net_load: str = Field(description="What the loads add up to.")
    held: str = Field(description="Whether the supports hold the part against every rigid motion.")
    hidden: list[str] = Field(description="Conditions on faces that no picture here shows; another view shows them.")
    notes: list[str] = Field(description="Warnings, and in words what is not on the pictures, such as general contact.")
    confirm: str = Field(description="What to ask the owner before the study is run.")


def _settled(spec: Any, model: Any) -> Any:
    """The study with every rule settled from the stored geometry record; OpenCascade is not loaded here."""
    found = store.resolve(spec, model)
    if found.waiting:
        raise SelectionError(
            f"the rule at {listed(found.waiting, 8)} can only be settled on the CAD shape, which this short command does not load",
            code="needs_cad_shape", hint="geometry.highlight with the same rule is a job that returns the face ids; put them into the study with "
                                         "study.update ({'by': 'id', 'ids': [...]}), then draw again. study.run settles such a rule itself")
    return store.require_resolved(found)


@command("setup.render", summary="Draw a study on the part: supports, loads, thermal conditions and contacts, for the owner to confirm.",
         input=RenderArgs, output=SetupPicture, read_only=False, destructive=False, idempotent=True, tags=("study", "render"))
def render(ctx: Context, args: RenderArgs) -> SetupPicture:
    """Show it to the owner before study.run: is every support and load on the face it is meant for, and pointing the right way?
    The answer lists each condition with its values, says what the loads add up to and whether the part is held. It takes a
    few seconds and needs a mesh of the part. A study that cannot run yet can still be drawn."""
    ws = ctx.workspace
    stored = store.open_study(ws, args.study_id)
    spec = stored.spec
    geometry = store.geometry_of(ws, spec)
    model = geometry.model
    mesh_record = store.choose_mesh(ws, spec.geometry_id, args.mesh_id)
    if mesh_record.geometry_id != spec.geometry_id:
        raise InputError(f"mesh '{mesh_record.id}' was made from geometry '{mesh_record.geometry_id}', and the study is on '{spec.geometry_id}'",
                         code="mesh_of_other_geometry", hint=f"mesh.list with geometry_id='{spec.geometry_id}' shows the meshes of the study's part")
    study = _settled(spec.model_copy(update={"mesh": type(spec.mesh)()}), model)  # its own mesh settings play no part in the picture
    ctx.check_cancelled()

    from fea.core.mesh import Mesh
    from fea.viz import run_picture

    mesh = Mesh.load(mesh_record.folder / "mesh.h5")
    folder = stored.folder / RENDERS_DIR
    folder.mkdir(exist_ok=True)
    images, sides, hidden_in, undrawn_in, notes = [], [], [], [], []
    legend: list[str] = []
    views = list(args.views or ["auto"])
    for view in views:  # the list may grow by one while it is walked
        ctx.check_cancelled()
        name = f"setup_{re.sub(r'[^A-Za-z0-9]+', '_', view)}_{content_id('v', stored.id, stored.revision, mesh_record.id, view, args.width, args.height)}.png"
        shot = run_picture("render_setup", mesh, study, folder / name, view=view, size=(args.width, args.height), check_cancelled=ctx.check_cancelled)
        side = shot.title.rsplit(", ", 1)[-1] if ", " in shot.title else view
        sides.append(side)
        images.append(ImageOutput(path=str(shot.path), width=shot.width, height=shot.height, caption=clip(shot.title, 200)))
        hidden_in.append(set(shot.data.get("tags_hidden") or []))
        other = OPPOSITE.get(shot.cameras[0].view if shot.cameras else "")
        if args.views is None and len(views) == 1 and hidden_in[-1] and other:
            views.append(other)  # nobody chose the view, and it hides a condition: show the other side too
        about_view = " ".join(shot.data.get("note_lines") or [])  # what one view hides or leaves out; below it is said for all of them together
        legend = legend or shot.legend[1:len(shot.legend) - len(shot.data.get("note_lines") or [])]
        notes += [n for n in shot.notes if n not in notes and n != about_view]
        undrawn_in.append(set(shot.data.get("tags_not_drawn") or []))
        events = (shot.data.get("summary") or {}).get("events") or []
    hidden = sorted(set.intersection(*hidden_in)) if hidden_in else []
    undrawn = set.intersection(*undrawn_in) if undrawn_in else set()
    unseen = [e for e in events if e["tag"] in undrawn]
    if left := sorted(undrawn - {e["tag"] for e in unseen}):
        notes.append(f"{listed(left, 12)} {'is' if len(left) == 1 else 'are'} only in the list, not on the picture (a condition on a whole body, or no room)")
    conditions = [re.sub(r"; hidden here, dashed outline$", "", line) for line in legend]
    tagged = [line for line in conditions if re.match(r"[SLTCVWG]\d+ ", line)]
    rest = [line for line in conditions if line not in tagged]
    net = next((line for line in rest if line.startswith("Net ")), "No load is applied.")
    held = next((line for line in rest if line.startswith("Supports:")), "Supports: not judged.")
    notes += [line for line in rest if line not in (net, held) and not line.startswith("body ")]
    if unseen:
        notes.insert(0, f"Not on the picture, so confirm {'it' if len(unseen) == 1 else 'them'} in words: {'; '.join(e['text'] for e in unseen)}")
    if hidden:
        notes.append(f"{listed(hidden, 12)} {'is' if len(hidden) == 1 else 'are'} on faces that {'this view does' if len(views) == 1 else 'these views do'} not show "
                     "(dashed outline); name other views, for example views=['iso', 'iso_opposite', 'top', 'bottom']")
    shown = _fit(tagged, LEGEND_CHARS)
    if len(shown) < len(tagged):
        notes.append(f"{len(tagged) - len(shown)} more conditions are in the picture's list and in study.check")
    # what every answer about a part says of its check: failed, passed only against looser limits, or what was assumed about it
    notes = [f"{n[:1].upper()}{n[1:].rstrip('.')}." for n in store.part_notes(geometry)] + notes
    kind = StudyType(spec.type).value
    drawn = [line for line in tagged if line.split(" ", 1)[0] not in undrawn]
    description = (f"Set-up of the {kind} study '{spec.name}' (revision {stored.revision}) on mesh {mesh_record.id}, seen {'; '.join(sides)}: "
                   f"{counted(len(drawn), 'condition')} drawn on the grey part, each with its tag{f', and {len(tagged) - len(drawn)} only in the list' if len(drawn) < len(tagged) else ''}. {net.rstrip('.')}. {held.rstrip('.')}.")
    return SetupPicture(study_id=stored.id, revision=stored.revision, mesh_id=mesh_record.id, description=description, images=images, conditions=shown,
                        net_load=net, held=held, hidden=hidden, notes=_fit([clip(n, 500) for n in notes], NOTES_CHARS),
                        confirm="Ask the owner: is every support and load on the right face, with the right value and direction? Then study.check, then study.run.")


def _fit(lines: list[str], room: int) -> list[str]:
    out: list[str] = []
    for line in lines:
        room -= len(line) + 3
        if out and room < 0:
            break
        out.append(line)
    return out
