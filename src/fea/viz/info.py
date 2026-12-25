"""What a picture shows, as data: one description for every kind of picture, so a client can check it without looking.

``RenderInfo`` answers the same questions for a result, a face sheet, a setup and a mesh: what is shown (``kind``,
``title``), in which unit, over which colour range, at which deformation scale, from where, and what the reader must be
told (``notes``). A field that means nothing for a kind of picture keeps its empty default. Numbers are SI unless the
name says display. Everything is JSON-safe through ``to_dict`` or ``model_dump(mode="json")``.

Neither NumPy nor VTK is imported here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["Camera", "Extreme", "FramesInfo", "LabelInfo", "PictureKind", "RenderInfo", "ViewInfo"]

PictureKind = Literal["field", "views", "vectors", "faces", "face_sheet", "highlight", "setup", "mesh"]


class Camera(BaseModel):
    """A parallel-projection camera. Pass one back as ``view`` to reuse a framing exactly."""

    model_config = ConfigDict(extra="forbid")

    view: str = "custom"
    position: tuple[float, float, float]
    focal_point: tuple[float, float, float]
    view_up: tuple[float, float, float]
    parallel_scale: float  # half the height of the view in metres


class Extreme(BaseModel):
    """A marked maximum or minimum."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["max", "min"]
    value: float  # SI
    text: str  # as written in the picture
    node: int | None  # None in a picture with one colour per element
    element: int | None = None  # the element, in such a picture
    position: tuple[float, float, float]  # undeformed, m; for an element the middle of its drawn side, or of the element
    where: Literal["visible", "far side", "inside", "behind the cut", "cut away"]


@dataclass
class LabelInfo:
    """One label drawn on a picture. Boxes and points are output pixels from the top-left corner."""

    text: str
    face: int | None
    box: tuple[int, int, int, int]  # x0, y0, x1, y1
    anchor: tuple[int, int]  # the point on the face the label belongs to
    leader: bool  # True when the label sits off the face with a leader line
    muted: bool = False  # True for the grey ids of faces shown only for orientation


@dataclass
class ViewInfo:
    """One view of a picture: from where, in which part of the picture, and which CAD faces it shows.

    The face lists are filled by the pictures of faces, setups and meshes; a result picture leaves them empty.
    """

    name: str
    direction: tuple[float, float, float]  # unit vector from the part toward the camera
    up: tuple[float, float, float]  # screen up, world coordinates
    region: tuple[int, int, int, int]  # x0, y0, x1, y1 of the view inside the picture, y down
    face_pixels: dict[int, float] = field(default_factory=dict)  # visible area of each face in output pixels
    subpixel: list[int] = field(default_factory=list)  # faces in front but smaller than a pixel (labelled with a leader)
    hidden: list[int] = field(default_factory=list)  # faces of interest that this view does not show
    labels: list[LabelInfo] = field(default_factory=list)
    unlabelled: list[int] = field(default_factory=list)  # visible, but no free spot for a label

    @property
    def visible(self) -> list[int]:
        return sorted(set(self.face_pixels) | set(self.subpixel))


class RenderInfo(BaseModel):
    """What a picture shows."""

    model_config = ConfigDict(extra="forbid")

    # what
    path: str
    kind: PictureKind
    width: int  # px
    height: int
    title: str  # the heading, as drawn
    subtitle: str = ""  # the caller's own line under the heading, as drawn: which run and which load a result picture shows
    legend: list[str] = Field(default_factory=list)  # the legend and caption lines of a face, setup or mesh picture, as drawn
    # units and colours
    unit: str = ""  # SI unit of the coloured quantity ("1" or "" for none)
    display_unit: str = ""  # unit written in the legend
    value_range: tuple[float, float] | None = None  # what the colour scale spans; None without a colour scale
    data_range: tuple[float, float] | None = None  # smallest and largest value on the shown part
    display_range: tuple[float, float] | None = None  # value_range in the display unit, as in the legend
    colormap: str | None = None
    bands: int | None = None
    # scale
    deformation_scale: float | None = None  # None: undeformed shape
    deformation_note: str = ""
    # views
    cameras: list[Camera] = Field(default_factory=list)  # one per view
    views: list[ViewInfo] = Field(default_factory=list)  # the same views: direction, region, faces seen
    extremes: list[Extreme] = Field(default_factory=list)
    visibility: dict[int, list[str]] = Field(default_factory=dict)  # face id -> names of the views it is visible in (empty: none)
    not_visible: list[int] = Field(default_factory=list)  # faces of interest visible in no view
    not_numbered: list[int] = Field(default_factory=list)  # faces of interest seen but without a number, because a picture takes only so many
    # what the reader must know, and how it was made
    notes: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)  # numbers that belong to one kind of picture
    n_triangles: int = 0
    seconds: float = 0.0
    timings: dict[str, float] = Field(default_factory=dict)

    @property
    def camera(self) -> Camera:
        return self.cameras[0]

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form (face ids become string keys)."""
        return {**self.model_dump(mode="json"), "size": [self.width, self.height]}


class FramesInfo(BaseModel):
    """Frames of an animated mode shape, or of a field over the steps of a result. The fields after ``seconds`` are filled
    for the second kind only."""

    model_config = ConfigDict(extra="forbid")

    frames: list[str]
    gif: str | None
    apng: str | None
    width: int
    height: int
    deformation_scale: float | None  # None: undeformed shape
    camera: Camera
    seconds: float
    deformation_note: str = ""
    display_unit: str = ""  # unit written in the legend
    value_range: tuple[float, float] | None = None  # what the colours span in every frame, SI
    data_range: tuple[float, float] | None = None  # smallest and largest value over all frames, SI
    frame_ranges: list[tuple[float, float] | None] = Field(default_factory=list)  # the same for each frame; None: no defined value
    colormap: str | None = None
    bands: int | None = None
    notes: list[str] = Field(default_factory=list)
