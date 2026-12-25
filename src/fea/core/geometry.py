"""What the engine knows about an imported CAD model, and how faces and bodies are selected.

The geometry engine fills these models; everything downstream only reads them.
Lengths are metres even when the STEP file was written in millimetres (``unit_scale_to_m`` records the factor).
Face and body ids are 1-based and follow the order of the cached ``.brep`` file.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fea.core.units import Direction, Length, Point

SurfaceType = Literal["plane", "cylinder", "cone", "sphere", "torus", "bspline", "other"]
Severity = Literal["info", "warn", "fail"]
#: Check of an import that holds the settled volumes and areas of a part with freeform faces (``GeometryModel.measured``).
SETTLED_MEASURES_CODE = "settled_measures"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FaceInfo(_Model):
    id: int
    body: int
    name: str | None = None
    surface_type: SurfaceType
    area: float  # m^2
    centroid: tuple[float, float, float]  # m, area centroid (may lie off a curved face)
    bbox: tuple[float, float, float, float, float, float]  # xmin, ymin, zmin, xmax, ymax, zmax in m
    normal: tuple[float, float, float] | None = None  # unit outward normal; planes only
    axis_origin: tuple[float, float, float] | None = None  # cylinder, cone, torus
    axis_direction: tuple[float, float, float] | None = None
    radius: float | None = None  # cylinder, sphere; major radius for a torus
    is_hole: bool | None = None  # cylinder: material is outside the surface
    n_edges: int = 0
    #: Length of the face's border in m, holes in the face included; None = not measured. Left out of a dump while
    #: it is None, so geometry stored before this field existed reads and dumps as it did.
    perimeter: float | None = Field(default=None, ge=0.0, exclude_if=lambda v: v is None)


class BodyInfo(_Model):
    id: int
    name: str | None = None
    volume: float  # m^3
    centroid: tuple[float, float, float]
    bbox: tuple[float, float, float, float, float, float]
    face_ids: list[int]


class GateCheck(_Model):
    """One geometry check. ``code`` is stable, e.g. ``not_closed`` or ``tiny_edge``."""

    code: str
    severity: Severity
    passed: bool
    message: str
    where: list[int] = Field(default_factory=list)  # face ids involved, if known
    value: float | None = None
    limit: float | None = None
    details: dict[str, Any] | None = None  # JSON-safe extras: sub-shape statuses, per-body values, counts


class GateReport(_Model):
    passed: bool  # False when any check has severity "fail" and did not pass
    checks: list[GateCheck]


class HealingRecord(_Model):
    """One change made by healing, in plain words. A change beyond tolerance needs the owner's OK."""

    operation: str
    message: str
    where: list[int] = Field(default_factory=list)
    max_deviation: float | None = None  # m
    within_tolerance: bool = True
    applied: bool = True  # False = proposed only (a dry run, or a change that waits for the owner's OK)


class GeometryModel(_Model):
    id: str  # hash of the source file and import options
    name: str
    source_path: str
    source_sha256: str
    length_unit: str  # as written in the file, e.g. "mm"
    unit_scale_to_m: float
    bodies: list[BodyInfo]
    faces: list[FaceInfo]
    gate: GateReport
    healing: list[HealingRecord] = Field(default_factory=list)
    brep_path: str  # cached OCCT .brep, in the file's own length unit
    bbox: tuple[float, float, float, float, float, float]

    def face(self, face_id: int) -> FaceInfo:
        """The face with this 1-based id; ``IndexError`` for any other number (0 and negatives included)."""
        if not 1 <= face_id <= len(self.faces):
            raise IndexError(f"face id {face_id} is not in 1..{len(self.faces)}")
        return self.faces[face_id - 1]

    def body(self, body_id: int) -> BodyInfo:
        """The body with this 1-based id; ``IndexError`` for any other number (0 and negatives included)."""
        if not 1 <= body_id <= len(self.bodies):
            raise IndexError(f"body id {body_id} is not in 1..{len(self.bodies)}")
        return self.bodies[body_id - 1]

    def measured(self) -> GeometryModel:
        """This model with the volumes and areas to calculate and compare with.

        On freeform faces ``volume`` and ``area`` are a first estimate, by which the mesher recognises bodies and faces;
        the import stored the settled figures beside them. The model itself is returned when it holds none.
        """
        details = next((c.details for c in self.gate.checks if c.code == SETTLED_MEASURES_CODE and c.details), None)
        if not details:
            return self
        volumes, areas = details.get("volumes_m3") or {}, details.get("areas_m2") or {}
        return self.model_copy(update={
            "bodies": [b.model_copy(update={"volume": volumes.get(str(b.id), b.volume)}) for b in self.bodies],
            "faces": [f.model_copy(update={"area": areas.get(str(f.id), f.area)}) for f in self.faces],
        })


# --------------------------------------------------------------------- selectors
class FacesById(_Model):
    by: Literal["id"] = "id"
    ids: list[int]


class FacesByPlane(_Model):
    """Planar faces with this outward normal, optionally at a signed offset along it from the origin."""

    by: Literal["plane"] = "plane"
    normal: Direction
    offset: Length | None = None
    tolerance: Length = Field(default=1e-6, ge=0.0)  # on the offset; a negative one would match nothing
    #: Below 90: at 90 and above every planar face of the part would count as facing the normal.
    angle_tolerance_deg: float = Field(0.5, ge=0.0, lt=90.0)


class FacesByExtreme(_Model):
    """Planar faces farthest along a direction, e.g. the top of the part for (0, 0, 1)."""

    by: Literal["extreme"] = "extreme"
    direction: Direction
    #: Faces within this distance of the farthest one are taken with it. Never negative: no face would be far enough
    #: then, and the rule would fall back to every face that looks along the direction.
    tolerance: Length = Field(default=1e-6, ge=0.0)


class FacesByCylinder(_Model):
    """Cylindrical faces by radius and, optionally, axis direction and holes only."""

    by: Literal["cylinder"] = "cylinder"
    radius: Length | None = None
    axis: Direction | None = None
    holes_only: bool = False
    tolerance: Length = Field(default=1e-6, ge=0.0)  # on the radius


class FacesInBox(_Model):
    """Faces whose bounding box lies inside this box."""

    by: Literal["box"] = "box"
    min: Point
    max: Point


class FacesNearest(_Model):
    """The single face nearest to a point (must be unambiguous)."""

    by: Literal["nearest"] = "nearest"
    point: Point
    max_distance: Length | None = None


#: Rules that follow the shape, so that they can vouch for a face name.
GeometricFaceSelector = Annotated[
    FacesByPlane | FacesByExtreme | FacesByCylinder | FacesInBox | FacesNearest,
    Field(discriminator="by"),
]


class FacesByName(_Model):
    """Faces by the names of the CAD file. With ``rule``, a rule by geometry must pick the same faces, or nothing is picked."""

    by: Literal["name"] = "name"
    names: list[str]
    #: Left out of a dump while it is None, so that a study stored before this field existed reads and dumps as it did.
    rule: GeometricFaceSelector | None = Field(default=None, exclude_if=lambda v: v is None)


FaceSelector = Annotated[
    FacesById | FacesByName | FacesByPlane | FacesByExtreme | FacesByCylinder | FacesInBox | FacesNearest,
    Field(discriminator="by"),
]


class EdgesBetween(_Model):
    """The edges where two sets of faces meet: every border shared by a face of ``faces_a`` and another face of ``faces_b``.

    An edge is named by its two faces because the imported model lists faces and bodies, not edges. ``near`` keeps
    only the connected run of edge closest to a point, for two faces that meet in more than one place; it must be
    unambiguous. The seam of a round face borders the same face on both sides and cannot be chosen.
    """

    by: Literal["between"] = "between"
    faces_a: FaceSelector
    faces_b: FaceSelector
    near: Point | None = None


#: One way to choose edges today; more can join it here (as a union on ``by``) once the model lists edges.
EdgeSelector = EdgesBetween


class BodiesAll(_Model):
    by: Literal["all"] = "all"


class BodiesById(_Model):
    by: Literal["id"] = "id"
    ids: list[int]


class BodiesByName(_Model):
    by: Literal["name"] = "name"
    names: list[str]


BodySelector = Annotated[BodiesAll | BodiesById | BodiesByName, Field(discriminator="by")]
