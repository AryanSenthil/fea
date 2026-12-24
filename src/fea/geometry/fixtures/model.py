"""Data types for the test-part catalogue: what a part is, what was written, and what a test should expect."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from OCP.TopoDS import TopoDS_Shape
from pydantic import BaseModel, ConfigDict

ParamValue = float | int | str | None
Vec3 = tuple[float, float, float]
Box6 = tuple[float, float, float, float, float, float]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Fault(_Model):
    """The defect a broken part carries and the gate codes it should raise (names are suggestions)."""

    codes: list[str]
    severity: Literal["fail", "warn"]
    description: str
    check: str  # how the fault was confirmed with OCP


class FaceFacts(_Model):
    area: float  # m^2
    centroid: Vec3  # m
    surface_type: str


class NamedFaceFacts(_Model):
    """All faces that carry one name: their count, total area and area-weighted centroid (SI)."""

    count: int
    area: float
    centroid: Vec3
    faces: list[FaceFacts]


class BodyFacts(_Model):
    volume: float  # m^3
    centroid: Vec3  # m
    face_count: int


class FixtureFile(_Model):
    """One written test part: the STEP file, the parameters used, the names written and the expected facts (SI)."""

    name: str
    kind: Literal["good", "broken"]
    step_path: Path
    sidecar_path: Path
    params: dict[str, ParamValue]
    length_unit: str  # unit written in the STEP file
    unit_scale_to_m: float  # metres per file unit
    face_names: list[str]
    body_names: list[str]
    volume: float  # m^3, OCCT's integral over the written solids
    volume_exact: float | None  # m^3, closed form when one exists
    volume_note: str
    body_count: int  # solids in the written shape
    face_count: int
    bbox: Box6  # m
    named_faces: dict[str, NamedFaceFacts]
    bodies: dict[str, BodyFacts]
    fault: Fault | None = None
    fault_measured: dict[str, float] = {}


@dataclass
class BuiltPart:
    """What a part builder returns: the shape in model units plus names and the closed-form volume."""

    shape: TopoDS_Shape
    face_names: dict[str, list[TopoDS_Shape]]
    body_names: dict[str, list[TopoDS_Shape]]
    volume_exact: float | None  # model units cubed
    volume_note: str
    unit: str = "mm"
    fault_measured: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class FixtureSpec:
    """A catalogue entry: defaults in millimetres, which parameter is thickness-like, and the fault if broken."""

    name: str
    kind: Literal["good", "broken"]
    description: str
    defaults: Mapping[str, ParamValue]
    builder: Callable[..., BuiltPart] = field(repr=False, compare=False)
    thickness_param: str | None = None  # the parameter a thickness sweep varies
    moved_feature_param: str | None = None  # the parameter that moves a hole or feature
    fault: Fault | None = None
