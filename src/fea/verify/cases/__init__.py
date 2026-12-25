"""Benchmark cases: geometry recipes, studies and cited targets for the verification harness.

Importing this package needs no CAD package: the part scripts (build123d, in the ``dev`` dependency group) load when
a case is read. The verification commands and the tier runner read cases; no solver imports this package.
"""

from .base import (
    BenchmarkCase,
    BucklingFactor,
    Citation,
    EdgeSupport,
    FaceFact,
    FieldExtreme,
    GeometryFacts,
    GeometryRecipe,
    HeatFlow,
    LimitLoad,
    LineAverage,
    LocalSizeHint,
    MeshGuidance,
    ModeFrequency,
    MomentLoad,
    PointValue,
    ReactionResultant,
    RigidModeCount,
    SymmetryPlane,
    Target,
    TemperatureField,
    Tolerance,
    TotalMass,
)
from .registry import all_cases, cases_for, cases_for_tier, get_case
from .targets_io import load_targets_yaml, targets_document, write_targets_yaml

__all__ = [
    "BenchmarkCase",
    "BucklingFactor",
    "Citation",
    "EdgeSupport",
    "FaceFact",
    "FieldExtreme",
    "GeometryFacts",
    "GeometryRecipe",
    "HeatFlow",
    "LimitLoad",
    "LineAverage",
    "LocalSizeHint",
    "MeshGuidance",
    "ModeFrequency",
    "MomentLoad",
    "PointValue",
    "ReactionResultant",
    "RigidModeCount",
    "SymmetryPlane",
    "Target",
    "TemperatureField",
    "Tolerance",
    "TotalMass",
    "all_cases",
    "cases_for",
    "cases_for_tier",
    "get_case",
    "load_targets_yaml",
    "targets_document",
    "write_targets_yaml",
]
