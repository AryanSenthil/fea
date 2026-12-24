"""The rectangular bar shared by the cantilever, modal-cantilever and Euler-column cases (mm)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from . import _parts
from .base import GeometryFacts

#: Axis along x from the root (x = 0) to the tip; section centred on the x axis; width along y, height along z.
NAMES = {"x0": "root", "x1": "tip", "y0": "side_neg_y", "y1": "side_pos_y", "z0": "bottom", "z1": "top"}
DEFAULTS = {"length": 1000.0, "width": 30.0, "height": 20.0}


def write(out_dir: Path, stem: str, length: float, width: float, height: float) -> Path:
    """Write the bar as ``stem.step``."""
    return _parts.write_box(out_dir, stem, (length, width, height), (0.0, -width / 2, -height / 2), NAMES, "bar")


def facts(length: float, width: float, height: float, points: Mapping[str, tuple[float, float, float]]) -> GeometryFacts:
    """Closed-form facts of the bar."""
    return _parts.box_facts((length, width, height), NAMES, "bar", points)


def section(width_m: float, height_m: float) -> tuple[float, float, float]:
    """Area, second moment for bending in z (about y) and for bending in y (about z), SI."""
    area = width_m * height_m
    return area, width_m * height_m**3 / 12.0, height_m * width_m**3 / 12.0
