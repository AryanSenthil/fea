"""A module of this project that does not import is an error where it is needed, not a fall-back or a note in the record."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from fea.core.geometry import FacesByPlane
from fea.geometry import gate, select
from fea.mesh import generate, recipes


def _broken(monkeypatch, name: str) -> None:
    monkeypatch.setitem(sys.modules, name, None)  # the import statement then raises ModuleNotFoundError


def test_the_shape_of_a_model_needs_the_geometry_store(monkeypatch):
    """The .brep file was read in its place."""
    _broken(monkeypatch, "fea.geometry.store")
    with pytest.raises(ImportError, match="fea.geometry.store"):
        select._load_model_shape(SimpleNamespace(id="geo_1", brep_path=None))


def test_a_mesh_needs_the_quality_check(monkeypatch):
    """The mesh came back with a warning and without the check for folded elements."""
    _broken(monkeypatch, "fea.mesh.quality")
    with pytest.raises(ImportError, match="fea.mesh.quality"):
        generate._certified_quality(None, 1, False)


def test_a_face_rule_of_a_refinement_needs_the_selection(monkeypatch):
    """The error blamed the request."""
    _broken(monkeypatch, "fea.geometry.select")
    with pytest.raises(ImportError, match="fea.geometry.select"):
        recipes._face_ids(SimpleNamespace(faces=[]), FacesByPlane(normal=(0.0, 0.0, 1.0)))


def test_the_geometry_check_needs_the_triangulation(monkeypatch):
    """The part passed with a warning that its surfaces could not be triangulated."""
    from test_gmsh_parts import box_shape

    _broken(monkeypatch, "fea.mesh.surface")
    with pytest.raises(ImportError, match="fea.mesh.surface"):
        gate.run_gate(box_shape(), 1e-3, options=gate.GateOptions(isolation="inline"))
