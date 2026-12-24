"""Curved elements that come out invalid: the repair ladder, the refusal, and the clear error for a tangled surface.

The parts are thin tubes (outer radius 30 mm) meshed far too coarsely on purpose: 15 mm elements, no
curvature sizing. (These tests asked for 30 mm while Gmsh's own size at the CAD points still won over a
larger one, and got 15 mm, their minimum size: the meshes are the same ones.) Every default recipe meshes these parts finely enough; the tests force the bad case.
"""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest

pytest.importorskip("OCP")
if importlib.util.find_spec("gmsh") is None:  # looked up, never imported: Gmsh must not load beside OCP
    pytest.skip("gmsh is not installed", allow_module_level=True)

import test_gmsh_parts as parts  # noqa: E402

from fea.core.errors import MeshError  # noqa: E402
from fea.core.study import MeshRecipe  # noqa: E402
from fea.mesh.generate import generate_mesh  # noqa: E402

COARSE = {"size": 0.015, "min_size": 0.015, "elements_per_circle": 0}


def coarse(name: str, **extra) -> MeshRecipe:
    return MeshRecipe(extra=extra, **COARSE)


def test_the_repair_ladder_fixes_invalid_curved_elements_and_records_what_it_did():
    mesh = generate_mesh(parts.model("shell_2mm"), coarse("shell_2mm"))
    repair = mesh.meta["repair"]
    assert repair and repair[0]["method"] == "HighOrderElastic"
    assert repair[0]["invalid_before"] > 10  # curving really did fold elements of this 2 mm wall
    assert all(step["invalid_after"] < step["invalid_before"] for step in repair) and repair[-1]["invalid_after"] == 0
    mesh.validate()
    assert mesh.meta["gmsh_quality"]["n_invalid"] == 0 and mesh.meta["gmsh_quality"]["min_det_jac"] > 0
    assert mesh.meta["warnings"] == []  # and the repaired mesh still agrees with the CAD
    if mesh.meta["quality"] is not None:  # the certified gate agrees with Gmsh
        assert mesh.meta["quality"]["n_invalid"] == 0


def test_elements_that_stay_invalid_are_refused_with_the_repair_history():
    with pytest.raises(MeshError) as err:
        generate_mesh(parts.model("shell_1mm"), coarse("shell_1mm", repair_ladder=["HighOrderElastic"]))
    error = err.value
    assert error.code == "invalid_elements" and "size" in error.hint
    worker = error.details["worker"]
    (step,) = worker["repair"]
    assert step["invalid_before"] > step["invalid_after"] > 0
    assert worker["n_invalid"] == step["invalid_after"] and worker["n_tets"] > worker["n_invalid"]
    assert any("elements are invalid" in line for line in error.details["log"])


def test_allow_invalid_returns_the_mesh_for_inspection_and_says_so():
    model = parts.model("shell_1mm")
    with pytest.raises(MeshError) as err:
        generate_mesh(model, coarse("shell_1mm", repair_ladder=[]))
    refused = err.value.details["worker"]
    assert refused["n_invalid"] == refused["n_invalid_curved"] > 0 and refused["n_invalid_corners"] == 0

    mesh = generate_mesh(model, coarse("shell_1mm", repair_ladder=[], allow_invalid=True))
    mesh.validate()  # the corner tetrahedra are fine; it is the curved elements that fold
    assert mesh.meta["gmsh_quality"]["n_invalid"] == refused["n_invalid"]
    assert mesh.meta["gmsh_quality"]["min_det_jac"] < 0
    assert any("do not solve on this mesh" in text for text in mesh.meta["warnings"])
    if mesh.meta["quality"] is not None:  # the certified gate counts the same elements
        assert mesh.meta["quality"]["n_invalid"] == refused["n_invalid"]
        assert any(check["status"] == "fail" for check in mesh.meta["quality"]["checks"])


def test_the_refusal_names_the_places_of_the_folded_elements_in_metres():
    """Against the same mesh kept with ``allow_invalid``, whose folded elements the certified check finds on its own."""
    from fea.mesh.quality import element_measures

    model = parts.model("shell_1mm")
    with pytest.raises(MeshError) as err:
        generate_mesh(model, coarse("shell_1mm", repair_ladder=[]))
    places = np.array([w["centroid"] for w in err.value.details["worst"]])
    assert places.shape == (min(10, err.value.details["worker"]["n_invalid"]), 3)

    mesh = generate_mesh(model, coarse("shell_1mm", repair_ladder=[], allow_invalid=True))
    folded = element_measures(mesh)["jacobian_ratio_min"] <= 0.0
    centres = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)
    assert 0 < folded.sum() < mesh.n_tets  # some are fine, so that a wrong place could be told
    gap = np.linalg.norm(places[:, None] - centres[None], axis=2)
    assert gap.min(axis=1).max() < 1e-9 and folded[gap.argmin(axis=1)].all()  # each place is an element's centre, and that one is folded
    assert len(set(gap.argmin(axis=1).tolist())) == len(places)


def test_elements_gmsh_accepts_but_whose_corners_are_inverted_are_refused():
    """Pins a measured Gmsh 5.0.0 behaviour: after ``HighOrder`` optimisation three elements of this mesh have a
    positive Jacobian everywhere (valid for Gmsh) while their four corners form an inverted tetrahedron, which
    the mesh contract forbids. They must count as invalid, not be renumbered into inside-out elements."""
    with pytest.raises(MeshError) as err:
        generate_mesh(parts.model("shell_1mm"), coarse("shell_1mm"))
    worker = err.value.details["worker"]
    assert err.value.code == "invalid_elements"
    assert [step["method"] for step in worker["repair"]] == ["HighOrderElastic", "HighOrder", "HighOrderFastCurving"]
    assert worker["n_invalid_corners"] >= 1
    assert "corner nodes that form an inverted tetrahedron" in err.value.message


def test_a_surface_mesh_that_crosses_itself_is_explained_with_the_place():
    with pytest.raises(MeshError) as err:
        generate_mesh(parts.model("shell_half_mm"), coarse("shell_half_mm"))
    error = err.value
    assert error.code == "surface_mesh_intersects" and "wall_thickness" in error.hint
    assert "too large for a thin or tightly curved region" in error.message
    x, y, z = error.details["point_m"]  # metres, inside the part's bounding box
    assert math.hypot(x, y) <= parts.TUBE_OUTER * parts.MM + 1e-6 and -1e-6 <= z <= parts.TUBE_HEIGHT * parts.MM + 1e-6
    assert error.details["worker"]["gmsh_message"].startswith("PLC Error")


def test_the_default_recipes_mesh_the_thin_shell_without_trouble():
    mesh = generate_mesh(parts.model("shell_1mm"), MeshRecipe(fidelity="quick"))
    assert mesh.meta["repair"] == [] and mesh.meta["warnings"] == []
    assert mesh.meta["resolved"]["size_source"] == "estimated_thickness"  # the 1 mm wall set the size
    assert mesh.meta["cad_agreement"]["volume_rel_error"] < 1e-4
