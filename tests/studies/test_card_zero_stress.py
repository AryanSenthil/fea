"""The von Mises stress of a part under equal stress in all directions is zero, and what a mesh shows of it is error.

The confidence card has to say that and to judge nothing there. A real peak, and a small real stress on top of an even one,
stay judged as they were. Every case is solved, and its true answer is known without the solver.
"""

import dataclasses

import numpy as np
import pytest
from test_card_measured_gates import BAR, MATERIALS, F, check, force, study

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.study import Fixed, ForceLoad, Frictionless, Gravity, PressureLoad, TemperatureChange
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.errorband import ErrorBand
from fea.studies.evidence import card_for_result
from fea.studies.gates import equilibrium_gate, stress_peak_gate
from fea.studies.run import run_study

HEAT = TemperatureChange(bodies=BodiesById(ids=[1]), delta=50.0)
HELD = [Fixed(faces=F(*BOX_FACES))]
SLIDING = [Frictionless(faces=F(name)) for name in ("x0", "y0", "z0")]
BOX = (0.1, 0.06, 0.04)


def ring(divisions) -> Mesh:
    """A quarter of a ring, 0.6 to 1.0 m, 0.2 m high: faces x0 inside, x1 outside, y0 and y1 the cuts."""
    box = box_mesh((1.0, 1.0, 0.2), divisions)
    x, y, z = box.nodes.T
    r, a = 0.6 + 0.4 * x, 0.5 * np.pi * y
    return dataclasses.replace(box, nodes=np.column_stack([r * np.cos(a), r * np.sin(a), z]))


def cylinder(across, along) -> Mesh:
    box = box_mesh((2.0, 2.0, 2.0), (across, across, along), origin=(-1.0, -1.0, -1.0))
    x, y, z = box.nodes.T
    return dataclasses.replace(box, nodes=0.05 * np.column_stack([x * np.sqrt(1 - y * y / 2), y * np.sqrt(1 - x * x / 2), z]))


def angle(n) -> Mesh:
    """An L with a sharp inside corner: 40 x 20 x 40 mm less a quarter. Face 2 is the end of the foot, 6 the top."""
    box = box_mesh((0.04, 0.02, 0.04), (2 * n, n, 2 * n))
    centre = box.nodes[box.tets[:, :4]].mean(axis=1)
    kept, inverse = np.unique(box.tets[~((centre[:, 0] > 0.02) & (centre[:, 2] > 0.02))], return_inverse=True)
    tets, nodes = inverse.reshape(-1, 10).astype(np.int32), box.nodes[kept]
    tris, tri_tet, tri_local = boundary_tris(tets)
    corners, face = nodes[tris[:, :3]], np.zeros(len(tris), np.int32)
    for i, (axis, at) in enumerate(((0, 0), (0, 0.04), (1, 0), (1, 0.02), (2, 0), (2, 0.04), (0, 0.02), (2, 0.02)), start=1):
        face[(np.abs(corners[:, :, axis] - at) < 1e-9).all(axis=1)] = i
    return Mesh(nodes=nodes, tets=tets, tet_body=np.ones(len(tets), np.int32), tris=tris, tri_face=face, tri_tet=tri_tet, tri_local=tri_local)


def with_patch(mesh, name, triangles) -> Mesh:
    """The mesh with a few triangles in the middle of a face split off as face 7."""
    own = np.flatnonzero(mesh.tri_face == BOX_FACES[name])
    centre = mesh.nodes[mesh.tris[own, :3]].mean(axis=1)
    face = mesh.tri_face.copy()
    face[own[np.argsort(np.linalg.norm(centre - centre.mean(axis=0), axis=1))[:triangles]]] = 7
    return dataclasses.replace(mesh, tri_face=face)


def card(mesh, spec, **more):
    return run_study(mesh, spec, MATERIALS, **{"backend": "inhouse", **more}).confidence


@pytest.mark.parametrize("mesh", [ring((2, 2, 1)), ring((2, 3, 1)), ring((2, 4, 2)), ring((3, 6, 2)), cylinder(2, 2), cylinder(3, 3)],
                         ids=["ring 2 2 1", "ring 2 3 1", "ring 2 4 2", "ring 3 6 2", "cylinder 2 2", "cylinder 3 3"])
def test_a_curved_part_held_on_every_face_and_heated_does_not_fail(mesh):
    """Four of these six failed as a "point" singularity; the other two passed, with a band of the stress that meant nothing."""
    found = card(mesh, study(supports=HELD, loads=[HEAT]))
    peak = check(found, "stress_peak")
    assert peak.status == "info" and peak.value is None and peak.details["zero_within"] == "mesh"
    assert "zero to within the error" in peak.message and "same in all directions" in peak.message
    alpha, e, nu = (getattr(MATERIALS[1], k) for k in ("thermal_expansion", "youngs_modulus", "poisson_ratio"))
    assert peak.details["largest_component"] == pytest.approx(e * alpha * 50.0 / (1 - 2 * nu), rel=0.05)
    assert found.error_band["stress"] is None and "a share of zero is no band" in found.error_band_method["stress"]
    assert not [c.name for c in found.checks if c.status == "fail"]


def test_calculix_says_the_same():
    peak = check(card(ring((2, 4, 2)), study(supports=HELD, loads=[HEAT]), backend="ccx"), "stress_peak")
    assert peak.status == "info" and peak.details["zero_within"] == "mesh"


def test_a_part_pressed_from_all_sides_has_no_peak():
    spec = study(supports=SLIDING, loads=[PressureLoad(faces=F("x1", "y1", "z1"), magnitude=1e6)])
    peak = check(card(box_mesh(BOX, (5, 3, 2)), spec), "stress_peak")
    assert peak.status == "info" and peak.details["zero_within"] == "rounding" and "same in all directions" in peak.message


@pytest.mark.parametrize("divisions", [(2, 2, 2), (5, 3, 2)])
def test_a_part_free_to_expand_fails_nothing_and_gets_no_band_from_rounding_errors(divisions):
    """It failed twice: a stress peak, and a "force imbalance of 44 percent" of reactions of 1e-9 N."""
    found = card(box_mesh(BOX, divisions), study(supports=SLIDING, loads=[HEAT]))
    peak, balance = check(found, "stress_peak"), check(found, "equilibrium")
    assert peak.status == "info" and peak.details["zero_within"] == "rounding" and "not free of stress" not in peak.message
    assert balance.status == "pass" and "rounding error" in balance.message
    assert found.error_band["stress"] is None and found.error_band["displacement"] is None
    assert "free of stress" in found.error_band_method["displacement"]
    assert not [c.name for c in found.checks if c.status == "fail"]


BEND = study(loads=[force(0, 0, -100)])
CORNER = study(supports=[Fixed(faces=FacesById(ids=[6]))], loads=[ForceLoad(faces=FacesById(ids=[2]), vector=(0, 0, -500))])
SPOT = study(supports=[Fixed(faces=F("z0"))], loads=[ForceLoad(faces=FacesById(ids=[7]), vector=(0, 0, -1000))])
CUBE = (0.05, 0.05, 0.05)


@pytest.mark.parametrize(("mesh", "spec", "status", "kind"), [
    (angle(2), CORNER, "fail", "geometry"),
    (angle(3), CORNER, "fail", "geometry"),
    (with_patch(box_mesh(CUBE, (4, 4, 4)), "z1", 1), SPOT, "fail", "point"),
    (with_patch(box_mesh(CUBE, (6, 6, 6)), "z1", 1), SPOT, "fail", "point"),
    (box_mesh(BAR, (8, 3, 3)), BEND, "warn", "support"),
    (ring((2, 4, 1)), study(supports=HELD, loads=[Gravity()]), "fail", None),  # a small stress, not a zero one
], ids=["inside corner", "inside corner finer", "force on a spot", "force on a spot finer", "clamped end", "held ring under gravity"])
def test_a_real_peak_is_judged_as_before(mesh, spec, status, kind):
    peak = check(card(mesh, spec), "stress_peak")
    assert (peak.status, peak.details["singular_kind"]) == (status, kind) and "zero_within" not in peak.details


def plate(divisions, thickness) -> Mesh:
    return box_mesh((0.06, 0.06, thickness), divisions)


RIM = [Fixed(faces=F("x0", "x1", "y0", "y1"))]


@pytest.mark.parametrize(("mesh", "spec", "status", "kind"), [
    (with_patch(plate((6, 6, 1), 0.002), "z1", 1), study(supports=[Fixed(faces=F("z0"))], loads=[ForceLoad(faces=FacesById(ids=[7]), vector=(0, 0, -50))]), "fail", "point"),
    (with_patch(plate((3, 5, 1), 0.002), "z1", 1), study(supports=RIM, loads=[ForceLoad(faces=FacesById(ids=[7]), vector=(0, 0, -50))]), None, None),
    (plate((6, 6, 1), 0.001), study(supports=RIM, loads=[PressureLoad(faces=F("z1"), magnitude=1e5)]), None, None),
    (plate((3, 3, 1), 0.001), study(supports=RIM, loads=[PressureLoad(faces=F("z1"), magnitude=1e5)]), None, None),
], ids=["spot on a held plate", "spot on a clamped plate", "pressure", "pressure, coarser"])
def test_the_stress_of_a_plate_on_a_mesh_far_too_coarse_is_not_zero(mesh, spec, status, kind):
    """The error estimate of the whole part is above 40 percent here, so a real stress is within its error too."""
    peak = check(card(mesh, spec), "stress_peak")
    assert "zero_within" not in peak.details and peak.status in ({status} if status else {"warn", "fail"})
    assert kind is None or peak.details["singular_kind"] == kind


@pytest.mark.parametrize("nu", [0.49, 0.499, 0.4999])
@pytest.mark.parametrize("free", ["x0", "x1", "y0", "z1"])
def test_a_nearly_incompressible_part_with_one_face_free_is_judged(nu, free):
    """Its pressure is up to a thousand times the von Mises stress, and so is the error of it. The same part held all round has no peak."""
    rubber = Material(name="rubber", youngs_modulus=1e7, poisson_ratio=nu, density=1100.0, thermal_expansion=2e-4)
    held = [n for n in BOX_FACES if n != free]
    for faces, zero in ((held, False), (list(BOX_FACES), True)):
        spec = study(supports=[Fixed(faces=F(*faces))], loads=[HEAT])
        spec = spec.model_copy(update={"materials": [spec.materials[0].model_copy(update={"material": rubber})]})
        peak = check(run_study(ring((2, 2, 1)), spec, {1: rubber}, backend="inhouse").confidence, "stress_peak")
        assert ("zero_within" in peak.details) == zero and (peak.status == "info") == zero


def test_a_small_real_peak_on_an_even_stress_is_not_lost():
    """All walls but one hold the heated ring; the last is pressed with the stress that holds it, and a spot with 1 percent more."""
    mesh, mat = with_patch(ring((3, 6, 2)), "z1", 6), MATERIALS[1]
    even = mat.youngs_modulus * mat.thermal_expansion * 50.0 / (1 - 2 * mat.poisson_ratio)
    held = [Fixed(faces=F("x0", "x1", "y0", "y1", "z0"))]
    said = {more: check(card(mesh, study(supports=held, loads=[HEAT, PressureLoad(faces=F("z1"), magnitude=even),
                                                               PressureLoad(faces=FacesById(ids=[7]), magnitude=even * (1 + more))])), "stress_peak")
            for more in (0.0, 0.01)}
    assert said[0.0].status == "info" and said[0.01].status != "info" and "zero_within" not in said[0.01].details


def test_a_band_of_the_stress_from_elsewhere_is_dropped_too():
    mesh, spec = ring((2, 4, 1)), study(supports=HELD, loads=[HEAT])
    result = run_study(mesh, spec, MATERIALS, backend="inhouse", confidence=False)
    band = ErrorBand(quantity="stress", band=0.01, method="gci_two_mesh", summary="Stress within 1 percent.")
    assert card_for_result(mesh, spec, MATERIALS, result, bands=[band]).error_band["stress"] is None


def test_the_gate_functions_on_their_own():
    peak = stress_peak_gate(5e5, "", 0.9, True, singular_kind="point", zero_within="mesh", largest_component=3e8)
    assert peak.status == "info" and "300 MPa" in peak.message
    assert stress_peak_gate(5e5, "", 0.9, True, singular_kind="point").status == "fail"
    left = dict(applied_resultant=(0, 0, 0), reaction_resultant=(1e-9, 0, 0), reference_magnitude=2e-9)
    assert equilibrium_gate(**left).status == "fail" and equilibrium_gate(**left, round_off=1e-3).status == "pass"
    real = dict(left, reaction_resultant=(1.0, 0, 0), reference_magnitude=2.0)
    assert equilibrium_gate(**real, round_off=1e-3).status == "fail"  # a support that really pulls is judged
    assert equilibrium_gate((1.0, 0, 0), (0.5, 0, 0), round_off=1e-3).status == "fail"
