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
from fea.core.study import (
    Displacement,
    Fixed,
    ForceLoad,
    Frictionless,
    Gravity,
    LinearTemperature,
    PressureLoad,
    SolverOptions,
    TemperatureChange,
    TemperatureFromResult,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.errorband import ErrorBand
from fea.studies.evidence import card_for_result, solver_bands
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


def of_two(spec, materials):
    """The study with a material for each body."""
    base = spec.materials[0]
    return spec.model_copy(update={"materials": [base.model_copy(update={"bodies": BodiesById(ids=[body]), "material": m}) for body, m in materials.items()]})


def two_bodies(mesh, first) -> Mesh:
    """The box as body 1 where ``first`` holds for the centre of an element, and body 2 elsewhere."""
    centre = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)
    return dataclasses.replace(mesh, tet_body=np.where(first(centre), 1, 2).astype(np.int32))


STEEL = Material(name="steel", youngs_modulus=2.1e11, poisson_ratio=0.3, density=7850.0, thermal_expansion=1.2e-5)


def soft(modulus, nu=0.45) -> Material:
    return Material(name="soft", youngs_modulus=modulus, poisson_ratio=nu, density=1100.0, thermal_expansion=1.2e-5)


@pytest.mark.parametrize("backend", ["inhouse", "ccx"])
def test_the_bending_stress_of_a_rubber_strip_on_steel_is_judged(backend):
    """200 x 20 x 2 mm, the first 10 mm steel, 1 mN at the tip: 6 F L / (b t^2) = 14.25 kPa at the joint. It was called rounding error,
    because the floor came from the stiffness of the steel, which does not move, and a share of 1e-6."""
    materials = {1: STEEL, 2: soft(1e6)}
    mesh = two_bodies(box_mesh((0.2, 0.02, 0.002), (20, 2, 1)), lambda c: c[:, 0] < 0.01)
    peak = check(run_study(mesh, of_two(study(loads=[force(0, 0, -1e-3)]), materials), materials, backend=backend).confidence, "stress_peak")
    assert "zero_within" not in peak.details and peak.status != "info"
    assert 0.8 * 14250.0 < peak.details["peak"] < 2.0 * 14250.0


@pytest.mark.parametrize("modulus", [3e4, 1e6, 1e7])
@pytest.mark.parametrize("thickness", [0.001, 0.01])
def test_a_soft_strip_under_its_own_weight_is_judged(modulus, thickness):
    materials = {1: STEEL, 2: soft(modulus)}
    mesh = two_bodies(box_mesh((0.2, 0.02, thickness), (20, 2, 1)), lambda c: c[:, 0] < 0.01)
    peak = check(run_study(mesh, of_two(study(loads=[Gravity()]), materials), materials, backend="inhouse").confidence, "stress_peak")
    hand = 3.0 * 1100.0 * 9.81 * 0.19**2 / thickness  # q L^2 / 2 over b t^2 / 6, q = rho g b t
    assert "zero_within" not in peak.details and 0.7 * hand < peak.details["peak"] < 2.0 * hand


def test_steel_on_a_soft_mount_is_judged():
    materials = {1: STEEL, 2: soft(3e3)}
    mesh = two_bodies(box_mesh((0.1, 0.1, 0.1), (4, 4, 5)), lambda c: c[:, 2] > 0.02)
    spec = of_two(study(supports=[Fixed(faces=F("z0"))], loads=[Gravity()]), materials)
    peak = check(run_study(mesh, spec, materials, backend="inhouse").confidence, "stress_peak")
    assert "zero_within" not in peak.details and peak.details["peak"] > 1e3  # the steel alone presses with rho g h = 6.2 kPa


@pytest.mark.parametrize("by", [0.001, 0.01, 0.05])
@pytest.mark.parametrize("load", [Gravity(), PressureLoad(faces=F("x1"), magnitude=2000.0)], ids=["own weight", "pressure"])
def test_a_part_moved_as_a_whole_keeps_its_small_stress(by, load):
    """A steel block whose base is moved: the stress is that of the block at rest, and it was called zero from 10 mm on."""
    mesh = box_mesh((0.1, 0.05, 0.05), (6, 3, 3))
    peaks = [check(card(mesh, study(supports=[Displacement(faces=F("z0"), ux=d, uy=0, uz=0)], loads=[load])), "stress_peak") for d in (0.0, by)]
    assert all("zero_within" not in p.details for p in peaks)
    # 50 mm changes the peak of 4 kPa by 0.004 Pa: a displacement of 0.05 m in double precision holds no more (the floor there is 0.25 Pa)
    assert peaks[1].details["peak"] == pytest.approx(peaks[0].details["peak"], rel=1e-5)


def test_two_solvers_are_compared_on_the_stress_of_a_soft_strip():
    """The stress was left out as rounding error. At the nodes both materials share the solvers average it in different ways (26 percent
    apart on this mesh, which the band states); at all others they agree."""
    from fea.results.derive import von_mises

    materials = {1: STEEL, 2: soft(1e6)}
    mesh = two_bodies(box_mesh((0.2, 0.02, 0.002), (20, 2, 1)), lambda c: c[:, 0] < 0.01)
    spec = of_two(study(loads=[force(0, 0, -1e-3)]), materials)
    ours, theirs = (run_study(mesh, spec, materials, backend=b, confidence=False) for b in ("inhouse", "ccx"))
    bands, missing = solver_bands(mesh, spec, materials, ours, theirs, "the in-house solver", "CalculiX")
    assert missing == "" and {b.quantity for b in bands} == {"stress", "displacement"}
    assert {b.quantity: b.band for b in bands}["displacement"] < 1e-5
    a, b = (von_mises(r.steps[-1].node_fields["stress"]) for r in (ours, theirs))
    apart = np.setdiff1d(np.unique(mesh.tets), np.intersect1d(mesh.tets[mesh.tet_body == 1], mesh.tets[mesh.tet_body == 2]))
    assert np.abs(a - b)[apart].max() < 1e-4 * a.max()
    free = study(supports=SLIDING, loads=[HEAT])
    ours, theirs = (run_study(box_mesh(BOX, (5, 3, 2)), free, MATERIALS, backend=b, confidence=False) for b in ("inhouse", "ccx"))
    bands, missing = solver_bands(box_mesh(BOX, (5, 3, 2)), free, MATERIALS, ours, theirs, "the in-house solver", "CalculiX")
    assert "free of stress" in missing and [b.quantity for b in bands] == ["displacement"]


@pytest.mark.parametrize(("mesh", "materials", "options"), [
    (box_mesh(BOX, (16, 10, 8)), {1: soft(2e11, 0.4999)}, {}),
    (box_mesh((0.1, 0.06, 1e-5), (10, 6, 1)), {1: STEEL}, {}),
    (box_mesh(BOX, (10, 6, 4)), {1: STEEL}, {"linear_solver": "pcg_amg"}),
    (two_bodies(box_mesh(BOX, (10, 6, 4)), lambda c: c[:, 0] > 0.05), {1: STEEL, 2: soft(1e4)}, {}),
], ids=["nearly incompressible", "foil", "iterative solver", "steel and foam"])
def test_what_rounding_leaves_is_still_known_where_it_is_largest(mesh, materials, options):
    """A free part that is heated evenly, where the solve is least exact: 0.02 Pa, 0.9 Pa, 0.1 Pa, and 1e-5 Pa in a foam of 10 kPa."""
    spec = study(supports=SLIDING, loads=[TemperatureChange(bodies=BodiesById(ids=list(materials)), delta=50.0)])
    spec = of_two(spec, materials).model_copy(update={"solver": SolverOptions(backend="inhouse", device="cpu", **options)})
    found = run_study(mesh, spec, materials, backend="inhouse").confidence
    peak = check(found, "stress_peak")
    assert peak.details["zero_within"] == "rounding" and "free of stress" in found.error_band_method["displacement"]


@pytest.mark.parametrize("backend", ["inhouse", "ccx"])
@pytest.mark.parametrize("divisions", [(2, 2, 2), (5, 3, 2)])
@pytest.mark.parametrize("by", ["temperature_linear", "temperature_result"])
def test_a_free_part_passes_however_its_temperature_is_given(by, divisions, backend):
    """Only temperature_change and thermal_stress did; the reactions of 1e-9 N were a "force imbalance" for the others."""
    mesh = box_mesh(BOX, divisions)
    load = (LinearTemperature(bodies=BodiesById(ids=[1]), temperature=343.15) if by == "temperature_linear"
            else TemperatureFromResult(bodies=BodiesById(ids=[1]), result_id="heat"))
    more = {"temperatures": {"heat": np.full(mesh.n_nodes, 343.15)}} if by == "temperature_result" else {}
    found = card(mesh, study(supports=SLIDING, loads=[load]), backend=backend, **more)
    assert check(found, "stress_peak").details["zero_within"] == "rounding"
    assert check(found, "equilibrium").status == "pass" and "rounding error" in check(found, "equilibrium").message
    assert not [c.name for c in found.checks if c.status == "fail"]


def of_rubber(spec, nu):
    rubber = Material(name="rubber", youngs_modulus=1e7, poisson_ratio=nu, density=1100.0, thermal_expansion=2e-4)
    return of_two(spec, {1: rubber}), {1: rubber}


@pytest.mark.parametrize("nu", [0.49, 0.499, 0.4999])
def test_rubber_pressed_from_all_sides_gets_no_band_of_its_stress(nu):
    """The true von Mises stress is zero. The estimate is a share of the whole stress, nearly all pressure: it gave the 0.15 percent that
    is left a pass and a band of 0.6 percent. It cannot be called zero either: a real stress in such a material can be as small."""
    spec, rubber = of_rubber(study(supports=[Frictionless(faces=F("y0", "y1", "z0"))], loads=[PressureLoad(faces=F("x0", "x1", "z1"), magnitude=1e7)]), nu)
    found = run_study(ring((2, 4, 1)), spec, rubber, backend="inhouse").confidence
    peak = check(found, "stress_peak")
    assert peak.status == "warn" and peak.value is None and peak.details["pressure_at_peak"] == pytest.approx(1e7, rel=0.01)
    assert "percent of the pressure" in peak.message and "tell this stress from zero" in peak.message and peak.details["peak"] < 0.01 * 1e7
    assert found.error_band["stress"] is None and "nearly all of it pressure" in found.error_band_method["stress"]
    assert found.error_band["displacement"] is not None


def test_a_failed_peak_that_may_be_error_says_so():
    """Rubber held on five faces and heated, the sixth pressed with the stress that holds it: even stress, but the mesh is too coarse to show it."""
    spec, rubber = of_rubber(study(supports=[Fixed(faces=F("x0", "x1", "y0", "y1", "z0"))],
                                   loads=[HEAT, PressureLoad(faces=F("z1"), magnitude=1e7 * 2e-4 * 50.0 / (1 - 2 * 0.499))]), 0.499)
    peak = check(run_study(ring((2, 2, 1)), spec, rubber, backend="inhouse").confidence, "stress_peak")
    assert peak.status == "fail" and "nearly incompressible" in peak.message and "too coarse to tell this stress from zero" in peak.message


def test_the_words_on_a_hidden_peak_do_not_change_the_grade_of_a_singular_one():
    for kind, status in (("point", "fail"), ("geometry", "fail"), ("support", "warn"), ("load", "warn")):
        plain, more = (stress_peak_gate(1e4, "", 0.002, True, singular_kind=kind, hidden_by=p) for p in (None, 1e7))
        assert plain.status == more.status == status and more.message.startswith(plain.message) and "0.1 percent of the pressure" in more.message
    assert stress_peak_gate(1e4, "", 0.002).status == "pass" and stress_peak_gate(1e4, "", 0.002, hidden_by=1e7).status == "warn"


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
