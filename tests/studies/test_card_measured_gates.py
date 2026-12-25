"""The parts of the confidence card that were defined and never measured, on cases whose true answer is known.

Symmetry of a symmetric setup, the run-twice difference of an eigen solve, the band of the modes above the lowest, the bands
that are withheld where the elastic estimate of one mesh does not apply, and the difference between two solvers.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from fea.core.errors import JobCancelled, NotSupportedError
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import (
    BucklingOptions,
    Convection,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    MaterialAssignment,
    ModalOptions,
    MomentLoad,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TemperatureChange,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies import evidence as ev
from fea.studies import inhouse_structural
from fea.studies import run as runner
from fea.studies.errorband import higher_modes_band, stated_band, unknown_band
from fea.studies.gates import DEFAULTS
from fea.studies.run import run_study
from fea.studies.symmetry import symmetry_evidence, symmetry_planes

STEEL = get_material("steel")
MATERIALS = {1: STEEL}
BAR = (0.2, 0.02, 0.02)


def F(*names) -> FacesById:
    return FacesById(ids=[BOX_FACES[n] for n in names])


def study(kind="static", extra=None, **parts) -> StudySpec:
    parts.setdefault("supports", [] if kind == "thermal" else [Fixed(faces=F("x0"))])
    return StudySpec(name="bar", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                     solver=SolverOptions(device="cpu", extra=extra or {}), **parts)


def force(*vector, face="x1") -> ForceLoad:
    return ForceLoad(faces=F(face), vector=vector)


def solve(spec, divisions=(8, 3, 3), size=BAR, **more):
    mesh = box_mesh(size, divisions)
    return mesh, run_study(mesh, spec, MATERIALS, **{"backend": "inhouse", **more})


def check(card, name):
    return next((c for c in card.checks if c.name == name), None)


# ----------------------------------------------------------------------------- symmetry
@pytest.mark.parametrize(("spec", "axes"), [
    (study(loads=[force(0, 0, -100)]), [1]),  # the load points along z: only y = middle mirrors it
    (study(loads=[force(100, 0, 0)]), [1, 2]),
    (study(loads=[force(0, 30, -100)]), []),
    (study(loads=[MomentLoad(faces=F("x1"), vector=(0, 5, 0))]), [1]),  # a moment mirrors like a turn: about y, the plane y = middle keeps it
    (study(loads=[MomentLoad(faces=F("x1"), vector=(5, 0, 0))]), []),  # torsion is its own opposite in a mirror
    (study(supports=[Fixed(faces=F("x0")), Fixed(faces=F("x1"))], loads=[Gravity()]), [0, 1]),
    (study(supports=[Fixed(faces=F("x0")), Displacement(faces=F("x1"), ux=1e-5)]), [1, 2]),
    (study(supports=[Displacement(faces=F("x0"), ux=-1e-5, uy=0, uz=0), Displacement(faces=F("x1"), ux=1e-5, uy=0, uz=0)]), [0, 1, 2]),
    (study(loads=[PressureLoad(faces=F("y0"), magnitude=1e6), PressureLoad(faces=F("y1"), magnitude=1e6)]), [1, 2]),
    (study(loads=[PressureLoad(faces=F("y0"), magnitude=1e6), PressureLoad(faces=F("y1"), magnitude=1.001e6)]), [2]),
    (study("thermal", thermal=[FixedTemperature(faces=F("x0"), temperature=400), Convection(faces=F("y0", "y1"), coefficient=50, ambient_temperature=300)]), [1, 2]),
    (study("modal"), []),  # not judged: a mode of a symmetric part may be antisymmetric
])
def test_the_planes_of_symmetry_are_found_from_the_part_and_everything_on_it(spec, axes):
    assert [axis for axis, _ in symmetry_planes(box_mesh(BAR, (5, 2, 2)), spec, MATERIALS)] == axes


def test_a_part_that_is_not_symmetric_is_not_judged_by_symmetry():
    mesh = box_mesh(BAR, (5, 2, 2))
    leaning = dataclasses.replace(mesh, nodes=mesh.nodes + np.outer(mesh.nodes[:, 2], [0.0, 0.05, 0.0]))  # y sides lean by 3 degrees
    spec = study(loads=[force(100, 0, 0)])
    assert symmetry_planes(leaning, spec, MATERIALS) == []


def test_two_bodies_of_other_materials_are_not_symmetric():
    both = box_mesh(BAR, (4, 2, 2))
    both = dataclasses.replace(both, tet_body=np.where(both.nodes[both.tets[:, :4]].mean(axis=1)[:, 0] < 0.1, 1, 2).astype(both.tet_body.dtype))
    spec = study(supports=[Fixed(faces=F("x0", "x1"))], loads=[Gravity()])
    assert [a for a, _ in symmetry_planes(both, spec, {1: STEEL, 2: STEEL})] == [0, 1]
    assert [a for a, _ in symmetry_planes(both, spec, {1: STEEL, 2: get_material("aluminum 6061-T6")})] == [1]


def test_a_symmetric_answer_passes_and_a_load_on_the_wrong_side_is_found():
    spec = study(loads=[force(0, 0, -100)])
    mesh, result = solve(spec)
    found = check(result.confidence, "symmetry")
    assert found.status == "pass" and found.value < DEFAULTS.symmetry_pass and "y = 10 mm" in found.message
    # the same study, answered with part of the load pushed to one side: the study says symmetric, the answer is not
    _, wrong = solve(study(loads=[force(0, 0, -100), force(0, 40, 0)]), confidence=False)
    step = ev.last_step(wrong, ev.STATIC_STEPS)
    judged, = symmetry_evidence(mesh, spec, MATERIALS, step).checks()
    assert judged.status == "fail" and judged.value > DEFAULTS.symmetry_fail and judged.limit == 0.02
    _, slight = solve(study(loads=[force(0, 0, -100), force(0, 2, 0)]), confidence=False)
    assert symmetry_evidence(mesh, spec, MATERIALS, ev.last_step(slight, ev.STATIC_STEPS)).checks()[0].status == "warn"


def test_heat_and_a_setup_without_symmetry():
    spec = study("thermal", thermal=[FixedTemperature(faces=F("x0"), temperature=400), Convection(faces=F("y0", "y1", "z0", "z1"), coefficient=500, ambient_temperature=300)])
    _, result = solve(spec)
    found = check(result.confidence, "symmetry")
    assert found.status == "pass" and len(found.details["planes"]) == 2
    _, skew = solve(study(loads=[force(0, 30, -100)]))
    assert check(skew.confidence, "symmetry") is None and "symmetry" not in check(skew.confidence, "fidelity").message  # nothing to hold it against


@pytest.mark.parametrize("backend", ["inhouse", "ccx"])
def test_a_displacement_that_is_zero_is_not_judged(backend):
    """A block heated between six sliding walls does not move; its stress is E alpha dT / (1 - 2 nu) in every direction."""
    spec = study(supports=[Frictionless(faces=F(*BOX_FACES))], loads=[TemperatureChange(bodies=BodiesById(ids=[1]), delta=50.0)])
    mesh, result = solve(spec, (8, 5, 3), (0.1, 0.06, 0.04), backend=backend)
    pressure = STEEL.youngs_modulus * STEEL.thermal_expansion * 50.0 / (1 - 2 * STEEL.poisson_ratio)
    step = ev.last_step(result, ev.STATIC_STEPS)
    assert np.allclose(step.node_fields["stress"][np.unique(mesh.tets), :3], -pressure, rtol=1e-4)
    assert result.summary["max_displacement"] < 1e-15 and len(symmetry_planes(mesh, spec, MATERIALS)) == 3
    assert check(result.confidence, "symmetry") is None and result.confidence.status != "fail"
    assert "zero to within the error of the mesh" in check(result.confidence, "fidelity").details["not_run"]["symmetry"]


@pytest.mark.parametrize("divisions", [(1, 2, 1), (3, 6, 2)])
def test_the_mesh_error_of_a_curved_part_that_cannot_move_is_not_judged(divisions):
    """A quarter ring held on every face and heated evenly: the exact displacement is zero, that of curved elements is not."""
    box = box_mesh((1.0, 1.0, 0.2), divisions)
    r, t = 0.6 + 0.4 * box.nodes[:, 0], 0.5 * np.pi * box.nodes[:, 1]
    ring = dataclasses.replace(box, nodes=np.column_stack([r * np.cos(t), r * np.sin(t), box.nodes[:, 2]]))
    held = [Fixed(faces=F(*BOX_FACES))]
    heated = study(supports=held, loads=[TemperatureChange(bodies=BodiesById(ids=[1]), delta=50.0)])
    result = run_study(ring, heated, MATERIALS, backend="inhouse")
    assert [axis for axis, _ in symmetry_planes(ring, heated, MATERIALS)] == [2] and result.summary["max_displacement"] > 1e-12
    assert check(result.confidence, "symmetry") is None
    assert "zero to within the error of the mesh" in check(result.confidence, "fidelity").details["not_run"]["symmetry"]
    # the same part pressed on its ends moves for real, however little: that is judged
    pressed = study(supports=[Fixed(faces=F("x0", "x1", "y0", "y1"))], loads=[PressureLoad(faces=F("z0", "z1"), magnitude=1e-3)])
    assert check(run_study(ring, pressed, MATERIALS, backend="inhouse").confidence, "symmetry") is not None


@pytest.mark.parametrize("thickness", [1e-5, 2e-5])
def test_the_displacement_of_a_thin_layer_is_real_and_is_judged(thickness):
    """A layer held on one side and pressed on the other moves in proportion to its thickness, not to its width."""
    spec = study(supports=[Fixed(faces=F("z0"))], loads=[PressureLoad(faces=F("z1"), magnitude=1e6)])
    mesh, result = solve(spec, (16, 16, 1), (0.1, 0.1, thickness))
    assert check(result.confidence, "symmetry").status == "pass"
    step = ev.last_step(result, ev.STATIC_STEPS)
    skewed = np.where(mesh.nodes[:, :1] > 0.05, 1.3, 1.0) * step.node_fields["displacement"]
    judged, = symmetry_evidence(mesh, spec, MATERIALS, dataclasses.replace(step, node_fields={**step.node_fields, "displacement": skewed})).checks()
    assert judged.status == "fail"


@pytest.mark.parametrize("divisions", [(3, 3, 1), (4, 4, 1), (3, 5, 1)])
def test_a_plate_on_a_mesh_far_too_coarse_keeps_its_failed_check(divisions):
    """Its displacement is within the estimated error, and not zero: the plate moves, 5 to 14 times less than it should."""
    spec = study(supports=[Fixed(faces=F("x0", "x1", "y0", "y1"))], loads=[PressureLoad(faces=F("z1"), magnitude=1e5)])
    _, result = solve(spec, divisions, (0.06, 0.06, 0.001))
    assert check(result.confidence, "symmetry").status == "fail" and result.confidence.status == "fail"


@pytest.mark.parametrize("newton", [1e-6, 1e6])
def test_a_small_displacement_that_is_real_is_judged_whatever_its_size(newton):
    """The floor goes with the stresses, so a tiny load does not switch the check off."""
    _, result = solve(study(loads=[force(0, 0, -newton)]))
    assert check(result.confidence, "symmetry").status == "pass"


def test_temperatures_that_were_handed_in_are_not_held_against_the_symmetry_of_the_study():
    spec = study("thermal_stress", supports=[Frictionless(faces=F("x0")), Frictionless(faces=F("y0", "y1")), Frictionless(faces=F("z0"))],
                 thermal=[FixedTemperature(faces=F("x0", "x1"), temperature=300)])
    mesh = box_mesh(BAR, (6, 2, 2))
    result = run_study(mesh, spec, MATERIALS, backend="inhouse", temperature=300 + 5000 * mesh.nodes[:, 1])
    assert check(result.confidence, "symmetry") is None


# ----------------------------------------------------------------------------- run-twice determinism
@pytest.mark.parametrize("spec", [study("modal", modal=ModalOptions(n_modes=4)), study("modal", supports=[], modal=ModalOptions(n_modes=8)),
                                  study("buckling", loads=[force(-1000, 0, 0)], buckling=BucklingOptions(n_modes=2)),
                                  study("buckling", loads=[force(-1000, 0, 0)], buckling=BucklingOptions(n_modes=2), extra={"buckling_negative_modes": 1})])
def test_a_second_eigen_solve_gives_the_same_values(spec):
    _, result = solve(spec)
    found = check(result.confidence, "eigen_determinism")
    assert found.status == "pass" and found.value <= DEFAULTS.determinism_pass == found.limit
    assert result.provenance.eigen_repeat["made"] is True


def test_where_no_second_solve_was_made_the_card_says_why():
    modal = {"modal": ModalOptions(n_modes=2)}
    for limit, why in ((0, "eigen_repeat_max_dofs = 0"), (100, "asks for a second run up to that many")):
        _, result = solve(study("modal", extra={"eigen_repeat_max_dofs": limit}, **modal))
        assert check(result.confidence, "eigen_determinism") is None
        assert why in check(result.confidence, "fidelity").details["not_run"]["eigen_determinism"]


def test_a_solve_that_does_not_repeat_fails_and_a_second_one_that_breaks_loses_nothing(monkeypatch):
    from fea.core.errors import SolverError

    spec, real, calls = study("modal", modal=ModalOptions(n_modes=2)), inhouse_structural._eigen_difference, []
    monkeypatch.setattr(inhouse_structural, "_eigen_difference", lambda a, b: calls.append(real(a, b)) or 3e-4)
    _, result = solve(spec)
    assert check(result.confidence, "eigen_determinism").status == "fail" and result.confidence.status == "fail" and calls[0] <= 1e-8

    monkeypatch.setattr(inhouse_structural, "_eigen_difference", real)
    from fea.solvers import eigen

    modal, made = eigen.modal, []

    def second_breaks(*args, **options):
        made.append(1)
        if len(made) == 2:
            raise SolverError("the second one broke")
        return modal(*args, **options)

    monkeypatch.setattr(eigen, "modal", second_breaks)
    _, result = solve(spec)
    assert len(made) == 2 and len(result.steps) == 2 and check(result.confidence, "eigen_determinism") is None
    assert "the second one broke" in check(result.confidence, "fidelity").details["not_run"]["eigen_determinism"]


def test_another_number_of_modes_is_a_difference():
    class R:
        def __init__(self, values, rigid=None):
            self.eigenvalues, self.rigid, self.negative = np.array(values), rigid, None

    assert inhouse_structural._eigen_difference(R([1.0, 2.0]), R([1.0])) == np.inf
    assert inhouse_structural._eigen_difference(R([1.0, 2.0]), R([1.0, 2.0 * (1 + 1e-6)])) == pytest.approx(1e-6, rel=1e-3)
    assert inhouse_structural._eigen_difference(R([1e-9, 2.0], [True, False]), R([-3e-9, 2.0], [True, False])) == 0.0
    assert inhouse_structural._eigen_difference(R([1e-9], [True]), R([-3e-9], [True])) is None


# ----------------------------------------------------------------------------- the modes above the lowest
#: name -> (study, size, coarse to fine, a mesh so fine that its own error is a small part of the errors looked at)
MODES = {
    "bar held at one end": (study("modal", modal=ModalOptions(n_modes=8)), BAR, [(6, 2, 2), (10, 3, 3), (20, 5, 5)], (40, 8, 8)),
    "free bar": (study("modal", supports=[], modal=ModalOptions(n_modes=13)), BAR, [(6, 2, 2), (10, 3, 3), (20, 5, 5)], (40, 8, 8)),
    "plate held at one side": (study("modal", modal=ModalOptions(n_modes=8)), (0.2, 0.15, 0.01), [(10, 10, 2), (18, 16, 3)], (32, 26, 5)),
    "column": (study("buckling", loads=[PressureLoad(faces=F("x1"), magnitude=1e6)], buckling=BucklingOptions(n_modes=5)), (0.3, 0.02, 0.015),
               [(10, 2, 2), (20, 4, 4)], (48, 7, 7)),
}


@pytest.mark.parametrize("name", list(MODES))
def test_the_band_of_the_higher_modes_holds_the_truth_on_one_mesh_and_on_a_series(name):
    spec, size, meshes, fine = MODES[name]
    kind, quantity = ("mode", "higher_frequencies") if spec.type == "modal" else ("buckling_mode", "higher_buckling_factors")
    _, reference = solve(spec, fine, size, confidence=False)
    truth = np.array([s.value for s in ev._modes(reference, kind)])
    earlier = {}
    for i, divisions in enumerate(meshes):
        mesh, result = solve(spec, divisions, size)
        error = np.abs(np.array([s.value for s in ev._modes(result, kind)]) / truth - 1)[1:].max()
        one = result.confidence.error_band[quantity]
        assert one is not None and error <= one, (divisions, error, one)
        if earlier:
            both = ev.card_for_result(mesh, spec, MATERIALS, result, earlier=earlier)
            band = both.error_band[quantity]
            assert band is None or error <= band, (divisions, error, band)
            if len(earlier) == 1:
                assert band is not None and "too alike" not in check(both, f"error_band.{quantity}").message
        earlier[f"res_{i}"] = result
    said = check(result.confidence, f"error_band.{quantity}").message
    assert "the worst of" in said and "Mode by mode" in said and "for the lowest" not in said


def test_modes_are_named_as_the_result_counts_them():
    """The rigid-body motions of a free part come first in every list, so its first elastic mode is mode 7."""
    _, result = solve(study("modal", supports=[], modal=ModalOptions(n_modes=8)))
    assert "mode 8" in check(result.confidence, "error_band.higher_frequencies").message


def test_one_mode_has_no_higher_band_and_a_mode_without_a_band_leaves_none():
    _, result = solve(study("modal", modal=ModalOptions(n_modes=1)))
    assert set(result.confidence.error_band) == {"frequency"}
    both = higher_modes_band("higher_frequencies", {"mode 2": stated_band("x", 0.01), "mode 3": unknown_band("x", "it is not resolved")})
    assert both.band is None and both.how == "mode 3: it is not resolved" and both.parts == {"mode 2": 0.01}
    worst = higher_modes_band("higher_frequencies", {"mode 2": stated_band("x", 0.01), "mode 3": stated_band("x", 0.03)})
    assert worst.band == 0.03 and "the worst of 2, mode 3" in worst.summary and worst.summary.startswith("Higher frequencies within")
    settled_not = higher_modes_band("higher_frequencies", {"mode 2": unknown_band("x", "a"), "mode 3": unknown_band("x", "b", convergence="divergent")})
    assert settled_not.convergence == "divergent" and settled_not.how.startswith("mode 3: b")


def test_too_many_elements_times_modes_is_said(monkeypatch):
    monkeypatch.setattr(ev, "HIGHER_MODES_WORK", 100)
    _, result = solve(study("modal", modal=ModalOptions(n_modes=3)))
    assert result.confidence.error_band["frequency"] is not None and result.confidence.error_band["higher_frequencies"] is None
    assert "up to 100 elements times modes" in result.confidence.error_band_method["higher_frequencies"]


def test_the_lowest_frequency_of_a_free_part_from_calculix_is_an_elastic_one():
    """CalculiX does not mark the rigid-body motions; its 0.002 Hz were read as the lowest frequency of the part."""
    spec = study("modal", supports=[], modal=ModalOptions(n_modes=8))
    size, divisions = (0.1, 0.05, 0.02), (6, 4, 2)
    values = [ev.headline_values(solve(spec, divisions, size, backend=b, confidence=False)[1])["frequency"] for b in ("inhouse", "ccx")]
    assert values[0] > 1000 and values[1] == pytest.approx(values[0], rel=1e-3)


# ----------------------------------------------------------------------------- where the elastic estimate does not apply
def test_yielding_and_large_deformation_get_no_band_from_one_mesh():
    def nonlinear(load, **options):
        return study("nonlinear_static", loads=[force(0, 0, -load)], nonlinear=NonlinearOptions(**options))

    _, yielded = solve(nonlinear(2400.0, large_deformation=False), (8, 2, 2))
    assert yielded.summary["max_plastic_strain"] > 0 and yielded.confidence.error_band == {"stress": None, "displacement": None}
    assert "the material has yielded" in yielded.confidence.error_band_method["displacement"]
    _, elastic = solve(nonlinear(300.0, large_deformation=False), (8, 2, 2))
    assert elastic.summary["max_plastic_strain"] == 0 and elastic.confidence.error_band["displacement"] is not None
    _, large = solve(nonlinear(300.0, large_deformation=True), (8, 2, 2))
    assert large.confidence.error_band["displacement"] is None and "large deformation" in large.confidence.error_band_method["displacement"]


def test_a_mesh_series_still_gives_a_yielded_displacement_its_band_and_it_holds():
    spec = study("nonlinear_static", loads=[force(0, 0, -2400.0)], nonlinear=NonlinearOptions(large_deformation=False))
    truth = solve(spec, (24, 6, 6), confidence=False)[1].summary["max_displacement"]
    earlier = {"res_1": solve(spec, (6, 2, 2), confidence=False)[1]}
    mesh, result = solve(spec, (12, 4, 4), confidence=False)
    band = ev.card_for_result(mesh, spec, MATERIALS, result, earlier=earlier).error_band["displacement"]
    assert band is not None and abs(result.summary["max_displacement"] / truth - 1) <= band


def test_the_kinds_without_a_known_band_say_so_in_words():
    from fea.core.study import ThermalOptions, TransientOptions

    heat = study("thermal", thermal=[FixedTemperature(faces=F("x0"), temperature=400)],
                 thermal_options=ThermalOptions(transient=True, initial_temperature=300), transient=TransientOptions(duration=10.0))
    _, result = solve(heat)
    assert result.confidence.error_band["temperature"] is None and "transient" in result.confidence.error_band_method["temperature"]
    _, thin = solve(study("modal", modal=ModalOptions(n_modes=3)), (8, 1, 1))
    for quantity in ("frequency", "higher_frequencies"):
        assert "fewer than 2 elements through the thinnest wall" in thin.confidence.error_band_method[quantity]


# ----------------------------------------------------------------------------- two solvers on one mesh
@pytest.mark.parametrize(("spec", "quantities"), [
    (study(loads=[force(0, 0, -100)]), ["stress", "displacement"]),
    (study("modal", modal=ModalOptions(n_modes=3)), ["frequency", "higher_frequencies"]),
    (study("buckling", loads=[force(-1000, 0, 0)], buckling=BucklingOptions(n_modes=2)), ["buckling_factor", "higher_buckling_factors"]),
    (study("thermal", thermal=[FixedTemperature(faces=F("x0"), temperature=400), Convection(faces=F("x1"), coefficient=500, ambient_temperature=300)]), ["temperature"]),
])
def test_the_difference_of_two_solvers_is_added_to_the_band_of_the_mesh(spec, quantities):
    _, alone = solve(spec)
    seen = []
    _, both = solve(spec, compare_solvers=True, progress=lambda fraction, message="": seen.append(fraction))
    said = check(both.confidence, "solvers_compared")
    assert said.status == "info" and said.details["compared"] == quantities, said.message
    for quantity in quantities:
        gap = said.details["differences"][quantity]
        assert 0.0 <= gap < 2e-3, (quantity, gap)
        if alone.confidence.error_band[quantity] is not None:
            assert both.confidence.error_band[quantity] == pytest.approx(alone.confidence.error_band[quantity] + gap, rel=1e-6)
            assert "solver agreement" in both.confidence.error_band_method[quantity]
        else:  # agreement says nothing about the mesh: it does not turn an unknown band into a known one
            assert both.confidence.error_band[quantity] is None
    known = [f for f in seen if f is not None]
    assert known == sorted(known) and known[-1] == 1.0


def test_when_the_other_solver_refuses_the_card_says_which_and_why(monkeypatch):
    spec = study(loads=[force(0, 0, -100)])

    def refuses(*_, **__):
        raise NotSupportedError("CalculiX cannot take this", code="ccx_not_here")

    monkeypatch.setattr(runner, "_run_ccx", refuses)
    _, result = solve(spec, compare_solvers=True)
    said = check(result.confidence, "solvers_compared")
    assert said.status == "warn" and "CalculiX gave no result (ccx_not_here: CalculiX cannot take this)" in said.message
    assert said.details["code"] == "ccx_not_here" and "solver agreement" not in result.confidence.error_band_method["displacement"]
    assert result.steps and result.confidence.error_band["displacement"] == solve(spec)[1].confidence.error_band["displacement"]

    def cancelled(*_, **__):
        raise JobCancelled("stopped")

    monkeypatch.setattr(runner, "_run_ccx", cancelled)
    with pytest.raises(JobCancelled):
        solve(spec, compare_solvers=True)


def test_a_part_free_of_stress_is_not_compared_by_its_rounding_error():
    spec = study("thermal_stress", supports=[Frictionless(faces=F(n)) for n in ("x0", "y0", "z0")],
                 thermal=[FixedTemperature(faces=F("x0", "x1"), temperature=350)])
    _, result = solve(spec, compare_solvers=True)
    said = check(result.confidence, "solvers_compared")
    assert "stress" not in said.details["compared"] and "free of stress" in said.message and "displacement" in said.details["compared"]


def test_the_bands_with_two_solvers_hold_a_closed_form():
    """A bar pulled along its axis on sliding faces: u = F L / (A E), stress F / A."""
    spec = study(supports=[Frictionless(faces=F(n)) for n in ("x0", "y0", "z0")], loads=[force(1000.0, 0, 0)])
    _, result = solve(spec, compare_solvers=True)
    area = BAR[1] * BAR[2]
    top = np.linalg.norm([1000 * BAR[0] / (area * STEEL.youngs_modulus)] + [STEEL.poisson_ratio * 1000 / (area * STEEL.youngs_modulus) * BAR[1]] * 2)
    for key, quantity, truth in (("max_von_mises", "stress", 1000 / area), ("max_displacement", "displacement", top)):
        assert abs(result.summary[key] / truth - 1) <= result.confidence.error_band[quantity] < 0.01
