"""The proof that a study has no stress, the check of the solve, and the band beside a curved surface: what a review found missing.

Every case has an answer known without the solver under test: zero, a stress worked out by hand, the part at rest, or Lame's tube.
"""

import dataclasses

import numpy as np
import pytest
from test_card_measured_gates import F, check, study
from test_card_solver_error import (
    DIRECT,
    FLAT,
    ITERATIVE,
    SOLVERS,
    block_and_cube,
    heated,
    lame,
    moved,
    pressed_tube,
    solved,
    stretched_z,
    tube,
)
from test_card_zero_stress import BOX, SLIDING, STEEL, of_two, ring, soft

from fea.core.geometry import BodiesById, FacesById
from fea.core.mesh import Mesh
from fea.core.study import (
    Amplitude,
    Contact,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    InternalHeat,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TemperatureFromResult,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit.extras import EXTRA_OPTIONS
from fea.results.derive import von_mises
from fea.studies.evidence import _missed_traction, collect_evidence, peak_stress_evidence
from fea.studies.extras import ACTING_KEYS, TOUCHING_KEYS, acts_from_extra, can_touch
from fea.studies.gates import stress_peak_gate
from fea.studies.run import run_study
from fea.studies.stress_error import free_of_stress, share_nodes

HOT = STEEL.model_copy(update={"conductivity": 50.0})
BACKENDS = ["inhouse", pytest.param("ccx", marks=pytest.mark.ccx)]


def run(mesh, spec, materials, backend, **more):
    """The largest von Mises stress, whether the study shows it to be zero, and the stress check of the card."""
    spec = of_two(spec, materials).model_copy(update={"solver": SolverOptions(backend=backend, **(DIRECT if backend == "inhouse" else {}))})
    result = run_study(mesh, spec, materials, backend=backend, **more)
    step = result.steps[-1]
    return float(von_mises(step.node_fields["stress"]).max()), free_of_stress(mesh, spec, materials, step), check(result.confidence, "stress_peak")


def side_by_side(a: Mesh, b: Mesh) -> Mesh:
    """Two parts, body 1 with faces 1 to 6 and body 2 with faces 7 to 12."""
    return Mesh(nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + a.n_nodes]).astype(a.tets.dtype),
                tet_body=np.r_[a.tet_body, b.tet_body + 1].astype(a.tet_body.dtype), tris=np.vstack([a.tris, b.tris + a.n_nodes]).astype(a.tris.dtype),
                tri_face=np.r_[a.tri_face, b.tri_face + 6].astype(a.tri_face.dtype), tri_tet=np.r_[a.tri_tet, b.tri_tet + a.n_tets].astype(a.tri_tet.dtype),
                tri_local=np.r_[a.tri_local, b.tri_local])


def bonded_and_heated(*both) -> StudySpec:
    """Both parts slide on the planes ``both`` and body 1 on x0 if it is not among them; x1 of body 1 is bonded to x0 of body 2; 50 K."""
    ids = [BOX_FACES[n] + shift for n in both for shift in (0, 6)] + ([] if "y1" in both else [BOX_FACES["x0"]])
    return study("nonlinear_static", supports=[Frictionless(faces=FacesById(ids=ids))], loads=[heated((1, 2))],
                 contacts=[Contact(kind="bonded", faces_a=F("x1"), faces_b=FacesById(ids=[BOX_FACES["x0"] + 6]))])


# ----------------------------------------------------------------------------- the proof: bonds
@pytest.mark.ccx
@pytest.mark.parametrize(("gap", "least"), [(0.0, 0.0), (1e-6, 3e6), (1e-5, 3e7)])
def test_a_bond_that_closes_a_gap_is_a_stress(gap, least):
    """Quarter rings, 30 to 50 mm and from 50 mm plus the gap to 70 mm. The bond pulls the gap shut as the rings grow, which free expansion of
    each does not do: 3.3 MPa for 1 micrometre, ten times that for ten. The card called all three zero."""
    mesh = side_by_side(tube(0.05, 0.02, 0.02, (2, 4, 1)), tube(0.07, 0.02 - gap, 0.02, (2, 4, 1)))
    peak, free, told = run(mesh, bonded_and_heated("y0", "y1", "z0"), {1: STEEL, 2: STEEL}, "ccx")
    assert free == (gap == 0.0) and (told.status == "info") == (gap == 0.0)
    assert peak < 1.0 if gap == 0.0 else least < peak < 1.3 * least


@pytest.mark.ccx
def test_flat_bonded_faces_need_no_matching_nodes():
    mesh = side_by_side(box_mesh((0.05,) * 3, (3, 3, 3)), box_mesh((0.05,) * 3, (4, 4, 4), origin=(0.05, 0.0, 0.0)))
    peak, free, told = run(mesh, bonded_and_heated("y0", "z0"), {1: STEEL, 2: STEEL}, "ccx")
    assert free and peak < 1.0 and told.status == "info"


# ----------------------------------------------------------------------------- the proof: what stands in solver.extra
ACTS = {"explicit_initial_velocity": [1.0, 0.0, 0.0], "explicit_general_contact": True, "explicit_body_acceleration": [{"acceleration": [1e5, 0, 0]}],
        "explicit_rigid_walls": [{"point": [BOX[0] - 1e-5, 0, 0], "normal": [-1, 0, 0]}]}


def event(extra) -> StudySpec:
    return study("quasi_static", supports=SLIDING, loads=[], transient=TransientOptions(duration=1e-3, scheme="explicit"), extra=extra)


def test_the_keys_that_act_are_those_of_the_explicit_engine():
    assert set(ACTING_KEYS) == set(ACTS) and set(TOUCHING_KEYS) < set(ACTING_KEYS)
    # every key of the engine is here or sets how it computes: a new key has to be sorted into one of the two
    how = ("pressure", "material_model", "mass_scaling_dt", "quasi_static_steps", "dt_safety", "bulk_viscosity", "energy_", "store_ip_fields", "max_chunk_steps", "contact_")
    assert {key for key in EXTRA_OPTIONS if not key.removeprefix("explicit_").startswith(how)} == set(ACTING_KEYS)


@pytest.mark.parametrize("key", ACTING_KEYS)
def test_a_load_that_stands_in_the_extra_settings_is_a_load(key):
    mesh, materials = box_mesh(BOX, (3, 2, 2)), {1: STEEL}
    step = solved(mesh, study(supports=SLIDING), materials, confidence=False)[1].steps[-1]  # nothing acts: exactly zero
    spec = event({key: ACTS[key]})
    assert acts_from_extra(spec) == (key,) and can_touch(spec) == (key in TOUCHING_KEYS)
    assert free_of_stress(mesh, event({}), materials, step) and not free_of_stress(mesh, spec, materials, step)
    warm = event({key: ACTS[key]}).model_copy(update={"loads": [heated()]})
    assert free_of_stress(mesh, warm.model_copy(update={"solver": SolverOptions()}), materials, step) and not free_of_stress(mesh, warm, materials, step)


# ----------------------------------------------------------------------------- the proof: temperatures
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_little_heat_makes_a_stress_and_an_even_temperature_none(backend):
    """1 mW in the box makes a parabola of 0.8 mK: 800 Pa. A result file of CalculiX holds 343.150 for every node of it."""
    mesh, held = box_mesh(BOX, (3, 2, 2)), FixedTemperature(faces=F("x0"), temperature=343.15)
    spec = study("thermal_stress", supports=SLIDING, thermal=[held, InternalHeat(bodies=BodiesById(ids=[1]), power=1e-3)])
    peak, free, told = run(mesh, spec, {1: HOT}, backend)
    assert peak == pytest.approx(800.0, rel=0.1) and not free and told.status != "info"
    peak, free, told = run(mesh, study("thermal_stress", supports=SLIDING, thermal=[held]), {1: HOT}, backend)
    assert peak < 1.0 and free and told.status == "info"


@pytest.mark.parametrize("backend", BACKENDS)
def test_temperatures_of_a_result_are_judged_as_they_were_given(backend):
    """Even but for 0.05 mK, which 6 digits do not show: 43 Pa."""
    mesh, spec = box_mesh(BOX, (3, 2, 2)), study(supports=SLIDING, loads=[TemperatureFromResult(bodies=BodiesById(ids=[1]), result_id="heat")])
    even = np.full(mesh.n_nodes, 343.15)
    peak, free, _ = run(mesh, spec, {1: STEEL}, backend, temperatures={"heat": even + 5e-5 * (mesh.nodes[:, 0] / BOX[0]) ** 2})
    assert peak == pytest.approx(43.3, rel=0.02) and not free
    peak, free, _ = run(mesh, spec, {1: STEEL}, backend, temperatures={"heat": even})
    assert peak < 1.0 and free


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_static_study_takes_every_load_in_full_whatever_its_amplitude(backend):
    warm = heated().model_copy(update={"amplitude": "a"})
    spec = study(supports=SLIDING, loads=[warm], amplitudes=[Amplitude(name="a", points=[(0, 0), (1, 1)])])
    peak, free, told = run(box_mesh(BOX, (3, 2, 2)), spec, {1: STEEL}, backend)
    assert peak < 1.0 and free and told.status == "info"


# ----------------------------------------------------------------------------- the check of the solve
def warm_at(spec) -> StudySpec:
    """The same study as a thermal_stress one, at its reference temperature all over."""
    return StudySpec.model_validate({**spec.model_dump(), "type": "thermal_stress", "reference_temperature": 293.15,
                                     "thermal": [FixedTemperature(faces=F("z0"), temperature=293.15).model_dump()]})


def glued(spec) -> StudySpec:
    """The same study with a bond between faces that are one mesh already."""
    return spec.model_copy(update={"contacts": [Contact(kind="bonded", faces_a=F("x1"), faces_b=F("x1"))]})


@pytest.mark.parametrize("change", [warm_at, glued])
def test_the_solve_is_checked_with_temperatures_and_with_bonds_of_shared_nodes(change):
    """The block of ``test_card_solver_error``, moved by 0.1 m: 390 kPa instead of 12, which had a small error on the card in these two studies."""
    (_, wrong), (_, right) = (solved(FLAT, change(moved(0.1, Gravity())), {1: HOT}, o) for o in (ITERATIVE, DIRECT))
    peak = check(wrong.confidence, "stress_peak")
    assert peak.details["peak"] > 10 * check(right.confidence, "stress_peak").details["peak"]
    assert peak.status == "warn" and "cannot tell" in peak.message and wrong.confidence.error_band["stress"] is None
    assert check(right.confidence, "stress_peak").details["solve_error"] < 1e-2


def test_a_solve_that_cannot_be_checked_is_said_on_the_card():
    in_tension = study(supports=SLIDING, loads=[ForceLoad(faces=F("x1"), vector=(1e3, 0, 0))])
    for mesh, spec, singular in ((FLAT, moved(0.01, Gravity()), True), (box_mesh(BOX, (3, 2, 2)), in_tension, False)):
        spec, result = solved(mesh, spec, {1: STEEL}, confidence=False)
        step = result.steps[-1]
        assert "solve_not_checked" not in peak_stress_evidence(mesh, {1: STEEL}, step, spec).details
        del step.node_fields["reaction_force"]
        found = peak_stress_evidence(mesh, {1: STEEL}, step, spec)
        told, = found.checks("accurate")
        assert "solve_error" not in found.details and bool(found.singular) == singular
        assert "could not be checked: the result holds no reaction forces" in told.message
    assert not share_nodes(FLAT, Contact(kind="bonded", faces_a=F("x0"), faces_b=F("x1")))


def test_a_right_result_of_a_rough_solve_is_a_warning_about_the_solver():
    """A layer of 1 mm under a block that hangs in its own weight, moved by 20 mm: rho g h, right to 2.2 percent. The solve may have left 14
    percent, the mesh 3. The card failed it and asked for a finer mesh."""
    mesh = stretched_z(box_mesh((0.1, 0.05, 0.05), (6, 3, 3)), 0.05, 1e-3, 0.05 / 3)
    spec = study(supports=[Displacement(faces=F("x0"), ux=0.02), Frictionless(faces=F("y0", "z0"))], loads=[Gravity()])
    card = solved(mesh, spec, {1: STEEL}, ITERATIVE)[1].confidence
    peak = check(card, "stress_peak")
    off = abs(peak.details["peak"] / (STEEL.density * 9.80665 * 0.05) - 1)
    assert off < 0.05 and 0.1 < peak.details["solve_error"] < 0.2 and peak.value == peak.details["solve_error"]
    assert peak.status == "warn" and "the solver may have left" in peak.message and "a finer mesh does not help" in peak.message
    assert card.error_band["stress"] > off


def test_the_words_for_an_error_of_the_solver_and_for_a_wider_reading():
    solver = stress_peak_gate(1e4, "", 0.03, solve_error=0.15)
    assert solver.status == "warn" and solver.value == 0.15 and "Refine" not in solver.message
    assert stress_peak_gate(1e4, "", 0.03, solve_error=0.04).status == "pass"
    assert stress_peak_gate(1e4, "", 0.12, solve_error=0.15).status == "fail"  # an error of the mesh that fails by itself still fails
    wider = stress_peak_gate(1e4, "", 0.03, cautious_error=0.4)
    assert wider.status == "warn" and wider.value == 0.4 and "wider of two readings" in wider.message
    assert stress_peak_gate(1e4, "", 0.03, cautious_error=0.04).status == "pass" and stress_peak_gate(1e4, "", 0.12, cautious_error=0.4).status == "fail"


@pytest.mark.parametrize("tolerance", [1e-10, 1e-8, 1e-6])
def test_a_missing_reaction_is_not_hidden_by_what_an_iterative_solve_may_leave(tolerance):
    """100 N on a rubber cube beside a heated steel block. The allowance was 0.5, 44 and 7,400 N at these tolerances, so at the last one a
    reaction that was missing altogether was "a small load beside large thermal forces"."""
    low, high = (FacesById(ids=[BOX_FACES[n] + 6]) for n in ("z0", "z1"))
    mesh, materials = block_and_cube(0.1), {1: STEEL, 2: soft(1e6)}
    spec = study(supports=[*SLIDING, Fixed(faces=low)], loads=[heated(), ForceLoad(faces=high, vector=(0, 0, -100.0))])
    spec, result = solved(mesh, spec, materials, {**ITERATIVE, "tolerance": tolerance}, confidence=False)
    step, cube = result.steps[-1], mesh.nodes[:, 0] > 1.5
    kept = step.node_fields["reaction_force"].copy()
    for share, status in ((1.0, ("pass", "warn")), (0.5, ("fail",)), (0.0, ("fail",)), (2.0, ("fail",))):
        step.node_fields["reaction_force"] = np.where(cube[:, None], share * kept, kept)
        assert collect_evidence(mesh, spec, materials, result).equilibrium.checks()[0].status in status, share


# ----------------------------------------------------------------------------- the band at a loaded or free curved surface
@pytest.mark.parametrize(("inner", "divisions", "nu", "pressure"), [
    (0.83, (5, 8, 1), 0.4, (1e6, 0.0)), (0.81, (5, 6, 1), 0.49, (1e6, 0.0)), (0.918, (5, 10, 1), 0.4, (1e6, 0.0)), (0.915, (3, 4, 1), 0.3, (1e6, 0.0)),
    (0.928, (5, 3, 1), 0.4999, (1e6, 0.0)), (0.864, (5, 10, 1), 0.4, (0.0, 1e6)), (0.851, (5, 4, 1), 0.4, (4.16e6, 1e7)), (0.53, (2, 10, 1), 0.499, (9e5, 1e7)),
    (0.517, (2, 12, 1), 0.4999, (1e6, 0.0)),
])
def test_the_band_at_the_wall_of_a_pressed_tube_holds_lame(inner, divisions, nu, pressure):
    """All nine had a band below their true error, by up to 2.8 times, and seven of them a pass."""
    peak, band, truth = pressed_tube(inner, divisions, nu, *pressure)
    off = abs(peak.details["peak"] / truth - 1)
    assert band is not None and off < band and (peak.status != "pass" or off < 0.05)


@pytest.mark.ccx
def test_the_same_band_holds_for_calculix():
    spec = study(supports=[Frictionless(faces=F("y0", "y1", "z0", "z1"))], loads=[PressureLoad(faces=F("x0"), magnitude=1e6)])
    material = soft(1e7, 0.4)
    peak, _, told = run(tube(1.0, 0.082, 0.2, (5, 10, 1)), spec, {1: material}, "ccx")
    assert abs(peak / lame(0.918, 1e6, 0.0, 0.4) - 1) < told.details["error_at_peak"] / 0.73


@pytest.mark.parametrize("options", SOLVERS)
def test_a_flat_part_that_is_exact_is_not_warned_about_its_surface(options):
    """A bar in tension: every face is free or carries the load as given, and the mesh holds the answer."""
    spec = study(supports=SLIDING, loads=[ForceLoad(faces=F("x1"), vector=(1e3, 0, 0)), PressureLoad(faces=F("y1"), magnitude=1e5)])
    peak = check(solved(box_mesh(BOX, (3, 2, 2)), spec, {1: STEEL}, options)[1].confidence, "stress_peak")
    assert peak.status == "pass" and peak.value < 1e-6 and peak.details.get("missed_traction", 0.0) < 1e-6


def test_a_surface_is_only_asked_where_its_load_is_known():
    mesh, materials = box_mesh(BOX, (3, 2, 2)), {1: STEEL}
    load = ForceLoad(faces=F("x1"), vector=(1e3, 0, 0))

    def asked(spec, node, solved_as=None):
        step = solved(mesh, solved_as or spec, materials, confidence=False)[1].steps[-1]
        return _missed_traction(mesh, spec, materials, step, step.node_fields["stress"], node, np.flatnonzero((mesh.tets == node).any(axis=1)))

    def at(*point) -> int:
        return int(np.argmin(np.linalg.norm(mesh.nodes - point, axis=1)))

    pulled = study(supports=SLIDING, loads=[load])
    assert asked(pulled, at(BOX[0], 0.03, 0.02)) < 1.0 and asked(pulled, at(BOX[0], BOX[1], BOX[2])) < 1.0  # Pa, beside 417 kPa
    assert asked(pulled, at(0, 0.03, 0.02)) is None  # inside a support
    sheared = study(supports=[Fixed(faces=F("x0"))], loads=[ForceLoad(faces=F("x1"), vector=(0, 1e3, 0))])
    assert asked(sheared, at(BOX[0], BOX[1], 0.02)) is None  # a shear that ends at a free edge: no stress gives both
    assert asked(study(supports=SLIDING), at(BOX[0], 0.03, 0.02), solved_as=pulled) is None  # the load that acts is not in the study


def test_a_curved_part_with_a_bond_or_two_bodies_is_not_asked():
    mesh = ring((2, 3, 1))
    two = dataclasses.replace(mesh, tet_body=np.where(mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 2] > 0.1, 2, 1).astype(mesh.tet_body.dtype))
    spec = study(supports=[Frictionless(faces=F("y0", "y1", "z0", "z1"))], loads=[PressureLoad(faces=F("x0"), magnitude=1e6)])
    materials = {1: STEEL, 2: STEEL}
    spec, result = solved(two, spec, materials, confidence=False)
    found = peak_stress_evidence(two, materials, result.steps[-1], spec)
    shared = len(np.unique(two.tet_body[(two.tets == found.location["node"]).any(axis=1)])) > 1
    assert ("missed_traction" in found.details) == (not shared)
