"""What the solver itself leaves in a stress: the card calls it zero only where the study shows it, and says when it cannot tell.

A size of a stress below which it is "rounding" does not exist: a real 6 kPa in steel on foam is smaller than the error of 400 kPa in a block
moved by 0.1 m. Two things are used instead: the study itself (no load, and supports that fit the free expansion), and the balance of forces at
the nodes. Every case here has a known answer: zero, the same part at rest, or Lame's tube.
"""

import dataclasses

import numpy as np
import pytest
from test_card_measured_gates import F, check, study
from test_card_zero_stress import BOX, SLIDING, STEEL, of_two, soft, two_bodies

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import (
    Contact,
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
from fea.fem.recovery import strain_stress_ip
from fea.results.derive import von_mises
from fea.studies.evidence import SOLVE_LIMIT, collect_evidence, solver_bands
from fea.studies.gates import equilibrium_gate, stress_peak_gate
from fea.studies.run import run_study
from fea.studies.stress_error import free_of_stress

DIRECT = {"linear_solver": "mumps", "device": "cpu"}
ITERATIVE = {"linear_solver": "pcg_amg", "device": "cpu"}
FP32 = {"linear_solver": "cudss", "device": "gpu", "extra": {"small_system_dofs": 0, "gpu_solve_min_dofs": 0}}
SOLVERS = [pytest.param(DIRECT, id="direct"), pytest.param(ITERATIVE, id="iterative"), pytest.param(FP32, id="fp32", marks=pytest.mark.gpu)]


def solved(mesh, spec, materials, options=DIRECT, **more):
    spec = of_two(spec, materials).model_copy(update={"solver": SolverOptions(backend="inhouse", **options)})
    return spec, run_study(mesh, spec, materials, backend="inhouse", **more)


def heated(bodies=(1,), by=50.0):
    return TemperatureChange(bodies=BodiesById(ids=list(bodies)), delta=by)


def moved(by, *loads):
    return study(supports=[Displacement(faces=F("z0"), ux=by, uy=0, uz=0)], loads=list(loads))


def stretched_z(mesh, height, low, base) -> Mesh:
    """The box with its lowest layer of elements, ``base`` high, squeezed to ``low``."""
    x = mesh.nodes.copy()
    z = x[:, 2]
    x[:, 2] = np.where(z <= base * (1 + 1e-9), z * low / base, low + (z - base) * (height - low) / (height - base))
    return dataclasses.replace(mesh, nodes=x)


FLAT = stretched_z(box_mesh((0.1, 0.05, 0.05), (6, 3, 3)), 0.05, 5e-5, 0.05 / 3)
MOUNT = two_bodies(box_mesh((0.1, 0.1, 0.1), (4, 4, 10)), lambda c: c[:, 2] > 0.06)


def tube(outer, wall, length, divisions) -> Mesh:
    """A quarter of a tube along z: faces x0 inside, x1 outside, y0 and y1 the cuts."""
    box = box_mesh((1.0, 1.0, length), divisions)
    x, y, z = box.nodes.T
    r, a = outer - wall + wall * x, 0.5 * np.pi * y
    return dataclasses.replace(box, nodes=np.column_stack([r * np.cos(a), r * np.sin(a), z]))


# ----------------------------------------------------------------------------- a real stress is never called zero
@pytest.mark.parametrize("options", SOLVERS)
def test_steel_on_foam_is_judged_whatever_the_solver(options):
    """100 x 100 x 40 mm steel on 60 mm of foam of 10 kPa: 7.7 kPa, right to 1e-6, and called "what rounding leaves" with ``pcg_amg``."""
    materials = {1: STEEL, 2: soft(1e4, 0.3)}
    spec = study(supports=[Fixed(faces=F("z0"))], loads=[Gravity()])
    ours = solved(MOUNT, spec, materials)[1]
    spec, result = solved(MOUNT, spec, materials, options)
    peak, truth = check(result.confidence, "stress_peak"), check(ours.confidence, "stress_peak").details["peak"]
    assert not {"zero_within"} & set(peak.details) and peak.value is not None and peak.details["solve_error"] < 1e-3
    assert peak.details["peak"] == pytest.approx(truth, rel=1e-5) and 6e3 < truth < 1e4
    assert result.confidence.error_band["stress"] is not None and result.confidence.error_band["displacement"] is not None
    bands, missing = solver_bands(MOUNT, spec, materials, ours, result, "the direct solver", "the other one")
    assert missing == "" and {b.quantity for b in bands} == {"stress", "displacement"}


@pytest.mark.parametrize(("mesh", "by"), [(FLAT, 0.1), (tube(0.03, 5e-4, 0.06, (1, 8, 8)), 0.1), (box_mesh((0.01, 0.01, 0.5), (1, 1, 40)), 1.0)],
                         ids=["flat layer", "thin open tube", "rod"])
def test_a_flat_element_or_a_thin_wall_does_not_make_a_real_stress_zero(mesh, by):
    """Moved by 0.1 to 1 m under its own weight: the stress of the part at rest, 12 kPa in the block, where the floor was 17 kPa."""
    at_rest, away = (solved(mesh, study(supports=[Displacement(faces=F("z0"), ux=d, uy=0, uz=0)], loads=[Gravity()]), {1: STEEL})[1] for d in (0.0, by))
    peaks = [check(r.confidence, "stress_peak") for r in (at_rest, away)]
    assert all("zero_within" not in p.details for p in peaks)
    a, b = (von_mises(r.steps[-1].node_fields["stress"]) for r in (at_rest, away))
    assert np.abs(a - b).max() / a.max() < peaks[1].details["solve_error"]  # what the card says of it covers what it is


def test_an_iterative_answer_that_is_all_error_is_neither_a_stress_nor_zero():
    """The same block, 0.1 m, ``pcg_amg`` at its default tolerance: 390 kPa instead of 12, with a residual of 8e-11 and a small error estimate."""
    spec, wrong = solved(FLAT, moved(0.1, Gravity()), {1: STEEL}, ITERATIVE)
    peak, card = check(wrong.confidence, "stress_peak"), wrong.confidence
    assert peak.details["peak"] > 10 * 12e3 and peak.details["solve_error"] > SOLVE_LIMIT
    assert peak.status == "warn" and peak.value is None and "cannot tell" in peak.message and "zero_within" not in peak.details
    assert card.error_band["stress"] is None
    assert card.error_band["displacement"] is None and "do not balance" in card.error_band_method["displacement"]
    right = solved(FLAT, moved(0.1, Gravity()), {1: STEEL})[1]
    bands, missing = solver_bands(FLAT, spec, {1: STEEL}, right, wrong, "the direct solver", "the iterative one")
    assert "that of the iterative one cannot be told from the error of the solve" in missing and [b.quantity for b in bands] == ["displacement"]


# ----------------------------------------------------------------------------- a true zero is known, whatever is left of it
@pytest.mark.parametrize("tolerance", [1e-10, 1e-8, 1e-6])
@pytest.mark.parametrize(("mesh", "materials"), [
    (box_mesh(BOX, (5, 3, 2)), {1: soft(1e7, 0.499)}),
    (box_mesh(BOX, (5, 3, 2)), {1: soft(1e7, 0.4999)}),
    (box_mesh((0.1, 0.06, 1e-4), (10, 6, 1)), {1: STEEL}),
    (box_mesh((0.1, 0.06, 1e-5), (10, 6, 1)), {1: STEEL}),
    (box_mesh((0.5, 0.01, 0.01), (50, 1, 1)), {1: STEEL}),
    (two_bodies(box_mesh(BOX, (10, 6, 4)), lambda c: c[:, 0] > 0.05), {1: STEEL, 2: soft(1e9)}),
], ids=["nu 0.499", "nu 0.4999", "plate of 0.1 mm", "foil of 0.01 mm", "long bar", "two materials"])
def test_a_part_that_expands_freely_fails_nothing_at_any_tolerance(mesh, materials, tolerance):
    """What is left goes up to 6.6 kPa at a tolerance of 1e-6. The peak failed, and so did a "force imbalance" of nothing."""
    spec = study(supports=SLIDING, loads=[heated(materials)])
    card = solved(mesh, spec, materials, {**ITERATIVE, "tolerance": tolerance})[1].confidence
    peak, balance = check(card, "stress_peak"), check(card, "equilibrium")
    assert peak.status == "info" and peak.details["zero_within"] == "rounding" and "rounding and the solver leave" in peak.message
    assert balance.status == "pass" and "rounding error" in balance.message
    assert card.error_band["stress"] is None and "free of stress" in card.error_band_method["displacement"]


@pytest.mark.parametrize("options", SOLVERS)
@pytest.mark.parametrize("nu", [0.3, 0.4999])
def test_a_part_that_is_only_moved_is_free_of_stress(nu, options):
    materials = {1: soft(2e11, nu)}
    peak = check(solved(FLAT, moved(0.1), materials, options)[1].confidence, "stress_peak")
    assert peak.status == "info" and peak.details["zero_within"] == "rounding" and peak.details["peak"] > 0.0


# ----------------------------------------------------------------------------- the proof itself
def ask(spec, mesh=None, materials=None, **meta):
    mesh, materials = box_mesh(BOX, (3, 2, 2)) if mesh is None else mesh, materials or {1: STEEL}
    spec, result = solved(mesh, spec, materials, confidence=False, **meta)
    peak = float(von_mises(result.steps[-1].node_fields["stress"]).max())
    return free_of_stress(mesh, spec, materials, result.steps[-1]), peak


def ramp(**gradient):
    return LinearTemperature(bodies=BodiesById(ids=[1]), temperature=343.15, gradient=tuple(gradient.get(k, 0.0) for k in "xyz"))


POINTS = [Displacement(faces=F("x0"), ux=0.0), Displacement(faces=F("y0"), uy=0.0), Displacement(faces=F("z0"), uz=0.0)]


@pytest.mark.parametrize(("spec", "free"), [
    (study(supports=POINTS, loads=[heated()]), True),
    (study(supports=[*POINTS, Displacement(faces=F("x1"), ux=1.2e-5 * 50.0 * BOX[0])], loads=[heated()]), True),  # moved just as it expands
    (study(supports=[*POINTS, Displacement(faces=F("x1"), ux=1.2e-5 * 50.0 * BOX[0] * 1.001)], loads=[heated()]), False),
    (study(supports=[*POINTS, Displacement(faces=F("x1"), ux=0.0)], loads=[heated()]), False),
    (study(supports=[Fixed(faces=F("x0"))], loads=[heated()]), False),
    (study(supports=[Fixed(faces=F("x0"))]), True),
    (study(supports=[Displacement(faces=F("x0", "x1"), ux=1.0, uy=0, uz=0)]), True),
    (study(supports=[Displacement(faces=F("x0"), ux=1.0, uy=0, uz=0), Displacement(faces=F("x1"), ux=1.0 + 1e-10, uy=0, uz=0)]), False),
    (study(supports=[Displacement(faces=F("x0"), ux=0, uy=0, uz=0), Displacement(faces=F("x1"), uy=0.001)]), False),  # bent
    (study(supports=[Displacement(faces=F("x0"), ux=0), Displacement(faces=F("y0"), uy=0), Displacement(faces=F("z0"), uz=0)], loads=[ramp(z=100.0)]), False),
    (study(supports=SLIDING, loads=[heated(), ForceLoad(faces=F("x1"), vector=(1e-3, 0, 0))]), False),
], ids=["free", "helped", "helped too far", "held in length", "one end fixed", "nothing acts", "carried", "stretched by 1e-10 m", "bent", "ramp, held flat", "a small force"])
def test_a_stress_is_zero_only_where_the_study_shows_it(spec, free):
    shown, peak = ask(spec)
    assert shown == free
    assert peak < 1.0 if free else peak > 0.3  # Pa; the solver agrees: it leaves up to 0.01 Pa of nothing


def test_a_stress_that_the_study_has_no_cause_for_is_not_called_zero():
    """A result can hold loads that the study does not name (a caller's own nodal forces): then the study shows nothing."""
    mesh, spec = box_mesh(BOX, (3, 2, 2)), study(supports=[Fixed(faces=F("x0"))])
    step = solved(mesh, study(supports=spec.supports, loads=[ForceLoad(faces=F("x1"), vector=(1.0, 0, 0))]), {1: STEEL}, confidence=False)[1].steps[-1]
    assert not free_of_stress(mesh, spec, {1: STEEL}, step)


def test_a_linear_temperature_curves_a_free_part_without_stress():
    """With the strain c + g . r the shape is c r + (g . r) r - g |r|^2 / 2 (r from any point), by hand: every shear strain of it is zero and every
    direct strain is c + g . r. The supports along y = 0 and z = 0 fit it for a gradient along x, and one along x = 0 does not."""
    mesh, spec, r = box_mesh(BOX, (3, 2, 2)), study(supports=SLIDING[1:], loads=[ramp(x=100.0)]), box_mesh(BOX, (3, 2, 2)).nodes
    c, g = 1.2e-5 * 50.0, np.array([1.2e-5 * 100.0, 0.0, 0.0])
    shape = c * r + (r @ g)[:, None] * r - 0.5 * np.outer((r * r).sum(axis=1), g)
    _, stress = strain_stress_ip(mesh, {1: STEEL}, shape.ravel(), delta_t_nodal=50.0 + 100.0 * r[:, 0])
    assert np.abs(stress).max() < 1e-3  # Pa; held flat at x = 0 the same part carries over a kilopascal
    step = solved(mesh, study(supports=SLIDING, loads=[ramp(x=100.0)]), {1: STEEL}, confidence=False)[1].steps[-1]
    assert free_of_stress(mesh, spec, {1: STEEL}, step)
    assert not free_of_stress(mesh, study(supports=SLIDING, loads=[ramp(x=100.0)]), {1: STEEL}, step)
    assert not free_of_stress(mesh, study(supports=SLIDING[:2], loads=[ramp(x=100.0)]), {1: STEEL}, step)
    curved = dataclasses.replace(mesh, nodes=np.column_stack([r[:, 0], r[:, 1], r[:, 2] * (1 + r[:, 0])]))  # sides that are not straight
    assert not free_of_stress(curved, study(supports=SLIDING[1:], loads=[ramp(x=100.0)]), {1: STEEL}, step)


def test_two_materials_that_expand_differently_are_not_free_of_stress():
    other = soft(1e9).model_copy(update={"thermal_expansion": 2e-4})
    mesh = two_bodies(box_mesh(BOX, (4, 2, 2)), lambda c: c[:, 0] < 0.05)
    assert ask(study(supports=SLIDING, loads=[heated((1, 2))]), mesh, {1: STEEL, 2: soft(1e9)})[0]
    assert not ask(study(supports=SLIDING, loads=[heated((1, 2))]), mesh, {1: STEEL, 2: other})[0]
    assert not ask(study(supports=SLIDING, loads=[heated((1,))]), mesh, {1: STEEL, 2: soft(1e9)})[0]


def test_the_temperatures_of_another_result_are_read_from_the_step():
    mesh = box_mesh(BOX, (3, 2, 2))
    spec = study(supports=SLIDING, loads=[TemperatureFromResult(bodies=BodiesById(ids=[1]), result_id="heat")])
    even = np.full(mesh.n_nodes, 343.15)
    assert ask(spec, temperatures={"heat": even})[0]
    assert not ask(spec, temperatures={"heat": even + 100.0 * mesh.nodes[:, 0] ** 2 / BOX[0] ** 2})[0]


def test_a_study_with_sliding_contact_is_never_shown_to_be_free():
    mesh = two_bodies(box_mesh(BOX, (4, 2, 2)), lambda c: c[:, 0] < 0.05)
    materials = {1: STEEL, 2: STEEL}
    spec, result = solved(mesh, study(supports=SLIDING, loads=[heated((1, 2))]), materials, confidence=False)
    touching = spec.model_copy(update={"contacts": [Contact(kind="frictionless", faces_a=F("x1"), faces_b=F("x0"))]})
    assert free_of_stress(mesh, spec, materials, result.steps[-1]) and not free_of_stress(mesh, touching, materials, result.steps[-1])


# ----------------------------------------------------------------------------- the balance of a small load beside large thermal forces
def block_and_cube(size) -> Mesh:
    """A steel block of 1 m, body 1 with faces 1 to 6, and a separate cube beside it, body 2 with faces 7 to 12."""
    a, b = box_mesh((1.0, 1.0, 1.0), (4, 4, 4)), box_mesh((size,) * 3, (2, 2, 2), origin=(2.0, 0.0, 0.0))
    return Mesh(nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + a.n_nodes]).astype(a.tets.dtype),
                tet_body=np.r_[a.tet_body, b.tet_body + 1].astype(a.tet_body.dtype), tris=np.vstack([a.tris, b.tris + a.n_nodes]).astype(a.tris.dtype),
                tri_face=np.r_[a.tri_face, b.tri_face + 6].astype(a.tri_face.dtype), tri_tet=np.r_[a.tri_tet, b.tri_tet + a.n_tets].astype(a.tri_tet.dtype),
                tri_local=np.r_[a.tri_local, b.tri_local])


@pytest.mark.parametrize("options", SOLVERS)
@pytest.mark.parametrize("size", [0.01, 0.001])
def test_a_small_load_beside_a_large_heated_part_is_not_called_out_of_balance(size, options):
    """1 kPa on a rubber cube: 0.1 N and 0.001 N beside thermal forces of 1e9 N in the block. The card failed it with ``pcg_amg``."""
    low, high = (FacesById(ids=[BOX_FACES[n] + 6]) for n in ("z0", "z1"))
    spec = study(supports=[*SLIDING, Fixed(faces=low)], loads=[heated(), PressureLoad(faces=high, magnitude=1000.0)])
    card = solved(block_and_cube(size), spec, {1: STEEL, 2: soft(1e6)}, options)[1].confidence
    balance = check(card, "equilibrium")
    assert balance.status in ("pass", "warn") and "No load is applied" not in balance.message
    assert balance.status == "pass" or "cannot be judged more finely" in balance.message
    assert options is not DIRECT or size < 0.01 or balance.status == "pass"
    assert "zero_within" not in check(card, "stress_peak").details and check(card, "stress_peak").details["peak"] == pytest.approx(1259.0, rel=0.01)


@pytest.mark.parametrize("load", [100.0, 0.001])
@pytest.mark.parametrize("wrong", [1.01, 0.5])
def test_a_real_imbalance_of_a_heated_part_still_fails(load, wrong):
    mesh = box_mesh(BOX, (5, 3, 2))
    spec, result = solved(mesh, study(supports=SLIDING, loads=[heated(), ForceLoad(faces=F("x1"), vector=(load, 0, 0))]), {1: STEEL}, confidence=False)
    assert check_balance(mesh, spec, result).status == "pass"
    result.steps[-1].node_fields["reaction_force"] = result.steps[-1].node_fields["reaction_force"] * wrong
    assert check_balance(mesh, spec, result).status == "fail"


def check_balance(mesh, spec, result):
    return collect_evidence(mesh, spec, {1: STEEL}, result).equilibrium.checks()[0]


def test_a_force_that_nobody_applied_to_a_free_heated_part_fails():
    mesh = box_mesh(BOX, (5, 3, 2))
    spec, result = solved(mesh, study(supports=SLIDING, loads=[heated()]), {1: STEEL}, ITERATIVE, confidence=False)
    result.steps[-1].node_fields["reaction_force"][0] += (1.0, 0.0, 0.0)
    assert check_balance(mesh, spec, result).status == "fail"


def test_the_words_of_the_two_gates():
    small = dict(applied_resultant=(1.0, 0, 0), reaction_resultant=(-0.9, 0, 0))
    assert equilibrium_gate(**small, round_off=0.05).status == "fail"
    known = equilibrium_gate(**small, round_off=0.2)
    assert known.status == "warn" and "cannot be judged more finely than 0.2 N" in known.message
    turned = equilibrium_gate((1.0, 0, 0, 0, 0, 0), (-0.9, 0, 0, 0, 0, 0.5), length_scale=1.0, round_off=0.2)
    assert turned.status == "fail"  # the moment is 2.5 times what the solver can leave
    assert equilibrium_gate((0, 0, 0), (0.1, 0, 0), reference_magnitude=0.1, round_off=0.2, loaded=True).status == "warn"
    for kind, status in (("point", "fail"), ("support", "warn")):
        plain, more = (stress_peak_gate(1e4, "", 0.002, True, singular_kind=kind, unsolved=u) for u in (None, 0.4))
        assert plain.status == more.status == status and "change it by 40 percent" in more.message
    assert stress_peak_gate(1e4, "", 0.002, unsolved=0.4).status == "warn"


# ----------------------------------------------------------------------------- beside a large pressure
def lame(inner, pressure_in, pressure_out, nu) -> float:
    """Von Mises stress at the bore of a tube of outer radius 1 in plane strain (Lame)."""
    a = (pressure_in * inner**2 - pressure_out) / (1 - inner**2)
    b = (pressure_in - pressure_out) / (1 - inner**2)
    radial, hoop = a - b, a + b
    axial = nu * (radial + hoop)
    return float(np.sqrt(((radial - hoop) ** 2 + (hoop - axial) ** 2 + (axial - radial) ** 2) / 2))


def pressed_tube(inner, divisions, nu, pressure_in, pressure_out=1e7, wide=0.2):
    rubber = Material(name="rubber", youngs_modulus=1e7, poisson_ratio=nu, density=1100.0)
    loads = [PressureLoad(faces=F(f), magnitude=p) for f, p in (("x0", pressure_in), ("x1", pressure_out)) if p]
    card = solved(tube(1.0, 1.0 - inner, wide, divisions), study(supports=[Frictionless(faces=F("y0", "y1", "z0", "z1"))], loads=loads), {1: rubber})[1].confidence
    return check(card, "stress_peak"), card.error_band["stress"], lame(inner, pressure_in, pressure_out, nu)


@pytest.mark.parametrize(("inner", "divisions", "nu", "share"), [
    (0.6, (2, 4, 1), 0.4999, 0.0023), (0.446, (1, 7, 1), 0.499, 0.0221), (0.363, (3, 4, 1), 0.499, 0.0177), (0.452, (3, 9, 1), 0.4999, 0.0087),
    (0.361, (3, 9, 1), 0.4999, 0.0049), (0.309, (3, 9, 1), 0.499, 0.0033), (0.524, (4, 3, 1), 0.4999, 0.0021), (0.34, (2, 7, 1), 0.49, 0.0256),
    (0.823, (2, 3, 1), 0.499, 0.0015),
])
def test_a_small_stress_beside_a_large_pressure_is_judged_by_its_own_error(inner, divisions, nu, share):
    """10 MPa outside and a little less inside. The error was a share of the pressure: 1.1 percent and a pass where the stress was 13 percent off."""
    peak, band, truth = pressed_tube(inner, divisions, nu, 1e7 * (1 - share * (1 - inner**2) / np.sqrt(3)))
    off = abs(peak.details["peak"] / truth - 1)
    assert off > 0.05 and peak.status in ("warn", "fail")
    assert band is None or band > off
    assert band is not None or peak.value is None or peak.value > 0.3


@pytest.mark.parametrize("nu", [0.3, 0.4])
@pytest.mark.parametrize(("inner", "divisions"), [(0.5, (3, 8, 1)), (0.7, (2, 8, 1)), (0.68, (3, 8, 1))])
def test_an_ordinary_tube_keeps_its_small_error(inner, divisions, nu):
    peak, band, truth = pressed_tube(inner, divisions, nu, 1e6, 0.0)
    off = abs(peak.details["peak"] / truth - 1)
    assert peak.status == "pass" and off < band < 0.05
