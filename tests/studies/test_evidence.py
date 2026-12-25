"""Evidence for the confidence card on small problems that are really solved.

Every case builds a resolved study, solves it with finished pieces (stiffness and load assembly, the
constraint map, SciPy's sparse solver, stress recovery, the thermal system), puts the fields in a ``ResultSet``
by hand and lets ``fea.studies.evidence`` measure what the gates need.
"""

import json
import math

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from fea.cooling.study import run_cooling_study
from fea.core.geometry import (
    BodiesById,
    BodyInfo,
    FaceInfo,
    FacesById,
    GateCheck,
    GateReport,
    GeometryModel,
    HealingRecord,
)
from fea.core.materials import get_material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.results import Assumption, Check, Provenance, ResultSet, ResultStep
from fea.core.study import (
    BucklingOptions,
    Contact,
    Convection,
    CoolingEnvironment,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    HeatFlow,
    InternalHeat,
    MaterialAssignment,
    ModalOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TemperatureChange,
    ThermalOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import recovery, thermal
from fea.fem.assembly import assemble_stiffness
from fea.fem.constraints import build_constraints
from fea.fem.loads import assemble_loads
from fea.results import singular
from fea.studies import evidence
from fea.studies.confidence import attach, card_from_result, card_text, headline
from fea.studies.errorband import convergence_band
from fea.studies.evidence import card_for_result, collect_evidence
from fea.studies.gates import DEFAULTS, GateDefaults
from fea.studies.run import run_study
from fea.verify.analytic import cantilever_beam, cylinder_conduction

STEEL = get_material("steel")
MATERIALS = {1: STEEL}
#: A geometry report with nothing to say, for meshes that never had CAD behind them.
CLEAN = GateReport(passed=True, checks=[GateCheck(code="closed", severity="fail", passed=True, message="closed")])
L_FACES = {"x0": 1, "x2": 2, "y0": 3, "y2": 4, "z0": 5, "z1": 6, "notch_x": 7, "notch_y": 8}


# ----------------------------------------------------------------------------- building blocks
def faces(*names: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[n] for n in names])


def l_faces(*names: str) -> FacesById:
    return FacesById(ids=[L_FACES[n] for n in names])


def static_study(name: str, supports, loads, **more) -> StudySpec:
    return StudySpec(name=name, type="static", materials=[MaterialAssignment(material="steel")], supports=supports,
                     loads=loads, **more)


def solve_static(mesh: Mesh, study: StudySpec, *, delta_t: float | None = None) -> ResultSet:
    """Solve a linear static study and store what a solver path stores: u, reactions, stress, the residual."""
    K = assemble_stiffness(mesh, MATERIALS)
    f = assemble_loads(mesh, study, MATERIALS)
    constraints = build_constraints(mesh, study)
    K_ff, f_f = constraints.reduce(K, f)
    u_f = spla.spsolve(K_ff.tocsc(), f_f)
    u = constraints.expand(u_f)
    residual = float(np.linalg.norm(K_ff @ u_f - f_f) / np.linalg.norm(f_f))
    shape = u.reshape(-1, 3)
    dt = None if delta_t is None else np.full(mesh.n_nodes, delta_t)
    stress, strain = recovery.nodal_stress(mesh, MATERIALS, shape, delta_t_nodal=dt)
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, shape, delta_t_nodal=dt)
    step = ResultStep(index=0, kind="static", value=1.0, elem_fields={"stress_ip": stress_ip},
                      node_fields={"displacement": shape, "reaction_force": constraints.reactions(K, u, f),
                                   "stress": stress, "strain": strain})
    provenance = Provenance(backend="test", linear_solver="superlu", precision="double", device="cpu",
                            residual=residual, n_nodes=mesh.n_nodes, n_elements=mesh.n_tets, n_dof=mesh.n_dof)
    return ResultSet(study=study.model_dump(mode="json"), steps=[step], provenance=provenance)


def card_of(mesh: Mesh, study: StudySpec, result: ResultSet, **more):
    more.setdefault("geometry", CLEAN)
    return card_for_result(mesh, study, MATERIALS, result, thickness_device="numpy", **more)


def by_name(card) -> dict[str, Check]:
    return {c.name: c for c in card.checks}


def l_shape(n: int, thickness: float = 0.5) -> Mesh:
    """An L-shaped plate: the 2 m square without the quadrant x > 1, y > 1; faces tagged as in ``L_FACES``."""
    base = box_mesh((2.0, 2.0, thickness), (2 * n, 2 * n, 2))
    centroid = base.nodes[base.tets[:, :4]].mean(axis=1)
    keep = ~((centroid[:, 0] > 1.0) & (centroid[:, 1] > 1.0))
    used = np.unique(base.tets[keep])
    remap = np.full(base.n_nodes, -1)
    remap[used] = np.arange(len(used))
    tets, nodes = remap[base.tets[keep]], base.nodes[used]
    tris, tri_tet, tri_local = boundary_tris(tets)
    corners = nodes[tris[:, :3]]
    face = np.zeros(len(tris), dtype=np.int32)
    for axis, value, name in ((0, 0.0, "x0"), (0, 2.0, "x2"), (1, 0.0, "y0"), (1, 2.0, "y2"), (2, 0.0, "z0"),
                              (2, thickness, "z1"), (0, 1.0, "notch_x"), (1, 1.0, "notch_y")):
        face[np.isclose(corners[:, :, axis], value).all(axis=1)] = L_FACES[name]
    mesh = Mesh(nodes=nodes, tets=tets, tet_body=base.tet_body[keep], tris=tris, tri_face=face, tri_tet=tri_tet,
                tri_local=tri_local)
    mesh.validate()
    return mesh


# ----------------------------------------------------------------------------- (a) bar in tension
@pytest.fixture(scope="module")
def bar():
    """A 200 x 40 x 40 mm steel bar on three sliding supports, pulled with 8 kN: 5 MPa everywhere."""
    mesh = box_mesh((0.2, 0.04, 0.04), (10, 2, 2))
    study = static_study("bar", [Frictionless(faces=faces("x0")), Frictionless(faces=faces("y0")),
                                 Frictionless(faces=faces("z0"))],
                         [ForceLoad(faces=faces("x1"), vector=(8000.0, 0.0, 0.0))],
                         assumptions=["The bar stays well below yield."])
    return mesh, study, solve_static(mesh, study)


def test_bar_in_tension_passes_with_balances_at_round_off(bar):
    mesh, study, result = bar
    card = card_of(mesh, study, result)
    checks = by_name(card)
    assert card.status == "pass", card_text(card)
    assert headline(card).startswith("Passed 8 of 8 checks at accurate fidelity")
    assert checks["equilibrium"].status == "pass" and checks["equilibrium"].value < 1e-9
    assert checks["equilibrium"].details["applied_force"] == pytest.approx([8000.0, 0.0, 0.0], abs=1e-6)
    assert checks["equilibrium"].details["reaction_force"] == pytest.approx([-8000.0, 0.0, 0.0], abs=1e-6)
    assert checks["energy_balance"].status == "pass" and checks["energy_balance"].value < 1e-9
    work = 0.5 * 8000.0 * (5e6 / STEEL.youngs_modulus) * 0.2  # half the force times the stretch
    assert checks["energy_balance"].details["strain_energy"] == pytest.approx(work, rel=1e-9)
    assert checks["solver_residual"].status == "pass" and checks["solver_residual"].value < 1e-10

    peak = checks["stress_peak"]
    assert peak.status == "pass" and peak.value < 1e-9 and "Peak von Mises stress 5 MPa" in peak.message
    assert "is resolved" in peak.message and peak.details["singular"] is False
    assert peak.details["peak"] == pytest.approx(5e6, rel=1e-9) and peak.details["n_support_rim_nodes"] == 0

    assert checks["mesh_validity"].status == checks["mesh_quality"].status == "pass"
    assert checks["mesh_through_thickness"].value == 2.0 and checks["mesh_through_thickness"].unit == "elements"
    assert checks["geometry_gate"].status == "pass"
    # the estimate is zero to round-off; the card states the round-off floor, never an exact result
    assert card.error_band == {"stress": DEFAULTS.round_off_band, "displacement": DEFAULTS.round_off_band}
    assert card.error_band_method["stress"] == "error estimate on one mesh, an estimate rather than a bound"
    assert [a.text for a in card.assumptions] == ["The bar stays well below yield."]
    fid = checks["fidelity"]
    assert fid.status == "info" and fid.details["not_run"] == {} and "Every gate for this study type was run" in fid.message
    assert "nan" not in card.model_dump_json().lower()

    stored = ResultSet(study=result.study, steps=result.steps, provenance=result.provenance)
    attach(stored, card)
    assert card_from_result(stored) == card and stored.summary["confidence"]["status"] == "pass"
    json.dumps(stored.summary)


def test_a_gate_without_its_input_is_not_run_and_is_listed(bar):
    mesh, study, result = bar
    card = card_of(mesh, study, result, geometry=None)  # a box mesh has no CAD behind it
    fid = by_name(card)["fidelity"]
    assert card.status == "warn" and "geometry_gate" not in by_name(card)
    assert "Not run: geometry check (no geometry check report came with the run)." in fid.message
    assert fid.details["not_run"] == {"geometry_gate": "no geometry check report came with the run"}

    step = result.steps[0]
    bare = ResultStep(index=0, kind="static", value=1.0, node_fields={"displacement": step.node_fields["displacement"]})
    thin = ResultSet(study=result.study, steps=[bare], provenance=Provenance(backend="test"))
    ev = collect_evidence(mesh, study, MATERIALS, thin, geometry=CLEAN, thickness_device="numpy")
    assert ev.not_run() == {"solver_residual": "the run did not record the solver's final residual",
                            "equilibrium": "the result holds no reaction forces"}
    card = card_for_result(mesh, study, MATERIALS, thin, evidence=ev)
    names = set(by_name(card))
    assert not {"solver_residual", "equilibrium"} & names  # nothing was guessed in their place
    assert {"energy_balance", "stress_peak"} <= names  # both can be had from the displacement alone
    assert by_name(card)["stress_peak"].details["peak"] == pytest.approx(5e6, rel=1e-9)
    assert card.status == "warn" and "force and moment balance (the result holds no reaction forces)" in by_name(card)["fidelity"].message

    empty = ResultSet(study=result.study, steps=[], provenance=Provenance(backend="test"))
    ev = collect_evidence(mesh, study, MATERIALS, empty, thickness_device="numpy", skip=["mesh_through_thickness"])
    assert ev.not_run() == {"mesh_through_thickness": "left out by the caller",
                            "solver_residual": "the run did not record the solver's final residual",
                            "equilibrium": "the result holds no static load step",
                            "energy_balance": "the result holds no static load step",
                            "stress_peak": "the result holds no static load step",
                            "geometry_gate": "no geometry check report came with the run"}
    card = card_for_result(mesh, study, MATERIALS, empty, evidence=ev)
    assert {c.name for c in card.checks if c.kind == "gate"} == {"mesh_validity", "mesh_quality"}
    assert card.error_band == {"stress": None, "displacement": None}
    assert card.error_band_method["stress"] == "unknown: no error estimate could be made (the result holds no static load step)"
    json.dumps(ev.to_dict())


def test_checks_the_run_already_made_are_kept_unless_measured_again(bar):
    mesh, study, result = bar
    own = [Check(name="solver_residual", status="pass", message="The linear solve was accepted: backward error 1.0e-16."),
           Check(name="rigid_body_restraint", status="pass", message="The supports hold every rigid-body motion."),
           Check(name="equilibrium", status="pass", message="stale"),
           Check(name="error_band.stress", status="pass", message="stale band"),
           Check(name="fidelity", status="info", message="stale fidelity")]
    carried = ResultSet(study=result.study, steps=result.steps, provenance=result.provenance, checks=own)
    card = card_of(mesh, study, carried, checks=[Check(name="symmetry", status="pass", message="Mirror halves agree.")])
    checks = by_name(card)
    assert checks["solver_residual"].message.startswith("The linear solve was accepted")  # the solver's own verdict
    assert checks["rigid_body_restraint"].status == "pass" and checks["symmetry"].status == "pass"
    assert checks["equilibrium"].message.startswith("Loads and reactions balance")  # measured again here
    assert "stale" not in card_text(card) and card.status == "pass"


# ----------------------------------------------------------------------------- (b) corrupted results
def test_reaction_off_by_ten_percent_fails_equilibrium(bar):
    mesh, study, result = bar
    step = result.steps[0]
    fields = {**step.node_fields, "reaction_force": 1.1 * step.node_fields["reaction_force"]}
    wrong = ResultSet(study=result.study, provenance=result.provenance,
                      steps=[ResultStep(index=0, kind="static", value=1.0, node_fields=fields, elem_fields=step.elem_fields)])
    card = card_of(mesh, study, wrong)
    eq = by_name(card)["equilibrium"]
    assert card.status == "fail" and eq.status == "fail" and eq.value == pytest.approx(0.1, rel=1e-6)
    assert "Loads and reactions do not balance: force imbalance 10.0 percent" in eq.message
    assert headline(card).startswith("Failed 1 of 8 checks (force and moment balance) at accurate fidelity")
    assert by_name(card)["energy_balance"].status == "pass"  # the supports do not move, so reactions do no work


def test_displacement_off_by_three_percent_fails_the_energy_balance(bar):
    mesh, study, result = bar
    step = result.steps[0]
    fields = {**step.node_fields, "displacement": 1.03 * step.node_fields["displacement"]}
    wrong = ResultSet(study=result.study, provenance=result.provenance,
                      steps=[ResultStep(index=0, kind="static", value=1.0, node_fields=fields, elem_fields=step.elem_fields)])
    card = card_of(mesh, study, wrong)
    energy = by_name(card)["energy_balance"]
    assert energy.status == "fail" and energy.value == pytest.approx(0.03 / 1.03, rel=1e-6)
    assert by_name(card)["equilibrium"].status == "pass" and card.status == "fail"


def test_the_energy_balance_finds_a_stiffness_built_with_the_wrong_modulus(bar):
    """Why the card does not take the strain energy the run stored: that one equals the work for any stiffness."""
    mesh, study, result = bar
    stiff = {1: STEEL.model_copy(update={"youngs_modulus": 1.1 * STEEL.youngs_modulus})}
    f = assemble_loads(mesh, study, MATERIALS)
    K, constraints = assemble_stiffness(mesh, stiff), build_constraints(mesh, study)
    K_ff, f_f = constraints.reduce(K, f)
    u = constraints.expand(spla.spsolve(K_ff.tocsc(), f_f))
    reaction = constraints.reactions(K, u, f)
    work, stored = 0.5 * float((f + reaction.ravel()) @ u), 0.5 * float(u @ (K @ u))
    assert stored == pytest.approx(work, rel=1e-9)  # nothing to see in the stored value
    shape = u.reshape(-1, 3)
    stress, strain = recovery.nodal_stress(mesh, MATERIALS, shape)
    step = ResultStep(index=0, kind="static", value=1.0, meta={"strain_energy": stored},
                      node_fields={"displacement": shape, "reaction_force": reaction, "stress": stress, "strain": strain},
                      elem_fields={"stress_ip": recovery.strain_stress_ip(mesh, MATERIALS, shape)[1]})
    record = evidence.energy_evidence(mesh, study, MATERIALS, step)
    assert record.external_work == pytest.approx(work, rel=1e-9)
    assert record.strain_energy == pytest.approx(stored / 1.1, rel=1e-9)  # the strain energy of the real steel
    card = card_of(mesh, study, ResultSet(study=result.study, steps=[step], provenance=result.provenance))
    assert by_name(card)["energy_balance"].status == "fail" and by_name(card)["equilibrium"].status == "pass"


# ----------------------------------------------------------------------------- (c) cantilever
@pytest.fixture(scope="module")
def cantilever():
    """A 1 m steel cantilever, 100 mm square, clamped at x = 0 with 1 kN down on the free end."""
    mesh = box_mesh((1.0, 0.1, 0.1), (20, 2, 2))
    study = static_study("cantilever", [Fixed(faces=faces("x0"))], [ForceLoad(faces=faces("x1"), vector=(0.0, -1000.0, 0.0))])
    return mesh, study, solve_static(mesh, study)


def test_cantilever_against_beam_theory(cantilever):
    mesh, study, result = cantilever
    step = result.steps[0]
    e, nu = STEEL.youngs_modulus, STEEL.poisson_ratio
    shear = 10 * (1 + nu) / (12 + 11 * nu) * e / (2 * (1 + nu)) * 0.01  # kappa G A
    beam = cantilever_beam(1.0, e, 0.1**4 / 12, end_force=-1000.0, shear_stiffness=shear, extreme_fibre=0.05)

    tip = step.node_fields["displacement"][np.isclose(mesh.nodes[:, 0], 1.0), 1].mean()
    assert tip == pytest.approx(beam.values["tip_deflection"], rel=0.015)  # measured 1.1 percent stiffer on this mesh
    top = np.flatnonzero(np.isclose(mesh.nodes, (0.5, 0.1, 0.05)).all(axis=1))
    assert step.node_fields["stress"][top, 0].mean() == pytest.approx(3.0e6, rel=0.01)  # M c / I half way along

    card = card_of(mesh, study, result)
    checks = by_name(card)
    eq = checks["equilibrium"]
    assert eq.status == "pass" and eq.value < 1e-9
    assert eq.details["applied_moment"][2] == pytest.approx(-1000.0 * 0.5, rel=1e-9)  # about the centre of the part
    assert eq.details["reaction_moment"][2] == pytest.approx(1000.0 * 0.5, rel=1e-6)
    assert checks["energy_balance"].status == "pass" and checks["energy_balance"].value < 1e-8
    assert checks["energy_balance"].details["external_work"] == pytest.approx(0.5 * 1000.0 * abs(tip), rel=1e-3)

    # the peak is at the clamped end, which elasticity theory makes singular. That is an artefact of the ideal
    # support, not of the part: the card warns, removes the stress band, and says to read the stress elsewhere
    peak = checks["stress_peak"]
    assert peak.status == "warn" and peak.value is None and peak.details["singular"] is True
    assert peak.details["singular_kind"] == "support"
    assert "sits at the rim of a support (edge of a fixed support)" in peak.message
    assert "so no stress band is given" in peak.message and "fillet" not in peak.message
    assert peak.message.endswith("Read the stress away from the support: an ideal support is stiffer than any real one.")
    assert peak.details["peak"] == pytest.approx(beam.values["max_bending_stress"], rel=0.05)
    assert card.status == "warn" and not [c.name for c in card.checks if c.status == "fail"]
    assert card.error_band["stress"] is None and 0.03 < card.error_band["displacement"] < 0.10
    assert card.error_band_method["stress"] == ("unknown: the peak stress sits at the rim of a support (edge of a fixed "
                                                "support), where no mesh gives a converged value")
    # a mesh series for the stress does not bring the band back: the finding outranks it
    series = convergence_band("stress", [6.0e6, 5.9e6, 5.7e6], [0.025, 0.05, 0.1])
    assert series.band is not None
    with_series = card_of(mesh, study, result, bands=[series])
    assert with_series.error_band["stress"] is None and "Not used: stress within about" in by_name(with_series)["error_band.stress"].message

    strict = card_of(mesh, study, result, defaults=GateDefaults(support_rim_peak_status="fail"))
    assert strict.status == "fail" and by_name(strict)["stress_peak"].status == "fail"


# ----------------------------------------------------------------------------- (d) L-shaped body
def test_l_shaped_body_peak_is_flagged_as_a_singularity():
    mesh = l_shape(4)
    study = static_study("bracket", [Frictionless(faces=l_faces("x0")), Frictionless(faces=l_faces("y0")),
                                     Frictionless(faces=l_faces("z0"))],
                         [PressureLoad(faces=l_faces("x2"), magnitude=-1.0e6)])  # pulled at 1 MPa
    result = solve_static(mesh, study)
    card = card_of(mesh, study, result)
    checks = by_name(card)
    peak = checks["stress_peak"]
    assert card.status == "fail" and peak.status == "fail"
    assert "sits on a suspected singularity (sharp re-entrant edge between faces 7 and 8)" in peak.message
    assert "it is not converged and keeps rising as the mesh is refined" in peak.message
    assert "Read the stress a short distance away, or add a fillet." in peak.message
    assert peak.details["singular_kind"] == "geometry"  # the edge belongs to the part: a failure, not a warning
    assert peak.details["n_support_rim_nodes"] == 0  # every support slides and meets the part at a right angle
    assert by_name(card_of(mesh, study, result, defaults=GateDefaults(support_rim_peak_status="fail", singular_peak_status="warn"))
                   )["stress_peak"].status == "warn"  # the two settings are separate
    assert np.hypot(*(np.array(peak.details["point"][:2]) - 1.0)) <= 0.25 + 1e-9  # within one element of the notch
    assert peak.details["peak"] > 1.4e6  # above the 1 MPa pull

    for name in ("solver_residual", "equilibrium", "energy_balance", "mesh_validity", "mesh_quality"):
        assert checks[name].status == "pass", name
    assert checks["equilibrium"].details["applied_force"] == pytest.approx([0.5e6, 0.0, 0.0], abs=1e-3)  # 1 MPa on 1 x 0.5 m
    assert card.error_band["stress"] is None and card.error_band["displacement"] is not None
    assert "Stress band unknown: the peak stress sits on a suspected singularity" in card_text(card)
    assert headline(card).startswith("Failed 1 of 8 checks (peak stress) at accurate fidelity; stress band unknown")


def test_a_peak_at_the_edge_of_a_shear_load_warns_and_has_no_band():
    """A patch in the middle of a flat side, pulled along the side: the stress at its border grows without limit."""
    base = box_mesh((1.0, 1.0, 0.5), (8, 8, 4))
    centre = base.nodes[base.tris[:, :3]].mean(axis=1)
    patch = (base.tri_face == BOX_FACES["z1"]) & (np.abs(centre[:, :2] - 0.5) < 0.25).all(axis=1)
    mesh = Mesh(nodes=base.nodes, tets=base.tets, tet_body=base.tet_body, tris=base.tris, tri_tet=base.tri_tet,
                tri_local=base.tri_local, tri_face=np.where(patch, 7, base.tri_face).astype(np.int32))
    load = ForceLoad(faces=FacesById(ids=[7]), vector=(0.25e6, 0.0, 0.0))  # 1 MPa along the side
    study = static_study("pad", [Fixed(faces=faces("z0"))], [load])
    card = card_of(mesh, study, solve_static(mesh, study))
    peak = by_name(card)["stress_peak"]
    assert peak.status == "warn" and peak.details["singular_kind"] == "load" and card.status == "warn"
    assert "sits at the edge of a load (edge of a load along a smooth surface)" in peak.message
    assert card.error_band["stress"] is None and card.error_band["displacement"] is not None
    assert "Stress band unknown: the peak stress sits at the edge of a load" in card_text(card)
    # the same patch under a pressure: nothing singular, and a band
    study = static_study("pad", [Fixed(faces=faces("z0"))], [PressureLoad(faces=FacesById(ids=[7]), magnitude=1.0e6)])
    card = card_of(mesh, study, solve_static(mesh, study))
    assert by_name(card)["stress_peak"].details["singular_kind"] is None and card.error_band["stress"] is not None


# ----------------------------------------------------------------------------- where supports are singular
def test_which_support_rims_count_as_singular():
    mesh = box_mesh((0.2, 0.04, 0.04), (4, 2, 2))
    x0_rim = {int(i) for i in np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0) & (
        np.isclose(mesh.nodes[:, 1], 0.0) | np.isclose(mesh.nodes[:, 1], 0.04)
        | np.isclose(mesh.nodes[:, 2], 0.0) | np.isclose(mesh.nodes[:, 2], 0.04)))}
    is_corner = np.zeros(mesh.n_nodes, dtype=bool)
    is_corner[mesh.tets[:, :4]] = True
    x0_rim = {i for i in x0_rim if is_corner[i]}

    def rims(supports, contacts=()):
        """Corner node -> code, from the one rule (``fea.results.singular``) the evidence hands the singularity screen."""
        study = static_study("s", supports, [], contacts=list(contacts))
        return singular.singular_edges(mesh, study).node_codes(corners_only=True)

    fixed = rims([Fixed(faces=faces("x0"))])
    assert set(fixed) == x0_rim and set(fixed.values()) == {"support_edge"}
    assert rims([Frictionless(faces=faces("x0")), Frictionless(faces=faces("y0"))]) == {}  # mirrors at right angles
    assert rims([Displacement(faces=faces("x0"), ux=1e-4)]) == {}  # pushes along the normal only: it slides
    assert set(rims([Displacement(faces=faces("x0"), uy=1e-4)])) == x0_rim  # holds a tangential direction
    assert set(rims([Displacement(faces=faces("x0"), ux=0.0, uy=0.0, uz=0.0)])) == x0_rim
    # a fixed face next to a sliding one at a right angle: only the rim against free faces is singular
    partly = rims([Fixed(faces=faces("x0")), Frictionless(faces=faces("y0"))])
    y0_edge = {i for i in x0_rim if np.isclose(mesh.nodes[i, 1], 0.0) and 0.0 < mesh.nodes[i, 2] < 0.04}
    assert set(partly) == x0_rim - y0_edge
    touching = rims([], [Contact(faces_a=faces("x1"), faces_b=faces("x1"))])
    assert len(touching) == len(x0_rim) and set(touching.values()) == {"contact_edge"}

    notch = l_shape(2)
    study = static_study("s", [Frictionless(faces=l_faces("notch_x"))], [])
    wide = singular.singular_edges(notch, study).node_codes(corners_only=True)
    # the support meets the notch's other face at 270 degrees inside: a re-entrant edge, the stronger reason
    assert wide and all(np.isclose(notch.nodes[i, 0], 1.0) and np.isclose(notch.nodes[i, 1], 1.0) for i in wide)
    assert set(wide.values()) == {"reentrant_edge"}
    blunt = singular.singular_edges(notch, study, sharp_edge_angle_deg=120.0).node_codes(corners_only=True)
    assert set(blunt) == set(wide) and set(blunt.values()) == {"sliding_support_edge"}  # without it: the sliding rim
    assert not hasattr(evidence, "singular_edge_nodes")  # the evidence has no rule of its own


def test_a_stress_that_is_not_finite_fails_the_peak_check_and_removes_the_stress_band(bar):
    mesh, study, result = bar
    step = result.steps[0]
    for field, where in (("stress", "node_fields"), ("stress_ip", "elem_fields")):
        for value in (math.nan, math.inf):
            broken = np.array(getattr(step, where)[field], dtype=np.float64, copy=True)
            broken[3] = value
            fields = {"node_fields": dict(step.node_fields), "elem_fields": dict(step.elem_fields)}
            fields[where][field] = broken
            wrong = ResultSet(study=result.study, provenance=result.provenance,
                              steps=[ResultStep(index=0, kind="static", value=1.0, **fields)])
            card = card_of(mesh, study, wrong)  # no crash
            peak = by_name(card)["stress_peak"]
            assert card.status == "fail" and peak.status == "fail", (field, value)
            assert peak.message.startswith("The stress of this result cannot be used: ") and "finite" in peak.message
            assert peak.details["code"] == "non_finite_stress"
            assert card.error_band["stress"] is None and card.error_band["displacement"] is None
            assert card.error_band_method["stress"].startswith("unknown: the stress of this result cannot be used (")
            # the other warning is the fidelity note: accurate fidelity promised an error estimate and there is none
            assert headline(card).startswith("Failed 1 of 9 checks (peak stress) with 1 warning at accurate fidelity")
            assert by_name(card)["fidelity"].status == "warn"
    assert "the stress is not a finite number at 1 of" in by_name(card_of(mesh, study, ResultSet(
        study=result.study, provenance=result.provenance, steps=[ResultStep(
            index=0, kind="static", value=1.0, elem_fields=step.elem_fields,
            node_fields={**step.node_fields, "stress": np.where(np.arange(mesh.n_nodes)[:, None] == 3, np.nan,
                                                                 step.node_fields["stress"])})])))["stress_peak"].message


STOPPED = Check(name="run_completed", status="fail", value=0.4, limit=1.0, unit="1", details={"code": "nonlinear_not_converged"},
                message="The run stopped at load factor 0.4 of 1: the increment did not converge. The result holds what was "
                        "reached up to there, not the answer to the study as it was asked.")


def test_a_run_that_stopped_early_fails_the_card_and_its_bands_say_what_they_leave_out(bar):
    mesh, study, result = bar
    whole = card_of(mesh, study, result)
    card = card_of(mesh, study, ResultSet(study=result.study, steps=result.steps, provenance=result.provenance, checks=[STOPPED]))
    text = card_text(card)
    assert card.status == "fail" and by_name(card)["run_completed"].message == STOPPED.message
    assert headline(card).startswith("Failed 1 of 9 checks (run to its end)")
    assert text.split("Most important:\n1. ", 1)[1].startswith(STOPPED.message)
    assert card.error_band == whole.error_band  # the numbers hold for the state that was reached
    assert text.count("Not in this band, early stop: the rest of the load or the time, which the run did not reach.") == 2
    assert "early stop" not in card_text(whole)
    # nothing was reached: no bands, no crash
    empty = card_of(mesh, study, ResultSet(study=result.study, steps=[], provenance=result.provenance, checks=[STOPPED]))
    assert empty.status == "fail" and set(empty.error_band.values()) == {None} and "early stop" not in card_text(empty)


def test_a_peak_the_run_withheld_fails_the_card_and_its_quantity_has_no_band(bar):
    mesh, study, result = bar
    step = result.steps[0]

    def card_with(field, name, what):
        fields = {**step.node_fields, field: np.where(np.arange(mesh.n_nodes)[:, None] == 5, np.nan, step.node_fields[field])}
        why = f"{what} is not finite (NaN or infinity) at 1 place(s), so its peak is not given; the largest of the rest is not the peak"
        return card_of(mesh, study, ResultSet(
            study=result.study, provenance=result.provenance, summary={name: None, "peaks_withheld": {name: why}},
            steps=[ResultStep(index=0, kind="static", value=1.0, node_fields=fields, elem_fields=step.elem_fields)]))

    card = card_with("displacement", "max_displacement", "the displacement")
    finite = by_name(card)["finite_values"]
    assert finite.status == "fail" and card.status == "fail"
    assert finite.message == ("This result cannot be used as it is: the displacement is not finite (NaN or infinity) at 1 "
                              "place(s). No peak and no error band can be stated for it.")
    assert card.error_band["displacement"] is None
    # a stress that is not finite: the peak-stress check says so already, so it is said once
    card = card_with("stress", "max_von_mises", "the nodal stress")
    assert by_name(card)["stress_peak"].status == "fail" and "finite_values" not in by_name(card)
    assert card.error_band["stress"] is None and card.status == "fail"
    assert "finite_values" not in by_name(card_of(mesh, study, result))


def test_a_check_the_runner_made_under_another_name_is_not_shown_twice(bar):
    """The CalculiX runner reports ``force_balance``; the card measures ``equilibrium``: one check, the one measured here."""
    mesh, study, result = bar
    theirs = Check(name="force_balance", status="pass", value=3e-7, limit=1e-6,
                   message="applied load plus support reaction is 3.00e-07 of the load (reaction from the dat file, 6 digits)")
    carried = ResultSet(study=result.study, steps=result.steps, provenance=result.provenance, checks=[theirs])
    card = card_of(mesh, study, carried)
    names = [c.name for c in card.checks]
    assert names.count("equilibrium") == 1 and "force_balance" not in names
    eq = by_name(card)["equilibrium"]
    assert eq.message.startswith("Loads and reactions balance") and eq.details["also_reported"][0]["name"] == "force_balance"
    assert headline(card) == headline(card_of(mesh, study, result))  # the same count of checks as without it
    # when equilibrium cannot be measured here, the runner's check stands for it and the gate is not listed as not run
    bare = ResultStep(index=0, kind="static", value=1.0, elem_fields=result.steps[0].elem_fields,
                      node_fields={k: v for k, v in result.steps[0].node_fields.items() if k != "reaction_force"})
    alone = card_of(mesh, study, ResultSet(study=result.study, steps=[bare], provenance=result.provenance, checks=[theirs]))
    eq = by_name(alone)["equilibrium"]
    assert eq.message == theirs.message and eq.details["reported_as"] == "force_balance"
    assert "equilibrium" not in by_name(alone)["fidelity"].details.get("not_run", {})


# ----------------------------------------------------------------------------- thermal strain
def test_thermal_strain_run_has_no_energy_balance_and_balances_against_reaction_size():
    mesh = box_mesh((0.2, 0.04, 0.04), (10, 2, 2))
    study = static_study("held bar", [Frictionless(faces=faces("x0", "x1")), Frictionless(faces=faces("y0")),
                                      Frictionless(faces=faces("z0"))], [TemperatureChange(delta=50.0)])
    result = solve_static(mesh, study, delta_t=50.0)
    card = card_of(mesh, study, result)
    checks = by_name(card)
    assert checks["energy_balance"].status == "info" and "does not apply" in checks["energy_balance"].message
    assert checks["energy_balance"].details["not_applicable_because"] == "thermal strain"
    eq = checks["equilibrium"]  # no force is applied; the two end reactions must cancel
    assert eq.status == "pass" and eq.value < 1e-9 and "sum of nodal force magnitudes" in eq.message
    held = STEEL.youngs_modulus * STEEL.thermal_expansion * 50.0
    assert checks["stress_peak"].details["peak"] == pytest.approx(held, rel=1e-6)
    assert checks["stress_peak"].status == "pass" and card.status == "pass"
    assert card.other_errors == {}  # the temperature change is given, not computed: nothing more to name

    # the same part strained by a temperature field taken from another result: the bands do not hold that field's error
    from_field = study.model_copy(update={"temperature_from": "res_thermal"})
    card = card_of(mesh, from_field, result)
    entry = {"source": "temperature field", "text": "the error of the temperature field that loads the part"}
    assert card.other_errors == {"stress": [entry], "displacement": [entry]}
    assert "not in this band" not in card.error_band_method["stress"]  # said once, in other_errors
    assert "; not in this band: the error of the temperature field that loads the part" in by_name(card)["error_band.stress"].message
    lines = card_text(card).splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("- Stress within"))
    assert lines[at + 1] == "  Not in this band, temperature field: the error of the temperature field that loads the part."


# ----------------------------------------------------------------------------- (e) steady heat through a slab
def thermal_result(mesh: Mesh, study: StudySpec, *, with_reaction: bool = True) -> ResultSet:
    system = thermal.assemble_thermal(mesh, study, MATERIALS)
    temperature = thermal.solve_steady(system)
    fields = {"temperature": temperature, "heat_flux": thermal.heat_flux_nodal(mesh, MATERIALS, temperature)}
    if with_reaction:
        fields["reaction_heat"] = thermal.reaction_heat(system, temperature)
    step = ResultStep(index=0, kind="thermal", value=1.0, node_fields=fields)
    return ResultSet(study=study.model_dump(mode="json"), steps=[step],
                     provenance=Provenance(backend="test", residual=system.stats["residual"]))


def slab_study(conditions) -> StudySpec:
    return StudySpec(name="slab", type="thermal", materials=[MaterialAssignment(material="steel")], thermal=conditions)


def test_steady_heat_through_a_slab_balances():
    mesh = box_mesh((0.1, 0.05, 0.05), (4, 2, 2))
    study = slab_study([FixedTemperature(faces=faces("x0"), temperature=400.0),
                        FixedTemperature(faces=faces("x1"), temperature=300.0)])
    result = thermal_result(mesh, study)
    card = card_of(mesh, study, result)
    balance = by_name(card)["thermal_balance"]
    power = STEEL.conductivity * 0.05 * 0.05 * 100.0 / 0.1  # k A dT / L
    assert balance.status == "pass" and balance.value < 1e-10 and balance.details["recomputed"] is False
    assert balance.details["power_in"] == pytest.approx(power, rel=1e-9)
    assert balance.details["power_out"] == pytest.approx(power, rel=1e-9)
    assert [e["kind"] for e in balance.details["by_condition"]] == ["fixed_temperature", "fixed_temperature"]
    assert by_name(card)["solver_residual"].status == "pass"
    assert not {"equilibrium", "energy_balance", "stress_peak"} & set(by_name(card))  # not gates of a heat study
    # a linear field is exact on any mesh: the band is the floor, 1e-4 of the 100 K between the ends, over 400 K
    assert card.status == "pass" and card.error_band == {"temperature": pytest.approx(1e-4 * 100.0 / 400.0, rel=1e-6)}
    # the hot end is held at 400 K: that temperature has no error, so the figure is for the others and the card says so
    assert card.error_band_method["temperature"] == ("error estimate of the heat flux on one mesh, 0.01 K on the "
                                                     "temperatures that are not prescribed")
    assert "degC, is prescribed by the study, so it has no error" in by_name(card)["error_band.temperature"].message
    assert all(c.status in ("pass", "info") for c in card.checks if c.kind == "gate")

    # a transient run gets no band from one mesh: its time steps add an error the mesh does not show
    timed = study.model_copy(update={"thermal_options": ThermalOptions(transient=True)})
    card = card_of(mesh, timed, result)
    assert card.status == "warn" and card.error_band == {"temperature": None}
    assert "the run is transient, and its time steps add an error" in card.error_band_method["temperature"]

    # the same run with a three-mesh study handed in (the field is linear, so every mesh gives the same value)
    probe = convergence_band("temperature", [350.0, 350.0, 350.0], [0.0125, 0.025, 0.05])
    assert card_of(mesh, study, result, bands=[probe]).status == "pass"

    # a result that does not store the reaction heat: it is recomputed from the temperatures, and that is said
    bare = thermal_result(mesh, study, with_reaction=False)
    again = by_name(card_of(mesh, study, bare))["thermal_balance"]
    assert again.status == "pass" and again.details["recomputed"] is True
    assert "recomputed from the temperature field" in again.message

    # heat that the hot face did not really supply: 5 percent too much in the stored field
    step = result.steps[0]
    hot = np.isclose(mesh.nodes[:, 0], 0.0)
    wrong_heat = step.node_fields["reaction_heat"].copy()
    wrong_heat[hot] *= 1.05
    wrong = ResultSet(study=result.study, provenance=result.provenance, steps=[ResultStep(
        index=0, kind="thermal", value=1.0, node_fields={**step.node_fields, "reaction_heat": wrong_heat})])
    failed = by_name(card_of(mesh, study, wrong))["thermal_balance"]
    assert failed.status == "fail" and failed.value == pytest.approx(0.05 / 1.05, rel=1e-6)


def test_heat_flow_into_a_cooled_slab_balances():
    mesh = box_mesh((0.1, 0.05, 0.05), (4, 2, 2))
    study = slab_study([HeatFlow(faces=faces("x0"), power=20.0),
                        Convection(faces=faces("x1"), coefficient=50.0, ambient_temperature=293.15)])
    balance = by_name(card_of(mesh, study, thermal_result(mesh, study)))["thermal_balance"]
    assert balance.status == "pass" and balance.value < 1e-9
    assert balance.details["power_in"] == pytest.approx(20.0) and balance.details["power_out"] == pytest.approx(20.0)

    # a temperature field that is 2 K too warm everywhere sheds more heat than flows in
    result = thermal_result(mesh, study)
    step = result.steps[0]
    warm = ResultSet(study=result.study, provenance=result.provenance, steps=[ResultStep(
        index=0, kind="thermal", value=1.0, node_fields={"temperature": step.node_fields["temperature"] + 2.0})])
    off = by_name(card_of(mesh, study, warm))["thermal_balance"]
    extra = 50.0 * 0.05 * 0.05 * 2.0  # h A dT
    assert off.status == "fail" and off.details["power_out"] == pytest.approx(20.0 + extra, rel=1e-9)


# ----------------------------------------------------------------------------- geometry and healing on the card
def test_healing_reaches_the_card_as_what_happened(bar):
    mesh, study, result = bar
    proposed = HealingRecord(operation="proposed:sew", message="would close a 0.2 mm gap", where=[2],
                             max_deviation=2e-4, within_tolerance=False, applied=False)
    waiting = GateReport(passed=False, checks=[GateCheck(
        code="healing_needs_approval", severity="fail", passed=False, message="healing was not applied: it needs the owner's approval")])
    card = card_of(mesh, study, result, geometry=waiting, healing=[proposed])
    text = card_text(card)
    assert card.status == "fail" and "Healing was worked out but not applied: 1 proposed change(s) (sew)" in text
    assert "The healed geometry stands in for the part" not in text and "Healing changed" not in text

    applied = HealingRecord(operation="sew", message="closed a 0.2 mm gap", where=[2], max_deviation=2e-4, within_tolerance=False)
    approved = GateReport(passed=True, checks=[GateCheck(
        code="healing_beyond_tolerance", severity="warn", passed=False, message="healing was applied with the owner's approval")])
    card = card_of(mesh, study, result, geometry=approved, healing=[applied])
    assert card.status == "warn" and "The owner approved this change." in card_text(card)
    assert [(a.source, a.topic) for a in card.assumptions if "healed geometry" in a.text] == [("owner", "geometry")]


def test_evidence_records_are_json_safe_and_keep_their_thresholds_named(bar):
    mesh, study, result = bar
    ev = collect_evidence(mesh, study, MATERIALS, result, geometry=CLEAN, thickness_device="numpy")
    data = json.loads(json.dumps(ev.to_dict()))
    assert data["equilibrium"]["reference_magnitude"] is None and data["thickness"]["elements_through"] == 2.0
    assert data["peak_stress"]["details"]["steep_peak_growth"] == DEFAULTS.steep_peak_growth
    assert math.isclose(data["energy"]["external_work"], data["energy"]["strain_energy"], rel_tol=1e-9)
    assert ev.not_run() == {} and len(ev.checks()) == 8 and len(ev.bands()) == 2


# ----------------------------------------------------------------------------- what came with the run
def test_the_mesh_verdict_that_came_with_the_run_is_on_the_card(bar):
    mesh, study, result = bar
    moved = "The fallback mesher fTetWild moved the surface by up to 0.12 mm from the CAD part."
    card = card_of(mesh, study, result, mesh_report={"usable": "ask_owner", "ask_owner": [moved], "verdict": "ASK THE OWNER FIRST"})
    verdict = by_name(card)["mesh_verdict"]
    assert card.status == "warn" and verdict.status == "warn" and moved in verdict.message
    assert "mesh verdict" in by_name(card)["fidelity"].message

    assert by_name(card_of(mesh, study, result, mesh_report={"usable": "yes", "ask_owner": []}))["mesh_verdict"].status == "pass"
    refused = card_of(mesh, study, result, mesh_report={"usable": "no", "verdict": "NOT USABLE: 2 elements failed the certified check."})
    assert refused.status == "fail" and "NOT USABLE: 2 elements failed" in by_name(refused)["mesh_verdict"].message

    # usable, but the part passed its geometry check only against looser limits: the card must not say all is plain
    looser = "this part passed the geometry check only against limits looser than the default: max_face_area_error=0.05"
    stored = {"mesh_id": "mesh_0001", "mesher": "gmsh", "usable": "yes", "ask_owner": [], "warnings": ["w1", "w2"],
              "verdict": f"USABLE, but {looser}. Tell the owner. Every element passed the certified check. 2 warnings to read."}
    card = card_of(mesh, study, result, mesh_report=stored)
    verdict = by_name(card)["mesh_verdict"]
    assert card.status == "warn" and verdict.status == "warn" and verdict.details["caveat"] == looser
    assert verdict.message == f"The mesh is recorded as usable, with a reservation. The mesh record says: {stored['verdict']}"
    assert "nothing for the owner to agree to" not in card_text(card)
    named = [a for a in card.assumptions if looser in a.text]
    assert [(a.source, a.topic) for a in named] == [("owner", "geometry")]
    assert named[0].text == f"The mesh record says: {looser}. That was accepted when the part was imported; the results rest on it."
    assert "1 warning" in headline(card) and "2 assumptions are yours" in headline(card)
    plain = card_of(mesh, study, result, mesh_report={**stored, "verdict": "USABLE: every element passed the certified check."})
    assert by_name(plain)["mesh_verdict"].status == "pass" and len(plain.assumptions) == len(card.assumptions) - 1

    silent = card_of(mesh, study, result, mesh_report={"mesher": "gmsh"})  # a report without a verdict
    assert "mesh_verdict" not in by_name(silent)
    assert "mesh verdict (the mesh report that came with the run holds no verdict)" in by_name(silent)["fidelity"].message
    assert "mesh_verdict" not in by_name(card_of(mesh, study, result))  # no report: nothing is said either way
    assert "mesh verdict" not in by_name(card_of(mesh, study, result))["fidelity"].message


def test_what_the_run_assumed_and_noted_is_on_the_card(bar):
    mesh, study, result = bar
    assumed = [Assumption(text="Material 'steel' uses generic library values.", source="default", topic="material"),
               Assumption(text="The bar stays well below yield.", source="owner"),  # the owner's own, again
               Assumption(text="The part is modelled as a 3D solid of 10-node tetrahedra.", source="engine", topic="geometry")]
    note = Check(name="separate_parts", kind="note", status="warn", message="The mesh is in 2 parts that share no nodes.")
    carried = ResultSet(study=result.study, steps=result.steps, provenance=result.provenance, assumptions=assumed,
                        checks=[note])
    card = card_of(mesh, study, carried)
    assert sorted((a.source, a.text) for a in card.assumptions) == sorted((a.source, a.text) for a in assumed)
    assert "1 assumption is yours, 1 is a default, 1 was made by the engine" in headline(card)
    assert by_name(card)["separate_parts"].kind == "note" and card.status == "warn"
    assert "The mesh is in 2 parts that share no nodes." in card_text(card)


def test_run_twice_determinism_cannot_be_shown_from_one_result():
    mesh = box_mesh((0.2, 0.04, 0.04), (10, 2, 2))
    study = StudySpec(name="modes", type="modal", materials=[MaterialAssignment(material="steel")],
                      supports=[Fixed(faces=faces("x0"))])
    modes = ResultSet(study=study.model_dump(mode="json"), steps=[], provenance=Provenance(backend="test"),
                      checks=[Check(name="eigen_residual", status="pass", message="All 6 modes satisfy the eigen equation.")])
    ev = collect_evidence(mesh, study, MATERIALS, modes, geometry=CLEAN, thickness_device="numpy")
    assert ev.not_run() == {"eigen_determinism": evidence.RUN_ONCE}
    card = card_for_result(mesh, study, MATERIALS, modes, evidence=ev)
    fid = by_name(card)["fidelity"]
    assert "run-twice determinism (the modes were computed once; no second run was made to compare)" in fid.message
    assert "rigid-body modes" in fid.message and "mode residuals" in fid.message  # the first is missing, the second was run
    assert card.error_band == {"frequency": None}

    twice = ResultSet(study=modes.study, steps=[], provenance=modes.provenance, checks=[
        *modes.checks, Check(name="eigen_determinism", status="pass", message="Two runs agree to 3.4e-10.")])
    assert collect_evidence(mesh, study, MATERIALS, twice, geometry=CLEAN, thickness_device="numpy").not_run() == {}


# ----------------------------------------------------------------------------- one mesh: frequency, buckling, temperature
#: The material by body id, as the runner needs it.
STEEL_BODY = [MaterialAssignment(bodies=BodiesById(ids=[1]), material="steel")]


def modes_of(mesh: Mesh, study: StudySpec) -> ResultSet:
    return run_study(mesh, study, MATERIALS, confidence=False)


def sliding_box_frequency(size: tuple[float, float, float]) -> float:
    """Lowest frequency of a box between frictionless walls: a shear wave with half a wave along the two longest sides."""
    shear = math.sqrt(STEEL.youngs_modulus / (2.0 * (1.0 + STEEL.poisson_ratio)) / STEEL.density)
    a, b = sorted(size)[-2:]
    return 0.5 * shear * math.hypot(1.0 / a, 1.0 / b)


@pytest.mark.parametrize("integration", ["standard", "full"])
def test_frequency_band_from_one_mesh_holds_an_exact_answer(integration):
    size = (0.5, 0.37, 0.23)
    study = StudySpec(name="box", type="modal", materials=STEEL_BODY,
                      supports=[Frictionless(faces=faces("x0", "x1", "y0", "y1", "z0", "z1"))],
                      modal=ModalOptions(n_modes=2), solver=SolverOptions(device="cpu", integration=integration))
    exact = sliding_box_frequency(size)
    previous = math.inf
    for n in (1, 2):
        mesh = box_mesh(size, (4 * n, 3 * n, 2 * n))
        result = modes_of(mesh, study)
        card = card_of(mesh, study, result)
        error = abs(min(s.value for s in result.steps) - exact) / exact
        band = card.error_band["frequency"]
        assert error < band < 6.0 * error < previous  # it holds, it is not wide, and both shrink with the mesh
        previous = 6.0 * error
    assert "error estimate of the mode shape on one mesh" in card.error_band_method["frequency"]
    assert "for the lowest frequency only" in by_name(card)["error_band.frequency"].message


def test_frequency_band_is_refused_where_it_did_not_hold():
    held = StudySpec(name="bar", type="modal", materials=STEEL_BODY, supports=[Fixed(faces=faces("x0"))],
                     modal=ModalOptions(n_modes=6), solver=SolverOptions(device="cpu"))
    thin = box_mesh((1.0, 0.1, 0.1), (10, 1, 1))  # one element across: the estimate for its torsion is 76 times too small
    result = modes_of(thin, held)
    card = card_of(thin, held, result)
    assert card.error_band == {"frequency": None, "higher_frequencies": None} and card.status == "warn"
    assert "does not hold with fewer than 2 elements through the thinnest wall (here 1)" in card.error_band_method["frequency"]
    unmeasured = card_of(thin, held, result, skip=["mesh_through_thickness"])
    assert "that was not measured" in unmeasured.error_band_method["frequency"]
    # rigid modes are passed over: the band is for the lowest mode that strains the part
    free = held.model_copy(update={"supports": [], "modal": ModalOptions(n_modes=8)})
    block = box_mesh((0.3, 0.1, 0.05), (8, 4, 2))
    result = modes_of(block, free)
    found = collect_evidence(block, free, MATERIALS, result, geometry=CLEAN, thickness_device="numpy").mode_error
    assert sum(bool(s.meta.get("rigid")) for s in result.steps) == 6
    assert found.value == min(s.value for s in result.steps if not s.meta.get("rigid")) and 0.0 < found.estimate < 0.01
    shapeless = ResultSet(study=result.study, provenance=result.provenance,
                          steps=[ResultStep(index=0, kind="mode", value=100.0, node_fields={})])
    card = card_of(block, free, shapeless)
    assert card.error_band_method["frequency"] == "unknown: no error estimate could be made (the result does not hold the mode shape)"


def test_buckling_band_from_one_mesh_holds_a_finer_answer():
    study = StudySpec(name="column", type="buckling", materials=STEEL_BODY,
                      supports=[Fixed(faces=faces("x0"))], loads=[ForceLoad(faces=faces("x1"), vector=(-1e4, 0.0, 0.0))],
                      buckling=BucklingOptions(n_modes=2), solver=SolverOptions(device="cpu"))
    converged = 430.207  # steel column 1 x 0.1 x 0.1 m, extrapolated from 4, 6 and 8 elements across (order 1.6)
    mesh = box_mesh((1.0, 0.1, 0.1), (20, 2, 2))
    result = modes_of(mesh, study)
    card = card_of(mesh, study, result)
    lowest = min(s.value for s in result.steps if s.kind == "buckling_mode" and s.value > 0)
    error = lowest / converged - 1.0
    assert 1e-3 < error < card.error_band["buckling_factor"] < 4.0 * error
    # a factor for the load reversed is not the one that is read
    against = [ResultStep(index=0, kind="buckling_mode", value=-lowest, node_fields=result.steps[0].node_fields,
                          meta={"reversed_load": True})]
    only = ResultSet(study=result.study, provenance=result.provenance, steps=against)
    assert "holds no buckling mode for the load as given" in card_of(mesh, study, only).error_band_method["buckling_factor"]


def test_temperature_band_from_one_mesh_holds_exact_answers():
    inner, outer, long, made = 0.05, 0.2, 0.05, 5e6  # quarter of a cylinder with even heat generation and a film outside
    exact = cylinder_conduction(inner, outer, STEEL.conductivity, inner=("flux", 0.0), outer=("film", 800.0, 300.0),
                                heat_generation=made).fields["temperature"](np.array([inner]))[0]
    study = slab_study([Convection(faces=faces("x1"), coefficient=800.0, ambient_temperature=300.0),
                        InternalHeat(bodies=BodiesById(ids=[1]), power=made * math.pi / 4 * (outer**2 - inner**2) * long)])
    bands = []
    for n in (1, 2):
        unit = box_mesh((1.0, 1.0, 1.0), (2 * n, 3 * n, n))
        r, angle = inner + (outer - inner) * unit.nodes[:, 0], 0.5 * math.pi * unit.nodes[:, 1]
        nodes = np.column_stack([r * np.cos(angle), r * np.sin(angle), long * unit.nodes[:, 2]])
        mesh = Mesh(nodes=nodes, tets=unit.tets, tet_body=unit.tet_body, tris=unit.tris, tri_face=unit.tri_face,
                    tri_tet=unit.tri_tet, tri_local=unit.tri_local)
        result = thermal_result(mesh, study)
        card = card_of(mesh, study, result)
        highest = result.steps[0].node_fields["temperature"].max()
        bands.append(card.error_band["temperature"] * highest)
        assert abs(highest - exact) < bands[-1]
    assert bands[1] < 0.3 * bands[0]
    # two bodies in series, steel (50) and aluminium (167 W/(m K)): the flux is even, and its slope jumps at the interface
    pair = {1: STEEL, 2: get_material("aluminum_6061_t6")}
    slab = box_mesh((0.1, 0.05, 0.05), (4, 2, 2))
    body = np.where(slab.nodes[slab.tets[:, :4]].mean(axis=1)[:, 0] > 0.05, 2, 1).astype(np.int32)
    slab = Mesh(nodes=slab.nodes, tets=slab.tets, tet_body=body, tris=slab.tris, tri_face=slab.tri_face, tri_tet=slab.tri_tet,
                tri_local=slab.tri_local)
    ends = slab_study([FixedTemperature(faces=faces("x0"), temperature=400.0), FixedTemperature(faces=faces("x1"), temperature=300.0)])
    system = thermal.assemble_thermal(slab, ends, pair)
    step = ResultStep(index=0, kind="thermal", value=1.0, node_fields={"temperature": thermal.solve_steady(system)})
    assert evidence.temperature_error_evidence(slab, ends, pair, step).relative_error < 1e-9


# ----------------------------------------------------------------------------- a part cooled by still air
def box_geometry(size: tuple[float, float, float]) -> GeometryModel:
    """A stand-in CAD model of a box whose faces are numbered as ``box_mesh`` numbers them."""
    rows = []
    for axis in range(3):
        for side in range(2):
            low, high = [0.0] * 3, list(size)
            low[axis] = high[axis] = side * size[axis]
            normal = [0.0] * 3
            normal[axis] = 2.0 * side - 1.0
            rows.append(FaceInfo(id=2 * axis + side + 1, body=1, surface_type="plane", area=float(np.prod(size)) / size[axis],
                                 centroid=tuple((a + b) / 2 for a, b in zip(low, high, strict=True)), bbox=(*low, *high),
                                 normal=tuple(normal), n_edges=4))
    bbox = (0.0, 0.0, 0.0, *size)
    body = BodyInfo(id=1, volume=float(np.prod(size)), centroid=tuple(s / 2 for s in size), bbox=bbox,
                    face_ids=[f.id for f in rows])
    return GeometryModel(id="box", name="box", source_path="", source_sha256="", length_unit="m", unit_scale_to_m=1.0,
                         bodies=[body], faces=rows, gate=CLEAN, brep_path="", bbox=bbox)


def cooled_block(**solver):
    """A 40 mm aluminium cube that makes 2 W of heat, cooled by still air on every face."""
    size = (0.04, 0.04, 0.04)
    mesh, model = box_mesh(size, (2, 2, 2)), box_geometry(size)
    aluminium = {1: get_material("aluminum_6061_t6")}
    study = StudySpec(name="block", type="electronics_cooling", environment=CoolingEnvironment(),
                      materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="aluminum_6061_t6")],
                      thermal=[InternalHeat(bodies=BodiesById(ids=[1]), power=2.0)], solver=SolverOptions(extra=solver))
    return mesh, model, study, aluminium, run_cooling_study(mesh, study, aluminium, model)


def test_cooling_result_never_shows_a_temperature_band_without_the_film_range():
    mesh, model, study, aluminium, result = cooled_block()
    meta = result.steps[0].meta
    low, high = meta["max_temperature_low"] - 273.15, meta["max_temperature_high"] - 273.15
    assert high - low > 1.0  # the films matter here: several kelvin on the hottest point
    films = f"the film coefficients, which alone put the highest temperature between {low:.1f} and {high:.1f} degC"

    card = card_for_result(mesh, study, aluminium, result, geometry=model, thickness_device="numpy")
    checks = by_name(card)
    change = meta["film_history"][-1]  # the films were iterated to a tolerance: their last change is in the band
    assert 0.0 < change < 0.05 and change < card.error_band["temperature"] * result.checks[-1].details["max_temperature"] < 1.01 * change
    assert "temperature within about" in headline(card) and f"not counting {films}" in headline(card)
    assert card.error_band_method["temperature"].startswith("error estimate of the heat flux on one mesh, ")
    assert "film" not in card.error_band_method["temperature"]  # the films are in other_errors: a reader of both says them once
    entry, = card.other_errors["temperature"]  # the contract field: the range the films give, in kelvin
    assert entry["source"] == "film coefficients" and entry["text"].startswith(films) and entry["unit"] == "K"
    assert (entry["low"], entry["high"]) == (meta["max_temperature_low"], meta["max_temperature_high"])
    lines = card_text(card).splitlines()
    assert films in lines[0] and not any("emperature band unknown" in line for line in lines)
    at = lines.index("Error bands:")  # under the band stand the films: source, text and the measured range
    assert lines[at + 1].startswith("- Temperature within about") and "by which the film iteration last changed" in lines[at + 1]
    assert lines[at + 2].startswith(f"  Not in this band, film coefficients: {films}")
    assert lines[at + 2].endswith(f"(measured: {entry['low']:.6g} to {entry['high']:.6g} K).")
    # the cooling run's own checks and assumptions are on the card
    assert {c.name for c in result.checks} == {"solver_residual", "thermal_balance", "film_iteration", "film_correlations",
                                               "film_uncertainty"}
    for made in result.checks:  # carried as the run made them, verdict and wording
        assert (checks[made.name].status, checks[made.name].message) == (made.status, made.message), made.name
    assert checks["thermal_balance"].value < 1e-8 and checks["fidelity"].details["not_run"] == {}
    assert "film coefficient range" in checks["fidelity"].message and "_" not in checks["fidelity"].message
    assert any("Film coefficients come from published correlations" in a.text for a in card.assumptions)
    assert {a.source for a in card.assumptions} >= {"default", "engine"}

    # with a mesh study handed in, the mesh band is still not left to stand alone
    peak = float(result.steps[0].node_fields["temperature"].max())
    study_band = convergence_band("temperature", [peak, peak + 0.02, peak + 0.10], [0.01, 0.02, 0.04])
    with_study = card_for_result(mesh, study, aluminium, result, geometry=model, thickness_device="numpy", bands=[study_band])
    assert with_study.error_band["temperature"] == pytest.approx(study_band.band)
    assert f"percent, not counting {films}" in headline(with_study)
    lines = card_text(with_study).splitlines()
    at = lines.index("Error bands:")
    assert lines[at + 1].startswith("- Temperature within") and lines[at + 2].startswith("  Not in this band, film coefficients: ")
    assert with_study.other_errors == card.other_errors

    # a run that skipped the two extra solves says so instead of a range
    mesh, model, study, aluminium, quick = cooled_block(film_band=False)
    plain = card_for_result(mesh, study, aluminium, quick, geometry=model, thickness_device="numpy")
    assert "film_uncertainty" not in by_name(plain)
    assert ("not counting the film coefficients, uncertain by up to" in headline(plain)
            and "whose effect on the temperatures was not worked out" in headline(plain))
    assert by_name(plain)["fidelity"].details["not_run"] == {
        "film_uncertainty": "the run did not solve with the films at the ends of their uncertainty"}
    entry, = plain.other_errors["temperature"]  # named all the same, without a range: it was not measured
    assert set(entry) == {"source", "text"} and "was not worked out" in entry["text"]
