"""The study adapter: a ``nonlinear_static`` StudySpec through ``run_nonlinear_study`` against closed forms."""

import json
import threading

import numpy as np
import pytest
from nonlinear_helpers import assigned, faces
from test_large_deformation import elastica_tip

from fea.core.errors import ConvergenceError, InputError, JobCancelled, NotSupportedError
from fea.core.geometry import BodiesById
from fea.core.materials import Material
from fea.core.results import ResultSet
from fea.core.study import (
    Amplitude,
    Contact,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TemperatureChange,
)
from fea.core.testing import box_mesh
from fea.nonlinear import NewtonControls
from fea.nonlinear.study import option_names, plan_study, run_nonlinear_study, supported

#: Homogeneous states against closed forms, relative.
UNIAXIAL_TOL = 1.0e-8
#: Cantilever tip displacement against the elastica, relative (the tolerance of the driver-level test).
ELASTICA_TOL = 0.02

E, NU, SY, H = 200e9, 0.3, 250e6, 10e9
ALPHA = 1.2e-5
HARDENING = Material(name="hardening", youngs_modulus=E, poisson_ratio=NU, density=7800.0, plastic_curve=[(SY, 0.0), (SY + H, 1.0)],
                     thermal_expansion=ALPHA)
EPP = Material(name="epp", youngs_modulus=E, poisson_ratio=NU, density=7800.0, yield_strength=SY, thermal_expansion=ALPHA)


def _bar_study(stress: float, material: Material = HARDENING, *, large: bool = False, increment: float = 0.25,
               **solver) -> StudySpec:
    """A 2 x 1 x 1 m bar on three sliding planes, pulled along x by a force on its end face (1 m^2)."""
    return StudySpec(
        name="bar", type="nonlinear_static", materials=[assigned(material)],
        supports=[Frictionless(faces=faces(1)), Frictionless(faces=faces(3)), Frictionless(faces=faces(5))],
        loads=[ForceLoad(faces=faces(2), vector=(stress, 0.0, 0.0))],
        nonlinear=NonlinearOptions(large_deformation=large, plasticity=True, initial_increment=increment, max_increment=increment),
        solver=SolverOptions(**solver),
    )


def _bar():
    return box_mesh((2.0, 1.0, 1.0), (2, 1, 1))


def test_plastic_bar_through_the_study_contract_matches_the_closed_form():
    """Linear hardening: strain = sigma / E + (sigma - sy) / H after yield; the bar is 2 m long."""
    mesh, study = _bar(), _bar_study(1.2 * SY)
    assert supported(study) == (True, "")
    seen = []
    result = run_nonlinear_study(mesh, study, {1: HARDENING}, progress=lambda f, m: seen.append(f))
    assert isinstance(result, ResultSet) and result.study == study.model_dump(mode="json")
    assert [s.kind for s in result.steps] == ["increment"] * 4
    assert [s.value for s in result.steps] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    for step in result.steps:
        sigma = step.value * 1.2 * SY
        plastic = max(sigma - SY, 0.0) / H
        strain = sigma / E + plastic
        tip = step.node_fields["displacement"][mesh.face_nodes(2), 0]
        assert np.abs(tip - 2.0 * strain).max() < UNIAXIAL_TOL * 2.0 * strain
        assert np.abs(step.elem_fields["stress_ip"][..., 0] - sigma).max() < UNIAXIAL_TOL * SY
        assert np.abs(step.elem_fields["plastic_strain_ip"] - plastic).max() < UNIAXIAL_TOL
        assert step.meta["converged"] and step.meta["iterations"] >= 1
    summary = result.summary
    assert summary["completed"] is True and summary["load_factor"] == 1.0 and summary["model"] == "j2_small"
    assert summary["load_factors_reached"] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert summary["max_plastic_strain"] == pytest.approx(0.2 * SY / H, rel=1e-8)
    assert summary["max_von_mises_ip"] == pytest.approx(1.2 * SY, rel=1e-8)
    assert summary["max_displacement"] > 2.0 * (1.2 * SY / E + 0.2 * SY / H)
    assert summary["applied_force"] == pytest.approx([1.2 * SY, 0.0, 0.0], abs=1e-3)
    assert summary["reaction_force"] == pytest.approx([-1.2 * SY, 0.0, 0.0], abs=1e-3)
    assert np.sum(summary["support_reactions"], axis=0) == pytest.approx(summary["reaction_force"], abs=1e-3)
    assert summary["support_reactions"][0] == pytest.approx([-1.2 * SY, 0.0, 0.0], abs=1e-3)
    json.dumps(summary)  # headline numbers are JSON-safe
    # the increment history sits where the confidence gates read it, and the gates were graded from it
    history = summary["increment_history"]
    assert [h["load_factor"] for h in history] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert all(h["converged"] and not h["cutback"] for h in history)
    gates = pytest.importorskip("fea.studies.gates")
    again = {c.name: c.status for c in gates.nonlinear_gates(history, max_iterations=summary["max_iterations"])}
    checks = {c.name: c for c in result.checks}
    for name in (gates.NL_CONVERGED, gates.NL_CUTBACKS, gates.NL_ITERATION_LIMIT):
        assert checks[name].status == again[name] == "pass"
    assert checks["equilibrium"].status == "pass" and checks["equilibrium"].details["taken_on"] == "the undeformed shape"
    assert checks["rigid_body_restraint"].status == "pass"
    prov = result.provenance
    assert prov.backend == "inhouse-cpu" and prov.linear_solver == "superlu" and prov.precision == "fp64"
    assert prov.n_dof == mesh.n_dof and prov.residual < 1e-8 and prov.integration_points == {"stiffness": 4, "geometric": 4}
    assert prov.options["controls"]["max_iterations"] == NewtonControls().max_iterations
    assert result.assumptions and seen == sorted(seen) and 0.0 <= seen[0] and seen[-1] <= 1.0


@pytest.mark.parametrize("model", [None, "hencky"])
def test_large_rotation_cantilever_through_the_study_contract_matches_the_elastica(model):
    """P L^2 / (E I) = 4: w/L = 0.66996, u/L = 0.32894 (Mattiasson 1981; Bisshopp and Drucker 1945)."""
    length, width, depth = 1.0, 0.05, 0.05
    mesh = box_mesh((length, width, depth), (20, 1, 1))
    beam = Material(name="beam", youngs_modulus=E, poisson_ratio=0.0, density=7800.0)
    force = 4.0 * E * (width * depth**3 / 12.0) / length**2
    study = StudySpec(
        name="cantilever", type="nonlinear_static", materials=[assigned(beam)],
        supports=[Fixed(faces=faces(1))], loads=[ForceLoad(faces=faces(2), vector=(0.0, 0.0, force))],
        nonlinear=NonlinearOptions(large_deformation=True, plasticity=False, initial_increment=0.05, max_increment=0.25),
        solver=SolverOptions(extra={} if model is None else {"nl_model": model}),
    )
    result = run_nonlinear_study(mesh, study, {1: beam})
    assert result.summary["model"] == (model or "svk") and result.summary["large_deformation"] is True
    tip = result.steps[-1].node_fields["displacement"][mesh.face_nodes(2)].mean(axis=0)
    w_ref, u_ref = elastica_tip(4.0)
    print(f"{result.summary['model']} cantilever through the adapter: {result.summary['increments']} increments, "
          f"{result.summary['iterations']} iterations, w/L = {tip[2]:.5f} (elastica {w_ref:.5f}), "
          f"u/L = {-tip[0]:.5f} (elastica {u_ref:.5f})")
    assert abs(tip[2] - w_ref) < ELASTICA_TOL * w_ref
    assert abs(-tip[0] - u_ref) < ELASTICA_TOL * u_ref
    assert tip[2] < 0.55 * (4.0 / 3.0)  # far from the linear answer w/L = 4/3
    assert result.summary["reaction_force"] == pytest.approx([0.0, 0.0, -force], abs=1e-6 * force)
    balance = {c.name: c for c in result.checks}["equilibrium"]
    # the dead force has moved with the tip: moments balance on the deformed shape only
    assert balance.status == "pass" and balance.details["taken_on"] == "the deformed shape"


def _refused():
    good = _bar_study(0.5 * SY)
    amplitude = good.model_copy(update={
        "amplitudes": [Amplitude(name="ramp", points=[(0.0, 0.0), (1.0, 1.0)])],
        "loads": [ForceLoad(faces=faces(2), vector=(1e6, 0.0, 0.0), amplitude="ramp")]})
    return {
        "study type": (good.model_copy(update={"type": "static"}), "nonlinear_static studies"),
        "load history": (amplitude, "load history 'ramp'"),
        "unknown option": (_bar_study(0.5 * SY, extra={"nl_tolerance": 1e-6}), "unknown option 'nl_tolerance'"),
        "option value": (_bar_study(0.5 * SY, extra={"nl_max_iterations": 0}), "nl_max_iterations must be a whole number"),
        "option type": (_bar_study(0.5 * SY, extra={"nl_line_search": "yes"}), "nl_line_search must be true or false"),
        "rule": (_bar_study(0.5 * SY, extra={"nl_rule_points": 5}), "nl_rule_points must be one of 4, 14, 15, 24"),
        "model": (_bar_study(0.5 * SY, extra={"nl_model": "corotational"}), "nl_model must be one of"),
        "contact": (good.model_copy(update={"contacts": [Contact(kind="frictionless", faces_a=faces(2), faces_b=faces(4))]}),
                    "has no contact"),
        "iterative solver": (_bar_study(0.5 * SY, linear_solver="pcg_amg"), "an iterative solver needs a positive definite"),
        "cholesky solver": (_bar_study(0.5 * SY, linear_solver="cholmod"), "a Cholesky factorisation needs a positive definite"),
        "gpu solver on the cpu": (_bar_study(0.5 * SY, linear_solver="cudss", device="cpu"), "runs on the GPU"),
        "heat conditions": (good.model_copy(update={"thermal": [FixedTemperature(faces=faces(1), temperature=300.0)]}),
                            "heat conditions"),
        "follower without large deformation": (
            good.model_copy(update={"loads": [PressureLoad(faces=faces(2), magnitude=1e6)],
                                    "solver": SolverOptions(extra={"nl_pressure": "follower"})}),
            "needs large_deformation"),
        "small model with follower pressure": (
            _bar_study(0.5 * SY, large=True, extra={"nl_model": "j2_small"}).model_copy(
                update={"loads": [PressureLoad(faces=faces(2), magnitude=1e6)]}),
            "cannot carry a follower pressure"),
    }


@pytest.mark.parametrize("case", sorted(_refused()))
def test_a_study_the_solver_cannot_run_is_refused_with_the_reason(case):
    study, reason = _refused()[case]
    ok, why = supported(study)
    assert ok is False and reason in why
    with pytest.raises(NotSupportedError) as info:
        run_nonlinear_study(_bar(), study, {1: HARDENING})
    assert info.value.code == "nonlinear_study_not_supported" and reason in info.value.message
    assert any(reason in r for r in info.value.details["reasons"]) and info.value.hint


def test_every_reason_is_reported_and_what_only_the_mesh_or_materials_tell_is_added():
    study = _bar_study(0.5 * SY, extra={"nl_bogus": 1, "nl_growth_factor": -2.0, "other_engine_key": 3})
    ok, why = supported(study)
    assert not ok and "nl_bogus" in why and "nl_growth_factor must be positive" in why and "other_engine_key" not in why
    assert all(name.startswith("nl_") for name in option_names()) and "nl_max_iterations" in option_names()
    # a material without thermal expansion under a temperature change: only the materials can tell
    bare = Material(name="bare", youngs_modulus=E, poisson_ratio=NU, density=7800.0)
    heated = _bar_study(0.0).model_copy(update={"loads": [TemperatureChange(bodies=BodiesById(ids=[1]), delta=50.0)]})
    assert supported(heated) == (True, "")
    ok, why = supported(heated, mesh=_bar(), materials={1: bare})
    assert not ok and "no thermal expansion coefficient" in why
    with pytest.raises(NotSupportedError, match="no thermal expansion"):
        run_nonlinear_study(_bar(), heated, {1: bare})
    # a bonded contact needs the mesh: faces that share no nodes cannot be tied
    tied = _bar_study(0.5 * SY).model_copy(update={"contacts": [Contact(kind="bonded", faces_a=faces(1), faces_b=faces(2))]})
    assert supported(tied) == (True, "")
    ok, why = supported(tied, mesh=_bar())
    assert not ok and "do not share their nodes" in why
    # a body without a material
    ok, why = supported(_bar_study(0.5 * SY), mesh=_bar(), materials={2: HARDENING})
    assert not ok and "no material was given for body id(s) [1]" in why


def test_an_unresolved_or_unheld_study_is_an_input_error():
    from fea.core.study import MaterialAssignment

    loose = _bar_study(0.5 * SY).model_copy(update={"materials": [MaterialAssignment(material=HARDENING)]})
    with pytest.raises(InputError) as info:
        run_nonlinear_study(_bar(), loose, {1: HARDENING})
    assert info.value.code == "study_not_resolved"
    free = _bar_study(0.5 * SY).model_copy(update={"supports": [Frictionless(faces=faces(1))]})
    with pytest.raises(InputError) as info:
        run_nonlinear_study(_bar(), free, {1: HARDENING})
    assert info.value.code == "unconstrained"


def test_options_of_the_study_reach_the_driver():
    mesh = _bar()
    study = _bar_study(1.2 * SY, increment=0.4, integration="full",
                       extra={"nl_max_iterations": 9, "nl_load_points": [0.5], "nl_line_search": False, "nl_output_every": 1})
    plan = plan_study(study)
    assert plan.rule_points == 15 and plan.controls.max_iterations == 9 and plan.controls.load_points == (0.5,)
    assert plan.controls.line_search is False and not plan.problems
    result = run_nonlinear_study(mesh, study, {1: HARDENING})
    assert 0.5 in [round(s.value, 12) for s in result.steps]  # an increment was made to end on the load point
    assert result.summary["integration_points"] == 15 and result.steps[-1].elem_fields["stress_ip"].shape == (mesh.n_tets, 15, 6)
    assert result.provenance.options["controls"]["max_iterations"] == 9
    assert result.steps[-1].meta["iteration_limit"] == 9
    tip = result.steps[-1].node_fields["displacement"][mesh.face_nodes(2), 0]
    assert np.abs(tip - 2.0 * (1.2 * SY / E + 0.2 * SY / H)).max() < UNIAXIAL_TOL
    # the caller's controls are the starting point; the study's options win; a rule set either way is said
    forced = run_nonlinear_study(mesh, _bar_study(1.2 * SY, extra={"nl_rule_points": 14}), {1: HARDENING},
                                 controls=NewtonControls(max_iterations=7, rule_points=24))
    assert forced.summary["integration_points"] == 14 and forced.provenance.options["controls"]["max_iterations"] == 7
    assert any("nl_rule_points" in note for note in forced.provenance.notes)
    by_caller = run_nonlinear_study(mesh, _bar_study(1.2 * SY), {1: HARDENING}, controls=NewtonControls(rule_points=24))
    assert by_caller.summary["integration_points"] == 24
    assert any("caller's controls" in note for note in by_caller.provenance.notes)


def test_a_stop_at_a_limit_load_keeps_the_converged_increments():
    """A perfectly plastic bar pulled 20 % above its yield load has no equilibrium beyond load factor 1 / 1.2."""
    mesh = _bar()
    study = _bar_study(1.2 * SY, EPP).model_copy(update={"nonlinear": NonlinearOptions(
        large_deformation=False, plasticity=True, initial_increment=0.25, min_increment=1e-4)})
    with pytest.raises(ConvergenceError) as info:
        run_nonlinear_study(mesh, study, {1: EPP})
    err = info.value
    last = err.details["last_load_factor"]
    assert err.code == "not_converged" and 1.0 / 1.2 - 2e-3 < last <= 1.0 / 1.2 + 1e-12
    partial = err.partial
    assert isinstance(partial, ResultSet) and partial.steps and partial.steps[-1].value == pytest.approx(last)
    assert partial.summary["completed"] is False and partial.summary["load_factor"] == pytest.approx(last)
    assert partial.summary["reached"] == pytest.approx(last) and partial.summary["reached_quantity"] == "load factor"
    assert "did not converge" in partial.summary["stop_reason"] and partial.summary["target"] == 1.0
    assert partial.summary["increment_history"][-1]["converged"] is False
    assert partial.summary["max_von_mises_ip"] <= SY * (1 + 1e-8)
    checks = {c.name: c.status for c in partial.checks}
    assert checks["nonlinear_converged"] == "fail" and checks["equilibrium"] == "pass"
    assert err.details["completed"] is False and err.details["increments_converged"] == len(partial.steps)
    assert err.nonlinear_result.converged is False and err.nonlinear_result.state.u.shape == (mesh.n_dof,)
    json.dumps(err.to_dict())
    json.dumps(partial.summary)


def test_progress_and_cancel_from_the_study_runner():
    mesh, study = _bar(), _bar_study(0.5 * SY, increment=0.1)
    stop = threading.Event()
    seen = []

    def progress(fraction, message):
        seen.append(fraction)
        if len(seen) == 3:
            stop.set()

    with pytest.raises(JobCancelled):
        run_nonlinear_study(mesh, study, {1: HARDENING}, progress=progress, cancel=stop)
    assert len(seen) == 3
    with pytest.raises(JobCancelled):
        run_nonlinear_study(mesh, study, {1: HARDENING}, cancel=lambda: True)


def test_runs_through_the_study_runner_and_the_card_reads_its_gates():
    run = pytest.importorskip("fea.studies.run")
    mesh, study = _bar(), _bar_study(1.2 * SY)
    table = run.supported(study)
    assert table["nonlinear_static"]["inhouse"].status == "yes"
    result = run.run_study(mesh, study, {1: HARDENING}, backend="inhouse")
    assert result.summary["completed"] is True and result.confidence is not None
    card = {c.name: c.status for c in result.confidence.checks}
    assert card["nonlinear_converged"] == "pass" and card["nonlinear_iteration_limit"] == "pass"
    assert card["equilibrium"] == "pass"
    refused = run.supported(_bar_study(0.5 * SY, extra={"nl_bogus": 1}))["nonlinear_static"]["inhouse"]
    assert refused.status == "no" and "nl_bogus" in refused.reason


@pytest.mark.ccx
@pytest.mark.parametrize("large", [False, True])
def test_the_same_study_through_calculix(large, tmp_path):
    """One StudySpec, two solvers: the in-house Newton driver and CalculiX on the same mesh."""
    solve = pytest.importorskip("fea.ccx.solve")
    mesh = box_mesh((2.0, 1.0, 1.0), (4, 2, 2))
    study = _bar_study(1.2 * SY, large=large, increment=0.25)
    ours = run_nonlinear_study(mesh, study, {1: HARDENING})
    try:
        theirs = solve.run_ccx_study(mesh, study, {1: HARDENING}, workdir=tmp_path)
    except NotSupportedError as exc:  # the CalculiX path does not cover this study yet
        pytest.skip(f"run_ccx_study does not cover this study: {exc.message}")
    assert theirs.summary.get("completed", True) is True
    u_ours = ours.steps[-1].node_fields["displacement"]
    u_ccx = theirs.steps[-1].node_fields["displacement"]
    scale = np.abs(u_ours).max()
    diff = np.abs(u_ours - u_ccx).max() / scale
    peeq_ours = ours.summary["max_plastic_strain"]
    peeq_ccx = theirs.summary.get("max_plastic_strain")
    print(f"large_deformation={large}: max |u| {scale:.6e} m, in-house against CalculiX {diff:.2e} (relative), "
          f"max plastic strain {peeq_ours:.6e} against {peeq_ccx}")
    # small strain: the same theory, so the same numbers; finite strain: CalculiX's plasticity is formulated differently
    # (the driver-level comparison in test_ccx.py holds the two to 1 % there)
    assert diff < (1e-5 if not large else 1e-2)
    if peeq_ccx is not None:
        assert peeq_ccx == pytest.approx(peeq_ours, rel=1e-4 if not large else 2e-2)
    # CalculiX stops its iterations at a looser force balance than this driver: with large deformation its total
    # reaction is 1.3e-5 of the load away from the applied force (measured), ours 1e-13
    assert theirs.summary["reaction_total"] == pytest.approx(ours.summary["reaction_total"],
                                                             abs=(1e-6 if not large else 1e-4) * 1.2 * SY)
