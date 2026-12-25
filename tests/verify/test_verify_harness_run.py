"""The harness end to end on a few fast benchmark cases: real geometry, mesher and in-house solver, coarse meshes.

A second backend is replaced by small stand-in runners to exercise every way a solve can fail to happen
(refused, missing, error, over the node budget, extension not honoured, stopped early). Each test states what
it expects and why. The long full run is not a test.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from fea.core.errors import ConvergenceError, NotSupportedError
from fea.core.results import Provenance, ResultSet, ResultStep
from fea.verify.cases import get_case
from fea.verify.harness import _inhouse_runner, load_report, run_all, run_case

THREADS = 4
#: In-house and CalculiX agree to about 1e-6 on a linear case (ledger); the .frd file carries six digits.
PARITY_LIMIT = 2e-5


def refusing(mesh, study, materials, **kwargs):
    raise NotSupportedError("this backend is switched off for the test", code="test_refuses", hint="none")


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("verify_harness")


@pytest.fixture(scope="module")
def report(workdir):
    """Two cases on the coarse level: in-house for real, 'ccx' replaced by a runner that refuses every study."""
    events = []
    out = run_all(["patch_uniaxial", "slab_1d_convection"], levels=("coarse",), workdir=workdir, integration=("standard",),
                  threads=THREADS, runners={"ccx": refusing}, progress=lambda f, m: events.append((f, m)))
    out.environment["events"] = events
    return out


def test_inhouse_reproduces_the_exact_cases_and_the_refusal_is_not_run(report):
    assert report.variants == ["inhouse:standard", "ccx"] and [c.id for c in report.cases] == [
        "patch_uniaxial", "slab_1d_convection"]
    mine, theirs = report.summary.per_variant["inhouse:standard"], report.summary.per_variant["ccx"]
    n = sum(len(get_case(c.id).targets) for c in report.cases)
    assert n == report.summary.n_targets == 15
    # both cases have solutions TET10 holds exactly, so every in-house target passes its (round-off) band
    assert (mine.total, mine.passed, mine.missed, mine.not_run) == (n, n, 0, 0)
    assert (theirs.total, theirs.passed, theirs.missed, theirs.not_run) == (n, 0, 0, n)
    patch = report.case("patch_uniaxial")
    ux = patch.result("ux_corner", "coarse", "inhouse:standard")
    assert ux.verdict == "pass" and abs(ux.relative_error) < 1e-10 and ux.n_nodes == patch.meshes[0].n_nodes > 0
    assert ux.wall_time > 0 and ux.fail_band == pytest.approx(1e-10 * abs(ux.reference))
    refused = [r for r in patch.runs if r.variant == "ccx"]
    assert [r.status for r in refused] == ["refused"] and refused[0].code == "test_refuses"
    gone = patch.result("ux_corner", "coarse", "ccx")
    assert gone.verdict == "not_run" and gone.value is None
    assert gone.reason == "refused: this backend is switched off for the test"
    ran = next(r for r in patch.runs if r.variant == "inhouse:standard")
    assert ran.status == "ran" and ran.integration == "standard" and ran.threads == THREADS and ran.solver
    assert not patch.parity and report.summary.worst_misses == []
    heat = report.case("slab_1d_convection").result("heat_in_cooled", "coarse", "inhouse:standard")
    assert heat.verdict == "pass" and "surface integral" in heat.detail  # a convection face has no nodal reaction heat


def test_report_carries_versions_settings_and_progress(report):
    assert report.threads == THREADS and report.integration == ["standard"] and report.levels == ["coarse"]
    assert report.integration_rules["standard"]["stiffness"] == 4
    assert {"gmsh", "fea", "numpy", "scipy"} <= set(report.versions)  # mesher and in-house solver versions
    assert report.targets_source.endswith("targets.yaml") and report.date
    assert any("indicative only" in note for note in report.notes)
    events = report.environment["events"]
    assert [m for _, m in events[:2]] == ["case 1 of 2: patch_uniaxial", "case 2 of 2: slab_1d_convection"]
    assert events[-1][0] == 1.0


def test_report_files_are_written_and_reused(report, workdir):
    assert load_report(workdir / "report.json").summary == report.summary
    page = (workdir / "report.md").read_text(encoding="utf-8")
    assert "### patch_uniaxial" in page and "| inhouse:standard | 15 | 15 | 0 | 0 | 0 |" in page
    json.loads((workdir / "cases" / "patch_uniaxial.json").read_text(encoding="utf-8"))

    def never(*args, **kwargs):
        raise AssertionError("a reused case must not be solved again")

    again = run_all(["patch_uniaxial"], levels=("coarse",), workdir=workdir, integration=("standard",), threads=THREADS,
                    runners={"inhouse": never, "ccx": never}, reuse=True, write=False)
    assert again.cases[0].results == report.case("patch_uniaxial").results
    assert any("read back" in note for note in again.notes)


def test_a_wrong_result_is_a_miss(workdir):
    """A solver whose displacements are 2 % too large misses the displacement targets and nothing else."""
    def two_percent_off(mesh, study, materials, **kwargs):
        result = _inhouse_runner(mesh, study, materials, **kwargs)
        for step in result.steps:
            step.node_fields["displacement"] = 1.02 * step.node_fields["displacement"]
        return result

    case = run_case("patch_uniaxial", backends=("inhouse",), levels=("coarse",), workdir=workdir, integration="standard",
                    threads=THREADS, runners={"inhouse": two_percent_off})
    verdicts = {r.target: r.verdict for r in case.results}
    assert {k: v for k, v in verdicts.items() if k.startswith("u")} == {
        "ux_corner": "miss", "uy_corner": "miss", "uz_corner": "miss"}
    assert all(v == "pass" for k, v in verdicts.items() if not k.startswith("u"))
    assert case.result("ux_corner", "coarse", "inhouse:standard").relative_error == pytest.approx(0.02, rel=1e-6)
    counts = case.headline["inhouse:standard"]
    assert (counts.passed, counts.missed, counts.not_run) == (8, 3, 0)


def test_missing_and_crashing_runners_are_recorded_and_the_run_goes_on(workdir):
    def missing(*args, **kwargs):
        raise ImportError("No module named 'fea.nowhere'")

    def crashing(*args, **kwargs):
        raise RuntimeError("boom")

    out = run_all(["slab_1d_convection", "patch_uniaxial"], levels=("coarse",), workdir=workdir, integration="standard",
                  threads=THREADS, runners={"inhouse": missing, "ccx": crashing}, write=False)
    assert [c.id for c in out.cases] == ["slab_1d_convection", "patch_uniaxial"]  # neither failure stopped the run
    for case in out.cases:
        by_variant = {r.variant: r for r in case.runs}
        assert by_variant["inhouse:standard"].status == "refused" and by_variant["inhouse:standard"].code == "runner_missing"
        assert "could not be imported" in by_variant["inhouse:standard"].reason
        assert by_variant["ccx"].status == "failed" and by_variant["ccx"].reason == "RuntimeError: boom"
        assert case.status == "not_run" and all(r.verdict == "not_run" and r.reason for r in case.results)
    total = out.summary.per_variant["ccx"]
    assert (total.passed, total.missed, total.not_run) == (0, 0, 15)


def test_a_case_that_cannot_be_set_up_or_needs_an_unknown_extension_waits(workdir, monkeypatch):
    """A case the contract cannot express yet is listed as waiting; it neither runs without its needs nor stops the run."""
    import fea.verify.harness as harness
    from fea.verify.cases.base import _Model

    class RigidWall(_Model):  # stands for an extension a later case may bring and the harness does not know
        kind: str = "rigid_wall"
        face: str = "x0"

    needy = get_case("slab_1d_convection").model_copy(update={"id": "needs_a_wall"})
    object.__setattr__(needy, "extensions", [RigidWall()])  # past the model's own check, as a newer case model would be

    def never(*args, **kwargs):
        raise AssertionError("a case must not be run without what it needs")

    waiting = run_case(needy, levels=("coarse",), workdir=workdir, integration="standard",
                       runners={"inhouse": never, "ccx": never})
    assert waiting.status == "not_run" and waiting.extensions == ["'rigid_wall' (the harness cannot apply it: the case waits)"]
    assert {r.code for r in waiting.runs} == {"extension_unknown"} and {r.status for r in waiting.runs} == {"skipped"}
    assert all(r.verdict == "not_run" and "waiting: the case needs 'rigid_wall'" in r.reason for r in waiting.results)

    real = harness._run_case

    def breaks_on_one(case, opts):
        if case.id == "slab_1d_convection":
            raise TypeError("StudySpec has no field 'initial_velocity'")
        return real(case, opts)

    monkeypatch.setattr(harness, "_run_case", breaks_on_one)
    out = run_all(["slab_1d_convection", "patch_uniaxial"], backends=("inhouse",), levels=("coarse",), workdir=workdir,
                  integration="standard", threads=THREADS, write=False)
    broken, fine = out.cases
    assert broken.status == "not_run" and "TypeError: StudySpec has no field 'initial_velocity'" in broken.reason
    assert len(broken.results) == 4 and all(r.verdict == "not_run" for r in broken.results)
    assert fine.status == "ran" and fine.headline["inhouse:standard"].passed == 11  # the run went on
    listed = out.summary.not_run
    assert [(x.case, x.variant, x.targets) for x in listed] == [("slab_1d_convection", "inhouse:standard", 4)]
    assert "could not be set up" in listed[0].reason
    from fea.verify.harness_report import markdown
    assert "| slab_1d_convection | inhouse:standard | 4 | yes |" in markdown(out)


def test_a_size_at_a_point_reaches_the_mesher(workdir):
    """The contact case asks for a quarter of its contact radius (1.4812 mm) around the point of contact. Without it the
    mesh had 2,522 nodes, edges of 5 mm and more at the contact, and CalculiX found no contact at all."""
    (size,) = get_case("hertz_sphere_flat").study_for("coarse").mesh.point_sizes
    assert size.point == (0.0, 0.0, 0.0) and size.size == pytest.approx(1.4812e-3 / 4, rel=1e-4)
    report = run_case("hertz_sphere_flat", workdir=workdir, levels="coarse", backends="inhouse", integration="standard",
                      runners={"inhouse": refusing})
    assert report.meshes[0].status == "meshed" and report.meshes[0].n_nodes > 3 * 2522


def test_a_mesh_over_the_node_budget_is_reported_not_solved(workdir):
    def never(*args, **kwargs):
        raise AssertionError("a mesh over the budget must not be solved")

    case = run_case("slab_1d_convection", backends=("inhouse",), levels=("coarse",), workdir=workdir, max_nodes=100,
                    integration="standard", runners={"inhouse": never})
    assert case.meshes[0].status == "over_budget" and case.meshes[0].n_nodes > 100
    assert case.runs[0].status == "skipped" and case.runs[0].code == "mesh_over_budget"
    assert all(r.verdict == "not_run" and "above the harness budget of 100" in r.reason for r in case.results)


def test_a_mesh_with_an_inverted_element_is_reported_not_solved(workdir, monkeypatch):
    """The size measure integrates every element and raises on an inverted one: the level is 'not run', not a crash."""
    import fea.verify.convergence as convergence
    from fea.core.errors import MeshError

    def inverted(mesh):
        raise MeshError("3 elements have a non-positive Jacobian", code="inverted_elements")

    def never(*args, **kwargs):
        raise AssertionError("an unusable mesh must not be solved")

    monkeypatch.setattr(convergence, "characteristic_size", inverted)
    case = run_case("slab_1d_convection", backends=("inhouse",), levels=("coarse",), workdir=workdir,
                    integration="standard", runners={"inhouse": never})
    assert case.meshes[0].status == "failed" and "inverted_elements" in case.meshes[0].reason
    assert case.runs[0].status == "skipped" and case.runs[0].code == "mesh_failed" and case.status == "not_run"
    assert all(r.verdict == "not_run" and "non-positive Jacobian" in r.reason for r in case.results)


def test_edge_supports_are_applied_and_confirmed_or_the_case_is_not_run(workdir):
    """FV52 holds u_z on four bottom edges, which the study contract cannot say: the harness adds them."""
    honest = run_case("nafems_fv52", backends=("inhouse",), levels=("coarse",), workdir=workdir, integration="standard",
                      threads=THREADS)
    run = honest.runs[0]
    assert run.status == "ran" and len(run.extensions) == 4 and all("edge support" in line for line in run.extensions)
    rigid = honest.result("rigid_modes", "coarse", "inhouse:standard")
    assert rigid.value == 3.0 and rigid.verdict == "pass"  # u_z held on the edges leaves three in-plane motions free
    f1 = honest.result("f1", "coarse", "inhouse:standard")
    assert f1.verdict == "pass" and -0.08 < f1.relative_error < 0.0  # a solid under a line support comes out low

    def forgets_the_edges(mesh, study, materials, **kwargs):
        return _inhouse_runner(mesh, study.model_copy(update={"supports": []}), materials, **kwargs)

    cheated = run_case("nafems_fv52", backends=("inhouse",), levels=("coarse",), workdir=workdir, integration="standard",
                       threads=THREADS, runners={"inhouse": forgets_the_edges})
    assert cheated.runs[0].status == "skipped" and cheated.runs[0].code == "extension_not_confirmed"
    assert all(r.verdict == "not_run" and r.value is None for r in cheated.results)
    assert "is not in the result" in cheated.results[0].reason


def test_a_run_that_stops_early_gives_the_limit_load(workdir):
    """The perfectly plastic cylinder is meant to stop: the last converged load factor times the load is the answer."""
    reference = get_case("epp_thick_cylinder").targets[0].extraction.reference
    exact = get_case("epp_thick_cylinder").targets[0].value

    def stops_at(factor):
        def runner(mesh, study, materials, **kwargs):
            steps = [ResultStep(index=i, kind="increment", value=v,
                                node_fields={"displacement": np.zeros((mesh.n_nodes, 3))})
                     for i, v in enumerate(np.linspace(0.1, factor, 5))]
            error = ConvergenceError("the increment fell below the minimum", details={"last_load_factor": factor})
            error.partial = ResultSet(study={}, steps=steps, provenance=Provenance(backend="test"),
                                      summary={"completed": False, "reached": factor})
            raise error
        return runner

    good = run_case("epp_thick_cylinder", backends=("inhouse",), levels=("coarse",), workdir=workdir,
                    integration="standard", runners={"inhouse": stops_at(exact / reference)})
    run, limit = good.runs[0], good.results[0]
    assert run.status == "partial" and run.reached == pytest.approx(exact / reference) and "below the minimum" in run.reason
    assert limit.verdict == "pass" and limit.value == pytest.approx(exact, rel=1e-12)
    early = run_case("epp_thick_cylinder", backends=("inhouse",), levels=("coarse",), workdir=workdir,
                     integration="standard", runners={"inhouse": stops_at(0.8 * exact / reference)})
    assert early.results[0].verdict == "miss" and early.results[0].relative_error == pytest.approx(-0.2)


def test_parity_and_convergence_records(workdir):
    """A stand-in 'ccx' that returns the in-house result moved by 1e-6 gives a parity of 1e-6; three levels give an order."""
    def nearly_the_same(mesh, study, materials, **kwargs):
        result = _inhouse_runner(mesh, study, materials, **kwargs)
        for step in result.steps:
            step.node_fields["displacement"] = (1.0 + 1e-6) * step.node_fields["displacement"]
        return result

    case = run_case("lame_cylinder", workdir=workdir, integration="standard", threads=THREADS,
                    runners={"ccx": nearly_the_same})
    assert [m.status for m in case.meshes] == ["meshed"] * 3
    sizes = [m.h for m in case.meshes]
    assert sizes[0] > sizes[1] > sizes[2]
    assert len(case.parity) == 3
    for record in case.parity:
        assert record.variant == "inhouse:standard" and record.fields["displacement"] == pytest.approx(1e-6, rel=1e-3)
        assert record.fields["stress"] == 0.0
        assert record.targets["ur_bore"] == pytest.approx(1e-6, rel=1e-3) and record.targets["hoop_bore"] == 0.0
    bore = next(c for c in case.convergence if c.target == "ur_bore" and c.variant == "inhouse:standard")
    assert bore.levels == ["coarse", "medium", "fine"] and bore.sizes == sizes and len(bore.values) == 3
    assert bore.expected_order == 3.0 and bore.order_vs_reference is not None and bore.convergence is not None
    # the radial displacement of the Lame cylinder converges: the fine mesh is nearer the closed form than the coarse
    errors = [abs(v - case.targets[0].reference) for v in bore.values]
    assert errors[2] < errors[0] and case.result("ur_bore", "fine", "inhouse:standard").verdict == "pass"


def test_stopped_runs_are_compared_at_the_highest_load_factor_both_converged_at(workdir):
    """Two runs that stop at different loads: the fields at 0.5, which both have, are compared; 0.7 and 0.8 are not."""
    def stops_after(factors, scale):
        def runner(mesh, study, materials, **kwargs):
            shape = np.outer(np.linspace(0.0, 1.0, mesh.n_nodes), [1.0, 0.0, 0.0])
            steps = [ResultStep(index=i, kind="increment", value=v, node_fields={"displacement": scale * v * shape})
                     for i, v in enumerate(factors)]
            error = ConvergenceError("stopped", details={"last_load_factor": factors[-1]})
            error.partial = ResultSet(study={}, steps=steps, provenance=Provenance(backend="test"),
                                      summary={"completed": False, "reached": factors[-1]})
            raise error
        return runner

    def parity(theirs):
        case = run_case("epp_thick_cylinder", levels=("coarse",), workdir=workdir, integration="standard",
                        runners={"inhouse": stops_after((0.25, 0.5, 0.7), 1.0 + 1e-6), "ccx": stops_after(theirs, 1.0)})
        return case.parity[0]

    shared = parity((0.25, 0.5, 0.8))
    assert shared.fields["displacement"] == pytest.approx(1e-6, rel=1e-6)
    assert shared.scales["displacement"] == pytest.approx(0.5)  # the state at 0.5, not a last state
    assert "load factor 0.5" in shared.note
    apart = parity((0.3, 0.6))
    assert apart.fields == {} and "no converged state at the same load factor" in apart.note


def test_two_zero_fields_give_no_ratio_and_no_order(workdir):
    """Free expansion has no stress: every engine returns round-off there, which the case's own band calls zero."""
    def the_same(mesh, study, materials, **kwargs):
        return _inhouse_runner(mesh, study, materials, **kwargs)

    case = run_case("free_expansion", workdir=workdir, integration="standard", threads=THREADS,
                    runners={"ccx": the_same})
    assert len(case.parity) == 3
    for record in case.parity:
        assert record.fields["stress"] is None and "zero within the case's band" in record.note
        assert record.fields["displacement"] < 1e-9 and record.scales["displacement"] > 1e-5  # metres of expansion
    stress = next(c for c in case.convergence if c.target == "von_mises_max" and c.variant == "inhouse:standard")
    assert stress.order_vs_reference is None and stress.order_three_grid is None
    assert "zero within the target's tightest band" in stress.note
    assert all(r.verdict == "pass" for r in case.results)


def test_variants_that_cannot_apply_to_a_kind_of_study_are_named():
    """The explicit engine has one integration rule, and CalculiX has no cooling study: both refuse on every mesh."""
    from types import SimpleNamespace

    from fea.core.study import StudyType
    from fea.verify.harness import _not_applicable, _Variant

    ours, same_rules, theirs = (_Variant("inhouse:standard", "inhouse", "standard"), _Variant("inhouse:calculix", "inhouse", "calculix"),
                                _Variant("ccx", "ccx", None))
    usual, own = SimpleNamespace(custom=frozenset()), SimpleNamespace(custom=frozenset({"inhouse", "ccx"}))
    impact, static = get_case("impact_bar_wall"), get_case("patch_uniaxial")
    assert impact.study.transient.scheme == "explicit"
    why = _not_applicable(impact, same_rules, usual)
    assert why == "the explicit engine has one integration rule, that of preset 'standard', and refuses 'calculix' by name"
    assert _not_applicable(impact, ours, usual) is None
    assert _not_applicable(impact, theirs, usual) is None, "CalculiX has dynamic studies; what it refuses there is per case"
    assert [_not_applicable(static, v, usual) for v in (ours, same_rules, theirs)] == [None, None, None]
    cooling = SimpleNamespace(study=static.study.model_copy(update={"type": StudyType.ELECTRONICS_COOLING}))
    assert _not_applicable(cooling, theirs, usual) == "CalculiX has no electronics_cooling study"
    assert _not_applicable(cooling, ours, usual) is None
    # a runner the caller supplied is always run: the harness cannot know what it takes
    assert _not_applicable(impact, same_rules, own) is None and _not_applicable(cooling, theirs, own) is None


def test_a_case_with_no_variant_that_applies_waits_and_says_why(tmp_path):
    """Asked for the one preset the explicit engine refuses: nothing is built or meshed, and the reason is on the case."""
    case = run_case("impact_bar_wall", backends=("inhouse",), integration="calculix", levels=("coarse",), workdir=tmp_path)
    assert case.status == "not_run" and not case.meshes and not case.runs and not case.results
    assert case.reason.startswith("no variant that was asked for applies to this case: inhouse:calculix: the explicit engine")
    assert list(case.not_applicable) == ["inhouse:calculix"]


@pytest.mark.gpu
def test_a_preset_the_explicit_engine_refuses_is_left_out_of_an_impact_case(tmp_path):
    """With the default presets an impact case used to carry one refused run and a 'not run' for every target on every
    mesh. The preset is now left out and named; the other one runs as before (two outputs of the event are enough)."""
    case = get_case("impact_bar_wall")
    short = case.study.transient.model_copy(update={"duration": 2 * case.study.transient.output_interval})
    report = run_case(case.model_copy(update={"study": case.study.model_copy(update={"transient": short})}),
                      backends=("inhouse",), levels=("coarse",), workdir=tmp_path)
    assert list(report.not_applicable) == ["inhouse:calculix"]
    assert [(r.variant, r.status) for r in report.runs] == [("inhouse:standard", "ran")], report.runs[0].reason
    assert {r.variant for r in report.results} == {"inhouse:standard"}
    assert any(note.startswith("inhouse:calculix was left out: the explicit engine has one integration rule")
               for note in report.harness_notes)
    assert "inhouse:calculix" not in report.headline and report.headline["inhouse:standard"].total == len(case.targets)


def test_unknown_names_are_refused_before_anything_runs(tmp_path):
    from fea.core.errors import InputError, NotFoundError

    with pytest.raises(InputError, match="unknown mesh level"):
        run_case("patch_uniaxial", levels=("finest",), workdir=tmp_path)
    with pytest.raises(InputError, match="unknown integration preset"):
        run_case("patch_uniaxial", integration="exact", workdir=tmp_path)
    with pytest.raises(InputError, match="unknown backend"):
        run_case("patch_uniaxial", backends=("abaqus",), workdir=tmp_path)
    with pytest.raises(NotFoundError):
        run_all(["no_such_case"], workdir=tmp_path, write=False)


@pytest.mark.ccx
def test_inhouse_against_calculix_on_the_same_mesh(workdir):
    """With CalculiX's own integration rules the two engines agree to output precision on the patch test."""
    case = run_case("patch_uniaxial", levels=("coarse",), workdir=workdir, integration="calculix", threads=THREADS)
    statuses = {r.variant: (r.status, r.reason) for r in case.runs}
    # the messages carry what a one-off failure would need: each run's status and reason, and the parity record
    assert statuses["ccx"][0] == "ran", f"CalculiX did not run: {statuses}"
    assert statuses["inhouse:calculix"][0] == "ran", f"the in-house solve did not run: {statuses}"
    assert case.parity, f"no parity record: {statuses}"
    record = case.parity[0]
    assert record.variant == "inhouse:calculix" and record.fields["displacement"] < PARITY_LIMIT, record
    assert record.worst_target < PARITY_LIMIT, record
    # CalculiX's nodal stress is read from its .frd file (six digits): it cannot meet a 1e-10 band, and that is a miss
    assert case.result("ux_corner", "coarse", "inhouse:calculix").verdict == "pass"
    assert case.result("sxx_max", "coarse", "ccx").verdict == "miss"
