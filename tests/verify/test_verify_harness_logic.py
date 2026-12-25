"""The harness's own logic on hand-made results: reading targets, verdicts, summaries and the report writers.

No mesher and no solver: the mesh is a small box and the fields are closed forms, so every expected number is
known exactly. Tolerances are stated inline.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from fea.core.geometry import BodiesById, BodiesByName
from fea.core.materials import Material
from fea.core.results import BodyMean, Provenance, ResultSet, ResultStep, ValueAtPoint
from fea.core.testing import BOX_FACES, box_mesh
from fea.verify.cases.base import (
    BucklingFactor,
    Citation,
    FieldExtreme,
    HeatFlow,
    LimitLoad,
    LineAverage,
    ModeFrequency,
    PointValue,
    ReactionResultant,
    RigidModeCount,
    Target,
    Tolerance,
    TotalMass,
)
from fea.verify.harness_extract import (
    ResultView,
    evaluate,
    evaluation_order,
    judge,
    read_selection,
    with_waiting_targets,
)
from fea.verify.harness_model import (
    CaseReport,
    MeshRecord,
    RunRecord,
    TargetInfo,
    TargetResult,
    VerificationReport,
    num,
    summarize,
)
from fea.verify.harness_report import markdown, write_reports

SIZE = (2.0, 1.0, 0.5)
RHO = 7850.0
CITE = Citation(document="test", access="free")


def target(name, extraction, value, *, fail=0.01, warn=None, absolute=None, unit="1") -> Target:
    bands = [Tolerance(kind="fail", relative=fail, absolute=absolute)]
    if warn is not None:
        bands.insert(0, Tolerance(kind="warn", relative=warn))
    return Target(name=name, quantity=name, extraction=extraction, value=value, unit=unit, tolerances=bands,
                  status="confirmed", basis="closed_form", citation=CITE, confirmation="test")


@pytest.fixture(scope="module")
def mesh():
    return box_mesh(SIZE, (4, 2, 2))


def view_of(mesh, steps, *, summary=None, complete=True, reached=None, fixed=()):
    result = ResultSet(study={}, steps=steps, provenance=Provenance(backend="test"), summary=summary or {})
    names = {**BOX_FACES}
    return ResultView(mesh=mesh, result=result, materials={1: Material(name="m", youngs_modulus=2e11, poisson_ratio=0.3,
                                                                        density=RHO)},
                      face_ids=lambda faces: [names[f] for f in faces], fixed_temperature_faces=frozenset(fixed),
                      complete=complete, reached=reached)


def static_step(mesh, value=1.0, kind="static", scale=1.0):
    x, y, z = mesh.nodes.T
    u = scale * np.column_stack([1e-3 * x, -2e-4 * y * x, 5e-4 * z * z])  # linear, bilinear, quadratic: all in TET10
    stress = np.zeros((mesh.n_nodes, 6))
    stress[:, 0] = 1e6 * (1.0 + x)
    stress[:, 1] = -3e5
    reaction = np.zeros((mesh.n_nodes, 3))
    nodes = mesh.face_nodes(BOX_FACES["x0"])
    reaction[nodes, 0] = -500.0 / nodes.size
    return ResultStep(index=0, kind=kind, value=value, node_fields={"displacement": u, "stress": stress,
                                                                    "reaction_force": reaction})


# ------------------------------------------------------------------------------------------ verdicts
def test_judge_pass_warn_miss_and_not_run():
    t = target("s", PointValue(field="stress", component="xx", point=(0, 0, 0)), 100.0, fail=0.10, warn=0.05)
    inside = judge(103.0, t)
    assert (inside.verdict, inside.warn) == ("pass", False)
    assert inside.error == pytest.approx(3.0) and inside.relative_error == pytest.approx(0.03)
    assert (inside.fail_band, inside.warn_band) == (pytest.approx(10.0), pytest.approx(5.0))
    warned = judge(92.0, t)
    assert (warned.verdict, warned.warn) == ("pass", True) and warned.relative_error == pytest.approx(-0.08)
    missed = judge(111.0, t)
    assert (missed.verdict, missed.warn) == ("miss", False)
    assert judge(110.0, t).verdict == "pass"  # exactly on the band is inside it
    assert judge(None, t).verdict == "not_run"
    assert judge(math.nan, t).verdict == "miss"  # a result that is not a number is never a pass


def test_judge_zero_reference_uses_the_absolute_band():
    t = target("zero", FieldExtreme(field="stress", component="yy", statistic="max_abs"), 0.0, fail=None, absolute=0.01)
    ok, bad = judge(0.004, t), judge(-0.02, t)
    assert ok.verdict == "pass" and ok.relative_error is None and ok.error == pytest.approx(0.004)
    assert bad.verdict == "miss" and bad.fail_band == pytest.approx(0.01)


def test_judge_takes_the_tightest_fail_band():
    t = target("x", TotalMass(), 10.0, fail=0.10)
    assert judge(10.6, t).verdict == "pass"  # alone, the 10 % band allows 1.0
    t.tolerances.append(Tolerance(kind="fail", absolute=0.5))  # a second fail band of 0.5: both must hold
    assert judge(10.6, t).verdict == "miss" and judge(10.6, t).fail_band == pytest.approx(0.5)
    assert judge(10.4, t).verdict == "pass"
    one = Tolerance(kind="fail", relative=0.01, absolute=0.5)  # within one tolerance the wider of the two counts
    assert one.band(10.0) == pytest.approx(0.5)


# --------------------------------------------------------------------------------- reading targets
def test_point_line_and_extreme_values_are_the_closed_forms(mesh):
    view = view_of(mesh, [static_step(mesh)])
    p = (1.3, 0.4, 0.2)
    ux = evaluate(target("ux", PointValue(field="displacement", component="x", point=p), 0.0), view)
    uy = evaluate(target("uy", PointValue(field="displacement", component="y", point=p), 0.0), view)
    uz = evaluate(target("uz", PointValue(field="displacement", component="z", point=p), 0.0), view)
    # TET10 holds these fields exactly: round-off only
    assert ux.value == pytest.approx(1e-3 * 1.3, rel=1e-12)
    assert uy.value == pytest.approx(-2e-4 * 0.4 * 1.3, rel=1e-12)
    assert uz.value == pytest.approx(5e-4 * 0.04, rel=1e-12)
    line = evaluate(target("mean", LineAverage(field="stress", component="xx", start=(0.0, 0.5, 0.25),
                                               end=(2.0, 0.5, 0.25), samples=5), 0.0), view)
    assert line.value == pytest.approx(1e6 * 2.0, rel=1e-12)  # mean of 1e6 (1 + x) over x = 0..2
    top = evaluate(target("max", FieldExtreme(field="stress", component="xx", statistic="max"), 0.0), view)
    low = evaluate(target("min", FieldExtreme(field="stress", component="xx", statistic="min", faces=["x1"]), 0.0), view)
    assert top.value == pytest.approx(3e6) and low.value == pytest.approx(3e6)
    mises = evaluate(target("vm", FieldExtreme(field="von_mises", statistic="max"), 0.0), view)
    # plane state with sxx = 3e6, syy = -3e5 and no shear: sqrt(sxx^2 + syy^2 - sxx syy)
    assert mises.value == pytest.approx(math.sqrt(9e12 + 9e10 + 9e11), rel=1e-12)
    outside = evaluate(target("out", PointValue(field="displacement", component="x", point=(9.0, 0.0, 0.0)), 0.0), view)
    assert outside.value is None and "outside the mesh" in outside.reason


def test_reaction_and_mass(mesh):
    view = view_of(mesh, [static_step(mesh)])
    r = evaluate(target("rx", ReactionResultant(faces=["x0"], component="x"), -500.0), view)
    assert r.value == pytest.approx(-500.0, rel=1e-12)
    magnitude = evaluate(target("r", ReactionResultant(faces=["x0"], component="magnitude"), 500.0), view)
    assert magnitude.value == pytest.approx(500.0, rel=1e-12)
    mass = evaluate(target("m", TotalMass(), 0.0), view)
    assert mass.value == pytest.approx(RHO * 2.0 * 1.0 * 0.5, rel=1e-12) and "harness" in mass.detail
    own = evaluate(target("m", TotalMass(), 0.0), view_of(mesh, [static_step(mesh)], summary={"total_mass": 7.0}))
    assert own.value == 7.0 and "solver" in own.detail


def test_heat_flow_from_reactions_and_from_the_flux(mesh):
    x = mesh.nodes[:, 0]
    flux = np.column_stack([np.full(mesh.n_nodes, 400.0), np.zeros(mesh.n_nodes), np.zeros(mesh.n_nodes)])  # W/m^2 along +x
    heat = np.zeros(mesh.n_nodes)
    hot = mesh.face_nodes(BOX_FACES["x0"])
    heat[hot] = 200.0 / hot.size  # 400 W/m^2 over the 0.5 m^2 face
    step = ResultStep(index=0, kind="thermal", value=1.0,
                      node_fields={"temperature": 300.0 - x, "heat_flux": flux, "reaction_heat": heat})
    view = view_of(mesh, [step], fixed=[BOX_FACES["x0"]])
    into_hot = evaluate(target("hot", HeatFlow(faces=["x0"]), 200.0, unit="W"), view)
    out_cold = evaluate(target("cold", HeatFlow(faces=["x1"]), -200.0, unit="W"), view)
    assert into_hot.value == pytest.approx(200.0, rel=1e-12) and "fixed temperature" in into_hot.detail
    assert out_cold.value == pytest.approx(-200.0, rel=1e-12) and "surface integral" in out_cold.detail
    side = evaluate(target("side", HeatFlow(faces=["y0"]), 0.0, unit="W"), view)
    assert side.value == pytest.approx(0.0, abs=1e-9)


def test_modes_by_number_and_by_nearest_value(mesh):
    freqs = [0.0, 0.0, 0.3, 44.0, 106.0, 107.0, 161.0, 193.5, 201.0, 206.0, 206.1]
    steps = [ResultStep(index=i, kind="mode", value=f) for i, f in enumerate(freqs)]
    targets = [
        target("f6", ModeFrequency(mode=6, rigid_modes=3, match="nearest", search_modes=8), 206.19, unit="Hz"),
        target("f5", ModeFrequency(mode=5, rigid_modes=3, match="nearest", search_modes=8), 193.59, unit="Hz"),
        target("f7", ModeFrequency(mode=7, rigid_modes=3, match="nearest", search_modes=8), 206.19, unit="Hz"),
        target("f1", ModeFrequency(mode=1, rigid_modes=3), 45.9, unit="Hz"),
        target("f4", ModeFrequency(mode=4, rigid_modes=3), 167.9, unit="Hz"),
        target("rigid", RigidModeCount(), 3.0),
    ]
    view = view_of(mesh, steps)
    got = {t.name: evaluate(t, view).value for t in evaluation_order(targets)}
    assert got == {"rigid": 3.0, "f1": 44.0, "f4": 161.0, "f5": 193.5, "f6": 206.1, "f7": 206.0}
    # a mode that was not computed has no value, with the reason
    missing = evaluate(target("f9", ModeFrequency(mode=9, rigid_modes=3), 300.0), view_of(mesh, steps))
    assert missing.value is None and "was not computed" in missing.reason


def test_buckling_factor_skips_negative_roots(mesh):
    steps = [ResultStep(index=0, kind="static", value=1.0)] + [
        ResultStep(index=i + 1, kind="buckling_mode", value=v) for i, v in enumerate([-4.0, 12.5, 30.0])]
    view = view_of(mesh, steps)
    assert evaluate(target("b1", BucklingFactor(mode=1), 12.0), view).value == 12.5
    assert evaluate(target("b2", BucklingFactor(mode=2), 30.0), view).value == 30.0
    assert evaluate(target("b3", BucklingFactor(mode=3), 30.0), view).value is None


def test_a_stopped_run_gives_its_limit_load_and_no_final_state(mesh):
    steps = [static_step(mesh, value=v, kind="increment", scale=v) for v in (0.25, 0.5, 0.75)]
    stopped = view_of(mesh, steps, complete=False, reached=0.75)
    limit = evaluate(target("limit", LimitLoad(reference=200.0), 150.0, unit="Pa"), stopped)
    assert limit.value == pytest.approx(150.0) and "0.75" in limit.detail
    final = evaluate(target("u", PointValue(field="displacement", component="x", point=(1.0, 0.5, 0.25)), 1e-3), stopped)
    assert final.value is None and "stopped before its end" in final.reason
    half = evaluate(target("u", PointValue(field="displacement", component="x", point=(1.0, 0.5, 0.25), at=0.5), 0.0),
                    stopped)
    assert half.value == pytest.approx(0.5e-3, rel=1e-12)  # the 0.5 step, not the last one
    beyond = evaluate(target("u", PointValue(field="displacement", component="x", point=(1.0, 0.5, 0.25), at=1.0), 0.0),
                      stopped)
    assert beyond.value is None and "before step value 1" in beyond.reason
    between = evaluate(target("u", PointValue(field="displacement", component="x", point=(1.0, 0.5, 0.25), at=0.6), 0.0),
                       stopped)
    assert between.value is None and "nearest is 0.5" in between.reason
    # a run that carried the whole load found no limit: the applied load is reported as a lower bound
    whole = evaluate(target("limit", LimitLoad(reference=200.0), 150.0), view_of(mesh, steps))
    assert whole.value == 200.0 and "lower bound" in whole.detail and judge(whole.value, target(
        "limit", LimitLoad(reference=200.0), 150.0, fail=0.05)).verdict == "miss"


def moving(mesh, times):
    """A body in free flight that also stretches: velocity (3 t, 4 t, x), one stored step per time."""
    steps = []
    for i, t in enumerate(times):
        v = np.column_stack([np.full(mesh.n_nodes, 3.0 * t), np.full(mesh.n_nodes, 4.0 * t), mesh.nodes[:, 0]])
        steps.append(ResultStep(index=i, kind="transient", value=t, node_fields={"velocity": v}))
    return steps


def test_the_contracts_point_value_and_body_mean(mesh):
    view = view_of(mesh, moving(mesh, [0.0, 0.1, 0.3]))

    def at_point(component, time=None, point=(0.7, 0.2, 0.1)):
        return read_selection(view, ValueAtPoint(field="velocity", component=component, point=point, time=time))

    def mean(component, time=None, **more):
        return read_selection(view, BodyMean(field="velocity", component=component, time=time, **more))

    assert at_point("x").value == pytest.approx(0.9, rel=1e-12)  # the last step
    assert at_point("x", 0.2).value == pytest.approx(0.6, rel=1e-12)  # half way between two stored steps
    assert at_point("z", 0.1).value == pytest.approx(0.7, rel=1e-12)
    assert at_point("magnitude", 0.1).value == pytest.approx(math.sqrt(0.3**2 + 0.4**2 + 0.7**2), rel=1e-12)
    # the box is 2 m long from x = 0, so the mean of x over its mass is 1 m
    assert mean("z").value == pytest.approx(1.0, rel=1e-12)
    assert mean("magnitude", 0.2).value == pytest.approx(math.sqrt(0.6**2 + 0.8**2 + 1.0), rel=1e-12)
    assert mean("y", 0.3, bodies=BodiesById(ids=[1])).value == pytest.approx(1.2, rel=1e-12)


def test_the_contracts_requests_give_a_reason_when_there_is_nothing_to_read(mesh):
    view = view_of(mesh, moving(mesh, [0.0, 0.1]), complete=False)
    late = ValueAtPoint(field="velocity", component="x", point=(0.5, 0.5, 0.2), time=0.2)
    assert read_selection(view, late).value is None and "0 to 0.1 s" in read_selection(view, late).reason
    assert read_selection(view, late.model_copy(update={"time": 0.05})).value == pytest.approx(0.15, rel=1e-12)
    assert "stopped" in read_selection(view, late.model_copy(update={"time": None})).reason  # no final state
    assert "outside the mesh" in read_selection(view, late.model_copy(update={"time": 0.1, "point": (9.0, 0.0, 0.0)})).reason
    assert "no 'temperature' field" in read_selection(view, BodyMean(field="temperature", time=0.1)).reason
    # a name that cannot be looked up, or a body that is not there, is a reason through ``evaluate``
    base = target("speed", TotalMass(), 1.0)
    for bodies in (BodiesByName(names=["ball"]), BodiesById(ids=[7])):
        asked = base.model_copy(update={"extraction": BodyMean(field="velocity", component="x", time=0.1, bodies=bodies)})
        got = evaluate(asked, view)
        assert got.value is None and "could not be read" in got.reason
    view.body_ids = lambda selector: [1]
    asked = base.model_copy(update={"extraction": BodyMean(field="velocity", component="x", time=0.1,
                                                          bodies=BodiesByName(names=["ball"]))})
    assert evaluate(asked, view).value == pytest.approx(0.3, rel=1e-12)


def test_a_waiting_case_joins_with_its_waiting_targets(mesh):
    """An impact case brings numbers with a request on the result, and numbers no rule can read yet."""
    from fea.verify.cases import get_case
    from fea.verify.cases.waiting import WaitingCase, WaitingTarget

    case = get_case("patch_uniaxial")
    assert with_waiting_targets(case) is case  # an ordinary case is left alone
    speed = {"unit": "m/s", "tolerances": [Tolerance(kind="fail", relative=0.05)], "citation": CITE, "formula": "3 t"}
    waiting = WaitingCase(case=case, waiting_targets=[
        WaitingTarget(name="mean_speed", quantity="speed", value=0.3, needs=["body_mean"],
                      request=BodyMean(field="velocity", component="x"), **speed),
        WaitingTarget(name="touch_time", quantity="time", value=0.1, needs=["contact_force", "event_time"], **speed)])
    joined = with_waiting_targets(waiting)
    assert waiting.id == case.id
    assert [t.name for t in joined.targets] == [*(t.name for t in case.targets), "mean_speed", "touch_time"]
    assert len(case.targets) == len(joined.targets) - 2  # the case itself is not changed
    view = view_of(mesh, moving(mesh, [0.0, 0.1]))
    read, unread = joined.targets[-2:]
    assert evaluate(read, view).value == pytest.approx(0.3, rel=1e-12)
    assert judge(evaluate(read, view).value, read).verdict == "pass"
    got = evaluate(unread, view)
    assert got.value is None and got.reason == "waiting: no extraction rule yet for contact_force, event_time"
    assert judge(got.value, unread).verdict == "not_run"


def test_a_missing_field_is_a_reason_not_a_number(mesh):
    view = view_of(mesh, [ResultStep(index=0, kind="static", value=1.0, node_fields={})])
    for extraction in (PointValue(field="temperature", point=(0.1, 0.1, 0.1)),
                       ReactionResultant(faces=["x0"], component="x"), HeatFlow(faces=["x0"]), BucklingFactor()):
        out = evaluate(target("t", extraction, 1.0), view)
        assert out.value is None and out.reason


# ------------------------------------------------------------------------------ summary and writers
def small_report() -> VerificationReport:
    def result(name, level, variant, value, ref, band, verdict, **more):
        error = None if value is None else value - ref
        return TargetResult(target=name, level=level, variant=variant, value=value, reference=ref, error=error,
                            relative_error=None if error is None or ref == 0 else error / abs(ref), fail_band=band,
                            verdict=verdict, **more)

    case = CaseReport(
        id="demo", title="Demo case", study_type="static", tier="T0", targets_from="test",
        targets=[TargetInfo(name="a", quantity="a", unit="Pa", reference=100.0, fail_band=5.0, tolerance="fail 5 %"),
                 TargetInfo(name="z", quantity="z", unit="Pa", reference=0.0, fail_band=0.01, tolerance="fail 0.01 Pa")],
        meshes=[MeshRecord(level="coarse", status="meshed", n_nodes=100, n_elements=40, h=0.1),
                MeshRecord(level="fine", status="over_budget", n_nodes=10**6, reason="above the budget")],
        runs=[RunRecord(level="coarse", variant="inhouse:standard", backend="inhouse", status="ran", wall_time=0.5),
              RunRecord(level="fine", variant="inhouse:standard", backend="inhouse", status="skipped", reason="budget"),
              RunRecord(level="coarse", variant="ccx", backend="ccx", status="refused", reason="no CalculiX here"),
              RunRecord(level="fine", variant="ccx", backend="ccx", status="skipped", reason="budget")],
        results=[
            result("a", "coarse", "inhouse:standard", 112.0, 100.0, 5.0, "miss"),
            result("z", "coarse", "inhouse:standard", 0.5, 0.0, 0.01, "miss"),
            result("a", "fine", "inhouse:standard", None, 100.0, 5.0, "not_run", reason="skipped: budget"),
            result("z", "fine", "inhouse:standard", None, 0.0, 0.01, "not_run", reason="skipped: budget"),
            result("a", "coarse", "ccx", None, 100.0, 5.0, "not_run", reason="refused: no CalculiX here"),
            result("z", "coarse", "ccx", None, 0.0, 0.01, "not_run", reason="refused: no CalculiX here"),
            result("a", "fine", "ccx", None, 100.0, 5.0, "not_run", reason="skipped: budget"),
            result("z", "fine", "ccx", None, 0.0, 0.01, "not_run", reason="skipped: budget"),
        ],
    )
    variants = ["inhouse:standard", "ccx"]
    return VerificationReport(date="2026-12-22", variants=variants, backends=["inhouse", "ccx"], levels=["coarse", "fine"],
                              cases=[case], summary=summarize([case], variants, ["coarse", "medium", "fine"]))


def test_summary_counts_at_the_finest_level_that_was_solved():
    report = small_report()
    s = report.summary
    mine, theirs = s.per_variant["inhouse:standard"], s.per_variant["ccx"]
    # in-house solved coarse only, so coarse counts; CalculiX solved nothing, so both targets are not run
    assert (mine.total, mine.passed, mine.missed, mine.not_run) == (2, 0, 2, 0)
    assert (theirs.total, theirs.passed, theirs.missed, theirs.not_run) == (2, 0, 0, 2)
    assert report.cases[0].headline_level == {"inhouse:standard": "coarse", "ccx": None}
    assert s.cases[0].per_variant == {"inhouse:standard": "0/2/0 @ coarse", "ccx": "0/0/2"}
    fine = s.by_level["inhouse:standard"]["fine"]
    assert (fine.total, fine.not_run) == (2, 2) and s.cases[0].coarser_misses == {}
    # what did not run is listed once, with every distinct reason of a variant that solved nothing
    assert [(x.case, x.variant, x.level, x.targets) for x in s.not_run] == [("demo", "ccx", None, 2)]
    assert s.not_run[0].reason == "refused: no CalculiX here | skipped: budget"
    worst = s.worst_misses
    assert [m.target for m in worst] == ["a", "z"]  # 12 % of 100 Pa ranks above 0.5 Pa on a 100 Pa scale
    assert worst[0].relative_error == pytest.approx(0.12) and worst[0].band_ratio == pytest.approx(12.0 / 5.0)
    assert worst[1].relative_error is None and worst[1].severity == pytest.approx(0.005)
    assert worst[1].band_ratio == pytest.approx(50.0)


def test_levels_that_were_not_solved_are_listed_while_a_coarser_one_counts():
    s = small_report().summary
    # in-house solved the coarse mesh only; CalculiX solved none, which the 'not run' list says already
    assert [(x.case, x.level, x.variant, x.status, x.reason) for x in s.unsolved_levels] == [
        ("demo", "fine", "inhouse:standard", "skipped", "budget")]
    page = markdown(small_report())
    assert "## Mesh levels not solved" in page and "| demo | fine | inhouse:standard | skipped: budget |" in page


def test_an_unconfirmed_reference_judges_nothing():
    t = target("s", TotalMass(), 10.0, fail=0.01)
    t.status = "unconfirmed"
    for value in (10.0, 20.0, math.nan, None):  # inside, outside, no number, no value
        assert judge(value, t).verdict == "unconfirmed"
    assert judge(20.0, t).relative_error == pytest.approx(1.0) and judge(20.0, t).fail_band == pytest.approx(0.1)

    def report(status, verdict):
        case = CaseReport(
            id="demo", title="Demo", study_type="static", tier="T0",
            targets=[TargetInfo(name="a", quantity="a", unit="Pa", reference=100.0, fail_band=5.0),
                     TargetInfo(name="b", quantity="b", unit="Pa", reference=10.0, fail_band=0.1, status=status)],
            runs=[RunRecord(level="coarse", variant="ccx", backend="ccx", status="ran"),
                  RunRecord(level="coarse", variant="other", backend="other", status="refused", reason="no")],
            results=[TargetResult(target="a", level="coarse", variant="ccx", value=100.0, reference=100.0, verdict="pass"),
                     TargetResult(target="b", level="coarse", variant="ccx", value=20.0, reference=10.0, error=10.0,
                                  relative_error=1.0, fail_band=0.1, verdict=verdict)])
        return VerificationReport(variants=["ccx", "other"], levels=["coarse"], cases=[case],
                                  summary=summarize([case], ["ccx", "other"], ["coarse"]))

    counted, left_out = report("confirmed", "miss"), report("unconfirmed", "unconfirmed")
    assert (counted.summary.per_variant["ccx"].total, counted.summary.per_variant["ccx"].missed) == (2, 1)
    c = left_out.summary.per_variant["ccx"]
    assert (c.total, c.passed, c.missed, c.not_run) == (1, 1, 0, 0) and left_out.summary.worst_misses == []
    assert left_out.summary.per_variant["other"].not_run == 1  # the unconfirmed one is not asked for there either
    assert left_out.summary.unconfirmed == ["demo.b [ccx, coarse]: 20 against 10"]
    assert "## Unconfirmed references" in markdown(left_out) and "no verdict" in markdown(left_out)
    assert "Unconfirmed references" not in markdown(counted)


def test_the_written_report_holds_no_path_of_the_machine(tmp_path):
    """Files of the run are named from the report's folder, known folders by a word, any other file by its name."""
    from pathlib import Path

    from fea.core.config import project_root
    from fea.verify.harness_report import portable

    folder = tmp_path / "out"
    report = small_report()
    inside = folder / "runs" / "demo" / "job.log"
    said = {
        f"see the log at {inside}": "see the log at .\\runs\\demo\\job.log",
        f"in {inside.as_posix()}, line 3": "in ./runs/demo/job.log, line 3",
        f"FileNotFoundError: {str(inside)!r}": "FileNotFoundError: '.\\\\runs\\\\demo\\\\job.log'",
        f"no program at {project_root() / 'tools' / 'x.exe'}": "no program at <project folder>\\tools\\x.exe",
        f"{Path.home() / 'other' / 'a.txt'} is missing": "<user folder>\\other\\a.txt is missing",
        "read D:\\data\\ann\\part.step": "read <path>/part.step",
        "read \\\\server\\share\\part.step": "read <path>/part.step",
        "a stress of 3 N/m^2 and 1/2; see https://example.org/a/b": "a stress of 3 N/m^2 and 1/2; see https://example.org/a/b",
    }
    report.notes = list(said)
    report.cases[0].runs[0].notes = list(said)
    report.environment = {"nested": {"list": list(said)}}
    assert write_reports(report, folder) == {"json": "report.json", "markdown": "report.md"}
    again = VerificationReport.model_validate_json((folder / "report.json").read_text(encoding="utf-8"))
    assert again.notes == again.cases[0].runs[0].notes == again.environment["nested"]["list"] == list(said.values())
    assert portable(again, folder) == again  # nothing left to change
    user = Path.home().name
    for name in ("report.json", "report.md"):
        text = (folder / name).read_text(encoding="utf-8")
        assert "job.log" in text and str(tmp_path) not in text and tmp_path.as_posix() not in text
        assert f"Users\\{user}" not in text and f"Users/{user}" not in text and "ann" not in text.replace("cannot", "")


def test_a_coarse_miss_stays_visible_beside_a_fine_pass():
    def result(level, value, verdict):
        return TargetResult(target="a", level=level, variant="inhouse:standard", value=value, reference=100.0,
                            error=value - 100.0, relative_error=(value - 100.0) / 100.0, fail_band=5.0, verdict=verdict)

    case = CaseReport(
        id="demo", title="Demo", study_type="static", tier="T0",
        targets=[TargetInfo(name="a", quantity="a", unit="Pa", reference=100.0, fail_band=5.0, tolerance="fail 5 %")],
        runs=[RunRecord(level=level, variant="inhouse:standard", backend="inhouse", status="ran")
              for level in ("coarse", "fine")],
        results=[result("coarse", 120.0, "miss"), result("fine", 101.0, "pass")],
    )
    s = summarize([case], ["inhouse:standard"], ["coarse", "medium", "fine"])
    headline = s.per_variant["inhouse:standard"]
    assert (headline.passed, headline.missed) == (1, 0) and s.worst_misses == []  # the fine mesh is the one that counts
    levels = s.by_level["inhouse:standard"]
    assert list(levels) == ["coarse", "fine"]  # only levels that hold results
    assert (levels["coarse"].missed, levels["coarse"].passed) == (1, 0)
    assert (levels["fine"].missed, levels["fine"].passed) == (0, 1)
    assert s.cases[0].coarser_misses == {"coarse": 1}
    page = markdown(VerificationReport(date="2026-12-22", variants=["inhouse:standard"], levels=["coarse", "fine"],
                                       cases=[case], summary=s))
    assert "| inhouse:standard | coarse | 1 | 0 | 0 | 1 | 0 |" in page and "| coarse: 1 |" in page


def test_report_files_round_trip_and_are_strict_json(tmp_path):
    report = small_report()
    paths = write_reports(report, tmp_path / "out")
    text = (tmp_path / "out" / "report.json").read_text(encoding="utf-8")
    data = json.loads(text, parse_constant=lambda name: pytest.fail(f"{name} in the JSON report"))
    assert data["schema_version"] == 1 and data["paths"] == paths
    assert data["summary"]["per_variant"]["ccx"] == {"passed": 0, "missed": 0, "not_run": 2, "warned": 0, "total": 2}
    assert data["cases"][0]["results"][0]["verdict"] == "miss"
    again = VerificationReport.model_validate_json(text)
    assert again.model_dump(mode="json") == data
    page = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert page == markdown(report)
    assert "| inhouse:standard | 2 | 0 | 0 | 2 | 0 |" in page and "| ccx | 2 | 0 | 0 | 0 | 2 |" in page
    assert "### demo: Demo case" in page and "MISS" in page and "refused" in page and "no CalculiX here" in page
    assert "## Not run" in page and "| demo | ccx | 2 | - | refused: no CalculiX here / skipped: budget |" in page
    assert "| 1 | demo.a | inhouse:standard | coarse | 112 | 100 Pa | +12 % | 5 | 2.4 |" in page


def test_unknown_numbers_become_none():
    assert num(math.nan) is None and num(math.inf) is None and num(None) is None and num("x") is None
    assert num(np.float64(1.5)) == 1.5 and isinstance(num(np.float32(2.0)), float)
