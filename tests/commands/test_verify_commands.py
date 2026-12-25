"""The verify commands: listing the cases, running one fast case in-house, and reading the report back."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pytest

from fea.core.errors import JobCancelled, NotFoundError
from fea.core.workspace import Workspace
from fea.engine.registry import LocalContext, call, load_commands

#: An MCP client drops the text copy of an answer above this many characters.
TEXT_ANSWER_CHARS = 20_000


def checked(out):
    """The answer, after checking that it is strict JSON, survives a round trip and is small enough for a client."""
    text = json.dumps(out.model_dump(mode="json"), allow_nan=False)
    assert type(out).model_validate_json(text).model_dump(mode="json") == json.loads(text)
    assert len(text) < TEXT_ANSWER_CHARS
    return out


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    load_commands()
    return Workspace(tmp_path_factory.mktemp("verify_commands") / "ws").ensure()


@pytest.fixture(scope="module")
def ran(ws):
    """One exact thermal case, coarse level, in-house only: the shortest real run."""
    ctx = LocalContext(ws)
    out = call("verify.run", {"cases": ["slab_1d_convection"], "backends": ["inhouse"], "levels": ["coarse"],
                              "integration": ["standard"], "threads": 4, "name": "first"}, ctx)
    return checked(out), ctx


def test_the_three_commands_are_registered_as_asked():
    specs = load_commands()
    assert {"verify.list", "verify.run", "verify.report"} <= set(specs)
    assert specs["verify.run"].long_running and not specs["verify.run"].read_only
    assert specs["verify.list"].read_only and not specs["verify.list"].long_running
    assert specs["verify.report"].read_only and not specs["verify.report"].long_running


def test_the_command_module_stays_light_and_is_in_the_help_index():
    """The harness, the cases and the solvers load inside the handlers, not when the commands are listed."""
    from fea.engine.service import heavy_imports
    from fea.interfaces.cli import static_index

    assert heavy_imports("fea.commands.verify") == []
    listed = {e.name: e for e in static_index() or []}
    assert {"verify.list", "verify.run", "verify.report"} <= set(listed)  # literal names and summaries in the source
    assert listed["verify.run"].long_running and not listed["verify.list"].long_running


def test_list_names_every_case_and_one_case_in_detail(ws):
    from fea.verify.cases import all_cases

    cases = all_cases()
    out = checked(call("verify.list", {}, LocalContext(ws)))
    assert out.n_cases == len(cases) and [c.id for c in out.cases] == list(cases)
    assert out.n_targets == sum(len(c.targets) for c in cases.values()) and out.case_targets is None
    assert out.targets_source.endswith("targets.yaml")
    le10, le11 = (next(c for c in out.cases if c.id == name) for name in ("nafems_le10", "nafems_le11"))
    assert le10.targets == ["sigma_yy_D"] and le10.needs == []  # its edge support is in the study
    assert len(le11.needs) == 1 and "temperature" in le11.needs[0]

    modal = checked(call("verify.list", {"study_type": "modal"}, LocalContext(ws)))
    assert modal.n_cases == sum(1 for c in cases.values() if c.study_type.value == "modal") > 0
    assert all(c.study_type == "modal" for c in modal.cases)

    one = checked(call("verify.list", {"case": "pin_fin"}, LocalContext(ws)))
    want = cases["pin_fin"].targets
    assert [t.name for t in one.case_targets] == [t.name for t in want]
    # the reference shown is the one a run would use now (the targets file is written from the case modules)
    assert [t.reference for t in one.case_targets] == pytest.approx([t.value for t in want], rel=1e-12)
    assert one.case_targets[0].unit == "K" and "fail" in one.case_targets[0].tolerance and one.case_caveats
    with pytest.raises(NotFoundError):
        call("verify.list", {"case": "no_such_case"}, LocalContext(ws))


def test_the_choices_come_from_the_registry_and_grow_to_every_case(ws):
    """What a run of everything costs is said before it starts, with the tiers as the shorter choices."""
    from fea.verify.cases import all_cases, cases_for_tier

    out = checked(call("verify.list", {"study_type": "modal"}, LocalContext(ws)))  # the filter does not touch the choices
    assert [c.tiers for c in out.choices] == [["T0"], ["T0", "T1"], ["T0", "T1", "T2"]]
    assert [c.n_cases for c in out.choices] == [len(cases_for_tier(t)) for t in ("T0", "T1", "T2")]
    assert out.choices[-1].n_cases == len(all_cases())
    for minutes in ([c.minutes_inhouse for c in out.choices], [c.minutes_both for c in out.choices]):
        assert minutes == sorted(minutes) and minutes[0] > 0
    assert all(c.minutes_inhouse <= c.minutes_both for c in out.choices)
    text = load_commands()["verify.run"].description
    assert "needs the GPU" in text and "verify.list" in text and not [w for w in text.split() if w.isdigit()]


def test_only_an_in_house_run_takes_the_gpu_lane(monkeypatch):
    import fea.solvers.api as api

    spec = load_commands()["verify.run"]
    both, ccx = spec.input_model(), spec.input_model(backends=["ccx"])
    monkeypatch.setattr(api, "gpu_present", lambda: True)
    assert spec.needs_gpu(both) and not spec.needs_gpu(ccx)
    monkeypatch.setattr(api, "gpu_present", lambda: False)  # no card: a CPU lane, not a refusal
    assert not spec.needs_gpu(both)


def test_run_returns_the_summary_and_writes_both_reports(ran, ws):
    out, ctx = ran
    assert out.run == "first" and (out.n_cases, out.n_targets) == (1, 4)
    assert [(v.variant, v.targets, v.passed, v.missed, v.not_run) for v in out.variants] == [("inhouse:standard", 4, 4, 0, 0)]
    assert out.worst_misses == [] and out.cases[0].id == "slab_1d_convection"
    assert out.cases[0].counts == {"inhouse:standard": "4/0/0 @ coarse"} and out.cases[0].coarser_misses == {}
    assert out.by_level == {"inhouse:standard": {"coarse": "4/0/0"}} and out.not_run == []
    folder = ws.root / "verify" / "first"
    assert out.json_path == str(folder / "report.json") and out.markdown_path == str(folder / "report.md")
    assert (folder / "report.json").is_file() and (folder / "report.md").is_file()
    assert ctx.events[0] == (0.0, "case 1 of 1: slab_1d_convection") and ctx.events[-1][0] == 1.0
    assert any("indicative only" in note for note in out.notes)


def test_report_reads_the_last_run_and_one_case(ran, ws):
    first, _ = ran
    out = checked(call("verify.report", {}, LocalContext(ws)))
    assert out.run == "first" and out.variants == first.variants and out.json_path == first.json_path
    assert out.case_rows is None
    detail = checked(call("verify.report", {"run": "first", "case": "slab_1d_convection"}, LocalContext(ws)))
    assert [c.id for c in detail.cases] == ["slab_1d_convection"]
    assert [r.target for r in detail.case_rows] == ["t_cooled", "t_mid", "heat_in_hot", "heat_in_cooled"]
    row = detail.case_rows[0]
    assert (row.verdict, row.level, row.unit, row.variant) == ("pass", "coarse", "K", "inhouse:standard")
    assert row.value == pytest.approx(row.reference, abs=1e-6) and row.n_nodes > 0 and row.reason is None
    with pytest.raises(NotFoundError, match="no case"):
        call("verify.report", {"case": "patch_uniaxial"}, LocalContext(ws))
    with pytest.raises(NotFoundError, match="no verification run named"):
        call("verify.report", {"run": "second"}, LocalContext(ws))


def test_a_large_case_answer_shrinks_and_keeps_its_misses(ran):
    """Many variants with long reasons: reasons shorten first, then passing rows go; a miss is never dropped."""
    from fea.commands.verify import ANSWER_BUDGET, ReportOutput, TargetRow, _fit

    first, _ = ran
    verdicts = ["pass"] * 60 + ["not_run"] * 30 + ["miss"] * 10
    rows = [TargetRow(target=f"t{i}", variant="inhouse:standard", level="fine", n_nodes=1000, value=1.0 + i,
                      reference=1.0, unit="Pa", relative_error=float(i), verdict=v, warn=False,
                      reason=("refused: " + "a long reason " * 15) if v == "not_run" else None)
            for i, v in enumerate(verdicts)]
    big = ReportOutput(**first.model_dump(), case_rows=rows)
    assert len(big.model_dump_json()) > ANSWER_BUDGET
    small = _fit(big.model_copy(deep=True))
    assert len(small.model_dump_json()) <= ANSWER_BUDGET < TEXT_ANSWER_CHARS
    assert [r.target for r in small.case_rows if r.verdict == "miss"] == [f"t{i}" for i in range(90, 100)]
    assert not [r for r in small.case_rows if r.verdict == "pass"]
    assert any("60 passing row(s)" in note for note in small.notes)
    assert _fit(first if isinstance(first, ReportOutput) else ReportOutput(**first.model_dump())).notes == first.notes


def test_what_did_not_run_is_in_the_answer_with_its_reason(tmp_path):
    """A backend that is missing gives 'not run' lines with the reason, and the case is marked as waiting."""
    import fea.verify.harness as harness

    load_commands()
    ws = Workspace(tmp_path / "ws").ensure()

    def missing(*args, **kwargs):
        raise ImportError("No module named 'fea.nowhere'")

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(harness.DEFAULT_RUNNERS, "inhouse", missing)
        out = checked(call("verify.run", {"cases": ["slab_1d_convection"], "backends": ["inhouse"], "levels": ["coarse"],
                                          "integration": ["standard"], "name": "none"}, LocalContext(ws)))
    assert [(v.variant, v.passed, v.missed, v.not_run) for v in out.variants] == [("inhouse:standard", 0, 0, 4)]
    assert len(out.not_run) == 1
    line = out.not_run[0]
    assert (line.case, line.variants, line.targets, line.waiting) == ("slab_1d_convection", ["inhouse:standard"], 4, True)
    assert "could not be imported" in line.reason and out.cases[0].status == "not_run"


def test_report_without_a_run_says_so(tmp_path):
    load_commands()
    with pytest.raises(NotFoundError, match="no verification report"):
        call("verify.report", {}, LocalContext(Workspace(tmp_path / "empty").ensure()))


def test_cancelling_stops_between_cases_and_keeps_what_is_done(tmp_path):
    load_commands()

    @dataclass
    class Cancelling:
        workspace: Workspace
        job_id: str | None = None
        events: list = field(default_factory=list)
        calls: int = 0

        def progress(self, fraction, message=""):
            self.events.append((fraction, message))

        def check_cancelled(self):
            self.calls += 1
            raise JobCancelled("cancelled by the test")

    ctx = Cancelling(Workspace(tmp_path / "ws").ensure())
    with pytest.raises(JobCancelled):
        call("verify.run", {"cases": ["slab_1d_convection", "patch_uniaxial"], "backends": ["inhouse"],
                            "levels": ["coarse"], "name": "stopped"}, ctx)
    assert ctx.calls == 1  # the first check, before the first case
    kept = json.loads((tmp_path / "ws" / "verify" / "stopped" / "report.json").read_text(encoding="utf-8"))
    assert kept["cases"] == [] and any("cancelled during case 1 of 2" in note for note in kept["notes"])
