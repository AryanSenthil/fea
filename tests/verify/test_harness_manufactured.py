"""Manufactured solutions as a part of a verification run: they pass on the engine as it is, find an engine that is
wrong, and never count when they were not solved."""

from __future__ import annotations

import json

import pytest

import fea.verify.harness as harness
import fea.verify.harness_manufactured as manufactured
from fea.core.errors import InputError, JobCancelled, SolverError
from fea.verify import tier
from fea.verify.harness import run_all
from fea.verify.harness_manufactured import judge_errors, run_manufactured
from fea.verify.harness_model import ManufacturedRecord, VerificationReport
from fea.verify.harness_report import markdown

RATES = {"elastic_l2": 3.0, "elastic_energy": 2.0, "thermal_l2": 3.0, "thermal_energy": 2.0}
EXACT = ("elastic_quadratic", "thermal_quadratic", "linear_temperature", "temperature_from_result")
SMALL = {"backends": "inhouse", "levels": "coarse", "integration": "standard", "threads": 2}


def by_name(**kwargs):
    return {r.name: r for r in run_manufactured(threads=2, device="cpu", **kwargs)}


def test_the_engine_shows_the_design_rates_and_holds_the_exact_fields():
    found = by_name()
    assert set(found) == {*RATES, *EXACT} and {r.verdict for r in found.values()} == {"pass"}
    for name, order in RATES.items():
        assert found[name].expected == order and abs(found[name].value - order) <= 0.2 and len(found[name].errors) == 3
        assert found[name].errors[0] > found[name].errors[1] > found[name].errors[2]
    for name in EXACT:  # round-off is far below the limit, so the limit hides nothing
        assert found[name].value < 1e-10 and found[name].limit == 1e-8


def _wrong(scale):
    """An element matrix with a wrong term: ``scale`` on the diagonal entries."""
    def spoil(matrix):
        out = matrix.copy()
        out.setdiag(scale * matrix.diagonal())
        return out

    return spoil


def test_a_wrong_matrix_is_a_miss(monkeypatch):
    """Half a percent on the diagonal: small on the coarse mesh, but the error stops falling."""
    import fea.fem.assembly as assembly
    import fea.fem.thermal as thermal

    monkeypatch.setattr(manufactured, "DIVISIONS", (2, 4, 8))
    spoil, stiffness, conductivity = _wrong(1.005), assembly.assemble_stiffness, thermal.assemble_conductivity
    monkeypatch.setattr(assembly, "assemble_stiffness", lambda *a, **k: spoil(stiffness(*a, **k)))
    monkeypatch.setattr(thermal, "assemble_conductivity", lambda *a, **k: spoil(conductivity(*a, **k)))
    found = by_name()
    for name in (*RATES, "elastic_quadratic", "thermal_quadratic"):
        assert found[name].verdict == "miss", (name, found[name].value)


def test_what_was_not_solved_or_is_no_number_is_never_a_pass(monkeypatch):
    import fea.solvers.api as api

    monkeypatch.setattr(manufactured, "DIVISIONS", (1, 2))

    def broken(*args, **kwargs):
        raise SolverError("no solver today", code="gone")

    with monkeypatch.context() as patch:
        patch.setattr(api, "solve_linear", broken)
        found = by_name()
    for name in (*RATES, "elastic_quadratic", "thermal_quadratic"):
        assert (found[name].verdict, found[name].value, found[name].reason) == ("not_run", None, "gone: no solver today")
    none = judge_errors("a", "a", [1.0, 0.5, 0.25], [1.0, float("nan"), 0.1], 3.0)
    assert (none.verdict, none.value, none.errors[1]) == ("miss", None, None) and "not a finite" in none.reason
    assert judge_errors("a", "a", [1.0], [float("inf")], None).verdict == "miss"
    # both sides of each limit
    assert judge_errors("a", "a", [1.0], [0.9e-8], None).verdict == "pass"
    assert judge_errors("a", "a", [1.0], [1.1e-8], None).verdict == "miss"
    for order, verdict in ((3.19, "pass"), (2.81, "pass"), (2.79, "miss"), (3.21, "miss")):
        sizes = [1.0, 0.5, 0.25]
        assert judge_errors("a", "a", sizes, [h**order for h in sizes], 3.0).verdict == verdict


# ----------------------------------------------------------------------------------------- in a run and its report
def records(verdict="pass", value=3.0, **more):
    return [ManufacturedRecord(name="elastic_l2", quantity="rate", verdict=verdict, value=value, expected=3.0, limit=0.2, **more)]


@pytest.fixture
def stand_in(monkeypatch):
    """Records in place of the solves; the calls are counted, and the digest of the source is fixed."""
    calls = []

    def solve(**kwargs):
        calls.append(kwargs)
        kwargs["check"]()
        return records()

    monkeypatch.setattr(manufactured, "run_manufactured", solve)
    monkeypatch.setattr(harness, "source_state", lambda: "0123456789abcdef")
    return calls


def test_a_run_solves_them_only_when_asked_and_never_reads_them_back(tmp_path, stand_in):
    asked = run_all(["patch_uniaxial"], workdir=tmp_path, manufactured=True, device="cpu", **SMALL)
    assert [r.name for r in asked.manufactured] == ["elastic_l2"] and stand_in[0]["device"] == "cpu" and stand_in[0]["threads"] == 2
    assert asked.summary.per_variant["inhouse:standard"].total == 11  # the targets alone
    page = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "## Manufactured solutions" in page and "| 3 | 3 within 0.2 | pass |" in page
    again = run_all(["patch_uniaxial"], workdir=tmp_path, manufactured=True, device="cpu", reuse=True, **SMALL)
    assert again.reused == ["patch_uniaxial"] and len(stand_in) == 2 and len(again.manufactured) == 1
    plain = run_all(["patch_uniaxial"], workdir=tmp_path, device="cpu", reuse=True, **SMALL)
    assert plain.manufactured == [] and len(stand_in) == 2
    assert "Manufactured solutions" not in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_a_run_without_the_in_house_engine_refuses_them(tmp_path, stand_in):
    with pytest.raises(InputError) as refused:
        run_all(["patch_uniaxial"], workdir=tmp_path, backends="ccx", manufactured=True)
    assert refused.value.code == "manufactured_needs_inhouse" and not stand_in


def test_a_cancel_during_them_leaves_a_report_that_is_not_complete(tmp_path, stand_in):
    with pytest.raises(JobCancelled):
        run_all(["patch_uniaxial"], workdir=tmp_path, manufactured=True, cancel=lambda: True, **SMALL)
    left = harness.load_report(tmp_path / "report.json")
    assert not left.complete and left.cases == [] and left.manufactured == [] and "1 case(s) are missing" in left.notes[-1]
    assert tier.judge_report(left)["exit_code"] == 3


def test_the_report_tells_a_run_that_read_nothing_from_one_without_a_miss(tmp_path, stand_in):
    nothing = run_all(["patch_uniaxial"], workdir=tmp_path / "a", device="cpu", max_nodes=1, **SMALL)
    page = markdown(nothing)
    assert "No target was read, so nothing was compared" in page and "No target missed" not in page
    assert nothing.notes[0].startswith("No target was read")
    whole = run_all(["patch_uniaxial"], workdir=tmp_path / "b", device="cpu", **SMALL)
    assert "No target missed." in markdown(whole) and not any("No target was read" in n for n in whole.notes)


def test_the_tier_counts_a_miss_and_a_problem_that_was_not_solved(tmp_path, stand_in):
    good = run_all(["patch_uniaxial"], workdir=tmp_path, manufactured=True, device="cpu", **SMALL)

    def code(found, known=()):
        return tier.judge_report(good.model_copy(update={"manufactured": found}), known)

    assert code(records())["exit_code"] == 0 and code(records())["manufactured_read"] == 1
    missed = code(records("miss", 2.5))
    assert missed["exit_code"] == 1 and missed["misses"] == ["manufactured.elastic_l2: 2.5 x the band"]
    gone = code(records("not_run", None, reason="gone: no solver"))
    assert gone["exit_code"] == 3 and gone["not_checked"] == ["manufactured.elastic_l2: gone: no solver"]
    assert gone["manufactured_read"] == 0
    old = good.model_copy(update={"manufactured": records("miss", 2.5)})
    assert code(records("miss", 2.5), [old])["exit_code"] == 0 and code(records("miss", 2.0), [old])["exit_code"] == 1
    # rates alone are no pass of a tier whose targets were not read
    assert tier.judge_report(VerificationReport(manufactured=records()))["exit_code"] == 3


@pytest.mark.parametrize(("options", "wanted"), [
    ([], True), (["--cases", "patch_uniaxial"], False), (["--cases", "patch_uniaxial", "--manufactured"], True),
    (["--no-manufactured"], False), (["--backends", "ccx"], False)])
def test_a_whole_tier_has_them_and_a_few_cases_do_not(tmp_path, monkeypatch, options, wanted):
    given = {}
    monkeypatch.setattr(harness, "run_all", lambda cases, **kwargs: given.update(kwargs))
    monkeypatch.setattr("logging.basicConfig", lambda **kwargs: None)
    assert tier._solve(tier.parser().parse_args(["T0", *options, "--folder", str(tmp_path)])) == 0
    assert given["manufactured"] is wanted


def test_the_tier_refuses_them_without_the_in_house_engine(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        tier.main(["T0", "--backends", "ccx", "--manufactured", "--out", str(tmp_path / "out")])
    assert stop.value.code == 2 and "needs the in-house engine" in capsys.readouterr().err


def test_the_command_solves_them_with_a_tier_and_says_so_in_its_answer(tmp_path, monkeypatch):
    from fea.core.workspace import Workspace
    from fea.engine.registry import LocalContext, call, load_commands

    load_commands()
    ctx = LocalContext(Workspace(tmp_path / "ws").ensure())
    asked = []

    def run(cases, *, workdir, manufactured, **kwargs):
        asked.append(manufactured)
        workdir.mkdir(parents=True, exist_ok=True)
        return VerificationReport(finished="now", manufactured=[*records(), *records("not_run", None, reason="gone")] if manufactured else [])

    monkeypatch.setattr(harness, "run_all", run)
    out = call("verify.run", {"tiers": ["T0"]}, ctx)
    assert out.manufactured == ["elastic_l2: pass 3, asked 3 within 0.2", "elastic_l2: not_run (gone)"]
    json.dumps(out.model_dump(mode="json"), allow_nan=False)
    for args in ({"cases": ["patch_uniaxial"]}, {"study_types": ["modal"]}, {"tiers": ["T0"], "backends": ["ccx"]},
                 {"tiers": ["T0"], "manufactured": False}):
        assert call("verify.run", args, ctx).manufactured == []
    call("verify.run", {"cases": ["patch_uniaxial"], "manufactured": True}, ctx)
    assert asked == [True, False, False, False, False, True]
