"""``impact_hertz_sphere_points``: the Hertz impact run with contact at points, and the numbers quoted for that method."""

from __future__ import annotations

import pytest

pytest.importorskip("build123d")

from fea.verify.cases import get_case  # noqa: E402
from fea.verify.cases import impact_hertz_sphere_points as at_points  # noqa: E402

LEVELS = ("coarse", "medium", "fine")
#: Stress at the first point of contact against Hertz, as a share: (value - reference) / |reference|, so a plus sign is a
#: smaller pressure. Measured on the three meshes with each contact method.
MEASURED = {"points": (0.0087, -0.0134, 0.0068), "nodes": (0.0282, 0.0701, 0.1698)}
#: What the result of a run says about 'points' (fea.explicit.study_contact): "within 1.4 %".
QUOTED = 0.014


def test_the_case_is_the_hertz_impact_with_another_contact_method():
    case, parent = get_case(at_points.CASE_ID), get_case("impact_hertz_sphere")
    assert case.study.solver.extra == {**parent.study.solver.extra, "explicit_contact_scheme": "points"}
    same = {"name", "solver"}
    assert case.study.model_dump(exclude=same) == parent.study.model_dump(exclude=same) and case.study.name == case.id
    assert case.study.solver.model_dump(exclude={"extra"}) == parent.study.solver.model_dump(exclude={"extra"})
    assert case.geometry.params == parent.geometry.params and case.mesh == parent.mesh and case.tier == parent.tier == "T2"
    assert case.expected_geometry() == parent.expected_geometry()
    assert [t.name for t in case.targets] == [t.name for t in parent.targets]
    for mine, theirs in zip(case.targets, parent.targets, strict=True):
        assert mine.model_dump(exclude={"tolerances"}) == theirs.model_dump(exclude={"tolerances"})
        if mine.name == at_points.STRESS_TARGET:
            assert {t.kind: t.relative for t in mine.tolerances} == {"warn": 0.02, "fail": 0.03}
            assert {t.kind: t.relative for t in theirs.tolerances} == {"warn": 0.05, "fail": 0.10}
        else:
            assert mine.tolerances == theirs.tolerances
    assert not any("does not converge" in trap for trap in case.traps) and any("'points'" in trap for trap in case.traps)


def _stress_errors(case, tmp_path, levels=LEVELS) -> dict[str, tuple[float, str]]:
    from fea.verify.harness import run_case

    report = run_case(case, workdir=tmp_path, backends=("inhouse",), levels=levels, integration=("standard",))
    assert [r.status for r in report.runs] == ["ran"] * len(levels), [r.reason for r in report.runs]
    return {r.level: (r.relative_error, r.verdict) for r in report.results if r.target == at_points.STRESS_TARGET}


@pytest.mark.gpu
@pytest.mark.slow
def test_contact_at_points_follows_hertz_at_the_first_point_of_contact_on_three_meshes(tmp_path):
    """The three figures quoted for the method: 0.9 % below, 1.3 % above and 0.7 % below; the largest is the 1.4 % of the result."""
    found = _stress_errors(get_case(at_points.CASE_ID), tmp_path)
    print("[measured] contact stress against Hertz with 'points':", {k: f"{100 * v[0]:+.2f} %" for k, v in found.items()})
    for level, measured in zip(LEVELS, MEASURED["points"], strict=True):
        error, verdict = found[level]
        assert verdict == "pass" and abs(error) < QUOTED < at_points.TOL_CONTACT_STRESS_WARN
        assert error == pytest.approx(measured, abs=1.5e-3), level


@pytest.mark.gpu
@pytest.mark.slow
def test_contact_at_nodes_does_not_meet_the_band_of_this_case(tmp_path):
    """The same case with the default method: 3, 7 and 17 % low, further off on every finer mesh. That is why the case exists."""
    case = get_case(at_points.CASE_ID)
    solver = case.study.solver.model_copy(update={"extra": {**case.study.solver.extra, "explicit_contact_scheme": "nodes"}})
    found = _stress_errors(case.model_copy(update={"study": case.study.model_copy(update={"solver": solver})}), tmp_path)
    print("[measured] contact stress against Hertz with 'nodes':", {k: f"{100 * v[0]:+.2f} %" for k, v in found.items()})
    errors = [found[level][0] for level in LEVELS]
    assert errors[0] < errors[1] < errors[2] and errors[0] > QUOTED
    assert [found[level][1] for level in LEVELS[1:]] == ["miss", "miss"]
    for error, measured in zip(errors, MEASURED["nodes"], strict=True):
        assert error == pytest.approx(measured, abs=5e-3)
