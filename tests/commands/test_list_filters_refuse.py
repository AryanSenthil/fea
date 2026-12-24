"""A list filter that names nothing is refused with the choices, a verification run of no case is refused, and a machine
check that made no check is no pass. Each of them answered with an empty list or a 'pass', which reads as 'there is none'."""

from __future__ import annotations

import pytest
from mesh_shop import bring_in
from test_study_parts import ask, bar_study, own_copy, study_shop

from fea.commands import system as system_commands
from fea.core.errors import InputError, NotFoundError
from fea.engine.doctor import AREAS, DoctorReport
from fea.engine.registry import LocalContext, call, load_commands

NO_IDS = ("", " ", "x" * 3000, "gëo_1", "../geo_1")


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    own = own_copy(study_shop(tmp_path_factory), tmp_path_factory.mktemp("list_filters"))
    own.plate = bring_in(own.ws, own.folder, ["plate_with_hole"])["plate_with_hole"]  # a part with no mesh and no study
    own.study = bar_study(own, "The one study")
    return own


@pytest.mark.parametrize(("command", "rows"), [("mesh.list", "meshes"), ("study.list", "studies")])
def test_a_list_by_a_geometry_that_is_not_one_is_refused_with_the_stored_ones(shop, command, rows):
    """'fea mesh list --geometry-id mesh_df52897515fb' and '... geo_000000000000' gave {"total": 0}: 'this part has no mesh'."""
    assert getattr(ask(shop.ws, command, geometry_id=shop.bar), rows)  # the filter as it is meant
    for wrong in (shop.mesh, shop.study, "res_7aa4b3d66a", "geo_000000000000"):  # an id of another kind, and a part that is not here
        with pytest.raises(NotFoundError) as refused:
            ask(shop.ws, command, geometry_id=wrong)
        assert refused.value.code == "unknown_geometry" and f"no geometry '{wrong}'" in refused.value.message
        assert shop.bar in refused.value.hint and shop.plate in refused.value.hint
    for wrong in (*NO_IDS, shop.bar.upper(), f" {shop.bar}"):
        with pytest.raises(InputError) as refused:
            ask(shop.ws, command, geometry_id=wrong)
        assert refused.value.code == "bad_geometry_id"
    with pytest.raises(InputError) as refused:
        ask(shop.ws, command, geometry_id=shop.bar.upper())
    assert f"write '{shop.bar}'" in refused.value.hint  # the stored spelling
    # a part that is here and has none: the empty list is the true answer
    empty = ask(shop.ws, command, geometry_id=shop.plate)
    assert getattr(empty, rows) == [] and empty.total == 0


def test_what_a_deleted_part_left_behind_is_still_listed_by_its_id(shop, tmp_path):
    mine = own_copy(shop, tmp_path)
    kept = bar_study(mine, "Kept without its part")
    ask(mine.ws, "geometry.delete", geometry_id=mine.bar, dependents="keep")
    assert [m.mesh_id for m in ask(mine.ws, "mesh.list", geometry_id=mine.bar).meshes] == [mine.mesh]
    assert [s.study_id for s in ask(mine.ws, "study.list", geometry_id=mine.bar).studies] == [kept]


def test_a_study_type_that_is_not_one_is_refused_with_the_types(shop):
    with pytest.raises(InputError) as refused:
        ask(shop.ws, "study.list", type="statics")
    assert "'static'" in refused.value.message and "'electronics_cooling'" in refused.value.message
    assert ask(shop.ws, "study.list", type="modal").studies == []  # a type, and no study of it


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    from fea.core.workspace import Workspace

    load_commands()
    return LocalContext(Workspace(tmp_path_factory.mktemp("verify_filters") / "ws").ensure())


def test_verify_list_refuses_a_tier_or_a_study_type_that_no_case_has(ctx):
    """'fea verify list --tier T9' and '--study-type statics' gave 0 cases."""
    with pytest.raises(InputError) as refused:
        call("verify.list", {"tier": "T9"}, ctx)
    assert refused.value.code == "unknown_tier" and "'T9'" in refused.value.message and refused.value.hint == "the tiers of the cases: T0, T1, T2"
    with pytest.raises(InputError) as refused:
        call("verify.list", {"study_type": "statics"}, ctx)
    assert refused.value.code == "unknown_study_type" and "static, " in refused.value.hint and "modal" in refused.value.hint
    with pytest.raises(InputError):
        call("verify.list", {"tier": "t0"}, ctx)
    some = call("verify.list", {"tier": "T0", "study_type": "static"}, ctx)
    assert some.n_cases >= 1 and {c.tier for c in some.cases} == {"T0"} and {c.study_type for c in some.cases} == {"static"}


def test_verify_run_refuses_a_selection_that_leaves_no_case(ctx, monkeypatch):
    """--cases '["patch_uniaxial"]' --tiers '["T9"]' made a job that succeeded with a report of 0 cases and 0 targets."""
    import fea.verify.harness as harness

    def never(*args, **kwargs):
        raise AssertionError("a run was started")

    monkeypatch.setattr(harness, "run_all", never)
    for empty in ("cases", "study_types", "tiers", "backends", "levels", "integration"):  # refused before a job is made
        with pytest.raises(InputError) as refused:
            call("verify.run", {empty: []}, ctx)
        assert empty in refused.value.message and "at least 1 item" in refused.value.message
    with pytest.raises(InputError) as refused:
        call("verify.run", {"cases": ["patch_uniaxial"], "tiers": ["T9"]}, ctx)
    assert refused.value.code == "unknown_tier" and "T0, T1, T2" in refused.value.hint
    with pytest.raises(InputError) as refused:
        call("verify.run", {"study_types": ["no_such_thing"]}, ctx)
    assert refused.value.code == "unknown_study_type" and "static" in refused.value.hint
    with pytest.raises(NotFoundError) as refused:
        call("verify.run", {"cases": ["patch_uniaxial"], "study_types": ["modal"]}, ctx)  # each of them exists; together they leave nothing
    assert refused.value.code == "no_case_selected" and "leaves no benchmark case to run" in refused.value.message
    with pytest.raises(NotFoundError) as refused:
        call("verify.run", {"cases": ["no_such_case"]}, ctx)
    assert "no benchmark case 'no_such_case'" in refused.value.message and "patch_uniaxial" in refused.value.hint
    assert not (ctx.workspace.root / "verify").exists() or not list((ctx.workspace.root / "verify").iterdir())  # nothing was written


def report(checks) -> DoctorReport:
    return DoctorReport(engine_version="0", host="here", created="2026-12-23T00:00:00+00:00", deep=False, status="pass",
                        summary=f"{len(checks)} checks", seconds=0.0, checks=checks)


def test_an_empty_list_of_areas_limits_nothing_in_both_doctor_commands(ctx, monkeypatch):
    """'fea system doctor --areas []' said "0 checks ... status pass", while system.doctor_deep with [] ran its deep checks."""
    from fea.engine.doctor import DoctorCheck

    seen = []
    one = DoctorCheck.model_construct(id="machine.cpu", area="machine", title="CPU", status="pass", value="64 cores")

    def fake(*, deep, areas, progress, check_cancelled):
        seen.append((deep, areas))
        return report([one])

    monkeypatch.setattr(system_commands, "run_doctor", fake)
    for command, args in (("system.doctor", {"areas": []}), ("system.doctor", {}), ("system.doctor_deep", {"areas": []}), ("system.doctor_deep", {}),
                          ("system.doctor", {"areas": ["machine"]})):
        assert len(call(command, args, ctx).checks) == 1
    assert seen == [(False, None), (False, None), (True, None), (True, None), (False, ["machine"])]


def test_a_machine_check_that_made_no_check_is_refused_and_not_a_pass(ctx):
    assert "deep" in AREAS
    with pytest.raises(InputError) as refused:  # the real doctor: the deep checks belong to deep=true, so nothing is left to run
        call("system.doctor", {"areas": ["deep"]}, ctx)
    assert refused.value.code == "no_checks" and "no check was run" in refused.value.message and "(deep)" in refused.value.message
    assert "machine, gpu, python, tools, runtime" in refused.value.hint and "deep=true" in refused.value.hint
