"""The study store through its commands: create, list, get, update, copy, delete and diff.

Every call goes through ``LocalEngine`` as an interface makes it: arguments as JSON, validated against the input model,
the answer checked to be strict JSON. No solver runs here; the bar is imported and meshed once (see test_study_parts).
"""

from __future__ import annotations

import json

import pytest
from test_study_parts import AIM_CHARS, FIXED, TIP_LOAD, ask, bar_study, chars, own_copy, study_shop

from fea.commands import _studyio as store
from fea.commands.study import compact
from fea.core.errors import FeaError, InputError, NotFoundError, UnitError
from fea.core.study import StudySpec, is_resolved
from fea.engine.local import LocalEngine


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return study_shop(tmp_path_factory)


def refused(ws, name, /, **args) -> FeaError:
    with pytest.raises(FeaError) as caught:
        ask(ws, name, **args)
    return caught.value


# -------------------------------------------------------------------------------------- create and get
def test_create_starts_a_study_and_get_returns_it_as_written(shop):
    made = ask(shop.ws, "study.create", name="Bracket, first look", type="static", geometry_id=shop.bar, material="steel", note="first try")
    assert made.study_id.startswith("study_") and made.revision == 1 and made.type == "static" and made.geometry_id == shop.bar
    assert "1 material" in made.holds and made.rule_problems == [] and "study.update" in made.next and "study.check" in made.next
    got = ask(shop.ws, "study.get", study_id=made.study_id)
    assert got.study == {"name": "Bracket, first look", "type": "static", "geometry_id": shop.bar, "materials": [{"bodies": {"by": "all"}, "material": "steel"}]}
    assert got.complete and got.left_out == [] and got.results == []
    assert [(r.revision, r.change, r.note) for r in got.revisions] == [(1, "created", "first try")]
    assert chars(made) < 600 and chars(got) < 1200


def test_what_get_returns_can_be_given_back_to_create(shop):
    first = bar_study(shop, "Round trip", reference_temperature="25 degC", solver={"tolerance": 1e-8})
    got = ask(shop.ws, "study.get", study_id=first)
    again = ask(shop.ws, "study.create", study=got.study, name="Round trip, again")
    same = ask(shop.ws, "study.diff", study_id=first, with_study_id=again.study_id)
    assert same.changes == ["The name changed from 'Round trip' to 'Round trip, again'."] or (len(same.changes) == 1 and "name" in same.changes[0].lower())
    assert store.open_study(shop.ws, again.study_id).spec == store.open_study(shop.ws, first).spec.model_copy(update={"name": "Round trip, again"})


def test_a_study_is_stored_with_its_rules_as_written(shop):
    """Unresolved on purpose: a rule is settled against the geometry only when the study is checked or run."""
    study_id = bar_study(shop, "Rules as written")
    spec = store.open_study(shop.ws, study_id).spec
    assert not is_resolved(spec)
    assert spec.supports[0].faces.model_dump(mode="json") == {"by": "name", "names": ["fixed"]}
    record = json.loads((store.find_folder(shop.ws, study_id) / "study.json").read_text(encoding="utf-8"))
    assert '"by": "name"' in json.dumps(record) and '"ids"' not in json.dumps(record)


def test_a_rule_that_picks_nothing_is_kept_and_reported(shop):
    made = ask(shop.ws, "study.create", name="Wrong face name", type="static", geometry_id=shop.bar, material="steel")
    out = ask(shop.ws, "study.update", study_id=made.study_id, add={"supports": [{"kind": "fixed", "faces": {"by": "name", "names": ["flange"]}}]})
    assert out.changed and out.revision == 2
    assert len(out.rule_problems) == 1 and "supports[0]" in out.rule_problems[0] and "flange" in out.rule_problems[0]


def test_compact_json_reads_back_as_the_same_study():
    rich = StudySpec.model_validate({
        "name": "rich", "type": "dynamic", "geometry_id": "geo_0123456789ab",
        "materials": [{"material": "steel", "bodies": {"by": "id", "ids": [1]}},
                      {"bodies": {"by": "name", "names": ["lid"]}, "material": {"name": "mine", "youngs_modulus": "70 GPa", "poisson_ratio": 0.33, "density": 2700}}],
        "supports": [FIXED, {"kind": "displacement", "faces": {"by": "extreme", "direction": [0, 0, 1]}, "uz": "0.1 mm", "amplitude": "ramp"}],
        "loads": [TIP_LOAD, {"kind": "pressure", "faces": {"by": "id", "ids": [3, 4]}, "magnitude": "2 MPa"}, {"kind": "gravity"}],
        "thermal": [{"kind": "convection", "faces": {"by": "name", "names": ["top"]}, "coefficient": 25, "ambient_temperature": "20 degC"}],
        "contacts": [{"kind": "frictional", "faces_a": {"by": "id", "ids": [1]}, "faces_b": {"by": "id", "ids": [2]}, "friction": 0.2}],
        "amplitudes": [{"name": "ramp", "points": [[0, 0], ["5 ms", 1]]}],
        "transient": {"duration": "5 ms", "scheme": "explicit"}, "solver": {"device": "gpu", "precision": "emulated"},
        "modal": {"n_modes": 12}, "assumptions": ["The bolts do not slip."]})
    data = compact(rich)
    assert StudySpec.model_validate(data) == rich
    assert "buckling" not in data and "nonlinear" not in data and data["solver"] == {"device": "gpu", "precision": "emulated"} and data["modal"] == {"n_modes": 12}
    assert "null" not in json.dumps(data)


# ----------------------------------------------------------------------------------------------- update
def test_unit_text_works_wherever_the_contract_takes_a_quantity(shop):
    made = ask(shop.ws, "study.create", name="Units", type="thermal_stress", geometry_id=shop.bar, material="steel")
    out = ask(shop.ws, "study.update", study_id=made.study_id, reference_temperature="20 degC", modal={"max_frequency": "6000 rpm"}, add={
        "supports": [FIXED, {"kind": "displacement", "faces": {"by": "name", "names": ["load"]}, "ux": "0.1 mm"}],
        "loads": [{"kind": "force", "faces": {"by": "name", "names": ["top"]}, "vector": [0, "250 lbf", "-5 kN"]},
                  {"kind": "pressure", "faces": {"by": "name", "names": ["bottom"]}, "magnitude": "2 MPa"},
                  {"kind": "gravity", "acceleration": [0, 0, "-1 g0"]},
                  {"kind": "temperature_change", "delta": "50 degreeC"}],
        "thermal": [{"kind": "fixed_temperature", "faces": {"by": "name", "names": ["fixed"]}, "temperature": "80 degC"},
                    {"kind": "convection", "faces": {"by": "name", "names": ["top"]}, "coefficient": "25 W/m^2/K", "ambient_temperature": "68 degF"},
                    {"kind": "heat_flow", "faces": {"by": "name", "names": ["load"]}, "power": "500 mW"}]})
    assert out.changed and out.revision == 2
    spec = store.open_study(shop.ws, made.study_id).spec
    assert spec.reference_temperature == pytest.approx(293.15)
    assert spec.supports[1].ux == pytest.approx(1e-4)
    assert spec.loads[0].vector == pytest.approx((0.0, 250 * 4.4482216152605, -5000.0))
    assert spec.loads[1].magnitude == pytest.approx(2e6)
    assert spec.loads[2].acceleration == pytest.approx((0.0, 0.0, -9.80665))
    assert spec.loads[3].delta == pytest.approx(50.0)  # a difference, not 323.15 K
    assert spec.modal.max_frequency == pytest.approx(100.0)  # turns per second, not radians
    assert spec.thermal[0].temperature == pytest.approx(353.15)
    assert spec.thermal[1].coefficient == pytest.approx(25.0) and spec.thermal[1].ambient_temperature == pytest.approx(293.15)
    assert spec.thermal[2].power == pytest.approx(0.5)
    said = " ".join(out.changes)  # said back in engineering units, so a slip shows
    assert "(0, 1.112, -5) kN" in said and "2 MPa" in said and "0.1 mm" in said and "+50 K" in said and "80 °C" in said and "500 mW" in said and "100 Hz" in said


def test_one_update_removes_replaces_and_adds_in_that_order(shop):
    study_id = bar_study(shop, "Order of a change")
    second = {"kind": "pressure", "faces": {"by": "name", "names": ["top"]}, "magnitude": "1 MPa"}
    ask(shop.ws, "study.update", study_id=study_id, add={"loads": [second, {"kind": "gravity"}]})
    out = ask(shop.ws, "study.update", study_id=study_id, remove=["loads[0]", "loads[2]"],
              replace={"supports": [{"kind": "frictionless", "faces": {"by": "name", "names": ["bottom"]}}]},
              add={"loads": [{"kind": "force", "faces": {"by": "name", "names": ["load"]}, "vector": ["1 kN", 0, 0]}]}, modal={"n_modes": 3})
    spec = store.open_study(shop.ws, study_id).spec
    assert [load.kind for load in spec.loads] == ["pressure", "force"] and spec.loads[1].vector == pytest.approx((1000.0, 0.0, 0.0))
    assert [s.kind for s in spec.supports] == ["frictionless"]
    assert spec.modal.n_modes == 3 and spec.modal.max_frequency is None  # only the setting given changed
    assert out.revision == 4 and out.changed and out.more_changes == 0 and len(out.changes) >= 4
    cleared = ask(shop.ws, "study.update", study_id=study_id, remove=["loads", "modal"])
    spec = store.open_study(shop.ws, study_id).spec
    assert cleared.changed and spec.loads == [] and spec.modal.n_modes == 6


def test_option_groups_change_only_what_is_given(shop):
    study_id = bar_study(shop, "Options", solver={"backend": "ccx", "tolerance": 1e-8})
    ask(shop.ws, "study.update", study_id=study_id, solver={"device": "cpu"}, type="modal", name="Options, modal")
    spec = store.open_study(shop.ws, study_id).spec
    assert (spec.solver.backend, spec.solver.tolerance, spec.solver.device) == ("ccx", 1e-8, "cpu")
    assert spec.type.value == "modal" and spec.name == "Options, modal" and len(spec.loads) == 1  # the pieces stay with a new type


def test_every_change_is_a_revision_and_diff_says_what_changed(shop):
    study_id = bar_study(shop, "Revisions")
    ask(shop.ws, "study.update", study_id=study_id, replace={"loads": [{**TIP_LOAD, "vector": [0, 0, "-250 N"]}]}, note="heavier")
    last = ask(shop.ws, "study.diff", study_id=study_id)  # what the last change did
    assert not last.same and "revision 2" in last.before and "revision 3" in last.after
    assert len(last.changes) == 1 and "100 N" in last.changes[0] and "250 N" in last.changes[0]
    whole = ask(shop.ws, "study.diff", study_id=study_id, revision=1)
    assert len(whole.changes) >= 2 and any("fixed" in c.lower() for c in whole.changes)
    assert ask(shop.ws, "study.diff", study_id=study_id, revision=3, with_revision=3).same
    got = ask(shop.ws, "study.get", study_id=study_id)
    assert [(r.revision, r.change, r.note) for r in got.revisions] == [(3, "updated", "heavier"), (2, "updated", ""), (1, "created", "")]
    assert got.revisions[0].changes == 1
    earlier = ask(shop.ws, "study.get", study_id=study_id, revision=2)
    assert earlier.shown_revision == 2 and earlier.revision == 3 and earlier.study["loads"][0]["vector"] == [0.0, 0.0, -100.0]


def test_a_change_that_changes_nothing_adds_no_revision(shop):
    study_id = bar_study(shop, "Twice the same")
    out = ask(shop.ws, "study.update", study_id=study_id, replace={"supports": [FIXED]}, solver={"backend": "auto"})
    assert not out.changed and out.changes == [] and out.revision == 2


def test_a_stale_change_is_refused(shop):
    study_id = bar_study(shop, "Two editors")
    error = refused(shop.ws, "study.update", study_id=study_id, expect_revision=1, name="late")
    assert isinstance(error, InputError) and error.code == "revision_conflict" and "study.get" in error.hint
    assert ask(shop.ws, "study.update", study_id=study_id, expect_revision=2, name="in time").revision == 3


# ------------------------------------------------------------------------- what the checks say at once
def test_a_bare_temperature_is_kelvin_and_every_answer_says_so(shop):
    """The easiest slip for an assistant: 25 for 25 degrees Celsius. A bare number is SI, so it is 25 K, and the answer says what to write.

    Whether preflight warns about such a temperature or blocks the run on it is its decision (it blocks on one this far off); either
    way the answers of study.create, study.update and study.check carry its words."""
    made = ask(shop.ws, "study.create", name="Cooling fin", type="thermal", geometry_id=shop.bar, material="steel")
    assert made.warnings == []
    air = {"kind": "convection", "faces": {"by": "name", "names": ["top"]}, "coefficient": 25, "ambient_temperature": 25}
    heat = {"kind": "heat_flow", "faces": {"by": "name", "names": ["load"]}, "power": "2 W"}
    out = ask(shop.ws, "study.update", study_id=made.study_id, add={"thermal": [air, heat]})
    assert len(out.warnings) == 1 and "25 K" in out.warnings[0] and "kelvin" in out.warnings[0] and "'25 degC'" in out.warnings[0]
    assert any("-248" in line for line in out.changes)  # and the change itself reads back as -248 °C
    seen = ask(shop.ws, "study.check", study_id=made.study_id)
    said = [(f.status, f.message) for f in seen.findings if f.name == "temperature_plausible"]
    said += [("fail", b.text) for b in seen.blocked_by if b.code == "temperature_plausible"]
    assert len(said) == 1 and "'25 degC'" in said[0][1] and "kelvin" in said[0][1]
    if said[0][0] == "fail":  # it blocks: the decision is no, the reason leads, and the warning line says that it blocks
        assert seen.can_run == "no" and "'25 degC'" in seen.verdict and out.warnings[0].startswith("Blocks a run: ")
        with pytest.raises(InputError) as refused:
            LocalEngine(shop.ws).call("study.run", {"study_id": made.study_id})
        assert refused.value.code == "preflight_failed" and "'25 degC'" in refused.value.message
    else:  # it warns: the warning is the first finding and the decision points at it
        assert seen.findings[0].name == "temperature_plausible" and "Read the 1 warning in findings first" in seen.verdict
    again = ask(shop.ws, "study.create", study=ask(shop.ws, "study.get", study_id=made.study_id).study, name="Cooling fin, copy by hand")
    assert len(again.warnings) == 1 and "'25 degC'" in again.warnings[0]  # study.create says it too
    fixed = ask(shop.ws, "study.update", study_id=made.study_id, replace={"thermal": [{**air, "ambient_temperature": "25 degC"}, heat]})
    assert fixed.warnings == [] and store.open_study(shop.ws, made.study_id).spec.thermal[0].ambient_temperature == pytest.approx(298.15)
    assert ask(shop.ws, "study.check", study_id=made.study_id).can_run == "yes"


def test_a_warning_is_the_first_finding_and_does_not_block(shop):
    """A stress-free temperature written 20 (20 K) is questioned, not refused: the study can run, and the decision points at the warning."""
    study_id = bar_study(shop, "Stress-free at 20")
    out = ask(shop.ws, "study.update", study_id=study_id, reference_temperature=20)
    # two warnings since the checks also say that a static study without temperatures does not read this setting at all
    assert len(out.warnings) == 2 and "'20 degC'" in out.warnings[0] and not any(w.startswith("Blocks a run") for w in out.warnings)
    assert "has no effect in a static study" in out.warnings[1] and "remove=['reference_temperature']" in out.warnings[1]
    seen = ask(shop.ws, "study.check", study_id=study_id)
    assert seen.can_run == "yes" and seen.blocked_by == [] and seen.check_counts["warn"] == 2
    assert seen.findings[0].status == "warn" and seen.findings[0].name == "temperature_plausible" and "'20 degC'" in seen.findings[0].message
    assert (seen.findings[1].status, seen.findings[1].name) == ("warn", "ignored_by_study_type")
    assert "Read the 2 warnings in findings first" in seen.verdict


def test_a_load_a_thousand_times_too_large_is_questioned(shop):
    study_id = bar_study(shop, "kN for N")
    out = ask(shop.ws, "study.update", study_id=study_id, replace={"loads": [{**TIP_LOAD, "vector": [0, 0, "-100 kN"]}]})
    assert len(out.warnings) == 1 and "far too large" in out.warnings[0] and "unit" in out.warnings[0]
    assert chars(out) < AIM_CHARS


def test_pieces_that_contradict_each_other_are_said_at_once_and_block_the_check(shop):
    """The contract takes these by decision; the preflight checks explain them, and their words reach the answer."""
    made = ask(shop.ws, "study.create", name="Backwards", type="dynamic", geometry_id=shop.bar, material="steel", transient={"duration": "1 ms"})
    out = ask(shop.ws, "study.update", study_id=made.study_id, add={
        "supports": [FIXED], "loads": [{**TIP_LOAD, "amplitude": "ramp"}], "amplitudes": [{"name": "ramp", "points": [["5 ms", 1], [0, 0]]}]})
    assert out.changed and any(w.startswith("Blocks a run: Amplitude 'ramp' has times that do not increase") for w in out.warnings), out.warnings
    seen = ask(shop.ws, "study.check", study_id=made.study_id)
    block = next(b for b in seen.blocked_by if b.code == "amplitude_points")
    assert seen.can_run == "no" and block.where == "amplitudes[0]" and "do not increase" in block.text and block.fix
    static = bar_study(shop, "Held twice")
    out = ask(shop.ws, "study.update", study_id=static, add={"supports": [{"kind": "displacement", "faces": {"by": "name", "names": ["fixed"]}, "ux": "0.1 mm"}]})
    assert any(w.startswith("Blocks a run: ") and "supports[1]" in w for w in out.warnings), out.warnings
    assert not any("no loads" in w or "no supports" in w for w in ask(shop.ws, "study.create", name="Empty", type="static", material="steel").warnings)


# ------------------------------------------------------------------------------- copy, delete and list
def test_copy_brings_an_earlier_revision_back_as_a_new_study(shop):
    study_id = bar_study(shop, "Original")
    ask(shop.ws, "study.update", study_id=study_id, remove=["loads[0]"])
    copy = ask(shop.ws, "study.copy", study_id=study_id, revision=2, name="Original, with its load")
    assert copy.revision == 1 and copy.copied_from == study_id and copy.copied_revision == 2 and copy.study_id != study_id
    assert len(store.open_study(shop.ws, copy.study_id).spec.loads) == 1 and store.open_study(shop.ws, study_id).spec.loads == []
    assert ask(shop.ws, "study.copy", study_id=study_id).name == "Original (copy)"
    between = ask(shop.ws, "study.diff", study_id=study_id, with_study_id=copy.study_id)
    assert not between.same and any("100 N" in c for c in between.changes)


def test_list_filters_pages_and_puts_the_last_change_first(shop, tmp_path):
    own = own_copy(shop, tmp_path)
    assert ask(own.ws, "study.list").model_dump() == {"studies": [], "total": 0, "next_offset": None, "unreadable": []}
    ids = [bar_study(own, f"Study {i}", kind="modal" if i == 1 else "static") for i in range(3)]
    ask(own.ws, "study.update", study_id=ids[0], name="Study 0, changed")
    rows = ask(own.ws, "study.list")
    assert rows.total == 3 and rows.next_offset is None and rows.studies[0].study_id == ids[0] and rows.studies[0].revision == 3
    assert {r.study_id for r in rows.studies} == set(ids) and all(r.results == 0 and r.geometry_id == own.bar for r in rows.studies)
    assert [r.study_id for r in ask(own.ws, "study.list", type="modal").studies] == [ids[1]]
    with pytest.raises(NotFoundError) as refused:  # a part that is not here is refused with the stored ones; it gave an empty list
        ask(own.ws, "study.list", geometry_id="geo_0123456789ab")
    assert refused.value.code == "unknown_geometry" and own.bar in refused.value.hint
    assert ask(own.ws, "study.list", geometry_id=own.bar).total == 3
    page = ask(own.ws, "study.list", limit=2)
    rest = ask(own.ws, "study.list", limit=2, offset=page.next_offset)
    assert page.next_offset == 2 and rest.next_offset is None and len(page.studies) == 2 and len(rest.studies) == 1


def test_delete_is_permanent_and_a_damaged_record_can_still_go(shop, tmp_path):
    own = own_copy(shop, tmp_path)
    keep, gone, broken = (bar_study(own, name) for name in ("keep", "gone", "broken"))
    out = ask(own.ws, "study.delete", study_id=gone)
    assert out.deleted and out.revisions == 2 and out.results_kept == []
    assert refused(own.ws, "study.get", study_id=gone).code == "unknown_study"
    (store.find_folder(own.ws, broken) / "study.json").write_text("{not json", encoding="utf-8")
    rows = ask(own.ws, "study.list")
    assert [r.study_id for r in rows.studies] == [keep] and rows.unreadable == [broken]
    assert refused(own.ws, "study.get", study_id=broken).code == "damaged_study"
    assert ask(own.ws, "study.delete", study_id=broken).deleted
    assert ask(own.ws, "study.list").unreadable == []


# ------------------------------------------------------------------------------------------ long studies
def test_a_long_study_is_cut_and_can_be_read_in_parts(shop):
    made = ask(shop.ws, "study.create", name="Many loads", type="static", geometry_id=shop.bar, material="steel")
    loads = [{"kind": "force", "faces": {"by": "nearest", "point": [f"{i} mm", 0, "5 mm"]}, "vector": [0, 0, -float(i + 1)]} for i in range(150)]
    out = ask(shop.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED], "loads": loads})
    assert chars(out) < AIM_CHARS and out.more_changes > 0 and len(out.changes) + out.more_changes == 151
    got = ask(shop.ws, "study.get", study_id=made.study_id)
    assert chars(got) < AIM_CHARS and not got.complete and len(got.study["loads"]) < 150 and "part='loads'" in got.left_out[0]
    read, offset = [], 0
    while True:
        part = ask(shop.ws, "study.get", study_id=made.study_id, part="loads", offset=offset)
        assert chars(part) < AIM_CHARS and list(part.study) == ["loads"] and not part.complete
        read += part.study["loads"]
        if "read on with offset=" not in part.left_out[0]:
            break
        offset = int(part.left_out[0].rsplit("offset=", 1)[1])
    assert [load["vector"][2] for load in read] == [-float(i + 1) for i in range(150)]
    assert refused(shop.ws, "study.get", study_id=made.study_id, part="loads", offset=150).code == "bad_offset"
    diff = ask(shop.ws, "study.diff", study_id=made.study_id)
    assert chars(diff) < AIM_CHARS and len(diff.changes) + diff.more_changes == 151


# ---------------------------------------------------------------------------------------------- bad input
BAD = [
    ("study.get", {"study_id": "study_0000000000"}, NotFoundError, "unknown_study"),
    ("study.get", {"study_id": "../geometry"}, InputError, "bad_study_id"),
    ("study.get", {"study_id": "$S", "revision": 9}, NotFoundError, "unknown_revision"),
    ("study.get", {"study_id": "$S", "revision": 0}, InputError, "invalid_input"),
    ("study.get", {"study_id": "$S", "part": "bolts"}, InputError, "invalid_input"),
    ("study.create", {"name": "x"}, InputError, "invalid_input"),
    ("study.create", {"name": "x", "type": "fatigue", "material": "steel"}, InputError, "invalid_input"),
    ("study.create", {"name": "x", "type": "static", "material": "unobtainium"}, InputError, "unknown_material"),
    ("study.create", {"name": "x", "type": "static", "material": "steel", "geometry_id": "geo_0123456789ab"}, NotFoundError, "unknown_geometry"),
    ("study.create", {"name": "x", "type": "static", "material": "steel", "colour": "red"}, InputError, "invalid_input"),
    ("study.create", {"name": "x", "type": "dynamic", "material": "steel"}, InputError, "invalid_input"),
    ("study.create", {"study": {"name": "x", "type": "static", "loads": [{"kind": "push"}]}}, InputError, "invalid_input"),
    ("study.update", {"study_id": "$S", "add": {"loads": [{"kind": "force", "faces": {"by": "name", "names": ["load"]}, "vector": [0, 0, "5 furlongs"]}]}}, UnitError, None),
    ("study.update", {"study_id": "$S", "add": {"loads": [{"kind": "pressure", "faces": {"by": "name", "names": ["load"]}, "magnitude": "5 kg"}]}}, UnitError, None),
    ("study.update", {"study_id": "$S", "add": {"loads": [{"kind": "pressure", "faces": {"by": "name", "names": ["load"]}}]}}, InputError, "invalid_input"),
    ("study.update", {"study_id": "$S", "add": {"loads": [{"kind": "torque", "faces": {"by": "id", "ids": [2]}}]}}, InputError, "invalid_input"),
    ("study.update", {"study_id": "$S", "add": {"supports": [{"kind": "fixed", "faces": {"by": "colour", "is": "red"}}]}}, InputError, "invalid_input"),
    ("study.update", {"study_id": "$S", "replace": {"materials": [{"material": "unobtainium"}]}}, InputError, "unknown_material"),
    ("study.update", {"study_id": "$S", "remove": ["loads[7]"]}, InputError, "bad_path"),
    ("study.update", {"study_id": "$S", "remove": ["name"]}, InputError, "bad_path"),
    ("study.update", {"study_id": "$S", "remove": ["solver[0]"]}, InputError, "bad_path"),
    ("study.update", {"study_id": "$S", "geometry_id": "geo_0123456789ab"}, NotFoundError, "unknown_geometry"),
    ("study.update", {"study_id": "$S", "type": "dynamic"}, InputError, "invalid_input"),
    ("study.update", {"study_id": "$S", "modal": {"n_modes": 0}}, InputError, "invalid_input"),
    ("study.update", {"study_id": "$S", "loads": []}, InputError, "invalid_input"),
    # refused by the contract since its review: below absolute zero, not a number, a property that cannot be negative, an id that is a path
    ("study.update", {"study_id": "$S", "reference_temperature": "-300 degC"}, UnitError, None),
    ("study.update", {"study_id": "$S", "reference_temperature": -5}, UnitError, None),
    ("study.update", {"study_id": "$S", "solver": {"tolerance": float("nan")}}, InputError, "invalid_input"),
    ("study.update", {"study_id": "$S", "add": {"loads": [{"kind": "force", "faces": {"by": "id", "ids": [2]}, "vector": [0, 0, "1e999 N"]}]}}, UnitError, None),
    ("study.update", {"study_id": "$S", "replace": {"materials": [{"material": {"name": "m", "youngs_modulus": "70 GPa", "poisson_ratio": 0.3, "density": 2700,
                                                                             "conductivity": -50}}]}}, InputError, "invalid_input"),
    ("study.update", {"study_id": "$S", "add": {"thermal": [{"kind": "convection", "faces": {"by": "id", "ids": [3]}, "coefficient": -25,
                                                            "ambient_temperature": "20 degC"}]}}, InputError, "invalid_input"),
    ("study.update", {"study_id": "$S", "geometry_id": "..\\geometry"}, InputError, "bad_geometry_id"),
    ("study.get", {"study_id": "..\\geometry"}, InputError, "bad_study_id"),
    ("study.copy", {"study_id": "$S", "revision": 9}, NotFoundError, "unknown_revision"),
    ("study.delete", {"study_id": "study_0000000000"}, NotFoundError, "unknown_study"),
    ("study.diff", {"study_id": "$S", "with_study_id": "study_0000000000"}, NotFoundError, "unknown_study"),
    ("study.list", {"limit": 0}, InputError, "invalid_input"),
]


@pytest.mark.parametrize(("name", "args", "kind", "code"), BAD, ids=[f"{b[0]}-{i}" for i, b in enumerate(BAD)])
def test_bad_input_is_a_project_error_with_a_hint(shop, name, args, kind, code):
    """Never pydantic's own error: a stable code, a message that names the field, and a hint that says what to do."""
    study_id = bar_study(shop, "For bad input") if args.get("study_id") == "$S" else None
    args = {**args, "study_id": study_id} if study_id else args
    error = refused(shop.ws, name, **args)
    assert type(error) is kind, (type(error).__name__, error.code, error.message)
    assert code is None or error.code == code, (error.code, error.message)
    assert error.message and error.hint, error
    assert "pydantic" not in f"{error.message} {error.hint}".lower() and "validation error" not in error.message.lower()
    if study_id:  # a refused change leaves no trace
        assert store.open_study(shop.ws, study_id).revision == 2


def test_a_wrong_piece_names_the_field_and_what_it_takes(shop):
    study_id = bar_study(shop, "Field names")
    error = refused(shop.ws, "study.update", study_id=study_id, add={"loads": [{"kind": "pressure", "faces": {"by": "name", "names": ["load"]}, "magnitude": "5 kg"}]})
    assert "magnitude" in f"{error.message} {error.hint} {json.dumps(error.details, default=str)}"
    assert "kg" in error.message or "kg" in json.dumps(error.details, default=str)
