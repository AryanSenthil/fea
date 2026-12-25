"""study.check always answers, and says before the run what the run would refuse.

A temperature source that holds no temperatures or is of another mesh, a value that a check cannot read, a study stored with an
id that the contract refuses now, a bonded contact between faces that share no nodes, and the lane of a run that CalculiX makes.
"""

from __future__ import annotations

import json

import pytest
from mesh_shop import go, make_shop
from test_study_parts import FIXED, TIP_LOAD, ask, bar_study, job, own_copy, study_shop

from fea.commands import _studyio as store
from fea.commands import study as study_commands
from fea.core.config import settings
from fea.core.errors import FeaError
from fea.core.study import StudySpec
from fea.engine.registry import get_command

HEAT = [{"kind": "fixed_temperature", "faces": {"by": "name", "names": ["fixed"]}, "temperature": "20 degC"},
        {"kind": "heat_flow", "faces": {"by": "name", "names": ["load"]}, "power": "2 W"}]
#: An air temperature that the film correlations cannot take: the Rayleigh number comes out below zero.
MOVING_AIR = {"air_temperature": "40 degC", "velocity": [1, 0, 0], "faces": {"by": "extreme", "direction": [0, 0, 1]}}


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    own = own_copy(study_shop(tmp_path_factory), tmp_path_factory.mktemp("check_answers"))
    own.other = go(own.ws, "mesh.generate", geometry_id=own.bar, fidelity="custom", size="4 mm").mesh_id  # a second mesh of the bar
    done, _ = job(own.ws, "study.run", study_id=bar_study(own, "Static, for a result without temperatures"), mesh_id=own.mesh)
    assert done.state == "succeeded", done.error
    own.static = done.result["result_id"]
    heat = ask(own.ws, "study.create", name="Heat", type="thermal", geometry_id=own.bar, material="steel")
    ask(own.ws, "study.update", study_id=heat.study_id, add={"thermal": HEAT})
    done, _ = job(own.ws, "study.run", study_id=heat.study_id, mesh_id=own.mesh)
    assert done.state == "succeeded", done.error
    own.thermal = done.result["result_id"]
    return own


def blocks(seen, where: str):
    return [b for b in seen.blocked_by if b.where == where]


# ------------------------------------------------------------------------------- where the temperatures come from
def test_a_result_without_temperatures_is_refused_as_a_source_in_true_words(shop):
    """It was accepted without a word, study.check said yes, and the run failed with "which is not in this workspace"."""
    hot = bar_study(shop, "Hot bar", kind="thermal_stress")
    said, = ask(shop.ws, "study.update", study_id=hot, temperature_from=shop.static).warnings
    assert said.startswith("Blocks a run: ") and "holds no temperatures: it is the result of a static study" in said
    seen = ask(shop.ws, "study.check", study_id=hot, mesh_id=shop.mesh)
    block, = blocks(seen, "temperature_from")
    assert seen.can_run == "no" and block.code == "no_temperature" and shop.static in block.text and "static study" in block.text and "results.list" in block.fix
    done, _ = job(shop.ws, "study.run", study_id=hot, mesh_id=shop.mesh)
    assert done.state == "failed" and done.error["code"] == "no_temperature", done.error
    assert "not in this workspace" not in done.error["message"] and "holds no temperature field: it is the result of a static study" in done.error["message"]
    # the same for a load that takes its temperatures from a result
    held = bar_study(shop, "Bar with a temperature load")
    said, = ask(shop.ws, "study.update", study_id=held, add={"loads": [{"kind": "temperature_result", "result_id": shop.static}]}).warnings
    assert said.startswith("Blocks a run: loads[1] takes its temperatures from result") and "holds no temperatures" in said
    seen = ask(shop.ws, "study.check", study_id=held, mesh_id=shop.mesh)
    block, = blocks(seen, "loads[1].result_id")
    assert seen.can_run == "no" and block.code == "no_temperature"
    done, _ = job(shop.ws, "study.run", study_id=held, mesh_id=shop.mesh)
    assert done.state == "failed" and done.error["code"] == "no_temperature" and "not in this workspace" not in done.error["message"], done.error
    # a result that is not there is still said so, at once and in the check
    said, = ask(shop.ws, "study.update", study_id=hot, temperature_from="res_0123456789").warnings
    assert "which is not in this workspace" in said
    assert [b.code for b in blocks(ask(shop.ws, "study.check", study_id=hot, mesh_id=shop.mesh), "temperature_from")] == ["unknown_result"]


def test_temperatures_of_another_mesh_block_the_check_on_that_mesh(shop):
    grow = bar_study(shop, "Growth", kind="thermal_stress")
    ask(shop.ws, "study.update", study_id=grow, temperature_from=shop.thermal, remove=["loads[0]"])
    here = ask(shop.ws, "study.check", study_id=grow, mesh_id=shop.mesh)
    assert here.can_run == "yes" and not blocks(here, "temperature_from"), here.verdict
    there = ask(shop.ws, "study.check", study_id=grow, mesh_id=shop.other)
    block, = blocks(there, "temperature_from")
    nodes = {mesh_id: store.mesh_size(store.choose_mesh(shop.ws, shop.bar, mesh_id))[0] for mesh_id in (shop.mesh, shop.other)}
    assert there.can_run == "no" and block.code == "temperature_mesh_mismatch"
    assert f"({nodes[shop.mesh]:,} nodes" in block.text and f"'{shop.other}' ({nodes[shop.other]:,} nodes" in block.text and f"mesh '{shop.other}'" in block.fix
    done, _ = job(shop.ws, "study.run", study_id=grow, mesh_id=shop.other)  # and the run agrees
    assert done.state == "failed" and done.error["code"] == "temperature_mesh_mismatch", done.error
    # a load from a result: the same blocker, with the place of the load
    held = bar_study(shop, "Load of another mesh")
    ask(shop.ws, "study.update", study_id=held, add={"loads": [{"kind": "temperature_result", "result_id": shop.thermal}]})
    assert not blocks(ask(shop.ws, "study.check", study_id=held, mesh_id=shop.mesh), "loads[1].result_id")
    assert [b.code for b in blocks(ask(shop.ws, "study.check", study_id=held, mesh_id=shop.other), "loads[1].result_id")] == ["temperature_mesh_mismatch"]


# ------------------------------------------------------------------------------- a verdict, whatever was stored
def test_a_value_that_a_check_cannot_read_becomes_a_point_that_names_the_piece(shop, monkeypatch):
    """study.check was itself refused ("Ra must be zero or a positive number"), with no verdict and no field.

    That was air at 1e30 K. The contract now refuses such a temperature at the door and the check of the flow regime no longer
    stops on it, so the error is put back into that check here: whatever a check stops on next is answered the same way."""
    import fea.studies.preflight as preflight

    def cannot(run, env, rise):
        raise ValueError("Ra must be zero or a positive number")

    monkeypatch.setattr(preflight, "_flow_regime", cannot)
    made = ask(shop.ws, "study.create", name="Cooling", type="electronics_cooling", geometry_id=shop.bar, material="steel")
    said = ask(shop.ws, "study.update", study_id=made.study_id, environment=MOVING_AIR, add={"thermal": [{"kind": "internal_heat", "power": "1 W"}]}).warnings
    assert [w for w in said if w.startswith("Blocks a run: the checks before a run cannot read 'environment': Ra must be")], said
    seen = ask(shop.ws, "study.check", study_id=made.study_id, mesh_id=shop.mesh)
    failed = [b for b in seen.blocked_by if b.code == "check_failed"]
    assert seen.can_run == "no" and seen.verdict.startswith("NO: ") and len(failed) == 1, [b.text for b in seen.blocked_by]  # one cause, said once
    assert failed[0].where == "environment" and "cannot read 'environment': Ra must be" in failed[0].text and "study.update" in failed[0].fix
    assert seen.solver is not None and seen.name == "Cooling"  # the parts that could be made are there
    done, _ = job(shop.ws, "study.run", study_id=made.study_id, mesh_id=shop.mesh)  # and the run says the same
    assert done.state == "failed" and done.error["code"] == "check_failed" and done.error["details"] == {"where": "environment"}, done.error
    assert "'environment'" in done.error["message"] and "study.update" in done.error["hint"]
    run = get_command("study.run")
    with pytest.raises(FeaError) as refused:  # also when the engine asks for the lane, before the job is queued
        run.needs_gpu(run.input_model(study_id=made.study_id, mesh_id=shop.mesh))
    assert refused.value.code == "check_failed" and refused.value.details == {"where": "environment"}


def test_the_piece_behind_an_error_is_found_by_leaving_pieces_out():
    study = StudySpec.model_validate({"name": "x", "type": "static", "materials": [{"material": "steel"}], "supports": [FIXED],
                                      "loads": [TIP_LOAD, {"kind": "gravity"}, {**TIP_LOAD, "vector": [0, "3 N", 0]}]})

    def check(changed: StudySpec) -> None:
        if any(load.kind == "gravity" for load in changed.loads):
            raise ValueError("no gravity here")

    assert study_commands._piece_behind(study, check) == "loads[1]"
    assert study_commands._piece_behind(study, lambda changed: 1 / (len(changed.supports) - 1)) == "supports[0]"
    assert study_commands._piece_behind(study, lambda changed: 1 / 0) is None  # no one piece is behind it

    def refuse(changed: StudySpec, **given):
        raise ValueError("it cannot be read")

    import fea.studies.preflight as preflight

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(preflight, "check_study", refuse)
        with pytest.raises(FeaError) as failed:
            study_commands._checks_of(study)
    assert failed.value.code == "check_failed" and failed.value.message == "the checks before a run cannot read a value of the study: it cannot be read"


def test_a_study_stored_with_a_value_the_contract_refuses_now_gets_a_verdict(shop):
    """An id with a space was stored by an earlier version; study.check then answered with an error that named no field."""
    study_id = bar_study(shop, "Stored earlier")
    path = shop.ws.root / "studies" / study_id / "study.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["study"]["loads"].append({"kind": "temperature_result", "result_id": "res_0123456789 "})
    path.write_text(json.dumps(record), encoding="utf-8")
    seen = ask(shop.ws, "study.check", study_id=study_id)
    block, = seen.blocked_by
    assert seen.can_run == "no" and seen.verdict.startswith("NO: The stored study") and (seen.name, seen.type, seen.geometry_id) == ("Stored earlier", "static", shop.bar)
    assert block.code == "damaged_study" and block.where.startswith("loads[1]") and block.where.endswith("result_id") and "'res_0123456789 '" in block.text
    assert "study.create" in block.fix and "study.delete" in block.fix
    with pytest.raises(FeaError) as refused:  # the other commands name the field as well
        ask(shop.ws, "study.get", study_id=study_id)
    assert refused.value.code == "damaged_study" and "result_id" in refused.value.message
    # the id of a part in capitals, as an earlier version stored it: a point about that field, and the other parts of the answer
    other = bar_study(shop, "A part in capitals")
    path = shop.ws.root / "studies" / other / "study.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["study"]["geometry_id"] = shop.bar.upper()
    path.write_text(json.dumps(record), encoding="utf-8")
    seen = ask(shop.ws, "study.check", study_id=other)
    block, = blocks(seen, "geometry_id")
    assert seen.can_run == "no" and block.code == "bad_geometry_id" and f"'{shop.bar}'" in block.fix and seen.description


# ------------------------------------------------------------------------------- what only the mesh tells
def test_a_bonded_contact_between_faces_that_share_no_nodes_is_found_by_the_check(tmp_path_factory):
    """The record of the mesh says that touching bodies share nodes; whether these two faces do, only its nodes tell. study.check
    said yes and the run was refused."""
    plates = make_shop(tmp_path_factory.mktemp("check_contact"), ("two_plate_assembly",))
    part, mesh_id = plates.ids["two_plate_assembly"], plates.meshes["two_plate_assembly"]
    made = ask(plates.ws, "study.create", name="Lap joint", type="static", geometry_id=part, material="steel")
    ask(plates.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED], "loads": [{**TIP_LOAD, "vector": ["100 N", 0, 0]}]})
    before = ask(plates.ws, "study.check", study_id=made.study_id, mesh_id=mesh_id)
    assert before.can_run == "yes" and any("mesh itself" in note for note in before.not_checked_yet), before.verdict
    ask(plates.ws, "study.update", study_id=made.study_id, add={"contacts": [
        {"kind": "bonded", "faces_a": {"by": "name", "names": ["p1_bottom"]}, "faces_b": {"by": "name", "names": ["p2_top"]}}]})
    seen = ask(plates.ws, "study.check", study_id=made.study_id, mesh_id=mesh_id)
    block, = blocks(seen, "contacts[0]")
    assert seen.can_run == "no" and block.code == "backend_support" and "do not share their nodes" in block.text
    assert not any("mesh itself" in note for note in seen.not_checked_yet)  # it was read, so nothing of it is left for the run
    done, _ = job(plates.ws, "study.run", study_id=made.study_id, mesh_id=mesh_id)  # the run agrees
    assert done.state == "failed" and "do not share their nodes" in done.error["message"], done.error


def test_a_contact_the_thermal_solver_refuses_is_one_point(tmp_path_factory):
    """A contact that can part and gives no conductance: the thermal solver refuses it, and the check of the contact says so
    with the field to change. It was listed twice, the second time as 'the solver cannot run this study' with the advice to
    choose another backend, which none satisfies. The check now carries the solver's sentence, so it is one point."""
    plates = make_shop(tmp_path_factory.mktemp("check_heat_contact"), ("two_plate_assembly",))
    part, mesh_id = plates.ids["two_plate_assembly"], plates.meshes["two_plate_assembly"]
    made = ask(plates.ws, "study.create", name="Warm lap joint", type="thermal", geometry_id=part, material="steel")
    ask(plates.ws, "study.update", study_id=made.study_id, add={"thermal": HEAT, "contacts": [
        {"kind": "frictionless", "faces_a": {"by": "name", "names": ["p1_bottom"]}, "faces_b": {"by": "name", "names": ["p2_top"]}}]})
    seen = ask(plates.ws, "study.check", study_id=made.study_id, mesh_id=mesh_id)
    assert seen.can_run == "no" and seen.solver.status == "no" and "gives no conductance" in seen.solver.reason
    assert [(b.code, b.where) for b in seen.blocked_by if "conductance" in b.text or b.where == "solver"] == [("backend_support", "contacts[0]")]
    assert "solver_cannot_run" not in [b.code for b in seen.blocked_by]
    block, = blocks(seen, "contacts[0]")
    assert "The solver says: contact 0 is frictionless and gives no conductance" in block.text and "conductance" in block.fix


# ------------------------------------------------------------------------------- the lane
def test_a_run_that_calculix_makes_does_not_take_the_gpu_lane(shop):
    """With large deformation a pressure follows the surface, which the explicit engine does not do: 'auto' goes to CalculiX, on the
    CPU. The lane was chosen by the first backend of the runner's order, the GPU engine."""
    made = ask(shop.ws, "study.create", name="Pressure pulse", type="dynamic", geometry_id=shop.bar, material="steel", transient={"duration": "0.01 ms", "scheme": "explicit"})
    ask(shop.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED], "loads": [{"kind": "pressure", "faces": {"by": "name", "names": ["load"]}, "magnitude": "1 MPa"}]})
    run = get_command("study.run")
    seen = ask(shop.ws, "study.check", study_id=made.study_id, mesh_id=shop.mesh)
    assert (seen.solver.backend, seen.solver.status, seen.solver.device) == ("ccx", "yes", "cpu") and seen.solver.passed_over
    assert store.backend_of_run(shop.ws, store.open_study(shop.ws, made.study_id).spec) == "ccx"
    assert run.needs_gpu(run.input_model(study_id=made.study_id, mesh_id=shop.mesh)) is False
    ask(shop.ws, "study.update", study_id=made.study_id, nonlinear={"pressure": "dead"})  # now the explicit engine takes it
    assert ask(shop.ws, "study.check", study_id=made.study_id, mesh_id=shop.mesh).solver.backend == "inhouse"
    assert run.needs_gpu(run.input_model(study_id=made.study_id, mesh_id=shop.mesh)) is (settings().gpu_device is not None)
