"""CalculiX, fourth round: a tie moves no node and is run once, across a gap too (until then it was run again as a stiff contact), the job progress
shows the time reached (also for the explicit solver), and the energy of a dynamic run is bounded by what its result holds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_ccx_direct_and_tie import STEEL, cubes
from test_steps_nonlinear_helpers import merge_meshes, shift_faces

from fea.ccx import run_ccx_study
from fea.ccx import runner as runner_mod
from fea.ccx import solve as solve_module
from fea.ccx.solve import _energy_bound
from fea.core.errors import SolverError
from fea.core.materials import get_material
from fea.core.results import ResultStep
from fea.core.study import StudySpec
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.run import run_study

ALU = get_material("aluminum_6061_t6")


# --------------------------------------------------------------------------------------------- the tie
@pytest.fixture
def runs(monkeypatch):
    """The decks written: one for each run of CalculiX."""
    write, seen = solve_module.write_deck, []
    monkeypatch.setattr(solve_module, "write_deck", lambda path, *rest, **more: (seen.append(path), write(path, *rest, **more))[1])
    return seen


@pytest.mark.ccx
def test_a_default_tie_across_a_gap_is_run_once_and_stays_a_tie(tmp_path, runs):
    """Before: CalculiX moved the nodes of one side onto the other, the result did not fit the mesh, and the study was run again by itself
    as a stiff contact, which pulled the gap shut."""
    mesh, spec = cubes(5.0e-6)
    result = run_ccx_study(mesh, spec, {1: STEEL, 2: STEEL}, workdir=tmp_path)
    assert len(runs) == 1 and [row["method"] for row in result.provenance.contact_methods] == ["tie"]
    assert result.summary["completed"] and 0.0 < result.summary["max_displacement"] < 5.0e-7  # the gap is left as it is
    assert not {"tied_nodes", "bonded_gap_closed"} & {c.name for c in result.checks}
    # the study of the result is the owner's, and the result says how the bond was written
    assert "ccx_contact_bonded_method" not in result.study["solver"]["extra"] and "ccx_contact_bonded_method" not in spec.solver.extra
    assert [a.text for a in result.assumptions if "contacts[0]" in a.text] == [
        "contacts[0] is written as a constraint (*TIE): the nodes of side b follow the other side exactly."]
    # the same answer as without the gap, but for the turning of the load about it
    flat = run_ccx_study(*cubes(0.0), {1: STEEL, 2: STEEL}, workdir=tmp_path / "flat")
    assert result.summary["max_displacement"] == pytest.approx(flat.summary["max_displacement"], rel=1e-6)


@pytest.mark.ccx
def test_a_tie_that_was_asked_for_by_name_is_the_default_tie(tmp_path, runs):
    """Before: it was not replaced either, and stopped with frd_mesh_mismatch."""
    named, plain = (run_ccx_study(*cubes(5.0e-6, extra), {1: STEEL, 2: STEEL}, workdir=tmp_path / str(k))
                    for k, extra in enumerate(({"ccx_contact_bonded_method": "tie"}, None)))
    assert len(runs) == 2 and [row["method"] for row in named.provenance.contact_methods] == ["tie"]
    assert np.array_equal(named.steps[-1].node_fields["displacement"], plain.steps[-1].node_fields["displacement"])


@pytest.mark.ccx
def test_nodes_moved_for_another_reason_are_an_error_and_the_tie_is_not_replaced(tmp_path, runs):
    """``ccx_contact_adjust`` moves the nodes of a contact pair that stands beside the tie. The bond is neither blamed nor replaced: the
    owner's study is not changed and there is no second run."""
    low, spec = cubes(0.0)
    third = shift_faces(box_mesh((0.01, 0.01, 0.01), (3, 3, 3), origin=(0.0, 0.0, 0.02 + 1.0e-6), body=3), 12)
    data = spec.model_dump()
    data["contacts"] += [{"kind": "frictionless", "faces_a": {"by": "id", "ids": [12]}, "faces_b": {"by": "id", "ids": [17]}}]
    data["supports"] += [{"kind": "frictionless", "faces": {"by": "id", "ids": [13, 15]}}]
    data["loads"] = [{"kind": "pressure", "faces": {"by": "id", "ids": [18]}, "magnitude": 1.0e6}]
    data["materials"][0]["bodies"]["ids"] = [1, 2, 3]
    data["solver"]["extra"] = {"ccx_contact_adjust": 5.0e-6}
    with pytest.raises(SolverError) as caught:
        run_ccx_study(merge_meshes([low, third]), StudySpec.model_validate(data), {k: STEEL for k in (1, 2, 3)}, workdir=tmp_path)
    assert caught.value.code == "frd_mesh_mismatch" and len(runs) == 1 and "bonded" not in caught.value.hint


# ------------------------------------------------------------------------------------------ progress
def watcher(folder: Path, log: str, total: float | None, sta: str = ""):
    seen: list[tuple[float | None, str]] = []
    (folder / "j.log").write_text(log)
    (folder / "j.sta").write_text(sta)
    return runner_mod._Watcher(folder, "j", folder / "j.log", {}, lambda f, m: seen.append((f, m)), total), seen


EXPLICIT_HEAD = (" Explicit time integration: Volumetric COURANT initial stable time increment:1.243083e-08\n\n"
                 " SELECTED time increment (not considering penalty contact):1.243083e-08\n\n")


def test_an_explicit_step_with_contact_shows_the_time_it_has_reached(tmp_path):
    """Before: 'CalculiX started' for 11.5 minutes, of a run that needed 100,000 increments."""
    steps = "".join(f" SELECTED time increment (based on contact):{dt:e}\n\n" for dt in (4.0e-9, 4.0e-9, 2.0e-9))
    follow, seen = watcher(tmp_path, EXPLICIT_HEAD + steps, 4.0e-4)
    follow.poll()
    assert seen == [(pytest.approx(1.0e-8 / 4.0e-4), "CalculiX explicit step: increment 3, time 1e-08 of 0.0004 reached")]
    with (tmp_path / "j.log").open("a") as fh:
        fh.write(" SELECTED time increment (based on contact):1.000000e-08\n\n SELECTED time increment (based on con")  # a line half written
    follow.poll()
    assert seen[-1] == (pytest.approx(2.0e-8 / 4.0e-4), "CalculiX explicit step: increment 4, time 2e-08 of 0.0004 reached")
    unknown, said = watcher(tmp_path, EXPLICIT_HEAD + steps, None)  # the length of the event is not known: the time alone
    unknown.poll()
    assert said == [(None, "CalculiX explicit step: increment 3, time 1e-08 reached")]


def test_an_explicit_step_without_contact_shows_the_time_of_its_last_result(tmp_path):
    """Without contact the log is silent between the first line and the end: the result file is not."""
    follow, seen = watcher(tmp_path, EXPLICIT_HEAD, 4.0e-5)
    follow.poll()
    assert seen == [(None, "CalculiX started")]  # nothing written yet
    block = "    1PSTEP                         {n}           {inc}           1\n  100CL  101{t:12.5E}         125                     0    1           1\n -4  DISP        4    1\n"
    (tmp_path / "j.frd").write_bytes((block.format(n=1, inc=40, t=2.0e-6) + block.format(n=2, inc=80, t=4.0e-6)).encode())
    follow.poll()
    assert seen[-1] == (pytest.approx(0.1), "CalculiX explicit step: last result written at time 4e-06 of 4e-05")
    assert runner_mod._last_result_time(tmp_path / "j.frd") == 4.0e-6 and runner_mod._last_result_time(tmp_path / "none.frd") is None


def test_an_implicit_step_shows_the_time_reached_beside_its_increment(tmp_path):
    sta = "      1      3      1      4  3.000000E-01  3.000000E-01  1.000000E-01\n"
    follow, seen = watcher(tmp_path, " increment 3 attempt 1 \n iteration 2\n", 2.0, sta)
    follow.poll()
    assert seen == [(pytest.approx(0.15), "CalculiX step 1 increment 3 converged at step time 0.3 (time 0.3 of 2 reached)")]
    # a result file left by an earlier run of the same name is not read as this one's
    (tmp_path / "j.frd").write_bytes(b"    1PSTEP 1 1 1\n  100CL  101 9.00000E+00\n")
    stale = {"frd": runner_mod._signature(tmp_path / "j.frd")}
    (tmp_path / "j.log").write_text(EXPLICIT_HEAD)
    old = runner_mod._Watcher(tmp_path, "j", tmp_path / "j.log", stale, lambda f, m: seen.append((f, m)), 10.0)
    old.poll()
    assert old.result_time is None


# -------------------------------------------------------------------------------------- energy bound
PULL = {"kind": "force", "faces": {"by": "id", "ids": [BOX_FACES["x1"]]}, "vector": [2000.0, 0.0, -500.0]}


def event(loads=(), speed=None, amplitudes=(), scheme="explicit", supports=None) -> StudySpec:
    start = {} if speed is None else {"initial_velocity": [{"bodies": {"by": "id", "ids": [1]}, "velocity": speed}]}
    return StudySpec.model_validate({
        "name": "shaken", "type": "dynamic", "materials": [{"material": ALU.model_dump(), "bodies": {"by": "id", "ids": [1]}}],
        "supports": [{"kind": "fixed", "faces": {"by": "id", "ids": [BOX_FACES["x0"]]}}] if supports is None else supports, "loads": list(loads),
        "amplitudes": list(amplitudes), "nonlinear": {"large_deformation": False},
        "transient": {"duration": 4e-5, "scheme": scheme}, "solver": {"backend": "ccx", "threads": 4}, **start})


def moved(mesh, by: float) -> ResultStep:
    return ResultStep(index=0, kind="time", value=4e-5, node_fields={"displacement": np.tile([by, 0.0, 0.0], (mesh.n_nodes, 1))})


def test_the_energy_bound_is_the_work_the_loads_can_have_done_over_the_displacements_of_the_result():
    """Before: 'at most 255 J' where the loads did 0.049 J, a bound no run could pass."""
    mesh = box_mesh((0.1, 0.02, 0.02), (2, 1, 1))
    table = {1: ALU}
    study = event(loads=[PULL])
    loose = _energy_bound(mesh, study, table)
    from fea.ccx import _reactions as rx

    force = float(np.linalg.norm(rx.applied_force_parts(mesh, study, table)[0][1], axis=1).sum())  # sum of the nodal force sizes
    tight = _energy_bound(mesh, study, table, [moved(mesh, 1.0e-6), moved(mesh, 2.0e-5)])
    assert tight == pytest.approx(force * 2.0e-5) and loose == pytest.approx(0.3542, rel=1e-3) and loose > 8.0 * tight
    assert _energy_bound(mesh, study, table, []) == loose  # a result without displacements: the bound that needs none
    assert _energy_bound(mesh, study, table, [moved(mesh, 1.0e3)]) == loose  # never above it
    # a start velocity adds its kinetic energy, here m v^2 / 2 with the lumped mass
    mass = ALU.density * 0.1 * 0.02 * 0.02
    assert _energy_bound(mesh, event(loads=[PULL], speed=[0.0, 0.0, 3.0]), table, [moved(mesh, 2.0e-5)]) == pytest.approx(
        0.5 * mass * 9.0 + force * 2.0e-5, rel=1e-9)
    # a load that follows an amplitude: its largest size plus the sum of its changes (a ramp to 1: twice the product)
    ramp = {"name": "ramp", "points": [[0.0, 0.0], [4e-5, 1.0]]}
    ramped = event(loads=[{**PULL, "amplitude": "ramp"}], amplitudes=[ramp])
    assert _energy_bound(mesh, ramped, table, [moved(mesh, 2.0e-5)]) == pytest.approx(2.0 * force * 2.0e-5)
    # a prescribed motion puts energy in by itself: no bound, as before
    pushed = event(supports=[{"kind": "displacement", "faces": {"by": "id", "ids": [BOX_FACES["x0"]]}, "ux": 1e-4, "uy": 0.0, "uz": 0.0}])
    assert _energy_bound(mesh, pushed, table, [moved(mesh, 2.0e-5)]) is None


@pytest.mark.ccx
@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
def test_a_sound_dynamic_run_is_close_to_the_bound_of_its_energy(scheme):
    result = run_study(box_mesh((0.1, 0.02, 0.02), (2, 1, 1)), event(loads=[PULL], scheme=scheme), {1: ALU}, backend="ccx", confidence=False)
    check = next(c for c in result.checks if c.name == "energy_growth")
    assert check.status == "pass" and 0.3 < check.value < 1.0  # before: 0.10 of a bound of 0.354 J (and 0.0002 of 255 J in the finding)
    assert check.details["largest_energy"] < check.details["energy_bound"] < 3.0 * check.details["largest_energy"]
    assert "each load times the largest displacement of its nodes in the result" in check.message
