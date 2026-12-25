"""What CalculiX writes and this program once dropped: the contact fields and pair forces, its stress error estimate,
and the modes a lower frequency bound takes away.

The stored samples hold a few lines in CalculiX's own layout (the numbers are made up, so that every column differs); the
runs go through ``run_ccx_study``. The two blocks have meshes that do not match: body 1 (faces 1-6) lies under body 2
(faces 7-12), and face 6 meets face 11. The finer upper block is the dependent side, which is side b here.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from test_frd_parse import HEAD, node_block, result_block
from test_solve_linear import STEEL, THREADS, check, run_dir, solve
from test_solve_linear import faces as box_faces
from test_solve_linear import study as box_study
from test_steps_nonlinear_helpers import faces, make_study, two_blocks

from fea.ccx import run_ccx_study
from fea.ccx.contact import ContactPlan, contact_pairs, dependent_nodes, plan_contacts
from fea.ccx.dat import parse_dat_text
from fea.ccx.frd import CCX_FIELDS, CONTACT_FIELDS, CONTACT_MOTIONS, parse_frd_bytes, to_result_steps
from fea.ccx.solve import (
    _contact_notes,
    _contact_summary,
    _energy_check,
    _lower_bound_check,
    _open_pairs,
    _pair_forces,
)
from fea.core.errors import InputError, SolverError
from fea.core.geometry import BodiesById
from fea.core.materials import Material
from fea.core.results import ResultStep
from fea.core.study import (
    Amplitude,
    Contact,
    Displacement,
    Fixed,
    ForceLoad,
    Frictionless,
    MaterialAssignment,
    PressureLoad,
)
from fea.core.testing import box_mesh
from fea.results.store import load_result, save_result

E = 200e9
SIDE = 0.02
AREA = SIDE * SIDE
PRESSURE = 1.0e8
PLAIN = Material(name="plain", youngs_modulus=E, poisson_ratio=0.0, density=7800.0)
BOTH = {1: PLAIN, 2: PLAIN}
SMALL = {"large_deformation": False}
BOTTOM, LOWER_TOP, UPPER_BOTTOM, TOP = 5, 6, 11, 12
SLIDING = Frictionless(faces=faces(1, 7, 3, 9, BOTTOM))
COMPONENTS = [name.encode() for name in CONTACT_FIELDS]


def touching(kind: str = "frictionless", friction: float = 0.0, swap: bool = False) -> Contact:
    a, b = (UPPER_BOTTOM, LOWER_TOP) if swap else (LOWER_TOP, UPPER_BOTTOM)
    return Contact(kind=kind, faces_a=faces(a), faces_b=faces(b), friction=friction)


def run(name: str, spec, mesh):
    return run_ccx_study(mesh, spec, BOTH, workdir=run_dir(name), threads=THREADS)


# ------------------------------------------------------------------------------------- stored samples
def sample(blocks: bytes) -> bytes:
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    return HEAD + node_block(np.arange(1, mesh.n_nodes + 1), mesh.nodes) + blocks + b" 9999\n"


def test_the_contact_block_becomes_node_fields_with_no_value_away_from_the_contact():
    """Node 1 presses and slides, node 2 is on the surface without contact, node 3 is not on it although the file has a zero there."""
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    values = np.zeros((mesh.n_nodes, 6))
    values[0] = [-1.0e-8, 2.0e-6, -3.0e-6, 4.0e7, 5.0e5, -6.0e5]
    frd = parse_frd_bytes(sample(result_block(b"CONTACT", COMPONENTS, np.arange(1, mesh.n_nodes + 1), values)))
    mask = np.zeros(mesh.n_nodes, dtype=bool)
    mask[:2] = True
    (step,) = to_result_steps(frd, mesh, contact_nodes=mask)
    assert list(step.node_fields) == list(CONTACT_FIELDS.values())
    for k, (name, field) in enumerate(step.node_fields.items()):
        assert field.shape == (mesh.n_nodes,) and field[0] == values[0, k], name
        assert np.isnan(field[2:]).all(), name
        assert np.isnan(field[1]) if name in CONTACT_MOTIONS else field[1] == 0.0, name
    # without the mask the reader cannot tell a zero from no value, so it gives no contact field
    assert to_result_steps(frd, mesh)[0].node_fields == {}
    with pytest.raises(InputError):
        to_result_steps(frd, mesh, contact_nodes=np.array([0, 1]))


def test_every_field_that_only_calculix_returns_has_a_unit_and_a_description():
    assert set(CCX_FIELDS) == {*CONTACT_FIELDS.values(), "ccx_stress_error_percent"}
    assert {name: unit for name, (unit, _) in CCX_FIELDS.items()} == {
        "contact_opening": "m", "contact_slip_1": "m", "contact_slip_2": "m", "contact_pressure": "Pa", "contact_shear_1": "Pa",
        "contact_shear_2": "Pa", "ccx_stress_error_percent": "%"}
    text = CCX_FIELDS["ccx_stress_error_percent"][1]
    assert "CalculiX's own estimate" in text and "not the error band of this program" in text


def test_the_stress_error_of_a_mode_is_a_percentage_and_is_not_scaled():
    """The shape of a mode is divided by the root of its generalised mass (4 here); a percentage does not follow it."""
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    ids = np.arange(1, mesh.n_nodes + 1)
    head = b"    1PGM                1.600000E+01\n"
    blocks = (head + result_block(b"DISP", [b"D1", b"D2", b"D3"], ids, np.full((mesh.n_nodes, 3), 8.0), ictype=2)
              + result_block(b"ERROR", [b"STR(%)"], ids, np.full((mesh.n_nodes, 1), 12.5), ictype=2, ctype=1, extra_all=False))
    (step,) = to_result_steps(parse_frd_bytes(sample(blocks)), mesh)
    assert step.kind == "mode" and (step.node_fields["displacement"] == 2.0).all()
    assert (step.node_fields["ccx_stress_error_percent"] == 12.5).all()


FORCES = """
                        S T E P       1

                                INCREMENT     1

 statistics for slave set SF11, master set SF6 and time  0.5000000E+00

   total surface force (fx,fy,fz) and moment about the origin (mx,my,mz)

    1.000000E+00  2.000000E+00  3.000000E+03  4.000000E+00  5.000000E+00  6.000000E+00

   center of gravity and mean normal

    5.000000E-02  5.000000E-02  1.000000E-01  0.000000E+00  0.000000E+00 -1.000000E+00

   moment about the center of gravity(mx,my,mz)

    7.000000E+00  8.000000E+00  9.000000E+00

   area,  normal force (+ = tension) and shear force (size)

    1.000000E-02 -3.000000E+03  2.236068E+00

                                INCREMENT     2

 statistics for slave set SF11, master set SF6 and time  0.1000000E+01

   total surface force (fx,fy,fz) and moment about the origin (mx,my,mz)

    0.000000E+00  0.000000E+00  2.000000E+03  0.000000E+00  0.000000E+00  0.000000E+00

   center of gravity and mean normal

    5.000000E-02  5.000000E-02  1.000000E-01  0.000000E+00  0.000000E+00 -1.000000E+00

   moment about the center of gravity(mx,my,mz)

    0.000000E+00  0.000000E+00  0.000000E+00

   area,  normal force (+ = tension) and shear force (size)

    1.000000E-02 -2.000000E+03  0.000000E+00
"""


def plan(dependent: str) -> ContactPlan:
    return ContactPlan(index=0, kind="frictional", method="contact_pair", dependent=dependent, dependent_surface="SF11", independent_surface="SF6")


def test_pair_forces_are_what_side_b_puts_on_side_a():
    """CalculiX prints the force on the dependent side: with side b dependent, side a feels the opposite."""
    dat = parse_dat_text(FORCES)
    (on_a,) = _pair_forces(dat, [plan("a")], 1, 1, 0.5)
    (on_b,) = _pair_forces(dat, [plan("b")], 1, 1, 0.5)
    assert on_a == {"force": [1.0, 2.0, 3000.0], "moment": [4.0, 5.0, 6.0], "area": 0.01, "normal_force": 3000.0, "shear_force": 2.236068}
    assert on_b == {**on_a, "force": [-1.0, -2.0, -3000.0], "moment": [-4.0, -5.0, -6.0]}
    assert _pair_forces(dat, [plan("a")], 1, 2, 1.0)[0]["force"] == [0.0, 0.0, 2000.0]
    assert _pair_forces(dat, [plan("a")], 1, 3, 1.5) == [None] and _pair_forces(None, [plan("a")], 1, 1, 0.5) == [None]
    # a table without an increment number (an explicit step can print that) is found by its time
    bare = parse_dat_text("\n".join(line for line in FORCES.splitlines() if "INCREMENT" not in line))
    assert [t.increment for t in bare.tables][:1] == [None]
    assert _pair_forces(bare, [plan("a")], 1, 200, 1.0)[0]["force"][2] == 2000.0


def test_the_contact_summary_holds_the_last_and_the_largest_force():
    dat = parse_dat_text(FORCES)
    steps = []
    for k, time in enumerate((0.5, 1.0)):
        rows = _pair_forces(dat, [plan("a")], 1, k + 1, time)
        steps.append(ResultStep(index=k, kind="time", value=time, label="", node_fields={
            "contact_pressure": np.array([np.nan, 5.0 - k]), "contact_slip_1": np.array([np.nan, 3.0]), "contact_slip_2": np.array([np.nan, -4.0]),
            "contact_shear_1": np.array([np.nan, 0.0]), "contact_shear_2": np.array([np.nan, 0.0])}))
        steps[-1].meta["contact"] = {"pair_force": [r["force"] for r in rows], "pairs": rows}
    event = make_study("quasi_static", BOTH, transient={"duration": 1.0})
    out = _contact_summary(event, steps, [plan("a")])
    json.dumps(out, allow_nan=False)
    (row,) = out["contact"]["pairs"]
    assert row["name"] == "contacts[0] (frictional)" and row["force"] == [0.0, 0.0, 2000.0]
    assert row["peak_force_vector"] == [1.0, 2.0, 3000.0] and row["peak_time"] == 0.5
    assert (out["contact"]["max_pressure"], out["contact"]["max_slip"], out["contact"]["max_shear"]) == (5.0, 5.0, 0.0)
    assert out["contact_history"] == {"time": [0.5, 1.0], "pair_force": [[[1.0, 2.0, 3000.0]], [[0.0, 0.0, 2000.0]]]}
    # the load factor of a static study is no time: no history, and the peak says what it counts in
    static = _contact_summary(make_study("nonlinear_static", BOTH), steps, [plan("a")])
    assert "contact_history" not in static and static["contact"]["pairs"][0]["peak_load_factor"] == 0.5
    # totals that were not printed are said to be missing, not zero
    for step in steps:
        step.meta["contact"] = {"pair_force": [None], "pairs": [None]}
    (row,) = _contact_summary(event, steps, [plan("a")])["contact"]["pairs"]
    assert "force" not in row and "surface_to_surface" in row["why_no_force"]


def summary_steps(*rows):
    """One stored result per row, a row being what ``ResultStep.meta["contact"]["pairs"]`` holds for the only pair."""
    return [ResultStep(index=k, kind="time", value=0.5 * (k + 1), label="", node_fields={"contact_pressure": np.array([1.0])},
                       meta={"contact": {"pair_force": [None if row is None else row["force"]], "pairs": [row], "open": []}})
            for k, row in enumerate(rows)]


def test_the_force_at_the_end_is_that_of_the_last_result_not_of_the_last_print():
    """Before, a contact that opened again reported the force of its last moment of contact as the force at the end."""
    event = make_study("quasi_static", BOTH, transient={"duration": 1.0})
    pressed = {"force": [0.0, 0.0, -5.0], "moment": [0.0, 0.0, 0.0], "area": 0.01, "normal_force": 5.0, "shear_force": 0.0}
    apart = {"force": [0.0, 0.0, 0.0], "moment": [0.0, 0.0, 0.0], "area": 0.0, "normal_force": 0.0, "shear_force": 0.0}
    out = _contact_summary(event, summary_steps(pressed, apart), [plan("a")])
    (row,) = out["contact"]["pairs"]
    assert (row["force"], row["normal_force"], row["area"]) == ([0.0, 0.0, 0.0], 0.0, 0.0)
    assert (row["peak_force"], row["peak_time"]) == (5.0, 0.5) and "why_no_force" not in row
    assert out["contact_history"]["pair_force"] == [[[0.0, 0.0, -5.0]], [[0.0, 0.0, 0.0]]]
    # totals that are missing at the last result: the force there is not known, and an earlier one does not stand in for it
    steps = summary_steps(pressed, None)
    out = _contact_summary(event, steps, [plan("a")])
    (row,) = out["contact"]["pairs"]
    assert not {"force", "moment", "area", "normal_force", "shear_force"} & set(row) and "at the last result" in row["why_no_force"]
    assert (row["peak_force"], row["peak_time"]) == (5.0, 0.5) and "contact_history" not in out
    assert _contact_notes(event, steps, [plan("a")]) == [
        "the summary has no contact_history: CalculiX printed no force totals for contacts[0] at 1 of 2 results"]


def test_a_pair_is_open_only_where_its_pressure_is_zero_on_the_whole_dependent_side():
    mesh = two_blocks()
    spec = make_study("nonlinear_static", BOTH, contacts=[touching()])
    pairs, surface = contact_pairs(plan_contacts(spec, mesh, BOTH)), mesh.face_nodes(UPPER_BOTTOM)
    pressure = np.full(mesh.n_nodes, np.nan)
    pressure[surface] = 0.0
    assert _open_pairs([None], spec, mesh, pairs, pressure) == [0]
    assert _open_pairs([{"force": [0.0, 0.0, 1.0]}], spec, mesh, pairs, pressure) == []  # totals that were printed stand
    assert _open_pairs([None], spec, mesh, pairs, None) == []
    nodal = spec.model_copy(update={"solver": spec.solver.model_copy(update={"extra": {"ccx_contact_type": "node_to_surface"}})})
    assert _open_pairs([None], nodal, mesh, pairs, pressure) == []  # that type never has totals
    pressure[surface[0]] = 1.0
    assert _open_pairs([None], spec, mesh, pairs, pressure) == []


def test_the_dependent_nodes_are_those_of_the_dependent_side():
    mesh = two_blocks()
    for swap, side in ((False, "b"), (True, "a")):
        spec = make_study("nonlinear_static", BOTH, contacts=[touching(swap=swap)])
        plans = plan_contacts(spec, mesh, BOTH)
        assert [p.dependent for p in contact_pairs(plans)] == [side]
        assert np.flatnonzero(dependent_nodes(spec, mesh, plans)).tolist() == sorted(mesh.face_nodes(UPPER_BOTTOM).tolist())
    tied = make_study("nonlinear_static", BOTH, contacts=[touching("bonded")])
    assert contact_pairs(plan_contacts(tied, mesh, BOTH)) == [] and not dependent_nodes(tied, mesh, plan_contacts(tied, mesh, BOTH)).any()


# ------------------------------------------------------------------------------- contact runs of CalculiX
@pytest.mark.ccx
@pytest.mark.parametrize("swap", [False, True], ids=["side_b_dependent", "side_a_dependent"])
def test_a_pressed_contact_returns_its_pressure_and_its_force(swap, workspace):
    """A uniform pressure p goes through the interface: contact pressure p, force p A, overlap p over the contact stiffness."""
    mesh = two_blocks()
    spec = make_study("nonlinear_static", BOTH, nonlinear=SMALL, supports=[SLIDING], contacts=[touching(swap=swap)],
                      loads=[PressureLoad(faces=faces(TOP), magnitude=PRESSURE)])
    result = run(f"contact_fields_{int(swap)}", spec, mesh)
    step, surface = result.steps[-1], mesh.face_nodes(UPPER_BOTTOM)
    away = np.setdiff1d(np.arange(mesh.n_nodes), surface)
    stiffness = result.provenance.contact_methods[0]["normal_stiffness"]
    for name in CONTACT_FIELDS.values():
        assert np.isnan(step.node_fields[name][away]).all() and np.isfinite(step.node_fields[name][surface]).all(), name
        assert step.meta["sources"][name] == "frd"
    assert step.node_fields["contact_pressure"][surface] == pytest.approx(PRESSURE, rel=1e-3)
    assert step.node_fields["contact_opening"][surface] == pytest.approx(-PRESSURE / stiffness, rel=1e-3)

    contact = result.summary["contact"]
    (row,) = contact["pairs"]
    up = 1.0 if swap else -1.0  # side a is the upper block when swapped, and the lower one pushes it up
    assert row["dependent"] == ("a" if swap else "b") and row["name"] == "contacts[0] (frictionless)"
    assert row["force"] == pytest.approx([0.0, 0.0, up * PRESSURE * AREA], rel=1e-4, abs=1e-4 * PRESSURE * AREA)
    assert row["normal_force"] == pytest.approx(PRESSURE * AREA, rel=1e-4) and row["area"] == pytest.approx(AREA, rel=1e-3)
    assert contact["max_pressure"] == pytest.approx(PRESSURE, rel=1e-3)
    assert step.meta["contact"]["pair_force"] == [row["force"]]
    # the force between the bodies is the one the floor carries
    assert abs(row["force"][2]) == pytest.approx(result.summary["reaction_total"][2], rel=1e-4)

    said = result.provenance.ccx_fields
    assert said["contact_pressure"]["unit"] == "Pa" and "No value (NaN) away from" in said["contact_pressure"]["description"]
    assert any("every other node has no value (NaN)" in note for note in result.provenance.notes)
    back = load_result(workspace, save_result(workspace, result, mesh, result_id=f"res_contact_{int(swap)}", dtype="float64"))
    for name in CONTACT_FIELDS.values():
        np.testing.assert_array_equal(back.steps[-1].node_fields[name], step.node_fields[name])  # the store keeps "no value"
    assert back.summary == result.summary


@pytest.mark.ccx
def test_a_sliding_contact_returns_slip_and_friction_stress():
    """The upper block is pressed down and pushed 20 um sideways over the held lower one: friction stress mu p, force mu N."""
    mesh, mu, push = two_blocks(), 0.3, 2.0e-5
    spec = make_study("quasi_static", BOTH, nonlinear=SMALL, transient={"duration": 1.0, "output_interval": 0.5},
                      supports=[Fixed(faces=faces(BOTTOM)), Displacement(faces=faces(7), ux=push)],
                      loads=[PressureLoad(faces=faces(TOP), magnitude=PRESSURE)], contacts=[touching("frictional", mu)])
    result = run("contact_fields_slide", spec, mesh)
    normal = PRESSURE * AREA
    (row,) = result.summary["contact"]["pairs"]
    print(f"[measured] sliding: force {row['force']} N, slip {result.summary['contact']['max_slip']:.3e} m, shear {result.summary['contact']['max_shear']:.4e} Pa")
    assert row["force"][0] == pytest.approx(mu * normal, rel=5e-3)  # the lower block (side a) is dragged along
    assert row["force"][2] == pytest.approx(-normal, rel=5e-3) and row["shear_force"] == pytest.approx(mu * normal, rel=5e-3)
    last, surface = result.steps[-1].node_fields, mesh.face_nodes(UPPER_BOTTOM)
    shear = np.hypot(last["contact_shear_1"], last["contact_shear_2"])[surface]
    slip = np.hypot(last["contact_slip_1"], last["contact_slip_2"])[surface]
    # the push tilts the pressure towards the edges, and the friction stress follows it at every node (Coulomb)
    ratio = shear / last["contact_pressure"][surface]
    print(f"[measured] friction stress over pressure at the nodes: {ratio.min():.4f} to {ratio.max():.4f}")
    assert ratio == pytest.approx(mu, rel=0.02)
    assert 0.0 < slip.max() <= push * 1.01 and result.summary["contact"]["max_slip"] >= slip.max()
    history = result.summary["contact_history"]
    assert history["time"] == [s.value for s in result.steps] and history["pair_force"][-1] == [row["force"]]
    assert np.shape(history["pair_force"]) == (len(result.steps), 1, 3)


@pytest.mark.ccx
def test_an_open_contact_has_no_pressure_and_an_unknown_opening():
    """1 um apart and pushed by 3 um: open at first, where CalculiX writes zeros for the opening too."""
    mesh = two_blocks(gap=1.0e-6)
    spec = make_study("nonlinear_static", BOTH, nonlinear={**SMALL, "initial_increment": 0.1}, contacts=[touching()],
                      supports=[SLIDING, Displacement(faces=faces(TOP), uz=-3.0e-6)])
    result = run("contact_fields_gap", spec, mesh)
    first, last, surface = result.steps[0], result.steps[-1], mesh.face_nodes(UPPER_BOTTOM)
    assert (first.node_fields["contact_pressure"][surface] == 0.0).all() and np.isnan(first.node_fields["contact_opening"]).all()
    # CalculiX prints no force totals while the contact is open: nothing touches, so the force is zero and known
    assert first.meta["contact"]["pair_force"] == [[0.0, 0.0, 0.0]] and first.meta["contact"]["open"] == [0]
    assert last.meta["contact"]["open"] == [] and last.meta["contact"]["pair_force"][0][2] < 0.0
    assert (last.node_fields["contact_pressure"][surface] > 0.0).all() and np.isfinite(last.node_fields["contact_opening"][surface]).all()


@pytest.mark.ccx
def test_an_event_that_starts_with_a_gap_keeps_its_whole_contact_history():
    """1 um apart and pushed by 3 um over 1 s: before, the results with an open contact cost the run its history without a word.

    Closed, the two blocks and the contact are springs in a row: force = (push - gap) / (2 h / (E A) + 1 / (K A)).
    """
    mesh, gap, push = two_blocks(gap=1.0e-6), 1.0e-6, 3.0e-6
    spec = make_study("quasi_static", BOTH, nonlinear=SMALL, contacts=[touching()], transient={"duration": 1.0, "output_interval": 0.1},
                      amplitudes=[Amplitude(name="ramp", points=[(0.0, 0.0), (1.0, 1.0)])],
                      supports=[SLIDING, Displacement(faces=faces(TOP), uz=-push, amplitude="ramp")])
    result = run("contact_fields_gap_event", spec, mesh)
    history = result.summary["contact_history"]
    assert len(history["time"]) == len(result.steps) == 10 and history["time"] == [s.value for s in result.steps]
    stiffness = result.provenance.contact_methods[0]["normal_stiffness"]
    per_metre = AREA / (2 * 0.01 / E + 1.0 / stiffness)
    force = np.array(history["pair_force"])[:, 0]
    expected = [-per_metre * max(0.0, push * t - gap) for t in history["time"]]
    assert force[:3].tolist() == [[0.0, 0.0, 0.0]] * 3 and force[3, 2] < 0.0
    assert force[:, 2] == pytest.approx(expected, rel=1e-3)
    (row,) = result.summary["contact"]["pairs"]
    assert row["force"] == history["pair_force"][-1][0] and row["peak_time"] == 1.0
    assert any("recorded as zero: contacts[0] at 3 of 10 results" in note for note in result.provenance.notes)
    assert not any("no contact_history" in note for note in result.provenance.notes)


@pytest.mark.ccx
def test_a_dynamic_contact_run_does_not_fail_for_nodes_without_a_contact_value():
    """``energy_growth`` reads a number that is not finite as a run that broke down; "no value" is not that."""
    mesh = two_blocks()
    spec = make_study("dynamic", BOTH, nonlinear=SMALL, supports=[SLIDING], contacts=[touching()],
                      transient={"duration": 1.0e-4, "output_interval": 5.0e-5, "initial_increment": 1.0e-6},
                      amplitudes=[Amplitude(name="ramp", points=[(0.0, 0.0), (1.0e-4, 1.0)])],
                      loads=[PressureLoad(faces=faces(TOP), magnitude=1.0e6, amplitude="ramp")])
    result = run("contact_fields_dynamic", spec, mesh)
    assert np.isnan(result.steps[-1].node_fields["contact_pressure"]).any()
    assert check(result, "energy_growth").status == "pass" and len(result.summary["contact_history"]["time"]) == len(result.steps)
    broken = [replace(s, node_fields={**s.node_fields, "displacement": np.full((mesh.n_nodes, 3), np.nan)}) for s in result.steps]
    assert _energy_check(mesh, spec, BOTH, broken, None).status == "fail"  # a displacement that is not finite still fails


@pytest.mark.ccx
@pytest.mark.parametrize("extra", [{"ccx_contact_output": False}, {"ccx_contact_type": "node_to_surface"}], ids=["output_off", "node_to_surface"])
def test_contact_results_that_calculix_did_not_write_are_not_made_up(extra):
    mesh = two_blocks()
    spec = make_study("nonlinear_static", BOTH, nonlinear=SMALL, supports=[SLIDING], contacts=[touching()], solver={"extra": extra},
                      loads=[PressureLoad(faces=faces(TOP), magnitude=PRESSURE)])
    result = run(f"contact_fields_{next(iter(extra))}", spec, mesh)
    if "ccx_contact_output" in extra:
        assert "contact" not in result.summary and not set(result.steps[-1].node_fields) & set(CONTACT_FIELDS.values())
    else:
        assert np.nanmax(result.steps[-1].node_fields["contact_pressure"]) > 0.0
        assert "surface_to_surface" in result.summary["contact"]["pairs"][0]["why_no_force"]


# ------------------------------------------------------------------------------------- the stress error
@pytest.mark.ccx
def test_calculix_stress_error_is_a_field_and_stays_out_of_the_checks():
    """A bent bar has one, and a bar under uniform tension has none: its stress is the same in every element."""
    mesh = box_mesh((0.2, 0.02, 0.02), (8, 1, 1))
    bent = box_study("static", supports=[Fixed(faces=box_faces("x0"))], loads=[ForceLoad(faces=box_faces("x1"), vector=(0.0, 0.0, -100.0))])
    slide = [Frictionless(faces=box_faces(k)) for k in ("x0", "y0", "z0")]
    pulled = box_study("static", supports=slide, loads=[PressureLoad(faces=box_faces("x1"), magnitude=-1.0e6)])
    result, uniform = solve(bent, mesh, "stress_error_bent"), solve(pulled, mesh, "stress_error_uniform")
    error, none = (r.steps[0].node_fields["ccx_stress_error_percent"] for r in (result, uniform))
    print(f"[measured] CalculiX's stress error: bending {error.min():.1f} to {error.max():.1f} %, uniform {none.max():.1e} %")
    assert error.shape == (mesh.n_nodes,) and np.isfinite(error).all() and error.max() > 1.0
    assert none.max() < 1e-3
    said = result.provenance.ccx_fields
    assert list(said) == ["ccx_stress_error_percent"] and said["ccx_stress_error_percent"]["unit"] == "%"
    assert any(note.startswith("ccx_stress_error_percent (%): CalculiX's own estimate") for note in result.provenance.notes)
    assert not any("ccx_stress_error" in c.model_dump_json() or c.kind == "error_band" for c in result.checks)


# --------------------------------------------------------------------------------- the lower frequency bound
BAR = box_mesh((1.0, 0.05, 0.08), (8, 1, 1))
HELD = [Fixed(faces=box_faces("x0"))]


def modes(name: str, **modal):
    return solve(box_study("modal", supports=HELD, modal=modal), BAR, name)


@pytest.mark.ccx
def test_a_lower_bound_says_how_many_modes_it_cost_and_the_advice_works():
    """``*FREQUENCY`` counts its modes from 0 Hz: a bound above mode 2 leaves 4 of 6. Both ways out give all 6."""
    from fea.studies.run import run_study

    every = modes("bound_none", n_modes=8)
    f = every.summary["frequencies_hz"]
    low = 0.5 * (f[1] + f[2])
    assert not [c for c in every.checks if c.name == "modes_below_lower_bound"]
    result = modes("bound_low", n_modes=6, min_frequency=low)
    assert result.summary["frequencies_hz"] == pytest.approx(f[2:6], rel=1e-6)  # CalculiX does not go on to modes 7 and 8
    note = check(result, "modes_below_lower_bound")
    assert (note.status, note.kind, note.value, note.limit) == ("warn", "note", 4.0, 6.0)
    assert note.details["below_the_bound"] == 2 and note.details["range_complete"] is False
    assert "6 modes were asked for and 4 came back" in note.message and "Ask for 8 modes" in note.message and "'inhouse'" in note.message
    more = modes("bound_more", n_modes=8, min_frequency=low)
    assert more.summary["frequencies_hz"] == pytest.approx(f[2:8], rel=1e-6)
    spec = box_study("modal", supports=HELD, modal={"n_modes": 6, "min_frequency": low}, solver={"device": "cpu"})
    spec = spec.model_copy(update={"materials": [MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)]})
    ours = run_study(BAR, spec, {1: STEEL}, backend="inhouse", confidence=False)
    assert [step.value for step in ours.steps if step.kind == "mode"] == pytest.approx(f[2:8], rel=1e-2)


@pytest.mark.ccx
def test_a_range_that_was_searched_to_its_end_is_not_a_warning():
    f = modes("bound_all", n_modes=6).summary["frequencies_hz"]
    result = modes("bound_both", n_modes=6, min_frequency=0.5 * (f[1] + f[2]), max_frequency=0.5 * (f[4] + f[5]))
    note = check(result, "modes_below_lower_bound")
    assert note.status == "info" and note.details["range_complete"] is True and "none is missing" in note.message
    below_all = modes("bound_under_the_first", n_modes=6, min_frequency=0.5 * f[0])
    assert len(below_all.steps) == 6 and not [c for c in below_all.checks if c.name == "modes_below_lower_bound"]


@pytest.mark.ccx
def test_a_bound_above_every_computed_mode_is_named():
    """Before: "CalculiX finished but its results could not be read: the result file has no node block"."""
    f = modes("bound_count", n_modes=3).summary["frequencies_hz"]
    with pytest.raises(SolverError) as caught:
        modes("bound_above", n_modes=2, min_frequency=0.5 * (f[1] + f[2]))
    assert caught.value.code == "ccx_no_mode_in_range" and "none of the 2 lowest modes" in caught.value.message
    assert "modal.n_modes" in caught.value.hint and "'inhouse'" in caught.value.hint


def test_a_model_without_more_modes_has_a_complete_range():
    """CalculiX cut the request to the 5 modes the model has: asking for more brings nothing."""
    spec = box_study("modal", supports=HELD, modal={"n_modes": 9, "min_frequency": 100.0})
    steps = [ResultStep(index=k, kind="mode", value=100.0 * m, label="", node_fields={}, meta={"mode": m}) for k, m in enumerate((3, 4, 5))]
    (note,) = _lower_bound_check(spec, steps, 5)
    assert note.status == "info" and note.details["below_the_bound"] == 2 and note.details["computed"] == 5
