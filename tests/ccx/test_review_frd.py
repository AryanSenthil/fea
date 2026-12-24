"""Defects of the .frd reader found in review, and the reactions of loaded supports against the in-house solver."""

from __future__ import annotations

import numpy as np
import pytest
from test_frd_decks import BAR_SIZE, buckle_run, model_deck, run_ccx
from test_frd_parse import HEAD, binary_file, node_block, result_block, small_file
from test_model_helpers import need_build, run_dir

from fea.ccx import _reactions as rx
from fea.ccx.bc import initial_temperature_cards, thermal_cards
from fea.ccx.dat import read_dat
from fea.ccx.frd import parse_frd_bytes, read_frd, to_result_steps
from fea.ccx.model import write_deck
from fea.ccx.runner import run_ccx as run_deck
from fea.core.errors import SolverError
from fea.core.materials import Material
from fea.core.study import (
    Convection,
    FixedTemperature,
    HeatFluxLoad,
    InternalHeat,
    MaterialAssignment,
    Radiation,
    StudySpec,
)
from fea.core.testing import box_mesh

U3 = [b"D1", b"D2", b"D3"]
F3 = [b"F1", b"F2", b"F3"]
S6 = [b"SXX", b"SYY", b"SZZ", b"SXY", b"SYZ", b"SZX"]
FRD = 1e-5  # relative precision of a number in an ASCII .frd file


def cube():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    ids = np.arange(1, mesh.n_nodes + 1)
    return mesh, ids, HEAD + node_block(ids, mesh.nodes)


# ------------------------------------------------------------------ binary blocks
@pytest.mark.parametrize("first", [13869, 13613])
def test_binary_node_ids_that_spell_a_record_key(first):
    """13869 is ``2D 36 00 00`` in the file: the characters ``-6``. 13613 is ``-5``."""
    ids = np.array([first, 5, 6, 7])
    vals = np.arange(12.0).reshape(4, 3)
    frd = parse_frd_bytes(binary_file(ids, np.zeros((4, 3)), vals, coord_fmt=3, val_fmt=2))
    assert frd.blocks[0].node_ids.tolist() == ids.tolist() and np.array_equal(frd.blocks[0].values, vals)


# ------------------------------------------------------------------ numbers
def test_glued_three_digit_exponents():
    """``%12.5E`` writes 1e-100 with 12 characters and no blank, so it touches the field before it."""
    lines = [b" -1         1-1.00000E-1002.50000E-100 3.00000E+00", b" -1         2 1.00000E+00-2.00000-120 3.00000E+00"]
    data = HEAD + node_block([1, 2], np.zeros((2, 3))) + result_block(b"DISP", U3, [1, 2], None, lines=lines) + b" 9999\n"
    assert parse_frd_bytes(data).blocks[0].values.tolist() == [[-1e-100, 2.5e-100, 3.0], [1.0, -2e-120, 3.0]]


# ------------------------------------------------------------------ files that were cut off
@pytest.mark.parametrize("tail", [b" 100C", b"  100CL  101 1.00000E+00", b"    1PSTEP                        1           1           1\n  100CL  1",
                                  b"    2C", b"    3C            x"])
def test_a_record_cut_off_at_the_end_keeps_the_blocks_before_it(tail):
    data, _, u = small_file()
    cut = data.replace(b" 9999\n", tail)
    with pytest.raises(SolverError) as err:
        parse_frd_bytes(cut)
    assert err.value.code == "frd_truncated"
    frd = parse_frd_bytes(cut, strict=False)
    assert not frd.complete and len(frd.blocks) == 1 and np.array_equal(frd.blocks[0].values, u)


def test_a_bad_record_inside_the_file_is_an_error_in_both_modes():
    data, _, _ = small_file()
    bad = data.replace(b" 9999\n", b" 100C\n 9999\n")
    for strict in (True, False):
        with pytest.raises(SolverError) as err:
            parse_frd_bytes(bad, strict=strict)
        assert err.value.code == "frd_parse_error"


def test_an_empty_block_that_announces_nodes_is_not_a_zero_field():
    mesh, ids, head = cube()
    empty = result_block(b"FORC", F3, ids, None, lines=[])
    data = head + result_block(b"DISP", U3, ids, mesh.nodes) + empty + b" 9999\n"
    with pytest.raises(SolverError) as err:
        parse_frd_bytes(data)
    assert err.value.code == "frd_parse_error" and "FORC" in str(err.value)
    frd = parse_frd_bytes(data, strict=False)
    assert any("FORC" in w and "empty" in w for w in frd.warnings)
    (step,) = to_result_steps(frd, mesh, supported=np.ones(mesh.n_nodes, bool))
    assert set(step.node_fields) == {"displacement"}


# ------------------------------------------------------------------ components and blocks
def _with_indices(indices, vals):
    mesh, ids, head = cube()
    block = result_block(b"DISP", [b"C1", b"C2", b"C3"], ids, vals)
    for k, i in enumerate(indices):
        old = b" -5  %-8s%5d%5d%5d%5d" % (b"C%d" % (k + 1), 1, 2, k + 1, 0)
        assert block.count(old) == 1
        block = block.replace(old, b" -5  %-8s%5d%5d%5d%5d" % (b"D%d" % i if i else b"X", 1, 2, i, 0))
    return parse_frd_bytes(head + block + b" 9999\n"), mesh


def test_partly_named_components_keep_what_they_say():
    n = 27
    vals = np.tile([20.0, 10.0, 30.0], (n, 1))
    frd, mesh = _with_indices([2, 1, 0], vals)
    (step,) = to_result_steps(frd, mesh)
    assert step.node_fields["displacement"][0].tolist() == [10.0, 20.0, 30.0]
    frd, mesh = _with_indices([0, 0, 0], vals)  # no indices at all: the file order
    (step,) = to_result_steps(frd, mesh)
    assert step.node_fields["displacement"][0].tolist() == [20.0, 10.0, 30.0]
    for wrong in ([2, 2, 1], [2, 0, 0]):
        frd, mesh = _with_indices(wrong, vals)
        with pytest.raises(SolverError) as err:
            to_result_steps(frd, mesh)
        assert err.value.code == "frd_layout"


def test_two_blocks_of_one_field_are_merged(caplog):
    mesh, ids, head = cube()
    a, b = ids[:15], ids[10:]
    second = mesh.nodes[b - 1].copy()
    second[0] += 1.0  # node 11 is in both blocks, with another value
    data = head + result_block(b"DISP", U3, a, mesh.nodes[a - 1]) + result_block(b"DISP", U3, b, second) + b" 9999\n"
    (step,) = to_result_steps(parse_frd_bytes(data), mesh)
    expect = mesh.nodes.copy()
    expect[10] += 1.0
    np.testing.assert_allclose(step.node_fields["displacement"], expect, rtol=0, atol=1e-6)
    assert "differ at 1 node" in caplog.text


# ------------------------------------------------------------------ steps
def test_every_field_of_a_mode_is_scaled_together():
    """A mode of generalised mass 4 is halved, stress and force like the displacement."""
    mesh, ids, head = cube()
    s = np.tile([4e8, 0.0, 0.0, 0.0, 0.0, 0.0], (mesh.n_nodes, 1))
    gm = b"    1PGM                4.000000E+00\n    1PMODE                         1\n"
    data = (head + gm + result_block(b"DISP", U3, ids, mesh.nodes, ictype=2, value=80.0)
            + gm + result_block(b"STRESS", S6, ids, s, ictype=2, value=80.0, ctype=4, extra_all=False)
            + gm + result_block(b"FORC", F3, ids, mesh.nodes, ictype=2, value=80.0) + b" 9999\n")
    (step,) = to_result_steps(parse_frd_bytes(data), mesh, supported=np.ones(mesh.n_nodes, bool))
    assert step.kind == "mode"
    np.testing.assert_allclose(step.node_fields["displacement"], mesh.nodes / 2, atol=1e-6)
    np.testing.assert_allclose(step.node_fields["reaction_force"], mesh.nodes / 2, atol=1e-6)
    np.testing.assert_allclose(step.node_fields["stress"], s / 2)


@pytest.mark.ccx
def test_base_state_of_a_buckling_step_is_the_full_load():
    """Its header says 0, yet it is the static state under the whole load: value 1 is the load factor."""
    run = buckle_run()
    base = to_result_steps(read_frd(run.frd), run.mesh)[0]
    deck = (run.folder / "buckle.inp").read_text(encoding="ascii").replace("*BUCKLE\n3\n", "*STATIC\n")
    static = to_result_steps(read_frd(run_ccx("review_buckle_static", deck, run.mesh).frd), run.mesh)[0]
    assert (base.kind, base.value) == ("static", 1.0)
    u = static.node_fields["displacement"]
    np.testing.assert_allclose(base.node_fields["displacement"], u, rtol=0, atol=FRD * np.abs(u).max())


@pytest.mark.ccx
def test_reaction_of_a_support_that_is_loaded_itself(caplog):
    """Gravity on a hanging bar: part of the weight sits on the held nodes and never strains the bar."""
    from fea.core.study import Fixed
    from fea.fem.loads import gravity_vector

    mesh = box_mesh(BAR_SIZE, (4, 1, 1))
    steel = Material(name="m", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0)
    supports = rx.support_map(mesh, [Fixed(faces={"by": "id", "ids": [1]})])
    weight = gravity_vector(mesh, {1: steel}, (-9.81, 0.0, 0.0)).reshape(-1, 3)
    deck = model_deck(mesh, material="*MATERIAL, NAME=MAT1\n*ELASTIC\n2.E11,0.3\n*DENSITY\n7800.") + (
        "*BOUNDARY\nNF1,1,3\n*STEP\n*STATIC\n*DLOAD\nEALL,GRAV,9.81,-1.,0.,0.\n*NODE FILE\nU,RF\n*END STEP\n")
    frd = read_frd(run_ccx("review_weight", deck, mesh).frd)
    total = weight.sum(axis=0)[0]
    (raw,) = to_result_steps(frd, mesh)  # without a mask the field is the internal force: it sums to zero
    assert abs(raw.node_fields["reaction_force"].sum(axis=0)[0]) < 1e-3 * abs(total) and "supported=" in caplog.text
    (plain,) = to_result_steps(frd, mesh, supported=supports.mask)
    (step,) = to_result_steps(frd, mesh, supported=supports.mask, applied_force=weight)
    r = step.node_fields["reaction_force"]
    assert r.sum(axis=0)[0] == pytest.approx(-total, rel=FRD)
    assert abs(plain.node_fields["reaction_force"].sum(axis=0)[0] + total) > 0.02 * abs(total)  # the held share
    assert (r[~supports.mask] == 0.0).all()
    (again,) = to_result_steps(frd, mesh, supported=supports.mask, applied_force=lambda s: s.value * weight)
    np.testing.assert_array_equal(again.node_fields["reaction_force"], r)


# ------------------------------------------------------------------ reaction heat
HEAT_MESH = ((0.2, 0.1, 0.05), (3, 2, 1))
ALLOY = Material(name="alloy", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, conductivity=50.0, specific_heat=460.0)


def _face(i: int) -> dict:
    return {"by": "id", "ids": [i]}


def _heat_study() -> StudySpec:
    """Every kind of applied heat touches the held face through its edge nodes."""
    return StudySpec(name="h", type="thermal", materials=[MaterialAssignment(material=ALLOY)], thermal=[
        FixedTemperature(faces=_face(1), temperature=350.0), HeatFluxLoad(faces=_face(3), flux=5e3),
        InternalHeat(power=200.0), Convection(faces=_face(5), coefficient=40.0, ambient_temperature=290.0),
        Radiation(faces=_face(6), emissivity=0.8, ambient_temperature=280.0)])


def _heat_run(name: str, procedure: str):
    need_build("multisolver")
    mesh, study = box_mesh(*HEAT_MESH), _heat_study()
    cards = [thermal_cards(c, mesh) for c in study.thermal]
    text = ("".join(c.model for c in cards) + initial_temperature_cards(300.0) + f"*STEP, INC=200\n{procedure}"
            + "".join(c.step for c in cards) + "*NODE FILE\nNT,RFL\n*EL FILE\nHFL\n*NODE PRINT, NSET=NALL\nNT,RFL\n*END STEP\n")
    folder = run_dir(name)
    write_deck(folder / "job.inp", mesh, study, {1: ALLOY}, text)
    run_deck(folder, "job", threads=4)
    return mesh, study, read_frd(folder / "job.frd"), read_dat(folder / "job.dat")


@pytest.mark.ccx
def test_reaction_heat_matches_the_in_house_solver():
    """RFL minus the applied heat of the held nodes is the heat the fixed temperature puts in (steady)."""
    from fea.fem import thermal as th

    mesh, study, frd, _ = _heat_run("review_heat_steady", "*HEAT TRANSFER, STEADY STATE\n1., 1.\n")
    system = th.assemble_thermal(mesh, study, {1: ALLOY}, surface_degree=th.CCX_SURFACE_RULE_DEGREE)
    exact = th.reaction_heat(system, th.solve_steady(system))
    held = rx.fixed_temperature_nodes(mesh, study)

    def applied(step):
        return sum(rx.applied_heat(mesh, study, step.node_fields["temperature"]).values())

    (step,) = to_result_steps(frd, mesh, fixed_temperature=held, applied_heat=applied)
    q = step.node_fields["reaction_heat"]
    assert step.kind == "thermal" and q.shape == (mesh.n_nodes,)
    assert (np.delete(q, held) == 0.0).all()
    np.testing.assert_allclose(q, exact, rtol=0, atol=3 * FRD * np.abs(exact).max())
    assert q.sum() == pytest.approx(exact.sum(), rel=3 * FRD) and exact.sum() < 0.0  # it takes the heat out
    mask = np.zeros(mesh.n_nodes, bool)
    mask[held] = True
    (raw,) = to_result_steps(frd, mesh, fixed_temperature=mask)
    assert abs(raw.node_fields["reaction_heat"].sum() / exact.sum() - 1.0) > 0.05  # the heat applied at held nodes
    (none,) = to_result_steps(frd, mesh)
    assert "reaction_heat" not in none.node_fields


@pytest.mark.ccx
def test_reaction_heat_of_a_transient_needs_the_stored_heat(caplog):
    from fea.fem import thermal as th

    dt = 2.0
    mesh, study, frd, dat = _heat_run("review_heat_transient", f"*HEAT TRANSFER, DIRECT\n{dt}, 10.\n")
    held = rx.fixed_temperature_nodes(mesh, study)
    system = th.assemble_thermal(mesh, study, {1: ALLOY}, surface_degree=th.CCX_SURFACE_RULE_DEGREE)
    capacity = th.assemble_capacity(mesh, {1: ALLOY}, rule_points=4)
    T = [t.values[np.argsort(t.ids[:, 0]), 0] for t in dat.find("temperatures")]
    rates = [(b - a) / dt for a, b in zip([T[0], *T[:-1]], T, strict=True)]

    def applied(step):
        k = step.index
        return sum(rx.applied_heat(mesh, study, T[k]).values()) - rx.stored_heat(mesh, {1: ALLOY}, rates[k])

    steps = to_result_steps(frd, mesh, fixed_temperature=held, applied_heat=applied)
    assert [s.kind for s in steps] == ["time"] * 5
    for k in range(1, 5):  # the rate of the first increment needs the field before it
        exact = th.reaction_heat(system, T[k], capacity=capacity, rate=rates[k])
        q = steps[k].node_fields["reaction_heat"]
        np.testing.assert_allclose(q, exact, rtol=0, atol=1e-4 * np.abs(exact).max())
        assert rx.stored_heat(mesh, {1: ALLOY}, rates[k])[held].sum() > 0.1 * exact.sum()  # what RFL leaves out
    for given in (None, np.zeros(mesh.n_nodes)):
        plain = to_result_steps(frd, mesh, fixed_temperature=held, applied_heat=given)
        assert all("reaction_heat" not in s.node_fields for s in plain)
    assert "stored heat" in caplog.text
