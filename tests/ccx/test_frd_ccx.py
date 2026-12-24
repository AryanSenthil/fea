"""The .frd reader and the results-contract mapping on files written by CalculiX 2.24."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from test_frd_decks import (
    BAR_SIZE,
    COND,
    CONTACT_P,
    E_MOD,
    N_BUCKLE,
    N_MODES,
    NL_INC,
    NU,
    SHEAR_STRAIN,
    SIGMA_Y,
    T_COLD,
    T_HOT,
    TENSION_P,
    binary_run,
    buckle_run,
    contact_run,
    frequency_run,
    heat_run,
    plastic_run,
    shear_displacement,
    shear_run,
    subset_run,
    tension_run,
    zoo_run,
)

from fea.ccx.dat import read_dat
from fea.ccx.frd import read_frd, summarise, to_result_steps
from fea.core.config import settings
from fea.core.errors import SolverError
from fea.core.results import STRESS_COMPONENTS
from fea.core.testing import box_mesh

pytestmark = pytest.mark.ccx

AREA = BAR_SIZE[1] * BAR_SIZE[2]
#: CalculiX extrapolates C3D10 integration-point values to the nodes with coefficients that lose about
#: 1e-5 relative (a uniform 1e7 Pa field is written as 9.99990E+06 by both builds). Nodal stress, strain and
#: flux are compared with this tolerance; the .dat integration-point values are exact to 7 digits.
NODAL_EXTRAP_RTOL = 2.0e-5
E12_RTOL = 5.0e-6  # rounding of an E12.5 field


def _one_step(run, **kw):
    frd = read_frd(run.frd)
    steps = to_result_steps(frd, run.mesh, **kw)
    return frd, steps


# ------------------------------------------------------------------------------------------- static
def test_tension_bar_displacement_stress_strain_reactions():
    run = tension_run()
    frd, steps = _one_step(run)
    assert frd.complete and not frd.warnings and frd.user["VERSION"] == "Version 2.24"
    assert len(steps) == 1 and steps[0].kind == "static" and steps[0].value == 1.0
    f = steps[0].node_fields
    x = run.mesh.nodes
    eps = TENSION_P / E_MOD
    exact = np.column_stack([eps * x[:, 0], -NU * eps * x[:, 1], -NU * eps * x[:, 2]])
    err = np.abs(f["displacement"] - exact)
    assert err.max() <= 1e-8  # m
    assert err.max() <= E12_RTOL * np.abs(exact).max()
    s = f["stress"]
    assert s.shape == (run.mesh.n_nodes, 6)
    assert np.abs(s[:, 0] / TENSION_P - 1.0).max() <= NODAL_EXTRAP_RTOL
    assert np.abs(s[:, 1:]).max() <= 1e-6 * TENSION_P
    e = f["strain"]
    assert np.abs(e[:, 0] / eps - 1.0).max() <= NODAL_EXTRAP_RTOL
    assert np.abs(e[:, 1:3] / (-NU * eps) - 1.0).max() <= NODAL_EXTRAP_RTOL
    assert np.abs(e[:, 3:]).max() <= 1e-10 * eps
    # FORC is the internal force: reaction on the support face, the applied load on the loaded face
    rf = f["reaction_force"]
    nf1 = run.mesh.face_nodes(1)
    nf2 = run.mesh.face_nodes(2)
    total = TENSION_P * AREA
    assert rf[nf1].sum(axis=0)[0] == pytest.approx(-total, rel=1e-5)
    assert rf[nf2].sum(axis=0)[0] == pytest.approx(total, rel=1e-5)
    # the .dat totals for the support set agree with the .frd values
    dat = read_dat(run.dat)
    (tot,) = dat.find("total force", set_name="NF1")
    assert tot.columns == ("fx", "fy", "fz") and tot.values.shape == (1, 3)
    assert tot.values[0, 0] == pytest.approx(-total, rel=1e-7)
    assert np.allclose(tot.values[0], rf[nf1].sum(axis=0), rtol=0, atol=1e-5 * total)
    (per_node,) = dat.find("forces", set_name="NF1")
    assert np.array_equal(np.sort(per_node.ids[:, 0]), nf1 + 1)
    assert np.allclose(per_node.values, rf[per_node.ids[:, 0] - 1], rtol=0, atol=1e-5 * total / len(nf1))
    (disp,) = dat.find("displacements", set_name="NF2")
    assert np.abs(disp.values - exact[disp.ids[:, 0] - 1]).max() <= 1e-12  # .dat has 7 digits
    (energy,) = dat.find("total internal energy")
    assert energy.values[0, 0] == pytest.approx(0.5 * TENSION_P * eps * AREA * BAR_SIZE[0], rel=1e-6)


def test_supported_dofs_keep_reactions_only_at_supports():
    run = tension_run()
    frd = read_frd(run.frd)
    mask = np.zeros((run.mesh.n_nodes, 3), bool)
    for face, comp in ((1, 0), (3, 1), (5, 2)):  # the symmetry supports of the deck
        mask[run.mesh.face_nodes(face), comp] = True
    (step,) = to_result_steps(frd, run.mesh, supported=mask)
    rf = step.node_fields["reaction_force"]
    assert (rf[~mask] == 0).all()
    total = TENSION_P * AREA
    assert rf.sum(axis=0)[0] == pytest.approx(-total, rel=1e-5)
    assert np.abs(rf.sum(axis=0)[1:]).max() <= 1e-9 * total
    # a node mask is coarser: edge nodes of the loaded face are supported in y or z but loaded in x
    nodes = mask.any(axis=1)
    (coarse,) = to_result_steps(frd, run.mesh, supported=nodes)
    assert coarse.node_fields["reaction_force"].sum(axis=0)[0] > -0.9 * total


def test_pure_shear_fixes_component_order_and_tensor_strain():
    run = shear_run()
    frd, (step,) = _one_step(run)
    f = step.node_fields
    x = run.mesh.nodes
    assert np.abs(f["displacement"] - shear_displacement(x)).max() <= E12_RTOL * np.abs(shear_displacement(x)).max()
    eps = np.array(SHEAR_STRAIN)  # tensor components xx yy zz xy yz zx, all different
    assert np.abs(f["strain"] - eps).max() <= NODAL_EXTRAP_RTOL * np.abs(eps).max()
    # engineering shear would put 2*eps in the last three slots
    assert np.abs(f["strain"][:, 3:] / eps[3:] - 1.0).max() <= 1e-4
    lam = E_MOD * NU / ((1 + NU) * (1 - 2 * NU))
    mu = E_MOD / (2 * (1 + NU))
    sig = 2 * mu * eps
    sig[:3] += lam * eps[:3].sum()
    assert np.abs(f["stress"] - sig).max() <= NODAL_EXTRAP_RTOL * np.abs(sig).max()
    (stress_block,) = frd.find("STRESS")
    assert stress_block.components == ("SXX", "SYY", "SZZ", "SXY", "SYZ", "SZX")
    assert tuple(c[1:].lower() for c in stress_block.components) == STRESS_COMPONENTS


def test_reaction_block_with_missing_nodes():
    run = subset_run()
    frd, (step,) = _one_step(run)
    (forc,) = frd.find("FORC")
    nf1 = run.mesh.face_nodes(1)
    assert forc.n_nodes == len(nf1) < run.mesh.n_nodes
    assert np.array_equal(np.sort(forc.node_ids), nf1 + 1)
    rf = step.node_fields["reaction_force"]
    assert (np.delete(rf, nf1, axis=0) == 0).all()
    assert rf.sum(axis=0)[0] == pytest.approx(-TENSION_P * AREA, rel=1e-5)
    assert np.isfinite(step.node_fields["displacement"]).all()


def test_binary_frd_matches_ascii():
    run = binary_run()
    frd, (step,) = _one_step(run)
    assert frd.binary and frd.complete
    # coordinates are float64; the deck carries 13 significant digits
    assert np.abs(frd.coords - run.mesh.nodes[frd.node_ids - 1]).max() <= 1e-13
    assert frd.elements[0].nodes.shape == (run.mesh.n_tets, 10)
    assert np.array_equal(frd.elements[0].nodes - 1, run.mesh.tets)
    ascii_frd, (ascii_step,) = _one_step(tension_run())
    for name in ("displacement", "stress", "strain", "reaction_force"):
        a, b = step.node_fields[name], ascii_step.node_fields[name]
        assert np.abs(a - b).max() <= 1e-5 * np.abs(b).max(), name


def test_both_builds_write_the_same_file():
    if not settings().ccx_conda.is_file():
        pytest.skip("conda-forge CalculiX is not installed")
    a = read_frd(tension_run().frd)
    b = read_frd(tension_run("conda").frd)
    assert [x.name for x in a.blocks] == [x.name for x in b.blocks]
    for x, y in zip(a.blocks, b.blocks, strict=True):
        assert x.components == y.components
        if x.name == "ERROR":  # the error estimate is round-off for this exact field (about 1e-13 %)
            continue
        scale = np.abs(x.values).max()
        assert np.abs(x.values - y.values).max() <= 1e-5 * scale + 1e-30, x.name


def test_element_connectivity_matches_the_deck():
    run = tension_run()
    frd = read_frd(run.frd)
    (els,) = frd.elements
    assert els.frd_type == 6  # te10
    assert np.array_equal(els.ids, np.arange(1, run.mesh.n_tets + 1))
    assert np.array_equal(els.nodes - 1, run.mesh.tets)  # C3D10 order is written unchanged


def test_wrong_mesh_raises():
    frd = read_frd(tension_run().frd)
    with pytest.raises(SolverError) as err:
        to_result_steps(frd, box_mesh(BAR_SIZE, (5, 2, 2)))
    assert err.value.code == "frd_mesh_mismatch"
    with pytest.raises(SolverError) as err:
        to_result_steps(frd, tension_run().mesh, kind="mode")
    assert err.value.code == "frd_no_modes"


# ------------------------------------------------------------------------------------------- eigen
def test_frequency_steps_match_dat():
    run = frequency_run()
    frd, steps = _one_step(run, kind="mode")
    assert [s.kind for s in steps] == ["mode"] * N_MODES
    dat = read_dat(run.dat)
    (modes,) = dat.modes
    freq = np.array([s.value for s in steps])
    assert np.allclose(freq, modes.frequency, rtol=1e-6, atol=0)
    assert np.allclose(modes.omega, 2 * math.pi * modes.frequency, rtol=1e-6)
    assert np.allclose(modes.eigenvalue, modes.omega**2, rtol=1e-6)
    assert [b.mode for b in frd.find("DISP")] == list(range(1, N_MODES + 1))
    for s in steps:
        u = s.node_fields["displacement"]
        assert u.shape == (run.mesh.n_nodes, 3) and np.isfinite(u).all() and np.abs(u).max() > 0
        assert "stress" in s.node_fields
        assert np.abs(u[run.mesh.face_nodes(1)]).max() == 0.0  # clamped face
    assert modes.participation.shape == (N_MODES, 6)
    assert modes.effective_mass.shape == (N_MODES, 6)
    assert np.allclose(modes.effective_mass.sum(axis=0), modes.effective_mass_sum, rtol=1e-5)
    assert (modes.effective_mass_sum <= modes.total_effective_mass * (1 + 1e-6)).all()
    assert np.allclose(modes.mass_fraction, modes.effective_mass_sum / modes.total_effective_mass, rtol=1e-5)
    # effective modal mass is the square of the participation factor for mass-normalised modes
    assert np.allclose(modes.effective_mass, modes.participation**2, rtol=1e-5, atol=1e-12)
    # first bending pair against Euler-Bernoulli for a clamped-free bar: f = 1.8751^2/(2 pi L^2) sqrt(EI/(rho A))
    rho, h, length = 7800.0, BAR_SIZE[1], BAR_SIZE[0]
    f1 = 1.8751041**2 / (2 * math.pi * length**2) * math.sqrt(E_MOD * h**4 / 12 / (rho * h * h))
    assert freq[0] == pytest.approx(f1, rel=0.02)


def test_buckling_factors_match_dat():
    run = buckle_run()
    frd, steps = _one_step(run, kind="buckling_mode")
    assert [s.kind for s in steps] == ["static"] + ["buckling_mode"] * N_BUCKLE
    (buck,) = read_dat(run.dat).buckling
    assert buck.mode.tolist() == list(range(1, N_BUCKLE + 1))
    assert np.allclose([s.value for s in steps[1:]], buck.factor, rtol=1e-6)
    # Euler, clamped-free: P_cr = pi^2 E I / (4 L^2); applied force 1e6 Pa * area
    i_area = BAR_SIZE[1] ** 4 / 12.0
    p_cr = math.pi**2 * E_MOD * i_area / (4 * BAR_SIZE[0] ** 2)
    assert buck.factor[0] == pytest.approx(p_cr / (1.0e6 * AREA), rel=0.02)
    base = steps[0].node_fields["displacement"]
    tip = run.mesh.face_nodes(2)
    assert np.median(base[tip, 0]) == pytest.approx(-1.0e6 / E_MOD * BAR_SIZE[0], rel=0.05)


# ------------------------------------------------------------------------------------------- thermal
def test_heat_transfer_temperature_and_flux():
    run = heat_run()
    frd, (step,) = _one_step(run)
    assert step.kind == "thermal"
    x = run.mesh.nodes[:, 0]
    t_exact = T_COLD + (T_HOT - T_COLD) * x / BAR_SIZE[0]
    t = step.node_fields["temperature"]
    assert t.shape == (run.mesh.n_nodes,)
    assert np.abs(t - t_exact).max() <= E12_RTOL * T_HOT
    q = step.node_fields["heat_flux"]
    qx = -COND * (T_HOT - T_COLD) / BAR_SIZE[0]
    assert np.abs(q[:, 0] / qx - 1.0).max() <= NODAL_EXTRAP_RTOL
    assert np.abs(q[:, 1:]).max() <= 1e-6 * abs(qx)
    (rfl,) = frd.find("RFL")
    nf1 = run.mesh.face_nodes(1)
    rfl_sum = frd.aligned(rfl)[np.searchsorted(frd.node_ids, nf1 + 1), 0].sum()
    (tot,) = read_dat(run.dat).find("total heat generation", set_name="NF1")
    assert tot.values[0, 0] == pytest.approx(qx * AREA, rel=1e-6)  # heat leaves at the cold face
    assert rfl_sum == pytest.approx(tot.values[0, 0], rel=1e-5)


# ------------------------------------------------------------------------------------------- nonlinear
def test_plastic_increments_become_steps():
    run = plastic_run()
    frd, steps = _one_step(run)
    times = [NL_INC * (k + 1) for k in range(4)]
    assert [s.kind for s in steps] == ["increment"] * 4
    assert [s.value for s in steps] == times
    hardening = SIGMA_Y / 0.1  # from the *PLASTIC table (sigma_y at 0, 2 sigma_y at 0.1)
    dat = read_dat(run.dat)
    totals = dat.find("total force", set_name="NF1")
    assert [t.increment for t in totals] == [1, 2, 3, 4] and [t.time for t in totals] == times
    for s, tot in zip(steps, totals, strict=True):
        sigma = 1.5 * SIGMA_Y * s.value
        f = s.node_fields
        assert np.abs(f["stress"][:, 0] / sigma - 1.0).max() <= NODAL_EXTRAP_RTOL
        peeq = max(0.0, (sigma - SIGMA_Y) / hardening)
        assert np.abs(f["plastic_strain"] - peeq).max() <= NODAL_EXTRAP_RTOL * max(peeq, 1e-3)
        rf_sum = f["reaction_force"][run.mesh.face_nodes(1)].sum(axis=0)
        assert tot.values[0, 0] == pytest.approx(-sigma * AREA, rel=1e-6)
        assert rf_sum[0] == pytest.approx(tot.values[0, 0], rel=1e-5)
    energies = dat.find("total internal energy")
    assert len(energies) == 4 and energies[0].values[0, 0] == pytest.approx(
        0.5 * (0.375 * SIGMA_Y) ** 2 / E_MOD * AREA * BAR_SIZE[0], rel=1e-5)


# ------------------------------------------------------------------------------------------- other blocks
def test_every_block_name_is_read():
    frd = read_frd(zoo_run().frd)
    s = summarise(frd)
    assert set(s["block_names"]) == {"DISP", "NDTEMP", "STRESS", "TOSTRAIN", "MESTRAIN", "FORC", "ENER", "ERROR"}
    assert not s["warnings"] and all(b["n_nonfinite"] == 0 for b in s["blocks"])
    assert json.loads(json.dumps(s))["n_nodes"] == zoo_run().mesh.n_nodes  # JSON-safe
    (step,) = to_result_steps(frd, zoo_run().mesh)
    assert np.allclose(step.node_fields["temperature"], 293.0)
    (ener,) = frd.find("ENER")
    eps = TENSION_P / E_MOD
    assert np.abs(ener.values[:, 0] / (0.5 * TENSION_P * eps) - 1.0).max() <= 1e-4


def test_contact_blocks():
    run = contact_run()
    frd, steps = _one_step(run)
    assert [s.kind for s in steps] == ["increment", "increment"]
    (contact,) = frd.find("CONTACT", increment=2)
    assert contact.components == ("COPEN", "CSLIP1", "CSLIP2", "CPRESS", "CSHEAR1", "CSHEAR2")
    press = contact.values[:, 3]
    assert np.abs(press[press != 0] / CONTACT_P - 1.0).max() <= 1e-5
    # CELS rows are per contact element and repeat node ids; they still parse
    (cels,) = frd.find("CELS", increment=2)
    assert cels.n_nodes > len(np.unique(cels.node_ids))
    dat = read_dat(run.dat)
    cstr = dat.find("contact stress", step=1)[-1]
    assert cstr.id_columns == ("slave element", "face") and cstr.columns == ("press", "tang1", "tang2")
    assert np.abs(cstr.column("press") / CONTACT_P - 1.0).max() <= 1e-5
