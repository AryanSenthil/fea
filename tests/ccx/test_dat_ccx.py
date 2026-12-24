"""The .dat reader on files written by CalculiX 2.24, and integration-point stress in the contract layout."""

from __future__ import annotations

import numpy as np
import pytest
from test_frd_decks import (
    BAR_SIZE,
    BEND_KAPPA,
    E_MOD,
    NU,
    SHEAR_STRAIN,
    TENSION_P,
    bending_run,
    buckle_run,
    contact_run,
    frequency_run,
    heat_run,
    shear_run,
    tension_run,
)

from fea.ccx.dat import CCX_C3D10_IP_ORDER, ip_stress, read_ccx_json, read_dat
from fea.ccx.frd import read_frd, to_result_steps
from fea.core.results import von_mises
from fea.fem.shape import tet10_shape, tet_rule

pytestmark = pytest.mark.ccx
DAT_RTOL = 1e-6  # .dat values carry 7 significant digits


def _physical_points(mesh) -> np.ndarray:
    """(n_tets, 4, 3) physical coordinates of the tet_rule(4) points."""
    pts, _ = tet_rule(4)
    n = tet10_shape(pts)  # (4, 10)
    return np.einsum("qa,eak->eqk", n, mesh.nodes[mesh.tets])


def test_integration_point_order_matches_tet_rule():
    run = bending_run()
    dat = read_dat(run.dat)
    (coords,) = dat.find("global coordinates")
    assert coords.id_columns == ("elem", "integ.pnt.") and coords.columns == ("x", "y", "z")
    assert coords.values.shape == (run.mesh.n_tets * 4, 3)
    ours = _physical_points(run.mesh)
    elem, point = coords.ids[:, 0] - 1, coords.ids[:, 1] - 1
    mapped = ours[elem, np.asarray(CCX_C3D10_IP_ORDER)[point]]
    assert np.abs(mapped - coords.values).max() <= 1e-7  # m: printed with 7 digits, bar length 1 m


def test_ip_stress_from_pure_bending():
    run = bending_run()
    dat = read_dat(run.dat)
    (s,) = dat.find("stresses")
    sip = ip_stress(s, run.mesh)
    assert sip.shape == (run.mesh.n_tets, 4, 6) and np.isfinite(sip).all()
    y = _physical_points(run.mesh)[..., 1]
    exact = -E_MOD * BEND_KAPPA * y  # linear in y, so each point has its own value
    scale = np.abs(exact).max()
    assert np.abs(sip[..., 0] - exact).max() <= 2 * DAT_RTOL * scale
    assert np.abs(sip[..., 1:]).max() <= 1e-5 * scale
    # the nodal values in the .frd come from the same field
    (step,) = to_result_steps(read_frd(run.frd), run.mesh)
    node_exact = -E_MOD * BEND_KAPPA * run.mesh.nodes[:, 1]
    assert np.abs(step.node_fields["stress"][:, 0] - node_exact).max() <= 2e-5 * scale


def test_ip_stress_component_order_from_shear():
    run = shear_run()
    (s,) = read_dat(run.dat).find("stresses")
    sip = ip_stress(s, run.mesh)
    eps = np.array(SHEAR_STRAIN)
    lam = E_MOD * NU / ((1 + NU) * (1 - 2 * NU))
    mu = E_MOD / (2 * (1 + NU))
    sig = 2 * mu * eps
    sig[:3] += lam * eps[:3].sum()
    assert np.abs(sip - sig).max() <= DAT_RTOL * np.abs(sig).max()
    assert np.allclose(von_mises(sip), von_mises(sig), rtol=1e-6)


def test_heat_dat_tables():
    run = heat_run()
    dat = read_dat(run.dat)
    (per_node,) = dat.find("heat generation", set_name="NF1")
    (tot,) = dat.find("total heat generation", set_name="NF1")
    assert per_node.values.sum() == pytest.approx(tot.values[0, 0], rel=1e-6)
    assert not dat.warnings


def test_contact_dat_tables():
    dat = read_dat(contact_run().dat)
    assert {t.name for t in dat.tables} == {"contact stress", "relative contact displacement"}
    for t in dat.tables:
        assert t.id_columns == ("slave element", "face") and t.values.shape[1] == 3
    assert [t.increment for t in dat.find("contact stress")] == [1, 2]
    assert not dat.warnings


# ------------------------------------------------------------------------------------------- MultiSolver JSON
def test_json_totals_have_more_digits():
    run = tension_run()
    js = read_ccx_json(run.json)
    assert js.meta["success"] and js.meta["solver"] == "MUMPS"
    (tot,) = js.find("total force", set_name="NF1")
    (tot_dat,) = read_dat(run.dat).find("total force", set_name="NF1")
    assert tot.values[0, 0] == pytest.approx(-TENSION_P * BAR_SIZE[1] * BAR_SIZE[2], rel=1e-10)
    assert np.allclose(tot.values, tot_dat.values, rtol=1e-6, atol=1e-6)
    (per_node,) = js.find("forces", set_name="NF1")
    assert per_node.ids.shape == (25, 1) and per_node.columns == ("fx", "fy", "fz")


def test_json_modes_and_buckling():
    run = frequency_run()
    (jm,) = read_ccx_json(run.json).modes
    (dm,) = read_dat(run.dat).modes
    assert np.allclose(jm.frequency, dm.frequency, rtol=1e-6)
    hz = [s.value for s in to_result_steps(read_frd(run.frd), run.mesh)]
    assert np.allclose(jm.frequency, hz, rtol=1e-9)  # the .frd header carries 10 digits
    assert np.allclose(jm.total_effective_mass, dm.total_effective_mass, rtol=1e-6)
    (jb,) = read_ccx_json(buckle_run().json).buckling
    (db,) = read_dat(buckle_run().dat).buckling
    assert np.allclose(jb.factor, db.factor, rtol=1e-6)


def test_json_element_stress_is_point_one_in_dat_order():
    run = shear_run()  # six different stress components: fixes the column order
    (js,) = read_ccx_json(run.json).find("stresses")
    (ds,) = read_dat(run.dat).find("stresses")
    assert js.columns == ("sxx", "syy", "szz", "sxy", "sxz", "syz")  # relabelled: the file says sxy syz szx
    assert np.allclose(js.values, ds.values[ds.ids[:, 1] == 1], rtol=1e-6, atol=1e-6 * np.abs(ds.values).max())
    run = bending_run()  # stress varies inside each element: fixes which point the JSON holds
    (js,) = read_ccx_json(run.json).find("stresses")
    (ds,) = read_dat(run.dat).find("stresses")
    scale = np.abs(ds.values).max()
    assert np.allclose(js.values, ds.values[ds.ids[:, 1] == 1], rtol=0, atol=1e-6 * scale)
    assert not np.allclose(js.values, ds.values[ds.ids[:, 1] == 4], rtol=0, atol=1e-6 * scale)
    sip = ip_stress(js, run.mesh)
    assert np.isfinite(sip[:, 0]).all() and np.isnan(sip[:, 1:]).all()
