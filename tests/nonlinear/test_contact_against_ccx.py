"""The ball on the flat block (coarse mesh) against CalculiX, with the same contact stiffness and the same following side in both.

With one stiffness the two codes solve the same problem; they place their contact points differently, and CalculiX stops at a looser force
tolerance. Only the last step is compared: the first two increments of CalculiX on this case are not solutions (the ball moves almost
1 mm at a twentieth of the load), so the largest pressure over its run means nothing. Takes about three minutes.
"""

from __future__ import annotations

import hertz_cases as hz
import numpy as np
import pytest

from fea.nonlinear.study import run_nonlinear_study

pytestmark = [pytest.mark.ccx, pytest.mark.slow]

#: Stress over Hertz' peak pressure, and displacement over the largest, in the inner 0.8 of the contact radius (the design's gates).
STRESS_TOL, MOVED_TOL = 5.0e-3, 5.0e-3
STIFFNESS = 1.05e16  # Pa/m, 50 E / m: what CalculiX takes on this case by itself


def test_the_coarse_mesh_against_calculix(tmp_path):
    from fea.ccx.solve import run_ccx_study

    case = hz.hertz("coarse", tmp_path)
    mine = run_nonlinear_study(case.mesh, hz.in_house(case.study, nl_contact_stiffness=STIFFNESS), case.materials)
    solver = case.study.solver.model_copy(update={"extra": {**case.study.solver.extra, "ccx_contact_normal_stiffness": STIFFNESS}})
    theirs = run_ccx_study(case.mesh, case.study.model_copy(update={"solver": solver}), case.materials, workdir=tmp_path / "ccx",
                           jobname="hertz", timeout=850.0, keep_files=False)
    row, = mine.summary["contact"]["pairs"]
    other, = theirs.summary["contact"]["pairs"]
    assert row["stiffness"] == STIFFNESS and row["following"] == other["dependent"]

    a, b = mine.steps[-1].node_fields, theirs.steps[-1].node_fields
    assert mine.steps[-1].value == pytest.approx(1.0) and theirs.steps[-1].value == pytest.approx(1.0)
    nodes = case.mesh.nodes
    near = np.linalg.norm(nodes[:, :2], axis=1) < 0.8 * hz.A
    off = {}
    for body, face in (("ball", "ball_surface"), ("block", "block_top")):
        on = case.mesh.face_nodes(case.face[face])
        on = on[near[on] & (np.abs(nodes[on, 2]) < 0.1 * hz.A)]
        assert on.size > 20
        off[body] = float(np.abs(a["stress"][on, 2] - b["stress"][on, 2]).max() / hz.P0)
    moved = float(np.linalg.norm(a["displacement"] - b["displacement"], axis=1).max() / np.linalg.norm(b["displacement"], axis=1).max())
    print(f"\nagainst CalculiX: stress {({k: f'{100 * v:.3f} %' for k, v in off.items()})} of p0, displacement {100 * moved:.3f} % of the largest")
    assert max(off.values()) <= STRESS_TOL
    assert moved <= MOVED_TOL
