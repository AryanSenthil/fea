"""A small block pressed on a large one and pushed along it, against CalculiX with the same two stiffnesses and the same following side.

The two codes place their contact points differently, and near the limit small differences grow: 0.9 of the limit is the largest push compared.
CalculiX always solves contact with large deformation, so this solver does it too here, and the forces keep their direction. Only the last step is
compared: the first increments of CalculiX can be false solutions. The shear of single nodes and the stress at the rim of the block, where it
has no limit, are not compared: the stress is judged at all nodes farther than 0.8 mm from the rim. The mesh is finer than the one of ``cc.pushed_block``
by itself, on which the soft stick stiffness at 0.9 of the limit is 1.13 % of the pressure apart 1.25 mm from the rim. Measured on this one: 0.55 %.
"""

from __future__ import annotations

import contact_cases as cc
import contact_study_cases as csc
import friction_study_cases as fsc
import numpy as np
import pytest
import tie_nl_cases as tc

pytestmark = pytest.mark.ccx

#: Displacement over the largest, and stress over the pressure away from the rim, by the stick stiffness over the contact stiffness.
TOL = {1.0: 5.0e-3, 0.01: 1.0e-2}
FORCE_TOL, PRINTED_TOL = 1.0e-6, 1.0e-4  # over the pressing force: this solver, and what CalculiX prints
STIFFNESS = 2.0e15  # Pa/m
P, MU, AREA = fsc.P, fsc.MU, fsc.SMALL_AREA


@pytest.mark.parametrize("q", [0.5, 0.9])
@pytest.mark.parametrize("ratio", list(TOL))
def test_a_pushed_block_against_calculix(tmp_path, ratio, q):
    from fea.ccx.solve import run_ccx_study

    mesh, study = cc.pushed_block((8, 8, 3), (8, 8, 3)), fsc.small_block(q, large=True)
    mine = csc.run(mesh, csc.asking(study, nl_contact_stiffness=STIFFNESS, nl_contact_stick_stiffness=ratio * STIFFNESS, nl_contact_following="b"))
    extra = {**study.solver.extra, "ccx_contact_normal_stiffness": STIFFNESS, "ccx_contact_stick_slope": ratio * STIFFNESS}
    theirs = run_ccx_study(mesh, study.model_copy(update={"solver": study.solver.model_copy(update={"extra": extra})}), tc.materials_of(study),
                           workdir=tmp_path / "ccx", jobname="friction", timeout=500.0, keep_files=False)
    row, = mine.summary["contact"]["pairs"]
    other, = theirs.summary["contact"]["pairs"]
    assert row["following"] == other["dependent"] == "b"
    assert mine.steps[-1].value == pytest.approx(1.0) and theirs.steps[-1].value == pytest.approx(1.0)

    a, b = mine.steps[-1].node_fields, theirs.steps[-1].node_fields
    x = mesh.nodes
    from_middle, between = np.maximum(np.abs(x[:, 0] - 0.01), np.abs(x[:, 1] - 0.009)), (x[:, 2] > 0.006) & (x[:, 2] < 0.0149)
    inside = between & (from_middle < 0.0042)  # the block is 5 mm wide to each side of its middle
    assert np.count_nonzero(inside) > 1000 and from_middle[inside].max() > 0.0037
    apart = np.abs(a["stress"] - b["stress"]) / P
    off = {"displacement": np.linalg.norm(a["displacement"] - b["displacement"], axis=1).max() / np.linalg.norm(a["displacement"], axis=1).max(),
           "stress": apart[inside].max()}
    want = np.array([q * MU * P * AREA, 0.0, -P * AREA])
    forces = {"here": np.abs(np.subtract(row["force"], want)).max() / (P * AREA), "printed": np.abs(np.abs(other["force"]) - np.abs(want)).max() / (P * AREA)}
    print(f"\nKt/K {ratio}, Q {q} of mu P: {({k: f'{100 * v:.3f} %' for k, v in off.items()})}, forces {({k: f'{v:.1e}' for k, v in forces.items()})}, "
          f"stress at all heights up to the rim {100 * apart[between].max():.3f} %, share {mine.summary['contact']['sliding_share']:.4f}")
    assert max(off.values()) <= TOL[ratio]
    assert forces["here"] < FORCE_TOL and forces["printed"] < PRINTED_TOL
