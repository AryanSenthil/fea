"""A load history across a tie between two blocks whose meshes do not match (A11 of the load history design).

The face that the tied nodes follow is moved itself, past yield one way, past yield the other way and back to zero. The tied
nodes then have a history of their own, ``C_c u_c(t)``, that is zero at the end although it was not on the way.
"""

from __future__ import annotations

import history_cases as hc
import numpy as np
import pytest
import tie_nl_cases as tc
from history_cases import SY, TIGHT

from fea.core.errors import InputError
from fea.core.study import Displacement, Frictionless
from fea.fem.constraints import build_constraints
from fea.nonlinear.driver import solve_nonlinear
from fea.nonlinear.frame import supports_from_constraints
from fea.nonlinear.history import LoadHistory, PiecewiseLinear, turning_points
from fea.nonlinear.reduction import TieReduction

#: Stress at every point against the one-dimensional return, in yield stresses, and equivalent plastic strain (the gate of A11).
PATCH_TOL = 1.0e-8
#: Nodes that follow against the place the tie gives them, relative to the largest displacement of the event.
MET_TOL = 1.0e-12

faces = tc.faces
CORNERS, WAY = (0.25, 0.5, 0.75, 1.0), (1.0, -1.0, 0.5, 0.0)
FACTOR = PiecewiseLinear((0.0, *CORNERS), (0.0, *WAY))
#: Axial strain at the peak: 0.6 %, as in A1.
TOP = 6e-3


def _tied(method: str, side: str, strain: float):
    """``two_blocks`` on sliding planes, both blocks stretched by ``strain``: the face that is followed and the top are moved."""
    mesh = tc.two_blocks()
    master = tc.LOWER_TOP if side == "b" else tc.UPPER_BOTTOM
    supports = [Frictionless(faces=faces(1, 7)), Frictionless(faces=faces(3, 9)), Frictionless(faces=faces(5)),
                Displacement(faces=faces(master), uz=strain * tc.HEIGHT), Displacement(faces=faces(12), uz=2.0 * strain * tc.HEIGHT)]
    study = tc.tie_study(supports, material=tc.HARDENING, plasticity=True, increment=0.05)
    study = tc.asking_for_ties(study, method, nl_tie_dependent=side)
    tied = tc.tied_constraints(mesh, study)
    assert tied.reports[0].dependent == side and tied.reports[0].method == method
    return mesh, study, tied


@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("method", ["mortar", "collocation"])
def test_a11_a_patch_across_a_tie_with_a_moved_face_goes_to_and_fro(method, side):
    mesh, study, tied = _tied(method, side, TOP)
    u0 = np.asarray(build_constraints(mesh, study).u0)
    history = LoadHistory(points=CORNERS, turns=turning_points([FACTOR]), held=lambda t: FACTOR(t) * u0)

    def run(constraints):
        return solve_nonlinear(mesh, tc.materials_of(study), f_ext=np.zeros(mesh.n_dof), constraints=constraints, model="j2_small",
                               options=study.nonlinear, controls=TIGHT, history=history)

    result = run(tied)
    assert result.summary["cuts"] == 0 and len(result.steps) == 20
    assert result.summary["tie"]["moved_masters"] is True  # at the corners; at the end nothing is moved any more
    stress, peeq = hc.uniaxial_stress_path(TOP * np.array(WAY))
    off_stress = off_peeq = 0.0
    for k, corner in enumerate(CORNERS):
        fields = next(step for step in result.steps if step.value == corner).elem_fields
        off_stress = max(off_stress, np.abs(fields["stress_ip"] - np.array([0, 0, stress[k], 0, 0, 0])).max() / SY)
        off_peeq = max(off_peeq, np.abs(fields["plastic_strain_ip"] - peeq[k]).max())
    relation = tied.ties[0]
    following, weights = np.asarray(relation.dependent), relation.weights
    size, off_tie = TOP * tc.HEIGHT, 0.0
    for step in result.steps:
        u = step.node_fields["displacement"]
        off_tie = max(off_tie, np.abs(u[following, 2] - FACTOR(step.value) * size).max())  # the moved face has one height
        free = ~np.isin(3 * following[:, None] + np.arange(3), build_constraints(mesh, study).fixed_dofs)  # what a support holds is not tied
        off_tie = max(off_tie, np.abs(np.where(free, u[following] - weights @ u, 0.0)).max())
    print(f"\nA11, {method}, side {side} follows: stress {off_stress:.1e} Y, peeq {off_peeq:.1e}, joint {off_tie:.1e} m")
    assert off_stress < PATCH_TOL and off_peeq < PATCH_TOL and off_tie < MET_TOL * size

    # the constraints of another moment, here one where nothing is moved, give the same run: the history says what moves
    _, _, still = _tied(method, side, 0.0)
    assert not np.asarray(still.u0).any()
    other = run(still)
    assert other.summary["tie"]["moved_masters"] is True
    assert np.abs(other.state.u - result.state.u).max() <= MET_TOL * size and np.abs(other.state.peeq - result.state.peeq).max() < 1e-12


def test_an_offset_in_a_tie_is_not_lost_without_a_word():
    mesh, study, tied = _tied("mortar", "b", TOP)
    supports = supports_from_constraints(tied, mesh.n_dof)
    reduction = TieReduction.from_supports(supports)
    reduction.check_no_offset(supports.values)
    assert np.abs(reduction.shift).max() > 1e-5 and np.abs(reduction.shift - reduction.held_weights @ supports.values).max() < 1e-18
    u = np.zeros(mesh.n_dof)
    assert np.abs(reduction.held_shift(u, 0.3) - reduction.held_shift(u, 0.9, 0.3 * supports.values)).max() < 1e-18
    reduction.shift = reduction.shift + 1e-9
    with pytest.raises(InputError) as info:
        reduction.check_no_offset(supports.values)
    assert info.value.code == "bad_reduction" and "offset" in info.value.message
