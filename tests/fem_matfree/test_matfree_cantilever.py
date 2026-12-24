"""CG with the matrix-free operator and block Jacobi on a clamped cantilever, against a SciPy direct solve."""

import numpy as np
import pytest
import scipy.sparse.linalg as spla

pytest.importorskip("warp")
cp = pytest.importorskip("cupy")
cusla = pytest.importorskip("cupyx.scipy.sparse.linalg")

from matfree_reference import constrain, skfem_elastic  # noqa: E402

from fea.core.materials import get_material  # noqa: E402
from fea.core.testing import BOX_FACES, box_mesh  # noqa: E402
from fea.fem.elemgeom import tri_geometry  # noqa: E402
from fea.fem.matfree import StiffnessOperator  # noqa: E402
from fea.fem.shape import tet_rule, tri_rule_degree  # noqa: E402

pytestmark = pytest.mark.gpu

#: Displacement agreement with the direct solve (the brief asks for 1e-8).
SOLUTION_RTOL = 1e-8
#: CG stopping rule: relative residual.
CG_RTOL = 1e-12
CG_MAXITER = 5000


def _end_load(mesh, face, force):
    """Consistent nodal forces of a uniform traction on ``face`` whose resultant is ``force`` (N)."""
    tris = mesh.tris[mesh.face_tris(face)]
    pts, w = tri_rule_degree(2)
    N, wdA, _, _ = tri_geometry(mesh.nodes, tris, pts, w)
    area = wdA.sum()
    nodal = np.einsum("qa,tq->ta", N, wdA) / area  # share of the resultant per triangle node
    f = np.zeros((mesh.n_nodes, 3))
    np.add.at(f, tris.ravel(), nodal.ravel()[:, None] * np.asarray(force)[None, :])
    return f.ravel()


@pytest.mark.parametrize("dtype", ["float64"])
def test_cantilever_cg_matches_direct(dtype):
    mesh = box_mesh((1.0, 0.1, 0.1), (12, 2, 2))
    mats = {1: get_material("steel")}
    fixed = (3 * mesh.face_nodes(BOX_FACES["x0"])[:, None] + np.arange(3)).ravel()
    b = _end_load(mesh, BOX_FACES["x1"], (0.0, 0.0, -1000.0))
    assert abs(b[2::3].sum() + 1000.0) < 1e-9
    b[fixed] = 0.0

    pts, w = tet_rule(4)
    K = constrain(skfem_elastic(mesh, mats, pts, w), fixed)
    u_ref = spla.spsolve(K.tocsc(), b)

    op = StiffnessOperator(mesh, mats, dtype=dtype)
    op.set_fixed_dofs(fixed)
    iters = []
    with cp.cuda.Device(op._ordinal):
        u, info = cusla.cg(op.as_linear_operator("cupy"), cp.asarray(b), rtol=CG_RTOL, maxiter=CG_MAXITER,
                           M=op.block_jacobi("cupy"), callback=lambda xk: iters.append(1))
        u = u.get()
    assert info == 0, f"CG did not converge in {CG_MAXITER} iterations"
    assert np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref) < SOLUTION_RTOL
    # tip deflection against Euler-Bernoulli plus shear (Timoshenko), a sanity check at 5%
    E, nu = mats[1].youngs_modulus, mats[1].poisson_ratio
    L, h = 1.0, 0.1
    I = h**4 / 12.0
    tip = 1000.0 * L**3 / (3 * E * I) + 1000.0 * L / (5.0 / 6.0 * h * h * E / (2 * (1 + nu)))
    end = mesh.face_nodes(BOX_FACES["x1"])
    assert abs(-u[3 * end + 2].mean() - tip) / tip < 0.05
    assert len(iters) < CG_MAXITER
