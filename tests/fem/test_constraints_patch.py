"""Loads, constraints and reactions together on problems with exact answers.

Each test runs twice: with a small stiffness assembler written here (so these tests need nobody else's
engine) and with ``fea.fem.assembly.assemble_stiffness`` (skipped until that module exists).
Tolerances: displacement and stress 1e-9 relative (``TOL``), force balance 1e-10 relative (``BALANCE``).
"""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from fea.core.materials import get_material
from fea.core.mesh import Mesh
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.fem import constraints as cons
from fea.fem import loads
from fea.fem.elemgeom import tet_geometry
from fea.fem.shape import tet_rule

TOL = 1e-9
BALANCE = 1e-10
SIZE = (2.0, 1.0, 0.5)
STEEL = get_material("steel")
MATS = {1: STEEL}
E, NU, ALPHA = STEEL.youngs_modulus, STEEL.poisson_ratio, STEEL.thermal_expansion


# ---------------------------------------------------------------- test helpers
def elastic_matrix(material) -> np.ndarray:
    lam, mu = material.lame_lambda, material.shear_modulus
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2.0 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    return D


def strain_matrix(dN_dx: np.ndarray) -> np.ndarray:
    """B (ne, nq, 6, 30) for strains xx, yy, zz and engineering shears xy, yz, zx."""
    B = np.zeros(dN_dx.shape[:2] + (6, 30))
    for i in range(3):
        B[..., i, i::3] = dN_dx[..., i]
    for row, (i, j) in zip((3, 4, 5), ((0, 1), (1, 2), (2, 0)), strict=True):
        B[..., row, i::3] = dN_dx[..., j]
        B[..., row, j::3] = dN_dx[..., i]
    return B


def reference_stiffness(mesh: Mesh, materials) -> sp.csr_array:
    dN_dx, wdet, _ = tet_geometry(mesh.nodes, mesh.tets, *tet_rule(4))
    B = strain_matrix(dN_dx)
    Ke = np.einsum("eq,eqki,kl,eqlj->eij", wdet, B, elastic_matrix(materials[1]), B)
    dofs = (3 * mesh.tets[:, :, None] + np.arange(3)).reshape(mesh.n_tets, 30)
    K = sp.coo_array(
        (Ke.ravel(), (np.repeat(dofs, 30, axis=1).ravel(), np.tile(dofs, (1, 30)).ravel())), shape=(mesh.n_dof, mesh.n_dof)
    ).tocsr()
    K.sort_indices()
    return K


def strain_at_points(mesh: Mesh, u: np.ndarray) -> np.ndarray:
    """Strains (ne, 4, 6) at the stiffness integration points (engineering shear)."""
    dN_dx, _, _ = tet_geometry(mesh.nodes, mesh.tets, *tet_rule(4))
    return np.einsum("eqki,ei->eqk", strain_matrix(dN_dx), u.reshape(-1, 3)[mesh.tets].reshape(mesh.n_tets, 30))


@pytest.fixture(params=["reference", "assembly"])
def stiffness(request):
    if request.param == "reference":
        return reference_stiffness
    assembly = pytest.importorskip("fea.fem.assembly")
    return assembly.assemble_stiffness


def ids(*face_ids):
    return {"by": "id", "ids": list(face_ids)}


def study(supports, load_list) -> StudySpec:
    return StudySpec(name="patch", type="static", materials=[{"material": "steel"}], supports=supports, loads=load_list)


def rotation(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k


def solve(mesh: Mesh, spec: StudySpec, stiffness):
    """Returns ``(constraints, K, f, u, reactions)`` for a static study."""
    c = cons.build_constraints(mesh, spec)
    K = stiffness(mesh, MATS)
    f = loads.assemble_loads(mesh, spec, MATS)
    K_ff, f_f = c.reduce(K, f)
    u = c.expand(spsolve(sp.csc_matrix(K_ff), f_f))
    return c, K, f, u, c.reactions(K, u, f)


def rel(got, want) -> float:
    want = np.asarray(want, dtype=float)
    return float(np.abs(np.asarray(got) - want).max() / np.abs(want).max())


# ----------------------------------------------------------------------- tests
@pytest.mark.parametrize("tilt", [None, ((0.0, 0.0, 1.0), 0.4), ((1.0, 2.0, 3.0), 0.7)], ids=["axis", "about-z", "general"])
def test_uniaxial_tension_patch(stiffness, tilt):
    """A bar pulled by a face force, sliding on three faces: sigma = F / A and the exact linear displacement.

    Tilting the bar turns the frictionless supports into general linear constraints; the answer just rotates.
    """
    box = box_mesh(SIZE, (3, 2, 2))
    Q = np.eye(3) if tilt is None else rotation(*tilt)
    shift = np.zeros(3) if tilt is None else np.array([0.3, -0.2, 0.1])
    mesh = Mesh(box.nodes @ Q.T + shift, box.tets, box.tet_body, box.tris, box.tri_face, box.tri_tet, box.tri_local)
    mesh.validate()
    F = 1.0e5
    spec = study(
        [{"kind": "frictionless", "faces": ids(1)}, {"kind": "frictionless", "faces": ids(3)}, {"kind": "frictionless", "faces": ids(5)}],
        [{"kind": "force", "faces": ids(2), "vector": tuple(Q @ [F, 0.0, 0.0])}],
    )
    c, K, f, u, R = solve(mesh, spec, stiffness)
    assert (c.general_nodes.size > 0) == (tilt is not None)
    sigma = F / (SIZE[1] * SIZE[2])
    x = box.nodes
    exact_local = np.column_stack([sigma * x[:, 0] / E, -NU * sigma * x[:, 1] / E, -NU * sigma * x[:, 2] / E])
    assert rel(u.reshape(-1, 3), exact_local @ Q.T) <= TOL
    # stress at every integration point, turned back into the bar's axes
    strain = strain_at_points(mesh, u)
    stress = strain @ elastic_matrix(STEEL).T
    tensor = np.zeros(stress.shape[:2] + (3, 3))
    for v, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))):
        tensor[..., i, j] = tensor[..., j, i] = stress[..., v]
    local = np.einsum("ia,eqij,jb->eqab", Q, tensor, Q)
    want = np.zeros((3, 3))
    want[0, 0] = sigma
    assert np.abs(local - want).max() <= TOL * sigma
    # reactions balance the load, sit only on supports, and each support pushes along its own normal
    applied, _ = loads.resultant(mesh, f)
    assert np.abs(R.sum(axis=0) + applied).max() <= BALANCE * F
    away = np.setdiff1d(np.arange(mesh.n_nodes), c.constrained_nodes)
    assert not R[away].any()
    per = c.support_reactions(R) @ Q  # in the bar's axes
    assert np.abs(per - np.array([[-F, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])).max() <= TOL * F
    _, moment = loads.resultant(mesh, R.ravel() + f, about=shift)
    assert np.abs(moment).max() <= BALANCE * F * SIZE[0]


def test_prescribed_displacement_patch(stiffness):
    """Stretching the bar by a set amount: sigma = E * delta / L, and the supports carry +-sigma * A."""
    mesh = box_mesh(SIZE, (3, 2, 2))
    delta = 1.0e-3
    spec = study(
        [{"kind": "frictionless", "faces": ids(1)}, {"kind": "frictionless", "faces": ids(3, 5)}, {"kind": "displacement", "faces": ids(2), "ux": "1 mm"}],
        [],
    )
    c, K, f, u, R = solve(mesh, spec, stiffness)
    assert not f.any()
    strain_x = delta / SIZE[0]
    x = mesh.nodes
    exact = np.column_stack([strain_x * x[:, 0], -NU * strain_x * x[:, 1], -NU * strain_x * x[:, 2]])
    assert rel(u.reshape(-1, 3), exact) <= TOL
    force = E * strain_x * SIZE[1] * SIZE[2]
    per = c.support_reactions(R)
    assert np.abs(per - np.array([[-force, 0.0, 0.0], [0.0, 0.0, 0.0], [force, 0.0, 0.0]])).max() <= TOL * force
    assert np.abs(R.sum(axis=0)).max() <= BALANCE * force
    assert rel(cons.reaction_total(mesh, R, 2), [force, 0.0, 0.0]) <= TOL


@pytest.mark.parametrize("base", ["fixed", "sliding"])
def test_gravity_column_base_reaction(stiffness, base):
    """A column under its own weight: the base pushes up with density * g * volume."""
    size = (0.2, 0.3, 1.0)
    mesh = box_mesh(size, (1, 2, 4))
    supports = (
        [{"kind": "fixed", "faces": ids(5)}]
        if base == "fixed"
        else [{"kind": "frictionless", "faces": ids(5)}, {"kind": "frictionless", "faces": ids(1, 3)}]
    )
    c, K, f, u, R = solve(mesh, study(supports, [{"kind": "gravity"}]), stiffness)
    weight = STEEL.density * 9.80665 * float(np.prod(size))
    assert f.reshape(-1, 3)[:, 2].sum() == pytest.approx(-weight, rel=1e-12)
    per = c.support_reactions(R)
    assert np.abs(per[0] - np.array([0.0, 0.0, weight])).max() <= BALANCE * weight
    # the plain face sum agrees in z; in x and y it also holds what the side walls push on the shared edges
    assert abs(cons.face_reactions(mesh, R, 5)[5][2] - weight) <= BALANCE * weight
    assert np.abs(R.sum(axis=0) + loads.resultant(mesh, f)[0]).max() <= BALANCE * weight
    assert u.reshape(-1, 3)[mesh.face_nodes(6), 2].max() < 0.0  # the top sinks
    # sanity, not a patch test: the top shortens by about rho g L^2 / (2 E), the 1D bar value.
    # Measured on this mesh: 0.2 % less with a sliding base, 2.7 % less with a fixed base (it cannot widen).
    shortening = STEEL.density * 9.80665 * size[2] ** 2 / (2.0 * E)
    top = u.reshape(-1, 3)[mesh.face_nodes(6), 2].mean()
    assert top == pytest.approx(-shortening, rel=0.05 if base == "fixed" else 0.01)


def quarter_cylinder() -> Mesh:
    box = box_mesh((1.0, 1.0, 0.5), (1, 3, 2))
    radius, theta = 0.6 + 0.4 * box.nodes[:, 0], 0.5 * np.pi * box.nodes[:, 1]
    mesh = Mesh(np.column_stack([radius * np.cos(theta), radius * np.sin(theta), box.nodes[:, 2]]), box.tets, box.tet_body,
                box.tris, box.tri_face, box.tri_tet, box.tri_local)
    mesh.validate()
    return mesh


@pytest.mark.parametrize("shape", ["box", "quarter-cylinder"])
def test_thermal_free_expansion_is_stress_free(stiffness, shape):
    """A uniform temperature rise on a part that may slide on three planes through the origin: u = alpha * dT * x.

    On the curved mesh this holds to round-off only because the thermal load uses the stiffness rule.
    """
    mesh = box_mesh(SIZE, (3, 2, 2)) if shape == "box" else quarter_cylinder()
    planes = ids(1, 3, 5) if shape == "box" else ids(3, 4, 5)  # y = 0, x = 0 and z = 0 on the quarter cylinder
    dT = 80.0
    c, K, f, u, R = solve(mesh, study([{"kind": "frictionless", "faces": planes}], [{"kind": "temperature_change", "delta": dT}]), stiffness)
    assert rel(u.reshape(-1, 3), ALPHA * dT * mesh.nodes) <= TOL
    mechanical = strain_at_points(mesh, u) - ALPHA * dT * np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    assert np.abs(mechanical @ elastic_matrix(STEEL).T).max() <= TOL * E * ALPHA * dT
    assert np.abs(R).max() <= TOL * np.abs(f).max()


def test_thermal_restrained_bar(stiffness):
    """A bar heated between two sliding walls: sigma_xx = -E * alpha * dT, and the walls push back with it."""
    mesh = box_mesh(SIZE, (3, 2, 2))
    dT = 50.0
    spec = study(
        [{"kind": "frictionless", "faces": ids(1)}, {"kind": "frictionless", "faces": ids(2)}, {"kind": "frictionless", "faces": ids(3, 5)}],
        [{"kind": "temperature_change", "delta": dT}],
    )
    c, K, f, u, R = solve(mesh, spec, stiffness)
    x = mesh.nodes
    lateral = (1.0 + NU) * ALPHA * dT
    assert rel(u.reshape(-1, 3), np.column_stack([np.zeros(len(x)), lateral * x[:, 1], lateral * x[:, 2]])) <= TOL
    stress = (strain_at_points(mesh, u) - ALPHA * dT * np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])) @ elastic_matrix(STEEL).T
    sigma = E * ALPHA * dT
    assert np.abs(stress - np.array([-sigma, 0.0, 0.0, 0.0, 0.0, 0.0])).max() <= TOL * sigma
    force = sigma * SIZE[1] * SIZE[2]
    per = c.support_reactions(R)
    assert np.abs(per - np.array([[force, 0.0, 0.0], [-force, 0.0, 0.0], [0.0, 0.0, 0.0]])).max() <= TOL * force


def test_reactions_without_constraints_keep_the_solver_residual(stiffness):
    mesh = box_mesh(SIZE, (3, 2, 2))
    spec = study([{"kind": "fixed", "faces": ids(1)}], [{"kind": "pressure", "faces": ids(2), "magnitude": 1.0e6}])
    c, K, f, u, R = solve(mesh, spec, stiffness)
    raw = cons.reactions(K, u, f)
    applied = 1.0e6 * SIZE[1] * SIZE[2]
    assert np.abs(raw.sum(axis=0) + loads.resultant(mesh, f)[0]).max() <= BALANCE * applied  # K has no net force
    assert np.abs(raw - R).max() <= 1e-8 * applied  # the difference is the residual at free dofs
    assert rel(cons.reaction_total(mesh, R, 1), [applied, 0.0, 0.0]) <= TOL  # pressure pushes -x, the wall +x
