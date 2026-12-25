"""Steady heat conduction on TET10: element matrices against scikit-fem, closed-form fields, balance, errors."""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.fem import thermal as th

# Tolerances (suggestions the owner reviews): round-off level for fields that P2 represents exactly.
ELEMENT_RTOL = 1e-12  # element matrices vs scikit-fem, relative to the largest entry
FIELD_RTOL = 1e-10  # max |T - T_exact| / max |T_exact|
BALANCE_RTOL = 1e-9  # |imbalance| / power in
FIN_RTOL = 1e-3  # 3D fin vs the 1D fin formula (Biot number 6e-4 here)


def _mat(k=50.0, name="m", rho=2000.0, c=900.0):
    return Material(name=name, youngs_modulus=1e9, poisson_ratio=0.3, density=rho, conductivity=k, specific_heat=c)


def _study(thermal):
    return StudySpec(name="t", type="thermal", materials=[{"material": "steel"}], thermal=thermal)


def _faces(*ids):
    return {"by": "id", "ids": list(ids)}


def _distorted(mesh: Mesh, amplitude: float, seed: int = 0, curve: float = 0.0) -> Mesh:
    """Move interior corner nodes at random (straight edges), then optionally bow interior mid-edge nodes."""
    rng = np.random.default_rng(seed)
    nodes = mesh.nodes.copy()
    lo, hi = mesh.bbox()
    interior = np.all((nodes > lo + 1e-9) & (nodes < hi - 1e-9), axis=1)
    corners = np.unique(mesh.tets[:, :4])
    move = np.zeros(len(nodes), dtype=bool)
    move[corners] = True
    move &= interior
    nodes[move] += amplitude * rng.uniform(-1.0, 1.0, size=(int(move.sum()), 3))
    pairs = mesh.tets[:, TET_EDGES]  # (ne, 6, 2)
    mids = mesh.tets[:, 4:]
    nodes[mids] = 0.5 * (nodes[pairs[..., 0]] + nodes[pairs[..., 1]])
    if curve:
        mid_ids = np.unique(mids)
        mid_ids = mid_ids[interior[mid_ids]]
        x = nodes[mid_ids]
        nodes[mid_ids] += curve * np.column_stack([np.sin(7 * x[:, 1]), np.cos(5 * x[:, 2]), np.sin(3 * x[:, 0])])
    out = Mesh(nodes=nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
               tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    out.validate()
    return out


def _skfem_local(mesh: Mesh, form: str, intorder: int, curved: bool):
    """scikit-fem P2 element matrices permuted into this mesh's local node order."""
    skfem = pytest.importorskip("skfem")
    from skfem import Basis, BilinearForm, ElementTetP2, MeshTet1, MeshTet2
    from skfem.helpers import dot, grad

    ncorner = int(mesh.tets[:, :4].max()) + 1
    m1 = MeshTet1(np.ascontiguousarray(mesh.nodes[:ncorner].T), np.ascontiguousarray(mesh.tets[:, :4].T))
    m = m1
    if curved:
        m2 = MeshTet2.from_mesh(m1)
        doflocs = m2.doflocs.copy()
        straight = np.zeros_like(mesh.nodes)
        straight[:ncorner] = mesh.nodes[:ncorner]
        pairs = mesh.tets[:, TET_EDGES]
        straight[mesh.tets[:, 4:]] = 0.5 * (mesh.nodes[pairs[..., 0]] + mesh.nodes[pairs[..., 1]])
        dist, idx = cKDTree(doflocs.T).query(straight)
        assert dist.max() < 1e-12
        doflocs[:, idx] = mesh.nodes.T
        m = skfem.MeshTet2(doflocs=doflocs, t=m2.t)
    basis = Basis(m, ElementTetP2(), intorder=intorder)

    if form == "laplace":
        bf = BilinearForm(lambda u, v, w: dot(grad(u), grad(v)))
    else:
        bf = BilinearForm(lambda u, v, w: u * v)
    local = bf.elemental(basis).tolocal()  # (ne, 10, 10) in scikit-fem's local dof order
    dist, node_dof = cKDTree(basis.doflocs.T).query(mesh.nodes)
    assert dist.max() < 1e-12
    edofs = basis.element_dofs.T  # (ne, 10)
    my_dofs = node_dof[mesh.tets]  # (ne, 10)
    perm = np.argmax(edofs[:, None, :] == my_dofs[:, :, None], axis=2)  # my local a -> their local j
    assert np.array_equal(np.take_along_axis(edofs, perm, axis=1), my_dofs)
    e = np.arange(len(perm))[:, None, None]
    return local[e, perm[:, :, None], perm[:, None, :]]


# ----------------------------------------------------------- element matrices
@pytest.mark.parametrize("curved", [False, True])
def test_conductivity_matches_skfem_elementwise(curved):
    mesh = _distorted(box_mesh((1.0, 0.8, 0.6), (3, 2, 2)), 0.08, curve=0.02 if curved else 0.0)
    k = 37.5
    mine = th.element_conductivity(mesh, {1: _mat(k)})
    theirs = k * _skfem_local(mesh, "laplace", intorder=2, curved=curved)  # intorder 2 = the same 4 points
    err = np.abs(mine - theirs).max() / np.abs(theirs).max()
    assert err < ELEMENT_RTOL, err


def test_capacity_matches_skfem_mass_elementwise():
    mesh = _distorted(box_mesh((1.0, 0.8, 0.6), (3, 2, 2)), 0.08)
    rho, c = 2700.0, 896.0
    mine = th.element_capacity(mesh, {1: _mat(rho=rho, c=c)})
    theirs = rho * c * _skfem_local(mesh, "mass", intorder=4, curved=False)  # both exact for straight TET10
    err = np.abs(mine - theirs).max() / np.abs(theirs).max()
    assert err < ELEMENT_RTOL, err


def test_conductivity_symmetric_with_constant_null_space():
    mesh = _distorted(box_mesh((1.0, 0.8, 0.6), (3, 3, 2)), 0.08, curve=0.02)
    K = th.assemble_conductivity(mesh, {1: _mat(120.0)})
    assert isinstance(K, sp.csr_matrix) and K.has_sorted_indices and K.dtype == np.float64
    assert abs(K - K.T).max() == 0.0
    null = np.abs(K @ np.ones(mesh.n_nodes)).max() / np.abs(K).max()
    assert null < 1e-12, null
    assert np.linalg.eigvalsh(K.toarray()).min() > -1e-10 * np.abs(K).max()


def test_lumped_capacity_positive_and_conserves_total():
    mesh = _distorted(box_mesh((0.3, 0.2, 0.1), (3, 2, 2)), 0.01)
    mats = {1: _mat(rho=7850.0, c=460.0)}
    C = th.assemble_capacity(mesh, mats)
    Cl = th.assemble_capacity(mesh, mats, lumped=True)
    total = 7850.0 * 460.0 * 0.3 * 0.2 * 0.1
    assert abs(C.sum() - total) < 1e-12 * total
    assert abs(Cl.sum() - total) < 1e-12 * total
    assert Cl.diagonal().min() > 0.0 and Cl.nnz == mesh.n_nodes


def test_surface_matrix_matches_tri6_mass_formula():
    mesh = box_mesh((2.0, 1.0, 1.0), (1, 1, 1))
    h, Ta = 7.0, 300.0
    H, rhs = th.convection_terms(mesh, [1], h, Ta)  # face x0, two flat triangles of area 1/2 each
    ref = np.array([[6, -1, -1, 0, -4, 0], [-1, 6, -1, 0, 0, -4], [-1, -1, 6, -4, 0, 0],
                    [0, 0, -4, 32, 16, 16], [-4, 0, 0, 16, 32, 16], [0, -4, 0, 16, 16, 32]]) / 180.0
    expect = np.zeros((mesh.n_nodes, mesh.n_nodes))
    for t in mesh.tris[mesh.face_tris(1)]:
        expect[np.ix_(t, t)] += h * 0.5 * ref
    assert np.abs(H.toarray() - expect).max() < 1e-14 * h
    g = th.flux_vector(mesh, [1], 1.0)  # int N dA: zero at corners, A/3 at mid-edge nodes
    tris = mesh.tris[mesh.face_tris(1)]
    assert np.abs(g[tris[:, :3]]).max() < 1e-15
    assert np.isclose(g.sum(), 1.0, rtol=1e-14, atol=0)
    assert np.allclose(rhs, h * Ta * g, rtol=1e-14, atol=1e-12)


# --------------------------------------------------------- closed-form fields
def test_slab_fixed_temperatures_linear_field_and_flux():
    L, k = 0.2, 50.0
    mesh = _distorted(box_mesh((L, 0.05, 0.04), (6, 2, 2)), 0.004)
    mats = {1: _mat(k)}
    system = th.assemble_thermal(mesh, _study([
        {"kind": "fixed_temperature", "faces": _faces(1), "temperature": 300.0},
        {"kind": "fixed_temperature", "faces": _faces(2), "temperature": 400.0}]), mats)
    T = th.solve_steady(system)
    exact = 300.0 + 100.0 * mesh.nodes[:, 0] / L
    assert np.abs(T - exact).max() / exact.max() < FIELD_RTOL
    q_exact = np.array([-k * 100.0 / L, 0.0, 0.0])
    q_ip = th.heat_flux_ip(mesh, mats, T)
    assert q_ip.shape == (mesh.n_tets, 4, 3)
    assert np.abs(q_ip - q_exact).max() / abs(q_exact[0]) < FIELD_RTOL
    assert np.abs(th.heat_flux_nodal(mesh, mats, T) - q_exact).max() / abs(q_exact[0]) < FIELD_RTOL
    hb = th.heat_balance(system, T)
    assert np.isclose(hb.power_in, k * 100.0 / L * 0.05 * 0.04, rtol=1e-10)
    assert hb.relative < BALANCE_RTOL


def test_two_material_slab_series_resistance():
    L1, L2, k1, k2 = 0.1, 0.1, 15.0, 200.0
    mesh = box_mesh((L1 + L2, 0.04, 0.04), (8, 2, 2))
    centroid_x = mesh.nodes[mesh.tets[:, :4], 0].mean(axis=1)
    mesh.tet_body[:] = np.where(centroid_x < L1, 1, 2)
    system = th.assemble_thermal(mesh, _study([
        {"kind": "fixed_temperature", "faces": _faces(1), "temperature": 500.0},
        {"kind": "fixed_temperature", "faces": _faces(2), "temperature": 300.0}]), {1: _mat(k1), 2: _mat(k2)})
    T = th.solve_steady(system)
    q = 200.0 / (L1 / k1 + L2 / k2)
    x = mesh.nodes[:, 0]
    exact = np.where(x <= L1, 500.0 - q * x / k1, 500.0 - q * L1 / k1 - q * (x - L1) / k2)
    assert np.abs(T - exact).max() / 500.0 < FIELD_RTOL


def test_slab_flux_in_and_convection_out():
    L, k, qin, h, Ta = 0.2, 50.0, 5000.0, 40.0, 290.0
    mesh = _distorted(box_mesh((L, 0.05, 0.04), (6, 2, 2)), 0.004)
    system = th.assemble_thermal(mesh, _study([
        {"kind": "heat_flux", "faces": _faces(1), "flux": qin},
        {"kind": "convection", "faces": _faces(2), "coefficient": h, "ambient_temperature": Ta}]), {1: _mat(k)})
    T = th.solve_steady(system)
    exact = Ta + qin / h + qin * (L - mesh.nodes[:, 0]) / k
    assert np.abs(T - exact).max() / exact.max() < FIELD_RTOL
    hb = th.heat_balance(system, T)
    assert np.isclose(hb.power_in, qin * 0.05 * 0.04, rtol=1e-12)
    assert hb.relative < BALANCE_RTOL


def test_heat_flow_spreads_total_power():
    mesh = _distorted(box_mesh((0.2, 0.05, 0.04), (6, 2, 2)), 0.004)
    f = th.heat_flow_vector(mesh, [3, 4], 12.5)
    assert np.isclose(f.sum(), 12.5, rtol=1e-13)
    assert np.isclose(th.surface_area(mesh, [3, 4]), 2 * 0.2 * 0.04, rtol=1e-13)


def test_internal_heat_parabola_exact():
    L, k, P = 0.2, 50.0, 100.0
    W, H = 0.05, 0.04
    mesh = _distorted(box_mesh((L, W, H), (6, 2, 2)), 0.004)
    system = th.assemble_thermal(mesh, _study([
        {"kind": "fixed_temperature", "faces": _faces(1, 2), "temperature": 300.0},
        {"kind": "internal_heat", "power": P}]), {1: _mat(k)})
    assert np.isclose(system.f.sum(), P, rtol=1e-13)
    T = th.solve_steady(system)
    x = mesh.nodes[:, 0]
    Q = P / (L * W * H)
    exact = 300.0 + Q / (2 * k) * x * (L - x)
    assert np.abs(T - exact).max() / exact.max() < FIELD_RTOL
    hb = th.heat_balance(system, T)
    assert np.isclose(hb.power_in, P, rtol=1e-12) and hb.relative < BALANCE_RTOL


@pytest.mark.parametrize("divisions", [(8, 1, 1), (16, 2, 2)])
def test_straight_fin_against_fin_formula(divisions):
    k, h, Tb, Ta, t, L = 200.0, 25.0, 373.15, 293.15, 0.01, 0.1
    m = np.sqrt(h * 4 * t / (k * t * t))
    r = h / (m * k)
    q_formula = np.sqrt(h * 4 * t * k * t * t) * (Tb - Ta) * (np.sinh(m * L) + r * np.cosh(m * L)) / (
        np.cosh(m * L) + r * np.sinh(m * L))
    tip_formula = Ta + (Tb - Ta) / (np.cosh(m * L) + r * np.sinh(m * L))
    mesh = box_mesh((L, t, t), divisions)
    system = th.assemble_thermal(mesh, _study([
        {"kind": "fixed_temperature", "faces": _faces(1), "temperature": Tb},
        {"kind": "convection", "faces": _faces(2, 3, 4, 5, 6), "coefficient": h, "ambient_temperature": Ta}]),
        {1: _mat(k)})
    T = th.solve_steady(system)
    hb = th.heat_balance(system, T)
    q_base = hb.by_condition[0]["power"]
    tip = T[mesh.face_nodes(2)].mean()
    dq = (q_base - q_formula) / q_formula
    dtip = (tip - tip_formula) / (tip_formula - Ta)
    print(f"fin {divisions}: q {q_base:.9f} W vs {q_formula:.9f} W ({dq:+.3e}); tip excess {dtip:+.3e}")
    assert abs(dq) < FIN_RTOL and abs(dtip) < FIN_RTOL
    assert hb.relative < BALANCE_RTOL


def test_radiation_slab_against_scalar_equation():
    L, k, eps, Ta, T1 = 0.2, 50.0, 0.8, 250.0, 600.0
    mesh = _distorted(box_mesh((L, 0.05, 0.04), (6, 2, 2)), 0.004)
    system = th.assemble_thermal(mesh, _study([
        {"kind": "fixed_temperature", "faces": _faces(1), "temperature": T1},
        {"kind": "radiation", "faces": _faces(2), "emissivity": eps, "ambient_temperature": Ta}]), {1: _mat(k)})
    assert system.nonlinear
    T = th.solve_steady(system)
    Ts = brentq(lambda s: k * (T1 - s) / L - eps * th.STEFAN_BOLTZMANN * (s**4 - Ta**4), Ta, T1, xtol=1e-13, rtol=1e-15)
    assert np.abs(T[mesh.face_nodes(2)] - Ts).max() / Ts < FIELD_RTOL
    assert system.stats["converged"] and system.stats["iterations"] <= 8
    hb = th.heat_balance(system, T)
    assert hb.relative < BALANCE_RTOL
    assert np.isclose(hb.by_condition[1]["power"], -eps * th.STEFAN_BOLTZMANN * (Ts**4 - Ta**4) * 0.05 * 0.04, rtol=1e-9)


def test_radiation_terms_are_newton_linearisation():
    mesh = box_mesh((0.1, 0.1, 0.1), (2, 2, 2))
    rng = np.random.default_rng(3)
    T = 400.0 + 50.0 * rng.random(mesh.n_nodes)
    dT = rng.standard_normal(mesh.n_nodes)
    rad = th._radiation_surface(mesh, [2, 4], 0.6, 280.0)
    H, rhs = th.radiation_terms(mesh, [2, 4], 0.6, 280.0, T)
    # H is the Jacobian of the radiation residual R(T)
    step = 1e-3
    fd = (rad.residual(mesh.n_nodes, T + step * dT) - rad.residual(mesh.n_nodes, T - step * dT)) / (2 * step)
    assert np.abs(fd - H @ dT).max() < 1e-6 * np.abs(H @ dT).max()
    # at the linearisation point H T - rhs equals R(T)
    assert np.abs(H @ T - rhs - rad.residual(mesh.n_nodes, T)).max() < 1e-12 * np.abs(rhs).max()


def test_heat_balance_closes_with_every_condition():
    mesh = _distorted(box_mesh((0.1, 0.06, 0.04), (5, 3, 2)), 0.002)
    centroid_x = mesh.nodes[mesh.tets[:, :4], 0].mean(axis=1)
    mesh.tet_body[:] = np.where(centroid_x < 0.05, 1, 2)
    study = _study([
        {"kind": "fixed_temperature", "faces": _faces(1), "temperature": 320.0},
        {"kind": "heat_flow", "faces": _faces(5), "power": 3.0},
        {"kind": "heat_flux", "faces": _faces(6), "flux": 800.0},
        {"kind": "convection", "faces": _faces(3, 4), "coefficient": 15.0, "ambient_temperature": 295.0},
        {"kind": "radiation", "faces": _faces(2), "emissivity": 0.9, "ambient_temperature": 280.0},
        {"kind": "internal_heat", "bodies": {"by": "id", "ids": [2]}, "power": 5.0},
    ])
    system = th.assemble_thermal(mesh, study, {1: _mat(20.0), 2: _mat(150.0, name="b")})
    T = th.solve_steady(system)
    hb = th.heat_balance(system, T)
    kinds = [e["kind"] for e in hb.by_condition]
    assert kinds == ["fixed_temperature", "heat_flow", "heat_flux", "convection", "radiation", "internal_heat"]
    powers = {e["kind"]: e["power"] for e in hb.by_condition}
    assert np.isclose(powers["heat_flow"], 3.0, rtol=1e-13)
    assert np.isclose(powers["heat_flux"], 800.0 * 0.1 * 0.06, rtol=1e-13)
    assert np.isclose(powers["internal_heat"], 5.0, rtol=1e-13)
    print(f"balance: in {hb.power_in:.12f} W, out {hb.power_out:.12f} W, relative {hb.relative:.2e}")
    assert hb.relative < BALANCE_RTOL


def test_mms_convergence_rate():
    """Manufactured solution T = sin(pi x) sin(pi y) sin(pi z) on the unit cube: L2 error falls as h^3."""
    from fea.fem.elemgeom import tet_geometry
    from fea.fem.shape import tet10_shape, tet_rule

    k = 2.0
    errors = []
    for n in (2, 4, 8):
        mesh = box_mesh((1.0, 1.0, 1.0), (n, n, n))
        K = th.assemble_conductivity(mesh, {1: _mat(k)})
        pts, wts = tet_rule(24)
        N = tet10_shape(pts)
        _, wdet, xq = tet_geometry(mesh.nodes, mesh.tets, pts, wts)
        exact_q = np.prod(np.sin(np.pi * xq), axis=2)
        f = np.bincount(mesh.tets.ravel(), weights=((3 * np.pi**2 * k * exact_q * wdet) @ N).ravel(),
                        minlength=mesh.n_nodes)
        fixed = mesh.face_nodes([1, 2, 3, 4, 5, 6]).astype(np.int64)
        values = np.prod(np.sin(np.pi * mesh.nodes[fixed]), axis=1)
        system = th.ThermalSystem(n=mesh.n_nodes, K=K, f=f, fixed=fixed, fixed_values=values, nonlinear=False,
                                  K_linear=K, f_linear=f)
        T = th.solve_steady(system)
        err = np.sqrt(np.sum(((T[mesh.tets] @ N.T) - exact_q) ** 2 * wdet))
        errors.append(err)
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    print(f"MMS L2 errors {errors}, rates {rates}")
    assert rates[-1] > 2.8


# ------------------------------------------------------------ inputs, errors
def test_material_without_conductivity_raises_naming_it():
    mesh = box_mesh((0.1, 0.1, 0.1), (1, 1, 1))
    bare = Material(name="mystery_alloy", youngs_modulus=1e9, poisson_ratio=0.3, density=1000.0)
    with pytest.raises(InputError, match="mystery_alloy") as info:
        th.assemble_conductivity(mesh, {1: bare})
    assert info.value.code == "missing_property"
    with pytest.raises(InputError, match="mystery_alloy"):
        th.assemble_capacity(mesh, {1: bare})
    with pytest.raises(InputError, match="body 1"):
        th.assemble_conductivity(mesh, {2: _mat()})


def test_unresolved_selector_and_unanchored_problem():
    mesh = box_mesh((0.1, 0.1, 0.1), (1, 1, 1))
    named = _study([{"kind": "heat_flux", "faces": {"by": "name", "names": ["top"]}, "flux": 1.0}])
    with pytest.raises(InputError) as info:
        th.assemble_thermal(mesh, named, {1: _mat()})
    assert info.value.code == "unresolved_selector"
    floating = th.assemble_thermal(mesh, _study([{"kind": "heat_flux", "faces": _faces(1), "flux": 1.0}]), {1: _mat()})
    assert not floating.anchored
    with pytest.raises(InputError) as info:
        th.solve_steady(floating)
    assert info.value.code == "unanchored_thermal"


def test_disconnected_unanchored_body_is_reported():
    a = box_mesh((0.1, 0.1, 0.1), (1, 1, 1))
    b = box_mesh((0.1, 0.1, 0.1), (1, 1, 1), origin=(0.2, 0.0, 0.0), body=2)
    n = a.n_nodes
    mesh = Mesh(nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + n]),
                tet_body=np.concatenate([a.tet_body, b.tet_body]), tris=np.vstack([a.tris, b.tris + n]),
                tri_face=np.concatenate([a.tri_face, b.tri_face + 6]),
                tri_tet=np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]), tri_local=np.concatenate([a.tri_local, b.tri_local]))
    mesh.validate()
    system = th.assemble_thermal(mesh, _study([{"kind": "fixed_temperature", "faces": _faces(1), "temperature": 300.0},
                                               {"kind": "heat_flux", "faces": _faces(8), "flux": 10.0}]),
                                 {1: _mat(), 2: _mat()})
    assert system.floating_bodies == [2] and not system.anchored
    with pytest.raises(InputError, match=r"bodies \[2\]") as info:
        th.solve_steady(system)
    assert info.value.code == "unanchored_thermal"


def test_pluggable_solver_and_later_fixed_temperature_wins():
    mesh = box_mesh((0.1, 0.1, 0.1), (2, 2, 2))
    calls = []

    def solve(A, b):
        calls.append(A.shape)
        return spla.spsolve(A.tocsc(), b)

    system = th.assemble_thermal(mesh, _study([
        {"kind": "fixed_temperature", "faces": _faces(1), "temperature": 300.0},
        {"kind": "fixed_temperature", "faces": _faces(3), "temperature": 350.0}]), {1: _mat()})
    T = th.solve_steady(system, solve=solve)
    assert calls and system.notes and "overrides" in system.notes[0]
    shared = np.intersect1d(mesh.face_nodes(1), mesh.face_nodes(3))
    assert np.all(T[shared] == 350.0)
    assert np.all(T[np.setdiff1d(mesh.face_nodes(1), shared)] == 300.0)
    hb = th.heat_balance(system, T)
    assert hb.relative < BALANCE_RTOL


def test_project_amg_solver_plugs_in():
    """The pluggable ``solve`` accepts the solver engine's AMG-PCG (skipped until that engine is present)."""
    cpu = pytest.importorskip("fea.solvers.cpu")
    L, k, P = 0.2, 50.0, 100.0
    mesh = _distorted(box_mesh((L, 0.05, 0.04), (10, 3, 3)), 0.003)
    system = th.assemble_thermal(mesh, _study([
        {"kind": "fixed_temperature", "faces": _faces(1, 2), "temperature": 300.0},
        {"kind": "internal_heat", "power": P}]), {1: _mat(k)})

    def amg(A, b):
        return cpu.AmgPcgSolver(tol=1e-12).factorize(A).solve(b)

    T = th.solve_steady(system, solve=amg)
    x = mesh.nodes[:, 0]
    exact = 300.0 + P / (L * 0.05 * 0.04) / (2 * k) * x * (L - x)
    assert np.abs(T - exact).max() / exact.max() < 1e-9
    assert system.stats["residual"] < 1e-10


def test_orphan_nodes_and_zero_film_coefficient():
    base = box_mesh((0.1, 0.05, 0.05), (2, 1, 1))
    mesh = Mesh(nodes=np.vstack([base.nodes, [[5.0, 5.0, 5.0]]]), tets=base.tets, tet_body=base.tet_body, tris=base.tris,
                tri_face=base.tri_face, tri_tet=base.tri_tet, tri_local=base.tri_local)
    system = th.assemble_thermal(mesh, _study([
        {"kind": "fixed_temperature", "faces": _faces(1), "temperature": 310.0},
        {"kind": "heat_flux", "faces": _faces(2), "flux": 100.0}]), {1: _mat(20.0)})
    assert any("belong to no element" in n for n in system.notes)
    T = th.solve_steady(system)
    assert T[-1] == 310.0
    assert np.abs(T[:-1] - (310.0 + 100.0 * base.nodes[:, 0] / 20.0)).max() < 1e-10 * 310.0
    assert th.heat_balance(system, T).relative < BALANCE_RTOL
    still = th.assemble_thermal(base, _study([
        {"kind": "convection", "faces": _faces(2), "coefficient": 0.0, "ambient_temperature": 300.0}]), {1: _mat()})
    assert still.floating_bodies == [1] and not still.anchored


def test_a_conductivity_matrix_that_is_given_is_used_and_not_changed():
    """``conductivity=`` hands in a matrix assembled elsewhere (a GPU): the same system, and the caller's arrays stay as they were."""
    mesh, mats = box_mesh((0.2, 0.1, 0.1), (4, 2, 2)), {1: _mat()}
    study = _study([{"kind": "fixed_temperature", "faces": _faces(1), "temperature": 350.0},
                    {"kind": "convection", "faces": _faces(2), "coefficient": 25.0, "ambient_temperature": 300.0},
                    {"kind": "radiation", "faces": _faces(3), "emissivity": 0.8, "ambient_temperature": 300.0}])
    K = th.assemble_conductivity(mesh, mats)
    own, given = th.assemble_thermal(mesh, study, mats), th.assemble_thermal(mesh, study, mats, conductivity=K)
    assert (own.K != given.K).nnz == 0 and np.array_equal(own.f, given.f) and (own.K_linear != given.K_linear).nnz == 0
    assert np.array_equal(th.solve_steady(own), th.solve_steady(given))

    # in another order of columns, as a matrix from elsewhere may come: taken as the same matrix, and left as it came
    shuffled = sp.csr_matrix((K.data.copy(), K.indices.copy(), K.indptr.copy()), shape=K.shape)
    for row in range(K.shape[0]):
        span = slice(K.indptr[row], K.indptr[row + 1])
        shuffled.data[span], shuffled.indices[span] = shuffled.data[span][::-1], shuffled.indices[span][::-1]
    shuffled.has_sorted_indices = False
    before = shuffled.data.copy(), shuffled.indices.copy()
    again = th.assemble_thermal(mesh, study, mats, conductivity=shuffled)
    assert abs(again.K_linear - own.K_linear).max() == 0.0  # (K itself moves with the radiation of the last solve)
    assert np.array_equal(shuffled.data, before[0]) and np.array_equal(shuffled.indices, before[1])

    # it is the matrix that is used: twice the conductivity is twice the heat through a slab between two fixed temperatures
    slab = _study([{"kind": "fixed_temperature", "faces": _faces(1), "temperature": 350.0},
                   {"kind": "fixed_temperature", "faces": _faces(2), "temperature": 300.0}])
    one, two = (th.assemble_thermal(mesh, slab, mats, conductivity=factor * K) for factor in (1.0, 2.0))
    heat = [th.heat_balance(system, th.solve_steady(system)).power_in for system in (one, two)]
    assert heat[1] == pytest.approx(2.0 * heat[0], rel=1e-12) and heat[0] > 0.0
    with pytest.raises(InputError) as err:
        th.assemble_thermal(mesh, study, mats, conductivity=K[:-1, :-1])
    assert err.value.code == "bad_shape"
