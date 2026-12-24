"""Derived fields against hand-computed cases. Tolerance: 1e-12 relative unless stated."""

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.materials import get_material
from fea.core.results import ResultStep
from fea.core.testing import box_mesh
from fea.results import derive

MPA = 1e6
TOL = 1e-12


def close(a, b, scale=1.0):
    np.testing.assert_allclose(a, b, rtol=0, atol=TOL * scale)


def t6(xx=0.0, yy=0.0, zz=0.0, xy=0.0, yz=0.0, zx=0.0):
    return np.array([xx, yy, zz, xy, yz, zx], dtype=np.float64)


def check_frame(v):
    """Directions are orthonormal and right-handed."""
    v = np.asarray(v)
    eye = np.broadcast_to(np.eye(3), v.shape)
    close(np.swapaxes(v, -1, -2) @ v, eye)
    close(np.linalg.det(v), np.ones(v.shape[:-2]))


def test_uniaxial():
    s = t6(xx=100 * MPA)
    close(derive.von_mises(s), 100 * MPA, MPA)
    p, v = derive.principal_stresses(s)
    close(p, [100 * MPA, 0, 0], MPA)
    close(np.abs(v[:, 0]), [1, 0, 0])
    check_frame(v)
    close(derive.tresca(s), 100 * MPA, MPA)
    close(derive.max_shear(s), 50 * MPA, MPA)
    close(derive.hydrostatic(s), 100 * MPA / 3, MPA)
    close(derive.stress_triaxiality(s), 1.0 / 3.0)


def test_pure_shear():
    tau = 50 * MPA
    s = t6(xy=tau)
    close(derive.von_mises(s), np.sqrt(3.0) * tau, MPA)
    p, v = derive.principal_stresses(s)
    close(p, [tau, 0.0, -tau], MPA)
    r = 1 / np.sqrt(2)
    close(np.abs(v[:, 0]), [r, r, 0])  # 45 degrees in the xy plane
    close(np.abs(v[:, 1]), [0, 0, 1])
    close(np.abs(v[:, 2]), [r, r, 0])
    close(v[0, 2] * v[1, 2], -0.5)  # p3 direction is (1, -1, 0)/sqrt2
    check_frame(v)
    close(derive.tresca(s), 2 * tau, MPA)
    close(derive.max_shear(s), tau, MPA)
    close(derive.hydrostatic(s), 0.0, MPA)
    close(derive.stress_triaxiality(s), 0.0)


def test_repeated_eigenvalues():
    hyd = t6(-20 * MPA, -20 * MPA, -20 * MPA)
    p, v = derive.principal_stresses(hyd)
    close(p, [-20 * MPA] * 3, MPA)
    check_frame(v)
    close(derive.von_mises(hyd), 0.0, MPA)
    close(derive.tresca(hyd), 0.0, MPA)
    assert np.isnan(derive.stress_triaxiality(hyd))
    bi = t6(80 * MPA, 80 * MPA)
    p, v = derive.principal_stresses(bi)
    close(p, [80 * MPA, 80 * MPA, 0.0], MPA)
    close(np.abs(v[:, 2]), [0, 0, 1])
    check_frame(v)
    close(derive.von_mises(bi), 80 * MPA, MPA)
    # repeated pair in a rotated frame: (a, a, b) rotated
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    m = q @ np.diag([30.0, 30.0, -10.0]) @ q.T
    s = np.array([m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[1, 2], m[0, 2]])
    p, v = derive.principal_stresses(s)
    close(p, [30.0, 30.0, -10.0], 30.0)
    close(np.abs(v[:, 2]), np.abs(q[:, 2]))
    check_frame(v)


def test_rotated_general_tensor_batch():
    rng = np.random.default_rng(7)
    n = 2000
    q, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    lam = np.sort(rng.normal(scale=100 * MPA, size=(n, 3)), axis=1)[:, ::-1]
    m = q @ (lam[:, :, None] * np.swapaxes(q, 1, 2))
    s = np.stack([m[:, 0, 0], m[:, 1, 1], m[:, 2, 2], m[:, 0, 1], m[:, 1, 2], m[:, 0, 2]], axis=1)
    p, v = derive.principal_stresses(s)
    np.testing.assert_allclose(p, lam, rtol=0, atol=1e-12 * 100 * MPA * 10)  # 1e-11 of the scale
    check_frame(v)
    # each direction is an eigenvector: M v = lambda v
    mv = m @ v
    np.testing.assert_allclose(mv, v * p[:, None, :], rtol=0, atol=1e-6)  # Pa, on values ~1e8
    np.testing.assert_allclose(derive.tresca(s), lam[:, 0] - lam[:, 2], rtol=0, atol=1e-4)
    vm_principal = np.sqrt(0.5 * ((lam[:, 0] - lam[:, 1]) ** 2 + (lam[:, 1] - lam[:, 2]) ** 2 + (lam[:, 2] - lam[:, 0]) ** 2))
    np.testing.assert_allclose(derive.von_mises(s), vm_principal, rtol=1e-12)


def test_principal_values_without_directions_match():
    rng = np.random.default_rng(1)
    s = rng.normal(size=(500, 6))
    p1, v = derive.principal_stresses(s, directions=False)
    assert v is None
    p2, _ = derive.principal_stresses(s)
    np.testing.assert_allclose(p1, p2, rtol=0, atol=1e-13)


def test_safety_factor_cases():
    s = np.stack([t6(xx=100 * MPA), t6(xy=50 * MPA), t6(xx=-100 * MPA), t6()])
    sy = 250 * MPA
    vm = derive.safety_factor(s, sy)
    close(vm.values[:3], [2.5, 250 / (50 * np.sqrt(3)), 2.5])
    assert vm.values[3] == derive.SAFETY_FACTOR_CAP
    assert vm.node == 0 and abs(vm.minimum - 2.5) < TOL  # first of the two minima
    tr = derive.safety_factor(s, sy, criterion="tresca")
    close(tr.values[:3], [2.5, 2.5, 2.5])
    mp = derive.safety_factor(s, 400 * MPA, criterion="max_principal")
    close(mp.values[:2], [4.0, 8.0])
    assert mp.values[2] == derive.SAFETY_FACTOR_CAP  # pure compression, no tension
    mpc = derive.safety_factor(s, 400 * MPA, criterion="max_principal", compressive_strength=300 * MPA)
    close(mpc.values[:3], [4.0, 6.0, 3.0])
    assert mpc.node == 2
    per_node = derive.safety_factor(s, np.array([sy, np.nan, sy, sy]))
    assert np.isnan(per_node.values[1]) and per_node.node in (0, 2)
    with pytest.raises(InputError):
        derive.safety_factor(s, sy, criterion="rankine")
    assert derive.safety_factor(s, sy).to_dict()["unit"] == "1"


def test_strain_measures():
    e = t6(xy=1e-3)  # tensor shear: gamma_xy = 2e-3
    p, v = derive.principal_strains(e)
    close(p, [1e-3, 0, -1e-3], 1e-3)
    check_frame(v)
    close(derive.equivalent_strain(e), 2.0 / np.sqrt(3.0) * 1e-3, 1e-3)
    close(derive.max_shear_strain(e), 2e-3, 1e-3)
    # elastic uniaxial: equivalent strain with nu' = nu is sigma / E
    E, nu, sig = 210e9, 0.3, 100 * MPA
    eu = t6(sig / E, -nu * sig / E, -nu * sig / E)
    close(derive.equivalent_strain(eu, effective_poisson=nu), sig / E, 1e-3)
    close(derive.volumetric_strain(eu), (1 - 2 * nu) * sig / E, 1e-3)
    # strain energy density
    close(derive.strain_energy_density(t6(xx=sig), eu), 0.5 * sig**2 / E, 1e3)
    G = E / (2 * (1 + nu))
    tau = 40 * MPA
    close(derive.strain_energy_density(t6(xy=tau), t6(xy=tau / (2 * G))), tau**2 / (2 * G), 1e3)


def test_displacement_magnitude_and_shape_errors():
    close(derive.displacement_magnitude(np.array([[3.0, 4.0, 12.0]])), [13.0], 13)
    with pytest.raises(InputError):
        derive.von_mises(np.zeros((3, 5)))
    with pytest.raises(InputError):
        derive.displacement_magnitude(np.zeros((3, 2)))


def _step(mesh, kind="static"):
    rng = np.random.default_rng(0)
    n = mesh.n_nodes
    return ResultStep(index=1, kind=kind, value=1.0, node_fields={
        "displacement": rng.normal(size=(n, 3)) * 1e-4,
        "stress": rng.normal(size=(n, 6)) * 50 * MPA,
        "strain": rng.normal(size=(n, 6)) * 1e-4,
        "temperature": 300 + rng.random(n),
        "reaction_force": np.zeros((n, 3)),
    }, elem_fields={"stress_error": rng.random(mesh.n_tets)})


def test_field_names_resolve():
    mesh = box_mesh(divisions=(2, 2, 2))
    st = _step(mesh)
    mats = {1: get_material("steel")}
    names = derive.available_fields(st, materials=mats)
    for must in ("stress.von_mises", "stress.p1", "displacement.z", "displacement.magnitude", "safety_factor",
                 "safety_factor.max_principal", "temperature", "strain_energy_density", "stress_error"):
        assert must in names
    assert "heat_flux.x" not in names and "plastic_strain" not in names
    assert "safety_factor" not in derive.available_fields(st)  # no materials
    s = st.node_fields["stress"]
    close(derive.field(st, "stress.von_mises"), derive.von_mises(s), MPA)
    close(derive.field(st, "stress.p1"), derive.principal_values(s)[:, 0], MPA)
    close(derive.field(st, "stress.zx"), s[:, 5], MPA)
    close(derive.field(st, "displacement.z"), st.node_fields["displacement"][:, 2])
    close(derive.field(st, "displacement.magnitude"), np.linalg.norm(st.node_fields["displacement"], axis=1))
    close(derive.field(st, "safety_factor", mesh=mesh, materials=mats),
          np.minimum(250e6 / derive.von_mises(s), derive.SAFETY_FACTOR_CAP))
    assert derive.field(st, "stress").shape == (mesh.n_nodes, 6)
    assert derive.field(st, "stress_error").shape == (mesh.n_tets,)
    for name in names:  # every advertised name computes, with a unit and a label
        v = derive.field(st, name, mesh=mesh, materials=mats)
        info = derive.field_info(name)
        assert info["unit"] and info["label"] and v.shape[0] in (mesh.n_nodes, mesh.n_tets)
    with pytest.raises(InputError):
        derive.field(st, "stress.bogus")
    with pytest.raises(InputError):
        derive.field(st, "heat_flux.x")
    with pytest.raises(InputError):
        derive.field(st, "safety_factor")  # no mesh or materials


def test_field_info_units_and_modes():
    assert derive.field_info("stress.von_mises")["unit"] == "Pa"
    assert derive.field_info("displacement.z")["unit"] == "m"
    assert derive.field_info("temperature")["unit"] == "K"
    assert derive.field_info("heat_flux.magnitude")["unit"] == "W/m^2"
    assert derive.field_info("strain_energy_density")["unit"] == "J/m^3"
    assert derive.field_info("safety_factor")["unit"] == "1"
    assert derive.field_info("stress_error")["location"] == "element"
    mode = derive.field_info("displacement.magnitude", step_kind="mode")
    assert mode["scale"] == "relative" and "mass-normalised" in mode["unit"]
    with pytest.raises(InputError):
        derive.field_info("nope")


def test_mode_step_has_no_safety_factor():
    mesh = box_mesh(divisions=(1, 1, 1))
    st = _step(mesh, kind="mode")
    mats = {1: get_material("steel")}
    assert "safety_factor" not in derive.available_fields(st, materials=mats)
    with pytest.raises(InputError):
        derive.safety_factor_field(st, mesh, mats)


def test_node_property_takes_minimum_at_shared_nodes():
    from fea.core.mesh import Mesh

    a = box_mesh(divisions=(1, 1, 1))
    body = np.where(np.arange(a.n_tets) < 3, 1, 2).astype(np.int32)
    m = Mesh(nodes=a.nodes, tets=a.tets, tet_body=body, tris=a.tris, tri_face=a.tri_face, tri_tet=a.tri_tet, tri_local=a.tri_local)
    mats = {1: get_material("steel"), 2: get_material("aluminum_6061_t6")}
    sy = derive.node_property(m, mats, "yield_strength")
    only1 = np.setdiff1d(np.unique(m.tets[:3]), np.unique(m.tets[3:]))
    shared = np.intersect1d(np.unique(m.tets[:3]), np.unique(m.tets[3:]))
    assert shared.size and np.all(sy[only1] == 250e6)
    assert np.all(sy[shared] == 250e6)  # the weaker material governs a shared node
    only2 = np.setdiff1d(np.unique(m.tets[3:]), np.unique(m.tets[:3]))
    assert np.all(sy[only2] == 276e6)


def test_compute_fields_matches_field():
    mesh = box_mesh(divisions=(2, 2, 2))
    st = _step(mesh)
    mats = {1: get_material("steel")}
    names = derive.available_fields(st, materials=mats)
    many = derive.compute_fields(st, names, mesh=mesh, materials=mats)
    for name in names:
        np.testing.assert_array_equal(many[name], derive.field(st, name, mesh=mesh, materials=mats))


@pytest.mark.parametrize("component", range(6))
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_tensor_without_a_value_has_no_principal_values(component, value):
    """LAPACK fails for the whole array or returns finite wrong numbers when it is given NaN."""
    s = np.tile([5e6, 2e6, 1e6, 3e5, 2e5, 1e5], (4, 1)) * np.arange(1, 5)[:, None]
    good_values, good_directions = derive.principal_stresses(s)
    s[1, component] = value
    values, directions = derive.principal_stresses(s)
    assert np.isnan(values[1]).all() and np.isnan(directions[1]).all() and np.isnan(derive.principal_values(s)[1]).all()
    assert np.isnan(derive.tresca(s)[1])
    others = [0, 2, 3]
    np.testing.assert_array_equal(values[others], good_values[others])
    np.testing.assert_array_equal(directions[others], good_directions[others])
    np.testing.assert_allclose(derive.principal_values(s)[others], good_values[others], rtol=1e-12)
    assert np.isnan(derive.principal_values(s[1])).all()  # a single tensor
