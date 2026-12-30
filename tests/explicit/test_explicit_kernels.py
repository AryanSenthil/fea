"""The internal-force kernels against a stiffness matrix and against closed-form finite-strain stresses."""

import numpy as np
import pytest
from explicit_cases import material, rotation, skfem_matrices

from fea.core.errors import InputError, NotSupportedError
from fea.core.testing import box_mesh
from fea.explicit import ExplicitOptions, internal_forces

pytestmark = pytest.mark.gpu

MAT = material(E=200e9, nu=0.3, rho=7800.0)
E = MAT.youngs_modulus

#: Relative error allowed between the kernel's nodal forces and K u.
FORCE_TOL = {"float64": 1e-11, "float32": 2e-5}
#: Spurious stress allowed under a rigid rotation, as a fraction of Young's modulus.
ROTATION_TOL = {"float64": 1e-12, "float32": 2e-6}


def smooth_field(mesh, amplitude):
    x = mesh.nodes / np.ptp(mesh.nodes, axis=0).max()
    u = np.column_stack([np.sin(2 * x[:, 1]) + x[:, 2] ** 2, np.cos(3 * x[:, 0]) * x[:, 2], x[:, 0] * x[:, 1] + np.sin(x[:, 2])])
    return amplitude * u


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_linear_internal_force_equals_stiffness_times_displacement(dtype):
    mesh = box_mesh((0.1, 0.08, 0.06), (3, 2, 2))
    stiff, _ = skfem_matrices(mesh, MAT)
    u = smooth_field(mesh, 1e-5)
    f, _ = internal_forces(mesh, {1: MAT}, u, dtype=dtype)
    expect = (stiff @ u.reshape(-1)).reshape(-1, 3)
    assert np.abs(f - expect).max() / np.abs(expect).max() < FORCE_TOL[dtype]


@pytest.mark.parametrize("model", ["neo_hookean", "svk"])
def test_finite_strain_kernels_reduce_to_linear_elasticity_at_small_strain(model):
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    stiff, _ = skfem_matrices(mesh, MAT)
    u = smooth_field(mesh, 1e-9)  # strains of about 1e-7: the nonlinear terms are of relative size 1e-7
    f, _ = internal_forces(mesh, {1: MAT}, u, options=ExplicitOptions(material_model=model))
    expect = (stiff @ u.reshape(-1)).reshape(-1, 3)
    assert np.abs(f - expect).max() / np.abs(expect).max() < 1e-5


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("model", ["neo_hookean", "svk"])
def test_large_rigid_rotation_gives_no_stress(model, dtype):
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    rot = rotation((1.0, 2.0, -0.5), np.deg2rad(137.0))
    u = mesh.nodes @ rot.T - mesh.nodes + np.array([0.02, -0.01, 0.03])
    f, stress = internal_forces(mesh, {1: MAT}, u, dtype=dtype, options=ExplicitOptions(material_model=model))
    assert np.abs(stress).max() / E < ROTATION_TOL[dtype]
    force_scale = E * 0.06 * 0.08  # the force a strain of one would need on the smallest face
    assert np.abs(f).max() / force_scale < ROTATION_TOL[dtype]


def test_small_strain_kernel_is_not_rotation_safe():
    """The linear model reads a rotation as strain: this is why the finite-strain kernels exist."""
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    rot = rotation((0.0, 0.0, 1.0), np.deg2rad(20.0))
    _, stress = internal_forces(mesh, {1: MAT}, mesh.nodes @ rot.T - mesh.nodes)
    assert np.abs(stress).max() / E > 0.05  # E (1 - cos 20 deg) is about 0.06 E


@pytest.mark.parametrize("model", ["neo_hookean", "svk"])
def test_stretch_then_rotation_matches_the_closed_form_cauchy_stress(model):
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    lam, mu = MAT.lame_lambda, MAT.shear_modulus
    stretch = np.diag([1.25, 0.9, 1.1])
    rot = rotation((0.3, -1.0, 0.7), np.deg2rad(75.0))
    f_grad = rot @ stretch
    u = mesh.nodes @ f_grad.T - mesh.nodes
    _, stress = internal_forces(mesh, {1: MAT}, u, options=ExplicitOptions(material_model=model))
    j = np.linalg.det(f_grad)
    if model == "neo_hookean":
        sigma = (mu * (f_grad @ f_grad.T - np.eye(3)) + lam * np.log(j) * np.eye(3)) / j
    else:
        green = 0.5 * (f_grad.T @ f_grad - np.eye(3))
        sigma = f_grad @ (lam * np.trace(green) * np.eye(3) + 2 * mu * green) @ f_grad.T / j
    expect = np.array([sigma[0, 0], sigma[1, 1], sigma[2, 2], sigma[0, 1], sigma[1, 2], sigma[0, 2]])
    np.testing.assert_allclose(stress, np.tile(expect, (mesh.n_nodes, 1)), rtol=0, atol=1e-11 * E)


def test_uniform_stress_gives_no_force_inside_the_body():
    """Patch test: a homogeneous deformation leaves interior nodes in balance."""
    mesh = box_mesh((0.1, 0.1, 0.1), (3, 3, 3))
    f_grad = np.eye(3) + np.array([[0.02, 0.01, 0.0], [-0.005, -0.01, 0.004], [0.0, 0.003, 0.015]])
    u = mesh.nodes @ f_grad.T - mesh.nodes
    interior = np.setdiff1d(np.arange(mesh.n_nodes), np.unique(mesh.tris))
    for model in ("linear", "neo_hookean", "svk"):
        f, _ = internal_forces(mesh, {1: MAT}, u, options=ExplicitOptions(material_model=model))
        assert np.abs(f[interior]).max() / np.abs(f).max() < 1e-11


def test_internal_forces_takes_the_plastic_model_and_refuses_bad_input():
    mesh = box_mesh((0.1, 0.1, 0.1), (1, 1, 1))
    plastic = material(yield_strength=250e6)
    # the plastic model is one step of its law and comes with the state the step ends in (test_internal_forces_plastic.py);
    # the elastic models keep their two results
    j2 = ExplicitOptions(material_model="j2")
    forces, stress, state = internal_forces(mesh, {1: plastic}, np.zeros((mesh.n_nodes, 3)), options=j2)
    assert forces.shape == (mesh.n_nodes, 3) and stress.shape == (mesh.n_nodes, 6)
    assert not forces.any() and not stress.any() and not state.plastic_strain.any() and not state.elastic_shape.any()
    assert len(internal_forces(mesh, {1: plastic}, np.zeros((mesh.n_nodes, 3)))) == 2
    with pytest.raises(NotSupportedError):  # what it does not build for that model is refused by name
        internal_forces(mesh, {1: plastic}, np.zeros((mesh.n_nodes, 3)), options=j2, velocity=np.zeros((mesh.n_nodes, 3)))
    with pytest.raises(InputError):
        internal_forces(mesh, {1: MAT}, np.zeros(5))
    with pytest.raises(InputError):
        internal_forces(mesh, {1: MAT}, np.zeros((mesh.n_nodes, 3)), options=ExplicitOptions(material_model="rubber"))
    # a precision that is none of the two, as a run refuses it (any other name was computed in single precision)
    for name in ("double", "float", "Float64", "float16"):
        with pytest.raises(InputError, match="dtype must be 'float32' or 'float64'"):
            internal_forces(mesh, {1: MAT}, np.zeros((mesh.n_nodes, 3)), dtype=name)


WIDE_KERNEL = """
import sys; sys.path.insert(0, sys.argv[1])
from fea.core import gpu
from fea.explicit.kernels import kernels

wp = gpu.warp(cpu_only=True)
single = kernels("float32")
names = [f"fea_explicit_float32_element_{heat}0{peak}_wide" for heat in (0, 1) for peak in (0, 1)]
assert not any(wp.get_module(name).kernels for name in names), "kernels() defined a kernel that no run uses"
kernel = single.wide_kernel(False, True)
assert kernel is single.wide_kernel(False, True) and kernel is not single.element_kernels[False, False, True]
assert [len(wp.get_module(name).kernels) for name in names] == [0, 1, 0, 0]
double = kernels("float64")
assert all(double.wide_kernel(heat, peak) is double.element_kernels[heat, False, peak] for heat in (False, True) for peak in (False, True))
"""


def test_the_kernel_of_a_plastic_step_is_defined_at_its_first_use():
    """In single precision a step of the plastic model through ``internal_forces`` has an element kernel of its own
    (it reads the change of displacement in double precision), by thermal strain and by the highest stress: four
    kernels that no run uses. Defining the kernels of a precision defines none of them, and asking for one defines
    that one, once. (Defined with the others, the four cost every single-precision process 0.03 s: measured as 0.125 s
    against 0.093 s for the definition of the single-precision kernels, the mean of 12 processes each.) In double
    precision the kernels of the time loop read the change in double precision themselves, and are the ones used."""
    import subprocess
    import sys
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "src"
    done = subprocess.run([sys.executable, "-c", WIDE_KERNEL, str(src)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
