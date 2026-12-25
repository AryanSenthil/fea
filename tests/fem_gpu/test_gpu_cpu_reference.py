"""GPU matrices against the CPU reference assembly: identical sparsity, values to 1e-12 (float64)."""

import numpy as np
import pytest
from gpu_helpers import curved, rel_diff, straight_mesh, two_body_mesh

from fea.core.testing import box_mesh
from fea.fem.gpu import (
    assemble_capacity,
    assemble_conductivity,
    assemble_mass,
    assemble_stiffness,
    element_matrices,
)

pytestmark = pytest.mark.gpu

cpu = pytest.importorskip("fea.fem.assembly")

#: Largest |difference| / largest |reference| allowed against the CPU reference.
TOL = {"float64": 1e-12, "float32": 5e-6}
MESHES = {
    "straight": straight_mesh,
    "curved": lambda: curved(straight_mesh()),
    "two_bodies": two_body_mesh,
    "curved_3k": lambda: curved(box_mesh(size=(0.5, 0.4, 0.3), divisions=(9, 8, 7))),  # 3024 elements
}


@pytest.fixture(scope="module", params=sorted(MESHES))
def mesh(request):
    return MESHES[request.param]()


def _same_pattern(a, b) -> bool:
    return a.shape == b.shape and np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_stiffness_matches_cpu_reference(mesh, two_materials, dtype):
    reference = cpu.assemble_stiffness(mesh, two_materials)
    K = assemble_stiffness(mesh, two_materials, dtype=dtype)
    assert _same_pattern(K, reference)
    assert rel_diff(K, reference) < TOL[dtype]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_element_stiffness_matches_cpu_reference(mesh, two_materials, dtype):
    reference = cpu.element_stiffness(mesh, two_materials)
    ours = element_matrices(mesh, "stiffness", materials=two_materials, dtype=dtype)
    assert rel_diff(ours, reference) < TOL[dtype]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("lumped", [False, True])
def test_mass_matches_cpu_reference(mesh, two_materials, dtype, lumped):
    reference = cpu.assemble_mass(mesh, two_materials, lumped=lumped)
    M = assemble_mass(mesh, two_materials, dtype=dtype, lumped=lumped)
    assert _same_pattern(M, reference)
    assert rel_diff(M, reference) < TOL[dtype]


def test_mass_with_the_calculix_rule_matches_cpu_reference(mesh, two_materials):
    reference = cpu.assemble_mass(mesh, two_materials, rule_points=4)
    M = assemble_mass(mesh, two_materials, rule_points=4)
    assert _same_pattern(M, reference) and rel_diff(M, reference) < TOL["float64"]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_conductivity_matches_cpu_thermal_module(mesh, two_materials, dtype):
    thermal = pytest.importorskip("fea.fem.thermal")
    reference = thermal.assemble_conductivity(mesh, two_materials)
    C = assemble_conductivity(mesh, two_materials, dtype=dtype)
    assert _same_pattern(C, reference)
    assert rel_diff(C, reference) < TOL[dtype]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_heat_capacity_matches_cpu_thermal_module(mesh, two_materials, dtype):
    thermal = pytest.importorskip("fea.fem.thermal")
    reference = thermal.assemble_capacity(mesh, two_materials)
    C = assemble_capacity(mesh, two_materials, dtype=dtype)
    assert _same_pattern(C, reference) and C.shape == (mesh.n_nodes, mesh.n_nodes)
    assert rel_diff(C, reference) < TOL[dtype]
    # all entries summed are the heat the mesh takes per kelvin: with one material, c_p times its mass
    one = dict.fromkeys(two_materials, two_materials[1])
    mass = assemble_mass(mesh, one, lumped=True).sum() / 3.0
    assert assemble_capacity(mesh, one, dtype=dtype).sum() == pytest.approx(one[1].specific_heat * mass, rel=10 * TOL[dtype])


def test_heat_capacity_with_the_calculix_rule_and_what_it_refuses(mesh, two_materials):
    thermal = pytest.importorskip("fea.fem.thermal")
    from fea.core.errors import InputError

    reference = thermal.assemble_capacity(mesh, two_materials, rule_points=4)
    C = assemble_capacity(mesh, two_materials, rule_points=4)
    assert _same_pattern(C, reference) and rel_diff(C, reference) < TOL["float64"]
    for value, code in ((None, "missing_property"), (0.0, "invalid_property")):
        bad = {**two_materials, 1: two_materials[1].model_copy(update={"specific_heat": value})}
        with pytest.raises(InputError) as gpu_error:
            assemble_capacity(mesh, bad)
        with pytest.raises(InputError) as cpu_error:
            thermal.assemble_capacity(mesh, bad)
        assert gpu_error.value.code == cpu_error.value.code == code and str(gpu_error.value) == str(cpu_error.value)
