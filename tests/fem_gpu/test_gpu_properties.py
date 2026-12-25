"""Properties of the GPU matrices: symmetry, null spaces, determinism, pattern reuse, outputs and errors."""

import numpy as np
import pytest
import scipy.sparse as sp
from gpu_helpers import (
    curved,
    peak_memory_hook,
    rel_diff,
    rigid_modes,
    straight_mesh,
    two_body_mesh,
    with_nodes,
)

from fea.core.errors import InputError, MeshError, SolverError
from fea.core.materials import Material, get_material
from fea.core.testing import box_mesh
from fea.fem.elemgeom import tet_geometry
from fea.fem.gpu import (
    GpuPattern,
    assemble_conductivity,
    assemble_geometric_stiffness,
    assemble_mass,
    assemble_stiffness,
    estimate_device_memory,
    release_device_memory,
)
from fea.fem.shape import tet10_shape, tet_rule

pytestmark = pytest.mark.gpu

#: Largest entry of K @ rigid mode, relative to (largest |K|) * (largest |mode|).
RIGID_TOL = {"float64": 1e-13, "float32": 2e-5}


@pytest.fixture(scope="module")
def mesh():
    return curved(box_mesh(size=(0.4, 0.3, 0.2), divisions=(5, 4, 3)))  # 360 elements


def _bitwise_symmetric(A: sp.csr_matrix) -> bool:
    return (A != A.T).nnz == 0


def _same_bits(A: sp.csr_matrix, B: sp.csr_matrix) -> bool:
    return np.array_equal(A.data, B.data) and np.array_equal(A.indices, B.indices) and np.array_equal(A.indptr, B.indptr)


# ----------------------------------------------------------------- structure
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_matrices_are_symmetric_sorted_csr(mesh, steel, dtype):
    stress = np.random.default_rng(1).normal(size=(mesh.n_tets, 4, 6)) * 1e6
    matrices = {
        "stiffness": assemble_stiffness(mesh, steel, dtype=dtype),
        "mass": assemble_mass(mesh, steel, dtype=dtype),
        "conductivity": assemble_conductivity(mesh, steel, dtype=dtype),
        "geometric": assemble_geometric_stiffness(mesh, stress, dtype=dtype),
    }
    for name, A in matrices.items():
        assert A.format == "csr" and A.dtype == np.dtype(dtype), name
        assert A.indices.dtype == np.int32 and A.indptr.dtype == np.int32, name
        assert _bitwise_symmetric(A), f"{name} is not bitwise symmetric"
        check = A.copy()
        check.has_sorted_indices = False
        check.sort_indices()
        assert np.array_equal(check.indices, A.indices), f"{name} indices are not sorted"
        assert sp.triu(A, 1).nnz == sp.tril(A, -1).nnz > 0, f"{name} does not hold both triangles"
        dense = A.toarray()
        assert np.array_equal(dense, dense.T)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("shape", ["straight", "curved"])
def test_rigid_body_modes_are_in_the_null_space(steel, dtype, shape):
    mesh = box_mesh(size=(0.4, 0.3, 0.2), divisions=(5, 4, 3))
    if shape == "curved":
        mesh = curved(mesh)
    K = assemble_stiffness(mesh, steel, dtype=dtype)
    R = rigid_modes(mesh.nodes)
    residual = abs(K.astype(np.float64) @ R).max() / (abs(K).max() * abs(R).max())
    assert residual < RIGID_TOL[dtype]
    # and nothing else is: a stretch stores energy
    stretch = np.zeros(mesh.n_dof)
    stretch[0::3] = mesh.nodes[:, 0]
    assert stretch @ (K.astype(np.float64) @ stretch) > 1e-3 * abs(K).max() * 1e-3


def test_constant_temperature_is_in_the_conductivity_null_space(mesh, steel):
    C = assemble_conductivity(mesh, steel)
    assert abs(C @ np.ones(mesh.n_nodes)).max() < 1e-13 * abs(C).max()


def test_stiffness_energy_of_uniform_strain(steel):
    """u = (e x, 0, 0) on the straight box: U = 1/2 (lambda + 2 mu) e^2 V, exact for TET10."""
    mesh = straight_mesh()
    K = assemble_stiffness(mesh, steel)
    e = 1e-3
    u = np.zeros(mesh.n_dof)
    u[0::3] = e * mesh.nodes[:, 0]
    mat = steel[1]
    exact = 0.5 * (mat.lame_lambda + 2.0 * mat.shear_modulus) * e**2 * (0.3 * 0.2 * 0.25)
    assert 0.5 * u @ (K @ u) == pytest.approx(exact, rel=1e-12)


# -------------------------------------------------------------------- mass
def test_mass_totals(mesh, steel):
    rho = steel[1].density
    _, wdet, _ = tet_geometry(mesh.nodes, mesh.tets, *tet_rule(15))
    total = rho * wdet.sum()
    M = assemble_mass(mesh, steel)
    ones = np.zeros(mesh.n_dof)
    ones[1::3] = 1.0  # rigid translation in y
    assert ones @ (M @ ones) == pytest.approx(total, rel=1e-12)
    L = assemble_mass(mesh, steel, lumped=True)
    assert L.nnz == mesh.n_dof and np.array_equal(L.indices, np.arange(mesh.n_dof))
    assert L.data.min() > 0.0
    assert L.data.sum() == pytest.approx(3.0 * total, rel=1e-12)


def test_lumped_mass_is_hrz(mesh, steel):
    """Independent NumPy HRZ: diagonal of the consistent element mass scaled to the element mass."""
    points, weights = tet_rule(15)
    _, wdet, _ = tet_geometry(mesh.nodes, mesh.tets, points, weights)
    N = tet10_shape(points)
    diag = np.einsum("eq,qa->ea", wdet, N * N)
    nodal = steel[1].density * wdet.sum(axis=1, keepdims=True) * diag / diag.sum(axis=1, keepdims=True)
    expected = np.bincount(mesh.tets.ravel(), weights=nodal.ravel(), minlength=mesh.n_nodes)
    L = assemble_mass(mesh, steel, lumped=True)
    assert np.allclose(L.diagonal(), np.repeat(expected, 3), rtol=1e-12, atol=0.0)


def test_full_blocks_share_the_stiffness_pattern(mesh, steel):
    K = assemble_stiffness(mesh, steel)
    M = assemble_mass(mesh, steel)
    Mf = assemble_mass(mesh, steel, full_blocks=True)
    assert np.array_equal(Mf.indices, K.indices) and np.array_equal(Mf.indptr, K.indptr)
    assert abs(Mf - M).max() == 0.0
    stress = np.array([2e6, -1e6, 0.5e6, 0.3e6, -0.2e6, 0.1e6])
    G = assemble_geometric_stiffness(mesh, stress)
    Gf = assemble_geometric_stiffness(mesh, stress, full_blocks=True)
    assert np.array_equal(Gf.indices, K.indices) and abs(Gf - G).max() == 0.0


# --------------------------------------------------------- geometric stiffness
def test_geometric_stiffness_of_uniform_stress(mesh):
    """u_y = x under uniform sigma_xx: u^T K_g u = sigma_xx * V; tension is positive."""
    sxx = 3e6
    G = assemble_geometric_stiffness(mesh, np.array([sxx, 0, 0, 0, 0, 0.0]))
    _, wdet, _ = tet_geometry(mesh.nodes, mesh.tets, *tet_rule(4))
    u = np.zeros(mesh.n_dof)
    u[1::3] = mesh.nodes[:, 0]
    assert u @ (G @ u) == pytest.approx(sxx * wdet.sum(), rel=1e-12)
    # shear stress couples x and y gradients: u_z = x + y under sigma_xy gives 2 * sigma_xy * V
    sxy = -1e6
    G = assemble_geometric_stiffness(mesh, np.array([0, 0, 0, sxy, 0, 0.0]))
    u = np.zeros(mesh.n_dof)
    u[2::3] = mesh.nodes[:, 0] + mesh.nodes[:, 1]
    assert u @ (G @ u) == pytest.approx(2.0 * sxy * wdet.sum(), rel=1e-12)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_geometric_stiffness_matches_cpu_module(mesh, dtype):
    cpu = pytest.importorskip("fea.fem.geometric")
    stress = np.random.default_rng(7).normal(size=(mesh.n_tets, 4, 6)) * 1e6
    reference = cpu.assemble_geometric_stiffness(mesh, stress)
    G = assemble_geometric_stiffness(mesh, stress, dtype=dtype)
    assert rel_diff(G, reference) < (1e-12 if dtype == "float64" else 5e-6)
    assert np.array_equal(G.indices, reference.indices) and np.array_equal(G.indptr, reference.indptr)


def test_stress_shapes(mesh):
    uniform = np.array([1e6, 2e6, 3e6, 4e5, 5e5, 6e5])
    a = assemble_geometric_stiffness(mesh, uniform)
    b = assemble_geometric_stiffness(mesh, np.broadcast_to(uniform, (mesh.n_tets, 1, 6)))
    c = assemble_geometric_stiffness(mesh, np.broadcast_to(uniform, (mesh.n_tets, 4, 6)).copy())
    assert _same_bits(a, b) and _same_bits(a, c)
    with pytest.raises(InputError):
        assemble_geometric_stiffness(mesh, np.zeros((mesh.n_tets, 3, 6)))
    with pytest.raises(InputError):
        assemble_geometric_stiffness(mesh, np.zeros(5))


# ------------------------------------------------------------- determinism
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_two_runs_are_bit_identical(mesh, steel, dtype):
    """The gather adds element entries in one fixed order, so reruns agree to the last bit."""
    first = assemble_stiffness(mesh, steel, dtype=dtype, chunk_elements=100)  # 4 chunks
    for _ in range(3):
        assert _same_bits(first, assemble_stiffness(mesh, steel, dtype=dtype, chunk_elements=100))
    m1 = assemble_mass(mesh, steel, dtype=dtype)
    c1 = assemble_conductivity(mesh, steel, dtype=dtype)
    assert _same_bits(m1, assemble_mass(mesh, steel, dtype=dtype))
    assert _same_bits(c1, assemble_conductivity(mesh, steel, dtype=dtype))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_result_does_not_depend_on_the_chunk_size(mesh, steel, dtype):
    reference = assemble_stiffness(mesh, steel, dtype=dtype)  # one chunk
    for chunk in (1, 7, 64, 359):
        assert _same_bits(reference, assemble_stiffness(mesh, steel, dtype=dtype, chunk_elements=chunk)), chunk


def test_larger_mesh_is_deterministic_and_symmetric(steel):
    """About 20k elements: many gather threads per block row, where an atomic scatter would reorder sums."""
    mesh = curved(box_mesh(divisions=(15, 15, 15)))
    pattern = GpuPattern.build(mesh, chunk_elements=4096)
    try:
        a = assemble_stiffness(mesh, steel, pattern=pattern)
        b = assemble_stiffness(mesh, steel, pattern=pattern)
        c = assemble_stiffness(mesh, steel)
    finally:
        pattern.free()
    assert _same_bits(a, b) and _same_bits(a, c)
    assert _bitwise_symmetric(a)
    R = rigid_modes(mesh.nodes)
    assert abs(a @ R).max() / (abs(a).max() * abs(R).max()) < 1e-13


# ------------------------------------------------------------ pattern reuse
def test_pattern_is_reused_for_new_coordinates_and_materials(mesh, steel):
    pattern = GpuPattern.build(mesh, chunk_elements=128)
    try:
        assert pattern.n_tets == mesh.n_tets and pattern.n_nodes == mesh.n_nodes and pattern.nbytes > 0
        stats: dict = {}
        K = assemble_stiffness(mesh, steel, pattern=pattern, stats=stats)
        assert "pattern_s" not in stats and stats["nnz"] == K.nnz == 9 * pattern.n_blocks
        assert _same_bits(K, assemble_stiffness(mesh, steel))
        # a design variant: same connectivity, moved nodes, another material
        variant = with_nodes(mesh, mesh.nodes * np.array([1.1, 0.9, 1.05]) + 0.01)
        aluminum = {1: get_material("aluminum_6061_t6")}
        Kv = assemble_stiffness(variant, aluminum, pattern=pattern)
        assert _same_bits(Kv, assemble_stiffness(variant, aluminum))
        assert rel_diff(Kv, K) > 0.1
        # every operator runs on the same pattern
        assert _same_bits(assemble_mass(variant, aluminum, pattern=pattern), assemble_mass(variant, aluminum))
        assert _same_bits(assemble_conductivity(variant, aluminum, pattern=pattern), assemble_conductivity(variant, aluminum))
        assert _same_bits(assemble_mass(mesh, steel, lumped=True, pattern=pattern), assemble_mass(mesh, steel, lumped=True))
        # a different connectivity is refused
        other = box_mesh(size=(0.4, 0.3, 0.2), divisions=(5, 4, 2))
        with pytest.raises(InputError) as err:
            assemble_stiffness(other, steel, pattern=pattern)
        assert err.value.code == "pattern_mismatch"
        permuted = with_nodes(mesh, mesh.nodes)
        permuted.tets = np.ascontiguousarray(mesh.tets[::-1])
        with pytest.raises(InputError):
            assemble_stiffness(permuted, steel, pattern=pattern)
    finally:
        pattern.free()
    with pytest.raises(InputError):
        assemble_stiffness(mesh, steel, pattern=pattern)  # freed


def test_pattern_layouts(mesh):
    pattern = GpuPattern.build(mesh)
    try:
        n, nb = mesh.n_nodes, pattern.n_blocks
        # the node pattern is the element connectivity graph
        rows = np.repeat(mesh.tets, 10, axis=1).ravel()
        cols = np.tile(mesh.tets, (1, 10)).ravel()
        graph = sp.coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n)).tocsr()
        graph.sort_indices()
        indptr, indices = (a.get() for a in pattern.csr_structure("node"))
        assert nb == graph.nnz and np.array_equal(indptr, graph.indptr) and np.array_equal(indices, graph.indices)
        for layout, block in (("full3", np.ones((3, 3))), ("diag3", np.eye(3))):
            expected = sp.kron(graph, block, format="csr")
            expected.sort_indices()
            indptr, indices = (a.get() for a in pattern.csr_structure(layout))
            assert pattern.nnz(layout) == expected.nnz and pattern.shape(layout) == expected.shape
            assert np.array_equal(indptr, expected.indptr) and np.array_equal(indices, expected.indices)
    finally:
        pattern.free()


# ------------------------------------------------------------------ outputs
def test_cupy_output_stays_on_the_device(mesh, steel):
    import cupy as cp
    import cupyx.scipy.sparse as csp

    from fea.core.gpu import resolve_device

    card = resolve_device()
    host = assemble_stiffness(mesh, steel)
    for dtype in ("float64", "float32"):
        K = assemble_stiffness(mesh, steel, out="cupy", dtype=dtype)
        assert isinstance(K, csp.csr_matrix) and K.dtype == np.dtype(dtype)
        assert K.data.device.id == card
        assert K.has_canonical_format
        back = K.get()
        assert np.array_equal(back.indices, host.indices) and np.array_equal(back.indptr, host.indptr)
        if dtype == "float64":
            assert np.array_equal(back.data, host.data)
        with cp.cuda.Device(K.data.device.id):
            x = cp.ones(mesh.n_dof, dtype=K.dtype)
            assert float(abs(K @ x).max()) < 1e-4 * float(abs(K.data).max())  # translations
        del K, x
    # the explicit device forms resolve to the same card
    for device in (card, f"cuda:{card}"):
        assert _same_bits(host, assemble_stiffness(mesh, steel, device=device))


def test_float32_keeps_precision_far_from_the_origin(steel):
    """Element coordinates are differenced in float64 first, so a 1 cm part at 10 km still assembles."""
    part = curved(box_mesh(size=(0.01, 0.01, 0.01), divisions=(4, 4, 4)))
    far = with_nodes(part, part.nodes + 1.0e4)
    k64 = assemble_stiffness(far, steel)
    k32 = assemble_stiffness(far, steel, dtype="float32")
    assert rel_diff(k32, k64) < 5e-6


# ------------------------------------------------------------------- errors
def test_input_errors(mesh, steel):
    with pytest.raises(InputError) as err:
        assemble_stiffness(two_body_mesh(), steel)
    assert err.value.code == "missing_material" and err.value.details == {"body": 2}
    no_k = {1: Material(name="rock", youngs_modulus=5e10, poisson_ratio=0.2, density=2500.0)}
    with pytest.raises(InputError) as err:
        assemble_conductivity(mesh, no_k)
    assert err.value.code == "missing_property"
    with pytest.raises(InputError):
        assemble_stiffness(mesh, steel, dtype="float16")
    with pytest.raises(InputError):
        assemble_stiffness(mesh, steel, out="torch")
    with pytest.raises(InputError):
        assemble_stiffness(mesh, steel, device=99)
    with pytest.raises(InputError):
        assemble_stiffness(mesh, steel, rule_points=5)
    with pytest.raises(InputError):
        assemble_stiffness(mesh, steel, rule=(np.zeros((4, 2)), np.ones(4)))


def test_inverted_element_is_reported(steel):
    mesh = straight_mesh()
    bad = with_nodes(mesh, mesh.nodes)
    bad.tets = mesh.tets.copy()
    bad.tets[3] = bad.tets[3][[0, 2, 1, 3, 6, 5, 4, 7, 9, 8]]  # swap two corners: negative Jacobian
    with pytest.raises(MeshError) as err:
        assemble_stiffness(bad, steel)
    assert err.value.code == "inverted_elements" and "1 elements" in err.value.message


def test_mesh_that_does_not_fit_raises_solver_error(mesh, steel):
    with pytest.raises(SolverError) as err:
        assemble_stiffness(mesh, steel, memory_limit=10_000)
    assert err.value.code == "gpu_out_of_memory"
    assert err.value.details["needed_bytes"] > err.value.details["available_bytes"] == 10_000
    pattern = GpuPattern.build(mesh)
    try:
        with pytest.raises(SolverError) as err:
            assemble_stiffness(mesh, steel, pattern=pattern, memory_limit=10_000)
        assert err.value.code == "gpu_out_of_memory" and err.value.details["nnz"] == 9 * pattern.n_blocks
    finally:
        pattern.free()
    # 60 million elements in float64 is beyond one 48 GB card
    big = estimate_device_memory(60_000_000, 82_000_000)
    assert big.peak_bytes > 48 * 2**30


def test_memory_estimate_bounds_the_measured_use(steel):
    """About 48k elements: the estimate must cover the measured high-water mark without being wildly high."""
    mesh = box_mesh(divisions=(20, 20, 20))
    release_device_memory()
    for dtype in ("float64", "float32"):
        with peak_memory_hook() as hook:
            K = assemble_stiffness(mesh, steel, out="cupy", dtype=dtype)
        nnz = K.nnz
        del K
        release_device_memory()
        a_priori = estimate_device_memory(mesh.n_tets, mesh.n_nodes, dtype=dtype)
        exact = estimate_device_memory(mesh.n_tets, mesh.n_nodes, dtype=dtype, n_blocks=nnz // 9)
        assert exact.nnz == nnz and a_priori.nnz >= nnz
        assert hook.peak <= 1.05 * exact.peak_bytes <= 1.05 * a_priori.peak_bytes
        assert a_priori.peak_bytes <= 2.0 * hook.peak


def test_import_is_lazy_and_quiet():
    """Importing the package loads neither Warp nor CuPy, and the first assembly prints nothing to stdout."""
    import subprocess
    import sys
    from pathlib import Path

    src = Path(__file__).resolve().parents[2] / "src"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import fea.fem.gpu as g;"
        "assert 'warp' not in sys.modules and 'cupy' not in sys.modules;"
        "from fea.core.testing import box_mesh; from fea.core.materials import get_material;"
        "K = g.assemble_stiffness(box_mesh(), {1: get_material('steel')});"
        "assert 'warp' in sys.modules and K.shape == (375, 375)"
    )
    run = subprocess.run([sys.executable, "-c", code, str(src)], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
    assert run.stdout == ""  # an MCP stdio server shares stdout with the protocol


def test_runs_on_the_other_card_too(steel):
    """Device 0 (the display card) gives the same bits as the default compute card."""
    import warp as wp

    if wp.get_cuda_device_count() < 2:
        pytest.skip("this test compares card 0 with card 1 and needs two CUDA devices; this machine has one")
    mesh = curved(straight_mesh())
    assert _same_bits(assemble_stiffness(mesh, steel, device=0), assemble_stiffness(mesh, steel, device=1))
    release_device_memory(0)
