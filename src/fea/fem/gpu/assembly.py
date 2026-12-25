"""GPU assembly of TET10 global matrices: stiffness, mass, conductivity, heat capacity and geometric stiffness.

Each call runs, per chunk of elements, one geometry kernel (Jacobians and physical gradients at the
quadrature points), one element kernel, and one gather that adds the element entries into the CSR
values through a ``GpuPattern``. Elements are isoparametric (curved edges are honoured).

Degrees of freedom: structural dof = 3 * node + component; thermal dof = node. Matrices hold both
triangles with sorted column indices and are exactly (bitwise) symmetric.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError, MeshError, SolverError
from fea.core.gpu import cupy, device_name, resolve_device, warp
from fea.core.materials import Material, get_material
from fea.core.mesh import Mesh
from fea.fem.gpu.kernels import kernels
from fea.fem.gpu.memory import DEFAULT_RULE_POINTS, KINDS, estimate_device_memory
from fea.fem.gpu.pattern import DEFAULT_CHUNK_ELEMENTS, GpuPattern
from fea.fem.gpu.runtime import check_dtype, require_memory, synchronize
from fea.fem.shape import (
    CONDUCTIVITY_RULE_POINTS,
    GEOMETRIC_RULE_POINTS,
    MASS_RULE_POINTS,
    STIFFNESS_RULE_POINTS,
    tet10_grad,
    tet10_shape,
    tet_rule,
)

log = logging.getLogger(__name__)

Rule = tuple[np.ndarray, np.ndarray]


# ------------------------------------------------------------------------------ inputs
def _rule(rule: Rule | None, rule_points: int) -> Rule:
    """Quadrature ``(points (nq, 3), weights (nq,))`` from explicit arrays or a rule size."""
    if rule is None:
        try:
            return tet_rule(rule_points)
        except ValueError as exc:
            raise InputError(str(exc)) from exc
    points = np.ascontiguousarray(rule[0], dtype=np.float64)
    weights = np.ascontiguousarray(rule[1], dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or weights.shape != (len(points),) or len(weights) == 0:
        raise InputError("rule must be (points (nq, 3), weights (nq,)) on the reference tetrahedron")
    return points, weights


def _material_of(materials: dict[int, Material], body: int) -> Material:
    if int(body) not in materials:
        raise InputError(f"body {int(body)} has no material", code="missing_material",
                         hint="assign a material to every body in the mesh", details={"body": int(body)})  # fmt: skip
    return get_material(materials[int(body)])


def _per_element(mesh: Mesh, materials: dict[int, Material], value) -> np.ndarray:
    """One float64 material constant per tetrahedron, looked up through ``mesh.tet_body``."""
    bodies, inverse = np.unique(mesh.tet_body, return_inverse=True)
    values = np.array([value(_material_of(materials, b)) for b in bodies], dtype=np.float64)
    return values[inverse.reshape(-1)]


def _conductivity_of(mat: Material) -> float:
    if mat.conductivity is None or not mat.conductivity > 0.0:
        raise InputError(f"material '{mat.name}' has no positive thermal conductivity", code="missing_property",
                         hint="set 'conductivity' on the material, e.g. '167 W/(m*K)'",
                         details={"material": mat.name, "property": "conductivity"})  # fmt: skip
    return float(mat.conductivity)


def _heat_capacity_of(mat: Material) -> float:
    """rho c_p in J/(m^3 K), refused as ``fea.fem.thermal`` refuses it."""
    c = mat.specific_heat
    if c is None:
        raise InputError(f"material '{mat.name}' has no specific heat", code="missing_property",
                         hint="set 'specific_heat' on the material, e.g. '900 J/(kg*K)'; transient runs need it",
                         details={"material": mat.name, "property": "specific_heat"})  # fmt: skip
    if not c > 0.0:
        raise InputError(f"material '{mat.name}' has a non-positive specific heat ({c} J/(kg*K))", code="invalid_property",
                         details={"material": mat.name, "property": "specific_heat"})  # fmt: skip
    return float(mat.density) * float(c)


def _stress_at_points(stress_ip: Any, n_tets: int, nq: int) -> np.ndarray:
    """Broadcast a stress input to a read-only (n_tets, nq, 6) view."""
    s = np.asarray(stress_ip, dtype=np.float64)
    if s.shape[-1:] != (6,):
        raise InputError(f"stress needs 6 components (xx, yy, zz, xy, yz, zx), got shape {s.shape}")
    if s.ndim == 3 and s.shape[1] not in (1, nq):
        raise InputError(f"stress_ip has {s.shape[1]} integration points per element but the rule has {nq}",
                         hint="pass rule_points equal to the number of stress points, or one value per element")  # fmt: skip
    if s.ndim == 2 and nq > 1 and s.shape[0] == n_tets == nq:  # the same rule as fea.fem.geometric
        raise InputError(f"stress_ip of shape {s.shape} can be read two ways: the mesh has {n_tets} elements and the rule {nq} points",
                         code="ambiguous_stress_shape",
                         hint="give (n_tets, 1, 6) for one stress per element or (n_tets, nq, 6) for one per integration point")  # fmt: skip
    try:
        out = np.broadcast_to(s, (n_tets, nq, 6))
    except ValueError as exc:
        raise InputError(f"stress_ip of shape {s.shape} does not broadcast to (n_tets={n_tets}, nq={nq}, 6)",
                         hint="give the Cauchy stress as (n_tets, nq, 6) in the order xx, yy, zz, xy, yz, zx") from exc  # fmt: skip
    if not np.isfinite(s).all():
        raise InputError("stress_ip contains NaN or infinity")
    return out


# ------------------------------------------------------------------------------ driver
class _Job:
    """Device state of one assembly: uploads, scratch buffers and the kernel launches per chunk."""

    def __init__(self, mesh: Mesh, kind: str, *, constants: dict[str, np.ndarray], stress: np.ndarray | None, rule: Rule,
                 device: int, dtype: str, pattern: GpuPattern | None, lumped: bool = False):  # fmt: skip
        self.wp, self.cp = warp(), cupy()
        cp = self.cp
        self.mesh, self.kind, self.device, self.dtype, self.lumped = mesh, kind, device, dtype, lumped
        self.np_dtype = np.dtype(dtype)
        self.k = kernels(dtype)
        self.wdev = device_name(device)
        self.stress = stress
        points, weights = rule
        self.nq = len(weights)
        tets_device = pattern.tets if pattern is not None else cp.asarray(mesh.tets)
        self.tets = tets_device
        self.x = cp.asarray(mesh.nodes)
        self.dN = cp.asarray(tet10_grad(points).astype(self.np_dtype))
        self.N = cp.asarray(tet10_shape(points).astype(self.np_dtype))
        self.qw = cp.asarray(weights.astype(self.np_dtype))
        self.constants = {name: cp.asarray(values.astype(self.np_dtype)) for name, values in constants.items()}
        self.bad = cp.zeros(1, dtype=cp.int32)
        self.G = self.wdet = self.E = self.stress_dev = None

    def allocate(self, chunk: int) -> None:
        """Scratch buffers for chunks of up to ``chunk`` elements."""
        cp, t = self.cp, self.np_dtype
        self.G = cp.empty((chunk, self.nq, 10, 3), dtype=t)
        self.wdet = cp.empty((chunk, self.nq), dtype=t)
        self.E = cp.empty((chunk, 10, 10, 3, 3) if self.kind == "stiffness" else (chunk, 10, 10), dtype=t)
        if self.kind == "geometric":
            self.stress_dev = cp.empty((chunk, self.nq, 6), dtype=t)

    def element_matrices(self, e0: int, e1: int) -> None:
        """Fill ``self.E[: e1 - e0]`` with the element matrices of elements [e0, e1)."""
        wp, k, m, dev = self.wp, self.k, e1 - e0, self.wdev
        if self.kind == "geometric":
            synchronize(self.device)  # the previous chunk may still read the stress buffer
            self.stress_dev[:m].set(np.ascontiguousarray(self.stress[e0:e1], dtype=self.np_dtype))
            synchronize(self.device)
        wp.launch(k.geometry, dim=m, inputs=[self.x, self.tets, e0, self.dN, self.qw, self.G, self.wdet, self.bad], device=dev)
        c = self.constants
        if self.kind == "stiffness":
            wp.launch(k.stiffness, dim=(m, 10, 10), inputs=[e0, self.G, self.wdet, c["lam"], c["mu"], self.E], device=dev)
        elif self.kind == "conductivity":
            wp.launch(k.conductivity, dim=(m, 10, 10), inputs=[e0, self.G, self.wdet, c["kappa"], self.E], device=dev)
        elif self.kind == "geometric":
            wp.launch(k.geometric, dim=(m, 10, 10), inputs=[self.G, self.wdet, self.stress_dev, self.E], device=dev)
        elif self.lumped:
            wp.launch(k.mass_lumped, dim=m, inputs=[e0, self.N, self.wdet, c["rho"], self.E], device=dev)
        else:
            wp.launch(k.mass, dim=(m, 10, 10), inputs=[e0, self.N, self.wdet, c["rho"], self.E], device=dev)

    def gather(self, pattern: GpuPattern, chunk, layout: str, vals) -> None:
        """Add the element matrices of one chunk into the CSR values."""
        wp, k = self.wp, self.k
        if layout == "node":
            inputs = [chunk.slot, chunk.off, chunk.ent, self.E, vals]
            kernel = k.gather_node
        else:
            inputs = [chunk.slot, chunk.off, chunk.ent, pattern.tets, chunk.e0, pattern.rowptr, self.E, vals]
            kernel = {("stiffness", "full3"): k.gather_full3, ("scalar", "full3"): k.gather_diag3_full,
                      ("scalar", "diag3"): k.gather_diag3}["stiffness" if self.kind == "stiffness" else "scalar", layout]  # fmt: skip
        wp.launch(kernel, dim=int(chunk.slot.size), inputs=inputs, device=self.wdev)

    def check_jacobians(self) -> None:
        synchronize(self.device)
        n_bad = int(self.bad[0])
        if n_bad:
            raise MeshError(f"{n_bad} elements have a non-positive Jacobian", code="inverted_elements")

    def free_scratch(self) -> None:
        self.G = self.wdet = self.E = self.stress_dev = None


def _assemble(mesh: Mesh, kind: str, layout: str, *, constants: dict[str, np.ndarray], stress: np.ndarray | None = None,
              rule: Rule, device: int | str | None, dtype: str, out: str, pattern: GpuPattern | None,
              chunk_elements: int | None, memory_limit: int | None, stats: dict | None, lumped: bool = False):  # fmt: skip
    """Shared driver: pattern (built or reused), element kernels, gather, and the CSR output."""
    wp, cp = warp(), cupy()
    dev = resolve_device(device)
    dtype = check_dtype(dtype)
    if out not in ("scipy", "cupy"):
        raise InputError(f"out must be 'scipy' or 'cupy', got {out!r}")
    t0 = time.perf_counter()
    times: dict[str, float] = {}
    own_pattern = pattern is None
    if own_pattern:
        pattern = GpuPattern.build(mesh, device=dev, chunk_elements=chunk_elements or DEFAULT_CHUNK_ELEMENTS, memory_limit=memory_limit)
        times["pattern_s"] = pattern.build_seconds
    else:
        pattern._require_alive()
        if pattern.device != dev:
            raise InputError(f"the pattern lives on GPU {pattern.device} but the assembly was asked for GPU {dev}", code="pattern_mismatch")
        if not pattern.matches(mesh):
            raise InputError("the pattern was built for a different mesh connectivity", code="pattern_mismatch",
                             hint="build a new GpuPattern for this mesh; a pattern is reusable only when tets are unchanged")  # fmt: skip
    work_layout = "node" if lumped else layout
    try:
        nnz = pattern.nnz(work_layout)
        estimate = estimate_device_memory(mesh.n_tets, mesh.n_nodes, kind=kind, dtype=dtype, n_blocks=pattern.n_blocks,
                                          rule_points=len(rule[1]), chunk_elements=pattern.chunk_elements,
                                          layout=work_layout, have_pattern=True)  # fmt: skip
        require_memory(estimate.peak_bytes - pattern.nbytes, dev, what=f"the {kind} matrix", memory_limit=memory_limit,
                       details={"n_tets": mesh.n_tets, "nnz": nnz, **estimate.to_dict()})  # fmt: skip
        with cp.cuda.Device(dev):
            t1 = time.perf_counter()
            job = _Job(mesh, kind, constants=constants, stress=stress, rule=rule, device=dev, dtype=dtype, pattern=pattern, lumped=lumped)
            job.allocate(min(pattern.chunk_elements, mesh.n_tets))
            vals = cp.zeros(nnz, dtype=job.np_dtype)
            synchronize(dev)
            t2 = time.perf_counter()
            for chunk in pattern.chunks:
                job.element_matrices(chunk.e0, chunk.e1)
                job.gather(pattern, chunk, work_layout, vals)
                synchronize(dev)  # keeps the launch queue short; the scratch buffers are reused by the next chunk
            job.check_jacobians()
            job.free_scratch()
            pool = cp.get_default_memory_pool()
            pool.free_all_blocks()  # the scratch must really be gone before the CSR structure is allocated
            t3 = time.perf_counter()
            if lumped:
                data = cp.empty(3 * mesh.n_nodes, dtype=job.np_dtype)
                wp.launch(job.k.node_diagonal, dim=mesh.n_nodes, inputs=[pattern.rowptr, pattern.cols, vals, data], device=job.wdev)
                synchronize(dev)
                indptr = cp.arange(3 * mesh.n_nodes + 1, dtype=cp.int32)
                indices = cp.arange(3 * mesh.n_nodes, dtype=cp.int32)
                shape = (3 * mesh.n_nodes, 3 * mesh.n_nodes)
            else:
                data = vals
                indptr, indices = pattern.csr_structure(layout)
                shape = pattern.shape(layout)
            vals = None
            synchronize(dev)
            t4 = time.perf_counter()
            if out == "cupy":
                import cupyx.scipy.sparse as csp

                matrix = csp.csr_matrix((data, indices, indptr), shape=shape)
            else:
                matrix = sp.csr_matrix((cp.asnumpy(data), cp.asnumpy(indices), cp.asnumpy(indptr)), shape=shape)
                del data, indices, indptr, job
                pool.free_all_blocks()  # nothing of this call stays on the device
            matrix.has_canonical_format = True  # sorted, no duplicates: skip the check a consumer would run
            t5 = time.perf_counter()
            times.update(upload_s=t2 - t1, kernels_s=t3 - t2, structure_s=t4 - t3, output_s=t5 - t4)
    except cp.cuda.memory.OutOfMemoryError as exc:
        with cp.cuda.Device(dev):
            cp.get_default_memory_pool().free_all_blocks()
        raise SolverError(f"GPU {dev} ran out of memory while assembling the {kind} matrix", code="gpu_out_of_memory",
                          hint="free the GPU, lower chunk_elements, use dtype='float32', or assemble on the CPU") from exc  # fmt: skip
    finally:
        if own_pattern:
            pattern.free()
    times["total_s"] = time.perf_counter() - t0
    log.debug("%s %s: %d tets, nnz %d, %s", kind, dtype, mesh.n_tets, matrix.nnz, {k: round(v, 4) for k, v in times.items()})
    if stats is not None:
        stats.update(times, n_blocks=pattern.n_blocks, nnz=int(matrix.nnz), estimate=estimate.to_dict())
    return matrix


# -------------------------------------------------------------------------- public API
def assemble_stiffness(
    mesh: Mesh,
    materials: dict[int, Material],
    *,
    device: int | str | None = None,
    dtype: str = "float64",
    out: str = "scipy",
    pattern: GpuPattern | None = None,
    rule_points: int = STIFFNESS_RULE_POINTS,
    rule: Rule | None = None,
    chunk_elements: int | None = None,
    memory_limit: int | None = None,
    stats: dict | None = None,
):
    """Linear-elastic stiffness matrix (3n, 3n) of an isotropic TET10 mesh, as SciPy or CuPy CSR.

    ``materials`` maps body id to ``Material``. ``pattern`` reuses a ``GpuPattern`` of the same
    connectivity; without one a pattern is built for this call (in chunks of ``chunk_elements``) and
    freed. ``rule`` overrides ``rule_points`` with explicit ``(points, weights)``. ``out="cupy"``
    returns ``cupyx.scipy.sparse.csr_matrix`` on the device. ``memory_limit`` caps the device bytes
    the call may plan for (default: 90 % of what is free). ``stats`` receives timings and sizes.
    These options mean the same in the other ``assemble_*`` functions.
    """
    constants = {"lam": _per_element(mesh, materials, lambda m: m.lame_lambda), "mu": _per_element(mesh, materials, lambda m: m.shear_modulus)}
    return _assemble(mesh, "stiffness", "full3", constants=constants, rule=_rule(rule, rule_points), device=device, dtype=dtype,
                     out=out, pattern=pattern, chunk_elements=chunk_elements, memory_limit=memory_limit, stats=stats)  # fmt: skip


def assemble_mass(
    mesh: Mesh,
    materials: dict[int, Material],
    *,
    lumped: bool = False,
    device: int | str | None = None,
    dtype: str = "float64",
    out: str = "scipy",
    pattern: GpuPattern | None = None,
    rule_points: int = MASS_RULE_POINTS,
    rule: Rule | None = None,
    full_blocks: bool = False,
    chunk_elements: int | None = None,
    memory_limit: int | None = None,
    stats: dict | None = None,
):
    """Mass matrix (3n, 3n): consistent, or diagonal with HRZ lumping when ``lumped`` is set.

    The consistent matrix stores only the entries (3i+c, 3j+c). ``full_blocks=True`` stores it on the
    stiffness sparsity instead (explicit zeros), so ``K.data`` and ``M.data`` can be combined directly.
    """
    constants = {"rho": _per_element(mesh, materials, lambda m: float(m.density))}
    layout = "full3" if full_blocks and not lumped else "diag3"
    return _assemble(mesh, "mass", layout, constants=constants, rule=_rule(rule, rule_points), device=device, dtype=dtype, out=out,
                     pattern=pattern, chunk_elements=chunk_elements, memory_limit=memory_limit, stats=stats, lumped=lumped)  # fmt: skip


def assemble_conductivity(
    mesh: Mesh,
    materials: dict[int, Material],
    *,
    device: int | str | None = None,
    dtype: str = "float64",
    out: str = "scipy",
    pattern: GpuPattern | None = None,
    rule_points: int = CONDUCTIVITY_RULE_POINTS,
    rule: Rule | None = None,
    chunk_elements: int | None = None,
    memory_limit: int | None = None,
    stats: dict | None = None,
):
    """Thermal conductivity matrix (n, n), ``K_ab = int k grad N_a . grad N_b dV`` in W/K."""
    constants = {"kappa": _per_element(mesh, materials, _conductivity_of)}
    return _assemble(mesh, "conductivity", "node", constants=constants, rule=_rule(rule, rule_points), device=device, dtype=dtype,
                     out=out, pattern=pattern, chunk_elements=chunk_elements, memory_limit=memory_limit, stats=stats)  # fmt: skip


def assemble_capacity(
    mesh: Mesh,
    materials: dict[int, Material],
    *,
    device: int | str | None = None,
    dtype: str = "float64",
    out: str = "scipy",
    pattern: GpuPattern | None = None,
    rule_points: int = MASS_RULE_POINTS,
    rule: Rule | None = None,
    chunk_elements: int | None = None,
    memory_limit: int | None = None,
    stats: dict | None = None,
):
    """Heat capacity matrix (n, n), ``C_ab = int rho c_p N_a N_b dV`` in J/K, on the sparsity of the conductivity matrix.

    The consistent matrix only: the diagonal form of ``fea.fem.thermal.assemble_capacity`` costs next to nothing on the CPU.
    """
    constants = {"rho": _per_element(mesh, materials, _heat_capacity_of)}
    return _assemble(mesh, "mass", "node", constants=constants, rule=_rule(rule, rule_points), device=device, dtype=dtype,
                     out=out, pattern=pattern, chunk_elements=chunk_elements, memory_limit=memory_limit, stats=stats)  # fmt: skip


def assemble_geometric_stiffness(
    mesh: Mesh,
    stress_ip: np.ndarray,
    *,
    device: int | str | None = None,
    dtype: str = "float64",
    out: str = "scipy",
    pattern: GpuPattern | None = None,
    rule_points: int = GEOMETRIC_RULE_POINTS,
    rule: Rule | None = None,
    full_blocks: bool = False,
    chunk_elements: int | None = None,
    memory_limit: int | None = None,
    stats: dict | None = None,
):
    """Geometric (initial-stress) stiffness (3n, 3n) from Cauchy stress at the integration points.

    ``stress_ip`` broadcasts to (n_tets, nq, 6) in the order xx, yy, zz, xy, yz, zx, at the points of
    the rule. Sign convention as ``fea.fem.geometric``: tension stiffens, and buckling solves
    ``(K + lambda * K_g) phi = 0``. Only (3i+c, 3j+c) is stored unless ``full_blocks`` is set.
    """
    points, weights = _rule(rule, rule_points)
    stress = _stress_at_points(stress_ip, mesh.n_tets, len(weights))
    return _assemble(mesh, "geometric", "full3" if full_blocks else "diag3", constants={}, stress=stress, rule=(points, weights),
                     device=device, dtype=dtype, out=out, pattern=pattern, chunk_elements=chunk_elements,
                     memory_limit=memory_limit, stats=stats)  # fmt: skip


def element_matrices(
    mesh: Mesh,
    kind: str = "stiffness",
    *,
    materials: dict[int, Material] | None = None,
    stress_ip: np.ndarray | None = None,
    lumped: bool = False,
    device: int | str | None = None,
    dtype: str = "float64",
    rule_points: int | None = None,
    rule: Rule | None = None,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
) -> np.ndarray:
    """Element matrices on the host: (n_tets, 30, 30) for stiffness, (n_tets, 10, 10) for the scalar kinds.

    ``kind`` is ``"stiffness"``, ``"mass"``, ``"conductivity"`` or ``"geometric"``. Local dof order is
    3 * local node + component, local nodes in the ``fea.core.mesh`` TET10 order. ``lumped`` gives the
    HRZ mass on the diagonal of each (10, 10). For checks and small meshes: the result takes 7200
    bytes per element for stiffness.
    """
    if kind not in KINDS:
        raise InputError(f"unknown matrix kind '{kind}'", hint=f"choices: {', '.join(KINDS)}")
    cp = cupy()
    dev = resolve_device(device)
    dtype = check_dtype(dtype)
    points, weights = _rule(rule, rule_points or DEFAULT_RULE_POINTS[kind])
    stress = None
    if kind == "geometric":
        if stress_ip is None:
            raise InputError("the geometric stiffness needs stress_ip")
        constants, stress = {}, _stress_at_points(stress_ip, mesh.n_tets, len(weights))
    else:
        if materials is None:
            raise InputError(f"the {kind} matrix needs materials")
        if kind == "stiffness":
            constants = {"lam": _per_element(mesh, materials, lambda m: m.lame_lambda), "mu": _per_element(mesh, materials, lambda m: m.shear_modulus)}
        elif kind == "mass":
            constants = {"rho": _per_element(mesh, materials, lambda m: float(m.density))}
        else:
            constants = {"kappa": _per_element(mesh, materials, _conductivity_of)}
    ne = mesh.n_tets
    chunk = min(chunk_elements, ne)
    size = 30 if kind == "stiffness" else 10
    result = np.empty((ne, size, size), dtype=dtype)
    with cp.cuda.Device(dev):
        job = _Job(mesh, kind, constants=constants, stress=stress, rule=(points, weights), device=dev, dtype=dtype, pattern=None, lumped=lumped)
        job.allocate(chunk)
        for e0 in range(0, ne, chunk):
            e1 = min(e0 + chunk, ne)
            job.element_matrices(e0, e1)
            synchronize(dev)
            block = cp.asnumpy(job.E[: e1 - e0])
            if kind == "stiffness":  # (m, 10, 10, 3, 3) -> rows 3a+i, columns 3b+j
                block = block.transpose(0, 1, 3, 2, 4).reshape(e1 - e0, 30, 30)
            result[e0:e1] = block
        job.check_jacobians()
        job.free_scratch()
    return result
