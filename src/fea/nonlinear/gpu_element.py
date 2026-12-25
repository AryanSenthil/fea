"""The nonlinear element kernel on the GPU: internal force, history and tangent of a TET10 mesh in float64.

``GpuElementKernel`` has the interface of ``fea.nonlinear.kernels.ElementKernel`` and gives the same numbers to
rounding. What differs is where the data lives:

* the tangent stays on the card as ``DeviceBlocks`` (the values of the full matrix in the CSR order of
  ``TangentPattern.full`` and of ``fea.fem.gpu``). ``DeviceBlocks.matrix`` gives a GPU solver its CuPy matrix
  without a trip through the host, ``SubPattern.matrix`` gives everybody else a SciPy one;
* the history, the stresses and the strains stay there too and are copied to the host when somebody reads them
  (``DeviceState``, ``DeviceEvaluation``), which a Newton iteration does not;
* the internal force, which the driver works with, comes back as a NumPy array.

Pattern, geometry kernel and gather are those of ``fea.fem.gpu``. Elements go through the card in the chunks of
the pattern; with one chunk the reference gradients are kept, with more they are computed again for each.

``choose_kernel`` picks between the two kernels for a run and says why.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from fea.core.errors import FeaError, InputError, MeshError, NotSupportedError, SolverError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.fem.shape import tet10_grad, tet_rule
from fea.nonlinear.assembly import SubPattern, TangentPattern
from fea.nonlinear.kernels import ElementKernel, Evaluation, IntegrationState, checked_expansion
from fea.nonlinear.models import FINITE_MODELS, MODELS, PLASTIC_MODELS, body_material

log = logging.getLogger(__name__)

#: Where the element kernel runs: ``"auto"`` takes a usable GPU from ``GPU_MIN_ELEMENTS`` elements on.
ELEMENT_DEVICES = ("auto", "cpu", "gpu")
#: Below this many elements "auto" stays on the CPU. Set from the measurements in scratch/nonlinear_study (REPORT.md, round 2).
GPU_MIN_ELEMENTS = 1_000
#: Tangents a Newton run holds on the card at a time: the converged state's, the iteration's and one spare.
LIVE_TANGENTS = 3
#: Stored values a sub-matrix on the card may have: its row pointers are 32-bit there.
MAX_DEVICE_ENTRIES = 2**31 - 1


def int32_pointers(indptr: np.ndarray) -> np.ndarray:
    """Row pointers of a CSR matrix as 32-bit integers, as the matrices on the card take them.

    A matrix with more stored values than a 32-bit pointer can count is refused by name; cast without this check,
    its pointers would wrap around and the matrix would be read wrongly without a word.
    """
    indptr = np.asarray(indptr)
    entries = int(indptr[-1]) if indptr.size else 0
    if entries > MAX_DEVICE_ENTRIES:
        raise NotSupportedError(
            f"a matrix of the tangent holds {entries:,} values, more than the 32-bit row pointers of a matrix on the GPU can count",
            code="tangent_pattern_too_large",
            hint="use a coarser mesh",
            details={"entries": entries, "limit": MAX_DEVICE_ENTRIES},
        )
    return indptr.astype(np.int32)


class DeviceState(IntegrationState):
    """History at the integration points kept on the card; the host arrays are made when they are read."""

    def __init__(self, plastic_strain: Any, peeq: Any):
        self.device_arrays = (plastic_strain, peeq)
        self._host: dict[str, np.ndarray] = {}

    def _read(self, name: str, k: int) -> np.ndarray:
        if name not in self._host:
            self._host[name] = _to_host(self.device_arrays[k])
        return self._host[name]

    @property
    def plastic_strain(self) -> np.ndarray:
        return self._read("plastic_strain", 0)

    @property
    def peeq(self) -> np.ndarray:
        return self._read("peeq", 1)


class DeviceEvaluation(Evaluation):
    """An ``Evaluation`` whose integration-point fields are copied from the card when they are read."""

    def __init__(self, *, f_int: np.ndarray, blocks: DeviceBlocks | None, state: IntegrationState, stress: Any, strain: Any,
                 flows: Any, timings: dict[str, float]):
        self._device = {"stress_ip": stress, "strain_ip": strain, "yielding": flows}
        self._host: dict[str, np.ndarray] = {}
        self.ok, self.f_int, self.blocks, self.state, self.timings = True, f_int, blocks, state, timings
        self.f_follower = self.low_rank = None

    def _read(self, name: str) -> np.ndarray:
        if name not in self._host:
            self._host[name] = _to_host(self._device[name])
        return self._host[name]

    @property
    def stress_ip(self) -> np.ndarray:
        return self._read("stress_ip")

    @property
    def strain_ip(self) -> np.ndarray:
        return self._read("strain_ip")

    @property
    def yielding(self) -> np.ndarray:
        return self._read("yielding").astype(bool)

    def to_host(self, pattern: TangentPattern) -> Evaluation:
        """The same evaluation with every array on the host (for a run that leaves the GPU)."""
        return Evaluation(
            ok=True, f_int=self.f_int, blocks=None if self.blocks is None else self.blocks.to_host(pattern),
            state=IntegrationState(self.state.plastic_strain, self.state.peeq), stress_ip=self.stress_ip,
            strain_ip=self.strain_ip, yielding=self.yielding, timings=dict(self.timings), f_follower=self.f_follower,
            low_rank=self.low_rank)


def _to_host(array: Any) -> np.ndarray:
    with array.device:
        return array.get()


class DeviceLayout:
    """Where the blocks of a ``TangentPattern`` are among the values on the card, for one mesh.

    Index arrays are worked out on the host once and kept on the card, by the host array they belong to.
    """

    def __init__(self, rowptr: np.ndarray, device: int):
        self.rowptr = np.asarray(rowptr, dtype=np.int64)  # first block of every node row
        self.device = int(device)
        self.n_blocks = int(self.rowptr[-1])
        self._kept: dict[int, tuple[Any, Any]] = {}

    def keep(self, owner: Any, make: Any) -> Any:
        """``make()`` for ``owner``, worked out once; the owner is held so that its id stays its own."""
        found = self._kept.get(id(owner))
        if found is None:
            found = self._kept[id(owner)] = (owner, make())
        return found[1]

    def free(self) -> None:
        self._kept.clear()

    def positions(self, block: np.ndarray, i: Any, j: Any) -> np.ndarray:
        """Positions of the components (i, j) of the blocks ``block``."""
        row = np.searchsorted(self.rowptr, block, side="right") - 1
        start = self.rowptr[row]
        width = 3 * (self.rowptr[row + 1] - start)  # stored entries in one scalar row of the node
        return 9 * start + 3 * (block - start) + i * width + j

    def place(self, slots: np.ndarray) -> np.ndarray:
        """Positions (n, 3, 3) of whole blocks."""
        k = np.arange(3)
        return self.positions(np.asarray(slots, dtype=np.int64)[:, None, None], k[None, :, None], k[None, None, :])


class DeviceBlocks:
    """The tangent on the card: the stored values of the full matrix, ordered as ``TangentPattern.full``.

    It takes the place of the ``(9, n_blocks)`` host array of ``TangentPattern``.
    """

    def __init__(self, values: Any, layout: DeviceLayout):
        self.values, self.layout, self.device = values, layout, layout.device

    def _sub(self, sub: SubPattern) -> tuple[Any, Any, Any]:
        """Positions, row pointers and columns of a sub-matrix, on the card."""
        import cupy as cp

        def make() -> tuple[Any, Any, Any]:
            component, block = np.divmod(sub.source, self.layout.n_blocks)
            positions = self.layout.positions(block, component // 3, component % 3)
            return cp.asarray(positions), cp.asarray(int32_pointers(sub.indptr)), cp.asarray(sub.indices.astype(np.int32))

        return self.layout.keep(sub, make)

    def gather(self, sub: SubPattern) -> np.ndarray:
        """The stored values of a sub-matrix as a host array."""
        import cupy as cp

        with cp.cuda.Device(self.device):
            return self.values[self._sub(sub)[0]].get()

    def matrix(self, sub: SubPattern) -> Any:
        """A sub-matrix as CuPy CSR; its values are its own, its pattern arrays are shared by every tangent of the run."""
        import cupy as cp
        import cupyx.scipy.sparse as csp

        with cp.cuda.Device(self.device):
            positions, indptr, indices = self._sub(sub)
            m = csp.csr_matrix((self.values[positions], indices, indptr), shape=sub.shape)
            m.has_canonical_format = True  # sorted and without duplicates, by construction
            return m

    def diagonal(self, slots: np.ndarray) -> np.ndarray:
        """The three diagonal entries of the blocks ``slots`` as a host array."""
        import cupy as cp

        k = np.arange(3)
        with cp.cuda.Device(self.device):
            return self.values[cp.asarray(self.layout.positions(slots[:, None], k, k).ravel())].get()

    def add(self, slots: np.ndarray, ke: np.ndarray) -> None:
        """Add host matrices ``ke[..., i, j]`` to the blocks ``slots[...]``; a block may come more than once."""
        import cupy as cp

        def make() -> tuple[int, np.ndarray, Any]:
            uniq, inverse = np.unique(slots.reshape(-1), return_inverse=True)
            return uniq.size, inverse.reshape(-1), cp.asarray(self.layout.place(uniq))

        with cp.cuda.Device(self.device):
            n, inverse, place = self.layout.keep(slots, make)
            total = np.zeros((n, 3, 3))
            np.add.at(total, inverse, ke.reshape(-1, 3, 3))
            self.values[place] += cp.asarray(total)

    def rotate(self, slots: np.ndarray, q: np.ndarray, *, left: bool) -> None:
        """``q^T K`` (left) or ``K q`` in place on the blocks ``slots``, with one rotation per block."""
        import cupy as cp

        with cp.cuda.Device(self.device):
            place = self.layout.keep(slots, lambda: cp.asarray(self.layout.place(slots)))
            turn = self.layout.keep(q, lambda: cp.asarray(q))
            k = self.values[place]
            self.values[place] = cp.matmul(turn.transpose(0, 2, 1), k) if left else cp.matmul(k, turn)

    def to_host(self, pattern: TangentPattern) -> np.ndarray:
        """The same tangent as the host block array of ``pattern``."""
        blocks = np.empty((9, pattern.n_blocks))
        blocks.reshape(-1)[pattern.full().source] = _to_host(self.values)
        return blocks


def _estimate_bytes(n_tets: int, n_nodes: int, n_blocks: int, n_ip: int, chunk: int) -> int:
    """Device bytes of the kernel besides its pattern: tangents, integration-point fields and chunk scratch."""
    tangents = LIVE_TANGENTS * 72 * n_blocks
    points = n_tets * n_ip * (LIVE_TANGENTS * (4 * 48) + 16)
    scratch = chunk * (n_ip * (10 * 24 + 8 + 48 + 288 + 72) + 7200)
    return tangents + points + scratch + 240 * n_tets + 100 * n_nodes


class GpuElementKernel:
    """Internal force and tangent of a TET10 mesh under one constitutive model, on one GPU (float64)."""

    def __init__(self, mesh: Mesh, materials: Mapping[int, Material], model: str, *, rule_points: int = 4,
                 threads: int | None = None, device: int | None = None, chunk_elements: int | None = None):
        from fea.core.gpu import cupy, resolve_device
        from fea.fem.gpu.pattern import DEFAULT_CHUNK_ELEMENTS, GpuPattern
        from fea.fem.gpu.runtime import require_memory
        from fea.nonlinear.gpu_kernels import FAMILY, element_kernels, material_kernels

        if model not in MODELS:
            raise InputError(f"unknown nonlinear model '{model}'", hint=f"choices: {', '.join(MODELS)}")
        self.model, self.finite, self.plastic = model, model in FINITE_MODELS, model in PLASTIC_MODELS
        self.n_tets, self.n_dof, self.n_nodes = mesh.n_tets, mesh.n_dof, mesh.n_nodes
        self.threads = int(threads or 0)  # the kernel uses none; kept for the run's summary
        points, weights = tet_rule(rule_points)
        self.points, self.n_ip = points, len(weights)
        missing = sorted(set(np.unique(mesh.tet_body).tolist()) - {int(k) for k in materials})
        if missing:
            raise InputError(f"no material for body id(s) {missing}", hint="materials is a dict keyed by body id")

        cp = self._cp = cupy()
        self.device = resolve_device(device)
        self.device_name = f"cuda:{self.device}"
        self.pattern = GpuPattern.build(mesh, device=self.device, chunk_elements=chunk_elements or DEFAULT_CHUNK_ELEMENTS)
        try:
            chunk = self._chunk = max(c.e1 - c.e0 for c in self.pattern.chunks)
            require_memory(_estimate_bytes(self.n_tets, self.n_nodes, self.pattern.n_blocks, self.n_ip, chunk), self.device,
                           what="the nonlinear element kernel", details={"n_tets": self.n_tets, "n_nodes": self.n_nodes})
            self._material = getattr(material_kernels(), FAMILY[model])
            self._element = element_kernels()
            with cp.cuda.Device(self.device):
                self._upload(mesh, materials, points, weights)
        except cp.cuda.memory.OutOfMemoryError as exc:
            self.close()
            raise _out_of_memory(self.device) from exc
        except Exception:
            self.close()
            raise
        self.layout = DeviceLayout(_to_host(self.pattern.rowptr), self.device)
        self._uploaded: tuple[Any, tuple[Any, Any]] | None = None  # the last host state given and its copy on the card

    def _upload(self, mesh: Mesh, materials: Mapping[int, Material], points: np.ndarray, weights: np.ndarray) -> None:
        cp, n_ip, chunk = self._cp, self.n_ip, self._chunk
        bodies = np.unique(mesh.tet_body)
        data = [body_material(materials[int(b)], self.model) for b in bodies]
        self.bodies = dict(zip(bodies.tolist(), data, strict=True))
        eps = [m.hardening.alpha if m.hardening is not None else np.zeros(0) for m in data]
        sig = [m.hardening.sigma if m.hardening is not None else np.zeros(0) for m in data]
        psi = [s + 3.0 * m.shear * a for m, a, s in zip(data, eps, sig, strict=True)]

        def joined(parts: list[np.ndarray]) -> Any:
            return cp.asarray(np.concatenate([*parts, np.zeros(1)]))  # one spare entry: Warp takes no empty array

        self._constants = [
            cp.asarray(np.searchsorted(bodies, mesh.tet_body).astype(np.int32)),
            cp.asarray(np.array([m.bulk for m in data])), cp.asarray(np.array([m.shear for m in data])),
            cp.asarray(np.concatenate([[0], np.cumsum([len(a) for a in eps])]).astype(np.int32)),
            joined(eps), joined(sig), joined(psi)]
        self._x = cp.asarray(np.ascontiguousarray(mesh.nodes, dtype=np.float64))
        self._dn = cp.asarray(np.ascontiguousarray(tet10_grad(points), dtype=np.float64))
        self._qw = cp.asarray(np.ascontiguousarray(weights, dtype=np.float64))
        # element entries at every node, by ascending element: one fixed order of summation
        ends = self.pattern.tets.ravel()
        order = cp.argsort(ends.astype(cp.int64) * ends.size + cp.arange(ends.size, dtype=cp.int64))
        self._node_slot = order.astype(cp.int32)
        self._node_off = cp.zeros(self.n_nodes + 1, dtype=cp.int32)
        self._node_off[1:] = cp.cumsum(cp.bincount(ends, minlength=self.n_nodes))
        self._floc = cp.empty((self.n_tets, 10, 3))
        self._bad = cp.zeros(1, dtype=cp.int32)
        self._no_heat = cp.zeros((self.n_tets, 1))
        self._g = cp.empty((chunk, n_ip, 10, 3))
        self._wdet = cp.empty((chunk, n_ip))
        self._s = cp.empty((chunk, n_ip, 6))
        self._f = cp.empty((chunk, n_ip, 3, 3))
        self._d: Any = None  # tangent scratch, made at the first tangent
        self._ke: Any = None
        self._geometry_of = -1  # chunk whose gradients are in the scratch arrays
        for k in range(len(self.pattern.chunks)):
            self._geometry(k)
        self._sync()
        if int(self._bad[0]):
            raise MeshError(f"{int(self._bad[0])} elements have a non-positive Jacobian", code="inverted_elements")

    def close(self) -> None:
        """Give the card's memory back (safe to call twice). Results read before stay valid."""
        pattern, self.pattern = getattr(self, "pattern", None), None
        for name in ("_constants", "_x", "_dn", "_qw", "_node_slot", "_node_off", "_floc", "_bad", "_no_heat", "_g", "_wdet", "_s",
                     "_f", "_d", "_ke"):
            setattr(self, name, None)
        layout = getattr(self, "layout", None)
        if layout is not None:
            layout.free()
            self._uploaded = None
        if pattern is not None:
            pattern.free()
            with self._cp.cuda.Device(self.device):
                self._cp.get_default_memory_pool().free_all_blocks()

    # ------------------------------------------------------------------ pieces
    def _sync(self) -> None:
        from fea.fem.gpu.runtime import synchronize

        synchronize(self.device)  # Warp and CuPy queue on different streams

    def _launch(self, kernel: Any, dim: Any, inputs: list[Any]) -> None:
        from fea.core.gpu import warp

        warp().launch(kernel, dim=dim, inputs=inputs, device=self.device_name)

    def _geometry(self, k: int) -> None:
        """Reference gradients and weights of chunk ``k`` in the scratch arrays (kept when they are there)."""
        if self._geometry_of == k:
            return
        from fea.fem.gpu.kernels import kernels

        chunk = self.pattern.chunks[k]
        self._launch(kernels("float64").geometry, chunk.e1 - chunk.e0,
                     [self._x, self.pattern.tets, chunk.e0, self._dn, self._qw, self._g, self._wdet, self._bad])
        self._geometry_of = k

    def new_state(self) -> DeviceState:
        """A virgin state: no plastic strain."""
        cp = self._cp
        with cp.cuda.Device(self.device):
            return DeviceState(cp.zeros((self.n_tets, self.n_ip, 6)), cp.zeros((self.n_tets, self.n_ip)))

    def _history(self, state: IntegrationState) -> tuple[Any, Any]:
        if isinstance(state, DeviceState):
            return state.device_arrays
        if self._uploaded is None or self._uploaded[0] is not state:  # a starting state serves the whole first increment
            cp = self._cp
            self._uploaded = (state, (cp.asarray(np.ascontiguousarray(state.plastic_strain)),
                                      cp.asarray(np.ascontiguousarray(state.peeq))))
        return self._uploaded[1]

    # ------------------------------------------------------------------ the evaluation
    def evaluate(self, u: np.ndarray, state: IntegrationState, *, tangent: bool = True, pattern: TangentPattern | None = None,
                 blocks: DeviceBlocks | None = None, thermal: np.ndarray | None = None) -> Evaluation:
        """As ``ElementKernel.evaluate``; the tangent is a ``DeviceBlocks`` (``blocks`` is reused when it is one)."""
        if self.pattern is None:
            raise SolverError("this element kernel was closed", code="kernel_closed")
        if thermal is not None:
            thermal = checked_expansion(thermal, self.n_tets, self.n_ip)
        if tangent and pattern is not None and pattern.n_blocks != self.pattern.n_blocks:
            raise InputError("the TangentPattern is of another mesh", code="pattern_mismatch")
        try:
            with self._cp.cuda.Device(self.device):
                return self._evaluate(u, state, tangent, blocks, thermal)
        except self._cp.cuda.memory.OutOfMemoryError as exc:
            raise _out_of_memory(self.device) from exc

    def _evaluate(self, u: np.ndarray, state: IntegrationState, tangent: bool, blocks: DeviceBlocks | None,
                  thermal: np.ndarray | None) -> Evaluation:
        from fea.fem.gpu.kernels import kernels

        cp, n, n_ip = self._cp, self.n_tets, self.n_ip
        t0 = time.perf_counter()
        ep_n, peeq_n = self._history(state)
        ep_new, peeq_new = (cp.empty_like(ep_n), cp.empty_like(peeq_n)) if self.plastic else (ep_n, peeq_n)
        flows = cp.zeros((n, n_ip), dtype=cp.int8)
        cauchy, strain = cp.empty((n, n_ip, 6)), cp.empty((n, n_ip, 6))
        heat = self._no_heat if thermal is None else cp.asarray(np.ascontiguousarray(thermal))
        ud = cp.asarray(np.ascontiguousarray(u, dtype=np.float64).reshape(-1, 3))
        self._bad.fill(0)
        values = None
        if tangent:
            if self._ke is None:
                self._d = cp.empty((self._chunk, n_ip, 6, 6))
                self._ke = cp.empty((self._chunk, 10, 10, 3, 3))
            if isinstance(blocks, DeviceBlocks):
                values = blocks.values
                values.fill(0.0)
            else:
                values = cp.zeros(9 * self.pattern.n_blocks)
        self._sync()
        el, p = self._element, self.pattern
        d = self._d if tangent else cp.empty((1, 1, 6, 6))
        for k, chunk in enumerate(p.chunks):
            m = chunk.e1 - chunk.e0
            self._geometry(k)
            self._launch(self._material, (m, n_ip), [
                chunk.e0, p.tets, ud, self._g, *self._constants, heat, ep_n, peeq_n, int(tangent), self._s, d, self._f,
                ep_new, peeq_new, flows, cauchy, strain, self._bad])
            self._launch(el.internal_force, (m, 10), [chunk.e0, self._g, self._wdet, self._s, self._f, self._floc])
            if tangent:
                self._launch(el.tangent, (m, 10, 10), [self._g, self._wdet, self._s, d, self._f, int(self.finite), self._ke])
                self._launch(kernels("float64").gather_full3, int(chunk.slot.size),
                             [chunk.slot, chunk.off, chunk.ent, p.tets, chunk.e0, p.rowptr, self._ke, values])
        force = cp.empty((self.n_nodes, 3))
        self._launch(el.gather_force, self.n_nodes, [self._node_off, self._node_slot, self._floc, force])
        self._sync()
        if int(self._bad[0]):
            return Evaluation(ok=False)
        f_int = force.get().reshape(-1)
        new = DeviceState(ep_new, peeq_new) if self.plastic or not isinstance(state, DeviceState) else state
        return DeviceEvaluation(
            f_int=f_int, blocks=None if values is None else DeviceBlocks(values, self.layout), state=new,
            stress=cauchy, strain=strain, flows=flows, timings={"kernel": time.perf_counter() - t0, "assembly": 0.0})


def _out_of_memory(device: int) -> SolverError:
    return SolverError(f"GPU {device} ran out of memory in the nonlinear element kernel", code="gpu_out_of_memory",
                       hint="free the GPU, or run the element kernel on the CPU (element_device = 'cpu')")


def choose_kernel(mesh: Mesh, materials: Mapping[int, Material], model: str, *, device: str = "auto", keep_off_gpu: bool = False,
                  card: int | None = None, rule_points: int = 4, threads: int | None = None) -> tuple[Any, str]:
    """The element kernel for a run and, when the GPU was wanted and the CPU kernel is what it got, why.

    ``device`` is one of ``ELEMENT_DEVICES``; ``card`` is a CUDA index (``None``: the process's compute card).
    ``keep_off_gpu`` (the run's linear solver was told to stay on the CPU) counts for ``"auto"`` only. A GPU that cannot
    be used (switched off, absent, too little memory) means the CPU kernel.
    """
    if device not in ELEMENT_DEVICES:
        raise InputError(f"unknown element_device '{device}'", hint=f"choices: {', '.join(ELEMENT_DEVICES)}")
    why = ""
    if device == "gpu" or (device == "auto" and not keep_off_gpu and mesh.n_tets >= GPU_MIN_ELEMENTS):
        from fea.nonlinear.linsolve import gpu_usable

        ok, reason = gpu_usable()
        if ok:
            try:
                return GpuElementKernel(mesh, materials, model, rule_points=rule_points, threads=threads, device=card), ""
            except (InputError, MeshError):
                raise  # wrong input is wrong on the CPU too
            except FeaError as exc:
                why = exc.message
            except Exception as exc:  # a library or driver problem: the CPU kernel does the same work
                why = f"{type(exc).__name__}: {exc}"
            log.warning("the GPU element kernel cannot be used (%s); the CPU kernel runs", why)
        elif device == "gpu":
            why = reason
    return ElementKernel(mesh, materials, model, rule_points=rule_points, threads=threads), why
