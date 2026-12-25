"""TET10 element kernels: internal force and consistent tangent, vectorised over elements and points.

One code path serves every model. With ``B`` the strain-displacement matrix at an integration point,

    f_int = sum_q w B^T s,        K = sum_q w B^T D B  (+ geometric stiffness for finite deformation)

* small strains: ``B`` is the usual linear matrix, ``s`` the Cauchy stress, ``D`` the material tangent;
* total Lagrangian: ``B`` carries the deformation gradient (rows ``F_iI dN_a/dX_J``, symmetrised),
  ``s`` is the second Piola-Kirchhoff stress, ``D = dS/dE``, and the geometric stiffness is
  ``delta_ik sum_q w dN_a/dX_I S_IJ dN_b/dX_J``.

Thermal strain is an initial strain: ``thermal`` holds the linear expansion ``alpha dT`` of every element or integration point.
Small strains: the material sees ``eps - alpha dT I``. Finite deformation: the deformation gradient is
split as ``F = F_m (1 + alpha dT)``, the material sees ``F_m``, and its stress and tangent are pulled back to
the reference volume (``S = (1 + alpha dT) S_m``, ``dS/dE = (dS_m/dE_m) / (1 + alpha dT)``). A free
expansion is then stress-free in every model. The reported strain is the total one.

Elements are processed in chunks on a thread pool (NumPy releases the GIL in its inner loops); the
results are added in chunk order, so the outcome does not depend on thread timing: one thread or
eight give the same bits. Element matrices are symmetric to round-off and are not symmetrised.

Measured 2026-12-21 at 20k elements: the small-strain kernel gains about 3.5x from 8 threads; the
finite-deformation kernels gain nothing (many short NumPy calls that hold the GIL), and the scatter
into the pattern is serial. A compiled or GPU kernel on the same pattern is the way to go faster.
"""

from __future__ import annotations

import os
import time
from collections import deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.fem.elemgeom import tet_geometry
from fea.fem.shape import tet_rule
from fea.nonlinear.assembly import TangentPattern
from fea.nonlinear.hyperelastic import det_minus_one, green_lagrange, neo_hookean, st_venant_kirchhoff
from fea.nonlinear.logstrain import log_strain, pull_back
from fea.nonlinear.models import (
    FINITE_MODELS,
    J2_LOG,
    J2_SMALL,
    MODELS,
    NEO_HOOKEAN,
    SVK,
    BodyMaterial,
    body_material,
)
from fea.nonlinear.plasticity import j2_update
from fea.nonlinear.voigt import UNIT, VOIGT_I, VOIGT_J, to_tensor, to_voigt

#: Elements per work chunk. About 6 kB of temporaries per element and point: small chunks stay in cache.
CHUNK_ELEMENTS = 512
#: The most threads the kernel takes when the caller does not say: the largest count that was measured (see above; the
#: gain was 3.5x there, and nothing for finite deformation). A count given by the caller is not held to it.
MAX_DEFAULT_THREADS = 8
#: Elements mapped at a time when the reference geometry is precomputed.
_GEOMETRY_CHUNK = 100_000


def default_threads() -> int:
    """Threads of the kernel when the caller gives none: the lane's, else the machine's, at most ``MAX_DEFAULT_THREADS``.

    The rule is the one of the linear solvers (``fea.solvers.api``): ``OMP_NUM_THREADS`` first, which the engine sets to
    the thread count of the lane a worker runs in, else ``settings().cpu_threads``. ``lane_threads`` is not read here:
    the engine turns it into that variable (and into ``FEA_CPU_THREADS``) for each worker, and a process that is not a
    worker has no lane.
    """
    first = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if first.isdigit() and int(first) > 0:
        count = int(first)
    else:
        from fea.core.config import settings

        count = int(settings().cpu_threads)
    return max(1, min(count, MAX_DEFAULT_THREADS))


@dataclass
class IntegrationState:
    """History at the integration points: plastic strain tensor and equivalent plastic strain."""

    plastic_strain: np.ndarray  # (n_tets, n_ip, 6) tensor components xx, yy, zz, xy, yz, zx
    peeq: np.ndarray  # (n_tets, n_ip)

    def copy(self) -> IntegrationState:
        return IntegrationState(self.plastic_strain.copy(), self.peeq.copy())


@dataclass
class Evaluation:
    """Everything one pass over the elements produces."""

    ok: bool  # False: an element is inverted (det F <= 0) or a value is not finite; nothing else is valid
    f_int: np.ndarray | None = None  # (n_dof,)
    blocks: np.ndarray | None = None  # tangent in the layout of TangentPattern, when asked for
    state: IntegrationState | None = None  # the state this displacement would commit
    stress_ip: np.ndarray | None = None  # (n_tets, n_ip, 6) Cauchy stress
    strain_ip: np.ndarray | None = None  # (n_tets, n_ip, 6) small strain, or Green-Lagrange strain
    yielding: np.ndarray | None = None  # (n_tets, n_ip) bool: plastic flow in this increment
    timings: dict[str, float] = field(default_factory=dict)  # seconds: kernel, assembly
    #: Force of the follower loads at load factor 1 on this configuration (n_dof,); filled by the driver.
    f_follower: np.ndarray | None = None
    #: Load stiffness that is not in ``blocks``: ``U, V`` (n_dof, k) in the driver's axes, to be added as ``U V^T``.
    low_rank: tuple[np.ndarray, np.ndarray] | None = None
    #: What the sliding contacts do at this displacement (``fea.nonlinear.contact.ContactEvaluation``) in the driver's axes; their
    #: force is already in ``f_int``. None in a run without one.
    contact: Any = None


def checked_expansion(thermal: Any, n_tets: int, n_ip: int) -> np.ndarray:
    """The thermal strain ``alpha dT`` as (n_tets, n_ip), or (n_tets, 1) when it is one value per element."""
    thermal = np.asarray(thermal, dtype=np.float64)
    if thermal.shape == (n_tets,):
        thermal = thermal[:, None]
    if thermal.shape not in ((n_tets, 1), (n_tets, n_ip)) or not np.isfinite(thermal).all() or thermal.min() <= -1.0:
        raise InputError(f"thermal must hold one finite strain above -1 per element ({n_tets}) or per integration point ({n_tets}, {n_ip})")
    return thermal


def b_matrix(dn: np.ndarray, f: np.ndarray | None = None) -> np.ndarray:
    """Strain-displacement matrices (n, nq, 6, 30) from gradients ``dn`` (n, nq, 10, 3).

    With a deformation gradient ``f`` (n, nq, 3, 3) the rows are the variation of the Green-Lagrange
    strain; without it, the linear small-strain matrix. Shear rows give engineering shear.
    """
    n, nq = dn.shape[:2]
    b = np.zeros((n, nq, 6, 10, 3)) if f is None else np.empty((n, nq, 6, 10, 3))
    for r in range(6):
        i, j = int(VOIGT_I[r]), int(VOIGT_J[r])
        if f is None:
            b[:, :, r, :, i] = dn[..., j]
            if i != j:
                b[:, :, r, :, j] = dn[..., i]
        else:
            t = dn[..., j, None] * f[:, :, None, :, i]
            if i != j:
                t += dn[..., i, None] * f[:, :, None, :, j]
            b[:, :, r] = t
    return b.reshape(n, nq, 6, 30)


class ElementKernel:
    """Internal force and tangent of a TET10 mesh under one constitutive model.

    ``threads`` is the size of the thread pool, at most the number of processors; ``None`` takes ``default_threads()``.
    """

    def __init__(
        self,
        mesh: Mesh,
        materials: Mapping[int, Material],
        model: str,
        *,
        rule_points: int = 4,
        threads: int | None = None,
        chunk_elements: int = CHUNK_ELEMENTS,
    ):
        self._pool: ThreadPoolExecutor | None = None
        if model not in MODELS:
            raise InputError(f"unknown nonlinear model '{model}'", hint=f"choices: {', '.join(MODELS)}")
        self.model = model
        self.finite = model in FINITE_MODELS
        self.n_tets = mesh.n_tets
        self.n_dof = mesh.n_dof
        self.threads = max(1, min(int(threads or default_threads()), os.cpu_count() or 1))
        points, weights = tet_rule(rule_points)
        self.points, self.n_ip = points, len(weights)
        tets = mesh.tets.astype(np.int64)
        self.dofs = (3 * tets[:, :, None] + np.arange(3)).reshape(self.n_tets, 30)
        self.dn = np.empty((self.n_tets, self.n_ip, 10, 3))
        self.wdet = np.empty((self.n_tets, self.n_ip))
        for s in range(0, self.n_tets, _GEOMETRY_CHUNK):
            sl = slice(s, s + _GEOMETRY_CHUNK)
            self.dn[sl], self.wdet[sl], _ = tet_geometry(mesh.nodes, mesh.tets[sl], points, weights)
        self.volume = float(self.wdet.sum())

        missing = sorted(set(np.unique(mesh.tet_body).tolist()) - {int(k) for k in materials})
        if missing:
            raise InputError(f"no material for body id(s) {missing}", hint="materials is a dict keyed by body id")
        self.bodies: dict[int, BodyMaterial] = {}
        self._chunks: list[tuple[slice | np.ndarray, BodyMaterial]] = []
        for body in np.unique(mesh.tet_body).tolist():
            mat = body_material(materials[body], model)
            self.bodies[int(body)] = mat
            idx = np.flatnonzero(mesh.tet_body == body)
            contiguous = idx.size == idx[-1] - idx[0] + 1
            for s in range(0, idx.size, chunk_elements):
                part = idx[s : s + chunk_elements]
                self._chunks.append((slice(int(part[0]), int(part[-1]) + 1) if contiguous else part, mat))


    def close(self) -> None:
        """Stop the worker threads (safe to call twice; a later evaluation starts them again)."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def __del__(self) -> None:
        self.close()

    # ------------------------------------------------------------------ state
    def new_state(self) -> IntegrationState:
        """A virgin state: no plastic strain."""
        return IntegrationState(np.zeros((self.n_tets, self.n_ip, 6)), np.zeros((self.n_tets, self.n_ip)))

    # ------------------------------------------------------------- one chunk
    def _chunk(self, elems, mat: BodyMaterial, u: np.ndarray, state: IntegrationState, tangent: bool,
               thermal: np.ndarray | None = None):
        dn, w = self.dn[elems], self.wdet[elems]
        n, nq = w.shape
        ue = u[self.dofs[elems]].reshape(n, 10, 3)
        grad = np.matmul(ue.transpose(0, 2, 1)[:, None], dn)  # (n, nq, 3, 3): du_i / dX_j
        ep_n, peeq_n = state.plastic_strain[elems], state.peeq[elems]
        model = self.model
        ep_new = peeq_new = yielding = None
        expansion = None if thermal is None else thermal[elems]  # (n, nq) or (n, 1): alpha dT at each point

        if not self.finite:
            strain = to_voigt(0.5 * (grad + np.swapaxes(grad, -1, -2)))
            mechanical = strain if expansion is None else strain - expansion[..., None] * UNIT
            upd = j2_update(mechanical, ep_n, peeq_n, mat.bulk, mat.shear, mat.hardening if model == J2_SMALL else None, tangent=tangent)
            s, d, cauchy, f = upd.stress, upd.tangent, upd.stress, None
            if model == J2_SMALL:
                ep_new, peeq_new, yielding = upd.plastic_strain, upd.peeq, upd.yielding
        else:
            jm1 = det_minus_one(grad)
            if not (np.isfinite(jm1).all() and jm1.min() > -1.0):
                return None
            green = green_lagrange(grad)
            strain = to_voigt(green)
            if expansion is None:
                grad_m, green_m = grad, green
            else:  # F = F_m (1 + alpha dT): the material sees the mechanical part F_m only
                stretch = (1.0 + expansion)[..., None, None]
                grad_m = grad / stretch
                shift = (1.0 / stretch - 1.0)[..., 0, 0]
                grad_m[..., 0, 0] += shift
                grad_m[..., 1, 1] += shift
                grad_m[..., 2, 2] += shift
                green_m = green_lagrange(grad_m)
            if model == SVK:
                s, d = st_venant_kirchhoff(grad_m, mat.bulk, mat.shear, tangent=tangent)
            elif model == NEO_HOOKEAN:
                s, d = neo_hookean(grad_m, mat.bulk, mat.shear, tangent=tangent)
            else:
                ls = log_strain(green_m)
                upd = j2_update(ls.strain, ep_n, peeq_n, mat.bulk, mat.shear, mat.hardening if model == J2_LOG else None, tangent=tangent)
                s, d = pull_back(ls, upd.stress, upd.tangent)
                if model == J2_LOG:
                    ep_new, peeq_new, yielding = upd.plastic_strain, upd.peeq, upd.yielding
            if expansion is not None:  # back to the reference volume
                s = s * stretch[..., 0]
                if d is not None:
                    d = d / stretch
            f = grad.copy()
            f[..., 0, 0] += 1.0
            f[..., 1, 1] += 1.0
            f[..., 2, 2] += 1.0
            s_t = to_tensor(s)
            cauchy = to_voigt(np.matmul(np.matmul(f, s_t), np.swapaxes(f, -1, -2)) / (1.0 + jm1)[..., None, None])
        if not np.isfinite(s).all():
            return None

        b = b_matrix(dn, f).reshape(n, nq * 6, 30)
        ws = (s * w[..., None]).reshape(n, 1, nq * 6)
        fe = np.matmul(ws, b)[:, 0]
        kc = None
        if tangent:
            db = np.matmul(d * w[..., None, None], b.reshape(n, nq, 6, 30)).reshape(n, nq * 6, 30)
            ke = np.matmul(b.transpose(0, 2, 1), db)
            if self.finite:
                t = np.matmul(dn, s_t * w[..., None, None])  # (n, nq, 10, 3)
                x = t.transpose(0, 2, 1, 3).reshape(n, 10, nq * 3)
                y = dn.transpose(0, 2, 1, 3).reshape(n, 10, nq * 3)
                g = np.matmul(x, y.transpose(0, 2, 1))
                k5 = ke.reshape(n, 10, 3, 10, 3)
                for i in range(3):
                    k5[:, :, i, :, i] += g
            kc = np.ascontiguousarray(ke.reshape(n, 10, 3, 10, 3).transpose(2, 4, 0, 1, 3))
        return fe, kc, ep_new, peeq_new, yielding, cauchy, strain

    # ------------------------------------------------------------- all chunks
    def evaluate(
        self,
        u: np.ndarray,
        state: IntegrationState,
        *,
        tangent: bool = True,
        pattern: TangentPattern | None = None,
        blocks: np.ndarray | None = None,
        thermal: np.ndarray | None = None,
    ) -> Evaluation:
        """Internal force, trial state and (optionally) the tangent at displacement ``u`` (n_dof,).

        ``state`` is the converged state of the last increment and is not modified. The tangent is
        assembled into ``blocks`` (allocated when not given) in the layout of ``pattern``. ``thermal``
        is the linear thermal strain ``alpha dT`` of every element (n_tets,) or of every integration point
        (n_tets, n_ip), or ``None`` for none.
        """
        t_start = time.perf_counter()
        if thermal is not None:
            thermal = checked_expansion(thermal, self.n_tets, self.n_ip)
        if tangent:
            if pattern is None:
                raise InputError("a TangentPattern is needed to assemble the tangent")
            if blocks is None:
                blocks = pattern.new_blocks()
            else:
                blocks[...] = 0.0
        fe_all = np.empty((self.n_tets, 30))
        stress = np.empty((self.n_tets, self.n_ip, 6))
        strain = np.empty((self.n_tets, self.n_ip, 6))
        yielding = np.zeros((self.n_tets, self.n_ip), dtype=bool)
        plastic = self.model in (J2_SMALL, J2_LOG)
        new = IntegrationState(state.plastic_strain.copy(), state.peeq.copy()) if plastic else state
        t_assembly = 0.0
        ok = True

        def consume(elems, out) -> bool:
            nonlocal t_assembly
            if out is None:
                return False
            fe, kc, ep_new, peeq_new, yld, cauchy, eps = out
            fe_all[elems] = fe
            stress[elems] = cauchy
            strain[elems] = eps
            if ep_new is not None:
                new.plastic_strain[elems] = ep_new
                new.peeq[elems] = peeq_new
                yielding[elems] = yld
            if kc is not None:
                t0 = time.perf_counter()
                pattern.add(blocks, elems, kc)
                t_assembly += time.perf_counter() - t0
            return True

        if self.threads == 1 or len(self._chunks) == 1:
            for elems, mat in self._chunks:
                if not consume(elems, self._chunk(elems, mat, u, state, tangent, thermal)):
                    ok = False
                    break
        else:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix="fea-nonlinear")
            pending: deque = deque()
            chunks = iter(self._chunks)
            window = 2 * self.threads
            while ok:
                while len(pending) < window:
                    item = next(chunks, None)
                    if item is None:
                        break
                    pending.append((item[0], self._pool.submit(self._chunk, item[0], item[1], u, state, tangent, thermal)))
                if not pending:
                    break
                elems, future = pending.popleft()
                ok = consume(elems, future.result())
            for _, future in pending:
                future.cancel()
        if not ok:
            return Evaluation(ok=False)
        t0 = time.perf_counter()
        f_int = np.bincount(self.dofs.reshape(-1), weights=fe_all.reshape(-1), minlength=self.n_dof)
        t_assembly += time.perf_counter() - t0
        total = time.perf_counter() - t_start
        return Evaluation(
            ok=True, f_int=f_int, blocks=blocks if tangent else None, state=new, stress_ip=stress, strain_ip=strain,
            yielding=yielding, timings={"kernel": total - t_assembly, "assembly": t_assembly},
        )


def element_response(
    xe: np.ndarray,
    ue: np.ndarray,
    material: Material,
    model: str,
    *,
    plastic_strain: np.ndarray | None = None,
    peeq: np.ndarray | None = None,
    rule_points: int = 4,
) -> tuple[np.ndarray, np.ndarray, IntegrationState]:
    """Internal force (30,), tangent (30, 30) and trial state of one element: nodes ``xe`` and displacements ``ue`` (10, 3)."""
    from fea.core.mesh import boundary_tris

    tets = np.arange(10, dtype=np.int32)[None]
    tris, tri_tet, tri_local = boundary_tris(tets)
    mesh = Mesh(nodes=np.asarray(xe, dtype=np.float64), tets=tets, tet_body=np.ones(1, dtype=np.int32), tris=tris,
                tri_face=np.ones(len(tris), dtype=np.int32), tri_tet=tri_tet, tri_local=tri_local)
    kernel = ElementKernel(mesh, {1: material}, model, rule_points=rule_points, threads=1)
    state = kernel.new_state()
    if plastic_strain is not None:
        state.plastic_strain[0] = plastic_strain
    if peeq is not None:
        state.peeq[0] = peeq
    pattern = TangentPattern(mesh.tets, 10)
    ev = kernel.evaluate(np.asarray(ue, dtype=np.float64).reshape(-1), state, pattern=pattern)
    if not ev.ok:
        raise InputError("the element is inverted under the given displacements (det F <= 0)")
    return ev.f_int, pattern.to_csr(ev.blocks).toarray(), ev.state



