"""Explicit dynamics on the GPU: central differences on lumped-mass 10-node tetrahedra.

The time integrator is the central-difference method in its velocity-Verlet form, so displacement,
velocity and acceleration are all known at the same instants and the step may change at any time.
Steps run on the device in chunks; between chunks the host updates the step, checks the energy
balance, writes output and looks at ``cancel``.

Contact between bodies and against rigid walls is the penalty contact of ``fea.explicit.contact``, asked for with
``contact=ContactSetup(...)``; without it bodies pass through each other. Not modelled: rate-dependent
materials, damage, failure and element erosion.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from types import SimpleNamespace

import numpy as np

from fea.core import gpu
from fea.core.errors import InputError, JobCancelled, MeshError, NotSupportedError, SolverError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import ResultStep
from fea.explicit import kernels as K
from fea.explicit.options import (
    CONTACT_ENERGY_KEYS,
    CONTACT_HISTORY_KEYS,
    ENERGY_KEYS,
    MATERIAL_MODELS,
    THERMAL_ENERGY_KEYS,
    ContactSetup,
    ExplicitOptions,
    ExplicitResult,
    FaceMoment,
    FacePressure,
    NodalLoad,
    PlasticState,
    PrescribedMotion,
    SlidingPlane,
    ThermalStrain,
)
from fea.explicit.setup import build_reference
from fea.fem.shape import tet10_grad, tet_rule, tri6_grad, tri6_shape, tri_rule_degree
from fea.results.yield_limit import limit_to_yield

log = logging.getLogger(__name__)

#: Chunks that must pass in a row before the chunk length is doubled again after a rollback.
CHUNK_REGROW_AFTER = 4

#: A chunk is repeated when its step exceeded this blend of the safety factor and one, times the smallest
#: stable-step bound met inside the chunk: 0.5 keeps every step at or below (1 + dt_safety) / 2 of its bound.
CHUNK_SAFETY_BLEND = 0.5

#: The run stops as unstable when the plain energy balance error passes this value. A stable step keeps the
#: central-difference ripple below about 0.66 even if all the energy sat in the stiffest mode; an unstable
#: step drives the error to 1 or more within a few dozen steps.
UNSTABLE_BALANCE = 0.9
#: That test starts after this many time steps: in the first steps from rest under a load that grows from zero the
#: kinetic energy at a step and the work up to it differ by a large share of next to nothing.
UNSTABLE_MIN_STEPS = 20

#: Two record times closer than this fraction of the duration count as one.
SLIVER = 1.0e-9

#: Most output or energy records one run may ask for.
MAX_RECORDS = 2_000_000
#: Energies are recorded body by body up to this many bodies.
MAX_BODY_SERIES = 50
#: Nodes or elements in one block of the sums over a body.
BODY_BLOCK = 256

#: A plastic state is taken when the volume of its elastic shape is one as closely as the element kernel keeps it
#: (``_shape_faults``). This is the share of itself by which each of the six numbers of the shape may be rounded: ten
#: times what the states that the kernel hands back in single precision need where the material is strained (measured:
#: 1.6e-7 at the strains of steel, 2.2e-7 at most up to elastic stretches of 2.5; 7.8e-16 in double precision).
SHAPE_ROUNDING = 2.0e-6
#: And this is what the volume may be off by whatever the six numbers are. A share of them is no measure where the
#: material has no strain, or next to none, and the step turned it. The tensor the kernel then has before it stores
#: the shape is what rounding leaves of sums of numbers of the size of the turn: a few ``eps`` (the step between the
#: numbers at one in the working precision), in the mean of its diagonal as in the rest. The kernel takes that mean
#: off the diagonal, and the mean it takes off is rounded, by two sums and a division: three times the mean is off
#: the trace by up to ``4 eps`` of the mean. That stays in the trace of the shape it stores, and so in the volume,
#: also where everything else in the shape is far smaller or nothing. Measured over 370,000 turns in each precision
#: (bars with no strain and with stretches up to 1e-3, of cubes, of flat elements and of elements up to 256 times as
#: long as wide, where they are and moved up to 100 m, some turned a second time): at most ``6 eps^2`` above what
#: ``SHAPE_ROUNDING`` takes, 8.5e-14 in single precision and 3.0e-31 in double. This is ten times the value of single
#: precision, for a state of either: the check does not know which made a state (one made in single precision goes
#: into a call in double), and a state made by hand in double precision as ``bbar_e - I`` is at unit volume to the
#: rounding of numbers at one, not of its own (measured: off by up to 1.1e-15 over 200,000 turns of material with no
#: strain, a thousandth of this).
SHAPE_DUST = 8.5e-13

#: Seconds between two calls of the progress callback.
PROGRESS_PERIOD = 0.25

#: Degree of the triangle rule of a pressure that follows the surface (6 points): its integrand on a deformed
#: six-node triangle is a polynomial of degree 4, so the rule is exact. The same as ``fea.nonlinear.follower``.
FOLLOWER_QUAD_DEGREE = 4
#: Nodes per block of the sums over the faces of a moment that keeps its direction: the blocks are summed side by
#: side and then added in one thread, so a large face costs no long loop and the sums keep one order.
MOMENT_BLOCK = 64

NOTES = (
    "No contact: bodies pass through each other and through themselves.",
    "No rate effects, damage, failure or element erosion.",
    "Lumped (HRZ) mass on 10-node tetrahedra: waves shorter than about ten elements travel measurably too slowly.",
)


#: An energy stop names contact as the likely cause when the energy contact created or lost is at least this share
#: of the imbalance.
CONTACT_BLAME_SHARE = 0.5


# ------------------------------------------------------------------------------------------------ inputs
def _check_dtype(dtype: str) -> None:
    """The two precisions the kernels are built in. Every other name is refused: the kernels would take it as single
    precision without a word."""
    if dtype not in ("float32", "float64"):
        raise InputError(f"dtype must be 'float32' or 'float64', got {dtype!r}")


def _resolve_device(device: int | str | None):
    """Warp and the device to run on: a CUDA card (default: the configured one) or ``"cpu"``.

    With GPU use switched off for the process the default is Warp's CPU device; a card asked for by
    name or number is then refused by ``fea.core.gpu``.
    """
    on_cpu = isinstance(device, str) and device.strip().lower() == "cpu"
    if device is None and not gpu.gpu_allowed():
        log.warning("GPU use is switched off: the explicit run uses Warp's CPU device, which is far slower")
        on_cpu = True
    if on_cpu:
        wp = gpu.warp(cpu_only=True)
        return wp, wp.get_device("cpu")
    wp = gpu.warp()
    return wp, wp.get_device(f"cuda:{gpu.resolve_device(device)}")


def _material_tables(mesh: Mesh, materials: dict[int, Material], options: ExplicitOptions):
    """Per-material arrays for the kernels and the element-to-material index."""
    bodies = [int(b) for b in mesh.body_ids()]
    elem_mat = np.searchsorted(np.asarray(bodies), mesh.tet_body).astype(np.int32)
    model, lam, mu, eps, sig, off = [], [], [], [], [], [0]
    for body in bodies:
        if body not in materials:
            raise InputError(f"no material was given for body {body}", hint="materials is a dict keyed by body id")
        mat = materials[body]
        name = options.material_model if isinstance(options.material_model, str) else options.material_model.get(body, "linear")
        if name not in MATERIAL_MODELS:
            raise InputError(f"unknown material model '{name}'", hint=f"choices: {', '.join(MATERIAL_MODELS)}")
        if name == "j2":
            curve = mat.plastic_curve or ([(mat.yield_strength, 0.0)] if mat.yield_strength else None)
            if not curve:
                raise InputError(
                    f"material '{mat.name}' has no plastic_curve and no yield_strength, so the j2 model cannot be used",
                    hint="give plastic_curve as (true stress, plastic strain) points starting at (yield, 0)",
                )
            sig += [float(p[0]) for p in curve]
            eps += [float(p[1]) for p in curve]
        off.append(len(eps))
        model.append(K.MODEL_IDS[name])
        lam.append(mat.lame_lambda)
        mu.append(mat.shear_modulus)
    if not eps:  # the kernels need non-empty arrays even when no body is plastic
        eps, sig = [0.0], [0.0]
    return elem_mat, np.array(model, np.int32), np.array(lam), np.array(mu), np.array(off, np.int32), np.array(eps), np.array(sig)


def _node_vectors(values, n_nodes: int, what: str) -> np.ndarray:
    """A (3,), (n_nodes, 3) or (3 n_nodes,) input as an (n_nodes, 3) float64 array."""
    a = np.asarray(values, dtype=np.float64)
    if a.shape == (3,):
        return np.tile(a, (n_nodes, 1))
    if a.size != 3 * n_nodes:
        raise InputError(f"{what} must have 3 values, or 3 per node ({3 * n_nodes}), got shape {a.shape}")
    return np.ascontiguousarray(a.reshape(n_nodes, 3))


def _loads(f_ext, n_nodes: int):
    """Split ``f_ext`` into device patterns with scalar amplitudes and an optional general callable."""
    patterns, amplitudes, general = [], [], None
    if f_ext is None:
        items: Sequence = ()
    elif isinstance(f_ext, NodalLoad):
        items = (f_ext,)
    elif isinstance(f_ext, np.ndarray):
        items = (NodalLoad(f_ext),)
    elif callable(f_ext):
        general, items = f_ext, ()
    else:
        items = tuple(f_ext)
    for item in items:
        if not isinstance(item, NodalLoad):
            item = NodalLoad(np.asarray(item))
        patterns.append(_node_vectors(item.pattern, n_nodes, "a load pattern"))
        amplitudes.append(item.amplitude)
    return patterns, amplitudes, general


def _pressures(mesh: Mesh, pressure) -> dict | None:
    """The triangles under pressures that follow the surface, and the fixed list that sums their forces at the nodes.

    Returns None without such a pressure; else ``tri`` (nt, 6) node numbers, ``xrel`` (nt, 6, 3) reference positions
    relative to the first node of each triangle, ``p`` (nt,) pascals at amplitude 1, ``hist`` (nt,) the load of each
    triangle, ``amplitudes`` one per load, the rule (``shape`` times weights, ``dr``, ``ds``, each (nq, 6)) and the
    gather list ``node``, ``off``, ``slot`` (slot = 6 * triangle + corner). A triangle under two loads appears twice.
    """
    if pressure is None:
        return None
    items = (pressure,) if isinstance(pressure, FacePressure) else tuple(pressure)
    if not items:
        return None
    tris, values, hist, amplitudes = [], [], [], []
    for k, item in enumerate(items):
        if not isinstance(item, FacePressure):
            raise InputError(f"pressure must be FacePressure records, got {type(item).__name__}")
        if not math.isfinite(float(item.magnitude)):
            raise InputError("a pressure must be finite")
        idx = mesh.face_tris(np.unique(np.atleast_1d(np.asarray(item.faces, dtype=np.int64))))
        if idx.size == 0:
            raise InputError("a pressure selects no faces", code="no_faces")
        tris.append(mesh.tris[idx])
        values.append(np.full(idx.size, float(item.magnitude)))
        hist.append(np.full(idx.size, k, dtype=np.int32))
        amplitudes.append(item.amplitude)
    tri = np.concatenate(tris).astype(np.int32)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)[tri]
    points, weights = tri_rule_degree(FOLLOWER_QUAD_DEGREE)
    grad = tri6_grad(points)
    flat = tri.reshape(-1)
    order = np.argsort(flat, kind="stable")  # position in ``flat`` = 6 * triangle + corner
    node, count = np.unique(flat, return_counts=True)
    return {
        "tri": tri, "xrel": nodes - nodes[:, :1], "p": np.concatenate(values), "hist": np.concatenate(hist), "amplitudes": amplitudes,
        "shape": weights[:, None] * tri6_shape(points), "dr": grad[:, :, 0], "ds": grad[:, :, 1],
        "node": node.astype(np.int32), "off": np.concatenate([[0], np.cumsum(count)]).astype(np.int32), "slot": order.astype(np.int32),
    }


#: A thermal expansion at amplitude 1 beyond this is refused: it is no thermal strain, and the finite-strain models
#: divide by one plus it.
MAX_THERMAL_EXPANSION = 0.5


def _thermal(mesh: Mesh, thermal) -> tuple[np.ndarray, list] | None:
    """The thermal strains as one array (n_histories, n_tets, 4) of expansions at amplitude 1 and their amplitudes; None
    without one."""
    if thermal is None:
        return None
    items = (thermal,) if isinstance(thermal, ThermalStrain) else tuple(thermal)
    if not items:
        return None
    values, amplitudes = [], []
    for item in items:
        if not isinstance(item, ThermalStrain):
            raise InputError(f"thermal must be ThermalStrain records, got {type(item).__name__}")
        x = np.asarray(item.expansion, dtype=np.float64)
        if x.shape == (mesh.n_tets,):
            x = np.repeat(x[:, None], 4, axis=1)
        if x.shape != (mesh.n_tets, 4) or not np.isfinite(x).all():
            raise InputError(f"the expansion of a thermal strain must hold one finite value per element ({mesh.n_tets},) or per "
                             f"integration point ({mesh.n_tets}, 4)")
        if np.abs(x).max(initial=0.0) > MAX_THERMAL_EXPANSION:
            raise InputError(f"a thermal expansion of {np.abs(x).max():.3g} is no thermal strain (the limit is {MAX_THERMAL_EXPANSION:g})",
                             hint="the expansion is the coefficient times the temperature change, a number like 0.001")
        values.append(x)
        amplitudes.append(item.amplitude)
    return np.stack(values), amplitudes


def _moments(mesh: Mesh, moment) -> list[dict]:
    """What every moment that keeps its direction needs, from the undeformed faces (``FaceMoment``).

    Per moment: ``node`` (n,) its nodes, ``xrel`` (n, 3) their positions relative to the first, ``share`` (n,)
    ``s_a = int N_a dA``, the matrix ``m_ab = int N_a N_b dA`` in rows (``off``, ``col``, ``val``), ``start`` the blocks
    of ``MOMENT_BLOCK`` nodes, ``vector`` and ``amplitude``. The rule is that of ``fea.fem.loads.moment_vector``, so at
    no displacement the forces are those of the linear path.
    """
    if moment is None:
        return []
    from fea.fem.elemgeom import tri_geometry
    from fea.fem.loads import MAX_INERTIA_RATIO, SURFACE_QUAD_DEGREE

    points, weights = tri_rule_degree(SURFACE_QUAD_DEGREE)
    out = []
    for item in (moment,) if isinstance(moment, FaceMoment) else tuple(moment):
        if not isinstance(item, FaceMoment):
            raise InputError(f"moment must be FaceMoment records, got {type(item).__name__}")
        vector = np.asarray(item.vector, dtype=np.float64).reshape(-1)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise InputError("a moment must have three finite components in N m")
        idx = mesh.face_tris(np.unique(np.atleast_1d(np.asarray(item.faces, dtype=np.int64))))
        if idx.size == 0:
            raise InputError("a moment selects no faces", code="no_faces")
        tris = mesh.tris[idx]
        shape, wda, _, _ = tri_geometry(np.asarray(mesh.nodes, dtype=np.float64), tris, points, weights)
        node, local = np.unique(tris, return_inverse=True)
        local = local.reshape(tris.shape)
        n = node.size
        me = np.einsum("tq,qa,qb->tab", wda, shape, shape)
        entry = np.broadcast_to(local[:, :, None], me.shape).astype(np.int64) * n + np.broadcast_to(local[:, None, :], me.shape)
        key, back = np.unique(entry.ravel(), return_inverse=True)
        val = np.bincount(back.ravel(), me.ravel())
        row, col = key // n, key % n
        share = np.bincount(local.ravel(), weights=(wda @ shape).ravel(), minlength=n)
        x = np.asarray(mesh.nodes, dtype=np.float64)[node]
        centred = x - share @ x / share.sum()
        y = np.zeros((n, 3))
        np.add.at(y, row, val[:, None] * centred[col])
        q = centred.T @ y
        size = np.linalg.eigvalsh(np.trace(q) * np.eye(3) - 0.5 * (q + q.T))
        if not size[0] * MAX_INERTIA_RATIO > size[-1]:
            raise MeshError("the selected faces have no width, so they cannot carry a moment about their own line", code="zero_width")
        out.append({
            "node": node.astype(np.int32), "xrel": x - x[:1], "share": share, "off": np.searchsorted(row, np.arange(n + 1)).astype(np.int32),
            "col": col.astype(np.int32), "val": val, "start": np.append(np.arange(0, n, MOMENT_BLOCK), n).astype(np.int32),
            "vector": vector, "amplitude": item.amplitude,
        })
    return out


def _constraints(n_nodes: int, fixed_dofs, prescribed):
    """Bit mask, amplitude index and scale of every constrained dof."""
    mask = np.zeros(n_nodes, np.int32)
    amp = np.full((n_nodes, 3), -1, np.int32)
    scale = np.zeros((n_nodes, 3))
    n_dof = 3 * n_nodes

    def check(dofs, what):
        dofs = np.unique(np.asarray(dofs, dtype=np.int64).reshape(-1))
        if dofs.size and (dofs[0] < 0 or dofs[-1] >= n_dof):
            raise InputError(f"{what} contain dof numbers outside 0..{n_dof - 1}", hint="dof = 3 * node + component")
        return dofs

    if fixed_dofs is not None:
        dofs = check(fixed_dofs, "fixed_dofs")
        np.bitwise_or.at(mask, dofs // 3, (1 << (dofs % 3)).astype(np.int32))  # a node may appear up to three times
    amplitudes = []
    if prescribed is not None:
        items = (prescribed,) if isinstance(prescribed, PrescribedMotion) else tuple(prescribed)
        for k, item in enumerate(items):
            raw = np.asarray(item.dofs, dtype=np.int64).reshape(-1)
            dofs = check(raw, "prescribed dofs")
            if dofs.size != raw.size:
                raise InputError("a PrescribedMotion lists the same dof twice")
            node, comp = raw // 3, raw % 3
            if ((mask[node] >> comp) & 1).any():
                raise InputError("a dof is constrained twice (fixed and prescribed, or prescribed twice)")
            np.bitwise_or.at(mask, node, (1 << comp).astype(np.int32))
            amp[node, comp] = k
            scale[node, comp] = np.broadcast_to(np.asarray(item.scale, dtype=np.float64), raw.shape)
            amplitudes.append(item.amplitude)
    return mask, amp, scale, amplitudes


#: Directions a node is held in count as different when the singular value they add is above this (of unit vectors).
SLIDING_RANK_TOL = 1e-8
#: A sliding plane and a prescribed motion at one node go together when the normal has less than this along the moved axis.
SLIDING_SQUARE_TOL = 1e-9


def _sliding(n_nodes: int, sliding, mask: np.ndarray, amp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nodes held to planes fixed in space and, for each, the matrix that keeps what of a vector the node is free to
    have. ``mask`` (the held dofs) gains the nodes that their planes and held dofs leave no direction at all."""
    none = np.zeros(0, np.int32), np.zeros((0, 3, 3))
    if sliding is None:
        return none
    items = (sliding,) if isinstance(sliding, SlidingPlane) else tuple(sliding)
    held: dict[int, list[np.ndarray]] = {}
    for item in items:
        if not isinstance(item, SlidingPlane):
            raise InputError(f"sliding must be SlidingPlane records, got {type(item).__name__}")
        normal = np.asarray(item.normal, dtype=np.float64).reshape(-1)
        if normal.shape != (3,) or not np.isfinite(normal).all() or not np.linalg.norm(normal) > 0.0:
            raise InputError("the normal of a sliding plane must be three finite numbers that are not all zero")
        nodes = np.unique(np.asarray(item.nodes, dtype=np.int64).reshape(-1))
        if nodes.size and (nodes[0] < 0 or nodes[-1] >= n_nodes):
            raise InputError(f"a sliding plane names nodes outside 0..{n_nodes - 1}")
        for node in nodes.tolist():
            held.setdefault(node, []).append(normal / np.linalg.norm(normal))
    nodes, keep = [], []
    for node, normals in sorted(held.items()):
        moved = [c for c in range(3) if amp[node, c] >= 0]
        if any(abs(n[c]) > SLIDING_SQUARE_TOL for n in normals for c in moved):
            raise InputError(
                f"node {node} is held to a sliding plane and follows a prescribed motion that is not square to the plane's normal",
                code="sliding_plane_prescribed", hint="a node can follow a prescribed motion only in the plane it slides in")
        fixed = [np.eye(3)[c] for c in range(3) if (int(mask[node]) >> c) & 1 and c not in moved]
        _, size, rows = np.linalg.svd(np.array(normals + fixed))
        rank = int((size > SLIDING_RANK_TOL).sum())
        if rank == 3:  # nothing is left: the node is fixed
            mask[node] = 7
            continue
        nodes.append(node)
        keep.append(np.eye(3) - rows[:rank].T @ rows[:rank])
    if not nodes:
        return none
    return np.array(nodes, np.int32), np.array(keep)


def _build_contact(setup: ContactSetup, mesh, materials, device, dtype: str, ref, held, displacement, step_factor: float):
    """The contact object of a run: from the contact module, or from the builder the set-up names."""
    builder = setup.builder
    if builder is None:
        from fea.explicit.contact import build_contact as builder
    extra = {} if setup.options is None else {"options": setup.options}
    return builder(
        mesh, materials, pairs=tuple(setup.pairs), walls=tuple(setup.walls), device=device, dtype=dtype, mass=ref.mass_node,
        stable_dt=2.0 / math.sqrt(float(ref.omega2.max())), held=held, displacement=displacement, step_factor=step_factor, **extra,
    )


# -------------------------------------------------------------------------------------------- the run
def _body_blocks(wp, mesh: Mesh, materials: dict[int, Material], bodies: list[int], dev) -> dict[str, tuple]:
    """Nodes and elements of each body in blocks of ``BODY_BLOCK``, for sums over a body without contention on one address.

    Per kernel: block starts, items, share of each node's mass that belongs to the body (None for elements), the first
    block of every body, and the array for the block sums. A node on a surface that two bodies share is listed for both.
    """
    index = np.searchsorted(bodies, mesh.tet_body)
    weight = np.abs(mesh.corner_volumes()) * np.array([materials[b].density for b in bodies])[index]
    # one row per (body, node); a node is a corner of all its elements or a mid-edge node of all, so element masses give its shares
    key, back = np.unique(np.repeat(index, 10).astype(np.int64) * mesh.n_nodes + mesh.tets.ravel(), return_inverse=True)
    mass = np.bincount(back.reshape(-1), np.repeat(weight, 10))
    node = key % mesh.n_nodes
    share = mass / np.bincount(node, mass, mesh.n_nodes)[node]

    def blocks(owner: np.ndarray, item: np.ndarray, share: np.ndarray | None) -> tuple:
        ends = np.searchsorted(owner, np.arange(len(bodies) + 1))
        starts = [np.arange(a, b, BODY_BLOCK) for a, b in zip(ends[:-1], ends[1:], strict=True)]
        first = np.concatenate([[0], np.cumsum([len(s) for s in starts])[:-1]])
        start = np.append(np.concatenate(starts), ends[-1])
        return (wp.array(start.astype(np.int32), dtype=wp.int32, device=dev), wp.array(item.astype(np.int32), dtype=wp.int32, device=dev),
                None if share is None else wp.array(share, dtype=wp.float64, device=dev), first,
                wp.zeros(len(start) - 1, dtype=wp.float64, device=dev))

    order = np.argsort(index, kind="stable")
    return {"body_kinetic": blocks(key // mesh.n_nodes, node, share), "body_internal": blocks(index[order], order, None)}


class _Run:
    """Device state of one explicit run and the operations the time loop needs."""

    def __init__(self, mesh, materials, f_ext, fixed_dofs, prescribed, initial_velocity, device, dtype, options, contact=None,
                 pressure=None, moment=None, thermal=None, sliding=None):
        _check_dtype(dtype)  # here, so that the single evaluations (internal_forces and the like) refuse it as a run does
        wp, self.dev = _resolve_device(device)
        self.wp = wp
        self.k = K.kernels(dtype)
        self.options = options
        self.nn, self.ne = mesh.n_nodes, mesh.n_tets
        k, dev, nn, ne = self.k, self.dev, self.nn, self.ne
        npf = np.float64 if dtype == "float64" else np.float32
        self.npf = npf

        b1, b2 = options.bulk_viscosity_linear, options.bulk_viscosity_quadratic
        self.viscous_factor = math.sqrt(1.0 + b1 * b1) - b1
        self.b1, self.b2 = float(b1), float(b2)
        self.beta = float(options.stiffness_damping)
        elem_mat, model, lam, mu, hard_off, hard_eps, hard_sig = _material_tables(mesh, materials, options)
        self.has_j2 = bool((model == K.MODEL_IDS["j2"]).any())
        # the bodies that can yield: their nodal stresses are limited to what the material can carry (``fields``)
        self.mesh = mesh
        self.yield_laws = {int(body): materials[int(body)] for body, kind in zip(mesh.body_ids(), model, strict=True) if kind == K.MODEL_IDS["j2"]}
        self.yield_limit: dict | None = None  # what the limit did at the last output
        self.step_follows_shape = bool((model != K.MODEL_IDS["linear"]).any())
        self.step_can_change = self.step_follows_shape or b2 != 0.0
        dt_factor = options.dt_safety * self.viscous_factor
        if self.beta > 0.0 and options.mass_scaling_dt is not None:
            # with stiffness damping the factor between 2 / omega and the step depends on the element: mass scaling needs
            # the one of an element that just reaches the step asked for
            dt_factor = options.dt_safety / (b1 + math.sqrt(1.0 + b1 * b1 + 2.0 * self.beta * options.dt_safety / options.mass_scaling_dt))
        if self.dev.is_cuda:
            cp = gpu.cupy()
            with cp.cuda.Device(self.dev.ordinal):
                ref = build_reference(mesh, materials, mass_scaling_dt=options.mass_scaling_dt, dt_factor=dt_factor, xp=cp)
                cp.get_default_memory_pool().free_all_blocks()
        else:
            ref = build_reference(mesh, materials, mass_scaling_dt=options.mass_scaling_dt, dt_factor=dt_factor)
        self.ref = ref

        def arr(a, dtype):
            return wp.array(np.ascontiguousarray(a), dtype=dtype, device=dev)

        S, V = k.S, k.V
        points, _ = tet_rule(4)
        self.conn = arr(mesh.tets, wp.int32)
        self.mat = arr(elem_mat, wp.int32)
        self.model = arr(model, wp.int32)
        self.lam, self.mu = arr(lam.astype(npf), S), arr(mu.astype(npf), S)
        self.hard_off = arr(hard_off, wp.int32)
        self.hard_eps, self.hard_sig = arr(hard_eps.astype(npf), S), arr(hard_sig.astype(npf), S)
        self.dnref = arr(tet10_grad(points).astype(npf), V)  # (4, 10)
        self.jit = arr(ref.jinv_t.astype(npf), k.M)  # (ne, 4)
        self.wdet = arr(ref.wdet.astype(npf), k.V4)
        # per-step estimate of the stable step: the reference moment of every integration point, scaled so that its
        # largest eigenvalue is the element's frequency bound. The linear model never reads it (its step is constant).
        if self.step_follows_shape:
            self.gm = arr(((ref.omega2 / ref.moment_ref)[:, None, None] * ref.moment_q).astype(npf), k.V6)  # (ne, 4)
        else:
            self.gm = wp.zeros((1, 4), dtype=k.V6, device=dev)
        self.adj_off, self.adj_slot = arr(ref.adj_offset, wp.int32), arr(ref.adj_slot, wp.int32)
        self.mass = arr(ref.mass_node.astype(npf), S)

        mask, amp, scale, self.bc_amplitudes = _constraints(nn, fixed_dofs, prescribed)
        # nodes that slide in planes fixed in space: after the nodal update their held directions are taken off (``slide_project``)
        self.slide_nodes, self.slide_keep = _sliding(nn, sliding, mask, amp)
        self.n_slide = len(self.slide_nodes)
        self.slide_node = arr(self.slide_nodes if self.n_slide else np.zeros(1, np.int32), wp.int32)
        self.slide_mat = arr(self.slide_keep if self.n_slide else np.zeros((1, 3, 3)), wp.mat33d)
        self.bc_mask, self.bc_amp, self.bc_scale = arr(mask, wp.int32), arr(amp, wp.vec3i), arr(scale, wp.vec3d)
        # host copies, for the reaction forces and the acceleration of held dofs in the output
        self.held = ((mask[:, None] >> np.arange(3)[None, :]) & 1).astype(bool)
        self.host_amp, self.host_scale = amp, scale
        patterns, self.load_amplitudes, self.general_load = _loads(f_ext, nn)
        self.n_load, self.n_bc = len(patterns), len(self.bc_amplitudes)
        self.load_pat = wp.zeros((max(self.n_load, 1), nn), dtype=V, device=dev)
        if patterns:
            self.load_pat.assign(np.stack(patterns).astype(npf))
        self.load_free = wp.zeros(nn, dtype=V, device=dev)
        rows = 1 if self.general_load is not None else max(1, int(options.max_chunk_steps))
        self.max_chunk = rows
        self.amp_load = wp.zeros((rows, max(self.n_load, 1)), dtype=S, device=dev)
        self.amp_bc = wp.zeros((rows, max(self.n_bc, 1)), dtype=wp.float64, device=dev)
        self.grav = wp.zeros(rows, dtype=V, device=dev)
        # loads that follow the deformed shape, evaluated on it at every step (``_launch_forces``): pressures that follow
        # the surface, and moments that keep their direction. One column of amplitudes each, the pressures first.
        faces = _pressures(mesh, pressure)
        turning = _moments(mesh, moment)
        self.press = None
        self.fol_amplitudes = ([] if faces is None else list(faces["amplitudes"])) + [m["amplitude"] for m in turning]
        self.n_fol = len(self.fol_amplitudes)
        self.has_follower = faces is not None or bool(turning)
        self.fol = wp.zeros(nn if self.has_follower else 1, dtype=V, device=dev)
        self.amp_fol = wp.zeros((rows, max(self.n_fol, 1)), dtype=S, device=dev)
        self.moments = []
        for kk, m in enumerate(turning):
            n, blocks = len(m["node"]), len(m["start"]) - 1
            share = m["share"].astype(npf)
            self.moments.append(SimpleNamespace(
                n=n, blocks=blocks, column=self.n_fol - len(turning) + kk, vector=wp.vec3d(*(float(x) for x in m["vector"])),
                area=float(share.astype(np.float64).sum()),  # of the shares as the kernels read them: the forces then add up to none
                node=arr(m["node"], wp.int32), xrel=arr(m["xrel"].astype(npf), V), share=arr(share, S), off=arr(m["off"], wp.int32),
                col=arr(m["col"], wp.int32), val=arr(m["val"].astype(npf), S), start=arr(m["start"], wp.int32),
                yraw=wp.zeros(n, dtype=V, device=dev), sums=wp.zeros((blocks, 2), dtype=wp.vec3d, device=dev),
                outer=wp.zeros(blocks, dtype=wp.mat33d, device=dev), par=wp.zeros(2, dtype=wp.vec3d, device=dev)))
        self.moment_nodes = arr(np.unique(np.concatenate([m["node"] for m in turning])), wp.int32) if turning else None
        # thermal strain: the expansion of every integration point at amplitude 1, one layer and one amplitude per history;
        # the element kernel keeps the expansion of the step (x_ip), what it does to the stored energy (g_ip) and the sum (e_heat)
        heat = _thermal(mesh, thermal)
        self.therm_amplitudes = [] if heat is None else heat[1]
        self.n_therm = len(self.therm_amplitudes)
        self.amp_therm = wp.zeros((rows, max(self.n_therm, 1)), dtype=S, device=dev)
        self.therm = wp.zeros((1, 1), dtype=k.V4, device=dev) if heat is None else arr(heat[0].astype(npf), k.V4)
        n_heat = ne if heat is not None else 1
        self.x_ip, self.g_ip = wp.zeros((n_heat, 4), dtype=S, device=dev), wp.zeros((n_heat, 4), dtype=S, device=dev)
        self.e_heat = wp.zeros(n_heat, dtype=wp.float64, device=dev)
        if faces is not None:
            self.press = SimpleNamespace(
                tri=arr(faces["tri"], wp.int32), xrel=arr(faces["xrel"].astype(npf), V), p=arr(faces["p"].astype(npf), S),
                hist=arr(faces["hist"], wp.int32), shape=arr(faces["shape"].astype(npf), S), dr=arr(faces["dr"].astype(npf), S),
                ds=arr(faces["ds"].astype(npf), S), node=arr(faces["node"], wp.int32), off=arr(faces["off"], wp.int32),
                slot=arr(faces["slot"], wp.int32), ploc=wp.zeros((len(faces["tri"]), 6), dtype=V, device=dev))
            self.n_press_tris, self.n_press_nodes = len(faces["tri"]), len(faces["node"])

        u0 = np.zeros((nn, 3))
        for kk, amplitude in enumerate(self.bc_amplitudes):  # start on the prescribed path
            sel = amp == kk
            u0[sel] = scale[sel] * float(amplitude(0.0))
        v0 = np.zeros((nn, 3)) if initial_velocity is None else _node_vectors(initial_velocity, nn, "initial_velocity")
        if self.n_slide:  # like a held dof, a node on a sliding plane starts with no velocity along what holds it
            v0 = np.array(v0, dtype=np.float64)
            v0[self.slide_nodes] = np.einsum("nij,nj->ni", self.slide_keep, v0[self.slide_nodes])
        # displacement and velocity are float64 in every precision; ``v`` is the copy of the velocity the other kernels read
        self.u, self.vel = arr(u0, wp.vec3d), arr(v0, wp.vec3d)
        self.v = self.vel if S is wp.float64 else arr(v0.astype(npf), V)
        self.acc, self.fint, self.fext = (wp.zeros(nn, dtype=V, device=dev) for _ in range(3))
        self.work = wp.zeros(nn, dtype=wp.vec3d, device=dev)
        n_state = ne if self.has_j2 else 1
        self.ebar = wp.zeros((n_state, 4), dtype=k.V6, device=dev)
        self.alpha = wp.zeros((n_state, 4), dtype=S, device=dev)
        self.dt_elem = arr((2.0 / np.sqrt(ref.omega2)).astype(npf), S)
        self.floc = wp.zeros((ne, 10), dtype=V, device=dev)
        self.e_plast, self.e_visc = wp.zeros(ne, dtype=wp.float64, device=dev), wp.zeros(ne, dtype=wp.float64, device=dev)
        self.scal = wp.zeros(4, dtype=wp.float64, device=dev)
        self.cnt = wp.zeros(1, dtype=wp.int32, device=dev)
        self.node_e = wp.zeros(nn, dtype=k.E6, device=dev)
        self.elem_e = wp.zeros(ne, dtype=wp.vec3d, device=dev)
        self.sig_ip = self.sig_loc = self.eps_loc = self.sig_node = self.eps_node = None  # made at the first output

        # everything a chunk changes, for rolling a chunk back
        self.qv_ip = wp.zeros((ne, 4), dtype=S, device=dev)  # viscous pressure of the last step, for its work
        self.state = [self.u, self.v, self.acc, self.fint, self.fext, self.work, self.dt_elem, self.e_plast, self.e_visc, self.qv_ip]
        if self.has_j2:
            self.state += [self.ebar, self.alpha]
        if self.vel is not self.v:
            self.state.append(self.vel)
        if self.n_therm:
            self.state += [self.x_ip, self.g_ip, self.e_heat]
        # stiffness damping: the damping stress of the last step, for its work, and the sum of that work
        n_damp = ne if self.beta > 0.0 else 1
        self.sd_ip = wp.zeros((n_damp, 4), dtype=k.V6, device=dev)
        self.e_damp = wp.zeros(n_damp, dtype=wp.float64, device=dev)
        if self.beta > 0.0:
            self.state += [self.sd_ip, self.e_damp]
        # the highest von Mises stress every element has seen, kept by the element kernel at every step; ``vm_now`` and
        # ``vm_out`` are for the same stress at a stored time and for the largest entry of either. With
        # ``options.peak_stress`` off the kernel is the one compiled without those lines, and the arrays stay zero.
        self.follow_peak = bool(options.peak_stress)
        self.vm_peak = wp.zeros(ne, dtype=S, device=dev)
        self.vm_kept = wp.zeros(ne, dtype=S, device=dev)  # ``vm_peak`` as of the last energy record that passed its checks
        self.vm_now = wp.zeros(ne, dtype=S, device=dev)
        self.vm_out = wp.zeros(1, dtype=S, device=dev)
        self.points_now = 0.0
        if self.follow_peak:
            self.state.append(self.vm_peak)
        # contact: an object that writes nodal forces between the element kernel and the nodal update, lowers the
        # step bound of the step, and keeps its own changing arrays in ``state`` (rolled back with the rest)
        self.contact = None
        self.fcon = wp.zeros(1, dtype=V, device=dev)
        if contact is not None:
            self.contact = _build_contact(contact, mesh, materials, dev, dtype, ref, mask, u0, self.viscous_factor)
            if self.beta > 0.0:
                # the contact puts its frequency into the stable step, and with stiffness damping the rule for that changes
                if not hasattr(self.contact, "set_stiffness_damping"):
                    raise NotSupportedError(
                        "this contact object does not take stiffness damping into its stable step", code="contact_stiffness_damping",
                        hint="run without stiffness damping, or with the contact of fea.explicit.contact")
                self.contact.set_stiffness_damping(self.beta)
            self.fcon = self.contact.force
            self.state += list(self.contact.state)
            self.step_can_change = True  # the stable step falls when nodes meet: keep the rollback armed
        self.backup = None
        self.graph = None
        self.damping = float(options.mass_damping)
        self.bodies = [int(b) for b in np.unique(mesh.tet_body)]
        self.body_sums = _body_blocks(wp, mesh, materials, self.bodies, dev) if 1 < len(self.bodies) <= MAX_BODY_SERIES else None

    # ---------------------------------------------------------------- launches
    def _launch_forces(self, material_step: bool = False) -> None:
        wp, k, dev = self.wp, self.k, self.dev
        kernel, v = k.element_kernels[self.n_therm > 0, self.beta > 0.0, self.follow_peak], self.v
        if material_step:  # the change of displacement of a whole step is no small number: it is read in double precision
            kernel, v = k.wide_kernel(self.n_therm > 0, self.follow_peak), self.vel
        wp.launch(
            kernel, dim=self.ne, device=dev,
            inputs=[self.conn, self.mat, self.model, self.lam, self.mu, self.hard_off, self.hard_eps, self.hard_sig,
                    self.dnref, self.jit, self.wdet, self.gm, self.u, v, self.scal, self.b1, self.b2,
                    self.ebar, self.alpha, self.dt_elem, self.floc, self.e_plast, self.e_visc, self.qv_ip,
                    self.cnt, self.amp_therm, self.therm, self.n_therm, self.x_ip, self.g_ip, self.e_heat,
                    self.beta, self.sd_ip, self.e_damp, self.vm_peak],
        )
        if self.contact is not None:
            # here u is u(n+1) and v the half-step velocity; the element kernel has left its step bound in scal[2]
            self.contact.step(self.u, self.v, self.scal)
        # loads that follow the shape: on u(n+1), with the amplitudes of t(n+1), the same instant as the element forces
        if self.moments:  # zero where a moment acts; the pressures then set their nodes, and the moments add to either
            wp.launch(k.follower_clear, dim=self.moment_nodes.shape[0], device=dev, inputs=[self.moment_nodes, self.fol])
        if self.press is not None:
            p = self.press
            wp.launch(k.pressure_faces, dim=self.n_press_tris, device=dev,
                      inputs=[p.tri, p.xrel, p.p, p.hist, self.amp_fol, p.shape, p.dr, p.ds, self.u, self.cnt, p.ploc])
            wp.launch(k.pressure_gather, dim=self.n_press_nodes, device=dev, inputs=[p.node, p.off, p.slot, p.ploc, self.fol])
        for m in self.moments:
            wp.launch(k.moment_rows, dim=m.n, device=dev, inputs=[m.node, m.xrel, m.off, m.col, m.val, self.u, m.yraw])
            wp.launch(k.moment_blocks, dim=m.blocks, device=dev, inputs=[m.node, m.xrel, m.share, m.yraw, self.u, m.start, m.sums, m.outer])
            wp.launch(k.moment_solve, dim=1, device=dev,
                      inputs=[m.sums, m.outer, self.amp_fol, self.cnt, m.column, m.area, m.vector, m.par])
            wp.launch(k.moment_forces, dim=m.n, device=dev, inputs=[m.node, m.share, m.yraw, m.par, self.fol])
        wp.launch(
            k.gather_update, dim=self.nn, device=dev,
            inputs=[self.adj_off, self.adj_slot, self.floc, self.mass, self.load_pat, self.amp_load, self.load_free,
                    self.grav, self.bc_mask, self.vel, self.v, self.acc, self.fint, self.fext, self.work, self.scal, self.cnt,
                    self.damping, self.fcon, int(self.contact is not None), self.fol, int(self.has_follower)],
        )
        if self.n_slide:
            wp.launch(k.slide_project, dim=self.n_slide, device=dev, inputs=[self.slide_node, self.slide_mat, self.vel, self.v, self.acc])

    def _launch_step(self) -> None:
        wp, k, dev = self.wp, self.k, self.dev
        wp.launch(k.begin_step, dim=1, inputs=[self.scal, self.cnt], device=dev)
        wp.launch(
            k.kick_drift, dim=self.nn, device=dev,
            inputs=[self.u, self.vel, self.v, self.acc, self.bc_mask, self.bc_amp, self.bc_scale, self.amp_bc, self.scal, self.cnt,
                    self.damping],
        )
        self._launch_forces()

    def _tables(self, times: np.ndarray) -> None:
        """Upload the load, support and body-acceleration amplitudes at the given times (one row per step)."""
        n = len(times)
        if self.n_load:
            table = np.zeros((self.max_chunk, self.n_load))
            for kk, amplitude in enumerate(self.load_amplitudes):
                table[:n, kk] = 1.0 if amplitude is None else [float(amplitude(float(t))) for t in times]
            self.amp_load.assign(table.astype(self.npf))
        if self.n_fol:
            table = np.zeros((self.max_chunk, self.n_fol))
            for kk, amplitude in enumerate(self.fol_amplitudes):
                table[:n, kk] = 1.0 if amplitude is None else [float(amplitude(float(t))) for t in times]
            self.amp_fol.assign(table.astype(self.npf))
        if self.n_therm:
            table = np.zeros((self.max_chunk, self.n_therm))
            for kk, amplitude in enumerate(self.therm_amplitudes):
                table[:n, kk] = 1.0 if amplitude is None else [float(amplitude(float(t))) for t in times]
            self.amp_therm.assign(table.astype(self.npf))
        if self.n_bc:
            table = np.zeros((self.max_chunk, self.n_bc))
            for kk, amplitude in enumerate(self.bc_amplitudes):
                table[:n, kk] = [float(amplitude(float(t))) for t in times]
            self.amp_bc.assign(table)
        g = self.options.body_acceleration
        if g is not None:
            table = np.zeros((self.max_chunk, 3))
            table[:n] = [np.asarray(g(float(t)), dtype=np.float64) for t in times] if callable(g) else np.asarray(g, dtype=np.float64)
            self.grav.assign(table.astype(self.npf))
        if self.general_load is not None:
            self.load_free.assign(_node_vectors(self.general_load(float(times[0])), self.nn, "f_ext(t)").astype(self.npf))

    def initial_forces(self, t: float = 0.0) -> float:
        """Evaluate forces and accelerations at the start (loads at time ``t``). Returns the stable-step bound of the start configuration."""
        self._tables(np.array([float(t)]))
        self.scal.assign(np.array([0.0, 0.0, K.DT_UNSET, K.DT_UNSET]))
        self.cnt.assign(np.array([0], np.int32))
        if self.contact is not None:
            self.contact.begin_chunk(self.u, self.v, 0.0, 0)
        self._launch_forces()
        return float(self.scal.numpy()[K.SCAL_DT_LAST])

    def material_step(self, start: PlasticState, displacement: np.ndarray) -> None:
        """One step of the material law with no time in it: from the state ``start`` straight to ``displacement``.

        The element kernel takes the plastic model from the shape of the step before to the shape of this one, and it
        gets the shape before from the velocity and the length of the step. So the change of displacement goes in as
        the velocity of a step of length one, which is the same thing to the kernel as any step of the time loop with
        that change. That velocity is no speed of the material: the bulk viscosity and the stiffness damping are off
        for this evaluation, and the forces are those of the material alone.

        The kernels of the time loop read the velocity at the nodes in the working precision and take its differences
        inside an element. The change of a whole step may be a far turn of the body or a far move of a part of it, of
        which those differences are a small share, so this step runs the element kernel that reads the change in
        double precision (``wide_kernel``; in double precision every element kernel does). Read in single precision
        a turn cost the more digits the more elements the body has along (measured on a yielded steel bar turned by
        137 degrees about one end in one step, the mean of the change over the bar taken off first: forces wrong by
        0.37 % of their largest with 2 elements along and by 43 % with 400 of the same elements; read in double
        precision 0.29 % with either), and a far move cost all of them (forces wrong by 5.9 times their size at 112 m,
        with nothing taken off)."""
        change = displacement - start.displacement
        self.u.assign(displacement)
        self.vel.assign(change)
        if self.vel is not self.v:  # its copy in the working precision, kept in step with it
            self.v.assign(change.astype(self.npf))
        self.ebar.assign(start.elastic_shape.astype(self.npf))
        self.alpha.assign(start.plastic_strain.astype(self.npf))
        self._tables(np.array([0.0]))
        self.scal.assign(np.array([0.0, 1.0, K.DT_UNSET, K.DT_UNSET]))
        self.cnt.assign(np.array([0], np.int32))
        viscous = self.b1, self.b2, self.beta
        self.b1 = self.b2 = self.beta = 0.0  # with no stiffness damping the kernel is the one compiled without it
        self._launch_forces(material_step=True)
        self.b1, self.b2, self.beta = viscous

    def capture(self) -> None:
        """Record one time step as a CUDA graph so that a step costs one launch."""
        if self.dev.is_cuda:
            wp = self.wp
            with wp.ScopedCapture(device=self.dev) as cap:
                self._launch_step()
            self.graph = cap.graph

    def save(self) -> None:
        wp = self.wp
        if self.backup is None:
            self.backup = [wp.empty_like(a) for a in self.state]
        for dst, src in zip(self.backup, self.state, strict=True):
            wp.copy(dst, src)

    def restore(self) -> None:
        for dst, src in zip(self.state, self.backup, strict=True):
            self.wp.copy(dst, src)

    def advance(self, t: float, dt: float, n: int, bound: float) -> tuple[float, float]:
        """Run ``n`` steps of size ``dt`` from time ``t``. Returns (smallest bound met at a step start, bound at the end)."""
        self._tables(t + dt * np.arange(1, n + 1))
        self.scal.assign(np.array([t, dt, bound, K.DT_UNSET]))
        self.cnt.assign(np.array([-1], np.int32))
        if self.contact is not None:  # outside the captured step: the search lists for the steps that follow (also after a rollback)
            self.contact.begin_chunk(self.u, self.v, float(dt), int(n))
        if self.graph is not None:
            for _ in range(n):
                self.wp.capture_launch(self.graph)
        else:
            for _ in range(n):
                self._launch_step()
        s = self.scal.numpy()
        return float(s[K.SCAL_DT_CHUNK]), float(s[K.SCAL_DT_LAST])

    # ---------------------------------------------------------------- reporting
    def _largest(self, values) -> float:
        """The largest entry of a device array of stresses (none is negative)."""
        self.vm_out.fill_(-1.0)
        self.wp.launch(self.k.largest_of, dim=values.shape[0], device=self.dev, inputs=[values, self.vm_out])
        return float(self.vm_out.numpy()[0])

    def stress_peak(self) -> float:
        """The highest von Mises stress any integration point has had at any time step so far, in Pa."""
        return self._largest(self.vm_peak)

    def keep_peak(self) -> float:
        """Take the peaks as they stand as those a result gives (``vm_kept``), and return the highest, in Pa. It is
        called at an energy record that passed its checks: the steps after it of a run that is stopped, or the record at
        which a run blew up, do not reach a result."""
        self.wp.copy(self.vm_kept, self.vm_peak)
        return self._largest(self.vm_kept)

    def usable_step(self, dt0: float) -> float:
        """The stable step of an element whose bound without damping, ``2 / omega``, is ``dt0``: shortened by the linear
        bulk viscosity and by the stiffness damping."""
        if self.beta <= 0.0:
            return self.viscous_factor * dt0
        xi = self.b1 + self.beta / dt0
        return dt0 / (math.sqrt(1.0 + xi * xi) + xi)

    def energies(self) -> np.ndarray:
        """Sums over the mesh: kinetic, kinetic of constrained dofs, nodal internal work, external work, damping loss
        (by mass and by stiffness), leapfrog term, stored elastic energy, plastic dissipation, viscous dissipation, and
        what the change of the temperatures has put into the stored energy (zero without thermal strain)."""
        wp, k = self.wp, self.k
        wp.launch(
            k.node_energy, dim=self.nn, device=self.dev,
            inputs=[self.mass, self.v, self.acc, self.bc_mask, self.work, self.scal, self.node_e],
        )
        wp.launch(
            k.elem_energy, dim=self.ne, device=self.dev,
            inputs=[self.conn, self.mat, self.model, self.lam, self.mu, self.dnref, self.jit, self.wdet, self.u, self.ebar,
                    self.e_plast, self.e_visc, self.elem_e, self.x_ip, self.n_therm],
        )
        heat = float(wp.utils.array_sum(self.e_heat)) if self.n_therm else 0.0
        nodal = np.array(wp.utils.array_sum(self.node_e), dtype=np.float64)
        if self.beta > 0.0:
            nodal[4] += float(wp.utils.array_sum(self.e_damp))  # the loss by stiffness damping joins that by mass damping
        return np.concatenate([nodal, np.asarray(wp.utils.array_sum(self.elem_e)), [heat]])

    def body_energies(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Kinetic and internal energy (stored elastic plus plastic) of every body in ``bodies``; None for one body, or for more
        than are recorded. Call it after ``energies``, whose nodal and element values it adds up."""
        if self.body_sums is None:
            return None
        out = []
        for name, values in (("body_kinetic", self.node_e), ("body_internal", self.elem_e)):
            start, item, share, first, blocks = self.body_sums[name]
            inputs = [start, item, share, values, blocks] if share is not None else [start, item, values, blocks]
            self.wp.launch(getattr(self.k, name), dim=blocks.shape[0], device=self.dev, inputs=inputs)
            out.append(np.add.reduceat(blocks.numpy(), first))
        return out[0], out[1]

    def held_acceleration(self, t: float, dt: float) -> np.ndarray:
        """Acceleration (n_nodes, 3) of the dofs with a prescribed motion: the second difference of the prescribed
        displacement over the step ``dt`` around ``t`` (one-sided at ``t = 0``). Zero on every other dof."""
        a = np.zeros((self.nn, 3))
        if dt > 0.0:
            first = max(t - dt, 0.0)  # at the start the three points are 0, dt and 2 dt
            for kk, amplitude in enumerate(self.bc_amplitudes):
                second = (float(amplitude(first + 2.0 * dt)) - 2.0 * float(amplitude(first + dt)) + float(amplitude(first))) / (dt * dt)
                sel = self.host_amp == kk
                a[sel] = self.host_scale[sel] * second
        return a

    def fields(self, store_ip: bool, t: float = 0.0, dt: float = 0.0) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Nodal displacement, velocity, acceleration, stress, plastic strain and reaction force (and the
        integration-point values) on the host. ``t`` and ``dt`` are the time and the size of the step just taken."""
        wp, k, dev = self.wp, self.k, self.dev
        if self.sig_ip is None:
            self.sig_ip = wp.zeros((self.ne, 4), dtype=k.V6, device=dev)
            self.sig_loc = wp.zeros((self.ne, 10), dtype=k.V6, device=dev)
            self.eps_loc = wp.zeros((self.ne, 10), dtype=k.S, device=dev)
            self.sig_node = wp.zeros(self.nn, dtype=k.V6, device=dev)
            self.eps_node = wp.zeros(self.nn, dtype=k.S, device=dev)
        wp.launch(
            k.recover_stress, dim=self.ne, device=dev,
            inputs=[self.conn, self.mat, self.model, self.lam, self.mu, self.dnref, self.jit, self.u, self.ebar, self.alpha,
                    self.sig_ip, self.sig_loc, self.eps_loc, self.x_ip, self.n_therm],
        )
        wp.launch(
            k.node_average, dim=self.nn, device=dev,
            inputs=[self.adj_off, self.adj_slot, self.sig_loc, self.eps_loc, self.sig_node, self.eps_node],
        )
        # the highest von Mises stress at the integration points now: what the stored times alone would give for the peak
        if self.follow_peak:
            wp.launch(k.von_mises_of_points, dim=self.ne, device=dev, inputs=[self.sig_ip, self.vm_now])
            self.points_now = self._largest(self.vm_now)
        velocity = self.vel.numpy().astype(np.float64)
        # free dofs: the device holds (f_ext - f_int) / m, and mass damping takes alpha v off it;
        # held dofs: zero when fixed, the second difference of the prescribed path otherwise
        held = self.held
        acceleration = np.where(held, self.held_acceleration(t, dt), self.acc.numpy().astype(np.float64) - self.damping * velocity)
        # the force the supports put on the body: m a = f_ext - f_int - alpha m v + reaction, on held dofs only
        inertia = self.ref.mass_node[:, None] * (acceleration + self.damping * velocity)
        applied = self.fext.numpy().astype(np.float64)
        if self.contact is not None:  # a contact force on a held dof is carried by the support too
            applied = applied + self.fcon.numpy().astype(np.float64)
        reaction = np.where(held, self.fint.numpy().astype(np.float64) - applied + inertia, 0.0)
        if self.n_slide:
            # a node on a sliding plane: the support carries what of the forces lies in the directions it holds (its dofs
            # that are held at zero are among them; one that follows a prescribed motion keeps the value from above)
            at = self.slide_nodes
            unbalanced = self.fint.numpy().astype(np.float64)[at] - applied[at]
            off_plane = unbalanced - np.einsum("nij,nj->ni", self.slide_keep, unbalanced)
            moved = self.host_amp[at] >= 0
            reaction[at] = np.where(moved, reaction[at], off_plane)
        stress = self.sig_node.numpy().astype(np.float64)
        at_points = self.sig_ip.numpy().astype(np.float64) if store_ip or self.has_j2 else None
        plastic = self.alpha.numpy().astype(np.float64) if self.has_j2 else np.zeros((self.ne, 4))
        self.yield_limit = None
        if self.has_j2:  # the fit to the nodes overshoots where the stress stops at yield
            stress, limit = limit_to_yield(self.mesh, stress, self.yield_laws, plastic, at_points)
            self.yield_limit = limit.record()
        node = {
            "displacement": self.u.numpy().copy(),
            "velocity": velocity,
            "acceleration": acceleration,
            "stress": stress,
            "plastic_strain": self.eps_node.numpy().astype(np.float64),
            "reaction_force": reaction,
        }
        elem = {"stress_ip": at_points, "plastic_strain_ip": plastic} if store_ip else {}
        return node, elem


def _shape_faults(shape: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where an elastic shape ``bbar_e - I`` (..., 6) is one that no material holds, how far the volume of ``bbar_e`` is
    from one, and how far it may be.

    ``bbar_e`` is ``F_e F_e^T`` of the elastic part of the deformation at unit volume: positive definite, with a
    determinant of one. The element kernel keeps the determinant by a series: it stores the deviator ``d`` with the
    trace ``3 t``, ``t = |d|^2 / 6 - det(d) / 3``, which gives ``det(bbar_e) = 1 + t^3 - t det(d)``, and it stores the six
    numbers in the working precision. A state is taken when its determinant is as close to one as that: within
    ``|t|^3 + |t det(d)|``, within what rounding each of the six numbers by the share ``SHAPE_ROUNDING`` of itself
    can move the determinant (that share of the sum of every number times its cofactor in ``bbar_e``), and within
    ``SHAPE_DUST``, which is what the kernel leaves in the determinant whatever the six numbers are and is all there
    is to see where they are next to nothing: in material with no strain that a step turned. The three are added.
    So a state made by hand at a determinant of exactly one is taken, one made in double precision as ``bbar_e - I``
    is taken too (measured from no strain to stretches of 2.5), and so is every state the kernel hands back in either
    precision while its series holds: above an elastic stretch of two it leaves a ``bbar_e`` that is not positive
    definite (measured in a stretch at unit volume: the smallest eigenvalue is 0.03 at a stretch of 2.05 and -0.09 at
    2.1), which is refused like any other. Material that yields is far from there: the stress of a stretch of two at
    unit volume is 3.5 times the shear modulus."""
    a, b, c, d, e, f = (shape[..., k] for k in range(6))

    def determinant(a, b, c):
        return a * (b * c - e * e) - d * (d * c - e * f) + f * (d * e - b * f)

    # det(I + h) - 1 from the invariants of h, as the kernel has it: no digits are lost to the one
    volume = (a + b + c) + (a * b + a * c + b * c - d * d - e * e - f * f) + determinant(a, b, c)
    mean = (a + b + c) / 3.0
    size2 = (a - mean) ** 2 + (b - mean) ** 2 + (c - mean) ** 2 + 2.0 * (d * d + e * e + f * f)
    twist = determinant(a - mean, b - mean, c - mean)
    series = size2 / 6.0 - twist / 3.0
    p, q, r = 1.0 + a, 1.0 + b, 1.0 + c  # the diagonal of bbar_e, and below its cofactors
    lower = p * q - d * d
    rounding = (np.abs(a * (q * r - e * e)) + np.abs(b * (p * r - f * f)) + np.abs(c * lower)
                + 2.0 * (np.abs(d * (e * f - d * r)) + np.abs(e * (d * f - p * e)) + np.abs(f * (d * e - q * f))))
    allowed = np.abs(series) ** 3 + np.abs(series * twist) + SHAPE_ROUNDING * rounding + SHAPE_DUST
    positive = (p > 0.0) & (lower > 0.0) & (1.0 + volume > 0.0)
    return ~positive | (np.abs(volume) > allowed), volume, allowed


def _plastic_start(state: PlasticState | None, mesh: Mesh, plastic_bodies) -> PlasticState:
    """The state a step of the plastic model starts from, checked and as float64 arrays. None: material that has not
    yielded, at no displacement. ``plastic_bodies``: the ids of the bodies with the plastic model."""
    nn, ne = mesh.n_nodes, mesh.n_tets
    if state is None:
        return PlasticState(np.zeros((nn, 3)), np.zeros((ne, 4, 6)), np.zeros((ne, 4)))
    if not isinstance(state, PlasticState):
        raise InputError(f"state must be a PlasticState record, got {type(state).__name__}",
                         hint="pass the state an earlier call of internal_forces returned")
    shape = np.asarray(state.elastic_shape, dtype=np.float64)
    strain = np.asarray(state.plastic_strain, dtype=np.float64)
    if shape.shape != (ne, 4, 6) or strain.shape != (ne, 4):
        raise InputError(
            f"the plastic state must hold elastic_shape ({ne}, 4, 6) and plastic_strain ({ne}, 4) for this mesh, got "
            f"{shape.shape} and {strain.shape}", hint="a state belongs to the mesh it was made on")
    at = _node_vectors(state.displacement, nn, "the displacement of the plastic state")
    if not (np.isfinite(at).all() and np.isfinite(shape).all() and np.isfinite(strain).all()):
        raise InputError("the plastic state must hold finite values",
                         hint="its displacement, its elastic shape and its plastic strain are all read by the step")
    if strain.min(initial=0.0) < 0.0:
        raise InputError("the equivalent plastic strain of a plastic state cannot be negative")
    elastic = ~np.isin(mesh.tet_body, list(plastic_bodies))  # the kernel reads no state there: say so, do not drop it
    if shape[elastic].any() or strain[elastic].any():
        raise InputError("the plastic state holds values in elements of a body that does not use the j2 model",
                         hint="a state belongs to the material models it was made with; those elements hold zeros")
    faulty, volume, allowed = _shape_faults(shape)
    if faulty.any():
        element, point = (int(i) for i in np.argwhere(faulty)[0])
        raise InputError(
            f"the elastic shape of the plastic state is one that no material holds at {int(faulty.sum())} of {faulty.size} "
            f"integration points: I + elastic_shape must be positive definite and at unit volume, and at point {point} of "
            f"element {element} its determinant less one is {volume[element, point]:.3g} (taken up to {allowed[element, point]:.3g})",
            hint="pass the state an earlier call of internal_forces returned, or one made by hand that holds bbar_e - I with "
                 "det(bbar_e) = 1; a state the kernel made at an elastic stretch above two is none (its series for the volume ends there)")
    return PlasticState(at, shape, strain)


def internal_forces(
    mesh: Mesh,
    materials: dict[int, Material],
    displacement: np.ndarray,
    *,
    device: int | str | None = None,
    dtype: str = "float64",
    options: ExplicitOptions = ExplicitOptions(),
    thermal: ThermalStrain | Sequence[ThermalStrain] | None = None,
    velocity: np.ndarray | None = None,
    state: PlasticState | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, PlasticState]:
    """Internal nodal forces (n_nodes, 3) in newtons and nodal Cauchy stress (n_nodes, 6) for a displacement field.

    One evaluation of the element kernel with no time stepping: for checks against a stiffness matrix
    and for looking at a material model.
    ``thermal``: thermal strains, taken at time zero. ``velocity``: nodal velocities (n_nodes, 3) in m/s, which the
    bulk viscosity and the stiffness damping of ``options`` answer with their part of the forces; the stress
    returned is that of the material alone.

    The elastic models have one answer for a displacement field: the call returns ``(forces, stress)``.

    The plastic model (``j2``) has no such answer, because its stress depends on the way the material came. With a
    body of that model one call is one step of the material law, the step the time loop takes at every time step:
    from the state the material arrives in straight to ``displacement``. ``state`` is that state (``PlasticState``:
    the displacement it belongs to and what the integration points hold); None is material that has not yielded, at
    no displacement. The call returns ``(forces, stress, state)`` with the state the step ends in, which the next
    call takes, so a load history is walked call by call. What one call means:

    * Where no material yields during the step, the answer is that of the elastic law the model has below yield,
      from the state given. Such steps add up: two of them end where one does (measured: to 1e-12 of the stress at
      the elastic strains of steel, and to 1e-6 at elastic strains of 10 %, where it shows that the kernel keeps
      the elastic shape change at unit volume to third order in its size).
    * Where material yields, the answer depends on the steps taken: the stress is brought back to the yield surface
      once, at the end of the step, along the trial stress of the whole step. The same displacement reached in one
      step, in several, or by a detour gives other stresses and other plastic strains (measured on a bar stretched
      to a plastic strain of 5 %: in one step the plastic strain is 2.5 % from that of the stress-strain curve, in
      fifty steps 0.2 %). One call from material that has not yielded is therefore not "the" stress of the plastic
      model at ``displacement``; it is the stress after that one step.
    * The stress is the nodal stress as a run stores it: where material has yielded it is cut back to what the
      material can carry (``fea.results.yield_limit``). ``state`` holds the values of the integration points.
    * In single precision a run holds the velocity of a time step at the nodes in single precision, which costs its
      small steps nothing. The change of displacement of one call is no small step, so this step reads it in double
      precision and takes its differences inside each element: the number of elements of the body does not enter,
      and a move of a body as a whole enters only from far off (measured on a bar of 2 cm: the figures below, the
      same to three digits, for moves up to 10 km; at 1000 km 0.35 % of the forces where it is 0.29 % near, and
      double precision loses 0.03 % there; at 100,000 km 3 %, in double precision as well). One call that turns a
      body far still loses digits in the arithmetic of the element, and the more the longer or the flatter the
      element is (measured on yielded steel turned by 137 degrees in one call, forces and stress: 0.04 % and 0.07 %
      with cubes, the same with 48 elements and with 384000; 0.29 % and 0.11 % with elements four times as long as
      wide; 1.3 % and 0.49 % at 16 times; 6.2 % and 3.3 % at 64 times; 3.8 % and 0.66 % with elements 64 times as
      wide as thick). In double precision, the default, the same turn loses 1e-11 on a bar of 2 cm, 6e-9 on one of
      4 m, and 2e-10 with the elements 64 times as long as wide.

    Elements of a body with an elastic model are evaluated as in any call, and hold zeros in the state.

    The plastic model takes no ``velocity`` here (refused by name): the kernel reads the change of displacement of
    the step where a time step has its velocity, so the forces of a call with the plastic model are those of the
    material alone. ``state`` without a body of the plastic model is refused too, and so is a step of the plastic model
    that could not hand back a state: a displacement, of the call or of ``state``, that is not finite, and a ``state``
    that no material holds (``PlasticState`` says what is checked). ``dtype`` is ``"float64"`` or ``"float32"``.
    """
    run = _Run(mesh, materials, None, None, None, velocity, device, dtype, options, thermal=thermal)
    if not run.has_j2:
        if state is not None:
            raise InputError("a plastic state was given, but no body uses the j2 model",
                             hint="leave state out: an elastic model has one answer for a displacement field")
        run.u.assign(_node_vectors(displacement, mesh.n_nodes, "displacement"))
        run.initial_forces()
        node, _ = run.fields(False)
        return run.fint.numpy().astype(np.float64), node["stress"]
    if velocity is not None:
        raise NotSupportedError(
            "internal_forces takes no velocity with the j2 model: the forces that the bulk viscosity and the stiffness damping "
            "answer a velocity with are not built for a step of the plastic model", code="plastic_step_velocity",
            hint="leave velocity out for the forces of the material alone; a run (run_explicit) has the viscous forces of every model")
    start = _plastic_start(state, mesh, run.yield_laws)
    end = _node_vectors(displacement, mesh.n_nodes, "displacement")
    if not np.isfinite(end).all():
        raise InputError("the displacement of a step of the j2 model must hold finite values",
                         hint="the step would hand back a state that is none: the next call starts from what this one ends in")
    run.material_step(start, end)
    node, _ = run.fields(False)
    reached = PlasticState(end.copy(), run.ebar.numpy().astype(np.float64), run.alpha.numpy().astype(np.float64))
    return run.fint.numpy().astype(np.float64), node["stress"], reached


def pressure_forces(
    mesh: Mesh,
    materials: dict[int, Material],
    pressure: FacePressure | Sequence[FacePressure],
    displacement: np.ndarray,
    *,
    time: float = 0.0,
    device: int | str | None = None,
    dtype: str = "float64",
    options: ExplicitOptions = ExplicitOptions(),
) -> np.ndarray:
    """Nodal forces (n_nodes, 3) in newtons of pressures that follow the surface, on the shape moved by ``displacement``
    and with their amplitudes at ``time``.

    One evaluation of the kernels of the time loop with no time stepping, for checks against ``fea.nonlinear.follower``.
    """
    run = _Run(mesh, materials, None, None, None, None, device, dtype, options, None, pressure)
    if run.press is None:
        raise InputError("no pressure was given")
    run.u.assign(_node_vectors(displacement, mesh.n_nodes, "displacement"))
    run.initial_forces(time)
    return run.fol.numpy().astype(np.float64)


def moment_forces(
    mesh: Mesh,
    materials: dict[int, Material],
    moment: FaceMoment | Sequence[FaceMoment],
    displacement: np.ndarray,
    *,
    time: float = 0.0,
    device: int | str | None = None,
    dtype: str = "float64",
    options: ExplicitOptions = ExplicitOptions(),
) -> np.ndarray:
    """Nodal forces (n_nodes, 3) in newtons of moments that keep their direction, on the shape moved by ``displacement``
    and with their amplitudes at ``time``.

    One evaluation of the kernels of the time loop with no time stepping, for checks against ``fea.nonlinear.moment``.
    """
    run = _Run(mesh, materials, None, None, None, None, device, dtype, options, None, None, moment)
    if not run.moments:
        raise InputError("no moment was given")
    run.u.assign(_node_vectors(displacement, mesh.n_nodes, "displacement"))
    run.initial_forces(time)
    return run.fol.numpy().astype(np.float64)


def _check_inputs(duration: float, output_interval: float, dtype: str, options: ExplicitOptions) -> None:
    if not (duration > 0.0 and math.isfinite(duration)):
        raise InputError("duration must be a positive time in seconds")
    if not (output_interval > 0.0):
        raise InputError("output_interval must be a positive time in seconds")
    _check_dtype(dtype)
    if not (0.0 < options.dt_safety <= 1.0):
        raise InputError("dt_safety must be in (0, 1]")
    if (options.bulk_viscosity_linear < 0.0 or options.bulk_viscosity_quadratic < 0.0 or options.mass_damping < 0.0
            or not options.stiffness_damping >= 0.0):
        raise InputError("bulk viscosity and damping coefficients cannot be negative")
    if options.dt_fixed is not None and not options.dt_fixed > 0.0:
        raise InputError("dt_fixed must be positive")
    if options.energy_interval is not None and not options.energy_interval > 0.0:
        raise InputError("energy_interval must be positive")
    if options.max_chunk_steps < 1:
        raise InputError("max_chunk_steps must be at least 1")
    if options.energy_min_steps < 0:
        raise InputError("energy_min_steps cannot be negative")


def _schedule(duration: float, output_interval: float, energy_interval: float | None) -> list[tuple[float, bool]]:
    """Record times in order as (time, write an output step). Times closer than a sliver are merged."""
    def multiples(interval: float) -> np.ndarray:
        count = duration / interval
        if count > MAX_RECORDS:
            raise InputError(
                f"{count:.3g} records were asked for (limit {MAX_RECORDS:.0e})", hint="raise output_interval or energy_interval"
            )
        k = np.arange(1, math.floor(count) + 1)
        return k[k * interval < duration * (1.0 - SLIVER)] * interval

    outputs = np.append(multiples(output_interval), duration)
    times = [(float(x), True) for x in outputs]
    if energy_interval:
        gap = SLIVER * duration
        idx = np.searchsorted(outputs, multiples(energy_interval))
        for x, i in zip(multiples(energy_interval), idx, strict=True):
            near = min(abs(outputs[min(i, len(outputs) - 1)] - x), abs(outputs[max(i - 1, 0)] - x))
            if near > gap:
                times.append((float(x), False))
    return sorted(times)


def _next_record(schedule: list[tuple[float, bool]], index: int, t: float, dt: float, min_steps: int) -> int:
    """Index of the record to step to: energy-only records nearer than ``min_steps`` steps of ``dt`` are passed over."""
    while not schedule[index][1] and schedule[index][0] - t < min_steps * dt:
        index += 1  # the last record is an output step, so this ends
    return index


def _contact_history(touching: dict[str, list]) -> dict:
    """The contact records as arrays. Impulses the contact object did not sum in every step are integrated from the forces."""
    exact = all(value is not None for key in ("wall_impulse", "pair_impulse") for value in touching[key])
    out: dict = {}
    for key, values in touching.items():
        if key.endswith("_impulse") and not exact:
            time, force = np.asarray(touching["time"]), np.asarray(touching[key.replace("impulse", "force")])
            grown = 0.5 * (force[1:] + force[:-1]) * np.diff(time)[:, None, None] if len(time) > 1 else force[:0]
            out[key] = np.concatenate([np.zeros_like(force[:1]), np.cumsum(grown, axis=0)])
        else:
            out[key] = np.asarray(values)
    return out | {"impulse_every_step": exact}


def _missed_contact(seen: dict, t: float, n_steps: int) -> SolverError:
    """The error of a run whose contact search could not guarantee its lists, with the reason the contact object gives."""
    missed = int(seen["missed"])
    causes = {name: int(seen.get(name, 0)) for name in ("too_fast", "overrun", "dropped")}
    if causes["too_fast"]:
        why = "the surfaces close so fast that a node can cross the cut-off depth of a surface within one time step"
        hint = ("lower dt_safety so that the parts move less per step; a thin part has a small cut-off depth, so more thickness "
                "(or a larger contact option max_penetration) helps too")
    elif causes["dropped"] and not causes["overrun"]:
        why = "a node had more facets near it than its search list holds"
        hint = "raise the contact option max_candidates, or lower search_margin so that the lists reach less far"
    elif causes["overrun"] and not causes["dropped"]:
        why = "nodes moved further between two searches than the search margin"
        hint = "raise the contact option search_margin, or lower max_chunk_steps so that the search runs more often"
    else:
        why = "nodes moved further between two searches than the search margin, or a node had more facets near it than its list holds"
        hint = "raise the contact options search_margin and max_candidates, or lower max_chunk_steps so that the search runs more often"
    return SolverError(
        f"contact may have been missed before t = {t:.6g} s ({missed} time(s)): {why}. The run stops, because parts may have gone "
        "through each other unnoticed", code="contact_search", hint=hint,
        details={"time": t, "steps": n_steps, "missed": missed, **causes},
    )


def run_explicit(
    mesh: Mesh,
    materials: dict[int, Material],
    *,
    duration: float,
    f_ext: np.ndarray | NodalLoad | Sequence[NodalLoad] | Callable[[float], np.ndarray] | None = None,
    fixed_dofs: np.ndarray | Sequence[int] | None = None,
    prescribed: PrescribedMotion | Sequence[PrescribedMotion] | None = None,
    initial_velocity: np.ndarray | Sequence[float] | None = None,
    output_interval: float,
    device: int | str | None = None,
    dtype: str = "float32",
    options: ExplicitOptions = ExplicitOptions(),
    progress: Callable[[float, str], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    contact: ContactSetup | None = None,
    pressure: FacePressure | Sequence[FacePressure] | None = None,
    moment: FaceMoment | Sequence[FaceMoment] | None = None,
    thermal: ThermalStrain | Sequence[ThermalStrain] | None = None,
    sliding: SlidingPlane | Sequence[SlidingPlane] | None = None,
) -> ExplicitResult:
    """Integrate the motion of a TET10 mesh from rest or ``initial_velocity`` for ``duration`` seconds.

    ``pressure``: ``FacePressure`` records, pressures that follow the surface. Their force is worked out at every
    step on the deformed faces (normal to them, on their deformed area) and is part of the external force and of
    the external work. A pressure that keeps its first direction and area is a nodal force in ``f_ext``.
    What the turning of the faces adds to the stiffness (the load stiffness) is not in the estimate of the stable
    step: it is to the material's stiffness as the pressure is to the modulus.

    ``moment``: ``FaceMoment`` records, moments that keep their size and direction in space while their faces turn.
    Their forces are worked out at every step on the deformed positions of the faces, add up to no force and to the
    moment about every point, and are part of the external force and of the external work. A moment whose forces
    stay as they are at the start is a nodal force in ``f_ext`` (``fea.fem.loads.moment_vector``).

    ``thermal``: ``ThermalStrain`` records, the linear expansion ``alpha dT`` of every element or integration point
    times a function of time. The temperatures are given: no heat flows. The energy record then has the key
    ``thermal`` (``THERMAL_ENERGY_KEYS``), what the change of the temperatures put into the stored energy.

    ``sliding``: ``SlidingPlane`` records, nodes that slide without friction in planes fixed in space (a frictionless
    support on a flat face of any direction). Their motion along the normal is held at zero; the support does no work.

    ``contact``: surface pairs and rigid walls for the contact module (``ContactSetup``). Its forces enter every
    step, its energies join the energy record (``CONTACT_ENERGY_KEYS``) and ``ExplicitResult.contact`` keeps
    penetration, counts and wall forces at every record. A search that could not guarantee its lists stops the
    run (``SolverError`` code ``contact_search``).

    ``f_ext``: nodal forces in newtons, constant (an array of 3 values per node), one or more
    ``NodalLoad`` (pattern times a scalar function of time; these stay on the GPU), or a function of time
    returning the full array (uploaded every step: slow). ``fixed_dofs``: dof numbers held at zero.
    ``prescribed``: ``PrescribedMotion`` records. Body acceleration, damping, the material model and the
    time-step controls are in ``options``. Output steps are written every ``output_interval`` seconds
    and at the end. ``progress(fraction, message)`` and ``cancel() -> bool`` are polled between chunks.

    A run that stops early (``SolverError`` with code ``energy_balance``, ``time_step_collapsed`` or
    ``diverged``, or ``JobCancelled``) carries what it had as ``error.partial``, an ``ExplicitResult``
    whose ``time_reached`` is below ``duration``.
    """
    _check_inputs(duration, output_interval, dtype, options)
    t_setup = time.perf_counter()
    run = _Run(mesh, materials, f_ext, fixed_dofs, prescribed, initial_velocity, device, dtype, options, contact, pressure, moment,
               thermal, sliding)
    wp, opts = run.wp, options
    bound = run.initial_forces()
    if not (math.isfinite(bound) and bound > 0.0):
        raise SolverError("the stable time step of the start configuration is not a positive number", code="time_step_collapsed")
    run.capture()
    wp.synchronize_device(run.dev)
    setup_time = time.perf_counter() - t_setup

    fixed_step = opts.dt_fixed is not None
    can_roll_back = run.step_can_change and not fixed_step and run.max_chunk > 1
    bound0 = bound
    dt_safe = opts.dt_fixed if fixed_step else opts.dt_safety * bound
    dt_initial = dt_safe
    chunk_limit, good_chunks, rollbacks = run.max_chunk, 0, 0

    energy_keys = ENERGY_KEYS + (THERMAL_ENERGY_KEYS if run.n_therm else ()) + (CONTACT_ENERGY_KEYS if run.contact is not None else ())
    history: dict[str, list[float]] = {key: [] for key in energy_keys}
    body_history: list[tuple[np.ndarray, np.ndarray]] = []  # kinetic and internal energy of every body, per energy record
    touching: dict[str, list] = {key: [] for key in CONTACT_HISTORY_KEYS}  # the contact object's record, per energy record
    passed_through = 0  # largest number of nodes found deeper than the cut-off depth at a record
    steps: list[ResultStep] = []
    start: dict[str, float] = {}
    # the highest stress at the integration points: at every energy record, and at the stored times (of all and of every element)
    peak: dict = {"time": [], "von_mises": [], "stored": 0.0, "shown": np.zeros(mesh.n_tets)}
    largest_energy = 1e-300  # of any one kind, over the run so far: what the balance errors are measured against
    output_time = 0.0
    schedule = _schedule(duration, output_interval, opts.energy_interval)

    def record(t: float, write_fields: bool, dt_step: float) -> None:
        nonlocal output_time, largest_energy
        ke, ke_c, w_nodal, w_ext, w_damp, leap, strain, w_plast, w_visc, w_heat = run.energies()
        leap *= dt_step * dt_step  # dt^2 m a^2 / 8: what the kinetic energy at a step has over the leapfrog product
        if not start:
            start.update(kinetic=ke, constrained=ke_c, leapfrog=ke + strain - w_heat - leap)
        external = w_ext + (ke_c - start["constrained"])  # supports with prescribed motion also change the kinetic energy they carry
        seen = run.contact.record() if run.contact is not None else None
        w_contact = float(seen["nodal_work"]) if seen is not None else 0.0  # work of the contact forces on the free dofs
        total = ke + strain + w_plast + w_visc + w_damp - external - w_contact - w_heat
        # what the run starts with: its kinetic energy, and the strain energy of a body that starts strained (a support that
        # holds a displacement from the first instant puts its nodes there before the first step)
        start.setdefault("total", total)
        # The largest so far, not the energies of this moment: at the top of a bounce, or when a body comes back to rest, all of
        # them are near zero together, and the round-off left over would read as an error of 100 %.
        largest_energy = max(largest_energy, abs(ke), abs(strain) + abs(w_plast), abs(external), abs(w_damp), abs(w_visc), abs(w_contact),
                             abs(w_heat))
        error = abs(total - start["total"]) / largest_energy
        # the same balance with the leapfrog kinetic energy: free of the O((omega dt)^2) ripple of central differences
        leap_error = abs(total - leap - start["leapfrog"]) / largest_energy
        values = (t, ke, strain + w_plast, strain, w_plast, w_visc, w_damp, external, total, error, w_nodal, total - leap, leap_error)
        for key, value in zip(ENERGY_KEYS, values, strict=True):
            history[key].append(float(value))
        if run.n_therm:
            history[THERMAL_ENERGY_KEYS[0]].append(float(w_heat))
        by_body = run.body_energies()
        if by_body is not None:
            body_history.append(by_body)
        if seen is not None:
            nonlocal passed_through
            for key, name in zip(CONTACT_ENERGY_KEYS, ("nodal_work", "penalty", "friction", "wall_work", "energy_error"), strict=True):
                history[key].append(float(seen.get(name, 0.0)))
            touching["time"].append(float(t))
            for key in ("max_penetration", "frequency_ratio"):
                touching[key].append(float(seen.get(key, 0.0)))
            for key in ("active", "released", "missed"):
                touching[key].append(int(seen.get(key, 0)))
            for key in ("wall_force", "pair_force"):
                touching[key].append(np.asarray(seen.get(key, np.zeros((0, 3))), dtype=np.float64).reshape(-1, 3))
                summed = seen.get(key.replace("force", "impulse"))
                touching[key.replace("force", "impulse")].append(None if summed is None else np.asarray(summed, dtype=np.float64).reshape(-1, 3))
            passed_through = max(passed_through, touching["released"][-1])
            if touching["missed"][-1] > 0:
                raise _missed_contact(seen, t, n_steps)
        if not all(math.isfinite(x) for x in values):
            raise SolverError(
                f"the solution is no longer finite at t = {t:.6g} s", code="diverged",
                hint="the time step was too large for the model, or an element inverted; lower dt_safety",
                details={"time": t, "steps": n_steps},
            )
        if opts.energy_balance_limit is not None:
            details = {"time": t, "steps": n_steps, "balance_error": float(error), "leapfrog_balance_error": float(leap_error),
                       "kinetic": float(ke), "internal": float(strain + w_plast)}
            by_contact = ""
            if seen is not None:
                made = abs(history["contact_energy_error"][-1])
                details |= {"contact_energy_error": history["contact_energy_error"][-1], "max_penetration": touching["max_penetration"][-1]}
                if made > CONTACT_BLAME_SHARE * abs(total - start["total"]):
                    by_contact = (f"contact created or lost {made:.3g} J of it: lower the contact penalty or dt_safety, and look for a part "
                                  "that is wedged between surfaces; ")
            if error > UNSTABLE_BALANCE and n_steps >= UNSTABLE_MIN_STEPS:
                raise SolverError(
                    f"the energy grew without a source by t = {t:.6g} s: the time step is unstable",
                    code="energy_balance", hint=by_contact + "lower dt_safety (or dt_fixed); an element may also have collapsed", details=details,
                )
            if min(error, leap_error) > opts.energy_balance_limit:
                raise SolverError(
                    f"the energy balance is off by {100 * min(error, leap_error):.1f} % at t = {t:.6g} s "
                    f"(limit {100 * opts.energy_balance_limit:.1f} %)",
                    code="energy_balance",
                    hint=by_contact + "a collapsing element or a step close to unstable; lower dt_safety, or raise energy_balance_limit if the model is known to be sound",
                    details=details,
                )
        if run.follow_peak:  # after the checks: the record at which a run is stopped as unstable leaves no stress behind
            peak["time"].append(float(t))
            peak["von_mises"].append(run.keep_peak())
        if write_fields:
            t0 = time.perf_counter()
            node, elem = run.fields(opts.store_ip_fields, t, dt_step)
            if run.follow_peak:
                peak["stored"] = max(peak["stored"], run.points_now)
                np.maximum(peak["shown"], run.vm_now.numpy(), out=peak["shown"])
            meta = {key: history[key][-1] for key in energy_keys} | {"n_steps": n_steps}
            if run.yield_limit is not None:
                meta["yield_limit"] = run.yield_limit
            if seen is not None:
                meta["contact"] = {
                    "max_penetration": touching["max_penetration"][-1], "active": touching["active"][-1],
                    "released": touching["released"][-1], "wall_force": touching["wall_force"][-1].tolist(),
                    "pair_force": touching["pair_force"][-1].tolist(),
                }
            steps.append(
                ResultStep(index=len(steps), kind="time", value=t, label=f"t = {t:.6g} s", node_fields=node, elem_fields=elem, meta=meta)
            )
            output_time += time.perf_counter() - t0

    n_steps = 0
    t = 0.0
    dt_min, dt_max, bound_min = math.inf, 0.0, bound
    loop_time = 0.0

    def result() -> ExplicitResult:
        """What the run has so far: the whole run at its end, or the part before a stop."""
        ref = run.ref
        notes = list(NOTES)
        contact_history: dict = {}
        if run.contact is not None:
            report = run.contact.report
            said = report.get("notes", []) if isinstance(report, dict) else getattr(report, "notes", [])
            notes[0] = "Contact acts only between the surface pairs and rigid walls that were named; everything else passes through."
            notes[1:1] = [str(line) for line in said]
            if passed_through:
                notes.insert(1, f"{passed_through} {'contact point(s)' if getattr(report, 'scheme', '') == 'points' else 'node(s)'} went deeper than the contact's cut-off depth and got no force: they "
                                "are passing through a surface.")
            contact_history = _contact_history(touching) | {"report": report}
        if run.dev.is_cpu:
            notes.append("Ran on Warp's CPU device (one thread): a GPU run of the same model is orders of magnitude faster.")
        if ref.mass_added > 0.0:
            base = float(ref.mass_node.sum()) - float(ref.mass_added)
            notes.append(
                f"Mass scaling added {ref.mass_added:.4g} kg ({100 * ref.mass_added / base:.2f} % of the model) to "
                f"{ref.scaled_elements} elements to reach a step of {opts.mass_scaling_dt:.3g} s: inertia there is overstated."
            )
        body_energy = {}
        if body_history:
            sums = np.asarray(body_history)  # records, (kinetic, internal), bodies
            body_energy = {b: {"kinetic": sums[:, 0, i], "internal": sums[:, 1, i]} for i, b in enumerate(run.bodies)}
        elif len(run.bodies) == 1:
            body_energy = {run.bodies[0]: {key: np.asarray(history[key]) for key in ("kinetic", "internal")}}
        else:
            notes.append(f"the energies are recorded for the whole model only: it has {len(run.bodies)} bodies, more than {MAX_BODY_SERIES}")
        stress_peak: dict = {}
        if run.follow_peak:
            by_element = run.vm_kept.numpy().astype(np.float64)  # as of the last record: what the history ends with
            stress_peak = {"time": np.asarray(peak["time"]), "von_mises": np.asarray(peak["von_mises"]), "stored": float(peak["stored"]),
                           "element": int(by_element.argmax()) if by_element.size else -1, "by_element": by_element,
                           "stored_by_element": peak["shown"].copy()}
        return ExplicitResult(
            steps=steps,
            stress_peak=stress_peak,
            energy={key: np.asarray(values) for key, values in history.items()},
            body_energy=body_energy,
            n_steps=n_steps,
            wall_time=loop_time,
            element_steps_per_second=n_steps * run.ne / loop_time if loop_time > 0 else 0.0,
            dt_initial=float(dt_initial),
            dt_min=float(dt_min if n_steps else dt_initial),
            dt_max=float(dt_max if n_steps else dt_initial),
            stable_dt_estimate=float(bound0),
            stable_dt_min=float(bound_min),
            mass_total=float(ref.mass_node.sum()),
            mass_added=float(ref.mass_added),
            mass_scaled_elements=int(ref.scaled_elements),
            dtype=dtype,
            device=str(run.dev),
            rollbacks=rollbacks,
            time_reached=float(t),
            timings={"setup": setup_time, "loop": loop_time, "output": output_time},
            notes=notes,
            contact=contact_history,
            info={
                "n_nodes": run.nn, "n_elements": run.ne, "integrator": "central difference (velocity Verlet form)",
                "mass_lumping": "HRZ", "dt_safety": opts.dt_safety, "bulk_viscosity": [opts.bulk_viscosity_linear, opts.bulk_viscosity_quadratic],
                "mass_damping": opts.mass_damping, "stiffness_damping": opts.stiffness_damping, "max_chunk_steps": run.max_chunk, "warp": wp.config.version,
                # the bound of the elements alone at the start; ``stable_dt_estimate`` has contact in it
                "stable_dt_elements": run.usable_step(2.0 / math.sqrt(float(ref.omega2.max()))),
                # what the stiffness damping left of the stable step of the smallest element (1 without it)
                "stiffness_damping_step_factor": run.usable_step(2.0 / math.sqrt(float(ref.omega2.max())))
                / (run.viscous_factor * 2.0 / math.sqrt(float(ref.omega2.max()))),
            },
        )

    last_progress = time.perf_counter()
    t_loop = time.perf_counter()
    try:
        # the leapfrog energy at t = 0 needs the size of the first step
        index = _next_record(schedule, 0, 0.0, dt_safe, opts.energy_min_steps)
        record(0.0, True, schedule[index][0] / max(1, math.ceil(schedule[index][0] / dt_safe * (1.0 - 1e-12))))
        while index < len(schedule):
            if cancel is not None and cancel():
                raise JobCancelled("the explicit run was cancelled", details={"time": t, "steps": n_steps})
            index = _next_record(schedule, index, t, dt_safe, opts.energy_min_steps)
            target, is_output = schedule[index]
            # equal steps up to the next record time, so no sliver of a step is left over in front of it
            to_target = max(1, math.ceil((target - t) / dt_safe * (1.0 - 1e-12)))
            n, dt = min(to_target, chunk_limit), (target - t) / to_target
            hits = n == to_target
            if can_roll_back and n > 1:
                run.save()
            chunk_bound, end_bound = run.advance(t, dt, n, bound)
            # a bound of zero is a stiffness that overflowed: the state blew up inside the chunk, and no shorter step exists to repeat it with
            if not all(math.isfinite(b) and b > 0.0 for b in (chunk_bound, end_bound)):
                raise SolverError(
                    f"the solution is no longer finite near t = {t + n * dt:.6g} s", code="diverged",
                    hint="the time step was too large for the model, or an element inverted; lower dt_safety",
                    details={"time": t, "steps": n_steps},
                )
            if can_roll_back and n > 1 and dt > (opts.dt_safety + CHUNK_SAFETY_BLEND * (1.0 - opts.dt_safety)) * chunk_bound:
                # the stable step shrank too close to the step in use during the chunk: repeat it, shorter and with the new bound
                run.restore()
                bound = min(bound, chunk_bound)
                dt_safe = opts.dt_safety * bound
                chunk_limit, good_chunks = max(1, n // 2), 0
                rollbacks += 1
                continue
            n_steps += n
            t = target if hits else t + n * dt
            dt_min, dt_max = min(dt_min, dt), max(dt_max, dt)
            bound = end_bound
            bound_min = min(bound_min, chunk_bound, end_bound)
            if not fixed_step:
                dt_safe = opts.dt_safety * bound
                if bound < opts.dt_collapse_fraction * bound0:
                    raise SolverError(
                        f"the stable time step fell to {bound:.3e} s, {bound / bound0:.1e} of its initial value, at t = {t:.6g} s",
                        code="time_step_collapsed",
                        hint="an element is being crushed: look at the largest plastic strain and refine or simplify the mesh there. "
                             "Elements are never deleted, so a part that is crushed flat or torn apart cannot be followed to the end",
                        details={"time": t, "steps": n_steps, "dt": bound},
                    )
            good_chunks += 1
            if chunk_limit < run.max_chunk and good_chunks >= CHUNK_REGROW_AFTER:
                chunk_limit, good_chunks = min(run.max_chunk, 2 * chunk_limit), 0
            if hits:
                record(t, is_output, dt)
                index += 1
            if progress is not None and time.perf_counter() - last_progress > PROGRESS_PERIOD:
                last_progress = time.perf_counter()
                progress(min(t / duration, 1.0), f"t = {t:.4g} s of {duration:.4g} s, step {n_steps}, dt = {dt:.3g} s")
    except (SolverError, JobCancelled) as exc:
        # nothing recorded is lost: the stopped run travels with the error
        loop_time = time.perf_counter() - t_loop - output_time
        exc.partial = result()
        raise
    wp.synchronize_device(run.dev)
    loop_time = time.perf_counter() - t_loop - output_time
    if progress is not None:
        progress(1.0, f"done: {n_steps} steps")
    return result()
