"""Heat conduction on TET10 meshes: conductivity, capacity, boundary and body heat terms, solvers.

Model: ``rho c_p dT/dt - div(k grad T) = Q`` in the body. On the boundary the heat flux *into* the body,
``q_in = k grad T . n``, is a given flux, ``h (T_amb - T)`` (convection), ``eps sigma (T_amb^4 - T^4)``
(radiation), or the temperature is fixed. Radiation goes from each set of faces to one ambient temperature
``T_amb``; a scalar view factor lowers ``eps`` to an effective emissivity (``Radiation.view_factor``). There is
no exchange between surfaces.

Heat flow, heat flux and internal heat may follow a load history (``amplitude``), a factor on their power.
With no time given they act in full, like the structural loads.

In time the temperatures are integrated with backward Euler (first order, the default) or BDF2 (second order),
in equal steps (``solve_transient``) or in steps that follow the solution (``solve_transient_adaptive``).

Thermal dof = node. Global matrices are SciPy CSR, float64, both triangles stored, indices sorted.
Elements are processed ``CHUNK_ELEMENTS`` at a time to bound memory. Temperatures are kelvin.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse import csgraph

from fea.core.errors import ConvergenceError, InputError, NotSupportedError, SolverError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import (
    Amplitude,
    Convection,
    FixedTemperature,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    Radiation,
    StudySpec,
)
from fea.fem.elemgeom import tet_geometry, tri_geometry
from fea.fem.loads import amplitude_integral, amplitude_value, find_amplitude
from fea.fem.shape import CONDUCTIVITY_RULE_POINTS, TET10_NODES, tet10_shape, tet_rule, tri_rule_degree

log = logging.getLogger(__name__)

#: Stefan-Boltzmann constant, W/(m^2 K^4) (CODATA 2018, exact in SI).
STEFAN_BOLTZMANN = 5.670374419e-8
#: Elements (or surface triangles) per assembly chunk.
CHUNK_ELEMENTS = 100_000
#: Capacity rule: 15 points (degree 5) is exact for straight-sided TET10 (degree 4). CalculiX uses 4 points
#: (measured, tests/fem/test_thermal_ccx.py): pass ``rule_points=4`` to ``assemble_capacity`` for same-mesh parity.
CAPACITY_RULE_POINTS = 15
#: Body-load rule: 15 points (degree 5) is exact for N * det(J) of curved TET10 (degree 2 + 3).
LOAD_RULE_POINTS = 15
#: Rule whose points heat flux is evaluated at and extrapolated from.
FLUX_RULE_POINTS = 4
#: Surface rule degree: exact for N_a N_b (degree 4) on flat TRI6; approximate on curved TRI6.
SURFACE_RULE_DEGREE = 4
#: The 3-point face rule CalculiX uses for film and radiation on 6-node faces (for same-mesh parity runs).
CCX_SURFACE_RULE_DEGREE = 2
#: Radiation (Newton) iteration stops when max|T_new - T| <= NEWTON_TOLERANCE * max|T_new|.
NEWTON_TOLERANCE = 1e-10
NEWTON_MAX_ITERATIONS = 50
#: Transient runs without a time step take this many equal steps.
DEFAULT_TRANSIENT_STEPS = 100
#: The time schemes that are built: backward Euler (first order, the default) and BDF2 (second order).
#: Why BDF2 for the second order: it takes one solve per step with a matrix that is kept; it enforces the heat
#: balance at the end of the step, as backward Euler does, so the balance of a step closes with the rate of the
#: scheme; and of the second-order schemes tried on one decaying part it passes the end value least, by 0.8 % of
#: the change at worst. TR-BDF2 passes it by 21 %, and Crank-Nicolson swings a part far faster than the step to
#: minus its start value and rings from there (``tests/fem/test_thermal_bdf2.py`` holds the three numbers).
BACKWARD_EULER, BDF2 = "backward_euler", "bdf2"
TIME_SCHEMES = (BACKWARD_EULER, BDF2)
#: BDF2 joins three temperatures, so a run starts with backward-Euler steps. Two of them, not one: they smooth a
#: sudden start before BDF2 meets it. One decaying mode that should fall from 1 to 0 then dips to -0.008 at worst
#: (rate times step 2.4), against -0.029 after a single backward-Euler step (rate times step 7.2); the order stays
#: second, since the number of first-order steps does not grow with the run (tests/fem/test_thermal_bdf2.py).
#: The scheme starts again in the same way after a jump of a power that falls on a time level.
BDF2_START_STEPS = 2
#: BDF2: a time level is on a jump of a load history when it is within this fraction of the time step of it (the
#: time levels are sums of steps, so one that should be on a jump can miss it by round-off).
JUMP_SLACK = 1e-9
#: Key in the ``meta`` of a result step whose BDF2 time step ended on a jump of a load history: the time of the jump.
#: The step took the powers from before the jump, so a power of that step is read with ``history_factor`` and
#: ``before_jump``, not at the time of the step. A step that ended on no jump does not have the key.
POWERS_BEFORE_JUMP = "powers_before_jump_at"
#: A relative linear residual above this is logged and noted on the system (not raised).
RESIDUAL_WARN = 1e-8
#: A transient notes a load history whose energy, as the time steps see it, is off by more than this fraction.
HISTORY_ENERGY_WARN = 0.05
#: Adaptive transient: error one time step may add, as a fraction of the largest temperature change so far.
ADAPTIVE_TOLERANCE = 1e-3
#: Adaptive transient: the step is doubled when a step ``ADAPTIVE_SAFETY`` times shorter than the doubled one would pass.
ADAPTIVE_SAFETY = 0.8
#: Adaptive transient: the step can become this many times shorter than the first one (2 ** 30); there it is kept.
ADAPTIVE_HALVINGS = 30
#: Adaptive transient: a time step covers at most this fraction of a segment of a load history.
ADAPTIVE_HISTORY_FRACTION = 0.5
#: Adaptive transient: stored times and factored matrices kept for the step sizes used last.
ADAPTIVE_KEPT_FACTORS = 3
#: SuperLU column ordering for the default solver; minimum degree on A^T + A suits symmetric matrices.
DEFAULT_PERMC_SPEC = "MMD_AT_PLUS_A"

Solve = Callable[[sp.csr_matrix, np.ndarray], np.ndarray]

_TINY = 1e-300


# ----------------------------------------------------------------- helpers
def _chunks(n: int, size: int = CHUNK_ELEMENTS) -> Iterator[slice]:
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


def _canonical(A: sp.spmatrix) -> sp.csr_matrix:
    A = sp.csr_matrix(A, dtype=np.float64)
    A.sum_duplicates()
    A.sort_indices()
    return A


def _symmetric_global(A: sp.spmatrix) -> sp.csr_matrix:
    """Exactly symmetric copy: SciPy sums duplicate entries in an unstable order, so K_ij and K_ji can differ by 1 ulp."""
    A = _canonical(A)
    return _canonical(0.5 * (A + A.T))


def _scatter_matrix(n: int, conn: np.ndarray, blocks: np.ndarray) -> sp.csr_matrix:
    """Sum element blocks (ne, m, m) into an (n, n) CSR matrix."""
    ne, m = conn.shape
    rows = np.broadcast_to(conn[:, :, None], (ne, m, m)).ravel()
    cols = np.broadcast_to(conn[:, None, :], (ne, m, m)).ravel()
    return sp.coo_matrix((blocks.ravel(), (rows, cols)), shape=(n, n)).tocsr()


def _scatter_vector(n: int, conn: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.bincount(conn.ravel(), weights=values.ravel(), minlength=n)


def _symmetric(blocks: np.ndarray) -> np.ndarray:
    return 0.5 * (blocks + blocks.transpose(0, 2, 1))


def _material_of(materials: dict[int, Material], body: int) -> Material:
    mat = materials.get(int(body))
    if mat is None:
        raise InputError(
            f"body {int(body)} has no material", code="missing_material",
            hint="assign a material to every body in the mesh", details={"body": int(body)},
        )
    return mat


def _per_tet(mesh: Mesh, materials: dict[int, Material], value: Callable[[Material], float]) -> np.ndarray:
    bodies, inverse = np.unique(mesh.tet_body, return_inverse=True)
    vals = np.array([value(_material_of(materials, b)) for b in bodies], dtype=np.float64)
    return vals[inverse.reshape(-1)] if len(bodies) else np.zeros(0)


def _conductivity(mat: Material) -> float:
    k = mat.conductivity
    if k is None:
        raise InputError(
            f"material '{mat.name}' has no thermal conductivity", code="missing_property",
            hint="set 'conductivity' on the material, e.g. '167 W/(m*K)'",
            details={"material": mat.name, "property": "conductivity"},
        )
    if not k > 0.0:
        raise InputError(f"material '{mat.name}' has a non-positive thermal conductivity ({k} W/(m*K))",
                         code="invalid_property", details={"material": mat.name, "property": "conductivity"})
    return float(k)


def _volumetric_heat_capacity(mat: Material) -> float:
    c = mat.specific_heat
    if c is None:
        raise InputError(
            f"material '{mat.name}' has no specific heat", code="missing_property",
            hint="set 'specific_heat' on the material, e.g. '900 J/(kg*K)'; transient runs need it",
            details={"material": mat.name, "property": "specific_heat"},
        )
    if not c > 0.0:
        raise InputError(f"material '{mat.name}' has a non-positive specific heat ({c} J/(kg*K))",
                         code="invalid_property", details={"material": mat.name, "property": "specific_heat"})
    return float(mat.density) * float(c)


def _check_field(mesh_or_n: Mesh | int, temperature: np.ndarray, name: str = "temperature") -> np.ndarray:
    n = mesh_or_n if isinstance(mesh_or_n, int) else mesh_or_n.n_nodes
    T = np.asarray(temperature, dtype=np.float64)
    if T.shape != (n,):
        raise InputError(f"{name} must have shape ({n},), got {T.shape}", code="bad_shape")
    return T


def _outer(N: np.ndarray) -> np.ndarray:
    """(nq, m) -> (nq, m*m) with entries N_a N_b (exactly symmetric in a, b)."""
    return (N[:, :, None] * N[:, None, :]).reshape(len(N), -1)


# --------------------------------------------------------------- volume terms
def _conductivity_blocks(nodes: np.ndarray, conn: np.ndarray, k: np.ndarray, pts, wts) -> np.ndarray:
    dN, wdet, _ = tet_geometry(nodes, conn, pts, wts)  # (ne, nq, 10, 3), (ne, nq)
    ne, nq = wdet.shape
    G = dN.transpose(0, 2, 1, 3).reshape(ne, 10, nq * 3)
    Gw = (dN * (wdet * k[:, None])[:, :, None, None]).transpose(0, 2, 1, 3).reshape(ne, 10, nq * 3)
    return _symmetric(Gw @ G.transpose(0, 2, 1))


def _capacity_blocks(nodes: np.ndarray, conn: np.ndarray, rc: np.ndarray, pts, wts, lumped: bool) -> np.ndarray:
    _, wdet, _ = tet_geometry(nodes, conn, pts, wts)
    blocks = _symmetric(((wdet * rc[:, None]) @ _outer(tet10_shape(pts))).reshape(-1, 10, 10))
    if lumped:  # HRZ: scale the diagonal to keep the element's total capacity (positive for TET10)
        i = np.arange(10)
        diag = blocks[:, i, i]
        diag = diag * (blocks.sum(axis=(1, 2)) / diag.sum(axis=1))[:, None]
        blocks = np.zeros_like(blocks)
        blocks[:, i, i] = diag
    return blocks


def element_conductivity(
    mesh: Mesh, materials: dict[int, Material], *, rule_points: int = CONDUCTIVITY_RULE_POINTS, elements=None
) -> np.ndarray:
    """Element conductivity matrices (ne, 10, 10) in W/K, for all or the listed elements."""
    idx = np.arange(mesh.n_tets) if elements is None else np.asarray(elements, dtype=np.int64)
    k = _per_tet(mesh, materials, _conductivity)[idx]
    return _conductivity_blocks(mesh.nodes, mesh.tets[idx], k, *tet_rule(rule_points))


def element_capacity(
    mesh: Mesh, materials: dict[int, Material], *, rule_points: int = CAPACITY_RULE_POINTS, lumped: bool = False,
    elements=None,
) -> np.ndarray:
    """Element heat-capacity matrices (ne, 10, 10) in J/K, consistent or HRZ-lumped."""
    idx = np.arange(mesh.n_tets) if elements is None else np.asarray(elements, dtype=np.int64)
    rc = _per_tet(mesh, materials, _volumetric_heat_capacity)[idx]
    return _capacity_blocks(mesh.nodes, mesh.tets[idx], rc, *tet_rule(rule_points), lumped)


def assemble_conductivity(
    mesh: Mesh, materials: dict[int, Material], *, rule_points: int = CONDUCTIVITY_RULE_POINTS
) -> sp.csr_matrix:
    """Global conductivity matrix ``K_ab = int k grad N_a . grad N_b dV`` (W/K), shape (n, n)."""
    k = _per_tet(mesh, materials, _conductivity)
    pts, wts = tet_rule(rule_points)
    n = mesh.n_nodes
    K = sp.csr_matrix((n, n))
    for s in _chunks(mesh.n_tets):
        conn = mesh.tets[s]
        K = K + _scatter_matrix(n, conn, _conductivity_blocks(mesh.nodes, conn, k[s], pts, wts))
    return _symmetric_global(K)


def assemble_capacity(
    mesh: Mesh, materials: dict[int, Material], *, rule_points: int = CAPACITY_RULE_POINTS, lumped: bool = False
) -> sp.csr_matrix:
    """Global heat-capacity matrix ``C_ab = int rho c_p N_a N_b dV`` (J/K); ``lumped`` uses HRZ diagonal scaling.

    Row-sum lumping is not offered: it gives negative corner capacities for TET10.
    """
    rc = _per_tet(mesh, materials, _volumetric_heat_capacity)
    pts, wts = tet_rule(rule_points)
    n = mesh.n_nodes
    if lumped:
        d = np.zeros(n)
        for s in _chunks(mesh.n_tets):
            conn = mesh.tets[s]
            blocks = _capacity_blocks(mesh.nodes, conn, rc[s], pts, wts, True)
            i = np.arange(10)
            d += _scatter_vector(n, conn, blocks[:, i, i])
        return _canonical(sp.diags(d, format="csr"))
    C = sp.csr_matrix((n, n))
    for s in _chunks(mesh.n_tets):
        conn = mesh.tets[s]
        C = C + _scatter_matrix(n, conn, _capacity_blocks(mesh.nodes, conn, rc[s], pts, wts, False))
    return _symmetric_global(C)


def _unit_body_load(mesh: Mesh, tet_idx: np.ndarray, rule_points: int) -> tuple[np.ndarray, float]:
    """``(int N_a dV over the elements, their volume)``."""
    pts, wts = tet_rule(rule_points)
    N = tet10_shape(pts)
    g = np.zeros(mesh.n_nodes)
    volume = 0.0
    for s in _chunks(len(tet_idx)):
        conn = mesh.tets[tet_idx[s]]
        _, wdet, _ = tet_geometry(mesh.nodes, conn, pts, wts)
        g += _scatter_vector(mesh.n_nodes, conn, wdet @ N)
        volume += float(wdet.sum())
    return g, volume


def internal_heat_vector(
    mesh: Mesh, body_ids: Sequence[int] | int, power: float, *, rule_points: int = LOAD_RULE_POINTS
) -> np.ndarray:
    """Load vector (W) of a total ``power`` generated uniformly per volume in the selected bodies."""
    ids = np.atleast_1d(np.asarray(body_ids, dtype=np.int32))
    tet_idx = mesh.body_tets(ids)
    if tet_idx.size == 0:
        raise InputError(f"bodies {ids.tolist()} have no elements in the mesh", code="unknown_body")
    g, volume = _unit_body_load(mesh, tet_idx, rule_points)
    if not volume > 0.0:
        raise InputError(f"bodies {ids.tolist()} have zero volume", code="empty_selection")
    return (float(power) / volume) * g


# -------------------------------------------------------------- surface terms
def _surface(mesh: Mesh, face_ids, degree: int = SURFACE_RULE_DEGREE):
    """``(tris (nt, 6), N (nq, 6), wdA (nt, nq))`` of the triangles on the given faces."""
    ids = np.atleast_1d(np.asarray(face_ids, dtype=np.int32))
    if ids.size == 0:
        raise InputError("no faces were selected", code="empty_selection")
    tris = mesh.tris[mesh.face_tris(ids)]
    pts, wts = tri_rule_degree(degree)
    N = None
    wdA = np.empty((len(tris), len(wts)))
    for s in _chunks(len(tris)):
        N, wdA[s], _, _ = tri_geometry(mesh.nodes, tris[s], pts, wts)
    if N is None:
        raise InputError(f"faces {ids.tolist()} have no triangles", code="empty_selection")
    return tris, N, wdA


def surface_matrix(n: int, tris: np.ndarray, N: np.ndarray, wq: np.ndarray) -> sp.csr_matrix:
    """``int w N_a N_b dA`` with ``wq`` (nt, nq) = weight times quadrature weight times surface Jacobian."""
    NN = _outer(N)
    H = sp.csr_matrix((n, n))
    for s in _chunks(len(tris)):
        H = H + _scatter_matrix(n, tris[s], _symmetric((wq[s] @ NN).reshape(-1, 6, 6)))
    return _symmetric_global(H)


def surface_vector(n: int, tris: np.ndarray, N: np.ndarray, wq: np.ndarray) -> np.ndarray:
    """``int w N_a dA`` with ``wq`` (nt, nq) = weight times quadrature weight times surface Jacobian."""
    return _scatter_vector(n, tris, wq @ N)


def surface_area(mesh: Mesh, face_ids, *, degree: int = SURFACE_RULE_DEGREE) -> float:
    """Area (m^2) of the given faces, integrated over the TRI6 surface."""
    return float(_surface(mesh, face_ids, degree)[2].sum())


def flux_vector(mesh: Mesh, face_ids, flux: float, *, degree: int = SURFACE_RULE_DEGREE) -> np.ndarray:
    """Load vector (W) of a uniform heat flux ``flux`` (W/m^2, positive into the body) on the faces."""
    tris, N, wdA = _surface(mesh, face_ids, degree)
    return float(flux) * surface_vector(mesh.n_nodes, tris, N, wdA)


def heat_flow_vector(mesh: Mesh, face_ids, power: float, *, degree: int = SURFACE_RULE_DEGREE) -> np.ndarray:
    """Load vector (W) of a total ``power`` (W, positive into the body) spread as a uniform flux on the faces."""
    tris, N, wdA = _surface(mesh, face_ids, degree)
    area = float(wdA.sum())
    if not area > 0.0:
        raise InputError(f"faces {np.atleast_1d(face_ids).tolist()} have zero area", code="empty_selection")
    return (float(power) / area) * surface_vector(mesh.n_nodes, tris, N, wdA)


def convection_terms(
    mesh: Mesh, face_ids, coefficient: float, ambient: float, *, degree: int = SURFACE_RULE_DEGREE
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Film condition ``q_in = h (T_amb - T)``: returns ``(H, rhs)`` to add to ``K`` and ``f``."""
    if not coefficient >= 0.0:
        raise InputError(f"film coefficient must be non-negative, got {coefficient}", code="invalid_input")
    tris, N, wdA = _surface(mesh, face_ids, degree)
    hw = float(coefficient) * wdA
    return surface_matrix(mesh.n_nodes, tris, N, hw), float(ambient) * surface_vector(mesh.n_nodes, tris, N, hw)


@dataclass(eq=False)
class RadiationSurface:
    """Radiation to ambient from a set of triangles, with its quadrature kept for re-linearisation."""

    tris: np.ndarray
    N: np.ndarray
    wdA: np.ndarray
    emissivity: float
    ambient: float

    def _tq(self, T: np.ndarray) -> np.ndarray:
        return T[self.tris] @ self.N.T  # (nt, nq)

    def linearized(self, n: int, T: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
        es = self.emissivity * STEFAN_BOLTZMANN
        tq = self._tq(T)
        H = surface_matrix(n, self.tris, self.N, 4.0 * es * tq**3 * self.wdA)
        rhs = surface_vector(n, self.tris, self.N, es * (3.0 * tq**4 + self.ambient**4) * self.wdA)
        return H, rhs

    def residual(self, n: int, T: np.ndarray) -> np.ndarray:
        """``int eps sigma (T^4 - T_amb^4) N_a dA``: heat leaving through node a."""
        es = self.emissivity * STEFAN_BOLTZMANN
        return surface_vector(n, self.tris, self.N, es * (self._tq(T) ** 4 - self.ambient**4) * self.wdA)


def _radiation_surface(
    mesh: Mesh, face_ids, emissivity: float, ambient: float, degree: int = SURFACE_RULE_DEGREE
) -> RadiationSurface:
    if not 0.0 < emissivity <= 1.0:
        raise InputError(f"emissivity must be in (0, 1], got {emissivity}", code="invalid_input")
    if not ambient >= 0.0:
        raise InputError(f"radiation ambient must be an absolute temperature >= 0 K, got {ambient}", code="invalid_input")
    tris, N, wdA = _surface(mesh, face_ids, degree)
    return RadiationSurface(tris, N, wdA, float(emissivity), float(ambient))


def radiation_terms(
    mesh: Mesh, face_ids, emissivity: float, ambient: float, temperature: np.ndarray, *,
    degree: int = SURFACE_RULE_DEGREE,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Radiation ``q_in = eps sigma (T_amb^4 - T^4)`` linearised (Newton) about ``temperature``: ``(H, rhs)``.

    ``H = int 4 eps sigma T*^3 N N dA`` and ``rhs = int eps sigma (3 T*^4 + T_amb^4) N dA``; solving
    ``(K + H) T = f + rhs`` repeatedly is Newton's method on the radiating problem.
    """
    T = _check_field(mesh, temperature)
    return _radiation_surface(mesh, face_ids, emissivity, ambient, degree).linearized(mesh.n_nodes, T)


# ------------------------------------------------------------------ system
@dataclass(eq=False)
class ThermalTerm:
    """One assembled thermal condition, kept for re-linearisation and the heat balance."""

    kind: str  # fixed_temperature, heat_flow, heat_flux, convection, radiation, internal_heat
    index: int  # position in StudySpec.thermal
    ids: tuple[int, ...]  # face ids, or body ids for internal_heat
    f: np.ndarray | None = None  # load vector at the system's time, W
    H: sp.csr_matrix | None = None  # convection surface matrix, W/K
    nodes: np.ndarray | None = None  # fixed_temperature: nodes this condition sets (last condition wins)
    radiation: RadiationSurface | None = None
    history: Amplitude | None = None  # load history that scales the power over time
    f_full: np.ndarray | None = None  # with a history: the load vector at factor 1, W


@dataclass(eq=False)
class ThermalSystem:
    """``K T = f`` with fixed temperatures. With radiation, ``K`` and ``f`` are linearised at ``temperature``.

    ``f`` holds the powers at ``time`` (None: every power in full); ``at_time`` gives the system at another one.
    """

    n: int
    K: sp.csr_matrix  # conductivity + convection (+ radiation linearised at `temperature`), W/K
    f: np.ndarray  # heat flow, flux, internal heat, convection (+ radiation) right-hand side, W
    fixed: np.ndarray  # sorted node indices with a fixed temperature
    fixed_values: np.ndarray  # their temperatures, K
    nonlinear: bool  # True when radiation is present
    K_linear: sp.csr_matrix  # everything but radiation
    f_linear: np.ndarray
    terms: list[ThermalTerm] = field(default_factory=list)
    temperature: np.ndarray | None = None  # linearisation point of K and f (radiation only)
    notes: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)  # filled by the solvers: iterations, residual, ...
    #: Bodies in a connected part of the mesh with no fixed, film or radiating face (steady solve impossible).
    floating_bodies: list[int] = field(default_factory=list)
    time: float | None = None  # when the load histories were evaluated, s; None = full loads

    @property
    def time_dependent(self) -> bool:
        """True when a power follows a load history."""
        return any(t.history is not None for t in self.terms)

    def at_time(self, time: float | None, *, before_jump: bool = False) -> ThermalSystem:
        """This system with its load histories evaluated at ``time`` (s); None applies every power in full.

        The matrices are shared, not copied. A system without load histories is returned as it is. Where a history
        jumps at that very time (two points at one time) the point after the jump counts; with ``before_jump`` the
        point before it does, which is what a BDF2 step that ends on the jump takes (``solve_transient``).
        """
        if not self.time_dependent:
            return self
        terms = [
            t if t.history is None
            else replace(t, f=(1.0 if time is None else history_factor(t.history, time, before_jump)) * t.f_full)
            for t in self.terms
        ]
        f_linear = np.zeros(self.n)
        for t in terms:
            if t.f is not None:
                f_linear += t.f
        f = self.f + (f_linear - self.f_linear) if self.nonlinear else f_linear  # keeps the radiation part of f
        return replace(self, terms=terms, f=f, f_linear=f_linear, time=time, notes=list(self.notes), stats={})

    @property
    def anchored(self) -> bool:
        """True when every connected part has a fixed temperature, convection or radiation (steady is unique)."""
        if self.floating_bodies:
            return False
        return self.fixed.size > 0 or any(t.kind in ("convection", "radiation") for t in self.terms)

    def radiation_surfaces(self) -> list[RadiationSurface]:
        return [t.radiation for t in self.terms if t.radiation is not None]

    def linearized(self, temperature: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
        """``(K, f)`` with radiation linearised at ``temperature``."""
        T = _check_field(self.n, temperature)
        K, f = self.K_linear, self.f_linear.copy()
        for rad in self.radiation_surfaces():
            H, rhs = rad.linearized(self.n, T)
            K = K + H
            f += rhs
        return _canonical(K), f

    def residual(self, temperature: np.ndarray) -> np.ndarray:
        """Nonlinear residual ``K_lin T + R_rad(T) - f_lin`` at every node (W); zero at free nodes when solved."""
        T = _check_field(self.n, temperature)
        r = self.K_linear @ T - self.f_linear
        for rad in self.radiation_surfaces():
            r += rad.residual(self.n, T)
        return r


def _face_ids(sel: Any, index: int) -> tuple[int, ...]:
    if getattr(sel, "by", None) != "id":
        raise InputError(
            f"thermal condition {index} uses a '{getattr(sel, 'by', '?')}' face selector", code="unresolved_selector",
            hint="resolve the study (fea.core.study.resolve_study) before assembling",
        )
    if not sel.ids:
        raise InputError(f"thermal condition {index} selects no faces", code="empty_selection")
    return tuple(int(i) for i in sel.ids)


def _body_ids(mesh: Mesh, sel: Any, index: int) -> tuple[int, ...]:
    by = getattr(sel, "by", None)
    if by == "all":
        return tuple(int(b) for b in mesh.body_ids())
    if by == "id":
        if not sel.ids:
            raise InputError(f"thermal condition {index} selects no bodies", code="empty_selection")
        return tuple(int(i) for i in sel.ids)
    raise InputError(
        f"thermal condition {index} uses a '{by}' body selector", code="unresolved_selector",
        hint="resolve the study (fea.core.study.resolve_study) before assembling",
    )


def floating_bodies(mesh: Mesh, anchors: np.ndarray) -> list[int]:
    """Body ids of connected mesh parts that contain none of the ``anchors`` nodes."""
    if mesh.n_tets == 0:
        return []
    n = mesh.n_nodes
    rows = np.repeat(mesh.tets[:, 0], 9)
    graph = sp.coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, mesh.tets[:, 1:].ravel())), shape=(n, n))
    n_parts, label = csgraph.connected_components(graph, directed=False)
    anchored = np.zeros(n_parts, dtype=bool)
    anchored[label[anchors]] = True
    floating = ~anchored[label[mesh.tets[:, 0]]]
    return sorted({int(b) for b in mesh.tet_body[floating]})


def _history(study: StudySpec, cond: HeatFlow | HeatFluxLoad | InternalHeat, vec: np.ndarray) -> dict[str, Any]:
    """The ``ThermalTerm`` fields of a power that follows an amplitude (none when it has no amplitude)."""
    return {} if cond.amplitude is None else {"history": find_amplitude(study, cond.amplitude), "f_full": vec}


def history_factor(history: Amplitude, time: float, before_jump: bool = False) -> float:
    """Factor of a load history at ``time`` (``amplitude_value``: at the very time of a jump the point after it counts).

    With ``before_jump`` the point before the jump counts there.
    """
    if before_jump:
        there = [float(factor) for at, factor in history.points if float(at) == time]
        if len(there) > 1:
            return there[0]
    return amplitude_value(history, time)


def _history_jumps(system: ThermalSystem) -> np.ndarray:
    """The times (s, sorted) at which a power of the system jumps: two points of its load history at one time, with
    unlike factors."""
    found: list[float] = []
    for term in system.terms:
        if term.history is None:
            continue
        points = np.asarray(term.history.points, dtype=np.float64).reshape(-1, 2)
        for time in np.unique(points[:, 0]):
            there = points[points[:, 0] == time, 1]
            if len(there) > 1 and there[0] != there[-1]:
                found.append(float(time))
    return np.unique(np.asarray(found, dtype=np.float64))


def _jump_at(jumps: np.ndarray, time: float, dt: float) -> float | None:
    """The jump of a load history that the time level ``time`` falls on, to within ``JUMP_SLACK`` of the step; else None."""
    if not jumps.size:
        return None
    nearest = float(jumps[int(np.argmin(np.abs(jumps - time)))])
    return nearest if abs(nearest - time) <= JUMP_SLACK * dt else None


def _start_temperature(study: StudySpec | None, system: ThermalSystem) -> float:
    """A uniform start for radiation iterations: the highest temperature named anywhere in the problem."""
    values = [float(v) for v in system.fixed_values]
    values += [t.radiation.ambient for t in system.terms if t.radiation is not None]
    if study is not None:
        values += [float(c.ambient_temperature) for c in study.thermal if isinstance(c, Convection)]
        values.append(float(study.thermal_options.initial_temperature))
    return max(values) if values else 293.15


def assemble_thermal(
    mesh: Mesh, study: StudySpec, materials: dict[int, Material], *, temperature: np.ndarray | None = None,
    rule_points: int = CONDUCTIVITY_RULE_POINTS, surface_degree: int = SURFACE_RULE_DEGREE,
    time: float | None = None, conductivity: sp.spmatrix | None = None,
) -> ThermalSystem:
    """Assemble the steady heat-conduction system of a resolved study's thermal conditions.

    ``conductivity`` is the conductivity matrix of the mesh when the caller has it already (assembled on a GPU,
    or kept from an earlier call); it is not changed. Without it the matrix is assembled here, on the CPU.

    With ``time`` (s) each power (heat flow, heat flux, internal heat) is scaled by its amplitude at that
    time; without it the full power is applied. ``solve_transient`` evaluates the amplitudes itself.

    Fixed temperatures on shared nodes: the later condition in ``study.thermal`` wins (noted on the system).
    With radiation, ``K`` and ``f`` are linearised at ``temperature`` (default: a uniform field at the
    highest fixed, ambient or initial temperature in the study). ``surface_degree`` sets the face rule
    (``CCX_SURFACE_RULE_DEGREE`` reproduces CalculiX's film and radiation integration).
    """
    n = mesh.n_nodes
    if conductivity is None:
        K = assemble_conductivity(mesh, materials, rule_points=rule_points)
    elif conductivity.shape != (n, n):
        raise InputError(f"the conductivity matrix has shape {conductivity.shape}, the mesh has {n} nodes", code="bad_shape")
    else:
        K = sp.csr_matrix(conductivity, dtype=np.float64)  # shares the arrays; every change below makes a new matrix,
        if not K.has_canonical_format:  # but making it canonical works in place
            K = K.copy()
    f = np.zeros(n)
    terms: list[ThermalTerm] = []
    notes: list[str] = []
    owner = np.full(n, -1, dtype=np.int64)
    value = np.full(n, np.nan)
    for index, cond in enumerate(study.thermal):
        if isinstance(cond, FixedTemperature):
            ids = _face_ids(cond.faces, index)
            nodes = mesh.face_nodes(ids)
            clash = int(np.count_nonzero((owner[nodes] >= 0) & (value[nodes] != cond.temperature)))
            if clash:
                msg = f"fixed temperature {index} overrides an earlier fixed temperature at {clash} shared nodes"
                notes.append(msg)
                log.warning(msg)
            owner[nodes] = len(terms)
            value[nodes] = float(cond.temperature)
            terms.append(ThermalTerm("fixed_temperature", index, ids))
        elif isinstance(cond, HeatFlow):
            ids = _face_ids(cond.faces, index)
            vec = heat_flow_vector(mesh, ids, cond.power, degree=surface_degree)
            f += vec
            terms.append(ThermalTerm("heat_flow", index, ids, f=vec, **_history(study, cond, vec)))
        elif isinstance(cond, HeatFluxLoad):
            ids = _face_ids(cond.faces, index)
            vec = flux_vector(mesh, ids, cond.flux, degree=surface_degree)
            f += vec
            terms.append(ThermalTerm("heat_flux", index, ids, f=vec, **_history(study, cond, vec)))
        elif isinstance(cond, Convection):
            ids = _face_ids(cond.faces, index)
            H, rhs = convection_terms(mesh, ids, cond.coefficient, cond.ambient_temperature, degree=surface_degree)
            K = K + H
            f += rhs
            terms.append(ThermalTerm("convection", index, ids, f=rhs, H=H))
        elif isinstance(cond, Radiation):
            ids = _face_ids(cond.faces, index)
            rad = _radiation_surface(mesh, ids, cond.effective_emissivity, cond.ambient_temperature, surface_degree)
            terms.append(ThermalTerm("radiation", index, ids, radiation=rad))
        elif isinstance(cond, InternalHeat):
            ids = _body_ids(mesh, cond.bodies, index)
            vec = internal_heat_vector(mesh, ids, cond.power)
            f += vec
            terms.append(ThermalTerm("internal_heat", index, ids, f=vec, **_history(study, cond, vec)))
        else:  # pragma: no cover - the contract's union is closed
            raise InputError(f"unknown thermal condition kind '{getattr(cond, 'kind', cond)}'")
    for i, term in enumerate(terms):
        if term.kind == "fixed_temperature":
            term.nodes = np.flatnonzero(owner == i)
    anchors = [np.flatnonzero(owner >= 0)] + [
        np.unique(t.radiation.tris) if t.radiation is not None else np.unique(t.H.indices[t.H.data != 0.0])
        for t in terms if t.kind in ("convection", "radiation")
    ]
    floating = floating_bodies(mesh, np.concatenate(anchors).astype(np.int64))
    orphans = np.flatnonzero((np.bincount(mesh.tets.ravel(), minlength=n) == 0) & (owner < 0))
    if orphans.size:  # nodes no element uses would leave empty rows in K: pin them so the system stays regular
        owner[orphans] = len(terms)
        value[orphans] = max([float(v) for v in value[owner >= 0] if np.isfinite(v)] or [study.thermal_options.initial_temperature])
        notes.append(f"{orphans.size} nodes belong to no element; they are held at {value[orphans[0]]:.6g} K")
        log.warning(notes[-1])
    fixed = np.flatnonzero(owner >= 0)
    K = _canonical(K)
    system = ThermalSystem(
        n=n, K=K, f=f, fixed=fixed, fixed_values=value[fixed], nonlinear=False, K_linear=K, f_linear=f,
        terms=terms, notes=notes, floating_bodies=floating,
    )
    if system.radiation_surfaces():
        T0 = (np.full(n, _start_temperature(study, system)) if temperature is None
              else _check_field(n, temperature).copy())
        T0[fixed] = system.fixed_values
        system.nonlinear = True
        system.temperature = T0
        system.K, system.f = system.linearized(T0)
    return system if time is None else system.at_time(time)


# ------------------------------------------------------------------ solvers
def default_solve(A: sp.spmatrix, b: np.ndarray) -> np.ndarray:
    """SciPy's direct sparse solve; suits small meshes (slow above about 50k nodes)."""
    return spla.spsolve(sp.csc_matrix(A), b, permc_spec=DEFAULT_PERMC_SPEC)


class _Reduced:
    """The free-free block of a system with fixed temperatures eliminated."""

    def __init__(self, A: sp.csr_matrix, fixed: np.ndarray, n: int):
        self.n = n
        mask = np.ones(n, dtype=bool)
        mask[fixed] = False
        self.free = np.flatnonzero(mask)
        self.fixed = fixed
        rows = A[self.free]
        self.A_ff = _canonical(rows[:, self.free])
        self.A_fc = _canonical(rows[:, fixed])

    def rhs(self, b: np.ndarray, values: np.ndarray) -> np.ndarray:
        return b[self.free] - self.A_fc @ values

    def expand(self, x: np.ndarray, values: np.ndarray) -> np.ndarray:
        T = np.empty(self.n)
        T[self.free] = x
        T[self.fixed] = values
        return T

    def residual(self, x: np.ndarray, rhs: np.ndarray) -> float:
        den = float(np.linalg.norm(rhs))
        return float(np.linalg.norm(rhs - self.A_ff @ x)) / (den if den > 0 else 1.0)


def _checked(x: np.ndarray, size: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.shape != (size,) or not np.isfinite(x).all():
        raise SolverError(
            "the thermal system could not be solved (singular matrix or non-finite result)", code="singular_system",
            hint="every body needs a fixed temperature, convection or radiation in a steady run",
        )
    return x


def _linear_solve(red: _Reduced, rhs: np.ndarray, solve: Solve) -> np.ndarray:
    if red.free.size == 0:
        return np.zeros(0)
    try:
        x = solve(red.A_ff, rhs)
    except RuntimeError as exc:  # SuperLU: "Factor is exactly singular"
        raise SolverError(f"the thermal system is singular: {exc}", code="singular_system",
                          hint="every body needs a fixed temperature, convection or radiation in a steady run") from exc
    return _checked(x, red.free.size)


def _note_residual(system: ThermalSystem, residual: float) -> None:
    system.stats["residual"] = residual
    if residual > RESIDUAL_WARN:
        msg = f"relative linear residual {residual:.2e} exceeds {RESIDUAL_WARN:.0e}"
        system.notes.append(msg)
        log.warning(msg)


def _require_anchor(system: ThermalSystem) -> None:
    if not system.anchored:
        where = f" on bodies {system.floating_bodies}" if system.floating_bodies else ""
        raise InputError(
            f"the steady temperature is not determined{where}: no fixed temperature, convection or radiation",
            code="unanchored_thermal", hint="add a fixed temperature or a film/radiation condition, or run a transient",
            details={"bodies": system.floating_bodies},
        )


def solve_steady(
    system: ThermalSystem, *, solve: Solve | None = None, initial: np.ndarray | float | None = None,
    tolerance: float = NEWTON_TOLERANCE, max_iterations: int = NEWTON_MAX_ITERATIONS,
) -> np.ndarray:
    """Steady temperature (n,) in K. ``solve(A, b)`` defaults to SciPy ``spsolve``.

    Radiation is solved by Newton's method until ``max|dT| <= tolerance * max|T|``, starting from
    ``initial`` or the system's linearisation point. ``system.stats`` receives ``iterations``, ``residual``
    (relative, free nodes, of the nonlinear equations) and ``converged``.
    """
    _require_anchor(system)
    solve = solve or default_solve
    if not system.nonlinear:
        values = system.fixed_values
        red = _Reduced(system.K, system.fixed, system.n)
        rhs = red.rhs(system.f, values)
        x = _linear_solve(red, rhs, solve)
        system.stats.update(iterations=1, converged=True)
        _note_residual(system, red.residual(x, rhs) if x.size else 0.0)
        return red.expand(x, values)

    if initial is None:
        T = system.temperature.copy() if system.temperature is not None else np.full(system.n, _start_temperature(None, system))
    else:
        T = np.broadcast_to(np.asarray(initial, dtype=np.float64), (system.n,)).copy()
    try:
        T, history, residual = _newton(system, T, solve, tolerance, max_iterations)
    except ConvergenceError as exc:
        system.stats.update(iterations=max_iterations, converged=False, changes=exc.details.get("changes"))
        raise
    system.stats.update(iterations=len(history), converged=True, changes=history)
    _note_residual(system, residual)
    system.temperature = T
    system.K, system.f = system.linearized(T)
    return T


def _newton(
    system: ThermalSystem, T: np.ndarray, solve: Solve, tolerance: float, max_iterations: int, *,
    shift: sp.csr_matrix | None = None, base: np.ndarray | None = None, where: str = "",
) -> tuple[np.ndarray, list[float], float]:
    """Newton iterations on the radiating system until ``max|dT| <= tolerance * max|T|``.

    ``shift`` (C/dt) and ``base`` (C/dt T_n) add a backward-Euler step. Returns the field, the relative
    changes and the relative nonlinear residual at the free nodes.
    """
    values = system.fixed_values
    T = T.copy()
    T[system.fixed] = values
    history: list[float] = []
    for _ in range(max_iterations):
        K, f = system.linearized(T)
        if shift is not None:
            K, f = _canonical(shift + K), f + base
        red = _Reduced(K, system.fixed, system.n)
        rhs = red.rhs(f, values)
        T_new = red.expand(_linear_solve(red, rhs, solve), values)
        change = float(np.max(np.abs(T_new - T))) / max(float(np.max(np.abs(T_new))), _TINY)
        history.append(change)
        T = T_new
        if change <= tolerance:
            r = system.residual(T)
            if shift is not None:
                r += shift @ T - base
            den = float(np.linalg.norm(rhs))
            return T, history, float(np.linalg.norm(r[red.free])) / (den if den > 0 else 1.0)
    raise ConvergenceError(
        f"radiation iterations did not converge in {max_iterations} steps{where} (last relative change {history[-1]:.2e})",
        hint="check emissivities and ambient temperatures, or give a better initial temperature",
        details={"changes": history},
    )


def check_time_scheme(name: Any) -> str:
    """``name`` when it is a time scheme that is built (``TIME_SCHEMES``); any other is refused by name."""
    if isinstance(name, str) and name in TIME_SCHEMES:
        return name
    raise NotSupportedError(
        f"the time scheme '{name}' is not built for heat conduction", code="heat_time_scheme",
        hint="the schemes are 'backward_euler' (first order) and 'bdf2' (second order)",
        details={"scheme": str(name), "built": list(TIME_SCHEMES)},
    )


def _bdf2_weights(ratio: float) -> tuple[float, float, float]:
    """``(a0, a1, a2)`` of BDF2 for a step that is ``ratio`` times as long as the gap between the two older temperatures.

    ``(a0 T_new + a1 T_now + a2 T_before) / dt`` is the slope, at the end of the step, of the parabola through the
    three temperatures: exact for a temperature that is a parabola in time. Equal steps give 3/2, -2, 1/2.
    """
    return (1.0 + 2.0 * ratio) / (1.0 + ratio), -(1.0 + ratio), ratio * ratio / (1.0 + ratio)


def _step_rate(weights: tuple[float, float, float], T_new: np.ndarray, T_now: np.ndarray, T_before: np.ndarray, dt: float) -> np.ndarray:
    """dT/dt at the end of a step from its three temperatures. The weights add up to zero, so it is written with the
    two differences, which round far less than three products of whole temperatures."""
    return (weights[0] * (T_new - T_now) - weights[2] * (T_now - T_before)) / dt


def _bend_share(ratio: float, late: float) -> float:
    """What a BDF2 step adds when a load history bends or jumps ``late`` of the step after its start (0 to 1), as a
    share of the step times the change of the mean rate from the step before to this one. ``ratio`` as in
    ``_bdf2_weights``.

    Worked for a body that only stores heat, the older temperatures being exact. The step takes the power of its end
    for all of its length, so its mean rate changes by ``(1 + ratio) / (1 + 2 ratio)`` of what the rate at its end
    changed by. Against the true mean rate that leaves, with ``u = late (1 + 2 ratio)``:

    - a power that jumps there: ``|u - ratio| / (1 + ratio)``. That is ``ratio / (1 + ratio)`` for a jump at the
      start of the step, nothing for one that falls where the step has it, and all of the change for one at the end;
    - a power that starts to ramp there: ``(1 + u) / (2 (1 + ratio))``. Half of the change at most for a ramp from
      the start of the step, and all of it for one that starts at the end.

    The larger of the two is given (``tests/fem/test_thermal_bdf2.py`` holds both by hand).
    """
    u = late * (1.0 + 2.0 * ratio)
    return max(ratio - u, 0.5 * (1.0 + u)) / (1.0 + ratio)


@dataclass(eq=False)
class TransientResult:
    """Temperatures of a run in time at the stored times."""

    times: np.ndarray  # (n_out,) s, starting at 0
    temperatures: np.ndarray  # (n_out, n) K
    dt: float  # the step used, s
    n_steps: int
    stats: dict[str, Any] = field(default_factory=dict)
    fixed: np.ndarray | None = None  # nodes with a fixed temperature
    fixed_heat: np.ndarray | None = None  # (n_out, n_fixed) W the fixed temperatures put in; NaN at the start
    notes: list[str] = field(default_factory=list)
    #: Adaptive runs only: the time step that ended at each stored time (n_out,), NaN at the start; ``dt`` is the last.
    steps: np.ndarray | None = None
    #: (n,) K/s, the rate of the last step as the scheme has it, which the heat balance of the end needs.
    final_rate: np.ndarray | None = None
    #: BDF2 runs only: for each stored time (n_out,) the gap in s between the two older temperatures that its step
    #: joined; NaN where the step was backward Euler (the first ones, and those after a jump of a power) and at the start.
    back: np.ndarray | None = None
    #: BDF2 runs only: for each stored time (n_out,) the time of the jump of a load history that its step ended on
    #: (the step took the powers from before the jump); NaN where the step ended on none.
    jump_at: np.ndarray | None = None

    def system_at(self, system: ThermalSystem, index: int = -1) -> ThermalSystem:
        """``system`` with its powers as the step that ended at a stored time took them: what the heat balance of that
        step is made with (``heat_balance(run.system_at(system, i), run.temperatures[i], capacity=C, rate=run.rate(i))``).

        That is ``system.at_time`` of the stored time, but for a BDF2 step that ended on a jump of a load history: it
        took the powers from before the jump.
        """
        k = range(len(self.times))[index]
        if self.jump_at is not None and not math.isnan(float(self.jump_at[k])):
            return system.at_time(float(self.jump_at[k]), before_jump=True)
        return system.at_time(float(self.times[k]))

    def jump_meta(self, index: int = -1) -> dict[str, float]:
        """What the result step of a stored time has to carry so that its powers can be worked out later:
        ``{POWERS_BEFORE_JUMP: time of the jump}`` where its time step ended on a jump of a load history, else nothing."""
        k = range(len(self.times))[index]
        if self.jump_at is None or math.isnan(float(self.jump_at[k])):
            return {}
        return {POWERS_BEFORE_JUMP: float(self.jump_at[k])}

    def reaction_heat(self, index: int = -1) -> np.ndarray:
        """The ``reaction_heat`` result field (n,) in W at a stored time, zero away from fixed temperatures.

        It includes the heat stored at the fixed nodes, so the balance of the step closes. At the start it is
        NaN at the fixed nodes: a temperature imposed as a jump has no finite heat flow at that instant.
        """
        out = np.zeros(self.temperatures.shape[1])
        out[self.fixed] = self.fixed_heat[index]
        return out

    def rate(self, index: int = -1) -> np.ndarray:
        """dT/dt (n,) in K/s at a stored time, as the scheme had it there: the ``rate`` that ``heat_balance`` needs.

        Backward Euler: the change over the step, over its length. BDF2: the slope at the end of the step of the
        parabola through the three temperatures the step joined. The older temperatures of the step must be among
        the stored ones (they are when every step is stored); the last time needs none of them (``final_rate``).
        """
        k = range(len(self.times))[index]
        if k == 0:
            raise InputError("no step ends at the start of the run, so it has no rate", code="rate_not_stored")
        if k == len(self.times) - 1 and self.final_rate is not None:
            return self.final_rate.copy()
        dt = float(self.dt if self.steps is None else self.steps[k])
        gap = math.nan if self.back is None else float(self.back[k])

        def stored(time: float) -> np.ndarray:
            j = int(np.argmin(np.abs(self.times[:k] - time)))
            if abs(float(self.times[j]) - time) > 1e-9 * dt:
                raise InputError(
                    f"the rate at {float(self.times[k]):.6g} s needs the temperatures at {time:.6g} s, which were not stored",
                    code="rate_not_stored", hint="store every step, or ask for the last time only",
                )
            return self.temperatures[j]

        T_now = stored(float(self.times[k]) - dt)
        if math.isnan(gap):
            return (self.temperatures[k] - T_now) / dt
        return _step_rate(_bdf2_weights(dt / gap), self.temperatures[k], T_now, stored(float(self.times[k]) - dt - gap), dt)


def transient_steps(duration: float, dt: float | None = None) -> tuple[float, int]:
    """The time-step rule: ``n = ceil(duration / dt)`` equal steps (``DEFAULT_TRANSIENT_STEPS`` if ``dt`` is None).

    The step is shortened to ``duration / n`` so the run ends exactly at ``duration``.
    """
    if not duration > 0.0:
        raise InputError(f"transient duration must be positive, got {duration}", code="invalid_input")
    if dt is None:
        n = DEFAULT_TRANSIENT_STEPS
    else:
        if not dt > 0.0:
            raise InputError(f"time step must be positive, got {dt}", code="invalid_input")
        n = max(1, math.ceil(duration / dt * (1.0 - 1e-12)))
    return duration / n, n


def solve_transient(
    system: ThermalSystem, capacity: sp.spmatrix, *, initial: np.ndarray | float, duration: float,
    dt: float | None = None, output_every: int = 1, solve: Solve | None = None,
    tolerance: float = NEWTON_TOLERANCE, max_iterations: int = NEWTON_MAX_ITERATIONS, start_time: float = 0.0,
    scheme: str = BACKWARD_EULER,
) -> TransientResult:
    """Backward Euler ``(C/dt + K) T_{n+1} = C/dt T_n + f`` from ``initial`` to ``duration``.

    First order in time, unconditionally stable; the step follows ``transient_steps``. Fixed temperatures hold
    from t = 0 (they overwrite ``initial`` at their nodes, as CalculiX does). Every ``output_every``-th step and
    the last are stored. Without ``solve`` the linear case is factorised once (SuperLU); with radiation each
    step runs Newton iterations to ``tolerance``. For same-mesh parity with CalculiX use
    ``assemble_capacity(..., rule_points=4)`` and ``assemble_thermal(..., surface_degree=CCX_SURFACE_RULE_DEGREE)``.

    Load histories: the step from t_n to t_{n+1} uses each power at t_{n+1}, the end of the step. Backward
    Euler enforces the heat balance at that instant, so ``f`` belongs there together with ``K T_{n+1}``; the
    balance of every step then closes exactly, and CalculiX does the same. The price is first-order: the
    heat put in is the sum of dt * power(t_{n+1}), which leads a ramp by half a step and misses a pulse that
    fits between two time levels. ``stats["heat_input"]`` compares that energy with the exact one, and a note
    is added above ``HISTORY_ENERGY_WARN``. ``start_time`` is where the run sits on the load histories (for a
    restart); ``times`` are on the same clock. The ``time`` the system was assembled at does not matter here.

    ``scheme="bdf2"`` is second order: ``(3/2 C/dt + K) T_{n+1} = C/dt (2 T_n - T_{n-1}/2) + f``, after
    ``BDF2_START_STEPS`` backward-Euler steps. It takes all of the above in the same way, with one solve per step
    and one more matrix to factor. The heat balance is still enforced at the end of each step, with the rate
    ``(3 T_{n+1} - 4 T_n + T_{n-1}) / (2 dt)``, so it closes as before (``TransientResult.rate`` gives that rate).
    The error at a given time falls by four when the step is halved, where backward Euler halves it, as long as no
    power jumps between two time levels (below). A ramp is not led by half a step. ``stats["heat_input"]`` counts
    what a power on a history gave the body with the recursion of the scheme itself, which is exact for a body
    that loses no heat. A pulse that fits between two time levels is still missed.

    A jump of a power (two points of its history at one time) with BDF2:

    - On a time level: the step that ends there takes the power from before the jump, and the scheme starts again
      after it, with ``BDF2_START_STEPS`` backward-Euler steps (``stats["restarts"]`` counts these; while such a
      jump lies ahead the run holds two factored matrices). The three temperatures a BDF2 step joins then never
      lie on both sides of the jump, and the order stays second, at the jump and after it. The heat balance of
      the step that ends on the jump closes with the power from before it: ``TransientResult.system_at`` gives
      the system as each step took it.
    - Between two time levels: the steps cannot place it. The body gets the new power as if the jump fell halfway
      between the two levels, so up to half a step early or late, and the error is first order, as backward
      Euler's is there (it does not fall steadily when the step is halved: the place of the jump within its step
      changes). Put the jump on a time level, or let the step adapt.

    What BDF2 gives up: backward Euler never takes a temperature past the value it is heading for, and BDF2 can.
    It damps what a sudden change stirs up (a part that decays much faster than the step is all but gone after one
    step, with no ringing), but a part whose own time constant is near the step passes its end value: by up to
    0.8 % of its change after a sudden start or a jump of a power on a time level, and by up to 2.2 % after a jump
    of a power between two time levels. Those are the figures of one such part. A temperature of a model is a sum
    of parts and can go further: with steps of about two and a half time constants of its slowest part, a slab
    whose wall temperature jumps went 1.0 % of the jump above the wall temperature at its far face, a plate with
    two edges held hot 1.2 %, and a cube with three faces held hot 1.4 %, at the corner away from them; steps short
    enough to follow the slab took nothing above the wall (all measured in ``tests/fem/test_thermal_bdf2.py``).
    """
    if check_time_scheme(scheme) == BDF2:
        return _solve_transient_bdf2(system, capacity, initial=initial, duration=duration, dt=dt, output_every=output_every,
                                     solve=solve, tolerance=tolerance, max_iterations=max_iterations, start_time=start_time)
    n = system.n
    T = np.broadcast_to(np.asarray(initial, dtype=np.float64), (n,)).copy()
    if capacity.shape != (n, n):
        raise InputError(f"capacity matrix must be ({n}, {n}), got {capacity.shape}", code="bad_shape")
    step, n_steps = transient_steps(duration, dt)
    output_every = max(1, int(output_every))
    C = _canonical(capacity) * (1.0 / step)
    values = system.fixed_values
    T[system.fixed] = values
    start_time = float(start_time)
    if not math.isfinite(start_time):
        raise InputError(f"start_time must be a finite time, got {start_time}", code="invalid_input")
    times, fields = [start_time], [T.copy()]
    heat = [np.full(system.fixed.size, np.nan)]
    residual, newton_total = 0.0, 0

    step_solve: Callable[[np.ndarray], np.ndarray] | None = None
    if not system.nonlinear:
        red = _Reduced(_canonical(C + system.K), system.fixed, n)
        if red.free.size:
            if solve is None:
                try:
                    lu = spla.splu(sp.csc_matrix(red.A_ff), permc_spec=DEFAULT_PERMC_SPEC)
                except RuntimeError as exc:
                    raise SolverError(f"the transient system is singular: {exc}", code="singular_system") from exc
                step_solve = lu.solve
            else:
                step_solve = lambda b: solve(red.A_ff, b)  # noqa: E731

    for k in range(1, n_steps + 1):
        T_old, now = T, system.at_time(start_time + k * step)
        if not system.nonlinear:
            rhs = red.rhs(C @ T + now.f, values)
            x = _checked(step_solve(rhs), red.free.size) if red.free.size else np.zeros(0)
            residual = max(residual, red.residual(x, rhs) if x.size else 0.0)
            T = red.expand(x, values)
        else:
            T, history, res = _newton(now, T, solve or default_solve, tolerance, max_iterations, shift=C,
                                      base=C @ T, where=f" at step {k} (t = {start_time + k * step:.6g} s)")
            newton_total += len(history)
            residual = max(residual, res)
        if k % output_every == 0 or k == n_steps:
            times.append(start_time + k * step)
            fields.append(T.copy())
            heat.append((now.residual(T) + C @ (T - T_old))[system.fixed])
    stats: dict[str, Any] = {"max_residual": residual, "scheme": "backward_euler"}
    if system.nonlinear:
        stats["newton_iterations"] = newton_total
    if residual > RESIDUAL_WARN:
        log.warning("transient: max relative linear residual %.2e exceeds %.0e", residual, RESIDUAL_WARN)
    notes: list[str] = []
    if system.time_dependent:
        stats["heat_input"] = _heat_input(system, start_time, step, n_steps, notes)
    return TransientResult(np.array(times), np.array(fields), step, n_steps, stats, fixed=system.fixed,
                           fixed_heat=np.array(heat), notes=notes, final_rate=(T - T_old) / step)


def _step_system(system: ThermalSystem, matrix: sp.csr_matrix, solve: Solve | None) -> tuple[_Reduced, Callable[[np.ndarray], np.ndarray] | None]:
    """The free block of the matrix of a time step and its solve: factored here (SuperLU) unless ``solve`` is given."""
    red = _Reduced(matrix, system.fixed, system.n)
    if not red.free.size:
        return red, None
    if solve is not None:
        return red, lambda b, A=red.A_ff: solve(A, b)
    try:
        return red, spla.splu(sp.csc_matrix(red.A_ff), permc_spec=DEFAULT_PERMC_SPEC).solve
    except RuntimeError as exc:
        raise SolverError(f"the transient system is singular: {exc}", code="singular_system") from exc


def _solve_transient_bdf2(
    system: ThermalSystem, capacity: sp.spmatrix, *, initial: np.ndarray | float, duration: float, dt: float | None,
    output_every: int, solve: Solve | None, tolerance: float, max_iterations: int, start_time: float,
) -> TransientResult:
    """``solve_transient`` with BDF2: equal steps, the first ``BDF2_START_STEPS`` of them backward Euler."""
    n = system.n
    T = np.broadcast_to(np.asarray(initial, dtype=np.float64), (n,)).copy()
    if capacity.shape != (n, n):
        raise InputError(f"capacity matrix must be ({n}, {n}), got {capacity.shape}", code="bad_shape")
    step, n_steps = transient_steps(duration, dt)
    output_every = max(1, int(output_every))
    start_time = float(start_time)
    if not math.isfinite(start_time):
        raise InputError(f"start_time must be a finite time, got {start_time}", code="invalid_input")
    C = _canonical(capacity)
    values = system.fixed_values
    T[system.fixed] = values
    times, fields = [start_time], [T.copy()]
    heat, back, jump_at = [np.full(system.fixed.size, np.nan)], [math.nan], [math.nan]
    residual, newton_total = 0.0, 0
    weights = {False: (1.0, -1.0, 0.0), True: _bdf2_weights(1.0)}  # backward Euler in the same form, then BDF2
    jumps = _history_jumps(system)
    on_jump = [_jump_at(jumps, start_time + k * step, step) for k in range(1, n_steps + 1)]  # of the end of each step
    restarts = [k for k in range(1, n_steps) if on_jump[k - 1] is not None]  # after these steps the scheme starts again
    made: dict[bool, tuple[_Reduced, Callable[[np.ndarray], np.ndarray] | None]] = {}  # the factored matrices, by scheme
    taken: list[_StepRecord] = []
    T_before = T
    rate = np.zeros(n)
    since = 0  # steps since the start, or since the jump that the scheme started again at
    for k in range(1, n_steps + 1):
        second = since >= BDF2_START_STEPS
        a0, a1, a2 = weights[second]
        end = start_time + k * step
        jump = on_jump[k - 1]
        now = system.at_time(end) if jump is None else system.at_time(jump, before_jump=True)
        shift = C * (a0 / step)
        base = C @ ((a1 * T + a2 * T_before) * (-1.0 / step))  # the older temperatures' part of C dT/dt, on the right
        if system.nonlinear:
            T_new, history, res = _newton(now, T, solve or default_solve, tolerance, max_iterations, shift=shift, base=base,
                                          where=f" at step {k} (t = {end:.6g} s)")
            newton_total += len(history)
            residual = max(residual, res)
        else:
            if second and not any(later >= k for later in restarts):
                made.pop(False, None)  # no start steps are left: their matrix is let go, before the other is factored
            if second not in made:  # two matrices in a run; both are held only while a jump of a power lies ahead
                made[second] = _step_system(system, _canonical(shift + system.K), solve)
            red, step_solve = made[second]
            rhs = red.rhs(base + now.f, values)
            x = _checked(step_solve(rhs), red.free.size) if red.free.size else np.zeros(0)
            residual = max(residual, red.residual(x, rhs) if x.size else 0.0)
            T_new = red.expand(x, values)
        rate = _step_rate(weights[second], T_new, T, T_before, step)
        taken.append((step, step if second else math.nan, 1, end if jump is None else jump, jump is not None))
        if k % output_every == 0 or k == n_steps:
            times.append(end)
            fields.append(T_new.copy())
            heat.append((now.residual(T_new) + C @ rate)[system.fixed])
            back.append(step if second else math.nan)
            jump_at.append(math.nan if jump is None else jump)
        T_before, T = T, T_new
        since = 0 if jump is not None else since + 1
    stats: dict[str, Any] = {"max_residual": residual, "scheme": BDF2, "start_steps": min(BDF2_START_STEPS, n_steps),
                             "restarts": len(restarts)}
    if system.nonlinear:
        stats["newton_iterations"] = newton_total
    if residual > RESIDUAL_WARN:
        log.warning("transient: max relative linear residual %.2e exceeds %.0e", residual, RESIDUAL_WARN)
    notes: list[str] = []
    if system.time_dependent:
        stats["heat_input"] = _heat_input_bdf2(system, taken, start_time, start_time + n_steps * step, notes, "use a shorter time step")
    return TransientResult(np.array(times), np.array(fields), step, n_steps, stats, fixed=system.fixed,
                           fixed_heat=np.array(heat), notes=notes, final_rate=rate, back=np.array(back), jump_at=np.array(jump_at))


def _heat_input(system: ThermalSystem, start: float, step: float, n_steps: int, notes: list[str]) -> list[dict[str, Any]]:
    """Energy (J) each time-varying power put in, as the steps applied it and as its history specifies it."""
    out = []
    levels = start + step * np.arange(1, n_steps + 1)
    end = float(levels[-1])
    for term in system.terms:
        if term.history is None:
            continue
        power = float(term.f_full.sum())
        factors = np.array([amplitude_value(term.history, t) for t in levels])
        applied, specified = step * float(factors.sum()), amplitude_integral(term.history, start, end)
        size = max(step * float(np.abs(factors).sum()), amplitude_integral(term.history, start, end, magnitude=True))
        error = abs(applied - specified) / size if size > 0.0 else 0.0
        out.append({"index": term.index, "kind": term.kind, "applied": power * applied,
                    "specified": power * specified, "relative_error": error})
        if error > HISTORY_ENERGY_WARN:
            notes.append(f"thermal condition {term.index} ({term.kind}): the time steps put in {power * applied:.4g} J, its "
                         f"amplitude '{term.history.name}' asks for {power * specified:.4g} J; use a shorter time step")
            log.warning(notes[-1])
    return out


# -------------------------------------------------------------- post-process
def heat_flux_ip(
    mesh: Mesh, materials: dict[int, Material], temperature: np.ndarray, *, rule_points: int = FLUX_RULE_POINTS
) -> np.ndarray:
    """Heat flux ``q = -k grad T`` (W/m^2) at the integration points of ``tet_rule(rule_points)``: (n_tets, nq, 3)."""
    T = _check_field(mesh, temperature)
    k = _per_tet(mesh, materials, _conductivity)
    pts, wts = tet_rule(rule_points)
    out = np.empty((mesh.n_tets, len(wts), 3))
    for s in _chunks(mesh.n_tets):
        conn = mesh.tets[s]
        dN, _, _ = tet_geometry(mesh.nodes, conn, pts, wts)
        out[s] = -k[s, None, None] * np.einsum("eqai,ea->eqi", dN, T[conn])
    return out


def _extrapolation(points: np.ndarray) -> np.ndarray:
    """(10, nq): least-squares linear fit through the integration points, evaluated at the TET10 nodes."""

    def lin(x: np.ndarray) -> np.ndarray:
        return np.column_stack([1.0 - x.sum(axis=1), x])

    return lin(TET10_NODES) @ np.linalg.pinv(lin(points))


def heat_flux_nodal(
    mesh: Mesh, materials: dict[int, Material], temperature: np.ndarray, *, rule_points: int = FLUX_RULE_POINTS
) -> np.ndarray:
    """Nodal heat flux (n_nodes, 3) W/m^2: integration-point values extrapolated linearly, then averaged."""
    q_ip = heat_flux_ip(mesh, materials, temperature, rule_points=rule_points)
    E = _extrapolation(tet_rule(rule_points)[0])
    n = mesh.n_nodes
    acc = np.zeros((n, 3))
    for s in _chunks(mesh.n_tets):
        conn = mesh.tets[s]
        qn = np.einsum("aq,eqi->eai", E, q_ip[s])
        for i in range(3):
            acc[:, i] += _scatter_vector(n, conn, qn[..., i])
    count = np.bincount(mesh.tets.ravel(), minlength=n)
    return acc / np.maximum(count, 1)[:, None]


@dataclass
class HeatBalance:
    """Power through each condition (positive into the body) and the global balance, in W."""

    power_in: float
    power_out: float
    stored: float  # rate of heat stored in the body (transient), W
    imbalance: float  # power_in - power_out - stored
    relative: float  # |imbalance| / max(power_in, power_out, |stored|)
    by_condition: list[dict[str, Any]]


def reaction_heat(
    system: ThermalSystem, temperature: np.ndarray, *, capacity: sp.spmatrix | None = None,
    rate: np.ndarray | None = None, time: float | None = None,
) -> np.ndarray:
    """Heat (W) the fixed temperatures put into the body at each node, (n,): the ``reaction_heat`` result field.

    It is what the assembled equations leave over at the fixed nodes, ``K T - f`` (plus radiation, and
    ``C dT/dt`` in a transient), not an integral of a recovered flux, so with the other conditions it balances
    to round-off. Exactly zero at every other node. ``capacity``, ``rate`` and ``time`` as in ``heat_balance``.
    """
    r = (system if time is None else system.at_time(time)).residual(temperature)
    if capacity is not None and rate is not None:
        r = r + capacity @ _check_field(system.n, rate, "rate")
    out = np.zeros(system.n)
    out[system.fixed] = r[system.fixed]
    return out


def heat_balance(
    system: ThermalSystem, temperature: np.ndarray, *, capacity: sp.spmatrix | None = None,
    rate: np.ndarray | None = None, time: float | None = None,
) -> HeatBalance:
    """Heat entering and leaving through every condition at ``temperature``.

    Fixed-temperature faces carry the reaction heat flow of their nodes (``reaction_heat``). For a transient
    step pass ``capacity`` and ``rate`` (dT/dt, K/s, e.g. ``(T1 - T0) / dt``) so stored heat is counted, and
    ``time`` (the end of the step) when powers follow load histories.
    """
    if time is not None:
        system = system.at_time(time)
    T = _check_field(system.n, temperature)
    r = reaction_heat(system, T, capacity=capacity, rate=rate)
    stored = 0.0
    if capacity is not None and rate is not None:
        stored = float((capacity @ _check_field(system.n, rate, "rate")).sum())
    entries = []
    for term in system.terms:
        if term.kind == "fixed_temperature":
            p = float(r[term.nodes].sum())  # K T - f (+ C dT/dt) at fixed nodes = heat supplied there
        elif term.kind == "convection":
            p = float(term.f.sum() - (term.H @ T).sum())
        elif term.kind == "radiation":
            p = -float(term.radiation.residual(system.n, T).sum())
        else:
            p = float(term.f.sum())
        entries.append({"kind": term.kind, "index": term.index, "ids": list(term.ids), "power": p})
    p_in = sum(e["power"] for e in entries if e["power"] > 0.0)
    p_out = -sum(e["power"] for e in entries if e["power"] < 0.0)
    imbalance = p_in - p_out - stored
    scale = max(p_in, p_out, abs(stored), _TINY)
    return HeatBalance(p_in, p_out, stored, imbalance, abs(imbalance) / scale, entries)


#: The names these had while only this module used them.
_surface_matrix, _surface_vector = surface_matrix, surface_vector
_RadiationSurface, _floating_bodies = RadiationSurface, floating_bodies

__all__ = [
    "BACKWARD_EULER",
    "BDF2",
    "BDF2_START_STEPS",
    "CAPACITY_RULE_POINTS",
    "CCX_SURFACE_RULE_DEGREE",
    "CONDUCTIVITY_RULE_POINTS",
    "DEFAULT_TRANSIENT_STEPS",
    "HISTORY_ENERGY_WARN",
    "NEWTON_MAX_ITERATIONS",
    "NEWTON_TOLERANCE",
    "POWERS_BEFORE_JUMP",
    "STEFAN_BOLTZMANN",
    "SURFACE_RULE_DEGREE",
    "TIME_SCHEMES",
    "HeatBalance",
    "RadiationSurface",
    "ThermalSystem",
    "ThermalTerm",
    "TransientResult",
    "assemble_capacity",
    "assemble_conductivity",
    "assemble_thermal",
    "check_time_scheme",
    "convection_terms",
    "default_solve",
    "element_capacity",
    "element_conductivity",
    "floating_bodies",
    "flux_vector",
    "heat_balance",
    "heat_flow_vector",
    "heat_flux_ip",
    "heat_flux_nodal",
    "history_factor",
    "internal_heat_vector",
    "radiation_terms",
    "reaction_heat",
    "solve_steady",
    "solve_transient",
    "surface_area",
    "surface_matrix",
    "surface_vector",
    "transient_steps",
]


# ------------------------------------------------------------------ a time step that adapts
def _history_spacing(system: ThermalSystem, start: float, end: float) -> float:
    """Shortest segment of a load history that the time span (start, end] touches; infinite without one."""
    shortest = math.inf
    for term in system.terms:
        if term.history is None:
            continue
        times = np.unique(np.asarray([p[0] for p in term.history.points], dtype=np.float64))
        for a, b in zip(times[:-1], times[1:], strict=True):
            if a < end and b > start:
                shortest = min(shortest, float(b - a))
    return shortest


def _heat_input_steps(system: ThermalSystem, ends: np.ndarray, sizes: np.ndarray, start: float, notes: list[str]) -> list[dict[str, Any]]:
    """``_heat_input`` for steps of unequal length: ``ends`` are the times the steps end at, ``sizes`` their lengths."""
    out = []
    end = float(ends[-1])
    for term in system.terms:
        if term.history is None:
            continue
        power = float(term.f_full.sum())
        factors = np.array([amplitude_value(term.history, t) for t in ends])
        applied, specified = float(sizes @ factors), amplitude_integral(term.history, start, end)
        size = max(float(sizes @ np.abs(factors)), amplitude_integral(term.history, start, end, magnitude=True))
        error = abs(applied - specified) / size if size > 0.0 else 0.0
        out.append({"index": term.index, "kind": term.kind, "applied": power * applied,
                    "specified": power * specified, "relative_error": error})
        if error > HISTORY_ENERGY_WARN:
            notes.append(f"thermal condition {term.index} ({term.kind}): the time steps put in {power * applied:.4g} J, its "
                         f"amplitude '{term.history.name}' asks for {power * specified:.4g} J; use a tighter tolerance")
            log.warning(notes[-1])
    return out


def solve_transient_adaptive(
    system: ThermalSystem, capacity: sp.spmatrix, *, initial: np.ndarray | float, duration: float,
    first_step: float | None = None, output_interval: float | None = None, tolerance: float = ADAPTIVE_TOLERANCE,
    solve: Solve | None = None, newton_tolerance: float = NEWTON_TOLERANCE, max_iterations: int = NEWTON_MAX_ITERATIONS,
    start_time: float = 0.0, max_stored_values: int | None = None, scheme: str = BACKWARD_EULER,
) -> TransientResult:
    """Backward Euler from ``initial`` to ``duration`` with a time step that follows the solution.

    Each step is judged by the error it adds: ``dt^2 / 2`` times the second time derivative of the temperatures,
    taken from the rates of this step and the one before, largest over the nodes. A step passes when that is at
    most ``tolerance`` times the largest temperature change since the start. A step that fails is taken again
    with half the length; when a step ``ADAPTIVE_SAFETY`` times shorter than twice the length would pass, the
    length is doubled. So the steps are short where the temperatures bend in time (after a sudden change, at a
    kink of a load history) and long where they drift.

    While little has changed yet, the change is taken to be at least what the heating power would give the whole
    body in one first step (``stats["scale_floor"]``, K): the sizes of the nodal powers at the start, added up, with
    every load history at its largest (or all the heat of the history, where that is less), times ``first_step``
    over the total heat capacity. Without that floor the first steps would be measured against nearly nothing and
    be cut down to the shortest length for no gain.

    The lengths are ``base / 2^k``: ``base`` is ``duration / round(duration / output_interval)``, or ``duration``
    without an interval, and the first is the longest of them that is not above ``first_step`` (default: a
    hundredth of the duration). A step always ends on a multiple of its own length, so every multiple of ``base``
    is reached exactly and stored; without ``output_interval`` every step is stored. Only a change of length costs
    a factorization, and the matrices of the last ``ADAPTIVE_KEPT_FACTORS`` lengths are kept.

    A step covers at most ``ADAPTIVE_HISTORY_FRACTION`` of any segment of a load history it touches, so a pulse
    cannot fall between two time levels. The first two steps are judged together and taken again from the start
    when they fail. The length is not cut below ``first length / 2^ADAPTIVE_HALVINGS``; steps kept there although
    they fail are counted in ``stats["steps_over_tolerance"]`` and noted.

    The scheme is first order: ``tolerance`` bounds what one step adds, not the error at the end. Fixed
    temperatures, load histories at the end of each step, radiation by Newton and ``start_time`` are as in
    ``solve_transient``. ``max_stored_values`` stops a run that would store more than that many temperatures.

    ``scheme="bdf2"`` is second order, on the same grid of lengths and with the same rules for storing, load
    histories and the shortest length. What changes with the order:

    - The first ``BDF2_START_STEPS`` steps are backward Euler, judged together as above. From then on a step is
      BDF2 and is judged by its own error, ``dt^2 (dt + g)^2 / (6 (2 dt + g))`` times the third time derivative of
      the temperatures (``g`` is the gap between the two older temperatures the step joins; ``2/9 dt^3`` for equal
      steps), the derivative taken from the last four temperatures.
    - That error grows eightfold with twice the length, so the length is doubled when eight times the error is at
      most ``ADAPTIVE_SAFETY^3`` of what is allowed, and only after two steps of one length: the doubled step
      then joins temperatures that are evenly spaced and needs no matrix of its own.
    - The first step after the length was cut joins unevenly spaced temperatures and has a matrix of its own, used
      once: a cut costs two factorizations where backward Euler pays one.
    - A step that ends on a jump of a power takes the power from before the jump, and the scheme starts again
      there as it started the run: backward-Euler steps of the length it has, judged together
      (``stats["restarts"]``; with one step left to the end, two of half the length, so that they can be judged).
      The step ends are multiples of ``base / 2^k``: a jump at another time is crossed by a step.
    - A step that joins temperatures from both sides of a point of a load history, where the power bends or jumps,
      is no better than first order. It is judged as a backward-Euler step is as well, by the step times the change
      of the mean rate from the step before, and the larger error counts. Of that change the step is charged a
      share: ``dt / (dt + g)`` with the point before the step, and with the point at the start of the step or in
      it what a jump or the start of a ramp there makes the step add (``_bend_share``), which grows to all of the
      change for a point late in the step, where the step takes the new power too early.
    - The floor of the scale takes each load history at the largest of its points themselves, so both sides of a
      jump count. (The backward-Euler run reads a history at the times of its points, which at a jump gives the
      side after it: a history that falls back from its peak in a jump gets no floor there. That run is kept as
      it was.)

    A tolerance ten times tighter costs about the cube root of ten times the steps, where backward Euler pays the
    square root. ``stats["heat_input"]`` counts a power on a history as BDF2 takes it (``solve_transient``).
    """
    if check_time_scheme(scheme) == BDF2:
        return _solve_transient_adaptive_bdf2(
            system, capacity, initial=initial, duration=duration, first_step=first_step, output_interval=output_interval,
            tolerance=tolerance, solve=solve, newton_tolerance=newton_tolerance, max_iterations=max_iterations,
            start_time=start_time, max_stored_values=max_stored_values)
    n = system.n
    T = np.broadcast_to(np.asarray(initial, dtype=np.float64), (n,)).copy()
    if capacity.shape != (n, n):
        raise InputError(f"capacity matrix must be ({n}, {n}), got {capacity.shape}", code="bad_shape")
    if not duration > 0.0:
        raise InputError(f"transient duration must be positive, got {duration}", code="invalid_input")
    if not 0.0 < tolerance < 1.0:
        raise InputError(f"the tolerance of the time step must be between 0 and 1, got {tolerance}", code="invalid_input")
    if first_step is not None and not first_step > 0.0:
        raise InputError(f"time step must be positive, got {first_step}", code="invalid_input")
    if output_interval is not None and not output_interval > 0.0:
        raise InputError(f"output interval must be positive, got {output_interval}", code="invalid_input")
    start_time = float(start_time)
    if not math.isfinite(start_time):
        raise InputError(f"start_time must be a finite time, got {start_time}", code="invalid_input")
    n_base = 1 if output_interval is None else max(1, int(round(duration / output_interval)))
    base = duration / n_base
    wanted = duration / DEFAULT_TRANSIENT_STEPS if first_step is None else float(first_step)
    level = max(0, math.ceil(math.log2(base / wanted) - 1e-12))  # the step is base / 2^level
    deepest = level + ADAPTIVE_HALVINGS

    C = _canonical(capacity)
    values = system.fixed_values
    T_start = T.copy()  # before the fixed temperatures: a temperature imposed at the start counts as a change
    free = np.ones(n, dtype=bool)
    free[system.fixed] = False
    steady_part = system.residual(T_start)  # W leaving each node at the start
    for term in system.terms:
        if term.history is not None and term.f is not None:
            steady_part += term.f  # without the powers that follow a history: they are counted at their largest
    horizon = min(wanted, duration)
    heat_in = float(np.abs(steady_part[free]).sum()) * horizon  # J
    for term in system.terms:
        if term.history is not None:
            inside = [p[0] for p in term.history.points if start_time < p[0] < start_time + duration]
            largest = max(abs(amplitude_value(term.history, t)) for t in (start_time, *inside, start_time + duration))
            whole = amplitude_integral(term.history, start_time, start_time + duration, magnitude=True)
            heat_in += min(largest * horizon, whole) * float(np.abs(term.f_full[free]).sum())  # a short pulse holds less
    total_capacity = float(C.sum())
    floor = heat_in / total_capacity if total_capacity > 0.0 else 0.0
    T[system.fixed] = values
    solve_any = solve or default_solve
    factors: dict[int, tuple[_Reduced, Callable[[np.ndarray], np.ndarray] | None, sp.csr_matrix]] = {}
    counts = {"factorizations": 0, "rejected": 0, "newton_iterations": 0, "over": 0}
    residual = 0.0

    def stepper(k: int) -> tuple[_Reduced | None, Callable[[np.ndarray], np.ndarray] | None, sp.csr_matrix]:
        """The matrices of step length base / 2^k: the reduced system, its solve, and C / dt."""
        if k not in factors:
            shift = C * (2.0**k / base)
            if system.nonlinear:
                factors[k] = (None, None, shift)
            else:
                red = _Reduced(_canonical(shift + system.K), system.fixed, n)
                solver: Callable[[np.ndarray], np.ndarray] | None = None
                if red.free.size and solve is None:
                    try:
                        solver = spla.splu(sp.csc_matrix(red.A_ff), permc_spec=DEFAULT_PERMC_SPEC).solve
                    except RuntimeError as exc:
                        raise SolverError(f"the transient system is singular: {exc}", code="singular_system") from exc
                elif red.free.size:
                    solver = lambda b, A=red.A_ff: solve(A, b)  # noqa: E731
                factors[k] = (red, solver, shift)
                counts["factorizations"] += 1
            for old in sorted(factors, key=lambda j: abs(j - k))[ADAPTIVE_KEPT_FACTORS:]:
                del factors[old]
        return factors[k]

    def advance(T_old: np.ndarray, k: int, end: float) -> tuple[np.ndarray, ThermalSystem]:
        nonlocal residual
        red, solver, shift = stepper(k)
        now = system.at_time(end)
        if red is None:
            T_new, history, res = _newton(now, T_old, solve_any, newton_tolerance, max_iterations, shift=shift,
                                          base=shift @ T_old, where=f" at t = {end:.6g} s")
            counts["newton_iterations"] += len(history)
            residual = max(residual, res)
            return T_new, now
        rhs = red.rhs(shift @ T_old + now.f, values)
        x = _checked(solver(rhs), red.free.size) if red.free.size else np.zeros(0)
        residual = max(residual, red.residual(x, rhs) if x.size else 0.0)
        return red.expand(x, values), now

    def fits_histories(k: int, i: int) -> bool:
        dt = base / 2.0**k
        begin = start_time + i * dt
        return dt <= ADAPTIVE_HISTORY_FRACTION * _history_spacing(system, begin, begin + dt)

    def keep(T_new: np.ndarray, T_old: np.ndarray, now: ThermalSystem, k: int, time: float) -> None:
        if max_stored_values is not None and (len(fields) + 1) * n > max_stored_values:
            raise InputError(
                f"the run would store more than {max_stored_values} temperatures ({len(fields)} times so far, at {time:.6g} s)",
                code="too_many_stored_times", hint="give an output interval, so that only those times are stored",
            )
        times.append(time)
        fields.append(T_new.copy())
        heat.append((now.residual(T_new) + stepper(k)[2] @ (T_new - T_old))[system.fixed])
        lengths.append(base / 2.0**k)

    times, fields, lengths = [start_time], [T.copy()], [math.nan]
    heat = [np.full(system.fixed.size, np.nan)]
    ends: list[float] = []
    sizes: list[float] = []
    i = 0  # the time is start_time + i * base / 2^level
    scale = floor
    rate: np.ndarray | None = None
    rate_dt = 0.0
    while i < n_base * 2**level:
        while not fits_histories(level, i) and level < deepest:
            level, i = level + 1, 2 * i
        dt = base / 2.0**level
        end = start_time + (i + 1) * dt
        if rate is None:  # the start: two steps of one length, judged together
            T1, now1 = advance(T, level, end)
            if i + 2 <= n_base * 2**level:
                T2, now2 = advance(T1, level, end + dt)
                r1, r2 = (T1 - T) / dt, (T2 - T1) / dt
                error = 0.5 * dt * float(np.abs(r2 - r1).max())
                grown = max(scale, float(np.abs(T2 - T_start).max()), float(np.abs(T1 - T_start).max()))
                if error > tolerance * grown and level < deepest:
                    counts["rejected"] += 2
                    level, i = level + 1, 2 * i
                    continue
                counts["over"] += 2 * int(error > tolerance * grown)
                accepted = [(T1, T, now1, end), (T2, T1, now2, end + dt)]
                rate, scale = r2, grown
            else:  # a single step reaches the end: nothing to judge it with
                accepted = [(T1, T, now1, end)]
                rate, scale = (T1 - T) / dt, max(scale, float(np.abs(T1 - T_start).max()))
            for T_new, T_old, now, time in accepted:
                i += 1
                ends.append(time)
                sizes.append(dt)
                if output_interval is None or i % 2**level == 0:
                    keep(T_new, T_old, now, level, time)
                T = T_new
            rate_dt = dt
            continue
        T_new, now = advance(T, level, end)
        r_new = (T_new - T) / dt
        error = dt * dt * float(np.abs(r_new - rate).max()) / (dt + rate_dt)
        grown = max(scale, float(np.abs(T_new - T_start).max()))
        if error > tolerance * grown:
            if level < deepest:
                counts["rejected"] += 1
                level, i = level + 1, 2 * i
                continue
            counts["over"] += 1
        i += 1
        ends.append(end)
        sizes.append(dt)
        if output_interval is None or i % 2**level == 0:
            keep(T_new, T, now, level, end)
        T, rate, rate_dt, scale = T_new, r_new, dt, grown
        # twice the length: the error grows fourfold; the step must end on a multiple of the new length
        if level > 0 and i % 2 == 0 and 4.0 * error <= ADAPTIVE_SAFETY**2 * tolerance * grown and fits_histories(level - 1, i // 2):
            level, i = level - 1, i // 2

    sizes_array = np.asarray(sizes)
    stats: dict[str, Any] = {
        "max_residual": residual, "scheme": "backward_euler", "time_step": "adaptive", "tolerance": float(tolerance),
        "n_steps": len(sizes), "rejected_steps": counts["rejected"], "factorizations": counts["factorizations"],
        "shortest_step": float(sizes_array.min()), "longest_step": float(sizes_array.max()),
        "steps_over_tolerance": counts["over"], "scale_floor": float(floor), "scale": float(scale),
    }
    if system.nonlinear:
        stats["newton_iterations"] = counts["newton_iterations"]
    if residual > RESIDUAL_WARN:
        log.warning("transient: max relative linear residual %.2e exceeds %.0e", residual, RESIDUAL_WARN)
    notes: list[str] = []
    if counts["over"]:
        notes.append(f"{counts['over']} time step(s) were kept at the shortest length {base / 2.0**deepest:.3g} s although "
                     f"their error was above the tolerance {tolerance:g}")
        log.warning(notes[-1])
    if system.time_dependent:
        stats["heat_input"] = _heat_input_steps(system, np.asarray(ends), sizes_array, start_time, notes)
    return TransientResult(np.array(times), np.array(fields), float(sizes[-1]), len(sizes), stats, fixed=system.fixed,
                           fixed_heat=np.array(heat), notes=notes, steps=np.array(lengths), final_rate=rate)


#: One time step of a BDF2 run, as the count of the heat put in needs it: its length (s); the gap (s) between the two
#: older temperatures it joined, NaN for a backward-Euler step; how many steps before the newer of the two the older
#: one lies (1 or 2); and the time its powers were read at, with whether that was before a jump there.
_StepRecord = tuple[float, float, int, float, bool]


def _bdf2_heat(taken: Sequence[_StepRecord], factors: np.ndarray) -> float:
    """Heat (J per W of full power) that the steps of a BDF2 run put in, ``factors`` being the factor of the power
    that each step took.

    A body that loses no heat gains exactly this: added up over the nodes, the equation of a step says
    ``(a0 E_new + a1 E_now + a2 E_before) / dt = factor * power`` for the heat ``E`` the body holds (``a`` the
    weights of the step, 1, -1, 0 for a backward-Euler step), so the heat follows the scheme's own recursion.
    """
    heat = [0.0]
    for (dt, gap, older, _, _), factor in zip(taken, factors, strict=True):
        if math.isnan(gap):
            heat.append(heat[-1] + dt * float(factor))
        else:
            a0, a1, a2 = _bdf2_weights(dt / gap)
            heat.append((dt * float(factor) - a1 * heat[-1] - a2 * heat[-1 - older]) / a0)
    return heat[-1]


def _heat_input_bdf2(system: ThermalSystem, taken: Sequence[_StepRecord], start: float, end: float, notes: list[str],
                     advice: str) -> list[dict[str, Any]]:
    """``_heat_input`` for a BDF2 run from ``start`` to ``end``; ``taken`` are its steps in order.

    A BDF2 step does not put in its length times the power at its end, as a backward-Euler step does: what a power
    gives the body is counted with the recursion of the scheme itself (``_bdf2_heat``), which is exact for a body
    that loses no heat, whatever the steps (measured in ``tests/fem/test_thermal_bdf2.py``).
    """
    out = []
    for term in system.terms:
        if term.history is None:
            continue
        power = float(term.f_full.sum())
        factors = np.array([history_factor(term.history, time, before) for _, _, _, time, before in taken])
        applied, specified = _bdf2_heat(taken, factors), amplitude_integral(term.history, start, end)
        size = max(abs(_bdf2_heat(taken, np.abs(factors))), amplitude_integral(term.history, start, end, magnitude=True))
        error = abs(applied - specified) / size if size > 0.0 else 0.0
        out.append({"index": term.index, "kind": term.kind, "applied": power * applied,
                    "specified": power * specified, "relative_error": error})
        if error > HISTORY_ENERGY_WARN:
            notes.append(f"thermal condition {term.index} ({term.kind}): the time steps put in {power * applied:.4g} J, its "
                         f"amplitude '{term.history.name}' asks for {power * specified:.4g} J; {advice}")
            log.warning(notes[-1])
    return out


def _scale_floor(system: ThermalSystem, C: sp.csr_matrix, T_start: np.ndarray, horizon: float, start_time: float,
                 duration: float) -> float:
    """The floor of the error scale of an adaptive BDF2 run (K): what the heating power gives the body in ``horizon`` seconds.

    As ``solve_transient_adaptive`` describes it: the sizes of the nodal powers at the start, added up over the free
    nodes, with every load history at its largest (or all the heat of the history, where that is less). The largest
    is taken over the points of the history themselves, so both sides of a jump count. (The backward-Euler run
    reads a history at its times, which at a jump gives the point after it only: a history that falls back from its
    peak in a jump is counted as nothing there, and that run is kept as it was.)
    """
    free = np.ones(system.n, dtype=bool)
    free[system.fixed] = False
    steady_part = system.residual(T_start)  # W leaving each node at the start
    for term in system.terms:
        if term.history is not None and term.f is not None:
            steady_part += term.f  # without the powers that follow a history: they are counted at their largest
    heat_in = float(np.abs(steady_part[free]).sum()) * horizon  # J
    end_time = start_time + duration
    for term in system.terms:
        if term.history is not None:
            inside = [abs(float(factor)) for at, factor in term.history.points if start_time < float(at) <= end_time]
            largest = max(abs(amplitude_value(term.history, start_time)), abs(amplitude_value(term.history, end_time)), *inside)
            whole = amplitude_integral(term.history, start_time, end_time, magnitude=True)
            heat_in += min(largest * horizon, whole) * float(np.abs(term.f_full[free]).sum())  # a short pulse holds less
    total_capacity = float(C.sum())
    return heat_in / total_capacity if total_capacity > 0.0 else 0.0


def _solve_transient_adaptive_bdf2(
    system: ThermalSystem, capacity: sp.spmatrix, *, initial: np.ndarray | float, duration: float, first_step: float | None,
    output_interval: float | None, tolerance: float, solve: Solve | None, newton_tolerance: float, max_iterations: int,
    start_time: float, max_stored_values: int | None,
) -> TransientResult:
    """``solve_transient_adaptive`` with BDF2; the rules are stated there."""
    n = system.n
    T = np.broadcast_to(np.asarray(initial, dtype=np.float64), (n,)).copy()
    if capacity.shape != (n, n):
        raise InputError(f"capacity matrix must be ({n}, {n}), got {capacity.shape}", code="bad_shape")
    if not duration > 0.0:
        raise InputError(f"transient duration must be positive, got {duration}", code="invalid_input")
    if not 0.0 < tolerance < 1.0:
        raise InputError(f"the tolerance of the time step must be between 0 and 1, got {tolerance}", code="invalid_input")
    if first_step is not None and not first_step > 0.0:
        raise InputError(f"time step must be positive, got {first_step}", code="invalid_input")
    if output_interval is not None and not output_interval > 0.0:
        raise InputError(f"output interval must be positive, got {output_interval}", code="invalid_input")
    start_time = float(start_time)
    if not math.isfinite(start_time):
        raise InputError(f"start_time must be a finite time, got {start_time}", code="invalid_input")
    n_base = 1 if output_interval is None else max(1, int(round(duration / output_interval)))
    base = duration / n_base
    wanted = duration / DEFAULT_TRANSIENT_STEPS if first_step is None else float(first_step)
    level = max(0, math.ceil(math.log2(base / wanted) - 1e-12))  # the step is base / 2^level
    deepest = level + ADAPTIVE_HALVINGS

    C = _canonical(capacity)
    values = system.fixed_values
    T_start = T.copy()  # before the fixed temperatures: a temperature imposed at the start counts as a change
    floor = _scale_floor(system, C, T_start, min(wanted, duration), start_time, duration)
    T[system.fixed] = values
    solve_any = solve or default_solve
    even = _bdf2_weights(1.0)
    # where a load history bends or jumps the temperatures are not smooth in time
    bends = np.unique(np.asarray([p[0] for term in system.terms if term.history is not None for p in term.history.points],
                                 dtype=np.float64))
    jumps = _history_jumps(system)
    factors: dict[int, tuple[_Reduced, Callable[[np.ndarray], np.ndarray] | None]] = {}  # of evenly spaced BDF2 steps, by level
    counts = {"factorizations": 0, "rejected": 0, "newton_iterations": 0, "over": 0, "restarts": 0}
    residual = 0.0

    def matrix_of(k: int, lead: float) -> tuple[_Reduced, Callable[[np.ndarray], np.ndarray] | None] | None:
        """The system ``lead C / dt + K`` of a step of length base / 2^k and its solve; None with radiation (Newton builds its own)."""
        if system.nonlinear:
            return None
        counts["factorizations"] += 1
        return _step_system(system, _canonical(C * (lead * 2.0**k / base) + system.K), solve)

    def kept_matrix(k: int) -> tuple[_Reduced, Callable[[np.ndarray], np.ndarray] | None] | None:
        """``matrix_of`` an evenly spaced BDF2 step, kept for the ``ADAPTIVE_KEPT_FACTORS`` lengths used last."""
        if system.nonlinear:
            return None
        if k not in factors:
            factors[k] = matrix_of(k, even[0])
            for old in sorted(factors, key=lambda j: abs(j - k))[ADAPTIVE_KEPT_FACTORS:]:
                del factors[old]
        return factors[k]

    def advance(T_now: np.ndarray, T_before: np.ndarray, weights: tuple[float, float, float], k: int, end: float,
                made: tuple[_Reduced, Callable[[np.ndarray], np.ndarray] | None] | None,
                ) -> tuple[np.ndarray, np.ndarray, ThermalSystem, float | None]:
        """One step of length base / 2^k that ends at ``end``: the new temperatures, their rate, the system as the step
        took it, and the jump of a load history that the step ended on (None: it ended on none)."""
        nonlocal residual
        a0, a1, a2 = weights
        dt, per_dt = base / 2.0**k, 2.0**k / base
        jump = _jump_at(jumps, end, dt)
        now = system.at_time(end) if jump is None else system.at_time(jump, before_jump=True)
        rhs_part = C @ ((a1 * T_now + a2 * T_before) * -per_dt)  # the older temperatures' part of C dT/dt, on the right
        if made is None:
            T_new, history, res = _newton(now, T_now, solve_any, newton_tolerance, max_iterations, shift=C * (a0 * per_dt),
                                          base=rhs_part, where=f" at t = {end:.6g} s")
            counts["newton_iterations"] += len(history)
            residual = max(residual, res)
        else:
            red, solver = made
            rhs = red.rhs(rhs_part + now.f, values)
            x = _checked(solver(rhs), red.free.size) if red.free.size else np.zeros(0)
            residual = max(residual, red.residual(x, rhs) if x.size else 0.0)
            T_new = red.expand(x, values)
        return T_new, _step_rate(weights, T_new, T_now, T_before, dt), now, jump

    def fits_histories(k: int, i: int) -> bool:
        dt = base / 2.0**k
        begin = start_time + i * dt
        return dt <= ADAPTIVE_HISTORY_FRACTION * _history_spacing(system, begin, begin + dt)

    def keep(T_new: np.ndarray, rate: np.ndarray, now: ThermalSystem, time: float, dt: float, gap: float, jump: float | None) -> None:
        if max_stored_values is not None and (len(fields) + 1) * n > max_stored_values:
            raise InputError(
                f"the run would store more than {max_stored_values} temperatures ({len(fields)} times so far, at {time:.6g} s)",
                code="too_many_stored_times", hint="give an output interval, so that only those times are stored",
            )
        times.append(time)
        fields.append(T_new.copy())
        heat.append((now.residual(T_new) + C @ rate)[system.fixed])
        lengths.append(dt)
        back.append(gap)
        jump_at.append(math.nan if jump is None else jump)

    times, fields, lengths, back, jump_at = [start_time], [T.copy()], [math.nan], [math.nan], [math.nan]
    heat = [np.full(system.fixed.size, np.nan)]
    taken: list[_StepRecord] = []
    i = 0  # the time is start_time + i * base / 2^level
    scale = floor
    euler = (1.0, -1.0, 0.0)  # backward Euler in the form of the BDF2 weights
    rate = np.zeros(n)  # of the last step, as its scheme has it
    starting = True  # the next steps are the backward-Euler steps of a start: of the run, or after a jump of a power
    # the two temperatures before T with the levels of the steps that followed them, the mean rate of the last step
    # and half the second time derivative over the last two steps: what the next step and its error need
    T1 = T2 = T
    k1 = k2 = level
    slope = curve = np.zeros(n)
    while i < n_base * 2**level:
        while not fits_histories(level, i) and level < deepest:
            level, i = level + 1, 2 * i
        if starting and taken and i + 2 > n_base * 2**level and level < deepest:
            level, i = level + 1, 2 * i  # after a jump with one step left to the end: two shorter ones, which can be judged
            continue
        dt = base / 2.0**level
        end = start_time + (i + 1) * dt
        if starting:  # backward-Euler steps of one length, judged together
            made = matrix_of(level, 1.0)
            Ta, rate_a, now_a, jump_a = advance(T, T, euler, level, end, made)
            if i + 2 <= n_base * 2**level:
                Tb, rate_b, now_b, jump_b = advance(Ta, Ta, euler, level, end + dt, made)
                error = 0.5 * dt * float(np.abs(rate_b - rate_a).max())
                grown = max(scale, float(np.abs(Tb - T_start).max()), float(np.abs(Ta - T_start).max()))
                if error > tolerance * grown and level < deepest:
                    counts["rejected"] += 2
                    level, i = level + 1, 2 * i
                    continue
                counts["over"] += 2 * int(error > tolerance * grown)
                accepted = [(Ta, rate_a, now_a, end, jump_a), (Tb, rate_b, now_b, end + dt, jump_b)]
                T2, T1, slope, curve, scale = T, Ta, rate_b, (rate_b - rate_a) / (2.0 * dt), grown
            else:  # a single step reaches the end: nothing to judge it with
                accepted = [(Ta, rate_a, now_a, end, jump_a)]
                T1, slope, scale = T, rate_a, max(scale, float(np.abs(Ta - T_start).max()))
            counts["restarts"] += int(bool(taken))
            for T_new, rate, now, time, jump in accepted:
                i += 1
                taken.append((dt, math.nan, 1, time if jump is None else jump, jump is not None))
                if output_interval is None or i % 2**level == 0:
                    keep(T_new, rate, now, time, dt, math.nan, jump)
                T = T_new
            k1 = k2 = level
            starting = accepted[-1][4] is not None  # the last of them ended on a jump: the scheme starts again there
            continue
        dt1, dt2 = base / 2.0**k1, base / 2.0**k2
        if k1 == k2 == level + 1:  # the length was doubled: the temperatures one whole step back are at hand
            T_before, gap, older = T2, dt, 2
        else:
            T_before, gap, older = T1, dt1, 1
        even_step = gap == dt
        made = kept_matrix(level) if even_step else matrix_of(level, _bdf2_weights(dt / gap)[0])
        T_new, rate_new, now, jump = advance(T, T_before, even if even_step else _bdf2_weights(dt / gap), level, end, made)
        slope_new = (T_new - T) / dt
        curve_new = (slope_new - slope) / (dt + dt1)
        third = float(np.abs(curve_new - curve).max()) / (dt + dt1 + dt2)  # a sixth of the third time derivative
        error = dt * dt * (dt + gap) ** 2 / (2.0 * dt + gap) * third
        slack = JUMP_SLACK * dt
        # the step joins temperatures across a bend: first order there. (A bend at the end of the step is none of that:
        # the three temperatures lie before it, and of a jump there the step takes the side before.)
        across = bends[(bends > end - dt - gap + slack) & (bends < end - slack)]
        if across.size:
            # as a backward-Euler step is judged: the step times the change of the mean rate from the step before to this
            # one, times a share. With the point before the step the change is shared with the step before by their
            # lengths. With the point at the start of the step or in it, the share is what a jump or the start of a
            # ramp there makes the step add (``_bend_share``): more the later in the step the point lies, up to all
            here = across[across >= end - dt - slack]
            share = dt / (dt + dt1)
            if here.size:
                share = max(share, _bend_share(dt / gap, max(0.0, float(here.max() - (end - dt)) / dt)))
            error = max(error, share * dt * float(np.abs(slope_new - slope).max()))
        grown = max(scale, float(np.abs(T_new - T_start).max()))
        if error > tolerance * grown:
            if level < deepest:
                counts["rejected"] += 1
                level, i = level + 1, 2 * i
                continue
            counts["over"] += 1
        i += 1
        taken.append((dt, gap, older, end if jump is None else jump, jump is not None))
        if output_interval is None or i % 2**level == 0:
            keep(T_new, rate_new, now, end, dt, gap, jump)
        T2, T1, T, k2, k1 = T1, T, T_new, k1, level
        rate, slope, curve, scale = rate_new, slope_new, curve_new, grown
        if jump is not None:
            starting = True  # a power jumps here: the scheme starts again, with backward-Euler steps of this length
        # twice the length: the error grows eightfold; the step must end on a multiple of the new length, and the
        # temperatures two steps back must be one new length away
        elif (level > 0 and i % 2 == 0 and k1 == k2 and 8.0 * error <= ADAPTIVE_SAFETY**3 * tolerance * grown
                and fits_histories(level - 1, i // 2)):
            level, i = level - 1, i // 2

    sizes_array = np.asarray([step[0] for step in taken])
    stats: dict[str, Any] = {
        "max_residual": residual, "scheme": BDF2, "start_steps": min(BDF2_START_STEPS, len(taken)), "restarts": counts["restarts"],
        "time_step": "adaptive", "tolerance": float(tolerance), "n_steps": len(taken), "rejected_steps": counts["rejected"],
        "factorizations": counts["factorizations"], "shortest_step": float(sizes_array.min()),
        "longest_step": float(sizes_array.max()), "steps_over_tolerance": counts["over"], "scale_floor": float(floor),
        "scale": float(scale),
    }
    if system.nonlinear:
        stats["newton_iterations"] = counts["newton_iterations"]
    if residual > RESIDUAL_WARN:
        log.warning("transient: max relative linear residual %.2e exceeds %.0e", residual, RESIDUAL_WARN)
    notes: list[str] = []
    if counts["over"]:
        notes.append(f"{counts['over']} time step(s) were kept at the shortest length {base / 2.0**deepest:.3g} s although "
                     f"their error was above the tolerance {tolerance:g}")
        log.warning(notes[-1])
    if system.time_dependent:
        stats["heat_input"] = _heat_input_bdf2(system, taken, start_time, float(times[-1]), notes, "use a tighter tolerance")
    return TransientResult(np.array(times), np.array(fields), float(sizes_array[-1]), len(taken), stats, fixed=system.fixed,
                           fixed_heat=np.array(heat), notes=notes, steps=np.array(lengths), final_rate=rate, back=np.array(back),
                           jump_at=np.array(jump_at))
