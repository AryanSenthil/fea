"""Newton-Raphson with automatic load incrementation for the in-house nonlinear static solver.

The load factor runs from 0 to 1. External forces and prescribed displacements are arrays (scaled by
the load factor) or functions of the load factor (any history, for example load, unload, reload).

With a ``LoadHistory`` (``fea.nonlinear.history``) that number is the fraction of an event, and follower loads, thermal
strain and the prescribed displacements of ``constraints`` have histories of their own too. Increments then end on every
corner; the first one after a turn starts from a tangent that is evaluated again (``_Solver.refresh``: what follows is
elastic unloading, and the last tangent is that of plastic loading); and a correction below ``CORRECTION_FLOOR`` of the
largest displacement of the event passes, since in a hold the displacement of the increment is round-off itself.

Each increment starts with a predictor that uses the tangent of the last converged state and moves
the prescribed displacements to their new values, then iterates ``K du = -r`` with the consistent
tangent. Convergence needs both (norms are Euclidean, over the free degrees of freedom):

* residual force: ``||f_int - f_ext|| <= residual_tolerance * force scale``, where the force scale is
  the largest of the applied force, the reaction force, and those of earlier increments; a residual
  below the force floor (the force of a 1e-12 strain) also passes, so a stress-free motion converges;
* correction: ``||du|| <= correction_tolerance * ||u - u_start_of_increment||``; this second test is
  waived when the residual is already ``linear_bypass`` times below its tolerance.

Where meshes are tied (below), the residual and the forces of the force scale are taken as the unknowns feel
them (``Tc^T r``: the force of a tie on a node that follows is not out of balance), and ``du`` is the move of
all free degrees of freedom that a step of the unknowns makes (``Tc dq``).

A failed increment (no convergence, divergence, an inverted element, a singular tangent) is retried
from the last converged state at ``cut_factor`` times the size; quick convergence grows the next one.

Supports are single fixed or prescribed degrees of freedom (``fixed_dofs``), or the linear constraints
of ``fea.fem.constraints.build_constraints`` (``constraints``): sliding on an oblique plane, symmetry
planes, prescribed displacements scaled by the load factor. The second form runs in rotated nodal axes
(``fea.nonlinear.frame``) and gives the reduction of the linear path, ``u = u0 + T u_f``.

Ties between separate meshes come with the constraints too, when ``fea.fem.ties.build_tied_constraints`` built
them: some free degrees of freedom then follow others, ``u_free = Tc q + e`` (``fea.nonlinear.reduction``). The
linear solve works on the unknowns ``q`` with the tangent ``Tc^T K Tc``, put together on the host; a node that
follows a node with a prescribed displacement moves with the load factor like that one; and the reaction of a
support includes the tie forces of the nodes that follow its nodes. Without a tie nothing of this is in the way:
the unknowns are the free degrees of freedom.

Contact without friction (``contact``, a ``fea.nonlinear.contact.ContactSet``) is one more internal force and one more term of the
tangent: the pressure at points between two meshes, which open and close with the displacement and have no history. The matrix is put
together in one sparsity pattern made at the start. While a body that only contact holds is loose, points that are open take part in
the linear solve, never in the residual; from there to the end of that attempt a large residual is not taken for divergence. After
every increment the slide of the closed points is checked, before the increment is kept. Not with arc length.

A contact with friction has a history: the elastic slip of its points at the start of the increment (``FrictionState``). It is kept here
beside the plastic strain and changed in one place, when an increment is accepted, so a failed attempt leaves it as it was. The tangent is
then not symmetric and the linear solver factors it as a general matrix. A run that stops because friction cannot hold a body ends in
``contact_slides``.

Loads beyond the dead load ``f_ext``: loads whose force depends on the displacement and whose load stiffness
joins the tangent (``fea.nonlinear.follower``: pressure; ``fea.nonlinear.moment``: a moment that keeps its direction
while its faces turn), and thermal strain (``thermal_strain``, the linear expansion ``alpha dT`` at load factor 1), an
initial strain in the kernels. All are scaled by the load factor. A load stiffness that couples too many nodes for the
matrix comes as a product ``U V^T`` with few columns and is added in the solve by the Woodbury formula:
``(K + U V^T)^-1 b = x - Z (I + V^T Z)^-1 V^T x`` with ``K x = b`` and ``K Z = U``, one factorisation of ``K``.

Load control cannot pass a limit load (snap-through, buckling, collapse): the tangent becomes singular and
the increments are cut until the run stops. ``NewtonControls.arc_length`` switches to arc-length continuation
(``fea.nonlinear.arclength``), in which the load factor is an unknown and may fall and rise again.

The elements are evaluated on the GPU when one may be used and the mesh is large enough (``NewtonControls.element_device``,
``fea.nonlinear.gpu_element``); the tangent then stays on the card for a GPU linear solver. The numbers agree with the
CPU kernel to rounding. A card that runs out of memory during the run hands over to the CPU kernel.

Every converged increment gives a ``ResultStep`` (kind ``increment``, value = load factor) with nodal
``displacement``, ``stress`` (Cauchy), ``strain`` (small strain, or Green-Lagrange for the finite
models), ``plastic_strain`` (equivalent) and ``reaction_force``, the integration-point fields
``stress_ip``, ``strain_ip`` and ``plastic_strain_ip``, and ``meta`` with the iteration count, the
cut-backs before it and the converged flag.

A run that stops before the full load raises ``ConvergenceError`` with ``partial``, the result of its converged
increments; its last step is the last converged increment, also when ``output_every`` would have passed over it.
``partial.state`` (``NonlinearState``) is that state with its load factor, and ``solve_nonlinear(...,
initial_state=partial.state, resume=True)`` goes on from it with the same loads up to the full load.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from fea.core.errors import ConvergenceError, InputError, JobCancelled, NotSupportedError, SolverError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import ResultStep
from fea.core.study import NonlinearOptions
from fea.nonlinear.assembly import TangentPattern
from fea.nonlinear.extras import RESTART_OPTION, default_of
from fea.nonlinear.frame import NodalFrame, supports_from_constraints
from fea.nonlinear.gpu_element import ELEMENT_DEVICES, DeviceBlocks, DeviceEvaluation, choose_kernel
from fea.nonlinear.history import HISTORY_INPUT_TWICE, HISTORY_MISMATCH, LoadHistory, is_near
from fea.nonlinear.kernels import ElementKernel, Evaluation, IntegrationState
from fea.nonlinear.linsolve import LinearSolve, SessionSolve
from fea.nonlinear.models import AUTO, FINITE_MODELS, PLASTIC_MODELS, has_yield_data, resolve_model
from fea.nonlinear.recovery import to_nodes
from fea.nonlinear.reduction import Reduction, make_reduction
from fea.results.yield_limit import limit_to_yield

if TYPE_CHECKING:  # a run without a contact does not load the tie builder
    from fea.nonlinear.contact import (
        ContactEvaluation,
        ContactLink,
        ContactSet,
        FrictionState,
        StopJudgement,
    )

log = logging.getLogger(__name__)

# The values below that a study can set are written in ``fea.nonlinear.extras``, the table of the ``nl_`` options.
#: Residual force tolerance, relative to the force scale (build plan run gate: residual <= 1e-8).
RESIDUAL_TOLERANCE = default_of("nl_residual_tolerance")
#: Last displacement correction, relative to the displacement of the increment.
CORRECTION_TOLERANCE = default_of("nl_correction_tolerance")
#: A residual below this share of its tolerance converges without the correction test (a linear increment).
LINEAR_BYPASS = default_of("nl_linear_bypass")
#: Newton iterations (linear solves) allowed in one increment before it is cut.
MAX_ITERATIONS = default_of("nl_max_iterations")
#: Line search: accept a step when |du . r(eta)| <= this times |du . r(0)|.
LINE_SEARCH_TOLERANCE = default_of("nl_line_search_tolerance")
#: Line search: residual evaluations allowed per Newton step.
LINE_SEARCH_STEPS = default_of("nl_line_search_steps")
#: A failed increment is retried at this fraction of its size.
CUT_FACTOR = default_of("nl_cut_factor")
#: An increment that converged within GROW_ITERATIONS solves is followed by one this much larger.
GROWTH_FACTOR = default_of("nl_growth_factor")
GROW_ITERATIONS = default_of("nl_grow_iterations")
#: An increment that needed more than SHRINK_ITERATIONS solves is followed by one this much smaller.
SHRINK_FACTOR = default_of("nl_shrink_factor")
SHRINK_ITERATIONS = default_of("nl_shrink_iterations")
#: The increment is abandoned when the relative residual exceeds this times max(1, its starting value).
DIVERGENCE_FACTOR = default_of("nl_divergence_factor")
#: Force floor: this strain times the largest diagonal stiffness times the model size. Forces below it count as zero.
FORCE_FLOOR_STRAIN = 1.0e-12
#: With a load history: a correction below this share of the largest ``||u||`` of the converged states so far passes. In a
#: hold the movement of the increment, which corrections are measured against, is round-off (measured: ``||du||`` up to 3e-14).
CORRECTION_FLOOR = 1.0e-12
#: With a load history: prescribed displacements along directions that no support holds must be zero to this share of the largest.
HELD_TOL = 1.0e-9
#: Arc-length continuation, what to do at a bifurcation point: report it and stay on the path being followed,
#: or leave it along the buckling mode.
ARC_BRANCH_REPORT = "report"
ARC_BRANCH_SWITCH = "switch"
ARC_BRANCHES = (ARC_BRANCH_REPORT, ARC_BRANCH_SWITCH)
#: Clip negative nodal equivalent plastic strain (an artefact of extrapolation) to zero.
CLIP_NEGATIVE_NODAL_PEEQ = True
#: Code of the refusal to continue a stopped run under arc-length control.
RESUME_ARC_LENGTH = "resume_arc_length"
#: The two bounds of a share of the friction limit are both kept when they are farther apart than this.
SHARE_KNOWN = 1.0e-6
_LOAD_EPS = 1.0e-12


@dataclass(frozen=True)
class NewtonControls:
    """Tolerances and step control of the Newton driver; every default is a named constant above."""

    residual_tolerance: float = RESIDUAL_TOLERANCE
    correction_tolerance: float = CORRECTION_TOLERANCE
    linear_bypass: float = LINEAR_BYPASS
    max_iterations: int = MAX_ITERATIONS
    line_search: bool = default_of("nl_line_search")
    line_search_tolerance: float = LINE_SEARCH_TOLERANCE
    line_search_steps: int = LINE_SEARCH_STEPS
    cut_factor: float = CUT_FACTOR
    growth_factor: float = GROWTH_FACTOR
    grow_iterations: int = GROW_ITERATIONS
    shrink_factor: float = SHRINK_FACTOR
    shrink_iterations: int = SHRINK_ITERATIONS
    divergence_factor: float = DIVERGENCE_FACTOR
    #: Load factors an increment must end on exactly (turning points of a load history).
    load_points: tuple[float, ...] = default_of("nl_load_points")
    #: Keep a ResultStep for every n-th converged increment (the last one is always kept).
    output_every: int = default_of("nl_output_every")
    #: Integration points per element: 4 (the CalculiX C3D10 rule), 14, 15 or 24.
    rule_points: int = default_of("nl_rule_points")
    threads: int | None = None
    #: Arc-length continuation (``fea.nonlinear.arclength``) in place of load control: passes limit loads.
    arc_length: bool = default_of("nl_arc_length")
    #: Length of the first arc [m]: the norm of the displacement increment of all nodes. ``None``: the length that
    #: the first increment of load control (``NonlinearOptions.initial_increment``) would have.
    arc_length_initial: float | None = default_of("nl_arc_length_initial")
    #: Largest arc [m]; ``None``: no limit but ``NonlinearOptions.max_increment`` on the load factor of the predictor.
    arc_length_max: float | None = default_of("nl_arc_length_max")
    #: End the run when the path first reaches the full load (load factor 1) on a rising branch.
    arc_full_load_stop: bool = default_of("nl_arc_full_load_stop")
    #: End the run after this many converged increments, wherever the load factor is then (a path trace).
    arc_increments: int | None = default_of("nl_arc_increments")
    #: End the run when the largest nodal displacement reaches this [m] (a path trace).
    arc_stop_displacement: float | None = default_of("nl_arc_stop_displacement")
    #: At a bifurcation point: ``"report"`` it and stay on the path, or ``"switch"`` to the buckled branch.
    arc_branch: str = default_of("nl_arc_branch")
    #: Where the elements are evaluated: ``"auto"`` (a usable GPU from ``gpu_element.GPU_MIN_ELEMENTS`` elements on, unless
    #: the linear solver was told to stay on the CPU), ``"gpu"`` (at any size) or ``"cpu"``.
    element_device: str = default_of("nl_element_device")


@dataclass
class IncrementReport:
    """What happened in one increment attempt."""

    index: int  # count of converged increments including this one; the attempt number is implicit in the list
    load_factor: float  # load factor at the end of the attempt
    increment: float  # size of the attempt
    converged: bool
    iterations: int  # linear solves
    residuals: list[float]  # ||r_free|| / force scale before each solve, then at acceptance
    corrections: list[float]  # ||du|| / ||u - u_start|| of each step after the predictor
    force_scale: float  # N
    yielding_points: int  # integration points with plastic flow in this increment
    plastic_points: int  # integration points with any plastic strain so far
    line_search_steps: int
    stiffness_sign: int  # sign of du . K du on the predictor: -1 hints at a limit point or buckling
    negative_pivots: int | None  # negative pivots of the last factorisation, when the solver reports them
    wall_time: float  # seconds
    timings: dict[str, float] = field(default_factory=dict)  # seconds: kernel, assembly, solve
    reason: str = ""  # why a failed attempt was abandoned
    arc_length: float | None = None  # arc-length continuation: the length of this increment [m]
    #: Arc-length continuation: stiffness along the load direction over its value at the start (Bergan's current
    #: stiffness parameter): 1 at the start, 0 at a limit point, negative on a falling branch.
    stiffness_parameter: float | None = None
    n_closed: int = 0  # with a contact: its closed points at the end of the attempt
    n_changed: int = 0  # and those that opened or closed in the last iteration
    n_sliding: int = 0  # with friction: the closed points at the friction limit at the end of the attempt

    @property
    def cutback(self) -> bool:
        """True when the attempt was abandoned and retried with a smaller increment."""
        return not self.converged

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe record; also valid input for ``fea.studies.gates.nonlinear_gates``."""
        return {**asdict(self), "cutback": self.cutback}


@dataclass
class NonlinearState:
    """A converged state that a later call can start from.

    The last three say where on the load path the state is. ``solve_nonlinear(..., resume=True)`` reads them to go
    on with the same loads from there; without ``resume`` they are not used and the load factor starts at 0 again.
    """

    u: np.ndarray  # (n_dof,)
    plastic_strain: np.ndarray  # (n_tets, n_ip, 6)
    peeq: np.ndarray  # (n_tets, n_ip)
    load_factor: float = 0.0  # the load factor the state is an equilibrium state of
    #: Size the run would have given its next increment, kept by a run that ran out of increments. None (a finished run,
    #: or one that stopped because an increment did not converge): a continuation starts with the first increment of its
    #: options, as it does when that is the smaller of the two (``resumed_increment``).
    next_increment: float | None = None
    force_scale: float = 0.0  # N, the largest force scale of the increments up to this state
    #: (n_points, 2) m, the elastic slip at the points of the contacts (``fea.nonlinear.contact.FrictionState.elastic``); None in a run
    #: without friction. A run with friction needs it, with ``resume`` or without, unless the state is that of the undeformed part.
    contact_elastic: np.ndarray | None = None


@dataclass
class NonlinearResult:
    """Converged increments, the per-increment reports and the final state."""

    steps: list[ResultStep]
    reports: list[IncrementReport]
    state: NonlinearState
    model: str
    converged: bool
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def u(self) -> np.ndarray:
        """Final displacement (n_nodes, 3)."""
        return self.state.u.reshape(-1, 3)

    def increment_history(self) -> list[dict[str, Any]]:
        """Every attempt in order, JSON-safe: load factor, iterations, converged, cutback, residual history."""
        return [r.to_dict() for r in self.reports]


def _history(value, n: int, what: str) -> Callable[[float], np.ndarray]:
    """A function of the load factor from ``None``, an array (scaled by the factor) or a callable."""
    if value is None:
        zero = np.zeros(n)
        return lambda t: zero
    if callable(value):
        def call(t: float) -> np.ndarray:
            out = np.asarray(value(t), dtype=np.float64).reshape(-1)
            if out.shape != (n,) or not np.isfinite(out).all():
                raise InputError(f"{what}({t}) must return {n} finite values, got shape {out.shape}")
            return out
        return call
    base = np.asarray(value, dtype=np.float64).reshape(-1)
    if base.shape != (n,) or not np.isfinite(base).all():
        raise InputError(f"{what} must hold {n} finite values, got shape {base.shape}")
    return lambda t: t * base


def resumed_increment(next_increment: float, options: NonlinearOptions) -> float:
    """Size a continued run gives its first increment when the stopped run left ``next_increment``.

    The smaller of that size and ``options.initial_increment``, and not below ``options.min_increment``: a small first
    step that was asked for is taken, and a size the stopped run had already cut down is not raised again.
    """
    return max(min(float(next_increment), float(options.initial_increment)), float(options.min_increment))


def _cancelled(cancel) -> bool:
    if cancel is None:
        return False
    if hasattr(cancel, "is_set"):
        return bool(cancel.is_set())
    return bool(cancel())


class _Solver:
    """State of one ``solve_nonlinear`` call."""

    def __init__(self, mesh, materials, f_ext, fixed_dofs, fixed_values, model, options, linear_solve, controls, initial_state,
                 constraints=None, follower=None, thermal_strain=None, resume=False, history: LoadHistory | None = None,
                 contact: ContactSet | None = None):
        self.mesh, self.options, self.controls = mesh, options, controls
        self.history = history
        #: What the number that runs from 0 to 1 is called in messages.
        self.quantity = "load factor" if history is None else "fraction of the event"
        self.followers = [] if follower is None else (list(follower) if isinstance(follower, (list, tuple)) else [follower])
        if history is not None:
            self._check_history(history, constraints, thermal_strain)
        #: Where the load factor starts and the size of the first increment: 0 and that of the options, unless a
        #: stopped run is continued (``resume``).
        self.start_load_factor, self.first_increment = 0.0, None
        self.peak_force = 0.0
        if resume:
            start = float(initial_state.load_factor)
            if not (np.isfinite(start) and 0.0 <= start < 1.0 - _LOAD_EPS):
                raise InputError(f"the state to continue from is at {self.quantity} {start:.6g}: nothing is left to do from there",
                                 hint="a run is continued from a state below the full load (load factor 1)" if history is None
                                 else "a run is continued from a state before the end of the event (fraction 1)")
            self.start_load_factor, self.peak_force = start, float(initial_state.force_scale)
            if initial_state.next_increment is not None:
                self.first_increment = float(initial_state.next_increment)
        self.model = resolve_model(model, options, materials)
        n = mesh.n_dof
        #: Rotated nodal axes for oblique supports; ``None`` when every support is a single degree of freedom.
        #: With a frame, ``self.u``, forces and the tangent are all in local axes; results are rotated back.
        self.frame: NodalFrame | None = None
        supports = None
        if constraints is not None:
            if (fixed_dofs is not None and np.size(fixed_dofs)) or fixed_values is not None:
                raise InputError("give either constraints or fixed_dofs with fixed_values, not both",
                                 hint="with constraints the prescribed displacements are constraints.u0 times the load factor")
            supports = supports_from_constraints(constraints, n)
            self.fixed, self.frame = supports.fixed, supports.frame
            prescribed = supports.values
            self.fixed_values = (lambda t: t * prescribed) if history is None or history.held is None else self._held
        else:
            fixed = np.asarray(fixed_dofs if fixed_dofs is not None else [], dtype=np.int64).reshape(-1)
            if fixed.size and (fixed.min() < 0 or fixed.max() >= n):
                raise InputError("fixed_dofs holds indices outside 0 .. n_dof - 1")
            if np.unique(fixed).size != fixed.size:
                raise InputError("fixed_dofs holds duplicates", hint="give each constrained degree of freedom once")
            order = np.argsort(fixed, kind="stable")
            self.fixed = fixed[order]
            values = _history(fixed_values, fixed.size, "fixed_values")
            self.fixed_values = lambda t: values(t)[order]
        dead = _history(f_ext, n, "f_ext")
        self.f_ext = dead if self.frame is None else (lambda t: self.frame.to_local(dead(t)))
        mask = np.ones(n, dtype=bool)
        mask[self.fixed] = False
        self.free = np.flatnonzero(mask)
        #: The unknowns of the linear solve: the free degrees of freedom, or fewer of them where meshes are tied.
        self.reduction: Reduction = make_reduction(self.free, self.fixed, supports)
        self.moved_masters: bool | None = None  # with a history of the supports: whether they move a tied node at any corner
        if history is not None and history.held is not None and self.reduction.tied:
            self.reduction.check_no_offset(supports.values)
            self.moved_masters = any(bool((self.reduction.held_weights @ self._held(t)).any()) for t in {0.0, 1.0, *history.corners})

        self._materials = materials
        solver_device = getattr(linear_solve, "device", None)  # "cpu" or a card's index when the caller's solver names one
        #: The element kernel, and why it is not the GPU one when that was wanted and could not be had.
        self.kernel, self.element_note = choose_kernel(
            mesh, materials, self.model, device=controls.element_device, rule_points=controls.rule_points,
            threads=controls.threads, keep_off_gpu=solver_device == "cpu",
            card=solver_device if type(solver_device) is int else None)
        self.pattern = TangentPattern(mesh.tets, mesh.n_nodes)
        if self.frame is not None:
            self.frame.bind(self.pattern)
        self.k_ff = self.pattern.submatrix(self.free, self.free)
        self.k_fc = self.pattern.submatrix(self.free, self.fixed)
        if self.reduction.tied:
            try:
                self.reduction.bind(self.pattern, self.k_ff)
            except BaseException:  # a tangent too large for its indices: the kernel made above is not left running
                self.kernel.close()
                raise
        self.contact, self.link = contact, None
        self.through_host = 0  # tangents that the card had no room to put together
        if contact is not None:
            try:
                self.link = self._link_contact(contact)
            except BaseException:  # the kernel made above is not left running
                self.kernel.close()
                raise
        for load in self.followers:
            bind = getattr(load, "bind", None)
            if callable(bind):
                bind(self.pattern)
        self.thermal: np.ndarray | None = None
        if thermal_strain is not None:
            self.thermal = np.asarray(thermal_strain, dtype=np.float64)
            points = (mesh.n_tets, self.kernel.n_ip)
            if self.thermal.shape not in (points[:1], points) or not np.isfinite(self.thermal).all():
                raise InputError(f"thermal_strain must hold one finite value per element ({mesh.n_tets}) or per integration point {points}")
            if not self.thermal.any():
                self.thermal = None

        if initial_state is None:
            self.u = np.zeros(n)
            self.state = self.kernel.new_state()
        else:
            self.u = np.array(initial_state.u, dtype=np.float64).reshape(-1)
            self.state = IntegrationState(np.array(initial_state.plastic_strain, dtype=np.float64),
                                          np.array(initial_state.peeq, dtype=np.float64))
            shape = (mesh.n_tets, self.kernel.n_ip)
            if self.u.shape != (n,) or self.state.peeq.shape != shape or self.state.plastic_strain.shape != (*shape, 6):
                raise InputError("initial_state does not match the mesh and the integration rule")
            if self.frame is not None:
                self.u = self.frame.to_local(self.u)
        for load in self.followers:  # a load left on "auto": symmetric part or all of it, by what it is on the unknowns
            if getattr(load, "undecided", False):
                load.settle(self._asymmetry(load))
        self.rubbing = contact is not None and contact.has_friction  # a contact has friction: a state to keep, a tangent that is not symmetric
        self.contact_state: FrictionState | None = self._first_contact_state(initial_state)
        #: With friction: the iterate with the smallest residual of the last attempt, for the name of a stop: relative residual,
        #: displacement, out-of-balance force and applied force on all degrees of freedom, the last three in global axes.
        self.nearest: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.symmetric = not self.rubbing and all(getattr(f, "symmetric", True) for f in self.followers)
        self.owns_linear_solve = linear_solve is None
        self.linear_solve: LinearSolve = linear_solve if linear_solve is not None else SessionSolve(threads=controls.threads)
        if not self.symmetric:
            if not hasattr(self.linear_solve, "symmetric"):
                log.warning("the tangent is not symmetric (%s) and the linear solve given does not say whether it accepts that",
                            "contact with friction" if self.rubbing else "full follower load stiffness")
            else:
                self.linear_solve.symmetric = False
        self.force_floor = 0.0
        self.timings = {"kernel": 0.0, "assembly": 0.0, "solve": 0.0}
        self._spare: Any = None  # a tangent whose memory the next one may use
        self._update: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # Z, V and I + V^T Z of the last solve
        self._diagonal: np.ndarray | None = None  # places of the diagonal in the values of the free-free tangent
        self.reference = Evaluation(ok=True)
        self.last_closed: np.ndarray | None = None  # with a contact: the points closed at the last iterate
        self.path: dict[str, Any] = {}  # what the arc-length continuation adds to the summary
        #: With a history: the largest ``||u||`` of the converged states so far, whether the reference tangent was evaluated at
        #: the state it stands for (``start``, ``refresh``) and not in the iteration that led there, and how often it was at a turn.
        self.peak_u = float(np.linalg.norm(self.u))
        self.fresh = False
        self.refreshes = 0

    # ------------------------------------------------------------ contact
    def _link_contact(self, contact: ContactSet) -> ContactLink:
        """Fit the contacts to the unknowns of this run, and refuse a model that they cannot hold."""
        from fea.nonlinear.contact import KINEMATICS

        if contact.mesh is not self.mesh and contact.mesh.content_hash() != self.mesh.content_hash():
            raise InputError("the contacts were planned on another mesh", hint="call plan_contacts with the mesh of the run")
        if contact.finite != (self.model in FINITE_MODELS):
            raise InputError(f"the contacts were planned for {'large' if contact.finite else 'small'} deformation and the model is '{self.model}'",
                             code=KINEMATICS, hint=f"call plan_contacts with finite={self.model in FINITE_MODELS}")
        return contact.link(self.reduction, self.frame, self.reduction._whole if self.reduction.tied else self.k_ff)

    def _first_contact_state(self, initial: NonlinearState | None) -> FrictionState | None:
        """The state of the friction at the start: that of ``initial``, or none for a part that is undeformed."""
        elastic = None if initial is None else initial.contact_elastic
        if not self.rubbing:
            if elastic is not None and np.any(elastic):
                raise InputError("the state to start from holds the elastic slip of a contact with friction, and this run has none", code="contact_state_missing",
                                 hint="start with the contacts the state was made with; or set contact_elastic to None to let the friction go")
            return None
        if elastic is None and self.u.any():
            raise InputError("the state to start from is deformed and does not hold the elastic slip of the contacts with friction", code="contact_state_missing",
                             hint="run again from the start, or give a state of a run with the same contacts (NonlinearState.contact_elastic)")
        return self.contact.first_state(self._global(self.u), elastic)

    def _kept(self) -> dict[str, FrictionState]:
        """The state of the friction as the argument of a contact set; nothing without friction."""
        return {} if self.contact_state is None else {"state": self.contact_state}

    def _add_contact(self, ev: Evaluation, u_global: np.ndarray, tangent: bool) -> None:
        found = self.link.to_driver(self.contact.evaluate(u_global, tangent=tangent, closing=tangent, **self._kept()))
        ev.f_int, ev.contact = ev.f_int + found.force, found

    # ------------------------------------------------------------ the history
    def _check_history(self, history: LoadHistory, constraints: Any, thermal_strain: Any) -> None:
        """Refuse a history that does not fit what else the run was given."""
        if not isinstance(history, LoadHistory):
            raise InputError(f"history must be a LoadHistory, got {type(history).__name__}", code=HISTORY_MISMATCH,
                             hint="fea.nonlinear.history.LoadHistory")
        if thermal_strain is not None:
            raise InputError("the thermal strain of a run with a load history is given in the history, not beside it", code=HISTORY_INPUT_TWICE,
                             hint="give it once, as LoadHistory(thermal=...), a function of the fraction of the event")
        if len(history.follower) != len(self.followers):
            raise InputError(f"the load history has {len(history.follower)} factor(s) for {len(self.followers)} follower load(s)",
                             code=HISTORY_MISMATCH, hint="give one factor per follower load, in the same order")
        if history.results is not None and self.controls.output_every != 1:
            raise InputError("a load history with its own results takes no output_every: the results say which increments are kept",
                             code=HISTORY_MISMATCH, hint="leave output_every at 1, or give no results")
        if history.held is not None and constraints is None:
            raise InputError("a load history with prescribed displacements needs constraints", code=HISTORY_MISMATCH,
                             hint="give the supports as constraints, or fixed_values as a function of the fraction of the event")

    def _held(self, lam: float) -> np.ndarray:
        """The displacements of the held degrees of freedom at ``lam`` from the history, in the driver's axes."""
        n = self.mesh.n_dof
        u0 = np.asarray(self.history.held(lam), dtype=np.float64).reshape(-1)
        if u0.shape != (n,) or not np.isfinite(u0).all():
            raise InputError(f"the prescribed displacements of the load history at {lam:.6g} must be {n} finite values, got shape {u0.shape}",
                             code=HISTORY_MISMATCH)
        local = u0 if self.frame is None else self.frame.to_local(u0)
        off = float(np.abs(local[self.free]).max(initial=0.0))
        if off > HELD_TOL * float(np.abs(u0).max(initial=0.0)):
            raise InputError(f"the prescribed displacements of the load history at {lam:.6g} move a direction by {off:.3g} m that no support holds",
                             code=HISTORY_MISMATCH, hint="held gives u0 of the supports alone, on the directions the constraints hold")
        return local[self.fixed]

    def factors(self, lam: float) -> list[float]:
        """The factor of every follower load at ``lam``: the load factor itself, or those of the history."""
        if self.history is None:
            return [lam] * len(self.followers)
        return [factor(lam) for factor in self.history.follower]

    def share(self, lam: float) -> float:
        """What the follower force of an evaluation at ``lam`` is multiplied by: with a history it holds the factors already."""
        return lam if self.history is None else 1.0

    @property
    def heated(self) -> bool:
        """Whether the run has thermal strain."""
        return self.thermal is not None or (self.history is not None and self.history.thermal is not None)

    def thermal_at(self, lam: float) -> np.ndarray | None:
        """The thermal strain at ``lam``, None without one."""
        if self.history is not None:
            return None if self.history.thermal is None else self.history.thermal(lam)
        return None if self.thermal is None else lam * self.thermal

    def follower_force(self, u: np.ndarray, lam: float) -> np.ndarray:
        """The force of the follower loads on the shape ``u`` with the factors of the history at ``lam``, in the driver's axes."""
        u_global = u if self.frame is None else self.frame.to_global(u)
        force = np.zeros(u.size)
        for load, factor in zip(self.followers, self.factors(lam), strict=True):
            if factor != 0.0:
                force += factor * load.evaluate(u_global)
        return force if self.frame is None else self.frame.to_local(force)

    def refresh(self, lam: float) -> None:
        """At a turn: evaluate the reference tangent again at the converged state, from which the next increment starts.

        The committed plastic strain is the start of the return mapping there, so points on the yield surface count as
        elastic, by the rule of ``start``. Once per turn; attempts that are cut there use it too. The old tangent gives
        its memory to the new one first: a card has room for three tangents, and a fourth is never needed.
        """
        if self.fresh or not is_near(lam, self.history.turns):
            return
        old = self.reference
        self._spare, old.blocks = old.blocks, None
        ev = self.evaluate(self.u, lam, tangent=True, clock=self.timings)
        if not ev.ok:  # the same displacement was admissible a moment ago
            raise SolverError(f"the converged state at {self.quantity} {lam:.6g} could not be evaluated again", code="state_not_admissible")
        ev.state = self.state  # nothing is committed here
        self.reference, self.fresh = ev, True
        self.refreshes += 1

    def loads_at_start(self) -> list[str]:
        """What the history already applies at fraction 0, where the part is unloaded: put on within the first increment."""
        named = [("the dead load", self.f_ext(0.0)), ("the prescribed displacements", self.fixed_values(0.0))]
        named += [(f"follower load {k + 1}", factor) for k, factor in enumerate(self.factors(0.0))]
        thermal = self.thermal_at(0.0)
        named += [] if thermal is None else [("the thermal strain", thermal)]
        return [name for name, value in named if np.any(value)]

    def _asymmetry(self, load) -> float:
        """Largest unsymmetric part of a follower load's stiffness on the unknowns at the start, over its largest entry."""
        blocks = self.pattern.new_blocks()
        load.evaluate(self._global(self.u), blocks=blocks, scale=1.0)
        if self.frame is not None:
            self.frame.rotate_blocks(blocks)
        k = self.host_tangent(blocks)
        size = abs(k).max() if k.nnz else 0.0
        return float(abs(k - k.T).max() / size) if size > 0.0 else 0.0

    def close(self) -> None:
        """Stop the kernel's threads, give back what is on the card and close the linear solver if this run created it."""
        self._spare, self.reference, self.state = None, Evaluation(ok=True), None
        self.kernel.close()
        if self.link is not None:
            self.link.close()
        if self.owns_linear_solve:
            close = getattr(self.linear_solve, "close", None)
            if callable(close):
                close()

    # ------------------------------------------------------------ primitives
    def evaluate(self, u: np.ndarray, lam: float, *, tangent: bool, clock: dict[str, float], loaded: bool = True) -> Evaluation:
        """Internal force, follower force and (optionally) tangent at ``u`` and load factor ``lam``, in the driver's axes.

        The follower force is that at load factor 1, or with a history the sum of the loads with their factors at ``lam``.
        Without ``loaded`` neither follower loads nor thermal strain act.
        """
        blocks = None
        if tangent:
            blocks, self._spare = self._spare, None
            if isinstance(blocks, DeviceBlocks) != hasattr(self.kernel, "layout"):  # from before the run left the GPU
                blocks = None
        frame = self.frame
        u_global = u if frame is None else frame.to_global(u)
        thermal = self.thermal_at(lam) if loaded else None
        try:
            ev = self.kernel.evaluate(u_global, self.state, tangent=tangent, pattern=self.pattern, blocks=blocks, thermal=thermal)
        except SolverError as exc:
            if exc.code != "gpu_out_of_memory":
                raise
            blocks = None
            self.leave_gpu(exc.message)
            ev = self.kernel.evaluate(u_global, self.state, tangent=tangent, pattern=self.pattern, thermal=thermal)
        if not ev.ok and tangent:
            self._spare = blocks
        for key, value in ev.timings.items():
            clock[key] += value
        if not ev.ok:
            return ev
        t0 = time.perf_counter()
        if self.followers:
            ev.f_follower = np.zeros(u.size)
            factors = self.factors(lam) if loaded else [0.0] * len(self.followers)
            for load, factor in zip(self.followers, factors, strict=True):
                if self.history is None:
                    ev.f_follower += load.evaluate(u_global, blocks=ev.blocks, scale=factor)
                elif factor != 0.0:
                    ev.f_follower += factor * load.evaluate(u_global, blocks=ev.blocks, scale=factor)
            if tangent:
                ev.low_rank = self._low_rank(u_global, factors)
        if frame is not None:
            ev.f_int = frame.to_local(ev.f_int)
            if ev.f_follower is not None:
                ev.f_follower = frame.to_local(ev.f_follower)
            if tangent:
                frame.rotate_blocks(ev.blocks)
        if self.contact is not None:
            self._add_contact(ev, u_global, tangent)
        clock["assembly"] += time.perf_counter() - t0
        return ev

    def _low_rank(self, u_global: np.ndarray, factors: list[float]) -> tuple[np.ndarray, np.ndarray] | None:
        """The load stiffness of the loads that give it as ``U V^T``, side by side, in the driver's axes. A load with the
        factor 0 is left out."""
        parts = [(load.dofs, load.low_rank(u_global, scale=factor)) for load, factor in zip(self.followers, factors, strict=True)
                 if factor != 0.0 and hasattr(load, "low_rank")]
        if not parts:
            return None
        out = []
        for side in (0, 1):
            columns = []
            for dofs, pair in parts:
                full = np.zeros((self.mesh.n_dof, pair[side].shape[1]))
                full[dofs] = pair[side]
                columns.append(full)
            joined = np.concatenate(columns, axis=1)
            if self.frame is not None:
                joined = np.stack([self.frame.to_local(c) for c in joined.T], axis=1)
            out.append(joined)
        return out[0], out[1]

    def leave_gpu(self, why: str) -> None:
        """Go on with the CPU element kernel from the same state (the card, which others use too, has no room left)."""
        log.warning("the element kernel moves to the CPU: %s", why)
        self.element_note = f"moved to the CPU during the run: {why}"
        self._spare = None
        self.state = IntegrationState(self.state.plastic_strain, self.state.peeq)
        if isinstance(self.reference, DeviceEvaluation):
            contact = self.reference.contact
            self.reference = self.reference.to_host(self.pattern)
            self.reference.contact = contact
        self.kernel.close()
        self.kernel = ElementKernel(self.mesh, self._materials, self.model, rule_points=self.controls.rule_points,
                                    threads=self.controls.threads)

    @staticmethod
    def residual(ev: Evaluation, f_ext: np.ndarray, share: float) -> np.ndarray:
        """Out-of-balance force: internal minus dead load minus ``share`` times the follower force of the evaluation
        (``_Solver.share``: the load factor, or 1 with a history)."""
        r = ev.f_int - f_ext
        if ev.f_follower is not None:
            r -= share * ev.f_follower
        return r

    def release(self, ev: Evaluation) -> None:
        """Give the tangent buffer of an evaluation that is no longer needed back for reuse."""
        if ev.blocks is not None and ev.blocks is not self.reference.blocks:
            self._spare, ev.blocks = ev.blocks, None

    def host_tangent(self, blocks: Any) -> Any:
        """The tangent on the unknowns as SciPy CSR on the host: the free-free tangent, or ``Tc^T K Tc`` with a tie."""
        if self.reduction.tied:
            return self.reduction.tangent(blocks)
        return self.k_ff.matrix(blocks)

    def free_tangent(self, blocks: Any) -> Any:
        """The tangent on the unknowns: on the card when it is there and the linear solver works on that card, else SciPy CSR.

        With a tie it is reduced on the host from gathers of the blocks, wherever these are.
        """
        if self.reduction.tied:
            return self.host_tangent(blocks)
        if isinstance(blocks, DeviceBlocks):
            takes = getattr(self.linear_solve, "takes_matrix_on", None)
            if callable(takes) and takes(blocks.device, self.free.size):
                try:
                    return blocks.matrix(self.k_ff)
                except MemoryError as exc:  # CuPy's out-of-memory error is one
                    log.warning("no room on the card for the tangent of the solver (%s); it goes through the host", str(exc))  # the error itself would keep arrays on the card
                    self.through_host += 1
        return self.k_ff.matrix(blocks)

    def _checked(self, x: Any, rhs: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.shape != rhs.shape or not np.isfinite(x).all():
            raise SolverError("the linear solve returned a wrong-shaped or non-finite solution", code="linear_solve_failed")
        return x

    def _updated(self, x: np.ndarray) -> np.ndarray:
        """The answer for ``K + U V^T`` from the answer for ``K``."""
        if self._update is None:
            return x
        z, v, small = self._update
        return x - z @ np.linalg.solve(small, v.T @ x)

    def fixed_coupling(self, ev: Evaluation, duc: np.ndarray) -> np.ndarray:
        """Force on the free degrees of freedom from a displacement ``duc`` of the held ones, by the tangent of ``ev``."""
        force = self.k_fc.matrix(ev.blocks) @ duc
        if ev.low_rank is not None:
            u, v = ev.low_rank
            force = force + u[self.free] @ (v[self.fixed].T @ duc)
        if ev.contact is not None:
            force = force + self._contact_coupling(ev.contact, self.fixed, duc)
        return force

    def _contact_coupling(self, contact: ContactEvaluation, dofs: np.ndarray, move: np.ndarray) -> np.ndarray:
        """Force on the free degrees of freedom from a displacement ``move`` of ``dofs`` through the contact."""
        full = np.zeros(self.mesh.n_dof)
        full[dofs] = move
        return contact.times(full)[self.free]

    def shift_coupling(self, ev: Evaluation, shift: np.ndarray) -> np.ndarray:
        """Force on the free degrees of freedom from a move ``shift`` (on the free set) of those that follow others,
        by the tangent of ``ev``: ``K_ff e`` of ``fea.nonlinear.reduction``."""
        force = self.reduction.shift_force(ev.blocks, shift)
        if ev.low_rank is not None:
            u, v = ev.low_rank
            force = force + u[self.free] @ (v[self.free].T @ shift)
        if ev.contact is not None:
            force = force + self._contact_coupling(ev.contact, self.free, shift)
        return force

    def solve_info(self) -> dict[str, Any]:
        """What the linear solver said about its last factorisation. With a load stiffness outside the matrix its count
        of negative pivots is not that of the whole tangent, and with friction it says nothing, since the matrix is not
        symmetric: it is not passed on."""
        info = dict(getattr(self.linear_solve, "info", {}) or {})
        if self._update is not None or self.rubbing:
            info["negative_pivots"] = None
        return info

    def solve(self, ev: Evaluation, rhs: np.ndarray, clock: dict[str, float], *, shift: float = 0.0) -> np.ndarray:
        """Solve with the tangent of ``ev``; ``shift`` times its largest diagonal entry is added to the diagonal.

        ``rhs`` is a force on the free degrees of freedom and the answer is their move. With a tie the system solved
        is the one of the unknowns, ``(Tc^T K Tc) dq = Tc^T rhs``, and the answer is ``Tc dq``.
        """
        t0 = time.perf_counter()
        self._update = None
        reduction = self.reduction
        a = self.free_tangent(ev.blocks)
        if ev.contact is not None:
            a = self._with_contact(a, ev)
            if ev.contact.closing_force is not None:
                rhs = rhs - ev.contact.closing_force[self.free]
        if shift:
            if self._diagonal is None:
                if reduction.tied:
                    self._diagonal = reduction.diagonal
                else:
                    k = self.k_ff
                    self._diagonal = np.flatnonzero(np.repeat(np.arange(k.shape[0]), np.diff(k.indptr)) == k.indices)
            a.data[self._diagonal] += shift * float(abs(a.data[self._diagonal]).max())
        rhs = reduction.restrict(rhs)
        try:
            x = self._checked(self.linear_solve(a, rhs), rhs)
            if ev.low_rank is None:
                return reduction.expand(x)
            u, v = (reduction.restrict(part[self.free]) for part in ev.low_rank)
            again = getattr(self.linear_solve, "again", None)
            z = np.stack([self._checked(again(c) if callable(again) else self.linear_solve(a, c), c)
                          for c in np.ascontiguousarray(u.T)], axis=1)
            self._update = (z, v, np.eye(z.shape[1]) + v.T @ z)
            return reduction.expand(self._checked(self._updated(x), rhs))
        except np.linalg.LinAlgError as exc:
            raise SolverError("the tangent stiffness with the stiffness of the moment load is singular", code="singular_tangent") from exc
        finally:
            clock["solve"] += time.perf_counter() - t0

    def _with_contact(self, a: Any, ev: Evaluation) -> Any:
        """The tangent on the unknowns with the stiffness of the contacts, where the tangent is."""
        try:
            return self.link.join(a, ev.contact)
        except MemoryError as exc:  # CuPy's out-of-memory error is one
            log.warning("no room on the card for the tangent with contact (%s); it goes through the host", str(exc))
            self.through_host += 1
            self.link.close()
            return self.link.join(self.host_tangent(ev.blocks), ev.contact)

    def solve_again(self, ev: Evaluation, rhs: np.ndarray, clock: dict[str, float]) -> np.ndarray:
        """Another right-hand side for the tangent of the last ``solve``; its factor is reused when the solver can.

        As in ``solve``: a force on the free degrees of freedom in, their move out.
        """
        again = getattr(self.linear_solve, "again", None)
        if not callable(again):
            return self.solve(ev, rhs, clock)
        t0 = time.perf_counter()
        rhs = self.reduction.restrict(rhs)
        x = self.reduction.expand(self._updated(self._checked(again(rhs), rhs)))
        clock["solve"] += time.perf_counter() - t0
        return x

    def unbalanced(self, r_free: np.ndarray) -> float:
        """Norm of an out-of-balance force on the free degrees of freedom as the unknowns feel it (``Tc^T r`` with a tie)."""
        return float(np.linalg.norm(self.reduction.restrict(r_free)))

    def force_scale(self, f_ext: np.ndarray, ev: Evaluation, lam: float) -> float:
        load = f_ext if ev.f_follower is None else f_ext + self.share(lam) * ev.f_follower
        applied = self.unbalanced(load[self.free])
        reaction = float(np.linalg.norm(self.reduction.support_force(ev.f_int))) if self.fixed.size else 0.0
        return max(applied, reaction, self.peak_force, self.force_floor)

    # ----------------------------------------------------------- line search
    def line_search(self, u_prev, du, s0, ev, f_ext, lam, clock):
        """Shorten a Newton step that overshoots or inverts an element. Returns (eta, evaluation, u, trials)."""
        c, free, share = self.controls, self.free, self.share(lam)

        def slope(e: Evaluation) -> float:
            return float(du @ self.residual(e, f_ext, share)[free]) if e.ok else np.inf

        def accept(e: Evaluation, s: float, eta: float) -> bool:
            return e.ok and (s0 >= 0.0 or abs(s) <= c.line_search_tolerance * abs(s0) or (s < 0.0 and eta == 1.0))

        eta, s = 1.0, slope(ev)
        u = u_prev.copy()
        u[free] += du
        if accept(ev, s, eta):
            return eta, ev, u, 0
        lo, s_lo, hi, s_hi = 0.0, s0, 1.0, s
        best: tuple[float, float] | None = None
        trials = 0
        self.release(ev)
        while trials < c.line_search_steps:
            if np.isfinite(s_hi) and s_hi > s_lo:
                eta = lo + (hi - lo) * (-s_lo) / (s_hi - s_lo)
                eta = min(max(eta, lo + 0.1 * (hi - lo)), lo + 0.9 * (hi - lo))
            else:
                eta = 0.5 * (lo + hi)
            u = u_prev.copy()
            u[free] += eta * du
            trial = self.evaluate(u, lam, tangent=False, clock=clock)
            trials += 1
            s = slope(trial)
            if trial.ok and (best is None or abs(s) < best[1]):
                best = (eta, abs(s))
            if accept(trial, s, eta):
                break
            if trial.ok and s < 0.0:
                lo, s_lo = eta, s
            else:
                hi, s_hi = eta, s
        if best is None:
            return 0.0, Evaluation(ok=False), u_prev, trials
        eta = best[0]
        u = u_prev.copy()
        u[free] += eta * du
        return eta, self.evaluate(u, lam, tangent=True, clock=clock), u, trials

    # ------------------------------------------------------------- increment
    def attempt(self, lam_new: float, step: float, index: int):
        """Try to reach ``lam_new`` from the last converged state. Returns (report, evaluation or None, u)."""
        c, free, fixed = self.controls, self.free, self.fixed
        unknowns = self.reduction.n_unknowns  # the free degrees of freedom, less those that follow others across a tie
        t_start = time.perf_counter()
        clock = {"kernel": 0.0, "assembly": 0.0, "solve": 0.0}
        f_ext = self.f_ext(lam_new)
        uc = self.fixed_values(lam_new)
        share = self.share(lam_new)
        ref = self.reference
        start = ref
        if self.heated:  # the internal force of the last state changes with the temperature
            start = self.evaluate(self.u, lam_new, tangent=False, clock=clock)
        elif self.history is not None and self.followers:  # the reference holds the follower force with the factors of its own time
            start = Evaluation(ok=True, f_int=ref.f_int, f_follower=self.follower_force(self.u, lam_new))
        rhs = -self.residual(start, f_ext, share)[free] if start.ok else np.zeros(free.size)
        duc = uc - self.u[fixed]
        if fixed.size and np.any(duc != 0.0) and free.size:
            rhs = rhs - self.fixed_coupling(ref, duc)
        # across a tie: what the nodes that follow are short of their place at the new load factor (None without a tie)
        follow = self.reduction.held_shift(self.u, lam_new, uc if self.history is not None and self.history.held is not None else None)
        if follow is not None and follow.any():
            rhs = rhs - self.shift_coupling(ref, follow)
        scale = self.force_scale(f_ext, start if start.ok else ref, lam_new)
        residuals = [self.unbalanced(rhs) / scale]
        corrections: list[float] = []
        info: dict[str, Any] = {}
        ls_steps = 0
        iterations = 0
        reason = ""
        ev: Evaluation | None = None
        sign = 1
        u = self.u.copy()
        # with a contact: the points closed at the last evaluation, how many changed in it, and whether open points helped a solve
        closed = None if ref.contact is None else ref.contact.closed
        changed, helped = 0, ref.contact is not None and ref.contact.helped
        nearest = np.inf  # with friction: the smallest relative residual so far

        def report(converged: bool) -> IncrementReport:
            yielding = int(ev.yielding.sum()) if converged else 0
            plastic = int(np.count_nonzero(ev.state.peeq > 0.0)) if converged else int(np.count_nonzero(self.state.peeq > 0.0))
            for key, value in clock.items():
                self.timings[key] += value
            return IncrementReport(
                index=index, load_factor=lam_new, increment=step, converged=converged, iterations=iterations,
                residuals=residuals, corrections=corrections, force_scale=scale, yielding_points=yielding, plastic_points=plastic,
                line_search_steps=ls_steps, stiffness_sign=sign, negative_pivots=info.get("negative_pivots"),
                wall_time=time.perf_counter() - t_start, timings=dict(clock), reason=reason,
                n_closed=0 if closed is None else int(np.count_nonzero(closed)), n_changed=changed,
                n_sliding=0 if ev is None or ev.contact is None or ev.contact.sliding is None else int(np.count_nonzero(ev.contact.sliding)),
            )

        if not start.ok:
            reason = "the thermal strain of this increment inverts an element or gives a stress that is not finite"
            return report(False), None, u
        du = np.zeros(free.size)
        if unknowns:
            try:
                du = self.solve(ref, rhs, clock)
            except SolverError as exc:
                reason = f"the linear solve failed: {exc.message}"
                return report(False), None, u
            info = self.solve_info()
            iterations = 1
            energy = float(du @ (rhs if ref.contact is None or not ref.contact.helped else rhs - ref.contact.closing_force[free]))
            sign = 1 if energy > 0.0 else (-1 if energy < 0.0 else 0)
            u[free] += du
        if follow is not None:
            u[free] += follow
        u[fixed] = uc
        u_prev, s0 = self.u, 0.0

        while True:
            ev = self.evaluate(u, lam_new, tangent=True, clock=clock)
            if iterations >= 2 and c.line_search and free.size:
                s1 = float(du @ self.residual(ev, f_ext, share)[free]) if ev.ok else np.inf
                if not ev.ok or (s0 < 0.0 and s1 > c.line_search_tolerance * abs(s0)):
                    eta, ev, u, trials = self.line_search(u_prev, du, s0, ev, f_ext, lam_new, clock)
                    ls_steps += trials
                    du = eta * du
            if not ev.ok:
                reason = "an element inverted (det F <= 0) or a stress is not finite"
                return report(False), None, u
            if ev.contact is not None:
                changed, closed = int(np.count_nonzero(ev.contact.closed != closed)), ev.contact.closed
                self.last_closed, helped = closed, helped or ev.contact.helped
            r_free = self.residual(ev, f_ext, share)[free]
            new_scale = self.force_scale(f_ext, ev, lam_new)
            if len(residuals) == 1:  # the starting imbalance is reported against the scale the predictor produced
                residuals[0] *= scale / new_scale
            scale = new_scale
            rel = self.unbalanced(r_free) / scale
            residuals.append(rel)
            if self.rubbing and rel < nearest and closed.any():
                nearest = rel
                self.nearest = (rel, self._global(u), *self._forces(ev, f_ext, share))
            if iterations >= 2:
                moved = float(np.linalg.norm(u - self.u))
                corrections.append(float(np.linalg.norm(du)) / moved if moved > 0.0 else 0.0)
            small_correction = iterations >= 2 and corrections[-1] <= c.correction_tolerance
            if iterations >= 2 and self.history is not None and not small_correction:
                small_correction = float(np.linalg.norm(du)) <= CORRECTION_FLOOR * self.peak_u
            tolerance = max(c.residual_tolerance, self.force_floor / scale)  # below the floor a force counts as zero
            if rel <= tolerance and (small_correction or rel <= tolerance * c.linear_bypass or not unknowns):
                return report(True), ev, u
            # closing a gap is a move that does not get smaller with the load: what it leaves is no sign of divergence
            if not np.isfinite(rel) or (not helped and rel > c.divergence_factor * max(1.0, residuals[0])):
                reason = f"the residual diverged (relative residual {rel:.3e})"
                self.release(ev)
                return report(False), None, u
            if iterations >= c.max_iterations:
                reason = f"no convergence in {c.max_iterations} iterations (relative residual {rel:.3e})"
                self.release(ev)
                return report(False), None, u
            try:
                du = self.solve(ev, -r_free, clock)
            except SolverError as exc:
                reason = f"the linear solve failed: {exc.message}"
                self.release(ev)
                return report(False), None, u
            info = self.solve_info()
            iterations += 1
            s0 = float(du @ r_free)
            self.release(ev)
            u_prev = u
            u = u.copy()
            u[free] += du

    # ------------------------------------------------------------------ run
    def start(self) -> None:
        """Evaluate the starting state (the reference of the first predictor) and set the force floor.

        A continued run starts at the load factor of its state, so that the follower loads and the thermal strain of
        the reference are those the state was converged with. An event starts unloaded, whatever its history says at 0.
        """
        loaded = self.history is None or self.start_load_factor > 0.0
        ref = self.evaluate(self.u, self.start_load_factor, tangent=True, clock=self.timings, loaded=loaded)
        if not ref.ok:
            raise InputError("the initial state is not admissible (an element is inverted)")
        self.reference, self.fresh = ref, True
        diag = self.pattern.diagonal(ref.blocks)
        lo, hi = self.mesh.bbox()
        self.force_floor = FORCE_FLOOR_STRAIN * float(np.abs(diag).max()) * float(np.linalg.norm(hi - lo))

    def accept(self, report: IncrementReport, ev: Evaluation, u: np.ndarray, lam: float, steps: list[ResultStep],
               reports: list[IncrementReport], *, last: bool) -> None:
        """Make a converged increment the new state and keep its ``ResultStep`` when it is due."""
        self.u, self.state = u, ev.state
        if self.rubbing:
            self.contact_state = self.contact.advance(self._global(u), self.contact_state)
            self.nearest = None  # it belongs to an attempt from the state before
        self._spare, self.reference, self.fresh = self.reference.blocks, ev, False
        self.peak_force = max(self.peak_force, report.force_scale)
        if self.history is not None:
            self.peak_u = max(self.peak_u, float(np.linalg.norm(u)))
        if self.history is not None and self.history.results is not None:
            due = is_near(lam, self.history.results)
        else:
            due = report.index % max(1, self.controls.output_every) == 0
        if due or last:
            steps.append(self._result_step(len(steps), lam, ev, self.f_ext(lam), report, _cut_backs_before(reports, len(reports) - 1)))
            self.last_reaction = steps[-1].node_fields["reaction_force"]

    def run(self, progress, cancel) -> NonlinearResult:
        o, c = self.options, self.controls
        if c.arc_length:
            from fea.nonlinear.arclength import ArcLength  # that module builds on this one

            return ArcLength(self).run(progress, cancel)
        t_run = time.perf_counter()
        self.start()

        load_points = {float(p) for p in c.load_points if _LOAD_EPS < p < 1.0 - _LOAD_EPS}
        targets = sorted(load_points | {1.0}) if self.history is None else self.history.targets(sorted(load_points))
        steps: list[ResultStep] = []
        reports: list[IncrementReport] = []
        lam, dlam, done, cuts = self.start_load_factor, float(o.initial_increment), 0, 0
        if self.first_increment is not None:  # a continued run: not above what the stopped run would have tried next
            dlam = resumed_increment(self.first_increment, o)
        while lam < 1.0 - _LOAD_EPS:
            if _cancelled(cancel):
                raise JobCancelled("the nonlinear solve was cancelled")
            if done >= o.max_increments:
                raise self._give_up(f"the {self.quantity} reached only {lam:.6g} after {done} increments (max_increments)", steps, reports,
                                    next_increment=dlam)
            target = next(t for t in targets if t > lam + _LOAD_EPS)
            step = min(dlam, float(o.max_increment), target - lam)
            if target - (lam + step) < max(0.01 * step, _LOAD_EPS):
                step = target - lam
            lam_new = target if step == target - lam else lam + step
            if self.history is not None:
                self.refresh(lam)
            report, ev, u = self.attempt(lam_new, step, done + 1)
            reports.append(report)
            if not report.converged:
                cuts += 1
                dlam = step * c.cut_factor
                log.info("increment to %s %.6g failed (%s); cutting to %.3g", self.quantity, lam_new, report.reason, dlam)
                if dlam < o.min_increment:
                    lost = () if self.contact is None or self.last_closed is None else self.contact.lost(self.last_closed)
                    judged = self._judge_stop()
                    if lost and not (judged is not None and judged.proven):  # a body that slides away can end up in the air
                        raise self._contact_lost(lost, steps, reports)
                    if judged is not None and judged.slides:
                        raise self._contact_slides(judged, steps, reports)
                    raise self._give_up(
                        f"no convergence at {self.quantity} {lam_new:.6g}: the increment fell below the minimum {o.min_increment:g} "
                        f"({report.reason})", steps, reports, judged=judged)
                continue
            if self.contact is not None:
                try:
                    self.contact.check(self._global(u))
                except ConvergenceError as exc:  # the increment is not kept: the state stays the one before it
                    report.converged, report.reason = False, exc.message
                    raise self._stopped(exc, steps, reports) from None
            done += 1
            lam = lam_new
            self.accept(report, ev, u, lam, steps, reports, last=lam >= 1.0 - _LOAD_EPS)
            if report.iterations <= c.grow_iterations:
                dlam = max(dlam, step) * c.growth_factor
            elif report.iterations > c.shrink_iterations:
                dlam = step * c.shrink_factor
            else:
                dlam = max(dlam, step)
            if progress is not None:
                progress(lam, f"increment {done}: {self.quantity} {lam:.4g}, {report.iterations} iterations")
        summary = self._summary(reports, cuts, time.perf_counter() - t_run)
        return NonlinearResult(steps=steps, reports=reports, state=self._state(lam), model=self.model, converged=True, summary=summary)

    # -------------------------------------------------------------- helpers
    def _global(self, v: np.ndarray) -> np.ndarray:
        """A vector of the driver's axes in global axes (a copy)."""
        return v.copy() if self.frame is None else self.frame.to_global(v)

    def _state(self, load_factor: float, next_increment: float | None = None) -> NonlinearState:
        """The last converged state, with where on the load path it is (``NonlinearState``)."""
        return NonlinearState(self._global(self.u), self.state.plastic_strain.copy(), self.state.peeq.copy(),
                              load_factor=float(load_factor), next_increment=next_increment, force_scale=float(self.peak_force),
                              contact_elastic=None if self.contact_state is None else self.contact_state.elastic.copy())

    def _forces(self, ev: Evaluation, f_ext: np.ndarray, share: float) -> tuple[np.ndarray, np.ndarray]:
        """Out-of-balance force on the free degrees of freedom and applied force, both on all of them in global axes."""
        rest = self.residual(ev, f_ext, share)
        rest[self.fixed] = 0.0
        applied = f_ext if ev.f_follower is None else f_ext + share * ev.f_follower
        return self._global(rest), self._global(applied)

    def _sliding_share(self, u: np.ndarray, ev: Evaluation, f_ext: np.ndarray, share: float) -> dict[str, Any]:
        """The entry ``sliding_share`` of a step: the share of the friction limit in use where friction alone holds a body. Where points are open
        that could hold one, or points press that the body moves away from, ``sliding_share_beside_open`` is the share without them.
        ``open_contacts`` are the numbers of the contacts with such open points, ``open_contacts_in_the_way`` those of them that catch the body
        when it slides, and ``contacts_left_behind`` those that press and that it leaves. A share that is known less well than to 1e-6 comes with
        ``..._bound``, the number that it cannot exceed."""
        if not self.rubbing:
            return {}
        rest = self._forces(ev, f_ext, share)[0]
        whole, beside = self.contact.sliding_bounds(u, self.contact_state, rest), self.contact.share_beside_open(u, self.contact_state, rest)

        def entry(name: str, low: float, high: float) -> dict[str, float]:
            return {name: float(low), **({f"{name}_bound": float(high)} if high - low > SHARE_KNOWN else {})}

        return {**({} if whole is None else entry("sliding_share", *whole)),
                **({} if beside is None else {**entry("sliding_share_beside_open", beside.share, beside.bound),
                                                  "open_contacts": list(beside.open_contacts), "open_contacts_in_the_way": list(beside.in_the_way),
                                                  "contacts_left_behind": list(beside.left)})}

    def _judge_stop(self) -> StopJudgement | None:
        """What the contacts say of a stop, from the best iterate of the last attempt that had one; None without friction."""
        if not self.rubbing or self.nearest is None:
            return None
        _, u, rest, applied = self.nearest
        return self.contact.judge_stop(u, self.contact_state, rest, applied)

    def _result_step(self, index: int, lam: float, ev: Evaluation, f_ext: np.ndarray, report: IncrementReport,
                     cut_backs: int) -> ResultStep:
        mesh = self.mesh
        reaction = np.zeros(mesh.n_dof)
        # zero along every free direction; across a tie the supports also carry the tie forces of the nodes that follow theirs
        reaction[self.fixed] = self.reduction.support_force(self.residual(ev, f_ext, self.share(lam)))
        reaction = self._global(reaction)
        peeq = to_nodes(mesh, ev.state.peeq)
        if CLIP_NEGATIVE_NODAL_PEEQ:
            peeq = np.maximum(peeq, 0.0)
        stress, limit = to_nodes(mesh, ev.stress_ip), None
        if self.model in PLASTIC_MODELS:  # the fit to the nodes overshoots where the stress stops at yield
            laws = {body: m for body, m in self._materials.items() if has_yield_data(m)}
            stress, limit = limit_to_yield(mesh, stress, laws, ev.state.peeq, ev.stress_ip)
        contact = None if self.contact is None else self._global(self.u)
        return ResultStep(
            index=index, kind="increment", value=float(lam), label=f"{self.quantity} {lam:.6g}",
            node_fields={
                "displacement": self._global(self.u).reshape(-1, 3),
                "stress": stress,
                "strain": to_nodes(mesh, ev.strain_ip),
                "plastic_strain": peeq,
                "reaction_force": reaction.reshape(-1, 3),
                **({} if contact is None else self.contact.fields(contact, **self._kept())),
            },
            elem_fields={"stress_ip": ev.stress_ip, "strain_ip": ev.strain_ip, "plastic_strain_ip": ev.state.peeq.copy()},
            meta={
                "converged": True,
                "increment": int(report.index),
                "increment_size": float(report.increment),
                "iterations": int(report.iterations),
                "iteration_limit": int(self.controls.max_iterations),
                "cut_backs": int(cut_backs),  # failed attempts between the previous accepted increment and this one
                "residual": float(report.residuals[-1]),
                "yielding_points": int(report.yielding_points),
                "plastic_points": int(report.plastic_points),
                "line_search_steps": int(report.line_search_steps),
                "stiffness_sign": int(report.stiffness_sign),
                "negative_pivots": report.negative_pivots,
                "model": self.model,
                **({} if limit is None else {"yield_limit": limit.record()}),
                **({} if contact is None else {"contacts": self.contact.report(contact, **self._kept())}),
                **({} if contact is None else self._sliding_share(contact, ev, f_ext, self.share(lam))),
                **({} if report.arc_length is None else {"arc_length": float(report.arc_length),
                                                         "stiffness_parameter": report.stiffness_parameter}),
            },
        )

    def _summary(self, reports: list[IncrementReport], cuts: int, wall: float) -> dict[str, Any]:
        good = [r for r in reports if r.converged]
        return {
            "model": self.model,
            "plasticity": self.model in PLASTIC_MODELS,
            "increments": len(good),
            "cuts": cuts,
            "load_factor": float(good[-1].load_factor) if good else self.start_load_factor,
            "start_load_factor": self.start_load_factor,  # above 0: a stopped run that was continued
            "max_iterations": int(self.controls.max_iterations),
            "increments_at_iteration_limit": [r.index for r in good if r.iterations >= self.controls.max_iterations],
            "iterations": int(sum(r.iterations for r in reports)),
            "n_dof": int(self.mesh.n_dof),
            "n_free": int(self.reduction.n_unknowns),  # the unknowns of the linear solve
            "n_elements": int(self.mesh.n_tets),
            "integration_points": int(self.kernel.n_ip),
            "threads": int(self.kernel.threads),
            "element_device": getattr(self.kernel, "device_name", "cpu"),
            "element_device_note": self.element_note,
            **({"tangents_through_host": int(self.through_host)} if self.through_host else {}),  # the card had no room for them
            "max_peeq": float(self.state.peeq.max()) if self.state.peeq.size else 0.0,
            "plastic_points": int(np.count_nonzero(self.state.peeq > 0.0)),
            "linear_solver": str(getattr(self.linear_solve, "info", {}).get("backend", getattr(self.linear_solve, "__name__", "custom"))),
            "linear_solves": _plain_stats(getattr(self.linear_solve, "stats", None)),
            "oblique_nodes": 0 if self.frame is None else int(self.frame.nodes.size),
            "follower_loads": len(self.followers),
            "load_stiffness": [str(mode) for mode in (getattr(f, "stiffness", "custom") for f in self.followers) if mode is not None],
            "load_stiffness_asymmetry": [getattr(f, "asymmetry", None) for f in self.followers],
            "thermal_strain": self.heated,
            "symmetric_tangent": bool(self.symmetric),
            "load_stiffness_outside_the_matrix": sum(hasattr(f, "low_rank") for f in self.followers),
            "wall_time": float(wall),
            "timings": {k: float(v) for k, v in self.timings.items()},
            "arc_length": bool(self.controls.arc_length),
            **self.reduction.summary(self.moved_masters),  # with a tie: the key "tie", which says that the tangent was put together on the host
            **self.path,
            **({} if self.link is None else {"contact": self.link.summary(self._global(self.u), **self._kept())}),
            **({} if self.history is None else {"load_history": True, "tangent_refreshes": int(self.refreshes)}),
        }

    def limit_load_suspected(self, reports: list[IncrementReport]) -> bool:
        """Whether a stopped load-controlled run looks like a limit load: the last attempts met a tangent that is not positive."""
        tail: list[IncrementReport] = []
        for r in reversed(reports):
            if r.converged and tail:
                tail.append(r)  # the last converged increment counts too
                break
            tail.append(r)
        return any(r.stiffness_sign < 0 or (r.negative_pivots or 0) > 0 or "singular" in r.reason for r in tail)

    def _keep_last(self, steps: list[ResultStep], reports: list[IncrementReport]) -> float:
        """Make sure that the steps end with the last converged increment, and give its load factor."""
        good = [r for r in reports if r.converged]
        last = good[-1].load_factor if good else self.start_load_factor
        if good and (not steps or steps[-1].meta.get("increment") != good[-1].index):
            # ``output_every`` skipped the last converged increment: it is the state the run stopped in, so it is kept
            at = max(k for k, r in enumerate(reports) if r.converged)
            steps.append(self._result_step(len(steps), last, self.reference, self.f_ext(last), good[-1], _cut_backs_before(reports, at)))
        return last

    def _stopped(self, err: ConvergenceError, steps: list[ResultStep], reports: list[IncrementReport]) -> ConvergenceError:
        """An error that ends the run by name, with the converged increments in it as ``partial``."""
        last = self._keep_last(steps, reports)
        good = sum(r.converged for r in reports)
        err.message = f"{err.message} (at {self.quantity} {reports[-1].load_factor:.6g}; the last converged one is {last:.6g})"
        err.args = (err.message,)
        err.details = {**err.details, "last_load_factor": last, "load_factor": float(reports[-1].load_factor), "model": self.model,
                       "reports": [r.to_dict() for r in reports]}
        return self._with_partial(err, steps, reports, last, len(reports) - good)

    def _with_partial(self, err: ConvergenceError, steps: list[ResultStep], reports: list[IncrementReport], last: float, cuts: int,
                      next_increment: float | None = None) -> ConvergenceError:
        err.reports = reports
        err.partial = NonlinearResult(steps=steps, reports=reports, state=self._state(last, next_increment), model=self.model,
                                      converged=False, summary=self._summary(reports, cuts, 0.0))
        return err

    def _contact_lost(self, motions: tuple[str, ...], steps: list[ResultStep], reports: list[IncrementReport]) -> ConvergenceError:
        """The end of a run that lost a body which contact alone holds."""
        from fea.nonlinear.contact import LOST

        return self._stopped(ConvergenceError(
            f"contact was lost: no equilibrium was found, and at the last iterate nothing held {'; '.join(motions)}, which the supports leave free",
            code=LOST,
            hint="reduce the load that opens the contact, or add a support that holds the body named",
            details={"free_motions": list(motions), "attempt": reports[-1].reason}), steps, reports)

    def _judged_details(self, judged: StopJudgement) -> dict[str, Any]:
        return {"sliding_share": judged.sliding_share, "sliding_share_residual": float(self.nearest[0]),
                "unbalanced_with_friction": judged.rest, "unbalanced_with_any_friction": judged.rest_any_friction,
                **({"open_contacts_in_the_way": list(judged.in_the_way)} if judged.in_the_way else {})}

    def _contact_slides(self, judged: StopJudgement, steps: list[ResultStep], reports: list[IncrementReport]) -> ConvergenceError:
        """The end of a run whose loads need more friction than there is."""
        from fea.nonlinear.contact import SLIDES

        share = ("" if judged.sliding_share is None else
                 f"; with the pressures of the best iterate the loads use {judged.sliding_share:.4g} of what friction can hold")
        return self._stopped(ConvergenceError(
            f"a body slides away: the loads need more friction than the contacts have, and only friction holds {'; '.join(judged.motions)}{share}",
            code=SLIDES,
            hint="add a support along the direction named, raise the load that presses the faces together, or drive the body by a prescribed movement "
                 "instead of a force",
            details={"free_motions": list(judged.motions), "attempt": reports[-1].reason, **self._judged_details(judged)}), steps, reports)

    def _give_up(self, message: str, steps: list[ResultStep], reports: list[IncrementReport], *,
                 next_increment: float | None = None, judged: StopJudgement | None = None) -> ConvergenceError:
        good = [r for r in reports if r.converged]
        last = self._keep_last(steps, reports)
        details = {"last_load_factor": last, "model": self.model, "reports": [r.to_dict() for r in reports]}
        if judged is not None:
            details.update(self._judged_details(judged))
            if judged.tips:
                details["free_motions"] = list(judged.motions)
                message += (f"; no pressures at the contact points could balance the loads, whatever the friction: they tip a body over or lift it "
                            f"({'; '.join(judged.motions)})")
            elif judged.in_the_way:
                details["free_motions"] = list(judged.motions)
                message += (f"; with the pressures of the best iterate the loads use {judged.sliding_share:.4g} of what friction can hold, and only friction holds "
                            f"{'; '.join(judged.motions)} until contact(s) {', '.join(map(str, judged.in_the_way))}, open now, are met")
        if self.controls.arc_length:
            hint = (f"the last converged load factor was {last:.6g}. The arc-length continuation was on: a smaller first arc "
                    "(arc_length_initial), more increments, or a path that never reaches the full load (end the trace "
                    "with arc_increments or arc_stop_displacement) are the usual causes; see details['reports']")
        else:
            suspected = self.limit_load_suspected(reports)
            details.update({"limit_load_suspected": suspected, "arc_length_offered": self.history is None and self.contact is None})
            offer = ("The tangent stiffness lost its positive sign in the last attempts, which is what a limit load "
                     "(snap-through, buckling, plastic collapse) looks like under load control. " if suspected else
                     "A limit load, a missing support or an increment that is too large are the usual causes. ")
            hint = f"the last converged {self.quantity} was {last:.6g}. {offer}"
            if self.history is None and self.contact is not None:
                hint += ("Arc-length continuation cannot follow a path with contact. A smaller first increment helps contacts to close; where the "
                         "load passes a limit, drive the part by a prescribed displacement instead of a force, which has an equilibrium beyond it; "
                         "see details['reports'] for the residual history")
            elif self.history is None:
                hint += ("Arc-length continuation follows the path "
                         "through a limit load: set the study's nonlinear.arc_length to true (older key nl_arc_length, in code NewtonControls.arc_length); "
                         "see details['reports'] for the residual history")
            else:
                early = [] if good or self.start_load_factor > 0.0 else self.loads_at_start()
                details["loads_at_start"] = early
                if early:
                    hint += (f"{', '.join(early)}: the loads named do not start at zero at time 0, and a smaller first increment does not "
                             "make that share smaller; let them rise over a short time. ")
                hint += ("A load history cannot be followed past a limit load: lower the loads, or trace the limit load in another run with "
                         "one proportional load; see details['reports'] for the residual history")
            if judged is not None:
                hint += (". With friction the order of the loads matters: press the faces together first and push after that, "
                         "in two parts of a load history or two runs")
            if good:  # without a converged increment there is no new state to go on from
                hint += (". A run that only ran out of increments can go on from its last converged state instead of starting "
                         "again: a study names the folder of the stored result of this run in "
                         f"solver.extra['{RESTART_OPTION}'] (in code solve_nonlinear with initial_state and resume)")
        err = ConvergenceError(f"nonlinear solve did not converge: {message}", hint=hint, details=details)
        return self._with_partial(err, steps, reports, last, len(reports) - len(good), next_increment)


def _cut_backs_before(reports: list[IncrementReport], at: int) -> int:
    """Failed attempts between the converged increment at position ``at`` of the reports and the one before it."""
    failed = 0
    for earlier in reversed(reports[:at]):
        if earlier.converged:
            break
        failed += 1
    return failed


def _plain_stats(stats: Any) -> dict[str, Any] | None:
    """A copy of a linear solver's running totals that later solves do not change."""
    if not isinstance(stats, dict):
        return None
    return {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in stats.items()}


def solve_nonlinear(
    mesh: Mesh,
    materials: Mapping[int, Material],
    *,
    f_ext,
    fixed_dofs=None,
    fixed_values=None,
    model: str = AUTO,
    options: NonlinearOptions | None = None,
    linear_solve: LinearSolve | None = None,
    progress: Callable[[float, str], None] | None = None,
    cancel: Callable[[], Any] | None = None,
    controls: NewtonControls | None = None,
    initial_state: NonlinearState | None = None,
    constraints: Any = None,
    follower: Any = None,
    thermal_strain=None,
    resume: bool = False,
    history: LoadHistory | None = None,
    contact: ContactSet | None = None,
) -> NonlinearResult:
    """Solve a nonlinear static problem on a TET10 mesh by Newton-Raphson with load incrementation.

    ``f_ext`` (n_dof,) and ``fixed_values`` (one per entry of ``fixed_dofs``) are arrays scaled by the
    load factor, or functions of the load factor in 0..1. ``model`` is one of ``fea.nonlinear.MODELS``
    or ``"auto"`` (chosen from ``options`` and the materials). ``linear_solve(A, b)`` returns ``x``; the
    default is one ``SessionSolve`` kept open for the run and closed at its end.
    ``progress(fraction, message)`` is called after each increment; ``cancel()`` returning true (or
    raising ``JobCancelled``) stops the run. Raises ``ConvergenceError`` with the history when it gives up.

    ``constraints`` (a ``fea.fem.constraints.Constraints``) replaces ``fixed_dofs`` and ``fixed_values``:
    its prescribed displacements ``u0`` are scaled by the load factor. ``follower`` is one follower load or
    a list of them (``fea.nonlinear.follower.FollowerPressure``, ``fea.nonlinear.moment.FaceMoment``).
    ``thermal_strain`` is the linear thermal expansion ``alpha dT`` at load factor 1 of every element (n_tets,) or
    of every integration point (n_tets, n_ip).

    ``history`` (``fea.nonlinear.history.LoadHistory``) makes the load factor the fraction of an event: it has one factor for every
    follower load, the thermal strain (``thermal_strain`` is then left out) and the prescribed displacements of ``constraints``
    as functions of that fraction. ``f_ext`` is a function of the same fraction, and an array still grows with it, as do the
    prescribed displacements without ``history.held``. Not with arc-length control (``NotSupportedError``). Continue a run only with the
    history it was started with: the state does not say which one that was.

    ``contact`` (``fea.nonlinear.contact.ContactSet``) are the contacts between separate meshes, planned for the kind of
    deformation of the model. ``constraints`` must then be built without them (``ContactSet.free_motions`` says how). A model that is
    loose even with every point closed is refused before the run (``contact_free_motion``). A run that loses a body which contact alone holds
    (``contact_lost``), slides too far (``contact_slid_too_far``) or closes a gap from the end of its reach (``contact_reach_too_small``)
    ends in a ``ConvergenceError`` of that code with its ``partial`` result. The steps have the node fields ``contact_pressure`` and
    ``contact_opening`` and the rows of ``ContactSet.report`` in ``meta["contacts"]``. No arc length (``contact_arc_length``).
    With friction the answer depends on the order of the loads. The steps then have ``contact_shear`` and ``contact_slip`` too, and
    ``meta["sliding_share"]`` where friction alone holds a body: the share of the friction limit in use (``meta["sliding_share_beside_open"]``: with
    the points left out that are open there). A run whose loads need more friction
    than there is ends in ``contact_slides``. ``initial_state`` must carry ``contact_elastic`` unless its displacement is zero
    (``contact_state_missing``), with ``resume`` or without.

    ``initial_state`` is a converged state to start from (``NonlinearResult.state``, also of the ``partial`` result
    that a ``ConvergenceError`` carries). Without ``resume`` the load factor runs from 0 to 1 again, so the loads
    given here are a new load history on top of that state. With ``resume`` the run goes on with the same loads from
    the load factor of the state to 1. Its first increment is ``options.initial_increment``, or the increment that a run
    which ran out of increments would have tried next when that is smaller. The reports and steps are then those of the continuation alone, and
    ``max_increments`` counts its increments alone. Load control only: a run under arc-length control cannot be
    continued (``NotSupportedError``).
    """
    options = options if options is not None else NonlinearOptions()
    controls = controls if controls is not None else NewtonControls()
    if not (0.0 < options.min_increment <= options.initial_increment and options.max_increment > 0.0):
        raise InputError("increments must satisfy 0 < min_increment <= initial_increment and max_increment > 0")
    if controls.element_device not in ELEMENT_DEVICES:
        raise InputError(f"unknown element_device '{controls.element_device}'", hint=f"choices: {', '.join(ELEMENT_DEVICES)}")
    if resume and initial_state is None:
        raise InputError("resume continues a stopped run and needs its state", hint="give initial_state, the state of the stopped run")
    if resume and controls.arc_length:
        raise NotSupportedError(
            "a stopped run cannot be continued under arc-length control: the arc-length method starts its path at load factor 0",
            code=RESUME_ARC_LENGTH, hint="continue under load control (arc_length off), or follow the path again from the start")
    if contact is not None and controls.arc_length:
        from fea.nonlinear.contact import arc_length_refusal

        raise arc_length_refusal()
    solver = _Solver(mesh, materials, f_ext, fixed_dofs, fixed_values, model, options, linear_solve, controls, initial_state,
                     constraints=constraints, follower=follower, thermal_strain=thermal_strain, resume=resume, history=history, contact=contact)
    try:
        return solver.run(progress, cancel)
    finally:
        solver.close()


def tangent_and_force(
    mesh: Mesh,
    materials: Mapping[int, Material],
    u: np.ndarray,
    *,
    model: str,
    state: NonlinearState | None = None,
    pattern: TangentPattern | None = None,
    rule_points: int = 4,
    threads: int | None = None,
    thermal_strain=None,
):
    """Tangent stiffness (CSR, n_dof x n_dof) and internal force (n_dof,) at displacement ``u`` (n_nodes, 3) or (n_dof,).

    ``thermal_strain`` (n_tets,) is the linear thermal expansion ``alpha dT`` of every element, or ``None``.
    """
    kernel = ElementKernel(mesh, materials, model, rule_points=rule_points, threads=threads)
    ip = kernel.new_state() if state is None else IntegrationState(np.asarray(state.plastic_strain), np.asarray(state.peeq))
    pattern = pattern if pattern is not None else TangentPattern(mesh.tets, mesh.n_nodes)
    ev = kernel.evaluate(np.asarray(u, dtype=np.float64).reshape(-1), ip, pattern=pattern, thermal=thermal_strain)
    kernel.close()
    if not ev.ok:
        raise InputError("the displacement inverts an element (det F <= 0)")
    return pattern.to_csr(ev.blocks), ev.f_int
