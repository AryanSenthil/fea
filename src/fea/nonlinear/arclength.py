"""Arc-length continuation: follow an equilibrium path through limit loads, snap-through and buckling.

Under load control the load factor is given and Newton's method fails where the tangent becomes singular
(a limit load). Here the load factor ``lam`` is an unknown too, and one more equation fixes the length of
the increment instead: ``||du||^2 = dl^2`` over the displacement increment of all nodes (free degrees of
freedom and prescribed displacements, which move with the load factor). The load factor may then fall,
pass through zero and rise again.

The method is Crisfield's cylindrical arc-length method, chosen over the Riks-Wempner normal plane:

* the increment length is kept exactly in every iteration, so the step is a geometric length of the path
  that the iteration count can steer; the linearised normal plane can miss the path at a sharp turn and
  its step length drifts;
* the cylindrical form (no load term in the constraint) needs no scaling between forces and lengths; with
  solids the displacement term dominates a spherical constraint anyway;
* the tangent stays the symmetric sparse matrix of load control. The bordered system is solved with two
  right-hand sides on one factorisation (``K d1 = -r`` and ``K d2 = q``, ``q`` the load of a unit load
  factor), so every linear solver of the run works unchanged, and its count of negative pivots marks
  limit and bifurcation points;
* the direction of the predictor follows the previous increment, not the sign of the determinant, so that
  a bifurcation point on the path does not turn the run around.

``q = -dr/dlam`` holds the dead load, the follower load on the current shape, the prescribed displacements
(``-K_fc u_c``) and the thermal strain (a forward difference of the internal force). Loads must be
proportional to the load factor; a load history (``fea.nonlinear.history``) is refused. Of the two roots of the constraint the one closer to the increment so far
is taken; no real root, an inverted element or no convergence cut the arc (``cut_factor``). A tangent that is
exactly singular (a mechanism, as on the plateau of a perfectly plastic bar) is solved with a tiny diagonal
shift (``SINGULAR_SHIFT``); the summary counts those solves in ``shifted_solves``.

The run ends when the path first reaches the full load on a rising branch (that increment is load
controlled, so it ends on load factor 1 exactly), after ``arc_increments`` increments, or when the largest
displacement reaches ``arc_stop_displacement``. The summary holds the load factor of every increment
(``load_factor_history``) and what the path showed (``critical_points``):

* limit points, where the load factor turns. The value is the extreme of the cubic through the two increments
  around the point that matches their load factors and slopes ``dlam/ds``, which the predictors give (a parabola
  through three increments when a slope is missing). ``limit_load_factor`` is the first maximum;
* a plateau, where the load factor stops growing without a maximum, as in plastic collapse: its last load
  factor is the limit load;
* bifurcation points: increments where the number of negative pivots grew without a limit point. There the
  buckling mode is found by inverse iteration on the tangent, and the load factor of the bifurcation is
  estimated where the mode's stiffness (its Rayleigh quotient with the tangents of the two increments around
  it) passes zero. With ``arc_branch = "switch"`` the run leaves the path along that mode, which is how a
  perfect column buckles; with ``"report"`` (the default) it stays on the path it was on, which is unstable
  from there.

A bifurcation is seen through the count of negative pivots only. Where the linear solver gives none (the stiffness
of a moment load is added outside the matrix, an unsymmetric tangent on a solver that then has no count, a solver
without one), nothing is looked for: the increments are listed in ``bifurcations_not_checked`` and a path note says
so and why. Limit points and the plateau need no count.

The state a trace ends in gets no further increment, so its tangent is factorised once more at the end of the run, for
this check alone: a trace that ends just past a buckling point reports it.

Across a tie between separate meshes (``fea.nonlinear.reduction``) the unknowns are the kept degrees of freedom ``q``
and the free ones are ``Tc q``. Every vector here stays on the free degrees of freedom: the driver's solves take a force
there and return the move ``Tc dq``, so the predictor, both corrector directions and the buckling mode are moves that
the tie allows, and the arc is still the length of the displacement increment of all nodes. What is measured on the
unknowns: the out-of-balance force (``Tc^T r``; the residual at a node that follows is the force of the tie, not an
imbalance), the size of the load in the stiffness parameter (``Tc^T q``), and the count of negative pivots, which is
that of the reduced tangent ``Tc^T K Tc``. The inverse iteration for the buckling mode then repeats
``(Tc^T K Tc) y_new = Tc^T Tc y``: it finds the softest move that the tie allows, with its length taken over all
free degrees of freedom, and the stiffness of that mode is ``mode^T K mode`` with the free-free tangent. Nodes that
follow a face with a prescribed displacement would move with the load factor by themselves; that case is refused by
name (``TIE_MOVED_MASTER``), as is a starting state that does not meet the tie (``TIE_STATE_OFF``).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fea.core.errors import ConvergenceError, InputError, JobCancelled, NotSupportedError, SolverError
from fea.core.results import ResultStep
from fea.nonlinear.driver import (
    _LOAD_EPS,
    ARC_BRANCH_SWITCH,
    ARC_BRANCHES,
    IncrementReport,
    NonlinearResult,
    _cancelled,
)
from fea.nonlinear.kernels import Evaluation

log = logging.getLogger(__name__)

#: Name of the method, as the summary reports it.
METHOD = "crisfield_cylindrical"
#: Loads count as proportional to the load factor when ``f(0)`` and ``f(0.5) - f(1)/2`` are this small against ``f(1)``.
PROPORTIONAL_TOL = 1.0e-10
#: Code of the refusal of loads that do not grow with one load factor, a load history among them.
NEEDS_PROPORTIONAL_LOAD = "arc_length_needs_proportional_load"
#: Step of the load factor for the forward difference that gives the thermal part of the load tangent.
THERMAL_DIFFERENCE_STEP = 1.0e-6
#: A change of the load factor between increments below this (against the largest load factor so far) is no turn.
LIMIT_POINT_TOL = 1.0e-9
#: A run is on a plateau (plastic collapse) when it ends with a stiffness parameter between zero and
#: ``PLATEAU_STIFFNESS`` and its last increment raised the load factor by less than ``PLATEAU_GROWTH`` of its value:
#: the load factor there is reported as the limit load.
PLATEAU_STIFFNESS = 1.0e-3
PLATEAU_GROWTH = 1.0e-3
#: A tangent that the linear solver finds singular (a mechanism: every point of a perfectly plastic bar yields at
#: once) is solved again with this times its largest diagonal entry added to the diagonal. The shift changes the
#: search direction, not the equilibrium that the iteration converges to: the residual is evaluated without it.
SINGULAR_SHIFT = 1.0e-9
#: Inverse iterations on the tangent for the buckling mode at a bifurcation point.
MODE_ITERATIONS = 8
#: Branch switching: the arc is doubled this many times when the step along the mode does not converge.
SWITCH_TRIES = 3
SWITCH_GROWTH = 2.0
#: Code of the refusal of a tie whose following nodes move with the load factor by themselves (the face they follow has a
#: prescribed displacement): the arc-length constraint is written for increments that the tie allows as they are.
TIE_MOVED_MASTER = "tie_arc_length_moved_master"
#: Code of the refusal of a starting state whose following nodes are not where the tie puts them.
TIE_STATE_OFF = "tie_arc_length_state_off_tie"
#: A starting state meets a tie when no following node is farther from its place than this share of the largest displacement.
TIE_STATE_TOL = 1.0e-9


def moved_master_refusal() -> NotSupportedError:
    """The refusal of a tie with ``Reduction.moved_masters``: of a run here, and of ``fea.nonlinear.study.supported`` before it."""
    return NotSupportedError(
        "arc-length continuation across a tie whose following nodes move with the load factor by themselves is "
        "not built: the face they follow has a prescribed displacement", code=TIE_MOVED_MASTER,
        hint="run under load control (nonlinear.arc_length false), or hold the face that the tied nodes follow at "
             "zero displacement and load the model with forces")


def history_refusal() -> NotSupportedError:
    """The refusal of a load history: time does not turn back, and the load factor of an arc-length path does."""
    return NotSupportedError(
        "arc-length continuation cannot follow a load history: it finds the load factor itself, which may fall and rise again, "
        "and a history is given as a function of time", code=NEEDS_PROPORTIONAL_LOAD,
        hint="follow the history under load control, or trace the limit load with one proportional load")


@dataclass
class _Predictor:
    """The tangent solution at a converged state: displacement per unit load factor and what follows from it."""

    ut: np.ndarray  # K^-1 q on the free degrees of freedom
    norm: float  # length of the displacement of all nodes per unit load factor
    sign: float  # +1 or -1: direction of the load factor that continues the path
    stiffness: float  # stiffness parameter (1 at the start, 0 at a limit point)
    pivots: int | None  # negative pivots of the tangent at this state
    clock: dict[str, float] = field(default_factory=dict)  # seconds spent; moved into the first attempt


@dataclass
class _Outcome:
    """One attempted increment."""

    report: IncrementReport
    ev: Evaluation | None
    u: np.ndarray
    lam: float
    du: np.ndarray  # free part of the displacement increment


def _clock() -> dict[str, float]:
    return {"kernel": 0.0, "assembly": 0.0, "solve": 0.0}


def _cubic_extreme(lam0: float, lam1: float, slope0: float, slope1: float, length: float, maximum: bool) -> float | None:
    """Extreme inside an interval of the cubic with the end values ``lam`` and end slopes ``dlam/ds``; ``None`` without one."""
    m0, m1 = slope0 * length, slope1 * length
    roots = np.roots([6.0 * lam0 + 3.0 * m0 - 6.0 * lam1 + 3.0 * m1, -6.0 * lam0 - 4.0 * m0 + 6.0 * lam1 - 2.0 * m1, m0])
    values = []
    for t in roots:
        if abs(t.imag) < 1e-12 and 0.0 < t.real < 1.0:
            t = float(t.real)
            values.append((2 * t**3 - 3 * t**2 + 1) * lam0 + (t**3 - 2 * t**2 + t) * m0
                          + (-2 * t**3 + 3 * t**2) * lam1 + (t**3 - t**2) * m1)
    if not values:
        return None
    return float(max(values) if maximum else min(values))


class ArcLength:
    """Arc-length continuation on the state of one ``solve_nonlinear`` call (``driver._Solver``)."""

    def __init__(self, solver: Any):
        s = self.s = solver
        c = s.controls
        if s.history is not None:  # before anything is asked of it
            raise history_refusal()
        if not s.free.size:
            raise InputError("arc-length continuation needs at least one free degree of freedom")
        if s.reduction.moved_masters:
            raise moved_master_refusal()
        short = s.reduction.held_shift(s.u, 0.0)  # None without a tie
        if short is not None and float(np.abs(short).max(initial=0.0)) > TIE_STATE_TOL * float(np.abs(s.u).max(initial=0.0)):
            raise InputError(
                "arc-length continuation across a tie starts from a state that meets the tie, and in the initial_state "
                "the nodes that follow are not where the tie puts them", code=TIE_STATE_OFF,
                hint="start from no displacement, or from the state of a run with the same tie")
        if c.load_points:
            raise InputError("arc-length continuation cannot be combined with load_points",
                             hint="load_points are turning points of a load history; the arc-length method finds the load factor itself")
        if c.arc_branch not in ARC_BRANCHES:
            raise InputError(f"unknown arc_branch '{c.arc_branch}'", hint=f"choices: {', '.join(ARC_BRANCHES)}")
        for name in ("arc_length_initial", "arc_length_max", "arc_stop_displacement"):
            value = getattr(c, name)
            if value is not None and not (math.isfinite(value) and value > 0.0):
                raise InputError(f"{name} must be a positive length in metres, got {value!r}")
        if c.arc_increments is not None and c.arc_increments < 1:
            raise InputError(f"arc_increments must be at least 1, got {c.arc_increments!r}")
        self.load = self._proportional(s.f_ext, "the external force")
        self.uc = self._proportional(s.fixed_values, "the prescribed displacement")
        self.uc2 = float(self.uc @ self.uc)
        if s.fixed.size and np.any(s.u[s.fixed] != 0.0):
            raise InputError("arc-length continuation starts from zero prescribed displacements",
                             hint="the initial_state has moved supports; start from a state without them")
        self.compliance0: float | None = None
        self.points: list[dict[str, Any]] = [
            {"increment": 0, "load_factor": 0.0, "arc": 0.0, "negative_pivots": None, "stiffness_parameter": 1.0,
             "slope": None}]
        self.bifurcations: list[dict[str, Any]] = []
        #: Increments at whose end no bifurcation could be looked for, because the tangent there or the one before came
        #: without a count of negative pivots, and why each count was missing.
        self.unchecked: list[int] = []
        self.no_count: dict[int, str] = {}
        self.notes: list[str] = []
        self.mode: np.ndarray | None = None  # buckling mode at the last bifurcation found
        self.shifted = 0  # solves of a singular tangent that needed the diagonal shift

    @staticmethod
    def _proportional(history, what: str) -> np.ndarray:
        """The value at load factor 1 of a history that must be zero at 0 and linear in between."""
        full = np.array(history(1.0), dtype=np.float64)
        size = float(np.linalg.norm(full))
        off = max(float(np.linalg.norm(history(0.0))), float(np.linalg.norm(history(0.5) - 0.5 * full)))
        if off > PROPORTIONAL_TOL * size:
            raise InputError(f"arc-length continuation needs loads proportional to the load factor, and {what} is not",
                             code=NEEDS_PROPORTIONAL_LOAD,
                             hint="give arrays (scaled by the load factor) in place of functions of the load factor")
        return full

    # ------------------------------------------------------------------ pieces
    def solve(self, ev: Evaluation, rhs: np.ndarray, clock: dict[str, float]) -> np.ndarray:
        """The tangent solve; when the solver finds the tangent singular, once more with the diagonal shift."""
        try:
            return self.s.solve(ev, rhs, clock)
        except SolverError:
            x = self.s.solve(ev, rhs, clock, shift=SINGULAR_SHIFT)
            self.shifted += 1
            return x

    def tangent_load(self, u: np.ndarray, lam: float, ev: Evaluation, clock: dict[str, float]) -> np.ndarray:
        """``q = -dr/dlam`` on the free degrees of freedom: the load that one unit of load factor adds at this state."""
        s = self.s
        q = self.load[s.free].copy()
        if ev.f_follower is not None:
            q += ev.f_follower[s.free]
        if self.uc2 > 0.0:
            q -= s.fixed_coupling(ev, self.uc)
        if s.thermal is not None:
            shifted = s.evaluate(u, lam + THERMAL_DIFFERENCE_STEP, tangent=False, clock=clock)
            if not shifted.ok:
                raise SolverError("the thermal strain of a slightly larger load factor inverts an element", code="thermal_tangent")
            q -= (shifted.f_int - ev.f_int)[s.free] / THERMAL_DIFFERENCE_STEP
        return q

    def predict(self, lam: float, prev: tuple[np.ndarray, float] | None) -> _Predictor:
        """Solve for the tangent direction at the converged state and choose the way along it."""
        s = self.s
        clock = _clock()
        ref = s.reference
        q = self.tangent_load(s.u, lam, ref, clock)
        felt = s.reduction.restrict(q)  # the load as the unknowns feel it; ``q`` itself without a tie
        qq = float(felt @ felt)
        if not qq > 0.0:
            raise InputError("arc-length continuation needs a load: the load of a unit load factor is zero")
        ut = self.solve(ref, q, clock)
        info = s.solve_info()
        norm = math.sqrt(float(ut @ ut) + self.uc2)
        compliance = float(ut @ q) / qq
        if self.compliance0 is None:
            self.compliance0 = compliance
        stiffness = self.compliance0 / compliance if compliance != 0.0 else math.inf
        sign = 1.0
        if prev is not None and float(prev[0] @ ut) + prev[1] * self.uc2 < 0.0:
            sign = -1.0
        return _Predictor(ut, norm, sign, stiffness, info.get("negative_pivots"), clock)

    def correct(self, lam0: float, du: np.ndarray, dlam: float, dl: float, index: int, *, stiffness: float,
                pivots: int | None, clock: dict[str, float]) -> _Outcome:
        """Iterate from the predictor ``(du, dlam)`` of length ``dl`` to an equilibrium state on the same cylinder."""
        s = self.s
        c, free, fixed = s.controls, s.free, s.fixed
        t_start = time.perf_counter()
        lam = lam0 + dlam
        residuals: list[float] = []
        corrections: list[float] = []
        info: dict[str, Any] = {"negative_pivots": pivots}
        iterations, reason = 1, ""
        scale = max(s.peak_force, s.force_floor)
        ev: Evaluation | None = None
        delta = du

        def state() -> np.ndarray:
            u = s.u.copy()
            u[free] += du
            u[fixed] = lam * self.uc
            return u

        def outcome(converged: bool) -> _Outcome:
            yielding = int(ev.yielding.sum()) if converged else 0
            plastic = int(np.count_nonzero((ev.state if converged else s.state).peeq > 0.0))
            for key, value in clock.items():
                s.timings[key] += value
            report = IncrementReport(
                index=index, load_factor=float(lam), increment=float(lam - lam0), converged=converged, iterations=iterations,
                residuals=residuals, corrections=corrections, force_scale=scale, yielding_points=yielding, plastic_points=plastic,
                line_search_steps=0, stiffness_sign=1 if stiffness > 0.0 else (-1 if stiffness < 0.0 else 0),
                negative_pivots=info.get("negative_pivots"), wall_time=time.perf_counter() - t_start, timings=dict(clock),
                reason=reason, arc_length=float(dl), stiffness_parameter=float(stiffness) if math.isfinite(stiffness) else None,
            )
            return _Outcome(report, ev if converged else None, u, float(lam), du)

        u = state()
        while True:
            ev = s.evaluate(u, lam, tangent=True, clock=clock)
            if not ev.ok:
                reason = "an element inverted (det F <= 0) or a stress is not finite"
                return outcome(False)
            f_ext = lam * self.load
            r = s.residual(ev, f_ext, lam)[free]
            scale = s.force_scale(f_ext, ev, lam)
            rel = s.unbalanced(r) / scale  # on the unknowns: across a tie the residual of a node that follows is the tie force
            residuals.append(rel)
            if iterations >= 2:
                corrections.append(float(np.linalg.norm(delta)) / dl)
            small = iterations >= 2 and corrections[-1] <= c.correction_tolerance
            tolerance = max(c.residual_tolerance, s.force_floor / scale)
            if rel <= tolerance and (small or rel <= tolerance * c.linear_bypass):
                return outcome(True)
            if not np.isfinite(rel) or rel > c.divergence_factor * max(1.0, residuals[0]):
                reason = f"the residual diverged (relative residual {rel:.3e})"
            elif iterations >= c.max_iterations:
                reason = f"no convergence in {c.max_iterations} iterations (relative residual {rel:.3e})"
            if reason:
                s.release(ev)
                return outcome(False)
            try:
                q = self.tangent_load(u, lam, ev, clock)
                from_residual = self.solve(ev, -r, clock)
                info = s.solve_info()
                from_load = s.solve_again(ev, q, clock)
            except SolverError as exc:
                reason = f"the linear solve failed: {exc.message}"
                s.release(ev)
                return outcome(False)
            s.release(ev)
            iterations += 1
            # ||du + from_residual + x from_load||^2 + (dlam + x)^2 |uc|^2 = dl^2 for the change x of the load factor
            w = du + from_residual
            a = float(from_load @ from_load) + self.uc2
            b = 2.0 * (float(w @ from_load) + dlam * self.uc2)
            cc = float(w @ w) + dlam * dlam * self.uc2 - dl * dl
            disc = b * b - 4.0 * a * cc
            if disc < 0.0:
                reason = "the arc-length constraint has no real root: the arc is too long for the curvature of the path here"
                return outcome(False)
            half = -0.5 * (b + math.copysign(math.sqrt(disc), b))
            roots = {half / a} | ({cc / half} if half != 0.0 else set())
            best: tuple[float, float, np.ndarray] | None = None
            for x in roots:  # the root whose increment keeps the smaller angle to the increment so far
                trial = w + x * from_load
                along = float(du @ trial) + dlam * (dlam + x) * self.uc2
                if best is None or along > best[0]:
                    best = (along, x, trial)
            _, x, new = best
            delta = new - du
            du, dlam = new, dlam + x
            lam = lam0 + dlam
            u = state()

    # ------------------------------------------------------------------ bifurcation
    def buckling_mode(self, clock: dict[str, float]) -> np.ndarray | None:
        """Unit vector of the tangent's eigenvalue closest to zero at the converged state (inverse iteration).

        Called right after the predictor, whose factorisation of that tangent is reused. On the free degrees of
        freedom; across a tie every iterate after the first is a move the tie allows (``Tc y``), see the module text.
        """
        s = self.s
        x = np.random.default_rng(0).standard_normal(s.free.size)
        x /= np.linalg.norm(x)
        try:
            for _ in range(MODE_ITERATIONS):
                x = s.solve_again(s.reference, x, clock)
                x /= np.linalg.norm(x)
        except SolverError:
            return None
        return x if x[np.argmax(np.abs(x))] > 0.0 else -x

    def switch_branch(self, lam: float, dl: float, index: int, pred: _Predictor) -> _Outcome | None:
        """Leave the path along the buckling mode: a step of length ``dl`` on the mode, then the usual corrector."""
        mode = self.mode
        if mode is None:
            return None
        for _ in range(SWITCH_TRIES):
            out = self.correct(lam, dl * mode, 0.0, dl, index, stiffness=pred.stiffness, pivots=pred.pivots, clock=_clock())
            if out.report.converged:
                # the corrector may fall back onto the path it should leave: the increment must still be along the mode
                if abs(float(out.du @ mode)) >= 0.5 * float(np.linalg.norm(out.du)):
                    return out
                self.s.release(out.ev)
            dl *= SWITCH_GROWTH
        return None

    def why_no_count(self) -> str:
        """Why the tangent solve just made (the predictor's) came without a count of negative pivots."""
        s = self.s
        if s._update is not None:
            return ("the stiffness of a moment load is added outside the matrix that is factorised, so the pivots of the "
                    "factor are not those of the tangent")
        if not s.symmetric:
            return "the tangent is unsymmetric (the full load stiffness of a follower pressure) and its factor came without a count"
        return ("the linear solver gave no count of negative pivots (a solver that has none, or SuperLU after it moved "
                "pivots off the diagonal or above the size up to which it counts)")

    def check_bifurcation(self, pred: _Predictor, lam: float) -> bool:
        """Record a bifurcation when the tangent at this state has more negative pivots and no limit point explains it.

        Without a count for this state or for the one before, nothing can be said: the increment goes into
        ``unchecked``, which the summary and a note of the run report.
        """
        s, pts = self.s, self.points
        self.mode = None
        here = int(pts[-1]["increment"])
        if pred.pivots is None:
            self.no_count[here] = self.why_no_count()
        if len(pts) < 2:
            return False
        if pred.pivots is None or pts[-2]["negative_pivots"] is None:
            self.unchecked.append(here)
            return False
        before = pts[-2]
        if pred.pivots <= before["negative_pivots"]:
            return False
        s0, s1 = before["stiffness_parameter"], pred.stiffness
        if s0 is None or not math.isfinite(s1) or s0 * s1 <= 0.0:  # the load direction lost its stiffness: a limit point
            return False
        point = {"kind": "bifurcation", "increment": int(pts[-1]["increment"]),
                 "between": [float(before["load_factor"]), float(lam)], "estimate": None,
                 "negative_pivots": [int(before["negative_pivots"]), int(pred.pivots)], "switched": False}
        self.bifurcations.append(point)
        mode = self.buckling_mode(pred.clock)
        if mode is not None:
            # with the free-free tangent: across a tie the mode is ``Tc y``, so this is ``y^T (Tc^T K Tc) y``
            here = float(mode @ (s.k_ff.matrix(s.reference.blocks) @ mode))
            if here < 0.0:  # the mode found is the one that lost its stiffness
                self.mode = mode
                if s._spare is not None:  # the tangent of the increment before is still in the spare buffer
                    earlier = float(mode @ (s.k_ff.matrix(s._spare) @ mode))
                    if earlier > 0.0:
                        point["estimate"] = float(before["load_factor"] + (lam - before["load_factor"]) * earlier / (earlier - here))
        if self.mode is None:
            self.notes.append(f"the buckling mode of the bifurcation near load factor {lam:.6g} was not found by inverse "
                              "iteration (the increment went far past it); smaller increments locate it")
        return True

    def check_end(self, lam: float, prev: tuple[np.ndarray, float] | None) -> None:
        """Look for a bifurcation in the state the run ends in, which no predictor starts from.

        One more factorisation. Only the count of negative pivots of the last increment is taken over: its stiffness
        parameter and its slope stay as they are, so limit points and a plateau are judged as without this look.
        """
        if len(self.points) < 2:
            return
        here = int(self.points[-1]["increment"])
        try:
            pred = self.predict(lam, prev)
        except SolverError as exc:
            self.no_count[here] = f"the tangent of the state the run ended in could not be solved ({exc.message})"
            self.unchecked.append(here)
            return
        self.points[-1]["negative_pivots"] = pred.pivots
        if self.check_bifurcation(pred, lam) and self.s.controls.arc_branch == ARC_BRANCH_SWITCH:
            self.notes.append(f"the run ended at increment {here}, just past the bifurcation near load factor {lam:.6g}, so no "
                              "increment was left to switch to the buckled branch")
        for key, value in pred.clock.items():
            self.s.timings[key] += value

    # ------------------------------------------------------------------ the run
    def run(self, progress, cancel) -> NonlinearResult:
        s = self.s
        o, c = s.options, s.controls
        t_run = time.perf_counter()
        s.start()
        steps: list[ResultStep] = []
        reports: list[IncrementReport] = []
        lam, done, cuts = 0.0, 0, 0
        dl = c.arc_length_initial
        dl_min: float | None = None
        prev: tuple[np.ndarray, float] | None = None
        pred: _Predictor | None = None
        end = ""
        while not end:
            if _cancelled(cancel):
                raise JobCancelled("the nonlinear solve was cancelled")
            if done >= o.max_increments:
                self.check_end(lam, prev)
                raise self._give_up(f"the path was followed for {done} increments (max_increments) without reaching an end: "
                                    f"the load factor is {lam:.6g}", steps, reports)
            switching = False
            if pred is None:
                try:
                    pred = self.predict(lam, prev)
                except SolverError as exc:
                    if done:
                        self.no_count[done] = f"the tangent there could not be solved ({exc.message})"
                        self.unchecked.append(done)
                    raise self._give_up(f"the tangent at load factor {lam:.6g} could not be solved ({exc.message})",
                                        steps, reports) from exc
                self.points[-1].update(negative_pivots=pred.pivots, slope=pred.sign / pred.norm,
                                       stiffness_parameter=pred.stiffness if math.isfinite(pred.stiffness) else None)
                if dl is None:
                    dl = float(o.initial_increment) * pred.norm
                if dl_min is None:
                    dl_min = dl * float(o.min_increment) / float(o.initial_increment)
                switching = self.check_bifurcation(pred, lam) and c.arc_branch == ARC_BRANCH_SWITCH
            clock, pred.clock = pred.clock, _clock()
            step_dl = dl
            dlam = pred.sign * step_dl / pred.norm
            if abs(dlam) > o.max_increment:
                step_dl *= float(o.max_increment) / abs(dlam)
                dlam = pred.sign * float(o.max_increment)
            below = c.arc_full_load_stop and lam < 1.0 - _LOAD_EPS
            closing = below and lam + dlam >= 1.0 - _LOAD_EPS
            out: _Outcome | None = None
            if switching:
                out = self.switch_branch(lam, max(step_dl, self.points[-1]["arc"] - self.points[-2]["arc"]), done + 1, pred)
                if out is None:
                    self.notes.append(f"the buckled branch at load factor {lam:.6g} could not be reached along the "
                                      "buckling mode; the run stays on the path it was on")
                else:
                    self.bifurcations[-1]["switched"] = True
                    closing = False
                    step_dl = float(out.report.arc_length)
                    for key, value in clock.items():
                        s.timings[key] += value
                    clock = _clock()
            if out is None and not closing:
                out = self.correct(lam, dlam * pred.ut, dlam, step_dl, done + 1, stiffness=pred.stiffness,
                                   pivots=pred.pivots, clock=clock)
                clock = _clock()
            if out is not None and out.report.converged and below and out.lam > 1.0 + _LOAD_EPS:
                s.release(out.ev)  # it passed the full load: an increment that ends on it takes its place
                out.report.converged = False
                out.report.reason = "the increment passed the full load; an increment that ends on the full load replaced it"
                reports.append(out.report)
                cuts += 1
                out, closing = None, True
            if out is None:  # the last increment: load control, so that it ends on the full load exactly
                for key, value in clock.items():
                    s.timings[key] += value
                report, ev, u = s.attempt(1.0, 1.0 - lam, done + 1)
                du = (u - s.u)[s.free]
                report.arc_length = math.sqrt(float(du @ du) + (1.0 - lam) ** 2 * self.uc2)
                report.stiffness_parameter = pred.stiffness if math.isfinite(pred.stiffness) else None
                out = _Outcome(report, ev, u, 1.0, du)
            reports.append(out.report)
            if not out.report.converged:
                cuts += 1
                dl = step_dl * c.cut_factor
                log.info("arc-length increment at load factor %.6g failed (%s); arc cut to %.3g", lam, out.report.reason, dl)
                if dl < dl_min:
                    raise self._give_up(f"no convergence at load factor {lam:.6g}: the arc fell below its minimum "
                                        f"({out.report.reason})", steps, reports)
                continue
            done += 1
            if below and abs(out.lam - 1.0) <= _LOAD_EPS:
                end = "full_load"
            elif c.arc_increments is not None and done >= c.arc_increments:
                end = "increments"
            elif c.arc_stop_displacement is not None and float(
                    np.linalg.norm(out.u.reshape(-1, 3), axis=1).max()) >= c.arc_stop_displacement:
                end = "displacement"
            prev = (out.du, out.lam - lam)
            lam = out.lam
            s.accept(out.report, out.ev, out.u, lam, steps, reports, last=bool(end))
            self.points.append({"increment": done, "load_factor": float(lam), "negative_pivots": out.report.negative_pivots,
                                "arc": self.points[-1]["arc"] + float(out.report.arc_length),
                                "stiffness_parameter": out.report.stiffness_parameter, "slope": None})
            pred = None
            if not closing:
                if out.report.iterations <= c.grow_iterations:
                    dl = step_dl * c.growth_factor
                elif out.report.iterations > c.shrink_iterations:
                    dl = step_dl * c.shrink_factor
                else:
                    dl = step_dl
                if c.arc_length_max is not None:
                    dl = min(dl, c.arc_length_max)
            if progress is not None:
                progress(min(max(lam, 0.0), 1.0), f"increment {done}: load factor {lam:.4g}, {out.report.iterations} iterations")
        self.check_end(lam, prev)
        s.path = self.summary(end)
        marks = {p["increment"]: p["mark"] for p in s.path["load_factor_history"] if p["mark"]}
        for step in steps:
            step.meta["path_mark"] = marks.get(step.meta.get("increment"))
        return NonlinearResult(steps=steps, reports=reports, state=s._state(lam), model=s.model, converged=True,
                               summary=s._summary(reports, cuts, time.perf_counter() - t_run))

    def _give_up(self, message: str, steps: list[ResultStep], reports: list[IncrementReport]) -> ConvergenceError:
        self.s.path = self.summary("")
        return self.s._give_up(message, steps, reports)

    # ------------------------------------------------------------------ what the path showed
    def summary(self, end: str) -> dict[str, Any]:
        """Load factor of every converged increment, limit points and bifurcation points; ``end`` is why the run ended."""
        pts = self.points
        lams = [p["load_factor"] for p in pts]
        tol = LIMIT_POINT_TOL * max(1.0, max(abs(v) for v in lams))
        marks: dict[int, str] = {}
        critical: list[dict[str, Any]] = []
        # where the run left its path, the load factor turns without a limit point: at the switch and the increment after
        switched = {p["increment"] + k for p in self.bifurcations if p["switched"] for k in (0, 1)}
        for i in range(1, len(pts) - 1):
            before, after = lams[i] - lams[i - 1], lams[i + 1] - lams[i]
            if abs(before) <= tol or abs(after) <= tol or before * after > 0.0 or pts[i]["increment"] in switched:
                continue
            kind = "limit_maximum" if before > 0.0 else "limit_minimum"
            arcs = [pts[k]["arc"] for k in (i - 1, i, i + 1)]
            estimate = None
            for j in (i - 1, i):  # the interval whose end slopes point towards each other holds the extreme
                m0, m1 = pts[j]["slope"], pts[j + 1]["slope"]
                if m0 is not None and m1 is not None and m0 * m1 < 0.0:
                    estimate = _cubic_extreme(lams[j], lams[j + 1], m0, m1, pts[j + 1]["arc"] - pts[j]["arc"],
                                              kind == "limit_maximum")
            if estimate is None:
                estimate = lams[i]
                a, b, cc = np.polyfit(np.array(arcs) - arcs[1], lams[i - 1:i + 2], 2)
                if a != 0.0 and abs(b / (2.0 * a)) <= max(arcs[1] - arcs[0], arcs[2] - arcs[1]):
                    estimate = float(cc - b * b / (4.0 * a))
            marks[pts[i]["increment"]] = kind
            critical.append({"kind": kind, "increment": int(pts[i]["increment"]), "load_factor": float(lams[i]),
                             "estimate": estimate, "between": [float(lams[i - 1]), float(lams[i + 1])]})
        for point in self.bifurcations:
            marks[point["increment"]] = "bifurcation"
            critical.append(dict(point))
        last = pts[-1]
        if (not any(p["kind"] == "limit_maximum" for p in critical) and last["stiffness_parameter"] is not None
                and 0.0 < last["stiffness_parameter"] < PLATEAU_STIFFNESS and len(pts) > 1
                and abs(lams[-1] - lams[-2]) < PLATEAU_GROWTH * abs(lams[-1])):
            marks.setdefault(last["increment"], "plateau")  # the load no longer grows: collapse
            critical.append({"kind": "plateau", "increment": int(last["increment"]), "load_factor": float(lams[-1]),
                             "estimate": float(lams[-1]), "stiffness_parameter": float(last["stiffness_parameter"])})
        critical.sort(key=lambda p: p["increment"])
        history = [{"increment": int(p["increment"]), "load_factor": float(p["load_factor"]), "arc": float(p["arc"]),
                    "negative_pivots": p["negative_pivots"], "stiffness_parameter": p["stiffness_parameter"],
                    "mark": marks.get(p["increment"])} for p in pts]
        first_max = next((p for p in critical if p["kind"] in ("limit_maximum", "plateau")), None)
        first_fork = next((p for p in critical if p["kind"] == "bifurcation"), None)
        unchecked = sorted(set(self.unchecked))
        blind: list[str] = []
        if unchecked:
            reasons = list(dict.fromkeys(self.no_count[k] for k in sorted(self.no_count)))  # each once, in the order met
            where = (f"increment {unchecked[0]}" if len(unchecked) == 1
                     else f"{len(unchecked)} increments (from increment {unchecked[0]} to {unchecked[-1]})")
            blind.append(
                f"bifurcation (buckling) points were not looked for at {where}: {'; '.join(reasons)}. A buckling point "
                "there is passed without a report, and arc_branch 'switch' (nl_arc_branch in a study) has nothing to act "
                "on. Limit points are found all the same, from the turns of the load factor")
        return {
            "arc_method": METHOD,
            "path_end": end,  # "full_load", "increments", "displacement"; "" when the run stopped
            "full_load_reached": end == "full_load",
            "load_factor_history": history,
            "critical_points": critical,
            "limit_load_factor": None if first_max is None else float(first_max["estimate"]),
            "bifurcation_between": None if first_fork is None else list(first_fork["between"]),
            "bifurcation_load_factor": None if first_fork is None else first_fork["estimate"],
            # increments at which no bifurcation could be looked for (no count of negative pivots); empty: all were checked,
            # the last one too (``check_end``)
            "bifurcations_not_checked": unchecked,
            "shifted_solves": int(self.shifted),
            "path_notes": list(self.notes) + blind + ([
                f"the tangent was singular in {self.shifted} linear solve(s) (a mechanism, as on a perfectly plastic "
                f"plateau); those were solved with a diagonal shift of {SINGULAR_SHIFT:g} of the largest diagonal entry, "
                "which changes the search direction and not the equilibrium"] if self.shifted else []),
        }
