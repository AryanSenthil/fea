"""Shared parts of the in-house study runners: the run context, the linear solver of a run, device choices.

The runners themselves are in ``fea.studies.inhouse_structural`` (static, modal, buckling, thermal stress) and
``fea.studies.inhouse_thermal`` (steady and transient heat conduction). ``fea.studies.run.run_study`` calls them.

Every choice made here on the owner's behalf is a named constant or an option in ``SolverOptions.extra``, and
what ran is written into the run's provenance: nothing here lowers accuracy on its own.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError, JobCancelled, NotSupportedError, SolverError, ToolMissingError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import Check, ResultStep
from fea.core.study import StudySpec
from fea.fem.shape import integration_rule

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------
# Named defaults. Each is a suggestion the owner can change; ``SolverOptions.extra`` overrides it per study
# under the lower-case name (for example ``extra={"small_system_dofs": 0}``).
# ---------------------------------------------------------------------------------------------------

#: ``linear_solver=None``: systems up to this many unknowns are factored by SciPy SuperLU (float64, no worker
#: process to start); larger ones go through the dispatcher's own chain (cuDSS, CHOLMOD, MUMPS, SuperLU).
SMALL_SYSTEM_DOFS = 6_000
#: ``device="auto"`` and ``linear_solver=None``: the GPU solver is tried at and above this many unknowns.
GPU_SOLVE_MIN_DOFS = 50_000
#: ``device="auto"``: matrices are assembled on the GPU at and above this many elements when a card is present.
GPU_ASSEMBLY_MIN_ELEMENTS = 100_000
#: Compute the Zienkiewicz-Zhu ``stress_error`` field of structural results (about 40 s per million elements).
ERROR_ESTIMATE = True
#: Buckling: negative load factors (buckling under the reversed load) to look for, besides the positive ones.
BUCKLING_NEGATIVE_MODES = 0
#: ``cancel()`` is also polled inside long solves (eigen iterations, time steps), at most this often, in seconds.
CANCEL_POLL_SECONDS = 0.5
#: Heat balance: flows smaller than this many float64 round-offs of the conduction products ``|K| |T|`` are
#: round-off, not heat, and count as zero (a body at one uniform temperature has no heat flow to balance).
HEAT_ROUNDOFF_FACTOR = 1.0e3
#: Linear solvers that run on a GPU.
GPU_BACKENDS = frozenset({"cudss"})
#: Eigen solves (modal, buckling) need a factorization of float64 accuracy: a float32 factor is good as a
#: preconditioner only. A study that asks for "mixed" gets this precision for them; a precision the study names
#: ("double", "emulated") is used as given. "emulated" is cuDSS's emulated float64 (53-bit mantissa), for cards whose
#: native float64 is slow: measured through this runner it factors 2 to 3 times faster than "double" in 5 % more
#: memory, with the same frequencies and load factors (scratch/integ_studies/REPORT.md, round 2). It is a word for
#: the GPU solver only: a CPU solver factors in native float64 whatever is asked.
EIGEN_PRECISION = "emulated"
#: What is kept of a factorization's own statistics in the provenance (sizes and memory, where the backend says).
FACTOR_STATS_KEPT = ("nnz_factor", "fill_ratio", "ordering", "factorization", "memory_bytes", "peak_memory_bytes",
                     "device_memory_used_bytes", "worker_peak_rss_bytes", "perturbed_pivots")
#: Distinct notes of the linear solver kept per factored system; an eigen solve makes hundreds of solves, and
#: their notes differ only in the numbers. The rest are counted.
SOLVER_NOTES_KEPT = 3

#: Transient heat: equal time steps unless ``solver.extra["adaptive_time_step"]`` asks for steps that follow the solution.
ADAPTIVE_TIME_STEP = False
#: Transient heat with adaptive steps: error one step may add, as a fraction of the largest temperature change so far
#: (the same number as ``fea.fem.thermal.ADAPTIVE_TOLERANCE``; a test holds the two together).
TIME_STEP_TOLERANCE = 1e-3
#: Transient heat: the scheme the temperatures are integrated with in time, unless ``solver.extra["heat_time_scheme"]``
#: names another of ``fea.fem.thermal.TIME_SCHEMES`` (the same word as ``fea.fem.thermal.BACKWARD_EULER``; a test holds
#: the two together).
HEAT_TIME_SCHEME = "backward_euler"

#: Options read from ``SolverOptions.extra``, with their defaults. Unknown keys belong to other engines.
EXTRA_DEFAULTS: dict[str, Any] = {
    "small_system_dofs": SMALL_SYSTEM_DOFS,
    "gpu_solve_min_dofs": GPU_SOLVE_MIN_DOFS,
    "gpu_assembly_min_elements": GPU_ASSEMBLY_MIN_ELEMENTS,
    "error_estimate": ERROR_ESTIMATE,
    "buckling_negative_modes": BUCKLING_NEGATIVE_MODES,
    "adaptive_time_step": ADAPTIVE_TIME_STEP,
    "time_step_tolerance": TIME_STEP_TOLERANCE,
    "heat_time_scheme": HEAT_TIME_SCHEME,
}

#: The options that are sizes: whole numbers, zero or more.
SIZE_OPTIONS = ("small_system_dofs", "gpu_solve_min_dofs", "gpu_assembly_min_elements")


def option_problem(name: str, value: Any) -> str:
    """Why ``value`` cannot be used for the option ``name`` of ``EXTRA_DEFAULTS``; empty when it can."""
    if isinstance(EXTRA_DEFAULTS[name], bool):
        return "" if isinstance(value, bool) else f"solver.extra['{name}'] must be true or false, got {value!r}"
    if isinstance(EXTRA_DEFAULTS[name], str):  # a name; the part of the program that reads it knows which names are built
        return "" if isinstance(value, str) else f"solver.extra['{name}'] must be a name (text), got {value!r}"
    if isinstance(EXTRA_DEFAULTS[name], float):  # a fraction
        ok = not isinstance(value, bool) and isinstance(value, (int, float)) and 0.0 < value < 1.0
        return "" if ok else f"solver.extra['{name}'] must be a number between 0 and 1, got {value!r}"
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return f"solver.extra['{name}'] must be a whole number, zero or more, got {value!r}"
    return ""


def size_option_problems(extra: Mapping[str, Any]) -> list[str]:
    """What is wrong with the values given for ``SIZE_OPTIONS``, by the rule the run itself applies (``Run.option``).

    ``fea.studies.run.supported`` asks this, so that a bad value is refused before the run and not in it.
    """
    return [why for name in SIZE_OPTIONS if name in extra and (why := option_problem(name, extra[name]))]


#: Tetrahedron rule degree that gives the same points as a stiffness rule of this size (thermal strain loads
#: must be integrated at the stiffness points).
DEGREE_FOR_POINTS = {4: 2, 14: 4, 15: 5, 24: 6}
#: The integration preset that reproduces CalculiX's discrete problem.
CALCULIX_PRESET = "calculix"
#: Quadrature degree of the loads CalculiX integrates itself, used under the "calculix" preset: a pressure, a
#: film, radiation or a heat flux on a 6-node face (3 points) and a body force in a C3D10 (4 points). On flat
#: faces and straight elements every rule of this degree or better gives the same nodal values; on curved ones
#: a better rule gives the same total and another split between the nodes, so the two backends would solve
#: different problems (the measured sizes are in ``tests/studies/test_run_parity_ccx.py``). The other presets
#: keep the engines' own, better rules (None).
CALCULIX_LOAD_DEGREES = {"surface": 2, "body": 2}
ENGINE_LOAD_DEGREES: dict[str, int | None] = {"surface": None, "body": None}

# Stable names of the run-level checks (the first four are the names ``fea.studies.gates`` uses).
CHECK_SOLVER = "solver_residual"
CHECK_EQUILIBRIUM = "equilibrium"
CHECK_HEAT_BALANCE = "thermal_balance"
CHECK_EIGEN = "eigen_residual"
CHECK_RESTRAINT = "rigid_body_restraint"
CHECK_STRESS_FINITE = "stress_finite"
#: The code ``fea.fem.error`` raises with when a stress is NaN or infinite.
NON_FINITE_STRESS = "non_finite_stress"

ProgressFn = Callable[[float, str], None]


# ---------------------------------------------------------------------------------------------------
# The run context
# ---------------------------------------------------------------------------------------------------


@dataclass(eq=False)
class Run:
    """One in-house run: its inputs, the callbacks, and what it records for the provenance."""

    mesh: Mesh
    study: StudySpec
    materials: dict[int, Material]
    progress: ProgressFn | None = None
    cancel: Any = None  # a callable that returns true or raises JobCancelled, or a threading.Event
    temperature: Any = None  # thermal stress only: nodal temperatures (n_nodes,) or one number, K
    #: Nodal temperatures (K) of the stored results that ``temperature_result`` loads name, by result id.
    temperatures: Mapping[str, Any] | None = None
    timings: dict[str, float] = field(default_factory=dict)  # seconds per stage
    notes: list[str] = field(default_factory=list)
    cancelled: bool = False  # set when the run was stopped by its caller
    #: Process ids of the solver workers this run's factorizations ran in (a cancelled run ends these, no others).
    worker_pids: set[int] = field(default_factory=set)
    options_used: dict[str, Any] = field(default_factory=dict)  # every ``extra`` option read, with its value
    info: dict[str, Any] = field(default_factory=dict)  # further provenance fields
    _assembly_device: str | None = None  # "cpu" or "cuda:N", decided at the first matrix
    _gpu_pattern: Any = None
    _card: tuple[int | None, str] | None = None  # the CUDA card of this run, or why there is none
    _last_poll: float = 0.0

    def __post_init__(self) -> None:
        self.solver = self.study.solver
        self.rule = integration_rule(self.solver.integration)
        #: Quadrature degrees of surface and body loads: CalculiX's under its preset, else the engines' own.
        self.load_degrees = dict(CALCULIX_LOAD_DEGREES if self.solver.integration == CALCULIX_PRESET
                                 else ENGINE_LOAD_DEGREES)
        self.info["load_degrees"] = dict(self.load_degrees)  # into the provenance: None is the engine's own rule

    @cached_property
    def field_change(self) -> np.ndarray | None:
        """Nodal temperature change (K) of the study's temperature-field loads, or None when it has none."""
        from fea.fem.loads import temperature_change_field

        return temperature_change_field(self.mesh, self.study, stored=self.temperatures)

    def thermal_surface(self) -> dict[str, int]:
        """Keyword for the thermal assembly: the face rule of film, radiation and heat flux under this preset."""
        degree = self.load_degrees["surface"]
        return {} if degree is None else {"surface_degree": degree}

    # ------------------------------------------------------------------ options
    def option(self, name: str) -> Any:
        """An option from ``SolverOptions.extra`` or its named default; recorded in the provenance."""
        value = self.solver.extra.get(name, EXTRA_DEFAULTS[name])
        why = option_problem(name, value)
        if why:
            raise InputError(why, code="bad_option")
        self.options_used[name] = value
        return value

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    # ----------------------------------------------------------- progress, cancel
    def check_cancel(self) -> None:
        """Raise ``JobCancelled`` when the caller asked to stop."""
        cancel = self.cancel
        if cancel is None:
            return
        try:
            asked = cancel.is_set() if hasattr(cancel, "is_set") else cancel()
        except JobCancelled:
            self._stopped()
            raise
        if asked:
            self._stopped()
            raise JobCancelled("the run was cancelled", hint="nothing was returned; run the study again to get a result")

    def _stopped(self) -> None:
        """A cancelled run leaves no solver worker of its own: the idle ones end here, the ones still holding
        a factorization when that is freed (``StudySolver.close``). Workers of other runs are not touched."""
        self.cancelled = True
        close_workers(self.worker_pids)

    def poll_cancel(self) -> None:
        """``check_cancel`` at most every ``CANCEL_POLL_SECONDS``: for the inside of long solves."""
        now = time.perf_counter()
        if now - self._last_poll >= CANCEL_POLL_SECONDS:
            self._last_poll = now
            self.check_cancel()

    def stage(self, fraction: float, message: str) -> None:
        """Between two stages: stop if cancelled, then report progress."""
        self.check_cancel()
        log.debug("run %s: %.0f %% %s", self.study.name, 100.0 * fraction, message)
        if self.progress is not None:
            self.progress(float(fraction), message)

    @contextmanager
    def timed(self, name: str) -> Iterator[None]:
        """Add the time of the block to the stage ``name``."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name] = self.timings.get(name, 0.0) + time.perf_counter() - t0

    # ------------------------------------------------------------------ devices
    def gpu_card(self) -> tuple[int | None, str]:
        """The CUDA card this run computes on, or None and the reason there is none. Found once per run."""
        if self._card is None:
            self._card = find_gpu_card()
        return self._card

    def assembly_device(self) -> str:
        """Where matrices are assembled: ``"cpu"`` or ``"cuda:N"``. Decided once per run and recorded."""
        if self._assembly_device is None:
            self._assembly_device = _pick_assembly_device(self)
        return self._assembly_device

    @property
    def assembly_device_used(self) -> str:
        """Where the matrices of this run were assembled (``"cpu"`` when no assembly went through ``assemble``)."""
        return self._assembly_device or "cpu"

    def release_gpu(self) -> None:
        """Free what the assembly holds on the GPU (pattern and memory pool). Safe to call twice."""
        if self._gpu_pattern is not None:
            try:
                self._gpu_pattern.free()
            finally:
                self._gpu_pattern = None
        if self._assembly_device not in (None, "cpu"):
            from fea.fem.gpu import release_device_memory

            release_device_memory()


def gpu_allowed() -> bool:
    """False when GPU use is switched off for this process (``gpu_device`` is "none"). Loads no GPU library."""
    from fea.core import gpu

    allowed = getattr(gpu, "gpu_allowed", None)
    if allowed is not None:
        return bool(allowed())
    from fea.core.config import settings

    return settings().gpu_device is not None


def find_gpu_card() -> tuple[int | None, str]:
    """The CUDA card to compute on (the configured one, or the one used in its place), else None and why not."""
    if not gpu_allowed():
        from fea.nonlinear.linsolve import gpu_off_reason

        return None, gpu_off_reason()
    from fea.solvers.api import gpu_present

    if not gpu_present():
        return None, "no CUDA device is present"
    try:
        from fea.core.gpu import resolve_device

        return int(resolve_device()), ""
    except (ToolMissingError, ImportError) as exc:
        return None, f"the GPU libraries could not start ({exc})"


def eigen_precision(run: Run) -> str:
    """The factor precision of an eigen run: the study's own, unless that is "mixed"."""
    return EIGEN_PRECISION if run.solver.precision == "mixed" else run.solver.precision


def close_workers(pids: set[int]) -> int:
    """End the idle solver workers with these process ids, and no others; returns how many were ended.

    The dispatcher keeps one idle MUMPS or CHOLMOD worker per backend for the next factorization, whoever
    makes it. A cancelled run ends the ones it used itself; an idle worker left by another run stays. A worker
    that is lent to a factorization at this moment is not idle and is not touched.
    """
    import sys

    api = sys.modules.get("fea.solvers.api")  # not loaded: there are no workers
    if not pids or api is None:
        return 0
    try:
        return api.close_pooled_solvers(pids)  # out of the pool under its lock first, so no other run is given one
    except Exception as exc:  # stopping workers must never hide the error that is on its way out
        log.warning("closing the solver workers of a cancelled run failed: %s", exc)
        return 0


def solver_threads(threads: int | None) -> int:
    """Threads of a CPU solver: the study's, else ``OMP_NUM_THREADS`` (set per worker lane), else the machine's."""
    if threads:
        return int(threads)
    first = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if first.isdigit() and int(first) > 0:
        return int(first)
    from fea.core.config import settings

    return int(settings().cpu_threads)


def _pick_assembly_device(run: Run) -> str:
    want = run.solver.device
    threshold = run.option("gpu_assembly_min_elements")
    if want == "cpu" or (want == "auto" and run.mesh.n_tets < threshold):
        return "cpu"
    card, why = run.gpu_card()
    if card is None:
        run.note(f"{why}: matrices were assembled on the CPU" + (" (device 'gpu' was asked for)" if want == "gpu" else ""))
        return "cpu"
    return f"cuda:{card}"


def assemble(run: Run, kind: str, *, stress_ip: np.ndarray | None = None) -> sp.csr_matrix:
    """Stiffness, mass, geometric stiffness, conductivity or heat capacity of the run's mesh on the host, assembled
    on the run's device.

    The GPU and CPU assemblies give the same values to round-off, so the result does not depend on the device
    (the two heat matrices from the GPU also store the entries that are exactly zero). A GPU that is out of
    memory hands the matrix to the CPU, with a note.
    """
    mesh, materials, rule = run.mesh, run.materials, run.rule
    points = rule[kind]
    if run.assembly_device() != "cpu":
        try:
            return _assemble_gpu(run, kind, points, stress_ip)
        except (ToolMissingError, ImportError) as exc:
            run.note(f"GPU assembly is not available ({exc}): matrices were assembled on the CPU")
        except SolverError as exc:
            if exc.code not in ("gpu_out_of_memory", "matrix_too_large"):
                raise
            run.note(f"GPU assembly of the {kind} matrix was refused ({exc.message}): it was assembled on the CPU")
        run.release_gpu()
        run._assembly_device = "cpu"
    threads = run.solver.threads
    if kind == "stiffness":
        from fea.fem.assembly import assemble_stiffness

        return assemble_stiffness(mesh, materials, rule_points=points, threads=threads)
    if kind == "mass":
        from fea.fem.assembly import assemble_mass

        return assemble_mass(mesh, materials, rule_points=points, threads=threads)
    if kind in ("conductivity", "capacity"):
        from fea.fem import thermal

        build = thermal.assemble_conductivity if kind == "conductivity" else thermal.assemble_capacity
        return build(mesh, materials, rule_points=points)
    from fea.fem.geometric import assemble_geometric_stiffness

    return assemble_geometric_stiffness(mesh, stress_ip, rule_points=points)


def _assemble_gpu(run: Run, kind: str, points: int, stress_ip: np.ndarray | None) -> sp.csr_matrix:
    from fea.fem import gpu

    if run._gpu_pattern is None:
        run._gpu_pattern = gpu.GpuPattern.build(run.mesh)
    common = {"rule_points": points, "pattern": run._gpu_pattern, "out": "scipy", "dtype": "float64"}
    if kind == "stiffness":
        return gpu.assemble_stiffness(run.mesh, run.materials, **common)
    if kind == "mass":
        return gpu.assemble_mass(run.mesh, run.materials, **common)
    if kind == "conductivity":
        return gpu.assemble_conductivity(run.mesh, run.materials, **common)
    if kind == "capacity":
        return gpu.assemble_capacity(run.mesh, run.materials, **common)
    return gpu.assemble_geometric_stiffness(run.mesh, stress_ip, **common)


# ---------------------------------------------------------------------------------------------------
# The linear solver of a run
# ---------------------------------------------------------------------------------------------------


class StudyFactor:
    """A factored system behind ``fea.solvers.api``: the ``Factorization`` contract, with every solve checked.

    ``solve`` returns float64 answers that passed the dispatcher's acceptance test (relative residual or
    backward error), whatever precision the factor itself has, so ``exact`` is true.
    """

    exact = True

    def __init__(self, owner: StudySolver, system: Any, record: dict[str, Any]):
        self.owner = owner
        self.system = system
        self.record = record
        self.n = int(system.n)
        self.pattern: tuple[Any, ...] | None = None  # set by ``StudySolver.solve`` for a matrix that may come again

    @property
    def stats(self) -> dict[str, Any]:
        return {**self.system.stats, "backend": self.system.backend}

    def solve(self, b: np.ndarray) -> np.ndarray:
        self.owner.run.poll_cancel()
        result = self.system.solve(b)
        self.owner._record_solve(self.record, result)
        if not result.converged:
            raise SolverError(
                f"the linear solve missed its tolerance on every backend (relative residual {result.residual:.2e}, "
                f"backward error {result.backward_error})",
                code="linear_solve_not_converged",
                hint="check the supports and the mesh quality; solver.linear_solver names another solver",
                details={"backend": result.backend, "residual": result.residual, "notes": list(result.notes)},
            )
        return result.x

    def refactorize(self, A: sp.spmatrix) -> bool:
        """New values on the same sparsity pattern: keep the symbolic analysis when the system can.

        True when the factorization now stands for ``A``. False when the system has no ``refactorize``, when
        the pattern is another one, or when the system refused: the caller then factors ``A`` afresh.
        """
        again = getattr(self.system, "refactorize", None)
        if not callable(again) or not _same_pattern(self.pattern, A):
            return False
        self.owner.run.poll_cancel()
        t0 = time.perf_counter()
        counted = getattr(self.system, "factor_seconds", None)  # the dispatcher adds the new factorization to it
        try:
            out = again(A)
        except (NotSupportedError, NotImplementedError) as exc:  # this system keeps nothing to factor again with
            self.owner.run.note(f"linear solver: the factorization could not take new values ({exc}); factored afresh")
            return False
        except InputError as exc:
            if exc.code != "pattern_mismatch":  # the dispatcher's own word for "another pattern": factor afresh
                raise
            return False
        if out is not None and out is not self.system:
            self.system = out
        self.pattern = _pattern(A)
        record = self.record
        after = getattr(self.system, "factor_seconds", None)
        spent = float(after) - float(counted) if counted is not None and after is not None else time.perf_counter() - t0
        record["factor_seconds"] += max(spent, 0.0)
        record["refactorizations"] = int(record.get("refactorizations", 0)) + 1
        how = getattr(self.system, "last_refactorize", None)
        if isinstance(how, Mapping) and how.get("mode") == "analysis_reused":
            record["analysis_reused"] = int(record.get("analysis_reused", 0)) + 1
        self.owner._note_worker(self.system.stats)
        return True

    def free(self) -> None:
        self.system.free()
        if self in self.owner._live:
            self.owner._live.remove(self)


def _pattern(A: Any) -> tuple[Any, ...] | None:
    """What fixes the sparsity pattern of a CSR matrix (None for anything else)."""
    if not sp.issparse(A) or A.format != "csr":
        return None
    return A.shape, A.indptr, A.indices


def _same_pattern(pattern: tuple[Any, ...] | None, A: Any) -> bool:
    other = _pattern(A)
    if pattern is None or other is None or pattern[0] != other[0]:
        return False
    return (pattern[1] is other[1] or np.array_equal(pattern[1], other[1])) and (
        pattern[2] is other[2] or np.array_equal(pattern[2], other[2]))


class StudySolver:
    """The linear solver of one run, built from the study's solver options.

    It is a ``fea.solvers.base.LinearSolver`` (the eigen engine takes it as ``solver=``), factors through
    ``fea.solvers.api.factorize`` and keeps one record per factored system for the provenance. ``close()``
    frees every factorization still alive. Worker processes are the dispatcher's: it keeps one idle per backend
    between factorizations, so ``solve`` with a new matrix each time does not start a process each time.
    """

    def __init__(self, run: Run, *, near_nullspace: Callable[[], np.ndarray] | None = None,
                 precision: str | None = None):
        self.run = run
        self.name = "study"
        #: The study's precision, or the one an eigen run needs in its place (see ``eigen_precision``).
        self.precision = precision or run.solver.precision
        if self.precision != run.solver.precision:
            how = ", which is cuDSS's emulated float64 on the GPU" if self.precision == "emulated" else ""
            run.note(f"eigen solves use a float64 factorization (precision '{self.precision}'{how}); the study's "
                     f"precision '{run.solver.precision}' applies to static and thermal solves")
        self.records: list[dict[str, Any]] = []
        self._near_nullspace = near_nullspace
        self._live: list[StudyFactor] = []
        self._cached: StudyFactor | None = None
        self._cached_matrix: Any = None

    def _choice(self, n: int) -> tuple[str, str | int]:
        """Backend name and device ("cpu", "gpu", "auto" or a CUDA card number) for a system of ``n`` unknowns."""
        options = self.run.solver
        name, device = options.linear_solver, options.device
        if name is None:
            small, gpu_from = self.run.option("small_system_dofs"), self.run.option("gpu_solve_min_dofs")
            name = "superlu" if n <= small else "auto"
            if name == "superlu":
                if device == "gpu":  # the owner asked for the GPU: say why the solve did not go there
                    self.run.note(f"the linear solve ran on the CPU (SuperLU) although device 'gpu' was asked for: "
                                  f"a system of at most {small} unknowns is solved there (extra 'small_system_dofs'; "
                                  "set it to 0 to solve on the GPU)")
                device = "cpu"
            elif device == "auto":
                device = "gpu" if n >= gpu_from else "cpu"
        # else the owner named the solver: the dispatcher's rules apply to it
        named_gpu = name in GPU_BACKENDS
        if device == "gpu" or (device == "auto" and (named_gpu or name == "auto")):
            card, why = self.run.gpu_card()
            if card is not None:
                return name, card  # the card is named here, so the provenance can say which one ran
            self.run.note(f"{why}: the linear solve ran on the CPU"
                          + (" (device 'gpu' was asked for)" if options.device == "gpu" else ""))
            if not named_gpu:
                return name, "cpu"
            # a GPU solver named by the owner: the dispatcher reports it unavailable and falls back, on record
        return name, device

    def factorize(self, A: sp.spmatrix, *, symmetric: bool = True, positive_definite: bool = True) -> StudyFactor:
        """Factor ``A`` with the study's solver options; the result solves any number of right-hand sides."""
        from fea.solvers.api import factorize

        options = self.run.solver
        n = int(A.shape[0])
        name, device = self._choice(n)
        near = self._near_nullspace() if self._near_nullspace is not None and name == "pcg_amg" else None
        system = factorize(
            A, backend=name, precision=self.precision, device=device, tol=options.tolerance, symmetric=symmetric,
            positive_definite=positive_definite, near_nullspace=near, threads=options.threads,
        )
        self._note_worker(system.stats)
        card = device if isinstance(device, int) else None
        record: dict[str, Any] = {
            "n": n, "requested": name, "device_requested": "gpu" if card is not None else device, "gpu_card": card,
            "backend": system.backend,
            "fallback_from": system.first_choice if system.backend != system.first_choice else None,
            "precision": None, "iterations": 0, "n_solves": 0, "residual": 0.0, "backward_error": None,
            "componentwise_backward_error": None, "accepted_by": [], "threads": None, "converged": True,
            "factor_seconds": float(system.factor_seconds), "solve_seconds": 0.0, "factor": {},
            "notes": list(system.notes), "notes_not_kept": 0,
        }
        self.records.append(record)
        self.name = str(system.backend)
        factor = StudyFactor(self, system, record)
        self._live.append(factor)
        return factor

    def solve(self, A: sp.spmatrix, b: np.ndarray) -> np.ndarray:
        """``A^-1 b`` for the engines that take a ``solve(A, b)`` callable; a repeated matrix is factored once."""
        if self._cached is not None and self._cached_matrix is not A and not self._cached.refactorize(A):
            self._cached.free()  # another pattern, or a system that cannot take new values: start again
            self._cached = None
        if self._cached is None:
            self._cached = self.factorize(A)
            self._cached.pattern = _pattern(A)
        self._cached_matrix = A
        return self._cached.solve(b)

    def _record_solve(self, record: dict[str, Any], result: Any) -> None:
        stats = result.stats
        record["backend"] = result.backend
        if result.fallback_from:
            record["fallback_from"] = result.fallback_from
        record["precision"] = result.precision
        record["iterations"] += int(result.iterations)
        record["n_solves"] += 1
        record["residual"] = max(record["residual"], float(result.residual))
        for key, value in (("backward_error", result.backward_error),
                           ("componentwise_backward_error", stats.get("componentwise_backward_error"))):
            if value is not None and np.isfinite(value):
                record[key] = float(value) if record[key] is None else max(record[key], float(value))
        accepted = stats.get("accepted_by")
        if accepted and accepted not in record["accepted_by"]:
            record["accepted_by"].append(accepted)
        record["threads"] = stats.get("threads")
        factor = stats.get("factor") or {}
        self._note_worker(factor)  # a fallback inside the solve may have moved to another worker
        record["factor"] = {k: factor[k] for k in FACTOR_STATS_KEPT if isinstance(factor.get(k), (int, float, str))}
        if result.backend in GPU_BACKENDS and isinstance(factor.get("device"), int):
            record["gpu_card"] = int(factor["device"])  # the card the factorization itself reports
        record["converged"] = record["converged"] and bool(result.converged)
        record["factor_seconds"] += float(result.timings.get("factor", 0.0))
        record["solve_seconds"] += float(result.timings.get("solve", 0.0))
        for text in result.notes:
            if text in record["notes"]:
                continue
            if len(record["notes"]) < SOLVER_NOTES_KEPT:
                record["notes"].append(text)
            else:
                record["notes_not_kept"] += 1
        self.name = str(result.backend)

    def _note_worker(self, stats: Any) -> None:
        pid = stats.get("worker_pid") if isinstance(stats, Mapping) else None
        if isinstance(pid, int) and not isinstance(pid, bool):
            self.run.worker_pids.add(pid)

    def close(self) -> None:
        """Free every factorization of this run. Safe to call twice.

        A MUMPS or CHOLMOD worker process goes back to the pool of ``fea.solvers.api`` and serves the next
        factorization (of this run or the next one) without starting again. When the run was cancelled, the
        workers it used are ended instead (``close_workers``).
        """
        for factor in list(self._live):
            try:
                factor.free()
            except Exception as exc:  # closing must never hide the result or the first error
                log.warning("freeing a factorization failed: %s", exc)
        self._live.clear()
        self._cached = self._cached_matrix = None
        if self.run.cancelled:
            close_workers(self.run.worker_pids)

    def device_of(self, record: dict[str, Any]) -> str:
        """Where the system of ``record`` was solved: ``"cuda:N"`` (the card that ran it) or ``"cpu"``."""
        if record["backend"] not in GPU_BACKENDS:
            return "cpu"
        return f"cuda:{record['gpu_card']}" if record["gpu_card"] is not None else "cuda"

    @property
    def main(self) -> dict[str, Any] | None:
        """The record of the largest system factored in this run (the structural one in a coupled run)."""
        return max(self.records, key=lambda r: r["n"]) if self.records else None


# ---------------------------------------------------------------------------------------------------
# What a runner hands back
# ---------------------------------------------------------------------------------------------------


def load_vector(run: Run, mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], *,
                time: float | None = None, delta_t_nodal: Any = None, load_field_change: Any = None,
                thermal_degree: int | None = None) -> np.ndarray:
    """``fea.fem.loads.assemble_loads`` with the load rules of the run's integration preset.

    Under "calculix" a pressure and gravity are integrated as CalculiX does (``CALCULIX_LOAD_DEGREES``). A total
    force and a moment keep the platform's own rule under every preset: CalculiX has no such loads, the deck carries
    the platform's nodal forces for them, so that rule is already the same on both backends.
    """
    from fea.core.study import ForceLoad, MomentLoad
    from fea.fem.loads import assemble_loads

    surface, body = run.load_degrees["surface"], run.load_degrees["body"]
    split = surface is not None and any(isinstance(x, (ForceLoad, MomentLoad)) for x in study.loads)
    rest = study.model_copy(update={"loads": [x for x in study.loads if not isinstance(x, (ForceLoad, MomentLoad))]}) if split else study
    load = assemble_loads(mesh, rest, materials, time=time, delta_t_nodal=delta_t_nodal, load_field_change=load_field_change,
                          surface_degree=surface, body_degree=body, thermal_degree=thermal_degree)
    if split:
        own = study.model_copy(update={"loads": [x for x in study.loads if isinstance(x, (ForceLoad, MomentLoad))]})
        load += assemble_loads(mesh, own, materials, time=time)
    return load


@dataclass(eq=False)
class Output:
    """Steps, checks and headline numbers of one in-house run; ``run_study`` adds the provenance."""

    steps: list[ResultStep]
    checks: list[Check] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    solver: StudySolver | None = None
    n_dof: int = 0
    #: The stress error estimate of the run (``fea.fem.error.zz_estimate``), kept for the confidence card so
    #: that it is not computed a second time there (4.2 s at 300k nodes). None when none was made.
    estimate: Any = None


# ---------------------------------------------------------------------------------------------------
# Run-level checks
# ---------------------------------------------------------------------------------------------------


def solver_check(solver: StudySolver, *, defaults: Any = None) -> Check:
    """Whether every linear solve of the run was accepted, with the measured errors behind it.

    The solver accepts a solve on its relative residual (``solver.tolerance``) or, where round-off keeps the residual
    of a stiff, thin model above that, on its backward error against the original matrix. The residuals are then graded
    with the card's own limits (``GateDefaults.residual_pass`` and ``residual_fail``), so a loose ``solver.tolerance``
    shows. A solve accepted on its backward error with a residual above ``residual_pass`` is not graded with them: there
    the residual shows round-off and not a poor solve, and the message says that the limit was not used.
    """
    from fea.studies.gates import DEFAULTS, residual_gate

    records = solver.records
    if not records:
        return Check(name=CHECK_SOLVER, status="info", message="No linear system was solved (every unknown is prescribed).")
    main = solver.main
    worst_residual = max(r["residual"] for r in records)
    backward = [r["backward_error"] for r in records if r["backward_error"] is not None]
    worst_backward = max(backward) if backward else None
    ok = all(r["converged"] for r in records)
    how = "backward error " + (f"{worst_backward:.1e}" if worst_backward is not None else "not measured")
    fallback = f"; fell back from {main['fallback_from']}" if main["fallback_from"] else ""
    message = (
        f"The linear solve was accepted: {main['backend']} ({main['precision']}), {how}, relative residual "
        f"{worst_residual:.1e}{fallback}."
        if ok else
        f"The linear solve missed its tolerance: {main['backend']}, {how}, relative residual {worst_residual:.1e}."
    )
    details = {"systems": [{k: v for k, v in r.items() if k != "notes"} for r in records]}
    if not ok:
        value = worst_residual if np.isfinite(worst_residual) else None
        return Check(name=CHECK_SOLVER, status="fail", message=message, value=value, unit="1", details=details)
    limit = (defaults or DEFAULTS).residual_pass
    graded = [r["residual"] for r in records if r["residual"] <= limit or "backward_error" not in r["accepted_by"]]
    exempt = len(records) - len(graded)
    if exempt:
        which = "It was" if len(records) == 1 else f"{exempt} of {len(records)} solves were"
        message += (f" {which} accepted on the backward error: round-off in this model keeps the residual above the limit of "
                    f"{limit:.0e}, so that limit was not used for {'it' if exempt == 1 else 'them'}.")
    if not graded:
        return Check(name=CHECK_SOLVER, status="pass", message=message, value=worst_backward, unit="1", details=details)
    grade = residual_gate(max(graded), defaults=defaults)
    if grade.status != "pass":
        # the solver stopped at the study's own tolerance; the card grades the residual with its limit. "Was accepted" and
        # "did not converge" in one message would contradict each other, so the message says whose verdict is whose.
        loose = "only loosely converged" if grade.status == "warn" else "not converged"
        message = (f"The linear solver stopped at the tolerance the study gives it (solver.tolerance), but the card's limit is "
                   f"stricter: {main['backend']} ({main['precision']}), {how}, relative residual {worst_residual:.1e}{fallback}. "
                   f"Against the card's limit of {grade.limit:.0e} the solve is {loose}; a smaller solver.tolerance makes the "
                   "solver work to it.")
    return Check(name=CHECK_SOLVER, status=grade.status, message=message, value=grade.value, limit=grade.limit, unit="1",
                 details=details)


def equilibrium_check(mesh: Mesh, load: np.ndarray, reaction: np.ndarray) -> Check:
    """Applied resultant (force and moment about the origin) against the total of the support reactions.

    The imbalance is measured against the sum of nodal force magnitudes, so a load with no resultant
    (thermal strain, a prescribed displacement) is judged too.
    """
    from fea.studies.gates import equilibrium_gate, nodal_resultant

    f = np.asarray(load, dtype=np.float64).reshape(-1, 3)
    r = np.asarray(reaction, dtype=np.float64).reshape(-1, 3)
    applied, applied_size = nodal_resultant(mesh.nodes, f)
    reacted, reacted_size = nodal_resultant(mesh.nodes, r)
    lo, hi = mesh.bbox()
    check = equilibrium_gate(applied, reacted, reference_magnitude=applied_size if applied_size > 0.0 else reacted_size,
                             length_scale=float(np.linalg.norm(hi - lo)))
    check.unit = "1"
    check.details = {"applied_force": applied[:3].tolist(), "applied_moment": applied[3:].tolist(),
                     "reaction_force": reacted[:3].tolist(), "reaction_moment": reacted[3:].tolist(),
                     "moment_about": [0.0, 0.0, 0.0]}
    return check


def restraint_check(constraints: Any) -> Check:
    """The rigid-body gate of ``build_constraints`` as a check (it has already raised if a static model is free)."""
    summary = constraints.summary()
    free = int(constraints.rigid_body_modes)
    if free == 0:
        message = f"The supports hold every rigid-body motion ({_prescribed_text(summary)})."
        return Check(name=CHECK_RESTRAINT, status="pass", message=message, value=0.0, limit=0.0, details=summary)
    message = (f"The supports leave {free} rigid-body motion(s) free: {'; '.join(constraints.free_motions)} "
               f"({_prescribed_text(summary)}).")
    return Check(name=CHECK_RESTRAINT, status="info", message=message, value=float(free), details=summary)


def _prescribed_text(summary: Mapping[str, Any]) -> str:
    """How many degrees of freedom the supports prescribe, with the ones held for another reason told apart.

    ``n_constrained`` counts the three directions of every node that no element uses as well (they are held at
    zero so that they cost no unknowns); those are not supports, so they are named on their own.
    """
    unused = int(summary.get("n_unused_nodes", 0))
    by_supports = int(summary["n_constrained"]) - 3 * unused
    text = f"{by_supports} of {summary['n_dof']} degrees of freedom are prescribed by the supports"
    if unused:
        text += f"; {3 * unused} more belong to {unused} node(s) that no element uses and are held at zero"
    merged = int(summary.get("n_near_parallel_nodes", 0))
    if merged:
        text += (f"; at {merged} node(s) two nearly parallel support directions were merged into one, so the "
                 "direction between them is not held")
    return text


def note_support_facts(run: Run, constraints: Any) -> None:
    """Write what ``build_constraints`` did beyond the supports as given into the run's notes."""
    summary = constraints.summary()
    unused = int(summary.get("n_unused_nodes", 0))
    if unused:
        run.note(f"{unused} node(s) belong to no element: their displacement is held at zero, and stress and strain "
                 "there are not a number")
    merged = int(summary.get("n_near_parallel_nodes", 0))
    if merged:
        run.note(f"at {merged} node(s) two nearly parallel support directions were merged into one: the direction "
                 "between them is not held")


def stress_error_failed(exc: InputError) -> Check:
    """The failed check a stress that is not finite leaves on the result (the run itself is kept)."""
    hint = f" {exc.hint[0].upper()}{exc.hint[1:]}." if exc.hint else ""
    return Check(
        name=CHECK_STRESS_FINITE, status="fail",
        message=f"The recovered stress cannot be used: {exc.message}. No stress error estimate was made.{hint}",
        details=_plain(exc.details) if exc.details else None,
    )


def _plain(value: Any) -> Any:
    """Plain Python numbers in a small details mapping."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def heat_round_off(system: Any, temperature: np.ndarray) -> float:
    """The heat flow (W) that rounding alone can leave at these temperatures: the size of the terms that cancel in each row."""
    return HEAT_ROUNDOFF_FACTOR * float(np.finfo(np.float64).eps) * float((abs(system.K) @ np.abs(temperature)).sum())


def heat_balance_check(system: Any, temperature: np.ndarray, balance: Any) -> Check:
    """Heat in against heat out (and the rate of stored heat); flows at round-off level count as no flow."""
    from fea.studies.gates import thermal_balance_gate

    floor = heat_round_off(system, temperature)
    check = thermal_balance_gate(balance.power_in, balance.power_out, stored_rate=balance.stored, round_off=floor)
    largest = max(abs(balance.power_in), abs(balance.power_out), abs(balance.stored))
    if largest <= floor:
        check.details = {"largest_flow": float(largest), "roundoff_floor": floor}
    return check


def peak(values: np.ndarray) -> tuple[float, int]:
    """Largest finite value of a nodal scalar and the node it sits on (``(nan, -1)`` when there is none).

    Values that are not finite are passed over, so this suits a field that is known to be whole. A headline
    number of a result goes through ``put_peak``, which withholds the peak of a field with a hole in it.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0 or not np.isfinite(v).any():
        return float("nan"), -1
    node = int(np.nanargmax(v))
    return float(v[node]), node


#: Summary entry that says why a peak is None: ``{name of the peak: reason}``.
PEAKS_WITHHELD = "peaks_withheld"


def used_nodes(mesh: Mesh) -> np.ndarray:
    """True for every node that belongs to an element (a node no element uses carries NaN in nodal fields)."""
    used = np.zeros(mesh.n_nodes, dtype=bool)
    used[mesh.tets.ravel()] = True
    return used


def checked_peak(values: np.ndarray, used: np.ndarray | None = None) -> tuple[float | None, int, int]:
    """Largest value of a scalar field, where it sits, and how many of its values in use are not finite.

    ``used`` marks the entries that count (the nodes that belong to an element). With any value in use that is
    NaN or infinite the peak is ``None`` at index -1: the largest of the finite values would look like the
    peak of the field and is not one. An empty field gives ``(None, -1, 0)``.
    """
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    places = np.arange(v.size) if used is None else np.flatnonzero(used)
    scope = v[places]
    if scope.size == 0:
        return None, -1, 0
    bad = int(np.count_nonzero(~np.isfinite(scope)))
    if bad:
        return None, -1, bad
    where = int(places[int(np.argmax(scope))])
    return float(v[where]), where, 0


def put_peak(summary: dict[str, Any], name: str, values: np.ndarray, *, what: str, used: np.ndarray | None = None,
             at: str | None = None, lowest: bool = False) -> None:
    """Write the peak ``name`` of a field into a summary (and where it sits, under ``at``).

    A field that is not finite somewhere in use gives ``None``, and ``summary["peaks_withheld"][name]`` says
    why, so a number is never shown as the peak of a field with a hole in it. ``lowest`` takes the minimum.
    """
    v = np.asarray(values, dtype=np.float64)
    value, where, bad = checked_peak(-v if lowest else v, used)
    summary[name] = None if value is None else (-value if lowest else value)
    if at is not None:
        summary[at] = where
    if bad:
        summary.setdefault(PEAKS_WITHHELD, {})[name] = (
            f"{what} is not finite (NaN or infinity) at {bad} place(s), so its peak is not given; the largest of "
            "the remaining values would not be the peak")
