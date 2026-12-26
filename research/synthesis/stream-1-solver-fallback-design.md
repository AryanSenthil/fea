# Stream 1: a way out when a factorisation does not fit, cuDSS options from a study, modal with pre-stress

Design of main work item 4. Numbers marked [run] were measured for this document with prototypes outside the repository
that use its assembly, constraints and solvers as a library. Numbers marked [extrapolated] were calculated from them.
Everything else about existing code was read, and names the file and the function. "n" is the number of unknowns after the
supports are applied. "Card" is the GPU, "host" the processor and its memory. GiB is 2^30 bytes.

Machine of the measurements: one RTX A6000 (48 GiB, about 43 GiB free, also drives the display), about 209 GiB of host memory
free. Other programs were running at the same time, so single times can be off by tens of percent; iteration counts and
memory are not affected by that.


## Decision and why

1. **The route has two steps, after every direct solver has failed for memory: first `pcg_two_level` on the card (new), then
   `pcg_amg` on the host (exists).** It is taken only for linear static and steady heat studies, whose matrix is symmetric
   positive definite (SPD), and only when the caller opts in. A study that fits today never reaches it.
2. **`pcg_two_level` is conjugate gradients with a two-level preconditioner:** a cheap polynomial smoother on all unknowns, and
   a small cuDSS factorisation on the corner nodes only (about n/8 unknowns).
3. **Matrix-free CG with the preconditioner the repository has (3x3 diagonal blocks) stays out of the route.** On a plate
   of 1/100 thickness it is still wrong by 90 % after 6,000 iterations; at nu 0.499 it does not converge either [run].
4. **The card step uses the assembled matrix, not the matrix-free operator.** The iterations are the same, the front door has
   only the matrix, and the matrix is not what fills the card (0.46 GiB against 5.5 GiB of factor at n = 490,050 [run]).
5. **cuDSS options and memory limits get one table of study keys, in `src/fea/solvers`.** The two memory limits
   are also how the route is tested: they enter the same comparison as a real shortage.
6. **Modal with pre-stress solves (K + Kg + Kp) x = w^2 M x** from the study's own linear static solve, and first proves that the
   loaded state is stable. This proof is not optional: beyond the buckling load today's `eigen.modal` returns a plausible
   positive frequency, marked converged, for a state that has none [run].

The most important measurement, block at n = 1,151,064 [run]:

| | memory needed | time |
|---|---|---|
| cuDSS, single-precision factor | 15.0 GiB card (its own estimate, not factored) | not run |
| CHOLMOD | 31.2 GiB host (its own estimate, not factored) | not run |
| MUMPS | 27.9 GiB host (its own estimate, not factored) | not run |
| `pcg_two_level` | 2.5 GiB card, 3.1 GiB host | 8.1 s, 14 iterations |


## What happens today

### The chain

`fea.solvers.api._plan_chain` builds the order. For an SPD matrix it is cuDSS, CHOLMOD, MUMPS, SuperLU (`AUTO_ORDER`); without a
card, or below the study's `gpu_solve_min_dofs`, it starts at CHOLMOD. A named solver is followed by CHOLMOD, MUMPS, SuperLU.
For any other matrix CHOLMOD is left out. `pcg_amg` is in no chain. `FactoredSystem._advance` goes to the next solver after
**any** exception. It keeps the error only as text (`_record`): code, bytes needed and bytes free are not fields.

### Per solver and error

| Solver | When a shortage is seen | Error today | What follows |
|---|---|---|---|
| cuDSS, matrix upload | `_Matrix.upload` | none: returns None, the solver uploads itself | next row |
| cuDSS, preparing | `GpuFactorization.__init__`, CuPy's out-of-memory error | `gpu_out_of_memory` | host chain |
| cuDSS, after the analysis | `GpuFactorization._check_memory`: cuDSS's own estimate against 95 % of the free memory | `gpu_out_of_memory` with `needed_bytes`, `available_bytes` | host chain |
| cuDSS, inside a call | `_cudss._raise_cudss`, status ALLOC_FAILED | `gpu_out_of_memory`, no numbers | host chain |
| cuDSS, single precision breaks down | `GpuFactorization._escalate` factors again in emulated double, about twice the memory | `gpu_out_of_memory` from that attempt | host chain |
| CHOLMOD, MUMPS, after the analysis | `oracle_worker._check_memory`: estimate against 90 % of the free physical memory, or `memory_limit_bytes` | `out_of_memory` with `estimate_bytes`, `limit_bytes` | next solver |
| MUMPS, in the factorisation | INFOG(1) = -5, -7, -8, -9, -13, -17, -19, -20; -8 and -9 are tried again with more room, 4 times | `out_of_memory` | SuperLU |
| CHOLMOD, in the factorisation | `CholmodOutOfMemoryError` | `out_of_memory` | MUMPS |
| Worker process ends | `oracle.py` | `oracle_worker_lost` | next solver |
| SuperLU, n above 100,000 | `FactoredSystem._superlu_refused` | recorded as "refused" | `_exhausted` |
| SuperLU, n up to 100,000 | MemoryError in `cpu.SuperLUSolver.factorize` | `out_of_memory` | `_exhausted` |

The end is `superlu_refused` above 100,000 unknowns, otherwise a plain `solver_error`. I ran this chain at n = 104,544 with a limit
of 200 MB in each of the three solvers: it took 3.8 s and ended in `superlu_refused` [run]. The code says nothing of memory, the
hint says "Repair that backend (fea doctor)", which is wrong here, and it repeats `hybrid_memory=True`, which no study can set.

### Is the need seen before minutes are lost?

Yes, already today, for cuDSS, CHOLMOD and MUMPS: each checks after its symbolic analysis and before the numeric work. At
n = 1,151,064 the CHOLMOD answer came after 18 s and the MUMPS answer after 20 s [run]. This needs no new estimate; it only
needs to be kept as numbers.

### Other callers of the front door

* `fea.nonlinear.linsolve.SessionSolve._solve_cpu` calls `api.factorize(..., positive_definite=False)` and tests for the code
  `superlu_refused`. That code must stay for callers that say nothing.
* `fea.studies.inhouse.StudySolver.factorize` serves static, thermal, thermal stress **and the eigen engine**, whose shifted
  matrix is passed as positive definite. The flags alone therefore cannot tell a static solve from an eigen solve.
  That is why the route needs an explicit argument.

### How supports and ties act on the matrix

* Supports are eliminated: u = u0 + T q, matrix T^T K T (`fem.constraints.Constraints.reduce_matrix`). No multipliers.
* Ties are eliminated too (`fem.mpc.TiedConstraints`): T has no orthonormal columns, but full column rank, so T^T K T is SPD.
* Measured: the largest entry of A - A^T is exactly 0 for all four models, the tied one included, and CHOLMOD's Cholesky
  factored each of them [run]. The tied model needs no special treatment in the route.
* Films in steady heat add a positive surface matrix, so that matrix is SPD as well.


## Measurements

Models, all steel, one face held, a force of 1,000 N in y and z on the opposite face (the top of the tied pair):
**block** 0.1 m cube; **plate** 1 x 1 x 0.01 m, one element through the thickness; **nu 0.499** the block with that Poisson ratio; **tied** two
blocks with meshes that do not match, bonded by the mortar tie. Tolerance: relative residual 1e-10. "Memory" is the largest
increase seen while solving. "Error" is the largest difference of any displacement from the direct answer (MUMPS or CHOLMOD), over the
largest displacement.

### About 500,000 unknowns [run]

| | block 490,050 | plate 503,388 | nu 0.499, 490,050 | tied 455,790 |
|---|---|---|---|---|
| Assembled matrix, GiB | 0.46 | 0.39 | 0.46 | 0.48 |
| **cuDSS**, s / card GiB | 3.7 / 5.7 | 5.3 / 1.9 | 3.8 / 5.7 | 4.6 / 5.4 |
| **CHOLMOD**, s / host GiB | 36 / 9.7 | 13 / 2.8 | 40 / 9.7 | 47 / 9.9 |
| **MUMPS**, s / host GiB | 99 / 9.4 | not run | not run | not run |
| **pcg_amg** (host), iterations | 26 | 80 | 364 | 29 |
| ... s / host GiB | 34 / 1.2 | 64 / 1.0 | 255 / 1.1 | 39 / 1.4 |
| **pcg_two_level** (card), iterations | 15 | 49 | 230 | 55 |
| ... s / card GiB | 1.3 / 1.0 | 1.7 / 0.8 | 4.1 / 1.0 | 2.3 / 1.2 |
| ... true residual / backward error | 3e-11 / 2e-12 | 4e-8 / 6e-16 | 1.5e-10 / 4e-16 | 4e-11 / 6e-13 |
| ... largest error | 3e-12 | 2e-10 | 3e-12 | 1e-12 |
| pyamg hierarchy moved to the card, iterations | 24 | 65 | 318 | 26 |
| ... s / card GiB | 21 / 1.7 | 27 / 1.3 | 27 / 1.5 | 25 / 2.1 |
| Matrix-free CG, 3x3 blocks, iterations | 1,123 | **stopped at 6,000** | **stopped at 6,000** | 1,689 |
| ... s; error if stopped | 7.2 | 33; 0.92 | 35; 1.5e-4 | 18 |

### About 100,000 unknowns: iterations and seconds [run]

| | block 104,544 | plate 98,280 | nu 0.499, 104,544 | tied 94,374 |
|---|---|---|---|---|
| cuDSS | 3.8 s | 3.1 s | 2.9 s | 2.8 s |
| CHOLMOD | 5.7 s | 2.9 s | 5.1 s | 5.2 s |
| MUMPS | 13 s | 5.0 s | 12 s | 12 s |
| pcg_amg with rigid-body modes | 27, 11 s | 220, 35 s | 340, 61 s | 28, 8.7 s |
| pcg_amg without them | 219, 42 s | **1,000, wrong by 93 %** | **1,000, error 5e-3** | 227, 39 s |
| pcg_two_level | 15, 0.3 s | 55, 0.4 s | 231, 1.1 s | 44, 0.5 s |
| pyamg hierarchy on the card | 24, 5.8 s | 181, 7.3 s | 305, 9.9 s | 25, 11 s |
| CG, plain diagonal | 675, 7.6 s | 6,000, wrong by 88 % | 6,000, error 3e-8 | 1,017, 3.0 s |
| CG, 3x3 blocks | 666, 3.5 s | 6,000, wrong by 87 % | 6,000, error 1e-8 | 988, 3.3 s |
| CG, polynomial of degree 8 over the 3x3 blocks | 98, 3.8 s | 6,000, 59 s | 1,140, 11 s | 146, 2.1 s |

The `pcg_two_level` rows come from the final form of the loop, in a process that was already warm. The other card rows include
1 to 3 s of first use. Its memory is that of a first form of the prototype, which has the same matrices in memory; that form also gave
the row for 1,151,064 unknowns. It needed 14, 32, 159 and 15 iterations at 500,000 unknowns, but its answers for the plate and nu 0.499
missed the platform's acceptance (backward error 4e-14 to 5e-14). See "The loop".

What follows:

* `pcg_amg` needs the rigid-body modes. Without them the plate has no usable answer. The study layer passes them today only when
  `pcg_amg` was named, so an automatic route without a patch there would fail on exactly the thin parts.
* The matrix-free operator with fp64 gives the same iteration counts as the matrix (666 and 666 on the block, 14 and 14 with two
  levels). Its own memory is 0.09 GiB at n = 490,050 against 0.46 GiB for the matrix. That matters only where the
  matrix itself does not fit on the card, far beyond the sizes here.

### Harder shapes with `pcg_two_level` in the form proposed below [run]

| Model | n | Iterations | Solve s | Error against a direct solver |
|---|---|---|---|---|
| Block on three rollers | 70,644 | 13 | 0.04 | 2e-11 |
| Roller whose normal is no axis | 69,832 | 16 | 0.07 | 8e-13 |
| nu 0.4999 | 70,644 | 518 | 1.7 | 2e-11 |
| Plate, thickness 1/300 | 90,900 | 311 | 1.3 | 4e-8 |
| Plate, thickness 1/1000 | 90,900 | 3,230 | 10.2 | 2e-5 |
| Shell bent to 0.1 m radius, 1 mm thick | 156,960 | 87 | 0.5 | 5e-9 |
| The same, 5 mm thick | 156,960 | 47 | 0.3 | 3e-11 |
| Beam 2 m long, 20 mm square | 405,600 | 44 | 0.6 | 2e-8 |
| Steady heat with a film, cube | 115,248 | 8 | 0.03 | 2e-11 |
| Steady heat with a film, sheet 1/100 | 120,600 | 8 | 0.03 | 6e-12 |

The rollers and the heat models were compared with CHOLMOD, the others with cuDSS (mixed, refined in fp64). Every row meets the acceptance rule of the platform.
On the 1/1000 plate the matrix is so badly conditioned that the residual cannot get below 4e-3 in fp64; the difference of 2e-5
between the two answers is then what fp64 allows. `pcg_amg` was not run on that plate.

### Where direct solvers stop fitting on this machine [extrapolated]

From the block's own estimates at 490,050 and 1,151,064: cuDSS grows as n^1.31 and reaches 44 GiB at about 2.6 million unknowns;
CHOLMOD grows as n^1.40 and reaches 188 GiB at about 4.2 million. So **on this machine, when it is idle, the route is needed only
above roughly 4 million unknowns** for compact parts. It matters earlier on a smaller machine or when other jobs hold the memory. For
`pcg_two_level` the same rule gives about 11 GiB of card memory at 4.2 million. None of this was run.

### Not measured

* Anything above 1.15 million unknowns, and any real shortage of memory (forbidden here, rightly).
* MUMPS on the plate, nu 0.499 and tied models at 500,000.
* CG with the matrix-free operator in single precision.
* The peak memory of the final form of the loop by itself; it holds one vector more than the form that was measured.
* Curved meshes at 500,000 unknowns, and curved elements from a real CAD part.


## The route

### When it is taken

All four must hold.

1. The caller passed a `LowMemory` object (below). Saying nothing keeps today's behaviour.
2. The matrix is symmetric and positive definite.
3. No direct solver of the chain gave a factorisation, and at least one attempt has the outcome "does not fit".
4. Every other attempt was "unavailable" (not installed, no card) or was SuperLU held back by its size.

Point 4 is deliberate. If any solver said `not_positive_definite`, `matrix_singular` or `factorization_breakdown`, the model
is suspect and CG must not hide it. An answer that a direct solver gave and that missed its tolerance does not open the route either.

"Does not fit" is decided by code only: `gpu_out_of_memory` and `out_of_memory`.

### Order

    direct solvers, exactly as today
      -> pcg_two_level   (a card is allowed and present, and the caller gave the coarse space)
      -> pcg_amg         (host; the caller gave the near-null space)
      -> error no_solver_fits, or low_memory_not_converged

The host direct solvers stay in front of the card's iterative solver although `pcg_two_level` was 9 times faster than CHOLMOD on the
block. Requirement (g) decides this: a study that today is answered by CHOLMOD after a card shortage must keep that
answer. Changing the order is an owner's decision (see "Risks").

Each step checks its own need first:

* `pcg_two_level`: 2 x the matrix bytes free on the card (measured: 1.3 to 1.6 x, without the coarse factor); then the
  coarse factorisation makes its own check in `GpuFactorization._check_memory`.
* `pcg_amg`: 4 x the matrix bytes free on the host (measured: 2.4 to 3.0 x).

Both respect the study's memory limits. A step that does not fit is recorded like the others and the next one follows.

### The argument

New in `src/fea/solvers/low_memory.py`:

    @dataclass(frozen=True)
    class LowMemory:
        near_nullspace: Callable[[], np.ndarray] | None = None   # rigid-body modes on the unknowns, made only when needed
        coarse_space: Callable[[], sp.csr_matrix] | None = None  # (n, n_coarse), made only when needed

`api.factorize` and `api.solve_linear` get `low_memory: LowMemory | str | None = None`. A string is a reason why the route is
not for this caller: "eigen", "transient", "thermal_stress", "off". It changes no solve. It only makes the
final error say why the route was not taken. `backend_chain()` keeps returning the direct chain, so its pinned tests hold.

### How it ends

| Situation | Code | Class |
|---|---|---|
| Something did not fit, and the route was not possible or also did not fit | `no_solver_fits` | `SolverError` |
| A step of the route ran and did not reach its tolerance, and no later step answered | `low_memory_not_converged` | `ConvergenceError` |
| Nothing failed for memory | as today: `superlu_refused` or `solver_error` | `SolverError` |
| Caller passed nothing (nonlinear runs) | as today, plus the numbers in `details` | `SolverError` |

The message of `no_solver_fits` is one sentence per solver, with numbers:

> no solver fits this system of 1,151,064 unknowns: cudss needs 15.0 GiB of card memory and 9.1 GiB may be used; cholmod needs
> 31.2 GiB of host memory and 20.0 GiB may be used; ...

Its hint names only what a study can set, and only what applies: a coarser mesh; `solver.precision` 'mixed' when it was not; the
memory limits when the study set them; `cudss_deterministic` false when it was on; `cudss_hybrid_memory` when the minimum it needs
would fit. `details` holds `attempts` (each with `code`, `needed_bytes`, `available_bytes` where known) and `low_memory`
(`taken`, `reason`).

A missed tolerance is a stop, not a result: with a `LowMemory` object `FactoredSystem.solve` raises instead of returning
`converged=False`. A caller that names `pcg_amg` himself keeps today's behaviour.

### What the result says

`SolveResult.stats["low_memory"]`, present only when the route answered:

    {"taken": true, "solver": "pcg_two_level", "because": [{"backend", "code", "needed_bytes", "available_bytes"}, ...],
     "iterations", "reason", "claimed_residual", "relative_residual", "componentwise_backward_error",
     "rounding_floor", "coarse_unknowns", "coarse_precision", "memory_bytes"}

`SolveResult.backend` is the iterative solver, `fallback_from` the first choice, and one note says in words that no factorisation
fitted and which iterative solver answered after how many iterations. The study layer shows a check from it (patch below).


## The iterative solvers

### pcg_two_level (new, card)

**Coarse space.** A field that is linear between the corner nodes is also a quadratic one, so the TET4 functions lie inside the TET10
functions. The value at a mid-side node is the mean of its two corners. With F the map of the unknowns (`Constraints.T`;
`TiedConstraints.F_k` with ties) and C the unknowns that sit on corner nodes:

    P = F^T (corner means, for each component) F[corner rows, C]

Its rows at C are the identity, so P has full column rank and P^T A P is SPD without any small number added. This was checked
with fixed faces, rollers, a roller whose normal is no axis, ties, and heat with one unknown per node [run]. It took 0.01 to 0.03 s
up to n = 194,400 [run].

With ties, C leaves out the corner nodes of the following side, because they are no unknowns of their own. A first prototype kept them, with a
small number added to the diagonal, and needed 15 instead of 55 iterations on the tied model. The builder may try to win that back; 55 is good enough.

New file `src/fea/fem/coarse.py`, function `coarse_space(mesh, unknown_map, components)`.

**Preconditioner**, one cycle: smooth, correct with the factor of P^T A P, smooth again.

* Smoother: Chebyshev polynomial of degree 3 over the plain diagonal, on the interval from 0.1 to 1.1 times the largest eigenvalue
  of D^-1 A, which 25 power steps with a fixed start vector estimate. On the block the plain diagonal is as good as 3x3 blocks (15 against 14
  iterations) and does not care whether a support splits a node.
* Coarse factor: `CudssSolver(precision="mixed")`. If it breaks down in single precision it escalates by itself; the long beam did
  this [run], and the result reports it.
* A is SPD and the cycle is symmetric apart from single-precision rounding in the coarse solve, so CG uses the flexible
  (Polak-Ribiere) formula.

### The loop

All vectors in fp64. `gpu.krylov.pcg_gpu` cannot be used as it is: it stops when 12 iterations do not halve the residual, and
thin plates need hundreds. The new loop lives in `src/fea/solvers/gpu/two_level.py`.

    x = 0
    repeat
        r = b - A x                          # computed anew, fp64
        stop if ||r|| <= tol ||b||           ("converged")
        stop if omega(x) <= 1e-14            ("backward_error")
        d = CG on A d = r, until its own residual is below min(tol / 2, 1e-5 ||r|| / ||b||) ||b||
        x = x + d

Two details [run]:

* **Each pass must gain five digits of its own.** With the obvious rule (stop CG at half the tolerance) a pass that starts just above the
  tolerance gains almost nothing. nu 0.499 at n = 490,050 and two of three bent shells then stagnated at backward errors of
  1.2e-14 to 5e-14. With a gain of 1e-3 one shell still did. With 1e-4, 1e-5 and 1e-6 every model passed; 1e-5 is the middle one.
* **d is summed on its own** and added to x once, so rounding of thousands of small updates does not collect in x.
  This alone cured nothing in the measurements; the gain per pass did. It is kept because it costs one vector and every number above was made with it.

Limits and stops: 5,000 iterations in total, 25 passes, then by name `max_iterations`, `stagnated`, `indefinite` (p.Ap or r.z not
positive), `not_finite`. An iteration takes about 3 ms at 90,900 unknowns and 13 ms at 490,050, so the limit means about 15 s and 65 s. See
"Risks" on cancelling.

### Tolerance and acceptance

* **Relative residual 1e-10**, the study's `solver.tolerance`, as for every other solver of the platform. Measured displacement error
  at that level: 2e-12 to 2e-11 on compact parts. There is no reason for a second, looser number.
* **The number that CG carries along is not trusted.** On the plate it claimed 7e-11 while the true residual was 7.5e-8 [run]. Only
  the residual computed anew ends the loop. The last claim and the true value are both reported.
* **Thin parts cannot reach 1e-10 at all**; the direct solvers do not either (5e-8 on the plate). There the platform accepts on the
  componentwise backward error, at most 1e-14 for an iterative answer. This rule stays as it is, for both solvers; every model above meets it.
* `api._judge` measures once more, in fp64 and against the caller's matrix. The solver's own opinion never decides.

### pcg_amg (exists, host)

Unchanged. In the route it gets the rigid-body modes (static) or a constant vector (heat), `solver.tolerance`, and up to 1,000 iterations
instead of 500: the largest count measured was 364. It runs on one thread; at 500,000 unknowns it took 34 s to
4 min 15 s [run]. The note says so.

### Refused inside the route

Symmetric indefinite and unsymmetric matrices never enter. `pcg_two_level` named directly for such a matrix raises
`iterative_needs_spd`; named without a coarse space it raises `coarse_space_missing`.


## How the route is tested

**With the product's own memory limits.** `cudss_memory_limit_gib` and `cpu_solver_memory_limit_gib` (next part) reach
`GpuFactorization._check_memory` and `oracle_worker._check_memory`. There the limit is one side of `min(free, limit)`, and the
comparison, the error, its code, its numbers, the release of the solver and the next step are the lines a real shortage runs.

It works at a size that solves in seconds. The refusals of the direct solvers were run with a limit of 200 MB; the figures for 0.5 GiB follow from
the measured needs, and the route itself does not exist yet. At n = 104,544 cuDSS needs 0.71 GiB, CHOLMOD 1.2 GB, MUMPS 1.1 GB. With both limits at
0.5 GiB all three are refused and SuperLU is held back by its size. `pcg_two_level` needs about 0.27 GiB and `pcg_amg` 0.38 GiB by
the rules above, so both still fit. Lower limits also exclude the first, or both, and reach every ending of the chain.

**What the limits do not exercise**, and the stand-in for each:

| Real event | Stand-in | Same lines? |
|---|---|---|
| Little free memory | `mem_info` or `virtual_memory` replaced by a small number | yes, except the query itself |
| CuPy cannot allocate | replaced allocator that raises CuPy's own `OutOfMemoryError` | yes, from the `except` on |
| cuDSS returns ALLOC_FAILED in the factorisation | `_raise_cudss` called with that status by a wrapped `factorize` | yes, from the status on |
| MUMPS returns -9 or -13 | existing worker tests in `tests/solvers` | as today |
| The operating system ends the worker | not exercised | no: `oracle_worker_lost` is not a memory code and does not open the route |

The last row is a limit of the design. A killed worker cannot be told from a crash, so the chain ends as today.


## The cuDSS options

### What exists and what a study reaches today

`_cudss.CudssOptions` has ten fields. `GpuFactorization.__init__` sets five of them. `api._factorize_with` passes only threads, tol,
precision and device. So a study reaches `threads` and `precision`, nothing else.

| cuDSS field | Set by `GpuFactorization` | From a study today | Decision |
|---|---|---|---|
| `host_threads` | yes | `solver.threads` | unchanged |
| `deterministic` | yes | no | key |
| `hybrid_memory` | yes | no | key |
| `hybrid_device_memory_limit` | **no** | no | set from the memory limit key |
| `reordering` | yes | no | key |
| `nd_levels` | **no** | no | key |
| `use_superpanels` | **no** | no | key |
| `pivot_eps` | yes | no | refused by name |
| `pivot`, `pivot_threshold` | **no** | no | refused by name |

`memory_limit_bytes` of `GpuFactorization` is only compared; it is not handed to cuDSS. `emulation_bits` is refused as well: below 53 it changes what
"exact" means in the eigen engine. Pivot settings do nothing for SPD matrices, and for others they change which answers are trusted.

### What they do [run], block, n = 104,544

| Setting | Factor s | Solve s | Card memory, estimate GiB | Two runs bit for bit equal |
|---|---|---|---|---|
| default | 0.41 | 0.03 | 0.71 | no |
| deterministic | 0.49 | 0.13 | **3.20** | yes |
| deterministic, emulated precision | 0.77 | 0.06 | 6.25 | not compared |
| hybrid memory, no limit | 0.44 | 0.02 | 0.78 | no |
| hybrid memory, limit 5 % above its minimum | 4.6 | 0.26 | 0.40 (used: 0.55), and 0.93 host | not compared |
| reordering amd | 0.65 | 0.07 | about 0.9 used | no |
| nd_levels 5 / 12 | 0.68 / 0.36 | 0.02 | 0.56 / 0.79 | not compared |
| superpanels off | 0.44 | 0.03 | 0.66 | not compared |

At n = 490,050 hybrid memory with a limit 5 % above its minimum uses 2.3 instead of 4.8 GiB of card memory
(estimate 1.7), 7.7 GiB of host memory, and takes **58 s instead of 2.3 s** [run]. That is why it is a
key and not a step of the route: `pcg_two_level` needs 1.0 GiB and 1.3 s.

Findings that the builder must turn into refusals:

* **Deterministic mode takes 4.5 times the card memory.** The documented cost was time only. A shortage hint must name it.
* Deterministic with hybrid memory: cuDSS answers NOT_SUPPORTED, today a bare `cudss_error`.
* A hybrid limit below cuDSS's minimum: INVALID_VALUE inside the factorisation, today a bare `cudss_error`.
* The card memory really used is above the hybrid limit (0.55 against 0.41 GiB; matrix and vectors are not in it). The key's description says so.
* Hybrid memory without a limit saves nothing while the card has room.

### The keys

New table `SOLVER_OPTIONS` in `src/fea/solvers/options.py`. It has the form of the other tables (key -> (default, one sentence)) and
imports nothing, so the study contract can read it. All are keys of `solver.extra`.

| Key | Default | Takes | Read in | Reaches |
|---|---|---|---|---|
| `cudss_deterministic` | false | true, false | `options.cudss_arguments` | `deterministic` |
| `cudss_hybrid_memory` | false | true, false | same | `hybrid_memory` |
| `cudss_memory_limit_gib` | none | number above 0 | same | `memory_limit_bytes`; with hybrid memory also `hybrid_device_memory_limit` |
| `cudss_reordering` | "default" | default, nd, amd | same | `reordering` |
| `cudss_nd_levels` | none | whole number 2 to 20 | same | `nd_levels` |
| `cudss_superpanels` | none | true, false | same | `use_superpanels` |
| `cpu_solver_memory_limit_gib` | none | number above 0 | `options.cpu_arguments` | `memory_limit_bytes` of MUMPS and CHOLMOD; the check of `pcg_amg` |
| `low_memory_route` | "auto" | auto, off | the study layer | "off" passes `low_memory="off"` |

`api.factorize` and `api.solve_linear` get `solver_options: Mapping[str, Any] | None = None`, take these keys, validate them with
`options.problems(mapping)` and add the results to `_wanted`. With None or an empty mapping no argument is added at all: the constructor calls
and the key of the worker pool are then the same as today. That is what keeps the defaults bit for bit.

These keys act in linear studies. Nonlinear runs build their card solver in `nonlinear/linsolve.py`, which does not read them; the study check
names a key that does nothing there, by the rule it has.

### Corrected hints

| Place | Today | New |
|---|---|---|
| `_cudss._raise_cudss` | "hybrid_memory=True" | "a coarser mesh; or solver.extra cudss_hybrid_memory with cudss_memory_limit_gib (much slower)" |
| `GpuFactorization._check_memory` | "precision='mixed' (half the memory), hybrid_memory=True, ..." | the same, plus "solver.precision 'mixed'" only when it is not mixed, and "cudss_deterministic false" when it is on |
| `GpuFactorization.__init__`, preparing | "use a CPU solver or a coarser mesh" | unchanged |
| `oracle._map_error`, out_of_memory | "fewer threads, or another backend" | "a coarser mesh, or raise cpu_solver_memory_limit_gib" when a limit was given; else "a coarser mesh" |
| `cpu.SuperLUSolver` | "use MUMPS, CHOLMOD, cuDSS or AMG-PCG" | unchanged: solver.linear_solver takes these names |

`grep` found no test that pins these texts; `test_gpu_double.py` and `test_oracle*.py` pin the codes, which stay.


## Modal with pre-stress

### The problem

A loaded part vibrates with small motions about its loaded state. With K the elastic stiffness, Kg the geometric stiffness of the static
stress, Kp the stiffness of pressures that turn with the surface, and M the mass:

    (K + Kg + Kp) x = w^2 M x

* **The state** comes from the linear static solve of the same model, with all loads and supports of the study, prescribed
  displacements and temperature changes included. The stress is the mechanical one (thermal strain taken off), as
  `inhouse_structural._stresses` gives it for buckling.
* **Sign of Kg.** `fem.geometric.assemble_geometric_stiffness` integrates dN_a . sigma . dN_b, so tension stiffens. The buckling study
  solves (K + lambda Kg) x = 0 with the same matrix. Kg therefore enters with a plus.
* **Sign of Kp.** `nonlinear.follower.FollowerPressure.stiffness_matrix` returns minus the derivative of the force, so Kp also enters
  with a plus.
* **Supports.** The vibration has no motion where the static state has a prescribed displacement: the same map T, with u0 left out. The
  value itself is not lost, as it is today; it acts through the stress.
* **Amplitudes.** The full value of each load is used, with the note that static studies have.
* **Geometry.** All matrices are formed on the unloaded shape. CalculiX uses the loaded shape. The difference grows with displacement
  over size (table below).

### Pressure: follower by default

CalculiX adds Kp. Without it the frequencies differ visibly [run]: cantilever 0.4 x 0.04 x 0.02 m, 20 MPa on its end face, first mode:

| | Hz |
|---|---|
| no load | 105.18 |
| pressure keeps its direction (dead) | 95.68 |
| CalculiX, pressure follows | 106.62 |

With Kp the two programs agree to 3e-6 at a tenth of that pressure, to 1e-6 for a pressure on the top face, and to 2e-5 (first mode) for a
plate held around its rim [run]. So the default is `pressure="follower"`, and `"dead"` can be asked for.

Kp is symmetric on the unknowns when the rim of the loaded surface is held (measured 8e-15 on the plate) and unsymmetric when it is free
(cantilever). In the second case the true problem has no real symmetric form. The symmetric part is then used, as CalculiX does, and the
result says so: `pressure_asymmetry` in the record, and a warning in words above 1e-9 (`SYMMETRY_TOL`).

### The state must be stable

I ran the beam below at 1.05 times its buckling load. `eigen.modal` returned 51.28 Hz as the first mode with `converged=True`, from
SuperLU without any note, from MUMPS with a note about the factorisation [run]. The real first mode has a negative w^2. The search
looks above a slightly negative shift only, so it never sees it. The check is therefore made before the modes are computed:

1. Factor K + Kg + Kp as symmetric indefinite in fp64 and read the number of negative pivots.
2. One or more: stop with `prestress_beyond_buckling`.
3. No count available: find the lowest positive factor of (K + lambda (Kg + Kp)) x = 0 with `eigen.buckling` and the static factor;
   at most 1 stops with the same code. SuperLU never gives a count, and it is the solver of every model up to 6,000 unknowns, so
   this branch is used often. It was tried at 0.9, 0.9999, 1.05 and 30 times the buckling load and was right each time [run].
4. The factor of step 1 is reused for the modes (`eigen.modal(..., sigma=0.0, factorization=...)`), so the check costs no extra
   factorisation. With `modal.min_frequency` the eigen engine needs its own shift and factors again.
5. A mode that `eigen.modal` flags as rigid means a state within about 1e-6 of buckling: stop with `prestress_at_buckling`.
   Printing 0 Hz there, as the engine would, claims a rigid-body motion that a held part does not have.

MUMPS, CHOLMOD and cuDSS with emulated precision counted correctly at eight loads, from 0 to 30 times the buckling load and also 1e-6 on either side of
it [run]. cuDSS in mixed precision gives no count; eigen runs do not use it.

### Refused

* No load and no prescribed displacement: `prestress_without_load`.
* A model that is not fully held: the existing `unconstrained` of the static solve.
* Contacts that can open or slide: `prestress_contact`. Bonded ties work: the map T is the same.
* A static stress that is not finite: the existing `non_finite_stress` stop of the stress recovery.
* Large deformation and plasticity as the source of the stress: `prestress_nonlinear_state`. The stress is that of the linear solve.

### Closed forms

They share no code with the program and are written into the tests as formulas.

**1. Beam on pinned ends under an axial force N, positive in tension.** Equilibrium of a slice: E I w'''' - N w'' + rho A w_tt = 0. With
w = sin(n pi x / L) sin(w_n t):

    rho A w_n^2 = E I (n pi / L)^4 + N (n pi / L)^2
    f_n = f_n(0) sqrt(1 + N / (n^2 Ncr)),   Ncr = pi^2 E I / L^2,   f_1(0) = (pi / (2 L^2)) sqrt(E I / (rho A))

Assumptions: slender, no shear or rotary inertia, small motion, N constant and dead. Model: half the beam, ux = 0 on the middle plane,
uy = uz = 0 on the end face, which leaves the end free to turn; nu = 0, so the stress is exactly N/A at every point (measured to 1e-9).
L = 1 m, 20 x 30 mm, 25 elements over half the length [run]:

| N / Ncr | Program, Hz | Formula, Hz | Difference |
|---|---|---|---|
| 0 | 46.8850 | 46.9066 | -4.6e-4 |
| 1 | 66.3207 | 66.3360 | -2.3e-4 |
| 2 | 81.2322 | 81.2446 | -1.5e-4 |
| 10 | 155.5651 | 155.5716 | -4.2e-5 |
| -0.5 | 33.1375 | 33.1680 | -9.2e-4 |
| -0.9 | 14.7648 | 14.8332 | -4.6e-3 |

The program is low by the shear and rotary inertia that the formula leaves out (6.4e-4 expected at N = 0). Near buckling the comparison in f becomes
useless, because the discrete Ncr is 0.09 % smaller. The sharper test is (f/f0)^2 - 1 = N/Ncr: 1.00092, 2.00184, -0.50046, all with the
same 0.09 %.

**2. Rectangular plate on simple supports, a x b, tension Nx per length.** w = sin(pi x/a) sin(pi y/b) in D w'''' form with -Nx w_xx gives

    rho h w^2 = D ((pi/a)^2 + (pi/b)^2)^2 + Nx (pi/a)^2,   D = E h^3 / (12 (1 - nu^2))

1 x 0.8 x 0.01 m, quarter model, nu = 0, 20 x 20 elements [run]: -1.9e-3 without load, -1.6e-3 at 0.2 MN/m, -1.0e-3 at 1 MN/m, -2.3e-3
at -0.2 MN/m. The change with load is right to 0.03 %; the rest is the plate formula and the mesh.

**3. Beam clamped at both ends, one end pulled by delta** (the stress comes from a prescribed displacement, N = E A delta / L).
With k = N/(2EI), q = sqrt(k^2 + rho A w^2/(E I)), a = sqrt(q + k), b = sqrt(q - k):

    2 a b (1 - cosh(aL) cos(bL)) + (a^2 - b^2) sinh(aL) sin(bL) = 0

Measured against the root of this equation: -1.7e-3, -1.5e-3, -1.0e-3 and -2.0e-3 for delta = 0, 0.2, 1 and -0.2 mm [run].

**4. Zero at the buckling load.** Load t times the program's own buckling factor (0.99908 Ncr). For a uniform stress w^2 falls as 1 - t:
measured 1.000000e-3 at t = 0.999 and 1.00000e-4 (to 3e-6) at t = 0.9999 [run]. This is a consistency check between two solvers of the
program and not an independent reference; the forms above are.

### CalculiX

`*STATIC` with the study's loads and supports, then `*STEP, PERTURBATION` with `*FREQUENCY`. Run with 2.24 on the same meshes:

| Case | Largest displacement / length | Program against CalculiX, modes 1 to 5 [run] |
|---|---|---|
| Pinned beam, N = 2 Ncr | - | 1e-7 to 6e-6 (4 modes) |
| Pinned beam, N = -0.5 Ncr | - | 1e-8 to 1e-6 (4 modes) |
| Cantilever, small axial force | 1e-6 | 1e-7 to 2e-5 |
| Cantilever, axial 0.2 MN | 1.2e-3 | 1.4e-4 to 3.2e-4 |
| Cantilever, axial -16 kN | 1e-4 | about 3e-5 |
| Cantilever, bent by 11 mm of 400 mm | 0.03 | 2.7e-4 to 1.2e-3 |
| Beam pulled by a prescribed displacement | 1e-3 | 1.7e-4 (first mode) |

* Without PERTURBATION, CalculiX ignores the static step without a word and gives the unloaded frequencies.
* Repeating the homogeneous supports in the frequency step or leaving them out gives the same frequencies.
* The difference shrinks with the displacement, as it must when only the shape differs. The gate of a CalculiX test must therefore use small loads.
* Beyond buckling CalculiX prints 0 Hz for the first mode. The CalculiX path needs its own stop: a first eigenvalue at or below zero raises
  `prestress_beyond_buckling`.
* `fea.ccx.solve.run_ccx_study` already reads a two-step deck: a trial returned the modes as steps and, with static output requested,
  the static step before them [run]. Two things are to be changed there: the check `loads_ignored`, and the stop above.

### The functions

`src/fea/fem/prestress.py`:

    prestress_stiffness(mesh, study, materials, constraints, stress_ip, *, rule_points, pressure="follower")
        -> PrestressStiffness(matrix, pressure_asymmetry, notes)      # Kg + Kp, reduced to the unknowns
    refusals(study) -> list[InputError | NotSupportedError]           # what is refused before any work

`src/fea/solvers/prestress.py`:

    prestressed_modal(K, K_added, M, n_modes, *, solver, static_factor=None, tol, min_frequency=None, max_frequency=None)
        -> EigenResult with stats["prestress"] = {"negative_pivots", "checked_by", "lowest_buckling_factor"}

`FollowerPressure` is imported inside the function that needs it, so `fea.fem` does not load `fea.nonlinear`. `eigen.py` is not changed.


## Refusals by name

| Code | Class | Raised by | Hint |
|---|---|---|---|
| `no_solver_fits` | SolverError | api | what a study can set, only what applies |
| `low_memory_not_converged` | ConvergenceError | api | a finer look at thin or nearly incompressible bodies; a coarser mesh so that a direct solver fits |
| `iterative_needs_spd` | NotSupportedError | two_level | a direct solver: cudss, mumps |
| `coarse_space_missing` | InputError | two_level | this solver needs the mesh; leave solver.linear_solver out or use pcg_amg |
| `solver_option_unknown` | InputError | options | the known keys, nearest spelling first |
| `solver_option_value` | InputError | options | what the key takes |
| `solver_options_conflict` | InputError | options | deterministic and hybrid memory: use one |
| `cudss_option_not_offered` | NotSupportedError | options | pivot and emulation settings change which answers are trusted |
| `cudss_limit_below_minimum` | SolverError | factorization | the minimum in GiB, and to raise cudss_memory_limit_gib |
| `prestress_beyond_buckling` | SolverError | prestress, ccx | the lowest load factor if known; run a buckling study |
| `prestress_at_buckling` | SolverError | prestress | lower the load |
| `prestress_not_verified` | SolverError | prestress | neither count nor buckling factor could be had; name mumps |
| `prestress_without_load` | InputError | prestress | add a load, or leave pre-stress out |
| `prestress_contact` | NotSupportedError | prestress | bond the contact |
| `prestress_nonlinear_state` | NotSupportedError | prestress | the stress is that of the linear static solve |

Not in this batch, and what a user meets when asking:

| Asked for | Answer |
|---|---|
| Iterative solver in a nonlinear run | `linsolve.REFUSED_BACKENDS`: `pcg_amg` as today, `pcg_two_level` with the same reason (one new entry) |
| Route in an eigen, transient or thermal stress study | `no_solver_fits` with `details["low_memory"]["reason"]` and a sentence |
| Eigensolver on the card | not offered; no key names it |
| Complex matrices | refused by the matrix checks of the front door as today |
| 64-bit indices | the existing size errors of cuDSS assembly and of MUMPS and CHOLMOD; they are no memory codes and do not open the route |
| AMGCL, STRUMPACK, PARDISO | unknown linear solver, as today |

Thermal stress is excluded for now because one solver object there serves two systems of different size, so it cannot yet hand over the right
coarse space. The matrix would be suitable.


## Work packages

They share no file. Neither edits an existing test. New test files have names that no other folder uses.

### Package A: route, iterative solvers, cuDSS options

Files:

| File | Change | Size |
|---|---|---|
| `src/fea/solvers/low_memory.py` (new) | `LowMemory`, when the route opens, final errors | about 200 lines |
| `src/fea/solvers/options.py` (new) | table, validation, arguments for the solvers | about 150 |
| `src/fea/solvers/gpu/two_level.py` (new) | `TwoLevelSolver`, its loop | about 300 |
| `src/fea/fem/coarse.py` (new) | `coarse_space` | about 80 |
| `src/fea/solvers/api.py` | two arguments, `attempts` with code and bytes, the route after `_advance`, `stats["low_memory"]`, a coarse space for the availability probe | about 150 |
| `src/fea/solvers/base.py` | entry `pcg_two_level` in `SOLVER_FACTORIES` | 1 |
| `src/fea/solvers/gpu/factorization.py` | hand on `nd_levels`, `use_superpanels`, the hybrid limit; limit below the minimum; hints | about 50 |
| `src/fea/solvers/gpu/_cudss.py` | hint | few |
| `src/fea/solvers/oracle.py` | hint | few |
| `src/fea/nonlinear/linsolve.py` | one entry in `REFUSED_BACKENDS` | 1 |

Order: options and hints, then the attempt records, then the route with `pcg_amg` alone, then `pcg_two_level`. After each step the tests named under
the gates pass, so work can stop at any point.

Tests and their references:

| File | What | Reference | Gate |
|---|---|---|---|
| `tests/fem/test_coarse_space.py` | a linear field passes exactly; identity at the corners; fixed, roller, oblique, tied, heat | hand computation | 1e-12 |
| `tests/solvers_gpu/test_two_level.py` | bar in tension, displacement F L / (E A), nu = 0 | closed form | 1e-9 |
| same | block, plate 1/100, nu 0.499, bent shells of 1 and 5 mm, tied; the shells at n = 156,960, where the first loops failed | CHOLMOD | displacement 1e-8; bent shell and plate 1e-6 |
| same | iteration counts | the numbers above | at most 1.5 times |
| same | a residual that CG claims and the true one denies | residual computed with NumPy | the true one is reported |
| same | iteration limit 5: a named stop, no answer | - | code |
| `tests/solvers/test_low_memory_route.py` | block with the two limits: which solver answers, the record of why | CHOLMOD without limits | 1e-8 |
| same | limits so small that nothing fits: `no_solver_fits`, every number in it | the estimates of the solvers | exact text parts |
| same | rod with a film, steady heat, one-dimensional | closed form | 1e-8 |
| same | not opened: indefinite, singular model, "eigen", "off", nothing passed | - | codes; `superlu_refused` for "nothing passed" |
| same | the stand-ins of the table above | - | same record as the limits |
| same | without `low_memory`: constructor arguments and pool key equal to today's | recorded arguments | equal |
| `tests/solvers/test_solver_options.py` | each key: value, refusal, where it arrives | - | exact |
| `tests/solvers_gpu/test_cudss_options.py` | deterministic: two factorisations | each other | bit for bit |
| same | hybrid with a limit: estimate below the limit, answer | MUMPS | 1e-9 |
| same | conflict, limit below the minimum | - | codes |

Existing tests to run: all of `tests/solvers`, `tests/solvers_gpu`, `tests/fem_matfree`, `tests/fem/test_ties_*.py`, `tests/nonlinear/test_session_solve.py`,
`tests/studies/test_run_dispatch.py`, `tests/studies/test_preflight_settings.py`, `tests/studies/test_preflight_gaps.py`. These pin what is near:
`test_api_solve_linear.py::test_backend_chain_order` and `::test_available_backends`, `test_worker_pool.py` (`superlu_refused`, pool keys),
`test_solver_stats_contract.py` (keys every solver must report: `TwoLevelSolver` has to meet it).

### Package B: modal with pre-stress

Files:

| File | Change | Size |
|---|---|---|
| `src/fea/fem/prestress.py` (new) | Kg + Kp on the unknowns, refusals | about 150 lines |
| `src/fea/solvers/prestress.py` (new) | stability check, modes | about 150 |
| `src/fea/ccx/steps_linear.py` | static step before the frequency step when `getattr(study.modal, "prestress", False)` | about 40 |
| `src/fea/ccx/solve.py` | `loads_ignored` only without pre-stress; stop at a first eigenvalue not above zero | about 30 |

With `getattr` the CalculiX path works on the day the study contract gets the field, and does nothing before.

Tests and their references:

| File | What | Reference | Gate |
|---|---|---|---|
| `tests/solvers/test_prestressed_eigen.py` | two masses on springs with added stiffness | hand computation | 1e-12 |
| same | negative w^2: refused, with a solver that counts and one that does not | hand computation | code |
| same | the 1.05 load case, on which `eigen.modal` alone gives 51.28 Hz | sign of the closed form | code |
| `tests/fem/test_prestress.py` | pinned beam: (f/f0)^2 - 1 = N/Ncr for modes 1 and 3, five loads | closed form 1 | 2e-3 |
| same | pinned beam, f at N >= 0 | closed form 1 | 1e-3 |
| same | plate, change with load | closed form 2 | 4e-3 in f |
| same | clamped beam pulled by a prescribed displacement | closed form 3 | 3e-3 |
| same | the way to zero at the buckling load | w^2 proportional to 1 - t | 1e-5 at t = 0.999 |
| same | a load that vanishes gives the unloaded frequencies | `eigen.modal` | 1e-9 |
| same | tied column against one mesh | the untied model | 1e-2 |
| `tests/ccx/test_prestressed_frequency.py` | beam in tension and compression; small axial, bending and pressure loads; prescribed displacement | CalculiX 2.24, same mesh | 5e-5; prescribed displacement 5e-4 |
| same | deck text without the field is unchanged | text of today's writer | equal |

The tied-column gate is a guess and not a measurement; the builder measures the difference at no load first and sets the gate from it.

Existing tests to run: `tests/solvers/test_eigen.py`, `tests/fem/test_geometric_buckling.py`, `tests/fem/test_ties_eigen.py`, all of `tests/ccx`,
`tests/studies/test_run_modal.py`, `tests/studies/test_run_buckling.py`, `tests/nonlinear` tests of the follower pressure. `test_run_modal.py::test_loads_are_noted_and_not_used`
pins that loads do nothing by default; it must pass unchanged.

### Effort and risk

Package A is the larger one, about 950 lines of source and as much of tests. Its risk sits in `api.py`, which every linear study uses; the pool-key
test and the pinned tests cover it. Package B is about 370 lines of source. Its risk is low: the two new files are used by nobody until the patch
lands, and the prototypes already match closed forms and CalculiX. The two can be built at the same time.


## Risks and what is not settled

1. **The route may hardly ever run on this machine**, by the extrapolation above only beyond about 4 million unknowns. It was not tried there. Host
   assembly, stress recovery and the 32-bit limits may fail before the solver does.
2. **Order of host direct and card iterative solvers.** `pcg_two_level` is much faster than CHOLMOD on compact parts. Putting it first changes who answers studies that
   run today, within the tolerance but not bit for bit. Owner's decision.
3. **Very thin plates.** 3,230 iterations at 1/1000. At a much larger n the limit of 5,000 may be reached; the run then stops by name after
   `pcg_amg` has tried as well. Not measured.
4. **The gain of 1e-5 per pass** was chosen on the models above. A part that still stagnates is not accepted: `pcg_amg` tries next, and if it fails too the run
   stops by name. `pcg_amg` met the rule on all three bent shells and the plate, in 8 to 28 s.
5. **Cancelling.** The front door has no way to ask for a cancel during a solve. A `pcg_amg` solve of minutes cannot be stopped in between. Today's
   factorisations have the same limit.
6. **Kernel times on the display card.** One product with a matrix of 0.5 GiB takes milliseconds. Not measured beyond 1.15 million unknowns.
7. **Follower pressure as the default** gives a loaded part another frequency than its buckling study suggests, because `run_buckling` keeps pressures dead.
   A pressure load can thus reach the buckling factor of that study without the frequency reaching zero. The note must say this. Whether buckling
   should follow is a question for the owners.
8. **Large static displacement.** Matrices on the unloaded shape cost up to 0.12 % at 3 % displacement [run]. At 11 % (pressure on the top
   face, 45 mm of 400 mm) it was 1.4 %, there with a dead pressure, so part of that is the load. The record holds displacement over size, and the study layer warns above 1 %.
9. **Hybrid memory without a limit when the card is really short** was not tried.
10. **Single-precision coarse factor.** Where the coarse matrix breaks down in single precision, the coarse factor takes twice the memory.


## Patch for the owners of other folders

Nothing here is needed for the packages to pass their own tests. Without it no study reaches the new functions.

### src/fea/studies/extras.py

    from fea.solvers.options import SOLVER_OPTIONS          # imports nothing itself
    LINEAR_OPTIONS = {<the entries of today>, **SOLVER_OPTIONS}
    _LINEAR_ONLY = {<the entries of today>, "low_memory_route": ("static", "thermal")}

`import fea.solvers` loads neither NumPy nor a solver today (checked), so this import stays light as long as `options.py` imports nothing.

### src/fea/studies/inhouse.py

1. `EXTRA_DEFAULTS`: add `**{key: default for key, (default, _) in SOLVER_OPTIONS.items()}`.
2. `option_problem`: first line `if name in SOLVER_OPTIONS: return options.problem(name, value)`.
3. `fea.studies.run.supported` asks `options.problems(study.solver.extra)`, so that a bad value or a conflict is refused before the run.
4. `GPU_BACKENDS = frozenset({"cudss", "pcg_two_level"})`.
5. `StudySolver.__init__`: new argument `low_memory: LowMemory | str | None = None`, kept as `self.low_memory`.
6. `StudySolver.factorize`: pass on

        route = "off" if self.run.option("low_memory_route") == "off" else self.low_memory
        given = {k: v for k, v in options.extra.items() if k in SOLVER_OPTIONS and k != "low_memory_route"}
        factorize(..., low_memory=route, solver_options=given or None)

   and give the near-null space also when it is not named: the `LowMemory` object holds it as a callable, so nothing is computed
   unless the route runs.
7. `_record_solve`: `if stats.get("low_memory"): record["low_memory"] = stats["low_memory"]`.
8. `solver_check`: when a record has `low_memory`, the status is at least "info" and the message gains one sentence: which solver answered, that no factorisation
   fitted, iterations and true residual.

### src/fea/studies/inhouse_structural.py

1. `_solve_static`: `low_memory = "eigen" if keep else LowMemory(near_nullspace=lambda: _near_nullspace(run, constraints), coarse_space=lambda:
   coarse_space(mesh, getattr(constraints, "F_k", constraints.T), 3))`.
2. `run_modal`: `low_memory="eigen"`. `run_thermal_stress`: `low_memory="thermal_stress"`.
3. `run_modal` with `study.modal.prestress`: raise the first of `prestress.refusals(study)`; `_solve_static(run, keep=True, precision=eigen_precision(run), end=0.35)`;
   `_, stress_ip, _ = _stresses(run, static.u, run.rule["geometric"])`; `prestress_stiffness(...)`; `prestressed_modal(static.K_ff, added.matrix, M_ff, ...,
   solver=static.solver, static_factor=static.factor)`. The rest of the function stays. Leave out the notes "loads are not used" and "prescribed displacements are
   held at zero". Add `summary["prestress"]` as `run_buckling` does, the equilibrium check, and the notes on pressure and displacement.
   Without the field the function stays as it is, line for line.

### src/fea/studies/inhouse_thermal.py

In `run_thermal`, after the system is assembled:

    if transient:
        route = "transient"
    else:
        free = np.setdiff1d(np.arange(system.n), system.fixed)
        unknown_map = sp.csr_matrix((np.ones(free.size), (free, np.arange(free.size))), shape=(system.n, free.size))
        route = LowMemory(near_nullspace=lambda: np.ones((free.size, 1)), coarse_space=lambda: coarse_space(mesh, unknown_map, 1))
    solver = StudySolver(run, low_memory=route)

The steady solve with radiation calls the solver once per Newton step with the same unknowns, so the same object serves all steps. That case was not run; until
it is, pass "radiation" when `system.nonlinear`.

### src/fea/core/study.py

1. `ModalOptions`: `prestress: bool = _added(False, description="Find the frequencies of the part under the study's loads: a static solve first, then the modes with its
   stress. Default: false, the unloaded part.")`. `_added` keeps the dump of every stored study unchanged.
2. `SolverOptions.linear_solver`: name `pcg_two_level` ("iterative, on the GPU, little memory") beside `pcg_amg`.

### src/fea/studies/preflight.py, assumptions.py, describe.py, run.py

1. `preflight._GPU_SOLVERS = ("cudss", "pcg_two_level")`.
2. The check of `solver.tolerance` and `_reads_tolerance` treat `pcg_two_level` like `pcg_amg`.
3. A finding when `cudss_*` keys are given and the solve surely runs on the host.
4. `assumptions.py`: the name of the new solver in the table that holds "conjugate gradients with algebraic multigrid"; for modal with pre-stress the entries
   "linear static state", "pressure follows the surface" and "matrices on the unloaded shape", and not the entry that loads are ignored.
5. `run.supported`: ask `prestress.refusals(study)`.

### Tests of those owners

`tests/studies/test_preflight_settings.py::test_the_tables_hold_every_option_of_every_engine_with_its_default` compares `LINEAR_OPTIONS` with `EXTRA_DEFAULTS`: both change
together. It also asks that every description ends with a full stop and has fewer than 260 characters; `SOLVER_OPTIONS` keeps to that.


## Amendments

Written on 2026-12-25 after an attempt to break the design. Where an entry disagrees with the text above, the entry holds; the text above
is left as it was. [run] means measured on this day with throwaway scripts on models of 2,000 to 203,401 unknowns; [read] means read in the
code; [not run] means neither. No memory was filled on purpose.

### A1 (2026-12-25). The host limit does not work like the card limit: a limit above the free memory switches the guard off

* **Wrong above:** "There the limit is one side of `min(free, limit)`" (How the route is tested). True for `GpuFactorization._check_memory`. False for
  `oracle_worker._check_memory`, whose lines are `if limit_bytes is None: ... limit_bytes = MEMORY_GUARD_FRACTION * avail`: a given limit replaces the look at the free memory.
* **Evidence [run]:** with the memory query replaced by "10 GB free", a need of 50 GB is refused without a limit and **goes ahead with a limit of 60 GB**.
  So `cpu_solver_memory_limit_gib = 200` on a busy machine would fill it.
* **Change:** `oracle_worker._check_memory` takes the smaller of the given limit and the guarded free memory. Without a limit nothing changes.
  **`src/fea/solvers/oracle_worker.py` joins package A.** Test in `test_solver_options.py`: the query replaced by a small number, a limit above it, refused with `out_of_memory`.

### A2 (2026-12-25). A shortage hides a model that is not held; the route needs its own check

* **Wrong above:** point 4 of "When it is taken" relies on a direct solver having said `not_positive_definite`. All three check memory before any number
  is factored, so when all are refused for memory nobody has looked at the matrix.
* **Evidence [run]:** block free to slide in x, n = 203,401, limits of 0.2 GB: cudss `gpu_out_of_memory`, cholmod and mumps `out_of_memory`, superlu held back.
  No attempt says that the model is loose, so all four conditions hold. The iterative solvers then answer:

| Matrix | Two-level, coarse factor mixed | Two-level, coarse factor double | pcg_amg |
|---|---|---|---|
| Slides in x, n = 2,025 / 14,161 / 71,485 | **converged**, 14 to 15 iterations | breakdown | **converged**, 24 to 26 |
| Slides in x, n = 203,401 | **converged**, 14 | **converged**, 14 | **converged**, 31; largest value 2.6e-8 where the others give 5.0e-9 |
| Free block, balanced or not | breakdown | breakdown | not converged, `indefinite` |
| One of two bodies loose, no load on it | breakdown | breakdown | **converged**, 21 |
| One of two bodies loose, balanced load on it | breakdown | breakdown | not converged |

  Double precision in the coarse factor is therefore not enough, and falling on from a coarse breakdown to `pcg_amg` turns a caught error into an answer.
* **Change 1, the check.** Before the first step of the route, for each connected component of the graph of A (`scipy.sparse.csgraph.connected_components`), with
  B the near-null vectors on that component and D the diagonal of A: the smallest eigenvalue of B^T A B against B^T D B (columns scaled, dependent ones dropped).
  Below 1e-14: stop with **`low_memory_not_held`** (`SolverError`, hint: check the supports), no iterative solver runs. Measured [run]:

| Model | Smallest ratio |
|---|---|
| Free block; loose body; block sliding in x at 14,161 and 203,401 unknowns | at most 7e-17 in size, either sign |
| Held block / tied pair | 2.8e-3 / 2.5e-3 |
| Held beam 1:1000 | 3.2e-11 |
| Held plate, thickness 1/1000 and 1/10,000 | 1.9e-10 and 1.9e-12 |

  Per component matters: over the whole model the loose-body case reads 2.1e-3 and passes. It took 0.5 s at 203,401 unknowns. The route therefore needs `near_nullspace`
  even when only `pcg_two_level` could run; without it the route is not possible, by name.
* **Change 2.** A breakdown of the coarse factor (`factorization_breakdown`, `not_positive_definite`), `indefinite` from either loop: the route **ends** with
  `low_memory_not_converged` and that reason. It does not go on to `pcg_amg`. Only "does not fit", "unavailable", `max_iterations` and `stagnated` go on.
* **Not covered:** a part that hangs on an edge or a point (a hinge) is one component and its motion is not in B. The coarse factor may or may not see it. Studies are stopped
  earlier by `build_constraints` (`unconstrained`) [run]; a direct caller of the front door is not.
* Tests in `test_low_memory_route.py`: the sliding block and the loose body, both with small limits, both `low_memory_not_held`.

### A3 (2026-12-25). A breakdown in single precision disappears behind the shortage that follows it

* **Evidence [run]:** plate of thickness 1/2,000 to 1/3,300. Without a limit the fp32 factor breaks down and the fp64 factor answers. With a limit of 1.4 times the need of the
  fp32 factor the only thing reported is `gpu_out_of_memory`; the breakdown is in no field of the error.
* **Change:** `GpuFactorization._escalate` adds `escalated_from` and `escalation_reason` to the details of the error it lets through, and the attempt record copies them.
  The route still opens (that plate is a sound model), and the check of A2 decides. The hint for this case must not say "precision='mixed'", which is what just failed.

### A4 (2026-12-25). Indefinite and unsymmetric matrices: what refuses them, and what does not

* **[run]** K - s M for a held beam, s from 0.99 to 3 times the first eigenvalue. Below the first eigenvalue both loops answer correctly (SPD). From 1.01 on, both stop:
  the two-level loop by `indefinite` at 1.01 and 1.05, by a coarse breakdown at 1.5 and 3; `pcg_amg` returned `converged=False`. At 1.01 and 1.05 the coarse matrix is still positive
  definite, so only the test on p.Ap catches them. That test must stay in both the inner and the outer loop.
* This is luck of the Krylov space and not a proof. The guard is the caller's flag: the route opens only for `symmetric=True` **and** `positive_definite=True` as passed, never as guessed.
  The shifted eigen matrix and `nonlinear/linsolve._solve_cpu` pass `positive_definite=False`, and nonlinear runs pass no `LowMemory` [read]. Test: with a `LowMemory` object
  and either flag false, no iterative solver is constructed.
* The route cannot loop: `_advance` walks the chain once by index, and the route's steps come after the last entry, each at most once.
  Rule that the design lacks, for `FactoredSystem.refactorize` (radiation, one call per Newton step): when the route's solver is current, prepare the same solver for the new values,
  with the check of A2; if that fails, end by name. Do not start the direct chain again.

### A5 (2026-12-25). `_unavailable` also covers "too large for 32-bit indices"

* **Wrong above:** "they are no memory codes and do not open the route" (64-bit indices). `api._unavailable` is true for every `NotSupportedError`, so such an attempt is
  recorded as "unavailable" and point 4 lets it pass. Together with one real shortage the route opens [read].
* **Change:** this is the right behaviour, so the sentence changes and not the code: alone it does not open the route, beside a shortage it does. The two-level matrix then has the same
  index limit; `TwoLevelSolver` must refuse by name a matrix whose entry count does not fit 32-bit indices on the card.

### A6 (2026-12-25). Accuracy: the tolerance is enough for peak stress, but a looser study value is not

Peak von Mises stress over all integration points, and the largest difference at any point over that peak, against cuDSS (mixed, refined). The last column is the same number for CHOLMOD, i.e. how far two direct
solvers differ [run]:

| Model (n) | Iterations | Reported / recomputed residual | Largest displacement | Peak stress | Any point | CHOLMOD, any point |
|---|---|---|---|---|---|---|
| Plate 1/100 (58,320) | 74 | 8.8e-8 / 9.0e-8 | 5e-10 | 8e-10 | 1.2e-9 | 7.1e-9 |
| Plate 1/1000 (58,320) | 4,099 | 6.9e-3 / 6.9e-3 | 1.6e-5 | 1.7e-5 | 1.8e-5 | 1.4e-5 |
| nu 0.4999 (45,000) | 519 | 2.5e-9 / 2.5e-9 | 6e-13 | 4e-12 | 1.3e-11 | 2.0e-11 |
| Tie, equal stiffness (48,552) | 38 | 4.3e-11 / 4.3e-11 | 2e-13 | 1e-12 | 4.7e-12 | 1.3e-12 |
| Tie, loaded part 1e6 times softer | 16 | 3.5e-11 / 3.5e-11 | 6e-14 | 1e-12 | 3.7e-12 | 5.8e-14 |
| Tie, loaded part 1e6 times stiffer | 201 | 7.8e-7 / 8.2e-7 | 1e-8 | 9e-9 | 4.4e-8 | 5.7e-8 |
| Block pulled by a prescribed displacement (43,125) | 13 | 1.1e-11 / 1.1e-11 | 0 (prescribed) | 2e-11 | 1.4e-10 | 4.7e-14 |
| Plate 1/200 bent by a prescribed displacement (58,077) | 142 | 4.7e-11 / 4.7e-11 | 0 (prescribed) | 2.4e-7 | 7.5e-7 | 2.9e-7 |

* `pcg_amg` with rigid-body modes on the same models: 21 to 239 iterations, peak stress within 1e-7 on six of them; nu 0.4999 took 950 iterations; the plate of 1/1000 did **not** converge in 1,000
  (displacement wrong by 4.6 %, peak stress by 6 %) and says so. "`pcg_amg` met the rule on ... the plate" (risk 4) holds for 1/100 only.
* **The study's tolerance must not loosen the route.** On the prescribed plate 1e-8 gives 7.8e-5 at a point and 1e-6 gives **1.2e-3 in the peak and 7.6e-3 at a point**. A user who loosened
  it for a direct solve did not ask for that. **Change:** in the route the tolerance is `min(solver.tolerance, 1e-10)`. A solver named by the user keeps the user's number.
* The iteration limit is close: 4,099 of 5,000 on the plate of 1/1000. The outcome above it is a named stop. The limit stays.
* **What the result says is not enough to grade it.** `stats["low_memory"]` also needs `accepted_by` ("residual" or "backward_error"), `tolerance`, `backward_tolerance`, `iteration_limit`, `unknowns`,
  `rigid_energy` (the ratio of A2) and `coarse_escalated_from`. Without `accepted_by` a grader sees a relative residual of 7e-3 on the thin plate and cannot tell a sound answer from a bad one.

### A7 (2026-12-25). Details of `api.py` that the builder would trip over [read]

* `FactoredSystem._solve_current` calls `solve_refined` when a factorization has it, with `maxiter=max_refinement_iterations` (50) and a tenth of the tolerance. `TwoLevelFactorization` must
  **not** offer `solve_refined`; it reports through `last_info`, as `AmgFactorization` does. The label there is fixed text, `f"fp64-amg-{info.method}"`: it must come from the solver.
* `maxiter` is in neither `_wanted` nor `_cpu_wanted`. "Up to 1,000 iterations" needs a new argument that only the route passes. `near_nullspace` is read at construction, so
  the callable is evaluated just before `pcg_amg` is built.
* The numbers have two names: `needed_bytes` / `available_bytes` (card) and `estimate_bytes` / `limit_bytes` (workers); a failure while preparing and `ALLOC_FAILED` have none. `_record` maps them to the first pair and leaves them out
  when unknown. `no_solver_fits` must be able to say "did not fit" without a number.
* New keys of an attempt appear only when there is something to say: `tests/solvers/test_worker_pool.py` compares a whole attempt with a dict of four keys.
* `available_backends()` builds every entry of `SOLVER_FACTORIES` and solves a small system. `pcg_two_level` has no coarse space there; the probe needs one (the identity will do) or the solver shows as broken.

### A8 (2026-12-25). cuDSS options [run], block, n = 70,644

| Setting | Three runs bit for bit equal | Card memory used, GiB | Difference from the normal answer |
|---|---|---|---|
| default | **no** | 0.55 | 1e-13 between two runs |
| deterministic; same with emulated; same with double | yes; yes; yes | 2.10; 4.01; 3.92 | 9e-13 to 1.6e-12 |
| hybrid, no limit | no | 0.55 | 9e-14 |
| hybrid, limit 5 % above the minimum | no | 0.39 | 1.4e-13; factor 1.7 s instead of 0.24 s |
| hybrid, limit 0.6 of the minimum, given to cuDSS only | - | - | `cudss_error`, INVALID_VALUE |
| the same, also given as `memory_limit_bytes` | - | - | `gpu_out_of_memory` with both numbers, before the factorisation |
| deterministic and hybrid | - | - | `cudss_error`, NOT_SUPPORTED |

* **The default is not repeatable bit for bit today**, so "defaults unchanged" cannot be tested on answers. It is tested on the arguments that reach the solver's constructor and on the pool key, as the route test already plans.
* **`cudss_limit_below_minimum` is dropped.** The key feeds both limits, and `_check_memory` then already refuses with the minimum and the limit. The code is a memory code, so it opens the route, which is right.
  Its hint must not offer hybrid memory when it is on.
* The keys reach the coarse factorisation of `pcg_two_level` as follows: the memory limit yes; deterministic yes (then the loop repeats too, if its sums do: to be tested, not promised); hybrid no.
* Hybrid memory puts the factor into host memory and nothing looks at that side. **Change:** with hybrid memory on, `_check_memory` compares `hybrid_max_host_bytes` with nine tenths of the free host memory and refuses with `out_of_memory`.
* The text of `deterministic` in `factorization.py` says that it costs time only: correct it (3.8 times the memory used here, 4.5 times the estimate).

### A9 (2026-12-25). CalculiX with pre-stress: a frequency bound hides a buckled state

* **Wrong above:** "a first eigenvalue at or below zero raises `prestress_beyond_buckling`". With any bound on the frequency CalculiX leaves the negative ones out, and the first row is a healthy mode.
* **Evidence [run]**, two-step deck through `run_ccx_study`, pinned beam at 1.05 times buckling. The true first eigenvalue is -4,423:

| Study | What comes back |
|---|---|
| no bound | mode 1 at 0 Hz, 51.28 Hz, 394.9 Hz, 610.3 Hz |
| `min_frequency` 10 | 51.28 Hz first, one warning about the bound |
| only `max_frequency` 5000 | 51.28 Hz first, **no warning at all** (the writer puts 0 as the lower bound) |
| 30 times buckling, `min_frequency` 10 | **a finished result with the static step and no mode** |

* **Change:** with pre-stress `frequency_step` writes no bounds. `solve.py` first reads the lowest eigenvalue (from the `.dat` table; the `.frd` value is 0) and stops at or below zero, then drops the modes outside the bounds and keeps their numbers. No mode at all is an error.
  Tests: the four rows above.
* The rest holds [run]: at 2 and -0.5 times Ncr the four modes agree with the program within 6e-6; without PERTURBATION the unloaded 46.885 Hz comes back; a run takes 0.2 to 0.6 s.
* `steps_linear._warn_ignored(loads=True)` also says that loads are ignored: condition it like `loads_ignored`.
* Temperature loads: `buckling_step` refuses them on this path. The pre-stress deck refuses them too, by name, until one case has been compared [not run].

### A10 (2026-12-25). Pre-stress in the program: sign, closed forms, stability

* **Confirmed [run]:** closed forms 1 and 2 derived again and evaluated by hand code: f0 = 46.9066 Hz, Ncr = 41,452.3 N, plate 60.0991 / 65.1832 / 82.4416 / 54.5432 Hz at 0 / 0.2 / 1 / -0.2 MN/m. Form 3 checked against
  200 beam elements written for this purpose: 106.332, 113.877, 139.679 and 98.147 Hz, equal to the roots of the equation to 1e-4 Hz. The sign is right: compression lowers the first frequency, w^2 falls as 1 - t down to t = 0.9999
  of the factor of `eigen.buckling`. Beyond it, at 1.05, `eigen.modal` gives 51.28 Hz with `converged=True` and no note, so the check is indispensable.
* **Gate of the pinned beam.** "2e-3" fails as it stands: for mode 3 the relative difference is 8.3e-3 (shear, not an error), and at N = 10 Ncr the absolute one is 9.2e-3. Measured for modes 1 and 3 at five loads, the difference is 9.2e-4 of N/Ncr. **Gate: absolute difference of
  (f/f0)^2 - 1 from N/(n^2 Ncr) at most 2e-3 times |N|/Ncr.**
* **Tied column, measured** (20 mm square, 0.4 m; halves 2x2x10 and 3x3x14 against one mesh 2x2x20; no load, Pcr, -0.5 Pcr): frequencies differ by at most 1.6e-4, load factors by 1.1e-4. On twice finer meshes 1.2e-5. **Gate 5e-4 instead of 1e-2.**
* **Pure tension.** The buckling search then returns **no factor and `converged=False`** [run], and raises `invalid_input` when Kg is exactly zero. Read naively both would refuse every part in tension on the SuperLU path. Rule: ask for the count of negative pivots first, from MUMPS, else a CHOLMOD
  factorisation of K + Kg + Kp (success proves a stable state). Only when neither is installed use the buckling search: Kg + Kp zero is stable; a converged factor above 1 is stable, at most 1 is not; no factor is stable only
  when Kg + Kp has no negative eigenvalue of its own; everything else is `prestress_not_verified`.
* **`prestress_at_buckling` is not "within about 1e-6 of buckling".** The rigid flag compares energies and fires early on slender parts [run]: at length over depth 1,000 it fires at 0.9 Ncr (true 0.74 Hz), at 3,000 already without load (true 0.78 Hz).
  The stop stays, since 0 Hz would be wrong, but the message says that the remaining stiffness is below what double precision resolves for so slender a part, and gives the lowest load factor when known. It must not claim 1e-6.

### A11 (2026-12-25). The split

No file is in both lists, all are in the folders of this stream, and no new test file has a name that exists anywhere under `tests`. The packages can be built at the same time. Changes to the lists:

* Package A gains `src/fea/solvers/oracle_worker.py` (A1). `low_memory.py` also holds the check of A2 and the memory check of `pcg_amg`; `cpu.py` stays untouched.
* Package B keeps its four source files; the two CalculiX ones grow by the bounds of A9.
* Package B calls `api` and `eigen` and must not pass `low_memory`: its tests then do not depend on the state of package A.
* `test_low_memory_route.py` needs more than 100,000 unknowns, or SuperLU answers; or it replaces `api.SUPERLU_FALLBACK_MAX_DOFS` by a small number.

### A12 (2026-12-25). Found on the way, for the owners; not part of the batch

* The direct card solver accepts singular matrices today. Free block, unbalanced force: `cudss` in mixed precision returns `converged=True` with a relative residual of 1.3 and displacements of 1e5 m, because the componentwise backward error is 1e-15; SuperLU does the same.
  CHOLMOD and MUMPS refuse. Studies are protected by `unconstrained`, direct callers of the front door are not. The check of A2 would catch it at small cost.

### Still open

1. Hinges (A2), and the check of A2 for steady heat, where the constant vector meets very small film coefficients [not run].
2. The route above 1.15 million unknowns, and any real shortage. Unchanged from above.
3. Whether the two-level loop repeats bit for bit with the deterministic key (A8).
4. Temperature loads as pre-stress in CalculiX (A9).
5. Owners' decisions: order of host direct and card iterative solvers; follower pressure in buckling; A12.

## As built: packages A and B, the review and the repair

Built after `e9066e7` by two builders working beside each other, read by one reviewer who could not edit, then repaired.

### What exists now

- **The route.** `fea.solvers.api.factorize` and `solve_linear` take `low_memory` (a `LowMemory` object, or a word that says why the
  route is not open: `eigen`, `transient`, `thermal_stress`, `radiation`, `off`) and `solver_options`. When every direct solver has run
  out of memory and the caller says the matrix is symmetric and positive definite, the route checks that every connected part is held
  (`rigid_energy`), then tries `pcg_two_level` on the card, then `pcg_amg` on the host. It ends in an answer that met its tolerance,
  or in `no_solver_fits` (needed and available bytes for each solver) or `low_memory_not_converged`. No result that missed its
  tolerance is returned. Without `low_memory` everything behaves as before, `superlu_refused` included. A solver that is named with
  `fallback=False` stays the only one.
- **The two-level solver** (`fea.solvers.gpu.two_level`, coarse space in `fea.fem.coarse`): conjugate gradients on the card with a
  polynomial smoother and a small cuDSS factor on the corner nodes. It accepts on the true residual or the componentwise backward
  error, never on the residual that the iteration claims. Named without a coarse space it is refused (`coarse_space_missing`) and no
  other solver answers in its place. Nonlinear runs refuse it by name, as they refuse `pcg_amg`.
- **The options** (`fea.solvers.options.SOLVER_OPTIONS`): eight keys, checked by name and value, handed to cuDSS, the two-level
  solver, MUMPS, CHOLMOD and `pcg_amg`. Deterministic mode together with hybrid memory is refused; pivot settings and emulation bits
  are refused by name. With no key given the constructor calls are the same as before.
- **Modal with pre-stress** (`fea.fem.prestress`, `fea.solvers.prestress`): `(K + Kg + Kp) x = w^2 M x`, the pressure following the
  surface by default as in CalculiX. A stability check comes first (negative pivots of the loaded stiffness; where no solver counts
  them, the buckling factor): a part loaded beyond buckling is refused (`prestress_beyond_buckling`), where plain `eigen.modal`
  returned 51.28 Hz as converged. On the CalculiX path: `*STATIC`, then `*FREQUENCY` in a perturbation step, with the same refusal.
- **From the friction batch:** the advice to use the in-house contact is now given for frictional studies too (`fea.ccx.solve`).

### Measured

- Two-level solver against CHOLMOD at about 100,000 to 157,000 unknowns, iterations as the largest of four runs in the default mode
  (gate 1.5 times the design number): block 15 (22.5), plate 1/100 64 (82.5), nu 0.499 190 (346.5), bent shell 1 mm 74 (130.5),
  bent shell 5 mm 37 (70.5), tied blocks 15 (66). Displacement errors 1e-12 to 2e-8 against gates of 1e-8 and 1e-6.
- Card memory of the two-level solver without its coarse factor: about 1.2 sizes of the matrix (6.6 before the repair, when the
  product `P^T A P` was formed on the card). `cudss_memory_limit_gib` covers the whole solver on the card, the coarse matrix
  included; the host side is checked against the free host memory.
- Plates thinner than 1/1000 do not converge within 5,000 iterations and stop by name (`low_memory_not_converged`).
- Pre-stress against closed forms: pinned beam 1.0e-3 of the load term (gate 2e-3), plate under edge load 2.3e-3 (gate 4e-3),
  clamped beam pulled by a given length 1.5e-3 (gate 3e-3). Against CalculiX at small loads: 2e-7 to 1.2e-5 (gate 5e-5).
- The step text of eight other study kinds is the same as that of the committed CalculiX writer.

### Not measured

A real shortage of memory (forbidden on this machine; limits and stand-ins were used), anything above 157,000 unknowns with the
finished code, a worker ended by the operating system (`oracle_worker_lost` does not open the route), steady heat with radiation
through the route. By the design's extrapolation an idle machine of this size needs the route only above about 4 million unknowns.

### The review

Nine findings, two must fix. (1) The new name `pcg_two_level` in the table of solvers made the study layer accept it, and the direct
solvers then answered silently in its place; now refused by name. (2) The iteration gate held only in deterministic mode: the plate's
first pass ended at a backward error of 1.3e-14 to 1.7e-14 against a limit of 1e-14 and a whole second pass followed; a pass that ends
within ten times the limit is now continued, and the gate is asserted in the default mode. Also repaired: the memory peak above; hints
that named study keys no study reads yet (they say `solver_options` until the owners' patch lands; one constant,
`fea.solvers.options.OPTIONS`); errors of the caller's own functions no longer read as a shortage of memory; hints that follow the
reason; units in messages.

### Left open

- No study reaches the route, the options or the pre-stress yet. All three need edits in folders of other streams; the exact
  changes are under "Patch for the owners of other folders" above and in the commit message.
- Until that patch lands, `fea.studies.preflight` accepts the name `pcg_two_level` (it reads the table of solvers), and the run then
  refuses it.
- The repair was checked by its author only.
- Owner: may `pcg_two_level` run before the host direct solvers (about 9 times faster than CHOLMOD on the block, but answers of
  today's studies would change in the last digits)? Should buckling let the pressure follow, as pre-stressed modal does?
- A temperature change as the load behind the frequencies is refused on the CalculiX path; in-house it was checked by a throwaway
  script only.

Whole suite on the finished tree: 11135 passed, 5 skipped, 1 xfailed, 4 failed (before: 10897 passed). The four failures are the old ones
in `tests/core` and `tests/interfaces`, which belong to another stream and failed the same way before this batch.

## As built: the third look (repair after `4b8a5fe`)

- `cudss_nd_levels` takes 2 to 20. On 882 unknowns 8 to 22 levels take 3 to 4 s, 24 take 6.5 s, 26 take 19 s, and 28 about a minute
  and more than 2 GB of host memory; 2, 3, 20 and 28 give the right answer.
- A setting that cuDSS refuses is an engine error with the name of the setting. Options that are no mapping are an input error.
- The memory of the two-level solver is counted with the coarse matrix and 22 work vectors (measured 20.1 to 21.6). The product on the host
  asks for 1.3 times the matrix first (measured 1.14 to 1.21). A coarse factor that does not fit is told with the need of the whole solver.
- The check that every part is held uses one pass (a second one changed held values by 1e-7 at most). When the host has no memory for it the
  route ends by name.
