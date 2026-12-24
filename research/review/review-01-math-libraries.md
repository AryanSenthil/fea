# Review 01: linear algebra and eigen solvers, GPU and CPU (stack layer 3)

Reviewer: review swarm, layer 3. Date: 2026-12-19. Method: PyPI JSON API, conda-forge API and GitHub API queried today; vendor docs and library source read directly; prior reports opus-06, opus-07, opus-12, opus-13, fable-03 and synthesis sections 2 and 5 audited. Nothing was installed. Labels: (E) = estimate, (U) = unverified. Numbers in [brackets] point to section 6.

## 1. TL;DR

- **cuDSS stays the GPU direct solver, but it is closed source, so the owner decides.** No open GPU sparse direct solver ships for Windows: STRUMPACK, SuperLU_DIST and PaStiX have no Windows package, and none of them documents a Windows CUDA build [10][12][15]. The best open challenger is **STRUMPACK 8.1.0** (BSD, CUDA, MPI optional, built-in FP32/FP64 mixed precision). One 2024 paper found it on average 1.9x *faster* than an early cuDSS on a single GPU [14]. The switching cost is a Windows CUDA self-build of about 1-3 days that may fail (E), plus LU-only factorization, which does about twice the flops of cuDSS's Cholesky/LDLT on SPD stiffness matrices (E).
- **FP32 factor + FP64 refinement can be done with open tools, and the refinement is ours in any case.** cuDSS factors and refines "in the matrix value precision" [1], so the FP64 outer loop (PCG or GMRES-IR) is our code even with cuDSS. Open options with this built in: MUMPS 5.9 `ICNTL(47)` (CPU, new April 2026) [9], STRUMPACK `SparseSolverMixedPrecision<float,double>` [13], SuperLU_DIST `psgssvx_d2` [16] and PaStiX `IPARM_MIXED` [17]. AMGCL also offers an FP32 AMG preconditioner inside an FP64 CG [23].
- **Best open CPU direct solver: MUMPS (CeCILL-C).** The upstream release is 5.9.2 (Nov 2026), with single-precision factorization, adaptive BLR and a new GPU option [9]. It beat MKL PARDISO in every CalculiX MultiSolver case on AMD Zen [34], and the oracle (ccx MultiSolver) already uses it. Recommendation: replace "MUMPS only through CalculiX" with in-process MUMPS (conda-forge `mumps-seq` 5.8.2 + `python-mumps` 0.0.6 on win-64 today [10]). Keep MKL PARDISO (closed, free) only as a comparison lane: the owner decides.
- **Eigen path: add SciPy `eigsh` (ARPACK, BSD) as the day-1 driver for modal and buckling.** Its shift-invert operator is our own factorization (cuDSS FP32+refinement, or MUMPS FP64). It is the same algorithm family as CalculiX, so oracle parity is easier. CuPy 14.3.0 `eigsh` raises NotImplementedError for any `M` and for buckling mode [8], so the in-house GPU block Lanczos/LOBPCG becomes a speed upgrade later, not a day-1 dependency. SLEPc, Trilinos and PRIMME have no usable Windows packages [10][11].
- **Errata that matter:**
  - cuDSS "downcast factors" still factors in FP64, which is the slow path on sm_86, and opus-12 treats it as a quick-mode lever;
  - classical refinement stalls on stiff thin-wall TET10 systems, so PCG preconditioned by the FP32 factor must be the primary loop;
  - several "GPL forbids it" rejections are void under need 5a;
  - fable-03 has a wrong CHOLMOD license and a wrong FP64 ratio;
  - opus-13's smoke test uses a Laplacian that is too easy.

## 2. Verdict table

| Component | Verdict | License | Best-in-class evidence | Customizability | Windows | Last release | Pin |
|---|---|---|---|---|---|---|---|
| cuDSS via nvmath-python | **The owner decides** (recommend Keep) | cuDSS: NVIDIA proprietary, free; nvmath: Apache-2.0 | Only packaged GPU sparse direct solver on Windows; 1.9-3.9x over oneMKL PARDISO in a 2026 FE paper [35] | Closed core; nvmath exposes reordering, pivoting, IR steps, hybrid memory, batches, emulation and downcast [5] | win_amd64 wheel and conda-forge win-64 [3][10] | cuDSS 1.0.0.35 (2026-10-22); nvmath 1.1.0 (2026-12-09) | `nvidia-cudss-cu13==1.0.0.35`, `nvmath-python[cu13]==1.1.0` |
| FP64 refinement loop (PCG / GMRES-IR) | **Keep; clarify it is in-house** | ours | Standard mixed-precision IR (Higham-Mary) | Full | n/a | n/a | n/a |
| NVIDIA Warp (assembly) | **Keep** | Apache-2.0 | Only permissive Python-to-CUDA JIT with Windows wheels, FEM spaces and differentiable kernels | Source open, kernels are ours | win_amd64 [7] | 1.20.1 (2026-12-12) | `warp-lang==1.20.1` |
| CuPy | **Keep** | MIT | De facto GPU array layer; sparse and LOBPCG | Full source; RawKernel | win_amd64 cp311-cp315 [8] | 14.3.0 (2026-12-17) | `cupy-cuda13x[ctk]==14.3.0` |
| MKL PARDISO via pydiso | **The owner decides** (recommend demote to comparison lane) | MKL: Intel ISSL (closed, free); pydiso: MIT | Strong on Intel; AMD Zen has a known PARDISO issue and lost to MUMPS on Ryzen [34] | Closed | wheels [11] | mkl 2026.3.0 (2026-12-17); pydiso 0.3.1 | `mkl==2026.1.0`, `pydiso==0.3.1` |
| MUMPS | **Replace "only through CalculiX" with in-process MUMPS** (open CPU FP64 reference) | CeCILL-C (AMD and RRQR parts BSD-3) [9] | Beat PARDISO in every MultiSolver case [34]; BLR, OpenMP, single-precision factor (5.9) [9] | Full source; Fortran/C API | conda-forge win-64 5.8.2 + python-mumps 0.0.6; 5.9.1 fixed an MSVC compile error [9][10] | 5.9.2 (Nov 2026) | conda `mumps-seq=5.8.2`, `python-mumps=0.0.6`; self-build 5.9.2 later |
| AMGCL | **Keep (self-build), not day 1**; pyamg as a stand-in | MIT | Only Windows-friendly GPU AMG with documented rigid-body near-nullspace and FP32/FP64 mixing [23] | Header-only C++, fully extensible | AppVeyor CI; no Python wheel (pyamgcl is a 2017 sdist) [11][23] | 1.5.1 (2026-11-10) | git tag `1.5.1`; `pyamg==5.4.1` |
| Eigen driver | **Add SciPy `eigsh` (ARPACK) now**; in-house GPU block Lanczos/LOBPCG later | BSD-3 | ARPACK is what CalculiX uses; shift-invert, generalized and buckling modes [28] | Operator is ours (any factorization) | SciPy wheels | SciPy 1.18.1 (2026-08-21) | `scipy==1.18.1` |
| STRUMPACK | **Add as open GPU-direct challenger** (time-boxed spike) | BSD-3-style (LBNL) [12] | Single GPU 1.9x faster than an early cuDSS on average [14] | Full source; C++; mixed-precision class [13] | No package; CMake, MPI optional; Windows CUDA unverified (U) | 8.1.0 (2026-10-05) | tag `v8.1.0` |
| CHOLMOD (scikit-sparse) | **Add as optional CPU SPD comparison** | LGPL-2.1+ / GPL-2+ (Supernodal GPL) [19] | Reference supernodal Cholesky; single precision supported [19] | Full source | conda-forge win-64 scikit-sparse 0.5.1; CUDA on Windows "prototype" [10][19] | SuiteSparse 7.14.1 (2026-09-14) | conda `scikit-sparse=0.5.1` |
| SuperLU_DIST, PaStiX | Reject for v1 (watch) | BSD-3 / LGPL-3.0+ | Mixed precision + GPU, but LU-only (SuperLU) or immature GPU (PaStiX) [16][17] | Full | No Windows packages; SuperLU Windows build documented only without GPU [15] | 9.4.0 (2026-12-05) / 6.4.0 conda (2024) | none |
| Ginkgo, AmgX, hypre | Reject for v1 | BSD-3 / BSD-3 / Apache-2.0 or MIT | No elasticity near-nullspace AMG (Ginkgo, AmgX); hypre GPU is Linux-first | Full | Ginkgo CUDA+MSVC documented [20]; AmgX Windows untested [22]; hypre conda win-64 is CPU-only (U) | 1.11.0 / 2.5.0 / 3.2.1 | none |
| PETSc/SLEPc, Trilinos, Kokkos-Kernels, PRIMME, JAX | Reject on Windows | BSD-2 / BSD-3 / Apache-2.0 / BSD-3 / Apache-2.0 | SLEPc and MueLu/Anasazi are best in class on Linux | Full | No win-64 builds or GPU (see section 3) | 3.26.x / 17.3.0 / 5.3.1 / 3.2.3 / 0.12.1 | none |

## 3. Per component: challengers and why they won or lost

### 3.1 GPU sparse direct (Key question 1)

**cuDSS 1.0.0.35 (proprietary, free).**

- *Packaging:* the only option that installs from a wheel on Windows [3]. nvmath-python 1.1.0 has win_amd64 wheels, and its `cu13` extra pulls `nvidia-cudss-cu13>=1.0,<2` [4].
- *Input:* float32/float64 CSR from SciPy, CuPy or PyTorch [6].
- *Knobs:* its factorization preferences expose `emulation_mantissa_bit_count` and `downcast_factors`; its solution preferences expose `ir_num_steps` [5]. This answers opus-13's open question 5: no raw `nvmath.bindings.cudss` calls are needed.
- *Behaviour that changes the plan:*
  - Factorization and refinement both run "in the matrix value precision" [1].
  - Downcast factors are made *after* a double-precision factorization [1], so on a 1/64-FP64 card they do not save factorization time.
  - The speed path is an FP32 copy of K plus our FP64 loop.
  - FP64 emulation is "ignored on GPUs with compute capability 8.0 or earlier and on ... 9.0"; it is factorization-only, double-only, and not supported with Bunch-Kaufman pivoting when superpanels are formed [1]. CC 8.6 is not excluded by that wording, but nothing confirms that it works there (U). That stays spike item 1.
- *Customizability:* black box. Bugs need NVIDIA to fix them (batch NaN and performance-cliff reports in opus-12).
- **Verdict:** Keep as the default, but this is **The owner decides**, because it fails the open-source criterion.

**Open challengers:**

- **STRUMPACK 8.1.0 (BSD).**
  - *For:* multifrontal LU with CUDA (optional MAGMA/SLATE). MPI can be switched off (`STRUMPACK_USE_MPI`) [12]. It has a `SparseSolverMixedPrecision<float,double>` class (FP32 factor, FP64 refinement) [13] and BLR/HSS compression for preconditioning.
  - *Evidence:* the only peer-reviewed head-to-head I found, Claus et al. (2024), reports that STRUMPACK's exact single-GPU factorization was on average 1.9x faster than cuDSS on SuiteSparse matrices [14]. That cuDSS was a 2023-24 version, and cuDSS 1.0 is much faster [36].
  - *Against:* it is LU-only, so it does about twice the flops of LDL^T on SPD stiffness matrices (E). There is no Windows package or documented Windows build (U).
  - *Expected speed:* 0.5-1.5x cuDSS (E).
  - **Verdict:** best open GPU alternative. Spike it.
- **SuperLU_DIST 9.4.0 (BSD-3).** It has GPU LU and triangular solves [15], mixed precision (`psgssvx_d2`, FP32 LU with FP64 refinement [16]), and 9.4 adds same-pattern refactorization on the GPU. It loses because:
  - it needs MPI;
  - its documented Windows build is "Visual Studio 2017 ... Microsoft HPC Pack" without GPU [15];
  - it is LU only;
  - a 2021 single-V100 study found STRUMPACK on average 5x faster than SuperLU [14].
- **PaStiX 6.4/6.5 (LGPL-3.0+).**
  - *For:* LL^T/LDL^T (so less work than LU), `IPARM_MIXED`, and GPU via StarPU/PaRSEC with `IPARM_GPU_NBR` [17]. A TUM thesis integrated a mixed-precision GPU PaStiX into CalculiX and reported 2.6-12.7x over PARDISO (U, table of contents only) [18].
  - *Against:* the GPU runtime stack (StarPU/PaRSEC, hwloc) has no Windows path. A 2021 review called its GPU support "less mature" [14]. The conda-forge build is from 2024, with no win-64 [10].
  - **Verdict:** loses on Windows.
- **CHOLMOD GPU (SuiteSparse 7.14.1).** It offloads FP64 supernodal BLAS to the GPU, which is the wrong precision for a 1/64 card. CUDA on Windows/MSVC "should be considered as a prototype" [19]. **Verdict:** loses on the GPU, but is useful on the CPU (section 3.3).
- **MUMPS 5.9 `ICNTL(51)`.** It is a new "expose activities on GPUs" option [9]. What it offloads and whether it works on Windows are unknown (U). **Verdict:** watch.
- **cuSOLVER sparse.** Proprietary as well, and superseded by cuDSS. Not a real alternative.

### 3.2 Mixed precision with open tools (Key question 2)

Yes. The refinement loop is about 50 lines of our own code in every design, including cuDSS [1]. Design correction:

- Classical refinement with an FP32 factor converges only when cond(K) x 6e-8 is well below 1. That means cond(K) of about 1e6-1e7 at most.
- TET10 elasticity at 0.5-2M DOF with thin walls is often 1e8-1e10 (E), and FP32 Cholesky can then hit tiny or negative pivots.
- So the primary loop for SPD K should be **FP64 CG preconditioned by the FP32 LDL^T factor**, with pivot perturbation (cuDSS `pivot_eps`). Use GMRES-IR for indefinite systems, and the CPU FP64 fallback when the iteration count exceeds about 50.

Open factor sources, in order of Windows readiness:

1. **MUMPS** single precision. The `smumps` arithmetic exists in every build; MUMPS 5.9 adds `ICNTL(47)`, a single-precision factorization inside a double instance [9]. Whether python-mumps 0.0.6 exposes the `s` arithmetic is unverified (U).
2. **CHOLMOD** single precision (SPD) [19].
3. **AMGCL** FP32 AMG preconditioner with an FP64 Krylov solver; `examples/mixed_precision.cpp` shows it [23].
4. **STRUMPACK / SuperLU_DIST / PaStiX** on the GPU, after a self-build.

### 3.3 Open CPU direct on the Threadripper (Key question 3)

- **MUMPS 5.9.2 (CeCILL-C) wins.**
  - *Evidence:* in MultiSolver 2.24, MUMPS was faster than PARDISO in every case: 52.6 vs 59.5 s and 115.5 vs 130.8 s on a Ryzen [34].
  - *Features:* multithreaded via OpenMP; BLR compression gives cheap approximate factors for quick mode; LDL^T with pivoting covers indefinite shifted matrices (buckling and shift-invert).
  - *Oracle parity:* it is the same solver the CalculiX oracle uses.
  - *Windows:* the conda-forge win-64 `mumps-seq` 5.8.2 build is dated 2026-12-11 [10].
  - *BLAS:* pair it with OpenBLAS 0.3.34 or AMD AOCL-BLAS 5.2 (BSD-3, win-64) [10]. AOCL is tuned for Zen and avoids MKL's AMD dispatch question.
  - *Switching cost:* the MUMPS Python binding is conda-only on Windows (python-mumps on PyPI is sdist-only [11]). The solver worker therefore needs a conda-forge environment (pixi or micromamba), or our own wheel. That is a toolchain decision; flag it to layer 2/7 reviewers.
- **MKL PARDISO.** Closed (ISSL) but free; one-line wheels. It loses on openness and on AMD evidence. **The owner decides** whether it stays as a comparison lane.
- **CHOLMOD (LGPL/GPL).** Supernodal Cholesky for SPD only. Indefinite matrices fall back to simplicial LDL^T. Conda win-64 via scikit-sparse 0.5.1 [10]. A good second opinion for linear static.
- **PaStiX and STRUMPACK (CPU).** Credible, but no Windows packages.
- **SciPy SuperLU and Eigen 5.0.1 sparse (MPL-2.0).** Single-threaded or simplicial; one to two orders of magnitude slower at 500k DOF (E).
- **Pardiso-project (Panua).** Closed and paid.

### 3.4 Eigen solvers for buckling and modal (Key question 4)

**Day-1 winner: SciPy `eigsh` (ARPACK implicitly restarted Lanczos, BSD-3).** It supports `M`, `sigma`, `OPinv`, `Minv` and `mode='buckling'|'cayley'` [28].

- *Modal:* `eigsh(K, M=M, sigma=s, OPinv=op)`, where `op` applies (K - sM)^-1 through cuDSS FP32+PCG on the GPU or MUMPS FP64 on the CPU.
- *Buckling:* either
  - `eigsh(KG, M=K, Minv=K^-1)` (mode 2, K SPD), which reuses the static factorization with no new factor; or
  - `mode='buckling'` with a shift near the expected load factor.
- *Cost of the CPU-GPU split:* each iteration moves one vector (4 MB at 500k DOF) over PCIe, about 0.3 ms (E), which is negligible against about 10 ms per GPU solve.
- *Parity:* it matches CalculiX's ARPACK-based `*FREQUENCY` and `*BUCKLE`, so in-house vs oracle differences isolate the discretization.

Challengers:

- **CuPy 14.3.0 `eigsh`.** Standard problems only: `M` and `Minv` raise NotImplementedError, and buckling and cayley are not implemented [8].
- **CuPy `lobpcg`.** Supports `B`, `M` and `Y` [8]. It stays the base for the later all-GPU block solver, warm-started across variants (opus-12 Q7).
- **SLEPc 3.26.1.** Best in class (Krylov-Schur, LOBPCG, Jacobi-Davidson, contour methods). It has no win-64 conda build, and PyPI has slepc4py as sdist only [10][11]. Native builds need Cygwin, and the GPU path needs PETSc+CUDA, which does not work on Windows [25][26]. **Loses.**
- **PRIMME 3.2.3.** Last release 2024-11-08; sdist only; no conda-forge [11][30]. **Loses.**
- **ARPACK-ng 3.9.1 standalone.** No new tag since 3.9.1 [31]; we use it through SciPy.
- **Trilinos 17.3.0 (Anasazi).** Conda win-64 is stuck at 12.12.1 from 2019 [10]. **Loses.**
- **Spectra 1.2.0 (MPL-2.0).** Header-only C++ with ShiftInvert, Buckling and Cayley generalized modes [29]. The fallback if the eigen driver ever moves to C++.
- **MAGMA 2.10.0 (BSD-3).** Has GPU LOBPCG and dense eigensolvers. Only worth it for the projected dense problems.

### 3.5 Iterative solvers and AMG (large models, thermal)

**AMGCL 1.5.1** wins:

- documented rigid-body near-nullspace [23];
- float/double value types on every backend;
- an FP32-preconditioner/FP64-CG example;
- Windows CI on AppVeyor;
- active (1.4.9, 1.5.0 and 1.5.1 all in 2026).

It needs our own pybind11 module plus nvcc + MSVC. Not day 1. Until then, pyamg 5.4.1 (MIT, wheels) builds the smoothed-aggregation hierarchy with B = rigid-body modes on the CPU, and CuPy runs the V-cycle and PCG on the GPU (E: about 300 lines).

Losers:

- **Ginkgo 1.11.0.** Documents CUDA with MSVC [20]. Its PGM AMG has no elasticity near-nullspace, half precision is off under MSVC [20], and pyGinkgo's Windows wheels are "reference backend only" [21]. Runner-up as a Krylov toolbox.
- **AmgX 2.5.0.** Supports sm_86 and CUDA 13 [22], but Windows is untested, no user near-nullspace is documented (U), and 2.5.0 removed a mixed-precision build path [22]. Acceptable only for scalar thermal.
- **hypre 3.2.1.** Conda win-64 is a CPU build; Windows CUDA is unverified (U).
- **PETSc 3.26.2 GAMG.** The gold standard, but no Windows GPU [25][26].
- **Kokkos-Kernels 5.3.1.** Kernels only, no AMG; Windows CUDA unverified (U).
- **JAX 0.12.1.** No native Windows NVIDIA GPU; WSL2 is experimental [27].

## 4. Errata in the earlier work

| File | Claim | Correction | Source |
|---|---|---|---|
| opus-07 3.1, 3.9 | cuDSS pip wheels are "Linux-only"; nvmath Windows "not confirmed" | `nvidia-cudss-cu13` 1.0.0.35 win_amd64 (2026-10-22); conda-forge libcudss win-64; nvmath-python 1.1.0 win wheels with a cu13 extra pulling cuDSS (opus-13 fixed part of this) | [3][4][10] |
| opus-12 Q2, M2; synthesis 5 | "FP32 downcast factor" as a quick-mode lever; "cuDSS FP32 factorization with FP64 refinement" reads as built in | Downcast factors after an FP64 factorization (slow at 1/64 FP64); cuDSS refines in the matrix precision. Pass an FP32 copy of K; the FP64 loop is ours | [1] |
| opus-07 3.4 | Classical FP32 refinement, with GMRES as an escalation | For thin-wall TET10 (cond about 1e8-1e10, E), classical refinement diverges. Make FP64 PCG with the FP32 factor the default for SPD, GMRES-IR for indefinite, CPU fallback after about 50 iterations | Higham-Mary bound cited in opus-07 |
| opus-13 S5 | Smoke test on a 7-point Laplacian; FP32+IR to 1e-10 "within about 5 steps" | A Laplacian (cond about 1e4) proves nothing for elasticity. Add a TET10 cantilever with a 1 mm wall at about 300k DOF; pass = PCG to 1e-10 in 30 iterations or fewer | (E) |
| opus-07 3.1 table | MUMPS "Partial/none GPU", license "[U]"; STRUMPACK/SuperLU/PaStiX licenses "[U]", "add no capability cuDSS lacks" | MUMPS CeCILL-C, 5.9.2 (Nov 2026), adds `ICNTL(47)` single-precision factor, `ICNTL(51)` GPU, `ICNTL(40)` BLR precision. STRUMPACK BSD-3-style, SuperLU_DIST BSD-3, PaStiX LGPL-3.0+. All three have built-in mixed precision and are open; STRUMPACK beat an early cuDSS on average | [9][10][12][13][14][16][17] |
| opus-07 3.1; fable-03 licensing | CHOLMOD GPU and GPL tools rejected because "GPL is incompatible with owning the app"; GPL only as separate executables | Superseded by need 5a: private, never distributed, so GPL/LGPL linking inside the engine is allowed. Reject or keep on merit only | owner-decisions 5a |
| fable-03 licensing | "the 15.8.1 copyright lists [CHOLMOD] Supernodal as BSD-3" | Current upstream `CHOLMOD/Doc/License.txt` lists Supernodal under GNU GPL; conda-forge libcholmod: LGPL-2.1+ AND GPL-2.0+ AND Apache-2.0 | [19][10] |
| fable-03 risk 1 | "GA102 FP64 at 1/32 rate" | 1/64 (about 0.6 TFLOPS); the synthesis already fixed this | opus-07 |
| fable-03 spike 1 | Kill if "GPU FP64 less than 2x faster than CPU at 2M DOF" | GPU FP64 factorization is expected to lose 2-4x (opus-07), so this kills the right plan. Kill instead on FP32-factor + FP64-PCG time-to-1e-10 vs MUMPS FP64 on 16-64 threads | opus-07 3.4 |
| opus-06 5 | "GPU-enabled PaStiX useless ... because PaStiX works in FP64" | PaStiX 6 has `IPARM_MIXED`; a CalculiX PaStiX GPU mixed-precision fork exists (2021). The remark fits ccx's default PaStiX setup only | [17][18] |
| opus-07 3.5; synthesis 5 | CuPy `eigsh` rejects `M` "[U]"; eigen "CuPy lobpcg as a start" | Verified: CuPy 14.3.0 `eigsh` raises NotImplementedError for `M`/`Minv` and buckling mode, but does support `sigma`+`OPinv` for standard problems. Start with SciPy `eigsh` (ARPACK) instead; CuPy lobpcg later | [8][28] |
| opus-07 3.2 | AMGCL "last release date not visible" | 1.5.1 (2026-11-10); 1.5.0 and 1.4.9 also in 2026 | [23] |
| opus-07 3.2 | AmgX Windows "last explicitly tested in v2.3.0" | v2.5.0 (2025-12-21): CUDA 12-13, sm_70+ including SM86; still no Windows statement | [22] |
| opus-07 3.9 | hypre/Trilinos/STRUMPACK/SuperLU/PaStiX Windows status all "[U]" | Checked: no win-64 conda builds for superlu_dist, pastix, strumpack, petsc, slepc; trilinos win-64 stuck at 12.12.1 (2019); hypre win-64 3.2.1 (CPU); SuperLU_DIST documents a Windows build without GPU | [10][15] |
| opus-06 9, 12 | MUMPS CeCILL-C and PETSc BSD-2 "unverified" | Both verified | [9][10] |
| opus-13 2 | MUMPS binding "conda-forge has python-mumps 0.0.6 + mumps-seq 5.8.2" | Correct, but upstream is 5.9.2; the 5.9 single-precision factor needs a self-build or a conda-forge update | [9][10] |
| synthesis 5 vs opus-13 | Synthesis: CPU reference "MUMPS or PARDISO by benchmark"; opus-13: "PARDISO in-process, MUMPS only through ccx" | Inconsistent. Under the open-source criterion, MUMPS in-process is the default and PARDISO is the comparison lane (the owner decides) | this review |

## 5. What the build needs on day 1 from this layer

**Install (machine A; no system CUDA toolkit needed):**

1. Engine environment (uv, PyPI):
   - `warp-lang==1.20.1`
   - `nvmath-python[cu13]==1.1.0` (brings `nvidia-cudss-cu13` 1.0.0.35)
   - `cupy-cuda13x[ctk]==14.3.0`
   - `scipy==1.18.1`
   - `pyamg==5.4.1`
   - if the owner keeps MKL: `mkl==2026.1.0`, `pydiso==0.3.1`
2. Open CPU solver environment (conda-forge via pixi or micromamba, separate lock):
   - `mumps-seq=5.8.2`, `python-mumps=0.0.6`, `scikit-sparse=0.5.1`
   - `aocl-blas=5.2` or `openblas=0.3.34`
   - Run it as a solver worker process, or merge it with the engine if layer 2 picks pixi for everything.
3. Later, on the dev machine with MSVC + CUDA 13.5: AMGCL 1.5.1 bindings; the STRUMPACK 8.1.0 spike (CPU-only build first, then `STRUMPACK_USE_CUDA=ON`, `STRUMPACK_USE_MPI=OFF`), time-boxed to 1 day.

**First smoke tests (each about 10 minutes):**

| # | Test | Pass |
|---|---|---|
| L1 | Generate a TET10 cantilever, 1 mm wall, about 300k DOF (Warp assembly, FP64 CSR). Solve with cuDSS FP64, with cuDSS FP32 + our FP64 PCG, and with MUMPS FP64 (16/32/64 threads) | Residual 1e-10 or less on all; PCG 30 iterations or fewer; phase times logged; tip deflection agrees to 1e-8 |
| L2 | Same matrix through `emulation_mantissa_bit_count=53` on cuDSS FP64 | Record whether it is ignored on sm_86 (time equal to FP64) or faster with residual 1e-10 or less |
| L3 | Modal: SciPy `eigsh(K, M=M, sigma=0, OPinv=cuDSS-FP32-PCG)`, 20 modes | Frequencies match the MUMPS FP64 path to 1e-8 relative, and ccx `*FREQUENCY` on the same mesh to 1e-6 |
| L4 | Buckling: Euler column via `eigsh(KG, M=K, Minv=static factor)` | First load factor within 1% of analytic; matches ccx `*BUCKLE` |
| L5 | Same as L1 at 1M DOF; record cuDSS memory estimates vs actual, and MUMPS memory | Admission-control data for the scheduler |
| L6 | pyamg smoothed aggregation with 6 rigid-body modes as B; PCG on the GPU via CuPy | Iteration count grows by less than 30% from 300k to 1M DOF |

## 6. Sources

All PyPI, conda-forge and GitHub API queries were made on 2026-12-19.

1. https://docs.nvidia.com/cuda/cudss/latest/types.html : factorization and IR "in the matrix value precision"; DOWNCAST after FP64 factorization; emulation ignored on CC 8.0 and earlier and on 9.0, double-only, factorization-only.
2. https://docs.nvidia.com/cuda/cudss/latest/release_notes.html : 1.0.0 features (Bunch-Kaufman, emulation, downcast, NVRTC) and known issues; no later version.
3. https://pypi.org/pypi/nvidia-cudss-cu13/json : 1.0.0.35, win_amd64, 2026-10-22, LicenseRef-Nvidia-cuDSS-License.
4. https://pypi.org/pypi/nvmath-python/json : 1.1.0 (2026-12-09), win_amd64 cp311-cp315, Apache-2.0; `cu13` extra requires `nvidia-cudss-cu13<2,>=1.0`; `cpu` extra excludes mkl 2026.2.*.
5. https://github.com/NVIDIA/nvmath-python/blob/main/nvmath/sparse/advanced/_configuration.py : `emulation_mantissa_bit_count`, `downcast_factors`, `ir_num_steps`, hybrid memory options.
6. https://github.com/NVIDIA/nvmath-python/blob/main/nvmath/sparse/advanced/direct_solver.py : dtypes float32/float64/complex; CSR from SciPy, CuPy, PyTorch.
7. https://pypi.org/pypi/warp-lang/json and https://github.com/NVIDIA/warp/releases : 1.20.1 (2026-12-12), Apache-2.0, win_amd64.
8. https://github.com/cupy/cupy/blob/v14.3.0/cupyx/scipy/sparse/linalg/_eigen.py and `_lobpcg.py` : `eigsh` M/Minv/buckling not implemented; `lobpcg(A, X, B, M, Y)`. Release v14.3.0 (2026-12-17), MIT.
9. https://mumps-solver.org/index.php?page=dwnld : 5.9.2 (Nov 2026), 5.9.1 (Jul 2026), 5.9.0 (Apr 2026: ICNTL(40), ICNTL(47), ICNTL(51)); MSVC 14.44 fix; CeCILL-C with BSD-3 parts.
10. https://api.anaconda.org/package/conda-forge/<name> for mumps-seq, mumps-mpi, python-mumps, scikit-sparse, libcholmod, suitesparse, superlu_dist, pastix, petsc, petsc4py, slepc, slepc4py, trilinos, hypre, kokkos-kernels, arpack, spectra-cpp, magma, libcudss, aocl-blas, blis, openblas, eigen, metis, scotch, jaxlib (versions, subdirs, licenses).
11. https://pypi.org/pypi/<name>/json for pydiso, mkl, pypardiso, pyamg, pyamgcl, python-mumps, scikit-sparse, primme, petsc, petsc4py, slepc4py, pyginkgo, jax, jaxlib, scipy, torch.
12. https://github.com/pghysels/STRUMPACK : README ("excellent CUDA support"), CMakeLists options (`STRUMPACK_USE_MPI`, `STRUMPACK_USE_CUDA`), LBNL BSD-style LICENSE, v8.1.0 (2026-10-05).
13. https://portal.nersc.gov/project/sparse/strumpack/master/classstrumpack_1_1SparseSolverMixedPrecision.html : factor_t float, refine_t double.
14. https://www.osti.gov/pages/biblio/2499469 (Claus, Ghysels, Boukaram, Li, 2024: STRUMPACK single GPU on average 1.9x faster than cuDSS) and https://arxiv.org/pdf/2106.13909 (2021 GPU solver review: PaStiX GPU less mature; STRUMPACK vs SuperLU on V100). Via search summary; full text not read (U on details).
15. https://github.com/xiaoyeli/superlu_dist : GPU LU and SpTRSV; Windows prerequisites "CMake, Visual Studio, Microsoft HPC Pack", tested with VS2017 and without GPU; v9.4.0 (2026-12-05) notes.
16. https://portal.nersc.gov/project/sparse/superlu/superlu_dist_code_html/psgsrfs__d2_8c.html and https://arxiv.org/pdf/2412.19322 : SuperLU_DIST FP32 factorization with FP64 refinement.
17. https://solverstack.gitlabpages.inria.fr/pastix/group__pastix__api.html : PaStiX handbook 6.5.0; IPARM_MIXED, IPARM_GPU_NBR, StarPU/PaRSEC schedulers, LLT/LDLT/LU.
18. https://mediatum.ub.tum.de/doc/1575696/1575696.pdf : TUM thesis, PaStiX in CalculiX with mixed precision and GPU, 2.6-12.7x vs PARDISO (table of contents only, U); https://github.com/Dhondtguido/PaStiX4CalculiX (last push 2021).
19. https://github.com/DrTimothyAldenDavis/SuiteSparse : README (CUDA on Windows/MSVC "prototype"), CHOLMOD/README.txt (single precision), CHOLMOD/Doc/License.txt (Supernodal GPL); v7.14.1 (2026-09-14).
20. https://github.com/ginkgo-project/ginkgo/releases/tag/v1.11.0 and INSTALL.md : Windows CUDA with MSVC; half/bfloat16 off under MSVC; CUDA 12.2+.
21. https://pypi.org/project/pyginkgo/ : 0.1.0rc1; Windows wheels are reference backend only.
22. https://github.com/NVIDIA/AMGX/releases/tag/v2.5.0 : CUDA 12-13, sm_70+ including SM86, mixed-precision build path removed.
23. https://github.com/ddemidov/amgcl : releases 1.5.1/1.5.0/1.4.9 (2026), docs/tutorial/Nullspace.rst, examples/mixed_precision.cpp, docs/components/value_types.rst, .appveyor.yml.
24. https://github.com/hypre-space/hypre/releases : v3.2.1 (2026-11-03).
25. https://petsc.org/release/install/windows/ : PETSc 3.26.2 on Windows via WSL2, Cygwin, or native compilers under a Cygwin shell.
26. https://lists.mcs.anl.gov/pipermail/petsc-users/2026-February/052611.html : "PETSc+CUDA does not currently work on windows" (from opus-07, not re-fetched).
27. https://github.com/jax-ml/jax/blob/main/docs/installation.md : Windows NVIDIA GPU "no"; WSL2 experimental; jax 0.12.1 (2026-11-18).
28. https://github.com/scipy/scipy/blob/main/scipy/sparse/linalg/_eigen/arpack/arpack.py : `eigsh(A, k, M, sigma, ..., Minv, OPinv, mode)` with normal, buckling and cayley modes.
29. https://github.com/yixuan/spectra : v1.2.0 (2025-06-29), MPL-2.0, GEigsMode Cholesky/RegularInverse/ShiftInvert/Buckling/Cayley.
30. https://github.com/primme/primme : v3.2.3 (2024-11-08).
31. https://github.com/opencollab/arpack-ng : latest tag 3.9.1.
32. https://github.com/trilinos/Trilinos/releases : 17.3.0 (2026-11-04).
33. https://github.com/kokkos/kokkos-kernels/releases : 5.3.1 (2026-12-07).
34. https://calculix.discourse.group/t/update-ccx-multisolver-mumps-2-24-windows-supported-so-far-faster-than-mkl-pardiso/4387 : MUMPS vs PARDISO timings (via opus-06; not re-fetched).
35. https://arxiv.org/abs/2612.13770 : cuDSS vs oneMKL PARDISO, 1.9x and 3.9x (via opus-07).
36. https://developer.nvidia.com/blog/accelerating-direct-sparse-solvers-for-computational-engineering-with-nvidia-cudss-1-0/ : cuDSS 1.0 vs MKL on B200 (via opus-12).
37. https://github.com/icl-utk-edu/magma : v2.10.0 (2026-03-02), BSD-3.
