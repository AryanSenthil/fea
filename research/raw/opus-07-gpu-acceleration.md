# GPU-accelerated FEA on two RTX A6000s: what is realistic, which libraries, and how to handle FP64

Agent: opus-07 (Claude), 2026-12-18. Scope: GPU solver stack for the MCP-first FEA app on 2x RTX A6000 (GA102, sm_86, 48 GB each) + Threadripper 3990X, Windows 11.

Legend: [V] = verified in a primary or vendor source during this session; [S] = secondary source only; [I] = my inference or back-of-envelope calculation; [U] = unverified.

---

## 1. Executive summary

- **The A6000 is a bandwidth machine, not an FP64 machine.** Its peak FP64 is about 0.6 TFLOPS. Ampere GA102 has 2 FP64 units per SM, which is 1/64 of FP32. The brief's "1/32" figure appears to be wrong. Peak FP32 is 38.7 TFLOPS and bandwidth is 768 GB/s. The 3990X peaks at roughly 3 TFLOPS FP64 but has only about 102 GB/s of memory bandwidth. In pure FP64, a GPU sparse direct factorization will therefore likely be *slower* than MKL PARDISO on the Threadripper. Anything bandwidth-bound will be 5-7x faster on the GPU: SpMV, CG, AMG cycles, assembly, explicit time stepping, and triangular solves. Confidence: high on the hardware numbers, medium on the resulting ranking (it must be measured).
- **Use NVIDIA cuDSS as the primary GPU direct solver, in mixed precision:** factor in FP32 on the GPU, then refine to FP64 accuracy with FP64 residuals (iterative refinement, or PCG/GMRES with the FP32 factor as preconditioner). cuDSS 1.0.0 shipped Windows x64 DLLs for CUDA 12 and 13 on 2026-10-10. Its license allows redistribution inside an application. It has batching, hybrid host/device memory, multi-GPU (MG) mode, memory-estimate queries and an opt-in FP64 emulation knob. Confidence: high on availability, medium on the speed-up (prototype first).
- **Keep MKL PARDISO on the CPU as the FP64 reference and fallback solver**, and as a parallel throughput lane for small models during sweeps. The 64 cores are a real compute resource, not just a host. Confidence: high.
- **Test cuDSS FP64 emulation on sm_86 early.** The docs say the emulation setting is ignored only on compute capability <= 8.0 and on 9.0, which are exactly the strong-FP64 data-center chips. That implies weak-FP64 parts like GA102 are in scope. If it works on the A6000, it could remove most of the FP64 penalty for factorization. Confidence: low (inferred from wording; must be benchmarked).
- **For large linear static models (above roughly 1-2M DOF, or when the factor does not fit in 48 GB), use GPU PCG with smoothed-aggregation AMG** that is given the 6 rigid-body modes. On native Windows the practical options are AMGCL (MIT, header-only, CUDA backend, documented rigid-body near-nullspace) or a custom implementation. PETSc+CUDA does not build on native Windows (maintainer statement, Feb 2026). AmgX's Windows testing is "very limited" and it does not document near-nullspace input. Confidence: medium.
- **Do not plan on matrix-free/high-order (MFEM/libCEED, deal.II) for v1.** The geometry will be second-order tetrahedra. MFEM's native GPU partial assembly on simplices is limited to mass/diffusion. Matrix-free kernels in FP64 are also more likely to hit the A6000's FP64 compute ceiling than assembled SpMV is. Assembled CSR/BSR plus direct or AMG is the right v1 choice. Confidence: medium-high.
- **Modal and buckling:** write a small in-house block eigensolver (shift-invert Lanczos or LOBPCG) on top of cuDSS factorizations, with FP64 Rayleigh-Ritz and residual checks. SLEPc-on-GPU depends on PETSc+CUDA, which is effectively Linux-only. 20-50 modes of a 500k DOF model should take seconds, not minutes, but this is an estimate to verify. Confidence: medium.
- **Explicit dynamics (drop or impact) is the most GPU-friendly study type, and the owner will have to build it.** No permissive, maintained open-source GPU explicit structural code with contact was found. Siemens closed OpenRadioss on 2026-10-01; the OpenCourant fork is AGPLv3 and its builds are CPU/Linux. Confidence: medium-high.
- **Multi-GPU:** run independent studies, one per GPU, for sweeps. Do not split one solve across both cards in v1. Windows peer-to-peer likely needs TCC mode, which a display-driving GPU cannot use, and cuDSS MG mode cannot be combined with batching. Confidence: medium.
- **Architect sweeps around mesh morphing,** meaning the same connectivity with moved nodes. Then every variant shares one sparsity pattern, so reordering and symbolic analysis run once, and cuDSS uniform batches or reused analyses apply. This is the biggest available speed lever for the hero thickness-sweep workflow. Confidence: medium-high.

---

## 2. Hardware reality: the numbers that drive every decision

| Metric | RTX A6000 (each) | Threadripper 3990X | Ratio GPU/CPU |
|---|---|---|---|
| FP32 peak | 38.7 TFLOPS [S: PNY/Gigabyte spec pages] | ~6 TFLOPS [I] | ~6x |
| FP64 peak | ~0.60 TFLOPS [I from 1/64 rate, S] | ~3.0 TFLOPS [I: 64 cores x 2.9 GHz x 16 DP FLOP/cycle, Zen 2 FMA width U] | **~0.2x** |
| Memory bandwidth | 768 GB/s [V datasheet via search] | 102.4 GB/s theoretical (4 ch DDR4-3200) [V channels/speed; I arithmetic] | ~7.5x |
| Memory capacity | 48 GB (96 GB with 2 cards) | 128 GB installed | |
| NVLink | Bridge, 112.5 GB/s bidirectional [V datasheet via search] | n/a | |

Key facts and caveats:

- **FP64 rate.** Secondary sources (Tom's Hardware, The Next Platform) state that each GA102 SM has two FP64 cores and that FP64 throughput is 1/64 of FP32 [S]. I could not machine-read NVIDIA's GA102 whitepaper PDF to quote it. 38.7 TFLOPS / 64 = 0.605 TFLOPS [I]. Even if the "1/32" in the brief were right (1.2 TFLOPS), the conclusion stands: the CPU has 2.5-5x more FP64 compute than one A6000 [I].
- **Why this matters.** A sparse direct (supernodal or multifrontal) factorization is dominated by dense FP64 GEMM/TRSM on frontal matrices, so it is compute-bound. Iterative solvers and explicit codes are memory-bound. An FP64 CSR SpMV moves about 12 bytes per 2 flops. At 768 GB/s that is roughly 130 GFLOPS, well under the 600 GFLOPS FP64 ceiling, so the FP64 handicap is invisible for SpMV-dominated work [I].
- COMSOL's own GPU guidance for cuDSS tells users to prioritize "strong FP64 performance" when double precision is required. It describes data-center GPUs as having an FP64:FP32 ratio of about 1:2, and says some simulations may run accurately in FP32 with "substantial speedups, especially on consumer or workstation GPUs" [V COMSOL]. The vendor that integrates cuDSS commercially is effectively endorsing the mixed-precision strategy for cards like the A6000.
- An independent COMSOL 6.4 benchmark (Resolvent) found GPU speed-up "strongly model dependent". Out-of-core runs on cards with too little VRAM were "significantly worse", and CPU, RAM and OS still mattered. The authors report Linux can be about 20% faster than Windows on similar hardware [V Resolvent; numbers in that post are images and I could not extract them].

---

## 3. Findings by key question

### 3.1 Sparse direct solvers on GPU

**NVIDIA cuDSS (recommended)** [V]
- Current version: **1.0.0** (Windows archive `libcudss-windows-x86_64-1.0.0.35_cuda12/cuda13`, dated 2026-10-10). Earlier: 0.8.0 (2026-05-05), 0.7.1 (2025-10-08), 0.7.0 (2025-09-21, first CUDA 13 build). Windows x86-64 has been supported since 0.1.0 (Nov 2023).
- Windows packaging: DLL plus import library only, with no static library. pip wheels (`nvidia-cudss-cu12/cu13`) are documented as Linux-only. Use the cuDSS build that matches the CUDA major version.
- Feature timeline relevant to us: hybrid host/device memory (0.3.0); memory-estimate queries and non-uniform batches (0.4.0); uniform batches plus matching/scaling (0.6.0); MG multi-GPU mode, int64 indexing, Schur complement and deterministic mode (0.7.0); double-double type and an IR tolerance (0.8.0); Bunch-Kaufman pivoting, opt-in FP emulation and factor downcasting (1.0.0).
- Mixed-precision controls (types page): `CUDSS_CONFIG_IR_N_STEPS` / `CUDSS_CONFIG_IR_TOL` (iterative refinement); `CUDSS_CONFIG_DOWNCAST_FACTORS` (store FP64 factors as FP32 after factorization); `CUDSS_CONFIG_EMULATION_MANTISSA_BIT_COUNT` (default 0 = off; 53-55 bits is typical for near-full double). Emulation applies to factorization only and is "ignored on GPUs with compute capability 8.0 or earlier and on GPUs with compute capability 9.0". The docs do not name the method; Ozaki-type integer tensor-core emulation is my guess [U].
- License: the NVIDIA SLA allows distributing the binaries "as incorporated into a software application" with material added functionality. It is proprietary and closed-source, but shippable. It forbids combining it in a way that would subject it to an open-source license, which matters only if the app itself were GPL [V].
- Published performance vs CPU: the best 2026 data point is Arivoli et al. (arXiv 2612.13770, Dec 2026, Project Chrono). cuDSS beat oneMKL PARDISO at every size tested: 1.9x per Newton linear solve at 4.3M unknowns (13.5 s vs 25.7 s) and 3.9x on replicated tire rigs at 2.5M unknowns. The GPU model and precision are not stated in the abstract [V]. A companion paper (arXiv 2604.10357, Apr 2026) runs T10 quadratic tetrahedra with a cuDSS-based Newton solver on GPU and reports "approximately one order of magnitude" lower real-time factor than CPU baselines (GPU unspecified) [V]. I found no clean cuDSS-vs-MUMPS FEM benchmark, and no published cuDSS benchmark on an RTX A6000 specifically.

**Other GPU direct solvers (brief survey; not recommended for v1)**

| Solver | GPU | License | Windows + CUDA | Notes |
|---|---|---|---|---|
| cuDSS 1.0.0 | Yes (native) | NVIDIA SLA, redistributable | Yes, DLL [V] | Best fit |
| MKL PARDISO (CPU) | No | Intel Simplified Software License (redistributable) [U] | Yes | FP64 reference |
| MUMPS 5.x | Partial / none | CeCILL-C [U] | Painful (Fortran/MPI) | CPU only in practice |
| CHOLMOD (SuiteSparse) GPU | Supernodal on CUDA | GPL for the GPU/Supernodal modules [U] | Unclear [U] | GPL is incompatible with owning the app |
| STRUMPACK | Yes (CUDA) | BSD [U] | Not documented [U] | Linux/HPC-first |
| SuperLU_DIST 9.x | Yes (CUDA) | BSD [U] | Not documented [U] | Linux/HPC-first |
| PaStiX 6.4 | Yes (via StarPU/PaRSEC) | LGPL-3.0 [U] | Not documented [U] | LGPL plus heavy dependencies |

[I] For a single-workstation Windows app, only cuDSS (GPU) and PARDISO (CPU) are low-friction. The HPC solvers are Linux/MPI-centric and add no capability that cuDSS lacks on one node.

### 3.2 Iterative solvers and AMG (elasticity near-nullspace)

- **Why AMG needs rigid-body modes.** Smoothed-aggregation AMG for 3D elasticity needs the 6 rigid-body modes as the near-nullspace; otherwise iteration counts grow with mesh refinement [V AMGCL docs]. The coarse block size becomes 6 when the fine block size is 3 [V arXiv 2606.24748].
- **AMGCL** [V]: MIT, header-only C++, with CUDA/OpenCL/OpenMP backends. It has a documented tutorial for building rigid-body near-nullspace vectors from node coordinates, and AppVeyor (Windows) CI. Its release cadence and last release date were not visible [U]. This is the lowest-risk GPU AMG for elasticity on native Windows [I].
- **NVIDIA AmgX** [V]: latest v2.5.0 raised the minimum to CUDA 12.0, was tested up to 13.0 and dropped pre-Volta architectures. Windows was last explicitly tested in v2.3.0 (VS2019, CUDA 11.0); v2.4.0 notes say "testing on Windows is very limited". It offers classical and unsmoothed-aggregation AMG plus FP32/FP64/mixed modes. I found no documented API for user-supplied near-nullspace vectors [U]. Treat it as weak for elasticity.
- **Ginkgo** [V]: BSD-3. Its INSTALL.md supports CUDA on Windows with MSVC (VS2022+) as host compiler and needs CUDA 12.2+. Half/bfloat16 are off under MSVC. It offers CG, BiCGSTAB, GMRES, block-Jacobi, ILU-type, sparse approximate inverse, AMG (PGM) and mixed/reduced precision. Its AMG does not advertise rigid-body near-nullspace support [U]. It is a good iterative toolbox, but not a turnkey elasticity AMG.
- **PETSc (GAMG + rigid-body modes, the gold standard)** [V]: a PETSc maintainer stated in Feb 2026 that "PETSc+CUDA does not currently work on windows". Mark Adams' June 2026 paper adds a Kokkos-backed blocked AMG path for elasticity in PETSc: on A100s it was up to 1.24x faster per V-cycle and 1.80x faster on the coarse-operator recompute at 27 GPUs, and it fits problems where cuSPARSE's Galerkin product ran out of memory. Usable only via WSL2/Linux.
- hypre (BoomerAMG GPU) and Trilinos/MueLu with Kokkos: capable on Linux. I did not verify a native-Windows CUDA build path [U].
- **Data point: Jacobi-PCG in FP64 on a consumer GPU.** torch-fem (MIT) reports a 1.03M DOF linear-elastic hex model on an RTX 5090 in FP64 with Jacobi-PCG solving in 0.87 s using 7.4 GB VRAM, and 3.0M DOF in 2.7 s using 21.7 GB [V, self-reported, well-conditioned cube]. The RTX 5090 is another weak-FP64 card, which confirms that memory-bound FP64 Krylov solves are fast even without FP64 units [I]. Thin-walled, high-aspect parts will need AMG, not Jacobi [I].

### 3.3 Matrix-free / high-order vs assembled matrices (100k-5M DOF, tet10)

- MFEM's assembly levels are FULL, ELEMENT, PARTIAL and NONE. On simplices, "native simplex support is limited to partial assembly of the mass and diffusion integrators with the Bernstein H1 basis"; libCEED supports simplices [V]. So the flagship GPU matrix-free path is tensor-product (hex) oriented, and tet10 elasticity is a second-class citizen.
- [I] For P2 tetrahedra, matrix-free has much less advantage than for p >= 3 hexes. The assembled matrix has a moderate number of nonzeros per row (on the order of 80 for 3D vector P2), and the element kernels cannot use sum factorization. On the A6000 there is an extra twist: an FP64 matrix-free elasticity apply does many flops per byte, so it risks becoming FP64-compute-bound at 0.6 TFLOPS. Assembled SpMV stays bandwidth-bound.
- [I] Recommendation: assemble on GPU into CSR/BSR (block size 3), then use cuDSS for <= ~1-2M DOF and AMG-PCG above that. Revisit matrix-free only for explicit dynamics, where it is natural anyway because no global matrix exists, and for very large thermal models.

### 3.4 The FP64 problem and mixed precision

**What to do**
1. Assemble K in FP64 (or FP32 with FP64 accumulation) on the GPU.
2. Factor a FP32 copy with cuDSS. Peak FP32 is 64x peak FP64 on GA102.
3. Run the outer loop in FP64: compute r = b - K x with FP64 SpMV (bandwidth-bound, so cheap), solve the correction with the FP32 factor, update x in FP64. Stop on an FP64 relative-residual tolerance (for example 1e-10).
4. If classical refinement stalls (ill-conditioned K: thin shells modeled as solids, large stiffness contrast, near-mechanisms), switch to FP64 PCG (SPD) or GMRES using the FP32 factor as the preconditioner (GMRES-IR). This converges to FP64 accuracy for much worse conditioning.
5. Report the achieved FP64 residual and iteration count to the agent as solution-quality metadata, so the MCP layer can surface it.

**Theory and evidence**
- Higham and Mary's Acta Numerica survey (2022) covers mixed-precision iterative refinement and its stability theory. Carson-Higham GMRES-IR underlies the HPL-MxP benchmark [V survey; details from memory U]. Rule of thumb: classical refinement with an FP32 factor converges when cond(K) x u_fp32 is well below 1 (u_fp32 ~ 6e-8, so cond up to ~1e6-1e7). GMRES-IR extends this by orders of magnitude [U, standard result].
- Goeddeke et al. (2011) demonstrated GPU mixed-precision iterative refinement on linearized elasticity with anisotropic meshes, recovering double-precision results [S].
- cuDSS-native options: in-solver IR (`IR_N_STEPS`, `IR_TOL`); factor downcasting (saves memory and triangular-solve bandwidth but still factors in FP64); FP64 emulation on factorization (see section 1). An FP32 matrix in cuDSS is refined in FP32, so the FP64 outer loop must live in our code [I from the API description].
- TF32 (10-bit mantissa) is not suitable for stiffness factorization accuracy [I]. FP64 emulation via Ozaki schemes in cuBLAS is officially showcased on Blackwell/Rubin (CUDA 13.0 U2 onward; Ozaki-II in 13.4.2) [S]. I found no statement about cuBLAS emulation on Ampere [U].

**Accuracy risks for stress and displacement**
- If the outer loop converges to an FP64 residual, displacements match an FP64 direct solve to within cond(K) x residual, which is the same bound as any FP64 solver. Stresses are then computed in FP64 from FP64 displacements, so there is no additional stress error [I].
- The risks are silent non-convergence (guard with residual checks and automatic CPU PARDISO fallback) and pure-FP32 pipelines with no refinement. Plain FP32 can lose 3-7 significant digits when cond ~ 1e6-1e10 [I]. Never ship an un-refined FP32 result.

**Back-of-envelope: does the GPU beat the 3990X for direct solves?** [I, assumptions flagged]

These use real sparse-matrix fill data (AMD ordering; nested dissection as used by cuDSS/PARDISO typically gives less fill, so these are pessimistic):
- bone010 (987k rows, 3D FE): nnz(L) = 2.86e9, Cholesky flops 2.5e13 [V].
- Serena (1.39M rows, tet FE): nnz(L) = 7.5e9, flops 2.2e14 [V].

| Case | 3990X FP64 (assume 0.9-1.8 TFLOPS sustained) | A6000 FP64 (assume 0.4-0.5 sustained) | A6000 FP32 (assume 15-23 sustained) |
|---|---|---|---|
| bone010 factor | ~14-28 s | ~50-60 s | ~1.1-1.7 s (+ IR) |
| Serena factor | ~2-4 min | ~7-9 min | ~10-15 s |
| Factor memory | FP64: 23 GB / 60 GB | 23 GB fits; 60 GB does not | FP32: 11 GB / 30 GB, both fit |

Conclusion [I]: GPU FP64 factorization on the A6000 loses to the Threadripper by roughly 2-4x. GPU FP32 factorization plus FP64 refinement should win by roughly 10x and also halves the factor memory. This is the single most important number to confirm in the first prototype.

### 3.5 Eigenvalue problems (modal, buckling) on GPU

- Library status: SLEPc's GPU path rides on PETSc+CUDA, so it is not available on native Windows [I from the PETSc finding]. CuPy 14.3.0 `cupyx.scipy.sparse.linalg.lobpcg(A, X, B, M, Y, largest=...)` supports generalized problems (B), a preconditioner (M) and constraints (Y) [V]. The earlier agent's log claims CuPy `eigsh` rejects generalized problems (`M`) [U]. cuSOLVER has dense eigensolvers only for the small projected problems [U].
- **Recommended design (in-house, a few hundred lines)** [I]:
  - **Modal:** shift-invert block Lanczos or LOBPCG on K phi = omega^2 M phi. Factor K - sigma M once with cuDSS. For speed, use an FP32 factor as the shift-invert operator inside a FP64 block Krylov method, followed by FP64 Rayleigh-Ritz and an explicit FP64 residual check ||K phi - lambda M phi||. Alternatively use the FP32 factor as the LOBPCG preconditioner; LOBPCG then converges to FP64 accuracy because its residuals are FP64.
  - **Cost estimate for 500k DOF, 50 modes:** one factorization (FP32 GPU, ~1 s class), about 100-150 block solves. Each solve streams the factor (roughly 3-6 GB FP32), so ~10 ms at about 500 GB/s, giving ~1-2 s total. Orthogonalization and Rayleigh-Ritz are GEMMs on a 500k x ~100 block, which is trivial. Total: seconds. On the CPU the same thing is roughly 10-30 s with PARDISO and ARPACK-style Lanczos.
  - **Buckling:** (K + lambda K_G) phi = 0 with indefinite K_G. Use the K-inner-product formulation K_G phi = mu K phi (mu = -1/lambda), with K's factor as the operator or preconditioner, or shift-invert near the expected load factor. cuDSS 1.0's Bunch-Kaufman pivoting helps if an indefinite shifted matrix is factored [V feature; I applicability].
- Mode counts of 20-50 at 500k DOF are comfortably practical on one A6000. The block of 100-150 vectors is about 0.6 GB in FP64 [I].

### 3.6 Explicit dynamics on GPU

- **Approach** [I]: central-difference time integration with lumped mass. Each step is element-wise internal-force kernels plus nodal updates, with no global solve. This is ideal for GPUs: bandwidth-bound and massively parallel. Contact is the hard part: GPU broad phase (BVH or spatial hashing) plus a penalty node-to-surface narrow phase. FP32 is commonly used for explicit crash codes [U], and with 1/64 FP64 the A6000 strongly favors FP32 state with FP64 accumulators only where needed (energy balance, displacement offsets) [I]. Quadratic tets need special mass lumping, because row-sum lumping gives zero or negative corner masses. Prefer linear tets with stabilization or modified-tet formulations for explicit runs [U, well-known but not re-verified here].
- **Existing open-source codes:**
  - OpenRadioss was AGPL and CPU (MPI/OpenMP). Siemens deleted the public repo on 2026-10-01. The community fork OpenCourant (Rocky Enterprise Software Foundation) stays AGPLv3 and announced stable Linux x86-64 builds on 2026-10-05; the press coverage mentions no GPU support [V].
  - The Negrut group's 2026 T10 GPU framework is implicit (backward Euler, cuDSS Newton) with GPU contact; no code repository is linked [V].
  - NiftySim (CUDA explicit, soft tissue) dates from 2014 [S].
  - NVIDIA Warp and Newton target graphics/robotics-style deformables, not engineering-grade explicit FE [I].
  - Conclusion: we would build our own. That is feasible: the kernel set is small, and the hard parts are contact robustness, element technology and verification [I].
- Quasi-static event simulation can reuse the explicit engine with mass scaling and energy checks, or use the implicit Newton path (cuDSS per iteration, analysis reused because the sparsity is fixed) [I]. The Chrono papers show exactly this pattern of a fixed-sparsity Newton loop with cuDSS on GPU [V].

### 3.7 Python-native GPU FEM frameworks

| Framework | Version / license | Windows GPU | Fit |
|---|---|---|---|
| NVIDIA Warp (warp.fem, warp.sparse) | 1.20.1 docs; Apache-2.0 [V] | Yes: PyPI wheels for Windows x86-64, CUDA 13.4 build, needs R580+ driver, sm_75+, Python 3.11+ [V] | Strong for GPU assembly and custom kernels. warp.fem: tet/hex/tri/quad meshes, Lagrange P/Q and serendipity up to order 3 (P2 tets OK), assembly into BsrMatrix, built-in iterative solvers (CG shown); no direct solver [V]. Kernels are differentiable [V] |
| CuPy | 14.3.0 docs [V] | Windows wheels exist [U] | Array glue, sparse SpMV, LOBPCG |
| nvmath-python | has `nvmath.sparse.advanced.DirectSolver` (cuDSS) [V] | Windows support not confirmed [U] | Pythonic cuDSS access |
| JAX / JAX-FEM | | Native Windows GPU: "no"; WSL2: "experimental" [V] | Excluded on native Windows |
| torch-fem | 0.16.0, MIT [V] | PyTorch CUDA on Windows works [U] | Nice differentiable reference; Jacobi-PCG only; hex/shell focus; no contact, modal or explicit [V] |
| Taichi | | Not re-verified [U] | Development momentum unclear; not recommended |

[I] Differentiability is a genuine bonus for thickness decisions: adjoint sensitivities d(max stress)/d(thickness) from one extra solve per objective. With a direct factorization the adjoint solve reuses the factor and is nearly free. Warp's differentiable kernels and torch-fem's adjoint pattern show it is practical. But design sensitivities also need mesh-morphing derivatives, which is our own code either way.

### 3.8 Multi-GPU

- The A6000 supports an NVLink bridge (112.5 GB/s bidirectional, "combined 96 GB" memory) [V via datasheet search].
- cuDSS MG mode (0.7.0+) uses several GPUs in one node "without any communication layer". Restrictions: synchronous phases, no matrix batches, no distributed input, not combinable with MGMN. Windows support for MG mode is not stated [V/U].
- On Windows, CUDA peer-to-peer generally requires TCC driver mode, which "cannot support a display" [S, NVIDIA forum moderator-level answer]. The RTX A6000 can be switched to TCC with `nvidia-smi` run as administrator [S forum]. Reports exist of NVLink-bridged A6000s failing simpleP2P [S forum]. If one A6000 drives the monitors, only the other could be TCC, so P2P between them would likely be unavailable [I].
- **Recommendation** [I]: for the hero workflow (sweeps of 5-50 variants), run one independent study queue per GPU (plus a CPU PARDISO lane). That gives near-perfect 2x throughput with zero engineering risk. Use cuDSS MG or hybrid memory mode only as an escape hatch for single models whose factor exceeds 48 GB, and test it explicitly on this box.

### 3.9 Windows specifics

| Component | Native Windows status | Source |
|---|---|---|
| CUDA Toolkit | Latest 13.5 Update 1. Driver requirement: 13.x needs >= 580 (minor-version compatibility), so driver 597.x covers all 13.x | [V] CUDA release notes |
| CUDA on sm_86 | Supported by CUDA 13; cuFFT 13 dropped only pre-Turing; AmgX 2.5 needs sm_70+; Warp needs sm_75+ | [V] |
| cuDSS 1.0.0 | Windows DLL zip, cu12 and cu13; pip wheels Linux-only | [V] |
| MKL PARDISO | Windows native | [U, well-known] |
| Warp 1.20.x | Windows wheels, R580+ driver | [V] |
| AmgX 2.5.0 | Builds on Windows historically; "testing on Windows is very limited" | [V] |
| Ginkgo | CUDA on Windows with MSVC host compiler; CUDA 12.2+ | [V] |
| AMGCL | Header-only, Windows CI | [V] |
| PETSc + CUDA (and therefore SLEPc GPU, Ratel) | Not working on native Windows (Feb 2026) | [V] |
| JAX GPU | Not on native Windows; WSL2 experimental | [V] |
| hypre / Trilinos / STRUMPACK / SuperLU_DIST / PaStiX / MFEM+libCEED CUDA | No verified native-Windows CUDA path | [U] |

[I] Native Windows with cuDSS + MKL + (AMGCL or custom AMG) + optionally Warp covers everything we need. WSL2 is only required if we decide we want PETSc/SLEPc/hypre. That would add a Linux sidecar process to a Windows desktop app, which is doable but adds packaging friction.

### 3.10 Assembly, data movement, batching and memory

- **Assembly on GPU** [I]: tet10 element stiffness (30x30) is embarrassingly parallel. Scatter it into a precomputed CSR pattern by atomics or a coloring scheme. At 1M DOF the assembled K is roughly 1e8 nonzeros (~1.2 GB FP64 + indices), and GPU assembly takes milliseconds to tens of milliseconds. The data movement to avoid is shipping K over PCIe 4.0 (~25 GB/s practical, so ~50 ms per GB). Assemble on the GPU where it will be solved, and transfer only meshes in and results (displacements, stresses) out.
- **Analysis reuse:** cuDSS analysis (reordering + symbolic) is a significant fixed cost, partly CPU-side [U on exact split]. The Chrono paper reports different speed-ups with analysis repeated (2.6x) versus done once (1.9x), showing analysis cost is material for both solvers [V]. With mesh morphing the sparsity pattern is identical across variants, so analysis runs once per sweep [I].
- **Batching:** cuDSS supports uniform batches (same sparsity; `CUDSS_CONFIG_UBATCH_SIZE`) and non-uniform batches. Batches are not supported in MG or hybrid-execute mode [V]. Alternatively, run independent solves on separate CUDA streams [I].
- **How many concurrent variants fit on one A6000?** [I] Factor memory dominates and is roughly 8 x nnz(L) bytes in FP64 (4 x in FP32), plus workspace. From the matrices above, a ~1M DOF 3D elasticity factor is ~10-25 GB in FP64 (5-12 GB in FP32). Typical Fusion-scale parts (100k-300k DOF) are more like 0.5-3 GB FP32 each. So 10-20 concurrent 200k-DOF variants per 48 GB card is plausible, while 1M-DOF variants allow only 2-4 concurrent (FP32) or 1-2 (FP64). Use `CUDSS_DATA_MEMORY_ESTIMATES` after analysis as the admission-control rule [V API].
- **Small-model caveat** [I]: below roughly 50-100k DOF, kernel-launch, analysis and transfer overheads dominate, and the 64-core CPU running 8-16 concurrent PARDISO jobs may match or beat the GPU on throughput. The scheduler should route by size.

---

## 4. Where the GPUs do not help (or help little)

- FP64 sparse direct factorization: expect it to be slower than the 3990X unless FP32-plus-refinement or emulation is used [I].
- Small models (< ~50-100k DOF) one at a time: overhead-dominated [I].
- Meshing, CAD import/defeaturing, reordering/symbolic analysis and contact-pair setup are CPU tasks [I].
- Nonlinear static with contact (Newton) gets GPU benefit only in the linear solves. Contact search and active-set logic need careful GPU design or stay on the CPU in v1 [I].
- Electronics cooling (CFD) is out of scope for this report. A GPU helps CFD a lot in principle, but that is a separate engine [I].

---

## 5. Risks, unknowns, and prototypes to run first

**Risks**
1. The FP32-factor + FP64-refinement convergence on real thin-walled tet10 parts is unproven here. Mitigation: GMRES/PCG fallback, then automatic CPU PARDISO FP64 fallback.
2. cuDSS is closed-source, so we cannot fix its bugs. Pin versions and keep PARDISO as a drop-in alternative behind a solver interface.
3. Windows-specific GPU issues: TCC/WDDM, P2P, and the WDDM TDR watchdog killing long kernels on the display GPU [U]. Prefer the non-display A6000 for long jobs.
4. Explicit dynamics plus contact is a real development project (months), not a library integration.
5. The A6000 FP64 rate is quoted from secondary sources; the ranking conclusions do not depend on whether it is 1/32 or 1/64.

**Prototype plan (in order, about 1-2 weeks total)** [I]
1. Install the CUDA 13.x toolkit, cuDSS 1.0.0 (cu13 zip) and oneMKL. Write a C++ harness that loads a Matrix Market file and times analysis, factorization and solve in FP64, FP32 and FP32+FP64-IR on GPU0, versus PARDISO on 64 threads. Use bone010, Serena and 2-3 of our own tet10 stiffness matrices (100k, 500k, 1.5M DOF; one thin-walled bracket).
2. Turn on `CUDSS_CONFIG_EMULATION_MANTISSA_BIT_COUNT=53` on the A6000 and measure speed and accuracy. This one test could change the architecture.
3. Measure cuDSS memory estimates against actual usage, and the concurrency of 10-20 FP32 factorizations of a 200k DOF model on one card.
4. Build AMGCL (CUDA backend) with rigid-body modes on the 1.5M DOF case, and compare time-to-FP64-residual against cuDSS.
5. Run LOBPCG or shift-invert Lanczos for 30 modes of the 500k model. Compare frequencies against a CPU FP64 reference (target relative difference < 1e-8).
6. Check `cudaDeviceCanAccessPeer` and the cuDSS MG mode on this exact box (display GPU in WDDM).

---

## 6. Decisions for the owner

1. **Precision policy: "FP32 compute, FP64 truth."** Recommended: GPU factorizations and explicit stepping in FP32, with all residuals, stresses and reported quantities verified in FP64, and an automatic CPU FP64 fallback. Why: GA102 FP64 is about 0.6 TFLOPS, so pure FP64 on these cards wastes them, and mixed precision with refinement gives FP64-quality answers.
2. **Primary linear-solver stack:** cuDSS (GPU, proprietary but redistributable) plus MKL PARDISO (CPU), behind one solver interface, with AMGCL or custom AMG-PCG added for over-48 GB or over-2M DOF models. Rejected: PETSc/SLEPc stack. It is the best HPC toolbox, but it forces Linux/WSL2 and MPI-style packaging on a Windows desktop app.
3. **Sweep architecture: mesh morphing plus one study queue per GPU** (plus a CPU lane), instead of remeshing each variant and splitting single solves across GPUs. Why: it shares symbolic analysis, enables batching and admission control by memory estimate, and gives a near-linear 2-3x throughput gain with no NVLink/P2P dependency on Windows.
4. **Build vs buy for explicit dynamics:** build an in-house FP32 GPU explicit kernel set (later phase), not OpenCourant/OpenRadioss. Why: that code is AGPLv3, CPU-only and in organizational turmoil, and the GPU explicit core is small enough to own.

---

## 7. Sources

1. https://docs.nvidia.com/cuda/cudss/latest/release_notes.html - cuDSS version and feature timeline (0.1.0 to 1.0.0): Windows since 0.1.0, MG in 0.7.0, emulation/downcast in 1.0.0.
2. https://docs.nvidia.com/cuda/cudss/latest/getting_started.html - Windows DLL-only packaging; CUDA 12/13 builds; pip wheels Linux-only.
3. https://docs.nvidia.com/cuda/cudss/latest/advanced_features.html - MG mode (no communication layer, restrictions), hybrid memory mode, memory estimates.
4. https://docs.nvidia.com/cuda/cudss/latest/types.html - Emulation mantissa-bit knob and its CC 8.0/9.0 exclusion; downcast factors; IR steps/tol; uniform batch; hybrid memory settings.
5. https://developer.download.nvidia.com/compute/cudss/redist/libcudss/windows-x86_64/ - Windows archives; 1.0.0.35 cu12/cu13 dated 2026-10-10.
6. https://docs.nvidia.com/cuda/cudss/latest/license.html - Redistribution clause and conditions.
7. https://arxiv.org/abs/2612.13770 - Arivoli et al., Dec 2026: cuDSS vs oneMKL PARDISO, 1.9x at 4.3M unknowns, 3.9x at 2.5M.
8. https://arxiv.org/abs/2604.10357 - Zhou et al., 2026: T10 tets on GPU, cuDSS Newton, ~10x lower real-time factor vs CPU.
9. https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a6000-datasheet.pdf - A6000 768 GB/s, NVLink 112.5 GB/s, 48 GB (via search excerpt; PDF text not directly parsed).
10. https://www.pny.com/nvidia-rtx-a6000 - FP32 38.7 TFLOPS (partner spec; secondary).
11. https://www.tomshardware.com/features/nvidia-ampere-architecture-deep-dive - GA102: 2 FP64 cores per SM, FP64 = 1/64 FP32 (secondary).
12. https://www.nextplatform.com/2020/10/12/nvidia-previews-ampere-kicker-to-turing-gpu-accelerator/ - Same 1/64 FP64 statement (secondary).
13. https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf - Primary GA102 whitepaper; fetched but text not extractable (unverified quote).
14. https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen-threadripper/ryzen-threadripper-3000-series/amd-ryzen-threadripper-3990x.html - 3990X: 64 cores, 2.9 GHz base, 4 memory channels, DDR4-3200 (via search excerpt).
15. https://www.comsol.com/support/learning-center/article/gpu-selection-guidelines-for-comsol-computing-131452 - COMSOL cuDSS guidance: FP64 importance, FP32 option on workstation GPUs, NVLink vs hybrid memory impact.
16. https://resolvent.com/comsol-gpu-performance-benchmark/ - COMSOL 6.4 GPU benchmark: model-dependent speed-ups, VRAM limits, Linux ~20% faster than Windows.
17. https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html - CUDA 13.5 Update 1 is the latest; 13.x needs driver >= 580.
18. https://github.com/NVIDIA/warp - Apache-2.0; Windows x86-64 wheels; CUDA 13.4 build, R580+ driver; sm_75+; differentiable kernels.
19. https://nvidia.github.io/warp/stable/domain_modules/fem.html - warp.fem 1.20.1 elements, spaces (P2 tets), BSR assembly, limitations.
20. https://github.com/NVIDIA/AMGX - AmgX features (classical/aggregation AMG, mixed precision, Windows claim).
21. https://github.com/NVIDIA/AMGX/releases - v2.5.0 (CUDA 12-13, sm_70+); Windows testing "very limited".
22. https://github.com/ginkgo-project/ginkgo - Ginkgo BSD-3, solver/preconditioner list.
23. https://raw.githubusercontent.com/ginkgo-project/ginkgo/develop/INSTALL.md - Ginkgo Windows: MSVC VS2022+ as CUDA host compiler, CUDA 12.2+.
24. https://lists.mcs.anl.gov/pipermail/petsc-users/2026-February/052611.html - PETSc maintainer: PETSc+CUDA does not currently work on Windows (Feb 2026).
25. https://arxiv.org/abs/2606.24748 - Adams, Jun 2026: blocked device-resident AMG for elasticity in PETSc; A100 results.
26. https://amgcl.readthedocs.io/en/latest/tutorial/Nullspace.html - Rigid-body near-nullspace for elasticity AMG; iteration growth without it.
27. https://github.com/ddemidov/amgcl - AMGCL: MIT, header-only, CUDA/OpenCL/OpenMP backends, AppVeyor CI.
28. https://mfem.org/howto/assembly_levels/ - MFEM assembly levels; native simplex PA limited to mass/diffusion (Bernstein).
29. https://docs.cupy.dev/en/stable/reference/generated/cupyx.scipy.sparse.linalg.lobpcg.html - CuPy 14.3.0 LOBPCG with B, M, Y.
30. https://docs.jax.dev/en/latest/installation.html - JAX: no native-Windows NVIDIA GPU; WSL2 experimental.
31. https://github.com/meyer-nils/torch-fem - torch-fem 0.16.0, MIT; RTX 5090 FP64 Jacobi-PCG 1.03M DOF in 0.87 s.
32. https://www.cise.ufl.edu/research/sparse/matrices/Oberwolfach/bone010.html - 987k rows; nnz(L) 2.86e9; 2.5e13 flops (AMD ordering).
33. https://www.cise.ufl.edu/research/sparse/matrices/Janna/Serena.html - 1.39M rows tet FE; nnz(L) 7.5e9; 2.2e14 flops (AMD ordering).
34. https://www.cambridge.org/core/journals/acta-numerica/article/mixed-precision-algorithms-in-numerical-linear-algebra/43CA701BA29251B5790C653E66F46197 - Higham and Mary 2022 survey of mixed-precision IR.
35. https://wwwold.mathematik.tu-dortmund.de/%7Egoeddeke/pubs/pdf/Goeddeke_2011_CRT.pdf - GPU mixed-precision IR on linearized elasticity (via search excerpt).
36. https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas/ - cuBLAS Ozaki FP64 emulation, Blackwell platforms (via search excerpt).
37. https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/ - Ozaki-II in CUDA 13.4.2 cuBLAS (via search excerpt).
38. https://phoronix.com/news/Siemens-Ends-OpenRadioss - Siemens closed OpenRadioss (AGPL) on 2026-10-01.
39. https://itsfoss.com/news/siemens-openradioss-fork/ - OpenCourant fork, AGPLv3, first Linux x86-64 builds.
40. https://forums.developer.nvidia.com/t/wddm-tcc-issues/58544 - Windows P2P requires TCC; a TCC GPU cannot drive a display (forum, secondary).
41. https://forums.developer.nvidia.com/t/cannot-enable-tcc-mode-on-rtx-6000a/217531 - Switching an RTX A6000 to TCC via elevated nvidia-smi (forum).
42. https://forums.developer.nvidia.com/t/peer-to-peer-access-fails-on-4x-a6000/260136 - Report of NVLink-bridged A6000s failing simpleP2P (forum).

Open questions not resolved in this session: the exact GA102 whitepaper wording on FP64; whether cuDSS emulation actually accelerates on sm_86; cuDSS MG mode on Windows; the native-Windows CUDA status of hypre, Trilinos, STRUMPACK, SuperLU_DIST and PaStiX; the licenses of MUMPS, PaStiX and CHOLMOD-GPU (taken from the earlier agent's log or from memory, so unverified); measured PARDISO timings on a 3990X; nvmath-python and CuPy Windows wheels; and any published cuDSS benchmark on an RTX A6000.
