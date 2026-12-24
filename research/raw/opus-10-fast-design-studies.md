# Making the hero workflow fast: "decide the wall thickness" through sweeps, batching, reanalysis and surrogates

Author: research agent opus-10. Date: 2026-12-18. Scope: time budgets, batching across 64 cores and 2 GPUs, reanalysis and morphing, DoE and optimization libraries, surrogates, correctness gates, scheduling, live-physics products.

Legend: [V] = verified in a source listed below; [E] = my estimate or inference (with the reasoning shown); [U] = unverified or secondhand.

## 1. Executive summary

1. **For this workload the bottleneck is not raw solver speed. It is CAD regeneration, meshing and correctness verification.** A 300k-500k DOF TET10 linear static takes seconds to tens of seconds on the 3990X with a modern sparse direct solver [E]. Fusion regeneration plus STEP export is serialized through one Fusion process and can easily cost as much as the solve [E/U]. Design the pipeline so that geometry work for variant N+1 overlaps the solve of variant N, and use mesh-level parameterization (shell thickness as a property, or morphing) whenever it is valid. Confidence: high.
2. **Realistic targets on this machine [E]:** one 500k DOF TET10 static in 5-20 s warm (15-45 s from a Fusion parameter change); a 10-point static sweep in 1-3 min; with modal and buckling 2-5 min; the full "decide the thickness" answer including a 3-mesh convergence check in about 3-6 min. Confidence: medium, pending the benchmark prototype in section 4.
3. **Use the A6000s for bandwidth-bound and FP32 work, not for FP64 factorization.** The cards have about 0.6 TFLOPS FP64 (1/64 of FP32), and Ansys does not recommend the RTX A6000 for its sparse direct solver [V]. The A6000 does have 768 GB/s of memory bandwidth versus about 55 GB/s measured on the 3990X [V]. So the GPU wins on FP64 iterative solvers (PCG/AMG), on matrix-free operators, on FP32 factorization with FP64 iterative refinement (cuDSS 1.0 has a downcast-factors option; CalculiX+PaStiX does the same by default [V]), and on post-processing. Keep a CPU FP64 direct solver as the reference and fallback. Confidence: high.
4. **Run many medium jobs, not one huge job.** Split the 64 cores into about 4 workers of 16 threads and treat each GPU as one solve slot. The 3990X's roughly 55 GB/s of measured bandwidth saturates long before 64 threads on sparse kernels [V for the bandwidth figure, E for the conclusion]. Running variants concurrently gives near-linear sweep throughput. Confidence: medium-high.
5. **The hero problem is one-dimensional and monotone, so do not use Bayesian optimization or neural surrogates for it.** Use a coarse parallel sweep (6-8 points). Fit log(stress) against log(thickness), which is near-linear with slope about -2 for bending-dominated walls and about -1 for membrane-dominated walls [E, from beam/plate theory]. Then root-find (Brent) to the safety-factor target and confirm with 1-2 extra solves. Use Optuna GPSampler (Optuna 5.1.0, MIT) or BoTorch/Ax only for problems with 3-10 parameters. Confidence: high.
6. **Gaussian processes on scalar results are practical; neural field surrogates are hype for a single user with 10-50 runs.** Vendor tools ask for at least 10-30 simulations just to start (Ansys SimAI docs and product manager [V]), and published mesh-GNN surrogates generalize reliably only to geometries similar to their training set [V]. v1: GP or power-law fits with honest uncertainty. Confidence: high.
7. **Gate every result before the agent sees it:** equilibrium (reactions equal applied load), solver residual (mandatory after FP32 factorization), unit and mass sanity, linearity validity, singularity detection (peak grows on refinement at a sharp edge or point constraint), and for the final design a three-mesh GCI with Fs = 1.25 [V for GCI]. Report thickness as a value plus an interval. Confidence: high.
8. **Ship a "live preview" tier later, not in v1.** Ansys Discovery Explore is a proprietary GPU-native voxel FE solver whose accuracy is limited by voxel size and GPU memory; a meshed "Refine" mode supplies accuracy [V, vendor]. SimSolid (now Siemens) is a CPU meshless "external approximations" method with multi-pass adaptivity [V, vendor]. An open GPU voxel FP32 matrix-free multigrid preview is feasible but a project of months [E]. Confidence: medium.
9. **Make the study engine built-in, exposed as asynchronous MCP tools.** The agent sets up the study (parameters, ranges, constraints, stopping rule), streams progress and interprets results; Optuna-style ask/tell lets it inject points. It should not drive individual solves. Confidence: high.

## 2. Findings by key question

### 2.1 Time budget for one 100k-500k DOF TET10 linear static and a 10-point sweep

**Hardware facts that drive the budget.**

| Resource | Figure | Status |
|---|---|---|
| A6000 FP32 peak | 38.7 TFLOPS | [V] datasheet and vendor listings [7] |
| A6000 FP64 peak | ~0.6 TFLOPS, ratio 1/64 of FP32 (not 1/32 as the brief says) | [V] [5]; Ansys lists the A6000 at 0.6 TFLOPS FP64 [8] |
| A6000 memory bandwidth | 768 GB/s, 48 GB | [V] [7] |
| 3990X memory | 4 channels DDR4-3200, 102.4 GB/s theoretical | [V] [11] |
| 3990X measured bandwidth | "barely broke 55GB/s" (HotHardware) | [V] [10] |
| 3990X FP64 peak | ~3 TFLOPS (64 cores x 16 DP FLOP/cycle x ~2.9 GHz, AVX2/FMA3) | [E] |

So in FP64 the CPU has roughly 5x the GPU's compute, while the GPU has roughly 14x the CPU's usable bandwidth. That one asymmetry decides where each stage should run.

**Ansys's own guidance confirms the FP64 issue.** It recommends only NVIDIA cards with significant FP64 for the sparse direct solver and eigensolvers built on it. The RTX A6000 is marked as recommended for the iterative and mixed solvers but not for sparse direct [V] [8].

**Stage-by-stage budget.** Estimates are for a ~500k DOF TET10 machined or printed part, about 170k nodes.

| Stage | Where it runs | Estimate per variant | Basis |
|---|---|---|---|
| CAD regen + STEP export (Fusion API) | Fusion process, serialized | 2-15 s | [E/U]; no published figure found; must be measured |
| Meshing (surface + volume + order elevation) | CPU, Gmsh (HXT parallel 3D) | 2-15 s for real CAD; ~1-2 s for simple solids | [V] Gmsh built a 205,441-node TET10 LE10 mesh in about 1.3 s wall [14]. HXT: 3 billion tets in under a minute on a 64-core EPYC [15]. Real CAD surface meshing dominates [E] |
| Assembly | CPU (all cores) or GPU | < 1 s | [E]; embarrassingly parallel |
| Ordering + symbolic analysis | CPU | 0.5-5 s | [E]; reusable across variants with the same connectivity (2.2) |
| Numeric factorization, CPU FP64 (PARDISO/MUMPS, 16-64 threads) | CPU | ~3-20 s at 500k; ~10-60 s at 1M | [E] from O(n^2) flop scaling and ~0.5-1 TFLOPS sustained. Sanity check: a forum report of ~800k unknowns at 1,434 s single-threaded in PARDISO [13] implies ~20-50 s on 64 cores at good scaling |
| Factorization on GPU, FP32 factors + FP64 refinement (cuDSS) | GPU | ~1-5 s at 500k | [E]; cuDSS 1.0 reports a 5.9x geometric-mean factorization speedup over MKL on a B200 [1]. The A6000 is far weaker, so expect less. Needs a benchmark |
| PCG + AMG in FP64 (alternative) | GPU | ~1-5 s at 500k if AMG converges well | [E]; bandwidth-bound, so the A6000's 768 GB/s helps. Thin-walled TET10 can need many iterations |
| Stress recovery, von Mises, safety factor, extrema | GPU or CPU | < 1 s | [E] |
| Field export for the UI (VTK or binary) | CPU/IO | 1-3 s | [E] |

**Single static targets [E].** Warm (mesh exists): 5-20 s. Cold from a Fusion parameter change: 15-45 s. For calibration, FeenoX solved a ~616k DOF LE10 single-threaded in 94 s in 2021 on a cloud VM [14], so a well-parallelized solver on 64 cores, or the GPU, should be an order of magnitude faster.

**10-point sweep targets [E].**
- Geometry: if Fusion regeneration is serialized at ~5-10 s per variant, the 10 exports take 50-100 s.
- Solves: these overlap with geometry. With 4 CPU workers plus 2 GPU slots, 10 solves of 5-20 s finish in about 30-60 s after the last mesh.
- Totals: 1-3 min for static only. Adding modal (shift-invert Lanczos reuses the factorization, so ~1.5-3x the static cost) and linear buckling (prestress solve plus eigen-solve) gives 2-5 min. A three-mesh convergence check on the chosen thickness adds ~1-2 min.

**Where each lever helps:**
- **GPU:** FP64 iterative solves, FP32 factorization with refinement, eigen-solve inner products, post-processing and rendering. It does not help FP64 direct factorization [V/E].
- **Caching:** STEP and mesh per parameter value; symbolic factorization when connectivity is unchanged; results keyed by a hash of (geometry, mesh settings, loads, material, solver settings). FeenoX's LE10 driver caches results and fills parameter space with a Sobol sequence so later runs reuse earlier points [V] [14]. That is a good pattern to copy.
- **64 cores:** concurrency across variants and parallel meshing (HXT). Not one 64-thread solve.

### 2.2 Batch strategies, reanalysis, morphing, idealization, reduced-order models

**Concurrent variants.** A 500k DOF in-core direct solve needs roughly 7-20 GB (Ansys rule: ~10-20 GB/MDOF in-core, +50-100% for higher-order 3D [V] [9]; one user reported ~45 GB/MDOF for SOLID186-heavy models [U] [9]). With 128 GB RAM that allows 4-8 concurrent CPU direct jobs; FP32 factors on the GPU allow 2-4 concurrent 500k DOF jobs per 48 GB card [E]. cuDSS adds hybrid host/device memory (v0.3.0; v1.0 claims ~30% less device memory) and single-node multi-GPU mode (v0.7.0) [V] [1][2]. Several 16-thread jobs beat one 64-thread job at this size [E].

**Reusing factorizations.** New load cases on the same model reuse the factors outright; only triangular solves are needed, the cheapest phase (151x GPU speedup over MKL on a B200 [V] [1]). Thickness changes alter stiffness values and require numeric refactorization, but if connectivity is unchanged (morphing, or shells with thickness as a property) reordering and symbolic analysis can be reused. That matters: the MadNLP paper notes symbolic analysis dominates cuDSS time while refactorization and backsolve are fast [V, snippet] [3], and a 2026 paper found GPU direct setup dominates single-RHS cost [V, snippet] [4]. cuDSS uniform batches (same sparsity, v0.6.0) [V] [2] fit a morphed thickness sweep exactly.

**Reanalysis (Kirsch's Combined Approximations, CA).** CA builds a small reduced basis from the baseline factorization and reports accurate results for large design changes [V] [31], but direct reanalysis gains shrink for high-rank modifications [V] [31], and a whole-wall thickness change is high-rank. Recommendation [E]: use the baseline factorization as a PCG preconditioner for small local edits (ribs, fillets); for global thickness sweeps just refactor, which costs seconds at 500k DOF.

**Mesh morphing instead of remeshing.** RBF morphing (for example triharmonic) keeps topology fixed, avoids remeshing noise and preserves quality for moderate changes; Ansys warns that excessive deformation causes large approximation errors [V] [32]. Policy [E]: 2 to 6 mm is a 3x change, which would stretch through-thickness elements 3x and under-resolve the 6 mm wall. Morph within roughly +/-25-30% of a base mesh and remesh at bucket boundaries (for example 2, 3, 4.5 and 6 mm), always followed by the quality gate. Inside a bucket you get a shared, batchable sparsity pattern and a smooth response curve without remeshing noise.

**Shell and beam idealization [E].** For thin walls, a midsurface shell model with thickness as a section property keeps geometry, mesh and sparsity constant across the whole sweep: no CAD regeneration, no remesh. In plate theory membrane stiffness scales with t and bending stiffness with t^3, so the stiffness matrix is affine in t-dependent coefficients and an exact, cheap reduced basis exists. Limits: midsurface extraction from arbitrary machined or printed CAD is hard to automate, and shells miss stress at thick junctions and fillets. Offer shells as an explicit fast mode when walls are confirmed thin (t/L below roughly 1/10), and validate the chosen design with a solid model.

**Reduced-order models (Krylov, POD, reduced basis, component mode synthesis) [E].** Proven for global quantities (compliance, displacement, frequencies). For peak stress they are trustworthy only when the parameter dependence is affine or well captured and the snapshots cover the range; peak stress is local and converges more slowly than displacement, and mode truncation in Craig-Bampton shows up first in local stress. In v1 treat ROMs as screening only, always confirm the final thickness with a full FE solve, and do not build them before the direct sweep is fast.

### 2.3 Design of experiments and optimization libraries

Current versions, pulled from PyPI on 2026-12-18 [20]:

| Library | Latest | Date | License | Best use here |
|---|---|---|---|---|
| SciPy (optimize, qmc) | 1.18.1 | 2026-08-21 | BSD-3 | `brentq` / `minimize_scalar` for 1-D root find on SF(t) = target; Sobol/LHS for DoE |
| Optuna | 5.1.0 | 2026-11-16 | MIT [U: not re-checked today] | Study persistence (SQLite), ask/tell API for agent-in-the-loop, GPSampler for 2-10 parameters |
| BoTorch | 0.18.1 | 2026-06-08 | MIT | Most capable BO (constraints, batch q-acquisition, multi-fidelity); heavy PyTorch dependency |
| Ax | 1.3.1 | 2026-06-09 | MIT | Experiment management on top of BoTorch |
| SMT | 2.15.1 | 2026-11-04 | BSD-3 | Kriging/GP fits to sweep data with variance; KPLS for higher dimensions; multi-fidelity kriging (coarse and fine mesh) |
| GPyTorch | 1.15.2 | 2026-02-28 | MIT | GP back end if you roll your own |
| pymoo | 0.6.2 | 2026-06-28 | Apache-2.0 | NSGA-II/III for mass-vs-SF Pareto fronts; needs hundreds or thousands of evaluations, so only on cheap surrogates |
| Nevergrad | 1.0.12 | 2025-04-23 | MIT | Derivative-free portfolio; no release in ~20 months [E: slowing]; not sample-efficient for expensive FE |

**Optuna GPSampler specifics [V] [19].** `constraints_func` returns floats, and values above 0 mean a constraint is violated. Constraint support still emits an experimental-feature warning. Version 4.5 added constrained multi-objective support (constrained LogEHVI) and flipped the sign convention of constraints, so pin the version.

**Bayesian optimization for expensive simulations [E].** BO is the right tool when there are 3-10 continuous parameters, each evaluation costs minutes, and the response is non-monotone. Examples: rib count, rib height and wall thickness together; topology-like choices; multiple load cases. For the 1-D hero problem it is overkill. Physics-shaped fits plus bracketing converge in 5-8 solves, and a parallel grid of 6-8 points costs the same wall time as 1-2 sequential BO steps on this machine.

**Recommended algorithm for "decide the thickness" [E]:**
1. Run a parallel coarse sweep (6-8 thicknesses across the user's range, for example Sobol or uniform), solving static, modal and buckling as requested.
2. Fit log(QoI) against log(t) with a low-order polynomial. Use a GP (SMT) if the residuals are not small. Check monotonicity.
3. Root-find t* where min SF(t) = SF_target. Brent's method on the fitted curve gives the answer instantly.
4. Run 1-2 confirmation solves bracketing t*, then a 3-mesh convergence check at t*.
5. Report t* rounded up to the manufacturing increment (for example 0.1 mm or the printer layer multiple), with an uncertainty interval (below).

**Agent-driven versus built-in loops.** Built-in loops avoid per-run round-trip latency and token cost, survive agent context resets, and can run overnight. The agent's value is in setting up the problem (loads, QoIs, SF target, failure criteria, interpreting singularities), not in choosing the 7th sample point. Expose `study.create`, `study.status`, `study.ask`/`study.tell` (so the agent can force points), `study.cancel` and `study.report`.

**Stopping criteria [E].** 1-D: bracket width below the manufacturing increment, or GP posterior standard deviation of SF at t* below about 2% of target. Multi-parameter BO: expected improvement (or feasibility gain) below a threshold for k consecutive batches, or a user wall-clock budget ("best answer in 10 minutes").

**Reporting uncertainty of the recommended thickness [E].** Combine three terms:
- (a) Surrogate interpolation uncertainty: the GP band, or the residual of the power-law fit.
- (b) Discretization uncertainty from the GCI at t*, propagated through dSF/dt to a thickness interval.
- (c) Model-form caveats, stated in words: material allowable variability, idealized loads and boundary conditions.

Example output: "t_req = 3.4 mm (+0.2/-0.1 mm numerical); recommend 3.5 mm; SF at 3.5 mm = 2.06 +/- 0.05 (numerical only)." Numerical uncertainty is usually much smaller than load and material uncertainty, and the report should say so.

### 2.4 Surrogates and machine learning: practical versus hype

**Practical in v1 (10-50 runs) [E]:**
- GP or kriging on scalar QoIs (max von Mises, max displacement, f1, buckling load factor, mass) as functions of 1-5 parameters. SMT and BoTorch do this with calibrated variance.
- Physics-informed parametric forms, such as stress proportional to t^-2 for bending. These are interpretable, which matters when Claude has to explain the answer.
- Multi-fidelity kriging (coarse-mesh runs plus a few fine-mesh runs; SMT supports multi-fidelity kriging).

**Not practical for a single user in v1:**
- **Neural operators and mesh-GNNs for full fields.**
  - The MeshGraphNet-Transformer paper (2026) states that surrogates need high-fidelity training data and generalize reliably only to scenarios similar to their training data [V] [28].
  - A 2026 geometry-generalizing MeshGraphNet reached R^2 = 0.97 on one unseen hexagonal geometry, but names geometric dissimilarity as the key limit on generalization [V] [29].
  - Geom-DeepONet (2024) reports under 2 MPa stress error and over 10^5x faster inference than implicit FE on large meshes [V] [30], but needs a purpose-built parameterized training set (size not found; gap).
  - None of this is attractive when the "dataset" is one part family and 10-50 runs that each take seconds.
- **PINNs:** no evidence found that they beat FE for linear elasticity on arbitrary CAD (gap: I did not find a 2025-2026 head-to-head benchmark).

**What the vendor "AI simulation" products do and require:**

| Product | What it is | Data requirement (as published) | Fit for this app |
|---|---|---|---|
| Ansys SimAI | Cloud SaaS; trains geometry-to-field models on the customer's own simulation results | Docs: if more than 50 simulations are available, start with a minimum of 10 for a first model, then add data progressively [V] [21]. Ansys product manager: no fewer than 30 for a reliable model [V] [22]. More data needed for scalar-output training; data locations must be consistent [V] [23] | Cloud dependency; a pattern to learn from, not a component |
| Altair physicsAI (Altair is now Siemens) | Geometric deep learning on meshes in HyperWorks/SimLab | Count "will vary between projects"; higher variability needs more examples; training time roughly linear in dataset size; transfer learning for small sets [V] [24][37]. Varying inputs such as thickness must be included as features [V] [25] | Same pattern; proprietary |
| Neural Concept | Enterprise CAD-native 3D deep-learning platform; launched an "AI Design Copilot" at CES 2026 [V, vendor] [26] | No public numbers found | Proprietary, enterprise |
| PhysicsX | Platform with Simulation Workbench, AI Workbench and engineering apps; access to NVIDIA PhysicsNeMo; own "Opora" framework [U, aggregator] [27] | No public numbers found | Proprietary, enterprise |
| Navasto | Not verified in this session (gap) | -- | -- |

**Verdict [E].** All of these are amortization plays: they pay off for organizations that run the same product family thousands of times. For one engineer whose solver takes seconds, the fastest "surrogate" is a faster solver plus a GP on the scalars. Revisit field surrogates only if the app later accumulates a large, consistent run history (hundreds of runs per family). The run database schema should be designed now so that this stays possible: geometry hash, parameters, mesh, fields.

### 2.5 Correctness under speed: gates before the agent sees a result

**Proposed gate set**, in order. "Block" means the result is returned to the agent only as an error with a diagnosis. Thresholds are [E] unless noted.

1. **Input gates (block):** explicit, consistent unit system (for example mm-N-MPa-tonne); mesh mass from density matches CAD mass within 1%; every body has a material; no rigid-body modes (zero-pivot or near-zero-eigenvalue check).
2. **Mesh quality gate (block or warn):** positive Jacobians, aspect-ratio and dihedral limits; mandatory after morphing [32].
3. **Solver gate (block):** relative residual ||Ku - f|| / ||f|| below about 1e-8 in FP64, mandatory after FP32 factors or iterative solves; if iterative refinement does not converge, rerun on the CPU FP64 path automatically.
4. **Equilibrium gate (block):** reaction forces and moments balance applied loads within about 0.1%.
5. **Linearity validity gate (warn):** max displacement / min wall thickness above about 0.5, or peak strain above yield strain, means "linear static may be invalid; consider the nonlinear study".
6. **Singularity gate (warn, and change which number is reported):** COMSOL: a singular peak keeps growing with refinement and is "determined only by the mesh", while stresses 2-3 elements away and integrated quantities converge [V] [34]. Detection [E]: compare peaks on two meshes (ratio ~1.5); growth above ~10-15% at a sharp re-entrant edge, point or edge constraint, or point load flags a singularity. Then report the stand-off stress, or ask whether a fillet or distributed support should be modeled.
7. **Convergence gate (final recommendation only):** three-grid Richardson extrapolation and GCI on the governing QoI at t*, with Fs = 1.25 (Roache and ASME PTC 61 report 95% confidence over more than 500 cases; Fs = 3.0 for two grids) [V] [33]. GCI needs the asymptotic range and can understate uncertainty when the observed order is poorly estimated [V] [33], so fall back to a conservative band when the observed order is outside about 0.5-3. A cheaper per-run indicator [E]: Zienkiewicz-Zhu recovered-stress error, to drive local refinement and warn.
8. **Safety factor [E]:** allowable / equivalent stress (yield and von Mises for ductile metals; ultimate and max principal for brittle materials and many printed polymers), with the governing location and its singularity status. Match Fusion's definitions for comparability (not verified here; gap).
9. **Cross-variant sanity (warn):** responses should be monotone and smooth across the sweep; a jump usually means a meshing artifact.

### 2.6 Scheduling: a job queue for 64 cores and 2 GPUs

**Design [E], informed by the measurements above:**
- **Jobs as a DAG:** `geometry(param)` -> `mesh` -> `assemble` -> `solve(static)` -> `eigen(modal|buckling)` -> `post` -> `gates` -> `summarize`. Each node declares its resource needs: CPU threads, RAM, GPU memory, and whether it needs the Fusion process.
- **Resource pools:** "fusion" with capacity 1 (Fusion API work is effectively serialized through one desktop process [U; verify]); "cpu" as 4 workers x 16 threads so meshing and CPU solves run side by side; "gpu0" and "gpu1" with GPU memory budgeted from the analysis-phase estimate (cuDSS exposes memory estimates after analysis [U, earlier agent's notes]; Ansys rules give a prior [9]). Pipeline: geometry for variant k+1 runs while variant k meshes and variant k-1 solves.
- **GPU memory for a 1M DOF factorization:** the Ansys rule (10-20 GB/MDOF in-core, +50-100% for higher-order 3D) gives about 15-40 GB in FP64 [V for the rule] [9]; FP32 factors halve that. So a 1M DOF TET10 factorization fits on one 48 GB A6000 in FP32 with high confidence and in FP64 in most cases, with cuDSS hybrid memory for the tail [1][2]. Do not split one job across both GPUs unless it does not fit: NVLink offers 112 GB/s [V] [7], but two independent variants double throughput with zero communication.
- **Overlap:** while a GPU factorizes, CPU workers mesh upcoming variants (Gmsh HXT is multi-threaded [15]) and post-process finished ones.
- **Priorities:** interactive single run (user watching) > study runs > background convergence checks > speculative prefetch (for example pre-meshing neighbors of the current best t).
- **Cancellation:** run each solve in a worker process so cancellation means killing the process; library factorization calls are generally not interruptible mid-call [E]. Finished variants stay in the cache.
- **Windows notes [U]:** CUDA MPS (sharing one GPU across processes) is a Linux feature as far as I know. On Windows, use one GPU-owner process per card and run concurrent jobs as CUDA streams inside it.
- **MKL on AMD [U]:** Intel's PARDISO 2026 article (July 2026, up to 12x faster factorization than oneMKL 2024.0, "aggressive" reordering mode for large factors [V] [12]) benchmarks only on Xeon. Benchmark it against MUMPS on the 3990X before committing.

### 2.7 Live physics: how Discovery and SimSolid get near-real-time results

**Ansys Discovery (Explore mode, formerly Discovery Live).** Ansys describes proprietary finite volume (with LES) for fluids and finite elements for thermal and structural, on a voxel-based discretization that eliminates mesh generation [V, vendor forum snippet] [35]; a 2017 Ansys Advantage article says the solver was built from the ground up for GPUs [V] [35]. Voxel resolution is bounded by GPU memory, so thin features may be missed [V, forum and partner blog] [35]. 2025 R2 added body-of-influence sizing and sharp-edge capture, pitched as improving accuracy and GPU memory usage, and accuracy comes from the meshed "Refine" mode [V] [35]. Algorithm class [E]: GPU structured-grid FE with matrix-free iterative solvers, probably mixed or single precision; low setup cost and high bandwidth use make it interactive. No peer-reviewed description was found (gap).

**Altair SimSolid (now owned by Siemens via the Altair acquisition [V] [36]).** The method rests on "extensions to the theory of external approximations", a generalization of FEM [V] [36]: basis functions are built on the fly in physical coordinates on arbitrarily shaped elements (geometry-function decoupling), DOFs are functionals (boundary integrals) rather than nodal displacements, and accuracy is controlled by multi-pass adaptive refinement that raises the polynomial degree. A vendor case study solved a model of many thousands of parts in 11.5 min with 3 adaptive passes and under 6 GB [V, vendor] [36]. The NAFEMS verification problems were supplied by Altair, so they are not independent [V] [36]. I found no documentation that SimSolid uses GPUs (gap).

**Open equivalents and feasibility [E].** I found no open-source implementation of SimSolid-style external approximations. A Discovery-like tier is buildable from known parts: voxel or octree hex meshes from the B-rep (or a narrow-band SDF) and FP32 matrix-free elasticity with geometric multigrid on the GPU, which plays to the A6000's 38.7 TFLOPS FP32 and 768 GB/s. The caveat is Discovery's: stair-stepped boundaries corrupt surface stresses, exactly where peak stress lives, so use it only as a sketch-level preview backed by the meshed TET10 path for decisions. Likely 2-4 months for one strong developer; not v1.

## 3. Comparison table: techniques for the hero workflow

| Technique | Speed gain vs naive remesh+solve | Accuracy risk | Effort | v1? |
|---|---|---|---|---|
| Pipelining regen / mesh / solve across variants | 2-4x sweep wall time [E] | None | Low | Yes |
| Concurrency (4 CPU workers + 2 GPU slots) | ~4-6x sweep throughput [E] | None | Low-medium | Yes |
| Physics-shaped fit + Brent instead of a dense grid | 2-3x fewer solves [E] | Low if gated by confirmation solves | Low | Yes |
| Result and mesh cache, keyed by content hash | Large for repeated questions [E] | None | Low | Yes |
| FP32 GPU factorization + FP64 refinement | Maybe 2-5x per solve vs CPU FP64 [E] | Low with residual gate; fails on ill-conditioned models (fallback) | Medium | Yes, behind a gate |
| GPU FP64 PCG+AMG | Bandwidth-bound, maybe 3-10x [E] | AMG robustness on thin TET10 | Medium | Prototype |
| Reuse of symbolic analysis (fixed connectivity) | Saves the analysis phase, often a large share [V/E] | None | Low (if morphing exists) | v1.5 |
| RBF morphing within thickness buckets | Removes regen + remesh per variant | Mesh distortion; needs quality gate | Medium | v1.5 |
| Shell idealization, thickness as property | Removes regen + remesh entirely; affine in t | Misses junction and fillet stress; midsurface extraction | Medium-high | v1.5, opt-in |
| CA reanalysis / preconditioning with baseline factors | Good for local edits; weak for global thickness [V] | Low with residual gate | Medium | Later |
| POD / reduced basis | Very fast online | Local stress trust issues | High | Later |
| Neural field surrogates | Very fast online | Generalization; needs 10s-100s of runs [V] | High | No |
| GPU voxel live preview | Interactive | Boundary stress inaccurate | High | Later |

## 4. Risks, unknowns, and what to prototype first

**Risks:**
1. **Fusion regeneration latency and serialization.** If each parameter change plus STEP export takes 10+ s, it dominates the sweep. Unknown until measured. Mitigations: batch-export all variants first; morph; use shells.
2. **The FP32-factor path fails on thin-walled, high-aspect parts.** Iterative refinement may stall when the condition number approaches 1/eps_single. The automatic fallback to CPU FP64 must be in place from day one.
3. **AMG robustness for TET10 elasticity** with thin walls and near-incompressible materials. It needs a rigid-body near-null space (FEniCSx's demo uses 6 rigid-body modes [V, snippet]) and may still need many iterations.
4. **Singularity handling.** Most user CAD has sharp re-entrant edges and idealized supports. Without the singularity gate, the agent will confidently report mesh-dependent peaks and recommend thicknesses that are too large.
5. **Benchmark extrapolation.** Every time figure in this report for the owner's machine is an estimate. Vendor speedups (cuDSS on B200/H100, PARDISO on Xeon 6980P) do not transfer directly to an A6000 or a 3990X.

**Prototype first (about 1-2 weeks):**
1. **Solver bake-off on 3 real owner parts** at 300k, 500k and 1M DOF TET10. Compare:
   - (a) MUMPS and PARDISO on the CPU at 16/32/64 threads.
   - (b) cuDSS FP64 versus FP32-downcast factors plus refinement on one A6000.
   - (c) PCG+AMG on the GPU.

   Record analysis, factorization and solve times separately, plus peak memory and the final residual.
2. **Fusion latency probe:** time a parameter change, regeneration, and STEP export through the owner's Fusion MCP server for 10 thickness values.
3. **End-to-end 10-point sweep** with pipelining and concurrency, measuring wall time against the targets in section 1.
4. **Gate harness:** equilibrium, residual, singularity and GCI checks on NAFEMS LE10, using the reference sigma_y(D) = -5.38 MPa [V] [14], plus one owner part with a known sharp corner.

## 5. Decisions for the owner

1. **How variants are generated. Recommendation: CAD regeneration per variant in v1, fully pipelined; add morphing buckets and an opt-in shell mode in v1.5.**
   - CAD regeneration is the only fully general path and matches how the owner thinks in Fusion parameters.
   - Pipelining hides most of its cost for sweeps of about 10 points.
   - Morphing and shells are big wins but carry accuracy and automation risks that need the gates first.
2. **Precision and solver strategy on Ampere A6000s. Recommendation: CPU FP64 sparse direct as the reference and fallback; GPU FP32-factor plus FP64-refinement and GPU FP64 PCG/AMG as accelerators, accepted only when the residual gate passes.**
   - This uses the hardware's real strengths (GPU bandwidth and FP32, CPU FP64) and never trades correctness for speed silently.
3. **Who owns the optimization loop. Recommendation: a built-in study engine with asynchronous MCP tools, Optuna ask/tell storage underneath, and the agent as problem-setter and interpreter.**
   - It is faster and cheaper in tokens, survives context loss, and keeps the human-visible study history in one place.
4. **The ML ambition for v1. Recommendation: GP or power-law scalar surrogates only; no neural field surrogates; log every run in a schema that would allow training later.**
   - Vendor guidance and recent papers show field surrogates need more data, and generalize less, than a single user's sweep provides. Fast exact solves beat approximate ones at this scale.

## 6. Open questions (not resolved in this session)

- Measured Fusion API regeneration and STEP export latency (owner's server).
- cuDSS 1.0 support on Windows with sm_86. Windows x86-64 is documented from v0.1.0; v1.0 notes do not restate it; the A6000's architecture is not named explicitly. Also its license terms for redistribution (likely covered by the solver-stack agent).
- Whether cuDSS 1.0's "double-precision emulation" option helps on GA102. It is likely aimed at tensor-core GPUs; untested.
- Published TET10 timings for PARDISO or MUMPS on a 64-core Zen 2 at 500k-1M DOF (none found; benchmark it).
- Exact safety-factor definitions used by Fusion Simulation; Navasto's current status and data requirements; PINN-vs-FE benchmarks for 3D elasticity; Geom-DeepONet training set size.

## 7. Sources

1. https://developer.nvidia.com/blog/accelerating-direct-sparse-solvers-for-computational-engineering-with-nvidia-cudss-1-0/ -- cuDSS 1.0 (post dated Nov 23, 2026): geometric-mean speedups vs MKL 2026.1 on B200 (analysis 2.5x, factorization 5.9x, solve 151x), hybrid memory (~30% less device memory).
2. https://docs.nvidia.com/cuda/cudss/latest/release_notes.html -- cuDSS feature history: Windows x86-64 from v0.1.0, MGMN v0.3.0, hybrid memory v0.3.0, uniform batch v0.6.0, MG mode v0.7.0, downcast factors and double-precision emulation in v1.0.0.
3. https://arxiv.org/pdf/2403.15913 -- MadNLP/ExaModels: cuDSS time dominated by symbolic analysis; refactorization and backsolve fast (search snippet only).
4. https://arxiv.org/pdf/2606.17850 -- CUTh-Solver (2026): GPU direct-solver setup dominates single-RHS cost; direct pays off with many RHS (search snippet only).
5. https://www.nextplatform.com/2020/10/12/nvidia-previews-ampere-kicker-to-turing-gpu-accelerator/ -- GA102 FP64 rate is 1/64 of FP32 (2 FP64 units per SM).
6. https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf -- GA102 whitepaper (located; FP64 section not retrieved).
7. https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a6000-datasheet.pdf -- RTX A6000: 768 GB/s, 38.7 TFLOPS FP32, 48 GB, NVLink 112 GB/s (via search summary of datasheet and vendor pages).
8. https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/installation/unix_gpureqt.html (also v251 Windows page) -- Ansys: only strong-FP64 GPUs recommended for sparse direct; RTX A6000 (0.6 TFLOPS FP64) recommended for iterative/mixed, not sparse direct.
9. https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/ans_per/perlineqsolv.html -- Sparse solver memory: ~10-20 GB/MDOF in-core, ~1 GB/MDOF out-of-core, +50-100% for higher-order 3D; forum example of ~45 GB/MDOF (unverified user report).
10. https://hothardware.com/reviews/amd-ryzen-threadripper-3990x-cpu-review?page=3 -- 3990X measured memory bandwidth about 55 GB/s, quad-channel DDR4-3200.
11. https://en.wikichip.org/wiki/amd/ryzen_threadripper/3990x -- 3990X: 4 channels, 95.37 GiB/s (102.4 GB/s) theoretical.
12. https://www.intel.com/content/www/us/en/developer/articles/technical/pardiso-2026-performance-breakthrough.html -- oneMKL PARDISO 2026.0 (July 10, 2026): up to 12x factorization speedup vs 2024.0, aggressive mode iparm[1]=43; Xeon-only benchmarks.
13. https://community.intel.com/t5/Intel-oneAPI-Math-Kernel-Library/PARDISO-Scalability/m-p/1022096/highlight/true -- Forum anecdote: ~800k-unknown elastic problem, ~1,434 s factorization single-thread (unverified setup).
14. https://www.seamplex.com/feenox/tests/nafems/le10/README.pdf -- Parametric NAFEMS LE10 benchmark (Nov 2021): Gmsh TET10 mesh of 205,441 nodes in ~1.3 s wall; FeenoX serial reference run 94 s; Sobol-sequenced cached parametric runs; reference -5.38 MPa.
15. https://arxiv.org/abs/1805.08831 -- Marot, Pellerin, Remacle: parallel Delaunay (HXT, in Gmsh 4) producing 3 billion tetrahedra in under a minute on a 64-core AMD EPYC.
16. https://calculix.discourse.group/t/pastix-solver-performance/2525 and https://calculix.discourse.group/t/calculix-with-pastix-and-cuda/2502 -- CalculiX+PaStiX: single-precision direct solve plus double-precision iterative refinement by default; reported speedups up to 8x for 1-5 MDOF (forum claims, mixed reports).
17. https://mediatum.ub.tum.de/doc/1575696/1575696.pdf -- TUM thesis: enhanced PaStiX 2.6-12.7x faster than PARDISO in CalculiX (via search summary).
18. https://calculix.discourse.group/t/power-comparison-calculix-2-21-2-19-2-2-18-to-code-aster-17-0/3932 -- April 2026 forum claim: CalculiX+PARDISO scales to ~200k nodes per core (no timings given).
19. https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GPSampler.html -- GPSampler constraints semantics (experimental), v4.5 constrained LogEHVI and constraint sign change.
20. https://pypi.org/project/optuna/ , /botorch/ , /ax-platform/ , /smt/ , /pymoo/ , /nevergrad/ , /scipy/ , /gpytorch/ -- Latest versions, upload dates and license fields queried via the PyPI JSON API on 2026-12-18.
21. https://simai-pro.docs.ansys.com/version/stable/user_guide/data_preparation/step_data_selection.html -- SimAI: start with at least 10 simulations, add data progressively.
22. https://www.digitalengineering247.com/article/read-this-before-you-develop-a-surrogate-simulation-model/cfd -- Ansys product manager: no fewer than 30 simulations; experts avoid fixed numbers.
23. https://ansyshelp.ansys.com/public/Views/Secured/SimAI/v000/en/SimAI_ug/SimAI_ug/C_UG_SAI_faq.html -- SimAI FAQ: substantially more data for scalar predictions; consistent data locations required.
24. https://community.altair.com/discussion/33338/13-frequently-asked-questions-about-altair-physicsai -- physicsAI: data needs vary with variability; training time roughly linear in dataset size.
25. https://help.altair.com/simlab/help/en_us/topics/PhysicsAI/physicsai_faq_data_and_formats.htm -- physicsAI: varying inputs such as thickness must be included in training.
26. https://www.neuralconcept.com/ces-2026 -- Neural Concept AI Design Copilot (vendor).
27. https://research.contrary.com/report/physicsx -- PhysicsX platform description (aggregator; unverified).
28. https://arxiv.org/html/2601.23177 -- MeshGraphNet-Transformer (2026): surrogates generalize reliably only to scenarios similar to training.
29. https://arxiv.org/html/2606.08287v1 -- Geometry-generalizing MeshGraphNet for stress (2026): R^2 0.97 on one unseen geometry; geometric dissimilarity limits generalization.
30. https://arxiv.org/abs/2403.14788 -- Geom-DeepONet (2024): under 2 MPa stress error, over 10^5x faster than implicit FE for large meshes.
31. https://link.springer.com/content/pdf/10.1007/s00158-003-0302-y.pdf and https://arxiv.org/pdf/2302.02171 -- Kirsch Combined Approximations reanalysis; high-rank modifications limit direct reanalysis gains.
32. https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/mech_struct_opt/ds_topo_shape_process_shape.html and https://cg.cs.tu-dortmund.de/publications/2014-rbf.pdf -- Morphing: large deformations cause FE approximation errors (Ansys); triharmonic RBF morphing preserves quality until remeshing is needed.
33. https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html , https://arxiv.org/pdf/2103.14559 , https://arxiv.org/pdf/2610.14027 -- Richardson/GCI method; Fs = 1.25 for three grids (95% confidence per Roache/ASME PTC 61), 3.0 for two grids; known limitations.
34. https://www.comsol.com/blogs/singularities-in-finite-element-models-dealing-with-red-spots/ and https://www.comsol.com/blogs/how-should-i-evaluate-singular-stress-fields -- Singular stresses grow with refinement; evaluate 2-3 elements away; integrated quantities converge.
35. https://www.ansys.com/content/dam/product/3d-design/discovery/ansys-discovery-live-aa-v11-i3-12.pdf , https://innovationspace.ansys.com/knowledge/forums/topic/what-simulation-technology-does-ansys-discovery-use-in-explore-mode/ (search snippet; page redirected), https://innovationspace.ansys.com/forum/forums/topic/effects-of-gpu-on-discovery-live , https://www.ansys.com/blog/whats-new-ansys-discovery-2025-r2 , https://www.ansys.com/blog/whats-new-ansys-discovery-2026-r1 -- Discovery: GPU-native, voxel-based FV/FE, voxel resolution bound by GPU memory, Refine mode for accuracy, 2025 R2 structural sizing controls.
36. https://help.altair.com/ss/en_us/topics/simsolid/get_started/background_theoretical_r.htm , https://altair.com/docs/default-source/resource-library/altair_whitepaper_simsolid-technology-overview_10_30_2020.pdf , https://altair.com/blog/articles/Large-model-analysis-using-Altair-SimSolid , https://nafems.org/publications/resource_center/simsolid-2022-verification-problems , https://www.siemens.com/th-th/products/simcenter/mechanical-simulation/simsolid/ -- SimSolid theory (external approximations, functional DOF, multi-pass adaptivity), vendor large-assembly timing (11.5 min, 3 passes, under 6 GB), vendor-supplied NAFEMS verification, Siemens ownership.
37. https://help.altair.com/simlab/help/en_us/topics/PhysicsAI/model_train_t.htm -- physicsAI transfer learning for small datasets.
