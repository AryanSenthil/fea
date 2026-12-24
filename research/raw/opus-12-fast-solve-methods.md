# Fast solve methods for quick mode, and GPU solver throughput

Author: research agent opus-12. Date: 2026-12-18. Builds on opus-06, opus-07 and opus-10 (not repeated here). Labels: (E) = my estimate or inference; (U) = unverified or secondhand; everything else has a source in section 6, cited as [n].

## 1. TL;DR

1. **Quick mode is mostly arithmetic, not exotic physics.** 3D sparse direct factorization costs about O(N^2) flops and O(N^(4/3)) memory with nested dissection [1], so five options at 1/4 of the accurate DOF cost about 0.3x one accurate factorization (E). Coarse TET10 with a fixed number of elements through the wall, an FP32 factor refined only to 1e-6, and concurrent lanes should cut GPU time 5-15x against five accurate runs (E).
2. **Rankings survive coarse meshes only if the bias is the same for every option, and that must be engineered.** With one global mesh size, thin walls get fewer layers, so the bias changes with the design variable. Scale the mesh with the parameter (or morph one mesh) so the relative error cancels; order then converges far faster than value [2]. Report pass / fail / too close to call per option, with a band.
3. **The cheapest honest error band:** a Zienkiewicz-Zhu (ZZ) recovered-stress difference (CalculiX already outputs ZZ stress [3]), one two-mesh Richardson calibration on one option applied to all, and the singularity gate. In the accurate lane, a goal-oriented (DWR) estimate is cheap because the adjoint reuses the symmetric factorization (E, from [4]).
4. **Reuse pays only with a fixed sparsity pattern.** cuDSS can reuse analysis, refactorize, uniform-batch and keep FP32 factors [5]; analysis has measured 85x one factorization and over 90% of a first solve [6][7]. But each remeshed STEP variant has a new pattern, so reuse, batching and "factor once, precondition the neighbours" need morphing or thickness as a property: 1.3-3x on top of item 1 (E). Krylov recycling saved 39% of matvecs in one study [8]; not a headline win.
5. **Ray tracing, walk-on-spheres and neural surrogates are not the quick-mode engine.** Walk-on-stars is usable only for scalar PDEs (Zombie, MIT, "research software") [9]; elasticity exists only as 2D research [10]; no work runs it on RT cores (gap). RT cores help point location between meshes, not the linear solve [11][12]. A neural surrogate trained on 381 diverse brackets missed stress peaks (29.5% field error), and its dropout uncertainty was too narrow [13].

## 2. Ranked recommendations

Maturity: High = textbook or shipped in a library; Med = in libraries but untested here; Low = research code. All speedups are (E) unless cited.

### Quick mode (compare 5-10 options at about 1x one accurate wait)

| # | Method | Expected gain | Maturity | License | Windows |
|---|---|---|---|---|---|
| Q1 | Coarse TET10 sized to the parameter (2 layers through the wall); FP32 cuDSS factor refined to 1e-6, not 1e-10; options concurrent on GPU and CPU lanes | 5-15x less GPU time than 5 accurate runs; 5 options in 0.5-1x one accurate wait | High (pieces exist) | cuDSS NVIDIA SLA; Gmsh GPL (separate process) | Yes; cuDSS supports Windows 10/11 [5] |
| Q2 | Error band = ZZ recovered-stress band + singularity gate + one two-mesh Richardson calibration applied to all options | +10-30% cost; gives a stated band | High (ZZ 1992 [14], GCI [15][16]) | In-house; CalculiX ZZS output [3] | Yes |
| Q3 | Pass / fail / too close to call against the user's criterion; escalate only the ambiguous options | Avoids 0-4 accurate runs | High (decision logic) | In-house | Yes |
| Q4 | Morph within a thickness bucket; then reuse cuDSS analysis, refactorize and uniform-batch | 1.3-3x on solve stage; removes 4 of 5 meshings | Med; batch bugs reported [17][18] | cuDSS SLA | Yes |
| Q5 | Factor the middle option once (FP32); solve morphed neighbours by PCG preconditioned with that factor, to 1e-6 | 2-4x per neighbour (triangular solves only) | Med (CA-reanalysis family, opus-10) | In-house | Yes |
| Q6 | Thermal: GPU PCG + AMG for the scalar problem (one third of the elasticity DOF) | 2-5x vs direct at more than 300k DOF | Med | AMGCL MIT; AmgX BSD | AMGCL yes; AmgX Windows builds have broken before [19] |
| Q7 | Buckling and modal: coarse mesh plus LOBPCG warm-started from the previous option's modes, with MAC tracking | about 1.5-2x fewer iterations [20][21] | Med | In-house / CuPy | Yes |

### Accurate mode (converged, every gate)

| # | Method | Expected gain | Maturity | License | Windows |
|---|---|---|---|---|---|
| A1 | FP32 factor + FP64 refinement to 1e-10 with gate and CPU fallback (already planned) | 2-5x vs CPU FP64 (opus-10) | Med | cuDSS SLA | Yes |
| A2 | ZZ- or DWR-driven local h-refinement at hot spots, instead of uniform refinement | 3-10x fewer DOF for the same peak-stress accuracy | High in theory [4][14]; Gmsh size fields (opus-11) | In-house | Yes |
| A3 | DWR goal-oriented estimate on the governing QoI, with the adjoint solved on the existing factors | Error bar for about one extra solve phase | High in theory [4] | In-house | Yes |
| A4 | Two-grid eigen correction: modes on a coarse mesh, then one fine-mesh linear solve per mode on the factor the static step already built [22] | 2-5x vs fine-mesh shift-invert Lanczos | Med (theory proven, our code) | In-house | Yes |
| A5 | 3-mesh GCI on the winner only (Fs 1.25) [15] | Confidence, not speed | High | -- | -- |

Not recommended now: parametric ROM or POD, co-kriging, matrix-free high-order FEM, walk-on-spheres, neural operators (section 3).

## 3. Answers to the questions

### Q1. Ranking reliability and cheap error bands

**When does a coarse mesh preserve the order?** Conforming displacement FE is too stiff: coarse meshes give low displacements and (away from singularities) low peak stresses, and high frequencies. Two options keep their order if their true gap exceeds the difference between their biases (E). That holds when:
- **The bias is a similar fraction for every option.** With one global mesh size, a 2 mm wall gets half the layers of a 4 mm wall, so its stress is under-predicted more; margins compress and close options can swap (E). Remedy: size the mesh in proportion to the varied dimension, or morph one mesh.
- **The governing location is the same across options** (not a fillet in one and a hole in another).
- **The governing location is not a singularity.** At re-entrant corners and point supports the peak grows without bound under refinement. The singularity gate (opus-10) runs in quick mode too, and quick mode ranks on a regularized measure (stress at a fixed offset, or linearized stress).

This matches ordinal optimization: order is more robust to noise than value and converges far faster [2][23], provided errors are correlated across options, which scaled or morphed meshes provide. A 2026 study found strong medium-to-fine mesh correlation and "slightly lower, but still informative" correlation for coarse meshes [24].

**For a thickness sweep the order is often known in advance** (thicker means lower stress). The real question is where each option sits against the target, so quick mode classifies each option as pass, fail or too close to call, with its band. It ranks only non-monotone or competing metrics (mass against margin, frequency, buckling).

**Error estimators: cost against what they give.**

| Estimator | Extra cost | What it gives | Caveat |
|---|---|---|---|
| ZZ / SPR recovery [14] | Post-processing, under 1 s on GPU (E); CalculiX outputs ZZS from reduced-integration points of quadratic tets [3] | Local indicator; approximate band in smooth regions | Not a bound; poor at singularities and on pre-asymptotic meshes; no TET10 effectivity data found (gap). CalculiX's ERR/PSTD/VMSTD are stress-variation measures, "not an error estimator" strictly [25] |
| Explicit residual | Cheap | Refinement indicator | Unknown constants, so no number |
| Goal-oriented (DWR) [4] | One adjoint per QoI: a back-substitution on the existing symmetric factors (E), plus an enriched adjoint (recovery or p+1) | Error in the QoI itself | Point stress needs a mollified (averaged) QoI; more code |
| Two-mesh Richardson | One extra solve at r = 1.5-2 | Extrapolated value; GCI with Fs = 3 for two meshes [16] (1.25 needs three [15]) | Needs the asymptotic range and an assumed p (about 2 for TET10 stress in smooth regions, checked on the 3-mesh accurate run) (E) |

**The cheap combination for quick mode (E):** run the two-mesh Richardson study on one representative option only, apply its relative correction to every option (a scaled mesh makes the relative error transferable), and widen each band by the ZZ spread and the GCI. This adds about one solve, not five. Statistical models that treat mesh density as a fidelity parameter exist [26][27] but are more machinery than 5 options need.

### Q2. Reusing work across variants

**cuDSS phase reuse.** cuDSS separates analysis (reordering plus symbolic factorization), factorization, refactorization and solve [5]. Relevant additions: non-uniform batches (0.4); uniform batches and separate reordering/symbolic phases (0.6); reuse of a user permutation and elimination tree (0.7.1); batch masks (0.8); `CUDSS_CONFIG_DOWNCAST_FACTORS` (FP64 factors stored in FP32, optionally keeping diagonal blocks in FP64), opt-in FP64 emulation and a solve-only memory mode (1.0). nvmath-python exposes plan, factorize and solve in a stateful DirectSolver with explicit batching; its sparse module is still experimental [28].

Evidence on what reuse saves:
- GPU interior-point study: analysis about 3.57 s against about 0.042 s per factorization (about 85x), done once [6].
- Multibody study (Dec 2026): analysis over 90% of the first solve; steady-state cuDSS 1.5-3.3x faster than PARDISO [7].
- cuDSS 1.0 against MKL on a B200: 2.5x analysis, 5.9x factorization, 151x triangular solve [29].
- For FE elasticity, analysis is probably a smaller share (20-60% of a first solve), so pattern reuse is worth about 1.3-2x per variant (E).

The catch: reuse needs an identical sparsity pattern. A new STEP per variant meshed by Gmsh gives a new pattern. Reuse needs morphing within a thickness bucket (opus-10) or shell thickness as a property.

**Batched solves.** Uniform batches suit small same-pattern systems that cannot fill a GPU alone: perhaps 1.3-2x for five 100-150k DOF systems, nothing for one 1M DOF system (E). Forum reports show a performance cliff (batch 15 about 29 s, batch 16 about 222 s; NVIDIA called it a dispatch bug, fix pending) [17] and NaN results in 0.8.0 batches above about 160 [18]. Gate every batched result on its residual.

**Warm starts and Krylov recycling.** A neighbour's solution as initial guess (morphed or interpolated) removes perhaps one of the 6-10 decades PCG must cover: about 10-20% fewer iterations (E). Recycling (GCRO-DR, deflation) carries a subspace across a slowly changing sequence [30][31]; it saved 39% of matvecs (1780 of 4580) in an aerostructural study [8], and gets harder when the mesh changes size [30]. Expect 1.2-1.6x on the iterative path (E); not worth building first.

**Factor once, precondition the neighbours (prototype, E).** Inside a morph bucket, factor the middle option in FP32 and solve each neighbour by PCG with that factor as preconditioner, to 1e-6. A +/-15% stiffness change should take 10-30 iterations, each a pair of triangular solves, the GPU's strongest phase [29]. This is Kirsch's combined approximations in iterative form. Fall back to refactorization above about 50 iterations.

**Concurrency** remains the biggest lever (opus-10). On machine B (32 cores, one GPU that also drives the display), batching and preconditioner reuse matter more (E).

### Q3. Reduced-order and multi-fidelity methods for 5-10 options

- **Parametric ROM / POD / reduced basis:** the offline snapshots are full solves. With 5 options, 3 snapshots plus 2 ROM evaluations saves at most 2 solves and adds a projection error for local stress that needs its own estimator (E). Break-even is about 20+ queries per part family (E). Revisit for sweeps or optimization, or when the shell model makes K affine in t (opus-10).
- **Co-kriging (multi-fidelity kriging)** is available in SMT (BSD, Windows supported) [32]. To fit the cross-correlation it needs about 3-5 accurate points plus the cheap ones, which is about the cost of running everything accurately at 5 options (E). Worth it at 2+ parameters and 20+ candidates.
- **What to use instead (E):** a one-parameter multiplicative bias correction (accurate over quick, from the Richardson calibration or from the one accurate run on the winner), applied across options. That is the simplest multi-fidelity model, and it is explainable.

### Q4. Grid-free and meshless methods, and ray tracing

**State of the art (2025-26).** Walk-on-spheres solves Dirichlet problems; walk-on-stars adds Neumann [33] and a later extension adds Robin (convection) conditions [34]. Variance reduction comes from boundary value caching [35] and harmonic caching (TOG 2025) [36]; volumetric walk-on-spheres (TOG 2025) handles variable media [37]. The open implementation, Zombie, is C++17 header-only, MIT, with Python bindings, covering Laplace/Poisson/screened Poisson with mixed Dirichlet/Neumann/Robin; it calls itself "research software" and documents Mac and Linux builds only [9]. Its geometry back end FCPW (MIT) runs on GPUs through Slang (CUDA/HLSL/Vulkan), ships Windows wheels and does not mention RT cores [38].

**Elasticity.** No practical 3D method. A 2023 branching walk-on-spheres for the 2D Lame equations describes the problem as long open [10]; a "fixed spheres" preprint extends to Lame on unions of discs [39]. Treat it as 3+ years of research (E).

**Which studies (E).** Steady conduction with convection fits when only a few probe values are wanted (temperature at a sensor or hot component): cost per point is independent of mesh size and there is no meshing. Error falls as 1/sqrt(walks), so 1% needs about 10^4 walks. Thermal stress needs the whole temperature field on the structural mesh, where FE wins. Verdict: an optional "thermal probe" tool later; nothing for static, buckling or nonlinear.

**Do RT cores help?** The walk-on-spheres kernel is a closest-point query; RT cores accelerate ray-BVH traversal and ray-triangle tests. Other queries can be mapped onto them: RTNN neighbour search ran 2.2-44x faster than CUDA [40], tet-mesh point location has run on RT cores [11], Monte Carlo light transport ran 1.5-4.5x faster (2025) [41], and a 2026 review of 35 works reports up to 200x in some [12]. No published work runs walk-on-stars on RT cores (gap). In this engine RT cores fit point location for moving fields between meshes (warm starts across remeshed variants, probes, result comparison), radiation view factors later, and rendering (E). They do not speed up the sparse linear solve, the FEA bottleneck. Warp's mesh BVH queries on CUDA cores (U) are probably enough at first.

**SimSolid-style external approximations** remain proprietary (now Siemens), with no open implementation (opus-10).

### Q5. Matrix-free high-order FEM on the GPU on Windows

MFEM's native partial-assembly elasticity targets tensor-product hexes; a 2026 optimization reports 3.6-16.8x end-to-end on CPUs for affine hexes [42], and MFEM 4.8's LOR-AMG elasticity path with GPU operator actions is also hex-oriented [43]. On simplices, libCEED's best GPU backend is MAGMA, not the code-generated CUDA one [44]; I found no Windows/MSVC statement for libCEED (gap). Sum factorization does not apply to tets, so a P2 tet operator costs about a dense 30x30 per element; a 2025 analysis finds SpMV and matrix-free memory traffic comparable [45], and a low-order GPU study found matrix-free about 1-1.5x the SpMV limit [46].

Verdict: low payoff for TET10. It helps only the iterative path and memory above about 2M DOF, not the direct factorization that dominates quick mode (E). If needed, Warp's fem module already has tetrahedral polynomial shape functions [47] for element-by-element kernels inside the same Python engine.

### Q6. Quick methods for buckling and modal

- **Systematic bias.** Conforming FE with consistent mass gives upper-bound frequencies (Rayleigh-Ritz), so coarse frequencies run high by a similar fraction across scaled meshes, and frequency rankings are robust. Coarse buckling load factors usually run high too, but that is not guaranteed, because the geometric stiffness comes from approximate stresses (E). Use the same Richardson calibration as for stress.
- **Across options:** warm-start a block LOBPCG or subspace iteration with the previous option's modes. One report shows warm starts roughly halving iterations (about 15 instead of 30) [21], and the LOBPCG survey notes warm starts as a design feature [20]. Pair this with MAC tracking (synthesis section 5) so mode identity survives mode crossings; degenerate modes need subspace (not vector) matching [21]. On remeshed variants, interpolate the modes first, which is where point location comes in.
- **Coarse plus correction:** Xu and Zhou's two-grid scheme solves the eigenproblem on a coarse mesh, then one linear solve per eigenpair on the fine mesh, and keeps fine-mesh accuracy for conforming elements [22]; an accelerated variant is in [48]. For buckling, the fine static factor already exists, so the correction is mostly triangular solves (E, 2-5x). It suits the accurate lane. Quick mode needs only the first 1-3 buckling factors on the coarse mesh.

### Q7. Neural surrogates and operator learning

Skeptical, with evidence: 79% of ML-for-PDE papers claiming to beat numerical methods used weak baselines, and reporting bias is widespread [49]. A December 2026 GeoTransolver study had 29.5% stress-field error and missed peaks when trained on 381 diverse brackets, 6.6% on 2,138 curated designs of one family, and dropout uncertainty too narrow on the diverse set [13]. Vendor tools need 10-30+ runs per family before a first model (opus-10). For five thicknesses of a new part, a coarse TET10 solve takes seconds, so no surrogate can win.

Evidence that would change this, on the owner's own part families: (1) at equal wall time or GPU energy against Q1, equal or better rank (Kendall tau) and pass/fail accuracy; (2) a stated band that covers the true error at least 90% of the time on held-out families; (3) a working out-of-distribution detector; (4) training data generated by this engine. Keep the run database surrogate-ready (opus-10); revisit after several hundred runs per family.

## 4. Proposed quick-mode recipe: "rank 5 thicknesses" (all figures E)

Assumptions: one part, 5 thicknesses from SolidCraft (one STEP each); accurate mesh about 600k DOF; machine A; static stress against a safety-factor target.

| Step | What | Machine time | GPU time |
|---|---|---|---|
| 1 | Import 5 STEPs, rule-based face selection, unit check (opus-11/13) | 5-10 s, parallel | 0 |
| 2 | Gmsh TET10 with sizing scaled to each wall: 2 layers through the wall, about 4 elements per fillet quarter-arc, coarse elsewhere; target 100-150k DOF; quality gate | 5-10 s, parallel across 4 workers | 0 |
| 3 | Warp assembly; cuDSS FP32 factor, refined to a relative residual of 1e-6; 5 options split across 2 GPUs plus a CPU MUMPS lane | 5-10 s total (about 1-2 s each on GPU) | 5-10 GPU-s |
| 4 | Gates: equilibrium, residual, singularity classification; ZZ recovered stress and band | about 1 s each | small |
| 5 | Calibration: middle option re-meshed at r = 1.5 (about 400k DOF); Richardson with p about 2; correction applied to all 5; GCI (Fs 3) added to each band | 5-10 s | 2-5 GPU-s |
| 6 | Classify pass / fail / too close (gap to target below the band); report margins, bands and governing location per option | under 1 s | 0 |
| 7 | One accurate run on the recommended option (thinnest pass), with 3-mesh GCI; also on any too-close option if the user asks | 30-90 s + GCI 1-2 min (opus-10) | 30-60 GPU-s |

Totals (E): quick answer (steps 1-6) in about 25-50 s and 10-20 GPU-s, against about 150-300 GPU-s plus 5x the meshing for five accurate runs. Quick plus one confirming accurate run is about 1-1.5x one accurate wait, close to the owner's "about 1x".

Error budget for quick mode, peak von Mises at a non-singular location (E):

| Source | Size before calibration | After calibration |
|---|---|---|
| Discretization, coarse TET10 with 2 layers | 5-15% low | +/-3-6%, set by how well the correction transfers across options |
| Solver residual 1e-6 | under 0.01% | under 0.01% |
| Morph or mesh noise between options | +/-1-3% | Included in the band |
| Stated band per option | -- | ZZ spread plus GCI(Fs 3), typically +/-5-10% |

Load, boundary-condition and material assumptions are outside this budget and usually larger. The confidence card must say so.

Rules: declare a rank or pass/fail only when the gap exceeds the combined bands, else "too close at quick fidelity". A singular governing location blocks a quick peak-stress verdict; report a regularized measure and recommend a geometry fix (a fillet) plus an accurate run.

## 5. What to measure in the first two weeks (machines A and B)

| # | Experiment | Pass criterion (proposed) |
|---|---|---|
| M1 | Quick against accurate on 3 owner parts x 5 thicknesses, plus NAFEMS LE1/LE10 | Kendall tau = 1 on non-singular QoIs; no wrong pass/fail (too close is allowed); band covers the true error in at least 90% of cases; quick at most 1x one accurate wall time and 0.3x the GPU time of five |
| M2 | cuDSS phase timing on one A6000 at 100k / 300k / 1M DOF TET10: analysis, FP32 downcast factor, refinement iterations to 1e-6 and 1e-10, solve | 150k DOF quick solve at most 2 s; refinement to 1e-6 in at most 3 iterations; analysis share recorded |
| M3 | Same-pattern reuse on morphed variants: refactorization against full analysis+factorization; uniform batch of 5 and of 16 against a sequential loop | At least 1.5x per variant from reuse; batch at least 1.3x with no NaNs and every residual under the gate |
| M4 | ZZ band effectivity on coarse TET10 (LE10, an owner fillet, a thin wall) | Band covers the fine-mesh error in at least 90% of hot spots; effectivity 0.7-1.5 in smooth regions |
| M5 | Calibration transfer: correction from the middle option applied to the other 4 | Predicted accurate value within +/-3% for at least 4 of 4 options on 2 of 3 parts |
| M6 | PCG preconditioned with the neighbour's FP32 factor, +/-15% thickness | At most 30 iterations to 1e-6; at least 2x faster than refactorization |
| M7 | Eigen: warm-started LOBPCG across morphed variants; two-grid buckling correction | At least 1.5x fewer iterations; two-grid first buckling factor within 1% of the fine-mesh value |
| M8 | Steady thermal, 300k scalar DOF: GPU AMG-PCG against cuDSS | AMG-PCG at least 2x faster, to 1e-8 |
| M9 | Repeat M2-M3 on machine B (1 GPU, also driving the display) | Quick recipe still at most 1x one accurate wall time |
| M10 | Optional, low priority: Zombie walk-on-stars probe temperatures on one thermal part | Within 2% of FE at 10 probes in under 5 s; otherwise drop |

## 6. Sources

Earlier project reports: research/raw/opus-06, opus-07, opus-10, opus-11 (referred to as "opus-xx"); synthesis.md sections 2, 5 and 6.

1. George, Nested dissection of a regular finite element mesh, SIAM J. Numer. Anal. 1973: https://doi.org/10.1137/0710032
2. Ho, Sreenivas, Vakili, Ordinal optimization of DEDS, 1992: https://doi.org/10.1007/BF01797280
3. CalculiX manual, Zienkiewicz-Zhu error estimator (ZZS): https://web.mit.edu/calculix_v2.7/CalculiX/ccx_2.7/doc/ccx/node157.html
4. Becker, Rannacher, An optimal control approach to a posteriori error estimation, Acta Numerica 2001: https://doi.org/10.1017/S0962492901000010
5. cuDSS release notes (0.1-1.0): https://docs.nvidia.com/cuda/cudss/latest/release_notes.html
6. Pacaud et al., Condensed interior-point methods on GPUs (cuDSS analysis vs factorization): https://arxiv.org/abs/2405.14236
7. GPU-accelerated linear solvers for implicit multibody dynamics (Dec 2026): https://arxiv.org/abs/2612.13770
8. Recycling Krylov subspaces for aerostructural adjoint systems: https://arxiv.org/abs/2309.09925
9. Zombie (grid-free Monte Carlo PDE library), README: https://github.com/rohan-sawhney/zombie
10. Shalimova, Sabelfeld, branching random walk on spheres for 2D Lame equations, MCMA 2023: https://www.degruyterbrill.com/document/doi/10.1515/mcma-2023-2008/html
11. Hardware ray tracing for unstructured tet-mesh point location (Utah): https://sci.utah.edu/~will/papers/rtx-points-tvcg20.pdf
12. Meneses et al., Ray tracing cores for general-purpose computing: a literature review (2026): https://arxiv.org/abs/2603.28771
13. Keum et al., End-to-end pipeline for CAE surrogates on SimJEB and DeepJEB (Dec 2026): https://arxiv.org/abs/2612.12282
14. Zienkiewicz, Zhu, Superconvergent patch recovery, IJNME 1992: https://doi.org/10.1002/nme.1620330702
15. Celik et al., Procedure for estimation and reporting of uncertainty due to discretization (GCI), J. Fluids Eng. 2008: https://doi.org/10.1115/1.2960953
16. Roache, uniform reporting of grid refinement studies (Fs = 3 for two grids), J. Fluids Eng. 1994: https://doi.org/10.1115/1.2910291
17. NVIDIA forum, cuDSS uniform batch performance cliff: https://forums.developer.nvidia.com/t/surprising-behaviour-for-cudss-uniform-batch-mode/382920
18. NVIDIA forum, cuDSS 0.8.0 uniform batch NaN above about 160: https://forums.developer.nvidia.com/t/cudss-0-8-0-uniform-batch-ubatch-size-160-nan-solutions-depending-on-the-content-of-unrelated-device-memory/384903
19. AmgX repo and a Windows build failure report: https://github.com/NVIDIA/AMGX ; https://forums.developer.nvidia.com/t/amgx-build-error-with-thrust/297822
20. Knyazev et al., Recent implementations, applications and extensions of LOBPCG: https://arxiv.org/abs/1708.08354
21. Julia Discourse, warm-starting repeated eigenvalue searches (anecdotal, U): https://discourse.julialang.org/t/accelerating-repeated-eigenvalue-searches/114989?page=2
22. Xu, Zhou, A two-grid discretization scheme for eigenvalue problems, Math. Comp. 2001: https://www.ams.org/mcom/2001-70-233/S0025-5718-99-01180-1/
23. Ordinal optimisation, robustness of order to noise (2019): https://arxiv.org/abs/1911.01993
24. Multi-fidelity Bayesian optimisation with mesh-resolution correlation check (2026): https://arxiv.org/abs/2604.26657
25. CalculiX manual, ERR/PSTD/VMSTD stress-variation measures: https://sources.debian.org/data/main/c/calculix-ccx-doc/2.11-1.1/ccx_2.11/doc/ccx/node186.html
26. Tuo, Wu, Yu, Surrogate modeling of computer experiments with different mesh densities, Technometrics 2014: https://doi.org/10.1080/00401706.2013.842935
27. Sequential multi-fidelity design with mesh size as a continuous fidelity (2025): https://arxiv.org/abs/2503.23158
28. nvmath-python sparse DirectSolver: https://docs.nvidia.com/cuda/nvmath-python/latest/host-apis/sparse/generated/nvmath.sparse.advanced.DirectSolver.html
29. NVIDIA blog, cuDSS 1.0: https://developer.nvidia.com/blog/accelerating-direct-sparse-solvers-for-computational-engineering-with-nvidia-cudss-1-0/
30. Wang, de Sturler, Paulino, Large-scale topology optimization with Krylov recycling: https://ideals.illinois.edu/items/11172
31. Soodhalter, de Sturler, Kilmer, A survey of subspace recycling iterative methods: https://arxiv.org/abs/2001.10347
32. SMT (Surrogate Modeling Toolbox), multi-fidelity kriging, BSD: https://smt.readthedocs.io/
33. Sawhney et al., Walk on Stars: https://arxiv.org/abs/2302.11815
34. Miller et al., Walk on Stars with Robin boundary conditions: https://research.nvidia.com/labs/prl/miller2024wost/WoStRobin.pdf
35. Miller et al., Boundary value caching: https://research.nvidia.com/labs/prl/miller2023bvc/bvc2023.pdf
36. Zhou et al., Harmonic caching for walk on spheres (TOG 2025): https://cs.dartmouth.edu/%7Ewjarosz/publications/zhou25harmonic.pdf
37. Miller et al., Volumetric walk on spheres (TOG 2025): https://research.nvidia.com/labs/prl/miller2025volwos/volwos.pdf
38. FCPW, README: https://github.com/rohan-sawhney/fcpw
39. Random walk on fixed spheres for Laplace and Lame equations (WIAS): https://oa.tib.eu/renate/items/c6efe636-78ee-419d-9c58-f6c62a124620
40. RTNN, neighbour search on RT cores: https://arxiv.org/abs/2201.01366
41. Yan et al., RT-MMC, Monte Carlo on ray-tracing hardware (2025): https://arxiv.org/abs/2511.22779
42. Chang et al., Matrix-free high-order elasticity in MFEM (TACO, Dec 2026): https://arxiv.org/abs/2601.08374
43. MFEM 4.8 LOR elasticity miniapp: https://docs.mfem.org/4.8/lor__elast_8cpp_source.html
44. Efficient exascale discretizations (libCEED backends; MAGMA for simplices): https://arxiv.org/abs/2109.04996
45. Comparable memory traffic for SpMV and matrix-free (2025): https://arxiv.org/abs/2506.17471
46. Performant low-order matrix-free FE kernels on GPUs: https://arxiv.org/abs/2308.09839
47. Warp fem, tetrahedron polynomial shape functions: https://warp.readthedocs.io/en/latest/api_reference/_generated/warp.fem.space.shape.TetrahedronPolynomialShapeFunctions.html
48. Hu, Cheng, Acceleration of a two-grid method for eigenvalue problems, Math. Comp. 2011: https://www.ams.org/journals/mcom/2011-80-275/S0025-5718-2011-02458-0
49. McGreivy, Hakim, Weak baselines and reporting biases in ML for PDEs (Nat. Mach. Intell. 2024): https://arxiv.org/abs/2407.07218
