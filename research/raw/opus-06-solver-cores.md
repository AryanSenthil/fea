# Open-source FEA solver engines to build on (or the case for writing our own)

Agent: opus-06 (Claude Opus 5.5). Date: 2026-12-18. Scope: solver engines and libraries only (meshing, geometry, UI and MCP design belong to other agents).

Conventions: "Verified" means I read it in a primary or near-primary source this session (cited by number). "Inference" means my reasoning from verified facts. "Unverified" means it comes from prior knowledge or a search snippet that I did not confirm. Where a release page shows only day and month, I give the year I infer from the version sequence and mark it.

## 1. Executive summary

- **Use CalculiX as the v1 solver backend. Drive it as a separate executable through generated `.inp` decks, and parse the `.frd`/`.dat` results yourself. (Confidence: high.)** It is the only open-source engine that covers analysis types 1-7 natively, runs natively on Windows, and has a proven integration pattern (PrePoMax, FreeCAD FEM). Version 2.24 came out around 22 Nov 2026 [3]. It is GPL-2.0-or-later (from prior knowledge, not re-checked this session). Running it as a separate process keeps the owner's app proprietary, provided we ship the ccx source and any patches to it.
- **Put an engine-neutral "study/job" layer in front of the solver from day one. (High.)** The MCP tools, the result schema and the UI should speak our own model (parts, materials, loads, studies, result fields), not CalculiX keywords. This one choice is what keeps us out of a corner. It lets a faster in-house linear core, or another engine, replace CalculiX one analysis type at a time.
- **For the hero sweep, get throughput from running many jobs at once before writing a GPU solver. (High.)** Measured data: on a 6-core Ryzen, 2.24-based CalculiX solves a 716k-equation model in 52.6 s with MUMPS and 59.5 s with PARDISO [2]. Inference: on the 64-core 3990X, a 200k-500k DOF linear static plus modal run should take tens of seconds, and running 8-16 such jobs in parallel makes a 20-point thickness sweep a matter of minutes. Benchmark this first (Section 5).
- **GPU strategy: mixed precision, not FP64. (High.)** The brief understates the problem. GA102 has 168 FP64 units against 10,752 FP32 cores, a 1:64 ratio, so the RTX A6000 peaks at about 0.6 TFLOPS FP64 against 38.7 TFLOPS FP32 [11]. The path that works is the one in the new cuDSS plugin for CalculiX (17 Dec 2026): factor in FP32 on the GPU, then refine in FP64. It reported 812k equations solved in 18 s against 140 s for PaStiX on the same box (NVIDIA GB10, not an A6000). The same thread reported two silent wrong results [1]. Treat it as promising and not yet production-ready.
- **Phase 2 (after v1 works): build a lean in-house linear core for static, modal, buckling, thermal and thermal stress, on permissively licensed parts (custom assembly plus cuDSS or MKL PARDISO/MUMPS, or MFEM, BSD) and validate it against CalculiX. (Medium.)** Do not start v1 by writing your own solver. The linear analysis types are where a custom GPU core pays off, and where verification against CalculiX is cheap.
- **Explicit dynamics (type 8): defer. If needed sooner, run OpenCourant as an external process. (Medium.)** Siemens took down OpenRadioss on 1 Oct 2026. The community fork OpenCourant (AGPL-3.0) shipped Linux builds on 5 Oct and Windows packages on 6 Oct 2026, under the Rocky Enterprise Software Foundation [6][7]. Its governance is still undefined. Explicit central-difference time stepping is also the best fit for an in-house FP32 GPU solver later, using NVIDIA Warp (Apache-2.0, Windows wheels) [8].
- **Electronics cooling (type 9) is a separate CFD project. (Medium-high.)** The realistic open-source route is OpenFOAM's `chtMultiRegionFoam` (GPL-3.0, unverified). OpenFOAM v2512 (22 Dec 2025) ships a native Windows MinGW build plus WSL and Docker routes [15]. Expect weeks of meshing and case-setup work per geometry class. It is not a sweep-friendly v1 feature.
- **Do not build on code_aster, MOOSE, Firedrake, deal.II or FEniCSx for a Windows desktop v1. (High.)** These are strong engines, but none ships an official, supported native Windows build for the full solver stack. MOOSE is WSL-only [13]. DOLFINx Windows packages are beta or experimental and lack PETSc on Windows [9][10]. I found no official code_aster Windows build [12].

## 2. Candidates: facts per engine

### 2.1 Main contenders (full solvers)

**CalculiX (ccx).** Written in C and Fortran. GPL-2.0-or-later (from prior knowledge, not re-checked this session). Version 2.24 was released around 22 Nov 2026: a PrePoMax forum post dated 23 Nov says it was "published ... yesterday" [3]. Version 2.23 came out on 19 Oct 2025, and a forum post notes the project has moved to one release per year [3a]. The Riks arc-length solver is announced but not in 2.24. CMake build support is "already implemented" [3].

- Windows: official Windows binaries exist. Users report early 2.24 Windows problems: a `ccx_i8` build with "PARDISO library is not linked", and an ACCESS_VIOLATION [3].
- Community builds: the CalculiX-CrunchiX-MultiSolver build ("at feature parity with 2.24") adds MUMPS. It builds natively on Windows with MSYS2 and OpenBLAS, and passes 624 of 635 test decks on Windows [2].
- Linear solvers: SPOOLES, PARDISO, PaStiX, and MUMPS through the MultiSolver build. A 17 Dec 2026 patch adds an optional plugin interface (env var `CCX_SOLVER_PLUGIN`), and the GPL `ccx-cudss` plugin uses it [1].
- Eigensolvers: ARPACK shift-invert Lanczos for `*FREQUENCY` and `*BUCKLE` (unverified this session).
- Embedding: executable plus Abaqus-like input deck. There is no library API.
- Verification: the ccx test suite has 635-643 decks [1][2]. A community validation repo covers NAFEMS LE3 and R0031/1 plus four ISO 10211 cases (CC0) [5].

**code_aster (EDF).** Written in Fortran, C and Python, with Python-scripted command files. GPL license per [12] (GPL-3.0 from prior knowledge). Stable version 17.4 was released in January 2026 according to a CSMA 2026 paper (search snippet, not fetched). Salome-Meca 2025 was released at the beginning of 2026 (same snippet).

- Capabilities (prior knowledge, unverified this session): the broadest in this list, with STAT_NON_LINE, DYNA_NON_LINE (implicit and some explicit schemes), CALC_MODES, mode-based buckling, strong contact and a large validation base.
- Scaling: an EDF paper shows code_aster plus PETSc HPDDM solving 3D elasticity with 6.5M DOF on 64 MPI processes in 37 s, and 22M DOF on 216 processes in 44 s, on EDF's cluster [14].
- Windows: I found only community ports (the SourceForge "asterwin" project, a PyPI "code-aster-win" package that is "in construction"). The conda-forge 17.x builds are linux-64 only [12]. Inference: code_aster on Windows means WSL2 or a container. That is a poor fit for a fast-starting desktop installer.

**Elmer FEM (CSC).** Written in Fortran 90 and C++. GPL with an LGPL solver library (unverified). The current release is 26.2.1 (2026), which added an ADIOS2 output solver [16]. GitHub "Releases" still shows 9.0 (2020), so the project's release page is misleading [16].

- Strengths: multiphysics, especially heat and electromagnetics.
- Structural: linear and nonlinear elasticity, eigenmodes through ARPACK, contact (prior knowledge, unverified). It is weaker than CalculiX for engineering nonlinear contact and plasticity.
- Windows: binaries historically exist (unverified for 26.x).
- Embedding: executable driven by a `.sif` deck.

**Kratos Multiphysics (CIMNE).** C++ core with a first-class Python API. License is BSD-style (exact variant unverified). The latest release is v10.4.4 (06 Oct, year inferred 2026) [17].

- Windows: PyPI `win_amd64` wheels are verified for several 10.4.x applications (ContactStructuralMechanics 10.4.2 for CPython 3.9-3.14, ConstitutiveLaws, LinearSolvers). The StructuralMechanicsApplication wheel on PyPI appeared only at 10.0.0 in what I saw [18].
- Capabilities (prior knowledge, unverified this session): StructuralMechanicsApplication covers static, implicit and explicit dynamics, eigenvalue and prebuckling analysis. Other applications add contact, plasticity and damage, convection-diffusion, and CFD coupling.
- GPU: 10.4.2 fixed the AMGCL solver in GPU mode [17].
- Assessment: the most "embeddable full solver" with a Python API. It is weaker in documentation and polish, and its Windows wheel coverage is uneven.

**MOOSE (INL).** C++ on libMesh, PETSc and SLEPc. LGPL-2.1 (unverified). Very broad thermomechanics with contact. Native Windows is "not yet supported", and WSL is the route [13]. Not viable for a native Windows desktop app.

**FEBio (Utah).** C++, MIT license (since 2.9) [19]. The latest release is 4.13 (04 Aug, year inferred 2026), which fixed initial velocities in the explicit solid solver and sped up octree-based contact [20]. Its focus is biomechanics (hyperelastic and biphasic materials), and it has Windows installers (unverified). Inference: FEBio is a useful permissive reference for nonlinear solids and contact. Its material library is biased toward soft tissue, not metal plasticity.

**OpenCourant (ex-OpenRadioss).** Fortran and C. AGPL-3.0 [7]. Siemens took down the OpenRadioss repository and website on 1 Oct 2026 [6][7]. OpenCourant published Linux x86-64 builds on 5 Oct and Windows and arm64 packages on 6 Oct 2026 [7]. Governance is "not yet defined", and some binary dependencies were reported missing [6].

- Capabilities: production-grade explicit dynamics heritage (crash, drop, impact) and Radioss-format input decks.
- Risks: young fork, uncertain maintainer base, AGPL.

### 2.2 Libraries (build-your-own-core options)

**MFEM (LLNL).** C++, BSD-3-Clause (unverified). The latest release is v4.10 (1 Sep 2026); v4.9 shipped 11 Dec (2025) [4][4a].

- Windows: builds with CMake for "Visual Studio 17 2022" and MinGW [21].
- GPU: CUDA requires CMake 3.17 or newer and the CUDA Toolkit. Parallel builds need hypre. PETSc, SLEPc, SuiteSparse and MUMPS are optional [21].
- Strength: GPU partial assembly for high-order hexahedral elements. Low-order tetrahedral GPU elasticity relies on assembled matrices and AMG, and a GPU study found AMG setup taking more than 50% of time to solution [22 search snippet; unverified detail].
- Assessment: an excellent library, but not an engineering solver. Contact, plasticity and engineering element libraries are our work.

**FEniCSx / DOLFINx.** C++ with Python. LGPL-3.0 (unverified). The latest release is v0.12.0 (11 Dec, year inferred 2026) [9].

- Windows: conda-forge win-64 0.10.0 is "beta", and PETSc/petsc4py "are not available on Windows". JIT compilation needs Visual Studio [10]. Version 0.12.0 adds experimental Test-PyPI wheels for Windows [9].
- Assessment: superb for research. On Windows it lacks the PETSc/SLEPc stack that its eigen and nonlinear solvers need, so it is a poor fit.

**deal.II.** C++. The latest version I found is 9.7.0 (26 Aug 2025), with 9.7.1 on 14 Sep 2025 [23]. Windows support has historically been "experimental", with WSL recommended [23]. The license is LGPL or Apache-2.0 with LLVM exception, depending on version (unverified). It is not a good fit for Windows shipping.

**NVIDIA Warp (`warp.fem`).** Python with JIT-compiled CUDA/C++ kernels. Apache-2.0 [8]. The latest release is v1.20.1 (12 Dec 2026, year inferred) [24].

- Windows: x86-64 wheels with CUDA. Requires CUDA 13.4 wheels, an R580 or newer driver, an sm_75 or newer GPU, and Python 3.11 or newer [8]. The owner's driver 597.x and A6000s (sm_86) qualify (inference).
- `warp.fem` examples include mixed elasticity, nonconforming contact, elastic shape optimization and cantilever topology optimization [8].
- Recent solver features: reusable Krylov solves, FSAI and block-Jacobi preconditioners, float64 tile LU/LDL^T, and cached assembly with CUDA graph replay [24].
- Missing: no built-in engineering material library, no robust frictional contact, and no direct sparse solver for large systems (inference from release notes).
- Assessment: the best permissive GPU toolkit for writing our own explicit-dynamics or matrix-free kernels.

**PETSc / SLEPc.** BSD-2 (unverified). They are the standard scalable solver stack. Native Windows builds are awkward (unverified this session). A 2026 paper adds a device-resident blocked AMG path for 3D elasticity on A100s. It runs 6.3M unknowns on 8 GPUs and gives 1.24x V-cycle and 1.42x SpMV gains at 27 GPUs over scalar formats, but publishes no CPU baseline [22].

### 2.3 Secondary candidates (screened, not recommended for v1)

Versions and licenses below are prior knowledge and were not re-verified this session.

| Engine | Lang / license (unverified) | Why not v1 |
|---|---|---|
| Firedrake | Python/C, LGPL-3 | Linux/macOS focus, PETSc-bound; Windows via WSL |
| SfePy | Python, BSD-3 | Pure Python, slow for 1M DOF; limited contact |
| scikit-fem | Python, BSD-3 | Assembly library only; excellent for prototyping/tests |
| Sparselizard | C++, license unverified | Small team, low recent activity (unverified) |
| GetFEM | C++/Python, LGPL-3 | Has contact/plasticity, but Windows packaging is weak |
| Akantu | C++, LGPL-3 | Research code (explicit/contact), small community |
| libMesh | C++, LGPL-2.1 | MOOSE's base; same Windows issue |
| JAX-FEM | Python/JAX, GPL-3 | JAX CUDA on Windows needs WSL2; GPL; research grade |
| Nutils | Python, MIT | Research/IGA focus |
| DUNE | C++, GPL-2 w/ runtime exception | Framework, steep learning curve, Linux-first |
| PolyFEM | C++, MIT | IPC contact is interesting; research grade, smaller user base |

## 3. Coverage of the nine analysis types

Grades: A = production-ready; B = usable with caveats; C = possible but limited or needs custom work; D = essentially absent; "-" = not applicable. Grades for CalculiX are anchored in [1][2][3] and in the ccx test categories used in [1] (static, contact NLGEOM, frequency, buckle, heat transfer, coupled temperature-displacement). The other grades are my assessment from prior knowledge of each project's documentation and are partly unverified.

| Type | CalculiX | code_aster | Elmer | Kratos | MOOSE | FEBio | OpenCourant | MFEM/FEniCSx/deal.II | warp.fem |
|---|---|---|---|---|---|---|---|---|---|
| 1 Linear static | A | A | A | A | A | B | C (implicit) | B (DIY) | C (DIY) |
| 2 Modal | A | A | A | B | B | C | C | B (with SLEPc/LOBPCG) | D |
| 3 Thermal ss/transient | A | A | A | B | A | B | D | B (DIY) | B (DIY) |
| 4 Thermal stress | A | A | A | B | A | C | D | B (DIY) | C |
| 5 Linear buckling | A | A | B | B | C | D | D | C (DIY) | D |
| 6 Nonlinear static (plasticity, NLGEOM, contact) | A- | A | C | B | A | B | C | C (much DIY) | C |
| 7 Quasi-static event (press/snap fit) | B | A | C | B | B | B | B (mass scaling) | D | D |
| 8 Explicit dynamics (drop/impact) | C | C | D | B | C | C | A | D | C (DIY, good fit) |
| 9 Electronics cooling (CHT) | D | D (code_saturne couples) | B (CHT possible) | B (via coupling) | B | D | - | C | C |
| Windows native | Yes | No (WSL/container) | Yes (unverified 26.x) | Partial (pip wheels) | No (WSL) | Yes (unverified) | Yes (Oct 2026) | MFEM yes; FEniCSx beta; deal.II experimental | Yes |
| Embedding style | Exe + .inp | Python cmd file / exe | Exe + .sif | Python lib | Exe + input / C++ app | Exe + .feb | Exe + deck | C++/Python library | Python library |
| License | GPL-2+ | GPL | GPL/LGPL | BSD-style | LGPL-2.1 | MIT | AGPL-3 | BSD-3 / LGPL-3 / LGPL or Apache | Apache-2.0 |

Notes:
- CalculiX contact covers node-to-surface, surface-to-surface penalty and mortar. Snap fits with large sliding are sometimes fragile. The MultiSolver author notes that MUMPS results differ on mortar-contact decks [2]. Riks (snap-through) is not in 2.24 [3].
- For type 9, OpenFOAM is the realistic open-source option (not graded in the table). See Section 1.

## 4. v1 engine choice: wrap a full solver or build a lean core?

**Option A: wrap CalculiX (recommended for v1).**
- Pros:
  - Covers types 1-7 on day one.
  - Native Windows, already proven in PrePoMax (GPL-3.0, C#, VS2022) and FreeCAD [25][26].
  - Deck generation is plain text and easy for agents to write and test.
  - An existing test suite of about 640 decks [1][2].
  - The GPU path is emerging (the cuDSS plugin) without our own solver work [1].
  - GPL risk is contained by running ccx as a separate process.
- Cons:
  - Process startup and file I/O add overhead per run (mitigate with RAM disk and binary output options; inference).
  - No in-memory API.
  - We are hostage to upstream Windows build regressions: 2.24 PARDISO linking and ACCESS_VIOLATION [3]; one user found the official 2.23 Windows package "twice slower" than a 2.22 PaStiX build [27].
  - PrePoMax held back ccx 2.23 because of a rigid-body-with-shells limitation [28].
  - Result parsing (`.frd`) and keyword coverage are ongoing costs.

**Option B: lean modern core on a library (MFEM, PETSc, deal.II or warp.fem).**
- Pros:
  - In-process API with zero file I/O.
  - Persistent GPU state across sweep points: reuse the mesh topology and the symbolic factorization, only re-assemble and re-factor.
  - Mixed-precision control.
  - Permissive licenses (MFEM BSD-3, Warp Apache-2.0).
- Cons:
  - Types 6-8 (plasticity, finite strain, robust contact, explicit with contact) are each multi-month efforts to reach CalculiX-level robustness.
  - Verification burden.
  - Windows builds of the PETSc/hypre/SLEPc stack with CUDA are painful (inference from [10][21]).

**Recommendation: A then B, behind one abstraction.**
- v1: CalculiX for all structural types, with an engine-neutral study and result model and an MCP surface.
- v1.x: an in-house linear core (types 1-5) that reuses factorization across sweep points and runs on the A6000s in mixed precision. Use CalculiX as the oracle: every in-house result must match ccx within tolerance on a standing regression suite.
- Leave types 6-7 on CalculiX indefinitely unless profiling shows they dominate.
- Type 8: OpenCourant as an optional external process, or an in-house Warp FP32 explicit solver later.

Why not build first: the owner's hero workflow (sweep thickness, report stress, deflection, first mode, safety factor) is linear static plus modal. That is exactly where CalculiX is already strong, and where the speed bottleneck is likely meshing, I/O and orchestration, not the solve (inference; to be measured).

Library pick for B (medium confidence):
- Primary choice: our own tet10/hex20 assembly in C++/CUDA or Rust plus CUDA.
- Direct solve: cuDSS on the GPU (proprietary NVIDIA library; supports Windows x86-64 per its 12.8.1 release notes [29]; redistribution terms unverified) and MKL PARDISO or MUMPS on the CPU.
- Modal: a shift-invert Lanczos/LOBPCG eigensolver.
- Alternative: MFEM if we want a maintained element and assembly framework under BSD.
- warp.fem fits better for explicit and matrix-free work than for implicit direct solves.

## 5. Realistic solve times (200k-1M DOF linear static)

**Measured data points (not on the owner's hardware):**

| Source | Model | Size | Hardware | Time |
|---|---|---|---|---|
| ccx MultiSolver 2.24 [2] | NACA blade | 715,968 eq | Ryzen 5 5600, 6 threads | MUMPS 52.6 s, PARDISO 59.5 s, SPOOLES 252.6 s |
| ccx MultiSolver 2.24 [2] | Compressor rotor (prestress + frequency) | 283,024 eq | Ryzen 5 5600, 6 thr, Windows | MUMPS 115.5 s, PARDISO 130.8 s, SPOOLES 272.5 s |
| same [2] | same | same | same, Linux | MUMPS 76.2 s, PARDISO 85.2 s |
| ccx + cuDSS plugin [1] | Linear static cantilever | 812k eq | NVIDIA GB10 (5 CPU threads) | PaStiX 140 s, cuDSS 18 s (7.9x) |
| ccx + cuDSS [1] | `*FREQUENCY`, 20 modes | 205k eq | GB10 | PaStiX 91 s, cuDSS 18 s |
| ccx + cuDSS [1] | `*BUCKLE`, 5 modes | 278k eq | GB10 | 34 s vs 12 s |
| ccx + cuDSS [1] | Steady heat | 227k eq | GB10 | 24 s vs 6.7 s |
| ccx + cuDSS [1] | Coupled temp-disp | 276k eq | GB10 | 70 s vs 6.8 s |
| ccx + cuDSS [1] | Contact + NLGEOM | 184k eq | GB10 | 159 s vs 21 s |
| ccx + cuDSS, user report [1] | bench models | - | Tesla P100 vs EPYC 7402 (12 thr) | GPU "1.3 to 3 times faster"; 2 silent wrong results found |
| code_aster + PETSc HPDDM [14] | HHO elasticity cube | 6.5M DOF | 64 MPI procs (EDF cluster) | 37 s (134 FGMRES its) |
| same [14] | same | 22M DOF | 216 MPI procs | 44 s |

**Observations:**
- Windows was 1.3-1.5x slower than Linux on the same machine for the same ccx solver [2].
- The 2.24-based MUMPS build was slightly faster than PARDISO in every case reported [2].
- The cuDSS speedups were measured on a GB10 with unified memory. A reviewer warned this "may hide transfer costs" on discrete GPUs [1].
- The cuDSS author found GPU-enabled PaStiX useless on the GB10 "because PaStiX works in FP64" [1]. The A6000 has the same FP64 weakness: 1:64, about 0.6 TFLOPS [11].

**Inference for the owner's machine (not measured; prototype to confirm):**
- 3990X: 64 Zen 2 cores; quad-channel DDR4, about 100 GB/s.
- A6000: 48 GB, about 768 GB/s (datasheet figure, unverified this session).
- Sparse direct factorization of a 3D tet10 model scales roughly as O(n^2) in flops and fill. Expected ranges:
  - About 200k DOF: 5-20 s on CPU.
  - About 1M DOF: 30-120 s on CPU.
  - Memory: 10-40 GB at about 1M DOF.
- A mixed-precision cuDSS factorization on one A6000 should beat the CPU by a few times at 0.5-1M DOF, if FP32 accuracy plus FP64 refinement converges (as in [1]).
- An iterative AMG-preconditioned CG (FP64 SpMV is bandwidth-bound, where the A6000's roughly 7x bandwidth advantage counts) could solve 1M DOF static in a few seconds on GPU. Modal analysis still wants a factorization or shift-invert.
- For sweeps, running 2 GPU jobs plus 4-8 CPU jobs at once matters more than single-run latency.

**Gap:** I found no published benchmark on a Threadripper 3990X or an RTX A6000 for any of these engines.

## 6. Windows reality check

| Native Windows today | Needs WSL2 / container | Notes |
|---|---|---|
| CalculiX (official binaries; MSYS2 MUMPS build with one-line PowerShell install [2]) | code_aster (no official Windows; community ports [12]) | ccx 2.24 Windows builds had early PARDISO and ACCESS_VIOLATION issues [3] |
| OpenCourant (Windows packages since 6 Oct 2026 [7]) | MOOSE ("not yet supported" natively [13]) | Fork is 2.5 months old |
| Kratos (pip win_amd64 wheels, uneven per app [18]) | Firedrake, JAX-FEM (unverified) | |
| NVIDIA Warp (CUDA wheels [8]) | FEniCSx full stack (no PETSc on Windows [10]) | DOLFINx 0.12 has experimental Windows wheels [9] |
| MFEM (CMake + VS2022 [21]) | deal.II (historically "experimental"; WSL advised [23]) | MFEM + CUDA + hypre on Windows: unverified |
| OpenFOAM v2512 (MinGW cross-compiled .exe [15]) | | Known issue: no 64-bit labels with MinGW [15] |
| FEBio, Elmer (installers; unverified for current versions) | | |

Implications for a desktop installer (inference):
- WSL2 dependencies mean a first-run WSL install, a reboot, and cross-filesystem I/O penalties. That is unacceptable for "starts fast" and shippable.
- Native executables (ccx.exe, OpenCourant) can be bundled in the installer, together with their DLLs (MKL or OpenBLAS/MUMPS runtimes). PrePoMax already ships the PARDISO DLLs inside its install [3].
- The data in [2] suggests that on Windows, solver performance depends heavily on the build (compiler, BLAS, threading). We should own our ccx build pipeline (MSYS2 or the new CMake) rather than ship whatever binary is current.

## 7. Verification

- **CalculiX:** test suite of 635-643 decks used to gate builds [1][2]. NAFEMS LE3 and R0031/1 plus ISO 10211 cases in FEA-eng/CalculiX-PrePoMax-Validation (CC0, 18 commits) [5]. No official, complete NAFEMS report.
- **code_aster:** large validation manual and test base, including NAFEMS cases (prior knowledge, unverified this session).
- **Elmer, Kratos, MOOSE, FEBio:** regression test suites (unverified detail). MOOSE has a formal software quality assurance process (unverified).
- **MFEM, FEniCSx, deal.II, Warp:** unit and convergence tests only. Engineering verification (NAFEMS LE1, LE10, FV32 modal, T1-T4 thermal) would be our job.
- **Inference:** whatever engine we ship, we need our own verification suite of NAFEMS-style cases with analytic or reference answers. It should be run through the MCP interface in CI, so agents can prove that a change did not move results. The recommended architecture makes this natural: the same study definition runs on the CalculiX backend and on the in-house core.

## 8. Embeddability evidence (how others drive solvers)

- **FreeCAD FEM:**
  - Writes a single (or optionally split) CalculiX `.inp` deck, always in SI-mm units regardless of project units [26].
  - Runs ccx, then reads the `.frd`. Each time step becomes a separate result object [26].
  - It keeps both a legacy "ccxTools" solver object and a refactored "SolverCalculiX" object [26]. That is the cost of a framework rewrite after years of growth.
  - Users can hand-edit the deck before running [26].
- **PrePoMax:**
  - C# Windows GUI (GPL-3.0, VS2022 solution, a "CaeJob" project for running analyses) [25].
  - The user points it at any ccx executable [3][25].
  - Version 2.4.0 (9 Oct 2025) added a full Abaqus `.inp` exporter and Abaqus as an alternate solver [28]. This is evidence that a deck-based design makes multi-backend support cheap.
  - The costs show up in its forum: holding back ccx 2.23 over a regression [28], Windows build problems in 2.24 [3], and performance swings between builds [27].
- **Mecway:** not researched this session (gap).
- **Lessons (inference):**
  1. Deck generation is cheap. Keyword-coverage drift and result-format parsing are the recurring costs.
  2. Pin and build the solver yourself.
  3. Keep a translation layer so you can swap or add engines.

## 9. Licensing implications (flagged)

- **CalculiX (GPL-2+) and OpenCourant (AGPL-3):** ship them as separate executables that communicate through files or pipes. The usual reading (GNU GPL FAQ on aggregation; not re-fetched this session) is that this does not make the host app GPL.
  - Obligations: provide corresponding source for the shipped binaries and any patches (for example, our build of the cuDSS plugin interface).
  - AGPL's network clause only matters if we ever offer OpenCourant as a hosted service.
  - Do not link ccx code into our process.
- **ccx-cudss plugin:** GPL [1]. It is loaded into the ccx process, so it is fine inside the GPL boundary. cuDSS itself is NVIDIA-proprietary, and its redistribution terms are unverified.
- **Permissive core components:** MFEM (BSD-3, unverified), Warp (Apache-2.0 [8]), FEBio (MIT [19]), PETSc (BSD-2, unverified). MUMPS is CeCILL-C and MKL is Intel's redistributable license (both unverified).
- **LGPL options (DOLFINx, libMesh, GetFEM):** dynamic linking is acceptable, but they bring Windows packaging pain.

## 10. Risks, unknowns, and what to prototype first

**Risks:**
1. **CalculiX Windows build fragility:** 2.24 issues and build-dependent performance [2][3][27]. Mitigation: own the MSYS2/CMake build and gate it with the 640-deck suite.
2. **GPU solver correctness:** silent wrong results in the first cuDSS-plugin reports [1]. Mitigation: always check the residual and backward error, fall back to the CPU solver, and cross-check in a regression suite.
3. **A6000 FP64 weakness:** 1:64 [11]. Mitigation: FP32 factorization or preconditioning with FP64 refinement only. Some ill-conditioned models (thin shells, near-incompressible materials) may fail to converge in FP32 and need the CPU.
4. **OpenCourant viability:** new fork, undefined governance, missing dependencies [6][7].
5. **Contact robustness for snap and press fits in CalculiX:** no Riks in 2.24 [3]; MUMPS differs on mortar contact [2].
6. **Single-developer bandwidth:** an in-house nonlinear or explicit solver is the classic time sink.

**Prototype first (in this order, about 2-3 weeks total):**
1. **Throughput benchmark on the 3990X:**
   - Generate a parametric bracket at 200k, 500k and 1M DOF (tet10).
   - Run ccx 2.24 (official build), the MultiSolver MUMPS build, and PARDISO.
   - Compare 1 job x 64 threads against 8 jobs x 8 threads and 16 jobs x 4 threads.
   - Measure wall time, memory and `.frd` parse time.
   - Also run the same case under WSL2 to quantify the Windows penalty seen in [2].
2. **GPU feasibility on the A6000:**
   - Build ccx-cudss (first on WSL2/Linux, then attempt Windows) and run the same models.
   - Separately, write a roughly 1-day test harness that solves a tet10 linear-elastic system (exported from ccx with its matrix-output option, or assembled by our own code) with cuDSS in FP32+IR and in FP64.
   - This tells us whether the A6000 makes Option B worth building.
3. **Verification seed:** NAFEMS LE1, LE10, FV32 modal, a thermal T-case and Euler buckling of a column, run end to end via MCP on the CalculiX backend.
4. **OpenCourant smoke test:** Windows package, simple drop of a box onto a rigid plane. Record install size, startup, run time and output formats.

## 11. Decisions for the owner

1. **Solver strategy for v1: wrap CalculiX (recommended) or write our own core now.**
   - Wrapping gives types 1-7 in months and lets the effort go into the MCP layer, UI and sweeps, which are the product's differentiators.
   - Revisit after the prototype 1-2 benchmarks show where time actually goes.
2. **License posture: proprietary app with GPL/AGPL solvers as separate, unmodified-or-source-published executables (recommended), or a fully permissive stack.**
   - A fully permissive stack (MFEM/Warp/cuDSS/MKL plus in-house code) means giving up CalculiX's breadth and writing contact and plasticity ourselves.
3. **GPU precision approach: mixed precision on the existing A6000s (recommended), or budget for an FP64-strong GPU.**
   - The A6000s are excellent for FP32 work, visualization, explicit dynamics and mixed-precision solves, but poor for FP64 factorization.
   - Data-center GPUs (H100 class) have full-rate FP64 but are expensive. Decide after prototype 2.
4. **Scope of types 8 and 9 in the first year: defer both (recommended).**
   - Type 8: OpenCourant as an optional external engine, or an in-house Warp FP32 explicit solver in phase 3.
   - Type 9: separate OpenFOAM CHT project, only if electronics cooling becomes a real need.

## 12. Open questions (not resolved this session)

- Exact current licenses of Kratos (BSD variant), deal.II 9.7, Sparselizard and JAX-FEM. Redistribution terms for cuDSS and MKL.
- Whether Elmer 26.2.1 and FEBio 4.13 ship current Windows installers.
- Whether an official code_aster 17.x Windows build exists.
- Whether ccx-cudss builds on Windows x86. Its author asked for x86 reports, and it was only tested on aarch64 and a P100 [1].
- MFEM 4.10 release highlights (the release page has no notes) [4].
- Mecway's solver integration details.
- Any published 3990X or A6000 FEA solver benchmark (none found).

## Sources

1. https://calculix.discourse.group/t/gpu-sparse-direct-solver-for-calculix-via-a-small-solver-plugin-interface-cudss-3-10x-faster-test-suite-passes/4406 - cuDSS plugin (17-18 Dec 2026): timings, FP32+IR design, GPL plugin, 643-deck suite, silent wrong results, P100 report.
2. https://calculix.discourse.group/t/update-ccx-multisolver-mumps-2-24-windows-supported-so-far-faster-than-mkl-pardiso/4387 - MultiSolver 2.24 (11 Dec 2026): MUMPS/PARDISO/SPOOLES timings Windows vs Linux, 624/635 decks on Windows, MSYS2 build.
3. https://prepomax.discourse.group/t/calculix-2-24-has-been-released/3873 - ccx 2.24 release around 22 Nov 2026; no Riks; CMake; Windows PARDISO/ACCESS_VIOLATION issues; PrePoMax ships PARDISO DLLs.
3a. https://prepomax.discourse.group/t/calculix-2-23-has-released/3626 - 2.23 released 19 Oct 2025; once-a-year cadence (search snippet).
4. https://github.com/mfem/mfem/releases - MFEM v4.10 (01 Sep), v4.9 (11 Dec), v4.8 (09 Apr); no notes on the latest.
4a. https://en.wikipedia.org/wiki/MFEM - infobox: 4.10, 1 Sep 2026 (search snippet).
5. https://github.com/FEA-eng/CalculiX-PrePoMax-Validation - NAFEMS LE3 and R0031/1 plus ISO 10211 validation cases, CC0.
6. https://itsfoss.com/news/siemens-openradioss-fork/ (and Phoronix, Tproger, LinuxToday via search results) - OpenRadioss takedown, OpenCourant fork, missing dependencies.
7. https://opencourant.org/ - OpenCourant: AGPL-3.0; 1 Oct discontinuation; Linux builds 5 Oct, Windows and arm64 6 Oct 2026; governance undefined.
8. https://github.com/NVIDIA/warp - Apache-2.0; Windows x86-64 CUDA wheels; R580+ driver, sm_75+, Python 3.11+; fem examples list.
9. https://github.com/FEniCS/dolfinx/releases - v0.12.0 (11 Dec), v0.11.0 (09 Jun); experimental Windows wheels on Test PyPI.
10. https://raw.githubusercontent.com/FEniCS/dolfinx/main/README.md (via search) and https://anaconda.org/conda-forge/fenics-dolfinx - Windows conda beta; no PETSc on Windows; needs Visual Studio.
11. https://www.nextplatform.com/2020/10/12/nvidia-previews-ampere-kicker-to-turing-gpu-accelerator/ and Microway spec table (via search) - GA102 168 FP64 vs 10,752 FP32 cores (1:64); A6000 about 0.6 TFLOPS FP64, 38.7 TFLOPS FP32. GA102 whitepaper table itself not read (unverified).
12. https://sourceforge.net/projects/asterwin/, https://pypi.org/project/code-aster-win/, https://anaconda.org/conda-forge/code-aster, https://audilab.bme.mcgill.ca/sw/code_aster.html (via search) - only community Windows ports; GPL; conda builds linux-64.
13. https://mooseframework.inl.gov/getting_started/installation/windows.html (via search) - native Windows "not yet supported"; WSL route.
14. https://csma2026.sciencesconf.org/688324/document - EDF CSMA 2026 paper: code_aster + PETSc HPDDM, 6.5M DOF / 64 procs / 37 s, 22M DOF / 216 procs / 44 s.
15. https://www.openfoam.com/news/main-news/openfoam-v2512 and https://www.openfoam.com/node/663 (via search) - v2512 released 22 Dec 2025; Windows via WSL, MinGW native, Docker; MinGW 64-bit label issue.
16. https://flathub.org/apps/fi.csc.Elmer and https://docs.csc.fi/apps/elmer (via search) - Elmer 26.2.1, ADIOS2 output solver.
17. https://github.com/KratosMultiphysics/Kratos/releases - v10.4.4 (06 Oct), 10.4.3, 10.4.2; AMGCL GPU fix; new shell elements.
18. https://pypi.org/project/KratosContactStructuralMechanicsApplication/ and related PyPI pages (via search) - win_amd64 wheels for 10.4.x applications.
19. https://en.wikipedia.org/wiki/FEBio (via search) - MIT license since 2.9.
20. https://github.com/febiosoftware/FEBio/releases - FEBio 4.13 (04 Aug), 4.12, 4.11; explicit solver and contact fixes.
21. https://raw.githubusercontent.com/mfem/mfem/master/INSTALL - VS2022/MinGW CMake generators; CUDA needs CMake 3.17+; hypre, PETSc, SLEPc and MUMPS dependencies.
22. https://arxiv.org/abs/2606.24748 - PETSc device-resident blocked AMG for 3D elasticity on A100s (relative speedups only). Also, via search snippets only: arXiv 2210.12253 (AMG setup over 50% of time on GPU) and 2308.09839 (A100 matrix-free elasticity kernels) - unverified details.
23. https://mail-archive.com/dealii@googlegroups.com/msg15820.html and https://zenodo.org/records/8102844/latest (via search) - deal.II 9.7.0 (26 Aug 2025), 9.7.1 (14 Sep 2025); Windows experimental (older thread).
24. https://github.com/NVIDIA/warp/releases - v1.20.1 (12 Dec), 1.20.0, 1.19.0 and earlier: Krylov reuse, FSAI preconditioners, tile LU/LDL^T, fem assembly caching.
25. https://github.com/ISCPC/PrePoMax - GPL-3.0, VS2022 solution, CaeJob project, user-selected ccx executable.
26. https://wiki.freecad.org/FEM_SolverCalculixCcxtools/en (via search) - FreeCAD writes .inp (SI-mm), runs ccx, reads .frd; legacy vs refactored solver objects.
27. https://calculix.discourse.group/t/calculix-and-pastix-solver-windows-version/130 (via search) - official 2.23 Windows build "twice slower" than 2.22 PaStiX build; GPU PaStiX little benefit due to FP64.
28. https://prepomax.fs.um.si/downloads/ and https://prepomax.discourse.group/t/a-new-developer-preview-prepomax-version-v2-4-3-has-been-released/3139 (via search) - PrePoMax 2.4.0 (9 Oct 2025), Abaqus exporter; ccx 2.23 held back over rigid-body/shell limitation.
29. https://docs.nvidia.com/cuda/archive/12.8.1/cudss/release_notes.html (via search) - cuDSS supports Windows x86-64 (Windows 10, 11).
