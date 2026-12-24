# Review 02: FEA solver engines and frameworks (stack layer 4)

Reviewer: Claude Opus 5.5, 2026-12-19. Scope: reference and fallback solver, the base of the in-house GPU core, dynamic events, and electronics cooling.

Method: I read the brief, owner-decisions.md, opus-06, fable-01, opus-07, opus-12, opus-13 and synthesis sections 4, 5 and 15. Primary sources were checked this session in two ways:
- directly, through the conda-forge API, the GitHub API, the PyPI JSON API, the CalculiX Discourse API and the dl.openfoam.com listing;
- through three read-only research sub-agents, whose sources are cited.

Labels: (E) = estimate. (U) = unverified; it comes from prior knowledge, or the page could not be fetched. Nothing was installed.

## 1. TL;DR

- **Keep CalculiX 2.24 as the reference and fallback for every study type.** No other open solver covers types 1-7 natively on Windows with a light executable, an Abaqus-style deck that agents write well, and a test suite of about 635 decks. But it is **not** best in class for nonlinear and contact: code_aster is stronger there. code_aster has a much larger constitutive library with MFront user laws, more contact formulations, arc-length control (which CalculiX 2.24 lacks), and a far bigger verification base.
- **New fact: code_aster now installs natively on Windows.** conda-forge has shipped win-64 builds since 18.1.7 (2026-09-23); the latest is 18.1.17 (2026-11-29). These builds are non-MPI and come with MUMPS, MKL and MFront. Every earlier report says "no native Windows". **Add code_aster as a second oracle for nonlinear static and quasi-static (build steps 4-5), gated by a Windows smoke test. The owner decides.**
- **In-house GPU core: keep Warp + cuDSS, but write our own isoparametric TET10 kernels on Warp rather than adopting a framework.** MFEM, NGSolve, FEniCSx, deal.II, Kratos and JAX-FEM all fail the same test: none has a working, documented native-Windows CUDA path for P2-tet elasticity today. Add scikit-fem (BSD-3, pure Python, P2 tets) as an independent CPU cross-check of our element matrices. cuDSS is proprietary (free); it is flagged below as a decision for the owner.
- **Dynamic event: OpenCourant is still the only industrial-grade open explicit solver, but it is weaker than the reports say.**
  - Its last solver release was 11 Oct 2026 (nothing since), it has one main committer, and its governance is undefined.
  - It relies on a closed `hm_reader` binary of community provenance. That is a license-honoring question **the owner decides**.
  - Several report dates are wrong (errata 2-3).
- **Electronics cooling: lean to OpenFOAM (ESI, native MinGW Windows build) over SU2.** The private-use decision removes SU2's main advantage (LGPL versus GPL). On capability, OpenFOAM's chtMultiRegion family is the stronger open CHT code. SU2 8.6.0 (native win64 zips) is the lighter fallback. Private use changes no other ranking: Windows, GPU and capability decide; license no longer tips any choice.

## 2. Verdict table

| Component | Verdict | License | Best-in-class evidence | Customizability | Windows | Last release | Pin |
|---|---|---|---|---|---|---|---|
| Reference + fallback solver | **Keep CalculiX** | GPL-2.0-or-later [1][2] | Only open solver with types 1-7 native on Windows; about 635 test decks; PrePoMax and FreeCAD use it | Source, Fortran UMAT, text decks; no library API | Native: official zip, conda-forge win-64, MultiSolver [2][3][4] | 2.24 (Nov 2026; exact date U) [1] | MultiSolver `v2.24-multisolver-0.2` (2026-12-11) + conda-forge `calculix` 2.24 as a second build [3][4] |
| Second nonlinear/contact oracle | **Add code_aster (the owner decides)** | GPL-3.0-only AND CeCILL-C AND Apache-2.0 AND LGPL-3.0-only (package) [5] | Broadest open nonlinear solids code; about 4,600 verification cases (fable-01 [36]); MFront laws | Python API (`import code_aster`), MFront custom laws (MGIS is a dependency of the win-64 build [5]) | **conda-forge win-64, non-MPI, since 18.1.7** [5] | Tags 17.6.0 (2026-12-11), 18.2.1 (2026-12-18) [6]; conda 18.1.17 (2026-11-29) [5] | conda-forge `code-aster 18.1.17 nompi`, in its own env |
| In-house GPU core toolkit | **Keep NVIDIA Warp; own TET10 kernels** | Apache-2.0 [7] | Only FE toolkit with pip-installable CUDA wheels on Windows; differentiable | Full: Python kernels, readable source | Native win_amd64 wheels (CUDA 13.4 build, R580+) [7] | 1.20.1 (2026-12-12) [7] | `warp-lang==1.20.1` |
| GPU direct solver | **Keep cuDSS (the owner decides: proprietary)** | NVIDIA cuDSS license, proprietary, free, redistributable [8] | 1.0 GA: FP32 storage of FP64 factors, iterative refinement, hybrid memory [8] | Closed; API only | Native win wheel [9] | 1.0.0.35 (2026-10-21/22) [8][9] | `nvmath-python[cu13]==1.1.0` + `nvidia-cudss-cu13==1.0.0.35` |
| Element cross-check (CPU) | **Add scikit-fem** | BSD-3-Clause [10] | Small, readable, has P2 tets (U) | Full | Pure Python | 12.0.2 (2026-06-05) [10] | `scikit-fem==12.0.2` |
| Framework alternatives (MFEM, NGSolve, FEniCSx, deal.II, Kratos) | **Not adopted as the core**; NGSolve optional for cross-checks | BSD-3 / LGPL-2.1 / LGPL-3 / Apache-2.0-LLVM or LGPL-2.1 / BSD-4 | See section 3.3 | High | CPU yes; GPU on Windows no or undocumented | See 3.3 | none |
| Dynamic event (step 6) | **Keep OpenCourant as the candidate, confidence lowered; the owner decides on `hm_reader`** | AGPL-3.0 [11] | Only open industrial explicit code (Radioss heritage, LS-DYNA .k input) | Fortran source | win64 zip, SMP + Intel MPI [11][12] | `latest-20261011` (2026-10-11) [12] | none until step 6; re-check then |
| Electronics cooling (step 7) | **Lean OpenFOAM ESI; SU2 as fallback** | GPL-3.0 / LGPL-2.1 | OpenFOAM is the reference open CHT code; SU2 multizone CHT is mature [13][14] | Both open C++ | OpenFOAM v2606 MinGW .exe [15]; SU2 win64 zips [14] | OpenFOAM v2612 (2026-12-16) [16]; SU2 8.6.0 (2026-10-30) [14] | none until step 7 |

## 3. Per component

### 3.1 Reference and fallback solver: is CalculiX best in class?

What the build order needs: static, buckling plus modal, thermal and thermal stress, then nonlinear (plasticity, large deformation, contact) and quasi-static, all as an oracle that our GPU solver must match.

- **CalculiX (wins as primary).**
  - It covers types 1-7, and its `*BUCKLE`, `*FREQUENCY`, `*HEAT TRANSFER` and `*COUPLED TEMPERATURE-DISPLACEMENT` procedures are mature.
  - It has penalty face-to-face and mortar contact [1] and runs natively on Windows.
  - The MultiSolver build passes 624 of 635 decks on Windows, and MUMPS beat PARDISO in the author's runs [3].
  - Weak points, verified:
    - no Riks/arc-length in 2.24 (forum only, U) [17];
    - MUMPS gives different results on mortar-contact decks [3];
    - explicit contact segfault reports [18];
    - one main developer and one release a year.
  - Verdict: it is the best **fit**, not the best in class for nonlinear and contact.
- **code_aster (best in class for nonlinear and contact; add as the second oracle).**
  - Breadth: STAT_NON_LINE, several contact formulations, arc-length "pilotage", large-strain formulations and a very large constitutive library (all U from prior knowledge; the MFront/MGIS integration is verified as a package dependency [5]).
  - Windows is new and verified: conda-forge win-64 builds have existed since 18.1.7 (2026-09-23) [5]. The win-64 package depends on `mumps-seq 5.8.2` and `mkl`, and it is non-MPI with no PETSc [5].
  - Caveats:
    - Windows has only the 18.x line, which is the testing branch; stable 17.6.0 was tagged 2026-12-11 [6].
    - Its command language is heavy.
    - Windows runs with no MPI.
  - Role: second opinion on steps 4-5, where a single-oracle error (for example the mortar/MUMPS difference) would otherwise go unseen.
- **Kratos 10.4.4 (loses as the reference; an embeddable alternative).**
  - BSD-4-Clause (license.txt) [19]. win_amd64 wheels exist for StructuralMechanics and ContactStructuralMechanics 10.4.4 [20], and it has an in-process Python API.
  - It loses on verification depth and documentation (U), and its PyPI wheels have no GPU (U).
- **Elmer 26.2.1 (loses on structures).** Strong in multiphysics and heat, weaker in nonlinear contact (U). Windows installers are nightly devel builds (2026-09-17), not the tagged release [21]. Optional cross-check for thermal and radiation.
- **MOOSE (rejected):** WSL only [22]. **FEBio 4.13 (MIT) [23]:** biomechanics materials, not metal plasticity. **MoFEM:** Docker/JupyterHub, no native Windows (U); its site now says MIT (U) [24].

### 3.2 Which CalculiX build to pin

- **MultiSolver v2.24-multisolver-0.2** (2026-12-11): Windows zip, MUMPS default, `CCX_JSON=1` JSON output [3][4]. Its README says most new code was written with AI help [4]. That is a reason to keep a second build.
- **conda-forge calculix 2.24**: win-64, plain ARPACK/BLAS build [2] (opus-13). Use it as an independent oracle.
- **Official dhondt.de 2.24 zip**: avoid `ccx_i8` (PARDISO not linked, ACCESS_VIOLATION) (opus-06 [3]).
- **ccx-cudss**: real, but **not merged upstream** [25].
  - It is a 2-commit, roughly 300-line patch posted 2026-12-17 for review. It adds `CCX_SOLVER_PLUGIN`, which hooks the **PaStiX** interface. Neither the MultiSolver zip (MUMPS) nor the conda build (no PaStiX) can load it as-is (E).
  - A P100 tester found 2 silent wrong results. One cause is inside cuDSS: an FP32 run's pivot epsilon carries into the FP64 retry [25].
  - Not for day 1. Track it.

### 3.3 In-house GPU core: build on Warp, or on a framework?

Test applied: TET10 linear elasticity plus eigen plus heat, GPU on **native Windows**, customizable, alive.

| Candidate | License | Native Windows GPU path | TET10 / curved | Why it loses or wins |
|---|---|---|---|---|
| **Warp 1.20.1 + cuDSS 1.0 (nvmath-python 1.1.0)** | Apache-2.0 + proprietary | **Yes**: pip wheels [7][9] | P2 on tets (V per opus-07; U per this check); geometry probably affine (U) | **Wins.** It lacks a direct solver and an eigensolver [7], and cuDSS and our own LOBPCG fill those gaps |
| MFEM 4.10 (2026-09-01) | BSD-3-Clause [26] | Undocumented; PyMFEM 4.10.0.3 has **no Windows wheel** [27] | High-order curved tets yes | GPU partial assembly on simplices covers **mass/diffusion only** [26]. New: a cuDSS interface [26]. Worth revisiting for AMR or high order |
| NGSolve 6.2.2608 | LGPL-2.1-only [27] | CPU wheels on Windows; CUDA needs a source build with reported failures [28] | Curved arbitrary order (U) | Excellent CPU framework; no Windows GPU. Optional CPU cross-check |
| FEniCSx 0.12.0 | LGPL-3.0-or-later | conda win-64 lags at 0.11, **no PETSc on Windows**; cuDOLFINx is Linux [29] | Yes | No eigen or nonlinear stack on Windows |
| deal.II 9.8.0 | Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later [30] | MSVC tested; Kokkos CUDA on Windows undocumented (U) | Simplex support (U) | Heavy C++; GPU matrix-free targets hexes |
| Kratos 10.4.4 | BSD-4-Clause | No GPU in wheels (U) | Yes | A full solver, not a GPU kernel base |
| JAX-FEM 0.0.12 | GPL-3.0 (PyPI metadata conflicting) [31] | **No**: JAX has no native Windows GPU [32] | P2 tets | CPU-only on Windows |
| Firedrake 2026.10 | LGPL-3 (U) | No Windows (WSL/Docker) [33] | Yes | Platform |
| SfePy 2026.3 | BSD (U) | sdist only on PyPI [34] | Yes | No GPU |
| torch-fem 0.16.0 | MIT (U) | PyTorch CUDA on Windows (U) | Hex/shell focus (opus-07) | Watch; Jacobi-PCG only |
| MoFEM | MIT now? (U) | No | Yes | Linux/Docker |

**Recommendation.** Write the TET10 element kernels ourselves on Warp, about 300-600 lines (E): isoparametric shape functions, quadrature, B-matrix, stiffness, consistent mass, geometric stiffness and conductivity. Assemble into `warp.sparse` BSR, then solve with cuDSS through nvmath-python.

This is not "from scratch" in the risky sense: the solver, sparse storage and JIT are reused. The reason not to lean on `warp.fem`'s Tetmesh for production is that it is probably affine geometry (U). Gmsh TET10 meshes have curved mid-side nodes on fillets, which is exactly where peak stresses sit. A subparametric kernel would make the CalculiX-parity gate fail for geometric, not numerical, reasons.

**Design input (new).** The ccx-cudss author chose a **deterministic FP64 factorization** for eigen problems, "so eigenvalue results are reproducible run to run" [25]. Our plan (FP32 shift-invert plus FP64 Rayleigh-Ritz) must add a run-to-run determinism check to the buckling/modal parity gate.

**cuDSS is not open source (the owner decides).**
- Best open alternatives:
  - GPU: AMGCL (MIT) PCG with a rigid-body near-nullspace, already pinned in opus-13, or AmgX 2.5.0 (BSD-3; slow cadence, last tag 2025-12-21) [35];
  - CPU: MUMPS (CeCILL-C) or PARDISO (MKL is proprietary too).
- There is no open GPU sparse direct solver with mixed precision on Windows (U).
- Switching cost: AMG-PCG works for static and steady thermal but makes shift-invert eigen much slower (E). Keep the solver behind one interface so the swap is a configuration change.

### 3.4 Dynamic event (step 6)

- **OpenCourant (keep as the candidate; lower confidence).**
  - AGPL-3.0, a fork with full history [11].
  - Release history [12]:
    - `latest-20261005` already included `OpenCourant_win64.zip`;
    - `20261006` added Linux arm64;
    - `latest-20261011` is the last solver release and added a Windows Intel-MPI engine.
  - Since then there have been only MUMPS build-script tags (2026-11-09) [11].
  - CPU only. One main committer. Governance "not defined" [11].
  - The **closed `hm_reader` binary and extlib were recovered from community copies** [18b]. Whether the fork may redistribute that binary is unclear (U). The owner wants every license honored, so **the owner decides** whether that is acceptable.
- **CalculiX `*DYNAMIC, EXPLICIT`** has massless-contact explicit work credited in 2.24 [1], but explicit-contact crashes are reported [18]. It can serve as a fallback only.
- **code_aster DYNA_NON_LINE** has explicit schemes (DIFF_CENT, TCHAMWA), positioned as a fallback rather than a crash workflow [37].
- **Kratos (BSD-4)** and **FEBio explicit (MIT)**: maturity for metal drop tests is unproven (U).
- **No other organized OpenRadioss fork exists**, only personal mirrors [18b].
- **In-house Warp explicit (opus-07)** is the only GPU route. Its cost is months of contact work.
- Verdict: unchanged plan, but at step 6 run a fresh check of OpenCourant's activity and the `hm_reader` license before any work.

### 3.5 Electronics cooling (step 7)

- **OpenFOAM, ESI build (lean).**
  - v2612 released 2026-12-16 [16]. A native `OpenFOAM-v2606-windows-mingw.exe` exists (the v2612 Windows exe is not yet in `latest/`) [15].
  - Electronics cooling needs conjugate heat transfer with buoyancy, radiation and fans, which the chtMultiRegion family covers (U).
  - GPU offload (v2606+) is experimental, on a separate branch, and non-deterministic, so assume it is not in the MinGW build [38].
  - Foundation OpenFOAM v14 (2026-07-14) runs only under WSL on Windows [39].
- **SU2 8.6.0 (fallback).** LGPL-2.1, native win64 OMP and MPI zips [14], mature multizone CHT [13], experimental CUDA linear solvers [14]. Lighter, but fewer electronics-specific models (U).
- **Rejected:**
  - FluidX3D: non-commercial license, so not OSI open; no CHT [40].
  - NekRS: BSD-3 with CHT, but Windows and WSL are unsupported [41].
  - code_saturne 9.2: WSL only [42].
  - OpenLB and waLBerla: WSL/Linux [43].
  - Elmer: CHT is possible but manual [21].
- Synthesis section 4's "SU2 vs OpenFOAM" tie came from shipping concerns (LGPL), which owner decision 5a removed.

### 3.6 Question 4: does private use change the best choice?

GPL and AGPL obligations start when the software is conveyed. AGPL section 13 adds remote network users of a *modified* version. A local, single-user, undistributed tool triggers neither (U: legal reading, consistent with owner decision 5a).

| Effect | Detail |
|---|---|
| Removed as minuses | code_aster GPL-3, JAX-FEM GPL-3, OpenCourant AGPL, OpenFOAM GPL-3, Kratos BSD-4 advertising clause |
| Ranking changes | Electronics cooling now leans to OpenFOAM, the more capable code; nothing else changes |
| Not changed | CalculiX has no library API, so linking it in-process is moot. code_aster could run in-process through Python, but Fortran crashes and memory growth argue for a worker process |
| Still restricted | FluidX3D (non-commercial use) and the provenance of OpenCourant's `hm_reader` |

Recommendation: solvers stay in separate worker processes for crash isolation and for a clean path if the tool is ever shared. Pure-Python GPL libraries may be imported in-process where that removes file round-trips.

## 4. Errata in the earlier work

| # | File / place | Claim | Correction | Source |
|---|---|---|---|---|
| 1 | opus-06 s1, s2.1, s6; fable-01 s1, s2.2, s3; synthesis s5 | code_aster has no native Windows build; conda-forge is linux-64 only | conda-forge win-64 (nompi, MUMPS + MKL + MFront) since 18.1.7 (2026-09-23); latest 18.1.17 (2026-11-29). Only the 18.x testing line is on Windows | [5] |
| 2 | opus-06 s1, s2.1, s6; fable-01; synthesis s4 row 8 and s15 | OpenCourant: Windows and arm64 packages on 6 Oct | win64 was in the first release, `latest-20261005`. 20261006 added **Linux** arm64. There is no Windows arm64. The last solver release is `latest-20261011` | [12] |
| 3 | opus-07 s1, s3.6 | OpenCourant builds are CPU/Linux | CPU, but Linux **and** Windows (synthesis s15 fixed the platform, not the date) | [12] |
| 4 | opus-06, fable-01 | OpenCourant is a viable continuation | Add: no solver release since 11 Oct, one main committer, closed `hm_reader` of community provenance | [11][18b] |
| 5 | opus-06 s2.1 | Elmer GitHub Releases still shows 9.0 (2020) | Releases list 26.2.1 (2026-04-29). Windows installers are nightly devel builds (2026-09-17) | [21] |
| 6 | opus-06 s2.1 | Kratos StructuralMechanics wheel seen only at 10.0.0; license "BSD-style" | 10.4.4 has win_amd64 wheels for StructuralMechanics and ContactStructuralMechanics (uploaded 2026-09-28). License is BSD-4-Clause | [19][20] |
| 7 | opus-06 s2.2, s6 | deal.II 9.7.x is latest; Windows "experimental"; license unverified | 9.8.0 (Aug 2026); the README says it is tested with MSVC; Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later | [30] |
| 8 | opus-06 s1, s6 | OpenFOAM v2512 is current | ESI v2612 (2026-12-16); v2606 has the Windows MinGW exe; Foundation v14 (2026-07-14), WSL only | [15][16][39] |
| 9 | fable-01 s2.2 | OpenFOAM org is "11+"; SU2 "8.x", no GPU | Foundation v14; SU2 8.6.0 (2026-10-30) with win64 zips and experimental CUDA | [14][39] |
| 10 | fable-01 s1, s3 | In-house kernel on MFEM: "strong GPU path" | For TET10, simplex partial assembly is mass/diffusion only; Windows CUDA undocumented; no PyMFEM Windows wheel. (Synthesis already chose Warp.) New: MFEM 4.10 has a cuDSS interface | [26][27] |
| 11 | fable-01 s2.2 | "MFEM (+Serac)" | Serac was renamed **Smith**: pre-alpha, no releases | [44] |
| 12 | fable-01 s2.2 | A6000 FP64 rate 1/32 | 1/64 (synthesis s15 already fixed) | opus-07 [11] |
| 13 | opus-06 s1, s2.1, s4 | The cuDSS plugin is a CalculiX path "without our own solver work" | It is an unmerged patch that hooks the PaStiX interface, so neither pinned build can load it as-is (E). One wrong-result cause is inside cuDSS 1.0.0.35 | [25] |
| 14 | sub-agent check this session (not a prior report) | `CCX_SOLVER_PLUGIN` does not exist | It exists in the forum patch, not upstream | [25] |
| 15 | synthesis s5 | Not code_aster / MOOSE / FEniCSx "(no native Windows)" | code_aster: win-64 nompi. FEniCSx: conda win-64 0.11 without PETSc, plus Test-PyPI wheels. MOOSE: correct (WSL) | [5][22][29] |
| 16 | opus-06 s1, s9, s11.2; fable-01 s3; synthesis s10 | GPL solvers isolated to keep a "proprietary app" shippable | Superseded by owner decision 5a (private, not distributed). Isolation is now for stability only | owner-decisions |
| 17 | synthesis s4 table | Phases v0.1 / v0.5 / v1.0; nonlinear at v1.0; electronics cooling "excluded" | Superseded: the build order is static, buckling+modal, thermal, nonlinear (steps 4-5), events, then electronics cooling last (not excluded). The table should be redrawn by build step | owner-decisions |
| 18 | opus-06 s2.1 | code_aster stable 17.4 (Jan 2026) | Stable 17.6.0 (2026-12-11); 18.2.1 tag 2026-12-18 | [6] |
| 19 | opus-07 s3.7, s3.9 | nvmath-python Windows unconfirmed; cuDSS wheels Linux-only | Both have win_amd64 wheels (synthesis and opus-13 already fixed) | [9] |

## 5. What the build needs on day 1 from this layer

Install (read-only research; these are the commands for the build day):
1. **CalculiX MultiSolver zip.** Install `v2.24-multisolver-0.2` with a SHA256 check, as in the opus-13 recipe.
2. **Second CalculiX build.** conda-forge `calculix=2.24` in a separate env.
3. **GPU core packages.** `warp-lang==1.20.1`, `nvmath-python[cu13]==1.1.0` (pulls `nvidia-cudss-cu13==1.0.0.35`), `cupy-cuda13x[ctk]==14.3.0`, `scikit-fem==12.0.2`.
4. **Optional, day 2-3: code_aster.** `conda create -n aster -c conda-forge code-aster=18.1.17` in its own env, never in the engine env.

First smoke tests (same Gmsh TET10 cantilever, about 50k DOF, with one curved fillet):
1. **ccx static** (C3D10): tip deflection within 2% of beam theory on a slender case. Record wall time at 1x16 and 4x16 threads.
2. **ccx `*FREQUENCY` and `*BUCKLE`** on the same mesh: first mode and first load factor within 2% of analytic values for a slender case.
3. **Element parity.** Warp TET10 element stiffness versus scikit-fem on 10 random curved elements: relative difference below 1e-12 in FP64. This catches isoparametric and node-ordering bugs (Gmsh, CalculiX and Warp orderings differ).
4. **Solve parity.** Warp assembly plus cuDSS (FP32 factor plus FP64 refinement) versus ccx on the **same mesh**: nodal displacement relative difference below 1e-6, FP64 relative residual below 1e-10. Run it twice and confirm identical results to 1e-10 (the determinism check).
5. **Optional, code_aster.** `python -c "import code_aster"`, then one shipped linear test case; record the run time and the Windows non-MPI behaviour.

Not needed on day 1: OpenCourant, OpenFOAM, SU2, ccx-cudss.

## 6. Sources

1. http://www.dhondt.de/ - CalculiX 2.24 latest; mortar and face-to-face contact credits; massless explicit contact; Windows zip.
2. https://anaconda.org/conda-forge/calculix and https://api.anaconda.org/package/conda-forge/calculix - 2.24 win-64; GPL-2.0-or-later.
3. https://calculix.discourse.group/t/update-ccx-multisolver-mumps-2-24-windows-supported-so-far-faster-than-mkl-pardiso/4387 - 624/635 decks on Windows; MUMPS vs PARDISO; mortar difference.
4. https://github.com/carlomontec/CalculiX-CrunchiX-MultiSolver and https://api.github.com/repos/carlomontec/CalculiX-CrunchiX-MultiSolver/releases - v2.24-multisolver-0.2 (2026-12-11); Windows zip; CCX_JSON; AI-assisted code.
5. https://api.anaconda.org/package/conda-forge/code-aster (queried this session) - 18.1.7 onward has win-64; 18.1.17 uploaded 2026-11-29; win-64 build `py314_nompi`; depends on mumps-seq 5.8.2, mkl, mgis, mfront; license string.
6. https://gitlab.com/codeaster/src/-/tags - 17.6.0 (2026-12-11), 18.2.0 (2026-12-09), 18.2.1 (2026-12-18).
7. https://pypi.org/pypi/warp-lang/1.20.1/json, https://github.com/NVIDIA/warp/releases, https://nvidia.github.io/warp/v1.20/api_reference/warp_optim_linear.html - Apache-2.0; win wheels; CUDA 13.4; iterative solvers only.
8. https://developer.download.nvidia.com/compute/cudss/redist/redistrib_1.0.0.json, https://docs.nvidia.com/cuda/cudss/latest/license.html, https://docs.nvidia.com/cuda/cudss/latest/release_notes.html - 1.0.0.35 (2026-10-21); windows-x86_64; license; FP32 factor storage, refinement.
9. https://pypi.org/pypi/nvidia-cudss-cu13/json, https://pypi.org/pypi/nvmath-python/1.1.0/json - win_amd64 wheels.
10. https://pypi.org/pypi/scikit-fem/json - 12.0.2 (2026-06-05), BSD-3-Clause.
11. https://github.com/OpenCourant/OpenCourant, https://opencourant.org/, https://github.com/OpenCourant/OpenCourant/tags - AGPL-3.0; governance undefined; MUMPS tags 2026-11-09.
12. https://api.github.com/repos/OpenCourant/OpenCourant/releases (queried this session) - latest-20261005 (win64 + linux64), 20261006 (+ linuxa64), 20261011 (last).
13. https://su2code.github.io/tutorials/SS_CR_CHT - SU2 multizone CHT.
14. https://api.github.com/repos/su2code/SU2/releases and https://github.com/su2code/SU2/releases/tag/v8.6.0 (queried this session) - v8.6.0 (2026-10-30), win64-mpi/omp zips; experimental CUDA.
15. https://dl.openfoam.com/source/latest/ (queried this session) - OpenFOAM-v2606-windows-mingw.exe.
16. https://www.openfoam.com/current-release and https://www.openfoam.com/news/main-news/openfoam-v2612 - v2612 (2026-12-16).
17. https://calculix.discourse.group/t/getting-past-a-bucking-point/136 - no Riks (forum).
18. https://calculix.discourse.group/t/segmentation-fault-during-explicit-contact/587 - explicit contact segfaults. 18b. https://itsfoss.com/news/siemens-openradioss-fork/ - takedown; hm_reader and extlib recovered from community copies; no other organized fork found.
19. https://raw.githubusercontent.com/KratosMultiphysics/Kratos/master/kratos/license.txt - BSD-4-Clause.
20. https://pypi.org/pypi/KratosStructuralMechanicsApplication/json, https://pypi.org/pypi/KratosContactStructuralMechanicsApplication/json (queried this session); https://api.github.com/repos/KratosMultiphysics/Kratos/releases - 10.4.4 wheels (2026-09-28), release 2026-10-06.
21. https://api.github.com/repos/ElmerCSC/elmerfem/releases, https://www.nic.funet.fi/pub/sci/physics/elmer/bin/windows/, https://csc.fi/web/elmer/binaries - 26.2.1; nightly Windows installers.
22. https://mooseframework.inl.gov/getting_started/installation/windows.html - WSL only.
23. https://api.github.com/repos/febiosoftware/FEBio/releases - 4.13 (2026-08-04), MIT.
24. https://mofem.eng.gla.ac.uk/ - v0.16.3; MIT stated (U).
25. https://calculix.discourse.group/t/4406.json (queried this session) and https://github.com/EastElectricSRL/ccx-cudss/issues - CCX_SOLVER_PLUGIN patch (2026-12-17, not merged); PaStiX hook; FP64 factor for eigen; P100 wrong results; cuDSS pivot-epsilon cause.
26. https://raw.githubusercontent.com/mfem/mfem/master/CHANGELOG, https://mfem.org/gpu-support/, https://mfem.org/building/ - 4.10 (2026-09-01): cuDSS interface; simplex PA for mass/diffusion.
27. https://pypi.org/pypi/mfem/json, https://pypi.org/pypi/ngsolve/6.2.2608/json (queried this session) - PyMFEM has no Windows wheels; NGSolve LGPL-2.1-only, win wheels.
28. https://forum.ngsolve.org/t/using-ngsolve-on-gpu/2676, https://forum.ngsolve.org/t/ngsolve-with-cuda-on-windows-problem-with-compilation/3860.
29. https://github.com/FEniCS/dolfinx/releases, https://anaconda.org/conda-forge/fenics-dolfinx/files, https://bpachev.github.io/cudolfinx-docs/installation.html.
30. https://raw.githubusercontent.com/dealii/dealii/master/LICENSE.md, https://www.dealii.org/current/readme.html, https://github.com/dealii/dealii/releases.
31. https://pypi.org/pypi/jax-fem/json, https://github.com/deepmodeling/jax-fem.
32. https://docs.jax.dev/en/latest/installation.html - no native Windows GPU.
33. https://www.firedrakeproject.org/install.html.
34. https://pypi.org/pypi/sfepy/json.
35. https://github.com/NVIDIA/AMGX/tags - v2.5.0 (2025-12-21).
36. fable-01 source [10] (code-aster.org): 4,600 verification tests (not re-fetched, U).
37. https://docaster-en-codeaster-doc-4113bb35b8213385c636b94f1536856d7f617.gitlab.io/manuals/man_u/u2/u2.06.10/R_solution_du_calcul_dynamique_transitoire_non_lin_aire.html - explicit schemes.
38. https://www.openfoam.com/node/684 - GPU offloading, experimental.
39. https://openfoam.org/release/14/, https://openfoam.org/download/windows/ - v14; WSL.
40. https://github.com/ProjectPhysX/FluidX3D - non-commercial license.
41. https://github.com/Nek5000/nekRS - Windows/WSL unsupported.
42. https://code-saturne.org/news/release-note-version-920.
43. https://www.walberla.net/, https://www.openlb.net/news/openlb-release-1-8-available-for-download/.
44. https://github.com/LLNL/serac - now LLNL/smith, pre-alpha.
