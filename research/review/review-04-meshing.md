# Review 04: meshing, mesh quality, adaptation and morphing (stack layer 5)

Reviewer: review-04 (Claude Opus 5.5), 2026-12-19. Brief: research/briefs/review-common.md. The owner's decisions (research/synthesis/owner-decisions.md) override everything below.
Labels: (E) = estimate or inference; (U) = unverified this session. Every other claim cites a source read this session [n]. Nothing was installed. The only file written is this report.

## 1. TL;DR

- **Keep Gmsh 5.0.0 as the CAD-to-TET10 mesher.** No open tool matches it on curved TET10 from STEP with face tags on Windows. The license question is settled. The Gmsh source is GPL-2+ with a linking exception. But the official binaries, including the PyPI 5.0.0 wheel, bundle AGPL-3+ contrib modules (the BoundaryLayer, DualMesh and NonConformalRefinement plugins, the discrete CAD modeler and the web app). The 5.0.0 manual says such a build "is as a whole covered by the AGPL, version 3 or later" [3]. **For a private, undistributed tool this changes nothing** (section 3.1).
- **Two day-1 traps in Gmsh 5.0.0 that the earlier reports missed:**
  - The default file format is now **MSH 4.2**, not 4.1 [3]. Pull arrays through the API, or set `Mesh.MshFileVersion=4.1`.
  - The official build reports **OCC 8.1.0**, while the latest public OCCT release is 8.0.2 [3][25]. It is probably a development snapshot (E). Keep Gmsh in its own process, separate from OCP or nanocct.
- **MMG is a useful addition, not a missing core piece.** It is already compiled into the official Gmsh build [3]. As a standalone tool, mmgpy 0.18.0 now gives Windows wheels [10]. MMG is P1-only and works on a discrete surface, so accurate mode should keep remeshing from the CAD in Gmsh. Use MMG for:
  - topology-preserving smoothing after morphing (`noinsert`, `noswap`, `nosurf`) [9];
  - adapting discrete meshes (fTetWild output);
  - later, anisotropic work.
  - Goal-oriented adaptation has no turnkey open tool on Windows. Build it as adjoint-weighted ZZ in our own code (E).
- **Morphing: keep the idea for quick mode, but change the recipe.** Gmsh 5 already has the API we need:
  - `getNodes(..., returnParametricCoord=True)`, `getValue`, `relocateNodes(min, max)` and `setNodes` [3];
  - then a Jacobian-stiffened elastic extension of the interior nodes, solved with the engine's own sparse solver;
  - then a certified P2 Jacobian gate.
  - PyGeM (RBF) is optional. Note that `pip install pygem` installs an unrelated glacier model [19].
- **Quality metrics, in three tiers:**
  - In the mesher: Gmsh `getElementQualities`. Its `minDetJac` is computed adaptively, which certifies curved elements [3].
  - In the engine: our own certified Bezier Jacobian kernel for TET10.
  - On the confidence card: **add Sandia Verdict** (BSD-3, 1.4.5, April 2026) through VTK 9.7.2. Its `vtkMeshQuality` supports `vtkQuadraticTetra` for 7 metrics [15][16][17]. Do not `pip install verdict` either: that is an LLM-judge package [26].

## 2. Verdict table

| Component | Verdict | License | Best-in-class evidence | Customizability | Windows | Last release | Pin |
|---|---|---|---|---|---|---|---|
| CAD to TET10 mesher | **Keep Gmsh 5.0.0**; 4.15.2 as fallback | Source GPL-2+ with exception; official binary and wheel AGPL-3+ as a whole [3][4] | 746k tets/s on 1 thread, 5.2M on 8; second order for 9M tets in 10.1 s; certified positive Jacobian after curving (paper, via opus-08 [5]); STEP labels imported by default; tags kept through transforms and fillets [2][3] | API in C++, C, Python, Julia, Fortran and JS; size callback; fields; node get/set/relocate; 11 optimizers; readable source [3] | win_amd64 wheel, 47.9 MB [4] | 2026-12-18 | `gmsh==5.0.0`; `gmsh-5.0.0-Windows64.zip` |
| Second-opinion mesher | **Keep Netgen**, in its own process | LGPL-2.1-only [6] | Mature OCC mesher; curving with `mesh.Curve`; `Glue` (opus-08) | Python OCC API; LGPL allows in-process use | wheels for cp310-cp314 [6] | 2026-10-01 | `netgen-mesher==6.2.2608` (pulls `netgen-occt==7.8.1`) |
| Dirty or non-watertight geometry | **Keep fTetWild, but through pytetwild**; watch wildmeshing 2.0 | MPL-2.0 (fTetWild, pytetwild); MIT (wildmeshing) [11][12][13] | 98.7% of Thingi10k (opus-08) | Envelope and tag options [11]; wildmeshing adds field "tracking" [13] | pytetwild and wildmeshing ship win wheels [12][13] | fTetWild commit 2026-09-23 (no tags); pytetwild 0.4.2, 2026-08-17; wildmeshing 2.0.0, 2026-10-30 | `pytetwild==0.4.2` |
| Adaptivity loop | **Keep** ZZ to a Gmsh background field to a remesh from CAD; **add** adjoint weighting later | ours | Keeps curved TET10 and tags; Fusion-style controls | All ours | n/a | n/a | n/a |
| Metric remeshing and adaptation of discrete meshes | **Add MMG via mmgpy** (optional, v0.5+) | MMG LGPL-3+ [3]; mmgpy wrapper MIT [10] | The reference open anisotropic tet remesher; Gmsh itself bundles it [3] | C API with required entities and per-operation switches; level sets; Lagrangian moves [9] | mmgpy win wheels, cp311-cp313+ [10] | MMG v5.8.0, 2024-10-31 (repo active 2026-11) [8]; mmgpy 0.18.0, 2026-11-02 | `mmgpy==0.18.0` |
| Thickness-bucket morphing | **Keep for quick mode; replace the method** with Gmsh parametric relocation, our elastic extension, an MMG vertex-only repair and the gate | ours, Gmsh, MMG | Same connectivity gives the same sparsity: one symbolic analysis and a cuDSS batch (opus-11) | All ours | yes | n/a | n/a |
| Quality metrics | **Keep** Gmsh qualities; **add** Verdict via VTK; **build** a certified Jacobian kernel in Warp | Verdict BSD-3 [15]; VTK BSD-3 [17] | Verdict defines the Cubit, VTK and ParaView metrics; TET10 support for scaled Jacobian, mean ratio, normalized inradius, distortion and more [15][16] | C++ source; functions marked `VERDICT_HOST_DEVICE` (GPU-portable, E) [15] | vtk win wheels, cp310+ [17] | Verdict 1.4.5, 2026-04-29; vtk 9.7.2, 2026-11-04 | `vtk==9.7.2` |
| Mesh I/O | **Replace** the MSH 4.1 file handoff with API arrays written to our HDF5 (VTKHDF layout); **meshio for development only** | MIT (meshio); BSD (VTK) | VTK 9.4+ reads and writes VTKHDF (opus-08) | meshio is plain Python | meshio is pure Python | meshio 5.3.5, 2024-01-31; no commits since 2024-07 [18] | `meshio==5.3.5` (dev group) |
| TetGen; CGAL Mesh_3 / pygalmesh; TetWild; Omega_h; ParMMG; Salome SMESH | **Reject** on capability, not on license (section 3.7) | AGPL-3+; GPL-3+; GPL-3; BSD-2; LGPL; LGPL-2.1+ | see section 3.7 | | | | |

## 3. Per component

### 3.1 Gmsh: license, best in class, customizability (questions 1 and the open issue)

**License, settled.** The PyPI metadata reads "GPLv2+" for every 4.x release, including 4.15.2. For 5.0.0 it reads "AGPLv3+", with the AGPLv3+ classifier [4]. The gmsh.info front page still just says "GPL" [1], and the CHANGELOG never mentions a license [2]. The 5.0.0 reference manual explains the difference [3]:
- Gmsh itself is "GPL, Version 2 or later" with an exception. The exception allows combining it with Netgen, METIS, OpenCASCADE, ParaView, Blossom and the named contrib modules.
- The BoundaryLayer, DualMesh and NonConformalRefinement plugins, the discrete CAD modeler and the web app are AGPL-3+.
- "A build of Gmsh that contains any of them, as the binary packages distributed on https://gmsh.info do, is as a whole covered by the AGPL, version 3 or later."
- The wheel installs "the official Gmsh app and binary SDK" [4], so the wheel is AGPL-3+ as a whole (E, strong).
- The manual's own build string lists BoundaryLayers, DiscreteCAD, DualMesh and NonConformalRefinement among the build options [3].

**Does it matter here?** No, for a private, undistributed, unmodified tool used by one person (E, not legal advice):
- GPL and AGPL duties attach when you convey the program.
- AGPL section 13 adds a duty only when you *modify* the program and let *other* users interact with it over a network [27].
- Need 5a already allows `import gmsh` in-process.
- One academic-use restriction exists: the bundled Blossom IV/Concorde code may be used for non-academic purposes "only within the Gmsh system" [3]. We use it only through Gmsh.

If the tool is ever shared, there are three routes:
- build Gmsh from source with the AGPL contribs disabled, which gives GPL-2+;
- comply with AGPL-3+;
- buy the commercial license [1].

conda-forge still ships only 4.15.2, labeled GPL-2.0-or-later [7].

**Best in class?** Yes, for STEP to curved TET10 with face tags on Windows. No open challenger combines all of the following:
- a native OCC B-rep;
- STEP names and colors (`Geometry.OCCImportLabels`, default 1) [3];
- physical groups;
- multithreaded 3D meshing (pdel3d, the default, value 11) [3];
- curved second order with adaptive Jacobian bounds (`minDetJac`) [3];
- a 47.9 MB Windows wheel published the day after release [4].

**Customizability** (all verified in the 5.0.0 API reference [3]):
- `setSizeCallback(dim, tag, x, y, z, lc)` and background fields.
- `getElementQualities` with 13 measures: minDetJac, maxDetJac, minSJ, minSICN, minSIGE, gamma, innerRadius, outerRadius, minIsotropy, angleShape, minEdge, maxEdge, volume.
- `optimize` with these methods: default, Netgen, HighOrder, HighOrderElastic, HighOrderFastCurving, Laplace2D, Relocate2D/3D, UntangleMeshGeometry, HXT. The method can be restricted to chosen entities.
- `getNodes(dim, tag, includeBoundary, returnParametricCoord=True)`, `setNodes`, `relocateNodes(dim, tag, min, max)`, `getValue`, `getParametrization`, `reparametrizeOnSurface`.
- `Mesh.Algorithm3D=7` (MMG3D, experimental, anisotropic).

**Day-1 cautions:**
- 5.0.0 is one day old, and its booleans return different entities than 4.x [2]. Pin it.
- The default output is **MSH 4.2**: node and element tags are now size_t, data sections are blocked, and embedded entities are listed [3]. meshio 5.3.5 is older than this format (E: it likely cannot read it).
- The build reports "OCC version: 8.1.0" [3], but OCCT's latest tag is V8_0_2 (2026-11-22) [25]. The engine's OCP is 8.0.1, nanocct is 8.0.2 and Netgen's is 7.8.1 [6]. Keep one OCCT per process and exchange `.brep` or STEP files. BREP files are compatible across these minor versions (E).
- Gmsh 5 adds headless image export and VTK/ParaView I/O [3]. Both are useful later for MCP renders.

**Challengers:**
- **Netgen** (keep as second opinion): LGPL, in-process allowed, curves elements. But it pins OCCT 7.8.1 [6], has no published multithread benchmark against pdel3d (U), and its preprocessing API is smaller.
- **Salome SMESH** (reject): a framework that drives Netgen or MeshGems rather than a mesher. Standalone SMESH has had no commits since 2023-11 [24]; conda-forge builds 9.9.0.0 for win-64 [7].
- **MeshGems, Simmetrix, Coreform Cubit** (excluded): commercial, not open.
- **CGAL, TetGen, fTetWild** (lose): they take no B-rep input and produce no curved P2 (section 3.7).

### 3.2 Adaptation and remeshing (question 2)

**Accurate mode: keep** ZZ, then a Gmsh background field, then a remesh from the CAD.
- It is the only route that keeps curved, CAD-snapped TET10 and the face tags.
- Remeshing costs seconds at our sizes (opus-11).

**Goal-oriented:** weight the ZZ indicator with an adjoint (DWR-style).
- In linear statics the stiffness is symmetric, so the adjoint reuses the existing cuDSS factorization: one extra solve (E).
- No turnkey open goal-oriented adapter runs natively on Windows. The Firedrake and PETSc stacks that pair with Mmg are Linux-first (U).
- This is our own code, about 1 week (E).

**Anisotropic adaptation:** MMG is the open reference.
- It remeshes to a metric, keeps "required" vertices and tetrahedra, and can switch off insertion, swaps, moves or surface changes one by one (`MMG3D_IPARAM_noinsert`, `noswap`, `nomove`, `nosurf`, `lag`) [9].
- Limits: P1 only, and it projects boundaries onto a discrete surface, not the B-rep (E, consistent with its docs [9]). Its output would need P2 elevation and CAD snapping again.
- Anisotropy pays mainly for thermal and CFD boundary layers later; isotropic TET10 is enough for solid statics (E).

**Verdict: MMG is not a missing core piece.** Add it through mmgpy (Windows wheels; `remesh`, `remesh_levelset`, `move`, `element_qualities`) [10] for three jobs:
1. vertex-only repair of morphed meshes;
2. adapting fTetWild output;
3. later, CHT and anisotropic work.

**Other challengers:**
- **ParMMG** (MPI; last release v1.5.0, 2024-11) [8]: overkill at 2M tets or fewer.
- **Omega_h** (BSD-2, Kokkos GPU): the original repo has had no push since 2024-06, the SCOREC fork is tiny, and there is no Windows build [23].
- **Gmsh's built-in MMG3D (Algorithm3D=7)**: "experimental" [3]. Usable for a test, but prefer mmgpy for control.

### 3.3 Morphing across a thickness bucket (question 3)

The open, highest-control recipe (E), building on opus-11 section 3.2:
1. Mesh the base variant in Gmsh. Store each boundary node's entity and (u,v) with `getNodes(..., includeBoundary=True, returnParametricCoord=True)` [3].
2. Load variant k into a second Gmsh model, or into OCP. Match entities by the face-signature queries (opus-08).
3. Place nodes on vertices, then curves, then surfaces, using `getValue` on the matched entity. Rescale (u,v) with `relocateNodes(min, max)` when parameter bounds change [3]. Fall back to closest-point projection (`getClosestPoint` or OCCT) when the parametrizations differ.
4. Move interior nodes with a linear-elastic extension on the P1 skeleton, stiffened by the inverse element volume. It is one sparse SPD solve with the engine's own solver (SciPy now, Warp/cuDSS later): milliseconds to seconds (E).
5. Rebuild the mid-side nodes: interior nodes at edge midpoints, boundary nodes projected to the CAD.
6. Optional repair: MMG with `nosurf`, `noinsert` and `noswap`, which relocates vertices only, so connectivity and sparsity survive [9][10].
7. Gate: certified P2 Jacobian, Verdict scaled Jacobian and aspect metrics, and volume and face area against the CAD. On failure, remesh.

**Challengers:**
- **PyGeM RBF/FFD/IDW.** GitHub v2.0.5, 2026-04-09; license shown as NOASSERTION (U, opus-11 says MIT). Not on PyPI under its name [19]. Dense RBFs scale poorly beyond a few thousand control points (E).
- **SciPy `RBFInterpolator`** (BSD, already pinned): a fine prototype, with local neighbors (E).
- **MMG Lagrangian mode** (`lag`): needs an elasticity solver. mmgpy's `[fem]` extra pulls fedoo 1.3.0, whose license is U [10].
- **RBF Morph:** commercial, excluded.

The elastic extension wins: it reuses our solver and GPU path, it has no dense matrices, and it is fully inspectable.

Timing: quick mode works with a fresh coarse mesh per variant (opus-11 Q1). Morphing is an optimization, so build it after the static path passes, and let the owner decide when.

### 3.4 Quality metrics (question 4)

- **Hard gate: no negative Jacobian on curved TET10. It must be certified.**
  - The P2 Jacobian determinant is a cubic, so its 20 Bernstein coefficients bound it (E, the method behind Gmsh's adaptive `minDetJac` [3]).
  - Use `minDetJac` in the mesher process.
  - Write the same bound as a Warp kernel in the engine, so morphed meshes are gated without Gmsh. It is about 1-2 days of work (E).
- **Standard metrics for the confidence card and reports: Verdict.**
  - BSD-3 [15]; release 1.4.5 on 2026-04-29.
  - For 10-node tets it has dedicated code paths: scaled Jacobian, mean ratio, normalized inradius, characteristic length and timestep [15].
  - VTK's `vtkMeshQuality` exposes it and supports `vtkQuadraticTetra` for Distortion, EquivolumeSkew, Inradius, Jacobian, MeanRatio, NormalizedInradius and ScaledJacobian [16].
  - Verdict's TET10 Jacobian is sampled, not certified (E from the source), so it is not the hard gate.
- **Challengers:**
  - **Gmsh qualities alone:** they need the Gmsh process.
  - **mmgpy `element_qualities`:** P1 only (E).
  - **PyVista quality filters:** they wrap the same VTK class (U on the method name in 0.49).
- **Thresholds:** SICN > 0.1, under 0.1% below 0.2, and so on, are Claude's suggestions for the owner to review (owner decisions).

### 3.5 Dirty geometry

- **Order of operations:**
  1. Run the agreed geometry gate.
  2. Try OCCT ShapeFix and Gmsh's OCC healing options, and report every change.
  3. Only then use fTetWild.
- fTetWild's envelope changes geometry: by default it allows an approximation tolerance relative to the bounding box. Under the owner's rule, that is an assumption that needs their OK and belongs on the confidence card.
- **Use pytetwild 0.4.2** (Windows wheels, MPL-2.0) [12] instead of building fTetWild with `mpir.dll` [11].
- **Output handling:** the output is linear. Elevate it to P2 in Gmsh, with no CAD snapping. Re-tag faces by projecting them to the nearest CAD face.
- **Watch wildmeshing 2.0.0** (wildmeshing-toolkit, MIT, Windows wheels) [13]. It has a TetWild component, tags and `tracking`, which maps points and fields between input and output, and could make re-tagging easier. It is 7 weeks old, so evaluate it rather than adopt it.
- Original TetWild: GPL-3, last push 2023, superseded [14].

### 3.6 Quadratic curving

**Gmsh wins.** It offers HighOrderOptimize 0-4 (optimization, elastic, elastic plus optimization, fast curving) with certified untangling [3][5].

**Challengers:**
- **Netgen `mesh.Curve(order)`:** a good second opinion.
- **MFEM TMOP:** BSD; a mesh optimizer, but not a CAD curver; Windows build U.
- **NekMesh (Nektar++):** MIT; Windows U.

Neither MFEM TMOP nor NekMesh was checked in depth this session. Neither offers an obvious gain for TET10.

### 3.7 Rejected challengers (why each loses)

| Tool | License, status | Why it loses |
|---|---|---|
| TetGen 1.6.0 | AGPL-3+ (conda-forge) [7]; pyvista/tetgen 0.8.4 wrapper labeled "MIT", but it compiles TetGen 1.6.0 source, so the binary is effectively AGPL (E) [20] | Input is a piecewise-linear complex only: no B-rep, no tags from STEP, no curved P2; no core release since 2020. Its license is no longer a blocker under need 5a |
| CGAL Mesh_3 / pygalmesh | CGAL GPL-3+, active (v6.1.4 on 2026-12-08 [22]; conda 6.2.1 [7]); pygalmesh 0.10.7 dates from 2022 [21] | Implicit or polyhedral input, linear tets only, no CAD tags; the wrapper is stale |
| Omega_h | BSD-2 | No Windows build; dormant original [23] |
| ParMMG | LGPL | MPI scale not needed [8] |
| Salome SMESH | LGPL-2.1+ | Framework over Netgen; standalone is stale [24] |
| TetWild (original) | GPL-3 | Superseded by fTetWild [14] |

### 3.8 I/O

- **The mesher hands over arrays, not MSH files.**
  - In-process, or in a worker, the code calls `getNodes`, `getElementsByType(11)` and `getPhysicalGroups`, and writes our HDF5 store in a VTKHDF-compatible layout. That avoids parsing MSH 4.2 at all.
  - If a file is needed, set `Mesh.MshFileVersion=4.1` explicitly [3].
- **Exports:** VTU and VTKHDF through VTK 9.7.2 [17], and INP for CalculiX.
- **meshio 5.3.5:** development conversions only. Its last release was 2024-01-31, its repo is quiet since 2024-07 [18], and it predates MSH 4.2.
- **TET10 node order** (Gmsh type 11, VTK 24, CalculiX C3D10): keep opus-08's mapping test. The note that Gmsh and VTK swap the last two mid-side nodes remains U.

## 4. Errata in the earlier work

| # | File, place | Claim | Correction | Source |
|---|---|---|---|---|
| 1 | opus-08 sections 1, 3.2 and 3.4; synthesis section 3.1 C5 and section 10 | Gmsh is "GPL v2+ with linking exception" | Correct for the source only. The official 5.0 binaries and the PyPI wheel are AGPL-3+ as a whole (AGPL contribs). Irrelevant while private | [3][4] |
| 2 | opus-13 section 1 and open question 2 | Gmsh license unresolved | Settled; see section 3.1 | [3] |
| 3 | opus-08 sections 1 and 3.4; synthesis section 10; opus-13 pitfall 12 | Process boundary and `import gmsh` CI ban "for licensing"; commercial license needed for in-process use | Superseded by need 5a. Keep the boundary for crash isolation and OCCT version separation. The CI ban becomes optional | owner-decisions 5a; [3] |
| 4 | opus-08 sections 1 and 7; synthesis section 3.4; opus-13 S11 | MSH 4.1 is the handoff | Gmsh 5 writes MSH 4.2 by default. Use API arrays, or set 4.1 explicitly | [3] |
| 5 | opus-13 pitfall 11 | gmsh "bundles OCC 8.0.1" | The 5.0.0 build string says OCC 8.1.0 (macOS SDK build shown in the manual; Windows build U). No public OCCT 8.1.0 exists | [3][25] |
| 6 | opus-08 sections 3.4 and 8; synthesis section 7 | Netgen bundles an older OCCT (7.8.x) (U) | Verified: netgen-mesher 6.2.2608 requires `netgen-occt==7.8.1`. netgen-occt 8.0.1.2 is out (2026-12-03), so expect the next Netgen to move | [6] |
| 7 | opus-08 table and section 3.6 | fTetWild must be built on Windows with `mpir.dll` | pytetwild 0.4.2 ships Windows wheels (MPL-2.0) | [12] |
| 8 | opus-08 table | MMG "release date not visible", license "LGPL/GPL files" | v5.8.0 (2024-10-31), repo active; Mmg is LGPL-3+; already built into official Gmsh (Algorithm3D=7) | [3][8] |
| 9 | opus-08 sections 1 and 9; synthesis sections 7 and 10 | Avoid TetGen and CGAL because of AGPL/GPL | Under need 5a the license is not the blocker; both lose on capability | owner-decisions 5a; section 3.7 |
| 10 | opus-11 section 2 Q3 and [10] | "PyGeM (MIT)" | Not installable as `pygem` from PyPI (that name is a glacier model). Use GitHub mathLab/PyGeM v2.0.5; license U | [19] |
| 11 | opus-11 section 3.2 step 1 | Parametric coordinates "U on the exact call" | Verified: `getNodes(..., returnParametricCoord=True)`, plus `relocateNodes(min, max)` and `getValue` | [3] |
| 12 | opus-08 section 5.2 | Quality names "not re-verified" | Verified list of 13 measures (section 3.1) | [3] |
| 13 | opus-11 section 3.1 knobs | `HighOrderOptimize` "retry with 1-2" | Values run 0-4: 1 optimization, 2 elastic plus optimization, 3 elastic, 4 fast curving. Include 4 in the retry ladder | [3] |
| 14 | synthesis section 7, "Fusion export" | The Fusion add-in plus sidecar is the geometry source; build123d 0.15.0 is the second | The owner decided on STEP from SolidCraft plus an optional sidecar, and Claude-built OCC test geometry. The Fusion add-in is optional. Pin build123d 0.14.0 (0.15 moved to nanocct, per opus-13) | owner-decisions 6; opus-13 |
| 15 | synthesis section 7, "Elements and quality" | Gates (SICN thresholds) read as settled | They are Claude's suggestions for the owner to review. The hard gate should be the certified `minDetJac`, not sampled SICN | owner-decisions; [3] |
| 16 | synthesis section 11 roadmap | Morphing buckets post-1.0 | No conflict in itself, but quick mode does not depend on morphing (opus-11 Q1). The owner sets when it comes | owner-decisions 7 |

## 5. What the build needs on day 1 from this layer

**Install** (mesher environment; read-only plan, nothing run):
- `gmsh==5.0.0`, `numpy`, `h5py`, `vtk==9.7.2`, and in the dev group `meshio==5.3.5`.
- In separate small environments or processes: `netgen-mesher==6.2.2608` and `pytetwild==0.4.2`.
- Later: `mmgpy==0.18.0`.
- Hash-pin `gmsh-5.0.0-Windows64.zip` and keep the 4.15.2 zip and wheel.
- Record the license facts in `tools.lock.json`.

**Smoke tests:**
1. Print `gmsh.option.getString('General.BuildInfo')` and record the version, the OCC version and the build options (expect Mmg, Netgen, the AGPL contribs).
2. **Main test.** Build a build123d bracket (holes, fillets, 3 mm wall) and export STEP and `.brep`.
   - Gmsh settings: `OCCTargetUnit=MM`, physical groups from selection queries, `ElementOrder=2`, `MaxNumThreads3D=1`.
   - Pull the arrays through the API and write HDF5.
   - Pass:
     - every named face has a group;
     - all elements are type 11;
     - adaptive `minDetJac > 0`;
     - mesh volume within 1e-3 of the CAD volume (E);
     - two runs give identical hashes.
3. Write MSH with the default 4.2, then with 4.1; try meshio on both, to document the 4.2 gap.
4. Netgen in its own process on the same STEP with `mesh.Curve(2)`: compare element counts and quality.
5. Verdict via `vtkMeshQuality` on cell type 24: compare scaled Jacobian with Gmsh `minSJ`. Map the node orders (Gmsh, VTK, C3D10) and pass a patch test.
6. pytetwild on an STL with a deliberately broken face: produces a mesh; report the envelope deviation.
7. **Morph probe:** t = 3.0 to 3.3 mm.
   - Steps: boundary (u,v) relocation, a SciPy elastic extension, then the gate.
   - Pass: identical connectivity, and the gate passes.

## 6. Sources

1. https://gmsh.info/ - 5.0.0 (18 Dec 2026), "GPL", commercial license, Windows zips.
2. https://gmsh.info/CHANGELOG.txt - 5.0.0 entry; no license mention; 4.15.x dates.
3. https://gmsh.info/doc/texinfo/gmsh.html - 5.0.0 reference manual: licensing section (AGPL contribs, GPL-2+ exception, Mmg LGPL-3+, Blossom terms), General.BuildInfo (OCC 8.1.0, build options), Mesh.MshFileVersion default 4.2 and the 4.2 changes, Algorithm3D values, HighOrderOptimize 0-4, OCCImportLabels, API (getElementQualities, getNodes, setNodes, relocateNodes, getValue, getParametrization, reparametrizeOnSurface, optimize, setSizeCallback).
4. https://pypi.org/pypi/gmsh/json, https://pypi.org/pypi/gmsh/4.15.2/json, https://pypi.org/pypi/gmsh/5.0.0/json - license metadata per version; 5.0.0 win wheel, 47,916,102 bytes.
5. https://arxiv.org/html/2612.27461v1 - Gmsh 5 paper (figures via opus-08 and opus-11; not re-read).
6. https://pypi.org/pypi/netgen-mesher/json, https://pypi.org/pypi/netgen-occt/json - 6.2.2608, LGPL-2.1-only, requires netgen-occt==7.8.1; netgen-occt 8.0.1.2.
7. https://api.anaconda.org/package/conda-forge/{gmsh,tetgen,cgal,netgen,smesh,pygalmesh,meshio,vtk} - versions, licenses, win-64 builds.
8. https://api.github.com/repos/MmgTools/mmg (and /releases), https://api.github.com/repos/MmgTools/ParMmg - v5.8.0 2024-10-31, ParMmg v1.5.0.
9. https://raw.githubusercontent.com/MmgTools/mmg/master/src/mmg3d/libmmg3d.h - IPARAM lag, optim, noinsert, noswap, nomove, nosurf; required entities.
10. https://pypi.org/pypi/mmgpy/json - 0.18.0, MIT wrapper, Windows wheels, bundled MMG, accessor methods, fedoo extra.
11. https://github.com/wildmeshing/fTetWild (README) and its commits API - MPL-2.0, GMP/MPIR, Windows notes, tags; last commit 2026-09-23.
12. https://pypi.org/pypi/pytetwild/json - 0.4.2, MPL-2.0, Windows wheels for Python 3.10-3.14.
13. https://pypi.org/pypi/wildmeshing/json; https://github.com/wildmeshing/wildmeshing-toolkit - 2.0.0, MIT, components incl. tetwild and tracking.
14. https://api.github.com/repos/Yixin-Hu/TetWild - GPL-3.0, last push 2023-04.
15. https://github.com/sandialabs/verdict, https://raw.githubusercontent.com/sandialabs/verdict/master/LICENSE, .../verdict.h, .../V_TetMetric.cpp, releases API - BSD-3 (NTESS), 1.4.5 (2026-04-29), TET10 code paths.
16. https://raw.githubusercontent.com/Kitware/VTK/master/Filters/Verdict/vtkMeshQuality.h - quadratic-tet support per metric.
17. https://pypi.org/pypi/vtk/json, https://pypi.org/pypi/pyvista/json - vtk 9.7.2 (2026-11-04), pyvista 0.49.3.
18. https://pypi.org/pypi/meshio/json; https://api.github.com/repos/nschloe/meshio - 5.3.5, last push 2024-07-23.
19. https://api.github.com/repos/mathLab/PyGeM (and /releases); https://pypi.org/pypi/pygem/json - v2.0.5 (2026-04-09); the PyPI "pygem" is a glacier model.
20. https://pypi.org/pypi/tetgen/json; https://api.github.com/repos/pyvista/tetgen - 0.8.4 wraps TetGen 1.6.0.
21. https://pypi.org/pypi/pygalmesh/json - 0.10.7 (2022), GPL-3+.
22. https://api.github.com/repos/CGAL/cgal (and /releases) - active; v6.1.4 (2026-12-08).
23. https://api.github.com/repos/sandialabs/omega_h, https://api.github.com/repos/SCOREC/omega_h - activity.
24. https://api.github.com/repos/trelau/SMESH - last push 2023-11.
25. https://api.github.com/repos/Open-Cascade-SAS/OCCT/releases - latest V8_0_2 (2026-11-22).
26. https://pypi.org/pypi/verdict/json - unrelated LLM-as-a-judge package.
27. https://www.gnu.org/licenses/agpl-3.0.html - section 13 (remote network interaction); standard text, not re-read this session.
