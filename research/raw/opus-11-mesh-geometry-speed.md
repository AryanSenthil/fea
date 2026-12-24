# Geometry-to-mesh speed, and a quick fidelity mode for comparing design options

Agent: opus-11 (Claude Opus 5.5), 2026-12-18/19. Builds on opus-07, opus-08, opus-10 and the synthesis.
Labels: (E) = my estimate or inference; (U) = unverified or seen only in a search snippet. Everything else cites a source read this session [n].

## 1. TL;DR

- **At our sizes, meshing is already fast; overheads dominate, not the volume mesher.** A 500k-DOF TET10 model has about 125k tets (E). Gmsh 5 pdel3d does 746k tets/s on 1 thread and 5.2M/s on 8, and builds second-order nodes for 9.0M tets in 10.1 s [1]. The volume and order-2 phases therefore take about 0.1-0.3 s. Per-variant time goes to process start-up, STEP parse and healing, small-face surface meshing, high-order fixes and file I/O. Expect 1-3 s per quick variant and 3-10 s per accurate variant on 8 threads (E). Run variants in parallel, one warm Gmsh process each.
- **Quick mode gets its speed from fidelity and reuse, not a new mesher.** Use 1-2 TET10 through the wall, scale size with thickness, and use 5-10x fewer DOF than accurate mode. Within a thickness bucket, morph one base mesh so every variant shares one sparsity pattern. The GPU then does reordering and symbolic analysis once and can solve all variants as one cuDSS uniform batch [7]. Morphing also removes the remeshing noise that can flip close rankings [8][9].
- **Ranking needs consistent error, not small error.** TET10 handles thin-wall bending with very few elements through the thickness [35][36]. Bias cancels across variants only if each uses the same mesh rule relative to t and ranking avoids singular peaks [40]. Calibrate the band with one accurate run on the winner (plus the runner-up when close), as in multi-fidelity "rank low, confirm high" methods [38][39].
- **RT cores (ray tracing) have no meaningful job in this stage today.** Published speedups are real: 2-20x for point-in-mesh [22], about 4x for tet point location [18][20], 2.2-44x for neighbor search [23], and up to 3x for collision checks on Ampere [24]. But they accelerate queries that already take well under 1 s at our sizes, which Warp's CUDA BVH or Embree on 64 cores handle. Revisit for GPU contact search or a voxel preview tier.
- **Skip voxel or immersed solvers, and GPU tet meshing, for thin-walled parts.** Voxels need several cells through the wall, and stair-steps create false peak stresses where the QoI lives [15][16]. A 2 mm wall at 4 voxels across can need more DOF than the TET10 model (E). Immersed methods (FCM, CutFEM, shifted boundary) have no Windows GPU production code; ngsxfem (LGPL-3) has Windows wheels but is CPU research code [12]. GPU tet meshers (gDel3D, gQM3D) are 2014-2020 research codes without CAD tags or curved TET10 [31][32].

## 2. Ranked recommendations

Gains are estimates (E) against the current plan: fresh Gmsh mesh per variant from STEP, solved one at a time.

**Quick mode (compare N options)**

| # | Recommendation | Expected gain | Maturity | License | Windows |
|---|---|---|---|---|---|
| Q1 | Quick mesh rule: 1-2 TET10 through the wall, h scaled with t, about 8 segments per hole, curvature about 8-12 per 2 pi, no refinement at singular edges; 50-150k DOF instead of 0.5-1.5M | 10-50x cheaper solves, far less GPU memory and time | Settings only | Gmsh GPL-2+, out of process | Yes |
| Q2 | Pool of warm Gmsh workers, 4-8 threads each, N variants at once; healing off; 3D on 1 thread | 3-5x wall time for 5 variants | Mature | GPL worker | Yes |
| Q3 | Morph-or-remesh in thickness buckets with a quality gate | Small meshing gain; solver gets one symbolic analysis per bucket, uniform batch [7], no remeshing noise, node-to-node difference plots | Our code (about 1-2 weeks); PyGeM (MIT) for RBF/IDW/FFD [10] | Ours / MIT | Yes |
| Q4 | Calibrated band: quick on all N, accurate on the winner (and runner-up if within band), report corrected margins and band | All N options in about 1.1-1.3x one accurate run | Established multi-fidelity practice [38][39] | n/a | n/a |
| Q5 | Content-addressed caches keyed on a geometry fingerprint, not file bytes; deterministic meshes | Repeats and what-ifs in under 1 s | Mature pattern | Ours | Yes |

**Accurate mode (one converged answer)**

| # | Recommendation | Expected gain | Maturity | License | Windows |
|---|---|---|---|---|---|
| A1 | Same warm pool; curved TET10; `MeshSizeFromCurvatureDeviation` (new in 5.0 [2]); size fields on BC faces; `HighOrderOptimize` only when the Jacobian gate fails | 1.5-3x versus cold processes with the optimizer always on | Mature | GPL | Yes |
| A2 | SolidCraft writes an OCCT `.brep` beside the STEP; mesh from the BREP, keep the STEP for archive and units | Skips STEP translation and healing: 0.2-2 s per variant and fewer surprises | OCCT native format | LGPL | Yes |
| A3 | Convergence loop reuses the recipe and cache; MMG3D (LGPL) with frozen "required" entities for local adaptation [42] | Fewer passes | Mature | GPL / LGPL | Yes |

**Not now:** GPU tet meshing (3.5); OptiX or RT cores in the mesh stage (3.4); voxel, finite-cell or shifted-boundary solvers for thin walls (3.3); OCCT parallel STEP transfer (unreleased as of August 2025 [4]); incremental remeshing of changed faces only (3.7).

## 3. Answers

### 3.1 STEP to valid TET10, per variant

**Sizes (E):** about 0.75 tets per TET10 node, so 500k DOF is about 125k tets, 1.5M DOF about 375k, and a 100k-DOF quick mesh about 25k.

**Measured Gmsh 5 rates [1]:**
- 3D Delaunay: 746k tets/s on 1 thread, 5.2M/s on 8. On 48 threads, 10M tets take 3.3 s with pdel3d versus 13.8 s with HXT, whose time also varied up to 2x run to run.
- Second-order nodes: 9.0M tets in 10.1 s (131 s in Gmsh 4.15).
- Surfaces: a 133-surface part (2.3M triangles) takes 18.0 s on 1 thread and 4.8 s on 8. Surfaces are meshed one per thread, so "the most expensive surface limits the speed-up".

**Implied phase times (E):** 3D volume 0.03-0.5 s; second-order under 0.4 s; surfaces 0.1-1 s (roughly 30-80k boundary triangles at about 130k triangles/s per thread).

**What actually dominates (E):**
- Python and gmsh DLL start-up (likely 0.3-1 s): keep workers warm.
- STEP parse, transfer and healing.
  - OCCT reads STEP single-threaded. Its parallel parse/transfer/heal option was "not in any official version" in August 2025 [4].
  - Concurrent readers in one process have hit data races [6] (U).
  - Healing causes pathological cases, e.g. a 27-minute transfer of rounded profiles [5] (U).
  - SolidCraft already writes OCCT geometry, so a native `.brep` should need no healing (E).
- One hard surface serializing the 2D phase.
- Curving coarse quadratic elements on tight curvature. Projection onto the CAD inverted 14 elements on a gear before optimization fixed them [1]; coarse quick meshes are more exposed.
- MSH write and our conversion.

**Knobs (defaults from the 5.x manual [3]):**
- `Mesh.Algorithm3D`: 11 = pdel3d, the default (10 = HXT). Keep it.
- Threads: `General.NumThreads` and `Mesh.MaxNumThreads1D/2D/3D` (0 = use General). Set 4-8 per worker and 3D = 1 (see Determinism).
- `Mesh.ElementOrder`: 2.
- `Mesh.HighOrderOptimize`: default 0; retry with 1-2 only on a negative-Jacobian gate.
- `Mesh.SecondOrderLinear`: default 0. Set 1 as a quick-mode fallback: straight mid-side nodes are always valid but facet holes (measure in M5).
- `Mesh.Optimize` = 1, `OptimizeThreshold` = 0.3: keep. Use `OptimizeNetgen` only on a gate failure.
- Sizing: `MeshSizeFromCurvature` (elements per 2 pi; default 0) at about 8-12 for quick and 12-16 for accurate; `MeshSizeFromCurvatureDeviation`; `MeshSizeExtendFromBoundary` on by default.
- Healing (`Geometry.OCCFixDegenerated`, `OCCFixSmallEdges`, `OCCFixSmallFaces`, `OCCSewFaces`, `OCCMakeSolids`): all default 0. Keep off; turn on only in a retry ladder.
- `Geometry.OCCImportLabels` = 1 (STEP names and colors).
- `Geometry.OCCTargetUnit`: set "MM" before import and cross-check against the sidecar.

**Determinism [1].** The 1D, 2D and high-order passes give the same mesh for any thread count. 3D connectivity changes with more than one thread: t5 gave 11,507,645 tets on 1 thread and 11.42-11.45M on 16. Setting `MaxNumThreads3D=1` makes meshes reproducible, keeping cache keys honest and rankings free of run-to-run noise, for about 0.1 s at our sizes (E).

**Throughput (E).** 2D scaling flattens after 8 threads (3.75x [1]), so run 5 processes x 8 threads on machine A and 4 x 8 on machine B. Meshing is CPU-only and uses no GPU.

**Targets per variant (E):** quick 1-3 s warm; accurate (0.5-1.5M DOF) 3-10 s; 5 quick variants in parallel in at most 1.5x one variant.

### 3.2 Mesh reuse: morphing, buckets, parametric meshes

**Method (E).** A thickness change usually keeps the B-rep topology: same faces, moved.
1. Mesh the bucket's base variant. Keep each boundary node's face and (u,v) parameters (Gmsh can return parametric coordinates with nodes; U on the exact call).
2. Match faces in variant k by sidecar name or geometric signature (opus-08).
3. Place boundary nodes on the new faces: evaluate at (u,v), or project to the closest point with OCCT.
4. Move interior nodes with a Laplacian or elastic mesh-motion solve on the linear skeleton (milliseconds), or an RBF warp (PyGeM [10]). Triharmonic RBF warps preserve quality until inversion forces a remesh [8].
5. Rebuild mid-side nodes, then run the quality gate.

**Benefits.**
- Identical sparsity: reordering and symbolic analysis, which dominate cuDSS set-up (opus-10), run once per bucket.
- cuDSS uniform batch (v0.6.0+) solves all variants of a bucket in one call [7].
- A smooth, noise-free response: the morphing literature cites "remeshing noise prevention" and consistent topology [9] (U).
- Exact node-to-node difference plots. Meshing time itself barely changes, since meshing is cheap.

**Limits (E).**
- In-plane size stays fixed while the wall stretches, so through-wall elements change aspect ratio by r = t_new/t_base and SICN falls.
- The element count through the wall stays constant, which helps ranking.
- Set bucket edges with the gate (no inversions, min SICN >= 0.2, under 0.1% below 0.3), not a fixed rule. Prior: buckets spanning about 1.5x (opus-10's +/-25-30%), so a 2-6 mm sweep needs about 3 bases.
- Topology changes (a hole vanishes, a fillet outgrows the wall, ribs merge) fail the face-signature check and force a remesh.

**Parametric (extruded or transfinite) layers** make thickness a pure coordinate parameter, but only for sheet-like extrusions. They are a special case, not a v1 path (E).

**Verdict:** use "morph if the gate passes, else remesh" in quick mode only. Accurate mode always meshes fresh but can reuse size fields.

### 3.3 Skipping conforming meshes

**Voxel and octree FE.** Set-up is fast and GPU-friendly: Warp ships sparse and adaptive NanoVDB grids (Apache-2.0, Windows wheels) [17]. Thin walls are the problem.
- Linear hexes lock in bending. An Abaqus bending benchmark asks for at least 4 elements through the thickness (U for element type) [37].
- Stair-steps create artificial peak stresses that need post-correction [15]. One case shows Kt about 4.1 at a stair-step corner versus 2.9 smoothed [16] (U).
- Size (E): a 200 x 100 x 50 mm bracket with 2 mm walls at 0.5 mm voxels has 8M cells in its bounding box. At 10-20% occupancy that is 3-5M DOF, more than the 0.5M-DOF TET10 model and worse at fillets.
- GPU voxel elasticity at scale is not quick either: 65.5M-element topology optimization took about 2 h on one GPU [44].
- Verdict: a possible post-1.0 preview (opus-10), not a ranking engine.

**Finite cell method.** It runs high-order p-FEM on a background grid, with cut-cell quadrature and weak boundary conditions. A shell variant targets thin walls [11]. Weak BCs clash with our face-selection model, and there is no maintained Windows GPU code (E).

**CutFEM.** ngsxfem 2.2.2608 (Nov 2026, LGPL-3) has win_amd64 wheels for CPython 3.10-3.14 [12]. It is CPU research code and needs a level set, so an SDF from the B-rep.

**Shifted boundary method.** Shown for elasticity on parallel octrees, with GPU multigrid listed as future work [13]. Thin structures were "still under development" in 2025 [14] (U).

**Bottom line (E):** these methods cure meshing failure and topology-changing geometry. SolidCraft's clean OCCT geometry has neither problem, and on thin walls they cost DOF and surface-stress accuracy.

### 3.4 Ray tracing on the A6000's RT cores

**Evidence:**
- Tet-mesh point location: about 4x over an efficient CUDA BVH [18][20], or up to 6.5x by another citation [21]; extended to general unstructured meshes [19].
- Point-in-mesh by odd/even parity (OpenMC): 2-20x on top of a GPU port [22].
- Neighbor search: 2.2-44x on an RTX 2080 [23].
- Collision detection on an RTX 3070 (same Ampere RT-core generation): up to 3x versus cuRobo and 14x versus CPU FCL; 4,096 poses against 190k triangles in 8 ms [24].
- CPU Embree on CAD-derived geometry: 1.5-2x whole-simulation speedup [25].

**Caveats:**
- RT traversal is FP32 (U).
- Parity tests need watertight meshes, an assumption also stated by Open3D [28] and cuda_voxelizer's solid mode [29]. GPU embedding reports round-off false negatives [30].
- Warp's winding-number sign query tolerates non-watertight input [26].
- Warp's BVH is a CUDA LBVH, CPU SAH, or experimental cuBQL, not RT cores [27].

**Fit in our pipeline (E):**
- Wall-thickness map: 0.1-1M rays take milliseconds to under 1 s with Warp or Embree.
- Field transfer between non-matching meshes: about 200k point locations take under 1 s, and morphing removes the need.
- Mesh-quality checks: per-element kernels, not ray problems.
- Inside-outside tests matter only for a voxel tier.
- Contact pair search, repeated every nonlinear iteration, is the one place RT cores could pay off: spike it when contact work starts.

**Recommendation:** no OptiX dependency now. Use Warp `wp.Mesh` on the GPU and Embree via Open3D on the CPU (Windows wheel U).

### 3.5 GPU or massively parallel tet meshing

- gDel3D (2014) Delaunay-triangulates point sets, up to 10x over CGAL [32]. A 2026 comparison found geogram faster [33] (U).
- gQM3D (PACT 2019) does constrained Delaunay refinement of piecewise-linear input, "an order of magnitude faster" than the best CPU software. Its code was last updated 2020, with no license stated [31].
- GPU Voronoi and power diagrams (2026) handle point sets only [34].
- None takes B-rep input, keeps face tags, or curves TET10 elements. I found no production GPU CAD tet mesher.
- Production parallelism is Gmsh 5 pdel3d on the CPU [1] (and HXT before it [43]). At 25-400k tets the volume phase is already about 0.1 s.

Verdict: no.

### 3.6 How coarse can quick TET10 be and still rank correctly?

**Evidence:**
- Thin-plate cylindrical bending (0.6 and 0.15 mm): TET10 at 73,764 DOF "perform best and converge very rapidly", while linear tets at 244k DOF were still 60% high in energy at 0.6 mm [35]. The paper gives no layer count; at that DOF count it is about 1 layer (E).
- One layer of second-order solids nearly matched four layers in plate bending, at aspect ratios of 2-3, though the comparison was qualitative [36].
- TET10 is about 3% off on NAFEMS LE1 (fable-01).
- Displacement, stiffness, frequency and buckling factor converge faster than peak stress, and singular peaks never converge [40].

**Ranking logic.**
- Coarse displacement-based meshes are too stiff and under-predict stress. If h does not scale with t, thin variants are relatively coarser and look better than they are: a bias toward thin designs (E).
- If size scales with t, with the same layers and segments per hole, the relative error is similar and largely cancels (E). Morphing makes this exact through the thickness.
- Multi-fidelity methods use coarse meshes as low fidelity and correct them with a few fine runs: MO2TOS ranks every option at low fidelity and spends the high-fidelity budget on the best [38]; co-kriging uses medial versus solid meshes [39]. Success depends on the correlation between fidelities [38], so measure it (M6).

**Proposed rule (E):**
- 1 layer when ranking global quantities (displacement, f1, buckling factor).
- 2 layers and about 8 segments per hole when ranking stress at the governing fillet or hole.
- Rank on stand-off or region-averaged stress, never singular peaks.
- Expected margin error before calibration: 3-10%. Afterwards the band is the calibration spread, widened if the governing location differs between variants.
- If two margins differ by less than the band, report a tie and run both accurate.

**Cost (E):** direct solves scale as roughly n^1.5-2, so a 100k-DOF quick solve is 15-50x cheaper than a 1M-DOF one. Five quick variants plus one accurate confirm cost about 1.1-1.3x one accurate run. That meets the owner's "1x, not 5x", with each quick job using about 5-10% of an accurate job's GPU memory.

### 3.7 Caching and incremental remeshing

**Keys:**
- Geometry: a STEP header carries a time_stamp [41], so re-exports change the bytes. Keep a byte hash for exact hits plus a geometry fingerprint for "same shape, new file" (E). The fingerprint: sorted per-face type, area, centroid, normal or axis and radius, rounded to a tolerance, plus volume and the sidecar parameters; or hash a canonical `.brep`.
- Mesh: fingerprint plus Gmsh version, full options, size-field spec, selection-to-physical-group map and the 3D thread count (1 [1]).
- Solution: mesh key plus material, loads and BCs, solver and precision path, and fidelity.
- Symbolic analysis: hold it in a persistent GPU worker keyed by a sparsity hash. Whether a cuDSS analysis can be saved to disk is U.

**Incremental remeshing.** `Mesh.MeshOnlyEmpty` meshes only entities without a mesh [3], so cached surface meshes of unchanged faces could be injected. MMG3D can freeze "required" entities [42]. Verdict (E): skip for v1. It saves about 1 s of surface meshing, seam matching is fragile, and morphing is the better reuse.

## 4. First two weeks: measurements and pass criteria

Use 3 SolidCraft parts (holed and filleted bracket, thin shell-like part, ribbed part) x 5 thicknesses, plus one hole-moved variant. Run on machine A, then repeat key runs pinned to 32 cores to emulate machine B. Thresholds are proposals (E).

| # | Experiment | Pass |
|---|---|---|
| M1 | Stage breakdown, warm versus cold worker (start-up, STEP or BREP read, 1D/2D, 3D, order-2, optimize, writes) | Quick (at most 150k DOF) at most 3 s per variant warm; accurate (500k DOF) at most 10 s |
| M2 | 1/4/8/16 threads x 5 and 10 concurrent variants, on 64 and 32 cores | 5 quick variants in at most 1.5x one variant's time; best configuration fixed per machine |
| M3 | Determinism: 3 runs at 3D = 1 and 3D = 8 threads | 3D = 1 gives byte-identical meshes for at most 0.5 s extra |
| M4 | STEP versus BREP with healing off | 100% valid solids and face tags; adopt BREP if at least 2x faster |
| M5 | Coarse curving: HighOrderOptimize 0/1/2 and SecondOrderLinear 1 | No invalid elements after the ladder; SecondOrderLinear allowed only if hole stress is within 5% |
| M6 | Quick versus accurate ranking | Kendall tau = 1 for pairs whose accurate margins differ by more than 2x the band; calibrated SF within +/-5%; band covers at least 95% of variants; quick total at most 1.3x one accurate run |
| M7 | Morph range r = 0.6-1.7 | Bucket span at least 1.4x with min SICN >= 0.2 and QoI within 2% of a fresh mesh |
| M8 | cuDSS separate solves versus a uniform batch of 5 morphed variants (with opus-12) | Analysis once per bucket; batch at most 0.5x separate GPU time |
| M9 | Re-export identical geometry; repeat the identical study | Fingerprint matches despite new bytes; repeat returns in under 1 s |
| M10 | 1M-ray thickness map, Warp and Embree | Under 1 s, which closes the RT-core question for this stage |

## 5. Sources

1. https://arxiv.org/html/2612.27461v1 - Gmsh 5 paper (Dec 2026): rates, Tables 2-4, parallel 2D, determinism, HXT variability.
2. https://gmsh.info/CHANGELOG.txt - Gmsh 5.0.0 changes.
3. https://www.gmsh.info/dev/doc/texinfo/gmsh.txt - Manual: option values, defaults, threading model.
4. https://occt3d.com/dev/content/open-cascade-development-insights-part-2/index.html - OCCT parallel STEP: planned 2024, unreleased August 2025.
5. https://dev.opencascade.org/content/load-big-file-stepcontrolreader-cost-too-much-time - Slow transfer blamed on healing (U).
6. https://dev.opencascade.org/content/read-access-violation-stepcafcontrolreaderreadstream-concurrent-step-file-reading-occt-790 - Concurrent read races (U).
7. https://docs.nvidia.com/cuda/cudss/latest/release_notes.html - cuDSS uniform batch v0.6.0.
8. https://cg.cs.tu-dortmund.de/publications/2014-rbf.pdf - Triharmonic RBF morphing preserves quality.
9. https://export.arxiv.org/pdf/2209.06948 ; https://link.springer.com/content/pdf/10.1007/s12008-022-00850-z.pdf - RBF morphing in FE, no remeshing noise (U).
10. https://github.com/mathLab/PyGeM - MIT; FFD, RBF, IDW.
11. https://portal.fis.tum.de/en/publications/shell-finite-cell-method-a-high-order-fictitious-domain-approach-/ - Shell finite cell method.
12. https://pypi.org/project/xfem/ - ngsxfem 2.2.2608, LGPL-3, Windows wheels.
13. https://arxiv.org/pdf/2307.01479 - Shifted boundary method on octrees, elasticity.
14. https://dr.lib.iastate.edu/entities/publication/350a75b5-13e2-48a4-8c9f-a307c6d4a0d9 - SBM thin structures under development (U).
15. https://web.mae.ufl.edu/nkim/Papers/paper137.pdf - Voxel artificial peak stresses.
16. https://arxiv.org/pdf/2611.38509 - Stair-step Kt 4.1 versus 2.9 (U).
17. https://nvidia.github.io/warp/stable/api_reference/_generated/warp.fem.AdaptiveNanogrid.html - Warp adaptive sparse grids.
18. https://diglib.eg.org/handle/10.2312/hpg20191189 ; https://sci.utah.edu/~will/papers/rtx-points-hpg19.pdf - Wald et al., RT cores for tet point location.
19. https://sci.utah.edu/~will/papers/rtx-points-tvcg20.pdf - Unstructured-mesh point location (TVCG 2020).
20. https://arxiv.org/pdf/2306.03282 - Cites about 4x for [18].
21. https://arxiv.org/pdf/2305.18356 - Cites up to 6.5x for [18].
22. https://www.dcs.warwick.ac.uk/pmbs/pmbs19/PMBS19/abstracts/paper3.html - OpenMC with RT cores, 2-20x.
23. https://arxiv.org/pdf/2201.01366 - RTNN, 2.2-44x.
24. https://arxiv.org/html/2409.09918v1 - RT collision detection, RTX 3070 (ICRA 2025).
25. https://www.osti.gov/pages/biblio/1909565-hardware-accelerated-ray-tracing-cad-based-geometry-monte-carlo-radiation-transport - Embree CAD transport, 1.5-2x.
26. https://nvidia.github.io/warp/v1.20/language_reference/_generated/warp.mesh_query_point_sign_winding_number.html - Warp winding-number query.
27. https://nvidia.github.io/warp/latest/api_reference/_generated/warp.Bvh.html - Warp BVH builders.
28. https://www.open3d.org/html/python_api/open3d.t.geometry.RaycastingScene.html - Open3D SDF and occupancy, watertight assumption.
29. https://github.com/Forceflow/cuda_voxelizer - GPU voxelizer; experimental solid mode.
30. https://arxiv.org/html/2512.01251v1 - GPU octree embedding; round-off false negatives.
31. https://www.comp.nus.edu.sg/~tants/gqm3d.html - gQM3D.
32. https://www.comp.nus.edu.sg/~tants/gdel3d.html - gDel3D.
33. https://arxiv.org/pdf/2611.37259 - geogram faster than gDel3D (U).
34. https://arxiv.org/abs/2605.06408 - GPU Voronoi and power diagrams (2026).
35. https://arxiv.org/html/2305.13841 - TET10 vs solid shells vs linear tets, thin plate (Table 1).
36. https://www.imeche.org/news/news-article/modern-finite-element-analysis-achieves-accurate-results-with-little-effort - One second-order layer suffices (qualitative).
37. https://docs.software.vt.edu/abaqusv2024/English/SIMACAEBMKRefMap/simabmk-c-linbending.htm - Abaqus bending benchmark (U).
38. https://worldscientific.com/doi/10.1142/S0217595916500172 - MO2TOS multi-fidelity ranking.
39. https://link.springer.com/article/10.1007/s00158-019-02242-6 - Multi-fidelity kriging, medial vs solid meshes.
40. https://www.comsol.com/blogs/singularities-in-finite-element-models-dealing-with-red-spots/ - Singular peaks.
41. https://en.wikipedia.org/wiki/ISO_10303-21 - STEP FILE_NAME time_stamp.
42. https://mmgtools.github.io/libmmg3d_8h.html - MMG3D required entities.
43. https://arxiv.org/abs/1805.08831 - HXT.
44. https://hgpu.org/?p=28174 - GPU topology optimization, 65.5M elements in about 2 h.
