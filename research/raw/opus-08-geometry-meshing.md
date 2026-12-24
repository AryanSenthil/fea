# Geometry and meshing pipeline: from Autodesk Fusion to a solver-ready mesh, driven by an agent

Author: research agent opus-08 (Claude Opus 5.5), 2026-12-18. Scope: geometry export from Fusion, CAD kernel, meshers and licenses, face identification for boundary conditions, automatic mesh quality and convergence, assemblies, file formats.

Conventions: "Verified" means I read it on a primary page in this session. "Snippet" means I saw it only in a search-result summary and did not open the page. "Inference" and "Opinion" are mine. Anything else is marked "unverified".

## 1. Executive summary

- **Mesher: use Gmsh 5.0 (released 18 Dec 2026, today) as the primary TET10 mesher. Run it as a separate worker process, not linked into the app.** Gmsh is GPL v2+. Its new parallel Delaunay mesher makes about 5.2M tets/s on 8 threads of a laptop, and it now generates second-order nodes for 9M tets in 10.1 s. It reads STEP names and colors, and it keeps entity tags through transforms and fillets. Out-of-process use fits the GPL FAQ's "separate programs" pattern (pipes, files, command-line arguments). If you want Gmsh in-process in a closed app, buy a commercial license from the authors. Confidence: high on capability, medium on the licensing route (not legal advice).
- **CAD kernel: OpenCascade (OCCT 8.0.x) through OCP or build123d.** OCCT 8.0.0 shipped 7 May 2026, and 8.0.2 (22 Nov) is current. Its license is LGPL-2.1 plus the Open CASCADE exception, which lets you ship closed object code that uses OCCT headers if you give "prominent notice". Keep OCCT as replaceable DLLs. The Python wrappers (cadquery-ocp 8.0.1.1.0, build123d 0.15.0) are Apache-2.0. Confidence: high.
- **Fusion path for v1: a small Fusion add-in, called through MCP. It sets user parameters, recomputes, exports STEP, and writes a JSON "face sidecar".** The sidecar records, per body and face: centroid, normal, area, surface type, appearance, material, entityToken and tempId. STEP alone loses body names (community reports) and does not carry materials or parameters reliably. The Fusion API cannot export Parasolid. SMT (Autodesk ShapeManager) cannot be read by open kernels (inference). Confidence: high on what the API exports, medium on the sidecar design (it needs a prototype).
- **Face identification: store named selections as re-evaluable geometric queries, never as raw IDs.** Example: "4 cylindrical faces, radius 2.5-3.5 mm, axis parallel to Z". After each regeneration, re-resolve the query, then check that the count and area still look plausible. Fusion entity tokens and Gmsh 5's tag persistence are useful hints but not a contract: Fusion's own docs say a token can resolve to several faces after a split. Onshape, build123d selectors and SimScale entity sets all work this way. Confidence: high.
- **Fallback meshers by license: Netgen 6.2.2608 (LGPL-2.1, Windows wheels) for in-process or second-opinion meshing, and fTetWild (MPL-2.0) for dirty or non-watertight geometry.** fTetWild succeeds on 98.7% of Thingi10k inputs, but it is slow (about 38 s on average in one third-party comparison) and it loses the CAD face association. Avoid TetGen (AGPLv3) and CGAL Mesh_3 (GPL) unless you buy licenses. MMG (LGPL) is the option for metric-based adaptation. Confidence: high.
- **Convergence: copy Fusion's adaptive-refinement user model, but run it ourselves.** The loop: solve TET10, compute a Zienkiewicz-Zhu (recovery) error indicator on the GPU, write a Gmsh background size field, remesh, and stop when a named quantity changes by less than tolerance. Fusion's adaptive refinement has the same knobs: max refinements (usually under 8), a tolerance in %, and a portion of elements to refine. Detect singularities, meaning stress that keeps rising at sharp re-entrant corners or at point and edge BCs, and report them instead of chasing them. Confidence: medium-high.
- **Assemblies: bonded contact through a conforming mesh.** Use OCCT/Gmsh boolean fragments, which imprint shared faces and share their nodes. Separation and sliding pairs come from a tolerance-based distance search between bodies. This matches Fusion's defaults (auto-contacts are bonded within a detection tolerance) and SimScale's. Confidence: medium.
- **Formats: Gmsh MSH 4.1 as the mesher-to-app handoff, a project-owned HDF5 store as the canonical format, and VTKHDF/VTU exports for ParaView.** Add a CalculiX INP export for cross-validation. Do not depend on meshio at runtime: it is MIT but its last release is 5.3.5 (Jan 2024). Confidence: medium.

## 2. Getting geometry out of Fusion

### 2.1 What the Fusion API can export (verified)

The `ExportManager` object has these options creators: `createSTEPExportOptions`, `createIGESExportOptions`, `createSATExportOptions`, `createSMTExportOptions`, `createFusionArchiveExportOptions` (.f3d), `createSTLExportOptions`, `createC3MFExportOptions`, `createOBJExportOptions`, `createUSDExportOptions`, plus flat-pattern STEP/DXF/DWG and sketch DXF. Each is followed by `execute()`. **There is no Parasolid (x_t) export in the API** [11]. SMT defaults to the current version of the Autodesk ShapeManager kernel [11, snippet on the createSMTExportOptions page].

`STEPExportOptions` has a `geometry` property (an Occurrence or the root Component) and a `wantTempIds` property. That property, default false, "should include the Fusion temporary IDs for faces and edges", and the IDs can later be passed to `BRepBody.findByTempId` [12]. The page does not say how the IDs are encoded in the STEP file. Separately, `STEPFlatPatternExportOptions.isExportTempIDs` is documented as introduced in July 2026 [15, snippet]. Temp IDs are only valid "while the document remains open and as long as the owning BRepBody is not modified" [13, snippet].

Inference: temp IDs work as a same-session join key between the exported STEP and the add-in's JSON sidecar. They do not work as a persistent name across parameter changes.

### 2.2 What survives STEP export

- **Body names:** reportedly lost. Bodies inside components come out as generic names, while component names usually survive. Users work around this by putting each body in its own named component [21, snippet, community forum]. I found no official Autodesk statement.
- **Colors/appearances:** inconsistent across reports. Physical materials are generally not carried; one tip is to assign materials rather than appearances [21-related threads, snippet].
- **User parameters:** STEP carries no Fusion parameters (inference: AP214/AP242 B-rep export has no slot for them).
- **Units:** Fusion API internal length units are centimeters. The sidecar should say this explicitly (this is my working knowledge of the Fusion API, not re-verified this session).

**Conclusion:** the add-in must write a sidecar JSON next to the STEP file. Per body: name, component path, material and density, appearance. Per face: tempId, entityToken, surface type, centroid, normal, area, bounding box, cylinder radius/axis, appearance, Fusion attributes. Plus the full user-parameter table. On import, OCCT faces are matched to sidecar faces by geometric signature (centroid, area, type), which is cheap and deterministic. If the wantTempIds encoding can be parsed from the STEP file, it becomes an exact key instead (prototype P1).

### 2.3 Existing Fusion MCP servers

| Server | Where it runs | What it exposes | Status |
|---|---|---|---|
| Autodesk local Fusion MCP Server | Inside the running Fusion desktop app; enabled in Preferences > General > API; no auth, local only | Modeling, running commands, inspecting the active document. Tools are "discovered dynamically" and may change between releases; no tool list is published | Claude connector listed April 2026, "Developer tier", made by Autodesk [16][17] |
| Autodesk Fusion Data MCP | Cloud | Projects, folders, permissions (data management, not geometry) | Released; see Autodesk blog [16] |
| Autodesk Fusion Compute MCP | Cloud, headless Fusion | `start_fusion`, `invoke_fusion`, `fusion_view_3d` (exports STL or STEP), execution of TypeScript against the Fusion API; one call at a time per session; calls fail after 300 s | Public Beta [18] |
| faust-machines/fusion360-mcp-server | Add-in plus Python MCP bridge | `execute_code` (arbitrary Python in Fusion), `export_step`, list/create/set user parameters | Beta [19, snippet] |
| prim-design/fusion-mcp | Add-in | `execute_python`, `export_step`, `export_stl`, `export_3mf` | [20, snippet] |

Inference: most of these servers have an "execute Python" escape hatch, and the owner's probably does too. Cleaner is a purpose-built add-in command, `fea_export(params) -> {step_path, sidecar_path, timings}`, called by our MCP server or by Claude Code through the Fusion MCP, and versioned in our repo.

### 2.4 Driving parameters for sweeps, and how slow it is

Setting `UserParameter.expression` triggers a timeline recompute. I found **no official timing data**. One forum user reports about 2 s of UI lag after a no-op parameter change [22, snippet]. Other threads describe batch loops of parameter change plus export (STL/STEP) as slow on large designs, with cost proportional to timeline complexity [22, snippet]. Estimate (opinion, unverified): 1-10 s per regenerate plus STEP export for a typical single-part design. A 20-point thickness sweep would then spend 0.5-3 min in Fusion, which is acceptable next to solve time but serial. Fusion is single-document, single-threaded for recompute (inference), so sweeps cannot run in parallel locally. The Compute MCP could run them in parallel in the cloud, but it is beta and violates "local-first".

### 2.5 The alternative: geometry rebuilt in code

build123d 0.15.0 (Apache-2.0, Python >= 3.12, on PyPI 18 Dec 2026) [7] and CadQuery run on OCP. cadquery-ocp 8.0.1.1.0 (5 Oct 2026, Apache-2.0, win_amd64 wheels for CPython 3.11-3.14) [6]; its version string suggests it wraps OCCT 8.0.1 (inference). The selectors in these libraries are the query model I recommend for BCs (section 4).

**Opinion:** do not make the owner re-model parts in code for v1. Use Fusion-in-the-loop as the default. Code-native geometry is a second path for parts the agent designs itself, and for "hero" sweeps where hundreds of variants are needed. It runs fully in parallel on 64 cores and needs no Fusion session.

## 3. CAD kernel and meshers

### 3.1 OpenCascade and alternatives

- **OCCT releases:** V8_0_0 on 7 May, V8_0_0_p1 on 17 Jun, V8.0.1 on 30 Jul, V8_0_2 on 22 Nov (the releases page shows day and month; the year 2026 follows from the rc tags in Feb-Apr) [4]. 8.0.1 and 8.0.2 fixed STEP reader issues (logical fields, malformed references, units, tessellated geometry) and healing crashes (missing pcurves, periodic conical faces) [4]. The Gmsh 5 paper's benchmarks use OCC 8.0.1 [3].
- **License:** LGPL-2.1 plus "Open CASCADE exception (version 1.0)". Object code of a "work that uses the Library" that includes OCCT header material may be distributed "under terms of your choice", provided there is a prominent notice that it uses OCCT [5]. Practical obligations under LGPL-2.1 remain: ship OCCT as shared libraries, allow relinking or replacement, include the license text, and provide the OCCT source (or an offer) for the version you ship. Not legal advice.
- **Defeaturing:** `BRepAlgoAPI_Defeaturing` (since 7.3) removes faces such as holes, fillets, chamfers and protrusions by extending neighboring faces [34, snippet]. You must supply the faces of each feature, and it can fail on some configurations; the OCCT page suggests removing interfering holes first [34, snippet]. Inference: an agent can select "fillets with radius < 1 mm" or "holes with diameter < 2 mm" through the query layer and pass them to this API. Validate the result volume afterward.
- **Midsurface extraction:** I found no OCCT midsurface API. Sandia Cubit lists midsurface among its geometry operators [38, snippet]. Coreform Cubit 2026.6 is the commercial version; its tet mesher is MeshGems 2.15 (as of 2025.8) [38, snippet]. Inference: shells-from-solids is a v2+ feature. Fusion's simulation is solid-based, so v1 does not need it.
- **Other options (unverified this session):** Parasolid needs a commercial Siemens license. Manifold (Apache-2.0) is a mesh-boolean library, not a B-rep kernel. Truck (Rust) is immature for STEP import. None of them is a credible replacement for OCCT in v1.

### 3.2 Mesher comparison

| Mesher | Version / date | License | TET10 on CAD | Notes |
|---|---|---|---|---|
| Gmsh | 5.0.0, 18 Dec 2026; previous 4.15.2, 24 Mar 2026 [1][2] | GPL v2+ with a linking exception for external libs; commercial license available from the authors [1] | Yes: `ElementOrder 2`, curved boundary nodes snapped to CAD, untangling with a certified positive Jacobian [3] | Native OCC kernel, STEP names and colors, physical groups, size fields, boundary layers, hex-dominant. Python/C/C++/Julia/Fortran API |
| Netgen (netgen-mesher) | 6.2.2608, 1 Oct 2026 on PyPI; win_amd64 wheels CPython 3.10-3.14 [8] | LGPL-2.1-only [8] | Yes: `SecondOrder` / `mesh.Curve(order)` [9] | OCC-based; `Glue` keeps shared interface faces between solids [9]; prism boundary layers [10, snippet] |
| fTetWild | No tagged releases seen | MPL-2.0; needs GMP/MPIR [28] | Linear tets only from the README (second order not mentioned) [28] | Input is a triangle soup (OBJ/STL/OFF/PLY); envelope-based; 98.7% of Thingi10k in < 2 min [29, snippet]; average 38 s vs TetGen 2 s and CGAL 19 s in one comparison [29b, snippet]; > 32 GB RAM on hardest model [28] |
| TetGen | 1.6.0 (2020) | AGPLv3, commercial license from WIAS on request [30, snippet] | Has `-o2` (from memory, unverified) | AGPL is toxic for a shipped closed app; avoid |
| CGAL Mesh_3 | (not checked) | Most algorithm packages GPL, kernel LGPL; commercial from GeometryFactory [32] | Linear tets | Avoid unless licensed |
| MMG (mmg3d) | (release date not visible) | LGPL (repo lists LGPL-3.0/GPL-3.0 files) [31] | P1 only (P2 not mentioned) [31] | Metric-based isotropic/anisotropic remeshing and adaptation, level sets |
| Coreform Cubit | 2026.6 | Commercial | Yes | Reference for hex meshing, midsurface, defeaturing; MeshGems inside [38, snippet] |
| MeshGems (Spatial) / Simmetrix | n/a | Commercial | Yes | Reference only; not investigated in depth |

### 3.3 Gmsh 5 performance (all verified in the paper [3])

- One thread, Apple M2 Max: 746,000 tets/s in Gmsh 5, versus 97,000 tets/s in Gmsh 2.4.2. Eight threads: 5.2M tets/s.
- Tutorial t5: 11.5M tets in 10.63 s on 1 thread and 2.05 s on 16 threads, including the curve and surface phases.
- Two EPYC 9655, 48 threads: 10.0M tets in 3.3 s (old HXT: 13.8 s); 101M in 26.1 s; 1,007M in 200.6 s. Mean radius ratio on the billion-tet case is 0.774, minimum 0.139.
- A 2.3M-triangle mechanical part meshed in 18.0 s on 1 thread and 4.8 s on 8 threads.
- **Second-order node generation: 9.0M tets in 10.1 s, versus 131 s in Gmsh 4.15.**
- High-order untangling (helical gear, cubic tets): projecting onto the CAD inverted 14 elements. After optimization, Bernstein-Bezier bounds certify a positive Jacobian everywhere.

Inference for the owner's range (100k to 2M TET10): the volume phase is well under 1 s and second-order nodes take about 2 s. The total will be dominated by CAD healing, surface meshing of many small faces, and any high-order optimization pass, none of which the paper times for a typical part. Budget 2-15 s per variant, and measure it (prototype P2). This is fast enough that meshing will not bottleneck sweeps, especially since 10+ variants can be meshed in parallel processes on 64 cores.

Gmsh 5.0.0 changelog items relevant here [2]:
- pdel3d is the default 3D mesher.
- Reproducible multithreaded 1D/2D meshing.
- Mesh size can be driven by curvature deviation.
- "Entity tags, physical groups and mesh constraints persist through transformations and fillets, and optionally through booleans."
- Improved STEP name/color import and shape healing.
- OCC 8 support; C++17 required.
- Incompatible change: booleans now return a different set of result entities. Pin a version.

### 3.4 Gmsh GPL: linking versus subprocess

The Gmsh site says that integrating parts of Gmsh into closed-source software, or selling a modified closed version, requires a commercial license [1]. The GPL FAQ says "pipes, sockets and command-line arguments are communication mechanisms normally used between two separate programs". In contrast, modules "designed to run linked together in a shared address space" almost surely form one program, and "exchanging complex internal data structures" may also combine them [33].

**Recommended pattern:** a GPL-licensed "mesh worker" (Python plus the gmsh wheel, or the gmsh.exe CLI) that our app launches as a separate process. It exchanges only files (STEP in; MSH 4.1 plus a JSON tag map out) and simple JSON over stdin/stdout. Publish the worker's source under GPL. The main app never imports gmsh. Do not use shared-memory exchange of complex structures with the worker; the GPL FAQ explicitly treats that like dynamic linking [33]. Not legal advice. If in doubt, buy the commercial Gmsh license (price not published; contact the authors) [1].

Netgen (LGPL-2.1) can be loaded in-process as a DLL, which is fine for a closed app with the usual LGPL obligations. One unverified lead from a prior agent's notes: released Netgen builds bundle an older OCCT (7.8.x). If so, loading Netgen and OCP 8 in one process risks DLL conflicts, which is another reason for process isolation.

### 3.5 Hex-dominant and boundary layers

Gmsh 5 has a frame-field-guided hex-dominant mesher. One example produced 122,736 hexes filling about 81% of the volume, and automatic extrusion produced hex-only meshes for 26 of 28 parts [3]. Boundary layers: Gmsh's DLR-F6 example has 861,090 prisms plus 2.27M tets [3]; Netgen grows prism layers before tet meshing [10, snippet]. **Opinion:** v1 should be TET10-only for solids. Prism layers become relevant only for the later conjugate-heat-transfer phase, and Gmsh covers that.

### 3.6 Windows availability

Netgen [8] and cadquery-ocp [6] ship win_amd64 wheels. fTetWild is tested on Windows and needs `mpir.dll` beside the exe [28]. Gmsh has Windows binaries and a pip wheel (my knowledge; the 5.0 wheel was not checked).

## 4. Face and edge identification for boundary conditions

### 4.1 How the incumbents do it

- **Fusion:** `BRepFace.entityToken` can be saved and resolved later with `Design.findEntityByToken`. That call returns an array: if later modeling operations split the face, "all of the faces that represent the original face will be returned with the first face being the most logical match". Token strings for the same entity can change, so you should never compare token strings directly [14, snippet]. Temp IDs are per-session only [13, snippet].
- **Onshape:** references are queries. An evaluated query yields transient IDs that should be used immediately; users are told not to predict how transient IDs change. Robustness comes from tracking queries (`startTracking`) and history queries (`qCreatedBy`) [27, snippet, Onshape forum with Onshape staff answers]. Official FeatureScript docs were not opened this session.
- **SimScale:** "topological entity sets" are saved face/volume groups. They can be reused in any new mesh derived from the same model, but sets from the Mesh Creator and the Simulation Designer are distinct [26, snippet, SimScale forum]. I found no documentation on how sets survive a CAD re-upload.
- **Gmsh 5:** tags and physical groups now persist through transforms and fillets, and optionally booleans [2]. Gmsh 4.15 added `occ/getClosestEntities` [2]. `getEntitiesInBoundingBox` is the standard spatial query [snippet, third-party apeGmsh guide].

### 4.2 Recommended design: a selection DSL plus a human-visible confirmation

Expose an MCP tool such as `select_faces(query)`, where the query is structured JSON, not free text. Predicates:
- **Type:** plane, cylinder, cone, sphere, torus, bspline.
- **Geometry:** normal direction (within an angle), axis direction, radius range, area range, centroid in a box or half-space, extreme in a direction ("max Z"), distance to a point or to another selection.
- **Topology:** adjacent-to, part of a hole (a cylinder whose loop is inner), loop count.
- **Metadata from the Fusion sidecar:** body name, component, appearance/color, Fusion attribute or named selection set.

Set combinators (union, intersect, minus) and `expect_count` complete the DSL.

Example: "fix the four mounting holes" becomes `{type: cylinder, radius: [2.5,3.5] mm, axis: Z +/- 5 deg, inner_loop: true, expect_count: 4}`. "Load the top face" becomes `{type: plane, normal: +Z +/- 2 deg, extreme: max_z, expect_count: 1}`.

Persist the query plus a reference signature (count, total area, centroids). On every variant, re-run the query; if the count differs or total area deviates by more than a threshold (say 30%), flag an ambiguity to the agent instead of guessing. Render a screenshot with selected faces highlighted and labeled so the human confirms once at the start of a sweep.

This mirrors build123d/CadQuery selectors and Onshape queries (inference: a proven model). Fusion tokens and colors become optional hints ("faces with appearance Red"), which lets the owner tag faces in Fusion by painting them. Each selection becomes a Gmsh physical group before meshing, so the mesher returns node and face sets keyed by selection name for the solver's BCs.

## 5. Automatic mesh quality and convergence

### 5.1 Sizing heuristics (opinion unless cited)

- Global size: h0 = min(bounding-box diagonal / 30, thinnest wall / 2). For TET10 in bending-dominated thin walls, aim for at least 2 quadratic elements through thickness. Wall thickness can be estimated from opposing parallel planar faces, or from ray casts in OCCT.
- Curvature: Gmsh 5 can set size from curvature deviation [2]. Use it on fillets and holes so that cylindrical holes get about 12-16 segments around.
- Local: refine on all faces with loads or constraints and on small fillets. Never refine at sharp re-entrant edges or point loads in the hope of convergence (see 5.3).

### 5.2 Quality metrics

Gmsh exposes per-element quality through its API. As I recall it, the names include minSICN, minSIGE, gamma, minSJ, and minDetJac/maxDetJac (from my knowledge of the Gmsh API; the exact list was not re-verified this session). Gmsh 5 certifies a positive Jacobian for curved high-order elements via Bernstein-Bezier bounds [3].

Proposed pass/fail gates (opinion, tune on real parts):
- No element with a negative Jacobian (hard fail).
- Minimum SICN > 0.1 after optimization.
- Under 0.1% of elements with SICN < 0.2.
- Report the histogram to the agent.

For context, the Gmsh paper's billion-tet mesh had mean radius ratio 0.774 and minimum 0.139 [3].

### 5.3 Error estimation and convergence loop

- **Reference UX, Fusion adaptive mesh refinement [23]:** levels None/Low/Medium/High/Custom. The knobs are maximum number of refinements ("good results are generally achieved in < 8 refinement steps"), results convergence tolerance (%), and portion of elements to refine (%). Baseline results: von Mises (default), 1st and 3rd principal stress, total displacement, heat flux, temperature; Modal studies pick a mode. It is available for Static, Modal, Thermal and Thermal Stress.
- **Estimator:** Zienkiewicz-Zhu (ZZ) superconvergent recovery. MFEM's `ZienkiewiczZhuEstimator` is a reference implementation, serial-only per its 4.9 header note, and MFEM also has a Kelly estimator [35, snippet]. ZZ is cheap: one patch-recovery pass per element, which maps well onto GPU kernels. Its known weakness is over-refining in non-smooth problems [39, snippet].
- **Loop (recommended):** solve; compute ZZ per-element error; mark the top N% (Fusion-style "portion to refine"); write a size field h_new = h * (target/err)^(1/p) as a Gmsh background view; remesh the whole part; re-solve. Track named QoIs (max displacement, mode-1 frequency, max von Mises excluding a small radius around BC faces and singular edges) and stop when the relative change is under 2-5% or the step limit is hit. Remeshing from a background field avoids h-refining curved TET10 elements, and with Gmsh 5 it costs seconds. MMG is the alternative for metric-based adaptation of linear meshes before elevating to order 2.
- **Singularity detection (opinion):** if the peak stress at a location grows monotonically by more than X% per halving of h and does not settle, classify it as a singularity. Report "the stress at re-entrant edge E is mesh-dependent; it reflects geometry or BC idealization". Excluding that region keeps the convergence check meaningful. This is the single most valuable thing an agent can explain to a human, and Fusion does not do it.
- **Sweeps:** run convergence once at the most demanding variant (for example, the thinnest wall). Then reuse the converged size rules, expressed relative to wall thickness and feature size, for every variant. Spot-check the extreme variants.

## 6. Assemblies

- **Fusion defaults:** automatic contacts are Bonded, created only within the Contact Detection Tolerance. Types: Bonded, Offset Bonded, Separation, Sliding, Rough, No Contact. Event Simulation generates pairs for every body but not the Separation type. The docs do not say whether Bonded uses shared nodes or tied contact [24][25, snippet].
- **SimScale:** automatic contact detection runs when a multi-part geometry is assigned and can be re-triggered. Detected contacts default to bonded. The auto position tolerance is reportedly 1/10 of the characteristic element length on the slave surface (forum answer). Imprinting the CAD is the recommended fix for conflicts [26, snippet].
- **Recommended implementation (inference/opinion):**
  1. **Interface detection in OCCT:** per body pair, bounding-box overlap within a tolerance (0.01-0.1 mm, or 1e-4 x model size), then face-to-face distance (BRepExtrema) and coplanar/coaxial overlap area. Classify as touching, interference (press fit) or gap.
  2. **Bonded (v1 default):** boolean fragments (Gmsh `occ.fragment`, or Netgen `Glue`, which keeps the interface face [9]) give a conforming mesh with shared nodes. Exact for bonded, no special solver support needed.
  3. **Non-conforming bonded** (different densities, or bodies that will not imprint): tied contact via multipoint constraints, v1.5.
  4. **Separation, sliding, press fit:** separate meshes plus contact pairs (master/slave face sets) for the nonlinear solver (another topic's scope).
  5. **Agent tool:** `detect_contacts(tolerance)` returns pairs with distance, overlap area and proposed type; edits persist as queries (section 4) so they survive regeneration.

## 7. File formats

| Format | Role | Notes |
|---|---|---|
| Gmsh MSH 4.1 | Mesher-to-app handoff | Carries physical groups and entity tags natively; also the format inside the GPL boundary |
| Project HDF5 store (own schema, or VTKHDF-compatible layout) | Canonical in-app mesh and results | Arrays: nodes (float64), TET10 connectivity (int32/int64), face/node sets by selection name, per-step fields; zero-copy to GPU |
| VTKHDF (.vtkhdf) | Results export for ParaView | Supports time steps via a Steps group; the 2025 update added static-mesh caching across steps; vtkHDFWriter since VTK 9.4 [37, snippet] |
| VTU | Simple single-step export | Universally readable |
| XDMF + HDF5 | Optional (FEniCS ecosystem) | Read/written by meshio [36] |
| Exodus II, MED | Optional interop | meshio reads and writes both [36] |
| CalculiX/Abaqus INP | Cross-validation against CalculiX | meshio supports Abaqus .inp [36]; write *NSET/*ELSET/*SURFACE from selections |

meshio 5.3.5 (MIT, released 31 Jan 2024, Python classifiers through 3.12) covers all of these [36]. It is fine as a dev/test conversion tool, but its last release is about 3 years old, so do not make the app's runtime depend on it.

Node ordering: TET10 mid-edge node order differs between conventions. Gmsh and VTK differ in the last two mid-edge nodes (from memory, unverified), and CalculiX C3D10 has its own order. Write a unit test that maps each format to the canonical order, then verifies the Jacobian sign and a patch test.

## 8. Risks, unknowns, and what to prototype first

**Risks**
- Gmsh 5.0.0 was released today. Expect point releases and behavior changes; booleans already "return a different set of result entities" [2]. Pin a version and keep 4.15.2 as a fallback.
- GPL boundary hygiene: one accidental `import gmsh` in the main app process changes the licensing analysis. Enforce it with a CI check.
- Fusion regeneration time and stability under automated loops is unmeasured. Memory growth across document loops is reported by a third-party source (snippet only).
- Face matching between Fusion and OCCT after STEP round-trip: STEP export may split periodic faces (full cylinders into two halves) or merge faces, which breaks one-to-one matching. Unverified, but common with STEP writers.
- OCCT STEP robustness on real-world Fusion exports is likely fine, since Fusion writes clean ASM-derived STEP (inference), but nothing in this session tested it.
- fTetWild loses CAD face identity. Its result must be re-tagged by projecting boundary triangles to the nearest CAD face (with the `--epsr-tags` envelope option as a partial aid [28]).

**Unknowns (gaps)**
- How `wantTempIds` is encoded in STEP, and whether OCCT/Gmsh surface it on import.
- Real seconds per Fusion parameter change plus STEP export on the owner's parts.
- Netgen's bundled OCCT version (lead says 7.8.x; unverified).
- The exact Gmsh 5 Python wheel availability for Windows.
- The exact `getElementQualities` metric names in Gmsh 5.
- Commercial Gmsh license price.
- What the owner's existing Fusion MCP server exposes; I did not see its code.

**Prototype order (each about 1-3 days with agents)**
- P1. Fusion add-in `fea_export(params)`: set parameter, recompute, export STEP with wantTempIds, write the sidecar JSON. Time it on three real parts at 5 thickness values. Check 1:1 face matching after OCCT import.
- P2. Gmsh 5 worker on Windows: STEP plus selections in, then TET10 plus physical groups and a quality report out. Time it at 100k, 500k and 2M elements, with 1/8/16 threads, and run 16 workers in parallel on the 3990X.
- P3. Selection DSL round-trip across a 2-6 mm thickness sweep. "Four mounting holes" and "top face" must resolve correctly on every variant, and the ambiguity flag must fire when the topology changes, for example when a hole disappears.
- P4. ZZ plus remesh convergence loop on a filleted L-bracket, including singularity classification at a sharp re-entrant edge.
- P5. Two-body assembly: fragment-based bonded mesh versus separate meshes with a detected contact table.

## 9. Decisions for the owner

1. **Where geometry variants come from.** Recommended: Fusion-in-the-loop via a custom add-in command (exports STEP plus sidecar) as the default, with code-native build123d geometry as an optional second path for agent-designed parts and very large sweeps. Why: the owner's parts already live in Fusion, and regenerating costs seconds, not minutes. Code-native geometry removes Fusion from the loop and allows 64-way parallelism, but it requires re-modeling.
2. **Mesher licensing route.** Recommended: Gmsh 5 as an out-of-process GPL worker (published source), Netgen (LGPL) as an in-process-capable fallback, and fTetWild (MPL) for broken geometry. Ask the Gmsh authors for a commercial license quote before any public binary release. Why: Gmsh is clearly the fastest and most capable open mesher in Dec 2026. The process boundary is cheap because meshing is file-in, file-out anyway. Avoid AGPL TetGen and GPL CGAL.
3. **How BC selections persist.** Recommended: named selections are stored as structured geometric queries with expected-count and area checks, re-evaluated on every variant, with Fusion tokens, colors and attributes only as hints. Why: Fusion tokens can resolve to multiple faces after edits [14], STEP drops body names [21], and every robust product (Onshape, build123d, SimScale) uses query-style references.
4. **Canonical data format.** Recommended: a project-owned HDF5 layout (VTKHDF-compatible where practical) as the single source of truth for meshes, sets and results. Export VTU/VTKHDF for ParaView and INP for CalculiX cross-checks, and use MSH 4.1 only as the handoff from the mesher. Why: it gives zero-copy loading to GPU arrays, it is not tied to any GPL tool, and it needs no runtime dependency on stale converters.

## 10. Sources

1. https://gmsh.info/ - Gmsh 5.0.0 (18 Dec 2026) current release; GPL v2+ with linking exception; commercial license needed for closed-source integration; Gmsh 5 paper citation.
2. https://gmsh.info/CHANGELOG.txt - release dates 4.14.0 to 5.0.0; 5.0.0 changes (pdel3d default, tag persistence through transforms and fillets, STEP name/color import, OCC 8, incompatible boolean change); 4.15 getClosestEntities.
3. https://arxiv.org/abs/2612.27461 and https://arxiv.org/html/2612.27461v1 - "Gmsh 5: fast, parallel and robust mesh generation..." (Geuzaine, Remacle, 16 Dec 2026): all Gmsh timing figures, high-order node and untangling results, hex-dominant and boundary-layer examples, OCC 8.0.1 used.
4. https://github.com/Open-Cascade-SAS/OCCT/releases - OCCT 8.0.0 to 8.0.2 tags and dates; STEP and healing fixes.
5. https://raw.githubusercontent.com/Open-Cascade-SAS/OCCT/master/OCCT_LGPL_EXCEPTION.txt - Open CASCADE exception 1.0 to LGPL-2.1.
6. https://pypi.org/project/cadquery-ocp/ - OCP 8.0.1.1.0, 5 Oct 2026, Apache-2.0, Windows wheels.
7. https://pypi.org/project/build123d/ - build123d 0.15.0, Apache-2.0, Python >= 3.12.
8. https://pypi.org/project/netgen-mesher/ - Netgen 6.2.2608 (1 Oct 2026), LGPL-2.1-only, win_amd64 wheels CPython 3.10-3.14.
9. https://docu.ngsolve.org/latest/i-tutorials/unit-4.4-occ/occ.html - Netgen OCC interface: face selection by Max/Min, Glue vs Compound, mesh.Curve.
10. https://forum.ngsolve.org/t/meshing-error-when-using-prismatic-layers/3824 - Netgen prism boundary layers grown before tet meshing (snippet only).
11. https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/fusion_ExportManager.htm - full list of Fusion export formats; no Parasolid.
12. https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/fusion_STEPExportOptions.htm - STEPExportOptions properties including wantTempIds.
13. https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/BRepFace_tempId.htm and https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/BRepBody_findByTempId.htm - temp ID lifetime and lookup (snippet only).
14. https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/fusion_Design_findEntityByToken.htm - entity tokens, split faces return multiple entities, do not compare token strings (snippet only; direct fetch returned 404).
15. https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/STEPFlatPatternExportOptions_isExportTempIDs.htm - flat-pattern temp IDs, introduced July 2026 (snippet only).
16. https://help.autodesk.com/cloudhelp/ENU/Fusion-MCP/files/FMCP-OVERVIEW.htm - local Fusion MCP server: enablement, dynamic tool discovery, no auth, local only.
17. https://claude.com/connectors/autodesk-fusion - Autodesk Fusion connector, listed April 2026, capabilities summary.
18. https://help.autodesk.com/cloudhelp/ENU/ADSKMCP-FusionComputeMcp/files/fusioncomputemcp_tools.html - Fusion Compute MCP tools, Public Beta, 300 s call limit, STEP export via fusion_view_3d.
19. https://github.com/faust-machines/fusion360-mcp-server - community server with execute_code, export_step, parameter tools (snippet only).
20. https://github.com/prim-design/fusion-mcp - community server with execute_python, export_step (snippet only).
21. https://forums.autodesk.com/t5/fusion-support/when-exporting-to-step-file-all-body-names-and-folders-are-lost/td-p/10758938 - body names lost in STEP export (community, snippet only).
22. https://forums.autodesk.com/t5/fusion-api-and-scripts-forum/setting-userparameter-expression-sporadically-slows-down/m-p/9684506 - about 2 s lag after a parameter set (community, snippet only).
23. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-SETUP-ADAPT-REFINE.htm - Fusion adaptive mesh refinement settings and supported studies.
24. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-CONTACT-TYPES.htm - Fusion contact types, bonded auto-contacts, detection tolerance, Event Simulation behavior.
25. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-AUTOMATIC-CONTACTS.htm - contact sets editable not deletable; self-contact manual (snippet only).
26. https://www.simscale.com/docs/simulation-setup/contacts/ and https://www.simscale.com/forum/t/automatic-contact-detection/73288 - SimScale auto contact detection, bonded default, tolerance, imprinting; entity sets (snippet only; forum).
27. https://forum.onshape.com/discussion/28627/please-explain-externally-disambiguated-transient-robust-tracked-unstable-ids-etc - Onshape transient IDs, tracking queries, qCreatedBy (forum, snippet only).
28. https://github.com/wildmeshing/fTetWild - MPL-2.0, GMP/MPIR dependency, Windows tested, input formats, memory note, epsr-tags.
29. https://arxiv.org/abs/1908.03581 - fTetWild paper, 98.7% of inputs in < 2 min (snippet only). 29b. https://arxiv.org/pdf/2109.14434 - third-party comparison: average 38 s fTetWild, 137 s TetWild, 19 s CGAL, 2 s TetGen on 4,540 models (snippet only).
30. https://wias-berlin.de/software/tetgen/ and https://wias-berlin.de/software/tetgen/FAQ-license.jsp - TetGen 1.6 AGPLv3, commercial license on request (license details snippet only).
31. https://github.com/MmgTools/mmg - MMG LGPL, remeshing and adaptation scope.
32. https://www.cgal.org/license.html - CGAL GPL/LGPL split, GeometryFactory commercial licenses.
33. https://www.gnu.org/licenses/gpl-faq.en.html - aggregate vs combined program; pipes/sockets/command line vs shared address space; shared memory is like dynamic linking.
34. https://dev.opencascade.org/doc/occt-8.0.0/refman/html/class_b_rep_algo_a_p_i___defeaturing.html and https://dev.opencascade.org/content/3d-model-defeaturing - OCCT defeaturing API and limitations (snippet only).
35. https://docs.mfem.org/4.9/estimators_8hpp_source.html - MFEM ZZ and Kelly estimators (snippet only).
36. https://pypi.org/project/meshio/ - meshio 5.3.5 (31 Jan 2024), MIT, format list.
37. https://docs.vtk.org/en/latest/vtk_file_formats/vtkhdf_file_format/vtkhdf_specifications.html and https://www.kitware.com/vtkhdf-file-format-2025-status-update/ - VTKHDF time steps, static-mesh caching, writer in VTK 9.4 (snippet only).
38. https://www.digitalengineering247.com/article/coreform-cubit-2026.6-released and https://cubit.sandia.gov/capabilities/ - Coreform Cubit 2026.6, MeshGems inside, midsurface operator in Sandia Cubit (snippet only).
39. https://arxiv.org/pdf/1508.00191 - ZZ estimators can over-refine for non-smooth problems (snippet only).
