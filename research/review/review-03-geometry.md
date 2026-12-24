# Review 03: geometry kernel, STEP import, healing, face selection, test geometry (layer 5)

Reviewer: review-03 (Claude), 2026-12-19. Brief: research/briefs/review-common.md. The owner's decisions (research/synthesis/owner-decisions.md) override everything here. Labels: (E) = estimate or inference, (U) = unverified or seen only in a search snippet. Numbers in [brackets] are the sources in section 6. PyPI, GitHub, conda-forge and crates.io data were queried on 2026-12-19 through their JSON APIs. Nothing was installed.

## 1. TL;DR

- **Keep OpenCascade (OCCT 8.0.x).** It is still the only open kernel with full B-rep, STEP AP203/AP214 plus part of AP242, XCAF names and colors, ShapeFix healing, Boolean argument checks and defeaturing [2][5][6]. Every challenger either sits on OCCT itself (pythonocc, OCP, nanocct, FreeCAD, Gmsh, Netgen) or cannot read STEP B-rep at all (Manifold, CGAL, Fornjot, and Truck in practice). OCCT is alive: 8.0.0 shipped 2026-05-07 and 8.0.2 on 2026-11-22, with STEP and PMI fixes [1].
- **Keep cadquery-ocp-novtk 8.0.1.1.0 as the engine binding, and keep build123d 0.14.0 for test parts. Two changes:** engine runtime code imports only `OCP`, never build123d; and test-part scripts must stay free of deprecation warnings so they move to build123d 0.15/1.0 unchanged. nanocct is promising but about 12 weeks old. On 2026-12-14 it changed the Python signatures of 324 members, and it moved to the build123d organisation on 2026-12-11 [11]. Do not add CadQuery: 2.8.0 pins `cadquery-ocp<8.0`, which clashes with build123d 0.14 on the `OCP` module [12]. Do not add pythonocc-core: on Windows it ships only through conda-forge, and it is LGPL-3 [13].
- **Correction that matters most for this layer:** SolidCraft's STEP can carry face names. Its `file.export_step` writes named-selection and persistent face names on each `ADVANCED_FACE`, AP242 semantic PMI, body names and mm units [25][26][27]. OCCT reads face names only if `ReadSubshapeNames` is turned on; it is off by default [3]. Face selection should therefore use names first, with geometric rules as the independent cross-check and the fallback. **The owner decides** (owner-decisions need 6 says "STEP drops face names").
- **The gate must read raw first.** The OCCT STEP translator runs ShapeFix during transfer by default [2]. A "report every healing" gate therefore has to turn that off with `SetShapeProcessFlags`, check the raw shape, and then heal explicitly with history [4]. Hand the mesher the gated shape as an OCCT `.brep` plus a JSON face map, not the STEP. opus-11's claim that "SolidCraft writes OCCT .brep" is wrong: SolidCraft's shipped kernel is its own (solidcore) [28].
- **Test geometry:** a parametric build123d library made of NAFEMS LE1, LE10 and LE11, Fusion's own Accuracy Verification Examples, closed-form cases (cantilever, Kirsch plate, Lame cylinder, Euler column) and deliberately broken STEP fixtures for the gate. Every part is exported to STEP with face names and goes through the same import path as SolidCraft files.

## 2. Verdict table

| Component | Verdict | License | Best-in-class evidence | Customizability | Windows | Last release | Pin |
|---|---|---|---|---|---|---|---|
| Geometry kernel | Keep OCCT 8.0.x | LGPL-2.1 + OCCT exception 1.0 | The only open B-rep kernel with STEP/XCAF, ShapeFix, BOP checks and defeaturing; used under FreeCAD, Gmsh, Netgen, CadQuery and build123d, and as SolidCraft's experimental second backend [1][2][28] | Full C++ source; the whole API is reachable from Python | Native; vc14 builds on GitHub | V8_0_2, 2026-11-22 [1] | 8.0.1 (inside OCP); 8.0.2 when the binding has it |
| Python binding (engine) | Keep cadquery-ocp-novtk (not cadquery-ocp, which pulls in VTK 9.6.2) | Apache-2.0 wrapper | Full pybind11 coverage since 2019; the base of CadQuery and build123d <= 0.14 [7][8] | Auto-generated, near the C++ API | win_amd64 cp311-cp314 | 8.0.1.1.0, 2026-10-05 (GitHub 8.0.1.2, 2026-12-16, not yet on PyPI) [7][8] | ==8.0.1.1.0 |
| Modeling library (test parts) | Keep build123d 0.14.0, used deprecation-free; trial 0.15 in about 6 weeks (E) | Apache-2.0 | Most active Python CAD DSL; 0.15.0 is "planned as the last release before v1.0.0" [10] | Selectors, builders, direct `.wrapped` access | Pure Python | 0.14.0, 2026-12-04; 0.15.0, 2026-12-18 [9] | ==0.14.0 |
| STEP reader | Use STEPCAFControl_Reader (XCAF), not STEPControl_Reader | LGPL (OCCT) | Reads names, colors, layers, units, GD&T [2][3] | Parameters in DESTEP_Parameters [3] | Native | with OCCT | `ReadSubshapeNames=true`, shape processing off on the raw pass |
| Validity gate | Keep BRepCheck; add BRepAlgoAPI_Check and ShapeAnalysis | LGPL (OCCT) | Self-interference and small-edge checks via BOPAlgo [5] | Per-subshape status lists | Native | with OCCT | n/a |
| Healing | Keep ShapeFix; add a history-based report (ShapeBuild_ReShape) | LGPL (OCCT) | De-facto open healer, with many fixes in 8.0.0-8.0.2 [1] | Every fix can be switched on or off individually | Native | with OCCT | n/a |
| Defeaturing (quick mode) | Add BRepAlgoAPI_Defeaturing plus our own feature recognizer. **The owner decides** whether quick mode may defeature at all | LGPL (OCCT) | The only open B-rep defeaturer with history [6] | We choose the faces | Native | with OCCT | n/a |
| Mesher hand-off | Replace "Gmsh reads STEP" with healed `.brep` + JSON face map -> `gmsh.model.occ.importShapes` | n/a | Gmsh meshes exactly the gated shape | n/a | Yes | n/a | Gmsh 5.0.0 (bundles OCC 8.0.1 [21]) |
| Test-geometry library | Add (NAFEMS + Fusion AVE + closed-form + broken fixtures) | Our code | Same benchmarks Fusion publishes for itself [31][32] | Fully parametric | Yes | n/a | n/a |
| CadQuery, pythonocc-core, pyOCCT, nanocct, FreeCAD Part, Truck, Fornjot, Manifold, CGAL | Reject or watch (section 3) | various | n/a | n/a | n/a | n/a | n/a |

## 3. Per component: challengers and why they win or lose

### 3.1 Kernel (question 1): is OCCT still best in class?

Yes, for STEP import, healing and queries among open kernels.
- **OCCT 8.0.2:**
  - STEP coverage: the translator handles AP214 CC2, AP203 and "some parts of AP242"; GD&T is read through XDE (`STEPCAFControl_Reader`) [2].
  - Recent fixes: 8.0.0 made STEP read and write safe with one reader per thread, and fixed concurrent-reader crashes. 8.0.1 fixed ShapeFix crashes (missing pcurves, periodic conical faces) and made BRepCheck about 8x faster on faces with many holes. 8.0.2 fixed STEP logical fields, malformed references, units, B-spline validation and GD&T references [1].
  - Weak spots: AP242 is only partly supported; STEP transfer is single-threaded (E); healing heuristics can move geometry, which is why the gate reads raw (section 3.3).
  - OCCT3D sells "Shape Healing & Validation" and feature-recognition add-ons; they are not open and not needed (seen in the refman site navigation [5]).
- **SolidCraft's own kernel (solidcore, Rust, MIT OR Apache-2.0).** It is the only kernel SolidCraft ships; OCCT 8.0.1 is an experimental backend that passes 179 of 185 corpus designs, against solidcore's 182 [28]. It is not a Python library we can embed, but it is a useful second opinion. Ask SolidCraft to validate before export ("Verify Export", its oracle suite round-trips every part through STEP [30]); our engine then re-checks independently in OCCT. Two kernels agreeing is a stronger gate than one (E).
- **Truck (Rust, Apache-2.0).** The repository is active (pushed 2026-12-14), but the last `truck-stepio` crate is 0.3.0 from 2024-09-20 [16]. It has no healing and no validity analyzer, and STEP reading of third-party files is limited (U). It loses.
- **Fornjot.** The repository is archived; its description reads "No longer in development". Last release 0.49.0, 2024-03-21 [17]. Out.
- **Manifold 4.0.0** (Apache-2.0, 2026-12-09, Windows wheels). It does robust mesh Booleans, not B-rep: no STEP, no surfaces, no face identity [18]. It loses as a kernel. Possible later use: a voxel or preview tier (opus-11 already parked that).
- **CGAL 6.1.4 / 6.2.1** (GPL/LGPL split; 6.3-beta1 2026-12-01) [19]. It has no B-rep or STEP. Its polygon-mesh self-intersection checks duplicate what Gmsh's mesh checks already cover. The private-use rule makes GPL acceptable, but CGAL has no role in this layer.
- **FreeCAD 26.3 Part module** (LGPL-2.1, 2026-12-03) [20]. It is OCCT underneath, with `Shape.check(True)` (a BOP check), `fix()`, and Defeaturing, a front end to BRepAlgoAPI_Defeaturing (U). To use it as a library you need FreeCAD's own bundled Python and roughly 1 GB of install (E); it is not a pip wheel. It loses as a dependency, but is worth using as an external oracle the way SolidCraft does [30].
- **Gmsh's built-in OCC import vs direct OCCT.** Gmsh 5.0 official builds bundle OCC 8.0.1, report "better import of STEP names and colors, and improved OpenCASCADE shape healing", and changed `occ/healShapes` arguments [21]. But Gmsh heals without a per-fix report or history, and whether it maps STEP face names to physical groups is (U). Verdict: OCCT in our geometry worker owns import, gate and healing. Gmsh imports the gated `.brep` (same OCC major version) and we match its surface tags to our face map by signature (centroid, area, type). Gmsh's own STEP import is kept only as a smoke-test cross-check.

### 3.2 Python binding (question 2): most mature and customizable on Windows

| Binding | Status 2026-12-19 | Wins / loses |
|---|---|---|
| OCP (`cadquery-ocp-novtk`) | 8.0.1.1.0 on PyPI, win cp311-314, 46 MB; GitHub tag 8.0.1.2 (2026-12-16) adds BRepGraph [7][8] | **Wins today.** Longest-running full binding on pip, used by both CadQuery and build123d 0.14. Its only gap: it is on OCCT 8.0.1, so it lacks the 8.0.2 STEP fixes |
| nanocct | 8.0.2.2, 2026-12-14, cp312-abi3 win wheel, 52 MB; first commit 2026-09-28; 9 stars; transferred to build123d on 2026-12-11 [11] | **Watch.** Strong design: OCCT 8.0.2, nanobind stable ABI (one wheel for Python 3.12+), zero-copy numpy views, names exactly as in the OCCT reference manual. But 8.0.2.2 changed 324 members' Python signatures (R-INOUT), a null handle can crash the interpreter (no null checks, by its rule R-NULL), and its coverage doc lists only FoundationClasses and ModelingData (DataExchange and XCAF completeness is U) [11] |
| pythonocc-core | 8.0.1.2 (GitHub 2026-10-14; conda-forge win-64 2026-11-23), LGPL-3.0; PyPI holds only a stale 0.16 [13] | Loses: conda-only on Windows conflicts with the uv/PyPI recipe (opus-13). Mature (SWIG, many examples) and fine to read for patterns |
| pyOCCT (trelau) | last push 2021, OCCT 7.5 [14] | Dead |
| Official OCCT Python | none released. OCCT staff wrote on 2025-08-15 that they plan "our own python wrapper" synced to master [15] | Not available |
| CadQuery 2.8.0 | 2026-06-21; requires `cadquery-ocp<8.0,>=7.9.3.1` [12] | Loses here: it stays on OCCT 7.9, and both packages provide the `OCP` module, so CadQuery and build123d 0.14 cannot share an environment. Its selector language is no better than build123d's for our use |

**Recommendation:** pin OCP 8.0.1.1.0 (novtk). Put every OCCT call behind one in-house module, `fea.geom.occ`, so a later binding swap (to nanocct or official bindings) touches one file tree. Revisit when build123d 1.0 ships and nanocct has gone about 6 weeks without signature changes (E). Moving only for OCCT 8.0.2's STEP fixes is not worth the churn on day 1, since SolidCraft writes clean AP242 (E). If a real SolidCraft file hits an 8.0.1 reader bug, the escape hatch is nanocct in a separate worker process.

### 3.3 Validity gate and healing report (question 3)

The checks and thresholds below are suggestions for the owner to review. The agreed principle stays: broken model, no simulation.

**Read pipeline (all open OCCT API):**
1. **File level.**
   - Read `FILE_SCHEMA` (AP203, AP214 or AP242), length unit and uncertainty from the representation context [2].
   - Collect the transfer check messages, and fail on any transfer "fail".
   - Read with `STEPCAFControl_Reader`, with `ReadName`, `ReadSubshapeNames=true`, `ReadColor`, `ReadProps` and `ReadMetadata` [3].
   - Set `SetShapeProcessFlags` to no operations for the raw pass [4], because by default the reader runs `read.step.sequence=FromSTEP`, a ShapeFix pass [2]. Keep a second read with default processing only as a cross-check.
2. **Units and size.** File unit, bounding box, volume (BRepGProp) and body count, compared with the sidecar. A 1000x or 25.4x ratio from the expected value means a unit error and a fail.
3. **Topology and geometry validity.**
   - `BRepCheck_Analyzer`, collecting the status list of every failing sub-shape.
   - `BRepAlgoAPI_Check` with small-edge and self-interference tests on (its defaults) [5].
4. **Closure and manifoldness.**
   - Free edges via `ShapeAnalysis_FreeBounds`.
   - Edges with more than two faces, from the edge-to-face ancestor map.
   - Each solid closed and outward (positive volume, classifier at infinity).
5. **Tolerances.** `ShapeAnalysis_ShapeTolerance` maximum and mean, against the file uncertainty and the model size. SolidCraft writes 2e-5 mm uncertainty [27], and solidcore records 2e-5 to 8e-5 mm [28]. Suggested rule (E): warn when the maximum is above 1e-3 mm or 1e-5 x the bounding-box diagonal; fail when it is above 1% of the shortest edge.
6. **Small features.**
   - Edges shorter than a size-relative threshold.
   - `ShapeAnalysis_CheckSmallFace` (spot and strip faces) and very thin faces.
   - Report them with location; they matter to the mesher even on a valid solid.

**Healing:** run only when step 3 or 4 fails, or on the owner's request.
- Tools: `ShapeFix_Shape`, with `ShapeFix_Wireframe` for small edges and `BRepBuilderAPI_Sewing` for open shells, all under one `ShapeBuild_ReShape` context so every replaced or removed sub-shape is recorded. `ShapeExtend_MsgRegistrator` attaches per-shape messages (Python exposure U).
- The report in plain words:
  - what was fixed, and the counts per fix type;
  - which faces were affected, by name when names exist;
  - maximum tolerance before and after;
  - volume and area change;
  - a sampled maximum distance between the original and healed faces (`BRepExtrema_DistShapeShape` on sampled points) (E).
- Following the owner's rule, any geometric change beyond the file tolerance becomes an assumption that needs the owner's OK and goes on the confidence card. After healing, re-run steps 3 to 6; a second failure blocks the study.

**Defeaturing for quick mode.**
- `BRepAlgoAPI_Defeaturing` removes the faces we pass in. It accepts a solid, compsolid or compound of solids, and records history [6]. It can fail (opus-08), so check `HasErrors` and `HasWarnings`, then re-gate the result.
- Recognizer (ours, E):
  - holes: cylindrical faces forming a closed inner loop, with radius under r;
  - fillets: cylinder, torus or B-spline faces whose long boundary edges are tangent (G1) to both neighbours, with radius under r;
  - chamfers: narrow planar faces between two non-tangent faces.
- Rules:
  - Never remove a face used by a load, support or result probe.
  - Never defeature in accurate mode.
  - Report volume change and removed features as assumptions.
- Two alternatives to weigh: (a) ask SolidCraft to export a "simplified" variant with the features suppressed in its timeline, which is exact and history-aware, since it already exports one STEP per variant (E); (b) for sliver faces, use Gmsh compound surfaces (virtual topology) so the mesh ignores tiny faces without changing the solid (U for the Gmsh 5 API details). **The owner decides** whether quick mode may change geometry at all; owner-decisions makes accuracy trade-offs theirs.

### 3.4 Parametric test geometry and benchmarks (question 4)

- **Tool:** build123d 0.14.0 scripts in a `fea_testparts` package, one function per family taking keyword parameters, with every boundary face named at creation.
- **Export:** write STEP with face names through OCP XCAF directly (sub-shape label plus `TDataStd_Name`, then `STEPCAFControl_Writer`). This is the same `ADVANCED_FACE` naming SolidCraft uses [25], so test files exercise the real import path. Whether build123d's own `export_step` writes face-level names is (U). Also emit the sidecar JSON with parameters, units and expected analytic values.
- **Benchmarks** (each targets a study type in the owner's build order):
  - **NAFEMS LE1** (elliptic membrane). Inner ellipse 2 x 1 m, outer 3.25 x 2.75 m, 10 MPa outward pressure, E 210 GPa, nu 0.3; target sigma_yy at D = 92.7 MPa. Fusion's own solid-TET10 version (100 mm thick) gets 92.83 MPa (+0.14%) [31][34].
  - **NAFEMS LE10** (thick plate). Same ellipses, 0.6 m thick, quarter model, 1 MPa pressure on top; target sigma_yy at D (2, 0, 0.6) m = -5.38 MPa [33]. Analytic quarter volume = pi/4 x (3.25 x 2.75 - 2 x 1) x 0.6 = 3.269 m^3: a free volume check for the gate.
  - **NAFEMS LE11** (cylinder, taper and sphere under temperature load, for thermal stress). Target sigma_zz at A = -105 MPa; alpha 2.3e-4 per degree C [35].
  - **Fusion Accuracy Verification Examples.** Autodesk publishes AVEs for static stress, modal, buckling and the other types, mostly NAFEMS-derived (for example Structural buckling 01, a square column) [32][36]. Rebuilding that list gives a like-for-like comparison with the tool the owner is replacing.
  - **Closed-form parts:**
    - cantilever (static deflection and modal frequencies);
    - plate with a central hole (Kirsch, Kt about 3);
    - thick cylinder under pressure (Lame);
    - Euler column (buckling);
    - bar with a temperature gradient (thermal).
  - **Owner-style parts:** a filleted L-bracket with a thickness parameter, a thin-wall enclosure and a ribbed part. These match opus-11's M1-M10 experiments.
- **Broken fixtures for the gate** (generated by mutating good parts): a missing face (open shell), self-intersecting sweep, sliver face, 1e-4 mm edge, inflated tolerances, a file in metres, two touching solids. Expected gate codes are stored with each fixture.
- **Real-world STEP:** a few SolidCraft and Fusion exports (owner-decisions need 6), plus SolidCraft's own MIT/Apache STEP fixtures, which cover odd seams, cones and splines (per-file attribution to check, U).

### 3.5 What SolidCraft's STEP should carry (question 5)

Verified from SolidCraft v0.68.0 (2026-12-19, MIT OR Apache-2.0) [24]:
- It writes AP242 (`AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF`), mm, uncertainty 2e-5 mm, and the body name on `MANIFOLD_SOLID_BREP` [27].
- `file.export_step` takes `named_selections`, `face_names` and `persistent_face_names`. Persistent names follow feature history; for history-less or imported bodies they fall back to geometry-derived or index names, which SolidCraft itself warns can move after an edit [25].
- `pmi: true` writes AP242 semantic GD&T and lists anything not written [26].
- Face names require a flat export (no assembly structure) [25].

Proposed agreement (suggestions; the owner and the SolidCraft agent decide):
1. AP242, mm, flat export with `bodies` listed, one STEP per variant.
2. `persistent_face_names: true`, plus named selections for every face the study uses (for example `fixed_holes`, `load_top`). A name is a hint we verify, never blind truth: the engine re-runs the geometric rule and blocks on disagreement.
3. A body name per solid (already written).
4. In the sidecar, until STEP carries them: material, the parameter values, per named face its type, centroid, normal, area and radius/axis (already in owner-decisions), plus the SolidCraft version, a design hash and whether each face's name is history-based or geometry-derived.
5. PMI is optional. It is not needed for FEA, but datums could seed BC proposals later (E).
6. Run SolidCraft's export verification before handing over the file.

## 4. Errata in the earlier work

| File | Claim | Correction | Source |
|---|---|---|---|
| opus-08 s1, s2.5, s10 [7] | build123d 0.15.0 runs on OCP / cadquery-ocp | 0.15.0 requires `nanocct>=8.0.2.1,<8.1`; 0.14.0 is the last OCP release (`cadquery-ocp-novtk>=8.0,<8.1`) | [9][10] |
| opus-08 s1, s2; synthesis s7, s13 item 4, s14 item 3 | Fusion add-in plus sidecar is the default variant source | Superseded by need 6: SolidCraft STEP is the source, the Fusion add-in is optional later, and Claude-built test parts are used for testing | owner-decisions |
| opus-08 s2.2, s9.3; synthesis s7 | STEP drops body names; selections must never be names | Fusion's behaviour only. SolidCraft writes body names and can write persistent face names; OCCT reads them with `ReadSubshapeNames=true` (default false) | [3][25][27] |
| opus-08 s3.4; synthesis s7; opus-13 pitfall 11 | Netgen may bundle an older OCCT 7.8.x (U) | Verified: netgen-mesher 6.2.2608 requires `netgen-occt==7.8.1`; Dec 2026 dev builds require 8.0.1.2 | [23] |
| opus-08 s3.1 | Truck is immature; Fornjot not mentioned | Truck's last STEP crate release was 2024-09; Fornjot is archived ("No longer in development") | [16][17] |
| opus-08 s1, s3.1 | LGPL duties framed around shipping a closed app | Need 5a: private, never distributed. LGPL duties are moot; keep the notices file anyway | owner-decisions |
| opus-11 s2 A2, s3.1 | "SolidCraft already writes OCCT geometry"; SolidCraft writes an OCCT `.brep` | SolidCraft ships only its own solidcore kernel (OCCT is an unshipped experiment) and lists no `.brep` export. Our geometry worker writes the healed `.brep` for Gmsh | [24][28][29] |
| opus-11 s3.1 | Concurrent STEP readers race (U) | OCCT 8.0.0: safe with one reader per thread; concurrent-reader crashes fixed | [1] |
| opus-11 M4 | ".brep keeps face tags" | `.brep` carries no names; names travel in our JSON face map, matched by signature after Gmsh import | [2] (E) |
| opus-13 S10 | Smoke test with `STEPControl_Reader` | Use `STEPCAFControl_Reader` (names, colors, units) with sub-shape names on and shape processing off for the raw pass | [2][3][4] |
| opus-13 s2 | "Only cadquery-ocp caps at Python <3.15" | build123d 0.14.0 also requires `<3.15,>=3.11`. Harmless at 3.12 | [9] |
| opus-13 s2 / open question 9 | nanocct status | Repository moved to build123d 2026-12-11; 8.0.2.2 changed 324 signatures; coverage doc lists only FoundationClasses and ModelingData | [11] |
| opus-13 s1 | (missing) | CadQuery 2.8.0 pins OCP < 8.0, so it can never share an environment with build123d 0.14 | [12] |
| synthesis s3.1 C4; s10 | C4 = `cadquery-ocp 8.0.1.1.0` | Use `cadquery-ocp-novtk` (cadquery-ocp drags in VTK 9.6.2) | [7] |
| synthesis s7 | "build123d 0.15.0 is the second geometry source" | Pin 0.14.0; test geometry is now the primary test source (need 6) | [9], owner-decisions |
| opus-08 s3.2; synthesis s7, s10 | Gmsh is "GPL v2+" | Gmsh 5.0.0 PyPI metadata says AGPLv3+ (opus-13 found this). Private use makes it moot; flagged for layer 6 | [22] |
| fable-05 s3.3, s6 | `geometry: fusion://...`, `{faces: {tag: "LOAD"}}` from a Fusion attribute; ground on "a Fusion origin plane"; material "via Fusion API" | Geometry is a STEP path plus hash; tags come from SolidCraft STEP face names or the sidecar; materials from the sidecar | owner-decisions, [25] |
| synthesis s7 face-selection paragraph | "Selections are geometric queries, never IDs" | Keep queries as the contract, but use SolidCraft persistent names as the first key, and cross-check them (section 3.5) | [25] |

## 5. What the build needs on day 1 from this layer

**Install.** opus-13's engine lock already pins `cadquery-ocp-novtk==8.0.1.1.0` and `build123d==0.14.0`. Two changes:
1. Move build123d to the `dev` dependency group, and lint that runtime code under `fea/` never imports build123d.
2. Add nothing else: OCCT ships inside the OCP wheel.

**Code skeleton (about 1 day, E):** `fea/geom/occ.py`, the only module that imports `OCP`.
- `read_step(path, raw=True)` returns the shape, the face table and the transfer messages.
- The face table holds, per face: index, name, type, centroid, normal, area and radius/axis.
- `gate(shape)` returns structured codes plus a plain-text summary.
- `heal(shape)` returns the healed shape and a report.
- `write_brep()` and `face_map.json` feed the mesher.

**Smoke tests (add to opus-13's table):**

| # | Test | Pass |
|---|---|---|
| G1 | `uv run python -c "from OCP.STEPCAFControl import STEPCAFControl_Reader; from OCP.BRepAlgoAPI import BRepAlgoAPI_Check, BRepAlgoAPI_Defeaturing; from OCP.ShapeFix import ShapeFix_Shape; from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds; print('ok')"` | prints ok |
| G2 | Build the LE10 quarter plate and the filleted bracket in build123d; write STEP with face names; read raw with sub-shape names on | Gate passes; LE10 volume 3.269e9 mm^3 within 1e-6 relative; every named face comes back by name |
| G3 | Broken fixtures (open shell, self-intersection, tiny edge, metres file, inflated tolerance) | Each fails with its expected code; none reaches the mesher |
| G4 | Default-processing read vs raw read of the same fixture | Differences appear in the healing report, not silently |
| G5 | Healed `.brep` -> mesher worker `gmsh.model.occ.importShapes` | Surface count = face count; 100% signature match; names re-attached to physical groups |
| G6 | One real SolidCraft STEP (bracket, `persistent_face_names: true`), when the owner exports it | Names read; the "mounting holes" and "top face" rules agree with the names; one changed thickness keeps the names |

## 6. Sources

1. https://github.com/Open-Cascade-SAS/OCCT/releases (via api.github.com): V8_0_0 2026-05-07, V8.0.1 2026-07-30, V8_0_2 2026-11-22; release notes (STEP concurrency, ShapeFix, BRepCheck speed-up, STEP/PMI fixes).
2. https://occt3d.com/dev/doc/overview/html/occt_user_guides__step.html: OCCT 8.0.2 STEP guide: AP214 CC2, AP203, parts of AP242; GD&T via XDE; automatic shape processing (`read.step.resource.name`, `read.step.sequence=FromSTEP`); units from shape_representation.
3. https://occt3d.com/dev/doc/refman/html/class_d_e_s_t_e_p___parameters.html: `ReadName=true`, `ReadSubshapeNames=false`, `ReadProps`, `ReadMetadata`, `ReadPrecisionMode=File` (8.0.2).
4. https://occt3d.com/dev/doc/refman/html/class_x_s_control___reader.html: `SetShapeProcessFlags`, `SetShapeFixParameters` (8.0.2).
5. https://occt3d.com/dev/doc/refman/html/class_b_rep_algo_a_p_i___check.html: small-edge and self-interference checks (bTestSE, bTestSI default true), BOPAlgo_CheckResult; site navigation lists commercial add-ons.
6. https://occt3d.com/dev/doc/refman/html/class_b_rep_algo_a_p_i___defeaturing.html: removes holes, protrusions, gaps, chamfers, fillets; solid, compsolid or compound input; history.
7. https://pypi.org/pypi/cadquery-ocp-novtk/json and https://pypi.org/pypi/cadquery-ocp/json: 8.0.1.1.0 (2026-10-05), win cp311-314, Python <3.15; cadquery-ocp depends on vtk 9.6.2.
8. https://github.com/CadQuery/OCP/releases: OCP 8.0.1.2 (2026-12-16), "adding BRepGraph".
9. https://pypi.org/pypi/build123d/json, .../0.14.0/json, .../0.13.0/json: dependencies and Python ranges per version.
10. https://github.com/build123d/build123d/releases: v0.15.0 (2026-12-18) notes: nanocct, last release before 1.0, breaking changes; v0.14.0 (2026-12-04) notes.
11. https://pypi.org/pypi/nanocct/json; https://github.com/build123d/nanocct (Readme.md, docs/Coverage.md, docs/BREAKING-CHANGES-8.0.2.2.md; repository created 2026-09-28).
12. https://pypi.org/pypi/cadquery/json; https://github.com/CadQuery/cadquery/releases: 2.8.0 (2026-06-21) requires cadquery-ocp <8.0.
13. https://github.com/tpaviot/pythonocc-core/releases; https://api.anaconda.org/package/conda-forge/pythonocc-core (8.0.1.2 win-64, LGPL-3.0-or-later); https://pypi.org/pypi/pythonocc-core/json (0.16 only).
14. https://github.com/trelau/pyOCCT: last push 2021-11, OCCT 7.5.3.
15. https://occt3d.com/dev/content/open-cascade-technology-800-release-candidate-2/index.html: comment of 2025-08-15 on planned own Python wrapper.
16. https://github.com/ricosjp/truck; https://crates.io/api/v1/crates/truck-stepio: 0.3.0, 2024-09-20.
17. https://github.com/hannobraun/fornjot: archived, "No longer in development", v0.49.0 2024-03-21.
18. https://github.com/elalish/manifold; https://pypi.org/pypi/manifold3d/json: v4.0.0 2026-12-09, Apache-2.0.
19. https://github.com/CGAL/cgal/releases; https://www.cgal.org/license.html: 6.1.4 (2026-12-08), 6.2.1, 6.3-beta1.
20. https://github.com/FreeCAD/FreeCAD/releases: FreeCAD 26.3, 2026-12-03, LGPL-2.1.
21. https://gmsh.info/CHANGELOG.txt: 5.0.0 (2026-12-18): official builds use OCC 8.0.1; better STEP names and colors; improved healing; `occ/healShapes` signature change.
22. https://pypi.org/pypi/gmsh/json: 5.0.0 license metadata "AGPLv3+".
23. https://pypi.org/pypi/netgen-mesher/json: 6.2.2608 requires netgen-occt==7.8.1; 6.2.2608.post143.dev0 requires 8.0.1.2.
24. https://github.com/tangency-labs/solidcraft (README; release v0.68.0 2026-12-19; MIT OR Apache-2.0; STEP, IGES, 3MF, STL, OBJ, glTF, OpenUSD I/O).
25. https://github.com/tangency-labs/solidcraft/blob/main/docs/formats/step-face-names.md: named selections, `face_names`, `persistent_face_names`, flat export.
26. https://github.com/tangency-labs/solidcraft/blob/main/docs/formats/step-pmi.md: AP242 semantic PMI written and read.
27. https://github.com/tangency-labs/solidcraft/blob/main/docs/formats/samples/pmi-block.step: AP242 schema, mm, uncertainty 2e-5, `MANIFOLD_SOLID_BREP('Block')`.
28. https://github.com/tangency-labs/solidcraft/blob/main/docs/kernel-support.md: solidcore is the only shipped kernel; OCCT 8.0.1 experiment (179 of 185); bodies cross as STEP; tolerances.
29. https://github.com/tangency-labs/solidcraft/blob/main/docs/native-brep.md: SMLib-form native B-rep, not a STEP replacement.
30. https://github.com/tangency-labs/solidcraft/blob/main/docs/oracle.md: 90/90 oracle cases; every part exported to STEP, validated and read back; FreeCAD as external oracle.
31. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/GUID-D258911F-A85E-44C3-A510-74585BA992A2.htm: Fusion LE1, 92.83 vs 92.7 MPa.
32. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/GUID-C75BE7CE-E4EE-4CAA-8697-095DA51459FB.htm: Fusion Accuracy Verification Examples (search snippet).
33. https://www.seamplex.com/fino/cases/012-nafems-le10: LE10 geometry, BCs, -5.38 MPa at D.
34. https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-le1.htm: LE1 (search snippet; the MIT mirror returned 410).
35. https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-le11.htm: LE11, -105 MPa sigma_zz at A, alpha 2.3e-4 (search snippet).
36. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/GUID-B3839814-8098-42E5-90C4-C139252107EE.htm: Structural buckling 01, square column (search snippet).
