# Synthesis: a local, MCP-first, GPU-accelerated FEA app

Synthesis and cross-review lead, 2026-12-18. Inputs: the shared brief and 11 reports, cited by file stem (e.g. [opus-07]). "(E)" marks an estimate, "(U)" an unverified claim; report labels are carried through and no estimate is upgraded to fact. Nine targeted web checks on 2026-12-18 settled architecture-relevant contradictions; they are cited as [web check].

## 1. Thesis

Build a local-first Windows desktop app around one persistent Python simulation engine that is the single source of truth for both a thin Tauri/three.js GUI and Claude Code (over loopback MCP); it runs sweeps as server-side studies on an engine-neutral study document, solves with out-of-process CalculiX from day one, promotes an in-house mixed-precision linear core (Warp assembly, cuDSS FP32 factorization with FP64 refinement, CPU FP64 reference) per study type once it matches CalculiX, and attaches a server-computed verification block to every number.

- **The gap is real.** Fusion solves only in the cloud (about 15 s local vs 6 min cloud in a 2022 forum report) at USD 3 per token; nobody ships a local, GPU-first, MCP-native FEA app [fable-02].
- **The hero workflow sits on mature physics.** Linear static, modal and buckling are cheap to verify, and CalculiX covers types 1-7 natively on Windows [opus-06, fable-01].
- **Speed comes from orchestration more than kernels.** CAD regeneration, meshing and verification dominate; the levers are pipelining across 4 CPU and 2 GPU lanes plus caching [opus-10]. A6000 FP64 is 1/64 of FP32, so GPUs pay off only in FP32-plus-refinement or bandwidth-bound roles [opus-07].
- **Trust is computed by the server.** Every published agent study shows agents reporting wrong-but-clean setups as successes; gates and the confidence card are server outputs that Claude only narrates [fable-04, fable-02].
- **One owner of state.** A document-first study keeps GUI and Claude in sync, which open-source GUIs cannot do [codex-04, fable-03].
- **Contained licensing and scope.** GPL tools run only as separate executables [fable-03, opus-08]; nonlinear arrives at v1.0; explicit dynamics and electronics cooling come after 1.0, as all reports agree.

## 2. Key numbers

| # | Number | Meaning | Report(s) | Confidence |
|---|---|---|---|---|
| 1 | RTX A6000 FP64 about 0.6 TFLOPS = 1/64 of 38.7 TFLOPS FP32 (brief's 1/32 is wrong) | GPU FP64 factorization loses to CPU | opus-07, opus-10, opus-06, codex-04; [web check] | High |
| 2 | A6000 768 GB/s; 3990X 102.4 GB/s theoretical, about 55 GB/s measured | GPU wins bandwidth-bound work | opus-07, opus-10 | High |
| 3 | 3990X FP64 peak about 3 TFLOPS, about 5x one A6000 | CPU is the FP64 reference lane | opus-07, opus-10 | Medium (E) |
| 4 | Fusion about 15 s local vs about 6 min cloud | Latency baseline | fable-02 | Medium (2022 forum) |
| 5 | Fusion USD 3/token; static free; modal/thermal/thermal stress 3 tokens; nonlinear/event/buckling 6; extension GBP 1,428/yr | Cost baseline | fable-02 | High |
| 6 | CalculiX 2.24 MultiSolver: 716k equations in 52.6 s (MUMPS), 59.5 s (PARDISO), 6-core Ryzen | Measured CPU anchor | opus-06 | High |
| 7 | ccx + cuDSS plugin: 812k equations 18 s vs 140 s PaStiX (GB10); 2 silent wrong results reported | Promising, needs residual gates | opus-06 | Medium |
| 8 | 987k-row FE matrix: CPU FP64 about 14-28 s, A6000 FP64 50-60 s, A6000 FP32 1.1-1.7 s before refinement | Key spike measurement | opus-07 | Low-medium (E) |
| 9 | 500k DOF TET10 static: 5-20 s warm, 15-45 s cold from a Fusion change | Per-run target | opus-10 | Medium (E) |
| 10 | 10-point sweep: 1-3 min static; 2-5 min with modal/buckling; 3-6 min with 3-mesh check | Hero target | opus-10 | Medium (E) |
| 11 | Gmsh 5.0: 5.2M tets/s on 8 threads; 9.0M second-order tets in 10.1 s; real CAD 2-15 s/variant (E) | Meshing is not the bottleneck | opus-08, opus-10 | High / Medium |
| 12 | Fusion parameter change + recompute + STEP: 1-15 s/variant, serialized, unmeasured | Possibly the dominant cost | opus-08, opus-10 | Low (E/U) |
| 13 | Claude Code MCP output: warn 10,000 tokens, cap 25,000; persist above 50,000 chars; HTTP cap 16 MiB | Summaries under about 2,000 tokens | fable-03, codex-04 | High |
| 14 | Auto-background at 2 min; idle failure 5 min HTTP / 30 min stdio; tasks need protocol 2026-07-28 and Claude Code v2.1.304+ | Return handles fast | fable-03, codex-04; [web check] | High |
| 15 | Single-agent harness 96.4% vs multi-agent 88.2%; repair loop 71.8 -> 96.4%; tutorials 80.9 -> 96.4% | Build tools and docs, not a swarm | fable-02, fable-04 | High (one paper) |
| 16 | GeoFEM-Bench, Claude over MCP: 0.79 overall, 0.97 on completed; 10/54 timeouts with no time budget | Expose estimates and budgets | fable-02, fable-04 | High (one paper) |
| 17 | NAFEMS LE1 (92.7 MPa): Tetra4 39-74% off, Tetra10 about 3% | TET10 only | fable-01 | High |
| 18 | 1M-node TET10 run about 130 MB fp64 fields + 50 MB mesh; 20-run sweep 2.5 GB fp64 / 1.3 GB fp32 | Store float32 | fable-03 | Medium |

## 3. Recommended architecture

### 3.1 Components

| ID | Component | Stack (version, license) | Role |
|---|---|---|---|
| C1 | Shell `fea.exe` | Tauri 2.13.1 (MIT/Apache-2.0), WebView2, NSIS | Window, installer; supervises the engine in a Job Object; no domain state [fable-03] |
| C2 | UI | TypeScript, React, three.js r187 (MIT, U), WebGL2 | Viewport, tree, activity timeline, sweep matrix [opus-09] |
| C3 | Engine daemon | Python 3.12, PyInstaller 6.22.3 onedir; FastMCP 4.2.10 (Apache-2.0) + fastmcp-tasks; SQLite 3.55.0 (public domain); h5py/HDF5 (BSD-3); DuckDB (MIT); SciPy 1.18.1; Optuna 5.1.0 (U); SMT 2.15.1 | One loopback port with `/mcp` and `/api` over one command layer; projects, revisions, job scheduler, gates, study engine, queries, events |
| C4 | Geometry worker | cadquery-ocp 8.0.1.1.0 (Apache-2.0) on OCCT 8.0.x (LGPL-2.1 + exception) | STEP import, selections, thickness, contacts [opus-08] |
| C5 | `fea-mesher` (GPL, source published) | gmsh 5.0.0 (GPL-2+ with exception); 4.15.2 fallback | STEP + size fields in; MSH 4.1 + tag map + quality out |
| C6 | Linear solver worker (one per job, GPU pinned) | Warp 1.20.1 (Apache-2.0); nvmath-python 1.1.0 (Apache-2.0) -> cuDSS 1.0.0 (NVIDIA SDK license, win_amd64 wheel [web check]); CuPy 14.x; MKL PARDISO or MUMPS; AMGCL (MIT) | TET10 assembly, mixed-precision solve, eigen, stress recovery, ZZ [opus-07, fable-03] |
| C7 | `ccx` worker (GPL) | CalculiX 2.24 (GPL-2+), own pinned MSYS2 MultiSolver build gated by its deck suite | Oracle; default until parity; types 6-7 [opus-06] |
| C8 | Headless renderer | Playwright + headless Chromium (same bundle); PyVista 0.48 fallback | `render_view` with no window [opus-09] |
| C9 | Fusion bridge | Add-in command `fea_export(params)` | Set params, recompute, STEP + sidecar, restore [opus-08, codex-04] |
| C10 | Claude Code side | `.mcp.json` (HTTP + bearer), CLAUDE.md, skills, hooks, optional stdio shim | Agent surface [fable-04] |

### 3.2 Data flow (arrows)

1. Human <-> UI: view, select, approve, edit.
2. UI <-> Engine `/api`: same commands as MCP; sequence-numbered WebSocket events with replay [codex-04]; raw float32 field buffers over HTTP [opus-09].
3. Claude Code -> Engine `/mcp`: Streamable HTTP on 127.0.0.1 with bearer token and Host/Origin checks; tools, task handles, `fea://` resources, PNGs.
4. Engine -> Fusion bridge: `fea_export` through a capacity-1 pool [opus-10].
5. Engine -> geometry worker: topology, resolved selections with signatures, thickness map, contact candidates.
6. Engine -> `fea-mesher` (GPL boundary): files + JSON over stdin/stdout, no shared memory.
7. Engine -> solver worker: mesh + immutable study revision in; fields, summary, precision path, FP64 residual out.
8. Engine -> ccx worker (GPL boundary): `.inp` in; `.frd` parsed by our code into the same schema.
9. Engine gates: results -> verification block -> summary; ineligible runs never ranked.
10. Engine -> renderer: in-app offscreen if a window is open, else C8; PNG + JSON (camera, legend, extrema).
11. Engine -> storage: catalog, artifacts, Parquet tables, ledger.
12. PreToolUse hook -> Engine: estimate endpoint; denies over-budget `run_sweep` until a human approves [fable-04].

### 3.3 Shared state

One engine owns everything; GUI and Claude send identical commands, Claude can work with the window closed, and the human sees agent changes live [codex-04, opus-09]. Studies are immutable revisions; mutations carry `expected_revision` and `idempotency_key`, and stale writes get a conflict listing changed fields [codex-04]. Every mutation is an event `{actor, tool, args, diff, timestamp, cost_estimate, status}` that feeds the timeline, undo and ledger. `get_ui_state` shows Claude the human's view and selection. The 2026-07-28 protocol is stateless, so state lives in server-minted `project_id`, `study_rev`, `run_id`, `job_id` [fable-03, codex-04].

### 3.4 Storage and formats

- Project folder (may be in OneDrive): `study.json` (JSON Schema 2020-12, same schema as MCP inputs), STEP + sidecars, `ledger.jsonl`, exports (CSV, report, VTKHDF/VTU, INP).
- SQLite WAL under `%LOCALAPPDATA%\fea\`, never in a synced folder [codex-04].
- Content-addressed local run cache keyed geometry -> mesh -> solution; VTKHDF-compatible HDF5 meshes, float32 compressed fields, `run.lock.json` provenance, Parquet sweep tables via DuckDB [fable-03, opus-08].
- MSH 4.1 only as mesher output; no runtime meshio (last release January 2024); TET10 node-ordering test per format [opus-08].

## 4. Analysis coverage and phasing

| Study type | Phase | Engine by phase | Reason |
|---|---|---|---|
| 1 Static stress | spike, v0.1 | CalculiX 2.24 at v0.1 with in-house CPU core in beta; in-house default at v0.5 (GPU if spike passes) | Hero core; mature, cheap to verify |
| 2 Modal | v0.1 | As static; in-house shift-invert eigen from v0.5 | First mode is a hero output |
| 3 Thermal (steady + transient) | v0.5 | CalculiX; in-house steady v0.5, transient v1.0 | Easy scalar problem; Fusion is steady-only (forum, U) [fable-01] |
| 4 Thermal stress | v0.5 | CalculiX one-way coupling; in-house v1.0 | Built from 1 + 3; NAFEMS LE11 check |
| 5 Linear buckling | v0.5 | CalculiX `*BUCKLE`; in-house v1.0 | Needs knock-down warning |
| 6 Nonlinear static | v1.0 | CalculiX (NLGEOM, plasticity, face-to-face contact) | Contact is the long pole; no Riks in 2.24 [opus-06] |
| 7 Quasi-static event | v1.0 (implicit) | CalculiX implicit; explicit with mass scaling post-1.0 | Most press/snap fits solve implicitly [fable-01] |
| 8 Dynamic event | post-1.0 | OpenCourant (AGPL-3, Windows packages since 2026-10-06 [web check]) out of process; in-house Warp explicit only if justified | Months of contact work [opus-06, opus-07] |
| 9 Electronics cooling | excluded; post-1.0 spike | SU2 (LGPL-2.1) vs OpenFOAM CHT (GPL-3); never FluidX3D (non-commercial) | A CFD product [fable-01] |
| Shape optimization | post-1.0 | Adjoint on in-house core (Warp differentiable) or SIMP | Needs fast linear core [opus-07] |

## 5. Solver and GPU strategy

**Roles.** CPU FP64 sparse direct (MUMPS or MKL PARDISO, chosen by benchmark; MUMPS won every MultiSolver case [opus-06]; oneMKL has AMD reports [fable-03]) is reference and fallback, run as about 4 workers x 16 threads because sparse kernels saturate about 55 GB/s first [opus-10]. GPUs do Warp assembly, cuDSS FP32 factorization with FP64 refinement, FP64 PCG with AMGCL smoothed aggregation (rigid-body near-nullspace) above about 1-2M DOF, stress recovery, error estimation and rendering [opus-07]. Models under about 50-100k DOF go to CPU lanes (E).

**Precision: "FP32 compute, FP64 truth"** [opus-07, opus-10]. Assemble in FP64; factor an FP32 copy with cuDSS; iterate on FP64 residuals; escalate to GMRES-IR if refinement stalls; gate on FP64 relative residual at most 1e-8 (target 1e-10), else fall back to CPU FP64. Never ship unrefined FP32; report precision path, residual and iterations. Whether cuDSS FP64 emulation helps on sm_86 is disputed (opus-07 yes, opus-10 doubtful); the spike tests it. Ansys itself recommends the A6000 for iterative/mixed solvers, not sparse direct [opus-10].

**Eigen.** In-house block shift-invert Lanczos/LOBPCG over the FP32 factor with FP64 Rayleigh-Ritz and per-mode residuals (CuPy `lobpcg` as a start); K-inner-product form for buckling; MAC mode tracking across variants [codex-04]; report rigid-body modes and effective mass (target 80-90%) [fable-01]. 20-50 modes at 500k DOF in seconds on GPU vs 10-30 s CPU (E) [opus-07].

**Multi-GPU.** One queue per GPU; no split solves in v1; P2P likely needs TCC, unavailable on the display GPU; cuDSS MG only for factors above 48 GB; viewport on the display GPU [opus-07, opus-09].

**Build vs reuse.** Reuse CalculiX, cuDSS, MUMPS/PARDISO, AMGCL, Warp, Gmsh, OCCT. Build TET10 kernels, BCs, stress recovery, refinement, eigen driver, `.frd` parser, gates, scheduler, study engine. Not MFEM for v1 (simplex GPU path only mass/diffusion; Windows CUDA unverified), not PETSc GPU (no native Windows CUDA), not code_aster/MOOSE/FEniCSx (no native Windows) [opus-07, opus-06].

| Case | Figure | Status |
|---|---|---|
| 500k DOF CPU FP64 | 3-20 s | E [opus-10] |
| 1M DOF CPU FP64 | 10-120 s (opus-10 10-60; opus-06 30-120) | E |
| 500k DOF GPU FP32 + refinement | 1-5 s | E [opus-10] |
| ccx 716k eq, 6-core Ryzen | 52.6 s | Measured [opus-06] |
| cuDSS vs PARDISO, 4.3M unknowns | 1.9x | Measured, GPU unstated [opus-07] |
| FP64 Jacobi-PCG 1.03M DOF, RTX 5090 | 0.87 s | Measured, easy cube [opus-07] |

No FEA benchmark exists on a 3990X or A6000; all owner-hardware numbers are estimates [opus-06, opus-10].

## 6. Hero workflow: "decide the wall thickness"

Assumes one Fusion part with `wall_t`, 300-500k DOF TET10, 10 points over 2-6 mm, static + modal. Machine-time budgets are estimates (E).

| # | Actor | Tools / engine | Budget |
|---|---|---|---|
| 1 | Human | "Bracket holds a 2.4 kg motor, takes a 500 N bump; pick the wall between 2 and 6 mm." | - |
| 2 | Claude | `import_geometry` (Fusion), `inspect_geometry` (min wall, holes, unit/scale check) | 5-15 s (E/U) |
| 3 | Claude | `find_material`; `propose_setup` (holes -> fixed, load face -> force, with confidence); `put_study` | 2-5 s + model turns |
| 4 | Engine, Claude, Human | `validate_study` returns `missing: [criterion]`, `assumed[]`; one grouped AskUserQuestion (SF on yield, 2.0 proposed; load case; deflection limit; frequency floor) | under 1 s + human |
| 5 | Claude | `render_view` with selections highlighted; `log_decision`; human confirms once | 1-3 s |
| 6 | Claude | `plan_sweep`: runs, DOF, predicted time, lanes; hook approval only if over budget | under 1 s |
| 7 | Engine | `run_sweep` handle in under 500 ms; pipeline Fusion export (serial) -> re-resolve selections -> Gmsh (parallel) -> static -> modal -> gates; UI matrix fills live | 2-5 min (E) [opus-10] |
| 8 | Engine | 3-mesh GCI (Fs 1.25) and singularity classification at governing variants | 1-2 min (E) |
| 9 | Engine | `fit_response`: log-log fit, Brent root at target SF, 1-2 confirm solves | 30-60 s (E) |
| 10 | Claude | `compare_runs`, one plot, confidence card; e.g. "t_req 3.4 mm, recommend 3.5 mm, governed by inner fillet" (illustrative) | 10-30 s |
| 11 | Both | What-ifs as warm `run_study` | 5-20 s each |

Targets (E): at most 10 min machine time at v0.1, 5 min at v0.5, 2 min stretch with morphing buckets and the GPU lane. The study engine may use 6-8 coarse points plus fit and confirmation instead of 10 [opus-10]; build123d geometry removes the serial Fusion stage [opus-08].

## 7. Geometry, meshing and setup

**Fusion export** [opus-08, codex-04]. `fea_export(params)` sets parameters, recomputes, exports STEP with `wantTempIds`, writes a sidecar JSON (per body: name, component path, material, density; per face: tempId, entityToken, type, centroid, normal, area, radius/axis; parameter table; note that API units are cm) and restores parameters. The sidecar exists because STEP drops names, parameters and reliable materials, and there is no Parasolid export. Calls run on Fusion's main thread via custom events. build123d 0.15.0 is the second geometry source.

**Face selection** [opus-08, fable-05, codex-04]. Selections are geometric queries, never IDs: surface type, normal/axis within an angle, radius and area ranges, extremes ("max Z"), inner-loop holes, adjacency, sidecar metadata (faces painted in Fusion), combined with union/intersect/minus and `expect_count`. Each stores a signature (count, area, centroids) and is re-resolved per variant; a count mismatch or area deviation above about 30% blocks the run with a highlighted preview. Selections become Gmsh physical groups.

**Mesher** [opus-08]. Gmsh 5.0.0 pinned (released 2026-12-18, so keep 4.15.2); Netgen 6.2.2608 (LGPL-2.1-only) fallback, isolated due to a possible OCCT DLL clash (U); fTetWild (MPL-2.0) for dirty geometry, losing face identity. Avoid TetGen (AGPL) and CGAL Mesh_3 (GPL).

**Elements and quality.** TET10 only; at least 2 quadratic elements through bending walls; h0 = min(bbox diagonal / 30, t_min / 2); 12-16 segments per hole; no refinement at singular edges. Gates (opinions): no negative Jacobian, min SICN above 0.1, under 0.1% below 0.2 [fable-01, fable-04, opus-08].

**Convergence** [opus-08, opus-10, fable-04]. ZZ indicator on GPU -> Gmsh background field -> remesh until the QoI changes under 2-5% or about 8 passes. A peak growing more than 10-15% per halving at a re-entrant edge or point BC is a singularity: report stand-off stress and suggest a fillet. In sweeps, converge at the hardest variant and reuse size rules relative to t; 3-grid GCI only at t*.

**Materials** [fable-05]. Own `fea-material/1.0` schema: unit-tagged values, basis per property (typical, spec-minimum, A/B/S), temperature tables, citations. Seed about 50 from MIL-HDBK-5J, NIST SRD 152 and datasheets; read Fusion materials in-session via `Material.materialProperties`. Never MatWeb (license forbids reproduction and AI/ML use); FreeCAD cards only after per-card license checks.

**Loads and constraints** [fable-05, fable-04]. 6 constraints (fixed with DOF mask, frictionless/symmetry, pin, prescribed displacement, remote displacement, elastic support) and 11 loads (force, pressure incl. hydrostatic, moment, remote force, bearing, gravity/acceleration, angular velocity/acceleration, bolt preload, temperature, convection, radiation, heat flux/power) plus point mass, all mapped to CalculiX keywords. Values are `{value, unit}`, stored in SI.

**Contact** [fable-05, opus-08]. Bonded via conforming fragments at v0.1; tied (`*TIE`) at v0.5; separation/friction at v1.0 (face-to-face for quadratic, stiffness 5-50 E, friction 0.1-0.5). Auto-detected with a feature-scaled tolerance and normals test; every pair reported. No separation in modal/buckling; symmetry only in static/thermal.

**Validator.** Fail/warn/pass codes for units, material completeness, rigid-body modes (never silent springs), overconstraint, contacts, load sanity, mesh adequacy, symmetry, study gating. BC proposals are never auto-applied [fable-05].

## 8. MCP and agent design

**Tools (25, snake_case for hook matchers):**

| Tool | Purpose |
|---|---|
| `get_project` | Projects, studies, revisions, capabilities, budgets |
| `import_geometry` | From Fusion (with params) or STEP |
| `inspect_geometry` | Bodies, parameters, min wall, holes, scale sanity |
| `select_faces` | Evaluate or persist a selection query |
| `detect_contacts` | Body pairs, gaps, proposed types |
| `find_material` | Curated and Fusion records with provenance |
| `propose_setup` | BC/load proposals with confidence |
| `put_study` | Create/revise a study (`expected_revision`, `idempotency_key`) |
| `validate_study` | `missing[]`, `ambiguous[]`, `assumed[]`, blockers, estimate |
| `run_study` | One run; task/job handle |
| `plan_sweep` | Runs, time, memory, lanes |
| `run_sweep` | Study engine (grid, fit, root, confirm) as a task |
| `get_job` | Stage, elapsed, ETA, finished runs |
| `cancel_job` | Cancel job or rest of sweep |
| `get_summary` | Summary + verification block, under 2k tokens |
| `query_results` | Probes and reductions on selections; paginated |
| `compare_runs` | Deltas, governing constraint, mode tracking |
| `render_view` | PNG + JSON (camera, legend, extrema) |
| `check_convergence` | Refinement + GCI on a QoI |
| `fit_response` | QoI vs parameter, root at target |
| `explain` | Equations, inputs, why a metric is withheld |
| `log_decision` | Append to ledger |
| `read_ledger` | Read decisions |
| `get_ui_state` | Human's view and selection |
| `export_results` | CSV, Parquet, VTKHDF, INP, report |

Resources `fea://` for studies, run summaries, plots, sweep tables and docs (per-type solver guides, BC recipes, V&V report, hand calcs; domain guidance gave the largest measured gain [fable-02]). Prompts: `thickness_sweep`, `review_results`, `diagnose_nonconvergence`.

**Long jobs** [codex-04, fable-03]. Durable app-level jobs (queued -> validating -> meshing -> solving -> postprocessing -> completed, cancellable, restart-safe), mapped to the 2026-07-28 tasks extension `io.modelcontextprotocol/tasks` when the client supports it; `get_job`/`cancel_job` otherwise. Handles return in under 500 ms; stage-based progress only; idempotency keys prevent duplicate solves.

**Payloads.** `structuredContent` + `outputSchema` plus a JSON text copy; summary -> targeted query -> files, never raw arrays [codex-04]; 1024x768 PNGs (about 1,036 tokens) from named cameras with locked sweep legends; numbers always come from query tools, images are for shape sanity [fable-04, opus-09].

**Confidence card** (server-computed) [fable-04, codex-04, opus-10]: `engineering_status` (verified_for_requested_checks / provisional / review_required / invalid); criterion and SF achieved or withheld with reason; solver status, precision path, residual, versions; equilibrium (0.1% gate); mesh counts, elements through thickness, GCI or "not verified"; singularity flag with stand-off value; linearity (displacement/t, strain vs yield); modal rigid-body modes, effective mass, MAC; material record and basis; assumptions tagged user/inferred/default; hand-calc ratio (flag outside 0.5-2.0); runtime and cache hits; credibility level (V&V 40); recommendation eligible only if all gates pass, unknown = fail.

**Guardrails.** `validate_study` blocks missing load, constraint, material or criterion; Claude asks one grouped question in the main thread (subagents lack AskUserQuestion) [fable-04]; a PreToolUse hook, not CLAUDE.md prose, gates expensive runs; no generic Python/PowerShell tool, Claude's shell works on exports [codex-04]; path allow-lists, bearer token, Host/Origin checks, 127.0.0.1 only, Job Object limits; CAD names and logs treated as untrusted; disclosure setting for what goes to the model; invalid runs never ranked.

**Evaluation.** Layer 1 (no LLM): NAFEMS LE1, LE10 (-5.38 MPa), LE11 (-105 MPa), FV32, FV52, T1-T4, MacNeal-Harder, Timoshenko, Kirsch (Kt 3), Euler, Lame, 1D conduction; tolerances displacement 1%, frequency 2%, buckling 3%, stress 5% warn / 10% fail; 0.1% build-to-build regression; perf suite fails above 15% [fable-01, fable-03]. Layer 2: `claude plugin eval` (v2.1.269+, 3 runs, no-plugin baseline) on 25 owner-voice prompts including vague ones, with `tool_order`, `tool_used` (AskUserQuestion), regex and LLM-rubric graders [fable-04]; `tools/list` snapshot tests.

## 9. UI

- **Shell:** Tauri 2.13.1 + TypeScript/React; three.js r187 WebGL2 (WebGPU in WebView2 unconfirmed); Electron 45.8.2 fallback [opus-09, fable-03].
- **Layout:** central viewport (at least about 60% width); study tree and runs left; activity timeline and agent notes right; bottom drawer for sweep matrix, charts, logs; conversation stays in Claude Code (decision 6); dark neutral theme, one accent for agent highlights [opus-09].
- **Viewport:** engine sends boundary surface (TET10 face -> 4 triangles) and float32 nodal fields; 1D-texture colormaps per fragment; shader bands and isolines; vertex-shader deformation and mode animation; shader clipping while dragging, exact slice after about 150 ms; GPU ID picking with full-precision probes; render on demand.
- **Activity timeline:** "Agent set 500 N on face F12 (was 400 N)"; hover highlights, click shows diff, per-event undo; approval cards state runs, time, GPU and overwrites; cited numbers link to probes.
- **Sweep view:** small multiples with synced camera and locked shared legend; pass/warn/fail chips (SF, deflection, f1, buckling); metric-vs-parameter chart with threshold and t*; live fill; difference plots when meshes match [opus-09, codex-04].
- **Defaults:** 10 bands, max/min markers, out-of-range colors, deformation scale in caption, singularity badge, SF threshold map (distinct below 1.0, caution band to target).
- **Colormaps:** viridis or batlow; zero-centered vik/cool-warm for signed fields; Turbo opt-in, banded; CVD-safe, never red-vs-green alone.
- **Agent rendering:** `render_view` path A (in-app offscreen), B (headless Chromium, same bundle), C (PyVista, debug); bbox-relative camera presets and stored legend ranges make sweep images reproducible [opus-09, fable-04].

## 10. Licensing policy

Not legal advice; review before public release; CI builds `THIRD_PARTY_NOTICES` from lock files [fable-03].

| Class | Components | Use | Obligations |
|---|---|---|---|
| Permissive | Tauri 2.13.1, Warp 1.20.1, nvmath-python 1.1.0, FastMCP 4.2.10, cadquery-ocp/build123d (Apache-2.0/MIT); mcp 2.4.0, DuckDB, AMGCL, PyVista, three.js (MIT); CuPy; HDF5, SciPy, SMT, VTK (BSD); SQLite (public domain) | In-process | Notices |
| LGPL / weak copyleft | OCCT 8.0.x (LGPL-2.1 + exception); Netgen 6.2.2608 (LGPL-2.1-only); MUMPS (CeCILL-C); SU2 (LGPL-2.1, later) | Dynamic linking | Texts, source offer, relinkable |
| GPL | Gmsh 5.0.0 (GPL-2+ with exception; commercial license exists); CalculiX 2.24 (GPL-2+); ccx-cudss (GPL); OpenFOAM (GPL-3, later) | Separate executables, files/pipes only | Publish `fea-mesher`; source for shipped GPL binaries; CI lint bans `import gmsh` and ccx linking in proprietary code |
| AGPL | OpenCourant (AGPL-3, post-1.0, unmodified); calculix-mcp-rs (reading only) | Separate process | Source offer |
| Non-commercial | FluidX3D v3.9 | Never | - |
| Proprietary redistributable | cuDSS 1.0.0 (NVIDIA SDK license); CUDA in Warp/CuPy wheels (NVIDIA SLA); oneMKL (Intel Simplified) | Bundled | Material added functionality; NVIDIA GPUs only; no open-source relicensing |

Avoid: MatWeb data; redistributing Autodesk materials; PrePoMax code (GPL-3, patterns only); TetGen; CGAL Mesh_3; CHOLMOD (licenses vary by version); JAX-FEM (GPL-3). Verify PyInstaller's license (U) and FreeCAD card licenses [fable-03, fable-05, opus-08].

## 11. Roadmap

Reconciles fable-03's cadence, fable-01's type phasing and opus-06's "CalculiX first behind one abstraction"; one developer with AI agents (E).

| Phase | Duration | Scope | Exit | Kill / pivot |
|---|---|---|---|---|
| Spike | Weeks 1-2 | Section 14 experiments | GPU lane, CPU solver, shell, render path, transport, variant source decided | GPU FP32+IR under 2x best CPU at 500k-1.5M DOF -> GPU for assembly/post/render only; tasks fail -> polling |
| v0.1 | Weeks 3-8 | Fusion add-in, selection DSL, Gmsh worker, CalculiX static + modal, in-house CPU core beta, about 18 tools, jobs/tasks, gates, sweep engine, viewer/matrix/timeline, V&V tiers 0-2, skills, hook, 10-case eval | On 3 owner parts one prompt yields a 10-point static+modal recommendation with confidence card in at most 10 min; benchmarks in tolerance; no duplicate jobs; at least 9/10 evals pass | Export/selection needs manual fixes on 2 of 3 parts -> code-native or morphing default; sweep over 15 min -> MCP/UI front-end over CalculiX only |
| v0.5 | Weeks 9-20 | Thermal, thermal stress, buckling (CalculiX); in-house default for static/modal/steady thermal; GPU lane if spike passed; tied contact; ZZ + GCI; 50 materials; reports; installer; nightly V&V; 25-case eval | In-house within 0.1-1% of CalculiX; NAFEMS/MacNeal-Harder subset passes; hero at most 5 min; clean install/kill/reinstall | No parity by week 20 -> CalculiX stays default |
| v1.0 | Months 6-9 | Nonlinear static + implicit quasi-static (CalculiX); in-house buckling and thermal stress; R0024/R0081 in CI; license review | R0081 and snap-fit cases in tolerance; contact cutback works | Contact fails on over about 30% of owner press/snap cases -> ship without type 7 |
| Post-1.0 | Month 10+ | OpenCourant explicit; CHT spike; shape optimization; morphing buckets; shells; live preview; embedded chat | Each gated by its own spike | State exclusions |

## 12. Top risks

| # | Risk | L | I | Mitigation |
|---|---|---|---|---|
| 1 | Fusion regeneration latency, crashes, face-identity drift | High | High | Measure first; sidecar + query DSL; ambiguity blocks; code-native path |
| 2 | Silent wrong answers (GPU solver; agent setup) | Medium | High | Residual and equilibrium gates; cross-solver CI; blocking validator; server card |
| 3 | FP32+IR stalls on thin walls or does not beat CPU | Medium | Medium | GMRES-IR, CPU fallback, spike kill criterion |
| 4 | Singular peaks drive over-thick designs | High | Medium | Singularity gate, stand-off stress, fillet suggestion |
| 5 | GPL/AGPL contamination | Medium | High | Process boundaries, CI lint, legal review, Gmsh commercial license fallback |
| 6 | MCP/Claude Code churn; official Python SDK lacks new tasks | High | Medium | App-level jobs; thin MCP layer; pinned FastMCP; contract tests |
| 7 | Windows lifecycle and builds (orphans, ccx regressions, MKL on AMD) | High | Medium | Onedir + Job Objects; own ccx build with deck suite; MUMPS benchmark |
| 8 | Nonlinear/contact scope explosion | High | High | CalculiX only through v1.0; type 7 can slip |
| 9 | Gmsh 5.0.0 day-one behavior changes | Medium | Medium | Pin; keep 4.15.2; Netgen |
| 10 | WebView2 rendering or headless capture fails | Medium | Medium | WebGL2; spike; Electron/PyVista fallback |

## 13. Decisions for the owner

1. **Solver strategy.** (a) CalculiX only [opus-06]; (b) in-house from v0.1 [fable-03]; (c) CalculiX default, in-house promoted per type after parity. **Recommend (c):** trusted numbers in weeks, a permanent oracle, and the speed path kept open without betting v0.1 on it.
2. **Engine language.** (a) Python daemon + thin Rust shell [fable-03]; (b) Rust core [opus-09]; (c) TypeScript MCP adapter [codex-04]. **Recommend (a):** Gmsh, OCP, h5py, SciPy, Warp, CuPy and nvmath-python (with Windows cuDSS wheels [web check]) are Python-first.
3. **MCP transport.** (a) Loopback HTTP + bearer token [fable-03]; (b) stdio adapter + named pipe [codex-04]. **Recommend (a) plus a stdio shim:** the GUI needs loopback anyway, Claude Code supports HTTP headers [web check], one endpoint serves GUI and many sessions.
4. **Variant source.** (a) Fusion add-in + sidecar; (b) build123d; (c) morphing. **Recommend (a) for v0.1, (b) opt-in, (c) in +/-25-30% buckets after v0.5** [opus-08, opus-10].
5. **Licensing posture.** (a) Proprietary app, GPL tools out of process; (b) commercial Gmsh license; (c) fully permissive. **Recommend (a) now, get a Gmsh quote before public release;** (c) means writing contact and plasticity ourselves.
6. **Where the conversation lives.** (a) Claude Code beside the app with timeline and `get_ui_state`; (b) embedded chat via Agent SDK. **Recommend (a) through v1.0;** (b) later.

## 14. First two weeks: de-risking experiments

1. **CPU baseline (days 1-2).** CalculiX 2.24 official and MultiSolver builds on a Gmsh TET10 bracket at 200k/500k/1M DOF, 1x64, 4x16, 8x8 threads; record which A6000 drives the display. Pass: one 500k static at most 30 s; 10 concurrent at most 3 min.
2. **GPU bake-off (days 2-4).** cuDSS via nvmath-python in FP64, FP32 + FP64 refinement, and 53-bit emulation vs CPU PARDISO/MUMPS; bone010, Serena, own 100k/500k/1.5M incl. thin-walled; measure analysis/factor/solve, memory, residual; check P2P. Pass: residual at most 1e-10 and at least 3x best CPU; under 2x triggers the kill criterion.
3. **Fusion latency and identity (days 3-5).** `fea_export` on 3 parts x 10 thicknesses, then OCCT import and selection. Pass: median at most 15 s/variant; 100% correct "mounting holes" and "load face"; ambiguity flag fires when a hole is removed.
4. **Gmsh 5.0 worker (days 4-6).** TET10 at 100k/500k/2M, 1/8/16 threads, 16 parallel workers. Pass: at most 15 s per 500k-DOF variant, no negative Jacobians, groups intact; else 4.15.2 or Netgen.
5. **Claude Code loop (days 5-7).** FastMCP 4.2.10 + fastmcp-tasks over HTTP with token; fake 5-min `run_sweep`, `get_job`, `cancel_job`, `render_view`, approval hook. Pass: survives backgrounding, cancel under 2 s, no duplicate on repeated key, inline PNG, hook blocks over-budget sweep.
6. **Rendering (days 6-9).** Tauri + three.js on 2M-tet quadratic surface; 20/60/200 MB fields; render paths A/B/C; check `navigator.gpu`. Pass: orbit at most 16 ms/frame, field switch at most 100 ms, headless PNG at most 2 s matching in-app.
7. **V&V seed and gates (days 8-10).** LE1, LE10, FV52, Timoshenko, Kirsch, Euler on CalculiX and in-house CPU. Pass: 1% displacement, 2% frequency, 5% stress, 0.1% equilibrium; singularity flag fires on a sharp L-bracket, not on a filleted one.
8. **Packaging (day 10).** PyInstaller onedir in NSIS; 10 install/kill/reinstall/uninstall cycles. Pass: no orphan processes or ports.

## 15. Contradictions resolved

| Topic | Report A | Report B | Resolution | Basis |
|---|---|---|---|---|
| GA102 FP64 rate | Brief, fable-01/02/03: 1/32 | codex-04, opus-06/07/10: 1/64 | 1/64, about 0.6 TFLOPS | 2 FP64 units/SM; Ansys figure [opus-10]; [web check]; conclusions hold either way |
| MCP transport | fable-03: loopback HTTP | codex-04: stdio + named pipe | HTTP + token + Host/Origin; stdio shim | GUI needs loopback; Claude Code HTTP headers [web check] |
| Engine language | fable-03: Python | opus-09: Rust core; codex-04: TS SDK | Python engine, thin Rust shell | Ecosystem; Windows wheels for nvmath-python 1.1.0 and nvidia-cudss-cu13 1.0.0.35 [web check] |
| Python MCP SDK | fable-03: official mcp 2.4.0 | codex-04: official lacks new tasks | FastMCP 4.2.10 + fastmcp-tasks over app jobs | codex-04 read migration guide; jobs hedge |
| Tasks spec | fable-04: 2025-11-25 | fable-03, codex-04: 2026-07-28 extension | 2026-07-28 | Claude Code docs [web check] |
| v1 solver | opus-06: CalculiX v1 | fable-03: in-house from v0.1; fable-01: MFEM hybrid | CalculiX default, in-house promoted per type | Trust now, speed path open |
| In-house base | fable-01: MFEM 4.10 | opus-07, fable-03: Warp + cuDSS CSR | Warp + cuDSS + CPU direct | MFEM simplex GPU limits; Windows CUDA unverified |
| Explicit dynamics | fable-01: adopt OpenCourant | opus-07: build GPU explicit | Post-1.0, OpenCourant smoke test first | Off hero path; both cost months |
| OpenCourant platforms | opus-07: CPU/Linux | opus-06, fable-01: Windows | Windows packages since 2026-10-06 | opencourant.org [web check] |
| cuDSS pip on Windows | opus-07: Linux-only wheels | fable-03 assumes Python | win_amd64 wheel (2026-10-22) | PyPI [web check] |
| Morphing | opus-07: central lever | opus-10: v1 regenerate, buckets later | opus-10 | 2-6 mm is 3x; distortion |
| Script tool | fable-02: one guarded script tool | codex-04: none | None in server | Claude Code has a shell |
| Contact in v1 | fable-05: bonded+tied+separation | opus-08: bonded, tied v1.5 | Bonded v0.1, tied v0.5, separation v1.0 | Separation is nonlinear |
| Shells | fable-04: prefer for thin plates | fable-05, opus-08: solids | Solids through v1.0 | Fusion solid-only; midsurfacing unsolved |
| Study format | fable-03, fable-05: YAML | codex-04, opus-09: JSON | JSON Schema 2020-12 | Same schema as tools |
| 1M DOF CPU time | opus-06: 30-120 s | opus-10: 10-60 s | 10-120 s (E) | Unmeasured; spike settles |
| Minor versions | opus-09 Electron 45.3.3; opus-06 code_aster 17.4, deal.II 9.7.1; opus-07 CHOLMOD GPL (U) | fable-03 Electron 45.8.2, Supernodal BSD-3; fable-01 17.6.0, 9.8.0 | Newer tags; avoid CHOLMOD; ccx 2.24 "Nov 2026" | No architecture impact |

## 16. Open questions and unverified claims

- All owner-hardware timings are estimates; no 3990X/A6000 FEA benchmark exists [opus-06, opus-10].
- cuDSS FP64 emulation on sm_86; whether nvmath-python exposes refinement/emulation settings or we need ctypes; FP32+IR convergence on thin-walled TET10 [opus-07, opus-10].
- Windows Python bindings for PARDISO/MUMPS (not researched); oneMKL on AMD [fable-03].
- Whether `fastmcp-tasks` matches Claude Code's 2026-07-28 expectations; MCP Apps support (U) [opus-09].
- Fusion regeneration latency, `wantTempIds` STEP encoding, body-name loss (community reports), material property IDs, the owner's Fusion MCP surface [opus-08, fable-05].
- Which A6000 drives the display (TCC, P2P) [fable-03, opus-07].
- WebView2 WebGPU default and hidden-window throttling [opus-09].
- ccx-cudss on Windows x86 (tested on aarch64 and P100 only) [opus-06]; Gmsh 5.0 Windows wheel; Netgen's OCCT version [opus-08].
- Licenses: PyInstaller, Gmsh commercial price, MIL-HDBK-5J, FreeCAD cards, Crameri colormaps [fable-03, fable-05, opus-09].
- Single-source evidence: Shi and Zhang, GeoFEM-Bench, the Fusion "15 s vs 6 min" and "steady-only" forum claims [fable-02, fable-01].
- No authoritative general safety factor; 2.0 on yield is a proposal the human confirms [fable-04]. Singularity 10-15%, hand-calc 0.5-2.0, mesh cut-offs and 30% selection tolerance are opinions to tune.
