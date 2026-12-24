# Review 07: audit of all prior work, and the V&V foundation

Reviewer: review-07 (Claude), 2026-12-19. Scope: (A) audit of synthesis.md, owner-decisions.md, the 14 raw reports (fable-01..05, codex-04, opus-06..13) and the 19 deck slides; (B) the best open path to verifying and validating the platform. Method: full read of the synthesis, owner decisions, deck and opus-13; summaries plus targeted searches of every other report; 15 load-bearing claims checked against primary web sources on 2026-12-19 (Table A3). Labels: (E) estimate, (U) unverified. Proposed thresholds and test lists are suggestions until the owner reviews them.

## 1. TL;DR

- **The synthesis and the deck predate the owner's decisions and contradict them in about 40 places.** The main ones: the old phasing, the Fusion add-in as a core component, thickness as the headline, licensing written for distribution, and no CLI. Treat the synthesis as background. owner-decisions.md plus opus-11/12/13 are the current plan, and the deck needs a revision pass before anyone builds from it.
- **Two technical errors need fixing before code is written.**
  - opus-11 says SolidCraft "already writes OCCT geometry". It does not: it has its own Rust kernel.
  - cuDSS's "downcast factors" option stores the factors in FP32 after an FP64 factorization. The A6000 speed path needs an FP32 matrix factored by cuDSS, with our own FP64 refinement loop.
- **The day-1 pins need three corrections:**
  - Driver: R620 build 621.24 cannot be confirmed. The current A6000 build is 621.47 (R620 U4, 1 Dec 2026).
  - build123d 0.15.0 no longer runs on cadquery-ocp. Pin 0.14.0.
  - The Claude Code desktop app needs v2.1.331 for MCP tasks, not v2.1.304.
- **Some V&V target values in the reports are wrong.**
  - FV52's targets in fable-01 are wrong: the first flexible mode is 45.897 Hz, not 44.092 Hz.
  - "TET4 39-74% off" on LE1 is really 28-42% low.
  - LE11's -105 MPa is the axial stress (sigma_zz in the Abaqus axes).
  - The 3970X has about 1.9 TFLOPS FP64, not about 1.5.
- **V&V verdict:** five layers, run by pytest.
  - MMS and patch tests for code verification.
  - Same-mesh cross-checks against CalculiX.
  - Benchmarks from free sources: CalculiX test decks, code_aster validation cases, Sandia's verification manual and textbook closed forms.
  - NAFEMS documents (paid) only where nothing free exists, mainly contact (R0081).
  - Per-run solution gates.
  - The test set follows the agreed build order; see section 3.5.

## 2. Part A: audit

### A1. The 10 most important fixes

| # | File | Claim | Problem | Fix | Source |
|---|---|---|---|---|---|
| 1 | synthesis s4, s11, s13; deck coverage, roadmap, risks | v0.1 static + modal; v0.5 thermal, thermal stress, buckling; v1.0 nonlinear and quasi-static | Contradicts the agreed build order. Buckling comes second, with modal. Nonlinear static is in the owner's first group and arrives early through CalculiX. | Replace the phase table with the 7-step build order. Every type runs on CalculiX first. The GPU solver takes over in this order: static, then eigen (buckling and modal), then steady thermal. Nonlinear stays on CalculiX. | owner-decisions need 1 |
| 2 | synthesis C9, s3.2 arrow 4, s6 step 2, s7 "Fusion export", s11 v0.1, s12 risk 1, s13 decision 4, s14 exp. 3; deck architecture, geometry, hero, decisions, next, risks; opus-08 s2; fable-05 materials | A Fusion add-in exports variants, and Fusion regeneration is the top risk | The add-in is optional. Geometry arrives as STEP from SolidCraft, with an optional JSON sidecar. Test geometry is built by Claude with build123d. | Drop C9 from the core; keep it as "optional later". Replace experiment 3 with STEP import plus face-rule checks across SolidCraft and build123d variants. Replace risk 1 with "STEP healing, units and face-rule drift". Materials come from the sidecar body material plus our own library, not `Material.materialProperties`. | owner-decisions need 6 |
| 3 | deck goal, thesis, hero; synthesis s1, s6, s8 prompts; codex-04 s1 | Thickness sweep as the "hero workflow" and headline ("Get back a thickness...") | It is a use case, not a spec, and the owner said it is "not a build order". | Lead with the platform: study types, engine, MCP plus CLI, the dial, trust. Keep thickness as one worked example labeled "use case". Rename the prompt `thickness_sweep` to a generic `compare_options`. | owner-decisions intro, Suggestions |
| 4 | synthesis s3, s8; deck architecture, mcp | Interfaces are `/mcp` and `/api` only | There is no CLI anywhere in the synthesis or the deck. The `fea ...` CLI with JSON output is a hard need. | Add the CLI as a third thin client over the one command layer (opus-13 already has `fea = fea.cli:main` and smoke test S13). Add a contract test: every command gives the same result over the CLI and over MCP. | owner-decisions need 4 |
| 5 | synthesis s1, C5, s10, s12 risk 5, s13 decision 5; deck licensing, decisions, risks, architecture legend; opus-13 pitfall 12; opus-06 s1; opus-08 s1; fable-03 | "GPL tools only as separate programs", "publish the mesher's source", "CI lint bans `import gmsh`", "Gmsh quote before release" | Written for distribution. The tool is private and never distributed, so the GPL and AGPL duties are not triggered. | Rewrite the policy: honor every license and keep a NOTICES file. In-process Gmsh is allowed. Separate processes are kept only for crash isolation. Remove the CI lint and the "publish source" duty. Add "revisit if shared". Mark cuDSS and CUDA as not open source: the owner decides. | owner-decisions 5a |
| 6 | opus-11 s3.1 and s3.3, rec. A2 | "SolidCraft already writes OCCT geometry"; "SolidCraft writes an OCCT `.brep` beside the STEP" | False. SolidCraft is Rust with its own kernel, not OpenCascade. It cannot natively emit OCCT BREP, and its STEP still needs translation and healing. | Convert STEP to OCCT BREP once at import (after the geometry gate) and cache it, keyed by STEP hash. Native `.brep` only for build123d test geometry. Don't assume SolidCraft STEP needs no healing: the gate measures it. | owner-decisions need 6 |
| 7 | synthesis C4, s7; opus-08 s1 | build123d 0.15.0 on cadquery-ocp 8.0.1.1.0 | build123d 0.15.0 (2026-12-18) moved to nanocct 8.0.2.2. | Pin build123d 0.14.0 with cadquery-ocp-novtk 8.0.1.1.0. Treat nanocct as a later move. This matters more now that build123d is *the* test-geometry source. | opus-13 s2 [PyPI] |
| 8 | opus-13 TL;DR, s2 row 2, recipe step 5 | "R620 U2 = 621.24, 18-Nov-26" | NVIDIA's driver lookup for the A6000 lists 621.14 (U1), 621.40 (U3) and 621.47 (U4, 1 Dec 2026). It has no U2, and the 621.24 URL returns 404. The synthesis never mentions that 597.06 (R595, CUDA 13.2) is older than the 13.4/13.5 wheels. | Install the newest R620 build (621.47 today) on A and B, after checking it with Fusion on GPU0. Add the driver to the synthesis as day-1 step 0. | [6][7] |
| 9 | fable-01 s5 table; synthesis #17 | FV52 modes 4-10 = 44.092, 106.66, 106.66, 156.23, 193.58, 200.13, 200.13 Hz; "Tetra4 39-74% off" on LE1 | The published FV52 targets are 45.897, 109.44, 109.44, 167.89, 193.59, 206.19, 206.19 Hz. On LE1, Altair's 1.39-1.74 is target/result. The TET4 results (53.34 and 66.56 MPa) are 28-42% low; TET10 (95.96 and 95.28 MPa) is 2.8-3.5% high. | Correct the values before writing CI tests. Store targets once, in `verify/targets.yaml`, each with a citation. | [10][11] |
| 10 | owner-decisions "Open: target machine"; synthesis s1, s5; deck goal, gpu | B's "CPU FP64 peak halves to about 1.5 TFLOPS"; "4 workers x 16 threads", "both A6000s" | The 3970X is 32 cores x 3.7 GHz base x 16 DP FLOP/cycle = about 1.9 TFLOPS (E), about 64% of the 3990X's 3.0. Lanes and GPU counts are hard-coded for machine A. | Correct it to about 1.9 TFLOPS (E). Lanes come from `fea doctor` at start-up: A = 4x16 threads plus GPU1 for compute; B = 2x16 plus one display GPU (TDR probe). | arithmetic; opus-13 s5 |

### A2. All other findings

**Owner-decision conflicts (synthesis and deck)**

| File | Claim | Problem | Fix | Source |
|---|---|---|---|---|
| synthesis s3.4 | "Project folder (may be in OneDrive)" | The project moved to `Documents\FEA_draft`. opus-13 bans OneDrive for the repo, venvs, caches and scratch. | Say "local folder chosen by the owner". | brief; opus-13 pitfall 8 |
| opus-13 recipe steps 3, 9 | Repo at `D:\fea` on a Dev Drive | The owner chose `C:\Users\hello\Documents\FEA_draft`. Dev Drive is a speed suggestion. | The owner decides: the repo in Documents, with run scratch and caches optionally on a Dev Drive. | owner, 2026-12-19 |
| synthesis C1; s14 exp. 8; deck next | NSIS installer and 10 install/kill cycles in week 2 | A private tool needs reproducible environments (`uv sync --locked`), not an installer. | Keep only the orphan-process test (opus-13 S14). Move the installer to "if shared". | need 5a |
| deck licensing | FluidX3D, "Never ... non-commercial" | Under need 5a, FluidX3D is barred only for paid work. Its license also bans paid services built on it, military use and AI training on its source. | Change to "excluded if used for paid work; check its AI-training clause before Claude edits its code". | need 5a; [12] |
| synthesis s13 decision 5; deck decisions 5 | "Closed app ... Gmsh quote before release" | There is no release. | Delete it, or mark it "only if shared". | need 5a |
| deck ui, geometry; synthesis s7, s9 | UI stack and layout; the 2.0 SF; 30% selection tolerance; mesh gates; all shown as decided | The look is undecided (need 5). Claude's thresholds are suggestions pending the owner's review. | Label them "suggested". | owner-decisions |
| synthesis s7, s14 | No geometry gate before meshing | The owner agreed: check geometry first and stop if it is broken. | Add the gate (BRepCheck, watertight, manifold, tolerances, units) with ShapeFix reporting, to s7 and to experiment 3. | Build notes |
| synthesis s2 #9, #10, #12; s6 | Times "from a Fusion change"; Fusion export of 1-15 s per variant | That stage no longer exists. The SolidCraft export cost is unmeasured. | Re-base on STEP in (opus-11: 1-3 s quick, 3-10 s accurate per variant, E). | need 6; opus-11 |
| deck cover, method | "11 research agents: Claude Fable, Claude Opus and OpenAI Codex"; "Claude Fable 5.1" | There are 14 reports now (opus-11/12/13 added). Codex produced 1 report; 5 of its 6 runs failed. No report header names a Fable version. | "14 reports (5 Fable, 1 Codex, 8 Opus)". Drop the model version or confirm it. | raw folder; codex logs |
| opus-13 S10; opus-11 s5 | Smoke tests and the prototype use SolidCraft STEP files | Test geometry should come from build123d, with real SolidCraft STEP added later. | S10: use a build123d-generated STEP plus its known face table; add SolidCraft files when they arrive. | need 6 |

**Contradictions between files**

| Files | Conflict | Resolution | Source |
|---|---|---|---|
| fable-01/02/03 vs opus-06/07/10, codex-04 | GA102 FP64 is 1/32 vs 1/64 | 1/64: the CUDA guide lists 64:1 for CC 8.6. Patch the three fable reports. | [1] |
| opus-10 s1 item 3 vs cuDSS docs, opus-07 s3.1 | "cuDSS 1.0 has a downcast-factors option" offered as the FP32 path | DOWNCAST_FACTORS factors in FP64, then stores FP32 factors. The speed path is an R_32F matrix with *our* FP64 refinement loop. cuDSS's built-in IR on an FP32 matrix refines in FP32 (opus-07). | [3] |
| fable-01 vs opus-06, opus-13 | CalculiX 2.24 dated 10 Nov vs about 22 Nov 2026 | Both are right: the manual is dated 10 Nov and the files 22 Nov. The source tarball was replaced on 18 Dec, so pin a SHA256. | [4] |
| synthesis C7 vs opus-13 | "Own pinned MSYS2 MultiSolver build" vs the hash-checked prebuilt zip | Use the prebuilt v2.24-multisolver-0.2 zip (passes 624/635 decks). Record the 11 failing decks as known failures. Build our own only if needed. | [5] |
| opus-07 vs opus-13 | cuDSS pip wheels Linux-only vs a win_amd64 wheel | The wheel exists: nvidia-cudss-cu13 1.0.0.35, 2026-10-22. Note its PyPI classifiers still say Linux. | [2] |
| opus-07 vs opus-06, fable-01 | OpenCourant CPU/Linux only vs Windows | Windows builds since 2026-10-06; AGPL-3; fork of OpenRadioss. | [13] |
| fable-04 vs fable-05 | MatWeb: "redistribution terms not found" vs "explicit AI/ML prohibition" | Unverified (our fetch was blocked). Keep the exclusion; the owner can check matweb.com/reference/terms.aspx. | (U) |
| fable-01 vs opus-06 vs V&V check | code_aster 17.6.0 vs 17.4, and "4600" vs "about 2,000" test cases | Version per fable-01 (newer tag). The test count is unconfirmed; count the `astest` folder. | (U) |
| codex-04 vs synthesis s8 vs s11 | About 15 tools vs 25 vs "about 18 at v0.1" | Treat 25 as the full set. Steps 1-2 of the build need about 15. | - |
| opus-11 Q1 vs synthesis s7 vs opus-12 Q1 | Quick mode: 1-2 TET10 through the wall vs ">= 2" vs 2 | Quick mode: 2 through bending walls (1 only for membrane-dominated, flagged). Accurate mode keeps the gate. | - |
| fable-04 item 5 vs fable-03, codex-04 | Tasks: experimental in 2025-11-25 vs the 2026-07-28 extension | 2026-07-28 is current. Tasks are the `io.modelcontextprotocol/tasks` extension; the initialize handshake is gone. | [8] |

**Numbers: wrong label, unsupported, or arithmetic**

| File | Claim | Problem | Fix | Source |
|---|---|---|---|---|
| fable-05 s1; synthesis s7; deck geometry | "11 loads" | The list has 12 items: force, pressure, moment, remote force, bearing, gravity, angular velocity/acceleration, bolt preload, temperature, convection, radiation, heat flux. | Say 12. | arithmetic |
| synthesis #11 | Gmsh 5: 5.2M tets/s on 8 threads, confidence "High" | Measured on an Apple M2 Max laptop (Gmsh 5 paper), not on our CPUs. gmsh.info gives no rates. | Label it "measured, other hardware". | opus-08 [3]; [9] |
| synthesis #2 | "about 55 GB/s measured" on the 3990X | Third-party measurement, not our machine. | Measure with STREAM in experiment 1. | opus-10 |
| synthesis #5; deck pain | "USD 3/token", confidence High | Rate sheet dated 2021; the 2026 price is unconfirmed. Token counts are confirmed. | Medium; say "2021 rate sheet". | [14] |
| synthesis #7; opus-06 | ccx-cudss: 812k eq in 18 s vs 140 s (GB10); 2 silent wrong results | The baseline is CPU PaStiX on aarch64. The wrong results came from a third party on a P100. Linux only. | State all three caveats. | [5] |
| synthesis #14; deck mcp | Tasks need Claude Code v2.1.304+ | The desktop app, VS Code and non-fork subagents need **v2.1.331**. | Use 2.1.331 as the floor. | [8] |
| fable-01 s5; synthesis s8 | LE11 = -105 MPa (the synthesis gives no component) | Axial stress at A: sigma_zz in the TNSB/Abaqus axes; Altair rotates the axes. | Store it as "axial stress at A, -105 MPa". | [10] |
| fable-03 s1 | "LE10 sigma_yy = 5.38 MPa" | The sign is missing: -5.38 MPa. | Fix. | [10] |
| opus-07 s3.4 | bone010 A6000 FP64 factor "about 50-60 s" | 2.5e13 / (0.4-0.5e12) = 50-63 s. The FP32 rate of 15-23 TFLOPS sustained (40-60% of peak) is optimistic for sparse fronts (E). | 50-63 s; mark the FP32 row optimistic. | arithmetic |
| deck method | "629 sources", "63k words" | 63k is right (62,945 words across the 11 reports). Unique URLs per report sum to 724. | Say "about 720 cited URLs", or drop it. | grep count |
| deck landscape | "101 sources" | fable-02 has 108 unique URLs. | Fix, or drop it. | grep count |
| opus-13 S8 | "MUMPS + OpenBLAS" | The release notes name no BLAS. | (U) until solvers.txt is read. | [5] |

**Stale versions and dates**

| File | Stale item | Current | Source |
|---|---|---|---|
| synthesis s16 | PyInstaller license, the Gmsh Windows wheel and the display GPU are open questions | Answered by opus-13: GPL-2+ with bootloader exception; win wheel 47.9 MB; GPU0 drives the display on A. | opus-13; [9] |
| synthesis s16 | "Windows Python bindings for PARDISO/MUMPS not researched" | pydiso 0.3.1 (MIT, win wheels). MUMPS is conda-forge only on Windows. | opus-13 |
| synthesis s10; opus-08 | Gmsh "GPL-2+ with exception" | PyPI 5.0.0 metadata says AGPLv3+. LICENSE.txt says GPL-2+, with a narrow exception for named libraries. Unresolved; read LICENSE in the 5.0.0 wheel. Private use makes it moot for now. | [9] |
| opus-11 s3.1 | OCCT parallel STEP transfer "not in any official version" (Aug 2025 source) | A 16-month-old source. Recheck against OCCT 8.0.2. | (U) |

**Hype or overreach.**
- "Nobody ships local, GPU-first, MCP-native FEA" (deck landscape, synthesis s1): this is an absence claim from one search. Say "we found no product that...".
- "The clearest gap in the market" and "clearest differentiator" (deck pain, fable-02): a private tool does not compete. Say "why the owner wants it".
- "In minutes ... both RTX A6000s" (deck goal): the time is an estimate, and machine B has one GPU.

### A3. Spot-check of 15 load-bearing claims (2026-12-19)

| # | Claim | Verdict | Note | Source |
|---|---|---|---|---|
| 1 | A6000: FP64 = 1/64 of FP32 (about 0.6 TFLOPS); 38.7 TFLOPS FP32; 768 GB/s; 48 GB | Confirmed | The datasheet gives no FP64 figure; the CUDA guide gives 64:1 for CC 8.6 | [1] |
| 2 | nvidia-cudss-cu13 1.0.0.35 has a win_amd64 wheel (2026-10-22); nvmath-python 1.1.0 win wheels; cu13 extra pulls cuDSS | Confirmed | cuDSS is proprietary; samples are Apache-2.0 | [2] |
| 3 | cuDSS mixed precision = FP32 factor + FP64 refinement | Partly | Downcast stores FP32 factors after an FP64 factorization. FP64 emulation is not excluded on sm_86 but not promised either. | [3] |
| 4 | Gmsh 5.0.0 released 2026-12-18; license | Date confirmed; license conflicting | LICENSE.txt says GPL-2+; PyPI says AGPLv3+ | [9] |
| 5 | Gmsh 5 throughput (5.2M tets/s, 9.0M P2 in 10.1 s) | Not verifiable on gmsh.info | Paper only (M2 Max) | opus-08 [3] |
| 6 | CalculiX 2.24: date, features, no Riks | Confirmed | Manual 10 Nov, files 22 Nov; 0 hits for "Riks" in the manual | [4] |
| 7 | MultiSolver v2.24-ms-0.2: Windows zip, 624/635 decks, 716k eq MUMPS 52.6 s vs PARDISO 59.5 s | Confirmed | Ryzen 5 5600, 6 threads; SPOOLES 252.6 s | [5] |
| 8 | ccx-cudss 7.9x, 2 silent wrong results | Mostly | CPU-PaStiX baseline; wrong results on a P100 by a third party | [5] |
| 9 | CUDA 13.5 needs R620; 597.06 = R595 / CUDA 13.2; R620 U2 = 621.24 | First two confirmed; third wrong | Latest is 621.47 | [6][7] |
| 10 | warp-lang 1.20.1: win wheel, CUDA 13.4, R580+, sm_75+, P2 tets | Confirmed | Wheel 135.8 MB | [15] |
| 11 | fastmcp 4.2.10 [tasks]; mcp 2.4.0 | Confirmed | The 8 KB fastmcp wheel is a meta-package; the extra pulls fastmcp-tasks 4.2.10 | [16] |
| 12 | MCP 2026-07-28: stateless, tasks as the `io.modelcontextprotocol/tasks` extension | Confirmed | Uses `server/discover`; no handshake | [8] |
| 13 | Claude Code limits: 10k-token warning, 25k-token cap, 50k chars to disk, 16 MiB; auto-background at 2 min; idle 5/30 min | Confirmed | Plus `anthropic/maxResultSizeChars` up to 500k; task floor 2.1.331 for the desktop app | [8] |
| 14 | NAFEMS LE1 92.7, LE10 -5.38, LE11 -105 MPa | Confirmed | LE11 is axial (sigma_zz); FV52 in fable-01 is wrong | [10][11] |
| 15 | FluidX3D non-commercial, v3.9; OpenCourant AGPL-3, Windows since 2026-10-06 | Confirmed | FluidX3D v3.9 is dated 15 Nov 2026; OpenRadioss discontinued 1 Oct 2026 | [12][13] |

Also confirmed: COMSOL "2027" exists (after 6.4) and ships an MCP server; Fusion token counts; local solving ended September 2022 [14].

## 3. Part B: verification and validation foundation

### 3.1 Verdict table

| Component | Verdict | License | Best-in-class evidence | Customizability | Windows | Last release | Pin |
|---|---|---|---|---|---|---|---|
| CalculiX test decks (`ccx_2.24.test.tar.bz2`) | Keep, as the regression oracle for our ccx build | GPL-2+ | Shipped with the reference solver. Every deck has `.dat.ref`/`.frd.ref` | Plain `.inp`; port the `compare` script to Python with explicit tolerances | Decks are platform-neutral; the bash `compare` script is not | 2.24 (Nov 2026) | Tarball SHA256 |
| code_aster validation cases (`astest`, V-docs) | Add, as the main free benchmark library | Tests GPL; V-docs GNU FDL | Large EDF-maintained set with analytical or reference targets in each V-doc | `.comm` files are Python; we re-model the cases, not run code_aster | Docs are fine; code_aster itself has no official Windows build | 17.x (U) | Doc IDs per test |
| Sandia Sierra/SM Verification Tests Manual | Add, for large deformation and explicit | Public SAND report | Each test has setup, analytic solution and comparison | Re-model in build123d | n/a | v5.24, Mar 2025 | Report number |
| NAFEMS TNSB (P18), R0015, R0081, R0049 | The owner decides (paid): buy R0081 at least | NAFEMS copyright; use privately, don't redistribute | The industry-standard targets | Re-enter targets with citations | n/a | 1990-2001 | Doc IDs |
| MacNeal-Harder 1985 | Add selected cases (solid patch test; near-incompressible thick cylinder) | Elsevier paper (paywalled, U) | The classic element-accuracy set | Re-model | n/a | 1985 | DOI |
| Ansys VM, Abaqus Benchmarks | Citation trail only | Proprietary manuals | They point to primary textbooks | Rebuild from Timoshenko or Roark, cite the textbook | n/a | n/a | - |
| MMS harness (SymPy) | Add, as the core of code verification | SymPy BSD-3 | Roache; Salari-Knupp; ASME V&V 10 | Fully ours | Yes | - | sympy via uv.lock |
| pytest + pytest-regressions + hypothesis | Keep/Add, as the runner | MIT / MIT / MPL-2.0 | De facto standard; `ndarrays_regression` has per-field rtol/atol | Plugins, fixtures, markers | Yes | pytest-regressions 3.0.0 (2026-12-15); hypothesis 6.177.1 (2026-12-17) | lock |
| asv or pytest-benchmark | Add asv for the GPU solver's history across commits | BSD-3 / BSD-2 | asv is used by NumPy and SciPy | Yes | Yes | asv 0.6.6 (2026-06-27); pytest-benchmark 5.3.1 | lock |
| git-lfs | Add, for reference arrays and `.frd` files | MIT | Standard | n/a | Yes | (U) | - |

### 3.2 Challengers considered

- **Benchmark source:**
  - NAFEMS is the gold standard, but paid (about GBP 45 for TNSB as a non-member, about GBP 75 for R0081; membership from GBP 690 a year) [17]. Its target values are widely reproduced in public vendor manuals, which is enough to check our numbers, but cite NAFEMS.
  - code_aster wins on free breadth: its V-docs are GNU FDL and its tests are GPL [18].
  - CalculiX decks win for regression of the reference solver itself.
  - Sandia's manual wins for explicit and finite-strain cases [19].
- **MMS tooling:** an in-house SymPy module (about 100 lines, readable) beats MOOSE's `mms` package (tied to MOOSE) and FDA's MMS tool.
- **Runner:** pytest beats CTest (C++-centric) and MOOSE TestHarness (Linux, MOOSE-specific). Numeric comparisons go through pytest-regressions, with tolerances per field.
- **Performance history:** asv beats pytest-benchmark for tracking across commits; pytest-benchmark is enough for a CI "fails above 15%" gate.

### 3.3 Method of manufactured solutions

**What it proves.** The discretized operator converges to the PDE at the design order. It catches wrong terms that still look plausible, such as wrong midside-node weights. References: Roache 2002; Salari and Knupp, SAND2000-1444 (free) [20]; Oberkampf and Roy (2nd ed. 2025).

**Recipe for elasticity and heat:**
1. Choose a smooth manufactured field that TET10 cannot reproduce exactly. For example, u_i = A sin(k x) cos(k y) e^(z/L), with k chosen so a coarse mesh has about 2-3 elements per wavelength.
2. Use SymPy to derive the body force f = -div sigma(u) and the tractions t = sigma n on Neumann faces. For heat: Q = -div(k grad T).
3. Impose exact Dirichlet values at boundary nodes, including the midside nodes.
4. Integrate consistent nodal loads in Python with a high-order tet rule. Write them as `*CLOAD` (or `*CFLUX`) for CalculiX, and feed the same vector to our solver. The two codes then differ only in the operator.
   - Never lump a body force onto TET10 nodes by hand: the consistent vertex loads are negative.
5. Solve on 4 or more nested or uniformly scaled meshes (build123d cube or curved block plus Gmsh size factor h, h/2, ...). Compute the L2 displacement error and the energy-norm error.
6. Expected TET10 rates: L2 displacement about 3, energy norm about 2. Pass if the observed order on the three finest meshes is within 0.2 of design (suggested).

**Where MMS does not fit, and what replaces it:**
- **Eigenproblems:** use analytic spectra (Euler column, simply supported beam and plate, free-free block: six zero modes) and check the eigenvalue convergence rate (about 4 for TET10, E).
- **Plasticity:** use single-material-point strain paths against closed-form return mapping, and the elastic-perfectly-plastic thick cylinder.
- **Contact:** use the contact patch test, then Hertz.
- **Explicit dynamics:** use wave speed and energy balance.

### 3.4 Regression tooling and test structure

**Folder layout** (suggested): `verify/{patch, mms, analytic, crosscode, aster, nafems_private, perf}/`, with one target file `verify/targets.yaml`. Each entry holds a value, the component and axes, a unit, the source and a tolerance.

**Geometry:**
- Each benchmark is a build123d script, not a stored STEP. The test generates the STEP and runs the real import path: the geometry gate, face rules and units. That fits the owner's test-geometry decision.
- SolidCraft and Fusion STEP files join later as "messy STEP" cases.

**Tiers** (suggested):
- **T0, every commit:** under 2 min.
  - Patch tests, MMS on coarse meshes, the ccx smoke deck, 10 analytic cases.
  - Schema and contract tests: CLI and MCP give the same results.
  - Hypothesis invariants: rigid-body motion gives zero stress, K is symmetric, reactions balance.
- **T1, nightly:**
  - The full CalculiX deck suite. The 11 MultiSolver failures are a known-failure list, so a new failure or a new pass alerts.
  - code_aster and NAFEMS-type cases; MMS rate studies.
  - Same-mesh cross-code checks.
- **T2, weekly and on both machines:**
  - Performance history (asv).
  - The quick-vs-accurate dial calibration: does quick mode rank the options like accurate mode, and is the stated band honest?

**Cross-code rule:**
- On the same mesh, with the same element formulation, our solver must match CalculiX to about 1e-6 relative after FP64 refinement.
- "Same formulation" means the same integration rule, consistent mass and the same pressure-load distribution. Pin these to C3D10's conventions first (U), or the comparison measures formulation, not bugs.
- Against analytic targets, the tolerance is discretization error, not solver error.

**Per-run solution gates** (already in the synthesis; suggested values):
- FP64 relative residual <= 1e-8; equilibrium within 0.1%.
- Three-grid GCI with Fs = 1.25 (two-grid: Fs = 3).
- Singularity detection; element quality.

### 3.5 V&V set by study type, in the agreed build order

Targets are from published sources. Tolerances are suggestions (displacement 1%, frequency 2%, buckling 3%, stress 5% warn / 10% fail).

| Build step | Code verification | Benchmarks (target) | Cross-code | Notes |
|---|---|---|---|---|
| 1 Static stress | Solid patch test (exact to 1e-10); elastic MMS, rates 3 and 2 | LE1 axial stress at D = 92.7 MPa; LE10 sigma_yy at D = -5.38 MPa; Lame thick cylinder; Kirsch hole (Kt -> 3 with a wide plate); cantilever PL^3/3EI; MacNeal-Harder thick cylinder at nu = 0.4999 (locking check); code_aster SSLV cases | All C3D10 ccx decks; ours vs ccx on the same mesh | The gate for the GPU solver taking over |
| 2 Buckling + modal | Eigen convergence rate; free-free block gives 6 zero modes and the total mass | FV52: 3 rigid modes, then 45.897, 109.44 (x2), 167.89, 193.59, 206.19 (x2) Hz; FV32: 44.623, 130.03, 162.70, 246.05, 379.90, 391.44 Hz; Euler column pi^2 EI/(KL)^2; plate buckling (Timoshenko-Gere) | ccx `*FREQUENCY` and `*BUCKLE` on the same mesh; MAC >= 0.99 | Report effective mass |
| 3 Thermal, then thermal stress | Heat MMS (rates 3 and 2); 1D slab, fin | NAFEMS T1-T4 if bought (T4 point E = 18.25 C, U); LE11 axial stress at A = -105 MPa; free expansion gives zero stress; constrained bar sigma = -E alpha dT | ccx `*HEAT TRANSFER`, then one-way to static | Reference temperature is the top user error |
| 4a Plasticity | Material-point strain paths vs closed-form return mapping | Elastic-perfectly-plastic thick cylinder (Hill); NAFEMS NL1-type paths (R0049 if bought) | ccx only (stays the engine) | Note: the published NL7B target is about 17% high (R0030) |
| 4b Large deformation | Rigid rotation gives zero strain (objectivity) | Cantilever with end moment rolling into a circle; Sandia finite-strain cases | ccx NLGEOM | ccx has no Riks: use displacement control for snap-through |
| 4c Contact | Contact patch test | Hertz (sphere or cylinder); NAFEMS R0081 CGS-1..10 (buy) | ccx face-to-face vs node-to-face | Contact is the long pole |
| 5 Quasi-static event | History equality step by step | Load-unload residual stress (autofrettage, closed form) | ccx implicit | - |
| 6 Dynamic event | Bar wave speed c = sqrt(E/rho); energy balance; critical time step | Sandia explicit cases; Taylor bar; OpenCourant qa-tests | OpenCourant vs ccx `*DYNAMIC, EXPLICIT` | AGPL is fine privately |
| 7 Electronics cooling | Laminar duct Nu = 3.66 / 4.36 (U) | Flat-plate correlations (U) | OpenFOAM chtMultiRegionFoam tutorials | Not researched in depth |

**Validation** (against physical tests) is a separate later layer. The owner's own measured parts, such as a strain-gauged bracket or a tap-test frequency, are the only true validation data. Record them in the same `targets.yaml` with their uncertainty. NASA-STD-7009B (free) gives the credibility framework; ASME V&V 10-2019 (about USD 72) is optional [21].

## 4. What the build needs on day 1 from this layer

1. `verify/targets.yaml` with LE1, LE10, LE11 (axial), FV32, FV52, Euler, the cantilever and Lame, using the corrected values above.
2. A build123d script for each of: a cantilever bar, a cube (MMS and patch), LE1 as a 3D slab and LE10. Generate STEP, then run the geometry gate.
3. Smoke test V0:
   - The patch test on CalculiX C3D10 (MultiSolver 0.2 zip, SHA256 recorded) reproduces the linear field to 1e-10 relative.
   - The cantilever is within 2% of PL^3/3EI.
   - LE10 is within 5% of -5.38 MPa on a converged mesh.
   - All run through `fea verify --tier T0 --json`, so the CLI path is exercised from day 1.
4. Download `ccx_2.24.test.tar.bz2` (hash it), count the decks, and run them through the MultiSolver build to fix the known-failure list.
5. The owner decides: buy NAFEMS R0081 (and optionally TNSB/R0015) now, or rely on public restatements and code_aster until contact work starts.

## 5. Sources

1. NVIDIA RTX A6000 datasheet, https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a6000-datasheet.pdf ; CUDA guide, compute capabilities, https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
2. https://pypi.org/pypi/nvidia-cudss-cu13/json ; https://pypi.org/pypi/nvmath-python/1.1.0/json
3. https://docs.nvidia.com/cuda/cudss/latest/types.html ; https://docs.nvidia.com/cuda/cudss/latest/license.html
4. http://www.dhondt.de/new_calc.htm ; http://www.dhondt.de/ccx_2.24.pdf (no Riks)
5. https://github.com/carlomontec/CalculiX-CrunchiX-MultiSolver/releases ; https://calculix.discourse.group/t/4387 ; https://calculix.discourse.group/t/4406 ; https://github.com/EastElectricSRL/ccx-cudss
6. https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/ (13.5 -> R620, 13.2 -> R595, minor-version compatibility from R580)
7. NVIDIA driver lookup for the RTX A6000, Windows 11 (597.06 = R595 U8; R620 U1 621.14, U3 621.40, U4 621.47)
8. https://modelcontextprotocol.io/specification/ and /extensions/tasks/overview ; https://code.claude.com/docs/en/mcp ; https://raw.githubusercontent.com/anthropics/claude-code/main/CHANGELOG.md
9. https://gmsh.info/ ; https://gmsh.info/LICENSE.txt ; https://gmsh.info/CHANGELOG.txt ; https://pypi.org/pypi/gmsh/5.0.0/json
10. https://help.altair.com/hwsolvers/os/topics/solvers/os/nafems_test_problem_le1_r.htm (and le10, le11) ; doc.comsol.com/6.4 elliptic membrane and thick plate models ; abaqus-docs.mit.edu LE11 (sigma_zz)
11. help.altair.com FV52 and FV32 verification pages (NAFEMS R0015 targets)
12. https://github.com/ProjectPhysX/FluidX3D (LICENSE.md, v3.9, 15 Nov 2026)
13. https://opencourant.org ; https://github.com/OpenCourant/OpenCourant
14. Autodesk Fusion help (token table) ; autodesk.com Flex rate sheet (2021) ; Autodesk blog on moving solves to the cloud (Aug 2022)
15. https://pypi.org/pypi/warp-lang/1.20.1/json ; https://github.com/NVIDIA/warp
16. https://pypi.org/pypi/fastmcp/4.2.10/json ; https://pypi.org/pypi/mcp/2.4.0/json
17. https://nafems.org/publications/resource_center/p18 ; /r0015 ; /r0081 ; /r0049 ; /r0030 ; /r0024
18. https://www.edf.fr (code_aster: free software, tests and documentation) ; code_aster V-doc example (GNU FDL notice)
19. https://www.sandia.gov/research/publications/details/sierra-solidmechanics-verification-tests-manual-v-5-24-2025-03-24/ ; https://www.osti.gov/servlets/purl/1763560
20. https://www.osti.gov/biblio/759450 (SAND2000-1444) ; https://mooseframework.inl.gov/python/mms.html
21. https://standards.nasa.gov (NASA-STD-7009B, 2024) ; https://www.asme.org (V&V 10-2019, V&V 10.1)
22. Tooling: https://pypi.org/project/pytest-regressions/ ; https://pypi.org/project/hypothesis/ ; https://pypi.org/project/asv/ ; https://pypi.org/project/pytest-benchmark/
