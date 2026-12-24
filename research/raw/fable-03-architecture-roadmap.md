# System architecture, technology stack, licensing policy, testing strategy and phased roadmap for an MCP-first, GPU-accelerated desktop FEA app on Windows

Research date: 2026-12-18. Agent: fable-03. All version numbers and license names below were checked against primary sources today unless marked "unverified" or "inference".

## 1. Executive summary

- Recommended stack (high confidence): a three-process desktop app. (1) A thin Tauri 2 shell (Rust, MIT/Apache-2.0, current stable 2.13.1 released 2026-12-12) hosting a TypeScript web UI in WebView2; (2) a long-lived Python "engine" daemon that is the MCP server (Streamable HTTP on 127.0.0.1), the UI's API and the job scheduler; (3) short-lived solver worker processes (Python + NVIDIA Warp + CuPy + cuDSS) that own the GPU contexts. Everything the UI can do goes through the same engine API that Claude uses.
- Python for the engine and solver glue, Warp for GPU kernels, cuDSS for sparse direct solves (high confidence on licensing and platform fit, medium on performance until the spike measures it). Warp is Apache-2.0, needs Python 3.11+, and its Windows wheels (CUDA 13.4) need only an R580+ driver (owner has 597.x) and a Turing-or-newer GPU; no CUDA toolkit install. Avoid a Rust or C++ solver core for v1: cudarc has no safe cuSPARSE layer and, as far as I found, no cuDSS binding.
- Connect Claude Code over HTTP, not stdio (high confidence). `claude mcp add --transport http fea http://127.0.0.1:<port>/mcp` works for localhost servers; MCP 2026-07-28 made the protocol stateless, so one daemon shared by the GUI and any number of Claude sessions is the natural topology. Implement the MCP tasks extension: Claude Code auto-backgrounds calls after 2 minutes and fails idle HTTP calls after 5.
- Licensing policy (high confidence on facts, medium on legal reading; not legal advice): permissive core (Warp, CuPy, MFEM, PETSc, VTK, HDF5, DuckDB, Tauri, MCP SDKs); LGPL components (OCCT 8.0.2, Netgen) only as replaceable DLLs with notices; GPL tools (Gmsh 5.0.0, CalculiX) only as separate executables talking through files and simple JSON. Gmsh's site says closed-source integration requires a commercial license and its Python API wraps the GPL library, so `import gmsh` in the shipped app is linking. Cleanest route: an open-source GPL "mesher worker" executable the proprietary engine invokes.
- Data model (high confidence): project directory, agent-written declarative `study.yaml`, SQLite catalog, VTKHDF (HDF5) fields per run with the static-mesh optimization, Parquet sweep tables queried through DuckDB. A 1M-node tet10 run is about 130 MB of float64 fields plus 50 MB of mesh (my arithmetic); a 20-point sweep is 2.5-3.5 GB in float64, so store fields in float32 and keep summaries separately.
- Testing (high confidence): analytical benchmarks, public NAFEMS targets (LE10 sigma_yy = 5.38 MPa at point D), cross-solver goldens against CalculiX as a subprocess, and a timed performance suite; GPU tests on the workstation as a self-hosted GitHub Actions runner, private repo only.
- Roadmap (medium confidence on effort): 2-week spike on the three riskiest assumptions (GA102 FP64 direct solve versus the 64-core CPU, WebView2 rendering of a 2M-DOF mesh, Claude Code round-trip through MCP tasks); v0.1 at week 8 (linear static + modal thickness sweep end to end); v0.5 at month 5 (thermal, thermal stress, buckling, installer, verification suite); v1.0 at month 8-9 (nonlinear and quasi-static). Explicit dynamics and electronics cooling are post-1.0.
- Top risks: GA102's 1/32-rate FP64 (kill criterion in the spike); GPL contamination via Gmsh; MCP churn (the July 2026 rewrite deprecated several features; Claude Code gates tasks and events on protocol 2026-07-28); Windows sidecar lifecycle (PyInstaller onefile orphans, stale sidecars on reinstall); Tauri 3 alphas already shipping, so pin Tauri 2.

## 2. Findings by key question

### 2.1 Language and runtime per layer

Takeaway: Python engine + Warp/CuPy/cuDSS solver, Tauri 2 + TypeScript UI, Rust only in the shell. This maximizes AI-agent coding velocity (Python and TypeScript are the two languages coding agents are strongest in, an opinion but a widely shared one), reuses the Python-first mesh/solver ecosystem, and still gives GPU performance through compiled kernels.

Solver core options:

- Python + NVIDIA Warp. Warp JIT-compiles Python functions to CPU or CUDA kernels; pre-built wheels statically link NVRTC, the CUDA runtime, nvPTXCompiler and nvJitLink, so only the driver is needed [3]. Apache-2.0, with the bundled NVIDIA CUDA components and libmathdx under the NVIDIA Software License Agreement [3] (heise reported the move to Apache 2.0 followed community criticism of earlier terms [53]). Warp 1.20.0 (2026-11-30) added a reusable `KrylovSolve` (CG, CR, BiCGSTAB, GMRES, CUDA-graph replay), `wp.tile_lu()`/`wp.tile_ldlt()` for float32 and float64 tiles and adaptive-grid FEM spaces; 1.19.0 added reusable BSR sparsity mappings and FSAI/block-Jacobi preconditioners; `warp.fem` and BSR matrices support float64; Python 3.10 was dropped in 1.20 [4].
- cuDSS 1.0.0 for direct sparse solves: real/complex general, symmetric and positive-definite matrices; single, double and experimental double-double precision; multi-GPU single-node mode; hybrid host/device memory and execution modes; Windows x86_64 supported [5]. The license is the "LICENSE AGREEMENT FOR NVIDIA MATH LIBRARIES SOFTWARE DEVELOPMENT KITS": you may distribute the binaries "as incorporated into a software application" provided the application has "material additional functionality" and the SDK portions are accessed only by your application; the SDK is licensed for use only on systems with NVIDIA GPUs [6].
- CuPy for GPU arrays and cuSPARSE/cuSOLVER glue: wheels `cupy-cuda12x` and `cupy-cuda13x`, CUDA 12.0-13.5, Python 3.11-3.15, Windows wheels available; the `[ctk]` extra installs the CUDA components as pip wheels so no system toolkit is needed [7]. MIT-style license, copyright Preferred Networks [8].
- Rust core: cudarc 0.19.x wraps cuBLAS, cuSPARSE, cuSOLVER and more, supports CUDA 11.4-13.0, but cuSPARSE has only the unsafe `result`/`sys` layers, no safe API [41]. I found no Rust cuDSS binding (gap: not searched exhaustively). Verdict: avoid for v1.
- C++ (MFEM, deal.II, etc.): MFEM is BSD-3 with CUDA, HIP, RAJA and OCCA backends since 4.0 [26]; PETSc is 2-clause BSD and explicitly excludes `--download-package` third-party code from its license [27]. These are credible building blocks for the solver agent to weigh, but a C++ core plus Python bindings plus Windows CUDA builds is the slowest path for one developer. Opinion.

UI shell options (see table in section 3):

- Tauri 2: stable 2.13.1 (2026-12-12); 3.0.0-alpha.7 was published 2026-12-13 [11][12]. Windows bundles are NSIS `-setup.exe` or WiX `.msi`; WebView2 is part of Windows 10/11, and the default `downloadBootstrapper` adds 0 MB while `offlineInstaller` adds about 127 MB and `fixedRuntime` about 180 MB [10]. Sidecars are declared in `bundle.externalBin`, must carry a `-$TARGET_TRIPLE` suffix, and are spawned through `tauri-plugin-shell` with stdout/stderr events and stdin writes; the docs name "Python CLI applications or API servers bundled using pyinstaller" as the common case [9]. A 6-month experience report: largest app under 10 MB, 2-3 months of Rust friction for newcomers, 30-60 s Rust recompiles, "command failed" errors needing explicit error serialization, but a capabilities system and IPC that worked well [15].
- Electron 45.8.2 (2026-12-17, Chromium 156, Node 24.24) [18]: measured installer gaps range from 323 MB vs 57 MB to 244 MiB vs 8.6 MiB, memory gaps from small (128 vs 109 MB) to large (409 vs 172 MB) [16][17]. Our heavy code lives in the Python sidecar anyway, so Electron's only advantage (no Rust) buys little and a second bundled browser costs a lot.
- Qt/PySide6 (LGPL-3): dynamically linked apps may stay proprietary but must ship the LGPL text, give notice, provide library source and allow relinking; static linking may pull the app under the LGPL; some add-on modules are GPL/commercial only [36]. Workable, but weaker for 3D web rendering and for AI-generated UI code (opinion).
- PyTauri (Python bindings for Tauri, Apache-2.0, 0.8.0 on 2025-09-01, community project) avoids Rust entirely but is small [42]; a fallback if the Rust shell drags.

Packaging the Python engine: PyInstaller 6.22.3 is tested on Windows and is not a cross-compiler [43]. Prefer onedir over onefile: a 2026 experience report shows the onefile launcher spawns the real Python as a child, so Tauri's tracked PID is the launcher and `child.kill()` orphans the server, which keeps its port; three PRs of tree kills (`taskkill /F /T`), port checks and `prevent_exit()` still left orphans [44]. Tauri issue 15134 adds that NSIS did not replace a PyInstaller sidecar on same-version reinstall; `installerHooks` can kill running processes first [13]. The alternative is shipping a uv-managed python-build-standalone tree ("self-contained, highly-portable", Windows supported, pinned via `.python-version`) [45]; simpler to reason about but less trodden. Recommendation: PyInstaller onedir in v0.1 plus a Windows Job Object so the OS kills the whole tree when the shell dies (my suggestion), re-evaluate the uv-tree route in v0.5, and verify PyInstaller's own license (GPL with bootloader exception, from memory, unverified) before shipping.

What to avoid: Electron; a Rust/C++ solver core in v1; PyInstaller onefile; `import gmsh` in the proprietary process; Tauri 3 alphas; Python 3.10 (Warp dropped it).

### 2.2 Process model, IPC, crash isolation, GPU contexts, Claude Code connection

Takeaway: one engine daemon owns state and the MCP endpoint; solvers run in child processes; the GUI is a client; Claude Code attaches over Streamable HTTP.

- Process A, shell (Tauri, Rust): window, UI, starting and supervising the engine sidecar, tray icon, install/update. No domain state.
- Process B, engine (Python, uvicorn/Starlette): mounts the MCP Streamable HTTP endpoint at `/mcp` and the UI's REST + WebSocket at `/api` on one loopback port recorded in a lock file; owns the SQLite catalog; schedules jobs; writes results. FastMCP 4.x (4.2.10 on 2026-12-15) serves `subscriptions/listen` for 2026-07-28 connections, still speaks to "handshake-era (2025-11-25 and earlier)" clients, supports stdio and Streamable HTTP, has a `fastmcp-tasks` package, and since 4.2.9 rejects mismatched Host/Origin on loopback servers with HTTP 421 [39]. The official `mcp` package is 2.4.0 (2026-12-18), MIT, Python 3.11+, `MCPServer` API, stdio/Streamable HTTP/SSE; 2.0.0 shipped on 2026-07-28, the day of the spec revision (inference: v2 targets it) [37][38].
- Processes C..N, solver workers: one Python process per job, each with its own CUDA context (standard CUDA behaviour; no MPS on Windows, not re-verified), pinned with `CUDA_VISIBLE_DEVICES`; two A6000s give two concurrent GPU jobs while meshing runs on CPU workers. A CUDA fault kills one run, not the app. Workers talk to the engine through files in the run directory plus a line-delimited JSON progress stream on stdout.
- GPL tools (Gmsh, CalculiX) are additional subprocess types with file-only interfaces (section 2.5).
- WDDM versus TCC: on Windows the display driver model imposes a watchdog timeout on long kernels and launch overhead; `nvidia-smi -g <id> -dm 1` switches a supported professional GPU to TCC after a reboot, and cannot be used on the GPU driving the display [48]. A forum user runs two RTX A6000s in TCC with a third card for display after disabling IOMMU [48b]. Optional optimization: put the non-display A6000 in TCC in the spike and measure. Unverified whether the owner's display is on one of the A6000s.
- Claude Code connection: stdio, HTTP (recommended) and deprecated SSE; `claude mcp add --transport http <name> <url>`; scopes local, project (`.mcp.json`, prompts for approval) and user [2]; a vendor guide registers a localhost server exactly this way [49]. Limits that shape tool design: 25,000-token output cap (`MAX_MCP_OUTPUT_TOKENS`), 50,000-character persist-to-disk threshold raisable per tool via `_meta["anthropic/maxResultSizeChars"]` up to 500,000, 16 MiB HTTP response cap, descriptions cut at 4,096 characters (16,384 via tool search), tool names over 128 characters dropped, PNG/JPEG/GIF/WebP results shown inline, resources addressable as `@server:uri` [2]. Long calls: "An MCP tool call in the main conversation that runs past two minutes moves to a background task"; idle HTTP calls fail after 5 minutes (30 for stdio) unless the server reports progress; per-server `timeout` caps the whole call; MCP tasks (v2.1.304) require protocol 2026-07-28 and a server that answers `tools/call` with `resultType: "task"` and serves `tasks/get` polls (250-30000 ms, default 2000) [2]. MCP events (v2.1.345, beta) push server events into a running session, with prompt-injection warnings [2].
- Why HTTP rather than a stdio proxy: 2026-07-28 removed sessions and the initialize handshake; "servers that need cross-call state use explicit, server-minted handles passed as ordinary tool arguments" [1], which is exactly our `project_id`/`study_id`/`run_id` model. A `fea mcp` stdio launcher that starts the engine if needed and proxies is a convenience only; on Windows Claude Code closes stdin and ends the process tree 300 ms later at shutdown [2], so the proxy must never own the engine's lifetime.
- Spec churn to design for: tasks moved to an extension, server-initiated requests replaced by multi-round-trip `input_required` results, Roots/Sampling/Logging deprecated, SSE resumability removed, deterministic tool order and `ttlMs`/`cacheScope` requested [1]. Keep the MCP layer thin over an internal service API.

### 2.3 Data model and canonical formats

Takeaway: declarative study files the agent writes, content-addressed runs, VTKHDF fields, Parquet scalars, SQLite catalog.

Entities: Project (directory, units, geometry sources) -> Geometry (STEP or Fusion export; sha256; OCCT topology summary) -> Study (type; materials; BCs and loads on named faces/bodies; mesh settings; parameters with ranges; requested outputs) -> Run (resolved parameter values, mesh hash, solver settings, timings, status, summary scalars) -> Sweep (ordered runs plus design table). The agent writes `study.yaml`, validated by a JSON Schema the MCP tool also exposes; the engine writes `run.lock.json` (engine and solver versions, GPU and driver, mesh hash, precision, tolerances), so a run ID is the hash of (study spec, geometry hash, engine version) and provenance is a graph in SQLite.

Formats:

- Fields: VTKHDF. Kitware's November 2025 status update: unstructured, composite and temporal data are supported by reader and writer, with "static mesh support" so geometry is cached between steps when only fields change, readable in ParaView 6.0, and "much easier to write than previous VTK formats" because it can be written with plain HDF5 (h5py) without VTK [30]. VTKHDF time steps live in a `Steps` group with `NSteps` and `Values` (forum sources). This covers static sweeps (one file per run, or one temporal file with the static mesh for a sweep over loads) and transient thermal. HDF5 is 3-clause BSD [29]. XDMF+HDF5 is an older alternative I did not research in depth; VTU/XML stays as an export format only.
- Sweep scalars and probes: Parquet tables queried in-process with DuckDB (MIT; "deploy it in-process within your client application") [32]. Zarr v3 (zarr-python 3.0, January 2025, with sharding) is a fine chunked alternative but adds nothing over HDF5 for a local single-user app [31].
- Catalog: SQLite (standard library, zero dependencies; standard fact, not re-verified).

Sizes (my arithmetic, N = 1e6 nodes, about 0.7e6 tet10 elements): displacement 3x8 B x N = 24 MB; stress 6 components 48 MB; strain 48 MB; von Mises 8 MB; total about 128 MB float64 per static run; mesh coordinates 24 MB plus connectivity about 28 MB. A 20-run thickness sweep is about 2.5 GB in float64 with remeshing per run, or about 1.3 GB in float32; 10 modes add 240 MB per run; a 100-step transient thermal field is 800 MB per run in float64. Policy: write fields in float32 with HDF5 chunking and compression, keep summaries (max stress, deflection, first mode, safety factor, probe values) in Parquet, and let the agent request full fields on demand; add a retention tool that drops fields but keeps summaries.

### 2.4 Testing and verification strategy

Takeaway: correctness tiers plus performance gates, all runnable locally with one command and in CI on the workstation.

- Tier 0, unit and patch tests: single-element stiffness against closed forms, patch tests for every element, rigid-body modes, symmetric positive-definite checks, unit conversion tests.
- Tier 1, analytical benchmarks with mesh-convergence assertions: Euler-Bernoulli and Timoshenko cantilevers, Lame thick cylinder, Kirsch plate with hole (stress concentration 3.0), simply supported beam natural frequencies, Euler column buckling load, 1D transient conduction (error-function solution). Each test records the convergence rate, not just the final error.
- Tier 2, NAFEMS public targets: LE10 "thick plate under pressure" targets sigma_yy = 5.38 MPa at point D (sign convention varies); Abaqus, Altair, COMSOL and the open-source Fino project publish results, and Fino publishes meshes [47]. The NAFEMS book is paid; targets for LE1, LE11, FV32 and the T-series are republished widely (unverified individually).
- Tier 3, cross-solver golden results: run CalculiX (GPL-2, separate executable [25]) on the same meshes in CI and store goldens with tolerance bands; detect drift when element formulations change. Goldens also protect the MCP contract: snapshot the `tools/list` output and each tool's JSON Schema.
- Tier 4, performance regression: fixed meshes (100k, 500k, 2M DOF) timed per phase (mesh, assemble, factor, solve, post) on the workstation, appended to a Parquet log, failing on more than 15 percent regression against the rolling median (my threshold). GitHub self-hosted runners support Windows 10/11 64-bit [46], but "should almost never be used for public repositories" because fork PRs can run arbitrary code; GitHub recommends ephemeral JIT runners [46b]. Keep the repo private, or run the GPU suite from a local `just verify` command and a nightly job.
- Tier 5, agent end-to-end: the `mcp` package's `Client` drives the thickness-sweep hero workflow against a running engine and asserts the summary table; UI smoke test via tauri-driver (compatibility with Tauri 2.13 unverified).

### 2.5 Licensing architecture

Takeaway: three tiers with a hard rule that GPL code runs only in separate executables with file-based interfaces. Not legal advice.

Facts per component:

- Permissive: Warp Apache-2.0 [3]; CuPy MIT-style [8]; MFEM BSD-3 [26]; PETSc BSD-2 [27]; VTK three-condition BSD text (file does not name BSD-3 but matches it) [28]; HDF5 3-clause BSD [29]; DuckDB MIT [32]; Tauri MIT or Apache-2.0 [11]; mcp MIT [37]; rmcp Apache-2.0 [40]; cudarc (not checked); Zarr MIT (unverified).
- Weak copyleft: OCCT 8.0.2 is LGPL-2.1 with the "Open CASCADE exception (version 1.0)", allowing object code that incorporates OCCT header material under your own terms "provided that you give prominent notice in supporting documentation" [23]; Netgen LGPL-2.1 [24]; MUMPS CeCILL-C (LGPL-like, file-level copyleft; my characterization) with BSD and public-domain ordering parts [35]; Qt/PySide6 LGPL-3 [36]. Policy: dynamic linking only (replaceable DLLs or wheels), license texts shipped, prominent OCCT notice, library sources offered.
- Strong copyleft: Gmsh 5.0.0 (released 2026-12-18, new parallel 3D Delaunay mesher) is GPL-2-or-later "with an exception to allow for easier linking with external libraries", and the site states that integrating parts of Gmsh into closed-source software requires a commercial license [19][20]. A 2019 mailing-list thread (not an official ruling) notes the Python API wraps GPLv2 C++ routines while script-generation wrappers avoid linking [21]. CalculiX ccx is GPL-2 per upstream and Debian [25]. SuiteSparse is mixed: older Debian copyright files list CHOLMOD Core/Check/Cholesky/Partition as LGPL-2.1+ and Supernodal/Modify as GPL-2+, while the 15.8.1 copyright lists Supernodal as BSD-3; check the exact version you ship [33].
- Proprietary but redistributable: cuDSS and the NVIDIA CUDA components inside Warp wheels under the NVIDIA SDK agreements (conditions in 2.1) [3][6]; Intel oneMKL under the Intel Simplified Software License, which permits redistribution [34]. oneMKL on AMD: Intel's 2026 release notes acknowledge runtime errors on AMD hardware fixed in 2025.0.1, a forum thread reports a PARDISO factorization issue specific to AMD with Intel saying fixes are ongoing, and performance anecdotes conflict [34]. On a Threadripper, benchmark PARDISO against MUMPS and cuDSS before depending on it.

The GPL boundary: the FSF FAQ says pipes, sockets and command-line arguments "are communication mechanisms normally used between two separate programs", so modules communicating that way "normally are separate programs", with the caveat that "if the semantics of the communication are intimate enough, exchanging complex internal data structures" the parts may be one program [22]. Design rule: the proprietary engine writes a geometry file and a JSON mesh request, runs `fea-mesher` (an open-source, GPL-licensed executable that uses the Gmsh API), and reads back a standard mesh file (MSH or VTKHDF). No shared memory, no plugin loading, no Gmsh headers in the proprietary code. Publish `fea-mesher` publicly under GPL; that is both the safest reading and a small community contribution. If meshing needs tighter integration later, buy the Gmsh commercial license or move to Netgen (LGPL, dynamic link). CalculiX follows the same rule if used as a reference or interim nonlinear solver. Ship a `THIRD_PARTY_NOTICES.md` generated in CI from the dependency lock files.

### 2.6 Roadmap

Weeks 1-2, de-risking spike (kill criteria in brackets):

1. GPU solve: assemble 500k- and 2M-DOF tet10 cantilevers in Warp, factor with cuDSS in FP64 and in FP32 with iterative refinement on one A6000, compare with 64-thread MUMPS and PARDISO. [Kill: GPU FP64 less than 2x faster than CPU at 2M DOF means CPU-first solving, GPU for assembly, post-processing and rendering.]
2. Rendering: Tauri 2.13 + three.js WebGL2 on the 2M-DOF mesh with a colormap; check `navigator.gpu` (Tauri on Windows needed `--enable-unsafe-webgpu` via `additionalBrowserArgs` in 2023, default state unconfirmed [14]; Chromium has shipped WebGPU since 113 [50]). [Kill: below 30 fps after decimation means server-side offscreen rendering (PyVista/VTK) returning PNGs.]
3. Agent loop: FastMCP 4 engine with `define_study`, `run`, `get_summary` and a 5-minute fake job via the tasks extension; connect Claude Code over HTTP; confirm backgrounding, polling and image return.
4. Meshing: STEP -> Gmsh 5.0 subprocess -> tet10 at three sizes; time the parallel Delaunay on 64 cores.
5. Packaging: PyInstaller onedir sidecar in NSIS; install, run, kill, reinstall, uninstall cleanly; Job Object tree kill.

v0.1 (weeks 3-8): linear static and modal; STEP import; materials library; named-face selection; the hero workflow: sweep wall thickness, report max stress, deflection, first mode, safety factor; MCP tools: `create_project`, `import_geometry`, `define_study`, `mesh`, `solve`, `get_summary`, `probe`, `render` (PNG), `run_sweep`, `list_runs`, `read_field`; UI: 3D viewer, colormaps, probe, sweep table, run log. Effort: 6 weeks for one developer with agents (opinion).

v0.5 (weeks 9-20): steady and transient thermal, thermal stress, linear buckling; parametric geometry round-trip through the Fusion MCP server; comparison views; HTML/PDF report tool; auto-update; verification tiers 1-4 green; MCP events for run completion; THIRD_PARTY_NOTICES.

v1.0 (months 6-9): nonlinear static (large deformation, plasticity, frictional contact) and quasi-static events; contact is the long pole. Decision point at month 5: build nonlinear in Warp, or wrap CalculiX as a GPL subprocess backend for nonlinear while the native path matures. Post-1.0: explicit dynamics, electronics cooling (conjugate heat transfer with flow is a different solver class; be honest that it is a v2 topic), shape optimization.

Buy or adopt: meshing (Gmsh/Netgen), sparse solvers (cuDSS, MUMPS, PARDISO), formats (HDF5/VTKHDF, Parquet), rendering (three.js), MCP SDK (FastMCP/mcp), shell and installer (Tauri). Build: element library and assembly, study schema and validation, scheduler, results API, UI, MCP tool layer, verification suite.

### 2.7 Risk register

| # | Risk | Likelihood / impact | Mitigation |
|---|------|---------------------|------------|
| 1 | GA102 FP64 at 1/32 rate makes GPU direct solves slower than the 64-core CPU | Medium / high | Spike item 1; mixed precision with refinement; cuDSS hybrid mode; CPU fallback; GPU still wins on assembly and rendering |
| 2 | GPL contamination via Gmsh/CalculiX | Medium / high | Separate GPL executables with file interfaces; open-source `fea-mesher`; commercial Gmsh license as fallback |
| 3 | MCP protocol churn (2026-07-28 rewrite; Claude Code version gates) | High / medium | Thin MCP layer over internal API; FastMCP 4 or mcp 2.x pinned; contract snapshot tests |
| 4 | Long runs versus Claude Code timeouts | High / medium | Tasks extension; progress notifications; return handles fast; per-server timeout in `.mcp.json` |
| 5 | Sidecar lifecycle on Windows (orphans, stale binaries) | High / medium | Onedir; Job Objects; tree kill; port check; NSIS `installerHooks`; single-instance lock |
| 6 | Tauri 3 transition | Medium / low | Pin 2.13.x; keep Rust shell tiny |
| 7 | WebView2 cannot render large meshes fast | Medium / medium | Decimation and LOD; offscreen server rendering fallback |
| 8 | Nonlinear/contact scope explosion | High / high | Gate at month 5; CalculiX interim backend; ship v1 with explicit scope |
| 9 | Sweep storage growth | Medium / low | float32 fields, compression, summaries in Parquet, retention tool |
| 10 | Verification debt | Medium / high | Tiers 0-3 from v0.1; nightly GPU suite on the workstation |
| 11 | oneMKL on AMD | Medium / low | Benchmark MUMPS and cuDSS; do not hard-depend on PARDISO |
| 12 | Proprietary NVIDIA terms | Low / medium | Comply with distribution clauses; NVIDIA-only GPU path is acceptable for this owner |

## 3. Comparison tables

UI shell (Windows desktop, Python engine already required):

| Option | Version (date) | License | Installer size impact | Agent velocity | Verdict |
|--------|----------------|---------|-----------------------|----------------|---------|
| Tauri 2 + TS | 2.13.1 (2026-12-12) [11] | MIT/Apache-2.0 | ~10 MB shell, WebView2 in OS [10][15] | High (TS UI), Rust minimal | Recommended |
| Electron | 45.8.2 (2026-12-17) [18] | MIT | +150-300 MB [16][17] | High | Avoid: duplicate runtime |
| PySide6/Qt | not checked | LGPL-3 or commercial [36] | tens of MB | Medium | Fallback if one language is paramount |
| PyTauri | 0.8.0 (2025-09-01) [42] | Apache-2.0 | small | High (Python only) | Watch; small community |

Solver-layer language:

| Option | GPU access | Direct solver | Velocity | Verdict |
|--------|------------|---------------|----------|---------|
| Python + Warp + CuPy + cuDSS | Warp kernels, CuPy arrays [3][7] | cuDSS 1.0 [5] | High | Recommended |
| C++ (MFEM/PETSc) + bindings | CUDA backends [26] | via PETSc externals | Low for 1 dev | Later, if profiling demands |
| Rust (cudarc) | unsafe cuSPARSE only [41] | none found | Low | Avoid for v1 |

MCP server framework (Python):

| Option | Version (date) | Protocol | Notes |
|--------|----------------|----------|-------|
| FastMCP 4 | 4.2.10 (2026-12-15) [39] | 2026-07-28 and earlier | tasks package, events, loopback Host/Origin guard |
| mcp (official) | 2.4.0 (2026-12-18) [37] | v2 line (inference: 2026-07-28) | `MCPServer`, stdio/HTTP/SSE |
| rmcp (Rust) | 3.16.0 (2026-12-17) [40] | 2026-07-28 | only if the shell must serve MCP itself |

## 4. Risks, unknowns, and what to prototype first

Unknowns I could not close: WebGPU default state in current WebView2 (test `navigator.gpu` in the spike); whether an A6000 drives the owner's display (TCC eligibility); PyInstaller's license text; which protocol revision `mcp` 2.x implements (strong inference only); cudarc and Zarr license names; tauri-driver compatibility with Tauri 2.13; current SuiteSparse module licenses. Prototype in this order: GPU FP64 direct solve speed, WebView2 mesh rendering, the Claude Code tasks round-trip, packaging. These four cover every decision below.

## 5. Decisions for the owner

1. Engine language: Python with Warp/CuPy/cuDSS (recommended) versus a Rust or C++ core. Python wins on agent velocity, ecosystem (Gmsh SDK, h5py, PyVista, FastMCP) and zero-toolkit GPU wheels; the GPU work is compiled by Warp anyway. Revisit only if profiling shows Python overhead in assembly loops that Warp cannot absorb.
2. UI shell: Tauri 2 with a TypeScript/three.js front end (recommended) versus PySide6 versus Electron. Tauri gives the smallest installer and a clean sidecar model; the cost is a small Rust shell. PySide6 is the one-language alternative with LGPL obligations.
3. Meshing and GPL policy: GPL tools only as separate executables, with an open-source GPL `fea-mesher` wrapping Gmsh (recommended) versus buying a Gmsh commercial license versus Netgen in-process under LGPL. This decision is the only one with legal consequences; make it before writing any mesh code.
4. MCP topology: a persistent engine daemon on loopback Streamable HTTP shared by GUI and Claude (recommended) versus a stdio server launched per Claude session. The 2026-07-28 stateless protocol and Claude Code's HTTP support make the daemon simpler, and it is the only way the GUI and Claude see the same live state.

## 6. Sources

1. https://modelcontextprotocol.io/specification/2026-07-28/changelog - stateless MCP, no sessions, tasks extension, MRTR, deprecations.
2. https://code.claude.com/docs/en/mcp - transports, `claude mcp add`, scopes, output and description limits, 2-minute backgrounding, timeouts, MCP tasks and events, Windows stdio shutdown.
3. https://raw.githubusercontent.com/NVIDIA/warp/main/README.md - Warp Apache-2.0, Python 3.11+, CUDA 13.4 wheels, R580+ driver, bundled NVIDIA components.
4. https://nvidia.github.io/warp/latest/project/changelog.html - Warp 1.20.0 (2026-11-30) and prior features.
5. https://docs.nvidia.com/cuda/cudss/latest/index.html - cuDSS 1.0.0 capabilities, Windows support.
6. https://docs.nvidia.com/cuda/cudss/latest/license.html - NVIDIA Math Libraries SDK license, redistribution terms.
7. https://docs.cupy.dev/en/stable/install.html - CuPy CUDA/Python ranges, Windows wheels, `[ctk]` extra.
8. https://raw.githubusercontent.com/cupy/cupy/main/LICENSE - CuPy MIT-style text.
9. https://v2.tauri.app/develop/sidecar/ - sidecar config, target triple, shell plugin.
10. https://v2.tauri.app/distribute/windows-installer/ - NSIS vs MSI, WebView2 install modes and sizes.
11. https://crates.io/api/v1/crates/tauri - Tauri 2.13.1 (2026-12-12), 3.0.0-alpha.7, license.
12. https://github.com/tauri-apps/tauri/releases - v3 alpha releases.
13. https://github.com/tauri-apps/tauri/issues/15134 - stale PyInstaller sidecar on reinstall; `installerHooks`.
14. https://github.com/tauri-apps/tauri/issues/6381 - WebGPU flag in WebView2 (2023); default unconfirmed.
15. https://dev.to/hiyoyok/tauri-v2-vs-electron-after-6-months-of-real-development-my-honest-take-2ic0 - Tauri v2 experience report.
16. https://betterstack.com/community/guides/scaling-nodejs/tauri-vs-electron-vs-deno-vs-electrobun/ - size and memory measurements.
17. https://dev.to/gethopp/tauri-vs-electron-performance-bundle-size-and-the-real-trade-offs-1el4 - size and memory measurements.
18. https://releases.electronjs.org/ - Electron 45.8.2 (2026-12-17).
19. https://gmsh.info/ - Gmsh 5.0.0 (2026-12-18), GPL-2+ with exception, commercial license statement.
20. https://gmsh.info/CHANGELOG.txt - 5.0.0 contents.
21. https://onelab.info/pipermail/gmsh/2019/013343.html - Gmsh API licensing thread (informal).
22. https://www.gnu.org/licenses/gpl-faq.html - FSF FAQ on aggregation and pipes/sockets (via search snippets; direct fetch timed out).
23. https://occt3d.com/open-cascade-technology/index.html ; https://sources.debian.org/src/oce/0.18.3-2/OCCT_LGPL_EXCEPTION.txt ; https://spdx.org/licenses/OCCT-exception-1.0.html - OCCT 8.0.2, LGPL-2.1 with exception, notice requirement.
24. https://github.com/NGSolve/netgen/blob/master/LICENSE - Netgen LGPL-2.1.
25. https://dhondt.de/ ; https://metadata.ftp-master.debian.org/changelogs/main/c/calculix-ccx/stable_copyright - CalculiX GPL-2.
26. https://github.com/mfem/mfem - MFEM BSD-3, GPU backends.
27. https://petsc.org/release/install/license/ - PETSc BSD-2.
28. https://raw.githubusercontent.com/Kitware/VTK/master/Copyright.txt - VTK BSD-style text.
29. https://raw.githubusercontent.com/HDFGroup/hdf5/develop/LICENSE - HDF5 3-clause BSD.
30. https://www.kitware.com/vtkhdf-file-format-2025-status-update/ ; https://docs.vtk.org/en/latest/vtk_file_formats/vtkhdf_file_format/vtkhdf_specifications.html - VTKHDF temporal and static-mesh support.
31. https://zarr.dev/blog/zarr-python-3-release/ - Zarr-Python 3.0 with sharding.
32. https://duckdb.org/faq - DuckDB MIT, in-process.
33. https://tracker.debian.org/media/packages/s/suitesparse/copyright-15.12.0dfsg-2 - SuiteSparse per-module licenses.
34. https://www.intel.com/content/www/us/en/developer/articles/tool/onemkl-license-faq.html ; https://www.intel.com/content/www/us/en/developer/articles/release-notes/onemkl/2026.html - oneMKL ISSL; AMD fixes.
35. https://sources.debian.org/src/mumps/5.8.2-1/debian/copyright - MUMPS CeCILL-C.
36. https://www.qt.io/licensing/open-source-lgpl-obligations - Qt LGPL obligations.
37. https://pypi.org/project/mcp/ - mcp 2.4.0 (2026-12-18), MIT, 2.0.0 on 2026-07-28.
38. https://github.com/modelcontextprotocol/python-sdk - `MCPServer` API, transports.
39. https://gofastmcp.com/docs/changelog ; https://gofastmcp.com/docs/v3/changelog - FastMCP 4.2.x, protocol support, tasks, loopback guard.
40. https://github.com/modelcontextprotocol/rust-sdk ; https://crates.io/api/v1/crates/rmcp - rmcp 3.16.0, Apache-2.0.
41. https://docs.rs/crate/cudarc/latest - cudarc coverage.
42. https://pytauri.github.io/pytauri/dev/CHANGELOG ; https://docs.rs/crate/pytauri/0.8.0 - PyTauri 0.8.0.
43. https://pyinstaller.org/en/stable/ - PyInstaller 6.22.3; license not shown (unverified).
44. http://timetobuildbob.com/blog/the-launcher-is-not-the-process/ - onefile sidecar orphans (2026-04-27).
45. https://docs.astral.sh/uv/concepts/python-versions/ - uv and python-build-standalone.
46. https://docs.github.com/en/actions/reference/runners/self-hosted-runners ; https://docs.github.com/en/actions/security-for-github-actions/security-guides/security-hardening-for-github-actions - Windows runners; public-repo warning (46b).
47. https://www.seamplex.com/fino/cases/012-nafems-le10 ; https://abaqus-docs.mit.edu/2017/English/SIMACAEBMKRefMap/simabmk-c-le10.htm - NAFEMS LE10 target and public solutions.
48. https://2022.help.altair.com/2022.1/hwcfdsolvers/nfx/topics/nanofluidx/windows_driver_mode_r.htm - TCC/WDDM procedure; 48b https://forums.developer.nvidia.com/t/tcc-mode-does-not-survive-restart/342702 - A6000s in TCC (user report).
49. https://docs.quarkiverse.io/quarkus-mcp-server/dev/guides-connecting-mcp-clients.html - localhost HTTP example for Claude Code.
50. https://web.dev/blog/webgpu-supported-major-browsers - WebGPU default in Chromium 113+.
51. https://aiechoes.substack.com/p/building-production-ready-desktop - Tauri + FastAPI + PyInstaller guide (anecdotal).
52. https://github.com/K-RT-Dev/fastapi-pyinstaller - frozen uvicorn notes (anecdotal).
53. https://heise.de/-10381872 - Warp relicensing report (secondary).
