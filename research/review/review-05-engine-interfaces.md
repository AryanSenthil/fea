# Review 05: engine process and interfaces (stack layers 6 and 7)

Reviewer: review-05 (Claude), 2026-12-19. Scope: Python engine daemon, job scheduler and process supervision on Windows, storage and formats, schemas and units, materials data model, and the agent interfaces (MCP + CLI + local HTTP API over one command layer). Method: the PyPI JSON API queried today for every package named here [1]; vendor docs fetched today [2-17]; no installs, nothing changed on this machine. (E) = estimate, (U) = unverified.

## 1. TL;DR

- **Keep FastMCP 4.2.10 + fastmcp-tasks; it is the only Python MCP library that serves the tasks extension.** The official `mcp` 2.4.0 SDK says outright "This SDK does not implement the extension yet" [2]. The catch: FastMCP's task backend is in-memory by default ("If the server restarts, all pending tasks are lost"), and its durable option is Redis/Valkey [3]. So the MCP task must be a thin view over our own SQLite job. The task waits on the job; it does not own it.
- **One command layer, three thin adapters.** Each command is one async function with a pydantic v2 input model and output model. Adapters generated from a registry expose it as an MCP tool (FastMCP), as an HTTP route (FastAPI, which emits OpenAPI 3.1 so the UI gets TypeScript types) and as a CLI command (cyclopts, which turns a pydantic model into `--field` flags or takes a JSON blob) [16]. Do not auto-convert FastAPI to MCP; FastMCP's own docs say curated tools do "significantly better" [6].
- **Keep the in-house scheduler; every off-the-shelf queue loses on Windows.** None of them can pin GPUs, kill process trees or confine work to processor groups (Huey, Dramatiq, procrastinate, Ray, Dask, DBOS, Celery). Use asyncio, a SQLite job table, one Job Object per worker (kill-on-close, memory cap, group affinity via `JobObjectGroupInformationEx` [14]) and per-worker `CUDA_VISIBLE_DEVICES`. Cancellation goes cooperative first, then grace, then `TerminateJobObject`.
- **Storage stays SQLite WAL + h5py/VTKHDF + Parquet, with three corrections.**
  - SQLite is the single system of record; Parquet and DuckDB are derived.
  - VTKHDF files use gzip only, never h5py's LZF, so ParaView can open them (E).
  - TET10 in VTKHDF needs a day-1 ParaView test: Kitware still lists "high-order elements" as future work [21].
  - Zarr loses (no gain locally; ParaView needs HDF5 anyway).
- **Change Python 3.12 to 3.14 (fallback 3.12), and drop PyInstaller from v0.1.**
  - 3.12 and 3.13 are security-only. 3.14 is in bugfix until about Oct 2027, with end of life in Oct 2030 [13]. Every day-1 package has a cp314, abi3 or py3 Windows wheel [1].
  - The tool is private (need 5a), so run the engine from the `uv sync --locked` venv.
  - Also fixed below: study files are JSON, not YAML, and use one units convention. The plan still assumes Fusion and OneDrive in places that contradict needs 6 and the move to plain local Documents.

## 2. Verdict table

| Component | Verdict | License | Best-in-class evidence | Customizability | Windows | Last release | Pin |
|---|---|---|---|---|---|---|---|
| Python | Replace 3.12 with **3.14** (fallback 3.12 if a day-1 smoke test fails) | PSF | 3.14 bugfix, EOL 2030-10; 3.12 security-only, EOL 2028-10 [13] | n/a | all day-1 wheels have cp314/abi3/py3 win_amd64 [1] | 3.14.11 in python-build-standalone 20261215 [opus-13 ref 13] | `uv python pin 3.14` |
| uv | Keep | MIT/Apache-2.0 | de facto lockfile + Python manager | scriptable | yes | 0.14.0, 2026-12-17 [1] | 0.14.0 |
| MCP server library | **Keep FastMCP** | Apache-2.0 | only Python lib with SEP-2663 tasks over 2026-07-28 [3]; extension API, native OTel [5][7] | `add_extension()`, tool-call interceptors, custom methods [5] | pure Python | 4.2.10, 2026-12-15 [1] | `fastmcp[tasks]==4.2.10` |
| MCP tasks | Keep fastmcp-tasks, memory backend, as a view over SQLite jobs; own `SqliteTasks` extension later | Apache-2.0 | Claude Code tasks need 2026-07-28 + `resultType: "task"` [10] | swap backend or write own extension (E) | pure; deps have win wheels (burner-redis abi3, lupa cp314) [1] | 4.2.10, 2026-12-15 | 4.2.10 |
| Official `mcp` SDK | Do not serve with it; dev-only conformance client | MIT | 2026-07-28 protocol, but no tasks extension [2] | low-level `Server` | pure | 2.4.0, 2026-12-18 [1] | dev group |
| Local HTTP API | **Add FastAPI** on Starlette + uvicorn | MIT / BSD-3 / BSD-3 | documented FastMCP mount with shared lifespan [4]; OpenAPI 3.1 from the same models | middleware, dependencies | pure; uvicorn on Proactor loop | 0.168.3 (12-17) / 1.11.1 (12-18) / 0.58.0 (12-16) [1] | pin all three |
| CLI | **Add cyclopts** | Apache-2.0 | pydantic, dataclass and attrs params flattened to `--a.b` flags, JSON-string input [16] | own parser, lazy commands | pure | 5.8.1, 2026-12-18 [1] | 5.8.1 |
| Schemas | **Add pydantic v2** as single source; JSON Schema 2020-12 out | MIT | native in FastMCP, FastAPI, cyclopts, Typer 0.29 [17] | validators, discriminated unions | wheels | 2.14.4, 2026-11-19 [1] | 2.14.4 |
| Units | **Add pint** at boundaries; floats in SI inside | BSD-3 | largest unit registry, string parsing, contexts | custom units/contexts | pure | 0.26.2, 2026-10-19 [1] | 0.26.2 |
| Job scheduler + supervision | Keep in-house (asyncio + SQLite + Job Objects) | ours; pywin32 PSF, psutil BSD-3 | only option with GPU lanes, tree kill, group affinity (sec. 3.5) | total | Win32 APIs [14] | pywin32 312 (2026-06-04), psutil 7.2.2 [1] | same |
| Catalog / jobs / events | Keep SQLite WAL, engine = single writer | public domain | zero-ops, transactional | SQL | stdlib | apsw 3.55.0.0 (12-14) if a newer SQLite is needed [1] | stdlib |
| Meshes + fields | Keep h5py + VTKHDF; gzip only; TET10 test day 1 | BSD-3 | ParaView 6.x native reader, static mesh, temporal [21][22] | plain HDF5, no VTK needed | wheels cp314 | h5py 3.16.0, 2026-03-06 [1] | 3.16.0 |
| Sweep tables | Keep Parquet + DuckDB, **as derived exports** | Apache-2.0 / MIT | DuckDB reads Parquet and attaches SQLite | SQL | abi3 wheels | pyarrow 26.0.1 (11-03), duckdb 2.0.1 (11-20) [1] | same |
| Zarr | Reject | MIT | no benefit on one local disk; no ParaView reader found (U) | - | pure | 3.4.2, 2026-10-27 [1] | - |
| Logging | **Add structlog** (JSON lines per engine and per run) | MIT or Apache-2.0 | standard structured logging | processors | pure | 26.1.0, 2026-06-06 [1] | 26.1.0 |
| Tracing | Add OpenTelemetry SDK later (week 2+) | Apache-2.0 | FastMCP emits spans already; no-op until an SDK is set [7] | exporters | pure | 1.46.2, 2026-12-17 [1] | later |
| Packaging | **Drop PyInstaller from v0.1** | GPL-2+ with bootloader exception [1] | not needed for a private tool (need 5a) | - | - | 6.22.3, 2026-09-12 | none |
| Hot paths | Later: numpy -> Warp (CPU/GPU) -> numba -> Rust/PyO3 via maturin | BSD / MIT-Apache | profile first | - | wheels | numba 0.68.1, maturin 1.16.0 [1] | later |
| Study document | Keep **JSON** (not YAML), root = object, nested discriminated unions | ours | MCP-native; Claude Code flattens root unions [codex-04] | - | - | - | `fea-study/1` |
| Materials data model | Keep fable-05 `fea-material/1.0` with fixes (sec. 3.8) | ours | per-property basis + citation | - | - | - | `fea-material/1` |

## 3. Per component: challengers and why each lost or won

### 3.1 One command layer -> MCP + CLI + HTTP (key question 1)

**Winner: a command registry with generated adapters.**

```
@command("run_study", input=RunStudyIn, output=JobHandle,
         annotations={"destructiveHint": False}, task=True, cli="run")
async def run_study(ctx: Ctx, args: RunStudyIn) -> JobHandle: ...
```

- **Contract package.** `fea.contract` holds only the pydantic models and the registry metadata. It is importable without numpy, CUDA or OCCT, so the CLI starts fast.
- **MCP adapter.** One FastMCP tool per command. The inputSchema comes from `RunStudyIn.model_json_schema()` (JSON Schema 2020-12). Results are `structuredContent` plus a JSON text copy, and domain errors come back as `isError: true`. Day-1 check (U): find the cleanest FastMCP 4 way to register a tool from an explicit model (a function with one model parameter nests the schema under `args`).
- **HTTP adapter.** One FastAPI route per command (`POST /api/v1/<name>`), plus `GET /api/v1/catalog` (names and schema hashes) and `WS /api/v1/events?after=<seq>`. OpenAPI 3.1 generates the UI's TypeScript types.
- **CLI adapter.** cyclopts builds `fea <cmd>` from the registry: model fields become `--field` options, `--json @file.json` passes a whole input, JSON goes to stdout, and the exit code maps to the error class. It calls the HTTP adapter, so the CLI never imports the engine (need 4).
- **Auth and conformance.**
  - One ASGI middleware on the whole app checks the bearer token and Host/Origin. FastMCP's own auth does not cover mounted or custom routes [4].
  - Conformance tests snapshot `tools/list` and the OpenAPI spec. Each test calls every command through all three adapters and compares outputs.

Challengers:
- **FastMCP.from_fastapi (write HTTP once, generate MCP).** Loses: FastMCP recommends it "for bootstrapping and prototyping, not for mirroring your API to LLM clients" [6].
- **The CLI as a generic MCP client (`tools/call` over HTTP).** Viable fallback with zero per-command CLI code. It loses on help text and flag ergonomics, and the UI would still need `/api`.
- **Hand-written duplicates.** Lose: they violate need 4.

### 3.2 MCP library (key question 2)

- **FastMCP 4.2.10 (Apache-2.0, 2026-12-15) wins.**
  - It serves both protocol eras [9].
  - It implements `io.modelcontextprotocol/tasks` (SEP-2663) on 2026-07-28 connections [3].
  - Its extension API can add methods and intercept every `tools/call` [5].
  - It emits OpenTelemetry spans for tools and tasks [7].
  - Loopback Host/Origin protection is on by default only for `run()`; for `http_app()` (needed to share the port with `/api`) it is **off** unless set [4].
- **Claude Code fit (verified [10]).**
  - Tasks need v2.1.304+ on protocol revision 2026-07-28. The server answers `resultType: "task"` only when the request carries the extension, and Claude Code polls `tasks/get`, clamped to 250-30,000 ms.
  - Idle HTTP calls fail after 5 minutes without progress. Calls auto-background after 2 minutes.
  - Default output cap is 25,000 tokens.
  - `.mcp.json` can use `"Authorization": "Bearer ${FEA_ENGINE_TOKEN}"`, so the token stays off the command line [10].
- **Durability caveat.**
  - The spec requires that a task be resolvable before its handle is returned. Clients "SHOULD persist task IDs" [11].
  - fastmcp-tasks' memory backend loses tasks on restart and keeps results 15 minutes by default (`FASTMCP_DOCKET_EXECUTION_TTL`) [3]. Raise the TTL to hours.
  - The task body only awaits the durable job, so after a restart `get_job` recovers everything.
  - Durable Docket needs Redis or Valkey; native Windows server builds of either are not offered (U).
  - When the spec settles, write a `SqliteTasks` extension on FastMCP's extension API with taskId = job_id (about 300 lines, E; feasibility U, because two registrations of one identifier are an error, so it replaces fastmcp-tasks).
- **Official `mcp` 2.4.0 (MIT) loses.** It speaks 2026-07-28 but "does not implement the extension yet"; its experimental tasks were removed [2]. Keep it as a dev-only conformance client, and use `fastmcp.Client` for task tests.
- **TypeScript SDK 2.6.0 and rmcp 3.16.0 (codex-04) lose.** Both would force a second language for the engine boundary; the engine is Python.

### 3.3 CLI framework

- **cyclopts 5.8.1 wins.** It is the only one of the three that flattens a pydantic model into options and accepts the whole model as JSON [16]. That is exactly the "write once" adapter.
- **Typer 0.29.5 (MIT) loses, narrowly.**
  - In November 2026 it vendored Click and moved to pydantic validation, which its notes call "a gradual migration" [17]. That is churn right now.
  - No pydantic-model-as-parameter flattening was found (U).
  - Typer still lands in the env through pydocket [1].
- **Click 8.5.1 (BSD-3) loses.** It is solid but untyped, so every option would be hand-written.

### 3.4 Schemas, serialization, units

- **pydantic 2.14.4 wins as the single schema source.** It feeds the MCP inputSchema and outputSchema, OpenAPI, CLI flags, `study.schema.json` and `material.schema.json`.
- **msgspec 0.23.0 (BSD-3, faster) loses for now.** It would mean a second model system, and FastMCP and FastAPI are pydantic-native. Revisit only for the event stream.
- **jsonschema 4.26.0 (MIT): add in tests only**, to check that exported schemas validate sample files.
- **pint 0.26.2 (BSD-3) wins at boundaries.**
  - Every physical input is `{value, unit}`. pint parses the unit, checks dimensionality and converts to SI floats. Bare numbers are rejected (fable-04).
  - Arrays inside solvers are plain float64/float32 in SI, never Quantity objects.
- **unyt 3.2.0 (BSD-3) loses.** Its edge is fast unit-tagged numpy arrays, which we deliberately avoid in hot paths.
- **Arrow.** Used only through pyarrow for Parquet. Field buffers to the UI stay raw float32 plus a JSON header; Arrow IPC adds a JS dependency for no gain.

### 3.5 Job scheduler and worker supervision (key question 3)

> **Note, 2026-12-25 (not the reviewer's words).** What the code does today: the `jobs` table (`src/fea/engine/store.py`) has no
> lease and no heartbeat, and the scheduler is a thread, not an asyncio dispatcher (`src/fea/engine/scheduler.py`). The scheduler watches
> its worker processes, each in a Job Object that ends with the engine; a job left `running` by an engine that died is marked
> `interrupted` at the next start (`src/fea/engine/service.py`).

**Winner: in-house.** The design (E for line counts and details marked so):

- **Jobs.** A SQLite `jobs` table holds state, lane, lease and heartbeat. Lanes are `gpu0`, `gpu1` and `cpuN` (4 x 16 threads on A, 2 x 16 on B). An asyncio dispatcher owns all writes, and workers report JSON lines on stdout (stage, progress, residuals).
- **Spawn.** `subprocess.Popen(..., creationflags=CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP)`, then `AssignProcessToJobObject`, then `psutil.Process(pid).resume()`. This closes the race where a child spawns before it joins the job (E; smoke test).
- **Job Object per worker.**
  - `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, plus `JOB_OBJECT_LIMIT_JOB_MEMORY` so one mesh cannot eat 128 GB.
  - Group affinity via `SetInformationJobObject(JobObjectGroupInformationEx)` [14]. pywin32 may not wrap this class, so use about 40 lines of ctypes (U).
  - Windows 11 lets a process span all groups by default, with a primary group. Non-group-aware affinity APIs see only the primary group [14], so OpenMP/MKL pools are not trusted to spread on their own. Instead:
    - each CPU worker is confined to one group, using one logical processor per core;
    - `OMP_NUM_THREADS` and `MKL_NUM_THREADS` are set to 16.
  - psutil's `cpu_affinity` is not group-aware on Windows (U), so do not use it for this.
  - Machine B has a single group, and the same code works there.
- **GPU pinning.** Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=<n>` in the worker env, then check with NVML (nvidia-ml-py 13.620.70) that the PID sits on the intended bus ID.
- **Cancellation.** First a `cancel` line on the worker's stdin; ccx and gmsh are killed directly. Then 5-10 s of grace, then `TerminateJobObject`. The job's final state is written only after the process tree is gone. MCP `tasks/cancel` and `cancel_job` both route here.
- **Restart.** On engine start, `running` jobs with dead PIDs become `interrupted`. Partial run folders are never published; completion is an atomic `os.replace` of the run manifest.
- **Engine lifetime.** The launcher (Tauri later, `fea engine start` now) holds a kill-on-close Job Object around the engine. Nested jobs are allowed since Windows 8 [opus-13 ref 26].

Challengers (all lose for this machine; versions from [1]):

| Challenger | Why it loses |
|---|---|
| Huey 3.5.5 (MIT text in repo) | SqliteHuey and process workers exist [18], but no per-task GPU pinning, no Job Object tree kill or group affinity, and running tasks cannot be cancelled (U). Borrow its queue-table idea. |
| Dramatiq 2.2.1 (LGPLv3+) | Needs a RabbitMQ or Redis broker, with no native Windows server (U). |
| procrastinate 3.12.0 (MIT) | PostgreSQL only. |
| Ray 2.61.0 (Apache-2.0) | Windows is still "beta" in Ray's install docs [19]. Heavy daemons, opaque process trees, no processor-group control. |
| Dask distributed 2026.11.0 (BSD-3) | Windows works and worker resources can tag GPUs, but scheduler state is in memory and a running task cannot be killed cleanly (E). |
| DBOS 3.9.0 (MIT) | Durable workflows with a SQLite option [20], but mirrors of its docs call SQLite not for production (U) and Windows support is unverified. Watch it for multi-step sweeps. |
| Celery 5.7.0 | No supported Windows worker (U). |

### 3.6 Storage and formats (key question 4)

- **SQLite WAL (keep).** It is the system of record for the catalog, studies, runs, summaries, jobs and events, with the engine as the only writer. Workers never open it.
  - Location: the project now lives on plain local disk (`Documents\FEA_draft`), so the catalog may sit in `<data_root>\catalog.sqlite`. Keep hot run scratch on a Dev Drive if one exists (opus-13).
  - `ledger.jsonl` stays in the project for humans and is mirrored into SQLite.
- **Meshes and fields: VTKHDF via h5py (keep).**
  - ParaView 6.x reads and writes UnstructuredGrid, temporal data and static meshes [21]. The current ParaView is 6.1.1, released 2026-05-27 (from a search result).
  - The spec places no restriction on cell types; `Types` follows vtkCellArray [22]. But Kitware's status page lists "high-order elements" as future work [21]. That probably means Lagrange cells, not fixed quadratic type 24, so TET10 needs a day-1 ParaView test (U).
  - Store modes and load steps as `Steps` over a static mesh.
  - Use float32 fields with gzip and shuffle. **Do not use LZF or Blosc**: LZF is h5py's own filter, and a stock ParaView HDF5 likely cannot decode it (E).
  - Write to a temp name and `os.replace` on completion; no SWMR.
  - Keep the TET10 node-order test (Gmsh swaps nodes 8 and 9 relative to VTK and CalculiX; known, verify in the test).
- **What ParaView opens.**
  - Yes: VTKHDF, VTU/PVD, Exodus II and CSV.
  - No: CalculiX `.frd` and Parquet (U). This is why we convert `.frd` into our VTKHDF schema (synthesis data flow 8).
- **Sweep tables.** Summary rows live in SQLite. `export_results` writes Parquet (pyarrow), and DuckDB queries Parquet plus the attached SQLite for analysis.
- **Challengers.** Zarr 3.4.2 loses: no gain on one local disk, and no ParaView reader found (U). Exodus II is a strong FE format; keep it as an optional export, since writing it needs netCDF where VTKHDF needs only h5py. XDMF is legacy, and ADIOS2 is overkill.

### 3.7 Logging, tracing, packaging, hot paths

- **Logging and tracing.**
  - structlog writes JSON lines with `job_id` and `run_id`.
  - The agent-action audit trail is our event table and ledger (need: setup and assumptions first-class). OpenTelemetry is for timing only. FastMCP already emits spans and they cost nothing until an SDK is configured [7].
- **Packaging.** The launcher runs `.venv\Scripts\python.exe -m fea.engine`. PyInstaller's onefile orphan issues (fable-03) disappear.
- **Hot paths.** Rust/PyO3 only if profiling shows CPU-side Python hot spots that numpy, Warp's CPU backend or numba cannot absorb (for example `.frd` parsing or mesh topology).

### 3.8 Materials data model

- **Keep fable-05's schema**: unit-tagged properties, a basis per property, temperature tables, a citation per property and a `models` block.
- **Fixes:**
  - Make it a pydantic model with `{value, unit}` parsed by pint, so the same model validates library files, MCP inputs and CLI `--json`.
  - Store one JSON file per material in a git-tracked `materials/` folder, indexed into SQLite with the file's sha256 and recorded in each run's lock file.
  - Treat Fusion import as optional and later (need 6). Body materials normally arrive through the SolidCraft sidecar.
  - MatWeb stays out of the library entirely (fable-05; owner-decisions 5a).
  - MatML 3.1 import is a later adapter.

## 4. Errata in the earlier work

| File | Claim | Correction | Source |
|---|---|---|---|
| synthesis 3.4 | Project folder "may be in OneDrive" | The project moved to plain local `Documents\FEA_draft`; keep projects local and use OneDrive only for exported snapshots | owner move 2026-12-19; opus-13 pitfall 8 |
| synthesis C3 | PyInstaller 6.22.3 onedir in the engine stack | Not needed for a private tool; run from the uv venv. If ever packaged, its license is GPL-2+ with bootloader exception (verified) | need 5a; [1] |
| synthesis C9, flow 4, sec. 8 `import_geometry` "From Fusion (with params)" | Fusion bridge as a core component | Need 6: STEP plus optional SolidCraft sidecar; Fusion add-in optional later. `import_geometry` takes `{step_path, sidecar_path?}` | owner-decisions 6 |
| synthesis 8 "Long jobs" | Maps jobs to the tasks extension "when the client supports it" | Correct, but add: FastMCP tasks are in-memory by default and lost on restart [3]; the job must be durable in SQLite and the task only a view; raise TTL from 15 min | [3][11] |
| synthesis 3.4 vs fable-03 2.3 vs fable-05 3.3 | `study.json` vs `study.yaml` vs YAML | One canonical JSON document validated by the pydantic-generated JSON Schema 2020-12; no YAML | this review |
| fable-05 3.3 | `geometry: fusion://design/...`; `units: SI_mm` plus suffixed keys (`vector_N`, `diameter_mm`) | Geometry is STEP + sha256 + sidecar. Use one units rule only, `{value, unit}` everywhere, and drop unit suffixes in key names | need 6; fable-04 units rule |
| fable-05 1, 2.3 | Pull materials from Fusion over MCP as the parity path | Optional later; the default is the curated library plus sidecar material names | need 6 |
| fable-04 5, 3 | Tasks per the 2025-11-25 experimental spec (`tasks/result`, `CreateTaskResult` via a `task` field, `execution.taskSupport`, `model-immediate-response`); "build on the official SDK" | The 2026-07-28 extension (SEP-2663) uses `tasks/get`, `tasks/update` and `tasks/cancel`, with no `tasks/result` or `tasks/list`, and answers `resultType: "task"`. The official Python SDK does not implement it; use FastMCP | [2][10][11] |
| fable-04 | Dot tool names (`run.submit`, `res.summary`) | Use snake_case as the synthesis does; dots are wildcards in hook regex matchers | synthesis sec. 8 |
| fable-04 | Claude Code MCP output default "unverified" | 25,000 tokens (`MAX_MCP_OUTPUT_TOKENS`); 50,000-character persist threshold | [10] |
| fable-03 2.2 | FastMCP "since 4.2.9 rejects mismatched Host/Origin on loopback servers" | Default only for `run()` on loopback; for `http_app()` mounted with `/api` it is off; set `host_origin_protection=True` with allowed hosts and origins | [4] |
| fable-03 2.2 | Workers pinned "with `CUDA_VISIBLE_DEVICES`" | Also set `CUDA_DEVICE_ORDER=PCI_BUS_ID`, or indexes may not match nvidia-smi | opus-13 pitfall 3 |
| fable-03 2.1, 4 | PyInstaller license unverified; `mcp` 2.x protocol "inference"; Zarr license unverified | GPL-2+ with exception; `LATEST_PROTOCOL_VERSION` is "2026-07-28" [2]; Zarr MIT [1] | [1][2] |
| codex-04 1, 9.1, 12 | stdio adapter + named pipe; TypeScript SDK 2.6.0 recommended | Superseded by the synthesis (HTTP on 127.0.0.1, Python engine). Its stateless-protocol and durable-job reasoning still holds | synthesis sec. 3 |
| opus-13 S13 | Use the `mcp` 2.4.0 client to test MCP | Fine for `tools/list`; task flows need `fastmcp.Client`, because the official SDK removed task support [2][3] | [2][3] |
| opus-13 sec. 3 step 9 | `requires-python = "==3.12.*"` | Prefer 3.14 (bugfix, EOL 2030-10); all listed wheels exist for cp314/abi3/py3 [1][13]; keep 3.12 as fallback | [1][13] |
| opus-13 layer 7 | `claude mcp add ... --header "Authorization: Bearer <token>"` (flags U) | Flags verified [10]; better put `Bearer ${FEA_ENGINE_TOKEN}` in `.mcp.json` so the secret is not stored literally | [10] |
| synthesis C3, C8 | Optuna 5.1.0 (U); PyVista 0.48; "SQLite 3.55.0" | Optuna verified (5.1.0, MIT). PyVista is now 0.49.3. The engine gets whatever SQLite its CPython build bundles (version U; check `sqlite3.sqlite_version`) | [1] |

## 5. Day 1 from this layer

**Install (engine project):** `uv python install 3.14` then `uv python pin 3.14`. Add to opus-13's pyproject:

```
"fastmcp[tasks]==4.2.10", "fastapi==0.168.3", "starlette==1.11.1", "uvicorn==0.58.0",
"pydantic==2.14.4", "cyclopts==5.8.1", "pint==0.26.2", "structlog==26.1.0",
"h5py==3.16.0", "pyarrow==26.0.1", "duckdb==2.0.1",
"pywin32==312", "psutil==7.2.2", "nvidia-ml-py==13.620.70"
```

The dev group adds `mcp==2.4.0`, `jsonschema==4.26.0` and `pytest`. Then run `uv lock` and `uv sync --locked`. If any GPU or OCCT smoke test from opus-13 fails on 3.14, run `uv python pin 3.12` and re-lock (one step).

**First smoke tests (all on 127.0.0.1):**

1. **Contract.**
   - Two commands, `engine_status` and `run_fake_job(minutes)`, are visible through `tools/list`, `/openapi.json` and `fea --help`, with identical schema hashes.
   - `fea engine-status --json` equals the MCP `structuredContent`.
2. **Security.**
   - No token or a wrong token gives 401 on `/api` and `/mcp`. A foreign Host or Origin is rejected.
   - `netstat -ano` shows a listener on 127.0.0.1 only.
   - The token file in `%LOCALAPPDATA%\fea\` is readable by the user only.
3. **Tasks with Claude Code.**
   - Register the server with `.mcp.json` (`type: http`, `Bearer ${FEA_ENGINE_TOKEN}`). Run `run_fake_job(5)`; expect `resultType: "task"`, `tasks/get` polling and status messages.
   - Cancel from `/tasks`; the job ends `cancelled` and its worker tree is gone.
   - Restart the engine mid-job; `get_job` reports `interrupted` and nothing is lost from SQLite.
4. **Supervisor.**
   - Two dummy 16-thread CPU workers start suspended, join a job and resume. `GetProcessGroupAffinity` shows group 0 and group 1 on machine A; a memory-limit breach kills only that worker.
   - Killing the engine kills all children within 1 s (opus-13 S14).
5. **GPU pin.** A worker with `CUDA_VISIBLE_DEVICES=1` appears in NVML on bus 23:00.0 on machine A.
6. **Storage.**
   - Write a 2-element TET10 cube as VTKHDF (float32, gzip) with two `Steps` (mode shapes) using h5py alone, and open it in ParaView 6.1 (manual check that the quadratic cells render).
   - DuckDB reads an exported Parquet file and attaches the SQLite catalog.
7. **Units.** `{value: 2, unit: "mm"}` becomes 0.002 m. A bare `2` or `{value: 2, unit: "N"}` for a length gives an MCP `isError` with a field path, HTTP 422 and CLI exit code 2.

## 6. Sources

1. PyPI JSON API, `https://pypi.org/pypi/<name>/json`, queried 2026-12-19 for: fastmcp, fastmcp-tasks, fastmcp-slim, pydocket, burner-redis, lupa, redis, mcp, typer, click, cyclopts, pydantic, msgspec, jsonschema, pint, unyt, huey, dramatiq, procrastinate, ray, dask, distributed, dbos, djobs, celery, zarr, h5py, netCDF4, adios2, fastapi, starlette, litestar, uvicorn, granian, structlog, opentelemetry-sdk/api, maturin, numba, psutil, pywin32, pyinstaller, duckdb, pyarrow, apsw, uv, numpy, scipy, warp-lang, nvmath-python, cupy-cuda13x, mkl, pydiso, nvidia-cudss-cu13, pyamg, cadquery-ocp-novtk, nanocct, netgen-mesher, gmsh, vtk, pyvista, nvidia-ml-py, optuna, smt (versions, dates, licenses, win_amd64 tags, dependencies).
2. https://py.sdk.modelcontextprotocol.io/migration/ - MCP Python SDK v2: `MCPServer`, `mcp.server.fastmcp` removed, `LATEST_PROTOCOL_VERSION` "2026-07-28", "This SDK does not implement the extension yet".
3. https://gofastmcp.com/docs/servers/tasks.md - TasksExtension, SEP-2663 on 2026-07-28, memory backend "all pending tasks are lost", Redis/Valkey for persistence, `FASTMCP_DOCKET_EXECUTION_TTL` default PT15M.
4. https://gofastmcp.com/docs/deployment/http.md - `http_app()`, FastAPI/Starlette mounting with lifespan, custom routes not protected by auth, `host_origin_protection` defaults.
5. https://gofastmcp.com/docs/servers/extensions.md - `add_extension()`, `MethodBinding`, `intercept_tool_call()`, duplicate identifiers are an error.
6. https://gofastmcp.com/docs/integrations/fastapi.md - `from_fastapi` for bootstrapping; curated servers perform significantly better.
7. https://gofastmcp.com/docs/servers/telemetry.md - native OpenTelemetry spans, API-only, no-op without an SDK.
8. https://gofastmcp.com/docs/servers/auth/token-verification.md - TokenVerifier implementations.
9. https://gofastmcp.com/docs/getting-started/whats-new - FastMCP 4: both protocol eras, extensions, Python 3.11+ in 4.2.
10. https://code.claude.com/docs/en/mcp - tasks (v2.1.304+, 2026-07-28, `resultType`, polling clamp), timeouts, `--header`, `${VAR}` expansion in `.mcp.json`, 25,000-token output default.
11. https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks - `tasks/get`, `tasks/update`, `tasks/cancel`; no `tasks/list`; durable creation; clients persist task IDs.
12. https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http - servers MUST validate Origin; SHOULD bind to localhost.
13. https://devguide.python.org/versions/ - 3.12 and 3.13 security; 3.14 and 3.15 bugfix; EOL dates.
14. https://learn.microsoft.com/en-us/windows/win32/procthread/processor-groups - Windows 11 primary group, all-group default, job-object group affinity, CPU Sets.
15. https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects - kill-on-close, nested jobs (cited via opus-13 [26], not re-fetched).
16. https://cyclopts.readthedocs.io/en/latest/user_classes.html - attrs, dataclass, pydantic, NamedTuple and TypedDict params; `--movie.title` flattening; JSON-string parsing.
17. https://typer.tiangolo.com/release-notes/ - 0.29.0 (2026-11-09) pydantic validation "gradual migration"; Click vendored.
18. https://huey.readthedocs.io/en/latest/consumer.html; https://github.com/coleifer/huey/blob/master/LICENSE - worker types; MIT text.
19. https://docs.ray.io/en/latest/ray-overview/installation.html - Windows support "beta" (via search result).
20. https://docs.dbos.dev/python/tutorials/database-connection - SQLite or Postgres system database (via search result; production note from a docs mirror, U).
21. https://www.kitware.com/vtkhdf-file-format-2025-status-update/ - VTKHDF types, temporal, static mesh, ParaView 6.0; high-order elements as future work.
22. https://docs.vtk.org/en/latest/vtk_file_formats/vtkhdf_file_format/vtkhdf_specifications.html - UnstructuredGrid arrays, `Steps`, no cell-type restriction stated.
23. https://www.kitware.com/paraview-6-1-1-release-notes/ - ParaView 6.1.1, 2026-05-27 (via search result).
24. https://github.com/PrefectHQ/burner-redis - embedded in-process Redis-compatible store used by Docket (PyPI summary).
