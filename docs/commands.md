# Command reference

<!-- Written by scripts/write_reference.py from the program itself. Do not edit: change the command and run the script. -->

One registry of 68 commands is behind the command line, the HTTP API and the MCP server. The same name is written in
three ways, for example `study.run`:

| Command line | HTTP | MCP tool |
|---|---|---|
| `fea study run` | `POST /api/commands/study.run` | `study_run` |

An underscore in a name is a hyphen on the command line: `results.export_vtu` is `fea results export-vtu`.

This page lists names. For the meaning, type and default of every argument ask the program: `fea study run --help`,
`fea schema study.run` (the JSON schemas), or `fea schema study.update solver.extra` (what goes inside one field).

In the tables, **job** means that it runs as a job with progress and can be cancelled, **writes** that it changes the
workspace, **GPU** that it always needs a graphics card (other commands may use one, depending on their arguments).
An argument in **bold** must be given.

## Commands

### geometry

| Command | What it does | Kind | Arguments |
| --- | --- | --- | --- |
| `geometry.accept_healing` | Apply proposed repairs the owner has approved: names each change and stores a new geometry. | job, writes | **`geometry_id`**, **`operations`**, **`owner_approved`** |
| `geometry.bodies` | The solid bodies of a geometry: names, volumes, centres, boxes and which faces belong to each. | reads | **`geometry_id`**, `limit`, `offset` |
| `geometry.delete` | Permanently delete one stored geometry with its copy of the STEP file and its pictures. | writes | **`geometry_id`**, `dependents` |
| `geometry.face` | One face in detail: exact numbers, a description, and rules that pick exactly this face. | reads | **`geometry_id`**, **`face_id`** |
| `geometry.faces` | The faces of a geometry, or those a rule picks: id, name, kind, area, position and direction. | reads | **`geometry_id`**, `select`, `surface_type`, `body`, `expect`, `order`, `limit`, `offset` |
| `geometry.gate` | Full report of the geometry check: every check with its value, limit and faces, and the repairs. | reads | **`geometry_id`**, `only_problems` |
| `geometry.highlight` | Show the faces a rule picks in red on the grey part, to confirm them before loads or supports. | job, writes | **`geometry_id`**, `width`, `height`, `select`, `check`, `expect`, `view`, `caption` |
| `geometry.import` | Import a STEP file and check it: says first whether the part may be simulated, and why not. | job, writes | **`path`**, `name`, `rename`, `expect_bodies`, `heal`, `sew`, `sew_tolerance`, `limits`, `face_rules`, `owner_approved_limits`, `repair_even_if_passed` |
| `geometry.info` | Overview of a geometry: check verdict, units, size, bodies, hole sizes, face names, repairs. | reads | **`geometry_id`** |
| `geometry.list` | List the imported geometries, newest first, each with the verdict of its geometry check. | reads | `limit`, `offset` |
| `geometry.render` | Picture of the part with its face ids written on the faces, as a sheet of four views or one view. | job, writes | **`geometry_id`**, `width`, `height`, `view`, `bodies`, `max_labels` |

### job

| Command | What it does | Kind | Arguments |
| --- | --- | --- | --- |
| `job.limit` | Give one waiting or running job a time limit or a memory limit, or take its limit away. | writes | **`job_id`**, `time_limit`, `memory_limit_gb` |
| `job.remove` | Permanently remove finished jobs: their records, events, logs and working folders. Studies, meshes and results stay. | writes | `job_ids`, `finished_before` |

### materials

| Command | What it does | Kind | Arguments |
| --- | --- | --- | --- |
| `materials.check` | Check a custom material against the study contract and say which study types it can be used for. | reads | **`material`** |
| `materials.get` | Show one library material in full, in SI units, and the study types it can be used for. | reads | **`name`** |
| `materials.list` | List the material library with the main properties of each material. | reads | none |

### mesh

| Command | What it does | Kind | Arguments |
| --- | --- | --- | --- |
| `mesh.delete` | Permanently delete one stored mesh with its pictures. | writes | **`mesh_id`** |
| `mesh.generate` | Mesh a part and say first whether the mesh can be used: size, certified quality, match with the CAD part, joined bodies. | job, writes | **`geometry_id`**, `fidelity`, `size`, `min_size`, `elements_per_circle`, `wall_thickness`, `elements_through_thickness`, `refinements`, `point_sizes`, `curved`, `conformal_interfaces`, `deterministic`, `threads`, `extra`, `envelope`, `mesher`, `timeout`, `memory_limit_gb`, `measure_walls`, `reuse`, `owner_accepts_failed_geometry`, `accept_large_mesh` |
| `mesh.info` | Everything about one stored mesh: verdict, size, quality, match with the CAD part, joined bodies, settings. | reads | **`mesh_id`** |
| `mesh.list` | List the stored meshes, newest first, each with its verdict, size and mesher. | reads | `geometry_id`, `limit`, `offset` |
| `mesh.plan` | Say what a mesh recipe would do for a part, without meshing: element sizes, every automatic choice, node count and time. | reads | **`geometry_id`**, `fidelity`, `size`, `min_size`, `elements_per_circle`, `wall_thickness`, `elements_through_thickness`, `refinements`, `point_sizes`, `curved`, `conformal_interfaces`, `deterministic`, `threads`, `extra`, `envelope`, `mesher` |
| `mesh.quality` | Certified quality report of a mesh: how each measure is distributed, and the poorest elements with place and nearest CAD face. | reads | **`mesh_id`**, `worst` |
| `mesh.render` | Pictures of a mesh on the part: element edges, on request coloured by element quality or cut open. | job, writes | **`mesh_id`**, `views`, `colour_by`, `mark_worst`, `clip`, `clip_origin`, `width`, `height` |
| `mesh.thickness` | Measure the wall thickness of a part everywhere and suggest an element size from it. A suggestion, never a rule. | job | **`geometry_id`**, `size`, `method` |

### render

| Command | What it does | Kind | Arguments |
| --- | --- | --- | --- |
| `render.animation` | Animate a field over the time or load steps of a result: a GIF, an animated PNG and the single frames. | job, writes | **`result_id`**, **`field`**, `steps`, `max_frames`, `frame_ms`, `view`, `width`, `height`, `title`, `value_range`, `colormap`, `bands`, `deformation_scale`, `faces`, `bodies`, `show_edges`, `element_colours` |
| `render.field` | Picture of a field on the deformed part, with the range, the extremes and a description in words. | writes | **`result_id`**, `step`, `width`, `height`, `title`, `value_range`, `faces`, `bodies`, `colormap`, `bands`, **`field`**, `deformation_scale`, `clip`, `clip_origin`, `clip_normal`, `show_edges`, `element_colours`, `view`, `direction`, `camera` |
| `render.modes` | Animate mode or buckling shapes: a GIF, an animated PNG and the single frames for each. | job, writes | **`result_id`**, `steps`, `n_frames`, `view`, `width`, `height`, `colormap`, `bands` |
| `render.vectors` | Picture of a vector field as arrows on the surface: reaction forces, heat flux, displacement, velocity or acceleration. | writes | **`result_id`**, `step`, `width`, `height`, `title`, `value_range`, `faces`, `bodies`, `colormap`, `bands`, **`field`**, `view`, `max_arrows` |
| `render.views` | One sheet with up to four views of a field, sharing one colour legend. | writes | **`result_id`**, `step`, `width`, `height`, `title`, `value_range`, `faces`, `bodies`, `colormap`, `bands`, **`field`**, `deformation_scale`, `clip`, `clip_origin`, `clip_normal`, `show_edges`, `element_colours`, `views` |

### results

| Command | What it does | Kind | Arguments |
| --- | --- | --- | --- |
| `results.compare_cards` | What differs between the confidence cards of two results: checks, error bands, assumptions. | reads | **`result_id`**, **`other_id`** |
| `results.confidence` | How far to trust a result: its confidence card with checks, error bands and assumptions. | reads | **`result_id`** |
| `results.delete` | Permanently delete one stored result with its pictures, tables and exports. | writes | **`result_id`** |
| `results.export_card` | The confidence card of a result as Markdown, JSON or plain text, to put into a report. | reads | **`result_id`**, `format` |
| `results.export_series` | Write every step as a .vtu file with one .pvd index, which ParaView opens as a series. | job, writes | **`result_id`**, `steps` |
| `results.export_vtu` | Write one step as a .vtu file for ParaView and other VTK tools. | writes | **`result_id`**, `step` |
| `results.extreme` | The largest or smallest value of a field and where it is, with a singularity warning for stress. | reads | **`result_id`**, `step`, **`field`**, `kind`, `faces`, `bodies` |
| `results.face` | Average, integral, heat flow or reaction force of a field over chosen faces. | reads | **`result_id`**, `step`, **`field`**, **`faces`**, `about` |
| `results.fields` | Field names with units and meaning, for all results or for one step of one result. | reads | `result_id`, `step` |
| `results.info` | What a stored result holds: steps, readable fields, mesh, materials and how it was made. | reads | **`result_id`** |
| `results.line` | Sample a field along a straight line through the part, for example through a wall. | reads | **`result_id`**, `step`, **`field`**, **`start`**, **`end`**, `n` |
| `results.list` | List the stored results, newest first: study and revision, load, mesh, and what each run changed. | reads | `limit`, `study_id`, `study_type` |
| `results.probe` | Field values at given points inside the part, interpolated in the elements. | reads | **`result_id`**, `step`, **`fields`**, **`points`** |
| `results.sql` | Answer a question about a result with one read-only SQL query on its tables. | reads | **`result_id`**, **`sql`**, `max_rows` |
| `results.summary` | Headline numbers of a result with units and places: peaks, reactions, balance, modes, mass. | reads | **`result_id`**, `max_step_rows` |
| `results.tables` | Write a result as Parquet tables, one row per node and step, so results.sql can query it. | job, writes | **`result_id`**, `rebuild`, `float32`, `include_ip` |
| `results.top` | The distinct hot spots of a field, ranked, each with its place and a singularity warning. | reads | **`result_id`**, `step`, **`field`**, `kind`, `faces`, `bodies`, `n`, `min_separation` |
| `results.volume` | Mass, volume and centre of mass of bodies, and the average or integral of a field over them. | reads | **`result_id`**, `step`, `field`, `bodies` |

### setup

| Command | What it does | Kind | Arguments |
| --- | --- | --- | --- |
| `setup.render` | Draw a study on the part: supports, loads, thermal conditions and contacts, for the owner to confirm. | writes | **`study_id`**, `mesh_id`, `views`, `width`, `height` |

### study

| Command | What it does | Kind | Arguments |
| --- | --- | --- | --- |
| `study.check` | Say whether a study can run and why not, then describe it: assumptions, checks and the solver. | reads | **`study_id`**, `mesh_id`, `detail`, `offset` |
| `study.copy` | Copy a study, or one of its earlier revisions, into a new study to try a variant. | writes | **`study_id`**, `name`, `revision`, `note` |
| `study.create` | Start a study of a part: name, type, geometry and one material; the rest is added with study.update. | writes | `name`, `type`, `geometry_id`, `material`, `transient`, `study`, `note` |
| `study.delete` | Permanently delete one study with all its revisions; results made from it are kept. | writes | **`study_id`** |
| `study.diff` | Say in words what differs between two revisions of a study, or between two studies. | reads | **`study_id`**, `revision`, `with_revision`, `with_study_id` |
| `study.get` | Show one study as stored: every piece, its revisions and the results made from it. | reads | **`study_id`**, `revision`, `part`, `offset` |
| `study.list` | List the stored studies, the one changed last first: name, type, geometry and what each holds. | reads | `geometry_id`, `type`, `limit`, `offset` |
| `study.mesh_series` | Run a study on several meshes, coarse to fine, so that its error bands rest on how the numbers settle. | job, writes | **`study_id`**, `levels`, `ratio`, `finest_size`, `max_elements`, `owner_accepts_failed_geometry`, `owner_accepts_mesh`, `override_checks`, `note` |
| `study.run` | Run a study on a mesh as a job and store the result with its confidence card. | job, writes | **`study_id`**, `mesh_id`, `owner_accepts_failed_geometry`, `owner_accepts_mesh`, `owner_accepts_mesh_warnings`, `override_checks`, `compare_solvers`, `note` |
| `study.update` | Change a study in typed pieces: materials, supports, loads, heat, contacts, start velocities, walls and options. | writes | **`study_id`**, `expect_revision`, `name`, `type`, `geometry_id`, `add`, `replace`, `remove`, `solver`, `modal`, `buckling`, `nonlinear`, `transient`, `thermal_options`, `environment`, `mesh`, `reference_temperature`, `temperature_from`, `note` |

### system

| Command | What it does | Kind | Arguments |
| --- | --- | --- | --- |
| `system.commands` | List every engine command with its summary and flags (job, read-only, GPU). | reads | `prefix`, `include_schemas`, `load` |
| `system.doctor` | Check this machine's setup: hardware, GPUs and driver, Python packages, tools, environment. | reads | `deep`, `areas` |
| `system.doctor_deep` | The machine check plus short GPU, solver and CalculiX runs, as a job with progress. | job, GPU | `deep`, `areas` |
| `system.ping` | Check that the engine answers; returns its version and the time. | reads | none |
| `system.settings` | Show the engine's resolved machine settings (paths, GPUs of the jobs, lanes, threads) and their sources. | reads | none |
| `system.sleep` | A fake job for testing: sleeps, reports progress each step, stops when cancelled. | job | `seconds`, `steps` |
| `system.version` | Versions of the engine, Python and the main libraries (numerics, GPU, CAD, meshing). | reads | none |

### verify

| Command | What it does | Kind | Arguments |
| --- | --- | --- | --- |
| `verify.list` | List the benchmark cases and their targets (reference values and tolerances for one case). | reads | `study_type`, `tier`, `case` |
| `verify.report` | Summary and file paths of the last verification run (or a named one); one case in detail on request. | reads | `run`, `case` |
| `verify.run` | Run benchmark cases through the in-house solvers and CalculiX and compare every target with its reference. | job, writes | `cases`, `study_types`, `tiers`, `backends`, `levels`, `integration`, `max_nodes`, `threads`, `solve_timeout`, `device`, `name`, `manufactured`, `reuse` |

## Only on the command line

| Command | What it does |
| --- | --- |
| `fea serve` | Start the engine in the foreground: the HTTP API and MCP on a loopback port, announced in the discovery file. With --local it uses the in-process LocalEngine even when the engine service exists. |
| `fea stop` | Stop the running engine and wait until it has stopped (at most --timeout seconds; --no-wait returns at once). A job that is running is cut off and marked interrupted; queued jobs wait for the next start. |
| `fea mcp-headers` | For Claude Code's headersHelper: print the request headers for the engine's MCP server as one JSON object. They hold the engine's token only when CLAUDE_CODE_MCP_SERVER_URL is the running engine's own MCP address; otherwise this prints {}. |
| `fea mcp-stdio` | Serve MCP on standard input and output, for a client that starts the engine as its child process. This is an engine of its own, not a bridge to the one `fea serve` runs: a workspace belongs to one engine at a time, so it is refused while another engine has the same one. With the global option --local nothing checks that. |
| `fea commands` | List every registered command with its summary. |
| `fea schema` | Print the input and output JSON schemas of a command (all commands when none is named); with a field after the command, the name, default and meaning of everything inside that field: `fea schema study.update solver.extra`. |
| `fea version` | Print the version of this build. |
| `fea job` | Inspect, follow and cancel the engine's jobs. |
| `fea doctor` | Short for `fea system doctor`. |

These options go right after `fea`; most are also taken after the command:

| Option | Meaning |
| --- | --- |
| `--local` | Run in this process on a fresh in-process engine; no server needed. |
| `--url` | Engine address, e.g. http://127.0.0.1:47815 (default: FEA_ENGINE_URL, then the discovery file of `fea serve`). |
| `--token-file` | File holding the engine's bearer token (default: FEA_ENGINE_TOKEN, then the discovery file). |
| `--output` | json (one document, the default when standard output is not a terminal) or text. |
| `--wait` | Long-running commands: wait for the result and show progress on standard error (default). --no-wait prints the job record and returns. |
| `--timeout` | Long-running commands: stop waiting after this many seconds (exit 124). The job keeps running in the engine; with --local it is cancelled. |
| `--quiet` | No progress lines or notes on standard error; errors are still shown. |

## HTTP

Address: `http://127.0.0.1:47815`, on this machine only; `FEA_ENGINE_PORT` changes the port. Every request except
`GET /api/health` needs the header `Authorization: Bearer <token>`; `fea serve` keeps the token in the folder `.fea` of
the user profile. The full description is at `/openapi.json`.

A command takes its arguments as one JSON object: `POST /api/commands/<name>`. A command that is a job answers 202 with
the job record; `?wait=<seconds>` waits for the result, and the header `Idempotency-Key` makes a repeated request return
the same job. `?job_time_limit_s=<seconds>` and `?job_memory_limit_gb=<GB>` limit this one job, as `--job-time-limit` and
`--job-memory-limit` do on the command line. An error answers with `error.code`, `error.message` and `error.hint`.

| Request | What it does | Parameters |
| --- | --- | --- |
| `GET /api/commands` | List the commands | none |
| `GET /api/commands/{name}` | One command with its full schemas | `name` |
| `GET /api/jobs` | List jobs, newest first | `state`, `limit` |
| `GET /api/jobs/{job_id}` | One job | `job_id`, `events`, `wait` |
| `POST /api/jobs/{job_id}/cancel` | Ask a job to stop | `job_id` |
| `GET /api/jobs/{job_id}/events` | Events with seq > after | `job_id`, `after` |
| `GET /api/jobs/{job_id}/stream` | Server-sent events of a job; the stream ends when the job ends | `job_id`, `after`, `Last-Event-ID` |
| `GET /api/files` | A file inside the workspace (rendered pictures, reports) | `path` |
| `GET /api/health` | Liveness, no token needed | none |

## MCP

Address: `http://127.0.0.1:47815/mcp`, with the same token. `docs/mcp.json.example` connects Claude Code and looks the
token up by itself. There is one tool for each command above, and `job_get`, `job_list`, `job_wait` and `job_cancel`.
