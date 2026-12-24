I completed the research. The workspace rejected the write to `./codex-04-mcp-architecture.md` because the session is restricted to read-only filesystem access. The complete Markdown report follows.

# 04 - Designing an MCP-first simulation server for Claude Code

**Research date:** 2026-12-18  
**Target platform:** Windows 11 Pro for Workstations, Threadripper 3990X, 128 GB RAM, dual RTX A6000  
**Scope:** MCP architecture, agent workflows, simulation orchestration, shared application state and engineering safeguards

## 1. Executive summary

- **[High confidence] Build one persistent simulation service with a shared command API.** The GUI, MCP server and automated studies should operate on the same project revisions, jobs and results. Every engineering operation should be reachable through MCP.

- **[High confidence] Use local stdio MCP with a lightweight adapter connected to the persistent service through a secured Windows named pipe.** This provides straightforward Claude Code integration, avoids exposing a network listener and lets simulations continue when Claude Code exits.

- **[High confidence] Target MCP specification 2026-07-28 while supporting 2025-11-25 clients.** The July 2026 revision is stateless and moves long-running Tasks into an optional extension. Persistent application state must therefore have explicit identifiers. [1-2]

- **[High confidence] Start with approximately 15 carefully designed tools.** Combine declarative study definitions with separate validation, execution, result-query and explanation operations. Provide a first-class sweep tool so Claude can launch dozens of analyses in one request.

- **[High confidence] Make engineering validity a server responsibility.** A successful solver process does not establish mesh convergence, correct boundary conditions or a meaningful safety factor. Represent those judgments explicitly and prevent invalid runs from entering design recommendations.

- **[High confidence] Keep full meshes and result arrays outside MCP messages.** Return structured summaries, small contour images, resource URIs and targeted numerical queries. Maintain the full-resolution dataset in local storage shared with the viewer.

- **[Medium-high confidence] Use the official TypeScript MCP SDK 2.6.0 for a greenfield implementation.** It supports the current protocol and exposes an experimental Tasks extension with replaceable persistent storage. Rust is equally attractive if the desktop application's core is already Rust. [22-29]

- **[High confidence] Implement linear static, modal and thickness sweeps first.** Preserve an extensible study schema for thermal, buckling and nonlinear workflows. Avoid making the first release depend on a general-purpose multiphysics framework.

- **[High confidence] Benchmark solver scheduling independently of MCP.** NVIDIA's GA102 documentation specifies peak FP64 throughput at **1/64 of FP32**, correcting the owner's 1/32 assumption. Independent simultaneous studies are a particularly promising use of the two GPUs. [42]

## 2. MCP status in December 2026

### 2.1 Current specification

The [official versioning documentation](https://modelcontextprotocol.io/docs/2026-07-28/learn/versioning) identifies **2026-07-28** as the current specification. It was released July 28, 2026.

The next scheduled revision is March 30, 2027, according to the maintainers' November 11 announcement. That date is a target and should not affect the initial implementation.

The July release materially changes architecture. Earlier MCP revisions centered on a negotiated connection and session. The current revision removes the initialization handshake and protocol-level sessions. Requests carry their protocol version and client capabilities in `_meta`. Servers implement `server/discover`, which clients may use to discover capabilities and supported versions. [1-2]

The practical consequence is that a simulation server cannot rely on implicit connection state such as "the current mesh" or "the last simulation."

Every consequential operation should identify the relevant project, study revision, geometry revision, job or result explicitly.

### 2.2 Protocol features and recommended usage

| MCP feature | Current behavior | Recommended FEA use |
|---|---|---|
| Tools | Schema-defined functions invoked through `tools/call` | Engineering commands, queries and job control |
| Resources | URI-addressable data with optional templates | Study definitions, result manifests, logs and reports |
| Prompts | User-selectable instruction templates | Guided study setup and design reviews |
| Structured output | `structuredContent` with optional `outputSchema` | Machine-readable engineering results |
| Progress | `notifications/progress` for active requests | Import, validation and short preprocessing operations |
| Cancellation | Transport-specific request cancellation | Interrupt an active operation |
| Tasks extension | Optional durable asynchronous execution | Long-running meshes, solutions and batches |
| Elicitation | Structured input requests using the multi-round-trip mechanism | Resolve missing engineering assumptions |
| Sampling | Deprecated in 2026-07-28 | Avoid as an architectural dependency |
| Subscriptions | `subscriptions/listen` with notification filters | Optional resource and job updates |

The specification uses JSON Schema 2020-12 by default. If an output schema is declared, the server must provide conforming structured results. For compatibility, it should also return serialized JSON in a text content block. [6]

Tool annotations such as `readOnlyHint`, `destructiveHint`, `idempotentHint` and `openWorldHint` help clients understand side effects. The server must enforce its own authorization and validation independently of those hints.

### 2.3 Transports

| Property | stdio | Streamable HTTP |
|---|---|---|
| Lifecycle | Client launches subprocess | Independently running endpoint |
| Local setup | Very simple | Requires endpoint configuration |
| Authentication | OS process and environment controls | HTTP authorization and access controls |
| Multiple clients | Separate adapters can share a backend | Native endpoint sharing |
| Streaming | Newline-delimited JSON-RPC | JSON responses or SSE streams |
| Recommended phase | V1 | Optional later integration |

The [stdio specification](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio) requires protocol messages on stdout. Diagnostic logging belongs on stderr.

[Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) uses a single MCP endpoint accepting POST requests, with optional SSE responses. The specification requires validation of incoming Origin headers and recommends localhost binding for local installations.

Legacy HTTP+SSE is deprecated. Supporting it in a new application offers little value. [3-5]

### 2.4 Long-running Tasks

The current [Tasks extension](https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks) is identified by `io.modelcontextprotocol/tasks`.

A supporting server can convert a tool invocation into a durable task when the client declares the extension capability on that request.

The extension provides:

- `tasks/get` to retrieve status and eventual output.
- `tasks/update` to submit requested input.
- `tasks/cancel` to request cancellation.
- `notifications/tasks` through an optional subscription.

Task states are `working`, `input_required`, `completed`, `failed` and `cancelled`.

Tasks include a server-generated identifier, creation time, retention period and optional polling interval.

Important implementation details:

1. The server must persist the task before returning its handle.
2. The newer extension has no `tasks/list`.
3. Cancellation acknowledges a request to stop and may race with completion.
4. Task completion can contain a tool result with `isError: true`. Protocol completion and engineering success are separate concepts.
5. Ordinary progress notifications do not apply to Tasks. Task status and application-level progress must carry that information.

**Recommendation:** Implement durable application jobs first. Map MCP Tasks onto those jobs when supported. Maintain ordinary `get_job` and `cancel_job` tools for every client. [9-14]

## 3. Recommended application architecture

### 3.1 One authoritative simulation service

```text
        Claude Code                 Desktop GUI
             |                           |
          MCP stdio                 Local client
             |                           |
      Thin MCP adapter                   |
             |                           |
             +---- Secured local IPC ----+
                            |
                Simulation service
                ------------------
                Command dispatch
                Project/revision store
                Engineering validation
                Job scheduler
                Result query engine
                Event publication
                    |          |
                    |          +---- SQLite
                    |          +---- Artifact storage
                    |
            Isolated worker processes
            -------------------------
            Geometry import / meshing
            CPU solver workers
            GPU 0 solver workers
            GPU 1 solver workers
            Visualization / reduction
```

The persistent service is the application. The GUI is one client of that service, and the MCP adapter is another.

This structure permits:

- Claude to operate while the GUI is closed.
- The user to inspect geometry, loads and mesh settings as Claude creates them.
- Multiple Claude Code sessions to access the same project.
- Solver crashes to leave the viewer and project database intact.
- Results to survive process termination and application upgrades.

For the first implementation, the GUI shell may launch the service as a user-level background process. A system-wide Windows service adds installation and desktop-interaction complexity that this single-user application does not need.

### 3.2 Shared state model

Use an append-only engineering history combined with current project tables.

| Entity | Contents |
|---|---|
| Project | Name, units, storage root, preference defaults |
| Geometry revision | Source file, CAD parameters, content hash, topology metadata |
| Study revision | Complete immutable engineering definition |
| Selection | Persistent geometric intent and resolved entities |
| Mesh artifact | Geometry identity, meshing recipe, element statistics, quality |
| Job | Requested execution, status, owner, progress and cancellation |
| Run | Solver configuration, executable version, inputs and outputs |
| Result artifact | Full-resolution fields, summary, previews and checksums |
| Sweep | Parameter space, constraints, individual runs and rankings |
| Ledger event | Timestamp, actor, command, affected objects and outcome |

A study edit creates a new revision. Existing results retain their original revision associations.

If a human changes the wall thickness while Claude is solving an earlier revision, the existing solution remains valid for its original inputs. The GUI displays that it belongs to an older revision.

Each mutation should accept `expected_revision` and `idempotency_key`.

An unexpected revision returns a conflict containing the current revision and changed fields. Repeated submission of the same command with the same idempotency key returns the original result.

This prevents duplicated solves after timeouts and accidental overwrites during concurrent editing.

### 3.3 Storage and events

Use SQLite in write-ahead logging mode for metadata and transactional job dispatch. SQLite 3.55.0 was released December 7, 2026. SQLite is public domain. [33]

The service should own writes and keep transactions short. SQLite WAL permits concurrent readers and a writer, with one writer operating at a time.

Store large numerical arrays in immutable binary artifacts outside SQLite. The database holds identifiers, paths, checksums and indexing metadata.

Keep the live database under an application-managed local directory such as `%LOCALAPPDATA%`. Export project snapshots for backup or OneDrive synchronization. Avoid running an active WAL database inside a synchronized project folder.

Publish sequenced application events:

```json
{
  "sequence": 18243,
  "event": "job.progress",
  "project_id": "p17",
  "job_id": "j208",
  "stage": "solving",
  "completed": 6,
  "total": 9
}
```

The GUI subscribes through local IPC and can recover missing events using the sequence number. MCP resource subscriptions can mirror selected changes when clients support them.

The GUI should have an optional "Follow Claude" mode that highlights the active study, selected faces and generated plots. Users should retain control of their camera and manually inspected results.

## 4. Designing the FEA tool surface

### 4.1 Recommended initial catalog

Anthropic's [tool-design guidance](https://www.anthropic.com/research/writing-tools-for-agents) recommends consolidating commonly chained operations and controlling response size. [21]

The optimal tool count is workload-dependent. My recommendation is to begin with 15 tools and measure actual agent behavior.

| Tool | Purpose |
|---|---|
| `get_project` | Discover projects, studies, revisions and supported capabilities |
| `import_geometry` | Import an approved STEP file or existing CAD export |
| `inspect_geometry` | Query bodies, faces, dimensions and named regions |
| `put_study` | Create or atomically revise a complete study definition |
| `validate_study` | Check engineering completeness and estimate workload |
| `run_study` | Execute preprocessing, meshing, solving and postprocessing |
| `plan_sweep` | Expand parameter combinations and estimate resources |
| `run_sweep` | Execute or resume an approved batch |
| `get_job` | Retrieve progress, diagnostics and completed result IDs |
| `cancel_job` | Stop a job or remaining batch work |
| `query_results` | Retrieve exact metrics, probes and requested field reductions |
| `compare_runs` | Compare compatible runs and produce ranked tables |
| `render_view` | Produce geometry, mesh, contour, mode-shape or sweep images |
| `explain` | Explain assumptions, warnings, failure causes and metric definitions |
| `read_ledger` | Recover study history, decisions and session context |

`put_study` should accept a full declarative specification or validated partial update. Internally, material assignment, load creation and mesh configuration remain separate domain operations.

This provides composability without requiring an agent to make dozens of fragile conversational calls to construct one study.

Expose additional specialist tools when repeated evaluation demonstrates a need.

### 4.2 Example study definition

The following is a proposed application schema. Values are illustrative, with no claim that the example represents a real design.

```json
{
  "project_id": "p17",
  "geometry_revision": "g42",
  "name": "Bracket service load",
  "analysis": "linear_static",
  "materials": [
    {
      "body": "bracket",
      "material_id": "al6061_t6_rev3"
    }
  ],
  "constraints": [
    {
      "type": "fixed",
      "selection_id": "mounting_faces"
    }
  ],
  "loads": [
    {
      "type": "total_force",
      "selection_id": "loaded_pad",
      "vector": [0, 0, -500],
      "unit": "N",
      "frame": "global"
    }
  ],
  "mesh": {
    "element": "tet10",
    "target_size": {
      "value": 2,
      "unit": "mm"
    }
  },
  "requested_outputs": [
    "von_mises",
    "displacement",
    "yield_safety_factor"
  ],
  "idempotency_key": "bracket-service-001"
}
```

The corresponding JSON Schema should require:

- Explicit physical units for dimensional values.
- Enumerated study, element and load types.
- Stable entity references.
- Finite numerical values and appropriate bounds.
- Explicit coordinate frames.
- Material database revisions.
- Rejection of unknown properties in engineering definitions.

Avoid root-level schema unions. Claude Code documents that it flattens top-level `oneOf`, `anyOf` and `allOf` schemas before sending them to the Claude API. Nested discriminated variants are preferable. [15]

### 4.3 Tool descriptions

A useful description for `run_study` would be:

> Run a validated engineering study at an immutable revision. Automatically reuse compatible geometry and mesh artifacts. Returns a durable job identifier or an MCP task. Use get_job for status and query_results for validated engineering metrics. Missing constraints, unresolved selections and incompatible units prevent submission.

Descriptions should explain when to call the tool, prerequisites, side effects, identifiers returned and recovery procedures.

Validation errors should be actionable:

```json
{
  "code": "UNCONSTRAINED_BODY",
  "severity": "blocking",
  "body_id": "body_3",
  "reason": "No effective restraint or contact path",
  "suggested_action": "Review mounts or bonded interfaces"
}
```

Return correctable engineering errors through `isError: true`. Reserve JSON-RPC errors for protocol-level failures.

### 4.4 Units and geometry identity

The most dangerous integration failure may be a geometrically valid model with incorrect dimensions.

Autodesk documents that the Fusion API uses centimeters as its internal length unit, irrespective of display units. [35]

Normalize all dimensional data at controlled boundaries. A practical convention is SI internally and explicit display units externally.

Record:

- Original CAD units and bounding box.
- Imported scale factor.
- Coordinate-system transformations.
- Body volume and relevant reference dimensions.
- Material property units and provenance.

A 100 mm part arriving as a 100 cm part should trigger a dimension discrepancy warning where a known reference dimension exists.

Persistent selection requires special attention. Fusion's `entityToken` can identify an entity through `findEntityByToken`, but Autodesk explicitly cautions that token strings can change. STEP reimport introduces further identity uncertainty.

Store selections as geometric intent:

```text
mounting_faces
  body = bracket
  surface = planar
  expected_normal = -Y
  expected_count = 2
  reference_area = recorded
  location = mounting region
```

Re-resolve and verify these selections after every geometry change. Ambiguity should block the affected run and produce a highlighted preview.

## 5. Asynchronous solving and result delivery

### 5.1 Application job lifecycle

Use an application-level state machine:

```text
queued -> validating -> meshing -> solving -> postprocessing
                                             |
                                             v
                                          completed

Any active stage -> cancellation_requested -> cancelled
Any active stage -> failed
Interrupted job  -> recoverable or restart_required
```

A typical immediate response for a client without MCP Tasks is:

```json
{
  "job_id": "j208",
  "study_revision": "s31",
  "status": "queued",
  "poll_after_ms": 3000,
  "status_uri": "fea://projects/p17/jobs/j208"
}
```

When Tasks are available, the SDK exposes the same underlying job through the protocol extension.

Use stage-based progress, completed batch counts and solver-specific metrics. Avoid fabricated percentages for iterative solvers whose remaining time is unknown.

Store checkpoints where supported. On restart, reconcile database records with worker state and complete artifact manifests. Incomplete numerical files must never become published result artifacts.

Windows Job Objects provide a useful mechanism for managing solver process trees and enforcing resource limits. [32]

### 5.2 Structured engineering summaries

Every completed analysis should generate an immutable result summary with an explicit schema version.

Illustrative output:

```json
{
  "schema_version": 1,
  "run_id": "r208",
  "study_revision": "s31",
  "solver_status": "converged",
  "engineering_status": "review_required",
  "max_von_mises": {
    "value": 142.8,
    "unit": "MPa",
    "location": [23.1, 7.2, 12.0],
    "location_unit": "mm",
    "element_id": 18723,
    "sampling": "integration_point"
  },
  "max_displacement": {
    "value": 0.46,
    "unit": "mm"
  },
  "yield_safety_factor": {
    "value": null,
    "reason": "UNRESOLVED_STRESS_SINGULARITY"
  },
  "mesh_convergence": {
    "status": "not_verified"
  },
  "warnings": [
    "SUSPECT_REENTRANT_CORNER_PEAK"
  ],
  "artifacts": {
    "manifest": "fea://runs/r208/manifest",
    "stress_plot": "fea://runs/r208/stress.png"
  }
}
```

These numbers demonstrate the schema only.

A modal result should include frequencies in Hz, mode-shape artifact references, normalization conventions, modal mass participation where available and rigid-body mode classification.

Thermal results should identify temperature conventions and time. Buckling results should preserve the reference load case and load multiplier.

### 5.3 Large arrays and images

Consider one million nodes with nine FP64 result components.

- Binary data requires 72 MB.
- Base64 encoding requires approximately 96 MB.
- JSON numerical arrays can be considerably larger.

This is inappropriate for LLM context and ordinary MCP result transport.

Provide three access levels:

1. **Summary:** Engineering extrema, locations, warnings, convergence and comparison metrics.
2. **Targeted query:** Values at coordinates, named selections, paths or specified entities.
3. **Full artifact:** Local binary files accessible to the viewer or an explicitly authorized export operation.

Recommended resource examples:

```text
fea://projects/p17/studies/s31
fea://runs/r208/summary
fea://runs/r208/manifest
fea://runs/r208/plots/von-mises
fea://sweeps/sw5/results
```

Support `resource_link` content blocks and ordinary query tools. Client support for resource navigation varies.

For Claude's visual interpretation, return an MCP image content block containing a PNG. Claude Code officially supports inline image results. [6,15]

Generate deterministic engineering plots with:

- Visible units and color legend.
- Consistent camera orientation.
- Actual deformation amplification factor.
- Explicit result component.
- Annotated extrema.
- Optional original-shape outline.
- Comparable color ranges across designs.

Use an initial preview target around 1024 pixels. Make higher-resolution renders available on demand.

The numerical result remains authoritative. Claude should never estimate a peak stress by reading a color legend when the exact value is available.

## 6. Engineering validation and guardrails

### 6.1 Validation stages

| Stage | Required checks |
|---|---|
| Geometry | Closed solids, scale, body identity, invalid topology |
| Setup | Material completeness, valid loads, restraint paths, contacts |
| Mesh | Element validity, Jacobians, thin features, local resolution |
| Solve | Solver termination, residual criteria, failed increments |
| Postprocessing | Finite results, reactions, expected fields, units |
| Design review | Mesh convergence, singularity assessment, design criteria |

The server should distinguish at least four engineering outcomes:

- `verified_for_requested_checks`
- `provisional`
- `review_required`
- `invalid`

These labels identify the coverage of application checks. They do not constitute engineering certification.

### 6.2 Underconstraint and numerical failure

COMSOL's structural mechanics documentation identifies insufficient restraints as a cause of singular or ill-conditioned stiffness matrices. [37]

Check disconnected bodies, effective restraints and possible rigid-body motion before solving.

Free-free modal analysis legitimately contains rigid-body modes. Differentiate this intentional configuration from an accidentally unconstrained static model.

For failed nonlinear or iterative solves, expose diagnostics and the last available state through an explicitly provisional diagnostic path. Exclude those states from reported final metrics and optimization rankings.

### 6.3 Singular stresses and convergence

Sharp re-entrant corners, point loads and idealized fixed boundaries can produce singular stress fields. Refining the mesh can increase the reported peak indefinitely. [38]

A dangerous agent behavior would be to treat the largest displayed stress as a universally meaningful design criterion.

Implement:

- Automatic geometric hotspot identification.
- Peak tracking over successive mesh refinements.
- Comparison at consistent physical locations.
- Separate raw and appropriately scoped engineering metrics.
- Explicit justification for any exclusion region.

Autodesk's own mesh-convergence guidance describes successive refinement comparisons and notes that displacement can converge earlier than stress. [39]

For a first implementation, offer a configurable convergence policy with separate thresholds for displacement, stress measures and frequency. Exact tolerances should be validated against representative engineering problems.

### 6.4 Safety factors

For suitable ductile materials, yield strength divided by equivalent von Mises stress is a common static yield safety factor and Fusion's documented default. [40]

The application should select criteria explicitly by material model and intended failure mode.

Withhold a decision-grade factor when yield data is missing, the applicable stress is singular, the material model is inappropriate or the solution failed required convergence checks.

The `explain` tool should return the governing equation, input properties, result location, criterion, assumptions and reason for any withheld metric.

## 7. Parametric sweeps as a first-class capability

This is the highest-value product feature.

The user should be able to request:

> Find the lightest wall thickness from 2 to 6 mm that satisfies my stress, displacement and first natural frequency requirements.

Claude should produce a study plan, run the batch, inspect anomalous cases and present a defensible recommendation.

### 7.1 Proposed sweep definition

```json
{
  "project_id": "p17",
  "study_revisions": ["static31", "modal12"],
  "parameters": [
    {
      "name": "wall_thickness",
      "source": "fusion_parameter",
      "values": [2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6],
      "unit": "mm"
    }
  ],
  "objective": "minimize_mass",
  "constraints": [
    {
      "metric": "yield_safety_factor",
      "operator": ">=",
      "value": 2
    },
    {
      "metric": "max_displacement",
      "operator": "<=",
      "value": 0.5,
      "unit": "mm"
    },
    {
      "metric": "first_elastic_frequency",
      "operator": ">=",
      "value": 100,
      "unit": "Hz"
    }
  ],
  "max_solver_jobs": 18,
  "idempotency_key": "wall-study-001"
}
```

The engineering constraints above are illustrative.

Nine thicknesses produce 18 requested analyses before convergence reruns. Prefer one compatible mesh per geometry variant shared by static and modal calculations.

### 7.2 Fusion integration

Autodesk provides an official API example that updates model parameters and exports STEP files. [34]

Use the existing Fusion integration to:

1. Record the original parameter values and document identity.
2. Apply a candidate parameter set.
3. Recompute the model.
4. Export geometry and selection metadata.
5. Verify dimensions and body mappings.
6. Restore the original design after export.

For reliability, add a dedicated parameter-export batch operation to the existing Fusion MCP server or its underlying add-in.

Fusion API calls need to run on Fusion's main thread. Autodesk documents custom events as the supported mechanism for coordinating background work with that thread. [36]

Serialize CAD mutation and export, then pipeline imported variants into independent mesh and solver workers.

Where a variable is genuinely a shell-section thickness, permit direct section-property sweeps without CAD regeneration. Confirm that the shell approximation is suitable for the requested study.

### 7.3 Comparing and optimizing designs

`compare_runs` should return a compact table with columns for thickness, mass, peak stress, maximum displacement, safety factor, first elastic frequency, validation status and governing constraint.

Return supporting plots:

- Thickness versus stress.
- Thickness versus displacement.
- Thickness versus frequency.
- Mass versus feasibility.
- Mesh-convergence history for candidate winners.

Account for eigenmode crossings. Frequency ordering alone may cause the agent to compare different mode families as geometry changes. COMSOL documents this problem and mode-shape overlap methods for tracking corresponding eigenmodes. [41]

For V1, use deterministic grids followed by bounded refinement around promising candidates.

Let Claude choose the initial objectives, request further investigation and interpret tradeoffs. The service should own parameter expansion, feasibility checks, caching, retry policy and numeric optimization.

A result is eligible for an automated recommendation only when all required checks pass. Unknown values fail that eligibility test.

A synthetic check of an eight-condition eligibility rule confirmed that only the all-true combination passed out of 256 Boolean combinations. Missing and null conditions also failed. This checks the proposed logical policy, without testing solver correctness.

### 7.4 Resumability and caching

Derive separate content identities for:

```text
geometry = source + parameter values + export settings
mesh     = geometry + mesher version + mesh recipe
system   = mesh + material model + constraints
solution = system + loads + solver settings + precision
report   = solution + metric definitions + validation policy
```

Reuse only compatible artifacts. A load-only change may permit matrix or factorization reuse, depending on the solver and boundary conditions.

Persist sweep membership and individual job states. A new Claude session should recover the campaign through `get_project` and `read_ledger`, even when the original MCP task has expired.

## 8. Implementation stack and licensing

### 8.1 MCP SDK comparison

Versions below were checked against release sources on December 18, 2026. [22-29]

| Component | Verified release | License | Assessment |
|---|---|---|---|
| Official TypeScript MCP SDK | 2.6.0, Dec 17, 2026 | Apache-2.0 | Recommended greenfield adapter |
| Official Python MCP SDK | 2.4.0, Dec 18, 2026 | MIT | Excellent engineering integration, Tasks extension currently missing |
| Independent FastMCP | 4.2.10, Dec 15, 2026 | Apache-2.0 | Productive Python alternative with optional Tasks package |
| Official Rust MCP SDK `rmcp` | 3.16.0, Dec 17, 2026 | Apache-2.0 | Strong native integration and current Tasks support |
| SQLite | 3.55.0, Dec 7, 2026 | Public domain | Recommended project and job metadata store |

TypeScript, Python and Rust are all listed as Tier 1 in the official MCP SDK documentation.

The official Python SDK's current migration documentation explicitly states that it has not implemented the redesigned Tasks extension. Its v2 API uses `MCPServer`. The older bundled `mcp.server.fastmcp` API has been removed.

Independent FastMCP 4 supports the current protocol and offers long-running execution through the separately installed `fastmcp-tasks` extension.

The [TypeScript Tasks implementation](https://ts.sdk.modelcontextprotocol.io/v2/servers/tasks.html) supplies an experimental extension API and a replaceable four-method task store. Use the application's persistent job store behind that interface.

If implementing the desktop core in Rust, `rmcp` has a documented server-side task manager and would remove the need to distribute Node.js solely for MCP.

**Recommendation:** Choose the language that minimizes the total application stack. TypeScript is my default for an application already using a web-based GUI. Rust is my default for a native Rust desktop shell. Python is particularly useful for solver adapters and engineering automation.

No credible cross-language benchmark was found for MCP-mediated FEA workloads on the owner's workstation. Any performance ranking remains unverified.

### 8.2 Local authentication

Use a user-specific Windows named pipe with an explicit access-control descriptor limited to the current logon SID. Microsoft documents this approach for preventing access from other users and sessions. [31]

Reject remote pipe clients. Bind each application request to an authenticated principal and permitted project.

Additional safeguards:

- Restrict imports and exports to approved directories.
- Validate canonical paths and file types.
- Avoid generic Python, PowerShell and arbitrary solver-command execution tools.
- Limit mesh sizes, memory, concurrent jobs and wall time.
- Treat imported CAD names, solver logs and external documents as untrusted data.
- Authorize job reads, updates and cancellation individually.

If an HTTP endpoint is added later, use the MCP authorization specification, validate Origin, bind to loopback by default and protect every request.

### 8.3 Licensing implications

The recommended SDKs and SQLite do not introduce GPL-family copyleft obligations through their listed licenses. Apache-2.0 and MIT still require appropriate copyright and license handling. Preserve applicable notices and audit the packaged dependency tree.

For any separately selected solver or CAD component:

- **GPL:** Distribution of a combined derivative program can require corresponding source and GPL-compatible licensing. Independent aggregation has different treatment.
- **LGPL:** Proprietary applications can generally use covered libraries subject to license conditions, including modification and replacement or relinking provisions.
- **AGPL:** Modified covered programs can create additional source-offer obligations when users interact with them remotely over a network.

Separating an executable through IPC is useful engineering isolation. The legal classification depends on the actual integration and distribution arrangement. Obtain a licensing review before shipping combined solver packages. [43]

## 9. Claude Code integration

### 9.1 Project configuration

Claude Code 2.1.353 was released December 18, 2026. The current [Claude Code MCP documentation](https://code.claude.com/docs/en/mcp) describes both older and newer MCP client runtimes. [15-16]

Recommended `.mcp.json`:

```json
{
  "mcpServers": {
    "fea": {
      "type": "stdio",
      "command": "${FEA_HOME}/fea-mcp.exe",
      "args": ["--connect-local"],
      "timeout": 120000
    }
  }
}
```

This is a proposed executable interface.

Project-scoped MCP servers normally require interactive approval. Review project configuration before permitting unattended execution.

Claude Code separates MCP server startup timeouts from tool execution timeouts. Long solves should return durable job or task handles before ordinary execution timeouts become relevant.

### 9.2 Client limits and Tasks support

| Claude Code behavior | Documented value |
|---|---|
| MCP output warning | 10,000 tokens |
| Default MCP output limit | 25,000 tokens |
| Default foreground text persistence threshold | 50,000 characters |
| Maximum tool-specific text threshold | 500,000 characters |
| HTTP/SSE response or individual event limit | 16 MiB after decompression |
| Default upfront tool description limit | 4,096 characters |
| Tool-search-loaded description limit | 16,384 characters |

Successful oversized text results may be saved to the session's tool-results directory. Images have different handling and remain subject to token limits.

Set a product target of fewer than 2,000 tokens for routine engineering summaries. Paginate larger results and retrieve detailed sections explicitly.

Claude Code documents native server-side MCP Tasks in eligible terminal sessions beginning with v2.1.304. Feature flags, protocol negotiation, interactive mode and client surface affect availability. VS Code and local desktop support have additional requirements.

A stdio adapter stops when Claude Code exits. The persistent service must maintain accepted jobs independently.

### 9.3 Skills, prompts and hooks

Use a short project `CLAUDE.md` containing persistent engineering rules:

```text
Always inspect geometry and confirm physical units.

Record material provenance, operating loads and restraints.

Validate each study before execution.

Use the sweep tools for parameter studies.

Do not rank unconverged or invalid results.

Report assumptions, governing constraints and run IDs.

Use numerical queries for exact values.
Use rendered views to inspect spatial behavior.
```

Provide a local `.claude/skills/fea-study/SKILL.md` containing detailed setup procedures, convergence practices, material selection rules and example workflows.

Claude Code 2.1.353 also announced general availability of skills supplied over MCP. These are useful for distributing workflow guidance associated with particular solver capabilities. Their availability remains dependent on client configuration. [16,18]

Expose MCP prompts such as:

```text
/fea:prepare_static_study
/fea:thickness_sweep
/fea:review_results
/fea:diagnose_nonconvergence
```

Claude Code also supports resource references using syntax such as:

```text
@fea:fea://runs/r208/summary
```

Use `PreToolUse` hooks matching `mcp__fea__run_sweep` to request confirmation for unusually expensive batches. `PostToolUse` hooks can record significant outputs or prompt Claude to summarize warnings. [17]

The application's own validation and authorization remain authoritative across all clients.

Finally, the local solver can operate offline, but normal Claude Code model interaction sends data over the network. Explicitly control which geometry images, material information and results are returned to the model. [20]

## 10. Prior art and practical lessons

The following projects provide evidence of implementation patterns. Repository capabilities are reported from their documentation and were not independently executed.

| Project | Exposed functionality | Lesson |
|---|---|---|
| Autodesk FusionMCPSample | Fusion API script execution and documentation lookup | Official integration precedent, but generic scripting requires careful containment |
| fozzfut/FusionMCP | Parameters, STEP export, screenshots, undo | Useful basis for geometry-variant automation |
| neka-nat/freecad-mcp | CAD editing, screenshots, CalculiX analysis | Existing CAD-to-FEA conversational workflow |
| Blender MCP | Socket-connected add-in, scene inspection, Python execution | Strong visual feedback pattern with substantial scripting privileges |
| Onshape Labs MCP | FeatureScript authoring and metadata access | Separate capability-specific servers can limit scope |
| benchwire/mcp-fea | STEP inspection, validation, asynchronous CalculiX static/modal solutions, plots | Closest example of a compact FEA tool architecture |
| carlomontec/calculix-mcp-rs | Deck inspection, mesh checks, solve monitoring, convergence and result queries | Valuable result-query design reference, AGPL-3.0 |
| 0xFFD/openfoam-mcp | Detached CFD jobs, residual monitoring, rendering | Useful precedent for persistent jobs and compact outputs |
| ekstanley/ccFenics-plugin | 38 documented FEniCSx tools, PDE definition and visualization | Demonstrates flexibility and the cost of exposing low-level numerical operations |

Sources [44-52].

The OpenFOAM server released v0.2.0 on December 13, 2026. The CalculiX Rust repository had no published GitHub releases at inspection. Treat these projects as implementation references pending code review and testing.

### 10.1 Commercial vendors

**Ansys.** The Solution Application Framework documents an experimental MCP server for project management, workflow transactions and file exchange. Its documentation warns that large files enter the LLM context and that authentication is unsupported in the described configuration. Mechanical's beta Mesh Agent separately demonstrates conversational meshing and remediation. [53]

**Altair.** HyperWorks Copilot is documented as a natural-language support assistant using Altair knowledge sources. A generally available first-party HyperMesh MCP server providing complete local simulation execution was unverified. [54]

**Siemens.** The December 2, 2026 release announcement for Simcenter STAR-CCM+ 2612 explicitly documents native MCP servers for simulation inspection and modification. [55]

**SimScale.** Its MCP server supports CAD preparation, setup, meshing, execution and result inspection with permissions and audit history. Its infrastructure is cloud-based. [56]

SimScale's [December 1 comparative study](https://www.simscale.com/blog/ai-agents-engineering-simulation-paper-plane/) is particularly relevant. It compared specialized simulation agents and Claude Code orchestrating CAD and simulation directly.

All three approaches completed the CFD design exercise. The general-purpose agent skipped a mesh check and consumed approximately 3.3 core-hours per run, compared with 1.5-1.6 for the specialized agent.

This was a vendor-authored case study on one CFD problem. Independent reproduction and generalization to local structural FEA are unverified.

The practical lesson is strong nevertheless. Domain-specific procedures and compute controls materially influence agent behavior, even when the underlying tools are available to every approach.

## 11. Prototype plan and risks

### 11.1 First prototypes

| Priority | Prototype | Acceptance criterion |
|---|---|---|
| 1 | Persistent service and stdio adapter | Two Claude sessions and GUI observe one project |
| 2 | STEP import and named selections | Changing thickness preserves or explicitly rejects selection mappings |
| 3 | Linear static verification | Cantilever displacement and reactions agree with analytical expectations within declared tolerances |
| 4 | Modal verification | Known benchmark frequencies and rigid modes are correctly classified |
| 5 | Nine-point thickness sweep | All 18 requested analyses are tracked, recoverable and comparable |
| 6 | Failure injection | Duplicate submissions, cancellations, crashes and stale revisions recover safely |
| 7 | Engineering safeguards | Singular hotspots and incomplete solves cannot produce accepted design recommendations |
| 8 | Hardware scheduling | Measure throughput across CPU-only, one-GPU and two-GPU schedules |

Suggested product targets, subject to measurement:

- Ordinary project queries below 100 ms when cached.
- Job submission acknowledgments below 500 ms.
- GUI progress updates within 250 ms.
- Zero duplicated jobs under repeated identical submissions.
- All engineering recommendations traceable to immutable run IDs.

These are proposed acceptance targets, not measured benchmarks.

### 11.2 Highest risks

**Geometry selection drift.** A changed CAD feature silently moves a load or restraint. Prototype this before investing heavily in multiphysics.

**False confidence.** An agent may report plausible results from an invalid setup. Enforce engineering quality gates and expose verification evidence.

**Task interoperability.** MCP Tasks and Claude Code client behavior continue evolving. Retain durable application-level job APIs.

**GPU utilization.** Numerical precision, solver sparsity, preconditioning and data movement will govern performance. Measure end-to-end sweep throughput on the actual workstation.

**Data exposure.** Local execution does not guarantee that information returned to a remote model stays local. Provide explicit data-disclosure settings.

**Scope expansion.** Nonlinear contact, explicit impact and conjugate heat transfer introduce substantial numerical and diagnostic complexity. Preserve extension points without requiring their availability in V1.

## 12. Decisions for the owner

### Decision 1 - What owns the simulation state?

**Recommend a persistent, user-level simulation service.**

This provides live GUI synchronization, resumability, multiple clients and solver isolation with one authoritative project history.

### Decision 2 - How much engineering logic should Claude own?

**Recommend declarative study definitions and server-enforced engineering procedures.**

Claude should interpret design intent, plan experiments and communicate results. The application should own reproducible numerical workflows, validation, caching and feasibility judgments.

### Decision 3 - Which MCP implementation should ship?

**Recommend the official TypeScript SDK 2.6.0 if the UI stack is TypeScript-oriented. Choose Rust `rmcp` 3.16.0 if the core is already Rust.**

Both support the current protocol and long-running Tasks. Keep the external tool contract independent of implementation language.

### Decision 4 - What constitutes a successful V1?

**Recommend a complete, reliable thickness-optimization workflow covering static stress and modal frequency.**

The compelling demonstration is a conversation in which Claude creates nine geometry variants, executes 18 analyses, rejects invalid candidates, refines the winning design and presents a traceable recommendation with synchronized interactive plots.

That workflow establishes the architectural foundation needed for subsequent thermal, buckling, nonlinear and event-simulation capabilities.

## 13. Sources

All sources below were consulted during this research. Repository documentation establishes reported capabilities and licensing, without independent runtime verification.

### MCP specification

1. [MCP versioning](https://modelcontextprotocol.io/docs/2026-07-28/learn/versioning), [July release announcement](https://blog.modelcontextprotocol.io/posts/2026-07-28/), [release schedule](https://blog.modelcontextprotocol.io/posts/mcp-release-cycle/) - Current revision and planned release cadence.
2. [Versioning and compatibility](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning), [key changes](https://modelcontextprotocol.io/specification/2026-07-28/changelog) - Stateless requests, discovery and compatibility.
3. [MCP stdio transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio) - Subprocess communication and framing.
4. [MCP Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) - HTTP behavior, SSE and Origin requirements.
5. [MCP authorization](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) - HTTP authorization and stdio distinctions.
6. [MCP tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools), [schema reference](https://modelcontextprotocol.io/specification/2026-07-28/schema) - Structured results, JSON Schema, content types and annotations.
7. [MCP resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources) - URI resources and templates.
8. [MCP prompts](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts) - User-controlled prompt templates.
9. [Progress](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/progress) - Progress tokens and notification behavior.
10. [Cancellation](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/cancellation) - Transport-specific cancellation.
11. [Subscriptions](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions) - Notification streams and resource updates.
12. [Elicitation](https://modelcontextprotocol.io/specification/2026-07-28/client/elicitation) - Structured user input and sensitive interactions.
13. [Sampling](https://modelcontextprotocol.io/specification/2026-07-28/client/sampling) - Deprecation status.
14. [Tasks extension specification](https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks) - Task creation, polling, retention, input and cancellation.

### Claude Code

15. [Claude Code MCP documentation](https://code.claude.com/docs/en/mcp) - Configuration, limits, runtime negotiation, images, prompts and Tasks.
16. [Claude Code changelog](https://code.claude.com/docs/en/changelog), [GitHub releases](https://github.com/anthropics/claude-code/releases) - Version 2.1.353 and MCP skills availability.
17. [Hooks reference](https://code.claude.com/docs/en/hooks) - Tool event matchers and intervention points.
18. [Claude Code skills](https://code.claude.com/docs/en/skills) - Project skills and MCP-supplied skills.
19. [Project memory](https://code.claude.com/docs/en/memory) - CLAUDE.md scope and persistent instructions.
20. [Claude Code data usage](https://code.claude.com/docs/en/data-usage) - Network communication and model interaction.
21. [Anthropic, Writing effective tools for AI agents](https://www.anthropic.com/research/writing-tools-for-agents) - Tool consolidation, descriptions and context efficiency.

### SDKs and local implementation

22. [Official MCP SDK directory](https://modelcontextprotocol.io/docs/2026-07-28/sdk) - SDK tier classifications.
23. [TypeScript SDK releases](https://github.com/modelcontextprotocol/typescript-sdk/releases), [server package manifest](https://raw.githubusercontent.com/modelcontextprotocol/typescript-sdk/main/packages/server/package.json) - Version 2.6.0 and Apache-2.0 license.
24. [TypeScript Tasks API](https://ts.sdk.modelcontextprotocol.io/v2/servers/tasks.html), [protocol migration guide](https://ts.sdk.modelcontextprotocol.io/v2/migration/support-2026-07-28) - Persistent task-store interface and compatibility.
25. [Python MCP SDK 2.4.0](https://pypi.org/project/mcp/2.4.0/) - Release date and MIT license.
26. [Python SDK migration guide](https://py.sdk.modelcontextprotocol.io/migration/) - Removed APIs and current Tasks limitation.
27. [FastMCP 4.2.10](https://pypi.org/project/fastmcp/4.2.10/), [FastMCP 4 changes](https://gofastmcp.com/docs/getting-started/whats-new) - Release, license and optional Tasks package.
28. [Rust SDK releases](https://github.com/modelcontextprotocol/rust-sdk/releases), [Cargo manifest](https://raw.githubusercontent.com/modelcontextprotocol/rust-sdk/main/Cargo.toml) - Version 3.16.0 and Apache-2.0 license.
29. [Rust task manager](https://docs.rs/rmcp/latest/rmcp/task_manager/index.html) - Server-side Tasks extension.
30. [Node.js releases](https://nodejs.org/en/about/previous-releases), [Node.js license](https://raw.githubusercontent.com/nodejs/node/v26.x/LICENSE) - Node 26 LTS availability and runtime redistribution terms.
31. [Microsoft named pipe security](https://learn.microsoft.com/en-us/windows/win32/ipc/named-pipe-security-and-access-rights), [CreateNamedPipe](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-createnamedpipea) - Windows IPC access controls.
32. [Microsoft Job Objects](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects) - Worker management and resource controls.
33. [SQLite WAL](https://www.sqlite.org/wal.html), [release history](https://www.sqlite.org/changes.html), [copyright](https://www.sqlite.org/copyright.html) - Concurrency, current release and public-domain status.

### Engineering and licensing

34. [Fusion parameter-to-STEP sample](https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/SetParametersFromACsvFileAndExportToSTEP_Sample.htm) - Parametric export workflow.
35. [Fusion units](https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/Units_UM.htm), [BRepFace entity tokens](https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/fusion_BRepFace_entityToken.htm) - Unit conversion and persistent selection limitations.
36. [Fusion API threading](https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/Threading_UM.htm) - Main-thread operations and custom events.
37. [COMSOL Structural Mechanics User's Guide 6.4](https://doc.comsol.com/6.4/doc/com.comsol.help.sme/StructuralMechanicsModuleUsersGuide.pdf#page=171) - Rigid-body modes and insufficient restraints.
38. [COMSOL geometry and singularities](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/comsol_ref_geometry.23.003.html) - Stress behavior near sharp re-entrant corners.
39. [Autodesk mesh convergence](https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-MESH-CONVERGENCE.htm) - Refinement and consistent evaluation locations.
40. [Autodesk safety factor calculation](https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-SAFETY-FACTOR-CALC-CONCEPT.htm) - Yield and ultimate strength criteria.
41. [COMSOL eigenmode tracking](https://www.comsol.com/support/learning-center/article/tracking-eigenmodes-in-parameter-sweeps-89591) - Mode crossings and correlation.
42. [NVIDIA GA102 architecture whitepaper](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf#page=10) - RTX A6000 architecture and FP64 throughput.
43. [GPLv3](https://spdx.org/licenses/GPL-3.0-only.html), [LGPLv3](https://spdx.org/licenses/LGPL-3.0-only.html), [AGPLv3](https://spdx.org/licenses/AGPL-3.0-only.html), [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), [MIT](https://opensource.org/license/mit) - License obligations and distribution considerations.

### Prior art

44. [Autodesk FusionMCPSample](https://github.com/AutodeskFusion360/FusionMCPSample) - Official Fusion MCP reference implementation.
45. [fozzfut/FusionMCP](https://github.com/fozzfut/FusionMCP/blob/main/README.md) - Parameter editing, STEP export and screenshots.
46. [FreeCAD MCP tools](https://github.com/neka-nat/freecad-mcp/blob/main/docs/tools.md) - FEM analysis, headless execution and screenshots.
47. [Blender MCP](https://github.com/ahujasid/mcp-for-blender/blob/main/README.md) - Desktop add-in and socket architecture.
48. [Onshape FeatureScript MCP](https://www.onshape.com/en/features/featurescript-mcp), [Metadata MCP](https://www.onshape.com/en/blog/metadata-mcp-server-ai-cad-design-data) - Vendor-operated CAD integrations.
49. [benchwire/mcp-fea](https://github.com/benchwire/mcp-fea) - Compact asynchronous static/modal FEA workflow.
50. [calculix-mcp-rs](https://github.com/carlomontec/calculix-mcp-rs), [license](https://raw.githubusercontent.com/carlomontec/calculix-mcp-rs/main/LICENSE) - Local CalculiX orchestration and AGPL implications.
51. [0xFFD/openfoam-mcp](https://github.com/0xFFD/openfoam-mcp), [releases](https://github.com/0xFFD/openfoam-mcp/releases) - Detached CFD execution, monitoring and rendering.
52. [ccFenics-plugin](https://github.com/ekstanley/ccFenics-plugin) - FEniCSx MCP tool catalog and skill integration.
53. [Ansys SAF MCP server](https://saf.ansys.com/version/stable/user_guide/backend/apis/mcp_server.html), [Mechanical Mesh Agent](https://ansyshelp.ansys.com/public/Views/Secured/corp/v271/en/mech_beta/mech_beta_mesh_agent.html) - Commercial automation capabilities and documented limitations.
54. [Altair HyperWorks application documentation](https://help.altair.com/hwsolvers/altair_help/topics/getting_started/hw_licensing_hwd_application_unit_draw_r.htm) - Copilot and PhysicsAI capabilities.
55. [Siemens STAR-CCM+ 2612 release announcement](https://blogs.sw.siemens.com/simcenter/whats-new-simcenter-star-ccm-2612/) - Native simulation MCP servers.
56. [SimScale MCP server](https://www.simscale.com/technology/mcp/), [comparative agent study](https://www.simscale.com/blog/ai-agents-engineering-simulation-paper-plane/) - End-to-end commercial simulation tools and observed agent workflow differences.