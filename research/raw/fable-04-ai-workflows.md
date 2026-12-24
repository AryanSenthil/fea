# Fable-04: Designing the agent experience: from "help me pick the wall thickness" to a trustworthy answer

Research date: 2026-12-18. Scope: how Claude Code should run FEA for a human through the planned MCP-first app so answers are correct, explainable and fast, and how to evaluate that it works. Facts are cited inline with [n] referring to the numbered sources at the end. Items I could not verify are marked "unverified". Tool names used in the scenarios are a proposed vocabulary (opinion), not an existing API.

## 1. Executive summary

1. Build one agent with a repair loop, not a multi-agent pipeline. A Sep 2026 ablation on CAE agents found a single-agent harness matched or beat multi-agent systems (FoamBench 96.4% vs 88.2%), execution-feedback repair was the main driver (71.8% to 96.4%), scripted reflection "adds nothing", and solver tutorials were the largest single gain (80.9% to 96.4%) [1]. For us: Claude Code + skills with solver-specific guidance + tools that return actionable errors. Confidence: high.
2. Trust must be computed by the server, not asserted by the model. Every solve should return a machine-generated verification block (load balance, convergence estimate, singularity flag, energy ratios for explicit, hand-calc comparison) as MCP `structuredContent` validated by an `outputSchema` [8]; the agent summarizes it into a "confidence card" but never computes it. Confidence: high.
3. Refuse to solve under-specified studies. SciConvBench (May 2026) found frontier models "often make silent assumptions and implicit specification repairs" and the best model resolved only 52.7% of disambiguation cases in fluid mechanics [4]. The server should return a tool execution error (`isError: true`, which MCP says enables model self-correction [8]) listing missing fields; the main agent then asks via AskUserQuestion. Note AskUserQuestion is removed from every subagent [12], so clarification must happen in the main thread. Confidence: high.
4. Numbers first, pictures second. Return results as structured JSON plus `resource_link` images [8]; images cost ceil(w/28) x ceil(h/28) tokens, capped at 1568 tokens for standard models and 4784 for the high-resolution tier [15], so a 1024x768 render is about 1,036 tokens. Use vision for shape sanity (deformed shape, hot-spot location), not for reading values. Confidence: medium.
5. Long runs: expose `run.submit` as an MCP task (experimental, spec 2025-11-25, SEP-1686; Claude Code from v2.1.304) with polling, cancellation and `input_required` [7][9][10]; Claude Code auto-backgrounds MCP calls past two minutes [10]. Gate expensive runs with `run.estimate` plus a PreToolUse hook (`if` rule, `permissionDecision: "deny"`) [11]. Confidence: high on mechanisms, medium on UX.
6. Decision log: an append-only study ledger in the project (JSONL + Markdown), referenced from CLAUDE.md (target under 200 lines) and path-scoped `.claude/rules/` [13]. Auto memory (MEMORY.md, loaded up to the first 200 lines or 25KB) is for preferences, not engineering decisions [13]. Confidence: medium-high.
7. Evaluate on two layers: a solver-level benchmark with analytical answers (no LLM involved) and an agent-level suite run with `claude plugin eval` (v2.1.269+, 3 runs per case, threshold 1.0, no-plugin baseline, six grader types, mock MCP servers) [14]. Confidence: high.
8. Materials: no permissively licensed, FEA-ready JSON database exists (MatWeb export is paid, EULA redistribution terms not found [16]; FreeCAD cards sit in an LGPL-2.1-or-later code base with no separate data license found [17]; the one open interchange project is an MIT prototype with one material [18]). Ship a small curated in-house JSON set with provenance and read Fusion's library at session time via `Material.materialProperties` [19]. Confidence: medium.
9. Safety factors are policy, not inference. Encode a table (aircraft 1.5 on limit loads per 14 CFR 25.303 [20]; NASA typical 1.4 ultimate / 1.25 yield [21]; ASME VIII Div 1 margin 3.5 on tensile since 1 July 1999 [22]; +/-20% frequency separation as a common rule of thumb [23]) and require the human to pick or confirm. Confidence: high on facts, medium on UX.
10. The literature's failure modes are specific and testable: wrong physics interface, an early wrong decision cascading, a default value exported as a result (FEABench's 20 C case) [2][3], a mesh that does not represent the intended geometry but still runs, and errors that produce no error message [5]. Design one check per failure mode. Confidence: high.

## 2. Findings by key question

### 2.1 Proposed tool vocabulary (needed to read the scenarios)

Opinion, informed by the MCP tools spec [8] and tasks spec [9]. Names follow the spec's allowed character set (letters, digits, `_`, `-`, `.`) [8].

| Group | Tools | Notes |
| --- | --- | --- |
| Geometry | `geom.import_step`, `geom.inspect`, `geom.set_param` (via Fusion MCP) | `inspect` returns bodies, bounding box, volumes, named faces, detected thin walls (min thickness per body), holes and fillets |
| Materials | `mat.search`, `mat.get`, `mat.from_fusion` | every record carries `source`, `date`, `confidence` fields |
| Study | `study.create`, `study.set_material`, `study.set_constraint`, `study.set_load`, `study.set_contact`, `study.validate` | `validate` returns `missing[]`, `ambiguous[]`, `assumed[]` and refuses to solve if `missing` is non-empty |
| Mesh | `mesh.generate`, `mesh.quality` | size, order (1st/2nd), through-thickness count |
| Run | `run.estimate`, `run.submit` (task), `run.status`, `run.cancel` | `estimate` returns DOF count, predicted wall time, memory, GPU/CPU path |
| Results | `res.summary`, `res.probe`, `res.image`, `res.compare`, `res.history` | `summary` is `structuredContent`; `image` returns a `resource_link` to a PNG with a fixed camera name |
| Verify | `verify.balance`, `verify.converge`, `verify.singularity`, `verify.energy`, `verify.handcalc` | server-side, deterministic |
| Sweep | `sweep.run`, `sweep.table` | parametric studies as one task |
| Log | `log.decision`, `log.read` | append-only ledger |

### 2.2 Five scenarios as tool-call sequences

Each scenario lists what the agent must know, the call order, what it asks, what it checks, and what it reports.

#### Scenario A: wall thickness of a bracket (hero workflow)

Must know: load magnitude, direction and application face; mounting faces; material; design criterion (yield-based safety factor and/or deflection limit); whether the load is static; thickness range and step.

1. `geom.import_step(path)` or `geom.inspect(fusion_doc)`: returns bodies, named faces, bounding box, detected min wall (e.g. 3 mm), parameter list from Fusion (e.g. `wall_t`).
2. `mat.from_fusion(body)`: reads the assigned Fusion material (e.g. Autodesk's training lists 6061 at 68.9 GPa, 0.33, 275 MPa [24]); if none is assigned, `mat.search("6061")`.
3. `study.create(type="static_linear")`, `study.set_constraint(faces=[bolt holes], type="fixed")`, `study.set_load(face=..., force=[0,0,-500], unit="N")`.
4. `study.validate()`: returns `assumed: ["bolt holes modeled as fully fixed", "load uniformly distributed on face"]`, `missing: ["criterion"]`. The agent asks ONE question with AskUserQuestion: "Criterion: safety factor 2.0 on yield (machine-design default I propose), or a deflection limit?" and "Is 500 N the worst case or a nominal load?" It does not ask about things it can state as assumptions.
5. `log.decision({question, answer, rationale})`.
6. `mesh.generate(size="auto", order=2)`; `mesh.quality()` returns through-thickness element count on the wall (reject if fewer than 1 second-order element; prefer 2; see 2.3 on shells vs solids).
7. `run.estimate()` -> "12k DOF, about 1 s". No approval needed below the configured threshold.
8. `sweep.run(param="wall_t", values=[2,3,4,5,6], unit="mm", outputs=["max_vm", "max_disp", "reaction", "mass"])` as an MCP task; the agent polls `run.status` or continues other work; Claude Code auto-backgrounds after two minutes [10].
9. `verify.balance(run)` on every run (reactions equal applied loads and moments [25]); `verify.converge(run, qoi="max_vm", grids=3)` on the thinnest and thickest cases (GCI, section 2.4 [26]); `verify.singularity` flags re-entrant corners where stress keeps rising with refinement [27].
10. `verify.handcalc(model="cantilever", L, b, h, F, E)`: compares FEA max stress and tip deflection against a beam formula; expects same order of magnitude, flags if the ratio is outside 0.5-2.0 (threshold is my proposal).
11. `res.image(run=best, view="iso_vm_deformed")` once, for the human.
12. Report: a table (thickness, max von Mises, SF, max deflection, mass), the smallest thickness meeting the criterion, the confidence card (section 2.4), and the explicit assumption list. Recommend next step: "if the 500 N is nominal, re-run with a 1.5x dynamic factor" or "add a fillet at the flagged corner".

#### Scenario B: does a snap-fit survive assembly?

Must know: beam geometry (length, thickness, width, undercut depth), material (polymer, strain-based limit), insertion angle, how many cycles, whether the mating part is rigid.

1. `geom.inspect`: identify the cantilever hook and undercut; derive deflection required = undercut depth.
2. `verify.handcalc(model="snapfit_cantilever")` first: root strain from the classical cantilever formula; BASF's manual adds a magnification factor for short beams and tabulates allowable strain and friction per material on page IV-4 [28]. I could not retrieve that table, so the agent asks for the allowable strain or the supplier datasheet and logs the limit as user-supplied.
3. `mat.get("PA66 unfilled")`: needs a stress-strain curve for nonlinear static; if only E and yield are available, say so and treat the result as a bound.
4. `study.create(type="nonlinear_static")` or `quasi_static_event`; `study.set_contact(hook_face, mating_face, friction=mu)`; `study.set_load(type="prescribed_displacement", face=mating, path=[insertion])`; `study.set_constraint(base, fixed)`.
5. `study.validate()`: likely `missing: ["allowable_strain"]`, `assumed: ["mating part rigid", "friction 0.3"]`. Ask only for the allowable strain and friction confirmation.
6. `run.estimate()`: contact + large deformation, maybe minutes. If above threshold, the approval hook fires (2.6).
7. `run.submit` as a task; poll.
8. Checks: `verify.energy` not applicable (implicit); instead check convergence of the load-deflection curve across two mesh densities at the root fillet, that the contact actually engaged (contact status output), that peak insertion force is plausible against the hand calc, and that the root fillet is not a singularity (sharp corner) [27].
9. Report: peak root strain vs allowable (as a ratio), peak insertion force, retention force, image of the deflected hook at maximum deflection, and a note on fatigue if cycles > 1 (outside the first-run scope).

#### Scenario C: first natural frequency of a motor mount

Must know: motor mass and center of gravity, mounting constraint, excitation frequency (RPM / 60 and its harmonics), target separation.

1. `geom.inspect` -> plate and brackets; `mat.from_fusion`.
2. `study.create(type="modal", n_modes=6)`; `study.set_constraint(base_holes, fixed)`; `study.set_load(type="point_mass", mass=2.4, unit="kg", attach=motor_face, offset=cg)`.
3. `study.validate()`: `missing: ["excitation_frequency"]`, `assumed: ["motor as rigid point mass", "bolted base fully fixed"]`. Ask: "Motor speed range? I will check +/-20% separation, a common rule of thumb [23]."
4. `mesh.generate(order=2)`. For eigenfrequency work one element through the thickness can be enough, but a high-aspect-ratio solid mesh can become ill-conditioned [29]; prefer shells for thin plates (2.3).
5. `run.submit`; modal runs are fast on this hardware.
6. Checks: `verify.handcalc(model="rayleigh_plate")` for order of magnitude; `verify.converge(qoi="f1", grids=2)`; a BC sensitivity pair (fixed vs pinned holes) because f1 is dominated by the constraint assumption; check that mode 1 is a real structural mode and not a rigid-body or local mode (effective mass participation).
7. Report: f1..f6 with mode descriptions, separation from excitation and harmonics, the fixed/pinned bracket of f1, and the recommendation (stiffen, add mass, or accept).

#### Scenario D: drop test of an enclosure

Must know: drop height and orientation, floor stiffness, enclosure mass and internal masses, material rate dependence, failure criterion (plastic strain, stress, or functional).

1. `geom.inspect`: thin walls detected (typical 1.5-3 mm); recommend shells or 2+ solid elements through thickness.
2. `study.validate()`: `missing: ["drop_height", "orientation", "criterion"]`. Ask: "Height and orientation? IEC 60068-2-31 is the usual reference for rough-handling drops [30]; I did not verify its height tables, so please give the number your spec requires."
3. `study.create(type="explicit_dynamic")`; `study.set_load(type="initial_velocity", v=sqrt(2*g*h))`; rigid floor contact; gravity; end time about 2-3x the contact duration.
4. `run.estimate()`: explicit cost scales with element count and smallest element; report predicted wall time and the mass-scaling percentage. Approval hook if over threshold.
5. `run.submit` task; `run.status` shows energy histories as they arrive.
6. Checks (`verify.energy`, thresholds in section 2.4 [31]): hourglass energy, energy error, added mass; Ansys sets the mass-scaled target time step at roughly 5-10x the natural step [32] and Sandia warns mass scaling can affect the solution in critical areas [33]. Also momentum balance against the impulse, contact penetration, and that peak plastic strain is not at a sharp corner.
7. Report: peak plastic strain and location vs criterion, peak acceleration at internal masses, energy balance plot, two frames (impact, max deformation), and the caveat that drop results are highly sensitive to orientation and floor model.

#### Scenario E: does a heatsink keep a chip under 85 C?

Must know: dissipated power, ambient temperature, airflow (natural or forced, air speed), interface resistance, whether the limit is junction or case temperature.

1. `geom.inspect` -> chip, TIM, spreader, fins.
2. `verify.handcalc(model="thermal_resistance_network")` first: Tj = Ta + P x (R_jc + R_tim + R_hs). This is the single most useful check because the convection coefficient dominates the answer.
3. `study.create(type="thermal_steady")`; `study.set_load(type="heat_power", body=die, P=15, unit="W")`; `study.set_load(type="convection", faces=fins, h=range)`.
4. `study.validate()`: `missing: ["airflow"]`. Ask: "Natural convection or a fan? If unsure I will sweep h over 5-25 W/m2K (my proposal) and report the h needed to stay under 85 C."
5. `sweep.run(param="h", values=[5,10,15,20,25])` task.
6. Checks: energy balance (heat in = heat out through convection faces), mesh convergence on max temperature, TIM thickness sensitivity.
7. Report: Tmax vs h table, the minimum h that passes, the resistance-network estimate beside it, and a clear statement that fluid flow was not modeled (electronics cooling CHT is a later phase per the project brief); recommend measuring or specifying airflow before trusting the result.

### 2.3 Translating intent to a study

Inferring loads and constraints from CAD. Vendors show the target behavior but publish no accuracy data: SimScale's Engineering AI proposes physics, meshes and chooses boundary conditions from a chat panel and runs inside Onshape since September 2026 [34] (vendor claims); Ansys shipped Engineering Copilot in 2025 R2 with AnsysGPT on GPT-4o behind an AI+ license [35]. The practical rule from SciConvBench: state each inference (hole faces -> bolted fixed), label it `assumed`, and ask only when the answer changes the result materially [4].

Material databases (verified status):

| Source | Format / access | License | Fit |
| --- | --- | --- | --- |
| Fusion material library | Fusion API `Material.materialProperties` returns a `Properties` collection; enumerate items to find IDs [19]; UI shows Young's modulus, yield, conductivity [36] | Autodesk terms; read at session time, do not redistribute | Best for "use what the CAD says"; exact property ID strings unverified |
| MatWeb | 180,000+ materials, web; CAD/FEA export is a paid feature (listed at $99.95/yr, may be dated); EULA required, redistribution terms not found [16] | Restrictive | Human lookup only |
| FreeCAD material cards | `.FCMat` cards, properties defined as YAML "models" since the material overhaul [17]; code headers LGPL-2.1-or-later [17] | Data license not stated separately (unverified) | Reference for schema design, not for bundling |
| mvernacc/material-properties-interchange | YAML, MIT, prototype with one material (Al 6061), 86 commits, no releases [18] | MIT | Idea source only |

Recommendation: an in-house JSON schema (SI units, temperature-dependent arrays allowed, `source`, `source_date`, `confidence`, `notes`) with 30-50 common engineering materials entered by hand from supplier datasheets, plus `mat.from_fusion`. Every result report names the material record and its source.

Units. Store SI internally; every tool argument that is a physical quantity takes `{value, unit}`; reject bare numbers. FEABench's "strict" case shows why: the only strictly passing solution exported a default temperature of 20 C against a target of 18.3 C, and the authors treat it as a sign the problem was not solved [3].

Safety factor conventions (facts, then policy):

| Domain | Convention | Source |
| --- | --- | --- |
| Transport aircraft | Factor of 1.5 applied to limit loads unless otherwise specified (14 CFR 25.303); value dates to 1934 [20] | FAA via NASA review |
| Spaceflight (NASA) | Typical 1.4 ultimate, 1.25 yield for metallic flight structures; the governing NASA-STD-5001B Table 1 values were not retrieved [21] | NASA KSC practice; standard listing |
| Pressure vessels, ASME VIII Div 1 | Design margin on tensile reduced from 4.0 to 3.5, effective 1 July 1999 (Code Cases 2278/2290 then the Code) [22] | WRC bulletin |
| Rotating machinery mounts | Keep natural frequencies at least +/-20% from excitation; some specs 25% | Field case and forum practice [23] |
| General machine design | No authoritative single value found; depends on material ductility, load knowledge, consequence | Gap; use a user-chosen value, default proposal 2.0 on yield for ductile metals (opinion) |

Policy: the agent never silently picks a factor; `study.validate` requires `criterion` and the report prints it.

Shells vs solids. Common guidance: solids for thin walls only with about three first-order elements through the thickness, otherwise shells; a single second-order solid through the thickness can match a shell until the in-plane size reaches about three times the thickness, while first-order solids stay inaccurate even when fine [37]. For eigenfrequencies one element through thickness can suffice, but high-aspect-ratio solids can become ill-conditioned [29]. `mesh.quality` rule: second-order solids, at least 1 (prefer 2) through thickness, in-plane size under 3x thickness; otherwise recommend shells.

Symmetry. No primary source retrieved (standard practice, unverified here): symmetry is safe for symmetric static and thermal cases but suppresses antisymmetric modes in modal and buckling analyses, so the agent should not apply it in scenarios C and D unless asked, and must log it as an assumption.

### 2.4 Trust: what makes AI-run FEA trustworthy

Frameworks. ASME V&V 10 is the solid-mechanics V&V framework; V&V 10.1 is its worked cantilever example and treats mesh convergence as "calculation verification" [38]. ASME V&V 40 adds risk-informed credibility: rigor scales with model risk = model influence x decision consequence, across 13 credibility factors [39]. For the app: a quick "is 3 mm enough?" needs less evidence than "ship it"; the confidence card names which level it meets.

Checks (all server-side, deterministic):

| Check | What it computes | Pass rule | Source |
| --- | --- | --- | --- |
| Load balance | Sum of reactions per axis and moments about a point vs applied | Equal within solver tolerance; large residuals indicate poor convergence or accidental constraints | [25] |
| Mesh convergence (GCI) | Three grids, observed order p = ln((f3-f2)/(f2-f1))/ln(r), Richardson extrapolate, GCI = Fs x abs((f2-f1)/f1)/(r^p-1), Fs=1.25 for three grids, 3.0 for two; asymptotic check GCI23/(r^p GCI12) near 1 | Report GCI as the discretization uncertainty; a 2026 beam study reports about 1.3% for a fine mesh | [26][40] |
| Singularity flag | Stress at a location rises without bound with refinement, typically sharp re-entrant corners or point constraints; converged values a few elements away or linearized stresses are usable | Flag, then report stress away from the singularity or ask to fillet | [27] |
| Energy (explicit) | Hourglass energy / total energy; energy error; added mass | <10% hourglass; error <5% good, <15% max, negative and decreasing; added mass <1% | [31] |
| Hand calc | Analytical formula (beam, plate, Lame, resistance network) vs FEA | Ratio within 0.5-2.0 flags gross errors (threshold is my proposal); FEABench's agent makes an "analytical guess" and compares | [3] |
| Specification fidelity | Final study vs the user's words and the assumption list | All `assumed` items shown; none silently changed | [4] |

Confidence card (proposal). Ten fields, readable in five seconds: criterion and SF achieved; mesh: element type, count, GCI on the key quantity; balance residual; singularity: none / flagged at X (reported value taken N elements away); material record and source; assumptions (bulleted, each marked user-confirmed or inferred); hand-calc ratio; run time and solver settings; credibility level (exploration / design / release) per the V&V 40 idea; what would change the answer most (sensitivity ranking). Everything on the card is a tool output field, so the agent cannot invent it.

### 2.5 Result summarization for language models

Protocol facts. MCP tool results carry `content` (text, image, audio, `resource_link`, embedded resource) and optional `structuredContent` validated by `outputSchema`, which should also be serialized into a text block for compatibility; items can carry `annotations` (`audience`, `priority`) [8]. Validation failures should be tool execution errors (`isError: true`), not protocol errors, so the model can self-correct [7][8].

Images. Claude sees images as 28x28 pixel patches; cost is ceil(width/28) x ceil(height/28) tokens, with a 1568 px long edge and 1568 token cap for standard models and 2576 px / 4784 tokens for the high-resolution tier (Claude 4.7 and later per the docs) [15]. Practical sizes: 800x600 is 29x22 = 638 tokens; 1024x768 is 37x28 = 1,036 tokens. Recommendation: default renders at 1024x768, a fixed set of named cameras (`iso`, `front`, `top`, `section_at_max`, `iso_deformed_x10`), fixed legend ranges when comparing runs, and the max location marked. Return images as `resource_link` so the agent fetches only what it needs; the human UI shows them all.

What to return by default (`res.summary`): quantity-of-interest extremes with location and element id; reaction totals; mesh stats; solver status; the verification block; and rule-driven `next_actions` (e.g. "GCI above 5%: refine"). Keep it under about 2 KB of JSON; full field tables live behind `res.probe` and `res.history`. Claude Code documents MCP output limits but I could not read the default from the page excerpt (unverified) [10]; hooks' `additionalContext` is capped at 10,000 characters [11], a sensible ceiling for anything injected per turn.

Vision vs numbers. The CFD coding-agent assessment found meshes that "do not represent the intended obstacle" while the run still executed [5]; a rendered mesh over the geometry outline is the cheapest detector for that class. Vision for "does this look like the part and is the deformation where I expect", numbers for everything quantitative.

Comparing runs. `res.compare(run_ids, fields)` returns a table plus a delta column and one sweep plot PNG; `sweep.table` also writes a CSV in the project so the human can open it.

### 2.6 Human in the loop

Approvals before long runs. Sequence: `run.estimate` (always free) -> if predicted wall time or memory exceeds a user threshold, the agent asks; enforce it with a PreToolUse hook on `mcp__fea__run.submit` whose `if` condition and `hookSpecificOutput.permissionDecision: "deny"` block submission when the estimate is missing or above threshold; exit code 2 also blocks with stderr as the reason [11]. Hooks are enforced configuration; CLAUDE.md is context only and the docs say to use a PreToolUse hook to block an action regardless of what Claude decides [13].

Long runs and interrupts. MCP tasks (experimental, 2025-11-25): `tools/call` with a `task` field returns a `CreateTaskResult` (`taskId`, `status` in working / input_required / completed / failed / cancelled, `pollInterval`, `ttl`); clients poll `tasks/get`, fetch `tasks/result`, cancel with `tasks/cancel`; tools declare `execution.taskSupport`; the `_meta` key `io.modelcontextprotocol/model-immediate-response` lets the server hand the model a message while the run proceeds; progress notifications stay valid [9]. Claude Code supports MCP tasks from v2.1.304, auto-backgrounds MCP calls after two minutes (`CLAUDE_CODE_MCP_AUTO_BACKGROUND_MS`), lets the user stop a task from `/tasks`, and routes a task's `input_required` elicitation to the person, with an `Elicitation` hook to auto-accept [10]. Caution: the 2026-07-28 changelog already removes two 2025-11-25 elicitation items (`notifications/elicitation/complete`, URL-mode `elicitationId`) [41], so build on the official SDK.

Asking the human. AskUserQuestion is how the main agent asks clarifying questions and it still prompts in auto and bypassPermissions modes [42]; it is removed from every subagent, so any clarification must bubble up as a subagent's final report [12]. One GitHub issue reports the auto-mode classifier not treating AskUserQuestion answers as authorization (single report, unverified beyond the issue) [43]. Design consequence: ask before delegating; the subagent that runs a sweep should receive a fully specified study.

Time and cost estimates. `run.estimate` needs a calibration table per analysis type (DOF vs wall time on this workstation); build it from the eval runs in 2.7 and keep it in the ledger.

Decision log that survives sessions. CLAUDE.md loads every session from `./CLAUDE.md` or `./.claude/CLAUDE.md`, with `.claude/rules/*.md` topic files (optionally path-scoped), a 200-line target, and `@path` imports up to four hops (forward slashes on Windows) [13]. Auto memory keeps a `MEMORY.md` index under `~/.claude/projects/<project>/memory/`, loaded up to 200 lines or 25KB [13]. Proposal: `studies/ledger.jsonl` (question, answer, who decided, run ids, date) plus a generated `studies/README.md`; CLAUDE.md instructs "read studies/README.md before any FEA task and append with `log.decision`"; a `SessionStart` hook injects the last ten decisions as `additionalContext` [11].

Explaining decisions. Each study object carries `assumptions[]` with `{statement, basis: "user" | "inferred" | "default", impact: "low" | "medium" | "high"}`; the report prints high-impact inferred items first.

### 2.7 Evaluation

Two layers.

Layer 1, solver-level (no LLM): 20-40 cases with closed-form answers covering every analysis type: cantilever and simply supported beams (stress, deflection), plate with a hole (stress concentration), thick cylinder under pressure, Euler column buckling, plate and beam natural frequencies, 1D and radial conduction, thermal expansion of a constrained bar, two-block contact pressure, and a drop of a mass on a spring for the explicit path. Each case records the GCI procedure [26] and the target error band; regression runs nightly. I did not retrieve the NAFEMS benchmark catalogue in this research; it is the natural second source (unverified here).

Layer 2, agent-level: prompts written the way the owner talks ("is 3 mm enough for this bracket at 50 kg?") graded on (a) specification fidelity and surfaced assumptions (SciConvBench's rubric: clarification behavior, conversational grounding, final-specification fidelity [4]); (b) correctness: FEABench-style executability, valid target, strict pass under 10% relative error [2][3]; (c) process: `verify.*` called, approval sought before long runs, decisions logged. GeoFEM-Bench's solver- and agent-agnostic design is the template [44].

Tooling: `claude plugin eval` (v2.1.269+) runs each case in a fresh isolated non-interactive session, three runs by default, score = fraction of graders passed, threshold 1.0, with a no-plugin baseline (WITH, W/OUT, delta). Graders: `regex`, `tool_used`, `tool_order`, `file_exists` (free) and `llm`, `baseline` (judge calls); no custom-code graders; mock MCP servers per case; `tool_used` with `input_match` asserts a command ran; JSON and HTML output; CI gating documented [14]. Our pattern per case: one `regex` grader over a results file the agent must write (e.g. `thickness_mm: 4`), one `tool_order` grader (`study.validate` before `run.submit`, `verify.balance` after), one `tool_used` grader for `AskUserQuestion` on under-specified prompts, and one short `llm` rubric on the confidence card.

Which Claude Code features make the agent reliable:

| Feature | Use here | Facts |
| --- | --- | --- |
| Skills | One skill per analysis type with solver guidance, pitfalls, hand-calc formulas; the largest measured gain in [1] came from exactly this kind of domain knowledge | `description` + `when_to_use` truncated at 1,536 characters in the listing; keep SKILL.md under 500 lines; supporting files load on demand; `allowed-tools`, `hooks`, `paths`, `context: fork` available [45] |
| Hooks | Enforce approvals, inject ledger, block submit without validate | Events include SessionStart, PreToolUse, PostToolUse, Stop, Elicitation, SubagentStop; handlers command, http, mcp_tool, prompt, agent; `onFailure: "block"` from v2.1.295 [11] |
| Subagents | Background sweep runner; result-review subagent with no write tools | Fresh context, only final report returns, `memory`, `maxTurns`, `mcpServers`, `skills` preload; no AskUserQuestion [12] |
| CLAUDE.md and rules | Project conventions, units policy, ledger pointer | Under 200 lines; `.claude/rules/` path-scoped [13] |
| MCP prompts | `/mcp__fea__thickness_study` style templates for the hero workflow | Older official docs describe `/mcp__<server>__<prompt>`; not confirmed in the current page excerpt (partially unverified) [46] |
| Plugin evals | Regression testing of skills and prompts | See above [14] |

### 2.8 Existing research on LLM agents for engineering simulation (2024-2026) and reported failure modes

| Paper (date) | What it measured | Key numbers | Failure modes reported |
| --- | --- | --- | --- |
| FEABench, Google/Harvard (Apr 2025; NeurIPS 2024 workshops) [2][3] | LLM agents building COMSOL models via API; 15 Gold + 200 Large problems | Best strategy 88% executable API calls; Multi-Turn Agent on Gold: executability 0.88 +/- 0.03, valid target 2/15, one strict pass that exported a default value | Non-existent interface names ("HeatTransferinSolids"), early wrong decision cascades (3D geometry for a 2D problem), default values exported as results, non-monotonic progress; with pure numpy/scipy the bottleneck shifted to numerical precision |
| Foam-Agent (2025) [6] | OpenFOAM case generation, 110 tasks | 83.6% with Claude 3.5 Sonnet, later 88.2% | File interdependency and error diagnosis as core challenges; RAG that confuses semantic similarity with physical consistency |
| SoM-1K (Sep 2025) [47] | 1,000 strength-of-materials problems | Not extracted | Benchmark only |
| FEM-Bench (Dec 2025) [48] | LLMs writing FEM code, 33 tasks | Top model 30/33 at least once, 26/33 all five attempts | Inconsistency across attempts |
| Coding agents for CFD (Feb 2026) [5] | OpenCode harness, MiniMax-M2.1 and GPT-5.2, OpenFOAM v10 | Default prompt 4/9 runs finished; solver-focused prompt 9/9; 2 of 4 obstacle meshes wrong but ran | Silent wrong geometry, errors without messages, divergence not fixable from logs; "human oversight remains essential" |
| MOOSEnger (Mar 2026) [49] | MOOSE agent with retrieval and iterative verification | Not extracted | Not extracted |
| SciConvBench (May 2026) [4] | Multi-turn clarification before computation | Best model 52.7% disambiguation in fluids | Silent assumptions, ungrounded specification repairs |
| VFEAgent (May 2026) [50] | Multimodal spec extraction + verification-first code synthesis | "High success rate", numbers not in abstract (unverified) | Not reported in abstract |
| Shi and Zhang, harness study (Sep 2026) [1] | Single vs multi-agent, repair, retrieval, reflection | 96.4% vs 88.2%; repair 71.8 -> 96.4; tutorials 80.9 -> 96.4 | Specialized machinery compensated for weak models; reflection adds nothing |
| GeoFEM-Bench (Dec 2026) [44] | 54 geotechnical FE tasks, solver- and agent-agnostic | Field cases scored 0.56 | Judgement-heavy modeling choices left to the agent |

Inference: the field has converged on four requirements that our tool design should hard-wire: actionable execution feedback (repair loop), domain guidance at the point of use, a verifier that is not the same model that wrote the setup, and a human checkpoint for errors that produce no error message.

## 3. Risks, unknowns, and what to prototype first

Risks:
- Silent wrong setup that solves cleanly (wrong face, units, default value) is the dominant failure in every paper above. Mitigation: `study.validate` blocks on missing fields, `res.summary` always shows reactions and a geometry-overlay image, and the eval suite includes under-specified prompts that must trigger a question.
- Over-trust in the GCI: outside the asymptotic range grid-triplet studies show non-smooth convergence and GCI may be unreliable [40]; near singularities it is meaningless [27]. Always report the asymptotic ratio and singularity flag with it.
- Material data: no bundle-able open database; manual curation costs time and risks transcription errors. Mitigation: owner plus agent cross-check of each record against the supplier sheet, provenance fields, `mat.from_fusion` as default.
- Protocol churn: MCP tasks are experimental and later revisions already removed two 2025-11-25 elicitation items [9][41]. Mitigation: official SDK, tasks hidden behind `run.submit`, synchronous fallback.
- Approval gaps: AskUserQuestion absent in subagents [12]; one report of auto-mode classifiers ignoring its answers [43]. Mitigation: enforce with hooks, not prompts.

Unknowns (not found in this research): NASA-STD-5001B Table 1 values; IEC 60068-2-31 drop heights; BASF allowable strain table values; a general machine-design safety-factor reference; exact Fusion property ID strings; Claude Code's MCP output token default; whether `/mcp__server__prompt` is still the documented syntax.

Prototype first (two weeks, in order): (1) the hero workflow end to end with a fake solver returning canned results, to settle tool schemas, `study.validate` semantics, and the confidence card; (2) `verify.balance` + `verify.converge` + `verify.handcalc` on the cantilever and plate-with-hole cases with the real solver; (3) `run.submit` as an MCP task plus the PreToolUse approval hook, tested with a deliberately slow run; (4) a 10-case `claude plugin eval` suite with mock MCP servers, including three under-specified prompts, to measure the ask-vs-assume behavior before any UI work.

## 4. Decisions for the owner

1. Where trust is computed. Recommended: in the server, as deterministic `verify.*` tools whose outputs populate a schema-validated confidence card; the model only narrates. Why: every paper shows models asserting success on wrong setups; MCP `outputSchema` makes the card machine-checkable [8].
2. Ask-vs-assume policy. Recommended: `study.validate` blocks on missing load, constraint, material or criterion and surfaces everything else as labeled assumptions; the agent asks at most one grouped question per study and asks before delegating to subagents. Why: 52.7% disambiguation ceiling and silent repairs in SciConvBench [4]; subagents cannot ask [12].
3. Material data strategy. Recommended: Fusion library at session time plus a small curated in-house JSON set with provenance; no MatWeb or FreeCAD data bundled. Why: licensing is unresolved for both [16][17] and provenance is part of the confidence card.
4. Run orchestration. Recommended: MCP tasks for `run.submit` and `sweep.run`, a mandatory `run.estimate`, and approval enforced by a PreToolUse hook rather than by prompt text. Why: Claude Code backgrounds after two minutes and supports tasks and task elicitation natively [10]; hooks are the only enforced mechanism [13].

## 5. Sources

1. https://arxiv.org/abs/2609.03718 - Shi and Zhang, "What Do CAE Simulation Agents Really Need Beyond a Generic Harness?", Sep 2026; single-agent vs multi-agent numbers, repair and tutorial gains.
2. https://arxiv.org/abs/2504.06260 - FEABench abstract and metadata; 88% executable API calls, dates, venue.
3. https://arxiv.org/html/2504.06260v1 - FEABench full text; agent architecture, Gold metrics, default-value strict pass, error analysis.
4. https://arxiv.org/abs/2605.18630 - SciConvBench; 52.7% disambiguation, silent assumptions, rubric dimensions.
5. https://arxiv.org/html/2602.11689v1 - "A Preliminary Assessment of Coding Agents for CFD Workflows", Feb 2026; 4/9 vs 9/9, wrong meshes that run, human oversight.
6. https://arxiv.org/html/2505.04997 - Foam-Agent; 83.6% and 88.2% success rates (numbers via search summary; versions differ).
7. https://modelcontextprotocol.io/specification/2025-11-25/changelog.md - MCP 2025-11-25 changes: tasks SEP-1686, elicitation SEP-1036/1330/1034, SEP-1303 validation errors as tool errors.
8. https://modelcontextprotocol.io/specification/2025-11-25/server/tools.md - tool result content types, structuredContent, outputSchema, isError, tool naming, taskSupport.
9. https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/tasks.md - MCP tasks: statuses, tasks/get, tasks/result, cancel, ttl, pollInterval, input_required, model-immediate-response.
10. https://code.claude.com/docs/en/mcp.md - Claude Code MCP: two-minute auto-background, timeouts, MCP tasks from v2.1.304, elicitation handling and Elicitation hook, tool search (output-limit default not read).
11. https://code.claude.com/docs/en/hooks.md - hook events, handler types, exit code 2, permissionDecision, additionalContext 10,000 chars, onFailure block v2.1.295, skill and subagent frontmatter hooks.
12. https://code.claude.com/docs/en/sub-agents.md - subagent frontmatter, fresh context, AskUserQuestion removed in subagents, background behavior, memory, resumption.
13. https://code.claude.com/docs/en/memory.md - CLAUDE.md locations, 200-line target, @imports (4 hops), .claude/rules, auto memory MEMORY.md 200 lines / 25KB, hooks vs context.
14. https://code.claude.com/docs/en/plugin-evals.md - claude plugin eval: v2.1.269+, evals/ layout, grader types, 3 runs, threshold 1.0, baseline arms, mock MCP servers, JSON and HTML reports, CI.
15. https://platform.claude.com/docs/build-with-claude/vision - image token formula (28 px patches), 1568 px / 1568 tokens standard, 2576 px / 4784 tokens high-resolution tier.
16. https://matweb.com and https://apm.matweb.com/help/fea_export.aspx - MatWeb scale, paid FEA export, EULA (redistribution terms not found); QF06 repo status unconfirmed.
17. https://devtalk.freecad.org/t/material-overhaul/69483 and FreeCAD Material module sources (mirror) - YAML property models, .FCMat cards, LGPL-2.1-or-later code headers; data license unverified; wiki page blocked by bot protection.
18. https://github.com/mvernacc/material-properties-interchange - MIT, prototype, one material, YAML.
19. https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/Material_materialProperties.htm - Fusion API Material.materialProperties returns a Properties collection; forum script enumerates IDs.
20. https://ntrs.nasa.gov/api/citations/20140011147/downloads/20140011147.pdf - NASA review of factor-of-safety history; 14 CFR 25.303 factor 1.5, 1934 origin (PDF fetched as binary; facts from search summary of the same document).
21. https://extapps.ksc.nasa.gov/Reliability/Documents/Preferred_Practices/1318.pdf and https://standards.nasa.gov/standard/nasa/nasa-std-5001 - typical 1.4 ultimate / 1.25 yield; NASA-STD-5001B w/Change 3 active, Table 1 values not retrieved.
22. https://standards.globalspec.com/std/1545755/bulletin-435 - WRC Bulletin 435: ASME VIII Div 1 margin 4.0 to 3.5 effective 1 July 1999 via Code Cases 2278/2290.
23. https://www.hydrocarbonprocessing.com/news/2026/06/digital-exclusive-mitigating-structural-resonance-in-an-electric-motor-support-a-field-case-study/ and https://www.eng-tips.com/threads/difference-natural-frrequency-and-forcing-frequency-to-avoid-resonace.347094/latest - 20% separation rule of thumb, 25% in some specs.
24. https://autodesk.com/learn/ondemand/course/fusion360-simulation-applications-for-static-stress-analysis-professional/unit/5XqjakC7vTGoH5rmOeMK9c - Fusion material manager; 6061 example 68.9 GPa, 0.33, 275 MPa.
25. https://www.simscale.com/forum/t/load-balance-check-in-fea-to-verify-results/96434 and https://blogs.autodesk.com/simulation/?p=400 - reaction sum equals applied load, moment balance, residual indicates poor convergence.
26. https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html - GCI procedure: observed order, Richardson extrapolation, Fs 1.25 / 3.0, asymptotic ratio.
27. https://www.comsol.com/blogs/how-identify-resolve-singularities-model-meshing and https://innovationspace.ansys.com/courses/courses/tips-and-tricks-for-structural-simulation-in-ansys-mechanical/lessons/assessing-stress-singularity/ - singularity detection by refinement, reading stress away from the corner, linearized stress.
28. https://ulprospector.ul.com/1248/snapfit-3/ - BASF snap-fit guidance: allowable strain and friction tables on manual page IV-4, magnification factor for short beams (values not reproduced).
29. https://www.comsol.com/forum/thread/254602/Discrepancy-between-plateshellthin-3D-solid - one element through thickness acceptable for eigenfrequency; ill-conditioning of high-aspect-ratio solids.
30. https://webstore.iec.ch/publication/516 - IEC 60068-2-31:2008 scope (rough handling shocks); drop heights not verified.
31. https://help.altair.com/hwsolvers/rad/topics/solvers/rad/computation_checks_r.htm - Radioss computation checks: hourglass <10%, energy error <15% (5% good), added mass thresholds.
32. https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/exd_ag/exp_dyn_est.html - Ansys Explicit Dynamics: mass scaling target time step 5-10x.
33. https://www.sandia.gov/files/sierra/SM_Users_5_30/user_manual/appendix/performance.html - Sierra/SM: mass scaling caution.
34. https://www.simscale.com/docs/the-simscale-agent/ and https://www.simscale.com/press/simscale-launches-engineering-ai-agent-for-onshape/ - SimScale Engineering AI capabilities and Onshape launch (vendor claims).
35. https://www.ansys.com/news-center/press-releases/7-29-25-r2-accelerates-innovation-with-ai and https://ansyshelp.ansys.com/public/views/secured/corp/v252/en/copilot_ug/copilot_ug_gpt.html - Ansys Engineering Copilot in 2025 R2, AnsysGPT on GPT-4o, AI+ license.
36. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-MATERIAL-PROPERTIES-CPT.htm - Fusion Simulate material properties dialog contents.
37. https://www.engineering.com/shell-or-solid-elements-for-thin-walled-parts/ and https://www.imeche.org/news/news-article/modern-finite-element-analysis-achieves-accurate-results-with-little-effort - three-elements-through-thickness rule, second-order solids, 3x thickness in-plane limit.
38. https://standards.globalspec.com/std/1519341/asme-v-v-10-1 - ASME V&V 10.1 cantilever illustration; mesh convergence as calculation verification (V&V 10 para 4.2).
39. https://pmc.ncbi.nlm.nih.gov/articles/PMC6493688 and https://www.asme.org/getmedia/274fdfca-a93f-4534-88f0-3d92fc5a0ea0/c-t_vvuq_40_1_2026.pdf - ASME V&V 40 risk-informed credibility, model influence x decision consequence, 13 credibility factors (names not retrieved).
40. https://www.epj-conferences.org/articles/epjconf/pdf/2026/32/epjconf_icramen2026_03003.pdf and https://journals.pan.pl//Content/83676/PDF/paper_10.pdf - GCI applied to FEA; about 1.3% fine-mesh uncertainty example; non-asymptotic caution.
41. https://modelcontextprotocol.io/specification/2026-07-28/changelog - 2026-07-28 revision removes notifications/elicitation/complete and URL-mode elicitationId (from search summary; page not fetched directly).
42. https://code.claude.com/docs/en/permission-modes.md and https://code.claude.com/docs/en/agent-sdk/user-input.md - AskUserQuestion prompts even in auto and bypassPermissions; plan mode clarifications.
43. https://github.com/anthropics/claude-code/issues/60004 - report that the auto-mode classifier did not treat AskUserQuestion answers as authorization (single issue).
44. https://arxiv.org/abs/2612.09252 - GeoFEM-Bench, Dec 2026; 54 tasks, solver- and agent-agnostic, field cases 0.56.
45. https://code.claude.com/docs/en/skills.md - SKILL.md frontmatter, 1,536-character description cap, 500-line guidance, progressive disclosure, context: fork.
46. https://docs.anthropic.com/en/docs/claude-code/slash-commands - MCP prompts exposed as /mcp__<server>__<prompt> (older official docs; current page not confirmed in this research).
47. https://arxiv.org/pdf/2509.21079 - SoM-1K strength-of-materials benchmark (title and scope only).
48. https://arxiv.org/abs/2512.20732 - FEM-Bench, Dec 2025; 30/33 and 26/33 figures from search summary.
49. https://arxiv.org/pdf/2603.04756 - MOOSEnger, Mar 2026; MOOSE agent description (not read in full).
50. https://arxiv.org/abs/2605.28978 - VFEAgent, May 2026; architecture summary, no numbers in abstract.
