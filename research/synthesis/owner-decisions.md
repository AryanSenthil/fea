# Owner decisions: needs and suggestions

From the owner's walkthrough of the research deck, 2026-12-18. These override everything else: build-plan.md (2026-12-19, the plan the build starts from) and the older synthesis.md.

**How to read this file (for people and agents):** a *need* is a hard requirement. A *suggestion* is a use case or idea to keep in mind, never a hard rule; do not design the foundation around it. Use cases get detailed on 2026-12-19.

**Details Claude proposed are suggestions until the owner reviews them**, even when they sit under a need: specific checks, thresholds, measures and rules. The owner looks at everything later.

**We are building a platform, not a list of features.** The owner's examples (pick a thickness, compare five options) are thoughts and use cases that show what the platform must make possible. They are not build orders. Tonight is planning and research; the actual building comes later.

## Why we are building this (the owner, in their words, condensed)

Simulations are where the data is: data gives you the intelligence to explore, and simulations validate. The bottleneck to using simulation is the software, and AI is the layer that removes it. We want everything that can be inferred from a simulation, and the setup matters most to talk through, because the assumptions are what count. What we are solving for is the clicking around and the friction of setting a study up.

So: setup and its assumptions are first-class (stated, discussed, recorded), and results come with everything that can be inferred from them.

## Phase now: the foundation

Tonight's work is the ground before construction: dig it up and rebuild it so it is strong. That means the engines and what they need (solver path, meshing, geometry import, the engine process, the MCP and CLI interface, the machine setup), not the app's use cases.

## Needs (hard requirements)

1. **Study coverage.** Fusion Simulation's study types: static stress, modal, thermal, thermal stress, buckling, nonlinear static, quasi-static event, dynamic event, electronics cooling. The owner sets which types ship when; the synthesis phasing (deck slide 8) is only a suggestion.
   - **The owner's order:**
     1. First: static stress, structural buckling, nonlinear static stress.
     2. Then: thermal and thermal stress ("super important").
     3. Later: events (quasi-static event, dynamic event). Electronics cooling was not discussed and stays last.
     - Modal is on the plan (vibration loosens fasteners over time; worth simulating) but is not in the first group. It shares buckling's eigenvalue solver, so it can come along cheaply once buckling works.
   - **Build order (The owner: "proceed in the order that makes most sense for building"; their order above is the ideal and breaks ties).** Agreed on the call, by dependency:
     1. Static stress: the base every other type reuses (assembly, supports and loads, stress recovery, checks).
     2. Structural buckling, with modal alongside: one eigenvalue solver serves both, and buckling needs the static solve first.
     3. Thermal, then thermal stress: steady thermal is the simplest solve; thermal stress feeds its temperatures into static.
     4. Nonlinear static, in steps: plasticity, then large deformation, then contact (bonded, tied, frictional). Contact is the long pole.
     5. Quasi-static event: nonlinear static plus a load history, implicit.
     6. Dynamic event: a separate explicit solver.
     7. Electronics cooling: a separate CFD project.
     - Every type runs on CalculiX first. Our GPU solver follows for static, then the eigenvalue solver (buckling and modal), then steady thermal; nonlinear stays on CalculiX.
   - Consequence: nonlinear static moves up from v1.0. CalculiX already solves it, so it arrives early through CalculiX; contact is still the hardest part, and our GPU solver will not cover nonlinear for a long time.
2. **Local.** Solves run on the owner's own workstation; no cloud queue, no per-study cost.
3. **Fast, GPU-accelerated.**
4. **AI-first interface: MCP plus a CLI.** Both are thin clients over the engine's one command layer on the local port, so each command is written once.
   - CLI (`fea ...`, JSON output): no context cost until used; scripting and batch runs from Claude's shell.
   - MCP: rendered views to Claude as images, structured results, per-tool allow or block in Claude Code, progress on long jobs.
5. **Own UI, better than open-source FEA front ends.** The app and Claude drive the same engine and see the same state. The app is a desktop app, not an artifact page, and its look is not decided yet: the layout on deck slide 14 is only a suggestion.
5a. **Private tool; honor every license.** The app is for the owner only and is not distributed. Every open-source license is respected ("AI wouldn't be here without open source").
   - Effect: GPL and AGPL duties are triggered by distribution, so private use relaxes the synthesis's "GPL tools only as separate programs" rule. For example, Gmsh's Python API could run inside the engine, which skips file round-trips. Separate processes may still be worth it for crash isolation. If the app is ever shared, revisit this.
   - Still applies: "non-commercial" terms (FluidX3D) and data terms (MatWeb) restrict use, not distribution. They stay excluded if the tool is used for paid work.
6. **Geometry comes in as a STEP file.** The owner's CAD agent, Claude SolidCraft (tangency-labs/solidcraft, built in Rust with its own geometry kernel, not OpenCascade; used side by side with Fusion), exports the STEP. When needed, SolidCraft also writes a JSON sidecar and explains it. The Fusion add-in is not a requirement (optional later).
   - Still needed in the engine: STEP import with unit checks, and face selection by geometric rule, because default STEP exports drop face names. (Review 2026-12-19: SolidCraft can write face names into STEP when the export asks for them; whether to use them is decision D6 in build-plan.md.)
   - Proposed sidecar contents, to agree with SolidCraft: units; per body its name and material; per named face its name, centroid, normal, area and type (plane, cylinder with radius and axis); the parameter values that produced the file.
   - Design variants: SolidCraft exports one STEP per variant when a comparison or sweep needs them (the owner confirmed on the call).
   - **For testing, no SolidCraft.** Claude builds the test geometry itself in OpenCascade (Python, via build123d or CadQuery): parametric brackets, thin walls, the NAFEMS benchmark shapes. That keeps parameters and face names known at creation and makes variants trivial. SolidCraft would only add friction here. A few real STEP files from SolidCraft or Fusion should still join the test set later, because real-world STEP is messier (healing, units, lost names).
   - Effect: removes the research's top risk (Fusion regeneration speed and face identity drift) and replaces spike experiment 3 with STEP import plus face-rule checks across SolidCraft variants.
7. **Speed versus accuracy is a dial, and the owner sets it.** The platform lets the owner trade accuracy for speed and GPU use; it is their decision every time. The engine and Claude may suggest a setting but never lower fidelity on their own, and every result states the error band it was run at. *Accurate* (the default so far) means a converged mesh, every verification gate and the full confidence card; engineering judgment is "assume enough that we can say it is enough".
   - Use case behind it (a thought, not a spec): "here are five thicknesses, which is best?" needs the nearest answer, not the most accurate: correct ranking and rough margins in about 1x the wait instead of 5x, with far less GPU. One way: quick runs on all options, then an accurate run on the winner.
   - **Tonight's focus is the whole engine build and everything under it**: give the engine every tool it may need (drivers and CUDA, math libraries, solvers, geometry and meshing, the engine process), with quick mode as a key capability. Speed ideas go beyond plain meshing (the owner named ray tracing as one). Research: research/raw/opus-11 (mesh and geometry speed), opus-12 (fast solve methods), opus-13 (engine toolchain and install recipe).
8. **Solver path (said "let's try it"; confirm before the spike).** CalculiX is the reference and fallback from day one. Our own GPU solver (Warp + cuDSS, FP32 factor with FP64 refinement) takes over each study type once its results match CalculiX.

## Working assumptions first (2026-12-23, by voice)

- **No parameter has to be decided now.** Every open parameter gets a working assumption; the owner uses the app a little and
  the values are tuned from there. The values are in `research/synthesis/working-assumptions.md`. None of them is a ruling:
  each stands only until the owner changes it. Do not come back with a list of parameters to decide.

## Build notes

- **Check the geometry before anything else.** If the model is broken, do not mesh or simulate it. (This principle is agreed. The specific checks and the healing rule below are Claude's suggestion for now; the owner reviews all of them later.) Suggested gate on every STEP import: valid solid (OpenCascade BRepCheck), closed and watertight, no self-intersections, no free or non-manifold edges, sane tolerances, no tiny edges or sliver faces, units and size plausible, expected number of bodies. Healing (OpenCascade ShapeFix) is reported in plain words (what changed, where, by how much); a fix that changes geometry beyond tolerance needs the owner's OK, because it is an assumption. The result appears on the confidence card.

## Suggestions (not hard rules)

- **Thickness workflow.** The owner sets the thickness and the engine answers pass or fail with its evidence. Suggested thicknesses (a sweep) come only when a design fails. Thickness is much of the use case, but the detail comes on 2026-12-19.
- Time targets for that workflow (10 min at v0.1, 5 at v0.5) are research estimates, not commitments.
- **Study-type schedule.** The research order (static and modal at v0.1; thermal, thermal stress, buckling at v0.5; nonlinear and quasi-static at v1.0; dynamic event, electronics cooling and shape optimization after 1.0) is a suggestion. The owner dictates the order.

## Research recommendations not yet confirmed

From the synthesis, for the foundation; each stands until the owner changes it:
- Python engine with a thin Rust (Tauri) shell.
- Engine reachable on a local port with a token (HTTP bound to this machine only), so the app, Claude Code and the CLI share one engine.
- Gmsh 5.0 for meshing, OpenCascade for geometry.
- Verification gates and a confidence card on every result.
- GPL tools (Gmsh, CalculiX) run as separate programs. Relaxed by need 5a (private tool): now a choice made for stability, not for licensing.

## Open: target machine

The build may move to another workstation. From a low-resolution screenshot (unconfirmed): AMD Threadripper 3970X (32 cores / 64 threads), likely 128 GB RAM, ASUS ROG Zenith II Extreme, Windows 11 Pro for Workstations, one RTX A6000 48 GB visible (the current machine has two), NVMe SSD.

If confirmed: per-solve CPU speed is about the same (memory-bandwidth bound, same 4-channel platform); CPU FP64 peak drops to about 1.9 TFLOPS (estimate: 32 cores x 3.7 GHz x 16; the 3990X is about 3.0); the CPU lane drops to 2 workers of 16 threads; one GPU queue instead of two, and that GPU also drives the display. The FP32-compute, FP64-refinement strategy is unchanged. Needed: exact GPU count and RAM, as text.
