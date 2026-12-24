# Shared context for all research agents (read fully before starting)

Date: 2026-12-18. You are one of about 11 research agents (OpenAI Codex gpt-6.3-astra and Anthropic Claude Fable) working in parallel on a pre-build research effort. Each agent owns one topic. Your output will be merged by a synthesis step into a high-level presentation for the project owner, so your report must stand on its own and be precise. You have roughly 45 minutes of effort budget: be thorough but decisive, and prefer current (2025-2026) primary sources. Use web search; do not rely on memory for versions, dates, licenses or benchmarks.

## The project owner's goal (in their words, lightly edited)

"I want a program that does FEA analysis, covering most of the analysis types I find in Fusion's Simulation workspace. Open-source FEA tools exist but their UIs are terrible, and I want to build my own, where the main use case is that I have Claude Code running FEA analysis for me, so it has to be super MCP-forward and AI-forward, where I can discuss the results with Claude. A typical use case: when I want to decide a thickness, I just talk to Claude about the use case and it spins up a lot of runs. But usually the result UIs are horrible and the engine takes too long, so I want my own UI and app, optimized for GPUs, super fast."

## Target analysis types (the study types in Autodesk Fusion's Simulation workspace, which the owner uses today)

1. Static Stress (linear static)
2. Modal Frequencies (natural frequencies and mode shapes)
3. Thermal (steady-state and transient heat transfer)
4. Thermal Stress (thermal to structural coupling)
5. Structural Buckling (linear eigenvalue buckling)
6. Nonlinear Static Stress (large deformation, plasticity, contact)
7. Quasi-static Event Simulation (slow events with contact and nonlinearity, e.g. press fit, snap fit)
8. Dynamic Event Simulation (explicit dynamics: impact, drop test)
9. Electronics Cooling (conjugate heat transfer with fluid flow) -- probably a later phase; assess feasibility honestly
(Fusion also offers Shape Optimization; treat it as optional.)

## Owner's environment and constraints

- Windows 11 Pro for Workstations. Hardware: AMD Threadripper 3990X (64 cores / 128 threads), 128 GB RAM, two NVIDIA RTX A6000 GPUs (48 GB each, Ampere GA102, compute capability 8.6; note that Ampere GA102's FP64 throughput is 1/32 of its FP32 rate, which matters for double-precision FEA). NVIDIA driver 597.x. No CUDA toolkit, Python, Rust or compilers are installed yet, so the stack is a greenfield choice.
- Geometry comes from Autodesk Fusion (the owner already has a Fusion MCP server). Assume STEP export or the Fusion API as the geometry path, but consider alternatives.
- The primary user of the app is an AI agent (Claude Code via MCP) with a human watching and discussing results. The UI must be excellent for humans, but every capability must be reachable through MCP tools first.
- Speed matters more than ultimate generality: fast iteration on parametric design studies (e.g. sweep wall thickness 2-6 mm, report max stress, deflection, first mode and safety factor) is the hero workflow.
- Single-user, local-first desktop app that uses the workstation's CPUs and GPUs; no cloud dependency required.
- Licensing: the owner wants to own and ship the app; flag GPL/LGPL/AGPL implications explicitly for any component you recommend.
- Build capacity: one very capable developer working with AI coding agents; months, not years. Recommend a path that produces a useful v1 fast and does not paint us into a corner.

## What a good report looks like (English, Markdown, plain ASCII, 2500-5000 words)

1. Executive summary: 5-10 bullets with concrete recommendations, each with a confidence level (high / medium / low).
2. Findings organized by the key questions in your brief. Be specific: names, versions, release dates, numbers, benchmarks, license names, maintenance status (last release, activity level).
3. Comparison tables where useful.
4. Risks, unknowns, and what you would prototype first to de-risk.
5. "Decisions for the owner": the 2-4 decisions that most affect the architecture, each with your recommended option and why.
6. Sources: a numbered list of the URLs you actually consulted, each with a one-line note on what it supported. Prefer primary sources (project docs, repositories, papers, vendor docs). Mark anything you could not verify as "unverified".

Do not pad. Do not invent benchmarks, versions or quotes; if you did not find something, say so. Distinguish clearly between facts you verified, inferences you drew, and opinions.
