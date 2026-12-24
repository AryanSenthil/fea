# Your topic: System architecture, technology stack and a phased roadmap for an MCP-first, GPU-accelerated desktop FEA app on Windows

Objective: Recommend the overall architecture and stack, a licensing policy, a testing strategy and a phased roadmap with de-risking spikes, so the owner can start building next week.

Key questions:
- Language and runtime per layer: solver core (C++, Rust, or Python with CUDA via Warp or CuPy), orchestration and MCP server (Python, TypeScript or Rust), UI (web technology in Tauri versus native). Evaluate development velocity with AI coding agents, performance, Windows packaging, GPU library availability and single-installer distribution. Recommend a stack and say what you would avoid.
- Process model: one app process hosting the MCP server, the GUI and a job runner, versus separate processes; IPC choices; crash isolation for the solver; GPU context management; how Claude Code (stdio MCP) connects to an already-running GUI app (local HTTP streamable transport, named pipe, a thin stdio proxy).
- Data model: project, study, mesh and result schemas; canonical formats (VTU, XDMF with HDF5, Zarr, Arrow); result storage sizes for sweeps; reproducibility with the study definition as declarative JSON or YAML that the agent writes; versioning and provenance.
- Testing and verification strategy in CI: golden results, analytical benchmarks, performance regression tests, GPU tests on the workstation itself.
- Licensing architecture: combining GPL tools (Gmsh, CalculiX) safely through subprocess boundaries versus linking; LGPL components (OCCT, Netgen); permissive components (MFEM, PETSc, VTK, Warp, and check Warp's license); a recommended policy that lets the owner ship a proprietary app.
- Roadmap: a 2-week spike to de-risk the riskiest assumptions, then v0.1, v0.5 and v1.0 feature sets; effort estimates; what to buy versus build; key decision points and kill criteria.
- Risk register: the top 10 risks with mitigations.

Suggested sources: Tauri, Electron and Qt documentation; MCP SDK documentation; NVIDIA Warp, CuPy and cuDSS documentation; VTK and HDF5 documentation; license texts and FAQs (GNU, OCCT); experience reports from developers who built desktop engineering tools with these stacks.

Save your report to C:\Users\hello\OneDrive\fea\research\raw\fable-03-architecture-roadmap.md
