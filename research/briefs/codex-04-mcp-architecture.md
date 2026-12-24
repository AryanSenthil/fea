# Your topic: Designing an MCP-first simulation server that Claude Code can drive end to end

Objective: Specify how the app should expose FEA to AI agents through the Model Context Protocol so that Claude Code can set up, run, sweep and interpret studies reliably, and how the MCP server, the GUI and the solver share one state.

Key questions:
- State of MCP as of late 2026: current specification version and date, transports (stdio versus streamable HTTP), tools, resources, prompts, structured tool output and output schemas, progress notifications, cancellation, any long-running "tasks" primitive, elicitation, sampling, resource subscriptions. Cite the specification pages.
- Tool design for FEA: granularity (one "run_study" tool versus composable import_geometry / assign_material / add_load / mesh / solve / query_results), idempotency, job identifiers, asynchronous solves with polling versus streaming progress, how to return large results (resource URIs, file paths, compact summaries), returning images (contour plots) so the agent can see results, and structured JSON summaries (max von Mises with location, safety factor, deflection, first modes, mesh convergence status, warnings).
- Agent ergonomics: writing tool descriptions and schemas so Claude Code uses them correctly; preventing unit mistakes with explicit units in schemas; validation and guardrails (refuse to report unconverged results, flag stress singularities at sharp re-entrant corners, warn on unconstrained bodies); "explain" tools; a study ledger or log the agent can read; how many tools is too many.
- Parametric sweeps and design studies as first-class MCP tools: define parameters, run a batch, return a table plus plots; compare runs; an optimization loop (agent-driven versus built-in optimizer); resumability across sessions.
- Prior art: MCP servers for CAD, CAE and simulation (Fusion MCP servers, FreeCAD MCP, Blender MCP, Onshape MCP, any CalculiX, OpenFOAM, FEniCS or other FEA MCP servers; vendor agents from Ansys, Altair, Siemens, SimScale). What they expose, what works, what fails.
- Implementation stack: Python (official SDK, FastMCP) versus TypeScript versus Rust MCP SDKs; performance for streaming large arrays; local authentication; running as a background service of a desktop app; how the GUI and the MCP server share one in-process state so the human sees what the agent did live; multiple concurrent clients.
- Claude Code specifics: project .mcp.json configuration, MCP prompts, hooks, skills and CLAUDE.md patterns to teach Claude Code FEA best practice; limits on tool result size and how to work within them.

Suggested sources: modelcontextprotocol.io specification and SDK documentation, Anthropic Claude Code documentation, GitHub repositories of CAD and simulation MCP servers, engineering blog posts from 2025-2026 on MCP tool design for long-running jobs.

Output: Save the full report as ./codex-04-mcp-architecture.md in your working directory (it is writable), and also return the complete report text as your final message.
