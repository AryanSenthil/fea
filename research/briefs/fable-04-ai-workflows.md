# Your topic: Designing the agent experience: from "help me pick the wall thickness" to a trustworthy answer

Objective: Specify how an AI agent (Claude Code) should run FEA for a human through this app so the answers are correct, explainable and fast, and how we evaluate that it works.

Key questions:
- Walk through five concrete scenarios step by step: deciding the wall thickness of a bracket; whether a snap-fit survives assembly; the first natural frequency of a motor mount; a drop test of an enclosure; whether a heatsink keeps a chip under 85 C. For each: what the agent must know, which tools it calls in which order, what it asks the human, what it checks, and what it reports.
- Translating intent to a study: inferring loads and constraints from CAD features and natural language, material selection (which open or licensed material databases are usable, the Fusion material library, open JSON material sets), unit handling, safety factor conventions by industry, when to use shells versus solids, when to use symmetry.
- Trust: what makes an AI-run FEA trustworthy. Mesh convergence evidence, sanity checks (reaction forces equal applied loads, energy balance, singularity flags, comparison with hand calculations and analytical formulas), uncertainty reporting, and how to present this to a human in seconds (for example a "confidence card").
- Result summarization for language models: which fields, which images and camera views, which plots; size limits; letting the agent look at results (vision) versus query numbers; comparing runs; recommending next steps.
- Human in the loop: approvals before long runs, time and cost estimates, interrupts, explaining decisions, a decision log that survives sessions.
- Evaluation: building an eval set of tasks with known answers, metrics, regression testing of prompts and skills; which Claude Code features (skills, hooks, MCP prompts, subagents, CLAUDE.md) make the agent reliable.
- Existing research on LLM agents for engineering simulation (2024-2026) and the failure modes they report.

Suggested sources: Anthropic Claude Code documentation, MCP documentation, arXiv papers on LLM agents for CAE and scientific computing (2024-2026), engineering practice references for safety factors and verification, vendor documentation of AI simulation assistants.

Save your report to C:\Users\hello\OneDrive\fea\research\raw\fable-04-ai-workflows.md
