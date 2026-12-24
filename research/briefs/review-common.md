# Tool review swarm: shared brief (2026-12-19)

## Why this review exists
Tomorrow (2026-12-19, daytime) the owner starts the actual build of a local, AI-first FEA platform. Before construction, every tool the plan has chosen must be challenged. The owner's criteria, in their words: **best in class, open source, highly customizable.** Also: **check all the work**. Prior research may hold stale facts, wrong versions, licenses or Windows claims, and items that contradict the owner's decisions.

## Project root (new location)
`C:\Users\hello\Documents\FEA_draft` (moved out of OneDrive on 2026-12-19). Read from here, not from the old OneDrive path.
- `research\synthesis\owner-decisions.md`: **The owner's decisions. They override everything else.** Read it first and in full.
- `research\synthesis\synthesis.md`: the reconciled plan from 11 research reports (2026-12-18).
- `research\raw\*.md`: the source reports. The newest are opus-11 (mesh and geometry speed), opus-12 (fast solve methods) and opus-13 (engine toolchain, which may still be arriving).
- `deck\project\slides\*.html`: the research deck as presented.

## Key decisions you must respect (summary; the file is authoritative)
- It is a platform, not a feature list. The owner's examples (thickness checks, five options) are use cases, not specs. Details Claude proposed are suggestions until the owner reviews them.
- Needs:
  - all of Fusion Simulation's study types;
  - local only;
  - fast and GPU-accelerated;
  - MCP plus a CLI over one engine command layer;
  - the owner's own desktop UI (its look is undecided);
  - geometry arrives as STEP files (test geometry is built by Claude in OpenCascade from Python);
  - a speed/accuracy dial that the owner sets;
  - a private tool, never distributed, that honors every license.
- Agreed build order: static stress; buckling with modal; thermal, then thermal stress; nonlinear static (plasticity, then large deformation, then contact); quasi-static event; dynamic event; electronics cooling.
- Solver path, leaning: CalculiX as the reference and fallback from day one, and an in-house GPU solver that takes over a study type once it matches. Both are open to challenge in this review.
- Hardware:
  - Machine A: Threadripper 3990X (64 cores), 128 GB, 2x RTX A6000 48 GB (sm_86, FP64 at 1/64 of FP32), Windows 11 Pro for Workstations, driver 597.06.
  - Likely build target, machine B (unconfirmed): Threadripper 3970X (32 cores), about 128 GB, 1x RTX A6000.

## Criteria for every component
1. **Best in class:** evidence it is the strongest option for our use (benchmarks, adoption, capability), not just popular.
2. **Open source:** name the license. If the best option is not open source (for example NVIDIA cuDSS), say so plainly, give the best open alternative and the cost of switching, and mark it **The owner decides**. Never swap silently.
3. **Highly customizable:** can we extend it, script it, embed it and reach its internals? Is the source readable and the API stable?
4. **Windows 11 native**, and fit with the hardware above.
5. **Alive in December 2026:** last release date, activity, maintainers.
6. **Fit with the owner's decisions** and the build order.

## Method
- Today is 2026-12-19. Verify with primary sources (official docs, release pages, PyPI, GitHub releases, papers). Cite a URL for each claim. Label estimates (E) and unverified claims (U).
- Name at least 3 serious challengers per major component and say why each wins or loses.
- Audit the earlier reports for your layer: list every error, stale fact or contradiction with owner-decisions.md, with the fix.
- Do not install or run anything that changes this computer; read-only checks are fine. Write only your own report file.

## Report format (plain ASCII Markdown, at most about 3,500 words)
1. TL;DR: 5 bullets.
2. Verdict table: component | verdict (Keep / Replace with X / Add X / the owner decides) | license | best-in-class evidence | customizability | Windows | last release | pin.
3. Per component: the challengers considered and why each lost or won.
4. Errata in the earlier work: file, claim, correction, source.
5. What the build needs on day 1 from your layer (install, first smoke test).
6. Sources.

Write "the owner" in your report; never use the owner's first name, and use they/them.

Finish within about 50 minutes. Your final message: at most 15 lines, with the top findings and the file path.
