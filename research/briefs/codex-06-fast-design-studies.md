# Your topic: Making the hero workflow fast: "decide the thickness" through sweeps, batching, reanalysis and surrogates

Objective: Work out how the app can answer design questions such as "what wall thickness do I need" in minutes rather than hours on the owner's hardware, and which techniques are proven versus hype.

Key questions:
- Time budget: for a typical machined or printed part (100k to 500k DOF, TET10), break down where time goes: CAD regeneration, meshing, assembly, factorization, solve, post-processing. Where does the GPU help, where does caching help, where does parallelism across 64 cores help? Give realistic targets for one linear static solve and for a 10-point sweep on this machine, with sources.
- Batch strategies: running variants concurrently across cores and two GPUs; reusing factorizations or reanalysis when only part of the model changes; mesh morphing instead of remeshing for thickness changes; shell and beam idealizations where valid; reduced-order models (Krylov, POD, component mode synthesis) and when they are trustworthy for stress.
- Design-of-experiments and optimization libraries: scipy.optimize, Optuna, Ax and BoTorch, Nevergrad, pymoo, SMT (surrogate modeling toolbox); Bayesian optimization for expensive simulations; agent-driven loops versus built-in loops; stopping criteria; reporting uncertainty of the recommended thickness.
- Surrogates and machine learning: Gaussian processes fitted to sweep results, neural operators (FNO, DeepONet), graph-network simulators (MeshGraphNets and successors), physics-informed approaches. What is practical for a single-user tool that may train on 10-50 runs, and what is hype? What do vendor "AI simulation" products (Ansys SimAI, Neural Concept, PhysicsX, Navasto, Altair physicsAI) actually do and require?
- Correctness under speed: automatic mesh convergence (Richardson extrapolation, error estimators), stress singularity detection, safety factor computation against material allowables, unit consistency, reaction force checks; which checks should gate a result before it is shown to the agent.
- Scheduling: a job queue that uses 64 cores and 2 GPUs well; GPU memory for a 1M DOF factorization; meshing on CPU while the GPU solves; priorities and cancellation.
- Live physics: how Ansys Discovery and Altair SimSolid achieve near-real-time results (algorithm classes, GPU use, accuracy trade-offs) and whether open equivalents exist or are feasible to build.

Suggested sources: solver and library documentation, benchmark papers, Optuna, BoTorch and SMT documentation, Ansys Discovery and SimSolid technical papers, SimScale documentation, 2020-2026 papers on reanalysis, reduced-order models and neural surrogates for structural analysis.

Output: Save the full report as ./codex-06-fast-design-studies.md in your working directory (it is writable), and also return the complete report text as your final message.
