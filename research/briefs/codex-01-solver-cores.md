# Your topic: Open-source FEA solver engines to build on (or the case for writing our own)

Objective: Produce a decision-grade comparison of the open-source finite element engines and libraries we could build the app on, mapped against the nine target analysis types, and recommend a v1 engine strategy.

Key questions:
- Candidates to evaluate (add any you find relevant): CalculiX (CCX), Code_Aster, MFEM, FEniCSx / DOLFINx, deal.II, MOOSE, Elmer, Kratos Multiphysics, FEBio, OpenRadioss, Firedrake, SfePy, scikit-fem, Sparselizard, GetFEM, Akantu, libMesh, NVIDIA Warp (warp.fem), JAX-FEM, Nutils, DUNE, PolyFEM, Elmer, and OpenFOAM only for electronics cooling. For each: license; implementation language; quality of the Python or C API; Windows support (native build vs WSL2 vs container); GPU support; maintenance (latest release and date, commit activity); coverage of the nine analysis types in a table with honest grades; contact support; nonlinear material models; explicit dynamics; eigen solvers available; documentation quality; and how embeddable it is (library you link vs executable driven by an input deck).
- Which engine (or combination) would you pick for v1 and why? Lay out the trade-off between "wrap an existing full solver such as CalculiX or Code_Aster" and "build a lean modern solver on a library such as MFEM, PETSc, deal.II or warp.fem" for this owner's priorities: speed, GPU use, agent-driven automation, and a shippable Windows app.
- Realistic solve times: for 200k to 1M DOF linear static on a 64-core CPU, and on a GPU where supported, with these tools. Cite benchmarks you find; otherwise say so.
- Windows reality check: which candidates build and run natively on Windows today, which need WSL2 or containers, and what that means for a desktop app that must start fast and ship as an installer.
- Verification: which tools ship verification suites or NAFEMS benchmark results.
- Evidence of embeddability: how PrePoMax, FreeCAD FEM, Mecway and others drive their solvers (input deck generation, result parsing), and what that cost them.

Suggested sources: project repositories and release pages, official documentation, PrePoMax and FreeCAD FEM source and forums, benchmark papers and user reports on solve performance, Windows build instructions and issue trackers.

Output: Save the full report as ./codex-01-solver-cores.md in your working directory (it is writable), and also return the complete report text as your final message.
