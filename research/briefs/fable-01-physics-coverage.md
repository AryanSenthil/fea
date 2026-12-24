# Your topic: What each of the nine Fusion analysis types requires, how hard each is, which open-source engines cover it, and how we verify results

Objective: Produce the physics coverage map that decides what v1, v2 and v3 of the app can honestly offer, and the verification plan that keeps results trustworthy.

Key questions:
- For each analysis type: governing formulation; solver class (linear direct or iterative, generalized eigenproblem, Newton-Raphson with line search or arc-length, implicit transient, explicit central difference); typical element types (TET10, HEX20, shells, beams); material models needed; contact types; outputs engineers expect (von Mises and principal stresses, displacement, safety factor, reaction forces, mode shapes with effective mass, buckling load factor, temperature and heat flux, plastic strain, contact pressure); and the specific gotchas (hourglassing, locking, mass scaling for explicit, mesh dependency in plasticity, singularities).
- Which open-source engines cover each type well today: CalculiX, Code_Aster, MFEM, FEniCSx, Kratos, FEBio, OpenRadioss, Elmer, deal.II, MOOSE and others. Produce a coverage matrix with honest grades, with versions and dates.
- Electronics cooling: what Fusion actually does (conjugate heat transfer with fluid flow, fan curves, PCB and component modeling); what open-source path exists (OpenFOAM chtMultiRegionFoam and others, lattice Boltzmann GPU codes); whether it should be v1, v2 or deliberately excluded.
- Verification and validation: the relevant NAFEMS benchmarks (list them), analytical cases (cantilever beam, plate with a hole stress concentration, Roark formulas, Timoshenko), the MacNeal-Harder test suite, how to build an automated V&V suite that runs in CI, and acceptance tolerances.
- Recommended phasing: v1 (which types), v2, v3, and what to deliberately not do. Explain the reasoning in terms of effort, risk and user value for the owner's hero workflow (thickness decisions).

Suggested sources: solver documentation and theory manuals, NAFEMS publications, textbooks and university course notes, Fusion Simulation documentation, OpenRadioss and Code_Aster validation manuals.

Save your report to C:\Users\hello\OneDrive\fea\research\raw\fable-01-physics-coverage.md
