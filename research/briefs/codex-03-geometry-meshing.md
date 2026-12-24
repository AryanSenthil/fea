# Your topic: From Fusion geometry to a solver-ready mesh, automatically, with agent-driven setup

Objective: Define the geometry and meshing pipeline: how geometry gets out of Autodesk Fusion, which CAD kernel and meshers to use, how an AI agent identifies faces for loads and constraints, and how meshes are made good enough automatically.

Key questions:
- Getting geometry out of Fusion: STEP, IGES, Parasolid and SMT export via the Fusion API (Python add-ins), what the existing Fusion MCP servers expose, and what metadata survives export (bodies, face and edge identities, appearance, materials, user parameters). Can Fusion user parameters (e.g. wall thickness) be driven from outside to regenerate and re-export geometry for sweeps, and how slow is that? Alternative: rebuild the parametric geometry in code (CadQuery, build123d, OCP on OpenCascade) so sweeps do not depend on Fusion at all.
- CAD kernel options: OpenCascade (OCCT) through OCP, CadQuery, build123d or pythonocc; license (LGPL 2.1 with exception) and its implications; robustness on real-world STEP files; defeaturing (removing fillets and small holes); midsurface extraction for shells; alternatives (Parasolid licensing, Open CASCADE forks, Manifold, Truck).
- Meshers: Gmsh (GPL: implications of linking versus subprocess use), Netgen/NGSolve (LGPL), TetGen (AGPL), CGAL (mixed GPL/LGPL), fTetWild/TetWild (MPL), MMG (LGPL) for remeshing and adaptation, Coreform Cubit and MeshGems/Simmetrix as commercial references. Which produce quality second-order tetrahedra (TET10) reliably on CAD geometry; hex-dominant options; boundary-layer meshes for conjugate heat transfer; speed for 100k to 2M element meshes; parallel meshing; Windows availability.
- Face and edge identification for boundary conditions: persistent naming across parameter changes; how to let an agent say "fix the four mounting holes and load the top face" using geometric queries (face by normal, area, position, color, name), topology tagging and "named selections"; how Fusion, Onshape and SimScale handle this.
- Automatic mesh quality and convergence: element size heuristics from geometry, quality metrics (aspect ratio, Jacobian, skewness), local refinement at stress concentrations, a-posteriori error estimators (Zienkiewicz-Zhu and others), and automatic convergence studies.
- Assemblies: detecting contact pairs between bodies (bonded versus separation), tolerance-based interface finding, conforming shared meshes versus tied contact.
- File formats: VTU/VTK, XDMF with HDF5, Exodus II, MED, CalculiX INP, Gmsh MSH, meshio coverage; what to use as the canonical in-app mesh and result format.

Suggested sources: Gmsh documentation and papers, OCCT documentation, Autodesk Fusion API documentation, meshio, fTetWild and TetWild papers, Netgen documentation, SimScale and Onshape documentation for named selections and contact detection, Fusion MCP server repositories.

Output: Save the full report as ./codex-03-geometry-meshing.md in your working directory (it is writable), and also return the complete report text as your final message.
