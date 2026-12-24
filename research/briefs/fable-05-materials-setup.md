# Your topic: Model-setup automation: materials, loads, constraints, contact and idealization, everything between geometry and solver input

Objective: Define the data and logic layer that turns a geometry plus an intent into a complete, valid solver input, including a material library, a loads and constraints taxonomy, contact handling and setup validation.

Key questions:
- Material data: open databases and formats (MatWeb and its terms of use, NIST sources, Granta MI formats, the Autodesk material library format, open JSON or YAML schemas, MMPDS and other handbooks); which properties each analysis type needs (E, nu, density, thermal expansion, conductivity, specific heat, yield, hardening curves, ultimate strength, failure criteria), temperature dependence and anisotropy. Propose our material schema and a seed library of about 50 common engineering materials (list them with source references for the values, and flag licensing of the data).
- Loads and constraints taxonomy: how Fusion, Ansys, SimScale and CalculiX define fixed, pinned, frictionless, remote force, bearing load, pressure, gravity, bolt preload, rotational velocity, convection, radiation and heat power; the minimal expressive set for v1; how to represent them in a declarative study file an agent can write.
- Contact and assemblies: bonded versus separation versus frictional; automatic contact detection; tied contact between non-conforming meshes; computational cost; which solvers handle each robustly.
- Idealizations: shells from thin solids (midsurface extraction), beams, symmetry detection and use; when they pay off for speed and when they mislead.
- Automation opportunities and their failure modes: inferring boundary conditions from features (holes imply bolts, large flat face implies ground), and how the agent should propose and the human confirm.
- Setup validation as commercial tools do it: warnings for unconstrained bodies and rigid-body modes, unit mismatches, missing material properties, overconstrained models; a checklist for our validator.

Suggested sources: solver manuals (CalculiX, Code_Aster, Ansys), Fusion Simulation documentation, material database terms pages, NAFEMS and textbook guidance on idealization and contact, open material datasets on GitHub.

Save your report to C:\Users\hello\OneDrive\fea\research\raw\fable-05-materials-setup.md
