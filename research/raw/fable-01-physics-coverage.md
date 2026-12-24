# Physics coverage map and verification plan for the nine Fusion analysis types

Research agent: fable-01. Date: 2026-12-18. Scope: what each target analysis type requires, how hard it is, which open-source engines cover it today (versions, dates, licenses), what to do about electronics cooling, how to verify results, and how to phase v1/v2/v3. Facts below are tagged as verified (V, with a numbered source), inferred (I) or opinion (O). Anything I could not confirm is marked unverified.

## 1. Executive summary

- v1 should ship five types: linear static stress, modal frequencies, linear buckling, steady-state thermal and thermal stress, plus transient thermal (cheap once steady-state exists). These five cover the entire hero workflow (thickness sweep -> max stress, deflection, first mode, safety factor, buckling factor) and are the types where open-source engines are mature and where the verification literature is richest. Confidence: high.
- Use CalculiX 2.24 (GPL v2+, released Nov 2026, Abaqus-like input, implicit and explicit, PaStiX/PARDISO solvers) as the v1 reference solver, run as a separate process at arm's length, and in parallel build the owner's own GPU linear-static/modal/thermal kernel on MFEM 4.10 (BSD-3-Clause, CUDA backend). CalculiX acts as the oracle that the in-house kernel must match on every CI run. Confidence: medium-high (the oracle pattern is high; the "own kernel on MFEM" effort estimate is medium).
- Code_Aster (stable 17.6.0 tagged 2026-12-11, GPL, 4600 verification test cases) is the strongest open-source implicit nonlinear and contact engine, but Windows support is unofficial and its input language is heavy. Treat it as the v2 nonlinear/contact backend candidate alongside CalculiX, not as the v1 engine. Confidence: medium.
- Explicit dynamics is now a licensing and continuity risk: Siemens deleted the OpenRadioss repository around 2026-10-01; the community fork OpenCourant (AGPLv3, Linux and Windows x86_64 builds, LS-DYNA .k reader, qa-tests suite) is the only industrial-grade open-source explicit solver left. Put dynamic event simulation in v3, run it as an isolated process, and do not write an explicit solver yourself. Confidence: high on the facts, medium on the phasing.
- Electronics cooling (conjugate heat transfer with flow) should be deliberately excluded from v1 and v2. Fusion's implementation is a cloud-only, voxel-mesh, transient LES tech preview; the open-source paths are OpenFOAM chtMultiRegionFoam (GPLv3) or SU2 multizone CHT (LGPL 2.1). FluidX3D (fastest GPU LBM) is non-commercial-only and must be excluded from a shippable product. Confidence: high.
- Build the V&V suite before the UI: NAFEMS Standard Benchmarks (LE1, LE10, LE11, T1-T4, FV2/FV4/FV5/FV12/FV15/FV16/FV22/FV32/FV41/FV42/FV52), the MacNeal-Harder set (patch tests, straight/curved/twisted cantilevers, Scordelis-Lo roof), closed-form cases (Timoshenko cantilever, Kirsch plate with hole Kt=3, Euler column), and later NAFEMS R0024 3DNLG and R0081 contact cases. Reference values for LE1 (92.7 MPa), LE10 (-5.38 MPa), LE11 (-105 MPa), FV2, FV32 and FV52 are listed in section 5. Confidence: high.
- Default to quadratic tetrahedra (TET10) everywhere in v1 and refuse TET4 for stress results: on NAFEMS LE1 OptiStruct's Tetra4 was 39-74% off target while Tetra10 was within 3-4% on both meshes. Confidence: high.
- Expose solver gotchas as first-class MCP outputs, not footnotes: mesh-convergence status, singularity flags (stress still rising under refinement), energy-ratio checks for quasi-static explicit runs (kinetic energy at most 5-10% of internal energy), cumulative effective modal mass (target 80-90%), and element-quality warnings. This is what makes the results trustworthy for an AI agent discussing them. Confidence: high (opinion on design, grounded in verified guidance).
- Deliberately do not build: an in-house explicit solver, an in-house CFD solver, shape optimization before v3, and anything on FluidX3D. Confidence: high.

## 2. Findings by key question

### 2.1 What each analysis type requires

Fusion's own study list (help page, 2026) is: Electronics Cooling (Tech Preview), Static stress, Nonlinear static stress, Quasi-static Event Simulation, Dynamic Event Simulation, Modal frequencies, Shape optimization, Structural buckling, Thermal, Thermal stress, Plastic injection molding; all "run in the cloud and rely on cloud computational services" (V, [45]). Autodesk states that seven studies (linear static, modal, thermal, thermal stress, buckling, nonlinear static, shape optimization) are powered by the Autodesk Nastran solver and the two event simulations by the Autodesk Explicit solver (V, [46]).

Type 1, Static stress (linear). Formulation: small-strain linear elasticity, K u = f. Solver class: sparse direct (Cholesky/LDL via PARDISO, PaStiX, MUMPS) for the model sizes of a desktop product; iterative (PCG + AMG) becomes attractive on GPU above a few million DOF. Elements: TET10 by default from CAD, HEX20/C3D20R where structured, shells for thin walls, beams for frames. Materials: isotropic and orthotropic linear elastic. Contact: bonded (tied) only, plus "small sliding" linear approximations. Outputs engineers expect: displacement, von Mises and principal stresses, safety factor against yield, reaction forces per constraint, strain energy. Gotchas: stress singularities at re-entrant corners and point constraints (stress keeps rising under refinement; read stress 2-3 elements away, linearize, or add a fillet) (V, [85], [86]); TET4 shear and volumetric locking (V, [84]); result quality depends on reporting convergence, so a two-mesh check should be automatic. Difficulty: low.

Type 2, Modal frequencies. Formulation: generalized eigenproblem K phi = lambda M phi, optionally with stress stiffening from a preload (Fusion's modal study "account[s] for structural load effects") (V, [45]). Solver: shift-invert Lanczos/ARPACK or LOBPCG on top of a sparse factorization. Outputs: frequencies, mass-normalized mode shapes, participation factors and effective modal mass per direction; the effective mass is the square of the participation factor and the usual completeness rule is 80-90% cumulative effective mass in the excitation direction (V, [88]); Fusion's help cites "85% or 90%" guideline values (V, [58]). Gotchas: rigid-body modes for free structures (NAFEMS FV52 lists modes 1-3 as rigid body) (V, [72]); consistent vs lumped mass (lumped mass lowers frequencies); bonded contact stiffness distorting local modes. Difficulty: low once the linear static stack exists.

Type 3, Thermal (steady and transient). Formulation: conduction with convection and radiation boundary terms; transient adds C dT/dt with implicit (backward Euler or generalized trapezoidal) stepping. Solver: SPD direct or PCG; radiation makes it nonlinear (Newton). Outputs: temperature, heat flux, heat flow through faces, reaction heat. Fusion's thermal study is steady-state ("computes steady-state temperature distribution") (V, [45]); a forum moderator states transient is not available (forum, unverified as official) (V-weak, [59]). Transient is therefore a differentiator the owner can offer cheaply. Gotchas: convection coefficients are the dominant uncertainty; radiation view factors are expensive. Difficulty: low (steady), low-medium (transient).

Type 4, Thermal stress. Formulation: one-way chaining of the temperature field into the structural problem as an initial strain alpha*(T-Tref); fully coupled thermo-mechanics is not needed for Fusion-equivalent results. Outputs: stresses from differential expansion plus mechanical loads. Gotchas: mesh and element mismatch between thermal and structural passes (use the same mesh); temperature-dependent properties; reference temperature errors are the most common user mistake. NAFEMS LE11 is the canonical verification case (V, [68]). Difficulty: low given types 1 and 3.

Type 5, Linear buckling. Formulation: eigenproblem (K + lambda K_g) phi = 0 with K_g from a linear static prestress; output is the load multiplier and mode shape; Fusion: "a multiplier below 1.0 means buckling occurs before the applied load is reached" (V, [45]). Solver: same eigen-machinery as modal but K_g is indefinite, so shift-invert with care. Gotchas: linear buckling overpredicts for imperfection-sensitive shells (users need a knock-down reminder); the Euler column Pcr = pi^2 E I / (K L)^2 is the first unit test (V, [79]). Difficulty: low-medium.

Type 6, Nonlinear static stress. Formulation: total or updated Lagrangian with large displacement/rotation, J2 plasticity with isotropic/kinematic hardening, hyperelasticity (Fusion uses a 2-constant Mooney-Rivlin model and ships no predefined hyperelastic materials) (V, [49]), contact with separation and friction. Solver: Newton-Raphson with line search; arc-length (Riks) for snap-through; Fusion applies loads in increments (default 10 steps) (V, [47], [48]). Fusion documents that it supports material and geometric nonlinearity but "does not support Load nonlinearities" or boundary-condition nonlinearity (changing contact) (V, [47]). Outputs: equivalent plastic strain, contact pressure and status, force-displacement curves, residual stresses after unloading. Gotchas: convergence failures that need auto-cutback; mesh dependency of softening plasticity (local models become ill-posed once softening starts; regularization needs a length scale) (V, [87]); volumetric locking in near-incompressible rubber (use mixed u-p or F-bar); quadratic elements on slave contact surfaces converge slowly in CalculiX (V, [8]). Difficulty: medium-high.

Type 7, Quasi-static event simulation. Fusion does this with the explicit solver in "quasi-static" mode (inertia switched off, duration chosen automatically) (V, [50], [52]). The honest engineering position: most press-fit and snap-fit problems are better solved implicitly with contact (type 6 with a robust contact algorithm), falling back to explicit with mass scaling when implicit contact fails to converge. Explicit quasi-static needs the energy check: kinetic energy should not exceed "a small fraction (typically 5% to 10%)" of internal energy through most of the process, after subtracting rigid-body kinetic energy (V, [81]). Difficulty: medium (implicit path), high (robust explicit path).

Type 8, Dynamic event simulation. Formulation: explicit central-difference time integration; the stable step is bounded by the Courant limit tied to the highest mesh frequency; "stable step increments ... are very small" (V, [50], [51]). Elements: reduced-integration hex (C3D8R-class) with hourglass control is the workhorse; Ansys recommends the reduced-integration 8-node hex with hourglass damping and advises against pyramids in explicit (V-snippet, [82]); hourglass methods split into penalty/perturbation and physical stabilization families (V, [83]). Materials: Johnson-Cook or piecewise-linear plasticity with strain-rate dependence, failure/erosion. Contact: penalty, general (self) contact, tied. Outputs: time histories, energy balance (hourglass energy should be a few percent of internal energy), plastic strain, contact forces, rigid-wall forces. Gotchas: mass scaling changes physics if overused; hourglass energy; element erosion artefacts. Difficulty: very high to build; medium to integrate an existing solver.

Type 9, Electronics cooling. See 2.3. Difficulty: very high.

Shape optimization (optional): SIMP topology optimization needs sensitivities from the linear static solve; Elmer 26.1 ships a TopoOpt runner tested with elasticity and heat (V, [30]). Not a v1 or v2 concern.

### 2.2 Engine coverage matrix (versions, dates, licenses)

Versions and licenses verified in December 2026 unless marked.

| Engine | Latest version (date) | License | Windows | GPU |
|---|---|---|---|---|
| CalculiX ccx | 2.24 (2026-11-10 per Wikipedia; calculix.de updated 2026-11-22); 2.23 was 2025-10-19 | GPL v2 or later | Yes (community builds) | PaStiX+CUDA build exists; benefit disputed |
| Code_Aster | stable 17.6.0 (tag 2026-12-11); 18.2.1 dev tag 2026-12-18; 17.4 stable Jan 2026 | GPL (v3 per secondary sources) | Unofficial ports only (unverified official) | MPI yes; GPU no evidence |
| MFEM | 4.10 (2026-09-01); 4.9 (2025-12-11); 4.8 (2025-04-09) | BSD-3-Clause | Yes | CUDA, HIP, OCCA, RAJA, OpenMP since 4.0 |
| FEniCSx DOLFINx | 0.12.0 (2026-12-11); 0.11.0 (2026-06-09); 0.10.0 (2025-10-22) | LGPL-3.0 | Partial (conda without PETSc; WSL2 advised) | None stated |
| Kratos | 10.4.4 (2026-10-06, year inferred) | BSD-4 (per project site; license file not fetched) | Yes (CI includes Windows) | AMGCL GPU mode mentioned |
| FEBio | 4.13 (2026-08-04); 4.11 (2026-01-06); 4.10 (2025-07-23) | MIT | Yes, binaries | No |
| OpenRadioss / OpenCourant | OpenRadioss repo deleted ~2026-10-01; OpenCourant first stable builds 2026-10-05 | AGPL v3 | Yes (x86_64 packages) | No |
| Elmer | 26.2.1 (2026-04-29); 26.1 (2026-01-23) | GPL v2 for GUI, Grid and most solvers; LGPL for ElmerSolver library, matc, fhutiter | Yes | No |
| deal.II | 9.8.0 (2026-08-09); 9.7.0 (2025-07-22) | LGPL 2.1+ (Wikipedia also lists Apache 2.0; dual license unverified from primary) | Yes | Kokkos tagged; details not verified |
| MOOSE | rolling releases (cadence unverified) | LGPL-2.1 | Via WSL/conda (unverified) | No evidence |
| OpenFOAM (org/com) | v2606 (2026, openfoam.com); OpenFOAM 11+ (org) | GPL v3 | Yes (com) | Not native |
| SU2 | 8.x (CHT tutorial written for 8.0.1) | LGPL 2.1 (v2.0.7 and later) | Yes | No |
| FluidX3D | v3.9 (2026-11-15) | Custom: "Commercial use is not allowed" | Yes | OpenCL, multi-GPU |
| OpenLB | 1.8 (April 2025) | GPL v2 | Linux-first | GPU since 1.5 (2022) |

Sources: [1]-[4], [10]-[12], [16]-[17], [21]-[34], [37], [40]-[43].

Coverage grades (A = production-ready for this app, B = usable with work, C = partial or research-grade, - = not applicable). These grades are my assessment (O) built on the verified capability statements cited.

| Type | CalculiX | Code_Aster | MFEM (+Serac) | FEniCSx | Kratos | FEBio | OpenCourant | Elmer | MOOSE |
|---|---|---|---|---|---|---|---|---|---|
| 1 Static | A | A | B (library; you write the app) | B | A- | A | C (implicit limited) | A- | A- |
| 2 Modal | A | A | B (eigensolvers via hypre/SLEPc) | B | B | C | - | A- | B |
| 3 Thermal | A | A | B | B | B | B | - | A (radiosity in 26.1) | A |
| 4 Thermal stress | A | A | B (Serac is thermal-structural) | B | B | B | - | B | A |
| 5 Buckling | A (*BUCKLE) | A | C (assemble K_g yourself) | C | B | C | - | B | C |
| 6 Nonlinear static | B+ (penalty/mortar contact) | A | B (Tribol mortar contact; GPU port was planned) | C (contact weak) | B+ (ContactStructuralMechanics) | A- (biomech focus, strong contact) | B (quasi-static explicit) | B | A- (contact module with SQA docs) |
| 7 Quasi-static event | B | B+ | C | C | B | B | A | C | B |
| 8 Dynamic event (explicit) | C (*DYNAMIC,EXPLICIT exists; limited contact/materials) | C | C | - | C | C (explicit solid solver mentioned) | A | - | - |
| 9 Electronics cooling | - | - | C | C | C | - | - | C | C |

Notes supporting the grades: CalculiX is implicit and explicit, uses Abaqus-like input, and gained thermal hourglass control for C3D8R and non-congruent interface loading in 2.24 (V, [1]-[3]); its contact is node-to-face and face-to-face penalty with mortar sections in the manual (V, [8]); the *DYNAMIC keyword carries an EXPLICIT parameter (V, [7], from the 2.7 manual; current details not re-verified). Code_Aster advertises 4600 verification test cases and mechanics, thermal and dynamics (V, [10]). MFEM provides high-order H1/L2/H(div)/H(curl)/NURBS spaces, hypre and PETSc solvers and GPU backends (V, [17]); Serac is a BSD-3 "3D implicit nonlinear thermal-structural simulation code" on MFEM (V, [19]); Tribol provides mortar contact and in 2023 listed GPU porting as upcoming (V, [20]). FEBio 4.x release notes list sliding-elastic, tied, sticky and edge-to-surface contact, von Mises plasticity with damage, Drucker-Prager, and an explicit solid solver (V, [25]). Kratos 10.x notes mention StructuralMechanics, ContactStructuralMechanics on Windows CI and an AMGCL GPU-mode fix (V, [23]). MOOSE Solid Mechanics covers linear and finite-strain elasticity, plasticity, creep and damage, with a Contact module and ThermalContact (V, [35], [36]). Elmer 26.1 added radiosity-based radiation in HeatSolveVec and a TopoOpt runner (V, [30]). OpenCourant describes itself as an explicit solver with "a large library of material laws, element formulations and contact interfaces", native LS-DYNA .k input, a qa-tests directory and release gating on a regression suite (V, [29]).

GPU reality check for the coverage decision: the only engine in the list with a first-class GPU story that the owner can legally embed is MFEM (BSD-3). CalculiX's GPU path is PaStiX built with CUDA and PaRSEC; a TUM study measured PaStiX 2.6-12.7x faster than PARDISO on CPU, while forum users report no noticeable CUDA gain under about 300k nodes and configuration failures (V, [5], [6]). With the A6000's 1/32-rate FP64, GPU wins will come from FP32 assembly and mixed-precision iterative refinement, not from FP64 direct factorization (I).

### 2.3 Electronics cooling: what Fusion does and what is possible

What Fusion does (V): the study "simulates the temperature that components on an electronics board are likely to reach" and reports Component Temperature, Air Temperature, Air Velocity and a Risk Factor against a critical temperature (V, [53]). Passive cooling is natural convection plus conduction; forced cooling uses fans that are simplified to a housing plus a cylindrical core region with a volumetric flow (V, [54], [55]). PCBs designed in Fusion are assigned FR4 with copper traces and vias, components get approximate IC-package materials (V, [55]). The product team described the solver in 2020 as voxel-meshed, fully transient, with LES turbulence; fan curves, anisotropic PCB material and junction temperature were "under development or in the backlog" at that time and I found no 2025-2026 confirmation they shipped (V, [56]). The study is still labeled Tech Preview in the 2026 help (V, [45]) and runs cloud-only since Autodesk moved all solves to the cloud in September 2022 (V, [57]).

Open-source paths (V): OpenFOAM chtMultiRegionFoam/chtMultiRegionSimpleFoam under GPL v3 (V, [37]) is the standard CHT route; a fan boundary condition with a pressure-vs-flow jumpTable exists but documentation is thin and users hit configuration errors (V, [39]); a heat-flux bug in the CHT solid solvers was only fixed in v2606 (V, [38]). SU2 (LGPL 2.1) offers multizone CHT with solid heat-equation zones and a solid-to-solid CHT with contact resistance tutorial written for 8.0.1 (V, [43], [44]). GPU lattice Boltzmann: FluidX3D v3.9 has thermal D3Q7 and multi-GPU OpenCL but its license says "Commercial use is not allowed. You may not sell this software" and also bans paid hosting or consulting around it (V, [40], [41]); OpenLB is GPL v2 with GPU support since 1.5 (V, [42]).

Assessment (O): electronics cooling is a different product (meshing of thin air gaps, turbulence modeling, fan and heat-sink idealizations, hours-long transients). None of the structural engines help. Recommend: exclude from v1 and v2; in v3 run a two-week feasibility spike with SU2 (LGPL, friendlier for a shipped app) and OpenFOAM (GPL, more capable) on one reference enclosure, and decide then. Never adopt FluidX3D for a sellable product.

### 2.4 Verification and validation

Standard benchmark families (V):

- The Standard NAFEMS Benchmarks (P18, first produced 1986; TNSB Rev 3 October 1990). Linear elastic LE1 elliptic membrane, LE2 cylindrical shell patch test, LE3 hemisphere point loads, LE4 axisymmetric hyperbolic shell, LE5 Z-section cantilever, LE6 skew plate normal pressure, LE7 axisymmetric cylinder/sphere pressure, LE8 axisymmetric shell pressure, LE9 axisymmetric branched shell, LE10 thick plate pressure, LE11 solid cylinder/taper/sphere temperature; thermal T1 membrane with hot spot, T2 1D heat transfer with radiation, T3 1D transient heat transfer, T4 2D heat transfer with convection; free vibration FV2 pin-ended double cross, FV4 cantilever with off-centre masses, FV5 deep simply supported beam, FV12 free thin square plate, FV15 clamped thin rhombic plate, FV16 cantilevered thin square plate, FV22 clamped thick rhombic plate, FV32 cantilevered tapered membrane, FV41 free cylinder axisymmetric vibration, FV42 thick hollow sphere, FV52 simply supported solid square plate. Revision 2 corrected LE8, LE10, LE11 and T3; Revision 3 corrected LE4, LE7, LE9 and LE10, so the revision used matters (V, [60], [61], [62], [69]). Background to Benchmarks (R0006) and Selected Benchmarks for Natural Frequency Analysis (R0015, 1987) are the companion documents (V, [61], [62]).
- NAFEMS R0024 (1993): ten 3D beam/shell geometric nonlinear tests 3DNLG-1..10 (Z-shaped cantilever, curved cantilever, elasto-plastic stiffened panel), restricted to finite displacement/rotation and small strain (V, [63]). R0080 is the nonlinear benchmark book including snap-through (V-snippet, [63]).
- NAFEMS R0081 (Feng and Prinja, 2001): ten contact, gapping and sliding benchmarks, 2D/axisymmetric quasi-static: contact patch test, rigid punch on foundation, Hertz contact, sliding wedge with springs, plate bending over a cylinder, ring rolling on a rigid surface, interference fit of two cylinders (V, [64], [65]).
- MacNeal and Harder, "A Proposed Standard Set of Problems to Test Finite Element Accuracy", Finite Elements in Analysis and Design 1 (1985) 3-20: patch tests, straight cantilever in rectangular, trapezoidal and parallelogram meshes, curved beam, twisted beam, rectangular plate, Scordelis-Lo roof, hemispherical shell, thick-walled cylinder; explicitly an accuracy set, "not intended ... for cost comparisons" (V, [77]).
- ASME V&V 10-2019 (40 pages) gives the verification-vs-validation framework and vocabulary; V&V 10.1 (2012, reaffirmed 2022) is the worked example (V, [89]).

Reference values collected (V):

| Case | Definition | Target |
|---|---|---|
| LE1 elliptic membrane | E = 210 GPa, nu = 0.3, t = 0.1 m, 10 MPa outward pressure on outer face | sigma_yy at D = 92.7 MPa [66] |
| LE10 thick plate | 1 MPa pressure on upper face | sigma_yy at D = -5.38 MPa [67] |
| LE11 cylinder/taper/sphere | E = 210 GPa, nu = 0.3, alpha = 2.3e-4 /K, T = sqrt(x^2+y^2) + z | sigma_zz at A = -105 MPa [68] |
| FV2 double cross | E = 200 GPa, nu = 0.3, rho = 8000 kg/m^3 | 11.336; 17.709 (modes 2-8); 45.345; 57.390 (modes 10-16) Hz [70] |
| FV32 tapered membrane | t = 0.05 m, same material | 44.623, 130.03, 162.70, 246.05, 379.90, 391.44 Hz [71] |
| FV52 solid square plate | t = 1.0 m, same material, modes 1-3 rigid | 44.092, 106.66, 106.66, 156.23, 193.58, 200.13, 200.13 Hz (modes 4-10) [72] |
| MacNeal-Harder straight cantilever | unit tip loads; rect/trap/parallelogram meshes | extension 3.0e-5; in-plane bending 0.1081; transverse bending 0.4321; twist 0.03208 [73] |
| MacNeal-Harder curved beam | unit tip loads | in-plane 0.08734; out-of-plane 0.5022 [74] |
| MacNeal-Harder twisted beam (thick) | 1 lb load | in-plane 5.424e-3 in; out-of-plane 1.754e-3 in [75] |
| Scordelis-Lo roof | self weight | midside free-edge deflection 0.3024 (a 2025 paper argues 0.3006 for shear-rigid shells) [76] |
| Kirsch plate with hole | infinite plate, uniaxial tension | Kt = 3 at theta = 90 deg [78] |
| Euler column | pinned-pinned K = 1 | Pcr = pi^2 E I / (K L)^2 [79] |
| Timoshenko cantilever, end load | rectangular section kappa = 5/6 | delta = P L^3 / (3 E I) + P L / (kappa A G) [80] |

Hemispherical shell and thick-walled cylinder reference values were not retrieved (gap; the original paper PDF was image-only).

What accuracy to expect (V): on LE1, OptiStruct's quadratic elements landed within about 2-7% of 92.7 MPa on both coarse and fine meshes (Hex20 fine 91.01, Tetra10 95.28, Quad8 fine 91.48), while linear elements were far off (Tetra4 53.34 coarse / 66.56 fine; Hex8 63.15 / 79.8) (V, [66]). On LE11 fine second-order meshes were within 1.3-6.4% of -105 MPa (V, [68]). A Z88Aurora evaluation reported -10.0%, -1.8% and +3.2% on LE1 across three meshes (V-snippet, [search]). This tells us the honest acceptance bands.

Proposed acceptance tolerances (O, informed by the above): displacements and reaction forces vs closed form, 1%; natural frequencies vs NAFEMS, 2% (1% for beams); buckling factor vs Euler/NAFEMS, 3%; steady temperatures, 1%, transient 2% at reference times; stress at a NAFEMS target point with fine quadratic mesh, 5% (warn), 10% (fail); nonlinear load-displacement curves vs 3DNLG references, 5% at reference load levels; contact benchmarks (R0081), 10% on contact pressure peak and 2% on sliding distance for the wedge; explicit quasi-static, kinetic/internal energy under 10% and hourglass energy under 5% as pass conditions in addition to displacement checks. Regression tolerance between consecutive builds should be far tighter (0.1%) because that catches real bugs.

How to run it in CI (O, with verified building blocks): (1) store each case as geometry-free mesh plus deck templates for every backend (CalculiX .inp, Code_Aster .comm, in-house JSON), the reference value, tolerance and NAFEMS revision; (2) run two mesh densities and report the convergence ratio, not just the fine answer; (3) run cross-solver agreement (in-house vs CalculiX vs Code_Aster where available); (4) run the upstream suites as smoke tests: CalculiX ships .inp/.dat.ref pairs and a compare script (V, [9]); Code_Aster ships 4600 test cases (V, [10]); OpenCourant has a qa-tests directory and gates releases on a regression suite (V, [29]); FEBio has a FEBioTest folder (V, [26]); (5) publish a V&V report page that the MCP server can return verbatim when the agent is asked "how trustworthy is this result".

### 2.5 Recommended phasing

v1 (months 1-3): types 1, 2, 5, 3 (steady and transient) and 4. Rationale: they share one assembly path (linear elements, SPD or symmetric indefinite matrices, eigensolvers) and they are exactly what a thickness sweep needs. CalculiX as oracle and fallback; in-house MFEM-based GPU kernel for throughput. MCP tools: mesh, solve, sweep, report, converge-check, vv-status. Acceptance: pass the NAFEMS LE/T/FV subset and MacNeal-Harder linear cases above.

v2 (months 4-7): type 6 (plasticity, large deformation, contact with separation and friction) and type 7 solved implicitly first. Backends: CalculiX NLGEOM with penalty/mortar contact, Code_Aster as the second opinion for hard contact (Windows path to be settled), FEBio (MIT) as a candidate where its strong contact and permissive license matter. Add R0024 3DNLG and R0081 CGS cases to CI.

v3 (months 8+): type 8 via OpenCourant as an isolated process (AGPLv3 unmodified; the app communicates by files), explicit quasi-static fallback for type 7 with automatic energy-ratio checks, and the electronics-cooling feasibility spike. Shape optimization only if a user asks.

Deliberately not: own explicit solver; own CFD; FluidX3D; linear TET4 stress results; cloud dependency.

## 3. Comparison table: v1 engine options for the owner's own kernel vs wrapping

| Option | Time to useful v1 | GPU path | License implication for shipping | Risk |
|---|---|---|---|---|
| Wrap CalculiX only | 4-6 weeks | Weak (PaStiX+CUDA fragile) | GPL v2+: keep ccx as a separate process invoked with input files; do not link; ship ccx source or offer it (O: arm's-length use is widely held not to create a derivative work, but obtain legal review) | Single-threaded assembly; performance ceiling; one maintainer, one release per year |
| Wrap Code_Aster only | 8-12 weeks | None | GPL (v3 per secondary sources): same process-isolation pattern | Windows support unofficial; heavy input language |
| Own kernel on MFEM | 10-16 weeks for types 1-5 | Strong (CUDA/HIP, matrix-free) | BSD-3: link freely | You own correctness; must be verified against an oracle |
| Own kernel on deal.II | similar | Kokkos (details unverified) | LGPL 2.1+ (dynamic linking acceptable; Apache dual license unverified) | Heavier C++ template surface |
| Own kernel on FEniCSx | 8-12 weeks (Python) | None stated | LGPL-3.0 | Windows lacks PETSc; performance and packaging friction |
| Hybrid: CalculiX oracle + MFEM kernel (recommended) | 6 weeks to first results, 16 weeks to GPU kernel parity on types 1-5 | Strong | Mixed, both manageable | Two code paths to maintain; mitigated by shared mesh and result schema |

## 4. Risks, unknowns, and what to prototype first

Risks (V where sourced, otherwise O):
- Explicit-solver continuity: OpenRadioss was deleted by Siemens around 2026-10-01 and redirected to Simcenter Radioss; the closed-source hm_reader binary was never in git and was recovered from a community copy for OpenCourant (V, [27], [28]). OpenCourant is weeks old; ARM64 pending; docs not updated (V, [27], [29]). Mitigation: isolate; pin a version; keep the LS-DYNA .k deck as the interchange format so a commercial solver could be swapped in.
- License mixing: GPL (CalculiX, Code_Aster, OpenFOAM), AGPL (OpenCourant), LGPL (FEniCSx, deal.II, SU2, MOOSE, ElmerSolver library), permissive (MFEM, FEBio, Kratos BSD-4). Elmer explicitly warns not to combine viral licenses with proprietary code (V, [31]). Mitigation: a strict process boundary for every copyleft engine and a license manifest in the build.
- FP64 throughput on Ampere GA102 (1/32 of FP32) undermines GPU direct solvers; CalculiX forum commentary makes the same point (V-opinion, [5]). Mitigation: FP32 assembly, FP64 only in iterative refinement and residual checks; validate against the FP64 CPU oracle in CI.
- Code_Aster on Windows is unresolved; the official distribution is Linux (salome_meca 2025 released early 2026) and the Windows route is community ports or WSL (V, [12], [15]). Mitigation: WSL2 sidecar or defer to v2.
- Fusion parity traps: Fusion's nonlinear static cannot change contact status (V, [47]); its thermal study is steady-state (V, [45]); its electronics cooling is a tech preview (V, [45]). The owner's app can exceed Fusion on these points, but users will expect Fusion's automatic contact detection and material library.
- Verification data access: NAFEMS reports are paid documents; exact geometry for several FV cases is in figures I could not read. Mitigation: buy P18/R0015/R0024/R0081 (R0024 lists 12.50 GBP members / 37.50 GBP non-members (V, [63])).

Prototype first (O): (1) LE1, LE10, FV52 and the Timoshenko cantilever on CalculiX and on an MFEM TET10 prototype, same mesh, within one week; (2) a 5-point thickness sweep (2-6 mm) of a real Fusion STEP part through the whole pipeline to measure wall-clock per solve on CPU and on one A6000; (3) an OpenCourant Windows build smoke test on a drop-test deck to confirm the fork is usable before planning v3 around it; (4) an R0081 interference-fit case on CalculiX face-to-face contact to size the v2 contact risk.

## 5. Decisions for the owner

1. Engine strategy for v1: wrap CalculiX only, or build an in-house MFEM kernel with CalculiX as oracle. Recommendation: the hybrid. It is the only path that gives a BSD-licensed, GPU-native core the owner can ship and evolve, while CalculiX guarantees trustworthy numbers from week one. Confidence: medium-high.
2. Explicit dynamics: adopt OpenCourant (AGPLv3) behind a process boundary in v3, or drop dynamic events. Recommendation: adopt in v3 with the .k deck as the interface, because the owner's Fusion use includes drop tests and no permissive alternative exists. Confidence: medium.
3. Electronics cooling: exclude until v3, then SU2 vs OpenFOAM spike; never FluidX3D. Recommendation: exclude; say so in the product. Confidence: high.
4. Quality gates: ship no result without a convergence indicator, a singularity flag, and (for modal) cumulative effective mass; make the V&V suite a CI gate from the first commit. Recommendation: yes; this is cheap and it is the thing that makes an AI-driven FEA tool defensible. Confidence: high.
5. Element policy: TET10 default, HEX20 where available, no TET4 stress output. Confidence: high.

## 6. Sources

1. https://calculix.de - CalculiX "Version 2.24 is available"; GPL v2 or later; page updated 22 Nov 2026.
2. https://en.wikipedia.org/wiki/Calculix - 2.24 dated November 10, 2026; implicit and explicit solving; Abaqus-like input.
3. https://dhondt.de/new_calc.htm - 2.24 new features (REPAIR ONLY, thermal hourglass control for C3D8R, interface loading, Daleckii-Krein acceleration).
4. https://prepomax.discourse.group/t/calculix-2-23-has-been-released/3048 - 2.23 release October 2025; one release per year cadence.
5. https://calculix.discourse.group/t/calculix-with-pastix-and-cuda/2502 - forum reports on PaStiX+CUDA builds, speedups and failures.
6. https://mediatum.ub.tum.de/doc/1575696/1575696.pdf - TUM study: PaStiX 2.6-12.7x faster than PARDISO in CalculiX.
7. https://web.mit.edu/calculix_v2.7/CalculiX/ccx_2.7/doc/ccx/node192.html - *DYNAMIC keyword with EXPLICIT parameter (older manual; current details not re-verified).
8. https://www.dhondt.de/ccx_2.22.pdf - 2.22 manual: node-to-face and face-to-face penalty contact, mortar sections, element list (via search snippets).
9. https://web.mit.edu/calculix_v2.7/CalculiX/ccx_2.7/doc/ccx/node331.html - verification examples with .inp and .dat.ref and compare script.
10. https://code-aster.org/ - "4600 verification test cases"; mechanics, thermal, dynamics.
11. https://gitlab.com/codeaster/src/-/tags - tags 17.6.0 (stable, 2026-12-11), 18.2.1 (2026-12-18).
12. https://csma2026.sciencesconf.org/689811/document - stable 17.4 in January 2026; salome_meca 2025 released early 2026 (search snippet; PDF not text-extractable).
13. https://casrai.org/guides/code-aster - GPL version 3 (secondary source; unverified against the license file).
14. https://www.edf.fr/groupe-edf/innover/rd-un-savoir-faire-mondial/nos-offres/nos-logiciels-et-codes-de-calcul/codeaster - EDF: free software under GNU GPL since 2001.
15. https://discourse.salome-platform.org/t/salome-meca-installation-in-windows-11/1278 - Windows installation status is community-driven.
16. https://mfem.org/news/ - MFEM 4.7 (2024-05-07), 4.8 (2025-04-09), 4.9 (2025-12-11), 4.10 (2026-09-01).
17. https://github.com/mfem/mfem - BSD-3-Clause; element spaces; CUDA/HIP/OCCA/RAJA/OpenMP since 4.0; hypre and PETSc solvers.
18. https://mfem.org/gpu-support/ - memory manager and forall abstraction; GPU performance guidance.
19. https://github.com/LLNL/serac - Serac: BSD-3, implicit nonlinear thermal-structural code on MFEM.
20. https://mfem.org/pdf/workshop23/19_Chin_Tribol.pdf - Tribol mortar contact for MFEM; GPU porting listed as upcoming (2023).
21. https://github.com/FEniCS/dolfinx/releases - DOLFINx 0.10.0 (Oct 2025), 0.11.0 (Jun 2026), 0.12.0 (Dec 2026).
22. https://github.com/FEniCS/dolfinx - LGPL-3.0; Windows conda without PETSc; WSL2 advised.
23. https://github.com/KratosMultiphysics/Kratos/releases - 10.4.x release notes (contact, StructuralMechanics, AMGCL GPU fix).
24. https://kratosmultiphysics.github.io/Kratos - "free under BSD-4 license" statement (license file not fetched).
25. https://github.com/febiosoftware/FEBio/releases - FEBio 4.5-4.13 features and dates.
26. https://github.com/febiosoftware/FEBio - MIT license; Windows/macOS/Linux binaries; FEBioTest folder.
27. https://itsfoss.com/news/siemens-openradioss-fork.md - OpenRadioss takedown (October 2026), hm_reader recovery, OpenCourant details and builds.
28. https://phoronix.com/news/Siemens-Ends-OpenRadioss - Siemens ends OpenRadioss, reported 2026-10-01 (search snippet; page returned 403).
29. https://github.com/OpenCourant/OpenCourant - AGPL v3; Linux and Windows; LS-DYNA .k input; qa-tests; regression-gated releases.
30. https://github.com/ElmerCSC/elmerfem/releases - Elmer 26.1 (2026-01-23, radiosity, TopoOpt), 26.2/26.2.1 (April 2026).
31. https://github.com/ElmerCSC/elmerfem/blob/devel/license_texts/ElmerLicensePolicy.md - GPL for GUI/Grid/most solvers; LGPL for ElmerSolver library, matc, fhutiter.
32. https://github.com/dealii/dealii/releases - deal.II 9.7.0 (2025-07), 9.7.1 (2025-09-14), 9.8.0 (2026-08-09).
33. https://en.wikipedia.org/wiki/List_of_finite_element_software_packages - license table (deal.II LGPL/Apache 2.0, MOOSE LGPL, FEBio MIT, MFEM BSD); secondary.
34. https://github.com/idaholab/moose - LGPL-2.1.
35. https://mooseframework.inl.gov/modules/solid_mechanics/ - Solid Mechanics module scope (search snippet).
36. https://mooseframework.inl.gov/modules/contact/ - Contact module (search snippet).
37. https://openfoam.org/licence/ - OpenFOAM GPLv3.
38. https://www.openfoam.com/node/688 - v2606: heat flux bug in solid/CHT solvers corrected (search snippet).
39. https://www.cfd-online.com/Forums/openfoam/174575-error-specifying-fan-curve-using-csv-file.html - fan boundary condition with jumpTable in chtMultiRegionFoam.
40. https://github.com/ProjectPhysX/FluidX3D - v3.9 (2026-11-15), OpenCL, thermal D3Q7, multi-GPU.
41. https://github.com/ProjectPhysX/FluidX3D/blob/master/LICENSE.md - "Commercial use is not allowed."
42. https://www.openlb.net/news/openlb-release-1-5-available-for-download/ - OpenLB GPLv2; GPU support since 1.5 (2022); 1.8 in April 2025 (search).
43. https://su2code.github.io/download - SU2 LGPL 2.1 for v2.0.7 and later.
44. https://su2code.github.io/tutorials/SS_CR_CHT - solid-to-solid CHT with contact resistance, written for 8.0.1.
45. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/GUID-8CC26683-A6DD-4FDC-80BD-0DC40D7ACAF2.htm - Fusion study types list; cloud-only statement; Electronics Cooling Tech Preview.
46. https://autodesk.com/autodesk-university/class/Whats-New-in-Autodesk-Fusion-360-Simulation-Extension-2023 - seven studies on Autodesk Nastran; event simulations on Autodesk Explicit (search snippet).
47. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-NONLIN-STATIC-STRESS.htm - supported nonlinearities; no load or boundary-condition nonlinearity.
48. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-NLSS-HOW-TO-OVERVIEW.htm - default 10 load steps (search snippet).
49. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-HYPERELASTIC-MATERIALS-CONCEPT.htm - 2-constant Mooney-Rivlin; no predefined hyperelastic materials (search snippet).
50. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-QUASiSTATIC-THEORY-CONCEPT.htm - explicit central difference; Courant limit; very small steps.
51. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/GUID-8329D22A-3FAD-4A20-B330-2D9522FF76F4.htm - dynamic event simulation theory.
52. https://forums.autodesk.com/t5/design-validate-document/getting-to-know-the-event-simulation-study-type-in-fusion-360/m-p/6714623/highlight/false - quasi-static mode removes inertia; duration determined automatically.
53. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-E-COOLING-SDY-CONCEPT.htm - electronics cooling outputs (component temperature, air temperature, velocity, risk factor).
54. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-COOLING-OPTIONS-CONCEPT.htm - passive vs forced cooling, heat sinks, fans, thresholds.
55. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-ECOOLING-OVERVIEW-TASK.htm - PCB FR4/copper assignment; fan simplified to housing plus core (search snippet).
56. https://forums.autodesk.com/t5/fusion-360-feedback-hub/closed-electronics-cooling-tech-preview-feedback-and-discussion/m-p/9459708 - voxel mesh, full transient, LES; fan curves and anisotropic PCB in backlog (2020).
57. https://autodesk.com/products/fusion-360/blog/?p=34470 - all Fusion solves moved to the cloud as of September 2022.
58. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-MASS-PART-FACTORS-VIEW-CONCEPT.htm - mass participation guideline values 85% or 90%.
59. https://forums.autodesk.com/t5/fusion-design-validate-document/simulate-thermal-transfer-face-mill-on-7050-aluminum-dry-zero/m-p/7956439 - moderator: Fusion thermal limited to steady state (forum; unverified as official).
60. https://nafems.org/publications/resource_center/p18 - The Standard NAFEMS Benchmarks list; revision notes.
61. https://www.nafems.org/publications/resource_center/r0006/ - Background to Benchmarks; LE1-LE11 and T1-T4 names.
62. https://www.nafems.org/publications/resource_center/r0015/ - Selected Benchmarks for Natural Frequency Analysis (1987) (search snippet).
63. https://www.nafems.org/publications/resource_center/r0024/ - 3DNLG geometric nonlinear benchmarks (1993); price.
64. https://www.nafems.org/publications/resource_center/r0081/ - contact, gapping and sliding benchmarks (2001).
65. https://www.nafems.org/publications/glossaryofbenchmarks/nonlinear/contact - list of CGS contact cases.
66. https://help.altair.com/hwsolvers/os/topics/solvers/os/nafems_test_problem_le1_r.htm - LE1 definition, 92.7 MPa target, per-element results.
67. https://help.altair.com/hwsolvers/os/topics/solvers/os/nafems_test_problem_le10_r.htm - LE10 target 5.38 MPa (search snippet).
68. https://help.altair.com/hwsolvers/os/topics/solvers/os/nafems_test_problem_le11_r.htm - LE11 definition, -105 MPa target, per-element results.
69. https://ceae-server.colorado.edu/v2016/books/bmk/ch04s04.html - Abaqus benchmark index of NAFEMS FV tests (FV2-FV52).
70. https://ceae-server.colorado.edu/v2016/books/bmk/ch04s04anf16.html - FV2 reference frequencies and material.
71. https://ceae-server.colorado.edu/v2016/books/bmk/ch04s04anf22.html - FV32 reference frequencies.
72. https://ceae-server.colorado.edu/v2016/books/bmk/ch04s04anf25.html - FV52 reference frequencies; modes 1-3 rigid.
73. https://help.altair.com/hwsolvers/os/topics/solvers/os/straight_cantilever_beam_verification_r.htm - MacNeal-Harder straight cantilever reference tip values.
74. https://help.altair.com/hwsolvers/os/topics/solvers/os/curved_cantilever_beam_verification_r_2.htm - curved beam 0.08734 and 0.5022 (search snippet).
75. https://classes.engineering.wustl.edu/2009/spring/mase5513/abaqus/docs/v6.6/books/bmk/ch02s03ach135.html - twisted beam reference values (search snippet).
76. https://help.altair.com/hwsolvers/os/topics/solvers/os/scordelis_lo_roof_verification_r.htm - Scordelis-Lo 0.3024 (search snippet; revision to 0.3006 argued elsewhere).
77. https://www.bohrium.com/paper-details/a-proposed-standard-set-of-problems-to-test-finite-element-accuracy/812415190506143745-4131 - MacNeal-Harder 1985 abstract and scope.
78. https://en.wikipedia.org/wiki/Kirsch_equations - hoop stress formula; Kt = 3.
79. https://en.wikipedia.org/wiki/Euler%27s_critical_load - Euler critical load formula.
80. https://en.wikipedia.org/wiki/Timoshenko%E2%80%93Ehrenfest_beam_theory - Timoshenko cantilever deflection; kappa = 5/6.
81. https://abaqus-docs.mit.edu/2017/English/SIMACAEGSARefMap/simagsa-c-qsienergybal.htm - kinetic energy 5-10% of internal energy rule; subtract rigid-body KE.
82. https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/exd_ag/exp_dyn_theory_solv_cont.html - reduced-integration hex with hourglass damping; Puso 0.1; no pyramids (search snippet).
83. https://help.altair.com/hwsolvers/rad/topics/solvers/rad/hourglass_formulations_springs_c.htm - penalty vs physical stabilization hourglass families (search snippet).
84. https://research.chalmers.se/publication/524762/file/524762_Fulltext.pdf - TET4 prone to shear and volumetric locking; no element-level fix (search snippet).
85. https://innovationspace.ansys.com/courses/courses/tips-and-tricks-for-structural-simulation-in-ansys-mechanical/lessons/assessing-stress-singularity/ - singularity diagnosis and handling (search snippet).
86. https://www.autodesk.com/products/fusion-360/blog/quick-tip-singularities-and-simulation/ - Fusion guidance on singularities (search snippet).
87. https://link.springer.com/article/10.1007/s11440-021-01236-3 - mesh dependency of softening plasticity and nonlocal regularization (search snippet).
88. https://blog.vibrationdata.com/wp-content/uploads/2026/02/ModalMass_revK.pdf - effective modal mass; 80-90% cumulative rule (search snippet).
89. https://standards.globalspec.com/standards/detail?docId=14214269 - ASME V&V 10-2019 listing (40 pages, active).
90. https://nafems.org/publications/code-verification/optistruct-code-verification - NAFEMS code verification listing of P18.LE10/LE11 (search snippet).

Unverified items flagged in text: Code_Aster GPL version (v3 per secondary sources), deal.II Apache dual license, Kratos BSD-4 (license file not fetched), official Windows status of Code_Aster/salome_meca, Fusion transient thermal absence (forum only), MacNeal-Harder hemispherical shell and thick-walled cylinder reference values, current CalculiX explicit contact/material scope, and the year of some GitHub release dates (inferred from ordering).
