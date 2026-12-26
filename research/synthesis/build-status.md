# Engine build status (2026-12-23)

Detail is in `scratch/coord/ledger.md`; every engine has a `REPORT.md` in its `scratch/` folder. Numbers were measured on
machine A by the builders unless marked otherwise. Nothing is committed to git yet (deferred by the owner).

## Where it stands

- Every engine is built. **All eight study types run from a STEP file to a graded picture through MCP**, on the
  engine service (table below). These were small parts on a quick mesh; one larger part has gone through three study types (second table).
- Contact works in the explicit engine: rigid walls and floors, body to body, a body with itself, and friction. Peak
  forces are within 0.2 % on bars, and within about 5 % of the Hertz solution for a ball; a ball dropped at default settings
  comes back to within 0.05 % of its height. The stress right at a contact is the
  exception: with the default contact method it does not settle (3, 7 and 17 % too low on finer and finer meshes), and every
  such result says so. A second method, `explicit_contact_scheme` = "points", is within 1.4 % on all three meshes
  (0.9 % below, 1.3 % above, 0.7 % below; the verification case `impact_hertz_sphere_points` holds it).
- New study inputs are in: moment loads, supports on edges, linear or stored temperature fields, mesh size at a point,
  view factor for radiation, solver controls, start velocity, rigid walls and general contact. Each engine uses an input
  or refuses it by name; none ignores one silently (table in `scratch/contract_growth/FIELDS.md`).
- Full test suite on 2026-12-23: 7,010 tests, one failure, which was in the test itself and is fixed; the explicit engine's
  own 253 tests ran separately: 252 pass, one is skipped. 
- Accuracy run on 2026-12-23, 32 known problems with 142 numbers, each on up to three meshes (52 minutes; reports in
  `verify/reports/2026-12-23/`). On the finest mesh solved, **140 of 142 numbers are inside their limit on at least one
  engine**. The table counts each engine alone.

| Engine | Inside the limit | Missed | Not run |
|---|---|---|---|
| Ours, 82 numbers of the 23 general problems | 79 | 1 | 2 |
| CalculiX, the same 82 numbers | 75 | 3 | 4 |
| Ours, 60 numbers of the 9 impact problems | 59 | 1 | 0 |

- The misses. NAFEMS FV52, fourth frequency: 8.8 % low against a limit of 8 %, the same in both engines; the benchmark holds
  the plate along a line, and a solid gives way there. Impact of a ball, stress at the contact: 17 % low on the finest mesh with the
  default contact method (0.7 % with "points", run apart). CalculiX patch test, two numbers: one unit in the last digit CalculiX prints.
- Not run. Static contact is not in our own nonlinear solver, so the ball pressed on a flat goes to CalculiX, which passes on
  two meshes and did not finish the finest in 35 minutes. CalculiX does not take the moment on a large-deflection beam.

| Study type | Headline number | Found | Reference | Difference |
|---|---|---|---|---|
| Static stress | tip deflection, mm | 0.19028 | 0.19196, Timoshenko beam | -0.88 % |
| Modal | first frequency, Hz | 833.78 | 835.52, Euler-Bernoulli | -0.21 % |
| Buckling | critical load, kN | 6.9150 | 6.9087, Euler | +0.09 % |
| Thermal | temperature inside a tube wall, C | 61.1662 | 61.1659, log law | +0.001 % |
| Thermal stress | hoop stress at the bore, MPa | -176.258 | -176.252, long tube | +0.003 % |
| Nonlinear static | stretch 20 % past yield, mm | 2.52381 | 2.52381, bilinear law | below 0.001 % |
| Electronics cooling | highest temperature, C | 49.2707 | 49.2707, CalculiX with the same film values | below 0.001 % |
| Dynamic event | largest stretch, micrometres | 93.21 | 95.24, wave in a bar | -2.13 % (1.30 % on a finer mesh) |

The cooling row proves the heat conduction only, not the film values. Import to picture took 14 to 26 s.

A larger part went the same way on the GPU: a steel bracket with two holes and a fillet, 273,360 nodes (820,080 unknowns).
Import took 3.6 s, the mesh about 5 s and the picture 0.5 s. The run itself, grading included:

| Study | Run | Change from a mesh of 43,855 nodes |
|---|---|---|
| Static | 17.2 s | largest movement +0.06 % |
| Modal, 6 modes | 23.2 s | first frequency -0.09 % |
| Steady heat | 13.5 s | highest temperature +0.003 % |

## What exists

About 108,000 lines of engine code and 82,000 lines of tests. Tests are counts from the full run of 2026-12-23.

| Area | What it does | Tests |
|---|---|---|
| Contracts (`fea/core`) | Study, mesh, geometry, results, units, materials, workspace | 510 |
| Geometry | STEP import, check before simulation, repair proposals, face rules, inspection | 361 |
| Meshing | Gmsh ten-node elements with a certified quality check; fTetWild as fallback in its own process; wall thickness maps | 279 |
| Element maths | Stiffness, mass, geometric stiffness, loads, supports, stress recovery, error estimate, GPU assembly | 701 |
| Linear solvers | cuDSS (GPU), CHOLMOD, MUMPS, SuperLU, iterative solvers; modes and buckling | 442 |
| Nonlinear | Plasticity and large deformation, six material models on the GPU, following a part past its limit load | 230 |
| Explicit dynamics | GPU time stepping for events, with contact and friction | 253 |
| Electronics cooling | Films from correlations, with exposure, gaps and radiation; heat conduction solved in the part | 157 |
| CalculiX route | Every study type but cooling films, on the same mesh, as the second opinion | 485 |
| Studies | Pre-run check, assumptions list, runners, confidence card, evidence | 893 |
| Results and pictures | Store, tables (Parquet and SQL), queries, summary; field, mode, mesh and set-up pictures | 273 |
| Engine and interfaces | Durable jobs in worker processes, GPU routing; MCP server, HTTP API and command line from one registry of 61 commands | 902 |
| Commands | geometry, mesh, materials, study, set-up, results, render, verify, system | 375 |
| Verification | 32 cases with 142 numbers from closed forms or published benchmarks | 1,404 |

## Measured so far

- Gmsh: 500,000 nodes in 5 s; through the engine service a quick mesh takes about 2 s and an accurate
  850,000-node thin-walled part about 11 s.
- cuDSS is 4.6 to 24 times faster than MUMPS on 16 threads between 97,000 and 670,000 unknowns. A solid of
  670,000 unknowns takes 7 s in mixed precision against 168 s for MUMPS; 1.46 million unknowns take 20 s and
  22 GiB of GPU memory.
- Mixed precision beats native double on solids (5 times at 670,000 unknowns, half the memory) but gains nothing
  on plates and loses on a thin tube. cuDSS's emulated double is the better all-round choice: direct-solve
  accuracy with a factorisation 3 to 6 times faster than native double on large models.
- A single-precision factor stops working at a condition number near 1e11 (a 1 mm steel plate 200 mm long);
  the solver detects it and moves to double on the GPU with a note.
- First GPU solve in a process 1.9 s, later ones 0.34 s; 22 s with empty disk caches. A warm-up call exists.
- Modes and buckling: cuDSS in double precision is 4 to 7 times faster than MUMPS.
- Electronics cooling: a published heat sink case comes out at 0.4423 K/W against 0.433 (2.1 % high); 134,799
  nodes take 10 s on the GPU.
- In-house plasticity (`j2_small`) matches CalculiX to 1e-7; the large-strain model is 0.2 to 0.4 % from CalculiX.
- Explicit dynamics: 190 to 345 million element-steps per second in float32. One millisecond of a steel part
  meshed at 2 mm takes 5.5 s at 105,000 elements and 45 to 49 s at 1,000,000 elements.
- Contact in events, share of a step at 1,000,000 elements, search included: 2 % for a pair and 5.5 % for general contact with
  the default method; about 12 and 20 % with "points".
- Modes and buckling, all solves with a finished factor, on the card: 6.0 s instead of 13.9 s at 888,822 unknowns.
- Pictures at 535,000 nodes: 1.96 s for the first, 0.47 s after that.
- Command line start-up: 0.8 s for a simple command, 0.7 s for help.

- In-house runner, whole run of a static study on a plate of 299,943 nodes (899,829 unknowns): 22.8 s on the GPU
  (assembly 2.2 s, solve 6.1 s, stress recovery 5.9 s, confidence card 6.4 s; 9.6 GB of GPU memory) against
  76.6 s on the CPU lane, results equal to 6e-11. Since then the card fell to 2.3 s and stress recovery and the error
  estimate run about twice as fast (measured on their own; the whole run has not been timed again).
- Modes and buckling on the GPU use emulated double by default now: 299,943 nodes take 40 to 43 s for modes against
  53 to 62 s in native double and 159 s on the CPU, equal to 3.5e-11.
- Deleting a mesh or a geometry is refused while a queued or running job needs it.
- In-house against CalculiX on the same mesh: static displacement 3.0e-11, nodal stress 8.3e-6, modal
  frequencies 1.7e-11, buckling factors 2.7e-9, temperature 8.6e-14 (the result files carry 5 to 8 digits).

- In-house nonlinear, plastic run of 86,490 unknowns with 32 Newton iterations: 23.7 s with the linear solves on
  the GPU (emulated double, analysis reused between iterations) against 367 s on the CPU, same answer to 15
  digits. Limit pressure of the elastic-plastic thick cylinder: 1.00014 of the closed form on 240 elements.

## How far to trust the error band on a result

Each result carries a confidence card with an error band. How often the band held the true error, on problems with a
known answer:

| What the band rests on | Bands given | Held | |
|---|---|---|---|
| three or more meshes | 45 | 45 | |
| two meshes | 74 | 72 | can miss |
| one mesh, displacement | 30 | 30 | |
| one mesh, stress | 66 | 56 | can miss; the peak von Mises held 12 of 12 |
| one mesh, lowest frequency | 48 | 48 | no band for 40 more: too coarse to say |
| one mesh, lowest buckling factor | 22 | 22 | no band for 34 more |
| one mesh, highest steady temperature | 80 | 80 | |

The one-mesh rows count each mesh twice, once per integration rule. There is no one-mesh band for higher modes,
transient temperatures, large deformation or dynamic events; the card says so.

## Faults the reviews and fixes found (worth knowing)

- CalculiX reads at most 20 characters per number: a load of -123.45 N written with too many digits acted as
  -1.23 N with no error. The deck writer now refuses such a number.
- A plate with one drilled hole failed to import when the STEP file had no surface-coordinate curves, as many CAD
  systems write them. Fixed; of 96 test files, 81 were wrong or invalid before and 14 after (9 of those within
  8.1e-5 in volume, 5 stopped by the gate).
- The mesh quality check certified folded elements as valid for parts far from the origin. Fixed on CPU and GPU.
- The engine token could be sent to another address or to a proxy, and a folder swap could serve a file from
  outside the workspace. Both fixed, with live-server tests.
- A stress component that was NaN made the principal stresses zero. Fixed.
- The first model for cooling gaps ranked mounting positions the wrong way round. Fixed, and tests hold the ranking.
- A temperature difference written "50 degreeC" was read as 323.15 K, so thermal strain came out 6.46 times too
  large ("degC" and bare numbers were right). A modal frequency bound in rpm was read 6.28 times too high. Fixed.
- The check that a model is held against rigid motion missed a free translation behind two near-parallel
  supports, and parts that hang on a point or an edge (77 of 400 random assemblies were judged wrong). Fixed.
- The stress error estimator was 92 to 99 % wrong when given stress at 14 or more points per element, and
  reported 0 % error for a stress containing NaN. Fixed.
- The solver front door accepted wrong answers for extremely scaled systems, and MUMPS silently dropped an
  out-of-range matrix entry. Both now refused. CHOLMOD on a non-definite system ran on one thread: 86,000
  unknowns went from about 135 s to about 4.3 s.
- Several closed-form references were wrong outside the ranges the checks use (plane-stress elastic-plastic
  cylinder, shear-soft beam frequencies, Hertz shear at low Poisson ratio, fin with its own tip film). Fixed;
  the verification targets did not change.
- Shared integration rules and library materials could be changed in place by one caller for all later ones
  (one case turned 1,308 kg into 7,850 kg). Both are read-only now.
- Stiffness, mass and stress numbers are bit-identical before and after the element and recovery fixes.

## Decisions waiting for the owner

Accuracy and physics
- Integration rule on curved meshes ("standard", "full", "calculix") as part of the accuracy dial.
- Bonded contact: CalculiX `*TIE` on non-matching meshes gives interface stress 83 to 109 MPa where 100 MPa is
  exact; tied contact is exact. Which is the default.
- In-house nonlinear picks the large-strain plasticity model by default; it runs the linear solves on the GPU.
- GPU solver precision: modes and buckling use emulated double, everything else mixed. The builder recommends
  emulated double for thin-walled parts as well.
- GPU solves repeat to rounding only (1e-9 on thin-walled parts). A bit-identical mode exists but makes each
  solve 4 to 5 times slower. Which is the default.
- A relative residual of 1e-10 cannot be reached on thin-walled parts by any double-precision solver, so a solve
  is accepted on the componentwise backward error instead, and says so.
- Result files store float32 by default.
- A run that stops early (limit load, energy check) ends as a failed job that names its stored partial result, graded
  FAIL, so nobody quotes a number for a load the part never carried. Keep, or show it as finished with a warning.
- A stress peak where a shear load stops inside a flat face grows with every refinement; the card warns. Warning or
  failure.
- One-mesh bands for frequency and buckling need two elements across the thinnest wall, so thin parts often get none.
- Verification, which mesh a case is judged on: the bar on a wall misses only on the coarse mesh (-5.5 % against 5 %).
- NAFEMS FV52, fourth frequency: 8.8 % low in both engines, which agree to 6e-10. The benchmark holds a line of the plate and
  a solid gives way there. Choose another support or accept the miss as stated.
- The patch test in CalculiX has one node at 0.99999 of the exact stress. Give CalculiX a band there, or keep the miss.
- Should a nonlinear run warn when the GPU solver had to perturb a pivot. It is counted now, not shown.
- Should a damped sliding case with high friction be added.
- Electronics cooling is correlation-based. Fan speed must be the speed between the fins. Flat or closed gaps get
  2/3 of the channel value, plus or minus 50 % (a judgement). A CFD route needs installs (see approvals).

Contact in events
- Contact stiffness (`penalty` 0.05): a flat contact gives like an extra layer of material 0.8 to 0.9 element edges
  thick. 0.2 sinks in a third as deep but scatters 4 to 5 times the energy.
- Parts that overlap at the start stop the run, with place and depth. Nodes pushed deeper than half an element are let
  go and counted. Friction is zero unless given.
- Contact method: "nodes" (default) for force, bounce and sliding, "points" for the stress at a contact. Whether "points" should
  become the default once its friction and border faults are solved.

Geometry and mesh
- The gate cannot tell a valid but different solid. Recommended: healing that changes volume by more than about
  1 % always waits for an OK, even inside tolerance. Not done yet.
- Accepting repairs is flagged so a client asks the owner before it runs.
- fTetWild: results differ from run to run; about 1 crash in 1,200 runs (contained; retry once recommended); no
  default timeout or memory limit. Its warnings block a solve unless accepted.
- Mesher fidelity table: quick is diagonal/25, accurate is diagonal/60 with 3 elements through a wall (about 850,000
  nodes on thin parts). At quick the recipe uses 1 element through a wall while the thickness module suggests 2.
- All geometry tests use OpenCascade-written files. Real CAD exports have not been tried.

Engine and interfaces
- If the configured GPU is missing, work falls back to card 0 (the display card on machine A) with a warning.
- `fea doctor` exits 0 even when a check fails.
- HTTP: port 47815, no TLS, 32 MiB body limit, one engine per state folder.
- Picture limits: 60 s in the queue, 120 s per picture, 300 s per export.
- Engine jobs: an exclusive job waits its turn in the queue; no memory cap per job by default, so one job can take
  the machine's memory; idle solver processes are closed after 300 s; GPU warm-up is built but off (it did not make
  a job faster).
- MCP has not been tried with a live Claude Code session yet.
- A bare number is SI, so an ambient temperature of 25 means 25 K; the pre-run check warns. Keep, or require a
  unit on absolute temperatures.
- Looser import limits are approved by a flag the assistant sets; the stricter choice is a separate command the
  client must confirm, as healing acceptance has.
- SuperLU is refused as a fallback above 100,000 unknowns; nodes used by no element are held with a warning.

## Approvals held (nothing was installed without one)

NVIDIA driver update, Visual Studio Build Tools, CUDA toolkit, Rust and Tauri, power plan, Dev Drive, GitHub CLI and
a git remote, ParaView, OpenFOAM, Microsoft MPI.

## Known gaps

- The UI and the desktop shell are not part of this build (to be discussed).
- Contact covers rigid floors and walls, body to body, a body with itself, and friction. Shells, erosion and bonded
  pairs are not part of it.
- Contact gaps, both named on the result with the place: where two edges cross, nothing is felt until a corner node
  arrives; stacked parts with the same footprint need a named contact pair, as general contact does not carry their flush
  edges.
- An elastic block sliding from rest at friction 0.5 goes about 15 % too far against a rigid one. About 11 points are real
  vibration of the block and about 4 come from the method; up to friction 0.3 the comparison is fair.
- CalculiX runs of impacts with contact are slow (minutes on a coarse mesh) and refuse rigid walls.
- Contact method "points" is not ready to be the default. Near the angle at which a part starts to slip it is less
  reliable than the default: an undamped block slips at 0.95 times that angle, where the default holds it, and at 1.05
  times it slides 1.7 times as fast as a rigid block (1.5 times with the default; the result warns). The earlier figure,
  "3.4 times at 1.05 times that angle" for a damped block, is that of a block with too little damping, and a test holds
  it: with 2.6 % of critical damping at the 60 kHz of the block's vibration, where "points" needs 5.8 % and the default
  3.8 %, it slides 3.34 times as fast as a rigid block (1.09 times with the default); with 6.6 % both methods are within
  0.5 % of the rigid block. The Taylor bar
  shortens 1.28 % less than the run with its end held on the test's mesh, against a limit of 1 %; on a mesh half again
  as fine it is 0.6 %. Tests hold these numbers (`tests/explicit/test_impact_friction.py`, `test_impact_wall.py`).
  Its stress is checked against Hertz's theory for a ball on a wall and, since 2026-12-25, between two balls of different
  size and material (`tests/explicit/test_contact_two_bodies.py`; contact radius 0.07 and 0.05 of the two radii). At the
  first point of contact "points" is within 3 % of the theory in both balls with two element edges across the contact
  radius and within 2 % with three (6 % off with one and a half); the default is 10 to 16 % too high in the softer ball
  on every mesh. Two misses of "points" there do not go away with the mesh, cause not found: the stress sideways is 5 %
  below the theory in the softer ball and 4 to 6 % above in the stiffer one, and the two balls read 1.8 % apart where
  they have one pressure. Force, contact time and approach are the same with both methods to half a per cent once two
  edges span the contact radius, and 1 to 3 % off the theory, more for a larger contact. What one ball gets the other
  loses, and the energy balance closes to 1e-7.
- A moment load keeps its direction in space as the part turns. There is no rigid coupling and no torque that turns with
  the part. CalculiX refuses a moment with large deformation; the in-house engine takes it.
- Dynamic events take no temperature field. CalculiX takes no rigid walls or general contact.
- CalculiX radiation with a small view factor (0.1) can stop with an error; the in-house solver runs it.
- The HawkScan security scan the session asks for could not run: its tool and key are not set up here.
