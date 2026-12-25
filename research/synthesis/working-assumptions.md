# Working assumptions

Status: 2026-12-23; what the app says was held against the code again on 2026-12-25. This follows the owner's decision of that day (by voice, recorded in [owner-decisions.md](owner-decisions.md)): no parameter is defined up front. Every adjustable value has a working value, the owner uses the app, and values are tuned from what use shows.

## How to read this

- The app has 148 adjustable values. Each one below has the value it works with today. None needs a decision now.
- To change one, say it to Claude in plain words (each row gives an example), or set the field the row names. After that, the result lists the value as yours and no longer as a default.
- Every result says what it assumed: ask for its confidence card, or read the assumptions in the answer of a run. A setting that a run cannot use is refused or named as not used.
- 92 of the values show themselves when you try the app: a wrong value gives a warning, a refusal or a result that looks wrong. 56 do not; the cases that matter are in part 2, which is the part to read.
- 52 values have no measurement behind them. They are marked "a guess". The others name the test or timing they rest on.
- The working value is today's value in every row. Two rules were added on 2026-12-23: a CAD repair that changes the volume by more than 1 % waits for the owner's OK, and real CAD exports should be tried before the import limits are trusted.

## 1. The values most likely to be changed first

| What | Working value | How to change it |
|---|---|---|
| Accuracy level: quick, accurate or custom | accurate | Say "make a quick mesh" or "mesh it with 2 mm elements". Field: mesh.generate fidelity="quick" (tried). Then run the study on that mesh; the level written in a study only counts through its mesh. |
| Element size when none is given | accurate: part diagonal / 60, a thin wall may bring it down to diagonal / 300. quick: / 25, down to / 100 | Say "use 2 mm elements, 0.5 mm on the fillet faces". Field: mesh.generate size="2 mm", refinements=[{"faces": ..., "size": "0.5 mm"}] (20, 8 and 3 mm tried). |
| Elements through the thinnest wall | accurate 3, quick 1 (as a target for the size, not a promise) | Say "4 elements through the 4 mm wall". Field: mesh.generate elements_through_thickness=4, wall_thickness="4 mm" (tried: asked 4, reached 3, and the answer says so). |
| Elements around a hole or fillet, and the smallest element there | accurate 16 per full circle, smallest 0.1 x size; quick 8, smallest 0.25 x size | Say "32 elements around the holes". Field: mesh.generate elements_per_circle=32, min_size="0.1 mm". |
| Bodies that touch are glued | on: they share mesh nodes and cannot slide or open | Say "the two parts are not glued, let them slide". Field: mesh.generate conformal_interfaces=false (tried), then contacts in a nonlinear or event study. |
| Which solver runs a study | auto: the built-in one where it can, otherwise CalculiX; CalculiX build: multisolver | Say "run the same study with CalculiX". Field: solver={"backend": "ccx"} (tried), ccx_build="conda". |
| Temperature without thermal stress, and start temperature of a warm-up | 20 degC (293.15 K) for both | Say "the part is stress-free at 150 degC". Field: reference_temperature="150 degC", thermal_options={"initial_temperature": "60 degC"} (tried). |
| How many frequencies and buckling loads are found | 6 frequencies, 3 buckling factors, no frequency range | Say "find the first 10 frequencies up to 20 kHz". Field: modal={"n_modes": 10, "max_frequency": "20 kHz"}, buckling={"n_modes": 2} (tried). |
| Load steps of a nonlinear run | first 0.1 of the load, smallest 1e-6, largest 1.0, at most 500 steps | Say "apply the load in at least 20 steps". Field: nonlinear={"max_increment": 0.05, "initial_increment": 0.05} (tried). |
| Which solver runs an event | implicit (CalculiX) | Say "it is an impact, use the explicit solver". Field: transient={"scheme": "explicit"} (tried). |
| Speed of bodies at the start of an event | none: bodies start at rest | Say "it hits the floor at 3 m/s". Field: initial_velocity=[{"velocity": [0, 0, "-3 m/s"]}], also with study.update now. |
| Friction between parts and on walls | 0 (no friction) | Say "friction 0.15 everywhere". Field: contacts[...].friction with kind "frictional", rigid_walls[...].friction (0.3 tried), general_contact={"friction": 0.15}; study.update takes all three now. |
| How often stress and displacement of an event are stored | duration / 20 (21 times with the start); at most 8 GB for an explicit event | Say "store it every 2 µs". Field: transient={"output_interval": "2 us"} (tried). |
| Air speed | none: still air | Say "a fan blows 2 m/s along X between the fins". Field: environment={"velocity": ["2 m/s", 0, 0]} (tried). |
| Air temperature, air pressure and surroundings | 20 degC, 101,325 Pa, surroundings as warm as the air | Say "40 degC air at 2,000 m height". Field: environment={"air_temperature": "40 degC", "pressure": "80 kPa", "surroundings_temperature": "30 degC"} (tried). |
| Heat radiated from the surface | none: radiation is left out | Say "it is anodised" (about 0.85; paint and plastic 0.9, bare polished metal 0.05 to 0.1). Field: environment={"emissivity": 0.85} (tried). |
| Direction of gravity | -Z of the CAD model, 9.80665 m/s² | Say "it is mounted with Y up". Field: environment={"gravity": [0, -9.80665, 0]} (tried); as a load: {"kind": "gravity", "acceleration": [0, -9.80665, 0]}. |
| CAD repair on import: report only, or apply; how far a repair may move the surface | report only; without your OK a repair may move the surface by 1 µm at most; sewing of gaps off (10 µm when on) | Say "import it and apply the safe repairs". Field: geometry.import heal="apply" (never \| report \| apply), sew=true, sew_tolerance="0.02 mm" (tried). The 1 µm: code only. |

## 2. What trying will not show

A wrong value here gives a result that looks normal. For each: what goes wrong, what the app says about it today, and what to do.

### Mesh and joints

- **Mesh settings written inside a study (size, level) are not used by a run; the stored mesh decides.**
  - The app says: study.check and the answer of study.run say so, and since 2026-12-25 the stored result too: a row on the card, repeated by results.info and results.summary.
  - What to do: Ask for a new mesh (mesh.generate) and run on it; look at the mesh named on the card.
- **With your own coarse element size the card still judges by the accurate targets.**
  - The app says: Card: "Run on the 10 mm mesh", without the word accurate. The error bands are held against the accurate targets all the same.
  - What to do: Read the error band and the element size, not only the colour of the card.
- **A small hole or fillet with 8 (quick) or 16 elements per circle: the stress peak reads low and looks normal.**
  - The app says: A row with the elements per circle, and the mesh error at the peak when the estimate runs.
  - What to do: For the value you use as strength: refine that face and run a second mesh.
- **A thin rib on a thick block gets too few elements, because the wall is estimated as an average.**
  - The app says: The mesh answer says that the wall was estimated; the check before the run and the card count the finished layers and warn below 2.
  - What to do: Let mesh.thickness measure the walls first and pass on the thinnest one.
- **Touching bodies are glued: a bolted or loose joint comes out too stiff.**
  - The app says: A note among the checks (touching_bodies) and a row on the card, both after the run.
  - What to do: For each joint decide: glued, sliding or open. If not glued, mesh with conformal_interfaces=false and name contacts.
- **Bodies drawn with a small gap are not joined at all.**
  - The app says: The mesh answer warns that the bodies are not all connected; a loose body then stops a static run.
  - What to do: Close the gap in the CAD or name a contact.

### CAD import

- **A damaged STEP file can still form a valid but different solid.**
  - The app says: The check passes. Every import answer has a line with size, volume and mass to compare (compare_with_cad); a repair that changes the volume by more than 1 % waits for your OK.
  - What to do: Compare volume and mass with the CAD system once per file.
- **The file states a wrong unit, or none: every length is off by 25.4 or 1000.**
  - The app says: No unit: a warning that mm were assumed. Wrong unit: the size line of the import, and since 2026-12-25 a row on every card with the outside size in the unit of the file, to compare with the real part. The app cannot tell that a unit is wrong unless the part is below 1 mm or above 50 m.
  - What to do: Look at the size in the first answer or on the card. The unit cannot be corrected in the app: export the file again.
- **A check for self-crossing or overlapping bodies that ran out of time counts as a warning.**
  - The app says: The warning names the check that did not finish, and may_simulate stays true.
  - What to do: For parts with thousands of faces use limits unchecked="fail" or a longer time limit.

### Temperatures

- **A bare number is kelvin: 260 or 300 meant as degrees Celsius is solved as -13 or 27 degC.**
  - The app says: 25 stops the run, 200 warns, above 253.15 K one note lists the temperatures as they were read, in K and degC; no warning.
  - What to do: Always write the unit, for example "300 degC", and read the temperatures on the card.
- **The part is taken as free of stress at 20 degC, also when it was soldered, cast, cured or shrink-fitted.**
  - The app says: A line with the value, marked as the default. With two or more materials also a note that parts joined hot are free of stress near that temperature; with one material no such note.
  - What to do: Give reference_temperature. In steel each degree is worth 2.5 MPa held in one direction and 6.3 MPa held in all.
- **Heat passes between touching parts without resistance: a chip under a heat sink comes out too cool.**
  - The app says: A row on the card: touching bodies conduct heat perfectly.
  - What to do: Draw the paste or glue as a thin body, or add the resistance by hand.
- **A warm-up without a given step takes 100 equal steps; a fast start is blurred.**
  - The app says: The card gives the number of steps and how long each one is.
  - What to do: Give transient.initial_increment for anything faster than about a tenth of the duration, and halve it once to compare.

### Past yield and large motion

- **Pressure turns with the surface in a nonlinear study although the real load keeps its direction.**
  - The app says: A row on the card.
  - What to do: For weights and cables use a force, or pressure = dead.
- **Small-strain plasticity (j2_small, or large deformation switched off) at large strain.**
  - The app says: A warning on the card above 5 % plastic strain (small_strain_range). Nothing before the run.
  - What to do: Leave large deformation on. If it is off, look at the plastic strain and repeat the run with it on above a few percent.
- **A linear result above yield at a local peak is only a number, the part would really yield there.**
  - The app says: The headline gives the safety factor (below 1). The hint before the run comes only when the part looks like an overloaded beam. The card warns (stress_above_yield) and says how much of the part is past yield.
  - What to do: Read the safety factor every time; below 1 run a nonlinear study.

### Solver

- **Buckling with the load turned around may come at a lower load.**
  - The app says: The card says that the reversed load was not looked at and names the option.
  - What to do: If the load can change its sign: solver.extra buckling_negative_modes=1.
- **Nearly incompressible material (rubber, Poisson ratio 0.499 and above): stress can be far off on medium meshes, worst with integration = full.**
  - The app says: A warning before the run above 0.495 (material_plausible: elements can lock and come out too stiff); nothing on the size of the error.
  - What to do: Keep integration = standard, compare two meshes, and do not use the stress near bores without a check.
- **A solid plate held only along its bottom edges is softer than theory (up to 10 % in the fourth frequency).**
  - The app says: A row on the card when every support is on an edge, with the benchmark's numbers.
  - What to do: Hold the side faces, or accept that supports on edges are soft.

### Error bands

- **The stress band from one mesh is too narrow in some cases: 10 of 66.**
  - The app says: The band is called an estimate rather than a bound.
  - What to do: For a value that matters run a second, finer mesh; the card then uses both.

### CalculiX

- **Stress at a tied joint: 83 to 109 MPa where 100 is right.**
  - The app says: The card says that the nodes of one side follow the other side exactly; nothing about the stress there.
  - What to do: For stress at the joint use ccx_contact_bonded_method = tied_contact.
- **Contact that is too soft lets faces sink in and adds a little motion.**
  - The app says: The card gives the stiffness in Pa/m and says how to get the overlap from it.
  - What to do: Divide the contact pressure by that stiffness; if it matters, raise the factor.
- **An implicit event takes 100 time steps; faster vibration is smoothed away.**
  - The app says: The card says 1/100 of the duration (the default). There is no error band for time steps.
  - What to do: Repeat once with half the initial_increment and compare.

### Drops and impacts

- **The highest stress of an event is the highest of the stored times, 21 by default.**
  - The app says: The card says so and gives both numbers of steps.
  - What to do: For impacts set transient.output_interval about 10 times shorter than the hit.
- **Stress right at a contact is 3 to 17 % too low with the default method and gets worse with a finer mesh.**
  - The app says: A row on the card with these numbers and the name of the other method.
  - What to do: For contact stress run explicit_contact_scheme = points without friction.
- **Walls and contact between everything have no friction unless you give it.**
  - The app says: A row on the card for each. No warning before the run.
  - What to do: Give a coefficient, 0.1 to 0.3 for metals.
- **Slow sliding at high friction goes too far: 1.6 % at 0.3, 15 % at 0.5.**
  - The app says: From 0.3 on a row on the card says so with these sizes.
  - What to do: Do not trust the distance of slow sliding above 0.3.
- **Each contact gives a little: about 0.8 to 0.9 of an element layer per joint.**
  - The app says: The depth is stated; a warning comes only above 10 % of the smallest element.
  - What to do: For stacks of pressed parts use small elements at the joints or a stiffer contact (0.1).
- **The rebound of one loose part is not a firm number after many hits.**
  - The app says: A row on the card when loose parts can touch. In a test, starts about a micrometre apart agreed within 1 % for ten hits (a hit is one touch of a wall) and had nothing in common a few hits later. The energy rows pass.
  - What to do: Do not read one single bounce after many hits. A smaller time step does not cure the scatter.
- **Sharp edges can cut through each other between two stored times.**
  - The app says: The check says that it did not look between the stored times.
  - What to do: Shorten output_interval for edge-on-edge hits, and use small elements there.
- **Peaks of sharp stress waves depend on the shock smoothing (18.5 % overshoot with it, 29 % without).**
  - The app says: A row with the two values. Changed values are named as given.
  - What to do: Do not use the peak of a sharp wave as a strength value.
- **Without damping parts ring on longer than in reality.**
  - The app says: Two rows: damping is 0 (the default).
  - What to do: Use the first peak; for later times give a damping.
- **Explicit events compute forces in single precision.**
  - The app says: A row on the card. precision = emulated changes nothing there.
  - What to do: For very long events repeat once with precision = double.

### Cooling

- **Down is -Z of the CAD model. A part drawn another way up gets the wrong tops, sides and fins.**
  - The app says: A row on the card.
  - What to do: Give environment.gravity for the way the part is mounted.
- **The speed in front of the heat sink is entered as the speed between the fins: the part looks too cool.**
  - The app says: The card says that the air moves between the fins at the full speed and that no air bypasses them.
  - What to do: Enter the speed between the fins; if unknown, try half of it.
- **Pin fins, round fins and tilted fins count as open faces: too much cooling.**
  - The app says: A row on the card: any gap that is not between flat faces square to the CAD axes is cooled as if in the open, which is too much. Also the number of faces that were taken as channels.
  - What to do: Compare that number with your fins; otherwise give your own convection value.
- **A closed box, warm neighbours or a board below the part are not known to the app.**
  - The app says: A row: each face is treated as if alone in open air.
  - What to do: Give the air temperature inside the box, and cooled faces only where air really passes.
- **Air is 20 degC and at sea level unless you say otherwise.**
  - The app says: A row with both values.
  - What to do: Give the warmest air the part will see.
- **A face that looks at a hot neighbour radiates too much (view factor 1).**
  - The app says: The card names the emissivity and the surroundings, and says that parts do not radiate to each other.
  - What to do: Give such faces their own radiation condition with view_factor.
- **The error shares of the cooling formulas are mostly judgement; the temperature band can be too narrow.**
  - The app says: The band is shown, and a row says to expect the film values 10 to 35 % off, about 50 % where the flow strikes a face; not that these shares are judgement in most formulas.
  - What to do: Measure one part and compare before you rate a product by it.

### Pictures

- **A colour range that ends below the peak, or two pictures with their own ranges, hide the worse design.**
  - The app says: The answer gives the real range, says that the colour scale is fixed, and names a range for both runs.
  - What to do: Read the largest value under the picture, not the colour.

### Engine

- **Constants changed in the code act only after a restart of the engine, and stored meshes keep their old verdict.**
  - The app says: Since 2026-12-25 a warning on every result that was computed after a file of the program changed (program_files_changed). mesh.info and mesh.generate name the quality limits that changed since a stored mesh was judged; a study run judges its elements again. Nothing when the limits of the comparison with the CAD volume and areas changed.
  - What to do: Restart the engine after an edit; mesh again with reuse=false.

## 3. Closed since the first trials

These were silent when agents first tried the app as new users. Each is now used, refused or said:

- solver.extra lost on a second update: keys are merged now, null removes one (tried)
- a misspelt nl_, film_, explicit_ or ccx_ key: refused with a suggestion; other unknown keys warn (tried)
- error_estimate=false without effect: the card now says it is switched off (tried)
- a loose solver tolerance passing the card: it fails now (tried)
- keys of the wrong solver ignored: named as not used (tried)
- ccx_dynamic_max_increment below the first step ignored: refused now (tried)
- radiation counted twice: refused (tried)
- radiation of your own reported as left out: right now (tried)
- bare 200: warns now (tried)
- elements asked through a wall not reached: the measured count is stated (tried)
- FEA_GPU_DEVICE not moving the jobs: it does now, and settings says which card is used (tried)
- film_band called unknown: gone (tried)
- accurate modal card asking for a check that is never made: gone (tried)
- sizes above a tenth of the part ignored: used now (tried)
- closed by 2026-12-25 (read in the code and its tests, not tried again): unused mesh settings on the stored result, small-strain plasticity above 5 %, a linear result above yield, parts held by edges only, the bounce of a loose part, gaps between pins, the length of the time steps of a warm-up

## 4. All values

Each row: the working value, what it does, how to change it, when it would be wrong, whether a wrong value shows by trying, what stands behind it, and where it is set in the code.

### CAD import (10)

**CAD repair on import: report only, or apply; how far a repair may move the surface**: report only; without your OK a repair may move the surface by 1 µm at most; sewing of gaps off (10 µm when on)

- What it does: Decides whether a faulty CAD file is only reported or repaired, and which repairs wait for your OK (all of them together, by geometry.accept_healing).
- Change it: Say "import it and apply the safe repairs". Field: geometry.import heal="apply" (never | report | apply), sew=true, sew_tolerance="0.02 mm" (tried). The 1 µm: code only.
- Wrong if: The CAD system leaves gaps or steps wider than 1 µm that are harmless for you: then every import asks.
- Shows by trying: yes. Behind it: Damaged test files made for this project (scratch/fix_geometry/REPORT.md); no real CAD export has been tried.
- Set in: src/fea/commands/geometry.py: heal, sew, sew_tolerance; src/fea/geometry/heal.py: allowed_deviation (row `healing-mode-and-distance`)

**Largest volume change a repair may make without your OK**: 1 % of the volume of the part or of any of its bodies

- What it does: Holds back a repair that hardly moves the surface but changes how much material the part has.
- Change it: Say yes or no when the import asks (geometry.accept_healing). The 1 % itself: code only.
- Wrong if: Tiny or very thin parts, where an honest repair changes the volume by more than 1 %: you are asked once more than needed.
- Shows by trying: yes. Behind it: 12 damaged test files that used to pass with up to 5 times the volume (scratch/fix_geometry/REPORT.md); an open shell was tried and waits for the OK. The 1 % itself is a judgement.
- Set in: src/fea/geometry/heal.py: VOLUME_CHANGE_NEEDS_APPROVAL_REL (row `healing-volume-rule`)

**Who confirms a CAD repair**: you: the command is marked as destructive and needs owner_approved=true and the full list of repairs

- What it does: Keeps Claude from changing the shape of a part alone.
- Change it: Say "yes, accept these repairs" after Claude has shown them. Field: geometry.accept_healing owner_approved=true. The rule itself: code only.
- Wrong if: Claude sets the flag without asking you: the engine cannot tell the difference.
- Shows by trying: no. Behind it: none: a guess (the prompt of a live Claude session has not been tried)
- Set in: src/fea/commands/geometry.py: owner_approved, operations (row `repair-acceptance-confirmation`)

**Who confirms looser import limits**: owner_approved_limits = false; looser limits are refused without it

- What it does: Lets a part pass against looser limits only with your OK, and names them in every later answer.
- Change it: Say "accept the inch file". Field: geometry.import owner_approved_limits=true with limits (tried).
- Wrong if: Claude sets the flag unasked: only the words "PASSED, but only against limits looser than the default" show it.
- Shows by trying: no. Behind it: Tried with expected_unit=inch: refused without the flag, named afterwards.
- Set in: src/fea/commands/geometry.py: owner_approved_limits (row `looser-import-limits-approval`)

**Real CAD exports tried so far**: 0 files; every import limit below was tried only on files written by OpenCascade

- What it does: A gap in the evidence, not a setting: the first real exports show whether the limits refuse good parts.
- Change it: Say "import C:\\...\\part.step and tell me what the check says". No setting.
- Wrong if: Your CAD system writes looser tolerances, tiny faces or no unit.
- Shows by trying: yes. Behind it: none: a guess
- Set in: none (no setting) (row `real-cad-exports-untried`)

**Plausible part size**: import: 1 mm to 50 m across the diagonal, otherwise it fails; before a run: 1 mm to 10 m for the longest side, otherwise a warning

- What it does: Catches a STEP file read in the wrong unit.
- Change it: Say "allow parts up to 80 m". Field: geometry.import limits={"max_size": "80 m"} with owner_approved_limits=true; a narrower range needs no approval (50 mm tried: fails). Before a run: code only.
- Wrong if: Real parts below 1 mm or above 50 m; a wrong unit that still lands inside the range is not caught.
- Shows by trying: yes. Behind it: none: a guess (the range catches slips of 1000 and 25.4 on most parts)
- Set in: src/fea/geometry/gate.py: min_size_m, max_size_m; src/fea/studies/preflight.py: part_size_range (row `part-size-range`)

**Length unit of the CAD file**: mm expected; a file that names no unit is read as mm

- What it does: Warns when the unit in the file is not the expected one; a stated unit is always converted correctly.
- Change it: Say "this file is in inch". Field: geometry.import limits={"expected_unit": "inch"} with owner_approved_limits=true (tried). It does not change the size: the true unit of a file with a missing or wrong unit cannot be given, export it again.
- Wrong if: The file has no unit and is not in mm: every length is off by 25.4 or 1000, and so are stress and stiffness.
- Shows by trying: no. Behind it: Tried: a file without a unit warns, and every import answer has a line with size, volume and mass to hold against the CAD system.
- Set in: src/fea/geometry/gate.py: expected_unit_scale_to_m; src/fea/geometry/importer.py: ASSUMED_UNIT_SCALE_TO_M (row `file-length-unit`)

**Smallest edge, narrowest face and loosest CAD tolerance accepted**: fails: edge or face width below 1e-5 of the part size, tolerance above 1e-3; warns: below 1e-3, tolerance above 1e-5 or 1 µm

- What it does: Finds leftovers in the CAD that force tiny elements or make the mesher fail.
- Change it: Say "accept edges down to a millionth of the size". Field: geometry.import limits={"tiny_edge_rel": 1e-6} (also sliver_face_rel, tolerance_fail_rel) with owner_approved_limits=true. The warnings: code only.
- Wrong if: Real parts with very fine detail: too many warnings. A face that is narrow only in one place is not found, because the width is an average.
- Shows by trying: yes. Behind it: none: a guess (no real CAD export tried)
- Set in: src/fea/geometry/gate.py: tiny_edge_rel, small_edge_rel, sliver_face_rel, narrow_face_rel, tolerance_fail_rel, tolerance_warn_rel, tolerance_warn_abs_m (row `import-small-feature-limits`)

**Time limit of the self-crossing check and the overlap check**: 60 s each; a check that did not finish counts as a warning

- What it does: Keeps the import of a big part from hanging.
- Change it: Say "an unfinished check must fail the import". Field: geometry.import limits={"unchecked": "fail"} or {"self_intersection_time_limit": "5 min"} (tried; a shorter limit needs owner_approved_limits=true).
- Wrong if: Parts with thousands of faces: the check may not finish, and a self-crossing part goes on with a warning only.
- Shows by trying: no. Behind it: Timed: 0.04 s for 42 faces, 0.3 s for 150, about 3 s for 486; larger parts not measured.
- Set in: src/fea/geometry/gate.py: self_intersection_time_limit_s, overlap_time_limit_s, unchecked_severity (row `import-check-time-limits`)

**Other import limits**: face area off by 30 % fails; bodies that overlap by more than 1e-6 of the smaller volume fail; a body below 1e-12 of the size cubed is empty; loose faces fail; 120 s to start the check

- What it does: Stops CAD bodies that are broken, empty or lie inside each other.
- Change it: Field: geometry.import limits={"face_area_mismatch_rel": 0.5} with owner_approved_limits=true. The others: code only.
- Wrong if: An intended press fit drawn as an overlap: it is refused at import.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/geometry/gate.py: face_area_mismatch_rel, overlap_volume_rel, min_volume_rel, loose_faces_severity, worker_start_time_limit_s (row `other-import-limits`)

### Mesh (22)

**Accuracy level: quick, accurate or custom**: accurate

- What it does: Picks the element size, the elements through a wall and around a hole, and how strict the card is.
- Change it: Say "make a quick mesh" or "mesh it with 2 mm elements". Field: mesh.generate fidelity="quick" (tried). Then run the study on that mesh; the level written in a study only counts through its mesh.
- Wrong if: You only want a first look (accurate wastes time), or you gave your own coarse size: the card still judges the run as accurate.
- Shows by trying: yes. Behind it: Bracket: quick 6,778 nodes in 2.2 s, accurate 61,828 in 2.7 s. Thin box: 58,652 in 2.6 s, 849,034 in 10.9 s.
- Set in: src/fea/commands/mesh.py: fidelity; src/fea/core/study.py: fidelity; src/fea/mesh/recipes.py: FIDELITY_DEFAULTS (row `accuracy-dial`)

**Element size when none is given**: accurate: part diagonal / 60, a thin wall may bring it down to diagonal / 300. quick: / 25, down to / 100

- What it does: Sets how fine the mesh is over the whole part.
- Change it: Say "use 2 mm elements, 0.5 mm on the fillet faces". Field: mesh.generate size="2 mm", refinements=[{"faces": ..., "size": "0.5 mm"}] (20, 8 and 3 mm tried).
- Wrong if: Small details on a large part: a fillet may get too few elements and its stress reads low.
- Shows by trying: yes. Behind it: Meshing was timed with these sizes; the accuracy cases used sizes of their own, so nothing measured stands behind the numbers for a general part.
- Set in: src/fea/mesh/recipes.py: FIDELITY_DEFAULTS, bbox_divisions, max_bbox_divisions (row `automatic-element-size`)

**Elements around a hole or fillet, and the smallest element there**: accurate 16 per full circle, smallest 0.1 x size; quick 8, smallest 0.25 x size

- What it does: Refines the mesh on round shapes, where stress peaks sit.
- Change it: Say "32 elements around the holes". Field: mesh.generate elements_per_circle=32, min_size="0.1 mm".
- Wrong if: A small fillet carries the peak stress: with 8, or when the smallest size cuts in, the peak reads low and looks normal.
- Shows by trying: no. Behind it: none: a guess (common practice)
- Set in: src/fea/mesh/recipes.py: elements_per_circle, min_size_ratio (row `elements-per-circle`)

**Elements through the thinnest wall**: accurate 3, quick 1 (as a target for the size, not a promise)

- What it does: Makes the mesh fine enough for bending of thin walls.
- Change it: Say "4 elements through the 4 mm wall". Field: mesh.generate elements_through_thickness=4, wall_thickness="4 mm" (tried: asked 4, reached 3, and the answer says so).
- Wrong if: Bending, frequency or buckling of thin parts at quick; very thin walls at accurate, where the size stops at diagonal / 300.
- Shows by trying: yes. Behind it: With one element the frequency and buckling estimate was up to 76 times too small, with two or more its bands held in 70 of 70 cases (scratch/integ_confidence/REPORT.md).
- Set in: src/fea/mesh/recipes.py: FIDELITY_DEFAULTS, elements_through_thickness; src/fea/commands/mesh.py: elements_through_thickness, wall_thickness (row `elements-through-wall`)

**Largest mesh that a wished number of elements through a wall may lead to**: 3,000,000 nodes

- What it does: Stops a wished wall count from making a mesh that no machine can solve; the answer then says that it was not reached.
- Change it: Give the size yourself: mesh.generate size="0.3 mm". The number: code only.
- Wrong if: Large thin parts that really need it and that you are ready to wait for.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/mesh/recipes.py: ASKED_WALL_NODES (row `wall-node-limit`)

**How the thinnest wall is estimated**: 2 x volume / surface area of each body, the smallest one counts

- What it does: Gives the wall that the elements must fit through when you name none.
- Change it: Say "measure the walls first and mesh with that". Commands: mesh.thickness, then mesh.generate wall_thickness="1.5 mm" (tried).
- Wrong if: A thin rib on a thick block: the average is far too thick, and the rib gets too few elements. With a size given and no wished wall count no wall is looked at.
- Shows by trying: no. Behind it: Exact for a flat plate; no measurement on mixed parts. The finished mesh is measured, and the pre-run check and the card warn below 2 elements.
- Set in: src/fea/mesh/recipes.py: wall_thickness (row `wall-thickness-source`)

**Element sizes that mesh.thickness suggests**: wall / 2 (quick) and wall / 3 (accurate), never above diagonal / 20 and / 30; walls below 2 elements are listed

- What it does: Turns a measured wall into an element size you can pass on.
- Change it: Field: mesh.thickness size="1 mm" compares the walls with your size. The divisors: code only.
- Wrong if: You read the suggestions as what the mesher does by itself: it uses diagonal / 25 and / 60 and its own wall estimate.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/mesh/thickness.py: ELEMENTS_THROUGH_THICKNESS, SIZE_CAP_DIAGONAL_DIVISOR, THIN_WALL_MIN_ELEMENTS (row `thickness-suggestions`)

**How fast elements grow away from a refined point**: 0.3 (element size grows by 0.3 m per metre of distance); a point counts as refined up to 1.8 x the wished size

- What it does: Spreads a local refinement smoothly into the coarse mesh.
- Change it: Field: mesh.generate point_sizes=[{"point": ["10 mm", 0, 0], "size": "0.2 mm", "radius": "2 mm"}]. The growth: code only.
- Wrong if: Not a matter of physics; a slower growth costs nodes.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/mesh/recipes.py: POINT_SIZE_GRADING; src/fea/mesh/generate.py: POINT_SIZE_REACHED (row `point-size-growth`)

**When the app says the mesh missed the wished size**: when the finished elements are below 0.5 or above 2 times the wished size

- What it does: Compares the finished mesh with the size that was asked for.
- Change it: code only
- Wrong if: Never dangerous: it only sets when a line of text appears. The rule before (point sizes of Gmsh) silently capped sizes above a tenth of the part; that is gone.
- Shows by trying: yes. Behind it: Tried with 20, 8 and 3 mm on the test bar: each gives its own mesh now.
- Set in: src/fea/mesh/size_check.py: SIZE_REACHED (row `size-reached`)

**Largest mesh that is made without your OK**: 20 million nodes (estimated)

- What it does: Catches an element size typed in the wrong unit before it fills the memory.
- Change it: Say "make it anyway". Field: mesh.generate accept_large_mesh=true. Without it 0.05 mm on the test bar was refused (tried).
- Wrong if: You really want a mesh that large.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/commands/_meshio.py: MAX_NODES; src/fea/commands/mesh.py: accept_large_mesh (row `largest-mesh`)

**Elements follow round faces**: on

- What it does: Puts the mid-side nodes on the true surface, so holes and fillets keep their shape.
- Change it: Say "straight-sided elements". Field: mesh.generate curved=false.
- Wrong if: Hardly ever; off helps only when the mesher folds elements on tight curves.
- Shows by trying: no. Behind it: The accuracy cases with round parts ran with it on.
- Set in: src/fea/commands/mesh.py: curved (row `curved-elements`)

**Bodies that touch are glued**: on: they share mesh nodes and cannot slide or open

- What it does: Joins an assembly without any contact settings.
- Change it: Say "the two parts are not glued, let them slide". Field: mesh.generate conformal_interfaces=false (tried), then contacts in a nonlinear or event study.
- Wrong if: Bolted, loose or sliding joints: the result is too stiff. Bodies with a small gap in the CAD are not joined at all.
- Shows by trying: no. Behind it: Exact for a glued joint, because the nodes are shared. The card names the glued bodies, after the run.
- Set in: src/fea/commands/mesh.py: conformal_interfaces; src/fea/core/study.py: conformal_interfaces (row `touching-bodies-bonded`)

**Same input gives the same mesh; threads of the mesher**: on; 8 threads for the steps that may use them

- What it does: Keeps two runs comparable down to the last node.
- Change it: Field: mesh.generate deterministic=false, threads=16.
- Wrong if: Meshes of many millions of nodes, where the single thread costs time.
- Shows by trying: no. Behind it: Costs about 0.5 s per million nodes (scratch/mesh_gmsh/REPORT.md).
- Set in: src/fea/commands/mesh.py: deterministic, threads; src/fea/mesh/recipes.py: DEFAULT_THREADS (row `repeatable-mesh`)

**When the mesh counts as poor**: warns: shape number (scaled Jacobian, 1 is best) below 0.1, more than 0.1 % of the elements below 0.2, aspect ratio above 10, angles below 5 or above 170 degrees, Jacobian ratio below 0.1 or above 2, mid-side node off by more than 0.1; folded elements are refused

- What it does: Points to badly shaped elements, which make stress wrong nearby.
- Change it: For one part: mesh.generate with a smaller size or refinements at the named place. The limits: code only, then mesh again with reuse=false (a stored mesh keeps its old verdict).
- Wrong if: Thin, detailed parts: many warnings about elements far from any stress peak.
- Shows by trying: yes. Behind it: All ten catalogue parts mesh at both levels without a warning; several limits are those of Gmsh. No link to a stress error was measured.
- Set in: src/fea/mesh/quality.py: QualityThresholds; src/fea/studies/gates.py: min_quality_warn, poor_fraction_warn, poor_quality (row `mesh-quality-limits`)

**How far the mesh may differ from the CAD part**: warns: volume off by more than 0.1 %, area of a face off by more than 1 %

- What it does: Notices when round shapes are cut off by coarse elements.
- Change it: For one part: a smaller size on the named face. The limits: code only.
- Wrong if: Tiny round faces on a coarse mesh: a warning without any effect on the result.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/mesh/generate.py: VOLUME_WARN_REL, AREA_WARN_REL (row `mesh-against-cad`)

**Elements through a wall below which the app warns**: 2 whole layers, over more than 1 % of the surface (pre-run check and card)

- What it does: Warns that a wall in bending is too coarse.
- Change it: For one part: mesh.generate elements_through_thickness=2 or a smaller size. The limits: code only.
- Wrong if: A wall that is only pulled: one element is enough there and the warning can be ignored. A thin spot below 1 % of the surface gets no warning.
- Shows by trying: yes. Behind it: Counts were compared on plates, boxes and shells; the 2 comes from the frequency and buckling cases (scratch/integ_confidence/REPORT.md).
- Set in: src/fea/studies/preflight.py: min_elements_through_thickness, thin_area_fraction; src/fea/studies/gates.py: through_thickness_pass, thin_area_fraction, thin_wall_facing_deg, thin_wall_agreement, wall_patch_turn_deg (row `wall-layers-wanted`)

**Second mesher (fTetWild) for parts Gmsh cannot mesh, and how far it may move the surface**: off (mesher = gmsh); 1/1000 of the part diagonal when used

- What it does: Meshes broken CAD, at the price of straight-sided elements that do not lie exactly on the surface.
- Change it: Say "try the other mesher". Field: mesh.generate mesher="auto", envelope="0.05 mm". The run then needs study.run owner_accepts_mesh=true, and owner_accepts_mesh_warnings=true when the mesh is visibly not the part.
- Wrong if: Broken input: it can fill the wrong solid (volume 24 to 26 % off on two test parts).
- Shows by trying: yes. Behind it: Broken test parts: surface up to 10.8 mm away (scratch/mesh_tetwild/REPORT.md).
- Set in: src/fea/commands/mesh.py: mesher, envelope; src/fea/mesh/tetwild.py: DEFAULT_ENVELOPE_REL (row `fallback-mesher`)

**What happens when the second mesher crashes**: it is run once more by itself, and the mesh says so; no memory limit unless one is given

- What it does: Gets past a rare crash; a second one is a clear error instead of a wrong mesh.
- Change it: Memory for one mesh: mesh.generate memory_limit_gb=32; for every job: FEA_LANE_MEMORY_GB=32 before the engine starts. The one retry: code only.
- Wrong if: Many parts in one go through this mesher.
- Shows by trying: yes. Behind it: About 1 crash in 1,200 runs (scratch/mesh_tetwild/REPORT.md).
- Set in: src/fea/commands/_meshmake.py: _generate_with_one_retry; src/fea/mesh/tetwild.py: worker_crashed (row `fallback-mesher-crash-and-memory`)

**Time limit of one meshing job**: 1 hour

- What it does: Ends a mesher that is stuck.
- Change it: Say "stop meshing after 5 minutes". Field: mesh.generate timeout="5 min".
- Wrong if: Meshes of many tens of millions of nodes.
- Shows by trying: yes. Behind it: The largest test meshes (850,000 to 880,000 nodes) took about 11 s.
- Set in: src/fea/commands/mesh.py: DEFAULT_TIMEOUT (row `mesh-time-limit`)

**Which mesh a run uses**: the one you name; without a name the only mesh of the part, quick or accurate

- What it does: Picks the stored mesh; with several meshes and no name the run stops and lists them.
- Change it: Say "run it on the 2 mm mesh". Field: study.run mesh_id="mesh_...".
- Wrong if: The only mesh is an old quick one: the run is quick, and only the card and the answer say so.
- Shows by trying: yes. Behind it: Tried on several meshes of one part; the card names the mesh.
- Set in: src/fea/commands/_studyio.py: choose_mesh; src/fea/commands/study.py: mesh_id (row `mesh-used-by-run`)

**Mesh settings written inside a study**: not used by a run: the stored mesh decides

- What it does: Keeps a run tied to a mesh that has been looked at.
- Change it: Say "make a mesh with 1 mm elements and run on it": mesh.generate size="1 mm", then study.run mesh_id=.... study.update mesh={...} only records a wish.
- Wrong if: You change the size in the study and expect a new mesh: study.check, the answer of study.run and the card of the stored result say that it was not used.
- Shows by trying: yes. Behind it: Tried: a study with its own mesh settings ran on the stored mesh, and check and answer said so. The stored result says it since 2026-12-25.
- Set in: src/fea/commands/study.py: KEPT_WITH_RESULT, mesh_settings_not_used; src/fea/studies/run.py: mesh_asked (row `mesh-settings-in-study`)

**Spread of the node count that mesh.plan gives**: 0.3 to 2.5 times the estimate as limits, 0.7 to 1.4 as the likely range; with local refinements 0.35 to 2.4 and 0.4 to 1.7

- What it does: Tells you before meshing how large the mesh and the wait will be.
- Change it: code only (it changes no mesh)
- Wrong if: Parts with many small round faces: more nodes than planned.
- Shows by trying: yes. Behind it: Fitted to meshes of the test parts; widened in the last round because counts fell outside.
- Set in: src/fea/commands/_meshio.py: ESTIMATE_RANGE, ESTIMATE_RANGE_FINE (row `node-estimate`)

### Solver (16)

**Which solver runs a study**: auto: the built-in one where it can, otherwise CalculiX; CalculiX build: multisolver

- What it does: Lets you check one solver against the other.
- Change it: Say "run the same study with CalculiX". Field: solver={"backend": "ccx"} (tried), ccx_build="conda".
- Wrong if: Sliding contact in a slow study: only CalculiX does it. Static studies with contacts are refused by CalculiX as well.
- Shows by trying: yes. Behind it: The benchmarks run through both; on one thick plate their frequencies agree to 6e-10.
- Set in: src/fea/core/study.py: backend, ccx_build (row `engine-choice`)

**Integration points inside each element**: standard: 4 points for stiffness, 15 for mass

- What it does: Sets how exactly the stiffness of curved elements is summed up.
- Change it: Say "use the full integration rule". Field: solver={"integration": "full"} (tried), or "calculix" to compare with CalculiX. Built-in static, thermal, modal and nonlinear runs only.
- Wrong if: Nearly incompressible material (Poisson ratio above 0.495, rubber): full is far off there, and standard misses too on a medium mesh.
- Shows by trying: no. Behind it: Element error on strongly curved elements 3.8e-3 against 1e-4 with full. At Poisson ratio 0.4999, medium mesh: full -66 and -81 % at the bore, standard +43 % axial.
- Set in: src/fea/core/study.py: integration; src/fea/fem/shape.py: standard (row `integration-rule`)

**Number precision on the GPU: static, heat and cooling**: mixed: single precision with correction in double; from 50,000 unknowns

- What it does: Trades GPU memory against speed; every answer is checked in double precision before it is accepted.
- Change it: Field: solver={"precision": "emulated"} or "double" (both tried; with small parts also solver.extra gpu_solve_min_dofs=0 and small_system_dofs=0).
- Wrong if: Very thin walls: emulated is faster there. The answer does not depend on it.
- Shows by trying: yes. Behind it: 669,780 unknowns: mixed 7.1 s and 8.2 GiB, emulated 10.7 s and 15.9 GiB; differences to a CPU solver 1e-8 to 1e-7 in both.
- Set in: src/fea/core/study.py: precision (row `gpu-precision-linear`)

**Number precision on the GPU: frequencies and buckling**: emulated double, also when the study says mixed

- What it does: Gives the search for modes a more exact factor.
- Change it: Field: solver={"precision": "double"}. mixed cannot be forced: code only.
- Wrong if: Very large models that do not fit the GPU memory in double.
- Shows by trying: yes. Behind it: The accuracy run used it; mixed was not measured for modes.
- Set in: src/fea/studies/inhouse.py: EIGEN_PRECISION (row `gpu-precision-modes`)

**Model size from which the GPU is used**: up to 6,000 unknowns always CPU; GPU solve from 50,000 unknowns; GPU assembly from 100,000 elements; nonlinear: solve above 4,000 unknowns, elements from 1,000

- What it does: Sends small models to the CPU, where they are faster.
- Change it: Say "solve it on the CPU". Field: solver={"device": "cpu"}; thresholds: solver={"extra": {"small_system_dofs": 0, "gpu_solve_min_dofs": 0}} (tried). Nonlinear thresholds: code only.
- Wrong if: Another graphics card or processor: the crossover moves. Only the time changes.
- Shows by trying: yes. Behind it: Timed on this machine (scratch/integ_gpu/REPORT.md).
- Set in: src/fea/studies/extras.py: small_system_dofs, gpu_solve_min_dofs, gpu_assembly_min_elements; src/fea/nonlinear/linsolve.py: GPU_MIN_DOF; src/fea/nonlinear/gpu_element.py: GPU_MIN_ELEMENTS (row `solver-choice-by-size`)

**Exactly the same digits twice on the GPU**: off: repeats agree to 3e-15 on solids and 1e-9 to 4e-9 on thin walls

- What it does: Saves time by letting the card sum up in any order.
- Change it: code only
- Wrong if: You compare two runs beyond eight digits.
- Shows by trying: no. Behind it: On: factoring 1.2 to 1.7 times and each solve 4 to 5 times as long (scratch/solvers_gpu/REPORT.md).
- Set in: src/fea/solvers/gpu/factorization.py: DETERMINISTIC_DEFAULT (row `gpu-repeatability`)

**When a linear solve counts as solved**: residual 1e-10 of the load, or an answer exact to rounding (1e-12 direct, 1e-14 iterative)

- What it does: Refuses an answer that does not satisfy the equations.
- Change it: Field: solver={"tolerance": 1e-8}. It acts on iterative solves of static, heat and cooling studies only. The rounding limits: code only.
- Wrong if: Set looser than 1e-6: the check before the run warns, and the card fails the solver_residual row.
- Shows by trying: yes. Behind it: 0.5 mm plate: an answer 10 % wrong still had 1e-13 in the usual measure and 1.5e-9 in the one used here. A tolerance of 1e-3 was tried: the card fails.
- Set in: src/fea/core/study.py: tolerance; src/fea/solvers/api.py: DIRECT_BACKWARD_TOL; src/fea/solvers/krylov.py: DEFAULT_BACKWARD_TOL (row `solve-acceptance`)

**Which equation solver is used**: none named: cudss on the GPU, otherwise cholmod, mumps, superlu

- What it does: Lets you repeat a run with an independent solver.
- Change it: Say "solve it with MUMPS". Field: solver={"linear_solver": "mumps"} (tried), also "pcg_amg".
- Wrong if: Hardly ever; the answers agree to rounding.
- Shows by trying: yes. Behind it: Solvers compared with each other (scratch/solvers_cpu/REPORT.md, scratch/solvers_gpu/REPORT.md).
- Set in: src/fea/core/study.py: linear_solver; src/fea/solvers/api.py: AUTO_ORDER (row `linear-solver`)

**Largest model for the last-resort solver**: 100,000 unknowns (about 33,000 nodes in a stress study)

- What it does: Stops a run that would take hours because the fast solvers are missing.
- Change it: Field: solver={"linear_solver": "superlu"} runs it at any size. The limit: code only.
- Wrong if: Only when the GPU and the other CPU solvers are not available.
- Shows by trying: yes. Behind it: 462 s at 108,000 unknowns (scratch/solvers_cpu/REPORT.md).
- Set in: src/fea/solvers/api.py: SUPERLU_FALLBACK_MAX_DOFS (row `superlu-size-limit`)

**Number precision of stored result fields**: single (float32, about 7 digits)

- What it does: Makes the result files less than half as large.
- Change it: code only
- Wrong if: You subtract two results that differ in the seventh digit.
- Shows by trying: no. Behind it: Rounding at most 6e-8; double makes files about 2.3 times larger (scratch/results_store/REPORT.md).
- Set in: src/fea/results/vtkhdf.py: DEFAULT_FLOAT_DTYPE (row `result-file-precision`)

**How many frequencies and buckling loads are found**: 6 frequencies, 3 buckling factors, no frequency range

- What it does: Sets how far up the list of modes goes.
- Change it: Say "find the first 10 frequencies up to 20 kHz". Field: modal={"n_modes": 10, "max_frequency": "20 kHz"}, buckling={"n_modes": 2} (tried).
- Wrong if: A free part: its first 6 modes are rigid-body motion at 0 Hz. An excitation above the last frequency.
- Shows by trying: yes. Behind it: none: a guess (common practice)
- Set in: src/fea/core/study.py: ModalOptions, BucklingOptions, n_modes, min_frequency, max_frequency (row `number-of-modes`)

**How exactly frequencies and buckling factors are solved**: 1e-10 for both in the built-in solver; buckling accuracy 1e-6 for CalculiX

- What it does: Sets when the search for modes stops; far finer than the mesh error.
- Change it: Field: buckling={"accuracy": 1e-8}, for CalculiX (the built-in solver is finer already). For frequencies: code only.
- Wrong if: Never in practice; above 1e-3 the check before the run warns.
- Shows by trying: no. Behind it: Compared with other solvers (scratch/solvers_eigen/REPORT.md).
- Set in: src/fea/studies/inhouse_structural.py: EIGEN_TOLERANCE; src/fea/core/study.py: BucklingOptions, accuracy (row `mode-accuracy`)

**Buckling with the load turned around**: not looked for (0)

- What it does: Adds the lowest load factors for the opposite direction.
- Change it: Say "also check buckling if the load pulls the other way". Field: solver={"extra": {"buckling_negative_modes": 1}} (tried).
- Wrong if: The load can change its sign: the critical load the other way may be lower.
- Shows by trying: no. Behind it: Tried: one negative factor found. The card says when it was not looked for.
- Set in: src/fea/studies/extras.py: buckling_negative_modes (row `buckling-reversed-load`)

**Error estimate of the stress on one mesh**: on

- What it does: Compares the stress with a smoothed one to guess the mesh error.
- Change it: Say "skip the error estimate". Field: solver={"extra": {"error_estimate": false}} (tried: the card then says it is switched off and gives no band).
- Wrong if: Very large models where its time matters.
- Shows by trying: yes. Behind it: Took 4.2 s of 18.5 s at 300,000 nodes.
- Set in: src/fea/studies/extras.py: error_estimate (row `error-estimate-switch`)

**Note when the GPU solver had to alter the matrix**: linear study: a note; nonlinear study: counted, no warning

- What it does: Would point to a part that is nearly loose or about to buckle.
- Change it: code only
- Wrong if: A nonlinear run close to collapse: only the statistics of the run show it.
- Shows by trying: no. Behind it: No test matrix ever triggered it; every such answer still has to pass the accuracy test.
- Set in: src/fea/nonlinear/linsolve.py: gpu_perturbed_pivots; src/fea/solvers/api.py: PERTURBED_RESIDUAL_TOL (row `perturbed-pivot-warning`)

**Mesh nodes that belong to no element**: held at zero, with a warning in the log

- What it does: Lets a solve go on when a mesh has stray nodes.
- Change it: code only
- Wrong if: Never for the result: such nodes carry no stiffness.
- Shows by trying: no. Behind it: none: a guess (follows from the equations)
- Set in: src/fea/fem/constraints.py: unused_nodes (row `unused-mesh-nodes`)

### Nonlinear runs (9)

**Large deflection, and pressure that turns with the surface**: both on in a nonlinear study (pressure = auto)

- What it does: Solves on the bent shape and keeps a pressure square to it.
- Change it: Say "keep the pressure in its first direction" or "small deflection only". Field: nonlinear={"pressure": "dead"} or {"large_deformation": false} (both tried).
- Wrong if: The real load keeps its direction (weight, a cable): use a force or pressure = dead.
- Shows by trying: no. Behind it: Large-deflection benchmarks and CalculiX agree (scratch/nonlinear/REPORT.md); no check can know what the real load does.
- Set in: src/fea/core/study.py: large_deformation, pressure (row `large-deformation-and-follower-pressure`)

**Material law when a part yields**: auto: large-strain plasticity when the material has yield data and large deformation is on

- What it does: Picks how stress follows strain beyond yield.
- Change it: Say "no plasticity" or name the law. Field: nonlinear={"plasticity": false}, solver={"extra": {"nl_model": "j2_small"}} (both tried; with a pressure j2_small needs pressure="dead").
- Wrong if: j2_small, or large_deformation=false, above a few percent of strain. A material with a yield strength but no curve is taken as perfectly plastic.
- Shows by trying: yes. Behind it: Agrees with CalculiX to 0.2 to 0.4 %; j2_small to 1.6e-5 (1e-7 with the CalculiX rule). The card warns above 5 % plastic strain with j2_small or without large deformation.
- Set in: src/fea/nonlinear/extras.py: nl_model; src/fea/core/study.py: plasticity; src/fea/results/yield_limit.py: SMALL_STRAIN_LIMIT (row `plasticity-model`)

**Load steps of a nonlinear run**: first 0.1 of the load, smallest 1e-6, largest 1.0, at most 500 steps

- What it does: Sets how gently the load is applied and how many points the curve gets.
- Change it: Say "apply the load in at least 20 steps". Field: nonlinear={"max_increment": 0.05, "initial_increment": 0.05} (tried).
- Wrong if: Unloading, snap-through or a load history that matters: use smaller steps.
- Shows by trying: yes. Behind it: Steps are cut and grown by themselves; the card warns after more than 5 cuts.
- Set in: src/fea/core/study.py: initial_increment, min_increment, max_increment, max_increments (row `load-steps`)

**How load steps are cut and grown**: cut to 0.25 after a failure; 1.5 x larger after up to 5 iterations; 0.75 x after more than 10; line search on (0.8, 5 tries); given up at 1000 x the first residual

- What it does: Steers the run through hard spots.
- Change it: Field: solver={"extra": {"nl_growth_factor": 1.2}} (tried, also nl_line_search).
- Wrong if: A run that keeps cutting: a smaller growth can save time. The answer does not depend on it.
- Shows by trying: yes. Behind it: none: a guess (usual values)
- Set in: src/fea/nonlinear/extras.py: nl_cut_factor, nl_growth_factor, nl_grow_iterations, nl_shrink_factor, nl_shrink_iterations, nl_line_search, nl_line_search_tolerance, nl_line_search_steps, nl_divergence_factor (row `nonlinear-step-control`)

**When a nonlinear step counts as solved**: built-in: force 1e-8, correction 1e-6, 20 iterations. CalculiX: 0.005 (0.02 from iteration 9), 0.01, 16 iterations

- What it does: Sets how exactly forces must balance in each step.
- Change it: Field: nonlinear={"residual_tolerance": 1e-6, "max_iterations": 40} (tried). Empty: each solver keeps its own.
- Wrong if: You compare the two solvers closely: tighten CalculiX. Above 0.05 and 0.1 the check before the run warns.
- Shows by trying: no. Behind it: The tight built-in values cost one or two iterations; the CalculiX ones are its own defaults.
- Set in: src/fea/core/study.py: residual_tolerance, correction_tolerance, max_iterations; src/fea/nonlinear/driver.py: RESIDUAL_TOLERANCE, CORRECTION_TOLERANCE, MAX_ITERATIONS; src/fea/ccx/steps_nonlinear.py: FIELD_DEFAULTS, TIME_INCREMENTATION_DEFAULTS (row `newton-tolerances`)

**Accuracy of the linear solves inside a nonlinear run**: residual 1e-6 or rounding level 1e-12; iterations on the GPU to 1e-8

- What it does: Refuses a bad correction before it is used; the step itself is judged by the tolerances above.
- Change it: code only (solver.tolerance does not act here, and the result says so)
- Wrong if: Never for the answer, only for the number of iterations.
- Shows by trying: no. Behind it: Newton on the GPU 23.7 s against 367 s on the CPU at 86,490 unknowns.
- Set in: src/fea/nonlinear/linsolve.py: ACCEPT_RESIDUAL, ACCEPT_BACKWARD, GPU_KRYLOV_TOL (row `nonlinear-linear-solves`)

**Following a part beyond its highest load**: off; when on it stops at the full load, and only reports a branching point

- What it does: Lets the load drop again after a limit point.
- Change it: Say "follow the snap-through". Field: nonlinear={"arc_length": true}, solver={"extra": {"nl_arc_stop_displacement": 0.01}} (m). Built-in solver only.
- Wrong if: Snap-through or collapse: without it the run stops at the highest load and counts as failed.
- Shows by trying: yes. Behind it: Snap-through cases in scratch/nonlinear/REPORT.md.
- Set in: src/fea/core/study.py: arc_length; src/fea/nonlinear/extras.py: nl_arc_branch, nl_arc_full_load_stop, nl_arc_stop_displacement (row `arc-length`)

**A run that stops before the full load**: counts as failed; what was reached is stored and graded FAIL (with arc length on: a warning; CalculiX: a result with a failed row)

- What it does: Keeps a half-loaded result from being read as the answer.
- Change it: code only
- Wrong if: You are looking for the highest load: the failure is then the answer; read where it stopped.
- Shows by trying: yes. Behind it: Seen in the runs beyond the plastic limit (scratch/nonlinear_study/REPORT.md).
- Set in: src/fea/studies/run.py: _keep_partial (row `early-stop-is-failure`)

**Stored steps, forced load levels and integration points of a nonlinear run**: every step stored, no forced load level, 4 points per element

- What it does: Decides which states of the load curve you can look at.
- Change it: Say "also give me the state at half load". Field: solver={"extra": {"nl_load_points": [0.5]}}; nl_output_every=5 and nl_rule_points=15 (both tried).
- Wrong if: You want the stress at one exact load level.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/nonlinear/extras.py: nl_output_every, nl_load_points, nl_rule_points (row `nonlinear-output-and-points`)

### CalculiX (the second solver) (7)

**How CalculiX glues parts whose meshes do not match**: tie (nodes are tied to the other face)

- What it does: Joins bonded faces in nonlinear, slow and dynamic CalculiX studies.
- Change it: Say "use tied contact for the glued faces". Field: solver={"extra": {"ccx_contact_bonded_method": "tied_contact"}} (tried).
- Wrong if: You read the stress at the glued face, or the run stops with frd_mesh_mismatch (1 of 4 meshes tried): use tied_contact.
- Shows by trying: no. Behind it: Pull of 100 MPa: 83 to 109 MPa near a tied joint, exact with tied_contact; shear stiffness 0.3 % against 0.8 % off.
- Set in: src/fea/ccx/extras.py: ccx_contact_bonded_method (row `bonded-contact-method`)

**Contact stiffness in CalculiX**: 50 x Young's modulus of the softer side per 1 mm; sticking 1 % of it; face-to-face contact

- What it does: Sets how far pressed faces sink into each other.
- Change it: Say "make the contact ten times softer". Field: solver={"extra": {"ccx_contact_stiffness_factor": 5}} (10 tried: the card gives the Pa/m). Lengths in m.
- Wrong if: Parts much smaller than 1 mm (set the reference length), or a run that does not converge (lower it).
- Shows by trying: no. Behind it: Contact patch test exact to about 1e-6; steel at 100 MPa overlaps about 10 nm. 50 is the top of the range in the CalculiX manual.
- Set in: src/fea/ccx/extras.py: ccx_contact_stiffness_factor, ccx_contact_reference_length, ccx_contact_stick_slope_ratio, ccx_contact_type (row `calculix-contact-stiffness`)

**Which nodes CalculiX ties or moves at a joint**: ties nodes within 2.5 % of an element size; moves none; nodes farther than 1 element are named

- What it does: Bridges the small gap between two meshes of the same joint.
- Change it: Field: solver={"extra": {"ccx_contact_tie_position_tolerance": 1e-4}} (m).
- Wrong if: Curved joints with coarse meshes, or parts drawn with a gap: some nodes stay loose.
- Shows by trying: no. Behind it: none: a guess (2.5 % is CalculiX's own rule)
- Set in: src/fea/ccx/extras.py: ccx_contact_tie_position_tolerance, ccx_contact_adjust; src/fea/ccx/contact.py: TOUCH_FACTOR (row `ccx-tie-position`)

**Force and heat balance limits for CalculiX runs**: force 1e-6 linear, 5e-3 nonlinear; heat 1e-5 steady, 1e-3 over time

- What it does: Checks what CalculiX wrote; the card shows the worse of this and its own limit.
- Change it: code only
- Wrong if: Hardly ever; a hit points to a real fault.
- Shows by trying: yes. Behind it: Set from the printed digits and tolerances of CalculiX (scratch/integ_ccx/REPORT.md).
- Set in: src/fea/ccx/solve.py: FORCE_BALANCE_LIMIT, NONLINEAR_FORCE_BALANCE_LIMIT, HEAT_BALANCE_LIMIT, TRANSIENT_HEAT_BALANCE_LIMIT (row `ccx-balance-limits`)

**What CalculiX leaves out of its files**: stress inside the elements up to 250,000 elements x results; extra digits up to 300,000 nodes x results; binary files from 100,000 nodes

- What it does: Keeps the files of large runs small.
- Change it: Field: solver={"extra": {"ccx_ip_stress": true}}.
- Wrong if: You want the error band of a large CalculiX run: it needs the stress inside the elements.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/ccx/extras.py: ccx_ip_stress, ccx_node_print, ccx_frd_binary; src/fea/ccx/solve.py: IP_STRESS_ELEMENT_LIMIT, NODE_PRINT_NODE_LIMIT, BINARY_FRD_NODE_THRESHOLD (row `ccx-output-limits`)

**Time steps of a CalculiX event**: duration / 100, never longer than the first step; numerical damping -0.05

- What it does: Sets how finely an event is followed in time.
- Change it: Say "use steps of 10 µs". Field: transient={"initial_increment": "10 us"}; solver={"extra": {"ccx_hht_alpha": -0.2}} (tried). A largest step below the first one is refused.
- Wrong if: Vibration faster than about duration / 10, or an impact: fast motion is smoothed away.
- Shows by trying: no. Behind it: none: a guess (-0.05 is CalculiX's own value). The card says 1/100 of the duration (default); events have no error band for time steps.
- Set in: src/fea/core/study.py: initial_increment; src/fea/ccx/extras.py: ccx_dynamic_max_increment, ccx_hht_alpha (row `implicit-event-increments`)

**Further CalculiX controls**: an increment is cut 5 times at most; line search 0.25 to 1.01; contact settled at 0.001 change, 60 iterations, stiffness lowered up to 100 times

- What it does: Help a contact run over a hard spot.
- Change it: Field: solver={"extra": {"ccx_max_cutbacks": 10}}.
- Wrong if: A run that stops with too many cuts: raise the number of cuts, or start with a smaller first step.
- Shows by trying: yes. Behind it: none: a guess (the defaults of CalculiX)
- Set in: src/fea/ccx/extras.py: ccx_max_cutbacks, ccx_line_search_min, ccx_line_search_max, ccx_contact_delcon, ccx_contact_max_iterations, ccx_contact_kscalemax (row `ccx-solution-controls`)

### Confidence card: limits and error bands (16)

**Error band above which the card warns**: accurate: displacement 1 %, stress 5 %, frequency 2 %, buckling 3 %, temperature 1 %, others 5 %. quick: 5, 15, 5, 10, 5, others 15 %

- What it does: Sets the colour of the card, never a number of the result.
- Change it: For one part: a finer mesh, or a quick mesh to be judged by the looser targets. The targets: code only.
- Wrong if: You need better or worse than this for the job; a run on your own coarse size is judged by the accurate targets.
- Shows by trying: yes. Behind it: none: a guess (the cards were tested with them)
- Set in: src/fea/studies/gates.py: band_targets, band_target_other (row `band-targets`)

**Mesh error at the stress peak that warns or fails**: accurate: warns above 5 %, fails above 10 %; quick: 15 % and 30 %

- What it does: Tells whether the highest stress can be read as a number. A von Mises stress that is zero to within the error of the result is not judged; the card says so.
- Change it: For one part: "refine the mesh at the peak" (mesh.generate refinements or point_sizes). The limits: code only.
- Wrong if: You only need the stress away from the peak: the failed row can then be ignored.
- Shows by trying: yes. Behind it: none: a guess (set together with the band targets)
- Set in: src/fea/studies/gates.py: stress_peak_pass, stress_peak_fail (row `peak-stress-limits`)

**Stress peak at a sharp inside corner, a point load or a support edge**: corner or point: fails; support or contact edge: warns; an inside corner counts as sharp from 30 degrees; a peak 7 times its surroundings counts as a point; a sliding support is no suspect up to 95 degrees

- What it does: Keeps a stress that grows with every finer mesh from being used as a strength value.
- Change it: For one part: draw the fillet, or load an area instead of a point. The rules: code only (the 30 degrees now have one place).
- Wrong if: CAD without fillets where the corner does not matter: a failed card although the rest is sound.
- Shows by trying: yes. Behind it: Measured growth: 23 to 37 at point loads, up to 2.2 at resolved holes and fillets (scratch/fix_fem_recovery/REPORT.md).
- Set in: src/fea/studies/gates.py: singular_peak_status, support_rim_peak_status, steep_peak_growth, sliding_support_safe_angle_deg; src/fea/fem/error.py: SHARP_EDGE_ANGLE_DEG (row `singular-peak-status`)

**Stress peak where a sideways load ends inside a flat face**: warns and gives no stress band

- What it does: Marks a peak that belongs to the edge of the load, not to the part.
- Change it: code only
- Wrong if: You read only the number: it looks normal and never settles.
- Shows by trying: yes. Behind it: The peak grows by about a tenth with each halving of the element size.
- Set in: src/fea/studies/gates.py: load_edge_peak_status; src/fea/results/singular.py: SMOOTH_SURFACE_ANGLE_DEG (row `load-edge-peak`)

**Stress error band from a single mesh**: the estimate is taken to catch 73 to 105 % of the true error; above 30 % estimated error it is not trusted

- What it does: Turns the error estimate into the plus or minus of the stress.
- Change it: For a real check: "run it on a finer mesh as well" (two meshes give a better band). The range: code only.
- Wrong if: Stress away from the highest von Mises value: the true error was outside the band in 10 of 66 cases.
- Shows by trying: no. Behind it: Held in 56 of 66 stress cases, 12 of 12 for the highest von Mises stress, 30 of 30 for displacement (scratch/integ_confidence/REPORT.md).
- Set in: src/fea/studies/gates.py: estimator_effectivity, estimator_max_reliable (row `one-mesh-stress-band`)

**Frequency and buckling error band from a single mesh**: 4 x the estimate; only with 2 elements or more through the wall and an estimate up to 10 %

- What it does: States how far off the first frequency or load factor may be.
- Change it: To get a band: "4 elements through the wall" (mesh.generate elements_through_thickness=4, wall_thickness=...) or a second mesh. The rule: code only.
- Wrong if: Thin parts: often no band, although the number may be good.
- Shows by trying: yes. Behind it: With one element up to 76 times too small; with two or more held in 48 of 48 frequency and 22 of 22 buckling cases.
- Set in: src/fea/studies/gates.py: mode_error_safety, mode_min_through_thickness, mode_max_estimate (row `one-mesh-mode-bands`)

**Temperature error band from a single mesh**: the estimate itself (safety 1.0), at least 1e-4 of the temperature span

- What it does: States the mesh error of the hottest temperature; not the error of the cooling values.
- Change it: For a real check: a second, finer mesh. The factors: code only.
- Wrong if: Heat entering at a point or a tiny face.
- Shows by trying: no. Behind it: The estimate was at least 5 times the true error of the hottest place (scratch/integ_confidence/REPORT.md).
- Set in: src/fea/studies/gates.py: temperature_error_safety, temperature_error_floor (row `temperature-band`)

**Error band from two or more meshes**: safety 1.25 with three meshes that converge as expected, otherwise 3; two meshes count as first order; sizes must differ by 1.3; an earlier result on a mesh closer than that is left out

- What it does: Extrapolates to an infinitely fine mesh and states the distance as the band.
- Change it: Say "run it with 4 mm elements, then with 2 mm". The second study.run uses the earlier results by itself (tried with 3 meshes: the card names them). The factors: code only.
- Wrong if: Two meshes that agree by accident; the coarse one must be run first and nothing else may change.
- Shows by trying: yes. Behind it: Held in 45 of 45 cases with three or more meshes and 72 of 74 with two (scratch/integ_confidence/REPORT.md).
- Set in: src/fea/studies/gates.py: gci_safety_three_mesh, gci_safety_two_mesh, two_mesh_order, least_squares_safety, min_refinement_ratio, accurate_min_meshes; src/fea/commands/study.py: SERIES_SIZE_RATIO (row `mesh-series-bands`)

**Limits for force, energy and heat balance and for the solve**: passes / fails at: force 1e-3 / 1e-2, energy 1e-4 / 1e-2, heat 1e-3 / 1e-2, solve 1e-8 / 1e-6, modes 1e-6 / 1e-4, mirror symmetry of the answer 0.02 / 0.10

- What it does: Shows that what goes in comes out again. The symmetry limits are for a part, supports and loads that mirror: the largest difference between the answer and its mirror image, as a share of the largest value.
- Change it: code only
- Wrong if: Hardly ever; a hit points to a real fault or a tolerance set too loose.
- Shows by trying: yes. Behind it: Linear runs lie far below them. A solver tolerance of 1e-3 was tried: the solve row fails.
- Set in: src/fea/studies/gates.py: equilibrium_pass, energy_pass, thermal_balance_pass, residual_pass, eigen_residual_pass, symmetry_pass, symmetry_fail, self_balanced_load_fraction (row `balance-gates`)

**Buckling: when the card says the part yields first, or that a mode is only a wrinkle**: yield judged on the stress that 5 % of a body exceeds; wrinkle: largest motion within 3 elements of a support edge and less than 1 % of the volume moving

- What it does: Points to load factors that the part never reaches or that belong to a corner of the mesh.
- Change it: code only
- Wrong if: Very thin shells with a real local buckle at an edge.
- Shows by trying: yes. Behind it: L-bracket: 0.00002 of the volume for wrinkles, 0.22 and more for true modes.
- Set in: src/fea/studies/gates.py: yield_volume_share, mode_edge_elements, mode_local_volume (row `buckling-yields-first`)

**Largest safety factor that is shown**: 1000

- What it does: Cuts off meaningless values where the stress is almost zero.
- Change it: code only
- Wrong if: A part loaded by its own weight only: the smallest safety factor reads exactly 1000 and may be higher.
- Shows by trying: yes. Behind it: Seen in a gravity run. The 1000 is a choice.
- Set in: src/fea/results/derive.py: SAFETY_FACTOR_CAP (row `safety-factor-cap`)

**Hints before the run that a linear study is not enough**: stress above yield; deflection above half the section depth; compression above 0.1 x the Euler load at slenderness above 20; unit slip suspected above 10 x or below 1e-6 x yield

- What it does: Estimates the part as a beam before the run and speaks up in clear cases.
- Change it: Nothing to override: these only warn. The limits: code only.
- Wrong if: Local peaks above yield and shapes that are no beam: no hint; look at the safety factor of the result.
- Shows by trying: no. Behind it: none: a guess (hand formulas)
- Set in: src/fea/studies/preflight.py: yield_ratio_nonlinear, large_deflection_ratio, buckling_load_ratio, buckling_slenderness, far_stress_ratio, tiny_stress_ratio (row `linear-study-suspect-limits`)

**Plausible material values**: Young's modulus 1e5 to 1.2e12 Pa, density 5 to 23,000 kg/m³, Poisson ratio 0 to 0.495, conductivity 0.01 to 2,500 W/(m K), expansion 1e-7 to 3e-4 1/K, wave speed 10 to 20,000 m/s

- What it does: Catches a density in g/cm³ or a modulus in GPa typed as a bare number.
- Change it: Give material values with units. The ranges: code only.
- Wrong if: Unusual materials; a wrong value inside the range is not noticed.
- Shows by trying: yes. Behind it: none: a guess (range of known materials)
- Set in: src/fea/studies/preflight.py: youngs_modulus_range, density_range, poisson_range, conductivity_range, expansion_range, wave_speed_range (row `material-value-ranges`)

**Limits of the check before an event or a long run**: warns above 1,000,000 time steps, 10,000 stored times, friction 1.5, damping 10 x critical, start speed 0.3 x wave speed, wall 10 part sizes away, below 1 wave crossing; contact stiffness outside 0.005 to 1; more than 20 million elements

- What it does: Catches slips in units and runs that would take days.
- Change it: code only
- Wrong if: Long events on small elements: the warning is right about the time, not about the physics.
- Shows by trying: yes. Behind it: none: a guess (contact stiffness 0.01, 0.05 and 0.2 were measured; 3 was tried and warns)
- Set in: src/fea/studies/preflight.py: explicit_max_increments, time_steps_max, output_states_max, friction_max, damping_ratio_max, start_speed_ratio_max, wall_gap_ratio_max, event_crossings_min, contact_penalty_range, mesh_elements_max (row `prerun-event-limits`)

**Loosest tolerances before the check warns**: linear solve 1e-6, nonlinear force 0.05, nonlinear correction 0.1, buckling 1e-3

- What it does: Warns that an answer may not be solved far enough.
- Change it: code only
- Wrong if: Never dangerous: they only warn.
- Shows by trying: yes. Behind it: none: a guess (at 0.5 loads and reactions of a test bar no longer matched)
- Set in: src/fea/studies/preflight.py: solver_tolerance_max, residual_tolerance_max, correction_tolerance_max, buckling_accuracy_max (row `prerun-tolerance-limits`)

**Running past a failed check**: nothing is overridden

- What it does: Lets you go on where the check is wrong for your case.
- Change it: Say "I know, run it anyway". Field: study.run override_checks=["temperature_plausible"] (tried; the result names it). Not possible for a missing material, a loose part or a refused setting.
- Wrong if: Claude sets it without asking you; the result then carries the overridden check.
- Shows by trying: yes. Behind it: Tried with a bare 25 as reference temperature.
- Set in: src/fea/commands/study.py: override_checks (row `override-checks`)

### Loads, start values and temperatures (7)

**A temperature written without a unit**: is kelvin: 25 means 25 K; blocked or warned below 173.15 K; warned from 173.15 to 253.15 K; from there to 2,000 K a note without a warning

- What it does: Reads every bare number in SI units and points out the cold ones.
- Change it: Always write the unit: "25 degC". For real cold work: study.run override_checks=["temperature_plausible"]. The limits: code only.
- Wrong if: 260 or 300 typed as a bare number and meant in degrees Celsius: solved as -13 and 27 degC; a note before the run and the card show the value in degC.
- Shows by trying: no. Behind it: Tried: 25 blocks when it enters the solve, 200 warns, 260 and 300 pass.
- Set in: src/fea/core/units.py: Temperature; src/fea/studies/preflight.py: cold_temperature, cool_temperature_range, temperature_range (row `bare-temperature-number`)

**Temperature without thermal stress, and start temperature of a warm-up**: 20 degC (293.15 K) for both

- What it does: Thermal expansion counts from the first; a transient heat study starts from the second.
- Change it: Say "the part is stress-free at 150 degC". Field: reference_temperature="150 degC", thermal_options={"initial_temperature": "60 degC"} (tried).
- Wrong if: Soldered, cast, cured, welded or shrink-fitted parts: they are stress-free when hot.
- Shows by trying: no. Behind it: none: a guess. Steel: about 2.5 MPa per degree held in one direction, 6.3 held in all (by formula).
- Set in: src/fea/core/study.py: reference_temperature, initial_temperature (row `reference-temperature`)

**Load without a time course in an event**: full size from the first moment

- What it does: Decides whether a load hits or grows.
- Change it: Say "raise the force from 0 to full in 2 ms". Field: amplitudes=[...] and the name of it in the load.
- Wrong if: Loads that grow slowly: a sudden load shakes the part to about twice the static stress.
- Shows by trying: yes. Behind it: The check before the run warns (sudden_load, tried). The factor 2 is theory.
- Set in: src/fea/core/study.py: amplitude, Amplitude (row `load-from-time-zero`)

**Speed of bodies at the start of an event**: none: bodies start at rest

- What it does: Gives the speed of a drop or an impact.
- Change it: Say "it hits the floor at 3 m/s". Field: initial_velocity=[{"velocity": [0, 0, "-3 m/s"]}], also with study.update now.
- Wrong if: Always for a drop: height h gives sqrt(2 g h).
- Shows by trying: yes. Behind it: Impact benchmarks used it.
- Set in: src/fea/core/study.py: initial_velocity (row `start-velocity`)

**Heat across touching parts**: perfect: no resistance, and no input for one

- What it does: Lets heat pass from part to part without a temperature jump.
- Change it: Draw a thin layer (paste, glue) as its own body and give it a material with the right conductivity. Otherwise code only.
- Wrong if: A chip under a heat sink, bolted joints: the hot side comes out too cool.
- Shows by trying: no. Behind it: none: a guess (row on the card)
- Set in: src/fea/studies/assumptions.py: perfect_thermal_contact (row `thermal-contact-resistance`)

**Time steps of a warm-up or cool-down**: duration / 100, every step stored

- What it does: Sets how finely the temperature is followed in time.
- Change it: Say "use 5 s steps and store every 20 s". Field: transient={"initial_increment": "5 s", "output_interval": "20 s"} (tried).
- Wrong if: A fast start in a long run, or a short heat pulse: the first steps are too coarse.
- Shows by trying: no. Behind it: none: a guess. The card only says that the step was chosen by the solver.
- Set in: src/fea/fem/thermal.py: DEFAULT_TRANSIENT_STEPS; src/fea/core/study.py: initial_increment, output_interval (row `transient-heat-steps`)

**Acceleration on all bodies in an explicit event**: none

- What it does: Acts like gravity in any direction, for a shaken base.
- Change it: Say "shake it with 50 m/s² along X". Field: solver={"extra": {"explicit_body_acceleration": [{"acceleration": [50, 0, 0]}]}}, with an amplitude name for a time course.
- Wrong if: A shock test: without it nothing moves the part.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/explicit/extras.py: explicit_body_acceleration (row `shaken-base`)

### Events (drops, impacts, slow events) (13)

**Which solver runs an event**: implicit (CalculiX)

- What it does: implicit: few large steps, for slow events. explicit: thousands of tiny steps on the GPU, for drops and hits.
- Change it: Say "it is an impact, use the explicit solver". Field: transient={"scheme": "explicit"} (tried).
- Wrong if: Impacts, drops, walls and contact between everything: use explicit. Long slow events: keep implicit.
- Shows by trying: yes. Behind it: All impact benchmarks ran with explicit; CalculiX impacts with contact took minutes on a coarse mesh.
- Set in: src/fea/core/study.py: scheme (row `event-time-scheme`)

**Share of the largest stable time step (explicit)**: 0.9

- What it does: Keeps an explicit run stable.
- Change it: Say "halve the time step". Field: solver={"extra": {"explicit_dt_safety": 0.45}} (0.6 tried).
- Wrong if: You expect a firm rebound of a loose part after many hits: a smaller step does not cure the scatter.
- Shows by trying: no. Behind it: A cube rattling between two walls (tests/studies/test_loose_rebound.py). An unstable run stops by itself.
- Set in: src/fea/explicit/extras.py: explicit_dt_safety (row `time-step-safety`)

**Energy error that warns or stops an explicit run**: warns above 1 %, stops at 5 % of the largest energy

- What it does: Stops a run in which energy appears from nowhere.
- Change it: Field: solver={"extra": {"explicit_energy_balance_limit": 0.02}} (tried). The 1 %: code only. Not read by CalculiX events, and the result says so.
- Wrong if: Raised: a faulty run goes on to the end. Lowered: long rattling runs stop early.
- Shows by trying: yes. Behind it: Good runs: 0.13 % (Taylor bar), 0.013 % (bar on a wall); a sharp wave shows 4.4 % ripple without being wrong.
- Set in: src/fea/explicit/extras.py: explicit_energy_balance_limit; src/fea/explicit/study.py: ENERGY_BALANCE_PASS (row `energy-balance-stop`)

**Warning and stop when elements get crushed**: warns when the time step falls below 0.1 of its start value, stops below 0.001

- What it does: Ends a run whose elements are squeezed flat.
- Change it: code only
- Wrong if: Real crushing to a thin layer.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/explicit/study.py: TIME_STEP_DROP_WARN; src/fea/explicit/options.py: DEFAULT_DT_COLLAPSE_FRACTION (row `time-step-drop`)

**How often stress and displacement of an event are stored**: duration / 20 (21 times with the start); at most 8 GB for an explicit event

- What it does: The highest stress of an event is the highest of these stored times.
- Change it: Say "store it every 2 µs". Field: transient={"output_interval": "2 us"} (tried).
- Wrong if: Short blows: the peak falls between two times and reads too low; the card says how many times were stored.
- Shows by trying: no. Behind it: none: a guess (how much is missed was not measured)
- Set in: src/fea/core/study.py: output_interval; src/fea/explicit/study_plan.py: DEFAULT_OUTPUT_STEPS, MAX_OUTPUT_BYTES; src/fea/ccx/extras.py: ccx_output_frames (row `output-interval`)

**How often contact force and energy are recorded**: duration / 1000 with contact, / 200 without, at least 10 time steps apart

- What it does: Sets how fine the force curve is; the impulse is summed in every step.
- Change it: Field: solver={"extra": {"explicit_energy_interval": 1e-7}} (s).
- Wrong if: Hits shorter than about 1 % of the event: the force peak reads low.
- Shows by trying: no. Behind it: none: a guess
- Set in: src/fea/explicit/extras.py: explicit_energy_interval; src/fea/explicit/study_plan.py: CONTACT_ENERGY_RECORDS, DEFAULT_ENERGY_RECORDS, DEFAULT_ENERGY_MIN_STEPS (row `contact-record-interval`)

**Damping in events**: none (0 for both)

- What it does: Makes vibration die out.
- Change it: Say "add mass damping of 200 per second" (2 % at 800 Hz). Field: transient={"rayleigh_alpha": 200} in 1/s, or rayleigh_beta in s with the implicit solver only (both tried).
- Wrong if: Long events: real parts ring less. Too much alpha also brakes free fall and sliding.
- Shows by trying: no. Behind it: alpha 2,500 1/s braked a sliding block to 1 % of its way. The right value depends on your joints.
- Set in: src/fea/core/study.py: rayleigh_alpha, rayleigh_beta (row `damping`)

**Smoothing of shock waves (bulk viscosity)**: 0.06 linear, 1.2 quadratic

- What it does: Spreads a sharp stress wave over a few elements.
- Change it: Field: solver={"extra": {"explicit_bulk_viscosity": [0.1, 1.5]}} (tried); [0, 0] switches it off.
- Wrong if: You read the peak of a sharp stress wave: it changes with this value.
- Shows by trying: no. Behind it: Overshoot 18.5 % with it, 29 % without; it costs 5.8 % of the time step.
- Set in: src/fea/explicit/extras.py: explicit_bulk_viscosity (row `shock-smoothing`)

**Number precision in explicit events**: single for forces and stress, double for motion and energy sums

- What it does: Single precision runs faster on the graphics card.
- Change it: Say "run the event in double precision". Field: solver={"precision": "double"} (tried); "emulated" leaves it in single.
- Wrong if: Very long events or very small motions on large parts.
- Shows by trying: no. Behind it: Impact benchmarks passed in single (scratch/explicit/REPORT.md). The card names the precision.
- Set in: src/fea/core/study.py: precision (row `event-precision`)

**Material law in explicit events**: auto: from yield data and large deformation; a yield strength without a curve is perfectly plastic

- What it does: Decides whether a struck part yields.
- Change it: Field: solver={"extra": {"explicit_material_model": "linear"}}, or nonlinear={"plasticity": false}.
- Wrong if: Fast impacts: metals get stronger with speed, which the app does not know.
- Shows by trying: no. Behind it: Taylor bar -0.75 % (limit 1 %).
- Set in: src/fea/explicit/extras.py: explicit_material_model (row `event-material-model`)

**Extra mass in small elements to run faster**: off in a dynamic event; warns above 2 % added mass

- What it does: Makes the smallest elements heavier so that larger steps are stable.
- Change it: Field: solver={"extra": {"explicit_mass_scaling_dt": 2e-8}} (wished time step in s).
- Wrong if: Impacts: more than a few percent of extra mass changes the hit.
- Shows by trying: yes. Behind it: none: a guess (the added mass is reported)
- Set in: src/fea/explicit/extras.py: explicit_mass_scaling_dt; src/fea/explicit/study.py: MASS_ADDED_WARN; src/fea/ccx/extras.py: ccx_explicit_min_increment (row `mass-scaling`)

**Steps of a slow event on the explicit solver**: 50,000 (mass is raised to get there); energy of motion warns above 5 %, fails above 10 %

- What it does: Sets how gently a slow event is run.
- Change it: Say "10,000 steps are enough". Field: solver={"extra": {"explicit_quasi_static_steps": 10000}} (5,000 tried: the check failed in that case). No effect together with explicit_mass_scaling_dt.
- Wrong if: Slender parts that swing slowly: more steps.
- Shows by trying: yes. Behind it: 10,000 steps: stress within 0.1 %; 1,000 steps: 3.5 % energy of motion; 100 steps fail.
- Set in: src/fea/explicit/extras.py: explicit_quasi_static_steps; src/fea/explicit/study.py: KINETIC_SHARE_PASS, KINETIC_SHARE_FAIL (row `quasi-static-steps`)

**Pressure on a face that turns during an explicit event**: refused with pressure = auto

- What it does: The explicit solver cannot turn a pressure with the surface, so it asks.
- Change it: Say "keep the pressure in its first direction". Field: nonlinear={"pressure": "dead"} (explicit solver; CalculiX refuses dead with large deformation).
- Wrong if: dead on a part that turns a lot: the push goes the wrong way.
- Shows by trying: yes. Behind it: none: a guess (the run stops and names the setting)
- Set in: src/fea/core/study.py: pressure; src/fea/explicit/study_plan.py: PRESSURE_KEY (row `pressure-in-large-motion`)

### Contact in events (14)

**Kind of a contact when none is named**: bonded (glued)

- What it does: Joins two faces, or lets them slide and open.
- Change it: Say "they slide with friction 0.2". Field: contacts=[{"kind": "frictional", "friction": 0.2, "faces_a": ..., "faces_b": ...}], with a mesh made with conformal_interfaces=false.
- Wrong if: Any joint that is not glued or welded.
- Shows by trying: yes. Behind it: none: a guess (the card names each contact and its kind)
- Set in: src/fea/core/study.py: Contact, kind (row `contact-kind`)

**Friction between parts and on walls**: 0 (no friction)

- What it does: One coefficient for sticking and sliding.
- Change it: Say "friction 0.15 everywhere". Field: contacts[...].friction with kind "frictional", rigid_walls[...].friction (0.3 tried), general_contact={"friction": 0.15}; study.update takes all three now.
- Wrong if: Nearly always for metals (0.1 to 0.3): without it parts slide away. Above 0.3 a soft block slides too far.
- Shows by trying: no. Behind it: Sliding from rest goes too far by 0.9 % at 0.2, 1.6 % at 0.3, 4.6 % at 0.4, 15 % at 0.5 (scratch/explicit_contact/REPORT.md).
- Set in: src/fea/core/study.py: friction (row `friction-coefficient`)

**Friction from which the card warns of chatter**: 0.3

- What it does: Adds a line to the card: an undamped block can shake itself along.
- Change it: code only
- Wrong if: Slow sliding at high friction; drops and hits are hardly affected.
- Shows by trying: yes. Behind it: At 0.5 about 11 of the 15 % are real vibration, about 4 come from the soft contact.
- Set in: src/fea/explicit/study_contact.py: CHATTER_FRICTION (row `high-friction-note`)

**Contact stiffness (explicit)**: 0.05 of the stiffness of the elements behind the surface

- What it does: Sets how far touching parts sink into each other.
- Change it: Say "make the contact stiffer". Field: solver={"extra": {"explicit_contact_penalty": 0.1}} (tried). For one wall: "penalty" in explicit_rigid_walls.
- Wrong if: Many layers pressed together: each joint gives like 0.8 to 0.9 extra element layers. Above 0.2 loose parts gain energy.
- Shows by trying: no. Behind it: 59 of 60 impact targets passed with it. Rebound energy of a loose mass +6.5 % at 0.05, +71 % at 0.2.
- Set in: src/fea/explicit/extras.py: explicit_contact_penalty (row `contact-penalty`)

**Contact at mesh nodes or at points on the surface**: nodes

- What it does: nodes: good force, bounce and sliding. points: good stress at the contact.
- Change it: Say "I need the stress at the contact". Field: solver={"extra": {"explicit_contact_scheme": "points"}} (tried).
- Wrong if: You read the stress right at a contact with nodes: too low, and lower with a finer mesh. With friction keep nodes.
- Shows by trying: no. Behind it: Against Hertz, three meshes: nodes -3, -7, -17 %; points -0.9, +1.3, -0.7 %. Points slide 3.4 times too fast near the friction angle.
- Set in: src/fea/explicit/extras.py: explicit_contact_scheme (row `contact-method`)

**Parts that overlap at the start of an event**: refused above 1e-5 of the facet size

- What it does: Stops a start position that would throw the parts apart.
- Change it: Say "treat the overlap as touching". Field: solver={"extra": {"explicit_contact_initial_penetration": "offset"}} (or "allow").
- Wrong if: A press fit: offset ignores it, allow starts with the full force at once.
- Shows by trying: yes. Behind it: A bar 5 mm inside a wall was thrown 0.18 m in 50 µs with allow.
- Set in: src/fea/explicit/extras.py: explicit_contact_initial_penetration, explicit_contact_initial_penetration_tolerance (row `start-overlap`)

**Depth at which contact lets a node go**: half the height of the element behind the surface (walls: never)

- What it does: Keeps a node that is far inside from being thrown out with a huge force.
- Change it: Field: solver={"extra": {"explicit_contact_max_penetration": 0.8}}.
- Wrong if: Very fast or heavy hits on coarse meshes: nodes pass through, and the check contact_released counts them.
- Shows by trying: yes. Behind it: none: a guess (no other value was measured)
- Set in: src/fea/explicit/extras.py: explicit_contact_max_penetration (row `release-depth`)

**Stiffness of a sticking contact (explicit)**: 1.0 x the contact stiffness

- What it does: Holds a stuck surface with a spring, so it creeps a tiny bit.
- Change it: Field: solver={"extra": {"explicit_contact_friction_stiffness": 0.5}}.
- Wrong if: Tiny slip matters (fretting).
- Shows by trying: no. Behind it: none: a guess
- Set in: src/fea/explicit/extras.py: explicit_contact_friction_stiffness (row `friction-stick-stiffness`)

**Search for contact partners (explicit)**: margin 0.25 of the smallest contact element, speed factor 4, 32 faces per node

- What it does: Decides how far around a node the program looks for faces.
- Change it: Field: solver={"extra": {"explicit_contact_max_candidates": 64}}.
- Wrong if: Very uneven meshes at the contact; a full list is reported.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/explicit/extras.py: explicit_contact_search_margin, explicit_contact_search_speed_factor, explicit_contact_max_candidates (row `contact-search`)

**Warning: parts sink in too deep**: above 10 % of the smallest element

- What it does: Shows when the contact is too soft for the load.
- Change it: code only (to sink in less: explicit_contact_penalty)
- Wrong if: One tiny element somewhere makes it strict; large elements make it lenient.
- Shows by trying: yes. Behind it: none: a guess (the depth is always stated)
- Set in: src/fea/explicit/study_contact.py: PENETRATION_PASS (row `penetration-warning`)

**Warning: contact creates or loses energy**: above 1 % of the largest energy

- What it does: Shows rattling that pumps energy into or out of the parts.
- Change it: code only (to improve it: a smaller explicit_dt_safety)
- Wrong if: Long events with many hits: a warning at 1 to 3 % is usual.
- Shows by trying: yes. Behind it: -0.1 % between free blocks; 42 hits between two walls lost 0.8 %, without smoothing 2.3 %.
- Set in: src/fea/explicit/study_contact.py: CONTACT_ENERGY_PASS (row `contact-energy-warning`)

**Warning: contact makes the run slow**: when contact leaves less than 80 % of the time step

- What it does: Points out a contact stiffness that costs time.
- Change it: code only
- Wrong if: Never for the result, only for the run time.
- Shows by trying: yes. Behind it: At 0.05 contact costs about 2.5 % with a wall and 7 % between parts.
- Set in: src/fea/explicit/study_contact.py: CONTACT_STEP_PASS (row `contact-step-warning`)

**Warning: edges cut through each other**: deeper than 2 % of an element edge and twice the contact depth, looked for at the stored times only

- What it does: Reports sharp edges that pass through each other between their nodes.
- Change it: Look more often: transient.output_interval. The 2 %: code only.
- Wrong if: Edge-on-edge hits: up to a quarter of an element of overlap without any force.
- Shows by trying: no. Behind it: Overlap up to 0.25 of an edge with nodes, 0.144 with points.
- Set in: src/fea/explicit/contact_gaps.py: CROSSED_SHARE (row `crossed-edges-warning`)

**Stacked parts with the same outline in contact between everything**: their edge nodes carry nothing; reported within 2 % of an element edge beside and 1 element apart, for edges sharper than 30 degrees

- What it does: Names joints that come out softer than they are.
- Change it: Say "make a contact pair of the two faces": contacts=[...] instead of general_contact, or solver.extra explicit_contact_scheme="points".
- Wrong if: Stacks of equal blocks or plates.
- Shows by trying: yes. Behind it: Stacked cubes: 7.16 µm with general contact, 6.72 with a pair, 6.04 exact.
- Set in: src/fea/explicit/contact_gaps.py: FLUSH_OFFSET, FLUSH_GAP, SHARP_ANGLE (row `flush-edges-general-contact`)

### Cooling (15)

**Cooling by formulas instead of an air flow simulation**: published formulas; the air flow is not solved

- What it does: Takes the heat that leaves each face from handbook formulas.
- Change it: For one face: "use 25 W/(m² K) there" (a convection condition of your own). A flow solver: code only.
- Wrong if: A closed box, warm neighbours, air that is already heated, a jet: the part is really hotter or cooler than stated.
- Shows by trying: no. Behind it: One published heat sink: 0.442 against 0.433 K/W (2.1 % high) (scratch/cooling/REPORT.md).
- Set in: src/fea/cooling/model.py: surface_from_face; src/fea/cooling/correlations.py: UNCERTAINTY (row `cooling-method`)

**Air speed**: none: still air

- What it does: Switches from still air to a fan.
- Change it: Say "a fan blows 2 m/s along X between the fins". Field: environment={"velocity": ["2 m/s", 0, 0]} (tried).
- Wrong if: You give the speed in front of the heat sink: much of that air passes beside the fins, so the part is really hotter.
- Shows by trying: no. Behind it: Example: 63.2 degC in still air, 40.0 degC at 2 m/s. The card says the full speed is used between the fins.
- Set in: src/fea/core/study.py: velocity (row `fan-speed`)

**Air temperature, air pressure and surroundings**: 20 degC, 101,325 Pa, surroundings as warm as the air

- What it does: Sets what the part gives its heat to.
- Change it: Say "40 degC air at 2,000 m height". Field: environment={"air_temperature": "40 degC", "pressure": "80 kPa", "surroundings_temperature": "30 degC"} (tried).
- Wrong if: Inside a cabinet or outdoors in the sun: one degree of air is about one degree of part.
- Shows by trying: no. Behind it: none: a guess (listed on the card)
- Set in: src/fea/core/study.py: air_temperature, pressure, surroundings_temperature (row `ambient-air`)

**Direction of gravity**: -Z of the CAD model, 9.80665 m/s²

- What it does: Decides which faces are tops and sides and whether fins stand or lie; as a load, where the weight pulls.
- Change it: Say "it is mounted with Y up". Field: environment={"gravity": [0, -9.80665, 0]} (tried); as a load: {"kind": "gravity", "acceleration": [0, -9.80665, 0]}.
- Wrong if: The part is drawn another way up than it is mounted.
- Shows by trying: no. Behind it: Same fins: 1.33 K/W standing, 1.53 K/W lying. The card says that down is -Z.
- Set in: src/fea/core/study.py: gravity, acceleration (row `which-way-is-down`)

**Heat radiated from the surface**: none: radiation is left out

- What it does: Adds radiation from the cooled faces.
- Change it: Say "it is anodised" (about 0.85; paint and plastic 0.9, bare polished metal 0.05 to 0.1). Field: environment={"emissivity": 0.85} (tried).
- Wrong if: Painted or anodised parts in still air: without it they come out far too hot (the safe side).
- Shows by trying: yes. Behind it: Plate with 12 W: 92.8 degC without, 61.7 degC with 0.85. Warned before the run in still air. Radiation given twice is refused now.
- Set in: src/fea/core/study.py: emissivity (row `emissivity`)

**How much of the surroundings a radiating face sees**: 1.0; between fins computed from their shape

- What it does: Reduces radiation of faces that look at other warm parts.
- Change it: Say "that face sees only half of the room". Field: thermal=[{"kind": "radiation", "view_factor": 0.5, ...}] (tried). In a cooling study: leave environment.emissivity out and give the faces such a condition.
- Wrong if: Faces that look at a hot neighbour: they are cooled too much.
- Shows by trying: no. Behind it: none: a guess for your part (1 is exact in the open)
- Set in: src/fea/core/study.py: view_factor; src/fea/cooling/gaps.py: box_opening_view_factor (row `view-factor`)

**Which faces give heat to the air**: every outer face without a heat condition of its own; not the inside of holes and closed cavities

- What it does: Decides where cooling acts.
- Change it: Say "only the top and the fins are cooled". Field: environment={"faces": ...}.
- Wrong if: The bottom sits on a board or a wall: it is cooled as if in free air.
- Shows by trying: no. Behind it: none: a guess (the card lists the rule)
- Set in: src/fea/core/study.py: faces; src/fea/cooling/model.py: holes (row `cooled-faces`)

**Cooling with air or water**: air

- What it does: Picks the fluid data of the formulas.
- Change it: Say "it is in water". Field: environment={"fluid": "water"} (tried).
- Wrong if: Oil, glycol or boiling: there is no other fluid.
- Shows by trying: yes. Behind it: Fluid data from published tables (scratch/cooling/REPORT.md).
- Set in: src/fea/core/study.py: fluid (row `cooling-fluid`)

**Cooling between fins that lie flat or are closed at an end**: 2/3 of an open channel, plus or minus 50 %

- What it does: Reduces cooling where warm air cannot rise freely.
- Change it: For one part: a convection condition of your own on those faces. The factor: code only.
- Wrong if: Deep narrow gaps that lie flat: the real cooling may be much weaker.
- Shows by trying: no. Behind it: none: a guess (the open channel is the upper limit and the top of the band)
- Set in: src/fea/cooling/model.py: BLOCKED_GAP_SHARE, BLOCKED_GAP_UNCERTAINTY (row `flat-or-closed-gap-factor`)

**Which gaps count as fins**: flat faces within 5 degrees of the CAD axes that overlap by half; a side is closed when half of it is covered

- What it does: Finds straight plate fins and gives them the cooling of a channel.
- Change it: For one part: a convection condition of your own on the fins. The rules: code only.
- Wrong if: Pin, round or tilted fins: they count as open faces, so the part comes out too cool.
- Shows by trying: no. Behind it: Straight fins only, on one published heat sink. The card gives the number of faces found.
- Set in: src/fea/cooling/gaps.py: AXIS_TOLERANCE_DEG, MIN_OVERLAP, MIN_CLOSED (row `gap-detection`)

**Where the air flow along a face turns turbulent**: Reynolds number 5e5; the check before the run warns outside 2e4 to 4e6

- What it does: Sets where cooling along a flat face steps up.
- Change it: Say "the fan air is rough". Field: environment={"critical_reynolds": 1e5} (3e5 tried).
- Wrong if: Rough fan air: real cooling is better than stated (the safe side).
- Shows by trying: no. Behind it: Textbook value for calm flow; at 1e5 a face with Reynolds number 3e5 gets about twice the cooling (by formula).
- Set in: src/fea/core/study.py: critical_reynolds; src/fea/studies/preflight.py: critical_reynolds_range (row `turbulence-onset`)

**Stated accuracy of the cooling formulas**: 10 to 35 % by formula; 50 % where air strikes a face, 40 % on curved faces; warns above 35 % or when the band passes 25 % of the temperature rise

- What it does: Becomes the plus or minus of the hottest temperature.
- Change it: Leave the band out: solver={"extra": {"film_band": false}} (tried). The shares: code only.
- Wrong if: The shares are too small: the band is too narrow and nothing says so. For a rating, measure one part.
- Shows by trying: no. Behind it: Mostly judgement; one published heat sink was 2.1 % off. Example bands: 38.6 to 41.7 degC with a fan, 56.8 to 72.7 in still air.
- Set in: src/fea/cooling/correlations.py: UNCERTAINTY; src/fea/cooling/model.py: STRUCK_FACE_UNCERTAINTY, CURVED_FACE_UNCERTAINTY; src/fea/cooling/study.py: FILM_UNCERTAINTY_WARN, BAND_SHARE_WARN (row `film-uncertainty`)

**Rules for tilted plates and for fan plus natural cooling**: along the face within 30 degrees; tilted from 10 to 80 degrees; both kinds mixed for Richardson number 0.1 to 10 with power 3; opposing flows never below 0.75 of the stronger one; round parts need 45 % of the circle

- What it does: Choose the formula for each face.
- Change it: code only
- Wrong if: Weak fans (below about 0.5 m/s) and tilted parts: the result depends on them.
- Shows by trying: no. Behind it: none: a guess
- Set in: src/fea/cooling/model.py: PARALLEL_FLOW_LIMIT_DEG, INCLINED_BAND_DEG, MIXED_RICHARDSON, MIXED_EXPONENT, OPPOSING_FLOOR, MIN_CYLINDER_COVERAGE (row `cooling-mixing-rules`)

**When the cooling values count as settled**: 0.05 K between two updates, at most 50, 0.8 of each change passed on

- What it does: Repeats the solve until surface temperature and cooling fit together.
- Change it: Field: solver={"extra": {"film_tolerance": 0.01, "film_relaxation": 0.5}} (tried).
- Wrong if: A run that does not settle: lower film_relaxation.
- Shows by trying: yes. Behind it: Settles in a few updates in all tried cases.
- Set in: src/fea/cooling/extras.py: film_tolerance, film_max_iterations, film_relaxation (row `film-iteration`)

**Plausible air and water values**: air 250 to 1,000 K and 1 kPa to 1 MPa, water 274 to 373 K, speed up to 50 m/s

- What it does: Warns when the formulas do not cover the input.
- Change it: code only
- Wrong if: Vacuum or high altitude: below 1 kPa the formulas do not hold.
- Shows by trying: yes. Behind it: Range of the fluid data (scratch/cooling/REPORT.md); the 50 m/s is a guess.
- Set in: src/fea/studies/preflight.py: air_temperature_range, air_pressure_range, water_temperature_range, fluid_speed_max (row `cooling-input-ranges`)

### Pictures (4)

**Exaggeration of the deformed shape**: automatic: the largest motion is drawn at 4 to 10 % of the part size

- What it does: Makes small deflections visible.
- Change it: Say "show it at true scale". Field: render.field deformation_scale=1 (20 tried; 0 = not deformed).
- Wrong if: You judge clearances by eye: the shape is bent far more than in reality.
- Shows by trying: yes. Behind it: none: a guess (common practice; the factor is on the picture)
- Set in: src/fea/viz/render.py: AUTO_DEFORMATION_FRACTION; src/fea/commands/render.py: deformation_scale (row `deformed-shape-scale`)

**Colours and colour range**: 10 bands from smallest to largest value; viridis, or blue-grey-red for signed values

- What it does: Turns values into colours.
- Change it: Say "same colour scale for both runs" or "colours from 0 to 200 MPa". Field: render.field value_range=[0, 2e8] in SI numbers (tried); not for mode shapes. Bands and colours: render.field bands=20 (or "continuous"), colormap="cividis".
- Wrong if: Two pictures with automatic ranges: equal colours are not equal stress; a note names a range for both.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/viz/style.py: DEFAULT_BANDS, SEQUENTIAL, DIVERGING; src/fea/commands/render.py: value_range, bands, colormap (row `colour-scale`)

**Picture size and number of labelled faces**: results 1280 x 960, parts 1600 x 1200, mode shapes 800 x 600 with 12 frames; the 40 largest faces get a number

- What it does: Sets how much can be read off a picture.
- Change it: Say "number 80 faces" or "a larger picture". Field: geometry.render max_labels=80 (5 tried), width, height.
- Wrong if: Parts with hundreds of faces: use geometry.highlight for the face you mean.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/commands/render.py: PICTURE_SIZE, ANIMATION_SIZE, ANIMATION_FRAMES; src/fea/commands/geometry.py: MAX_LABELS, SHEET_SIZE (row `picture-size-and-face-numbers`)

**Time limits for pictures and exports**: result pictures: 60 s waiting, 120 s drawing; export 300 s; pictures of parts, meshes and modes: none

- What it does: Gives up on a picture that hangs; the stored result stays.
- Change it: code only
- Wrong if: Very large models on a busy machine.
- Shows by trying: yes. Behind it: 535,000 nodes: 1.96 s the first time, 0.47 s after.
- Set in: src/fea/viz/helper.py: QUEUE_WAIT_S, REQUEST_TIMEOUT_S; src/fea/commands/results.py: EXPORT_TIMEOUT_S (row `picture-time-limits`)

### Engine and machine (11)

**Which graphics card computes**: the cards without a monitor, or the only card of the machine; a named card that does not exist: the engine does not start

- What it does: Keeps the card with the monitor free where there is a second one.
- Change it: Set FEA_GPU_DEVICE=0 (or "none"), or gpu_device = 0 in machine.toml, and restart the engine (tried). gpu_lanes, when set, decides instead.
- Wrong if: You plug the monitor into the other card: the jobs change cards. Results do not depend on it.
- Shows by trying: yes. Behind it: Tried 0, none, a word (refused) and 9: system.settings names the card that jobs use.
- Set in: src/fea/core/config.py: gpu_device, gpu_lanes; src/fea/engine/scheduler.py: card_rule, default_lanes (row `gpu-choice-and-missing-card`)

**Jobs at the same time, and threads per job**: 4 CPU jobs with 16 threads each and 1 GPU job with 8 threads

- What it does: Splits the processor between jobs (at most 8 jobs, 8 GiB each, 16 GiB kept free).
- Change it: Set FEA_CPU_THREADS=32, FEA_CPU_LANES=2 or FEA_LANE_THREADS=8 and restart the engine (threads 4 tried).
- Wrong if: One very large CPU job: fewer, wider lanes. Results do not depend on it.
- Shows by trying: yes. Behind it: none: a guess (made for 64 cores and 128 GB; works the same with 64 cores and 256 GB)
- Set in: src/fea/core/config.py: cpu_threads, cpu_lanes, lane_threads; src/fea/engine/scheduler.py: GPU_LANE_THREADS, MAX_CPU_LANES, MIN_LANE_MEMORY_BYTES, RESERVED_MEMORY_BYTES (row `cpu-lanes-and-threads`)

**Memory and time limit of one job**: none (meshing: 1 hour)

- What it does: Would stop a job that eats the machine.
- Change it: Say "stop that job". For one job: job.limit, or --job-time-limit and --job-memory-limit on the command line. For every job: FEA_LANE_MEMORY_GB=60 or FEA_JOB_TIME_LIMIT_S=7200 and restart.
- Wrong if: Huge models: the desktop may stall.
- Shows by trying: yes. Behind it: A former cap of 28 GB stopped solves that the machine could do.
- Set in: src/fea/core/config.py: lane_memory_gb; src/fea/engine/limits.py: TIME_LIMIT_KEY (row `job-memory-and-time-limits`)

**Jobs that need the whole machine**: not used by any command; such a job would wait its turn

- What it does: Would run one job alone.
- Change it: code only
- Wrong if: Nothing uses it today.
- Shows by trying: no. Behind it: none: a guess
- Set in: src/fea/engine/scheduler.py: EXCLUSIVE_WAITS_ITS_TURN (row `whole-machine-jobs`)

**Idle solvers, GPU warm-up and waiting jobs after a restart**: idle solvers close after 300 s; no warm-up; waiting jobs start again after a restart

- What it does: Saves memory and keeps jobs that were waiting.
- Change it: code only
- Wrong if: You restarted to get rid of the waiting jobs: cancel them first.
- Shows by trying: yes. Behind it: Warm-up did not make jobs faster (4.9 to 5.2 s with it, 4.6 to 5.1 s without).
- Set in: src/fea/engine/local.py: POOLED_SOLVER_IDLE_SECONDS; src/fea/engine/worker.py: GPU_WARM_UP; src/fea/engine/service.py: QUEUED_ON_RESTART (row `idle-solvers-warm-up-and-restart`)

**Time a cancelled job gets to stop**: 5 s, at engine stop 2 s

- What it does: Lets a job clean up before it is ended by force.
- Change it: code only
- Wrong if: Never for a result: a stored result is complete or not there.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/engine/scheduler.py: CANCEL_GRACE_SECONDS, STOP_GRACE_SECONDS (row `cancel-time`)

**Address of the engine**: port 47815, this computer only, no encryption, requests up to 32 MiB

- What it does: Lets Claude and the command line reach the engine.
- Change it: fea serve --port 47820, or FEA_ENGINE_PORT (tried with my own port). .mcp.json must name the same port. The others: code only.
- Wrong if: The port is taken by another program: the start says so.
- Shows by trying: yes. Behind it: Used in every trial of this check.
- Set in: src/fea/interfaces/server.py: DEFAULT_PORT; src/fea/interfaces/http.py: MAX_BODY_BYTES (row `port-and-network-access`)

**Where parts, meshes and results are stored**: runs/workspace in the project folder; address and token of the engine: .fea in your user folder

- What it does: Keeps all work in one place.
- Change it: fea serve --workspace D:\\fea, or FEA_WORKSPACE; FEA_STATE_DIR for the second (tried).
- Wrong if: After a change the old parts seem gone until the old folder is set again.
- Shows by trying: yes. Behind it: Tried with two workspaces of my own.
- Set in: src/fea/core/config.py: workspace; src/fea/interfaces/auth.py: STATE_DIR_NAME (row `workspace-and-state-folders`)

**When the machine check complains**: disk: warns below 100 GiB free, fails below 10; free memory below 8 GiB; the exit code is 0 even when it fails

- What it does: Shows problems of the machine before a run does.
- Change it: code only
- Wrong if: A script that only looks at the exit code misses the failure; read "status" in the JSON.
- Shows by trying: yes. Behind it: none: a guess
- Set in: src/fea/engine/doctor.py: WARN_FREE_DISK_GIB, FAIL_FREE_DISK_GIB, MIN_FREE_MEMORY_GIB; src/fea/interfaces/cli.py: doctor (row `doctor-limits`)

**Limits towards Claude**: waits 30 s per call, 50 s at most; 6 pictures of up to 3 MiB per answer

- What it does: Keeps Claude from running into its own 60 s limit.
- Change it: code only
- Wrong if: Long jobs: Claude asks several times, which is normal.
- Shows by trying: yes. Behind it: none: a guess (no live Claude session was part of this check)
- Set in: src/fea/interfaces/mcp.py: JOB_WAIT_DEFAULT_SECONDS, JOB_WAIT_MAX_SECONDS, MAX_IMAGES_PER_RESULT, IMAGE_EMBED_MAX_BYTES (row `mcp-live-session`)

**Switches that change only time or files**: 64 event steps between two looks of the processor; elements of a nonlinear run on the GPU from 1,000; no stress inside the elements stored for events

- What it does: Trade speed against disk space.
- Change it: Field: solver={"extra": {"explicit_store_ip_fields": true}}.
- Wrong if: Never for the answer.
- Shows by trying: yes. Behind it: Timed on this machine (scratch/explicit/REPORT.md, scratch/integ_gpu/REPORT.md).
- Set in: src/fea/explicit/extras.py: explicit_max_chunk_steps, explicit_store_ip_fields; src/fea/nonlinear/extras.py: nl_element_device (row `time-and-file-switches`)

### Accuracy tests (4)

**Which mesh a benchmark is judged on**: coarse, medium and fine; the finest that solved counts; at most 300,000 nodes

- What it does: Asks whether the method reaches the right answer, not whether a coarse mesh does.
- Change it: Say "run the quick benchmarks". Field: verify.run tiers=["T0"], levels=["coarse"], max_nodes=50000 (tried on one case).
- Wrong if: You use quick meshes: a benchmark that passes on fine can be outside on coarse (listed separately).
- Shows by trying: yes. Behind it: Bar on a wall: 5.5 % off on coarse, 3.0 on medium, 2.1 on fine.
- Set in: src/fea/verify/harness.py: LEVELS, DEFAULT_MAX_NODES (row `verification-mesh-level`)

**Benchmark thick plate (NAFEMS FV52), fourth frequency**: 8.8 % too low on the fine mesh, kept as a miss (limit 8 %)

- What it does: Shows what a plate held only along its bottom edges does.
- Change it: code only
- Wrong if: Your own plate held on edges only: it is softer than theory; hold the side faces.
- Shows by trying: no. Behind it: Both solvers agree to 6e-10, so it is the support; held on the side faces it is within 0.5 %.
- Set in: src/fea/verify/cases/nafems_fv52.py: 0.08 (row `fv52-support`)

**Tolerance of the uniform-stress test**: 1e-10 for both solvers; CalculiX misses it with 0.99999 of the exact stress

- What it does: Shows that a constant stress comes out exactly.
- Change it: code only
- Wrong if: Never for your work: 0.001 % has no effect.
- Shows by trying: yes. Behind it: Stress inside the CalculiX elements is right to nine digits.
- Set in: src/fea/verify/cases/base.py: TOL_PATCH (row `ccx-patch-test-band`)

**Benchmark for sliding with high friction and damping**: not there; three sliding cases exist, none with damping

- What it does: Would show how good slow sliding at high friction is.
- Change it: code only (a new case)
- Wrong if: You rely on slow sliding with friction above 0.3.
- Shows by trying: no. Behind it: Known error without damping: 1.6 % at 0.3, 15 % at 0.5.
- Set in: src/fea/verify/cases/impact_sliding_block.py: friction (row `damped-sliding-case`)
