# Model-setup automation: materials, loads, constraints, contact, idealization and validation

Research agent: Fable-05. Date: 2026-12-18. Scope: the data and logic layer between "geometry plus intent" and a valid solver input deck. Solver selection, meshing and GPU work belong to other agents; solvers are named here only to say which setup features they can consume.

Legend: [V] verified against a primary source in the Sources list; [I] inference from verified facts; [O] opinion or recommendation; [U] unverified.

## 1. Executive summary

- Own the material schema (section 2.4): unit-tagged quantities, a "basis" per property (typical / spec-minimum / A-, B-, S-basis), temperature tables, and a mandatory citation per property. Export to CalculiX cards and Ansys MatML 3.1 becomes a mapping. Confidence: high.
- Seed about 50 materials from sources we may redistribute: MIL-HDBK-5J (US DoD handbook, free download, equivalent to MMPDS-01), NIST Cryogenic Materials Properties (SRD 152, free, US government work), producer datasheets (facts, cite the TDS), FreeCAD cards only if per-card licenses check out. Do not scrape MatWeb: personal, non-transferable license, no reproduction without permission, explicit AI/ML prohibition. Confidence: high for MatWeb and NIST; medium on MIL-HDBK-5J (government work, but check contributor content).
- Pull the owner's Fusion materials in-session through the Fusion API over MCP (Material.materialProperties) and store them as user-imported records instead of redistributing Autodesk's library. Confidence: high the path works; medium on exact property-name strings (undocumented, dump once).
- Minimal v1 vocabulary: 6 constraints (fixed with DOF mask, frictionless/symmetry, pin/cylindrical, prescribed displacement, remote displacement, elastic support) and 11 loads (force, pressure incl. hydrostatic, moment, remote force/moment, bearing, gravity/acceleration, angular velocity/acceleration, bolt preload, temperature, convection, radiation, heat flux/power). Fusion, Ansys and SimScale converge on this; CalculiX has a documented keyword for each. Confidence: high.
- Contact: default bonded; tied (MPC or TIED penalty) for non-conforming bonded interfaces; separation and friction as explicit opt-in nonlinearity. Encode CalculiX's documented defaults (face-to-face for quadratic tets, stiffness 5-50 E, convergence checklist). Confidence: high.
- Idealization: no midsurface/shell extraction in v1. Fusion is solid-tet only, the hero workflow is a solid thickness sweep, and robust automatic midsurfacing is still active research (MidSurfer 2025, gMidSurf 2026). Use second-order solids plus a through-thickness check; shells for sheet metal in v2. Offer symmetry only for static/thermal; never silently in modal or buckling. Confidence: high.
- Automation: feature-based BC proposals (holes imply bolts/pins, large planar face implies ground) delivered as proposals with confidence and rationale, human confirms; mirrors Dassault patent US11281824 and Sandia's CAD classification work. Never auto-apply. Confidence: medium.
- Validation: three-level pre-check (fail / warn / pass) like Fusion, underconstraint detection like Ansys (weak springs), overconstraint checks like Abaqus, plus unit discipline because CalculiX does none. Confidence: high.

## 2. Material data

### 2.1 Properties per analysis type

Fusion's documentation is the cleanest statement: static stress, modal, buckling, shape optimization and electronics cooling use only "Basic" constant isotropic properties; thermal, thermal stress, nonlinear static and both event-simulation types also use "Advanced" temperature tables for specific heat, conductivity, thermal expansion, Young's modulus, Poisson's ratio, yield and ultimate strength; density is Basic and used only in thermal and nonlinear studies; the library ships no temperature-dependent materials and each table needs at least two ascending temperatures [V, S12].

| Study type | Required | Optional / post-processing |
|---|---|---|
| Static stress | E, nu, rho if inertia loads | yield, ultimate (safety factor), alpha if thermal condition |
| Modal | E, nu, rho | - |
| Buckling | E, nu | rho if gravity preload |
| Thermal steady / transient | k / k, rho, cp | emissivity |
| Thermal stress | E, nu, alpha, k (+rho, cp transient) | yield, ultimate; T-dependence of E, alpha, yield |
| Nonlinear static, quasi-static | E, nu, (rho), yield + hardening curve or tangent modulus, or hyperelastic constants | failure strain, friction coefficients |
| Dynamic event (explicit) | E, nu, rho, plasticity, strain-rate model if available | failure criteria |
| Electronics cooling | k, rho, cp; fluid properties | emissivity |

Failure criteria: Fusion's safety factor is yield / von Mises by default, with an ultimate / first-principal option, and it interpolates temperature-dependent strengths [V, S13]. So the schema stores both yield and ultimate with a basis, and the validator warns when a brittle material (cast iron, ceramics, glass, PLA) is judged by von Mises [O].

Plasticity: Fusion's plastic model takes an initial yield stress and an ascending stress-strain table whose first two points (zero, yield) are generated automatically; negative slopes are warned against [V, S14]. Fusion also offers bilinear elasto-plastic, nonlinear elastic and 2-constant Mooney-Rivlin models, and supports only material and geometric nonlinearity [V, S15]. CalculiX *PLASTIC supports HARDENING = ISOTROPIC / KINEMATIC / COMBINED with temperature dependence; it also offers Ramberg-Osgood deformation plasticity, creep, hyperelastic, tension- or compression-only and user materials [V, S20, S22].

Anisotropy: CalculiX *ELASTIC supports ISO, ORTHO, ENGINEERING CONSTANTS and ANISO, all temperature dependent [V, S22]; Fusion is isotropic only [V, S12]. V1: isotropic plus orthotropic (9 constants) covers 3D prints, plywood and FR4 [O].

### 2.2 Data sources and terms

| Source | Content | Terms | Verdict |
|---|---|---|---|
| MatWeb | Tens of thousands of datasheets incl. polymers; paid CAE export | License "personal, limited, nonexclusive, nontransferable"; contents "may not be reproduced, electronically or otherwise" without permission; AI/ML training prohibited [V via search snippets only; terms pages return HTTP 403 to fetch, S1] | Never scrape or redistribute. A human may look up one value and cite the URL. |
| MIL-HDBK-5J (31 Jan 2003) | Design allowables (A/B/S basis), typical E, G, nu, density, CTE, k, cp vs T, stress-strain curves | Cancelled 2006, equivalent to MMPDS-01, 67 MB free PDF [V, S2]; US government works are not copyright-protected in the US, with caveats for third-party content [V, S4]; distribution statement not visible on download page [U] | Best free source for Al, Ti, steel, Ni allowables; transcribe with table numbers. |
| MMPDS-2025/26 | Current successor | Battelle copyright, sold via licensees; ISG level-D members may copy pages with notice [V, S3] | Buy a seat only if needed; never redistribute. |
| NIST Cryogenic Materials Properties (SRD 152) | 43 materials (Al 1100/3003/5083/6061/6063, OFHC Cu, BeCu, brass, Inconel 718, Invar, Ti-6Al-4V, 304/316, nylon, PTFE, G-10 ...); polynomial fits of k, cp, E, expansion, ~4-300 K | NIST web information "may be distributed or copied" unless marked copyrighted; credit requested [V, S5, S6] | Use directly for temperature-dependent k, cp, E, alpha. |
| Granta MI | Commercial | XML to published schema plus XSLT exporters [V, S7] | Import only. |
| MatML 3.1 | Exchange schema (NIST origin, OASIS draft) | Open [V, S8] | Ansys Engineering Data saves libraries in MatML 3.1 and imports MatML files [V, S9]; build an adapter. |
| Autodesk .adsklib | Fusion/Inventor materials | Proprietary; one forum answer says zipped XML [U, S10] | Read in-session via API only. |
| FreeCAD cards | Hundreds of .FCMat cards (Metal, Thermoplast, Wood, Glass, Carbon, Aggregate); General section has License, SourceURL, ReferenceSource | Code LGPL-2.1+; data license per card, unconfirmed [V/U, S16, S17] | Schema reference; seed only after per-card check. |
| nicoguaro/material_database | Property ranges, TSV with BibTeX keys | Data ODC-BY 1.0, code MIT; 13 commits [V, S18] | Clean license-split example. |
| material-properties-interchange (mvernacc/QF06) | "STEP for materials" idea, one Al 6061 YAML | MIT code; data hand-copied from MatWeb/MMPDS [V, S19] | Design inspiration only. |
| Kumar, Kabra, Cole 2024 | 720,308 text-mined stress-strain records, 82% precision | License not stated [U, S21] | Plausibility ranges for validation, not design values. |
| CAMPUS plastics | Producer polymer data (CWFG / M-Base) | Terms not found [U, S23] | Point users to it. |
| Producer datasheets (Cleveland-Cliffs, ATI, Ensinger, CDA) | Typical and spec-minimum values | Public facts; cite the document | Primary for stainless, copper, plastics. Cleveland-Cliffs PDF is AES-encrypted and copper.org returns 403, so transcribe manually [S24, S25]. |

Two records I verified end to end, as the provenance bar to require:

- 6061-T6, NIST SRD 152: E(T) = a + bT + cT^2 + dT^3 + eT^4 GPa, a = 77.71221, b = 1.030646e-2, c = -2.924100e-4, d = 8.993600e-7, e = -1.070900e-9, valid 2-295 K, fit error 1 percent; conductivity log-polynomial 1-300 K (0.5 percent); specific heat 4-300 K (5 percent); expansion 4-300 K (4 percent) [V, S6]. Evaluating the fit at 293 K gives about 70.4 GPa [I, my arithmetic], consistent with the usual 68.9 GPa typical value.
- POM-C, Ensinger TECAFORM AH natural: density 1.41 g/cm3; tensile modulus 2800 MPa (ISO 527-2); yield 67 MPa; elongation at break 32 percent; CTE 13e-5 /K (23-60 C); conductivity 0.39 W/(m K); specific heat 1.4 J/(g K); melting 166 C (ISO 11357) [V, S26].

### 2.3 Fusion as a material source over MCP

Material.materialProperties is a collection; community scripts read properties with itemByName('Density') and dump name, id, value and read-only flag by index; new materials are made by copying an existing one [V, S27, S28]. Property-name strings are undocumented but a one-time dump resolves them [I]. Recommendation [O]: the Fusion MCP server exposes get_material(body) with provenance "Autodesk Fusion library, read in-session"; our app stores it as a user-imported record. Zero-friction parity with today, no redistribution.

### 2.4 Proposed schema (JSON, versioned)

Rules [O]: no bare numbers; explicit basis; temperature tables; per-property citation; solver-agnostic names; a models block that mirrors how solvers consume data. Values below are shape-only placeholders except the NIST modulus.

```
{
  "schema": "fea-material/1.0",
  "id": "al-6061-t6", "name": "Aluminum 6061-T6",
  "aliases": ["UNS A96061", "AA6061-T6"], "class": "metal/aluminum/6xxx",
  "symmetry": "isotropic", "ductile": true,
  "properties": {
    "density": {"value": 2.70, "unit": "g/cm^3", "basis": "typical",
                "source": "MIL-HDBK-5J Table 3.6.2.0(b)"},
    "youngs_modulus": {"table": [[293, 70.4e9]], "unit_x": "K", "unit": "Pa",
                "basis": "typical", "fit": {"type": "poly4", "range_K": [2, 295], "coeffs": []},
                "source": "NIST SRD 152, 6061-T6 page"},
    "poisson_ratio": {"value": 0.33, "unit": "1", "basis": "typical", "source": "..."},
    "thermal_expansion": {"table": [], "unit": "1/K", "ref_temp_K": 293, "kind": "secant", "source": "..."},
    "thermal_conductivity": {"table": [], "unit": "W/(m K)", "source": "NIST SRD 152"},
    "specific_heat": {"table": [], "unit": "J/(kg K)", "source": "NIST SRD 152"},
    "yield_strength": {"value": null, "unit": "Pa", "basis": "S-basis", "direction": "L", "source": "..."},
    "ultimate_strength": {"value": null, "unit": "Pa", "basis": "S-basis", "source": "..."},
    "elongation": {"value": null, "unit": "1", "source": "..."},
    "emissivity": {"value": null, "unit": "1", "source": null}
  },
  "models": {
    "plasticity": {"type": "isotropic_hardening",
                   "curve": {"kind": "true_stress_plastic_strain", "unit": "Pa", "points": [], "temperature_K": 293}},
    "hyperelastic": null,
    "failure": {"criterion": "von_mises_vs_yield"}
  }
}
```

Validator requirements: density if inertia or transient; E and nu always; yield or ultimate if a safety factor is requested; k if thermal; cp if transient; alpha if thermal stress; plasticity curve if nonlinear with expected yielding. Basis is one of typical | spec-minimum | A-basis | B-basis | S-basis | user. Scalars are one-row tables internally. Export adapters [O, from S20, S22]: CalculiX (*DENSITY, *ELASTIC with temperature column, *EXPANSION, *CONDUCTIVITY, *SPECIFIC HEAT, *PLASTIC), MatML 3.1 for Ansys [S9], and a "citation stub" type for human-typed values with a URL.

### 2.5 Seed library (52 entries) and the source for each

No values are listed here, by rule. 5J = MIL-HDBK-5J tables; NIST = SRD 152 fits; TDS = named producer datasheet; FC = FreeCAD card if licensed.

- Steels (10): A36 (TDS; E/nu from 5J Ch.2), 1018 (TDS), 1045 (TDS), 4130 (5J 2.3.1), 4140/4340 (5J 2.3.1), 304/304L (TDS Cleveland-Cliffs May 2021 or ATI; NIST), 316/316L (TDS; NIST), 17-4PH H900/H1025 (5J 2.6), 410/420 (TDS), 9Ni (NIST).
- Aluminum (8): 1100 (5J 3.1; NIST), 2024-T3 (5J 3.2.3), 3003-H14 (NIST; TDS), 5052-H32 (5J 3.5), 5083 (5J; NIST), 6061-T6 (5J 3.6.2; NIST), 6063-T5/T6 (5J 3.6.3; NIST), 7075-T6 (5J 3.7.6).
- Titanium (2): Ti-6Al-4V annealed (5J 5.4.1; NIST), CP Ti Grade 2 (5J 5.2).
- Nickel (2): Inconel 718 (5J 6.3.5; NIST), Inconel 625 (5J 6.3).
- Copper (4): C11000 (CDA; NIST OFHC), C17200 BeCu (CDA; NIST), C26000 brass (CDA; NIST), C93200 bronze (CDA).
- Mg, Zn, cast (6): AZ31B (5J 4.2), AZ91D (TDS), Zamak 3 (TDS), A356-T6 (5J 3.9), gray iron A48 class 30 (TDS; brittle), ductile 65-45-12 (TDS).
- Polymers (13): ABS, PLA, PETG, PA6/66 (NIST nylon), PA12 SLS, PC, POM-C (verified above), PP, HDPE, PTFE (NIST Teflon), PMMA (brittle), PEEK, TPU (hyperelastic) -- all TDS.
- Composites, boards (4): FR4/G-10 (NIST, orthotropic), quasi-isotropic CFRP (TDS, orthotropic estimate), birch plywood (FC or wood handbook), Kevlar-49 composite (NIST).
- Ceramics, glass, other (3): alumina 96 percent (TDS; brittle), soda-lime glass (TDS; brittle), silicon (NIST, anisotropic flag).

5J and NIST entries can be redistributed with attribution; TDS values carry document name and date; FC entries are conditional.

## 3. Loads and constraints taxonomy

### 3.1 Reference vocabularies

Fusion [V, S29-S34]: constraints Fixed (per-direction), Frictionless (normal to flat or cylindrical face; recommended for symmetry), Pin (cylindrical only; radial/axial/tangential), Prescribed Displacement, Remote (6 DOF fixed equals Fixed). Structural constraints apply to all studies; connectors (bolt, rigid body) to all but thermal stress and shape optimization; prescribed translation/rotation only to event studies. Loads: Force (converted to face pressure), Pressure, Moment, Bearing Load (cylindrical, parabolic, push only), Remote Force, Hydrostatic Pressure (needs gravity), Linear and Angular global loads (no effect on zero-mass materials), Point Mass, Initial Velocity. Thermal: Applied Temperature (cannot share an entity with convection or radiation), Convection (film coefficient), Radiation (emissivity, exterior faces, environment only), Internal Heat (constant or T-dependent), Heat Source. Bolt Connector: head on a circular edge, nut edge/face or threaded cylindrical face, washers (height only), preload Axial or Torque times coefficient, library or user E/nu/alpha; default surrounding contact is Bonded and the docs say it usually should be Separation.

Ansys 2024 R2 [V, S35-S37]: 11 supports (Fixed, Displacement, Remote Displacement, Velocity, Impedance, Frictionless, Compression Only, Cylindrical, Simply Supported, Fixed Rotation, Elastic Support); structural loads include Pressure, Hydrostatic Pressure, Force, Remote Force, Bearing Load, Bolt Pretension, Moment, Line Pressure, Thermal Condition, Rotating Force; thermal loads Temperature, Convection, Radiation, Heat Flow, Heat Flux, Internal Heat Generation; inertial loads sit in a separate section. Bolt Pretension: Define By Load / Adjustment / Lock / Open / Increment; cylindrical faces, bodies cut by a plane, or beam connections; at least two elements along the bolt; static, transient and coupled-field only.

SimScale [V, S38]: Fixed support, Fixed value, Elastic support, Symmetry plane, Remote displacement, Remote force (remote point, optional moment and search radius), Force, Pressure, Centrifugal force, Rotating motion, Bolt preload (shank faces; newer bolt-volume version with Load or Length control); Fixed value temperature, Surface / Convective / Volume heat flux, Radiation heat flux.

CalculiX 2.24 [V, S20, S39]: concentrated forces, pressure, centrifugal and gravity (also generalized gravity), volumetric loads, residual stress, temperature loads, concentrated and distributed flux, prescribed and forced convection, prescribed and cavity radiation, single-point constraints, cyclic symmetry; rigid body, kinematic and distributing coupling, pre-tension, linear MPCs, nodes on a line or plane, mean rotation. Keywords: *BOUNDARY, *CLOAD, *DLOAD (P, GRAV, CENTRIF, NEWTON), *DSLOAD, *FILM, *RADIATE, *CFLUX, *DFLUX, *PRE-TENSION SECTION, *DISTRIBUTING COUPLING, *KINEMATIC, *RIGID BODY, *EQUATION, *MPC (keyword index verified; 2.22 PDF parameters not re-read in this session).

### 3.2 Minimal v1 set and mapping

| Ours | Fusion | Ansys | SimScale | CalculiX |
|---|---|---|---|---|
| fixed (DOF mask) | Fixed | Fixed Support / Displacement | Fixed support / value | *BOUNDARY 1-3 |
| frictionless / symmetry | Frictionless | Frictionless Support | Symmetry plane | *BOUNDARY on local normal via *TRANSFORM |
| pin / cylindrical | Pin | Cylindrical Support | (remote displacement) | *BOUNDARY in cylindrical *TRANSFORM |
| prescribed displacement | Prescribed Displacement | Displacement | Fixed value | inhomogeneous *BOUNDARY |
| remote displacement | Remote | Remote Displacement | Remote displacement | *RIGID BODY or *DISTRIBUTING COUPLING + *BOUNDARY |
| elastic support | - | Elastic Support | Elastic support | spring / gap elements |
| force | Force | Force | Force | *CLOAD or *DLOAD P |
| pressure, hydrostatic | Pressure / Hydrostatic | Pressure / Hydrostatic | Pressure | *DLOAD P (hydrostatic generated by us) |
| moment, remote force | Moment / Remote Force | Moment / Remote Force | Remote force | *DISTRIBUTING COUPLING + *CLOAD |
| bearing load | Bearing Load | Bearing Load | - | *DLOAD with generated cosine distribution |
| gravity, acceleration | Linear global | Standard Earth Gravity / Acceleration | volume load | *DLOAD GRAV |
| angular velocity / accel | Angular global | Rotational Velocity / Acceleration | Centrifugal force | *DLOAD CENTRIF (+ acceleration term) |
| bolt preload | Bolt Connector | Bolt Pretension | Bolt preload | *PRE-TENSION SECTION |
| temperature | Applied Temperature | Temperature | Fixed value temperature | *BOUNDARY DOF 11 |
| convection | Convection | Convection | Convective heat flux | *FILM |
| radiation to ambient | Radiation | Radiation | Radiation heat flux | *RADIATE |
| heat flux / power | Heat Source / Internal Heat | Heat Flux / Flow / Internal Gen | Surface / Volume heat flux | *DFLUX / *CFLUX |

[I] Only elastic support and bearing load need our own small code (spring elements; generated pressure distribution), which is normal practice.

### 3.3 Declarative study file an agent can write

[O] One YAML/JSON study document; selections by geometric query or Fusion face attribute (tag), never by face index, so the file survives parametric regeneration:

```
study:
  type: static            # static | modal | buckling | thermal | thermal_stress | nonlinear | quasi_static | explicit
  units: SI_mm
  geometry: fusion://design/abc123?version=7
  parameters: {wall_t: {values: [2,3,4,5,6], unit: mm}}
  materials: {bracket: {ref: "al-6061-t6"}}
  selections:
    base:  {faces: {planar: true, normal: [0,0,-1], min_area_mm2: 400}}
    holes: {faces: {cylindrical: true, diameter_mm: [6.4, 6.8]}}
    load_face: {faces: {tag: "LOAD"}}
  constraints: [{type: fixed, on: base, dof: [ux,uy,uz]}]
  loads: [{type: force, on: load_face, vector_N: [0,0,-500]}, {type: gravity, g_mps2: [0,0,-9.81]}]
  contacts: {auto: bonded, tolerance_mm: 0.1, overrides: []}
  outputs: [max_von_mises, max_displacement, safety_factor_min, first_mode_hz]
```

## 4. Contact and assemblies

Vocabulary [V, S40, S41]: Fusion has Bonded (automatic default), Offset Bonded (across a gap; Max Activation Distance about gap plus half mesh size), Separation (optional static friction), Sliding (no separation), Rough (no sliding), Free; Separation/Sliding/Rough not allowed in Modal; self-contact only via Manual Contacts. Ansys has Bonded (default, linear), No Separation (linear), Frictionless, Rough, Frictional, Forced Frictional Sliding; formulations Pure Penalty, Augmented Lagrange (recent default, less stiffness-sensitive), Normal Lagrange (no stiffness, chattering), MPC (bonded/no-separation only, overconstraint-prone) [V, S42].

Automatic detection [V, S43, S44]: Fusion detects contacts at analysis start, between different bodies only, within a Contact Detection Tolerance; Abaqus requires surfaces within a separation tolerance and facing each other (normals 135-225 degrees apart). A single global tolerance over-detects on small bodies and under-detects on large ones (Autodesk patent) [V, S43]. Recommendation [O]: per-pair tolerance scaled by local feature size, normals test, and a report of every detected pair with its gap for agent review.

Tied non-conforming interfaces [V, S45, S46]: CalculiX *TIE generates MPCs from slave nodes to master faces within POSITION TOLERANCE (default 2.5 percent of typical element size) and writes unconnected nodes to WarnNodeMissMasterIntersect.nam; *SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=TIED is the penalty alternative for face-to-face pairs (stiffness K required, friction irrelevant). Forum users report *TIE can be overly stiff and tied penalty sometimes converges better [U]. Code_Aster uses LIAISON_MAIL for tied interfaces and DEFI_CONTACT (DISCRETE / CONTINUE / LAC) for real contact; its methodology note recommends LAC or remeshing for incompatible meshes, starting without friction, one nonlinearity at a time [V, S47]. SimScale (Code_Aster-based) offers penalty or augmented Lagrange per pair; Lagrangian is "generally more accurate" but "not as robust" [V, S48].

CalculiX defaults to encode [V, S49, S50]: node-to-face and face-to-face cannot mix in one deck; node-to-face "not recommended" for quadratic elements, use face-to-face; linear overclosure stiffness "5 to 50 times the E-modulus of the adjacent materials"; friction typically 0.1-0.5 with stick slope about K/100; slave mesh at least as fine as master; debug order: NLGEOM off, SMALL SLIDING first, linear overclosure first, slave by faces, friction off. CalculiX 2.24 lists tied, node-to-face (small and large sliding; static, dynamic, modal dynamic) and face-to-face (small sliding; static, dynamic) [V, S20]; mortar variants not on the overview page [U].

Cost [I/O]: bonded or tied keeps a static study linear (one factorization). Separation or friction forces Newton iteration with contact-state changes across several load steps: expect one to two orders of magnitude more solver time plus convergence risk. For thickness sweeps: bonded by default, tied for non-conforming bonded meshes, separation where justified (bolted joints, per Fusion's own guidance), friction only on request.

## 5. Idealizations

Fusion's help states that 2D/planar (shell) elements are not supported, line (beam) elements exist only as Bolt Connectors, solids are all tetrahedral; the shell project was put on hold and support points users to SimSolid or Inventor Nastran [V, S51]. CalculiX has 3/4/6/8-node shells, composite shells and 2/3-node beams [V, S20]. Rules of thumb: thick-to-thin shell transition near thickness/span 1/15 (Abaqus); shear deformation matters below span/thickness 10-20 (CSI); solids need at least three first-order elements through thickness, but one second-order element can be accurate; Creo recommends shells for 1:10 to 1:1000 [V, S52].

Midsurfacing [V, S53, S54]: face pairing is the industry method (Ansys DesignModeler: thickness range, thresholds, tolerances; Altair: offset side faces or Skin Offset). Research: MidSurfer (Sept 2025) automates face pairing with variable thickness, 4-12x faster than prior methods; gMidSurf (June 2026) is hierarchical and GPU-based on B-reps; MidSurfNet learns face pairing on a 1,575-model benchmark; medial-axis methods struggle at junctions.

Recommendation [O]: v1 uses second-order solid tets with a validator check on elements through local thickness (warn below one second-order element, pass at two). Shells in v2 for sheet-metal bodies where Fusion already knows the thickness (midsurface = offset one face by t/2). Beams only as bolt connectors, as Fusion and Ansys do.

Symmetry [V, S55]: Creo says symmetry in modal computes only symmetric modes and should not be used for modal or anything built on it (buckling, dynamics); COMSOL staff recommend symmetric plus antisymmetric half-model runs to recover all buckling modes; practitioners report half-model buckling results far from full-model results. Exact reflective and axial symmetry detection on B-reps is solved research (Li, Foucault, Leon, Trlin, CAD 2014; Buric et al. 2023 extend to B-spline and blend surfaces) [V, S56]. Recommendation [O]: detect candidate planes; offer them only when geometry, material, loads and constraints are all symmetric; allow in static and thermal; refuse or run both halves in modal and buckling.

## 6. Automation and failure modes

Prior art [V, S57, S58]: Dassault patent US11281824 infers feature functions from CAD topology and geometry and assigns loads and BCs by rules, optionally learned by ML (example: a hole recognized as a bolt hole). Sandia classifies CAD volumes (bolts, springs) with random forests and deep learning for automatic defeaturing, meshing and BC assignment. FeaGPT (arXiv 2510.21993, Oct 2025) drives CalculiX end to end with inferred BCs on turbocharger and airfoil cases but reports no accuracy metrics or failure analysis.

Proposer rules [O], each with confidence and rationale, never auto-applied: cylindrical face at a standard clearance diameter with a coaxial counterpart in another body -> bolt connector with preload; without counterpart -> pin or bearing load depending on stated intent. Largest planar face facing against gravity or on a Fusion origin plane -> fixed "ground," flagged as highest-impact assumption. Coincident faces -> bonded; if a bolt pattern joins them -> separation with friction. Intent words press-fit or snap-fit -> separation/frictional contact and switch to nonlinear or quasi-static. Thin-wall ratio below 1:10 -> finer mesh (v2: shell). Material missing -> Fusion-assigned material via API, else ask.

Failure modes to design for [I/O]: ground on the wrong face (resting is not fixed); clearance holes fixed instead of pinned (over-stiff, hides bearing stress); bonded default hiding bolted-joint separation (Fusion documents this trap); symmetry with asymmetric loads; preload torque vs force units; global contact tolerance merging merely-close bodies. Every proposal carries a one-line "what changes if this is wrong."

## 7. Setup validation

Commercial practice: Fusion Pre-check is optional but recommended, validates only that "standard inputs are present," and reports Fail / Warning (may just be an uncommon setup) / Pass; an Autodesk QA engineer noted it misses event time limits and sometimes does not name the offending material [V, S59]. Ansys adds low-stiffness weak springs when it suspects underconstraint, checks for at least one constraint per DOF and six total, recommends a modal run to find the free part, and offers Inertia Relief for truly free bodies [V, S60]. Abaqus/Standard checks overconstraints by default: redundant ones removed with a warning, conflicting ones stop the run; tied nodes inherit master BCs; Abaqus/Explicit does not check [V, S61]. CalculiX: "Finite element programs do not know any units. The user has to take care of that" (E for steel is 210e9 in SI and in mm-g-s-K but 210e3 in mm-N-s-K) [V, S62].

Our checklist [O, each traceable to the above]:
1. Units: every quantity unit-tagged; convert to the solver's consistent set; reject bare numbers; sanity ranges (E 1e6-1.2e12 Pa, density 10-25,000 kg/m3, nu in (-1, 0.5)).
2. Material completeness per study type (2.1); brittle flag vs criterion; plasticity curve monotonic from yield; temperature tables ascending with at least two points covering the expected range.
3. Rigid-body modes: count constrained DOF per body including contacts; optionally the six lowest eigenvalues of K or zero-pivot detection; report body and DOF. Never add weak springs silently.
4. Overconstraint: same DOF fixed to different values (fail); redundant tie plus symmetry on shared nodes (warn); bonded plus bolted plus fixed on one interface (warn).
5. Contacts: list auto-detected pairs with gap and area; warn on large gaps; forbid separation/frictional in modal and linear buckling.
6. Loads: unbalanced loads with no constraints (suggest inertia relief); temperature plus convection or radiation on one entity; hydrostatic pressure without gravity; angular loads on zero-density materials.
7. Mesh adequacy: elements through thickness; at least two elements along a pretensioned bolt.
8. Symmetry: all loads and constraints respect the plane; disallowed in modal/buckling unless "symmetric modes only" is accepted.
9. Study gating: prescribed motion only in event studies; connectors not in thermal stress.
10. Output: fail / warn / pass with machine-readable codes and one human sentence each, so the agent can fix and re-run.

## 8. Risks, unknowns, first prototypes

Risks: material-license creep (MatWeb values pasted in) -- mandatory source field plus a deny-list check at build time; MIL-HDBK-5J copyright nuance (government handbook aggregating industry data) -- legal confirmation before shipping, or restrict to E, nu, density, CTE also available from NIST and producers; undocumented Fusion property names -- match by id and name; CalculiX contact robustness for large sliding and quadratic tets, which snap-fit and press-fit cases will stress; FreeCAD card licenses unverified.

Unknowns: .adsklib format; value of MatML beyond import; CalculiX 2.22/2.24 details for *TIE ADJUST and mortar contact (PDF not text-extractable here; no Python or poppler on the owner's machine yet).

Prototype order [O]: (1) material schema, Fusion API importer over MCP, three MIL-HDBK-5J alloys and three NIST fits transcribed, CalculiX exporter -- one day; (2) study file plus validator checks 1-4 and 9 on a two-body bolted bracket, deliberately under- and over-constrained -- two days; (3) bonded auto-detection with per-pair report, one tied non-conforming interface via *TIE and via TIED penalty, timing and accuracy versus a conforming mesh -- two days; (4) hole and ground-face proposer in UI and MCP, measured by human acceptance rate -- three days.

## 9. Decisions for the owner

1. Material data policy: (a) bulk-import commercial databases, or (b) curated provenance-first library from public-domain and producer sources plus in-session Fusion import. Recommend (b): legally clean, covers the 50 materials that matter, day-one parity with Fusion.
2. Contact scope for v1: (a) bonded only; (b) bonded + tied + separation with friction; (c) full frictional large sliding. Recommend (b): covers bolted joints and press fits, keeps the sweep path linear; (c) deferred to the quasi-static study type.
3. Idealization: (a) midsurface/shell extraction now; (b) second-order solids plus through-thickness checks now, sheet-metal shells later. Recommend (b): matches Fusion's solid-only reality, avoids an unsolved research problem, and the GPU budget makes solids affordable.
4. Automation posture: (a) auto-apply inferred BCs; (b) propose with confidence and rationale, human confirms (agent may accept on a per-project standing instruction). Recommend (b): section 6's failure modes are exactly those that produce confidently wrong results.

## 10. Sources

1. MatWeb license and disclaimer pages (HTTP 403 to fetch; clauses verified via search snippets only): https://apm.matweb.com/reference/terms.aspx ; https://matweb.com/reference/disclaimer.aspx
2. EverySpec MIL-HDBK-5J (date, cancelled, equals MMPDS-01, 66.9 MB) and MMPDS-01 free download: https://everyspec.com/MIL-HDBK/MIL-HDBK-0001-0099/MIL_HDBK_5J_139/ ; https://everyspec.com/FAA/FAA-General/DOT-FAA-AR-MMPDS-01-JAN2003_24102/
3. MMPDS ISG 2026 renewal letter (Battelle copyright, member copying rights): https://www.mmpds.org/wp-content/uploads/2025/09/ISG2026-Renewal-Letter.pdf
4. USA.gov, copyright of US government works and caveats: https://www.usa.gov/government-copyright
5. NIST copyright/fair-use statement: https://www.nist.gov/oism/copyrights
6. NIST Cryogenic Materials Properties index and 6061-T6 page (fit forms, coefficients, ranges, errors): https://trc.nist.gov/cryogenics/materials/materialproperties.htm ; https://trc.nist.gov/cryogenics/materials/6061%20Aluminum/6061_T6Aluminum_rev.htm
7. GRANTA MI FEA Exporter Author Guide (XML + XSLT): https://granta-mi.sandia.gov/mi/Documentation/GRANTA%20MI%2011.0%20FEA%20Exporter%20Author%20Guide.pdf
8. NISTIR 6939 MatML 3.0; OASIS MatML draft: https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir6939.pdf ; https://docs.oasis-open.org/materials/materials-matml-spec-pr-01.htm
9. Ansys Engineering Data, Material Library File Format (MatML 3.1): https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/wb_eda/eda_append_a.html
10. Autodesk forum on .adsklib contents (single answer, unverified): https://forums.autodesk.com/t5/inventor-programming-ilogic/how-to-read-an-adsklib-file/m-p/5195773
11. (merged into 6)
12. Fusion help, Temperature dependent materials: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-TEMP-DEP-MATERIALS-CONCEPT.htm
13. Fusion help, Safety factor calculation: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-SAFETY-FACTOR-CALC-CONCEPT.htm
14. Fusion help, Define a plastic nonlinear material: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-DEF-PLASTIC-NL-MATERIAL.htm
15. Fusion help, Nonlinear static stress study and nonlinear material pages (search summary): https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-NONLIN-STATIC-STRESS.htm
16. FreeCAD Material wiki (blocked by Anubis at fetch time; details from search snippets and source mirror): https://wiki.freecad.org/Material
17. FreeCAD repo, Standard materials folder: https://github.com/FreeCAD/FreeCAD/tree/main/src/Mod/Material/Resources/Materials/Standard
18. nicoguaro/material_database (ODC-BY data, MIT code): https://github.com/nicoguaro/material_database
19. QF06/material-properties-interchange (fork of mvernacc): https://github.com/QF06/material-properties-interchange
20. CalculiX overview of capabilities, version 2.24: https://dhondt.de/ov_calcu.htm
21. OSTI record, Kumar, Kabra, Cole, Scientific Data 2024 (720,308 records): https://www.osti.gov/pages/biblio/2478567
22. CalculiX 2.7 manual, *ELASTIC and *PLASTIC pages: https://web.mit.edu/calculix_v2.7/CalculiX/ccx_2.7/doc/ccx/node193.html
23. CAMPUS database overview (terms not found): https://en.wikipedia.org/wiki/CAMPUS_(database)
24. Cleveland-Cliffs 304/304L product data bulletin, May 2021 (AES-encrypted PDF; not extracted): https://d1io3yog0oux5.cloudfront.net/_7ce3a04c09e74bf31ff5f89fc888db25/clevelandcliffs/db/1190/10510/file/CLF_ProductData_304-304LSS_052021.pdf
25. Copper Development Association C11000 (HTTP 403 to fetch): https://alloys.copper.org/alloy/C11000
26. Ensinger TECAFORM AH natural datasheet page: https://www.ensingerplastics.com/en/shapes/products/acetal-tecaform-ah-natural
27. Fusion API Material object: https://help.autodesk.com/cloudhelp/ENU/Fusion-360-API/files/core_Material.htm
28. Autodesk forum, custom material through API (itemByName, property dump): https://forums.autodesk.com/t5/fusion-api-and-scripts/add-and-edit-custom-material-trough-api/m-p/10045985
29. Fusion help, Structural constraints: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-STRUCTURAL-CONSTRAINTS-CONCEPT.htm
30. Fusion help, Constraints behavior by study type: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-CONSTRAINT-TYPES.htm
31. Fusion help, Structural loads and Load types: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-SETUP-STRUCT-LOAD.htm ; https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-LOAD-TYPES.htm
32. Fusion help, Angular global loads: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-ANG-GLOBAL-LOAD-CPT.htm
33. Fusion help, Thermal loads: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-THERMAL-LOAD-CONCEPT.htm
34. Fusion help, Bolt Connector: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-ADD-BOLT-CONNECTOR.htm
35. Ansys Mechanical 2024 R2, Support Type Boundary Conditions: https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/wb_sim/ds_Support_Types.html
36. Ansys Mechanical 2024 R2, Load Type Boundary Conditions: https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/wb_sim/ds_Load_Types.html
37. Ansys Mechanical 2026 R1, Bolt Pretension: https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/wb_sim/ds_Pretension.html
38. SimScale boundary conditions index and bolt preload page: https://www.simscale.com/docs/simulation-setup/boundary-conditions/ ; https://www.simscale.com/docs/simulation-setup/boundary-conditions/bolt-preload/
39. CalculiX 2.7 manual keyword index: https://web.mit.edu/calculix_v2.7/CalculiX/ccx_2.7/doc/ccx/node1.html
40. Fusion help, Contact types: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-CONTACT-TYPES-CPT.htm
41. Fusion help, Manual contacts: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-MANUAL-CONTACTS-CPT.htm
42. Ansys Mechanical 2026 R1, Contact Definition and Advanced contact settings: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/wb_sim/ds_Contact_Definition.html ; https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/wb_sim/ds_Contact_Advanced.html
43. Fusion help, Automatic contacts and Maximum Activation Distance: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-AUTOMATIC-CONTACTS.htm ; https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-MAXIMUM-ACTIVATION-DISTANCE.htm
44. Abaqus/CAE contact detection algorithm: https://abaqus-docs.mit.edu/2017/English/SIMACAECAERefMap/simacae-c-itnautodetectionexa.htm
45. CalculiX 2.7 manual, *TIE: https://web.mit.edu/calculix_v2.7/CalculiX/ccx_2.7/doc/ccx/node251.html
46. CalculiX 2.7 manual, *SURFACE BEHAVIOR: https://web.mit.edu/calculix_v2.7/CalculiX/ccx_2.7/doc/ccx/node248.html
47. Code_Aster U2.04.04 contact methodology: https://docaster-en-codeaster-doc-4113bb35b8213385c636b94f1536856d7f617.gitlab.io/manuals/man_u/u2/u2.04.04/M_thodologies.html
48. SimScale physical contacts documentation: https://www.simscale.com/docs/simulation-setup/contacts/physical-contacts/
49. CalculiX 2.7 manual, node-to-face penalty contact theory: https://web.mit.edu/calculix_v2.7/CalculiX/ccx_2.7/doc/ccx/node111.html
50. CalculiX 2.7 manual, face-to-face penalty contact: https://web.mit.edu/calculix_v2.7/CalculiX/ccx_2.7/doc/ccx/node112.html
51. Fusion help on element types; Autodesk forum on shell elements on hold: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/GUID-8B876C32-91C7-4E9A-BB30-15F9BD0B229B.htm ; https://forums.autodesk.com/t5/fusion-design-validate-document/fusion-360-simulate-with-shell-elements/m-p/11759369
52. Shell vs solid guidance (Abaqus GSA; engineering.com; CSI; Creo): https://abaqus-docs.mit.edu/2017/English/SIMACAEGSARefMap/simagsa-c-shlform.htm ; https://www.engineering.com/shell-or-solid-elements-for-thin-walled-parts/
53. MidSurfer, gMidSurf, MidSurfNet: https://min-tang.github.io/MidSurf/ ; https://min-tang.github.io/gMidSurf/files/gMidSurf_CAD.pdf ; https://arxiv.org/html/2606.01891
54. Ansys DesignModeler Mid-Surface; Altair midsurface extraction: https://ansyshelp.ansys.com/public/Views/Secured/corp/v252/en/wb_dm/dm_MidSurfSect2.html ; https://help.altair.com/hwdesktop/hwx/topics/pre_processing/geometry/midsurface_extract_t.htm
55. Symmetry in modal/buckling (Creo; COMSOL forum): https://support.ptc.com/help/creo/creo_pma/r11.0/korean/simulate/simulate/planar_symmetry.html ; https://www.comsol.com/forum/thread/350711/rotational-symmetry-in-buckling-analysis
56. Li, Foucault, Leon, Trlin, CAD 2014; Buric et al., Symmetry 2023: https://hal.univ-grenoble-alpes.fr/hal-00961709 ; https://mdpi.com/2073-8994/15/5/1058
57. Dassault patent US11281824; Sandia CAD classification: https://patents.google.com/patent/US11281824 ; https://www.osti.gov/servlets/purl/2004848
58. FeaGPT, arXiv 2510.21993: https://arxiv.org/abs/2510.21993
59. Fusion help, Simulation analysis precheck: https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/SIM-PRECHECK-CONCEPT.htm
60. Ansys Mechanical, One or More Parts May Be Underconstrained: https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/wb_sim/ds_Underconstrained.html
61. Abaqus overconstraint checks: https://abaqus-docs.mit.edu/2017/English/SIMACAECSTRefMap/simacst-c-overconstraintchecks.htm
62. CalculiX 2.7 manual, units: https://web.mit.edu/calculix_v2.7/CalculiX/ccx_2.7/doc/ccx/node4.html
63. CalculiX 2.22 manual PDF (downloaded; text not extractable in this session): https://www.dhondt.de/ccx_2.22.pdf
