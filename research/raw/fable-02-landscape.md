# Competitive and prior-art landscape: who has tried this, what works, what to borrow, what to avoid

Research agent: Fable-02. Date: 2026-12-18. Scope: commercial FEA tools, open-source front-ends, AI-plus-simulation efforts, new entrants, and design lessons for an MCP-first, GPU-accelerated, local desktop FEA app. Everything below is from sources consulted today unless marked "inferred" or "unverified". Reddit could not be crawled (blocked for this agent), so user sentiment comes from vendor forums, G2/Capterra, Eng-Tips and project Discourse boards.

## 1. Executive summary

- The owner's pain is documented: when Autodesk removed local solving from Fusion in 2022, forum users measured ~15 s local vs ~6 min cloud for the same study, reported a study stuck at 5% for 4 hours, and objected to USD 3/token pay-per-solve (3 tokens for modal/thermal, 6 for nonlinear/event/buckling). Local-first, sub-minute, unmetered solves are the clearest differentiator available. Confidence: high.
- Nobody has shipped a local, GPU-first, MCP-native FEA desktop app. The closest prior art is (a) SimScale's cloud MCP server plus in-app agent (2025-2026), (b) COMSOL's stdio MCP server in v2027 (2026), (c) community MCP wrappers around CalculiX/Abaqus/Ansys (CAE-Agent-Hub, MIT), and (d) Autodesk's own Fusion MCP servers (modeling/data only; no simulation tools found). The niche is open. Confidence: high.
- Speed is the commercial trend to learn from: Altair SimSolid (meshless, 3 s linear solve in a 2019 review; now inside Inspire and Onshape), Ansys Discovery (CUDA-only live physics, 4 GB VRAM minimum, "less precise" than its Refine stage), Onshape Simulation (PTC's TrueSOLID, linear static and modal only), and Fraunhofer RISTRA (entire FEM pipeline on GPU, 10-100x claims, linear static on TET meshes). The pattern is "instant approximate answer, then refine". Confidence: high.
- Meshing is the number one usability complaint across SolidWorks Simulation, SimScale and Abaqus reviews; vendors publish multi-step "fix failed mesh" guides. Robust automatic meshing with machine-readable failure diagnostics matters more to the agent workflow than any UI feature. Confidence: high.
- Academic evidence: a single capable agent with execution feedback and solver documentation beats multi-agent choreography (96.4% vs 88.2% on FoamBench; a repair loop lifts 71.8% to 96.4%; tutorials lift 80.9% to 96.4%); "critic" agents show affirmation bias (85-92% agreement with wrong outputs). Design the tools, not the swarm. Confidence: high.
- The dominant agent failure mode is "code runs but physics is wrong": FEABench found executable code 79-88% of the time but a correct target on at most 2 of 15 problems, with interface-name hallucination and solver defaults (293.15 K) masquerading as answers. Tools must return validation signals (reaction balance, BC dimensionality, units, convergence), not just numbers. Confidence: high.
- GeoFEM-Bench (Dec 2026) is the first published result of Claude driving an FE program over MCP: 0.79 overall, 0.97 on completed tasks with 0.3% median error, but 10 of 54 tasks timed out because the agent was never told its time budget. Expose budgets, progress and cancellation as tools. Confidence: high.
- Open-source front-ends (PrePoMax, FreeCAD FEM, ElmerGUI, Salome-Meca) are weak for structural reasons: GUIs lag solvers, state is not round-trippable, and they are GUI-first rather than document-first. PrePoMax (GPL-3.0; C#/.NET, VTK 9.7.1, Netgen, Gmsh 4.13) proves the component stack but its license blocks code reuse. Confidence: high.
- Well-funded entrants (Neural Concept USD 100M Dec 2025, PhysicsX USD 300M Jun 2026, Luminary Cloud USD 72M Sep 2025, Synera USD 40M Apr 2026, Quanscient EUR 10M May 2026) are all cloud and/or surrogate-model plays aimed at enterprises. None targets the single-user local workstation. Do not compete on surrogates in v1; compete on latency, transparency and agent ergonomics. Confidence: medium.
- Recommended posture: solver-agnostic study document plus curated typed MCP tools plus one escape hatch; two-fidelity solve path (fast GPU linear/modal, full-fidelity fallback); sweeps as first-class objects; every result carries validation metadata. Confidence: medium (design opinion).

## 2. Findings by key question

### 2.1 Commercial tools

**Autodesk Fusion Simulation.** Autodesk's help page states plainly that "Fusion Simulation studies run in the cloud and rely on cloud computational services" and lists the eleven study types; Electronics Cooling is still "Tech Preview" [3]. Pricing is in Autodesk tokens: Linear Static is included in the subscription; Modal, Thermal, Thermal Stress and Shape Optimization cost 3 tokens; Nonlinear Static, Event Simulation, Buckling, Injection Molding and Electronics Cooling cost 6 tokens [1][2]. Flex tokens are USD 3 each (previously 100 for USD 300, now a 33-token USD 99 minimum) [4], so one nonlinear study is USD 18 unless you buy the Simulation Extension (UK store: GBP 1,428/year; a forum user cites ~USD 1,600/year, unverified) [8][5]. Solvers: an Autodesk product manager wrote that Event Simulation "is powered by another Autodesk solver using Explicit solving technology, not the Autodesk Nastran solver" [9]; Autodesk's blog calls it the "Autodesk Explicit Solver", which removes failed elements and approximates quasi-static problems by switching to inertia-free motion [10]; an AU 2022 class says the Explicit Dynamic and Explicit Quasi-Static solvers also ship in Inventor Nastran [11]. Inferred: the implicit study types run on Autodesk Nastran; no current help page names it. Complaints when local solving was removed (2022): "local ~15 seconds vs cloud ~6 minutes", a study that "ran for 4 hours and never got past 5%", cloud "nearly the same if not slower than a 10 year old laptop", outages, and a thread titled "Removing local analysis was consumer hostile" [5][6][7]. Autodesk's Fusion MCP servers (local desktop server at http://127.0.0.1:27182/mcp over Streamable HTTP, a cloud Fusion Data server, and Fusion Compute with "more than 7,000 endpoints behind a single execute tool") cover modeling, data and command execution; I found no simulation tools in Autodesk's MCP documentation, only in third-party beta add-ins [12][13][14].

**Altair SimSolid and Inspire.** SimSolid is meshless; it classifies geometry on import, approximates with high-order functions and refines locally in adaptive passes; the DEVELOP3D reviewer's motorcycle frame solved "in just three seconds" and typical solves are "an order of magnitude faster" than traditional codes [15]. It covers linear and nonlinear structural, modal, transient, frequency and random response, and thermal [15]; 2025 added temperature-dependent properties, superelement import/export and an NX connector; 2026 added rotordynamics [18][19]. Ratings are good (G2 4.3/5 from 178 reviews) but the complaints are instructive: accuracy "for small shapes and local studies", "some strange results that I can not explain", and "opaque mathematical models, making it hard to see how calculation parameters affect results" [16][17]. The Fusion plug-in only exports solids [20]. SimSolid Cloud (April 2023) runs as an Onshape-enabled app [21][22]. Inside Inspire the user picks SimSolid (linear static and modal, analysis only, "significantly faster") or OptiStruct (optimization, nonlinear, dynamics) in preferences, a clean two-solver UX [23]. Pricing: not published; not found.

**Ansys Discovery and Mechanical.** Discovery's live physics is CUDA-only ("only NVIDIA discrete GPUs"), Explore stage needs 4 GB VRAM minimum, 8 GB recommended, and Ansys says results "are less precise in Explore than in Refine", where Refine hands off to the Mechanical and Fluent solvers [25][26]. 2025 R2 added random vibration, a maximum shear stress result and shared-topology support [24]. Pricing is sales-only; one user complained that matching the old Ultimate tier "more than doubled" in price [29]. Ansys 2025 R2 (29 July 2025) introduced the Ansys Engineering Copilot across Mechanical, Discovery, Fluent and others, built on "AnsysGPT" over GPT-4o via Azure AI Foundry; it is a knowledge assistant, not an autonomous setup agent [27][28].

**SimScale.** G2 4.6/5 (272 reviews), Capterra 4.5 (140). Praise: ease of use, support, affordability. Complaints: "minimum annual core hours and fee", slow runs, meshing issues, steep learning curve, complex geometry; quote-based pricing with a free tier of 10 simulations [30]. SimScale is the most direct prior art for the owner's concept: its MCP server (every plan; runs consume core hours, some AI tools consume AI credits) exposes project management, CAD import and cleanup, setup for CFD/FEA/thermal/EM including materials, BCs, contacts and numerics, meshing, parallel runs with monitoring, and results extraction; actions run under the user's permissions with an audit trail; an external agent "does not get SimScale's built-in simulation expertise" and must bring its own methods [31]. The in-app SimScale Agent reads the simulation tree, applies changes and reports what it set; prompts can stop before execution ("build and validate but do not run"), it asks clarifying questions, and the docs warn it "can make mistakes" [32]. SimScale claims 900,000+ engineers accessed the agents and ~20,000 agent-run simulations [34]; it also ships inside Onshape [33]. A Feb 2026 SimScale-Hexagon partnership around the Marc nonlinear solver appeared in a search snippet; URL not captured, unverified.

**Onshape Simulation.** Launched October 2022 on PTC's TrueSOLID from the 2018 Frustum acquisition; linear static first, modal later [37][38]. Limits: fully constrained model or inertia relief; one modal study per assembly, max 15 modes, no damping or dynamic loads; thin-walled solids are slow [35][36]. Lesson: designer FEA can succeed with a tiny scope if it is instant and always available.

**nTop.** Implicit geometry with GPU preview since nTop 3.0 (10-100x) and NVIDIA investment in October 2024 [41]; at GTC on 4 April 2025 it showed implicit modeling plus automated simulation plus ML exploring hundreds of designs, and its 2025 summit featured meshless simulation at Siemens Energy [39][40]. nTop and CoreWeave ran 10,000 LES cases in 32 hours [42]: "spin up a lot of runs" is a cloud-scale pattern the owner wants locally.

**SolidWorks Simulation and Abaqus.** The SolidWorks complaint corpus is about meshing: curvature-based mesher crashing on assemblies while standard mesh succeeds, compatible-mesh failures, small faces and short edges; resellers publish "fix failed mesh" procedures recommending 2-3 retries with smaller elements and splitting bodies to isolate failures [43][44][45]. Abaqus (G2, 54 reviews): accurate and powerful, "UI is simple, it is not modern", meshing "could be improved", high cost; tokens irritate (one CAE token per user; minimum 5 solver tokens per job, rising with cores) [46][47]. Dassault's answer is AI companions: AURA (2025, Mistral-powered) in SOLIDWORKS, SIMULIA "LEO" conversational design-performance analysis, and Marie/Leo at 3DEXPERIENCE World 2026 [88][89][90]. Siemens: Simcenter X Advanced (Nov 2025) with "AI-driven guidance", NX Design Copilot (July 2025), and a 2026 vision of orchestrated task agents (Siemens claims up to 50x, unverified) [85][86]; Altair is now part of Siemens and HyperWorks 2025 can deploy PhysicsAI surrogates as solvers [87]. Hexagon Copilot is context-sensitive help [91].

Table 1. Commercial reference points

| Tool | Solve model | Scope relevant to owner | Speed signal | What users complain about |
|---|---|---|---|---|
| Fusion Simulation | Cloud only, tokens | All 9 target types (EC in preview) | Minutes; queue delays | Cloud-only, USD 3/token, slow, outages |
| SimSolid / Inspire | Local meshless, adaptive | Static, nonlinear, modal, dynamics, thermal | Seconds | Opaque method, small features, odd results |
| Ansys Discovery | Local GPU (CUDA) live + Refine | Structural, thermal, fluids | Seconds (Explore) | Less precise live stage, price, NVIDIA-only |
| SimScale | Cloud, core hours; MCP + agent | FEA, thermal, CFD, EM | Slow per reviews | Min annual fee, meshing, learning curve |
| Onshape Simulation | Cloud, in-CAD | Linear static, modal (15 modes) | Fast for small scope | Scope limits, constraint requirements |
| SolidWorks Sim / Abaqus | Local CPU | Broad | Minutes to hours | Mesh failures, tokens, dated UI |

### 2.2 Open-source front-ends

**PrePoMax** (University of Maribor, Matej Borovinsek). GPL-3.0; C#/.NET with a C++ library wrapping VTK 9.7.1; Netgen and Mmg meshers, Gmsh 4.13.0 SDK, OpenCASCADE; moved from GitLab (archived) to GitHub [49][50]. Releases: v2.3.0 on 23 March 2025, v2.4.0 on 9 October 2025; pages for v2.5.0 and v2.6.0 (Nastran-CalculiX mesh converter, editing existing CalculiX keywords, kinematic and distributing coupling) exist without dates I could confirm [48][52]. CalculiX forum users call it "the best open-source FEA pre-post of all the existing ones, regardless of the solver"; the same thread notes beams were not yet supported and ex-Abaqus users end up editing .inp text [53]. Why it is "weak" for the owner's purpose: a mouse-first tree-and-viewport app with no scripting or API surface for agents, and GPL-3.0 prevents linking its code into a proprietary product. Its value is as a proven component list and a UX benchmark.

**FreeCAD FEM.** 1.0 (late 2024) added the CalculiX rigid-body constraint [55]; 1.1 (feature freeze Sept 2025) added Elmer static current (Joule heating), 2D electrostatics, many CalculiX features (beam sections, tie/hard/thermal contact, cavity radiation, amplitudes, membranes, trusses), Netgen hex-dominant and second-order meshing, multi-frame result pipelines with filters and plots, and frd-to-VTK export [54]. Still missing per the same post: the refactored CalculiX solver is "not yet fully developed", unit handling and color legend issues, mixed meshes, multistep analyses [54]. The Pardiso solver "is not open-source, requires a different build of CalculiX (ccx_dynamic)" [56]. FreeCAD's strength is a Python-scriptable, document-based model (every constraint is an object), exactly what an agent needs; its weakness is a generic CAD GUI never designed around a solve-iterate loop.

**Mecway.** USD 500 perpetual with one year of updates; free version limited to 1,000 nodes; bundles CalculiX for nonlinear and supports OpenRadioss for explicit; version appears to be 28 [57][58][59]. A LISA fork, and proof that a one-developer FEA GUI with a bundled GPL solver run as a separate process is a viable product shape.

**Salome-Meca / code_aster.** salome_meca 2025 was "released at the beginning of 2026" per a CSMA 2026 paper [60]; SALOME 9.15 lists Linux platforms only [61]; Windows users rely on third-party ports or containers [62]. code_aster is GPL (sources disagree on v2 vs v3; check the release) [60]. Powerful but the GUI is widely described as inconvenient, and Windows support is the blocker for this owner.

**ElmerGUI.** Elmer "has not good capabilities for geometry generation and meshing" so both are imported; "the solvers are updated much more frequently than the GUI"; the GUI cannot import hand-written SIF files because it keeps state in XML; the GUI manual targets Elmer 9.0 while Elmer is at 26.2.1 (April 2026) [63][64][65]. The canonical failure mode: GUI state and solver input diverge.

**FEniCS-based GUIs.** I found no maintained general-purpose GUI for FEniCSx; FEniCS appears in the landscape only as the backend of research agents (MechAgents and successors). Gap.

Table 2. Open-source front-ends

| Tool | License | Stack | Solvers | Latest seen | Weakness for agent use |
|---|---|---|---|---|---|
| PrePoMax | GPL-3.0 | C#/.NET, VTK 9.7.1, Netgen, Gmsh | CalculiX | v2.4.0 Oct 2025 (2.6.0 undated) | No API, GPL, beams late |
| FreeCAD FEM | LGPL (FreeCAD) | C++/Python, Gmsh/Netgen | CalculiX, Elmer, (Mystran, Z88 older) | 1.1 (freeze Sept 2025) | Unit/legend bugs, generic GUI |
| Mecway | Commercial USD 500 | Proprietary | Own + CalculiX + OpenRadioss | v28 | Closed, Windows GUI only |
| Salome-Meca | GPL | Qt/Python | code_aster | 2025 (early 2026) | Linux-first, heavy GUI |
| ElmerGUI | GPL | Qt | Elmer | Elmer 26.2.1 | GUI lags solver, no SIF import |

Licensing note (verified here): CalculiX GPL [66], code_aster GPL, PrePoMax GPL-3.0. Gmsh GPL and Netgen LGPL per background knowledge, not re-verified. Running GPL solvers as separate processes over files is how commercial products (Mecway) avoid copyleft; linking GPL code is not.

### 2.3 AI plus simulation

**Academic agents, 2023-2026.** MechAgents (Ni and Buehler, Nov 2023) showed LLM agent teams writing, running and self-correcting FEM code for elasticity problems [67]. Tian and Zhang (Aug 2024, revised Nov 2025) ran 1,120 AutoGen trials: only a three-agent Coder-Executor-Critic team produced physically and visually correct results; redundant reviewers lowered success; failure modes were affirmation bias (a rebuttal agent endorsed outputs, including wrong ones, 85-92% of the time), premature consensus, and a verification-validation gap where code that runs but is physically wrong passes undetected [68]. FEABench (Google, April 2025; 15 verified COMSOL problems plus 200 parsed): Claude 3.5 Sonnet executability 0.79 but valid target 1/15; a multi-turn agent raised executability to 0.88 and valid targets to 2/15; the paper notes "LLMs are prone to hallucinating the interface choice", that "API messages alone will not contain information about inconsistencies with the problem description", and that a failed solve can export a default (293.15 K) that looks like an answer; a Python SWE-agent variant reached 11 valid targets and 4 strict passes [69]. FeaGPT (Oct 2025) drives CalculiX end to end (geometry, adaptive mesh, inferred BCs) across 432 NACA configurations, but reports no quantitative accuracy [70]. Geng et al. (Oct 2025) used Llama-3.3-70B agents for 2D frame analysis [71]. ALL-FEM (Mar 2026) fine-tuned small models to 71.79% correct code on 39 problems [72]; VFEAgent (May 2026) goes from engineering drawings to FEA [73]. Shi and Zhang (Sept 2026) is the most actionable: a single-agent harness scored 96.4% on FoamBench vs 88.2% for multi-agent CAE systems; execution-feedback repair lifted accuracy from 71.8% to 96.4%; supplying solver tutorials lifted 80.9% to 96.4%; scripted reflection added nothing [74]. GeoFEM-Bench (Dec 2026): Claude Opus 5.5 drove Tellus3D over MCP on 54 geotechnical tasks with web disabled; 0.79 overall, 0.97 on the 44 completed tasks with 0.3% median error, 0.56 on field cases needing judgement, ~USD 2.97/task; 10 timeouts because "the agent was never told its time limit" and refined-mesh runs overran; axisymmetric tasks timed out disproportionately (5 of 11) [75]. CFD agents corroborate: Foam-Agent 88.2% on 110 cases vs 55.5% for MetaOpenFOAM; Foam-Agent v2 moved to a modular MCP architecture [76][77][78].

**Vendor copilots.** Ansys Engineering Copilot (knowledge assistant on GPT-4o) [27][28]; SimScale Agent and MCP (setup agent plus open tool surface) [31][32]; COMSOL v2027 MCP server over stdio covering geometry, mesh, physics, solve and results, "not tied to one AI vendor", demonstrated with NVIDIA Nemotron [82][83][84]; Dassault AURA/LEO [88][89]; Siemens Simcenter X guidance and NX Copilot [85]; Synera (USD 40M April 2026) uses low-code workflows as agent tools and reports using MCP [92]. Pattern: 2025 was "chat help", 2026 is "agent runs the setup through a protocol".

**MCP servers for CAD/CAE.** Autodesk Fusion local/data/compute servers [12][13]; community Fusion servers (one exposes 51 tools plus a run-arbitrary-Python hatch); CAE-Agent-Hub (MIT) wraps CalculiX as a FastMCP server (parse .inp, inspect design variables, edit in place, run ccx, read .dat, sizing optimizer) and bridges Abaqus/CAE, Ansys Fluent/Mechanical/AEDT, HyperWorks and a FreeCAD-Elmer-ParaView pipeline over local TCP [79][80]; a separate Abaqus MCP server cannot start CAE headlessly [81]. Right: file-based decks as the unit of agent editing; design variables surfaced explicitly. Missing: validation tooling, result semantics, any UI.

### 2.4 Startups and new entrants (2025-2026) and architecture clues

- Neural Concept (Lausanne): USD 100M Series C on 18 Dec 2025 led by Goldman Sachs Growth Equity; geometric deep learning surrogates; generative CAD promised early 2026 [95]. Clue: surrogate-first, enterprise, cloud.
- PhysicsX (London): USD 300M Series C on 8 June 2026 led by Temasek at ~USD 2.4B after a USD 135M Series B in June 2025 [96]. Clue: physics AI models trained on simulation data.
- Luminary Cloud: USD 72M Sept 2025 after USD 115M in 2024; GPU-native CFD billed per GPU-minute; "Lumi" meshing assistant; no structural product found [93][94].
- Synera: USD 40M April 2026; agents over low-code workflows wrapping CAD/CAE/PLM [92].
- Quanscient (Tampere): cloud-native FE multiphysics, priced by parallel cores, EUR 10M Series A May 2026, surrogate datasets Dec 2025; 100x claims are vendor-side [99].
- Navier AI (YC W24): web CFD on OpenFOAM, "agent-driven engineering platform", pre-trained models on Rescale claiming 1000x (vendor claim) [98].
- Vinci4D: AI simulation for chip design positioned as an FEA alternative, USD 46M reported Dec 2025 [97]; later USD 250M figure inconsistent, unverified.
- Fraunhofer RISTRA: GPU-resident FEM including assembly and a massively parallel linear solver; 10-100x claims, 93x on a RONAL wheel rim, >10M DOF, TET4/TET10/TET20, linear static small deformation, nonlinear only for selected materials; licensed to CAD/CAE vendors rather than sold to users [100]. This is the best public evidence that the owner's "GPU everything" thesis works for linear statics.
- Coreform: grant for isogeometric analysis on GPU (date not confirmed) [101].

Inference: venture money is in surrogates and cloud; the technical proof points for the owner's architecture are RISTRA, Discovery and SimSolid, none open or local-agent-friendly.

### 2.5 Design lessons (each tied to evidence)

1. Local-first, unmetered solving is the product. Fusion's cloud-only switch produced the most hostile threads in its forum; a local RTX A6000 solving modal in seconds beats USD 9 and a queue [5][6][7][1][4].
2. Set hard latency budgets per study type: SimSolid solves linear statics in seconds [15], Discovery renders live results [26], Onshape is instant within scope [37]. Target sub-10 s linear static and modal on typical parts, and show progress for anything longer.
3. Two fidelities, one model: Discovery's Explore/Refine and Inspire's SimSolid/OptiStruct switch [26][23]. Offer a fast GPU path for linear/modal/thermal and a full-fidelity path for nonlinear/contact/explicit, with identical inputs.
4. Meshing is where trust dies. SolidWorks, SimScale and Abaqus complaints center on mesh failures [43][44][30][46]. Automatic meshing must return structured diagnostics (which face, why, suggested fix), and mesh independence checks should be a tool, not a tutorial.
5. The study is a document, not GUI state. ElmerGUI cannot reload hand-written SIF because its state lives in XML [63]; FreeCAD's object model and CalculiX .inp decks are what agents actually edit [54][79]. Make a serializable, diffable study file the single source of truth for UI and MCP alike.
6. Sweeps are first-class. nTop/CoreWeave ran 10,000 cases [42]; FeaGPT ran 432 [70]; Quanscient sells parallel exploration [99]. A "parametric study" object with a results table should be the hero screen, not an afterthought macro.
7. Build the harness, not the swarm. Single agent plus execution feedback plus docs outperformed multi-agent systems [74]; critics show affirmation bias [68]. Spend effort on tool quality and documentation resources served over MCP.
8. Return validation, not just values: reaction balance vs applied loads, BC dimensionality, unit consistency, convergence and warnings, and explicit "did not converge" states rather than defaults that look like answers [69][68].
9. Expose budgets and progress. GeoFEM-Bench lost 10 of 54 tasks to timeouts because the agent was never told its limit [75]. Provide runtime estimates, elapsed time, a cancel tool, and a cheap "preview mesh and DOF count" tool.
10. Ship domain knowledge as resources. Solver tutorials gave the largest measured gain (80.9% to 96.4%) [74]; FEABench's in-context physics docs raised model-tree scores [69]. Serve material libraries, BC recipes and verification cases over MCP.
11. Human-in-the-loop by default: SimScale's agent can "set up and validate but not run", summarizes BCs and asks clarifying questions [32]; its MCP logs every action with scoped permissions [31]. Mirror this with a review step and an audit log.
12. Curate tools; keep one escape hatch. Autodesk's 7,000-endpoint execute tool is powerful but opaque; community servers add a raw-Python hatch [13]. Offer 20-40 typed tools plus a guarded script tool, and avoid tool sets that change between releases [12].
13. Transparency beats magic: the SimSolid complaint "opaque mathematical models" [16] shows users want to see adaptivity passes, error estimates and convergence. Expose them in UI and in tool outputs.
14. Reuse open components, not GPL code: PrePoMax's VTK/Netgen/Gmsh stack is proven [49]; Mecway shows a bundled GPL solver behind a process boundary is a shippable commercial pattern [57][58].
15. Scope ruthlessly for v1, as Onshape did (linear static plus modal, limits documented) [35][37]; users accept limits when the tool is instant and honest.

## 3. Risks, unknowns, and what to prototype first

Risks: (a) fast paths that are "less precise" (Discovery) or "opaque" (SimSolid) erode trust unless error indicators are shown; (b) FP64 on Ampere GA102 is 1/32 of FP32 (owner's note), so a GPU linear path may need mixed precision with iterative refinement, which RISTRA does not publicly document; (c) GPL contamination if CalculiX, code_aster or Gmsh are linked rather than spawned; (d) agents trusting defaults (FEABench) when tools return bare numbers; (e) STEP export from Fusion loses parametric intent, limiting sweeps to geometry the app can regenerate itself.

Unknowns: SimSolid and Discovery pricing; whether Autodesk will add simulation tools to its MCP servers; the SimScale-Hexagon Marc arrangement; Reddit sentiment (uncrawlable); RISTRA licensing terms; Coreform's status.

Prototype first (two weeks): one typed MCP tool chain "import STEP -> auto mesh with diagnostics -> linear static -> summary with reaction balance", run by Claude Code on a bracket with a 2-6 mm thickness sweep, timed end to end. Success is sub-30 s per case on CPU with CalculiX plus a measured GPU baseline.

## 4. Decisions for the owner

1. Solver posture for v1: wrap a mature open solver (CalculiX, GPL, as a separate process over .inp/.frd files) for breadth across static, modal, thermal, buckling and nonlinear, and build the GPU fast path only for linear static and modal where RISTRA and Discovery prove the payoff. This yields a usable v1 in months and mirrors Mecway's shipped pattern; a from-scratch general GPU solver is the multi-year trap.
2. Meshed vs meshless: stay mesh-based with strong automatic meshing and diagnostics; treat meshless as a later fast-preview option, because meshless accuracy complaints concentrate on exactly the local stress details that thickness decisions depend on.
3. MCP surface: a study document plus 20-40 curated typed tools (geometry, mesh, materials, BCs, solve, sweep, results, validate) plus one guarded script tool, served from one long-running local server the UI also uses. Preferred over a raw "execute anything" tool because the evidence favors execution feedback and validation over breadth.
4. UI philosophy: a results-first workspace (sweep table, convergence and validation panel, 3D viewer) with the agent conversation beside the study tree, as SimScale does, rather than a ribbon pre-processor; the primary operator is the agent and the human's job is review.

## 5. Sources

1. https://help.autodesk.com/cloudhelp/ENU/Fusion-CloudCredits/files/GUID-97268379-A0C4-4426-8929-2FB3F3FB439C.htm - Fusion simulation token costs per study type.
2. https://autodesk.com/flexratesheet-ppr - Flex pay-per-result rate sheet (basic 3, advanced 6 tokens).
3. https://help.autodesk.com/cloudhelp/ENU/Fusion-Simulate/files/GUID-8CC26683-A6DD-4FDC-80BD-0DC40D7ACAF2.htm - Fusion studies run in the cloud; study types; EC tech preview.
4. https://adsknews.autodesk.com/en/news/autodesk-for-small-business-update-making-it-more-affordable-to-get-started-with-autodesk-flex/ - Flex minimum 33 tokens for USD 99 (USD 3/token).
5. https://forums.autodesk.com/t5/fusion-support-forum/fusion-360-cloud-solving-will-be-the-only-option-available-for/td-p/11342929 - cloud-only thread; speed/cost complaints.
6. https://forums.autodesk.com/t5/fusion-support/removing-local-analysis-was-consumer-hostile-and-is-screwing-my/m-p/11860213 - backlash.
7. https://forums.autodesk.com/t5/fusion-support-forum/new-cloud-simulation-requirement-is-completely-unacceptable/td-p/11422080 - backlash.
8. https://www.autodesk.com/uk/products/fusion-360/simulation-extension - UK extension price GBP 1,428/yr.
9. https://forums.autodesk.com/t5/design-validate-document/getting-to-know-the-event-simulation-study-type-in-fusion-360/m-p/6714623/highlight/false - Autodesk PM: event sim uses explicit solver, not Nastran.
10. https://www.autodesk.com/products/fusion-360/blog/whats-new-in-fusion-360-event-simulation-analysis-now-available/ - Autodesk Explicit Solver behavior.
11. https://www.autodesk.com/autodesk-university/class/Fusion-360-Event-Simulation-under-hood-based-real-crash-accidents-2022 - explicit solvers also in Inventor Nastran.
12. https://help.autodesk.com/cloudhelp/ENU/Fusion-MCP/files/FMCP-OVERVIEW.htm - Fusion MCP servers overview, dynamic tooling.
13. https://www.autodesk.com/products/fusion-360/blog/autodesk-fusion-mcp-explained-connect-ai-workflows/ - three servers, 7,000 endpoints behind execute (fetch blocked; search snippet).
14. https://claude.com/marketplace/connectors/autodesk-fusion - local-only Fusion connector; modeling scope.
15. https://develop3d.com/simulation/review-altair-simsolid-simulation/ - SimSolid review, 3 s solve, analysis types.
16. https://g2.com/products/altair-simsolid/reviews - SimSolid ratings and complaints.
17. https://capterra.com/p/160500/SIMSOLID/reviews/ - SimSolid complaints ("strange results").
18. https://help.altair.com/ss/en_us/topics/simsolid/release_notes/rn_2025_simsolid_r.htm - SimSolid 2025 features.
19. https://help.altair.com/ss/en_us/topics/simsolid/release_notes/rn_2026_simsolid_r.htm - SimSolid 2026 features.
20. https://help.altair.com/ss/en_us/topics/simsolid/get_started/plugins_cad_cae_r.htm - Fusion plug-in exports solids only.
21. https://altair.com/newsroom/news-releases/altair-releases-altair-simsolid-cloud - SimSolid Cloud April 2023.
22. https://www.engineering.com/simsolid-cloud-breakthrough-no-meshing-no-defeaturing-structural-analysis-tool-now-available-as-an-onshape-enabled-cloud-application/ - SimSolid Cloud in Onshape.
23. https://help.altair.com/inspire/en_us/topics/inspire/structure/solver_options_structures_c.htm - Inspire SimSolid vs OptiStruct.
24. https://www.ansys.com/blog/whats-new-ansys-discovery-2025-r2 - Discovery 2025 R2 features.
25. https://innovationspace.ansys.com/knowledge/forums/topic/ansys-discovery-hardware-requirements-2025-r2/ - NVIDIA-only, VRAM minimums.
26. https://innovationspace.ansys.com/knowledge/?p=159582 - Explore less precise than Refine.
27. https://www.ansys.com/news-center/press-releases/7-29-25-r2-accelerates-innovation-with-ai - Ansys 2025 R2, Engineering Copilot.
28. https://www.ansys.com/blog/work-faster-smarter-with-ansys-engineering-copilot - AnsysGPT on GPT-4o.
29. https://innovationspace.ansys.com/forum/forums/topic/about-subscription-fee - Discovery pricing via sales; price-doubling complaint.
30. https://capterra.com/p/145960/SimScale/ and https://www.g2.com/products/simscale/pricing - SimScale ratings, free tier, complaints.
31. https://www.simscale.com/technology/mcp/ - SimScale MCP server capabilities and principles.
32. https://www.simscale.com/docs/the-simscale-agent/ - SimScale Agent behavior and guardrails.
33. https://www.engineering.com/simscale-launches-engineering-ai-agent-within-onshape/ - agent inside Onshape.
34. https://www.nafems.org/about-us/media/news/industrynews1003/simscale-opens-engineering-ai-agent-to-its-global-community-helping-to-attract-engineers-to-hardware-and-upskill-the-next-wave-of-talent/ - SimScale usage claims.
35. https://cad.onshape.com/help/Content/modal_simulation.htm - Onshape modal limits.
36. https://www.onshape.com/en/blog/fea-design-engineers-cad-integrated-linear-static-analysis - constraint requirement, inertia relief.
37. https://www.ptc.com/en/blogs/corporate/ptc-delivers-cloud-native-simulation-in-onshape - TrueSOLID, Oct 2022 launch.
38. https://www.digitalengineering247.com/article/ptc-adds-designer-targeted-simulation-to-cloud-cad-onshape/fea - Frustum lineage.
39. https://www.ntop.com/resources/videos/ntop-2025-nvidia-gtc-presentation/ - nTop GTC 2025.
40. https://www.ntop.com/ntop-computational-design-summit-2025/ - meshless simulation at Siemens Energy.
41. https://www.fabbaloo.com/news/ntopologys-gpu-acceleration - nTop GPU mode, NVIDIA investment.
42. https://coreweave.com/blog/10000-les-simulations-in-32-hours-ntop-and-coreweave-hit-nasas-cfd-2030-target - 10,000 runs in 32 h.
43. https://help.solidworks.com/2024/english/SolidWorks/cworks/c_meshing_tips.htm?format=P - SolidWorks mesh failure guidance.
44. https://www.goengineer.com/en-us/blog/fix-failed-mesh-solidworks-simulation - reseller mesh troubleshooting.
45. https://forum.solidworks.com/thread/232135 - curvature mesher crash report.
46. https://www.g2.com/products/abaqus/reviews - Abaqus usability and cost reviews.
47. https://engineering.purdue.edu/ECN/Support/KB/Docs/Abaquslicensing - Abaqus token mechanics.
48. https://prepomax.fs.um.si/downloads/ - PrePoMax v2.4.0 (9 Oct 2025).
49. https://github.com/PrePoMax/PrePoMax - GPL-3.0, C#/.NET, VTK 9.7.1, Netgen, Mmg, Gmsh 4.13.
50. https://gitlab.com/MatejB/PrePoMax - archived origin, moved to GitHub.
51. https://prepomax.fs.um.si/ - project home; undated 2.5.0/2.6.0 feature pages.
52. https://prepomax.discourse.group/t/a-new-prepomax-version-v2-3-0-has-been-released/2572 - v2.3.0 23 Mar 2025.
53. https://calculix.discourse.group/t/where-to-start-with-open-source-fea/969 - community opinions on PrePoMax/FreeCAD/Salome.
54. https://www.freecad.org/news/what-is-new-in-fem-for-freecad-1-1/ - FreeCAD 1.1 FEM features and gaps.
55. https://blog.freecad.org/2024/09/28/major-fem-workbench-improvements-for-freecad-1-0/ - FreeCAD 1.0 FEM.
56. https://wiki.freecad.org/FEM_SolverCalculixCcxtools/en - Pardiso/ccx_dynamic note.
57. https://mecway.com/buy.html - USD 500 perpetual license.
58. https://mecway.com/ - CalculiX and OpenRadioss integration.
59. https://www.wikipedia.org/wiki/Mecway - 1,000-node free limit.
60. https://csma2026.sciencesconf.org/689811/document - salome_meca 2025 released early 2026.
61. https://www.salome-platform.org/?p=2912 - SALOME 9.15 Linux platforms.
62. https://discourse.salome-platform.org/t/how-to-install-meca-cfd-hydro-trust-on-windows/316 - Windows install difficulty.
63. https://www.elmerfem.org/forum/viewtopic.php?p=27996 and https://elmerfem.org/forum/viewtopic.php?p=1877 - ElmerGUI lags solvers; SIF import limit.
64. https://en.wikipedia.org/wiki/Elmer_FEM_solver - Elmer 26.2.1 (April 2026).
65. https://diposit.ub.edu/dspace/bitstream/2445/66496/6/ELMER-Guide_to_FEM_simulations_v02.pdf - Elmer geometry/meshing weakness.
66. https://dhondt.de/ - CalculiX home, GPL.
67. https://arxiv.org/abs/2311.08166 - MechAgents.
68. https://arxiv.org/abs/2408.13406 - Tian and Zhang multi-agent FEA reliability.
69. https://arxiv.org/html/2504.06260 - FEABench results and error discussion.
70. https://arxiv.org/abs/2510.21993 - FeaGPT.
71. https://arxiv.org/abs/2510.05414 - Geng et al. multi-agent frame analysis.
72. https://arxiv.org/pdf/2603.21011 - ALL-FEM.
73. https://arxiv.org/html/2605.28978v1 - VFEAgent.
74. https://arxiv.org/abs/2609.03718 - Shi and Zhang, single-agent harness vs multi-agent.
75. https://arxiv.org/abs/2612.09252 - GeoFEM-Bench (Claude over MCP).
76. https://arxiv.org/abs/2505.04997 - Foam-Agent (88.2%; v2 MCP).
77. https://arxiv.org/pdf/2407.21320 - MetaOpenFOAM.
78. https://arxiv.org/pdf/2501.06327 - OpenFOAMGPT.
79. https://deepwiki.com/Cai-aa/CAE-Agent-Hub - CAE-Agent-Hub servers and architecture (third-party summary).
80. https://mcpservers.org/servers/github-com-cai-aa-cae-agent-hub-tree-main-mcp-calculix - CalculiX MCP tools, MIT.
81. https://github.com/jianzhichun/abaqus-mcp-server - Abaqus MCP, live CAE only.
82. https://www.comsol.com/release/v2027 - COMSOL v2027 MCP server.
83. https://www.comsol.com/support/learning-center/article/setting-up-the-comsol-mcp-server-to-integrate-ai-agents-168382 - stdio transport.
84. https://www.comsol.com/press-release/system-level-modeling-and-agentic-ai-take-the-spotlight-in-comsol-multiphysics-version-2027-14722 - vendor-neutral AI statement.
85. https://news.siemens.com/hu-hu/siemens-simcenter-x-advanced-2025/ - Simcenter X Advanced, Nov 2025.
86. https://blogs.sw.siemens.com/art-of-the-possible/agentic-ai-aided-engineering/ - Siemens task agents vision (claims unverified).
87. https://altair.com/newsroom/news-releases/altair-releases-altair-hyperworks-2025 - HyperWorks 2025, PhysicsAI as solver.
88. https://www.3ds.com/newsroom/corporate-blog/3dxw26-day-2-recap-new-age-ai-industry - Dassault AURA, Marie, Leo.
89. https://3dswym.3dexperience.3ds.com/wiki/3dexperience-platform-user-s-community/simulia-what-s-new-generative-experiences-virtual-companions_le5D2yJFT-Cexmhua11QrA - SIMULIA LEO.
90. https://develop3d.com/cad/new-solidworks-ai-agents-added-at-3dexperience-world/ - SolidWorks AI agents.
91. https://www.hannovermesse.de/en/news/news-articles/taking-off-with-industrial-copilots - Hexagon Copilot description.
92. https://www.synera.io/ai-agents and https://www.synera.io/news/agentic-ai-automation-trends-in-engineering - Synera agents, MCP mention.
93. https://siliconangle.com/2025/09/15/luminary-cloud-raises-72m-advance-ai-driven-physical-product-design/ - Luminary USD 72M.
94. https://www.engineering.com/luminary-cloud-aims-to-disrupt-the-cae-space/ - Luminary GPU CFD, per-GPU-minute pricing.
95. https://tech.eu/2025/12/18/neural-concept-raises-100m-to-scale-ai-native-engineering/ - Neural Concept USD 100M.
96. https://physicsx.ai/newsroom/physicsx-announces-300m-series-c-to-accelerate-physics-ai-for-industrial-engineering - PhysicsX USD 300M.
97. https://siliconangle.com/?p=723626 - Vinci4D USD 46M (snippet-level; unverified detail).
98. https://ycombinator.com/companies/navier-ai and https://rescale.com/?p=81555 - Navier AI profile and Rescale claims.
99. https://www.nafems.org/community/consultancies-software/vendors/quanscient-allsolve/ and https://www.nafems.org/about-us/media/news/industrynews1003/quanscient-raises-10m-series-a-to-advance-ai-quantum-and-multiphysics-simulation-platform/ - Quanscient.
100. https://www.igd.fraunhofer.de/content/dam/igd/flyer/automotive/2023-05-09_IET_Flyer_Ristra-EN_web.pdf and https://www.businesswire.com/news/home/20221118005397/en/Fast-structural-analysis-by-Fraunhofer-IGD-and-RISTRA/ - RISTRA speedups, scope.
101. https://www.nafems.org:443/about-us/media/news/industrynews1003/coreform-wins-major-grant-to-develop-isogeometric-analysis-for-gpu/ - Coreform GPU IGA grant (date unverified).
