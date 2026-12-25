# Build plan: the FEA platform foundation (2026-12-19)

The single document the build starts from, written 2026-12-19 from the eight tool reviews. Labels: (E) = estimate, (U) = unverified.
Corrected on 2026-12-25 where the code went another way; those places say "as built". What is built is in `build-status.md`.

## 0. How to use this file

- **Precedence.** `owner-decisions.md` overrides everything, this file included. This file supersedes `synthesis.md` where they differ; the synthesis is background only (review-07 found about 40 contradictions with the owner's decisions). The deck needs a revision pass before anyone builds from it (R07 s1).
- **Needs vs suggestions.** Only the needs in owner-decisions.md are hard. Every pick, pin, threshold and pass criterion below is Claude's suggestion until the owner reviews it. Section 3 lists what waits on the owner.
- **Citations.** R01-R08 = `research/review/review-0N`, with section. O11/O12/O13 = `research/raw/opus-11/12/13`. S = synthesis.md. OD = owner-decisions.md. "web 12-19" = one of four read-only checks made today.
- **Machines.** A = this workstation: 3990X (64 cores), 128 GB, 2x RTX A6000 (sm_86, FP64 = 1/64 of FP32), driver 597.06, Windows 11 26H2, one C: RAID volume (R08). B = the machine in use since 2026-12-24: 3990X (64 cores), 256 GB, one A6000 that also drives the display, driver 595.97, Windows 11 build 22631. The plan had expected a 3970X (32 cores) with about 128 GB (OD); the figures for B below still rest on that.

## 1. What changed after the review

1. **GPU speed path = an FP32 matrix factored by cuDSS, refined by our own FP64 loop.** cuDSS refines in the matrix precision, and "downcast factors" runs an FP64 factorization first, the slow path on this card (R01 s3.1; R07 A1).
2. **The loop is PCG, not classical refinement.** Thin-wall TET10 can reach cond(K) 1e8-1e10 (E). FP64 CG preconditioned by the FP32 factor; GMRES-IR for indefinite systems; CPU FP64 fallback after about 50 iterations (R01 s3.2).
3. **Day-1 eigen driver: SciPy `eigsh` (ARPACK) shift-invert on our factorization**, as CalculiX does; CuPy `eigsh` rejects `M` and buckling mode. GPU block Lanczos/LOBPCG later. Modal and buckling gates add a run-twice determinism check (R01 s3.4; R02 s3.3).
4. **MUMPS in-process is the open CPU FP64 reference**; MKL PARDISO (closed) becomes an optional comparison lane (R01 s3.3).
5. **code_aster runs natively on Windows** (conda-forge win-64 nompi, 18.1.7-18.1.17, verified web 12-19): a candidate second oracle for nonlinear and contact (R02 s1).
6. **Own isoparametric TET10 kernels on Warp**, checked against scikit-fem; no FE framework has a native-Windows CUDA path for P2 tets (R02 s3.3).
7. **SolidCraft has its own Rust kernel and no .brep export, but its STEP carries face names when the export asks** (verified web 12-19) (R03 s3.5).
8. **The gate reads the raw STEP**: ShapeFix off, gate, then explicit healing with a recorded history. After the gate the engine writes an OCCT `.brep` plus a JSON face map once; Gmsh meshes that (R03 s3.3).
9. **Pins move**: build123d 0.14.0 in the dev group only (engine imports `OCP` only); Python 3.14.11; uv + a locked pixi side environment; no PyInstaller or installer (R03; R05; R08).
10. **Gmsh 5.0.0 stays, with two traps**: MSH 4.2 is the default, so hand over API arrays; official binaries are AGPL-3+ as a whole, which creates no duty while the tool is private (R04 s3.1).
11. **One command registry, three generated adapters** (FastMCP tool, FastAPI route, cyclopts CLI). An MCP task is a view over a durable SQLite job, because FastMCP's task store is in-memory. Claude Code desktop floor: v2.1.331 (R05 s3.1-3.2; R07; web 12-19).
12. **Post-processing runs in VTK 9.7.2 in Python**, not opus-09's Rust core; three.js only displays. WebView2 GPU (WebGL2 and WebGPU on the A6000) verified headless (R06). As built: pictures, Claude's included, are drawn off screen with VTK's own modules (`src/fea/viz/render.py`, `faces.py`); PyVista only converts a mesh to a VTK grid and its surface (`viz/grid.py`). Playwright is in the dev group and nothing uses it.
13. **Machine A facts**: no D: drive, no backup since leaving OneDrive (git + private remote first), and the driver update is not a day-1 blocker (R08 s1).
14. **V&V foundation and corrected numbers**: MMS, patch tests, same-mesh ccx parity, free benchmarks; FV52 first flexible mode 45.897 Hz; 3970X FP64 about 1.9 TFLOPS (32 x 3.7 GHz x 16), not 1.5 (R07).

## 2. Final stack, layer by layer

"Open?" = open source. Pins as of 2026-12-19.

| Layer | Component | Pick | Pin | License | Open? | Why it wins | Fallback / challenger | Review |
|---|---|---|---|---|---|---|---|---|
| Hardware/driver | GPU driver | NVIDIA RTX Enterprise Production Branch | 597.06 baseline; then newest R620 PB build listing the RTX A6000, same on A and B (D8) | NVIDIA | No | Matches CUDA 13.5; ISV-certified | Stay on R595 + `cuda-toolkit==13.2.*` | R08 s3; R07 A1 |
| Hardware/driver | Lanes | `fea doctor` reads hardware at start | A: 4x16 threads + GPU1; B: 2x16 + shared GPU | ours | Yes | Nothing hard-coded | - | R05 s3.5; R07 A1 |
| CUDA | Runtime | cuda-toolkit wheels | 13.5.1 | NVIDIA | No | No system toolkit needed | 13.2.* lock | R08 s3 |
| CUDA | Toolkit (dev only) | CUDA 13.5 U1 + VS Build Tools 2022 | 13.5.1; 17.14 | NVIDIA EULA; Microsoft | No | nvcc takes only MSVC on Windows | VS 2026 | R08 s3 |
| Math | GPU direct | cuDSS via nvmath-python | `nvidia-cudss-cu13==1.0.0.35`; `nvmath-python[cu13]==1.1.0` | NVIDIA proprietary, free; Apache-2.0 | No (D1) | Only packaged GPU sparse direct solver on Windows | STRUMPACK 8.1.0 (BSD) spike | R01 s3.1 |
| Math | FP64 outer loop | own PCG / GMRES-IR | - | ours | Yes | Needed in every design | CPU FP64 | R01 s3.2 |
| Math | Assembly, kernels | NVIDIA Warp | 1.20.1 | Apache-2.0 | Yes | Only permissive Python-to-CUDA JIT with Windows wheels | CuPy RawKernel | R01; R02 |
| Math | GPU arrays | CuPy [ctk] | 14.3.0 | MIT | Yes | Standard; lobpcg later | - | R01 |
| Math | CPU direct | MUMPS (`mumps-seq` + `python-mumps`, pixi) + OpenBLAS or AOCL-BLAS | 5.8.2 / 0.0.6; 0.3.34 or 5.2 (as built: `oracle/pixi.lock` resolves BLAS to MKL 2026.2.1, closed; no decision records it) | CeCILL-C; BSD-3 | Yes | Beat PARDISO in every MultiSolver case; the oracle's solver | PARDISO via pydiso (D2); CHOLMOD (scikit-sparse 0.5.1) | R01 s3.3 |
| Math | Eigen | SciPy `eigsh` (ARPACK) | scipy 1.18.1 | BSD-3 | Yes | Shift-invert, generalized, buckling modes; ccx parity | own block Lanczos/LOBPCG; Spectra 1.2.0 | R01 s3.4 |
| Math | AMG | pyamg now; AMGCL self-build later | 5.4.1; 1.5.1 | MIT | Yes | Rigid-body near-nullspace, FP32/FP64 mixing | AmgX 2.5.0 (scalar only) | R01 s3.5 |
| Solvers | Reference + fallback | CalculiX MultiSolver zip | v2.24-multisolver-0.2, SHA256 `1BE03CF6...1750` | GPL-2.0+ | Yes | Only open solver covering types 1-7 natively; 624/635 decks | conda-forge `calculix` 2.24 (SPOOLES) as 2nd build | R02 s3.2; R08 |
| Solvers | 2nd nonlinear oracle | code_aster, own pixi env | 18.1.17 nompi | GPL-3.0 + CeCILL-C + others | Yes (D4) | Broadest open nonlinear/contact; arc-length | ccx alone | R02 s3.1 |
| Solvers | Element cross-check | scikit-fem | 12.0.2 | BSD-3 | Yes | Small, readable, P2 tets (U) | NGSolve (CPU) | R02 |
| Solvers | Dynamic event (step 6) | OpenCourant | re-check at step 6 | AGPL-3.0 + closed `hm_reader` | Partly (D5) | Only industrial open explicit code | ccx explicit; code_aster DYNA_NON_LINE | R02 s3.4 |
| Solvers | Electronics cooling (step 7) | OpenFOAM (ESI) | v2606 MinGW exe | GPL-3.0 | Yes | Strongest open CHT | SU2 8.6.0 | R02 s3.5 |
| Geometry | Kernel + binding | OCCT via `cadquery-ocp-novtk` | 8.0.1.1.0 (OCCT 8.0.1) | LGPL-2.1 + exception; Apache-2.0 | Yes | Only open B-rep with STEP/XCAF, ShapeFix, BOP checks, defeaturing | nanocct (watch) | R03 s3.1-3.2 |
| Geometry | STEP read | `STEPCAFControl_Reader`, `ReadSubshapeNames` on, shape processing off (raw pass) | - | LGPL | Yes | Names, units, raw gate | default read as cross-check | R03 s3.3 |
| Geometry | Test parts | build123d (dev group) | 0.14.0 | Apache-2.0 | Yes | Most active Python CAD DSL | 0.15 in about 6 weeks (E) | R03 s3.4 |
| Meshing | CAD to TET10 | Gmsh wheel + zip | 5.0.0 | source GPL-2+; binaries AGPL-3+ | Yes | Curved TET10, STEP labels, groups, certified `minDetJac` | 4.15.2; Netgen 6.2.2608 (own env) | R04 s3.1 |
| Meshing | Dirty geometry | pytetwild | 0.4.2 | MPL-2.0 | Yes | Windows wheels | wildmeshing 2.0 (watch) | R04 s3.5 |
| Meshing | Quality | Gmsh `minDetJac` (hard gate); own Warp Bezier-Jacobian kernel; Verdict via VTK | vtk 9.7.2 | BSD-3 | Yes | Certified on curved TET10 | - | R04 s3.4 |
| Meshing | Remesh, morph repair (later) | mmgpy | 0.18.0 | MIT + MMG LGPL-3+ | Yes | Reference open tet remesher | Gmsh `Algorithm3D=7` | R04 s3.2 |
| Engine | Runtime | CPython via uv | 3.14.11; uv 0.14.0 | PSF; MIT/Apache-2.0 | Yes | Bug-fix status to 2030-10; all wheels exist | 3.12.16 (D12) | R05; R08 |
| Engine | Side env | pixi | 0.87.0 | BSD-3 | Yes | Locked conda-forge env | micromamba (no lock) | R08 s3 |
| Engine | Scheduler | in-house: a scheduler thread + SQLite jobs + one Job Object per worker (as built; the plan said asyncio) | pywin32 312; psutil 7.2.2; nvidia-ml-py 13.620.70 | ours; PSF; BSD | Yes | GPU lanes, tree kill, processor groups | DBOS (watch) | R05 s3.5 |
| Interfaces | MCP | FastMCP [tasks] | 4.2.10 | Apache-2.0 | Yes | Only Python library serving the tasks extension | official `mcp` 2.4.0 (dev client) | R05 s3.2 |
| Interfaces | HTTP, CLI, schemas, units | FastAPI/Starlette/uvicorn; cyclopts; pydantic; pint | 0.168.3/1.11.1/0.58.0; 5.8.1; 2.14.4; 0.26.2 | MIT, BSD-3, Apache-2.0 | Yes | One model feeds MCP, OpenAPI and CLI | Typer 0.29 | R05 s3.1-3.4 |
| Storage | Records, fields, tables | SQLite WAL (system of record); h5py VTKHDF, gzip only; Parquet + DuckDB derived | stdlib; 3.16.0; pyarrow 26.0.1; duckdb 2.0.1 | public domain; BSD-3; Apache/MIT | Yes | Zero-ops; ParaView reads VTKHDF | Exodus II export; Zarr rejected | R05 s3.6 |
| Viz/UI | Shell + display | Tauri + React + three.js (WebGL2) | 2.13.1; 19.3.1; 0.187.0 | MIT/Apache-2.0; MIT | Yes | WebView2 GPU verified; free design | PySide6 6.12.1 + VTK (pivot) | R06 s3.1 |
| Viz/UI | Post-processing | VTK modules in a helper process; PyVista only for the mesh conversion (as built) | 9.7.2; 0.49.3 | BSD-3; MIT | Yes | Quadratic cells, cutters, probes, VTKHDF | - | R06 s3.2 |
| Viz/UI | Claude's renders | VTK off screen, no browser (as built). Planned: Playwright `channel="msedge"` once there is an app to show the same bundle | 9.7.2; 1.66.1 | BSD-3; Apache-2.0 | Yes | Works without an app | ParaView 6.2.1 pvpython | R06 s3.3 |
| Dev tooling | VCS, tests, lint, hooks | Git, gh, git-lfs; pytest + regressions + xdist + timeout + hypothesis; ruff; ty; prek | 2.56.1, 2.108.0, 3.8.1; 9.2.0, 3.0.0, 3.9.0, 2.5.0, 6.177.1; 0.17.8; 1.5.0; 0.6.1 | GPL-2, MIT, MPL-2.0 | Yes | Tolerance-based golden numbers; ty alive | mypy 2.5.0; pre-commit 4.7.0 | R08 s3 |
| Dev tooling | Profiling | py-spy, nvtx; Nsight Systems/Compute | 0.4.4, 0.2.17; 2026.6.1/2026.4.1 | MIT, Apache; NVIDIA | Nsight: No (D3) | No open tool reads CUDA counters | Warp ScopedTimer | R08 s3 |
| V&V | Harness, sources | pytest tiers T0-T2; SymPy MMS; ccx test decks; code_aster V-docs; Sandia manual; NAFEMS where nothing free exists | asv 0.6.6 | GPL-2+, GNU FDL, public, paid | Mostly (D10) | Free breadth plus the oracle's own suite | - | R07 s3 |

## 3. Decisions waiting on the owner

Options with costs, Claude's recommendation, and the deadline.

- **D1. cuDSS (closed, free) or an open GPU direct solver?** (a) cuDSS default behind one solver interface + a 1-day STRUMPACK spike in week 2; (b) cuDSS only; (c) open only. Costs: (a) 1 day, Windows CUDA build may fail (U); (b) bugs wait on NVIDIA (one wrong-result cause is inside cuDSS, R02 s3.2); (c) 1-3 days of build risk, about 2x the flops (LU, E), and slow AMG-based eigen (E). **Recommend (a).** Day 1: the GPU smoke tests install cuDSS.
- **D2. MKL PARDISO as a comparison lane?** (a) yes, `mkl==2026.1.0` + `pydiso==0.3.1` in an optional `compare` group until the bake-off; (b) no. Costs: (a) a closed binary, AMD dispatch and TBB-hang issues (O13 pitfall 5); (b) one fewer CPU data point. **Recommend (a), then drop it unless it beats MUMPS on Zen 2.** Week 1.
- **D3. Nsight Systems/Compute (closed, free)?** (a) install with the CUDA toolkit at the first profiling session, plus GPU counters for all users (a driver setting) or ncu run elevated; (b) py-spy, nvtx and timers only. Costs: (a) admin install and a driver setting; (b) no kernel counters (E). **Recommend (a); NVTX ranges in code either way.** Later.
- **D4. code_aster as a second checker?** (a) smoke-test it now in its own pixi environment, adopt it for steps 4-5; (b) wait until step 4; (c) never. Costs: (a) half a day (E) plus a heavy command language; Windows has only the 18.x testing line, non-MPI; (c) single-oracle risk on contact (MUMPS differs on mortar-contact decks, R02 s3.1). **Recommend (a).** Week 1 for the smoke test; adoption before step 4.
- **D5. OpenCourant's closed `hm_reader`** (recovered from community copies; redistribution unclear, U). (a) accept if provenance and terms are documented at step 6; (b) decline: ccx explicit (contact crash reports) or code_aster DYNA_NON_LINE; in-house explicit costs months. **Recommend: no work before step 6, then a fresh activity and license check.** Later.
- **D6. SolidCraft face names in STEP.** Verified (web 12-19): `file.export_step` writes `ADVANCED_FACE` names with `named_selections`, `face_names` or `persistent_face_names: true`; flat exports only; the GUI checkbox starts off on every export; history-less bodies get geometry-derived names that can move after an edit. So OD's "STEP drops face names" holds for default exports and Fusion. (a) names first, geometric rules re-run as a blocking cross-check; (b) rules only; (c) names only. Costs: (a) an export agreement with the SolidCraft agent plus about 1 day of code (E); (b) fragile on ambiguous faces; (c) silent errors when a name moves. **Recommend (a)**; the sidecar still carries materials and parameters. Week 1; test G6 needs one SolidCraft STEP from the owner.
- **D7. May quick mode defeature?** (a) never; quick mode only coarsens the mesh; (b) OCCT `BRepAlgoAPI_Defeaturing` with our recognizer, never on load, support or probe faces, never in accurate mode, each removal an owner-approved assumption; (c) SolidCraft exports a simplified variant. Costs: (a) slower quick runs on feature-heavy parts (E); (b) 1-2 weeks (E) and a new assumption class; (c) per-part work, but exact. **Recommend (a), with (c) when needed; revisit (b) after measurement 9.** Later (R03 s3.3).
- **D8. Driver update.** (a) baseline on 597.06, then the newest R620 PB build that lists the RTX A6000, the same on A and B; (b) stay on R595, lock CUDA 13.2; (c) update before testing. Costs: (a) a reboot and re-test (about 1 h, E), and Fusion must be checked; (b) no CUDA 13.5 features, runtime newer than driver; (c) loses the before/after evidence. **Recommend (a); pin no build number in advance** (621.24, 621.40 and 621.47 have all been reported). Day 1, after phase 3.
- **D9. Dev Drive as a VHDX on C:?** (a) none; (b) a 100-200 GB VHDX for run scratch and caches, repo stays in Documents; (c) Defender exclusions. Costs: (b) admin and a Windows setting; uv copies instead of hard-linking across volumes (E); (c) weakens a security control. **Recommend (a); (b) only if measured Defender overhead justifies it.** Later.
- **D10. Buy NAFEMS R0081 (contact, about GBP 75)?** (a) now; (b) before step 4c; (c) never (public restatements, code_aster, Hertz). TNSB (about GBP 45), R0015, R0049 optional. **Recommend (b).** The owner makes any purchase. Later.
- **D11. Private git remote.** No backup exists; A has one RAID volume. (a) private GitHub via gh; (b) private GitLab; (c) local only. Costs: (a)/(b) the owner signs in, and code moves to a private host; (c) no protection against disk loss. **Recommend (a).** Day 1, first.
- **D12. Python 3.14 or 3.12?** (a) 3.14.11, one-step fallback (`uv python pin 3.12.16`, re-lock); (b) 3.12.16, security-only, EOL 2028-10. **Recommend (a).** Day 1.
- **D13. Confirm the solver path** (OD need 8: "confirm before the spike"). (a) CalculiX reference and fallback; Warp + cuDSS takes over a type after parity, with the FP32-factor + FP64-PCG design and measurement 2's kill switch; (b) CalculiX only, GPU for assembly, post and rendering; (c) in-house first. Costs: (a) weeks of solver code (E), capped by the kill switch; (b) gives up GPU solves (need 3); (c) no oracle. **Recommend (a).** Day 1.
- **D14. Machine B.** (The work runs on B since 2026-12-24, its figures are in section 0; the owner has not ruled.) Is it the target? GPU count, RAM and display GPU are still needed as text. (a) build on A, validate on B; (b) move now. Costs: (a) B-only issues (shared GPU, TDR) surface later, caught by measurement 16; (b) one GPU for development. **Recommend (a).** Week 1.
- **D15. Standing research recommendations**: Python engine + thin Tauri shell; loopback port with a token; Gmsh 5 + OCCT; gates and a confidence card; Gmsh, ccx, OCCT and solvers in worker processes (now for crash isolation and separate OCCT copies, not licensing). They stand until the owner changes them (OD). **Recommend keeping all.** Week 1 review; nothing waits on it.

## 4. Conflicts between reviews, resolved

- **Python:** O13 3.12.16 vs R05/R08 3.14.11 -> 3.14.11; 3.12.16 is a one-line fallback.
- **code_aster's Python (correcting the coordinator's note):** conda-forge's win-64 builds are not 3.11-only; 18.1.17 ships py311 through py315 nompi builds (web 12-19; R02 cites `py314_nompi`). The separate environment and process still hold, for other reasons: conda-forge-only packaging, its own MKL/mumps-seq/MFront DLLs, and Fortran crash isolation (R02 s3.6).
- **Environments:** O13 micromamba; R01 pixi or micromamba; R08 uv + pixi -> uv for the engine; pixi only for locked conda-forge side environments (`oracle`: calculix, mumps-seq, python-mumps, scikit-sparse; `aster` if D4).
- **Locks:** O13 separate mesher lock vs R08 one uv.lock -> one uv.lock holds `gmsh` and `OCP`, but no process imports both (separate OCCT builds). Netgen gets its own small environment (it pins `netgen-occt==7.8.1`; R04).
- **Gmsh license:** -> R04: source GPL-2+ with an exception; official 5.0.0 binaries bundle AGPL-3+ modules, so the PyPI build is AGPL-3+ as a whole. No duty for a private, undistributed tool.
- **Gmsh's OCC version:** O13/R03/R08 8.0.1 vs R04 8.1.0 (the manual's build string) -> the CHANGELOG says official builds use OCC 8.0.1 (web 12-19). Print `General.BuildInfo` on day 1; Gmsh stays out of the OCP process either way.
- **Driver:** O13 621.40, R08 621.24, R07 621.47; O13 "update first" vs R08 "not a blocker" -> no pinned number; baseline on 597.06, then the newest R620 build listing the RTX A6000, with approval (D8).
- **3970X FP64:** OD 1.5 -> about 1.9 TFLOPS (R07).
- **GPU solve:** O12/S "FP32 downcast" -> FP32 matrix + our FP64 CG/GMRES, CPU fallback (R01, R07).
- **Eigen:** S CuPy lobpcg -> SciPy `eigsh` day 1, GPU block solver later, determinism check (R01, R02).
- **CPU direct:** O13 PARDISO in-process -> MUMPS in-process; PARDISO is D2 (R01).
- **code_aster on Windows:** R07 "no official Windows build" vs R02 conda-forge -> both true: EDF ships none, conda-forge does.
- **OpenCourant Windows date:** R07 2026-10-06 vs R02 `latest-20261005` -> R02 (GitHub releases API).
- **Face names:** OD vs R03 -> default exports and Fusion drop them; SolidCraft writes them when asked (D6).
- **STEP to BREP:** O11 "SolidCraft writes .brep" -> the engine converts once after the gate, cached by STEP hash (R03, R07).
- **Quick-mode layers:** O11 1-2, S >= 2, O12 2 -> 2 through bending walls, 1 only for membrane-dominated parts, flagged (R07). Suggestion.
- **Mesh handoff:** MSH 4.1 (S, O13) -> API arrays to HDF5; set 4.1 explicitly if a file is needed (R04).
- **MultiSolver contents:** O13 MUMPS vs SPOOLES in one binary -> the zip has only MUMPS; compare against conda-forge calculix (R08).
- **Post-processing / UI fallback:** O09 Rust core; S Electron -> VTK/PyVista in Python; PySide6 + VTK pivot (R06).
- **Claude Code floor:** S/R05 2.1.304 vs R07 2.1.331 -> 2.1.331 for the desktop app and VS Code; 2.1.304 suffices in the terminal CLI (web 12-19).
- **Dev Drive:** O13's `D:\fea` and its volume-formatting step -> no D: exists, and that step would erase a volume; repo in Documents; optional VHDX (D9).

## 5. Day-1 build checklist for machine A

[APPROVAL] = the owner approves first (system installs, driver, Windows settings, accounts, remotes). [admin] = elevated PowerShell. Commands run in `<project folder>`. No step formats or erases a volume.

**Phase 0: baseline (read-only)**
1. `nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,display_active,compute_cap,driver_model.current --format=csv`; `Get-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers -Name TdrDelay`; `Get-Volume`. Verify: 2x A6000, 597.06, GPU 0 display-active, WDDM, TdrDelay 10, C: only; save as `runs/machine-A.txt`.

**Phase 1: backup first**
2. [APPROVAL] `winget upgrade --id Git.Git -e`; `winget install --id GitHub.cli -e`. Verify: `git --version` (2.56.1); `gh --version` (2.108.0).
3. `git init`; `git config core.longpaths true`; `git lfs install`; `.gitignore` and `.gitattributes` per R08 s5 step 3; first commit. Verify: `git status` clean.
4. [APPROVAL] (D11) The owner runs `gh auth login` themselves; then `gh repo create <name> --private --source . --push`. Verify: `gh repo view --json visibility` prints PRIVATE.

**Phase 2: Python environment**
5. [APPROVAL] `winget install --id astral-sh.uv -e --version 0.14.0`; new shell. Verify: `uv --version`.
6. (D12) `uv python install 3.14.11`; `uv python pin 3.14.11`. Verify: `uv python find 3.14` is under uv's directory, not WindowsApps.
7. `pyproject.toml` = R08 s5 step 7 with: R05 s5's fastapi, starlette, pydantic, cyclopts, pint, structlog; `vtk==9.7.2`, `pyvista==0.49.3`, `playwright==1.66.1`, `pyamg==5.4.1`, `scikit-fem==12.0.2`; `build123d`, `meshio==5.3.5`, `mcp`, `jsonschema`, `sympy` moved to dev; `mkl`/`pydiso` in an optional `compare` group (D2); `fea = "fea.cli:main"`. Run `uv lock`; `uv sync --locked`. Verify: `uv lock --check`; `uv run python -c "import warp, cupy, nvmath, OCP, gmsh, vtk, fastmcp"`.
8. `uv tool install prek==0.6.1`; `prek install` (ruff, ty, `uv lock --check`, large files, token secret scan). Verify: `prek run --all-files`.

**Phase 3: GPU baseline on 597.06**
9. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `MKL_THREADING_LAYER=INTEL`, `CUDA_CACHE_MAXSIZE=4294967296` in `tests/conftest.py` and the launcher, not with setx. Verify: a test asserts them before CUDA loads.
10. `uv run pytest -m smoke` -> `runs/baseline-597.06.json`: O13 S3 (Warp, `wp.config.verbose=True`), S4 (CuPy), S7 (Warp P2 patch on cuda:1); R01 L1 GPU half (Gmsh TET10 cantilever, 1 mm wall, about 300k DOF: cuDSS FP64 and cuDSS FP32 + our FP64 PCG) and L2 (53-bit emulation). Verify: CuPy `13050 86 285`; residual <= 1e-10; PCG <= 30 iterations; tips agree to 1e-8; L2 records "ignored" or a speed-up. A Warp JIT failure is evidence for D8.

**Phase 4: driver (D8)**
11. [APPROVAL][admin] Confirm on nvidia.com's driver search that the newest R620 Production Branch build lists the RTX A6000; Custom > Clean install; reboot. Verify: `nvidia-smi` shows 621.xx, CUDA 13.5; rerun the smoke suite and diff against the baseline; open Fusion 360 once.

**Phase 5: solver and mesher binaries**
12. Download `ccx-windows-x86_64.zip` (18,375,402 bytes) from the v2.24-multisolver-0.2 GitHub release into `tools\`; expand to `tools\ccx-2.24-ms0.2`; record in `tools.lock.json`. Verify: `(Get-FileHash tools\ccx-windows-x86_64.zip).Hash` = `1BE03CF67FDAA56C4ABF992718F95512B7E9CFB783FCE9BB3717127251BB1750`; the cantilever deck prints "Job finished".
13. Download `https://gmsh.info/bin/Windows/gmsh-5.0.0-Windows64.zip` (44,935,303 bytes) and the 4.15.2 zip; hash both. Verify: `tools\gmsh-5.0.0-Windows64\gmsh.exe -version` prints 5.0.0. As built: not done. Both meshers run from the wheels that `uv.lock` pins, and no code calls a separate `gmsh.exe`.
14. [APPROVAL] Install pixi 0.87.0 (`winget install --id prefix-dev.pixi -e`, id U). In `oracle\`: `pixi init`; `pixi add calculix=2.24 mumps-seq=5.8.2 python-mumps=0.0.6 scikit-sparse=0.5.1 openblas=0.3.34`; commit `pixi.toml` and `pixi.lock`. As built: `pixi.toml` leaves python-mumps and scikit-sparse open and does not name openblas; the lock holds 0.0.6, 0.5.1 and MKL. Verify: `pixi install --locked`; SPOOLES (conda-forge ccx) agrees with MultiSolver MUMPS to about 1e-6 (E); the MUMPS binding imports (module name U).
15. Optional, day 2-3 (D4): pixi environment `aster` with `code-aster=18.1.17`. Verify: `pixi run -e aster python -c "import code_aster"`; one shipped linear case runs.

**Phase 6: layer smoke tests**
16. Geometry, R03 s5 G1-G5: OCP imports; LE10 quarter plate and filleted bracket via XCAF with face names, read raw (gate passes, LE10 volume 3.269e9 mm^3 within 1e-6, every name returns); broken fixtures fail with their codes; raw-vs-default differences appear in the healing report; `.brep` -> `gmsh.model.occ.importShapes` with 100% signature match. G6 waits for a SolidCraft STEP from the owner.
17. Meshing, R04 s5 1-6: record `General.BuildInfo` (OCC version, contribs); bracket to TET10 with `MaxNumThreads3D=1`, arrays to HDF5 (all type 11; `minDetJac` > 0; volume within 1e-3, E; identical hashes on two runs); MSH 4.2 vs 4.1 through meshio; Verdict vs `minSJ` plus the Gmsh/VTK/C3D10 node-order patch test; pytetwild envelope report.
18. Solvers and math, R02 s5 1-4 and R01 L1-L6: ccx cantilever within 2% (1x16, 4x16 threads); ccx `*FREQUENCY`/`*BUCKLE` within 2%; Warp element stiffness vs scikit-fem < 1e-12; Warp + cuDSS vs ccx on one mesh < 1e-6, residual < 1e-10, two runs identical; MUMPS lane at 16/32/64 threads; L3 modal (1e-8 vs MUMPS, 1e-6 vs ccx); L4 Euler within 1%; L5 1M-DOF memory; L6 pyamg growth < 30%.
19. Engine, R05 s5 tests 1, 2, 4, 5, 7: equal schema hashes across `tools/list`, `/openapi.json` and `fea --help`; 401 without token, foreign Host/Origin rejected, `netstat -ano` shows 127.0.0.1 only; workers in processor groups 0 and 1, memory breach kills one, engine kill clears children within 1 s; GPU pin on bus 23:00.0; unit errors give `isError`, HTTP 422, exit 2.
20. Claude Code tasks, R05 test 3: `claude --version` >= 2.1.331 (desktop app); `.mcp.json` copied from `docs/mcp.json.example`, whose `headersHelper` runs `fea mcp-headers` to fetch the token (as built; `Bearer ${FEA_ENGINE_TOKEN}` reaches only a `claude` started from a terminal that has the variable). Verify: `system_sleep` as a task returns `resultType: "task"`; cancel leaves no worker; engine restart gives `interrupted`. Tests hold these without a Claude program (`tests/interfaces/test_mcp_http.py`, `test_engine_stop.py`, `test_mcp_session.py`); the live session is open.
21. Storage and viz, R05 test 6, R06 V2 and V5: TET10 VTKHDF (float32, gzip, two `Steps`); DuckDB reads the result's Parquet tables (as built: `results.sql` does not attach the catalog, and its connection is locked against other files); VTK surface, slice, probe and 1024x768 PNG under 2 s cold at 500k DOF; the inline PNG of the MCP tools `render_field` and `render_views` shows in Claude Code (the PNG in the answer is tested, its display is open). ParaView 6.2.1 for the TET10 check is an [APPROVAL] install by the owner.
22. V&V seed, R07 s4: `verify/targets.yaml` with corrected values; `fea verify --tier T0 --json` (C3D10 patch test to 1e-10, cantilever within 2%, LE10 within 5%); hash `ccx_2.24.test.tar.bz2` and run its decks through MultiSolver to set the known-failure list.

**Phase 7: compilers, profilers, shell (when first needed)**
23. [APPROVAL][admin] VS Build Tools 2022 `update`, then `modify --add Microsoft.VisualStudio.Workload.VCTools` (R08 s5 step 14). Verify: vswhere prints 17.14.x.
24. [APPROVAL][admin] CUDA 13.5.1 subpackages nvcc, cudart, cccl, nvrtc, cublas, cusparse; Nsight only if D3 (installer filename U). Verify: `nvcc --version`; `nsys --version`; `ncu --version`.
25. [APPROVAL] `winget install --id Rustlang.Rustup -e`; `rustup toolchain install 1.100.1`; Tauri 2.13.1; R06 V1. Verify: `rustc -V`; `npx tauri info`; a blank Tauri window logs "RTX A6000" as WebGL2 renderer and a `navigator.gpu` adapter.
26. [APPROVAL][admin] (D3) GPU performance counters for all users, or run ncu elevated. Verify: no ERR_NVGPUCTRPERM.

**Phase 8: optional OS tuning**
27. [APPROVAL][admin] `powercfg /setactive SCHEME_MIN`. Verify: `powercfg /getactivescheme`.
28. [APPROVAL][admin] (D9) Dev Drive only after measuring Defender overhead; the owner creates a new VHDX in Settings > System > Storage; no command is given here. Verify: `fsutil devdrv query <letter>:` reports trusted.

**Repeat on machine B**
- Phase 0 first; give the owner the text (GPU count, RAM, driver, display GPU, TdrDelay, volumes) to close D14.
- `git clone`; same uv and Python; `uv sync --locked`; `pixi install --locked`; hash-checked zips from `tools.lock.json`; A's driver build [APPROVAL].
- Smoke suite and phase 6; numbers must match A within tolerance. On B's display GPU the long-kernel test is the TDR probe (O13 pitfall 4).
- Per-machine values go in an untracked `machine.toml`; `fea doctor` asserts driver and CUDA versions.

## 6. First two weeks: measurements that decide the plan

Merged from O11 M1-M10, O12 M1-M10, S s14 and the reviews' spikes. Criteria are suggestions; run on A, with key runs pinned to 32 cores to emulate B.

| # | Measurement (sources) | Pass (suggested) | Decides |
|---|---|---|---|
| 1 | CPU baseline: both ccx builds, TET10 bracket 200k/500k/1M DOF, 1x64, 4x16, 8x8 threads; STREAM (S14.1) | 500k static <= 30 s; 10 concurrent <= 3 min | CPU lanes per machine |
| 2 | GPU bake-off: cuDSS FP64, FP32 + PCG, emulation vs MUMPS (16-64 threads), PARDISO if D2; 100k-1.5M TET10 with 1 mm walls, bone010, Serena (S14.2; O12 M2; R01 L1, L5) | Residual <= 1e-10; PCG <= 30 iterations; 150k quick solve <= 2 s; time-to-1e-10 >= 3x best CPU | **Kill:** < 2x MUMPS -> GPU only for assembly, post and rendering; > 50 iterations -> CPU fallback. Optional TCC test on A's GPU1 [APPROVAL] |
| 3 | STRUMPACK spike, 1 day (R01) | CUDA build under MSVC; within 1.5x of cuDSS | D1 |
| 4 | Eigen: L3, L4, determinism; later warm-started LOBPCG, two-grid buckling (R01; R02; O12 M7) | As L3/L4; identical reruns; >= 1.5x fewer iterations; two-grid within 1% | GPU takeover of buckling and modal |
| 5 | STEP import and face rules: build123d bracket, thin wall, ribbed part x 5 thicknesses + moved hole; SolidCraft STEP when available (replaces S14.3) | Fixtures 100% correctly gated; holes and load face 100% correct by names and by rules; ambiguity flag fires when a hole is removed | D6 implementation |
| 6 | Mesher stages, threads, concurrency, determinism (O11 M1-M3; S14.4) | Quick <= 3 s per variant warm; 500k <= 10 s; 5 quick <= 1.5x one; 3D=1 byte-identical for <= 0.5 s | Pool size; **pivot** to 4.15.2 or Netgen |
| 7 | STEP vs `.brep` read, healing off (O11 M4) | 100% valid, tags kept; record speed ratio | `.brep` cache effort |
| 8 | Curving ladder: HighOrderOptimize 0-4, SecondOrderLinear (O11 M5) | No invalid elements; SecondOrderLinear only if hole stress within 5% | Quick mesh recipe |
| 9 | Quick vs accurate: 3 parts x 5 thicknesses + LE1/LE10; ZZ effectivity; calibration transfer (O11 M6; O12 M1, M4, M5) | Kendall tau = 1 for pairs > 2x band apart; no wrong pass/fail; band covers >= 90%; effectivity 0.7-1.5; transfer +/-3%; quick total <= 1.3x one accurate run, <= 0.3x GPU time of five | Quick mode as proposed (the owner sets the dial); **kill:** fewer options or accurate only |
| 10 | Morphing and reuse: r = 0.6-1.7; cuDSS reuse; batch of 5 and 16; neighbour-factor PCG (O11 M7-M8; O12 M3, M6; R04) | Span >= 1.4x, min SICN >= 0.2, QoI within 2%; reuse >= 1.5x; batch >= 1.3x, no NaN; <= 30 iterations, >= 2x | Whether and when to build morphing (the owner sets when) |
| 11 | Thermal 300k DOF: AMG-PCG vs cuDSS (O12 M8) | AMG >= 2x to 1e-8 | GPU thermal path |
| 12 | Caching: identical re-export; repeat study (O11 M9) | Fingerprint matches; repeat < 1 s | Cache keys |
| 13 | Claude Code loop: background, cancel, restart, idempotency, PNG, hook (S14.5) | Cancel < 2 s; no duplicates; `interrupted` after restart | **Fallback:** polling with `job_wait` (as built, always there) |
| 14 | Rendering: 2M-tet surface; paths A/B/C (S14.6; R06 V3-V4) | Orbit <= 16 ms; field switch <= 100 ms; headless PNG <= 1 s warm, matching | **Pivot:** decimation, PySide6 + VTK, image streaming |
| 15 | V&V seed on ccx and in-house (S14.7; R07) | 1% displacement, 2% frequency, 5% stress, 0.1% equilibrium; MMS rates within 0.2; singularity flag correct | Static GPU takeover gate |
| 16 | Machine B: #2, #9, #13 + TDR probe (O12 M9) | Quick <= 1x one accurate wall time | B's lanes; extra display GPU? |
| 17 | Orphan test (S14.8 minus installer; O13 S14) | Children exit within 1 s | Supervisor |
| 18 | Low priority: 1M-ray thickness map (O11 M10); walk-on-stars probes (O12 M10) | < 1 s; within 2% at 10 probes in < 5 s | Closes RT-core question; else drop |

## 7. V&V test set by build step

From R07 s3.5. Suggested tolerances: displacement 1%, frequency 2%, buckling 3%, stress 5% warn / 10% fail. Targets live in `verify/targets.yaml` with citations; every benchmark is a build123d script run through the real import path.

| Step | Code verification | Benchmarks (targets) | Cross-code |
|---|---|---|---|
| 1 Static | Patch test to 1e-10; elastic MMS rates 3 (L2), 2 (energy) | LE1 92.7 MPa at D; LE10 sigma_yy -5.38 MPa at D; Lame; Kirsch; cantilever; MacNeal-Harder cylinder at nu 0.4999; code_aster SSLV | ccx C3D10 decks; same-mesh 1e-6 (GPU takeover gate) |
| 2 Buckling + modal | Eigen rates (about 4, E); free-free 6 zero modes + mass; determinism | FV52: 45.897, 109.44 (x2), 167.89, 193.59, 206.19 (x2) Hz; FV32: 44.623, 130.03, 162.70, 246.05, 379.90, 391.44 Hz; Euler; plate buckling; Fusion AVE buckling 01 | ccx `*FREQUENCY`, `*BUCKLE`; MAC >= 0.99 |
| 3 Thermal, thermal stress | Heat MMS; 1D slab; fin | LE11 axial stress at A -105 MPa; free expansion zero stress; constrained bar -E alpha dT; NAFEMS T1-T4 if bought | ccx `*HEAT TRANSFER`, then one-way |
| 4a Plasticity | Return mapping vs closed form | EPP thick cylinder; NL1-type (R0049 if bought; NL7B target about 17% high) | ccx |
| 4b Large deformation | Rigid rotation, zero strain | End-moment cantilever to a circle; Sandia finite strain | ccx NLGEOM (+ code_aster, D4); no Riks |
| 4c Contact | Contact patch test | Hertz; R0081 CGS-1..10 (D10) | ccx face-to-face vs node-to-face; code_aster |
| 5 Quasi-static | Step-by-step history | Autofrettage residual stress | ccx implicit |
| 6 Dynamic | Wave speed sqrt(E/rho); energy; critical step | Sandia explicit; Taylor bar; OpenCourant qa-tests | OpenCourant (D5) vs ccx explicit |
| 7 Electronics cooling | Duct Nu 3.66/4.36 (U) | Flat-plate correlations (U) | OpenFOAM CHT tutorials |

Rules (suggested): 1e-6 same-mesh parity needs C3D10's integration rule, mass and pressure distribution (U). Never lump TET10 body forces by hand. Run gates: residual <= 1e-8, equilibrium 0.1%, GCI Fs 1.25 (3 grids) or 3 (2 grids). Tiers: T0 per commit under 2 min (patch, coarse MMS, ccx smoke, 10 analytic cases, CLI = MCP contract, invariants); T1 nightly (full ccx suite vs known failures, benchmarks, cross-code); T2 weekly on both machines (asv, dial calibration). Validation on the owner's measured parts is a later layer.

## 8. Superseded statements

| # | Earlier claim (where) | Now | Corrected in |
|---|---|---|---|
| 1 | Phases v0.1/v0.5/v1.0; nonlinear at v1.0 (S s4, s11) | 7-step build order; nonlinear early via CalculiX | OD; R07 A1 |
| 2 | Fusion add-in core; Fusion regeneration top risk (S C9, s12) | SolidCraft STEP + optional sidecar | R07 A1; R03 |
| 3 | Thickness sweep as hero workflow (S s6) | A use case | R07 A1 |
| 4 | Interfaces `/mcp` + `/api` only (S s3, s8) | Plus the `fea` CLI | R07 A1; R05 |
| 5 | GPL only in separate programs; `import gmsh` ban; publish mesher; Gmsh quote (S s10, s13) | No distribution duties; processes for stability | R07; R04; R08 |
| 6 | SolidCraft writes OCCT `.brep` (O11 A2) | Own kernel; engine converts | R03; R07 |
| 7 | cuDSS downcast as the FP32 lever (O12; S s5) | FP32 matrix + our PCG | R01; R07 |
| 8 | Classical FP32 refinement first (O07 3.4) | PCG primary | R01 s4 |
| 9 | Eigen starts with CuPy lobpcg (S s5) | SciPy `eigsh` | R01 |
| 10 | MUMPS only through ccx (O13) | MUMPS in-process | R01 |
| 11 | code_aster has no native Windows (S s5) | conda-forge win-64 | R02 s4 |
| 12 | OpenCourant Windows and arm64 on 6 Oct (S s4) | win64 on 5 Oct; arm64 is Linux; last release 11 Oct | R02 s4 |
| 13 | ccx-cudss needs no solver work (O06) | Unmerged PaStiX-hook patch | R02 s3.2 |
| 14 | build123d 0.15.0 on cadquery-ocp (S C4) | 0.14.0 + novtk, dev group | R03 |
| 15 | "STEP drops face names" (OD need 6; S s7) | Only for default exports | R03; web 12-19 |
| 16 | MSH 4.1 handoff (S C5; O13 S11) | MSH 4.2; API arrays | R04 |
| 17 | Gmsh "GPL-2+ with exception" (S s10) | Binaries AGPL-3+ | R04 |
| 18 | Update driver first; 621.24 or 621.40 (O13) | Baseline first; no pinned build | R08; R07 |
| 19 | Python 3.12 (S C3; O13) | 3.14.11 | R05; R08 |
| 20 | `D:\fea` Dev Drive made by formatting a volume (O13) | No D:; never format; Documents; optional VHDX | R08 |
| 21 | PyInstaller, NSIS, install cycles (S C1, s14.8) | uv venv; orphan test | R05; R07 |
| 22 | 3970X FP64 about 1.5 TFLOPS (OD "Open") | About 1.9 (E) | R07 A1 |
| 23 | Claude Code v2.1.304 for tasks (S #14) | 2.1.331 in the desktop app | R07; web 12-19 |
| 24 | FV52 44.092 Hz...; Tetra4 "39-74% off" (fable-01; S #17) | 45.897 Hz...; TET4 28-42% low | R07 A1 |
| 25 | Rust post-processing core; WebGPU unknown; Electron fallback (O09; S s9) | VTK/PyVista; verified; PySide6 pivot | R06 |

## 9. Still unverified

| Item (U) | How to close it |
|---|---|
| cuDSS FP64 emulation on sm_86 | L2 (step 10) |
| FP32-factor PCG convergence on thin-wall TET10 | Measurement 2 |
| STRUMPACK CUDA build on Windows | Measurement 3 |
| python-mumps single precision; its module name and Python builds on win-64 | Read the binding and conda-forge files; step 14 |
| Warp 1.20.1 sm_86 cubins or JIT on 597.06 | Step 10 |
| R620 build lists the RTX A6000; Fusion runs on it; CUDA 13.5 on Windows 26H2 | nvidia.com driver search; step 11 |
| Gmsh Windows build's OCC version; STEP names to physical groups | Steps 17 and 16 |
| build123d `export_step` face names; `ShapeExtend_MsgRegistrator` from Python | G2 (else XCAF writer); G4 |
| VTKHDF TET10 renders in ParaView | Step 21 |
| FastMCP explicit-model tools; `SqliteTasks` feasibility | Step 19; later |
| Claude Code shows `resource_link` images; `navigator.gpu` in Tauri | Steps 21, 25 |
| Job Object group affinity via ctypes | Step 19 |
| Machine B specs | Phase 0 on B (D14) |
| C3D10 formulation match; Gmsh/VTK mid-side node swap | Steps 17-18 |
| code_aster test count (4,600 vs about 2,000) | Count `astest` (D4) |
| OpenCourant `hm_reader` provenance | Step 6 check (D5) |
| pixi winget id; conda-forge ccx exe name; CUDA installer name; ncu counter setting | Steps 14, 24, 26 |
| mmgpy cp314 wheel; NAFEMS T4 18.25 C; duct Nu values | Before adoption; D10; step 7 research |
| MatWeb terms (fetch blocked) | The owner can check; the exclusion stands |
