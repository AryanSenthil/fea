# Build brief: rules every engine builder follows (2026-12-21)

You are one of about a dozen builders working in parallel on the same folder, each on a different engine of a local, GPU-accelerated FEA platform. Read this whole file first, then the contract files it names, then your own assignment.

## What is being built, and what wins a disagreement

- `research/synthesis/owner-decisions.md` holds the owner's decisions. It overrides everything else. A *need* is a hard requirement. A *suggestion* is not a rule.
- `research/synthesis/build-plan.md` is the plan: the final stack, pins, and the tests each layer should pass. It names your research review (`research/review/review-0N-*.md`); read the parts for your layer.
- This is a platform: engines with clean seams. Do not build use-case features (thickness sweeps, comparison tables). Do not build the desktop UI.
- Thresholds, checks and pass criteria you choose are suggestions the owner reviews later. Put each one in a named constant or an option with a default, never buried in logic.
- Write "the owner" in code, comments and reports. Never use a personal name.

## The machine and the environment

- Windows 11, Threadripper 3990X (64 cores), 128 GB, 2x RTX A6000 48 GB (sm_86; FP64 is 1/64 the speed of FP32 on these cards), driver 597.06.
- Project root: `C:\Users\hello\Documents\FEA_draft`. Work only inside it.
- Python: `C:\Users\hello\Documents\FEA_draft\.venv\Scripts\python.exe` (CPython 3.14.11). Every package you need is already installed; see `pyproject.toml`.
  - Run tests with `.venv/Scripts/python.exe -m pytest tests/<your area> -q` from the project root. `tests/conftest.py` puts `src` on the path and sets the runtime environment.
  - Lint with `.venv/Scripts/ruff.exe check src/fea/<your area> tests/<your area>` and fix what it reports.
- Do not run `uv add`, `uv sync`, `uv lock`, `pip install`, `pixi add`, winget or any installer. Do not edit `pyproject.toml`, `uv.lock`, `oracle/pixi.toml` or `tools.lock.json`. If you need a package that is missing, say so in your report and work around it.
- Do not download or run binaries. Reading documentation on the web is fine. Never put project details or personal details into a web request.
- No git commands that change anything (no add, commit, stash, checkout). No admin rights. No driver, Windows or registry changes.
- Reference solvers that are installed:
  - CalculiX MultiSolver 2.24 (MUMPS inside): `tools/ccx-2.24-ms0.2/ccx.exe`. Runs standalone.
  - The oracle environment (`oracle/.pixi/envs/default`, its own Python 3.14.11): conda-forge `ccx.exe` 2.24 (SPOOLES), `mumps` (python-mumps 0.0.6, MUMPS 5.8.2), `sksparse.cholmod`, NumPy, SciPy, MKL. A program from it must run with that environment on `PATH`; `fea.core.config.settings().oracle_process_env()` builds it. MUMPS and CHOLMOD cannot be imported in the main `.venv`: there are no Windows wheels.
- GPU rules:
  - Call `fea.core.config.apply_runtime_env()` before importing `warp`, `cupy` or `nvmath` (it sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`). Device 0 drives the display; use `settings().gpu_device` (device 1) for compute.
  - Other builders share both cards. Keep tests under about 8 GB of GPU memory and free what you allocate.
- CPU rules: other builders share the cores. Tests default to 8 threads. A short benchmark may use 16 or 32; say so in the report.
- Scratch files go in `scratch/<your area>/` (ignored by git). Never leave stray files elsewhere.
- Versions here are newer than what you remember. When unsure about an API, read the installed source under `.venv/Lib/site-packages/<package>` or its current documentation. Do not guess an API.

## The contracts (read these files fully before writing code)

- `src/fea/core/units.py`: everything inside the engine is SI (m, kg, s, N, Pa, K). Inputs may be numbers (SI) or text with units.
- `src/fea/core/errors.py`: raise these, with a stable `code` and a `hint`. Never `print` in library code; use `logging.getLogger(__name__)`.
- `src/fea/core/mesh.py`: the `Mesh` class, TET10 in VTK/C3D10 node order, TRI6 surface triangles tagged with CAD face ids, `TET_FACES`, HDF5 I/O.
- `src/fea/core/testing.py`: `box_mesh(size, divisions)` gives a valid TET10 box with faces tagged 1..6. Use it so your tests need nobody else's engine.
- `src/fea/core/geometry.py`: `GeometryModel`, `FaceInfo`, `BodyInfo`, the gate and healing records, and face and body selectors.
- `src/fea/core/materials.py`: `Material` and a small library.
- `src/fea/core/study.py`: `StudySpec` with supports, loads, thermal conditions, contacts, mesh recipe and solver options; `resolve_study` turns selectors into ids. Solvers may assume a resolved study.
- `src/fea/core/results.py`: `ResultSet`, `ResultStep`, field names and component order, `Check`, `Assumption`, `Provenance`, `ConfidenceCard`.
- `src/fea/core/workspace.py`, `src/fea/core/config.py`: on-disk layout and machine settings.
- `src/fea/engine/registry.py`: the one command layer (`@command`). `src/fea/engine/api.py`: the engine and job seam.
- `src/fea/solvers/base.py`: `LinearSolver`, `Factorization`, `SolveResult`, the solver name table.

These files are frozen while the swarm runs. Do not edit them. If a contract is wrong or missing something, work around it inside your own package (for example an `extra` option or your own model) and list the change you want under "Contract change requests" in your report. The `extra` dictionaries on `MeshRecipe` and `SolverOptions` exist for this.

## Ownership

Your assignment lists the paths you own. Create and edit files only there. Other builders are editing the rest right now; a file you did not create may change under you or not exist yet. Import other engines only through the public functions named in the assignments, and guard such imports so your tests still pass when the other engine is not finished (`pytest.importorskip`).

## Quality bar

- Real, working code. No placeholders, no functions that pretend. If something is out of scope or you ran out of road, raise `NotSupportedError` with a clear message and list it under "Not done".
- Numbers decide. Every numerical routine needs a test against a closed-form answer, an independent library, or the reference solver, with the tolerance stated. Report the numbers you measured, not adjectives.
- Tests are fast by default (your whole area under about two minutes). Mark longer ones `@pytest.mark.slow`, GPU ones `@pytest.mark.gpu`, CalculiX ones `@pytest.mark.ccx`.
- Deterministic by default: the same input gives the same output on a rerun. Say where it cannot.
- Type hints on public functions. One-line docstrings that say what, in plain words. Small modules. No frameworks, no speculative abstraction, no backwards-compatibility shims.
- Keep the public surface of your package in its `__init__.py` and keep it small.

## When you finish: the report

Reply with a report in this shape, in plain language, full sentences:

1. **Built:** files and the public functions, one line each.
2. **Verified:** the exact test command, pass and fail counts, and the key measured numbers with units and tolerances.
3. **Not done / known gaps:** everything that is missing, approximate, or untested. Be blunt.
4. **Surprises:** places where the plan, a pin or a library behaved differently from what the plan says.
5. **Contract change requests:** exact changes you want in the frozen files, and why.
6. **Suggestions the owner should review:** thresholds and defaults you chose.

A failing test reported honestly is worth more than a green run that hides a gap.

## Shared packages and seam files

Several builders share one package (`fea.geometry`, `fea.mesh`, `fea.fem`, `fea.solvers`, `fea.ccx`, `fea.results`, `fea.viz`, `fea.engine`, `fea.interfaces`, `fea.verify`). In a shared package:

- You own only the modules named in your assignment. Do not edit the package's `__init__.py`; the coordinator fills it in at integration. Import from submodules (`from fea.fem.assembly import assemble_stiffness`).
- A module another builder owns may not exist yet. Guard the import in tests with `pytest.importorskip`. If your own code needs it, finish everything else first, then check again; if it is still missing at the end, say so in the report.

More frozen seam files, written by the coordinator:

- `src/fea/fem/shape.py`: TET10 and TRI6 shape functions and quadrature rules. Note: scikit-fem's tetrahedron rules of order 5 to 8 are exact only to order minus one; use `tet_rule_degree` and `tri_rule_degree`, which account for that.
- `src/fea/fem/elemgeom.py`: `tet_geometry` and `tri_geometry` (Jacobians, physical gradients, surface normals). Every FEM module builds on these.
- `src/fea/ccx/names.py`: set and surface names used in every CalculiX deck.
- `src/fea/engine/local.py`: `LocalEngine`, a small in-process implementation of the `Engine` seam for tests and `fea --local`.

Degrees of freedom: structural dof = 3 * node + component; thermal dof = node. Global matrices are SciPy CSR, float64, both triangles stored, indices sorted. `materials` arguments are `dict[int, Material]` keyed by body id (build one with `fea.core.materials.get_material`).
