# opus-13: Engine foundation toolchain (pins, Windows install recipe, smoke tests)

Agent: opus-13 (Claude), 2026-12-19. Scope: every library and tool under the engine, pinned, with an install recipe that gives the same result on machine A (3990X, 2x A6000) and machine B (3970X, 1x A6000). Method: PyPI JSON API, GitHub and conda-forge APIs queried 2026-12-19 [1][13][20]; vendor docs; read-only checks on machine A (nvidia-smi, winget, vswhere, registry) [33]. (E) = estimate, (U) = unverified.

## 1. TL;DR

- **Update the driver first.** Machine A runs 597.06, which is the R595 branch; nvidia-smi reports "CUDA Version: 13.2" [33]. The pip stack resolves to CUDA 13.4 (Warp's build) and 13.5 (the cuda-toolkit wheels that CuPy, nvmath-python and cuDSS pull in) [1][6]. That runs under minor-version compatibility (R580 or newer), but CUDA 13.5 features need R620 [2]. Install the same R620 production driver (621.xx) on both machines, so the driver is never older than any runtime. sm_86 is supported throughout: CUDA 13 dropped only pre-Turing GPUs, and Warp needs sm_75 or newer [2][7].
- **No CUDA toolkit is needed to run the engine.** Warp statically links NVRTC and cudart [6]. nvidia-cudss-cu13 1.0.0.35 now ships a win_amd64 wheel (152 MB, 2026-10-22), which corrects opus-07's "Linux-only" [1]. nvmath-python[cu13] and cupy-cuda13x[ctk] pull the CUDA libraries in as wheels [1][9]. Install the 13.5 toolkit and the MSVC C++ workload only on the dev machine, for nvcc builds (AMGCL CUDA, a C++ cuDSS harness, ccx plugins) [3].
- **Use uv 0.14.0 with python-build-standalone CPython 3.12.16.** Keep one uv.lock per process boundary (proprietary engine; GPL mesher) and run `uv sync --locked` on both machines [12][13]. python.org no longer publishes 3.12 or 3.13 binaries because both are security-only [14]. Every package below has cp312 or abi3 Windows wheels, and 3.13 is equally covered [1]. Use conda only as a sidecar if an in-process MUMPS binding is ever needed, because python-mumps is conda-forge-only on Windows [20].
- **Solvers:**
  - **CalculiX:** pin the hash-checked MultiSolver v2.24-multisolver-0.2 Windows zip (MUMPS + OpenBLAS, passes 624 of 635 decks on Windows) [18]. Keep conda-forge calculix 2.24 (a plain build) as a second oracle [20].
  - **Avoid:** ccx_i8 from the official 2.24 zip ("PARDISO library is not linked" and ACCESS_VIOLATION reports) [17], and ccx-cudss (tested only on Linux; two silent wrong results) [19].
  - **In-house solver, CPU side:** PARDISO in-process via pydiso 0.3.1 + mkl [1][32]. MUMPS only through ccx for now.
  - **AMGCL 1.5.1:** we build the bindings ourselves; pyamgcl on PyPI is a 2017 sdist [1][34].
- **Four things to resolve:**
  - The gmsh 5.0.0 PyPI metadata says AGPLv3+. Every 4.x wheel said GPLv2+, and gmsh.info still says GPL-2+ with an exception [1][15].
  - build123d 0.15.0 (2026-12-18) moved from cadquery-ocp to nanocct 8.0.2.2 [1][31]. Pin build123d 0.14.0 + cadquery-ocp-novtk 8.0.1.1.0 for now.
  - Machine A's VS Build Tools 2022 (17.7.4) lacks the C++ workload, and `python` resolves to the Microsoft Store stubs [33].
  - Fusion 360 and the display run on GPU0, so compute goes to GPU1 [33].

## 2. Version-pin table

All PyPI rows were checked on 2026-12-19 via `https://pypi.org/pypi/<name>/json` [1]. "win cp312" means a win_amd64 wheel exists for CPython 3.12.

| Layer | Component | Pin | License | Windows status (release date) | Source |
|---|---|---|---|---|---|
| 1 | OS | Windows 11 Pro for Workstations (build 26300 on A) | proprietary | Dev Drive needs build 22621.2338 or later | [27][33] |
| 2 | NVIDIA driver | R620 production, 621.xx; the same build on A and B | NVIDIA | 621.24 = R620 U2, 18-Nov-26 per NVIDIA's table; 621.40 per Chocolatey (U) | [4][5] |
| 2 | CUDA runtime (wheels) | cuda-toolkit 13.5.1: nvidia-cuda-runtime 13.5.76, nvidia-cuda-nvrtc 13.5.79, nvidia-cublas 13.11.0.59, nvidia-cusparse 12.9.8.2 | NVIDIA proprietary | win_amd64 (2026-12-07) | [1] |
| 2 | CUDA Toolkit, full (dev machine only) | 13.5 Update 1 | NVIDIA EULA | Host compiler VS 2022 17.x or VS 2026 18.x; driver not bundled since 13.1 | [2][3] |
| 3 | Python | CPython 3.12.16 (python-build-standalone 20261215) | PSF | x86_64-pc-windows-msvc build | [13][14] |
| 3 | uv | 0.14.0 (2026-12-17) | MIT/Apache-2.0 | win_amd64 | [1][34] |
| 3 | numpy / scipy | 2.5.5 (2026-11-15) / 1.18.1 (2026-08-21) | BSD-3 | win cp312-cp315 | [1] |
| 3 | warp-lang | 1.20.1 (2026-12-12) | Apache-2.0 (+ NVIDIA SLA parts) | py3 win_amd64, 129.5 MB; CUDA 13.4 build; R580+; sm_75+; Python 3.11+ | [1][6][7] |
| 3 | nvmath-python[cu13] | 1.1.0 (2026-12-09) | Apache-2.0 | win cp311-cp315; the cu13 extra pulls nvidia-cudss-cu13 and cuda-toolkit 13.* | [1] |
| 3 | nvidia-cudss-cu13 | 1.0.0.35 (2026-10-22) | NVIDIA cuDSS license | py3 win_amd64, 152 MB | [1][8] |
| 3 | cupy-cuda13x[ctk] | 14.3.0 (2026-12-17) | MIT | win cp311-cp315; CUDA 12.0-13.5 | [1][9] |
| 3 | mkl | 2026.1.0 (2026-07-01) | Intel Simplified (ISSL) | win_amd64. Avoid 2026.2.* (nvmath-python's cpu extra excludes it) and 2026.3.0 (2 days old) (E) | [1] |
| 3 | pydiso (MKL PARDISO) | 0.3.1 (2026-09-27) | MIT | cp312-abi3 win | [1][32] |
| 3 | pypardiso (alternative) | 0.4.7 (2025-11-02) | BSD-3 | pure Python; needs mkl | [1] |
| 3 | MUMPS, Python binding | none on PyPI for Windows | BSD-2 / CeCILL-C | python-mumps 0.0.6 and pymumps 0.4.0 are sdist-only on PyPI; conda-forge has python-mumps 0.0.6 + mumps-seq 5.8.2 for win-64 | [1][20] |
| 3 | AMGCL | 1.5.1 (2026-11-10, GitHub) | MIT | header-only; build with nvcc + MSVC. pyamgcl on PyPI: 1.0.0.post4 (2017), sdist only | [1][34] |
| 3 | pyamg (CPU AMG, prototyping) | 5.4.1 (2026-10-30) | MIT | win cp310-cp314 | [1] |
| 4 | CalculiX (primary) | MultiSolver v2.24-multisolver-0.2, `ccx-windows-x86_64.zip` (2026-12-11) | GPL-2.0 (MUMPS CeCILL-C) | prebuilt zip + SHA256SUMS.txt; solvers.txt lists MUMPS | [18] |
| 4 | CalculiX (2nd oracle) | conda-forge calculix 2.24 (2026-11-22) | GPL-2.0+ | win-64; depends on arpack, blas and lapack only (no MKL or MUMPS) | [20] |
| 4 | CalculiX (official) | calculix_2.24_4win.zip (dhondt.de) | GPL-2.0+ | reference only; ccx_i8 problems reported 13 Dec | [16][17] |
| 5 | Gmsh (mesher env + CLI) | 5.0.0 (2026-12-18): wheel 45.7 MB; gmsh-5.0.0-Windows64.zip | site: GPL-2+ with exception; PyPI: AGPLv3+ (!) | py2.py3 win_amd64 | [1][15] |
| 5 | Gmsh fallback | 4.15.2 (2026-03-24) | GPLv2+ | PyPI + conda-forge win-64 | [1][15][20] |
| 5 | OCCT binding | cadquery-ocp-novtk 8.0.1.1.0 (2026-10-05), OCCT 8.0.1 | Apache-2.0 + OCCT LGPL-2.1 with exception | win cp311-cp314, 46 MB, no VTK | [1] |
| 5 | build123d | 0.14.0 (2026-12-04; needs cadquery-ocp-novtk 8.0.x) | Apache-2.0 | pure Python | [1] |
| 5 | Watch: nanocct + build123d 0.15.0 | 8.0.2.2 (2026-12-14) / 0.15.0 | Apache-2.0 + OCCT LGPL | cp312-abi3 win, 52 MB, OCCT 8.0.2 | [1][31] |
| 5 | netgen-mesher (optional) | 6.2.2608 (2026-10-01) | LGPL-2.1-only | win cp310-cp314 | [1] |
| 6 | h5py | 3.16.0 (2026-03-06) | BSD-3 | win cp310-cp314 | [1] |
| 6 | duckdb / pyarrow | 2.0.1 (2026-11-20) / 26.0.1 (2026-11-03) | MIT / Apache-2.0 | cp312-abi3 win / win cp311-cp315 | [1] |
| 6 | SQLite | stdlib sqlite3 in CPython 3.12.16 | public domain | bundled | [13] |
| 6 | pywin32 / psutil / nvidia-ml-py | 312 / 7.2.2 / 13.620.70 | PSF / BSD-3 / BSD | win wheels; Job Objects, process trees, GPU telemetry | [1] |
| 7 | fastmcp[tasks] | 4.2.10 (2026-12-15) | Apache-2.0 | pure Python | [1] |
| 7 | mcp (test client) | 2.4.0 (2026-12-18) | MIT | pure Python | [1] |
| 7 | uvicorn / starlette / pydantic | 0.58.0 / 1.11.1 / 2.14.4 | BSD-3 / BSD-3 / MIT | pure Python | [1] |
| 7 | pyinstaller | 6.22.3 (2026-09-12) | GPL-2+ with bootloader exception (settles a synthesis open question) | win_amd64 | [1] |
| 8 | Rust | 1.100.1 (2026-11-27), stable-msvc via rustup | MIT/Apache-2.0 | needs the MSVC C++ workload | [30][34] |
| 8 | Tauri / WebView2 / Node | 2.13.1 / Evergreen (159.0.4402.55 on A) / 26.15.1 (installed on A) | MIT-Apache / MS / MIT | prerequisites met except MSVC | [30][33] |

Python 3.12 vs 3.13: every row above has a cp312 and a cp313 Windows wheel, or an abi3 or pure-Python one. Only cadquery-ocp caps at Python < 3.15 [1]. Nothing forces a move off 3.12. Moving to 3.13 later costs one `uv python pin` and one re-lock.

## 3. Install recipe (clean Windows 11; PowerShell; [admin] = elevated)

**Step 0, record (run on B before anything else).**
```powershell
nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,display_active,compute_cap,memory.total --format=csv
Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)
Get-Volume | Select-Object DriveLetter,FileSystem,SizeRemaining
```

**Layer 1: hardware and OS**
1. [admin] Long paths: `Set-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem -Name LongPathsEnabled -Value 1` (already 1 on A [33]). Then `git config --global core.longpaths true`.
2. [admin] Power plan: `powercfg /setactive SCHEME_MIN` (High performance). A is on "AMD Ryzen Balanced" [33]. (E) sustained solver clocks.
3. [admin] Dev Drive (>= 50 GB, not on C:): Settings > System > Storage > Disks & volumes > Create dev drive (or `Format-Volume -DriveLetter D -DevDrive` on a spare volume). Then run `fsutil devdrv trust D:` and `fsutil devdrv query D:` [27]. Create `D:\fea` (repo), `D:\fea-runs` (run scratch) and `D:\caches`.
4. Turn off the App execution aliases for python.exe and python3.exe (Settings > Apps > Advanced app settings). Machine A resolves `python` to the WindowsApps stubs [33].

**Layer 2: driver and CUDA**
5. Download the R620 RTX Enterprise driver for RTX A6000 / Windows 11 from nvidia.com and pick Custom > Clean install. Use the identical build on A and B, then reboot. Expect `Driver Version: 621.xx  CUDA Version: 13.5` or newer [2][4].
6. Set user environment variables:
```powershell
setx CUDA_DEVICE_ORDER PCI_BUS_ID      # CUDA index == nvidia-smi index [11]
setx MKL_THREADING_LAYER INTEL         # OpenMP, not TBB (PARDISO TBB hang) [22]
setx UV_CACHE_DIR D:\caches\uv         # same volume as venvs, so uv can link instead of copy
setx CUPY_CACHE_DIR D:\caches\cupy
```
7. Dev machine only (needed for nvcc and Rust):
```powershell
# [admin] add the C++ workload to the existing Build Tools (A has 17.7.4 without it)
& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\setup.exe" modify `
  --installPath "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools" `
  --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --quiet --norestart
# clean machine instead:
# winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
# CUDA 13.5 U1, compiler and core libraries only (installer filename U):
.\cuda_13.5.1_windows.exe -s nvcc_13.5 cudart_13.5 cccl_13.5 nvrtc_13.5 cublas_13.5 cusparse_13.5
```
Subpackage syntax per [3]. An alternative is the pip wheel `nvidia-cuda-nvcc==13.5.79`, but it still needs cl.exe [1][3].

**Layers 3 and 6: Python, math libraries, engine process**
8. `winget install --id astral-sh.uv -e --version 0.14.0`, open a new shell, then `uv python install 3.12.16` [12].
9. Clone the repo to `D:\fea\engine`. Its `pyproject.toml` pins:
```toml
[project]
name = "fea-engine"
requires-python = "==3.12.*"
dependencies = [
  "numpy==2.5.5", "scipy==1.18.1",
  "warp-lang==1.20.1",
  "nvmath-python[cu13]==1.1.0",      # pulls nvidia-cudss-cu13 1.0.x + cuda-toolkit 13.* wheels
  "cupy-cuda13x[ctk]==14.3.0",
  "mkl==2026.1.0", "pydiso==0.3.1",
  "cadquery-ocp-novtk==8.0.1.1.0", "build123d==0.14.0",
  "h5py==3.16.0", "duckdb==2.0.1", "pyarrow==26.0.1",
  "fastmcp[tasks]==4.2.10", "uvicorn==0.58.0",
  "pywin32==312", "psutil==7.2.2", "nvidia-ml-py==13.620.70",
]
[project.scripts]
fea = "fea.cli:main"
[dependency-groups]
dev = ["mcp==2.4.0", "pyamg==5.4.1", "pyinstaller==6.22.3", "pytest"]
```
Then run `uv python pin 3.12.16`, `uv lock`, `uv sync --locked`, and commit `.python-version`, `pyproject.toml` and `uv.lock`. All the CUDA extras resolve to one CUDA major (13) [1]. Never add a cu12 package to this environment [8].
10. GPL mesher: create a separate project at `D:\fea\mesher` with its own lock: `gmsh==5.0.0`, `numpy==2.5.5`, `h5py==3.16.0`. It runs only as a child process [15].
11. Machine B: repeat steps 1-6, 8 and 10, then `uv sync --locked` in both projects. uv installs the same hash-pinned wheels.

**Layer 4: solver binaries (not on PyPI)**
12. CalculiX, pinned by hash (do not use the repo's `irm ... | iex` installer, which can install MSYS2 and build from source [18]):
```powershell
$v='v2.24-multisolver-0.2'; $b="https://github.com/carlomontec/CalculiX-CrunchiX-MultiSolver/releases/download/$v"
Invoke-WebRequest "$b/ccx-windows-x86_64.zip" -OutFile D:\caches\ccx-ms02.zip
Invoke-WebRequest "$b/SHA256SUMS.txt" -OutFile D:\caches\ccx-ms02.sha256
(Get-FileHash D:\caches\ccx-ms02.zip -Algorithm SHA256).Hash   # must match SHA256SUMS.txt
Expand-Archive D:\caches\ccx-ms02.zip D:\fea\tools\ccx-2.24-ms0.2
```
Record the URL, SHA256 and version in `tools.lock.json`, which `fea doctor` checks on start.
13. Gmsh standalone (CLI, plus the GUI for debugging): `https://gmsh.info/bin/Windows/gmsh-5.0.0-Windows64.zip` (path U), hash-pinned in the same way. Keep the 4.15.2 zip as a fallback [15].
14. Optional second oracle: `micromamba create -p D:\fea\tools\ccx-cf -c conda-forge calculix=2.24` [20].

**Layer 5: geometry and meshing.** Covered by steps 9, 10 and 13. OCCT runs inside the engine environment, but in a worker process so that a crash in it cannot take down the engine.

**Layer 7: interfaces.** The `fea` CLI entry point comes from step 9. The engine serves `/mcp` with FastMCP on 127.0.0.1 behind a bearer token. Register it with `claude mcp add --transport http fea http://127.0.0.1:<port>/mcp --header "Authorization: Bearer <token>"` (flags U).

**Layer 8: front ends (later).**
- `winget install --id Rustlang.Rustup -e`, then `rustup default stable-msvc` and `rustup toolchain install 1.100.1`; add a `rust-toolchain.toml` with `channel = "1.100.1"` [30].
- Node: on B, `winget install --id OpenJS.NodeJS.LTS -e --version 26.15.1` to match A.
- Tauri: pin `@tauri-apps/cli` and the `tauri` crate to 2.13.x. WebView2 is already present [30][33].

## 4. Smoke tests (each proves one layer; run them all from `fea doctor`)

| # | Layer | Command (in `D:\fea\engine`) | Expected |
|---|---|---|---|
| S1 | 1 | `fsutil devdrv query D:`; the Step 0 commands | "trusted"; A: 64 cores, 128 threads; B: 32 cores, 64 threads |
| S2 | 2 | the nvidia-smi query from Step 0 | A: 2 rows; B: 1 row; compute_cap 8.6; identical driver_version on both; A shows display_active=Enabled on GPU 0 only |
| S3 | 3 | `uv run python -c "import warp as wp; wp.init(); print(wp.get_cuda_devices())"` | Warp 1.20.1 banner listing the CUDA 13.4 toolkit and driver 13.5; devices cuda:0 (and cuda:1 on A), "RTX A6000", sm_86 (exact text U) |
| S4 | 3 | `uv run python -c "import cupy as cp; print(cp.cuda.runtime.runtimeGetVersion(), cp.cuda.Device(0).compute_capability, (cp.arange(10)**2).sum())"` | `13050 86 285` |
| S5 | 3 | cuDSS: build a 3D 7-point Laplacian (100^3 = 1M rows) as cupyx CSR and solve via `nvmath.sparse.advanced` DirectSolver (API spelling U); then factor in FP32 and refine in FP64 | FP64 relative residual < 1e-10; FP32 + IR < 1e-10 within about 5 steps (E); time logged |
| S6 | 3 | the same matrix through pydiso on CPU; `mkl.get_max_threads()` | residual < 1e-10; threads = physical cores (64 on A, 32 on B) (E) |
| S7 | 3 | Warp kernel: P2-tet assembly of a 1-element patch test with `warp.fem`, cuda:1 on A | runs on the named device; second run hits the kernel cache (< 1 s) |
| S8 | 4 | `D:\fea\tools\ccx-2.24-ms0.2\ccx.exe -i cantilever` (deck from our suite, `*STATIC, SOLVER=MUMPS`, then again with `SOLVER=SPOOLES`) | prints "Job finished"; `.frd` written; tip deflection within 2% of PL^3/3EI with C3D10 (E); MUMPS and SPOOLES agree to 1e-6 |
| S9 | 5 | mesher: `uv run python -c "import gmsh; gmsh.initialize(); print(gmsh.option.getString('General.Version'))"` | `5.0.0` |
| S10 | 5 | geometry worker: read a SolidCraft STEP with STEPControl_Reader; report units, face count and face types | units = mm; face count and plane/cylinder counts match the sidecar JSON |
| S11 | 5 | mesher: STEP to TET10 with physical groups; read the MSH 4.1 back in | element type 11 (10-node tet); min SICN > 0; tag map covers every named face |
| S12 | 6 | `uv run python -c "import sqlite3,h5py,duckdb; print(sqlite3.sqlite_version, h5py.version.hdf5_version, duckdb.__version__)"` | three versions print; a float32 HDF5 dataset round-trips; DuckDB reads a Parquet file |
| S13 | 7 | start the engine; `uv run --group dev python -m fea.tests.mcp_ping` (mcp Client); `fea status --json` | MCP tool list returned; the CLI JSON and the MCP call return the same `engine_version` |
| S14 | 7 | kill the engine's parent while ccx is running | ccx.exe and gmsh.exe exit within 1 s (Job Object) |
| S15 | 8 | `rustc -V`; `npx tauri info` | `rustc 1.100.1`; MSVC found; WebView2 version listed |

## 5. Pitfalls and fixes

1. **Driver older than runtime.** 597.06 is CUDA 13.2; the wheels are 13.4 and 13.5. Runtime APIs work under minor-version compatibility [2], but an older driver cannot JIT PTX from a newer NVRTC. CuPy compiles to CUBIN by default [10]; Warp ships cubins only for "common" architectures and JITs PTX otherwise (sm_86 coverage U) [7]. Fix: R620 on both machines (step 5); fallback: lock `cuda-toolkit==13.2.*`.
2. **Mixed CUDA majors.** cuDSS CTK 12 and 13 builds are not interchangeable [8]. One major (13) per environment; no `-cu12` packages.
3. **Compute GPU.** CUDA enumerates "fastest first", which may not match nvidia-smi for identical cards [11]; set `CUDA_DEVICE_ORDER=PCI_BUS_ID`. On A, GPU 0 (bus 01:00.0) drives the display and Fusion 360; GPU 1 (23:00.0) is idle [33]: long solves to GPU 1. B's single card does both.
4. **WDDM, TDR, TCC, MCDM.** Both cards run WDDM [33]; TDR resets a WDDM GPU after 2 s by default, and Microsoft says the TDR keys are for driver development only [28]. Use S5 on B's display GPU as the TDR probe (E). TCC (`nvidia-smi -g 1 -dm 1`, admin, reboot) works only on a non-display card; Windows 11 reports are mixed, MCDM (`-dm 2`) is newer [3][29]. Stay on WDDM for v0.1; test TCC on A's GPU 1 in the spike; if B fails the probe, add a cheap display GPU (E).
5. **MKL on AMD Zen 2.** `MKL_DEBUG_CPU_TYPE=5` is gone since MKL 2020.1 [23]; `MKL_ENABLE_INSTRUCTIONS` is not available on non-Intel CPUs [24]; the Linux `mkl_serv_intel_cpu_true` override has no clean Windows equivalent (U) [23]. oneMKL 2026.1 also lists a PARDISO hang under TBB threading, hence `MKL_THREADING_LAYER=INTEL` [22]. Fix: benchmark PARDISO vs ccx MUMPS vs cuDSS on our matrices before depending on PARDISO.
6. **Processor groups (3990X).** 128 logical CPUs form two groups of 64; Windows 11 lets threads span groups, but non-group-aware APIs use the process's primary group [25], and OpenMP runtimes may stay in one group (U). Fix: 16-thread workers on physical cores, group affinity set per worker Job Object (`JobObjectGroupInformationEx`) [25]. B has one group.
7. **Defender.** Installs unpack about 1 GB of DLLs and every run writes many files (E). Fix: a trusted Dev Drive (Defender performance mode, asynchronous scanning) for repo, venvs, caches and run scratch; Microsoft prefers it to exclusions; toolchains stay on C: [27].
8. **OneDrive.** Never put the repo, `.venv`, caches, SQLite or run scratch in OneDrive (churn, Files-On-Demand dehydration). Inputs (study.json, STEP) may stay there; the engine copies and hashes the STEP into the run folder (E).
9. **Child processes.** Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`: children join automatically (not via `Win32_Process.Create`), nested jobs since Windows 8, closing the last handle kills the tree [26]. One job per worker (pywin32 `win32job`); Tauri holds one around the engine (S14).
10. **Long paths.** Set `LongPathsEnabled` and `core.longpaths`; keep roots short (`D:\fea`).
11. **Two OCCT copies.** cadquery-ocp and nanocct each bundle OCCT; Netgen may bundle an older one (U) [opus-08]. One binding per process; netgen and gmsh (bundles OCC 8.0.1 [15]) in their own processes.
12. **GPL boundary.** gmsh only in the mesher lock; CI lint fails `import gmsh` under `D:\fea\engine`.
13. **Cold caches.** Warp and CuPy compile kernels on first use; CUDA's JIT cache is `%APPDATA%\NVIDIA\ComputeCache`, 1 GiB cap [11]. Run the smoke tests at install to warm them (E).
14. **Piped installers.** `irm | iex` scripts change between runs; use winget `--version` or hash-checked release assets.
15. **Store stubs, PATH.** On A `python` hits the Store stub and Node is off the current PATH [33]; use `uv run` and a fresh shell after installs.

## 6. Open questions

1. **Machine B.** Confirm GPU count, RAM, current driver, free disk space for a Dev Drive, and whether its single A6000 also drives the display. Step 0 answers all five.
2. **Gmsh license.** The 5.0.0 PyPI metadata says AGPLv3+; gmsh.info says GPL-2+ with an exception [1][15]. Ask the authors which applies, and read LICENSE.txt in the 5.0.0 wheel before shipping. The mesher stays a separate GPL program either way.
3. **Driver policy.** Is an R620 driver acceptable for Fusion 360 on these machines? Which exact 621.xx build: 621.24 or 621.40 [4][5]?
4. **Warp and sm_86.** Do Warp 1.20.1's prebuilt cubins include sm_86? Check with `wp.config.verbose=True` on 597.06 before the driver update.
5. **cuDSS FP64 emulation.** Does it work on sm_86, and does nvmath-python 1.1.0 expose IR and emulation configuration, or do we need `nvmath.bindings.cudss` [8]? (Carried over from synthesis section 16.)
6. **MKL version.** Why does nvmath-python exclude mkl 2026.2.*? How does MKL PARDISO perform on Zen 2 compared with MUMPS?
7. **MultiSolver zip contents.** Does the Windows zip include PARDISO (solvers.txt lists only MUMPS)? Which thread environment variables does it honor?
8. **TCC or MCDM on A's GPU 1.** Do they work with R620, and do they measurably cut launch or allocation latency versus WDDM?
9. **OCCT binding.** When should we move to nanocct 8.0.2.2 and build123d 0.15 (OCCT 8.0.2 STEP fixes [31]), and does nanocct expose XCAF names and colors?
10. **PrePoMax.** Which ccx version does PrePoMax 2.5.x or 2.6 bundle (only useful as a third oracle) [21]?

## 7. Sources

1. https://pypi.org/pypi/<package>/json - PyPI JSON API, queried 2026-12-19 for every Python package above: versions, upload dates, win_amd64 wheels, requires-python, licenses and dependencies (including gmsh 4.11-5.0 license metadata and nvmath-python, CuPy and cuDSS extras).
2. https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html - CUDA 13.5 U1; toolkit-to-driver branches (13.2 = R595, 13.5 = R620); minor-version compatibility >= 580; driver unbundled since 13.1; cuSPARSE and cuFFT dropped pre-Turing.
3. https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html - CUDA 13.5 Windows: VS 2019/2022/2026 host compilers, silent subpackage install, TCC versus display, pip wheel naming.
4. https://www.nvidia.com/en-us/drivers/quadro-branch-history-table/ (via search result; direct fetch returned 404) - R620 U2 621.24, 18-Nov-26.
5. https://community.chocolatey.org/packages/nvidia-rtx-driver (via search result) - R620 621.40.
6. https://raw.githubusercontent.com/NVIDIA/warp/main/README.md - Python 3.11+, CUDA 13.4 wheels, R580+, sm_75+, statically linked NVRTC and cudart, cu12 wheels on GitHub.
7. https://nvidia.github.io/warp/v1.19/user_guide/compatibility.html - cubins for common architectures, PTX JIT otherwise; driver requirement set by the build toolkit; VS 2019+ for source builds.
8. https://docs.nvidia.com/cuda/cudss/latest/getting_started.html - CTK 12 and 13 builds not interchangeable; Windows DLL layout; pip and archive install.
9. https://docs.cupy.dev/en/stable/install.html - CuPy v14, Python 3.11-3.15, CUDA 12.0-13.5, `[ctk]` extra, Windows wheels.
10. https://docs.cupy.dev/en/stable/reference/environment.html - CUPY_COMPILE_WITH_PTX=0 (CUBIN by default), CUPY_CACHE_DIR.
11. https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html - CUDA_DEVICE_ORDER, CUDA_VISIBLE_DEVICES, JIT cache path and size.
12. https://docs.astral.sh/uv/concepts/python-versions/ - uv Python install and pin, `.python-version`, PEP 514 registration on Windows.
13. https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest - release 20261215: CPython 3.12.16, 3.13.18, 3.14.11 for Windows MSVC.
14. https://devguide.python.org/versions/ - 3.12 and 3.13 security-only, with no binaries released; 3.14 and 3.15 in bugfix.
15. https://gmsh.info/ and https://gmsh.info/CHANGELOG.txt - Gmsh 5.0.0 (18 Dec 2026), GPL-2+ with exception on the site, Windows zips, OCC 8.0.1, API breaks; 4.15.2 (24 Mar 2026).
16. http://www.dhondt.de/ - CalculiX 2.24 and calculix_2.24_4win.zip.
17. https://prepomax.discourse.group/t/calculix-2-24-has-been-released/3873 - 2.24 released about 22 Nov 2026; ccx_i8 PARDISO and ACCESS_VIOLATION reports (13 Dec); PrePoMax ships its own ccx and PARDISO DLLs.
18. https://calculix.discourse.group/t/update-ccx-multisolver-mumps-2-24-windows-supported-so-far-faster-than-mkl-pardiso/4387, https://github.com/carlomontec/CalculiX-CrunchiX-MultiSolver and its releases API - v2.24-multisolver-0.2 (2026-12-11), Windows zip, MUMPS/OpenBLAS, 624/635 decks, GPL-2.0.
19. https://calculix.discourse.group/t/gpu-sparse-direct-solver-for-calculix-via-a-small-solver-plugin-interface-cudss-3-10x-faster-test-suite-passes/4406 - ccx-cudss: GPL, CCX_SOLVER_PLUGIN, tested on Linux aarch64 and x86 only, silent wrong results.
20. https://api.anaconda.org/package/conda-forge/{calculix,python-mumps,mumps-seq,gmsh,libcudss,ocp} - win-64 builds and dependencies, queried 2026-12-19.
21. https://prepomax.fs.um.si/downloads/ (via search result) - PrePoMax 2.5.0 (27 Feb 2026), 2.5.1 dev (8 Mar 2026), 2.6.0 RC1.
22. https://www.intel.com/content/www/us/en/developer/articles/release-notes/onemkl/2026.html - oneMKL 2026.0-2026.2; PARDISO TBB hang known issue; OpenMP recommended.
23. https://documentation.sigma2.no/jobs/mkl.html and https://docs.rc.ufl.edu/software/apps/mkl-amd/ (via search results) - MKL_DEBUG_CPU_TYPE removed since 2020.1; mkl_serv_intel_cpu_true override.
24. https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-windows/2025-2/instruction-set-specific-dispatch-on-intel-archs.html (via search result) - MKL_ENABLE_INSTRUCTIONS not available on non-Intel CPUs.
25. https://learn.microsoft.com/en-us/windows/win32/procthread/processor-groups - 64 logical processors per group; Windows 11 primary-group behavior; job-object group affinity.
26. https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects - KILL_ON_JOB_CLOSE, child association, breakaway, nested jobs.
27. https://learn.microsoft.com/en-us/windows/dev-drive/ - Dev Drive setup, trust, Defender performance mode, what to store, C: excluded.
28. https://learn.microsoft.com/en-us/windows-hardware/drivers/display/tdr-registry-keys - TdrDelay default 2 s; keys meant for driver development only.
29. https://forums.developer.nvidia.com/t/tcc-mode-does-not-survive-restart/342702 and https://forums.developer.nvidia.com/t/enabling-wsl2-on-tcc-gpu-l4-by-switching-to-mcdm/322791 - TCC and MCDM switching reports (forum, mixed).
30. https://v2.tauri.app/start/prerequisites/ - "Desktop development with C++" workload, WebView2, `winget install --id Rustlang.Rustup`, `rustup default stable-msvc`, Node LTS.
31. https://pypi.org/project/nanocct/ - nanocct: nanobind abi3 bindings for OCCT 8.0.2, `nanocct` import name, build123d main runs on it.
32. https://pypi.org/project/pydiso/ - pydiso: Cython wrapper of MKL PARDISO via mkl_rt; Windows wheels; MIT; SimPEG.
33. Local read-only checks on machine A, 2026-12-18/19: `nvidia-smi` (597.06, CUDA 13.2, GPU 0 display-active, both WDDM, CC 8.6), `winget list` (Git 2.55, Node LTS 26.15.1, VS Build Tools 2022 17.7.4, Python Launcher only), `vswhere` (no VC.Tools component), LongPathsEnabled=1, WebView2 159.0.4402.55, Store python stubs, power plan.
34. GitHub releases API, queried 2026-12-19: astral-sh/uv 0.14.0 (2026-12-17), rust-lang/rust 1.100.1 (2026-11-27), ddemidov/amgcl 1.5.1 (2026-11-10).
