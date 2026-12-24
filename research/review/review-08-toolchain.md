# Review 08: drivers, CUDA, Python environment and developer toolchain (layers 1-2 plus dev tooling)

Reviewer: Claude (review swarm), 2026-12-19. Scope: the machine and toolchain under the engine: driver, CUDA, Python and the environment manager, the pins of the core wheels, the CalculiX binary, compilers, Dev Drive, and the solo developer's tooling (git, tests, lint, types, hooks, profiling, a lock that two machines share). Method: the PyPI JSON API for each pin and its dependencies, the GitHub releases API, the conda-forge API (api.anaconda.org), vendor docs, and read-only checks on machine A. Nothing was installed or changed. (E) = estimate, (U) = unverified.

## 1. TL;DR

- **The opus-13 pins hold up.** All 30 PyPI pins exist, none are yanked, and each has a Windows x64 wheel; the dependency ranges agree with each other (for example, build123d 0.14.0 needs cadquery-ocp-novtk >=8.0,<8.1, and CuPy 14.3.0 needs nvmath-python >=1.1.0) [1]. Five corrections:
  - The `nvidia-cuda-nvcc==13.5.79` wheel is **yanked**; use 13.5.79.post1.
  - The Windows MultiSolver zip lists **only MUMPS**, so smoke test S8 cannot rely on SPOOLES in it.
  - Machine A has **no D: drive** (one 5.5 TB C: RAID volume, no unallocated space), so the `D:\fea` paths do not exist.
  - The owner moved the project to `C:\Users\hello\Documents\FEA_draft`, which **cannot be a Dev Drive** (C: is excluded).
  - No R620 driver "621.40" could be confirmed; the latest confirmed is **621.24** (R620 U2, 18 Nov 2026).
- **A driver update is not a day-1 blocker.** Machine A's 597.06 (R595, CUDA 13.2) meets the R580+ floor for minor-version compatibility, which all the CUDA 13.x wheels need [2]. Run the GPU smoke tests on 597.06 first to get a baseline. Then update both machines to the same R620 Production Branch build, which needs the owner's approval, and run the tests again.
- **Keep uv, and add pixi only as a sidecar.** conda-forge has **no win-64 builds** of PETSc, petsc4py, SLEPc or mumps-mpi, and has no `mmg` package at all [9]. It also lags PyPI on gmsh (4.15.2), build123d (0.9.1) and warp (1.20.0), and has no nanocct. Its real Windows value is the plain `calculix` 2.24 build (SPOOLES/ARPACK), `mumps-seq` + `python-mumps`, and `fenics-dolfinx`. Use a locked pixi environment for those in place of opus-13's unlocked micromamba step. Keep nvcc on MSVC: CUDA 13.5 supports only MSVC as the host compiler on Windows, so clang-cl is not an option [3].
- **Python: move from 3.12.16 to 3.14.11** (python-build-standalone 20261215). 3.12 is security-only and ends in 2028-10. 3.14 still gets bug fixes and is supported until 2030-10 [7]. Every pin has a cp314, abi3 or py3 Windows wheel, and py-spy has supported 3.14 since 0.4.2 [1][14]. Fall back to 3.12.16 if another layer finds a package without a cp314 wheel.
- **The project has had no backup since it left OneDrive.** Day-1 step 1 is git plus a private remote; the owner signs in and approves creating the remote. Dev tooling to add:
  - tests: pytest 9.2.0 with pytest-regressions 3.0.0 (tolerance-based golden numbers), pytest-xdist 3.9.0 and pytest-timeout 2.5.0;
  - lint and types: ruff 0.17.8 and ty 1.5.0 (pyright has had no release since 2026-09-09);
  - hooks: a pre-commit config run by prek 0.6.1 or pre-commit 4.7.0;
  - profiling: py-spy 0.4.4, nvtx 0.2.17, Nsight Systems 2026.6.1 and Nsight Compute 2026.4.1 (free but closed source).

## 2. Verdict table

| Component | Verdict | License | Best-in-class evidence | Customizability | Windows | Last release | Pin |
|---|---|---|---|---|---|---|---|
| NVIDIA driver | Keep R620 PB, but update after the baseline (the owner approves) | NVIDIA proprietary | Production Branch (ISV-certified); CUDA 13.5 = R620 [2][4] | n/a | Win 10/11 | 621.24, 2026-11-18 [4] | The same R620 PB build on A and B |
| CUDA runtime (wheels) | Keep; pin it explicitly | NVIDIA proprietary | The only CUDA; pulled in by nvmath and CuPy [1] | n/a | win_amd64 | 13.5.1, 2026-12-07 | `cuda-toolkit==13.5.1` |
| CUDA Toolkit (full) | Keep, dev only; add the Nsight subpackages | NVIDIA EULA | Needed for nvcc only [3] | n/a | VS 2019/2022/2026 hosts | 13.5 U1 | 13.5.1 |
| Host compiler | Keep MSVC; update 17.7.4 -> 17.14 | Microsoft | nvcc lists only MSVC on Windows [3] | n/a | native | n/a | Build Tools 2022 17.14 + VCTools |
| CPython | **Replace** 3.12.16 -> 3.14.11 | PSF | Bug-fix status, EOL 2030-10 [7] | full | PBS msvc build [6] | 20261215 | 3.14.11 (fallback 3.12.16) |
| uv | Keep; add `required-version` | MIT/Apache-2.0 | Universal hashed lock, manages Python, weekly releases [5] | high | native | 0.14.0, 2026-12-17 | 0.14.0 (fallback 0.13.17) |
| pixi | **Add** as a sidecar (replaces micromamba) | BSD-3 | Locked conda-forge env plus PyPI [9][15] | high | native | 0.87.0, 2026-12-14 | 0.87.0 |
| warp-lang | Keep | Apache-2.0 (+NVIDIA parts) | GPU kernels in Python, sm_75+ | high (source) | py3 win_amd64 129.5 MB | 1.20.1, 2026-12-12 | 1.20.1 |
| nvmath-python[cu13] | Keep | Apache-2.0 | NVIDIA's own cuDSS binding | high | cp311-cp315 | 1.1.0, 2026-12-09 | 1.1.0 |
| nvidia-cudss-cu13 | Keep; **the owner decides** (closed) | NVIDIA cuDSS license | No open GPU sparse direct solver of equal quality on Windows (E) | binary API only | win_amd64 152 MB | 1.0.0.35, 2026-10-22 | 1.0.0.35 |
| cupy-cuda13x[ctk] | Keep | MIT | Standard GPU array library | high | cp311-cp315 | 14.3.0, 2026-12-17 | 14.3.0 |
| mkl + pydiso | Keep; **the owner decides** for mkl (closed) | ISSL / MIT | PARDISO in-process; open alternative is MUMPS (ccx, python-mumps) | pydiso high | win wheels | 2026.1.0 / 0.3.1 | 2026.1.0 (not 2026.2.*), 0.3.1 |
| gmsh | Keep; keep 4.15.2 as fallback | GPL-2+ with exception (site); PyPI says AGPLv3+ | See section 3 | high | wheel 45.7 MB, zip 44.9 MB | 5.0.0, 2026-12-18 | 5.0.0 |
| cadquery-ocp-novtk + build123d | Keep the pair | Apache-2.0 + OCCT LGPL | Consistent ranges [1] | high | cp311-cp314 | 2026-10-05 / 2026-12-04 | 8.0.1.1.0 / 0.14.0 |
| h5py / duckdb / fastmcp | Keep | BSD-3 / MIT / Apache-2.0 | See section 3 | high | wheels OK | 2026-03-06 / 2026-11-20 / 2026-12-15 | 3.16.0 / 2.0.1 / 4.2.10 |
| CalculiX MultiSolver zip | Keep, with three corrections | GPL-2.0 | 624/635 decks on Windows; MUMPS beats PARDISO in its benchmark [8] | full source | MSYS2 build | v2.24-multisolver-0.2, 2026-12-11 | SHA256 `1be03cf6...1750` |
| Dev Drive | **The owner decides**; optional, not day 1 | Windows | Defender performance mode [11] | n/a | VHDX on C: only | n/a | n/a |
| Git + private remote | **Add** (urgent) | GPL-2 (git) / MIT (gh, git-lfs) | De facto standard | full | native | Git 2.56.1 (2026-11-30), gh 2.108.0, git-lfs 3.8.1 | same |
| pytest stack | **Add** | MIT / MPL-2.0 (hypothesis) | `num_regression` with tolerances fits FEA numbers | plugins | pure Python | pytest 9.2.0 (2026-10-27) | see section 5 |
| ruff | **Add** | MIT | Linter plus formatter in one tool | config | win wheel | 0.17.8, 2026-12-17 | 0.17.8 |
| Type checker | **Add** ty; mypy as fallback | MIT | ty is 1.x stable (1.0 on 2026-12-01), released weekly; pyright quiet since 2026-09-09 [15] | config | win wheel | 1.5.0, 2026-12-17 | ty 1.5.0 |
| Hooks | **Add** a pre-commit config with prek as runner | MIT | prek is config-compatible and needs no Python (E) | high | win wheel | prek 0.6.1 / pre-commit 4.7.0 | either |
| Nsight Systems / Compute | **Add**; **the owner decides** (closed, free) | NVIDIA | No open profiler reaches CUDA kernel metrics (E) | NVTX ranges | Windows hosts | 2026.6.1 / 2026.4.1 [12] | toolkit 13.5 subpackages |
| py-spy + nvtx | **Add** | MIT / Apache-2.0 | Sampling profiler that needs no code change; Python 3.12-3.15 [14] | n/a | win wheel | 0.4.4 / 0.2.17 | same |

## 3. Per component: challengers

**Driver.**
- R620 PB 621.24 (18 Nov 2026) wins. It is the Production Branch that matches CUDA 13.5 [2][4].
- Staying on R595 (the latest is U10, 597.30, 22 Oct 2026 [4]) would also work if `cuda-toolkit` is locked to `13.2.*`. It loses only on CUDA 13.5 features, and because each runtime should not be newer than the driver.
- A New Feature Branch or a GeForce driver: no ISV certification for Fusion 360 on A6000s.
- Not confirmed: that 621.24's support list names the RTX A6000 (U). Search snippets show only RTX PRO cards; Ampere support continues past R580, which dropped only Maxwell, Pascal and Volta [4]. Check the A6000 on nvidia.com's driver search before installing.

**CUDA.**
- Runtime wheels (cuda-toolkit 13.5.1) win; no system toolkit is needed to run. Install the full 13.5.1 toolkit only for nvcc and Nsight.
- conda-forge `cuda-nvcc` 13.5.79 also needs MSVC (`vs_win-64`) [9], so it gains nothing.
- The pip `nvidia-cuda-nvcc` 13.5.79 is yanked (reason: "console_scripts shadow system CUDA Toolkit; use 13.5.79.post1") [1].
- sm_86: CUDA 13.5 deprecates no architecture. cuFFT 13 dropped only pre-Turing GPUs, and cuBLAS 13.5 adds Ozaki-II on "Ampere and newer" [2].

**Host compiler.**
- MSVC wins by necessity. The CUDA 13.5 Windows table lists only MSVC 192x, 193x and 195x (VS 2019, 2022 and 2026) [3].
- clang-cl cannot be nvcc's host compiler. Add it later (the VS component "C++ Clang tools") only if a pure C++ part benefits.
- MinGW-w64 (MSYS2) is what MultiSolver uses to build ccx with gfortran [8]. We do not build ccx on day 1.
- VS 2026 (18.x) is supported [3]. However, VS 2022 17.14 has the longest nvcc track record (E), and A already has 2022 Build Tools (17.7.4, without VCTools).

**Python version.**
- 3.14.11 wins: it is in bug-fix status with an EOL of 2030-10 [7]. Every pin has a Windows wheel for it [1], cadquery-ocp-novtk and build123d 0.14 cap at <3.15, and py-spy has supported 3.14 since 0.4.2 [14].
- 3.13.18: security-only, EOL 2029-10.
- 3.12.16: security-only, EOL 2028-10. It is opus-13's pick and fine as a fallback.
- 3.15: cadquery-ocp-novtk excludes it.

**Environment manager.**
- **uv wins** for the engine. Every GPU and geometry pin is newest on PyPI (warp 1.20.1, nanocct, build123d 0.14+, gmsh 5.0), and uv.lock is cross-platform and hash-pinned.
- **pixi wins the sidecar.** It writes a real lock file (pixi.lock) for conda-forge's calculix 2.24, mumps-seq 5.8.2 and python-mumps 0.0.6 [9].
- **conda or micromamba** (miniforge 26.9.4-2, micromamba 2.10.0) loses: no native lock.
- **One mixed pixi environment** for everything loses. It would put conda-forge's llvm-openmp and OCCT 8.0.2 next to PyPI's intel-openmp and OCCT 8.0.1 in one DLL search path; that DLL conflict is (E). It also lags PyPI.
- **pip + venv** loses: slower, and it does not manage Python.
- uv 0.14.0 is two days old and has breaking changes [5]:
  - the content-addressed cache is now the default;
  - wheels with duplicate output paths, including names that differ only in case on case-insensitive filesystems, are rejected;
  - the Windows system certificate store is used.
  - The first `uv sync` is the test; 0.13.17 is the fallback.

**Dev Drive.**
- (a) No Dev Drive on day 1: wins for simplicity.
- (b) A dynamically expanding VHDX (100-200 GB) hosted on C:, mounted as a Dev Drive for run scratch and caches: worth measuring later. It needs admin rights and the owner's approval [11].
- (c) Defender folder exclusions: Microsoft prefers Dev Drive performance mode [11].
- The repo stays in Documents\FEA_draft, as the owner decided. If the uv cache moves to a Dev Drive while `.venv` stays on C:, uv copies files instead of hardlinking them (E). So keep uv's defaults on C: until a Dev Drive exists.

**CalculiX binary.**
- The MultiSolver zip wins as the primary: MUMPS, verified sources, 624/635 decks on Windows [8].
- conda-forge calculix 2.24 (gfortran, SPOOLES + ARPACK [9]) becomes the second solver and oracle through pixi.
- The official dhondt zip: ccx_i8 problems (opus-13).
- ccx-cudss: tested on Linux only.

**Profiling.**
- Nsight Systems (timeline) plus Nsight Compute (kernel metrics) win; there is no open equivalent for CUDA counters (E).
- Open complements:
  - py-spy 0.4.4 for Python hot spots, `py-spy record --native`;
  - nvtx 0.2.17 to mark ranges that show in nsys;
  - Warp's `wp.ScopedTimer`, which can time CUDA activity (U);
  - CuPy's `cupyx.profiler.benchmark`.
- Scalene 2.4.0 is an alternative to py-spy; its Windows GPU profiling is (U).
- On Windows, ncu needs either admin rights or the NVIDIA Control Panel setting "Allow access to the GPU performance counters to all users" (U on the exact menu path). This is a driver setting, so it needs the owner's approval.

**Tests.**
- pytest 9.2.0 + pytest-regressions 3.0.0 wins. `num_regression` and `ndarrays_regression` store golden CSV/NPZ files with per-field rtol/atol, which suits FEA numbers.
- pytest-regressions 3.0.0 is four days old. Its breaks: Python 3.10 dropped; a missing CSV column now fails; checks compare against the recorded file directly [13]. Pin 2.11.0 if it misbehaves.
- syrupy 7.0.4 loses for numbers: it snapshots reprs and has no float tolerance (E).
- hypothesis 6.177.1: property tests for patch tests and element routines.
- pytest-benchmark 5.3.1: timing regressions.

**Type checker.**
- ty 1.5.0 wins: stable, fast, the same vendor as uv and ruff, released weekly.
- mypy 2.5.0 (2026-12-16): the mature fallback.
- pyright 1.1.414 and basedpyright 1.40.2: no release since September or October 2026 [15], which fails "alive".

**Hooks.**
- prek 0.6.1 (a Rust re-implementation that reads `.pre-commit-config.yaml`) vs pre-commit 4.7.0. Same config file, so choosing one is reversible. Hooks: `ruff check --fix`, `ruff format`, `ty check`, `uv lock --check`, check-added-large-files, and a secrets scan for the engine token.

**Remote.**
- A GitHub private repo with gh 2.108.0 wins: Claude Code already drives gh.
- Self-hosted Forgejo on this same RAID volume adds no protection against disk loss.
- GitLab is equivalent; it is the owner's choice.
- Large real-world STEP files go to git-lfs 3.8.1. Test geometry is generated from code, so it is not stored.

**Environment variables that opus-13 sets with `setx`.** Set `CUDA_DEVICE_ORDER`, `MKL_THREADING_LAYER` and `CUDA_CACHE_MAXSIZE` in the engine launcher and in `conftest.py` before CUDA or MKL loads. That avoids changing Windows settings at all.

## 4. Errata in the earlier work

| File | Claim | Correction | Source |
|---|---|---|---|
| opus-13 sec. 1, step 5 | "Update the driver first" | Not a blocker: R595 meets R580+ minor-version compatibility. Take a baseline on 597.06, then update with the owner's approval | [2] |
| opus-13 table row 2 | "621.40 per Chocolatey (U)" | Not confirmed; the latest confirmed is R620 U2 621.24 (2026-11-18), with U1 621.14 on 2026-11-04 | [4] |
| opus-13 step 7 | Alternative pip wheel `nvidia-cuda-nvcc==13.5.79` | Yanked; use 13.5.79.post1 (it still needs cl.exe) | [1] |
| opus-13 steps 3, 6, 9-14 | `D:\fea`, `D:\caches`, `Format-Volume -DriveLetter D -DevDrive` | A has only C: (5,587 GB RAID, 4,328 GB free, no unallocated space). Format-Volume would erase a volume. The repo is `C:\Users\hello\Documents\FEA_draft` (the owner's decision); a Dev Drive is possible only as a VHDX | local check; [11] |
| opus-13 S8 | MUMPS then SPOOLES in the MultiSolver binary, agreeing to 1e-6 | Windows `solvers.txt` lists only "MUMPS" (twice). Run the second-solver comparison against conda-forge calculix (SPOOLES). MultiSolver also changes `calcstabletimeincvol.f` (explicit dynamics only), so results differ from 2.24 for `*DYNAMIC, EXPLICIT` | [8] |
| opus-13 step 13 | Gmsh zip "path U" | Verified: `https://gmsh.info/bin/Windows/gmsh-5.0.0-Windows64.zip`, 44,935,303 bytes, Last-Modified 18 Dec 2026 | [10] |
| opus-13 sec. 6 Q2; synthesis C-licensing | Gmsh license open | gmsh.info LICENSE.txt says GPL-2+ with exception; the wheel ships `share/doc/gmsh/LICENSE.txt` but its PyPI metadata says AGPLv3+. For a private tool that is never distributed, neither license triggers a duty (AGPL s.13 needs modified software and remote users). Not a blocker | [1][10] |
| opus-13 step 14 | `micromamba create ... calculix=2.24` | Unlocked, so it cannot be reproduced on B; use pixi (pixi.lock) | [9] |
| opus-13 pitfall 12, steps 9-10; synthesis line 223 | GPL boundary: separate mesher lock, CI bans `import gmsh` | Stale under owner decision 5a. Keep one uv.lock and one env (fewer moving parts across machines); keep the process boundary for crash isolation and to keep OCCT copies apart (gmsh bundles OCC 8.0.1) | owner-decisions 5a |
| opus-13 pitfall 4 | TDR 2 s default | True as a default, but A's registry already has TdrDelay=10. Record B's value at Step 0 | local check |
| opus-13 pitfall 13 | CUDA JIT cache 1 GiB cap | A sets `CUDA_CACHE_MAXSIZE=268435456` (256 MiB) user-wide; set 4 GiB per process in the engine | local check |
| opus-13 (missing) | n/a | A sets `PYTHONDONTWRITEBYTECODE=1` user-wide, so every engine start re-compiles all imported .py files (E: seconds). Set `[tool.uv] compile-bytecode = true` so uv writes .pyc at install | local check |
| opus-13 step 7 | `setup.exe modify` on Build Tools 17.7.4 | 17.7 is old (2023). Run `setup.exe update` to 17.14 first, then add VCTools (U whether modify updates by itself) | local vswhere |
| opus-13 dev group | `pytest` unpinned | Pin the dev tools (section 5) | [1] |
| opus-13 table | Windows 11 build 26300 | A runs 26H2 (26300.10253), not an Insider build. The CUDA 13.5 guide lists Windows 11 up to 25H2 only (U for 26H2; likely fine) | [3]; local check |
| synthesis line 77 | Project folder "may be in OneDrive" | The project is now in plain local Documents (`C:\Users\hello\Documents\FEA_draft`). Windows' Documents known folder on A points to `OneDrive\Documents`, so Explorer's "Documents" is a different folder | local check |
| synthesis C3 | "Python 3.12" | 3.14.11 recommended (section 3) | [7] |

## 5. Day-1 checklist for machine A (and repeating it on B)

[OK] = needs the owner's approval first; [admin] = elevated PowerShell. Every step has a verify command.

**Phase 0: baseline (read-only, 5 min)**
1. Record the current state.
   ```powershell
   nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,display_active,compute_cap,driver_model.current --format=csv
   Get-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers | Select TdrDelay
   Get-Volume
   ```
   Verify, on A: 2 x A6000, 597.06, GPU 0 display-active, WDDM, TdrDelay 10, C: only.

**Phase 1: backup first**

2. [OK] Update Git with `winget upgrade --id Git.Git -e` (2.55.0 -> 2.56.1), then install gh with `winget install --id GitHub.cli -e`.
   - Verify: `git --version`; `gh --version` (2.108.0).
3. In `C:\Users\hello\Documents\FEA_draft`:
   - run `git init`, `git config core.longpaths true` and `git lfs install`;
   - add `.gitignore` (`.venv/`, `runs/`, `tools/`, `*.frd`, `*.dat`, `.env`);
   - add `.gitattributes` (`* text=auto`, `*.inp text eol=lf`, `*.step filter=lfs diff=lfs merge=lfs -text`);
   - make the first commit.
   - Verify: `git status` is clean; `git lfs env`.
4. [OK] The owner runs `gh auth login` themself. Then create the private remote with `gh repo create <name> --private --source . --push`.
   - Verify: `gh repo view --json visibility` prints PRIVATE; `git log origin/main -1`.

**Phase 2: Python toolchain (no admin)**

5. Install uv: `winget install --id astral-sh.uv -e --version 0.14.0`, then open a new shell.
   - Verify: `uv --version` prints 0.14.0.
6. Install Python: `uv python install 3.14.11`, then `uv python pin 3.14.11`.
   - Verify: `uv python find 3.14` prints a path under uv's Python directory, not WindowsApps.
7. Write `pyproject.toml` (opus-13's list, corrected):
   ```toml
   [project]
   name = "fea-engine"
   requires-python = "==3.14.*"
   dependencies = [
     "numpy==2.5.5", "scipy==1.18.1", "warp-lang==1.20.1",
     "nvmath-python[cu13]==1.1.0", "nvidia-cudss-cu13==1.0.0.35",
     "cupy-cuda13x[ctk]==14.3.0", "cuda-toolkit==13.5.1",
     "mkl==2026.1.0", "pydiso==0.3.1",
     "cadquery-ocp-novtk==8.0.1.1.0", "build123d==0.14.0", "gmsh==5.0.0",
     "h5py==3.16.0", "duckdb==2.0.1", "pyarrow==26.0.1",
     "fastmcp[tasks]==4.2.10", "uvicorn==0.58.0",
     "pywin32==312", "psutil==7.2.2", "nvidia-ml-py==13.620.70",
   ]
   [dependency-groups]
   dev = ["pytest==9.2.0", "pytest-regressions==3.0.0", "pytest-xdist==3.9.0",
          "pytest-timeout==2.5.0", "hypothesis==6.177.1", "ruff==0.17.8",
          "ty==1.5.0", "py-spy==0.4.4", "nvtx==0.2.17", "mcp==2.4.0"]
   [tool.uv]
   required-version = ">=0.14.0,<0.15"
   environments = ["sys_platform == 'win32' and platform_machine == 'AMD64'"]
   exclude-newer = "2026-12-19T00:00:00Z"
   compile-bytecode = true
   ```
   Then run `uv lock` and `uv sync --locked`, and commit `pyproject.toml`, `uv.lock` and `.python-version`.
   - Verify: `uv lock --check` exits 0; `uv pip list | Select-String "cuda-toolkit|warp|cudss"`.
   - Note: `fastmcp[tasks]` pulls in pydocket and a redis client. Whether to keep it is the layer-7 reviewer's call.
8. Install the hook runner: `uv tool install prek==0.6.1`, then `prek install`.
   - Verify: `prek run --all-files` passes on an empty repo.

**Phase 3: GPU smoke tests on the current driver (no admin)**

9. Set these in `tests/conftest.py` and in the engine launcher: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `MKL_THREADING_LAYER=INTEL`, `CUDA_CACHE_MAXSIZE=4294967296`. Then run opus-13's S3-S7 as `pytest -m smoke`, writing `runs/baseline-597.06.json`.
   - Warp: `wp.config.verbose=True`, so the log shows whether kernels build as CUBIN or PTX on the older driver (U).
   - CuPy: expect `13050 86 285`.
   - cuDSS: FP64, then FP32 with refinement, residual < 1e-10.
   - pydiso: on CPU.
   - Verify: all pass on `cuda:1`. If Warp fails to JIT, that is the evidence the driver update is needed.

**Phase 4: driver update [OK][admin]**

10. Install the R620 Production Branch driver (621.24 or a newer R620 PB) for RTX A6000 from nvidia.com: Custom > Clean install, then reboot. Use the same build later on B.
    - Verify: `nvidia-smi` shows 621.xx and CUDA 13.5. Re-run `pytest -m smoke` and diff against the baseline. Open Fusion 360 once.

**Phase 5: solver and mesher binaries (no admin)**

11. Download `ccx-windows-x86_64.zip` from the v2.24-multisolver-0.2 release to `tools\`, then expand it to `tools\ccx-2.24-ms0.2`.
    - Verify: `(Get-FileHash tools\ccx-windows-x86_64.zip).Hash` equals `1BE03CF67FDAA56C4ABF992718F95512B7E9CFB783FCE9BB3717127251BB1750` (18,375,402 bytes) [8].
    - Verify: the cantilever deck with `SOLVER=MUMPS` prints "Job finished".
    - Record the URL, size and SHA256 in `tools.lock.json`.
12. Download the Gmsh 5.0.0 zip the same way and record its hash.
    - Verify: `tools\gmsh-5.0.0-Windows64\gmsh.exe -version` prints 5.0.0.
13. [OK] Install pixi: `winget install --id prefix-dev.pixi -e` (the id is U; `uv tool` cannot install it). Then:
    ```powershell
    cd oracle
    pixi init
    pixi add calculix=2.24 python-mumps=0.0.6
    ```
    Commit `pixi.toml` and `pixi.lock`.
    - Verify: `pixi install --locked`; the same cantilever deck with `SOLVER=SPOOLES` through the conda-forge binary (the executable name is U); its MUMPS and SPOOLES results agree to about 1e-6 (E).

**Phase 6: compilers and profilers (only when the first nvcc build or profiling session arrives) [OK][admin]**

14. Update Build Tools 2022 and add the C++ workload.
    ```powershell
    & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\setup.exe" update --installPath "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools" --quiet
    & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\setup.exe" modify --installPath "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools" --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --quiet
    ```
    - Verify: `vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property catalog_productDisplayVersion` prints 17.14.x.
15. Install the CUDA toolkit subpackages:
    ```powershell
    cuda_13.5.1_windows.exe -s nvcc_13.5 cudart_13.5 cccl_13.5 nvrtc_13.5 cublas_13.5 cusparse_13.5 nsight_systems_13.5 nsight_compute_13.5
    ```
    The installer filename is (U) [3]. Verify: `nvcc --version` (13.5), `nsys --version`, `ncu --version`.
16. [OK] Allow GPU performance counters for all users, or always run ncu elevated.
    - Verify: `ncu` on a Warp kernel reports no ERR_NVGPUCTRPERM.

**Phase 7: optional OS tuning [OK][admin]**

17. Switch the power plan with `powercfg /setactive SCHEME_MIN`; A is now on "AMD Ryzen Balanced". Verify: `powercfg /getactivescheme`.
18. Dev Drive VHDX: only if measured Defender overhead justifies it. Verify: `fsutil devdrv query <letter>:` reports trusted.

**Repeating it on machine B, and keeping the two in lock-step**
- Run Phase 0 on B first: GPU count, RAM, driver, TdrDelay, volumes. B's single A6000 also drives the display, so its TdrDelay decides how long one kernel may run.
- Then run phases 1-5: `git clone`, the same uv version, then `uv sync --locked`, `pixi install --locked`, hash-checked zips, the same driver build, and `pytest -m smoke`. Compare against A's baseline (numbers within tolerance; timings will differ).
- Reproducibility comes from:
  - `uv.lock` (hashes), `.python-version`, `required-version` and `exclude-newer`;
  - `pixi.lock`;
  - `tools.lock.json`;
  - a recorded driver and CUDA version, which smoke test S2 asserts;
  - a `bootstrap.ps1` with pinned `winget --version` installs.
- Per-machine values (compute GPU index, worker counts) go in an untracked `machine.toml`.

**Regression harness shape (a suggestion for the owner to review)**
- Markers: `smoke` (minutes, every commit), `ccx`, `gpu` (serialized per device; never under xdist), `slow` (nightly).
- Golden values (displacement, stress, eigenvalues) come from CalculiX runs on NAFEMS and patch-test decks, stored by `num_regression` with stated rtol and atol, plus the versions they were made with.
- `--timeout` on every test, so a hung solver cannot stall Claude's loop.

## 6. Sources

1. PyPI JSON API, `https://pypi.org/pypi/<name>/json` and `/<name>/<version>/json`, queried 2026-12-19 for every pin: versions, upload dates, wheels, yanked flags, requires_dist, licenses.
2. https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html - 13.5 U1; branches 13.0=R580 ... 13.5=R620; minor-version compatibility >=580; no deprecations; Ampere in cuBLAS 13.5.
3. https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html - MSVC-only host compilers (VS 2019/2022/2026), Windows versions, silent subpackages including nsight, `-cu13` wheel names deprecated.
4. https://www.nvidia.com/en-us/drivers/quadro-branch-history-table/ (via search results; direct fetch 404) and https://www.comss.ru/page.php?id=22946 - R620 U2 621.24 (18-Nov-26), U1 621.14 (04-Nov-26), R595 U10 597.30 (22-Oct-26).
5. https://raw.githubusercontent.com/astral-sh/uv/main/CHANGELOG.md and the GitHub releases API for astral-sh/uv - 0.14.0 (2026-12-17) breaking changes.
6. https://github.com/astral-sh/python-build-standalone/releases/tag/20261215 - 3.12.16, 3.13.18, 3.14.11 Windows MSVC builds.
7. https://devguide.python.org/versions/ - 3.14 and 3.15 bug-fix; 3.13 security (EOL 2029-10); 3.12 security (EOL 2028-10); 3.14 EOL 2030-10.
8. https://github.com/carlomontec/CalculiX-CrunchiX-MultiSolver/releases/tag/v2.24-multisolver-0.2 - assets, digests, SHA256SUMS.txt, Windows solvers.txt, test-suite counts, explicit-dynamics change.
9. `https://api.anaconda.org/package/conda-forge/<name>`, queried 2026-12-19 - win-64 builds for calculix, mumps-seq, python-mumps, gmsh, warp-lang, build123d, ocp, pixi, cuda-nvcc and fenics-dolfinx; none for petsc, petsc4py, slepc and mumps-mpi; no mmg package.
10. https://gmsh.info/, https://gmsh.info/LICENSE.txt, https://gmsh.info/CHANGELOG.txt - 5.0.0 (18 Dec 2026), GPL-2+ with exception, the Windows zip, MSH 4.2.
11. https://learn.microsoft.com/en-us/windows/dev-drive/ - prerequisites, the VHD option, C: excluded, trust, performance mode, toolchains stay on C:.
12. https://docs.nvidia.com/nsight-systems/ReleaseNotes/index.html (2026.6.1) and https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html (2026.4.1).
13. https://raw.githubusercontent.com/ESSS/pytest-regressions/master/CHANGELOG.rst - 3.0.0 (2026-12-15) breaking changes.
14. https://github.com/benfred/py-spy/releases - 3.14 support (0.4.2), 3.15 (0.4.3), free-threaded (0.4.4).
15. GitHub releases API, queried 2026-12-19: git-for-windows (v2.56.1.windows.2, 2026-11-30), cli/cli (v2.108.0), git-lfs (v3.8.1), prefix-dev/pixi (v0.87.0), astral-sh/ty (1.5.0), astral-sh/ruff (0.17.8), j178/prek (v0.6.1), pre-commit (v4.7.0), microsoft/pyright (1.1.414, 2026-09-09), basedpyright (v1.40.2, 2026-10-04), conda-forge/miniforge (26.9.4-2), micromamba (2.10.0).
16. https://learn.microsoft.com/cpp/overview/acquire-msvc - winget id `Microsoft.VisualStudio.BuildTools`.
17. Local read-only checks on machine A, 2026-12-19:
    - GPUs: nvidia-smi (597.06, CUDA 13.2, both WDDM, GPU 0 display); registry TdrDelay=10.
    - Storage and folders: Get-Volume / Get-Disk (C: only, no free extent); the Documents shell folder points to OneDrive.
    - Windows: 26H2 build 26300.10253, not Insider; power plan "AMD Ryzen Balanced"; Defender real-time on.
    - Toolchain: vswhere (Build Tools 2022 17.7.34031, no VC tools); no CUDA toolkit; Git 2.55.0; no gh, uv or Python.
    - Environment: CUDA_CACHE_MAXSIZE=256 MiB and PYTHONDONTWRITEBYTECODE=1 set user-wide.
