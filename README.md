# FEA engine

A finite element engine that runs on one Windows machine and uses its NVIDIA graphics card. It imports STEP files, meshes
them and runs static, modal, buckling, thermal, nonlinear and impact studies, with CalculiX as a second solver to compare
with. You use it through Claude, the command line or a local HTTP API; there is no app window yet.

## What you need

- Windows 11, 64-bit. The machine check warns below 32 GB of memory and 100 GB of free disk space.
- An NVIDIA card with a driver of branch 580 or newer. Without a card, studies run on the CPU;
  step 4 below says how to set that up.
- A project folder on a local drive, not in OneDrive or another synced folder, with a **short path** (at most 110
  characters): Windows and CalculiX refuse the longer file paths that would follow.
- About 5 GB for the packages and the reference solvers, and room for results.

## Set up a fresh clone

`<project folder>` is where you want the project. Run these in **Windows PowerShell**:

1. Get the code:

   ```powershell
   git clone <repository address> "<project folder>"
   cd "<project folder>"
   ```

2. Install uv, which installs Python and the packages. Then open a **new** PowerShell window and `cd` to the folder again.

   ```powershell
   winget install --id astral-sh.uv -e --version 0.14.0
   ```

3. Let the set-up script say what it would do. This changes nothing:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -DryRun
   ```

4. Run it. It downloads Python, the packages and the solvers, so the first run takes a while:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
   ```

   On a machine without an NVIDIA card or driver, add `-GpuDevice none`: everything then runs on the CPU. With several
   cards, `-GpuDevice 1` names the one to compute on; without it the script takes one that drives no display.

It ends with `Ready.`, or with a line that begins with `STOPPED:` and says what to do. It can be run again at any time:
what is there already is kept, and an existing `machine.toml` is never changed.

Next: [docs/getting-started.md](docs/getting-started.md) starts the engine and connects Claude.

### What the script does, to do it by hand

Versions, addresses and hashes are in `tools.lock.json`. Load the folders that uv and pixi use first, in every new window:
`. .\scripts\env.ps1` (Git Bash: `source scripts/env.sh`).

1. **Python 3.14.11**: `uv python install 3.14.11`
2. **The packages** of `uv.lock`, into `.venv`: `uv sync --locked`
3. **pixi 0.87.0**: download the zip named in `tools.lock.json`, compare its hash (see step 5) and put `pixi.exe` into the
   folder `.local\bin` of your user profile.
4. **The reference solvers** of `oracle/pixi.lock` (CalculiX with SPOOLES, MUMPS, CHOLMOD):
   `pixi install --locked --manifest-path oracle\pixi.toml`
5. **CalculiX MultiSolver**: download the zip named under `ccx_multisolver` in `tools.lock.json`. Unpack it only if
   `(Get-FileHash <file>).Hash` is the `sha256` recorded there. `ccx.exe` belongs in `tools\ccx-2.24-ms0.2`.
6. **machine.toml** in the project folder, with the compute card as `nvidia-smi` counts it. With one card:

   ```toml
   gpu_device = 0
   ```

7. **.mcp.json**, which tells Claude Code where the engine is: `Copy-Item docs\mcp.json.example .mcp.json`
8. **The machine check**: `.\.venv\Scripts\fea.exe --local doctor`. Read its status: each line that fails says what to do.

## Documents

- [docs/getting-started.md](docs/getting-started.md): start the engine, run a study with Claude, read the verdicts
- [docs/commands.md](docs/commands.md): every command, HTTP request and MCP tool
- [docs/settings.md](docs/settings.md): every key of `machine.toml` and every `FEA_` variable
- [docs/third-party.md](docs/third-party.md): the programs and packages of others, with their licences
- `.\.venv\Scripts\python.exe -m fea.studies.inputs` prints which solver takes which study input, and why not
- `research/synthesis/build-status.md`: what is built and how it was checked

## Working on the code

| Folder | Holds |
|---|---|
| `src/fea` | the engine: `core`, `geometry`, `mesh`, `fem`, `solvers`, `studies`, `results`, `viz`, `engine`, `interfaces`, `commands` |
| `tests` | the tests, in the same folders |
| `verify` | the reference values of the benchmark cases, and reports |
| `oracle` | the reference solvers for comparison (pixi) |
| `scripts` | set-up, start of the engine, the tests (`test.ps1`), one tier of the benchmark cases unattended (`verify-tier.ps1 T0`), and the script that writes `docs/commands.md` |
| `research` | the plans and studies behind the design |

`scripts\test.ps1` runs the tests; its exit code is 0 when all passed:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\test.ps1 -Smoke         # every package once, without the card: under a minute
powershell -ExecutionPolicy Bypass -File scripts\test.ps1 -Card          # new machine: the card starts, one solve on it per engine
powershell -ExecutionPolicy Bypass -File scripts\test.ps1 -T0            # the checks for every commit, without the card
powershell -ExecutionPolicy Bypass -File scripts\test.ps1 tests\mesh     # one folder
powershell -ExecutionPolicy Bypass -File scripts\test.ps1                # the whole suite: several minutes, uses the card
powershell -ExecutionPolicy Bypass -File scripts\test.ps1 -Complete      # the same; stops if the card or a solver is missing
```

The style check, and the checks before each commit and push (`.pre-commit-config.yaml`). The second line needs prek or
pre-commit, which do not come with the project:

```powershell
.\.venv\Scripts\python.exe -m ruff check src tests scripts --no-cache
prek install --hook-type pre-commit --hook-type pre-push
```

After a change to a command, run `.\.venv\Scripts\python.exe scripts\write_reference.py`; a test fails while
`docs/commands.md` differs from the program. A new setting needs a line in `docs/settings.md`; a test checks that too.
After a change to a lock file, run `scripts\write_notices.py` in the same way. After an upgrade of Gmsh or fTetWild, run
`tests\mesh\write_golden_meshes.py`, which says how.
