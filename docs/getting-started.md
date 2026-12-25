# Getting started

There is no app window yet. You use the app by talking to Claude, or from the command line. Both talk to the same
engine, a program that runs on this machine only.

In this guide `<project folder>` is the folder that holds `README.md`. Every command is written for a PowerShell window
in that folder: open **Windows PowerShell** from the Start menu and run `cd "<project folder>"` first.

## Once: set the project up

1. Follow "Set up a fresh clone" in [README.md](../README.md). The set-up script there also writes `.mcp.json`, which
   tells Claude where the engine is. If only that file is missing, run:

   ```powershell
   Copy-Item docs\mcp.json.example .mcp.json
   ```

## Every time

2. Start the engine, in a PowerShell window that can stay open:

   ```powershell
   .\scripts\start-engine.ps1
   ```

   After about 5 seconds a line says `engine listening on http://127.0.0.1:47815`. Leave the window open.

3. In the Claude desktop app, open the **Code** tab and start a **new** session: **Local**, folder
   `<project folder>`, **Worktree** off. If Claude asks whether to trust the folder or use the `fea` server, say yes.

4. Type this as a first test:

   > Use the fea tools: ping the engine, then list the materials.

   You should get the engine version and 8 materials. If Claude asks to use a tool, allow it. After that, ask for what
   you want in plain words, with the full path of your STEP file.

## Change something and run again

After a first run, say what should be different. For example:

> Change the force to 800 N in the same direction, run it again, and tell me what changed.

> Run the same study with CalculiX instead of the built-in solver. Do the two agree?

Every run adds a new result and every change adds a new version of the study, so you can always compare or go back.
Write decimals with a point, such as `0.1 MPa`: a decimal comma (`0,1 MPa`) is refused, never guessed at.

To see whether the mesh is fine enough, run the coarse mesh **first**, then the finer one, with nothing else changed
("with 4 mm elements, then with 2 mm" works too):

> Run this study on a quick mesh, then on an accurate mesh, and compare peak stress, deflection and error bands.

The finer result is compared with the coarser one by itself; its error band then says `2-mesh convergence study`.
`fea study mesh-series <study>` does it in one job, coarse to fine. `fea study run <study> --compare-solvers` runs both
solvers and says where they differ. `fea results compare-cards <result> <other>` says what differs between the verdicts of
two runs, and `fea results export-card <result>` prints one as Markdown for a report.

For a part with a thin rib or wall, ask to **measure the walls first** (`fea mesh generate <part> --measure-walls`): without
it the element size follows the average wall, which does not see the rib.

## Pictures and face names

- `fea render animation <result> <field>` plays a field over the steps of a result. Pictures of a field take
  `--colormap` and `--bands` (how many colour steps, or `continuous` for a smooth scale).
- A face name in a STEP file can sit on another face after a design change. `--face-rules` of `fea geometry import`, or
  a `rule` beside a name in the study, says by geometry where the name must be; the part or the study stops when it is not.
- Only STEP files are read, not IGES.
- `--element-colours flat` of `fea render field`, `fea render views` and `fea render animation` gives each element its own
  colour, not smoothed.
- A picture that does not fit in the free memory of the graphics card is refused; the hint says what size fits, or to wait
  for the solve that fills the card.
- `fea results export-series <result>` writes every step for ParaView: open its `steps.pvd`.

## What the verdicts mean

- **Before a run.** YES: it can run. ASK THE OWNER: it can run only if you accept the points listed; that is your
  decision, not Claude's. NO: it cannot run yet, and the answer says why.
- **After a run.** Passed its checks: every check is within its limit. Finished with warnings: read them before you use a
  number. FAILED its checks: do not use the number the failed check names; the card says what still holds.

Most real parts have a sharp inside corner. The stress in it has no final value: it rises with every finer mesh, so the
peak stress fails its check. Deflection and reactions usually hold. Read the stress a short way off, or add a fillet.

An error band such as `stress within about 15 percent` covers the calculation only. No band and no verdict covers wrong
loads, supports or material data: read the list of assumptions for those. A setting that the run did not use
is named in the answer. That list also gives the outside size of the part: compare it with the real one, because the app
cannot tell a file with the wrong unit from a right one.

`Stress against yielding` warns that an elastic study went past the yield strength: the real part gives way there, so run a
nonlinear static study. A temperature without a unit is read as kelvin; the check before a run says so. Where the von Mises
stress is zero in theory, as in a part held on every face and heated, the card says that there is no peak to judge.

A warning that files of the program were changed after it was started means: restart the engine and run the study again.

## Choose the graphics card

The file `machine.toml` in the project folder names the card; the set-up script writes it. When nothing names a card, it
is chosen by the engine. To use another card, change this line (or make the file with it) and restart the engine. Cards
count from 0, as in `nvidia-smi`; `"none"` means no card.

```toml
gpu_device = 0
```

**On a machine with one card** use `gpu_device = 0`. That card also drives the display, so the screen can stall during a
large solve, and Windows resets a card whose work runs too long without a break. The job is then run once more; if the
card is lost again, it ends with an error that says so. The machine check (`doctor`, below) says whether your card drives a display and what the time limit is.

For one start only, run `$env:FEA_GPU_DEVICE = '0'` in the engine window before step 2 instead. `fea system settings`
(below) shows the card as `job_gpus`. Small models are solved on the CPU; the answer names the device of each run.

## Stop the engine

Press **Ctrl+C** in the engine window. If you cannot find the window, run this in another one:

```powershell
.\.venv\Scripts\fea.exe stop
```

`.\scripts\start-engine.ps1 -Stop` does the same.

A study that is still running is cut off and marked `interrupted`. Finished results stay.

## Limit and remove jobs

`--job-time-limit 3600` (seconds) and `--job-memory-limit 64` (GB) on a command that runs as a job stop that job when it
passes the limit. `fea job limit` does it for a job that is there already, and `job_time_limit_s` in `machine.toml` for
every job. When a program that the job started is refused memory and the job can do without it, the job goes on, and its
events say that the limit was reached. A job that fails right after that (within 2 seconds) ends with `out_of_memory`. A later
failure keeps its own error, and so does one that has nothing to do with memory (a wrong input, something not supported, a
missing program, a part that failed its check); the details of the error mention the refusal. `fea job remove` deletes the records and logs of finished jobs for good; studies, meshes and results stay.

## Where results are kept

In `runs\workspace` in the project folder: `geometry` (imported parts), `meshes`, `studies` (loads, supports,
materials), `results` (one folder each, pictures in its `renders` folder), `runs` (one folder for each job, holding its
log `worker.log`; a solver's own working files are temporary and are removed after the run) and `verify` (see below).

## Without Claude

With the engine running: check that it answers, show its settings, check the machine, list every command, explain a
setting; then one command without the engine, and the check of the solvers (its cases, the ten quick ones, the last run
again).

```powershell
.\.venv\Scripts\fea.exe system ping
.\.venv\Scripts\fea.exe system settings
.\.venv\Scripts\fea.exe doctor
.\.venv\Scripts\fea.exe commands
.\.venv\Scripts\fea.exe schema study.update solver.extra
.\.venv\Scripts\fea.exe --local materials list
.\.venv\Scripts\fea.exe verify list
.\.venv\Scripts\fea.exe verify run --tiers "['T0']"
.\.venv\Scripts\fea.exe verify report
```

[commands.md](commands.md) lists every command, and [settings.md](settings.md) every setting.

Add `--help` to a command to see its options. `schema`, a command and a field (`solver`, `add.loads.force`) list what goes
inside that field: name, default and meaning. Where an option takes JSON, write single quotes inside double ones, such as
`"{'by': 'id', 'ids': [3]}"`, or name a file: `"@faces.json"`.

`--local`, right after `fea.exe`, runs that one command in the window itself, without the engine: for a look while the
engine is stopped or busy. It works in the same workspace; a study started this way ends when the window closes.

`verify` runs cases with known answers through the built-in solvers and CalculiX and says which targets were missed. A run
by tier also checks how fast the error of the built-in solvers falls on finer meshes (`--no-manufactured` leaves that out).
Tier T0 is the ten quick cases (minutes, on the graphics card). All 32 on three meshes take about an hour with the
built-in solvers alone (`--backends "['inhouse']"`) and several hours with CalculiX too, most of it for its contact
cases. `--device` chooses the card or the CPU, and `--name <name> --reuse` goes on with an
earlier run of that name. `verify list` gives an estimate for each tier; it was timed on
another workstation, so take it as a guide only. The reports are kept in `verify`.

## If it does not work

| You see | Do this |
|---|---|
| Claude has no `fea` tools, or "unable to connect" | The engine was not running when the session began. Start it, then open a new session. |
| "401" or "a valid engine token is required" | Stop the engine, start it as in step 2, open a new session. |
| "an engine is already running" or "another engine process is already serving the workspace" | Nothing: use that one, or stop it first. |
| "running scripts is disabled on this system" | Run `powershell -ExecutionPolicy Bypass -File scripts\start-engine.ps1`. It allows this one start only. |
| "Not found:" and a path that ends in `fea.exe` | The project is not set up yet: see [README.md](../README.md). |
| "the engine did not start" and another reason | The line below it, `hint:`, names the setting to correct. |
| "commands of this build cannot be loaded" | The packages are incomplete: run `uv sync --locked` in the project folder. |
| Claude lost the tools after you restarted the engine | Open a new session. |

The engine is protected by a token that it makes itself and keeps in the folder `.fea` of your Windows user profile.
Claude looks it up with `fea mcp-headers` each time it connects. You never need to copy it, and it is not in `.mcp.json`.
