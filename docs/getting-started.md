# Getting started

There is no app window yet. You use the app by talking to Claude, or from the command line. Both talk to the same
engine, a program that runs on this machine only.

## Once: tell Claude where the engine is

1. Open **Windows PowerShell** from the Start menu and run:

   ```powershell
   Copy-Item C:\Users\hello\Documents\FEA_draft\docs\mcp.json.example C:\Users\hello\Documents\FEA_draft\.mcp.json
   ```

## Every time

2. Start the engine, in a PowerShell window that can stay open:

   ```powershell
   C:\Users\hello\Documents\FEA_draft\scripts\start-engine.ps1
   ```

   After about 5 seconds a line says `engine listening on http://127.0.0.1:47815`. Leave the window open.

3. In the Claude desktop app, open the **Code** tab and start a **new** session: **Local**, folder `FEA_draft`,
   **Worktree** off. If Claude asks whether to trust the folder or use the `fea` server, say yes.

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

## What the verdicts mean

- **Before a run.** YES: it can run. ASK THE OWNER: it can run only if you accept the points listed; that is your
  decision, not Claude's. NO: it cannot run yet, and the answer says why.
- **After a run.** Passed its checks: every check is within its limit. Finished with warnings: read them before you use a
  number. FAILED its checks: do not use the number the failed check names; the card says what still holds.

Most real parts have a sharp inside corner. The stress in it has no final value: it rises with every finer mesh, so the
peak stress fails its check. Deflection and reactions usually hold. Read the stress a short way off, or add a fillet.

An error band such as `stress within about 15 percent` covers the calculation only. No band and no verdict covers wrong
loads, supports or material data: read the list of assumptions for those. A setting that the run did not use
is named in the answer.

## Choose the graphics card

The engine uses the card that drives no display. For another one, make a file
`C:\Users\hello\Documents\FEA_draft\machine.toml` with this line, and restart the engine. Cards count from 0, as in
`nvidia-smi`; `"none"` means no card.

```toml
gpu_device = 0
```

For one start only, run `$env:FEA_GPU_DEVICE = '0'` in the engine window before step 2 instead. `fea system settings`
(below) shows the card as `job_gpus`. Small models are solved on the CPU; the answer names the device of each run.

## Stop the engine

Press **Ctrl+C** in the engine window. If you cannot find the window, run this in any PowerShell window:

```powershell
C:\Users\hello\Documents\FEA_draft\scripts\start-engine.ps1 -Stop
```

A study that is still running is cut off and marked `interrupted`. Finished results stay.

## Where results are kept

In `C:\Users\hello\Documents\FEA_draft\runs\workspace`: `geometry` (imported parts), `meshes`, `studies` (loads, supports,
materials), `results` (one folder each, pictures in its `renders` folder), `runs` (one folder for each job, holding its
log `worker.log`; a solver's own working files are temporary and are removed after the run) and `verify` (see below).

## Without Claude

With the engine running: check that it answers, show its settings, list every command, explain a setting; then one
command without the engine, and the check of the solvers (its cases, the ten quick ones, the last run again).

```powershell
C:\Users\hello\Documents\FEA_draft\.venv\Scripts\fea.exe system ping
C:\Users\hello\Documents\FEA_draft\.venv\Scripts\fea.exe system settings
C:\Users\hello\Documents\FEA_draft\.venv\Scripts\fea.exe commands
C:\Users\hello\Documents\FEA_draft\.venv\Scripts\fea.exe schema study.update solver.extra
C:\Users\hello\Documents\FEA_draft\.venv\Scripts\fea.exe --local materials list
C:\Users\hello\Documents\FEA_draft\.venv\Scripts\fea.exe verify list
C:\Users\hello\Documents\FEA_draft\.venv\Scripts\fea.exe verify run --tiers "['T0']"
C:\Users\hello\Documents\FEA_draft\.venv\Scripts\fea.exe verify report
```

Add `--help` to a command to see its options. `schema`, a command and a field (`solver`, `add.loads.force`) list what goes
inside that field: name, default and meaning. Where an option takes JSON, write single quotes inside double ones, such as
`"{'by': 'id', 'ids': [3]}"`, or name a file: `"@faces.json"`.

`--local`, right after `fea.exe`, runs that one command in the window itself, without the engine: for a look while the
engine is stopped or busy. It works in the same workspace; a study started this way ends when the window closes.

`verify` runs cases with known answers through the built-in solvers and CalculiX and says which targets were missed.
Tier T0 is the ten quick cases (minutes, on the graphics card); all 32 take hours. Its reports are kept in `verify`.

## If it does not work

| You see | Do this |
|---|---|
| Claude has no `fea` tools, or "unable to connect" | The engine was not running when the session began. Start it, then open a new session. |
| "401" or "a valid engine token is required" | Stop the engine, start it as in step 2, open a new session. |
| "an engine is already running" or "another engine process is already serving the workspace" | Nothing: use that one, or stop it first. |
| "the engine did not start" and another reason | The line below it, `hint:`, names the setting to correct. |
| Claude lost the tools after you restarted the engine | Open a new session. |

The engine is protected by a token that it makes itself and keeps in the folder `.fea` of your Windows user profile.
Claude looks it up with `fea mcp-headers` each time it connects. You never need to copy it, and it is not in `.mcp.json`.
