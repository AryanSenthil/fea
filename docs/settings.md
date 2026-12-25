# Settings reference

A setting comes from the first of these that gives it: an environment variable (`FEA_...`), the file `machine.toml` in
the project folder, the default. An empty value counts as not given; `0` is a value.

`fea system settings` shows every value in use and where it came from. The engine reads its settings once, when it
starts: restart it after a change.

## Settings of the machine

`machine.toml` belongs to one machine and is not tracked by git. `scripts/setup.ps1` writes it with the compute card.
For example:

```toml
gpu_device = 0
workspace = "D:/fea-workspace"
```

A relative path in `machine.toml` starts at the project folder, one in an environment variable at the folder the program
was started in. Write paths with `/`, or with `\` inside single quotes. Save the file as UTF-8; UTF-16, which `>` and
`Out-File` of Windows PowerShell write, is read as well.

| Key in `machine.toml` | Variable | Default | Meaning |
|---|---|---|---|
| `gpu_device` | `FEA_GPU_DEVICE` | chosen by the engine when not set | The graphics card for solver work, counted from 0 as in `nvidia-smi`; `"none"` computes on the CPU. |
| `gpu_lanes` | `FEA_GPU_LANES` | not set | The cards that each run one job at a time, such as `[0, 1]` (variable: `0,1`), or `"none"`. When set, it chooses the cards of the jobs in place of `gpu_device`. |
| `cpu_threads` | `FEA_CPU_THREADS` | `16` | Threads that one solve may use. |
| `cpu_lanes` | `FEA_CPU_LANES` | not set | CPU jobs that may run at the same time. Not set: worked out from cores and memory. |
| `lane_threads` | `FEA_LANE_THREADS` | not set | Threads of each of those CPU jobs. Not set: `cpu_threads`. |
| `lane_memory_gb` | `FEA_LANE_MEMORY_GB` | not set | Memory limit of one job in GB. Not set, or `0`: no limit. |
| `job_time_limit_s` | `FEA_JOB_TIME_LIMIT_S` | not set | Time limit of one job in seconds, counted from its start. Not set, or `0`: no limit. `fea job limit` changes it for one job. |
| `workspace` | `FEA_WORKSPACE` | `runs/workspace` | The folder with geometry, meshes, studies and results. `fea serve --workspace` goes first. |
| `ccx_multisolver` | `FEA_CCX_EXE` | `tools/ccx-2.24-ms0.2/ccx.exe` | The CalculiX program that runs a study with CalculiX. |
| `oracle_env` | `FEA_ORACLE_ENV` | `oracle/.pixi/envs/default` | The folder of the reference solvers that pixi installs from `oracle/pixi.lock`. |

A `[doctor]` table in `machine.toml` holds what this machine should have. `fea doctor` fails when it does not:

| Key under `[doctor]` | Default | Meaning |
|---|---|---|
| `driver` | not checked | The exact NVIDIA driver version, as text. |
| `gpu_count` | not checked | The number of NVIDIA cards. |

Any other key has no effect; `fea system settings` names it in its notes.

## Variables only

| Variable | Default | Meaning |
|---|---|---|
| `FEA_ENGINE_PORT` | `47815` | The port of the engine. `0` takes a free one. `fea serve --port` goes first. `.mcp.json` reads it too. |
| `FEA_STATE_DIR` | `.fea` in the user profile | The folder with the engine's token and the file that says where the engine runs. Set the same value for the engine and for the commands that talk to it. |
| `FEA_ENGINE_URL` | the running engine | The address a command talks to. `--url` goes first. |
| `FEA_ENGINE_TOKEN` | the running engine's token | The token a command sends. `--token-file` goes first. A secret: do not write it into a file of the project. |
| `FEA_ROOT` | the folder with `pyproject.toml` | The project folder. |
| `FEA_LOG_LEVEL` | `INFO` | How much a job writes to its `worker.log`: `DEBUG`, `INFO`, `WARNING` or `ERROR`. |
| `FEA_DEBUG` | not set | Any value: the command line shows the full trace of an unexpected error. |
| `FEA_EXTRA_COMMAND_MODULES` | not set | Python modules with more commands, separated by commas; for private or test commands. |

## Variables of other programs

The engine sets these for its own processes; a value you give is kept, except that a `CUDA_CACHE_MAXSIZE` below the
engine's is raised.

| Variable | Value of the engine | Meaning |
|---|---|---|
| `CUDA_DEVICE_ORDER` | `PCI_BUS_ID` | Cards count as in `nvidia-smi`. |
| `CUDA_CACHE_MAXSIZE` | `4294967296` | Size in bytes of the cache for compiled GPU programs. |
| `MKL_THREADING_LAYER` | `INTEL` | The thread library of MKL. |
| `WARP_CACHE_PATH` | `.cache/warp` in the project folder | The compiled GPU programs of Warp. |

Leave `CUDA_VISIBLE_DEVICES` unset: it hides or renumbers the cards. Choose the card with `gpu_device`.
