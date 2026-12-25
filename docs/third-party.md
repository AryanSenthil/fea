# Programs and packages of others

<!-- Written by scripts/write_notices.py from the lock files and the installed packages. Do not edit: run the script. -->

What this project installs beside its own code, with the licence that each one states about itself. This is a list, not
legal advice: the licence texts come with the packages and apply. None of these packages is in the repository. Passing
on a build that holds them would bring further duties, most of all for those under GPL and AGPL terms and those of NVIDIA
and Intel.

Two sources that restrict use, and not only passing on, are left out by the project's plan: FluidX3D (non-commercial)
and the data of MatWeb.

## Programs fetched by themselves

From `tools.lock.json`. Their licences are in their own projects.

| Name | Version | From |
| --- | --- | --- |
| `pixi` | 0.87.0 | https://github.com/prefix-dev/pixi/releases/download/v0.87.0/pixi-x86_64-pc-windows-msvc.zip |
| `ccx_multisolver` | v2.24-multisolver-0.2 | https://github.com/carlomontec/CalculiX-CrunchiX-MultiSolver/releases/download/v2.24-multisolver-0.2/ccx-windows-x86_64.zip |
| `uv` | 0.14.0 | winget astral-sh.uv |
| `python` | 3.14.11 | uv python install |

## Python packages

From `uv.lock`.

| Name | Version | Licence | For |
| --- | --- | --- | --- |
| `aiofile` | 3.14.0 | Apache-2.0 | the engine |
| `annotated-doc` | 0.0.7 | MIT | the engine |
| `annotated-types` | 0.8.0 | MIT | the engine |
| `anyio` | 4.16.0 | MIT | the engine |
| `anytree` | 2.13.0 | Apache-2.0 | tests and development |
| `asttokens` | 3.0.2 | Apache 2.0 | tests and development |
| `attrs` | 26.1.0 | MIT | the engine |
| `bd-materials` | 0.2.6 | Apache-2.0 | tests and development |
| `beartype` | 0.23.1 | MIT | the engine |
| `build123d` | 0.14.0 | Apache-2.0 | tests and development |
| `burner-redis` | 0.1.7 | MIT | the engine |
| `cachetools` | 8.0.5 | MIT | the engine |
| `cadquery-ocp-novtk` | 8.0.1.1.0 | Apache-2.0 | the engine |
| `cadquery-ocp-proxy` | 8.0.1.1.0 | Apache-2.0 | the engine |
| `caio` | 1.0.0 | Apache-2.0 | the engine |
| `certifi` | 2026.11.20 | MPL-2.0 | the engine |
| `cffi` | 2.1.1 | MIT-0 | the engine |
| `charset-normalizer` | 3.5.3 | MIT | the engine |
| `click` | 8.5.1 | BSD-3-Clause | the engine |
| `cloudpickle` | 3.1.3 | BSD-3-Clause | the engine |
| `colorama` | 0.4.6 | BSD License | the engine |
| `contourpy` | 1.4.0 | BSD-3-Clause | the engine |
| `cronsim` | 2.9 | BSD License | the engine |
| `cryptography` | 51.0.1 | Apache-2.0 OR BSD-3-Clause | the engine |
| `cuda-bindings` | 13.5.1 | Apache-2.0 | the engine |
| `cuda-core` | 1.3.1 | Apache-2.0 | the engine |
| `cuda-pathfinder` | 1.10.1 | Apache-2.0 | the engine |
| `cuda-toolkit` | 13.5.1 | not stated in the package's data | the engine |
| `cupy-cuda13x` | 14.3.0 | MIT | the engine |
| `cutensor-cu13` | 2.9.0 | NVIDIA Proprietary Software | the engine |
| `cycler` | 0.12.1 | BSD License | the engine |
| `cyclopts` | 5.8.1 | Apache-2.0 | the engine |
| `dataclasses-json` | 0.6.7 | MIT | tests and development |
| `deprecated` | 3.0.1 | MIT | tests and development |
| `dnspython` | 2.9.2 | ISC | the engine |
| `docstring-parser` | 0.18.0 | MIT | the engine |
| `duckdb` | 2.0.1 | MIT License | the engine |
| `email-validator` | 2.4.0 | Unlicense | the engine |
| `exceptiongroup` | 1.3.2 | MIT License | the engine |
| `execnet` | 2.1.2 | MIT | tests and development |
| `executing` | 2.3.0 | MIT | tests and development |
| `ezdxf` | 1.4.5 | MIT License | tests and development |
| `fastapi` | 0.168.3 | MIT | the engine |
| `fastmcp` | 4.2.10 | Apache-2.0 | the engine |
| `fastmcp-slim` | 4.2.10 | Apache-2.0 | the engine |
| `fastmcp-tasks` | 4.2.10 | Apache-2.0 | the engine |
| `flexcache` | 0.3 | BSD | the engine |
| `flexparser` | 0.4 | BSD-3-Clause | the engine |
| `fonttools` | 4.69.1 | MIT | the engine |
| `gmsh` | 5.0.0 | AGPLv3+ | the engine |
| `greenlet` | 3.5.6 | MIT AND PSF-2.0 | tests and development |
| `griffelib` | 2.4.1 | ISC | the engine |
| `h11` | 0.16.0 | MIT | the engine |
| `h5py` | 3.16.0 | BSD-3-Clause | the engine |
| `httpcore` | 1.0.9 | BSD-3-Clause | the engine |
| `httpcore2` | 2.18.1 | BSD-3-Clause | the engine |
| `httpx` | 0.29.0 | BSD-3-Clause | the engine |
| `httpx2` | 2.18.1 | BSD-3-Clause | the engine |
| `hypothesis` | 6.177.1 | MPL-2.0 | tests and development |
| `idna` | 3.22 | BSD-3-Clause | the engine |
| `iniconfig` | 2.3.1 | MIT | tests and development |
| `intel-cmplr-lib-ur` | 2026.3.0 | not installed when this list was written | comparison, not installed by default |
| `intel-openmp` | 2026.3.0 | not installed when this list was written | comparison, not installed by default |
| `ipython` | 9.19.1 | BSD-3-Clause | tests and development |
| `ipython-pygments-lexers` | 1.2.0 | BSD-3-Clause | tests and development |
| `jedi` | 0.20.2 | MIT | tests and development |
| `joserfc` | 1.8.0 | BSD-3-Clause | the engine |
| `jsonref` | 1.1.0 | MIT | the engine |
| `jsonschema` | 4.26.0 | MIT | the engine |
| `jsonschema-path` | 0.5.0 | Apache-2.0 | the engine |
| `jsonschema-specifications` | 2025.9.1 | MIT | the engine |
| `kiwisolver` | 1.5.1 | BSD License | the engine |
| `lib3mf` | 2.5.0 | BSD License | tests and development |
| `markdown-it-py` | 4.4.0 | MIT License | the engine |
| `marshmallow` | 3.26.2 | MIT License | tests and development |
| `matplotlib` | 3.11.2 | Python Software Foundation License | the engine |
| `matplotlib-inline` | 0.2.2 | BSD-3-Clause | tests and development |
| `mcp` | 2.4.0 | MIT | the engine |
| `mcp-types` | 2.4.0 | MIT | the engine |
| `mdurl` | 0.1.2 | MIT License | the engine |
| `meshio` | 5.3.5 | MIT License | tests and development |
| `mkl` | 2026.1.0 | not installed when this list was written | comparison, not installed by default |
| `mpmath` | 1.3.0 | BSD | tests and development |
| `mypy-extensions` | 1.2.0 | MIT | tests and development |
| `numpy` | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | the engine |
| `nvidia-cublas` | 13.11.0.59 | LicenseRef-NVIDIA-Proprietary | the engine |
| `nvidia-cuda-cccl` | 13.3.5.0.6 | LicenseRef-NVIDIA-Proprietary | the engine |
| `nvidia-cuda-nvrtc` | 13.5.79 | LicenseRef-NVIDIA-Proprietary | the engine |
| `nvidia-cuda-runtime` | 13.5.76 | LicenseRef-NVIDIA-Proprietary | the engine |
| `nvidia-cudss-cu13` | 1.0.0.35 | LicenseRef-Nvidia-cuDSS-License | the engine |
| `nvidia-cufft` | 12.5.0.65 | LicenseRef-NVIDIA-Proprietary | the engine |
| `nvidia-curand` | 10.4.5.76 | LicenseRef-NVIDIA-Proprietary | the engine |
| `nvidia-cusolver` | 12.4.2.4 | LicenseRef-NVIDIA-Proprietary | the engine |
| `nvidia-cusparse` | 12.9.8.2 | LicenseRef-NVIDIA-Proprietary | the engine |
| `nvidia-ml-py` | 13.620.70 | BSD | the engine |
| `nvidia-nvfatbin` | 13.5.76 | LicenseRef-NVIDIA-Proprietary | the engine |
| `nvidia-nvjitlink` | 13.5.79 | LicenseRef-NVIDIA-Proprietary | the engine |
| `nvidia-nvvm` | 13.5.79 | LicenseRef-NVIDIA-Proprietary | the engine |
| `nvmath-python` | 1.1.0 | Apache-2.0 | the engine |
| `nvtx` | 0.2.17 | Apache-2.0 WITH LLVM-exception | tests and development |
| `ocp-gordon` | 0.3.1 | Apache-2.0 | tests and development |
| `ocpsvg` | 0.7.0 | not stated in the package's data | tests and development |
| `onemkl-license` | 2026.1.0 | not installed when this list was written | comparison, not installed by default |
| `openapi-pydantic` | 0.6.0 | MIT | the engine |
| `opentelemetry-api` | 1.46.2 | Apache-2.0 | the engine |
| `packaging` | 26.4 | Apache-2.0 OR BSD-2-Clause | the engine |
| `parso` | 0.8.8 | MIT | tests and development |
| `pathable` | 0.6.0 | Apache-2.0 | the engine |
| `pillow` | 13.0.0 | MIT-CMU | the engine |
| `pint` | 0.26.2 | BSD-3-Clause | the engine |
| `platformdirs` | 4.16.0 | MIT | the engine |
| `playwright` | 1.66.1 | Apache-2.0 | tests and development |
| `pluggy` | 1.7.0 | MIT | tests and development |
| `pooch` | 1.9.0 | BSD-3-Clause | the engine |
| `prometheus-client` | 0.27.0 | Apache-2.0 AND BSD-2-Clause | the engine |
| `prompt-toolkit` | 3.0.53 | BSD License | tests and development |
| `psutil` | 7.2.2 | BSD-3-Clause | the engine |
| `pure-eval` | 0.2.4 | MIT | tests and development |
| `py-key-value-aio` | 0.5.0 | Apache-2.0 | the engine |
| `py-spy` | 0.4.4 | MIT | tests and development |
| `pyamg` | 5.4.1 | MIT License | the engine |
| `pyarrow` | 26.0.1 | Apache-2.0 | the engine |
| `pycparser` | 3.12 | BSD-3-Clause | the engine |
| `pydantic` | 2.14.4 | MIT | the engine |
| `pydantic-core` | 2.50.5 | MIT | the engine |
| `pydantic-settings` | 2.16.4 | MIT | the engine |
| `pydiso` | 0.3.1 | not installed when this list was written | comparison, not installed by default |
| `pydocket` | 0.36.3 | MIT | the engine |
| `pygltflib` | 1.16.5 | MIT License | tests and development |
| `pygments` | 2.21.0 | BSD-2-Clause | the engine |
| `pyjwt` | 2.15.1 | MIT | the engine |
| `pyparsing` | 3.3.4 | MIT | the engine |
| `pyperclip` | 1.11.0 | BSD | the engine |
| `pytest` | 9.2.0 | MIT | tests and development |
| `pytest-datadir` | 1.9.0 | MIT | tests and development |
| `pytest-regressions` | 3.0.0 | MIT | tests and development |
| `pytest-timeout` | 2.5.0 | MIT | tests and development |
| `pytest-xdist` | 3.9.0 | MIT | tests and development |
| `pytetwild` | 0.4.2 | Mozilla Public License 2.0 (MPL 2.0) | the engine |
| `python-dateutil` | 4.0.0 | BSD-3-Clause | the engine |
| `python-dotenv` | 1.2.4 | BSD-3-Clause | the engine |
| `python-json-logger` | 4.2.0 | BSD-2-Clause | the engine |
| `python-multipart` | 0.0.37 | Apache-2.0 | the engine |
| `pyvista` | 0.49.3 | MIT | the engine |
| `pyvista-validation` | 0.2.2 | MIT | the engine |
| `pywin32` | 312 | PSF | the engine |
| `pyyaml` | 6.0.5 | MIT | the engine |
| `redis` | 8.2.1 | MIT | the engine |
| `referencing` | 0.37.0 | MIT | the engine |
| `requests` | 2.34.2 | Apache-2.0 | the engine |
| `rich` | 15.0.0 | MIT | the engine |
| `rich-rst` | 2.2.0 | MIT | the engine |
| `rpds-py` | 2026.9.1 | MIT | the engine |
| `ruff` | 0.17.8 | MIT | tests and development |
| `scikit-fem` | 12.0.2 | BSD License | the engine |
| `scipy` | 1.18.1 | BSD License | the engine |
| `scooby` | 0.12.1 | MIT | the engine |
| `shellingham` | 1.5.4 | ISC License | the engine |
| `sortedcontainers` | 2.4.0 | Apache 2.0 | tests and development |
| `sse-starlette` | 4.0.1 | BSD-3-Clause | the engine |
| `stack-data` | 0.6.3 | MIT | tests and development |
| `starlette` | 1.11.1 | BSD-3-Clause | the engine |
| `structlog` | 26.1.0 | MIT OR Apache-2.0 | the engine |
| `svgelements` | 1.9.6 | MIT | tests and development |
| `svgpathtools` | 1.8.0 | MIT | tests and development |
| `svgwrite` | 1.4.3 | MIT License | tests and development |
| `sympy` | 1.14.0 | BSD | tests and development |
| `tbb` | 2023.3.0 | not installed when this list was written | comparison, not installed by default |
| `tcmlib` | 1.7.0 | not installed when this list was written | comparison, not installed by default |
| `threejs-materials` | 1.2.5 | Apache-2.0 | tests and development |
| `traitlets` | 5.16.1 | BSD License | tests and development |
| `trianglesolver` | 1.2 | MIT | tests and development |
| `truststore` | 0.10.5 | MIT | the engine |
| `ty` | 1.5.0 | MIT License | tests and development |
| `typer` | 0.29.5 | MIT | the engine |
| `typing-extensions` | 4.16.0 | PSF-2.0 | the engine |
| `typing-inspect` | 0.9.0 | MIT | tests and development |
| `typing-inspection` | 0.4.5 | MIT | the engine |
| `tzdata` | 2026.6 | Apache-2.0 | the engine |
| `umf` | 1.3.0 | not installed when this list was written | comparison, not installed by default |
| `uncalled-for` | 0.7.0 | MIT | the engine |
| `urllib3` | 2.8.1 | MIT | the engine |
| `uvicorn` | 0.58.0 | BSD-3-Clause | the engine |
| `vtk` | 9.7.2 | BSD | the engine |
| `warp-lang` | 1.20.1 | Apache-2.0 | the engine |
| `watchfiles` | 1.3.0 | MIT | the engine |
| `wcwidth` | 0.9.6 | MIT License | tests and development |
| `webcolors` | 24.8.0 | BSD-3-Clause | tests and development |
| `websockets` | 17.4 | BSD-3-Clause | the engine |
| `wrapt` | 2.5.2 | BSD-2-Clause | tests and development |

## Reference solvers

The conda packages of `oracle/pixi.lock`, in an environment of their own.

| Name | Version | Licence |
| --- | --- | --- |
| `_openmp_mutex` | 4.5 | BSD-3-Clause |
| `arpack` | 3.9.1 | BSD-3-Clause |
| `bzip2` | 1.0.8 | bzip2-1.0.6 |
| `ca-certificates` | 2026.11.20 | ISC |
| `calculix` | 2.24 | GPL-2.0-or-later |
| `gmp` | 6.3.0 | GPL-2.0-or-later OR LGPL-3.0-or-later |
| `icu` | 79.1 | MIT |
| `libamd` | 3.3.3 | BSD-3-Clause |
| `libblas` | 3.11.0 | BSD-3-Clause |
| `libbtf` | 2.3.2 | LGPL-2.1-or-later |
| `libcamd` | 3.3.3 | BSD-3-Clause |
| `libcblas` | 3.11.0 | BSD-3-Clause |
| `libccolamd` | 3.3.4 | BSD-3-Clause |
| `libcholmod` | 5.3.1 | LGPL-2.1-or-later AND GPL-2.0-or-later AND Apache-2.0 |
| `libcolamd` | 3.3.4 | BSD-3-Clause |
| `libcxsparse` | 4.4.1 | LGPL-2.1-or-later |
| `libexpat` | 2.11.0 | MIT |
| `libffi` | 3.7.0 | MIT |
| `libgcc` | 16.2.0 | GPL-3.0-only WITH GCC-exception-3.1 |
| `libgfortran` | 16.2.0 | GPL-3.0-only WITH GCC-exception-3.1 |
| `libgfortran5` | 16.2.0 | GPL-3.0-only WITH GCC-exception-3.1 |
| `libgomp` | 16.2.0 | GPL-3.0-only WITH GCC-exception-3.1 |
| `libhwloc` | 2.15.0 | BSD-3-Clause |
| `libiconv` | 1.18 | LGPL-2.1-only |
| `libklu` | 2.3.5 | LGPL-2.1-or-later |
| `liblapack` | 3.11.0 | BSD-3-Clause |
| `libldl` | 3.3.2 | LGPL-2.1-or-later |
| `liblzma` | 5.8.5 | 0BSD |
| `libmpdec` | 4.0.0 | BSD-2-Clause |
| `libparu` | 1.0.0 | GPL-3.0-or-later |
| `libpython` | 3.14.11 | Python-2.0 |
| `librbio` | 4.3.4 | GPL-2.0-or-later |
| `libspex` | 3.2.3 | LGPL-2.0-or-later |
| `libspqr` | 4.3.4 | GPL-2.0-or-later |
| `libsqlite` | 3.55.0 | blessing |
| `libstdcxx` | 16.2.0 | GPL-3.0-only WITH GCC-exception-3.1 |
| `libsuitesparseconfig` | 7.10.1 | BSD-3-Clause |
| `libumfpack` | 6.3.5 | GPL-2.0-or-later |
| `libwinpthread` | 12.0.0.r688.g6b2176247.1 | MIT |
| `libxml2` | 2.15.4 | MIT |
| `libxml2-16` | 2.15.4 | MIT |
| `libzlib` | 1.3.2 | Zlib |
| `llvm-openmp` | 23.1.7 | Apache-2.0 WITH LLVM-exception |
| `metis` | 5.1.0 | Apache-2.0 |
| `mkl` | 2026.2.1 | LicenseRef-IntelSimplifiedSoftwareOct2022 |
| `mpfr` | 4.2.2 | LGPL-3.0-only |
| `mumps-seq` | 5.8.2 | CECILL-C |
| `numpy` | 2.5.5 | BSD-3-Clause |
| `openssl` | 3.6.5 | Apache-2.0 |
| `packaging` | 26.4 | Apache-2.0 |
| `python` | 3.14.11 | Python-2.0 |
| `python-mumps` | 0.0.6 | BSD-2-Clause |
| `python_abi` | 3.14 | BSD-3-Clause |
| `scikit-sparse` | 0.5.1 | BSD-2-Clause |
| `scipy` | 1.18.1 | BSD-3-Clause |
| `suitesparse` | 7.10.1 | LGPL-2.1-or-later AND BSD-3-Clause AND GPL-2.0-or-later AND Apache-2.0 |
| `tbb` | 2023.2.0 | Apache-2.0 |
| `tcm` | 1.6.0 | Apache-2.0 WITH LLVM-exception |
| `tk` | 8.6.13 | TCL |
| `tzdata` | 2026e | LicenseRef-Public-Domain |
| `ucrt` | 10.0.28000.0 | LicenseRef-MicrosoftWindowsSDK10 |
| `vc` | 14.5 | BSD-3-Clause |
| `vc14_runtime` | 14.52.37029 | LicenseRef-MicrosoftVisualCpp2015-2022Runtime |
| `vcomp14` | 14.52.37029 | LicenseRef-MicrosoftVisualCpp2015-2022Runtime |
| `zstd` | 1.6.0 | BSD-3-Clause |
