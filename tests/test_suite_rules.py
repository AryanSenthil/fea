"""Rules of the suite itself: the short test sets, what may skip, what must import, and the checks before a commit."""

from __future__ import annotations

import ast
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from suite_sets import SETS, SMOKE_BY_PACKAGE, T0_CASES, sets_of

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"


def run_pytest(*args, cwd=ROOT, **env) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", *map(str, args)],
                          cwd=cwd, env={**os.environ, **env}, capture_output=True, text=True, timeout=300)


# ------------------------------------------------------------------------------------------- the short sets
@pytest.mark.parametrize("name, entry", [(name, entry) for name, entries in SETS.items() for entry in entries])
def test_a_listed_test_exists(name, entry):
    file, _, function = entry.partition("::")
    assert (ROOT / file).is_file(), f"{file} is in the set {name} (tests/suite_sets.py) and does not exist"
    if function:
        tree = ast.parse((ROOT / file).read_text(encoding="utf-8"))
        assert function in {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}, (
            f"{entry} is in the set {name} (tests/suite_sets.py) and {file} has no such test")


def test_the_smoke_set_touches_every_package():
    packages = {p.parent.name for p in (ROOT / "src" / "fea").glob("*/__init__.py")}
    assert set(SMOKE_BY_PACKAGE) == packages
    for package, entries in SMOKE_BY_PACKAGE.items():
        assert entries and all(entry.startswith(f"tests/{package}/") for entry in entries), package


def test_a_test_belongs_to_the_set_that_lists_its_file_or_its_name():
    assert sets_of("tests/results/test_store.py::test_export_vtu") == ["smoke"]
    assert sets_of("tests/ccx/test_solve_linear.py::test_x[a::b]") == ["smoke", "t0"]
    assert sets_of("tests/solvers/test_cpu_solvers.py::test_contract_types[1]") == ["smoke"]
    assert sets_of("tests/solvers/test_cpu_solvers.py::test_amg_iteration_growth") == []


def test_the_marker_selects_every_entry_and_nothing_that_needs_the_card():
    """fem/test_rigid.py is listed as a whole and holds one test for the card, which the marker must leave out."""
    file = "tests/fem/test_rigid.py"
    out = run_pytest("--collect-only", "-q", "-m", "t0", file, "tests/solvers/test_cpu_solvers.py")
    assert out.returncode == 0, out.stdout + out.stderr
    assert f"{file}::test_rigid_modes_in_null_space_of_K[" in out.stdout
    assert "fea.fem.gpu.assembly" not in out.stdout and "test_cpu_solvers" not in out.stdout


CARD_SET = ("-m", "smoke_gpu", *SETS["smoke_gpu"])


def test_the_card_set_holds_every_entry_of_its_list():
    out = run_pytest("--collect-only", "-q", *CARD_SET)
    assert out.returncode == 0, out.stdout + out.stderr
    for entry in SETS["smoke_gpu"]:
        assert entry in out.stdout, f"{entry} is not marked gpu, so the set leaves it out"


def test_the_card_set_fails_on_a_machine_without_a_card(tmp_path):
    """A stand-in for NVML that finds no driver: the same tests skip in an ordinary run and fail when the set is asked for."""
    (tmp_path / "pynvml.py").write_text(
        "class NVMLError(Exception):\n    pass\n"
        "class NVMLError_LibraryNotFound(NVMLError):\n    pass\n"
        "class NVMLError_DriverNotLoaded(NVMLError):\n    pass\n"
        "def nvmlInit():\n    raise NVMLError_LibraryNotFound()\n", encoding="ascii")
    entry = "tests/solvers_gpu/test_gpu_double.py::test_plate_deflection_matches_plate_theory"
    asked = run_pytest("-m", "smoke_gpu", entry, PYTHONPATH=str(tmp_path))
    assert asked.returncode == 1 and "1 error" in asked.stdout, asked.stdout + asked.stderr
    assert "the card was not checked" in asked.stdout and "no CUDA device" in asked.stdout
    ordinary = run_pytest(entry, PYTHONPATH=str(tmp_path))
    assert ordinary.returncode == 0 and "1 skipped" in ordinary.stdout, ordinary.stdout + ordinary.stderr


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows shell")
@pytest.mark.parametrize("switch, inside, outside", [
    ("-Smoke", "tests/results/test_store.py", "tests/solvers_gpu/test_gpu_double.py"),
    ("-Card", "tests/solvers_gpu/test_gpu_double.py", "tests/results/test_store.py"),
])
def test_the_test_script_runs_the_set_of_its_switch(switch, inside, outside):
    out = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts" / "test.ps1"),
                          switch, "--collect-only", "-n", "0"], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stdout + out.stderr
    assert inside in out.stdout and outside not in out.stdout


def test_the_t0_cases_are_those_of_the_registry():
    from fea.verify.cases import cases_for_tier

    assert set(T0_CASES) == {case.id for case in cases_for_tier("T0")}


@pytest.mark.parametrize("case", T0_CASES)
def test_a_t0_case_meets_its_targets(case, tmp_path):
    """The benchmark on its coarse mesh with the in-house engine: every target inside its fail band."""
    from fea.verify.harness import run_case

    report = run_case(case, backends=("inhouse",), levels=("coarse",), workdir=tmp_path, integration="standard", threads=4)
    assert report.results
    bad = {r.target: (r.verdict, r.value, r.reference, r.reason) for r in report.results if r.verdict not in ("pass", "warn")}
    assert not bad


# ------------------------------------------------------------------------------------------- what may skip
#: Written into a temporary folder. ``fea`` gets that folder added to its path, so ``fea.broken_*`` are modules of the
#: project that do not import, and no real module is touched.
FAKE_MODULES = {
    "broken_library.py": "import no_such_library\n",
    "broken_name.py": "from fea.core.errors import NoSuchName\n",
    "late_library.py": "def load():\n    import no_such_library\n",
}
HEAD = "import fea\nimport pytest\nfea.__path__.append('FOLDER')\n"
FAKE_TESTS = {
    "test_inside.py": HEAD + """
def skip_when_missing(load):
    try:
        load()
    except ImportError:
        pytest.skip("it is not there")

def test_own_missing():
    pytest.importorskip("fea.no_such_module")

def test_own_missing_with_a_reason():
    pytest.importorskip("fea.no_such_module", reason="comes later")

def test_own_needs_a_missing_library():
    pytest.importorskip("fea.broken_library")

def test_own_caught_by_hand():
    def load():
        from fea import broken_name
    skip_when_missing(load)

def test_own_caught_by_hand_library():
    def load():
        import fea.broken_library
    skip_when_missing(load)

@pytest.fixture
def needs_own():
    pytest.importorskip("fea.no_such_module")

def test_own_in_a_fixture(needs_own):
    pass

def test_other_library():
    pytest.importorskip("no_such_library")

def test_other_library_by_hand():
    def load():
        import no_such_library
    skip_when_missing(load)

def test_other_library_wanted_later():
    from fea import late_library
    skip_when_missing(late_library.load)

def test_other_no_card():
    pytest.skip("no CUDA device")

def test_other_works():
    assert pytest.importorskip("fea.core.errors")
""",
    "test_own_module_level.py": HEAD + 'pytest.importorskip("fea.no_such_module")\n\ndef test_x():\n    pass\n',
    "test_other_module_level.py": HEAD + 'pytest.importorskip("no_such_library")\n\ndef test_x():\n    pass\n',
}


@pytest.mark.parametrize("workers", [(), ("-p", "xdist", "-n", "2")], ids=["one_process", "workers"])
def test_a_skip_for_a_broken_module_of_the_project_is_a_failure(tmp_path, workers):
    modules, tests = tmp_path / "modules", tmp_path / "tests"
    modules.mkdir()
    tests.mkdir()
    for name, text in FAKE_MODULES.items():
        (modules / name).write_text(text, encoding="ascii")
    for name, text in FAKE_TESTS.items():
        (tests / name).write_text(text.replace("'FOLDER'", repr(str(modules))), encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="ascii")
    # the conftest.py of the suite is loaded by name, as a plugin
    out = run_pytest("-c", tmp_path / "pytest.ini", "--rootdir", tmp_path, "-p", "conftest", "-rA", "--color=no",
                     "--continue-on-collection-errors", *workers, tests, cwd=tmp_path, PYTHONPATH=str(TESTS))
    text = out.stdout + out.stderr
    assert out.returncode == 1, text
    # an ERROR line stands for a fixture and for a file that could not be collected
    bad = set(re.findall(r"^(?:FAILED|ERROR) \S*?(\w+)(?:\.py)?(?: - .*)?$", text, flags=re.MULTILINE))
    assert bad == {"test_own_missing", "test_own_missing_with_a_reason", "test_own_needs_a_missing_library",
                   "test_own_caught_by_hand", "test_own_caught_by_hand_library", "test_own_in_a_fixture",
                   "test_own_module_level"}, text
    assert re.search(r"5 failed, 1 passed, 5 skipped, 2 errors", text), text
    assert "skipped because fea.no_such_module did not import, which is a failure" in text
    assert "skipped because fea.broken_library did not import" in text


#: Libraries the engine or its tests load, by the name they are imported with. The tests of a package skip when its
#: library is missing; this list turns a broken install into a failure with the name of the library. Pillow and
#: matplotlib are here because fea.viz writes its pictures and its text with them.
LIBRARIES = (
    "numpy", "scipy.sparse", "pyamg", "skfem",
    "warp", "cupy", "cupyx.scipy.sparse", "nvmath", "pynvml",
    "OCP.BRepAlgoAPI", "gmsh", "pytetwild",
    "h5py", "duckdb", "pyarrow.parquet",
    "vtkmodules.vtkRenderingOpenGL2", "vtkmodules.vtkIOHDF", "vtkmodules.vtkFiltersVerdict", "pyvista", "PIL.Image",
    "matplotlib",
    "fastmcp", "fastmcp_tasks", "fastapi", "starlette", "uvicorn", "pydantic", "cyclopts", "pint", "structlog", "httpx",
    "yaml", "win32job", "psutil",
    "build123d", "jsonschema", "sympy", "meshio", "mcp", "hypothesis",
)


@pytest.mark.parametrize("module", LIBRARIES)
def test_a_library_the_project_uses_can_be_imported(module):
    """Each in its own process: some of them must not be loaded side by side (Gmsh and OCP)."""
    out = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, f"{module} does not import; install again with uv sync --locked\n{out.stderr[-2000:]}"


#: The test folders in which a declared library is imported plainly, so that a missing one fails with its own message. The
#: folders of the solvers and of the explicit and cooling engines still have skips for modules of the project, which conftest.py fails.
PLAIN_IMPORTS = ("commands", "core", "engine", "geometry", "interfaces", "mesh", "results", "studies", "verify", "viz")


def test_no_test_skips_for_a_declared_library():
    files = [f for folder in PLAIN_IMPORTS for f in (TESTS / folder).glob("*.py")]
    assert len(files) > 200
    assert not [f"{f.parent.name}/{f.name}" for f in files if "importorskip(" in f.read_text(encoding="utf-8")]


def test_a_complete_machine_is_asked_for_by_name(tmp_path):
    """--complete stops where the tests of a missing part would skip and the run would look whole."""
    there = tmp_path / "python.exe"
    there.write_bytes(b"")
    (tmp_path / "pynvml.py").write_text("def nvmlInit():\n    pass\ndef nvmlDeviceGetCount():\n    return CARDS\n".replace("CARDS", "1"), encoding="ascii")
    ask = ("--complete", "--collect-only", "-q", "tests/core/test_seams.py")
    whole = {"PYTHONPATH": str(tmp_path), "FEA_CCX_EXE": str(there), "FEA_ORACLE_ENV": str(tmp_path)}
    done = run_pytest(*ask, **whole)
    assert done.returncode == 0, done.stdout + done.stderr
    lacking = run_pytest(*ask, **{**whole, "FEA_CCX_EXE": str(tmp_path / "ccx.exe"), "FEA_ORACLE_ENV": str(tmp_path / "none")})
    assert lacking.returncode == 4 and "lacks CalculiX (setting ccx_multisolver), the reference solvers" in lacking.stderr, lacking.stderr
    (tmp_path / "pynvml.py").write_text("def nvmlInit():\n    pass\ndef nvmlDeviceGetCount():\n    return 0\n", encoding="ascii")
    assert "lacks an NVIDIA card" in run_pytest(*ask, **whole).stderr


# ------------------------------------------------------------------------------------------- checks before a commit
def test_the_checks_before_a_commit_download_nothing():
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    assert [repo["repo"] for repo in config["repos"]] == ["local"]
    hooks = {hook["id"]: hook for hook in config["repos"][0]["hooks"]}
    # these two languages build no environment; "additional_dependencies" would be fetched
    assert {hook["language"] for hook in hooks.values()} <= {"system", "pygrep"}
    assert not any("additional_dependencies" in hook for hook in hooks.values())
    folder = re.compile(hooks["no-user-folder"]["entry"])
    assert folder.search("C:" + r"\Users\ann\part.step") and folder.search("c:" + "/Users/ann")
    assert folder.search("PATH=/c" + "/Users/ann/bin") and not folder.search("/api/Users/ann")
    assert not folder.search(r"<project folder>\part.step") and not folder.search(r"C:\Users\someone\part.step")
    secret = re.compile(hooks["no-private-key"]["entry"])
    assert secret.search("-----BEGIN " + "RSA PRIVATE KEY-----") and secret.search("token = ghp_" + "a1" * 18)
    assert not secret.search("Authorization: Bearer <token>")


def test_the_check_for_large_files_names_the_large_one(tmp_path):
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hook = next(h for h in config["repos"][0]["hooks"] if h["id"] == "no-large-file")
    code = shlex.split(hook["entry"])[2]
    (tmp_path / "small.txt").write_bytes(b"x")
    (tmp_path / "large.bin").write_bytes(bytes(2_100_000))
    for names, said in ((["small.txt"], ""), (["small.txt", "large.bin"], "large.bin")):
        out = subprocess.run([sys.executable, "-c", code, *names], cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert (out.returncode, out.stderr.strip()) == (1 if said else 0, said)


def test_the_user_folder_check_covers_the_lock_of_the_tools():
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hook = next(h for h in config["repos"][0]["hooks"] if h["id"] == "no-user-folder")
    for name in ("tools.lock.json", "README.md", "pyproject.toml"):
        assert re.search(hook["files"], name) and not re.search(hook["entry"], (ROOT / name).read_text(encoding="utf-8")), name


def test_what_the_engine_and_the_setup_write_is_ignored_by_git():
    """The Warp kernels in .cache/ hold paths of the machine that compiled them."""
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {".cache/", ".mcp.json", "machine.toml", "runs/"} <= set(ignored)
