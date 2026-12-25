"""The set-up script in a copy of the project's lock files: nothing is installed or downloaded.

uv, pixi and nvidia-smi are small stand-ins that answer the questions a dry run asks. Most tests use ``-DryRun``. The
tests of the last step run the script for real, with stand-ins that do nothing and a machine.toml that names other
places for the solvers, so that no step has anything to fetch.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SETUP = ROOT / "scripts" / "setup.ps1"
COPIED = ("pyproject.toml", "uv.lock", "tools.lock.json", ".python-version", "oracle/pixi.toml", "oracle/pixi.lock",
          "docs/mcp.json.example", "scripts/env.ps1", "scripts/setup.ps1")
LOCK = json.loads((ROOT / "tools.lock.json").read_text(encoding="utf-8"))

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="a Windows shell")


class Clone:
    def __init__(self, folder: Path):
        self.root, self.profile = folder / "p", folder / "u"
        for name in COPIED:
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, self.root / name)
        self.bin = self.profile / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links"  # where env.ps1 looks first
        self.bin.mkdir(parents=True)
        self.tool("uv", f"uv {LOCK['uv']['version']}")
        self.tool("pixi", f"pixi {LOCK['pixi']['version']}")
        self.tool("nvidia-smi", "0, Enabled, Yes, Card A")

    def tool(self, name: str, *lines: str) -> None:
        (self.bin / f"{name}.cmd").write_text("@echo off\r\n" + "".join(f"echo {line}\r\n" for line in lines), encoding="ascii")

    def files(self) -> dict[str, bytes]:
        """Every file but the start-up notes PowerShell itself keeps in a user profile."""
        own = self.profile / "AppData" / "Local" / "Microsoft" / "Windows"
        return {str(f): f.read_bytes() for base in (self.root, self.profile) for f in base.rglob("*")
                if f.is_file() and not f.is_relative_to(own)}

    def dry_run(self, *args: str) -> tuple[int, str]:
        """Exit code and output; checks that no file was made, changed or removed."""
        before = self.files()
        done = self.run("-DryRun", *args)
        assert self.files() == before, "a dry run changed a file"
        return done

    def run(self, *args: str) -> tuple[int, str]:
        system = Path(os.environ["SYSTEMROOT"]) / "System32"
        shell = system / "WindowsPowerShell" / "v1.0"
        env = {**os.environ, "USERPROFILE": str(self.profile), "LOCALAPPDATA": str(self.profile / "AppData" / "Local"),
               "PATH": f"{shell};{system}" if (self.bin / "nvidia-smi.cmd").exists() else str(shell)}
        done = subprocess.run([str(shell / "powershell.exe"), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                               str(self.root / "scripts" / "setup.ps1"), *args],
                              cwd=self.root, env=env, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
        assert done.stderr == "", done.stderr
        return done.returncode, done.stdout


@pytest.fixture
def clone(tmp_path) -> Clone:
    return Clone(tmp_path)


def test_the_script_parses():
    command = ("$e = $null; $t = $null; [void][Management.Automation.Language.Parser]::ParseFile($env:SETUP_FILE, [ref]$t, [ref]$e); "
               "$e | ForEach-Object { $_.Message }; exit $e.Count")
    done = subprocess.run(["powershell.exe", "-NoProfile", "-Command", command], env={**os.environ, "SETUP_FILE": str(SETUP)},
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.strip() == "", done.stdout


def test_a_dry_run_shows_every_step_with_the_versions_and_hashes_of_the_lock_files(clone):
    (clone.bin / "pixi.cmd").unlink()
    code, out = clone.dry_run()
    assert code == 0, out
    assert f"python install {LOCK['python']['version']}" in out and "sync --locked" in out and "install --locked --manifest-path" in out
    for name in ("pixi", "ccx_multisolver"):
        assert f"would download: {LOCK[name]['url']}" in out and f"would check its SHA-256: {LOCK[name]['sha256']}" in out
    assert "    gpu_device = 0\n" in out and "also drives a display" in out
    assert "would copy: docs\\mcp.json.example" in out and "nothing is missing" in out


@pytest.mark.parametrize("cards, args, wanted, absent", [
    (["0, Enabled, Yes, Card A", "1, Disabled, No, Card B"], [], "    gpu_device = 1\n", "gpu_lanes"),
    # a monitor that is off, or a remote desktop: connected, not active
    (["0, Disabled, Yes, Card A", "1, Disabled, No, Card B"], [], "    gpu_device = 1\n", "gpu_lanes"),
    (["0, Disabled, No, Card A", "1, Disabled, Yes, Card B"], [], "    gpu_device = 0\n", "gpu_lanes"),
    # nothing tells the two apart: card 1, as the engine chooses
    (["0, Disabled, No, Card A", "1, Disabled, No, Card B"], [], "    gpu_device = 1\n", "also drives"),
    (["0, Disabled, No, Card A", "1, Enabled, Yes, Card B", "2, Disabled, No, Card C"], [], "    gpu_lanes = [0, 2]", "also drives"),
    (["0, Enabled, Yes, Card A", "1, Disabled, No, Card B"], ["-GpuDevice", "0"], "    gpu_device = 0\n", "gpu_lanes"),
    (["0, Enabled, Yes, Card A"], ["-GpuDevice", "none"], '    gpu_device = "none"\n', "Card A"),
])
def test_the_compute_card_is_one_that_drives_no_display_or_the_one_asked_for(clone, cards, args, wanted, absent):
    clone.tool("nvidia-smi", *cards)
    code, out = clone.dry_run(*args)
    assert code == 0 and wanted in out and absent not in out, out


def test_a_driver_that_does_not_know_display_attached_is_asked_the_older_way(clone):
    (clone.bin / "nvidia-smi.cmd").write_text(
        "@echo off\r\necho %* | findstr display_attached >nul && (echo Field is not valid & exit /b 2)\r\n"
        "echo 0, Disabled, Enabled, Card A\r\necho 1, Disabled, Disabled, Card B\r\nexit /b 0\r\n", encoding="ascii")
    code, out = clone.dry_run()
    assert code == 0 and "    gpu_device = 1\n" in out and "card 0: Card A, drives a display" in out, out


@pytest.mark.parametrize("device", ["7", "two", "-1"])
def test_a_card_that_does_not_exist_is_refused(clone, device):
    code, out = clone.dry_run(f"-GpuDevice:{device}")
    assert code == 1 and "STOPPED:" in out and "would write" not in out, out


def test_an_archive_with_another_hash_stops_the_set_up(clone):
    archive = clone.root / "tools" / LOCK["ccx_multisolver"]["url"].rsplit("/", 1)[1]
    archive.parent.mkdir()
    archive.write_bytes(b"not the archive")
    code, out = clone.dry_run()
    assert code == 1 and "STOPPED:" in out and "does not have the SHA-256" in out and "would unpack" not in out, out
    assert "machine.toml" not in out  # nothing after it


def test_missing_tools_are_named_with_what_to_do(clone):
    (clone.bin / "uv.cmd").unlink()
    (clone.bin / "nvidia-smi.cmd").unlink()
    code, out = clone.dry_run()
    assert code == 1 and "2 thing(s) missing" in out, out
    assert "MISSING: uv was not found" in out and f"winget install --id astral-sh.uv -e --version {LOCK['uv']['version']}" in out
    assert "MISSING: nvidia-smi was not found" in out


def test_existing_files_of_the_machine_are_kept_and_followed(clone):
    (clone.root / "machine.toml").write_text('oracle_env = "D:/oracle"\nccx_multisolver = "D:/ccx.exe"\n', encoding="utf-8")
    (clone.root / ".mcp.json").write_text("{}", encoding="utf-8")
    code, out = clone.dry_run("-GpuDevice", "0")
    assert code == 0 and out.count("kept as it is") == 2 and "was not written" in out, out
    assert "would write" not in out and "would copy" not in out and "would download" not in out and "--manifest-path" not in out


def test_an_incomplete_clone_and_a_long_path_stop_the_set_up(clone, tmp_path):
    (clone.root / "uv.lock").unlink()
    code, out = clone.dry_run()
    assert code == 1 and "uv.lock is not in" in out
    shutil.copyfile(ROOT / "uv.lock", clone.root / "uv.lock")
    long = tmp_path / ("x" * 100)
    long.mkdir()
    clone.root = clone.root.rename(long / "p")
    code, out = clone.dry_run()
    assert code == 1 and "STOPPED: the path of the project folder has" in out and "would run" not in out, out


# ------------------------------------------------------------------------------------------- the last step, for real
FEA_STAND_IN = """
public static class P { public static int Main() {
    string folder = System.AppDomain.CurrentDomain.BaseDirectory;
    System.Console.Write(System.IO.File.ReadAllText(System.IO.Path.Combine(folder, "report.json")));
    return 1;
} }
"""


@pytest.fixture(scope="module")
def fea_stand_in(tmp_path_factory) -> Path:
    """A program that prints the report.json beside it, made with the C# compiler that is part of Windows."""
    exe = tmp_path_factory.mktemp("stand_in") / "fea.exe"
    done = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                           "Add-Type -TypeDefinition $env:SOURCE -OutputAssembly $env:TARGET -OutputType ConsoleApplication"],
                          env={**os.environ, "SOURCE": FEA_STAND_IN, "TARGET": str(exe)}, capture_output=True, text=True, timeout=120)
    assert exe.is_file(), done.stderr
    return exe


NO_DRIVER = {"name": "gpu.nvml", "status": "fail", "message": "NVML could not be loaded", "hint": "install the driver"}
OTHER = {"name": "env.lock", "status": "fail", "message": "a package is missing", "hint": "run uv sync"}


@pytest.mark.parametrize("machine, checks, ready", [
    ('gpu_device = "none"', [NO_DRIVER], True),
    ('gpu_device = "none"', [NO_DRIVER, OTHER], False),
    ('gpu_device = "none"\ngpu_lanes = [0]', [NO_DRIVER], False),
    ("gpu_device = 0", [NO_DRIVER], False),
    ("gpu_device = 0", [{**NO_DRIVER, "status": "pass"}], True),
])
def test_a_missing_driver_stops_the_set_up_only_when_a_card_is_wanted(clone, fea_stand_in, monkeypatch, machine, checks, ready):
    monkeypatch.delenv("FEA_GPU_DEVICE", raising=False)
    monkeypatch.delenv("FEA_GPU_LANES", raising=False)
    (clone.root / "machine.toml").write_text(f'oracle_env = "D:/oracle"\nccx_multisolver = "D:/ccx.exe"\n{machine}\n', encoding="utf-8")
    scripts = clone.root / ".venv" / "Scripts"
    scripts.mkdir(parents=True)
    shutil.copyfile(fea_stand_in, scripts / "fea.exe")
    status = "fail" if any(c["status"] == "fail" for c in checks) else "pass"
    (scripts / "report.json").write_text(json.dumps({"status": status, "summary": "the summary", "checks": checks}), encoding="utf-8")
    code, out = clone.run()
    assert "downloading" not in out
    assert (code, "Ready." in out, "STOPPED: the machine check found a problem" in out) == ((0, True, False) if ready else (1, False, True)), out
