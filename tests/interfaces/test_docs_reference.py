"""The documents against the program: the command reference, the settings reference, the README, and no machine's paths."""

import dataclasses
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from fea.commands.system import SETTING_SOURCES
from fea.core import config
from fea.interfaces import server

ROOT = Path(__file__).resolve().parents[2]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
#: A line of output the doctor's helper processes print, not a variable.
NOT_VARIABLES = {"FEA_DOCTOR_RESULT"}
VARIABLE = re.compile(r"\bFEA_[A-Z][A-Z0-9_]*[A-Z0-9]\b")


def rows(text: str) -> dict[str, list[str]]:
    """The table rows of a Markdown text by the name in their first cell."""
    found = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("| `") and len(cells) > 2:
            found[cells[0].strip("`")] = cells[1:]
    return found


@pytest.fixture(scope="module")
def settings_doc() -> str:
    return (ROOT / "docs" / "settings.md").read_text(encoding="utf-8")


def test_the_command_reference_is_what_the_program_prints():
    env = {k: v for k, v in os.environ.items() if k != "FEA_EXTRA_COMMAND_MODULES"}  # its own process: tests add commands to this one
    env["PYTHONPATH"] = str(ROOT / "src")
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "write_reference.py"), "--check"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr


def test_the_list_of_licences_holds_every_package_of_the_lock_files():
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "write_notices.py"), "--check"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr


def test_the_settings_reference_names_every_variable_the_code_reads_and_no_other(settings_doc):
    used = {name for file in (ROOT / "src").rglob("*.py") for name in VARIABLE.findall(file.read_text(encoding="utf-8"))}
    listed = {name for key, cells in rows(settings_doc).items() for name in VARIABLE.findall(" ".join([key, cells[0]]))}
    assert listed == used - NOT_VARIABLES


def test_the_settings_reference_gives_the_variable_and_the_default_of_every_key(settings_doc, tmp_path, monkeypatch):
    for name in SETTING_SOURCES.values():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "project_root", lambda: tmp_path)  # a project without a machine.toml
    defaults = config.settings.__wrapped__()
    fields = {f.name for f in dataclasses.fields(config.Settings)} - {"root", "gpu_device_set"}
    assert fields == set(SETTING_SOURCES)
    table = rows(settings_doc)
    for key, variable in SETTING_SOURCES.items():
        assert table[key][0] == f"`{variable}`", key
        value = getattr(defaults, key)
        if key == "gpu_device":  # which card that is depends on the machine
            wanted = "chosen by the engine when not set"
        elif value is None:
            wanted = "not set"
        else:
            wanted = f"`{value.relative_to(tmp_path).as_posix() if isinstance(value, Path) else value}`"
        assert table[key][1] == wanted, key


def test_the_settings_reference_has_the_port_the_doctor_keys_and_the_runtime_variables(settings_doc):
    table = rows(settings_doc)
    assert table[server.PORT_ENV][0] == f"`{server.DEFAULT_PORT}`"
    doctor = (ROOT / "src" / "fea" / "engine" / "doctor.py").read_text(encoding="utf-8")
    assert set(re.findall(r"\.expect\.get\(\"(\w+)\"", doctor)) == {"driver", "gpu_count"} <= set(table)
    for name, value in config.RUNTIME_ENV.items():
        assert table[name][0] == f"`{value}`"


def test_the_example_settings_are_valid(settings_doc):
    for text in [settings_doc, *(d.read_text(encoding="utf-8") for d in DOCS)]:
        for block in re.findall(r"```toml\n(.*?)```", re.sub(r"(?m)^ +", "", text), re.S):
            assert set(tomllib.loads(block)) <= set(SETTING_SOURCES)


def test_the_readme_names_the_versions_of_the_lock_files():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    lock = json.loads((ROOT / "tools.lock.json").read_text(encoding="utf-8"))
    python = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert f"uv python install {python}`" in text and f"**Python {python}**" in text and lock["python"]["version"] == python
    assert f"astral-sh.uv -e --version {lock['uv']['version']}\n" in text
    assert f"**pixi {lock['pixi']['version']}**" in text
    assert lock["ccx_multisolver"]["unpacked_to"].replace("/", "\\") in text


def test_the_links_between_the_documents_lead_somewhere():
    for doc in DOCS:
        for link in re.findall(r"\]\(([^)#]+)[^)]*\)", doc.read_text(encoding="utf-8")):
            assert (doc.parent / link).exists(), f"{doc.name}: {link}"


def test_the_documents_and_scripts_hold_no_path_of_one_machine():
    scripts = [f for f in (ROOT / "scripts").iterdir() if f.is_file()]
    for file in [*DOCS, ROOT / "docs" / "mcp.json.example", *scripts]:
        text = file.read_text(encoding="utf-8")
        assert not re.search(r"(?i)\b[a-z]:[\\/]+users[\\/]|/c/users/|FEA_draft", text), file.name
        assert text.isascii(), file.name
