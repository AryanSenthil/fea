"""A scripted stand-in for the first session with Claude Code: what the guide tells a user to type and paste, then one
study from a STEP file to a picture through MCP tool calls only.

No Claude program takes part. The commands are read out of ``docs/getting-started.md`` and the connection out of
``docs/mcp.json.example``, and both are used as they stand: the engine starts through the start script, the address is
filled in as Claude Code fills it in, and the token comes from the ``headersHelper`` command, run in the project folder.
What only a live session shows stays open: the trust questions, and whether the pictures are displayed.
"""

import asyncio
import base64
import contextlib
import json
import os
import re
import subprocess
import time
from datetime import timedelta
from pathlib import Path

import psutil
import pytest
import test_engine_stop
import test_mcp_support as support
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from fea.interfaces import auth
from fea.interfaces import mcp as imcp
from fea.interfaces.server import DEFAULT_PORT, PORT_ENV

ROOT = Path(__file__).resolve().parents[2]
GUIDE = (ROOT / "docs" / "getting-started.md").read_text(encoding="utf-8")
EXAMPLE = (ROOT / "docs" / "mcp.json.example").read_text(encoding="utf-8")
#: Seconds a job of the small study may take on a machine that does other work.
JOB_TIMEOUT_S = 300.0
STEEL_TIP_MM = 0.19196  # Timoshenko beam: 100 N at the end of a steel bar of 100 x 10 x 10 mm
FIXED = {"kind": "fixed", "faces": {"by": "name", "names": ["fixed"]}}
TIP_LOAD = {"kind": "force", "faces": {"by": "name", "names": ["load"]}, "vector": [0, 0, "-100 N"]}

project = test_engine_stop.project  # a folder laid out as the set-up leaves it
windows_only = test_engine_stop.windows_only


def typed_commands() -> list[str]:
    """Every PowerShell block of the guide, without its indentation."""
    return [re.sub(r"(?m)^ +", "", block).strip() for block in re.findall(r"```powershell\n(.*?)```", GUIDE, re.S)]


def the_command(part: str) -> str:
    """The one block of the guide that is a single line holding ``part``."""
    (found,) = [block for block in typed_commands() if part in block and "\n" not in block]
    return found


def as_claude_code_reads_it(text: str, env: dict[str, str]) -> dict:
    """The server entry with ``${NAME:-default}`` filled in from the environment."""
    filled = re.sub(r"\$\{(\w+)(?::-([^}]*))?\}", lambda m: env.get(m[1]) or m[2] or "", text)
    return json.loads(filled)["mcpServers"][imcp.SERVER_NAME]


@pytest.fixture
def user(tmp_path, project) -> dict[str, str]:
    """The environment of a user's window: a workspace, a state folder and a free port of this test's own, solves on the CPU."""
    (project / "docs").mkdir()
    (project / "docs" / "mcp.json.example").write_text(EXAMPLE, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in (
        "FEA_ENGINE_URL", "FEA_ENGINE_TOKEN", "CLAUDE_CODE_MCP_SERVER_URL", "FEA_EXTRA_COMMAND_MODULES", "FEA_GPU_LANES")}
    return env | {"FEA_WORKSPACE": str(tmp_path / "ws"), "FEA_STATE_DIR": str(tmp_path / "state"), PORT_ENV: "0",
                  "FEA_GPU_DEVICE": "none", "PYTHONPATH": str(ROOT / "src")}


def in_powershell(command: str) -> list[str]:
    return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", f"{command}; exit $LASTEXITCODE"]


@contextlib.contextmanager
def engine_window(command: str, project: Path, env: dict[str, str]):
    """Type ``command`` in a window in the project folder; gives the engine's announcement and the window's log. Nothing is left running."""
    log = project / "window.log"
    with open(log, "wb") as out:
        window = subprocess.Popen(in_powershell(command), cwd=project, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + test_engine_stop.START_TIMEOUT_S
        while (record := auth.read_discovery(env["FEA_STATE_DIR"])) is None:
            assert window.poll() is None and time.monotonic() < deadline, log.read_text(errors="replace")
            time.sleep(0.1)
        yield record, window, log
    finally:
        if window.poll() is None:
            family = psutil.Process(window.pid).children(recursive=True)
            for process in [*family, window]:
                with contextlib.suppress(psutil.Error, OSError):
                    process.kill()
            window.wait(20)


def headers_from_the_helper(server: dict, url: str, project: Path, env: dict[str, str]) -> dict[str, str]:
    done = subprocess.run(server["headersHelper"], shell=True, cwd=project, env=env | {"CLAUDE_CODE_MCP_SERVER_URL": url},
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and done.stderr == "", done.stderr
    return json.loads(done.stdout)


class Session:
    """Tool calls as a client without MCP tasks makes them: a job comes back as a record, and ``job_wait`` follows it."""

    def __init__(self, client: Client):
        self.client = client
        self.pictures: list[bytes] = []

    async def call(self, tool: str, **arguments) -> dict:
        answer = await self.client.call_tool_mcp(tool, arguments)
        assert not answer.is_error, f"{tool}: {answer.content[0].text}"
        self.pictures = [base64.b64decode(block.data) for block in answer.content if block.type == "image" and block.mime_type == "image/png"]
        return answer.structured_content

    async def job(self, tool: str, **arguments) -> dict:
        record = await self.call(tool, **arguments)
        deadline = time.monotonic() + JOB_TIMEOUT_S
        while record["state"] in ("queued", "running"):
            assert time.monotonic() < deadline, f"{tool} is still {record['state']}"
            record = await self.call("job_wait", job_id=record["id"], timeout=30)
        assert record["state"] == "succeeded", record["error"]
        return record["result"]


async def a_study(url: str, headers: dict[str, str], timeout_ms: int, step_file: Path) -> dict:
    """The first test of the guide, then a cantilever: part, mesh, study, check, run, numbers, confidence card, picture."""
    transport = StreamableHttpTransport(url, headers=headers)
    async with Client(transport, timeout=timedelta(milliseconds=timeout_ms)) as client:
        session = Session(client)
        seen = {"tools": {tool.name for tool in await client.list_tools()}}
        seen["ping"] = await session.call("system_ping")
        seen["materials"] = await session.call("materials_list")
        part = seen["part"] = await session.job("geometry_import", path=str(step_file))
        mesh = seen["mesh"] = await session.job("mesh_generate", geometry_id=part["geometry_id"], fidelity="quick")
        study = await session.call("study_create", name="Bar, 100 N at the tip", type="static", geometry_id=part["geometry_id"], material="steel")
        await session.call("study_update", study_id=study["study_id"], add={"supports": [FIXED], "loads": [TIP_LOAD]})
        seen["check"] = await session.call("study_check", study_id=study["study_id"])
        run = seen["run"] = await session.job("study_run", study_id=study["study_id"], mesh_id=mesh["mesh_id"])
        seen["summary"] = await session.call("results_summary", result_id=run["result_id"])
        seen["card"] = await session.call("results_confidence", result_id=run["result_id"])
        seen["picture"] = await session.call("render_field", result_id=run["result_id"], field="displacement.magnitude", width=640, height=480)
        seen["png"] = session.pictures
        return seen


@windows_only
def test_the_guide_leads_from_an_empty_project_to_a_checked_result_and_its_picture(project, user, tmp_path):
    from fea.geometry.fixtures import build

    part = build("cantilever_bar", tmp_path / "a folder").step_path
    copied = subprocess.run(in_powershell(the_command("Copy-Item")), cwd=project, env=user, capture_output=True, text=True, timeout=60)
    assert copied.returncode == 0 and copied.stderr == "", copied.stderr
    pasted = (project / ".mcp.json").read_text(encoding="utf-8")

    with engine_window(the_command("start-engine.ps1"), project, user) as (record, window, log):
        # the line the guide tells the user to wait for, with the port of this test
        promised = re.search(r"`(engine listening on http://127\.0\.0\.1:)(\d+)`", GUIDE)
        assert int(promised[2]) == DEFAULT_PORT and f"{promised[1]}{record['port']} " in log.read_text(errors="replace")

        server = as_claude_code_reads_it(pasted, user | {PORT_ENV: str(record["port"])})
        assert server["type"] == "http" and server["url"] == record["mcp_url"]
        assert as_claude_code_reads_it(pasted, {})["url"] == f"http://127.0.0.1:{DEFAULT_PORT}{imcp.MCP_PATH}"
        headers = headers_from_the_helper(server, server["url"], project, user)
        assert set(headers) == {"Authorization"}
        seen = asyncio.run(a_study(server["url"], headers, server["timeout"], part))

        stopped = subprocess.run(in_powershell(the_command("fea.exe stop")), cwd=project, env=user, capture_output=True, text=True, timeout=120)
        assert stopped.returncode == 0, stopped.stdout + stopped.stderr
        assert window.wait(30) == 0 and not psutil.pid_exists(record["pid"])

    # every command of the engine is a tool, beside the four for jobs
    assert set(support.JOB_TOOLS) < seen["tools"] and {"setup_render", "results_probe", "study_mesh_series", "verify_run"} < seen["tools"]
    # what the guide says the first test shows
    assert seen["ping"]["engine_version"]
    assert f"the engine version and {len(seen['materials']['materials'])} materials" in GUIDE
    # the study
    assert seen["part"]["may_simulate"] is True and seen["mesh"]["usable"] == "yes" and seen["check"]["can_run"] == "yes"
    assert seen["run"]["solver"]["device"] == "cpu" and seen["run"]["verdict"]
    moved = seen["summary"]["summary"]["displacement_max"]
    # 2 %: a quick mesh and a fully clamped end, as in tests/commands/test_pipeline_cases.py
    assert moved["value"] == pytest.approx(STEEL_TIP_MM * 1e-3, rel=0.02)
    # the card: a verdict, checks, bands and what was assumed
    card = seen["card"]
    assert card["has_card"] is True and card["status"] == card["card"]["status"] == seen["run"]["confidence"]["status"]
    assert card["card"]["checks"] and card["card"]["error_band"]["displacement"] > 0 and card["card"]["assumptions"]
    # one picture, in the answer itself and in the workspace
    (png,) = seen["png"]
    assert support.png_size(png) == (640, 480) and len(png) > 5000 and Path(seen["picture"]["image"]["path"]).read_bytes() == png


@windows_only
def test_the_way_round_a_blocked_script_and_the_script_that_stops_the_engine(project, user):
    """The command of the table for "running scripts is disabled", and the second way to stop."""
    (row,) = [line for line in GUIDE.splitlines() if "running scripts is disabled" in line]
    command = re.search(r"Run `([^`]+)`", row)[1]
    assert command.startswith("powershell -ExecutionPolicy Bypass -File ")
    stop = re.search(r"`(\.\\scripts\\start-engine\.ps1 -Stop)`", GUIDE)[1]
    with engine_window(command, project, user) as (record, window, _):
        done = subprocess.run(in_powershell(stop), cwd=project, env=user, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0 and f"Stopped the engine at {record['url']}." in done.stdout
        assert window.wait(30) == 0


def test_every_place_that_shows_the_connection_shows_the_same():
    """The example file, the text in the MCP module, and the copy command of the guide, the README and the set-up script."""
    shown = re.search(r"::\n\n(    \{\n.*?\n    \})\n", imcp.__doc__, re.S)[1]
    assert json.loads(shown) == json.loads(EXAMPLE)
    copy = the_command("Copy-Item")
    assert copy == r"Copy-Item docs\mcp.json.example .mcp.json" and f"`{copy}`" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "mcp.json.example" in (ROOT / "scripts" / "setup.ps1").read_text(encoding="utf-8")


def test_what_the_guide_says_can_be_typed_exists(capsys):
    """Each ``fea ...`` command and each option that the guide names in its text, against the command line's own help."""
    from fea.cli import main

    named = [text.split() for text in re.findall(r"`fea ([^`]+)`", GUIDE)]
    assert len(named) > 10
    for words in named:
        command = []
        for word in words:
            if word.startswith(("-", "<")):
                break
            command.append(word)
        capsys.readouterr()
        assert main([*command, "--help"]) == 0, words
        said = capsys.readouterr().out
        for option in (word for word in words if word.startswith("--")):
            assert option in said, (words, option)
