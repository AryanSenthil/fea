"""Starting, finding and stopping the engine: the state folder in the user profile, ``fea stop``, ``fea mcp-headers``,
the start script, and the Claude Code example as it stands in ``docs``."""

import base64
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest
import test_cli_cmds  # noqa: F401 - registers the test commands

from fea.cli import main
from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.interfaces import auth, client
from fea.interfaces.server import EngineAlreadyRunning, build_server

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MCP_URL = "http://127.0.0.1:47999/mcp"
GIT_BASH = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git" / "bin" / "bash.exe"
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="a Windows shell")
#: Seconds a started engine process gets to announce itself.
START_TIMEOUT_S = 90.0


@pytest.fixture(autouse=True)
def state(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("FEA_EXTRA_COMMAND_MODULES", "test_cli_cmds")
    monkeypatch.setenv("FEA_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("FEA_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("FEA_ENGINE_PORT", "0")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(ROOT / "src"), str(HERE)]))
    for var in ("FEA_ENGINE_URL", "FEA_ENGINE_TOKEN", "CLAUDE_CODE_MCP_SERVER_URL"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path / "state"


def fea(capsys, *args: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = main(list(args))
    out, err = capsys.readouterr()
    return code, out, err


def wait_for(predicate, what: str, timeout: float = START_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {what}")


def announce(state: Path, **changes) -> str:
    """A discovery file as this process would write it, with a real token file; returns the token."""
    token, token_file = auth.load_or_create_token(state)
    me = psutil.Process()
    record = {"pid": me.pid, "process_create_time": me.create_time(), "url": MCP_URL.removesuffix("/mcp"), "mcp_url": MCP_URL,
              "token_file": str(token_file), **changes}
    auth.write_private_text(auth.discovery_path(state), json.dumps(record))
    return token


# --------------------------------------------------------------------------- state folder


def test_the_state_folder_is_in_the_user_profile_not_in_appdata(tmp_path, monkeypatch):
    monkeypatch.delenv("FEA_STATE_DIR")
    for var in ("USERPROFILE", "HOME"):
        monkeypatch.setenv(var, str(tmp_path / "profile"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "profile" / "AppData" / "Local"))
    assert auth.default_state_dir() == tmp_path / "profile" / ".fea"
    folder = auth.ensure_state_dir()
    assert folder == tmp_path / "profile" / ".fea" and auth.is_private(folder)
    assert client.discovery_path() == folder / "engine.json"
    monkeypatch.setenv("FEA_STATE_DIR", str(tmp_path / "named"))
    assert auth.default_state_dir() == tmp_path / "named"


def test_a_relative_state_folder_is_announced_with_full_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    engine = LocalEngine(Workspace(tmp_path / "ws"))
    server = build_server(engine, port=0, state_dir="here", mcp=None)
    try:
        record = server.discovery_record()
        assert Path(record["token_file"]) == tmp_path / "here" / auth.TOKEN_FILENAME
    finally:
        server.close()


def test_a_second_engine_is_told_how_to_stop_the_first(state, tmp_path, monkeypatch):
    announce(state, pid=psutil.Process().ppid(), process_create_time=psutil.Process().parent().create_time())
    engine = LocalEngine(Workspace(tmp_path / "ws"))
    with pytest.raises(EngineAlreadyRunning) as info:
        build_server(engine, port=0, mcp=None)
    assert "`fea stop`" in info.value.hint and "POST" not in info.value.hint and "FEA_STATE_DIR" not in info.value.hint
    monkeypatch.setenv("FEA_STATE_DIR", str(tmp_path / "other"))
    with pytest.raises(EngineAlreadyRunning) as info:
        build_server(engine, port=0, state_dir=state, mcp=None)
    assert f"`fea stop` with FEA_STATE_DIR set to {state}" in info.value.hint  # plain `fea stop` would look elsewhere
    engine.close()


# --------------------------------------------------------------------------- fea stop


def test_stop_ends_a_real_engine_and_waits_until_its_process_is_gone(capsys, state):
    server = subprocess.Popen([sys.executable, "-m", "fea.cli", "--local", "serve", "--no-mcp", "--log-level", "warning"], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        record = wait_for(lambda: auth.read_discovery(state), "the discovery file")
        code, out, err = fea(capsys, "--no-wait", "clitest", "sleep", "--seconds", "60", "--steps", "600")
        assert code == 0, err
        job = json.loads(out)["id"]
        wait_for(lambda: json.loads(fea(capsys, "job", "get", job)[1])["state"] == "running", "the job to start")
        code, out, err = fea(capsys, "stop")
        assert code == 0, err
        assert not psutil.pid_exists(record["pid"])
        data = json.loads(out)
        assert data["stopped"] is True and data["url"] == record["url"] and data["jobs_running"] == [f"{job} (clitest.sleep)"]
        assert job in data["message"] and "interrupted" in data["message"]
        assert server.wait(20) == 0
    finally:
        if server.poll() is None:
            server.kill()
    code, out, _ = fea(capsys, "stop", "--output", "text")
    assert code == 0 and out.startswith("No engine is running") and str(state) in out


def test_shutdown_returns_when_a_server_in_this_process_has_closed_its_port(state, tmp_path):
    server = build_server(LocalEngine(Workspace(tmp_path / "ws")), mcp=None, log_level="warning")
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_for(lambda: auth.read_discovery(state), "the discovery file", 20)
    with client.connect() as engine:
        assert engine.shutdown(timeout=20) is True
    thread.join(20)
    assert not thread.is_alive()


def test_stop_says_when_the_engine_has_not_ended_in_time(capsys, state, tmp_path, monkeypatch):
    server = build_server(LocalEngine(Workspace(tmp_path / "ws")), mcp=None, log_level="warning")
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_for(lambda: auth.read_discovery(state), "the discovery file", 20)
    monkeypatch.setattr(client.EngineClient, "_still_there", lambda self, process: True)
    code, out, err = fea(capsys, "stop", "--timeout", "0.2")
    assert code == 124 and json.loads(out)["error"]["code"] == "wait_timeout" and "has not ended within 0.2 s" in err
    thread.join(20)


def test_stop_without_waiting_says_that_the_engine_is_closing(capsys, state, tmp_path):
    server = build_server(LocalEngine(Workspace(tmp_path / "ws")), mcp=None, log_level="warning")
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_for(lambda: auth.read_discovery(state), "the discovery file", 20)
    code, out, _ = fea(capsys, "stop", "--no-wait")
    assert code == 0 and ("it is closing" in json.loads(out)["message"] or json.loads(out)["stopped"])
    thread.join(20)
    assert not thread.is_alive()


def test_stop_refuses_local_and_names_an_address_where_nothing_answers(capsys):
    code, out, _ = fea(capsys, "--local", "stop")
    assert code == 2 and json.loads(out)["error"]["code"] == "invalid_input"
    code, out, _ = fea(capsys, "stop", "--url", "http://127.0.0.1:9")
    assert code == 0 and "nothing answers at http://127.0.0.1:9" in json.loads(out)["message"]


# --------------------------------------------------------------------------- fea mcp-headers


def test_mcp_headers_gives_the_token_to_the_running_engines_own_address_only(capsys, state, monkeypatch):
    token = announce(state)

    def printed(url: str | None) -> dict:
        if url is None:
            monkeypatch.delenv("CLAUDE_CODE_MCP_SERVER_URL", raising=False)
        else:
            monkeypatch.setenv("CLAUDE_CODE_MCP_SERVER_URL", url)
        code, out, err = fea(capsys, "mcp-headers")
        assert code == 0 and err == "" and len(out.splitlines()) == 1
        return json.loads(out)

    assert printed(MCP_URL) == {"Authorization": f"Bearer {token}"}
    assert fea(capsys, "mcp-headers", "--output", "text")[1] == fea(capsys, "mcp-headers")[1]  # always JSON
    others = (None, "", MCP_URL + "/", MCP_URL.replace("47999", "47998"), MCP_URL.replace("127.0.0.1", "example.com"),
              MCP_URL.replace("http://", "http://127.0.0.1:47999@example.com/"), "https" + MCP_URL.removeprefix("http"))
    assert [printed(url) for url in others] == [{}] * len(others)


@pytest.mark.parametrize("changes", [{"pid": 2**31 - 5}, {"mcp_url": None}, {"token_file": None}, {"token_file": "Z:/no/such/file"}, {"token_file": 7}])
def test_mcp_headers_prints_an_empty_object_when_anything_is_wrong(capsys, state, monkeypatch, changes):
    announce(state, **changes)
    monkeypatch.setenv("CLAUDE_CODE_MCP_SERVER_URL", MCP_URL)
    assert fea(capsys, "mcp-headers") == (0, "{}\n", "")


def test_mcp_headers_prints_an_empty_object_without_an_engine(capsys, state, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_MCP_SERVER_URL", MCP_URL)
    assert fea(capsys, "mcp-headers") == (0, "{}\n", "")
    state.mkdir()
    (state / "engine.json").write_text("not json", encoding="utf-8")
    assert fea(capsys, "mcp-headers") == (0, "{}\n", "")


@pytest.fixture
def project(tmp_path) -> Path:
    """A project folder laid out as the set-up leaves it: ``.venv/Scripts/fea.exe`` and the start script. The launcher is
    a copy of the one beside the Python that runs the tests, wherever that environment is."""
    folder = tmp_path / "a project"
    for source, place in ((Path(sys.executable).with_name("fea.exe"), ".venv/Scripts"), (ROOT / "scripts" / "start-engine.ps1", "scripts")):
        (folder / place).mkdir(parents=True)
        shutil.copy(source, folder / place)
    return folder


@windows_only
@pytest.mark.parametrize("shell", ["cmd", "bash"])
def test_the_example_for_claude_code_works_as_it_stands(state, project, shell):
    if shell == "bash" and not GIT_BASH.is_file():
        pytest.skip("Git Bash is not installed")
    server = json.loads((ROOT / "docs" / "mcp.json.example").read_text(encoding="utf-8"))["mcpServers"]["fea"]
    assert server["type"] == "http" and server["url"] == "http://127.0.0.1:${FEA_ENGINE_PORT:-47815}/mcp" and "headers" not in server
    token = announce(state)
    helper = server["headersHelper"]
    for url, wanted in ((MCP_URL, {"Authorization": f"Bearer {token}"}), ("http://127.0.0.1:1/mcp", {})):
        env = {**os.environ, "CLAUDE_CODE_MCP_SERVER_URL": url}
        command: dict = {"args": helper, "shell": True} if shell == "cmd" else {"args": [str(GIT_BASH), "-c", helper]}
        done = subprocess.run(**command, cwd=project, env=env, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0 and done.stderr == "" and json.loads(done.stdout) == wanted


# --------------------------------------------------------------------------- the start script and the guide


@windows_only
def test_the_start_script_starts_and_stops_an_engine(state, project):
    script = f"& '{project / 'scripts' / 'start-engine.ps1'}'"

    def powershell(command: str) -> list[str]:
        encoded = base64.b64encode((command + "; exit $LASTEXITCODE").encode("utf-16-le")).decode()
        return [shutil.which("powershell.exe") or "powershell.exe", "-NoProfile", "-EncodedCommand", encoded]

    window = subprocess.Popen(powershell(script), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        record = wait_for(lambda: auth.read_discovery(state), "the discovery file")
        done = subprocess.run(powershell(script + " -Stop"), capture_output=True, text=True, timeout=120)
        assert done.returncode == 0 and f"Stopped the engine at {record['url']}." in done.stdout
        assert window.wait(20) == 0
    finally:
        if window.poll() is None:
            window.kill()
    done = subprocess.run(powershell(script + " -Stop"), capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and "No engine is running" in done.stdout


def test_the_guide_names_commands_that_exist_and_no_old_place(capsys):
    guide = (ROOT / "docs" / "getting-started.md").read_text(encoding="utf-8")
    script = (ROOT / "scripts" / "start-engine.ps1").read_text(encoding="utf-8")
    used = [line.split("fea.exe ", 1)[1].split() for line in guide.splitlines() if "fea.exe " in line]
    assert ["stop"] in used
    for command in used:
        assert fea(capsys, *command, "--help")[0] == 0, command
    for text in (guide, script):
        assert "LOCALAPPDATA" not in text and ".fea" in text and "_request" not in text
