"""An engine that cannot start says why in one line, with what to do about it, and no traceback: ``fea serve`` and MCP on stdio."""

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

import fea.core.config as config
from fea.core.errors import FeaError
from fea.core.workspace import Workspace
from fea.engine import scheduler
from fea.engine.service import EngineService
from fea.interfaces import mcp as imcp
from fea.interfaces import server

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def refused(monkeypatch, tmp_path, caplog):
    """``refused(NAME="value")``: (exit code, what was logged) of ``serve`` with these settings."""

    def start(**env: str) -> tuple[int, str]:
        for name in ("FEA_GPU_DEVICE", "FEA_GPU_LANES", "FEA_LANE_MEMORY_GB", server.PORT_ENV):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(scheduler, "_nvml_cards", lambda: [(0, True), (1, False)])
        config.settings.cache_clear()
        port = None if server.PORT_ENV in env else 0
        with caplog.at_level(logging.ERROR, logger="fea.interfaces.server"):
            code = server.serve(workspace=tmp_path / "ws", state_dir=tmp_path / "state", port=port, mcp=None)
        assert not any(r.exc_info for r in caplog.records)
        return code, caplog.text

    yield start
    monkeypatch.undo()
    config.settings.cache_clear()


@pytest.mark.parametrize(("env", "named"), [
    ({"FEA_GPU_DEVICE": "7"}, ["GPU 7", "FEA_GPU_DEVICE", "card 1"]),
    ({"FEA_LANE_MEMORY_GB": "-1"}, ["lane_memory_gb", "-1", "FEA_LANE_MEMORY_GB"]),
    ({"FEA_ENGINE_PORT": "abc"}, ["FEA_ENGINE_PORT is 'abc'", "47815"]),
    ({"FEA_ENGINE_PORT": "99999"}, ["FEA_ENGINE_PORT is '99999'", "0 to 65535"]),
])
def test_a_refused_setting_is_named_with_a_hint_and_no_traceback(refused, env, named):
    code, said = refused(**env)  # before: the exception left serve(), so the start ended in a traceback
    assert code == 2 and "the engine did not start: " in said and "hint: " in said
    assert all(text in said for text in named), said


def test_the_engine_of_a_refused_start_is_closed_and_frees_the_workspace(refused, tmp_path):
    assert refused(FEA_ENGINE_PORT="abc")[0] == 2
    with EngineService(Workspace(tmp_path / "ws"), load_commands=False):
        pass


def test_a_workspace_in_use_names_the_command_that_stops_the_other_engine(tmp_path):
    with EngineService(Workspace(tmp_path / "ws"), load_commands=False), pytest.raises(FeaError) as raised:
        EngineService(Workspace(tmp_path / "ws"), load_commands=False).start()
    assert raised.value.code == "engine_already_running" and "`fea stop`" in raised.value.hint


_STDIO = """
import sys
from pathlib import Path
from fea.core.workspace import Workspace
from fea.engine.service import EngineService
from fea.interfaces.mcp import run_stdio
sys.exit(run_stdio(EngineService(Workspace(Path(sys.argv[1])), load_commands=False), commands=[]))
"""


def test_mcp_on_stdio_says_why_it_cannot_start_beside_another_engine(tmp_path):
    with EngineService(Workspace(tmp_path / "ws"), load_commands=False):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        done = subprocess.run([sys.executable, "-c", _STDIO, str(tmp_path / "ws")], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=120, env=env, cwd=str(tmp_path))
    assert done.returncode == 1 and done.stdout == ""  # nothing but protocol messages may go to standard output
    assert "did not start: another engine process is already serving the workspace" in done.stderr
    assert "belongs to one engine at a time" in done.stderr and "/mcp" in done.stderr and "hint: " in done.stderr and "`fea stop`" in done.stderr
    assert "Traceback" not in done.stderr


def test_mcp_on_stdio_starts_the_engine_it_is_given(tmp_path, monkeypatch):
    engine = EngineService(Workspace(tmp_path / "ws"), load_commands=False)
    seen = []
    monkeypatch.setattr(imcp, "create_mcp", lambda given, **_: type("Server", (), {"run": lambda self, **kw: seen.append((given.started, kw))})())
    try:
        assert imcp.run_stdio(engine) == 0
    finally:
        engine.close()
    assert seen == [(True, {"transport": "stdio", "show_banner": False})]
