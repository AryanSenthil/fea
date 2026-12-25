"""A build of which a part does not load: the engine does not start with fewer commands, and says what is missing."""

import logging
import sys

import pytest

import fea.commands
from fea.cli import main
from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.interfaces import auth, server
from fea.interfaces import mcp as imcp


@pytest.fixture
def broken_module(tmp_path, monkeypatch):
    """``fea.commands`` with one more module, which does not import."""
    folder = tmp_path / "more_commands"
    folder.mkdir()
    (folder / "zz_broken.py").write_text("raise ImportError('this module is broken on purpose')\n", encoding="utf-8")
    monkeypatch.setattr(fea.commands, "__path__", [*fea.commands.__path__, str(folder)])


@pytest.fixture(autouse=True)
def no_engine_runs(monkeypatch):
    """A start that is not refused fails the test at once and does not serve on."""
    monkeypatch.setattr(server.EngineServer, "run", lambda self: pytest.fail("the engine started"))


def serve(tmp_path) -> int:
    return server.serve(workspace=tmp_path / "ws", state_dir=tmp_path / "state", port=0, local=True)


def test_an_engine_that_lacks_commands_does_not_start(broken_module, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(server, "make_engine", lambda *a, **k: pytest.fail("an engine was made for a broken build"))
    with caplog.at_level(logging.ERROR, logger="fea.interfaces.server"):
        assert serve(tmp_path) == 1
    assert "the engine did not start: commands of this build cannot be loaded: fea.commands.zz_broken: ImportError: this module is broken on purpose" in caplog.text
    assert "hint: " in caplog.text and "`fea commands --debug`" in caplog.text
    assert not (tmp_path / "state" / auth.DISCOVERY_FILENAME).exists()


def test_mcp_on_stdio_does_not_start_without_all_commands(broken_module, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(server, "make_engine", lambda *a, **k: pytest.fail("an engine was made for a broken build"))
    assert main(["mcp-stdio", "--workspace", str(tmp_path / "ws")]) == 1
    said = capsys.readouterr()
    assert said.out == "" and "zz_broken" in said.err and "hint: " in said.err


def test_an_engine_whose_mcp_server_cannot_be_built_does_not_start(tmp_path, monkeypatch, caplog):
    """Before, it served HTTP only, and Claude Code found no tools."""

    def fail(engine):
        raise TypeError("broken on purpose")

    engine = LocalEngine(Workspace(tmp_path / "ws"))
    monkeypatch.setattr(imcp, "create_mcp", fail)
    monkeypatch.setattr(server, "make_engine", lambda *a, **k: engine)
    with caplog.at_level(logging.ERROR, logger="fea.interfaces.server"):
        assert serve(tmp_path) == 1
    assert "the MCP server cannot be built: TypeError: broken on purpose" in caplog.text and "--no-mcp" in caplog.text
    assert not (tmp_path / "state" / auth.DISCOVERY_FILENAME).exists()
    again = LocalEngine(Workspace(tmp_path / "ws"))
    server.build_server(again, port=0, state_dir=tmp_path / "state", mcp=None).close()  # as --no-mcp; the state folder is free again


def test_a_missing_engine_service_is_not_replaced_by_the_in_process_engine(tmp_path, monkeypatch):
    """Its jobs live in threads and are lost at the end, which nobody asked for."""
    monkeypatch.setitem(sys.modules, "fea.engine.service", None)
    with pytest.raises(ImportError):
        server.make_engine(tmp_path / "ws")
    engine = server.make_engine(tmp_path / "ws", local=True)
    assert isinstance(engine, LocalEngine)
    engine.close()
