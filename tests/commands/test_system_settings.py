"""system.settings names the workspace that the engine serves, which need not be the one of the settings."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fea.core.config import settings
from fea.core.workspace import Workspace
from fea.engine.registry import LocalContext, call, load_commands


def test_the_workspace_shown_is_the_one_the_engine_serves(tmp_path):
    """'fea serve --workspace' gives the folder to the engine and leaves the settings as they are: the answer showed the default."""
    load_commands()
    served = Workspace(tmp_path / "another workspace")
    out = call("system.settings", {}, LocalContext(served))
    usual = settings().workspace
    assert Path(out.workspace) == Path(served.root) and Path(out.workspace).resolve() != usual.resolve()
    source = out.sources["workspace"]
    assert source.startswith("given when the engine was started (--workspace)") and str(usual) in source
    assert not any("workspace" in note for note in out.notes)  # it is how the engine was started: nothing to act on


def test_the_workspace_of_the_settings_keeps_its_source():
    load_commands()
    usual = settings().workspace
    out = call("system.settings", {}, LocalContext(SimpleNamespace(root=usual)))  # nothing is opened or made in the owner's workspace
    assert Path(out.workspace) == usual and "given when the engine was started" not in out.sources["workspace"]
    assert out.sources["workspace"] in ("default", "machine.toml", "environment FEA_WORKSPACE")
