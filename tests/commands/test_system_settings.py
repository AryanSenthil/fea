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


def test_the_time_limit_of_a_job_is_shown_with_its_source(tmp_path, monkeypatch):
    from fea.engine import limits

    load_commands()
    monkeypatch.setenv(limits.TIME_LIMIT_ENV, "7200")
    limits.machine_time_limit.cache_clear()
    try:
        ctx = LocalContext(Workspace(tmp_path / "ws"))
        out = call("system.settings", {}, ctx)
        assert out.job_time_limit_s == 7200.0 and out.sources["job_time_limit_s"] == "environment FEA_JOB_TIME_LIMIT_S"
        assert any("job_time_limit_s has no effect here" in note for note in out.notes)  # no lanes: a job of --local
        monkeypatch.setenv(limits.TIME_LIMIT_ENV, "60")
        out = call("system.settings", {}, ctx)
        assert out.job_time_limit_s == 7200.0 and any("job_time_limit_s is now 60" in note and "restart" in note for note in out.notes)
    finally:
        limits.machine_time_limit.cache_clear()
