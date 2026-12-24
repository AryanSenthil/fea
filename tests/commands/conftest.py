"""Fixtures for the command tests: a workspace with three small stored results, and a check that pictures can be drawn."""

from __future__ import annotations

import subprocess
import sys

import pytest
from stored_results import checked, fill

from fea.core.workspace import Workspace
from fea.engine.registry import LocalContext, call


@pytest.fixture(scope="session")
def stored(tmp_path_factory):
    """A workspace with the three results, shared by the tests that only read."""
    return fill(Workspace(tmp_path_factory.mktemp("results") / "ws").ensure())


@pytest.fixture
def own(workspace):
    """The same three results in a workspace of the test's own, for tests that delete or cancel."""
    return fill(workspace)


@pytest.fixture
def run(stored):
    """Call a command on the shared workspace and check that its answer is strict JSON and survives a round trip."""

    def go(name: str, /, **args):
        return checked(call(name, args, LocalContext(stored.ws)))

    return go


_TRY_RENDER = """
import sys, numpy as np
from fea.core.testing import box_mesh
from fea.viz.render import render_field
m = box_mesh((1, 1, 1), (1, 1, 1))
render_field(m, m.nodes[:, 0], sys.argv[1], title="t", unit="m", size=(128, 96))
"""


@pytest.fixture(scope="session")
def can_render(tmp_path_factory):
    """Skip when no off-screen OpenGL window can be made. Tried in a child process, because VTK may abort."""
    target = tmp_path_factory.mktemp("probe") / "p.png"
    src = next(p for p in sys.path if p.replace("\\", "/").endswith("/src"))
    try:
        done = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {src!r})\n{_TRY_RENDER}", str(target)],
                              capture_output=True, text=True, timeout=120)
        problem = "" if done.returncode == 0 and target.is_file() else (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1]
    except subprocess.TimeoutExpired:
        problem = "it did not finish in 120 s"
    if problem:
        pytest.skip(f"no off-screen OpenGL window on this machine or session: {problem}")
