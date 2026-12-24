"""``fea.solvers`` exports the dispatcher's public names and loads nothing until one is asked for."""

from __future__ import annotations

import inspect
import subprocess
import sys

import pytest

import fea.solvers
from fea.core.config import settings
from fea.solvers import api

HEAVY = ("numpy", "scipy", "cupy", "warp", "nvmath", "pynvml", "fea.solvers.api", "fea.solvers.gpu")


def test_the_exports_are_the_functions_and_classes_of_the_dispatcher():
    own = {name for name, value in vars(api).items()
           if not name.startswith("_") and (inspect.isfunction(value) or inspect.isclass(value)) and value.__module__ == api.__name__}
    assert set(fea.solvers.__all__) == own | {"gpu_present"}
    for name in fea.solvers.__all__:
        assert getattr(fea.solvers, name) is getattr(api, name)
    assert dir(fea.solvers) == sorted(fea.solvers.__all__)
    with pytest.raises(AttributeError, match="no_such_name"):
        fea.solvers.no_such_name  # noqa: B018


def test_importing_the_package_loads_nothing_and_a_name_loads_the_dispatcher():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import fea.solvers; "
        f"heavy = {HEAVY!r}; print([m for m in heavy if m in sys.modules]); "
        "from fea.solvers import solve_linear; "
        "print(solve_linear.__module__, [m for m in ('cupy', 'warp', 'nvmath') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code, str(settings().root / "src")], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.splitlines() == ["[]", "fea.solvers.api []"]
