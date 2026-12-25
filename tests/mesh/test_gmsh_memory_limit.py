"""The memory limit of the mesher: none unless given, reported by name, and handed on by mesh.generate to Gmsh and to fTetWild."""

from __future__ import annotations

import importlib.util
import sys

import pytest

pytest.importorskip("OCP")
if importlib.util.find_spec("gmsh") is None:  # looked up, never imported: Gmsh must not load beside OCP
    pytest.skip("gmsh is not installed", allow_module_level=True)

import test_gmsh_parts as parts  # noqa: E402
from test_gmsh_process import LONG, SMALL, Watch, gone  # noqa: E402

from fea.core.errors import InputError, MeshError  # noqa: E402
from fea.core.study import MeshRecipe  # noqa: E402
from fea.engine import limits  # noqa: E402
from fea.engine.registry import LocalContext, call  # noqa: E402
from fea.mesh import generate as gen  # noqa: E402
from fea.mesh.generate import generate_mesh  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the limit is a Windows job object")
CAP = 400 * 2**20


def test_gmsh_ends_at_its_memory_limit(workspace):
    watch = Watch(1.0)
    with pytest.raises(MeshError) as info:
        generate_mesh(parts.model("plate"), MeshRecipe(**LONG), workspace=workspace, timeout=300, progress=watch, memory_limit_bytes=CAP)
    e = info.value
    assert e.code == "mesh_out_of_memory" and "Gmsh ran out of memory within its limit of 0.391 GB" in e.message
    assert e.details["memory_limit_bytes"] == CAP and 100 * 2**20 < e.details["memory_used_bytes"] <= CAP * 1.05
    assert watch.pids and gone(watch.pids)
    assert not any((p / "mesh.json").is_file() for p in (workspace.root / "meshes").glob("*"))  # no half mesh is stored


def test_a_limit_that_is_large_enough_changes_nothing():
    free = generate_mesh(parts.model("plate"), MeshRecipe(**SMALL))
    capped = generate_mesh(parts.model("plate"), MeshRecipe(**SMALL), memory_limit_bytes=8 * 2**30)
    assert capped.content_hash() == free.content_hash() and capped.meta["mesh_id"] == free.meta["mesh_id"]


def test_there_is_no_limit_unless_one_is_given(monkeypatch):
    from fea.engine import winjob

    seen = []
    real = winjob.JobObject

    def watched(**options):
        seen.append(options["memory_limit_bytes"])
        return real(**options)

    monkeypatch.setattr(winjob, "JobObject", watched)
    generate_mesh(parts.model("plate"), MeshRecipe(**SMALL))
    assert seen == [None]


def test_mesh_generate_hands_its_limit_to_the_mesher(workspace, monkeypatch):
    import fea.commands.mesh  # noqa: F401 - registers the command

    model = parts.model("plate")
    monkeypatch.setattr("fea.commands.mesh.open_geometry", lambda ws, geometry_id: type("G", (), {"model": model})())
    monkeypatch.setattr("fea.commands.mesh._check_gate", lambda *a: False)
    given = []

    def generate(model, recipe, **options):
        given.append(options["memory_limit_bytes"])
        raise MeshError("Gmsh ran out of memory within its limit", code="mesh_out_of_memory", details={"memory_limit_bytes": options["memory_limit_bytes"]})

    monkeypatch.setattr(gen, "generate_mesh", generate)
    ask = {"geometry_id": "geo_x", "fidelity": "custom", "size": "5 mm", "mesher": "auto"}  # auto: fTetWild is not tried after this
    for options, hint in (({"memory_limit_gb": 0.5}, True), ({}, False)):
        with pytest.raises(MeshError) as info:
            call("mesh.generate", ask | options, LocalContext(workspace))
        assert info.value.code == "mesh_out_of_memory" and ("memory_limit_gb" in info.value.hint) is hint
    assert given == [2**29, None]
    monkeypatch.setattr(limits, "machine_memory_bytes", lambda: 16 * 2**30)
    with pytest.raises(InputError) as info:
        call("mesh.generate", ask | {"memory_limit_gb": 17}, LocalContext(workspace))
    assert info.value.code == "memory_limit_too_large" and len(given) == 2


def test_mesh_generate_hands_its_limit_to_both_runs_of_ftetwild(workspace, monkeypatch):
    """The second run is the one after a crash: it must not be the one without a limit."""
    import fea.commands.mesh  # noqa: F401 - registers the command

    model = parts.model("plate")
    monkeypatch.setattr("fea.commands.mesh.open_geometry", lambda ws, geometry_id: type("G", (), {"model": model})())
    monkeypatch.setattr("fea.commands.mesh._check_gate", lambda *a: False)
    given = []

    def generate(model, recipe, **options):
        given.append(options["memory_limit_bytes"])
        if len(given) % 2:
            raise MeshError("it crashed", code="worker_crashed", details={"exit_code": 3, "log": []})
        raise MeshError("fTetWild ran out of memory", code="mesh_out_of_memory", details={"memory_limit_bytes": options["memory_limit_bytes"]})

    monkeypatch.setattr("fea.mesh.tetwild.generate_mesh_tetwild", generate)
    ask = {"geometry_id": "geo_x", "fidelity": "custom", "size": "5 mm", "mesher": "tetwild"}
    for options in ({"memory_limit_gb": 0.5}, {}):
        with pytest.raises(MeshError) as info:
            call("mesh.generate", ask | options, LocalContext(workspace))
        assert info.value.code == "mesh_out_of_memory" and len(info.value.details["crashed_attempts"]) == 1
    assert given == [2**29, 2**29, None, None]
