"""Parts, meshes and small helpers shared by the tests of the mesh commands."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from stored_results import checked

import fea.commands.geometry
import fea.commands.mesh  # noqa: F401 - registers the commands
from fea.core.workspace import Workspace
from fea.engine.registry import LocalContext, call

TESTS = Path(__file__).parents[1]
#: Good fixture parts, broken ones that a mesher can still fill, and what a broken one is imported with.
GOOD = ("l_bracket", "two_plate_assembly", "stepped_shaft")
BROKEN = {"open_shell": {}, "two_bodies_unexpected": {"expect_bodies": 1}}
#: Settings far too coarse for a thin tube, without repair of folded elements: Gmsh really fails on ``tube_1mm``
#: (folded elements) and ``tube_half_mm`` (its surface mesh crosses itself). From tests/mesh/test_gmsh_repair.py.
TOO_COARSE = {"size": "30 mm", "min_size": "15 mm", "elements_per_circle": 0, "extra": {"repair_ladder": []}}
#: An MCP client gets no text copy of a longer answer, and no picture above this size.
MCP_CHARS, MCP_PICTURE_BYTES = 20_000, 3 * 1024 * 1024


def _module(folder: str, file: str):
    """A test module of another area, loaded by its path."""
    name = f"mesh_shop_{file}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, TESTS / folder / f"{file}.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def go(ws, name, /, **args):
    """Call a command on a workspace; the answer is checked to be strict JSON."""
    return checked(call(name, args, LocalContext(ws)))


def chars(out) -> int:
    """Length of an answer as the MCP server measures it."""
    return len(json.dumps(out.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def bring_in(ws: Workspace, folder: Path, names) -> dict[str, str]:
    """Import fixture parts (and the thin tubes) into a workspace; returns the geometry id of each."""
    from fea.geometry.fixtures import build
    from fea.geometry.store import import_step

    ids = {}
    for name in names:
        if name.startswith("tube_"):
            inner = {"tube_1mm": 29.0, "tube_half_mm": 29.5}[name]
            path = _module("geometry", "test_importer_parts").write_step(_module("mesh", "test_gmsh_parts").tube_shape(inner), folder / f"{name}.step", product_name=name)
        else:
            path = build(name, folder).step_path
        ids[name] = import_step(path, ws, **BROKEN.get(name, {})).id
    return ids


def bring_in_loosely(ws: Workspace, folder: Path) -> str:
    """The 0.1 m bar in an inch file, imported against two limits looser than the default with the owner's yes; its geometry id."""
    from fea.geometry.fixtures import build

    path = str(Path(build("inch_units", folder).step_path).resolve())
    return go(ws, "geometry.import", path=path, limits={"expected_unit": "any", "face_area_mismatch_rel": 0.5}, owner_approved_limits=True).geometry_id


#: Those two limits by the names every answer gives them.
LOOSE_NAMES = ["expected_unit_scale_to_m", "face_area_mismatch_rel"]


def make_shop(folder: Path, names=(*GOOD, *BROKEN)) -> SimpleNamespace:
    """A workspace with the parts imported and the good ones meshed at the quick dial."""
    ws = Workspace(folder / "ws").ensure()
    ids = bring_in(ws, folder, names)
    made = {n: go(ws, "mesh.generate", geometry_id=ids[n], fidelity="quick") for n in names if n in GOOD}
    return SimpleNamespace(ws=ws, ids=ids, made=made, meshes={n: m.mesh_id for n, m in made.items()})


def arrays(shop, part: str):
    """The stored mesh of a part, read back from its file."""
    from fea.core.mesh import Mesh

    return Mesh.load(shop.ws.mesh_dir(shop.meshes[part]) / "mesh.h5")
