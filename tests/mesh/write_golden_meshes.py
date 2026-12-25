"""Write ``golden_meshes.json``: the ids and array hashes that hold old recipes to the meshes they always gave.

Run it from the project folder when Gmsh or pytetwild is changed on purpose, and commit the new file with the upgrade:

    python tests/mesh/write_golden_meshes.py            compares, and writes nothing
    python tests/mesh/write_golden_meshes.py --write    writes the file for the installed versions

With the versions of the stored file, other ids or hashes mean that a change of this project gives stored recipes another
mesh. That is a fault, unless it is wanted: then ``--write --same-versions`` is needed, and the commit says why.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

HERE = Path(__file__).resolve().parent
FILE = HERE / "golden_meshes.json"
#: One recipe with the size left open, one with a size, one with a smaller size on a face.
RECIPES: dict[str, tuple[str, dict[str, Any]]] = {
    "plate_default": ("plate", {"fidelity": "quick"}),
    "tube_sized": ("tube", {"size": 0.005}),
    "l_refined": ("l", {"size": 0.006, "refinements": [{"faces": {"by": "id", "ids": [1]}, "size": 0.002}]}),
}
#: The fallback mesher gives another mesh each time, so only its ids are held: without an envelope and with one, in m.
TETWILD_SIZE, TETWILD_ENVELOPES = 0.005, {"default": None, "envelope": 2e-5}
MESHERS = ("gmsh", "pytetwild")


def versions() -> dict[str, str]:
    return {name: importlib.metadata.version(name) for name in MESHERS}


def arrays_hash(mesh) -> str:
    h = hashlib.sha256()
    for name in ("nodes", "tets", "tet_body", "tris", "tri_face", "tri_tet", "tri_local"):
        a = getattr(mesh, name)
        h.update(f"{name}{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def gmsh_entry(name: str) -> dict[str, Any]:
    """What the file holds of one recipe, worked out now."""
    import test_gmsh_parts as parts

    from fea.core.study import MeshRecipe
    from fea.mesh.generate import generate_mesh, mesh_id_for
    from fea.mesh.recipes import resolve_recipe

    part, given = RECIPES[name]
    model, recipe = parts.model(part), MeshRecipe.model_validate(given)
    resolved, mesh = resolve_recipe(model, recipe), generate_mesh(model, recipe)
    return {"part": part, "recipe": given, "mesh_id": mesh_id_for(model, resolved), "arrays": arrays_hash(mesh),
            "resolved": hashlib.sha256(json.dumps(resolved.model_dump(mode="json"), sort_keys=True).encode()).hexdigest(), "n_tets": mesh.n_tets}


def tetwild_id(recipe, envelope: float | None) -> str:
    """The id that the fTetWild path gives to a recipe on the tube, read before it meshes."""
    import test_gmsh_parts as parts

    import fea.commands._meshmake as make
    from fea.mesh.recipes import resolve_recipe

    class Stop(Exception):
        pass

    seen, real, model = [], make.content_id, parts.model("tube")

    def spy(prefix, inputs):
        seen.append(real(prefix, inputs))
        raise Stop

    with mock.patch.object(make, "content_id", spy):
        try:
            make.run_tetwild(SimpleNamespace(), model, recipe, resolve_recipe(model, recipe), envelope=envelope, timeout=None, reuse=True, start=0.0)
        except Stop:
            pass
    return seen[0]


def golden() -> dict[str, Any]:
    from fea.core.study import MeshRecipe

    installed = versions()
    return {"gmsh": installed["gmsh"], "meshes": {name: gmsh_entry(name) for name in RECIPES}, "pytetwild": installed["pytetwild"],
            "tetwild": {name: tetwild_id(MeshRecipe(size=TETWILD_SIZE), envelope) for name, envelope in TETWILD_ENVELOPES.items()}}


def main(argv: list[str] | None = None, file: Path = FILE) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the file")
    parser.add_argument("--same-versions", action="store_true", help="write it although the meshers did not change")
    args = parser.parse_args(argv)
    old = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    new = golden()
    if new == old:
        print("the stored meshes are those of today")
        return 0
    changed = [n for n in MESHERS if new[n] != old.get(n)]
    print("changed versions: " + (", ".join(f"{n} {old.get(n)} -> {new[n]}" for n in changed) or "none"))
    for kind in ("meshes", "tetwild"):
        for name, value in new[kind].items():
            if value != old.get(kind, {}).get(name):
                print(f"{kind}/{name} differs")
    if not args.write:
        return 1
    if not changed and not args.same_versions:
        print("nothing written: the meshers are the same, so a change of this project gives old recipes other meshes")
        return 1
    file.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"written: {file.name}")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE)]
    sys.exit(main())
