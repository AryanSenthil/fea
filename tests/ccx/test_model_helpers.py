"""Helpers for the model-writer and runner tests (no tests here).

An independent reader of the deck text (following the CalculiX rules in the 2.24 manual, section 7), meshes
built from ``box_mesh``, and small readers of the ``.dat`` and MultiSolver ``.json`` prints.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np

from fea.core.config import settings
from fea.core.mesh import Mesh, boundary_tris
from fea.core.testing import box_mesh

RUN_ROOT = settings().root / "scratch" / "ccx_model" / "runs"
CCX_THREADS = 4  # threads per CalculiX run in tests


def run_dir(name: str) -> Path:
    """An empty folder for one test run under scratch/ccx_model/runs."""
    path = RUN_ROOT / name
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


# ----------------------------------------------------------------------------------- deck reader
def parse_deck(text: str) -> dict:
    """Read the model part of a deck the way CalculiX does: blanks dropped, upper case, comma fields."""
    out: dict = {"nodes": {}, "elements": {}, "element_type": {}, "nsets": {}, "elsets": {}, "surfaces": {},
                 "materials": {}, "sections": [], "long_lines": [], "long_reals": [], "set_line_entries": 0}
    keyword, params, current = None, {}, None
    for raw in text.splitlines():
        if len(raw) > 132:
            out["long_lines"].append(raw)
        line = raw.replace(" ", "").replace("\t", "")
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            parts = line.upper().split(",")
            keyword = parts[0]
            params = {}
            for p in parts[1:]:
                k, _, v = p.partition("=")
                params[k] = v
            if keyword == "*NODE":
                current = params.get("NSET")
                if current:
                    out["nsets"].setdefault(current, [])
            elif keyword == "*ELEMENT":
                current = params.get("ELSET")
                if current:
                    out["elsets"].setdefault(current, [])
            elif keyword == "*NSET":
                current = params["NSET"]
                out["nsets"].setdefault(current, [])
            elif keyword == "*ELSET":
                current = params["ELSET"]
                out["elsets"].setdefault(current, [])
            elif keyword == "*SURFACE":
                current = params["NAME"]
                out["surfaces"].setdefault(current, [])
            elif keyword == "*MATERIAL":
                current = params["NAME"]
                out["materials"][current] = {}
            elif keyword == "*SOLIDSECTION":
                out["sections"].append((params["ELSET"], params["MATERIAL"]))
            elif keyword in ("*ELASTIC", "*DENSITY", "*EXPANSION", "*CONDUCTIVITY", "*SPECIFICHEAT", "*PLASTIC"):
                out["materials"][current][keyword] = {"params": params, "rows": []}
            elif keyword == "*STEP":
                break
            continue
        fields = line.split(",")
        if keyword == "*NODE":
            nid = int(fields[0])
            for f in fields[1:]:
                if len(f) > 20:
                    out["long_reals"].append(f)
            out["nodes"][nid] = [float(f) for f in fields[1:4]]
            if current:
                out["nsets"][current].append(nid)
        elif keyword == "*ELEMENT":
            eid = int(fields[0])
            out["elements"][eid] = [int(f) for f in fields[1:]]
            out["element_type"][eid] = params["TYPE"]
            if current:
                out["elsets"][current].append(eid)
        elif keyword in ("*NSET", "*ELSET"):
            out["set_line_entries"] = max(out["set_line_entries"], len(fields))
            target = out["nsets" if keyword == "*NSET" else "elsets"]
            for f in fields:
                if f.isdigit():
                    target[current].append(int(f))
                else:
                    target[current].extend(target[f.upper()])
        elif keyword == "*SURFACE":
            out["surfaces"][current].append((int(fields[0]), fields[1].upper()))
        elif keyword in ("*ELASTIC", "*DENSITY", "*EXPANSION", "*CONDUCTIVITY", "*SPECIFICHEAT", "*PLASTIC"):
            for f in fields:
                if len(f) > 20:
                    out["long_reals"].append(f)
            out["materials"][current][keyword]["rows"].append([float(f) for f in fields if f])
    return out


# ---------------------------------------------------------------------------------------- meshes
def two_body_mesh(split: float = 0.5, size=(1.0, 0.1, 0.2), divisions=(3, 2, 2)) -> Mesh:
    """Two ``box_mesh`` blocks joined at x = split, nodes merged (bonded), bodies 1 and 2, faces 1..6 by plane."""
    lx, ly, lz = size
    a = box_mesh((split, ly, lz), divisions, origin=(0.0, 0.0, 0.0), body=1)
    b = box_mesh((lx - split, ly, lz), divisions, origin=(split, 0.0, 0.0), body=2)
    nodes = np.vstack([a.nodes, b.nodes])
    key = np.round(nodes / (1e-9 * max(size)))
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    keep = np.sort(first)
    renumber = np.empty(len(first), dtype=np.int64)
    renumber[np.argsort(first)] = np.arange(len(first))
    new_id = renumber[inverse.reshape(-1)]
    tets = np.vstack([a.tets, b.tets + a.n_nodes])
    tets = new_id[tets]
    nodes = nodes[keep]
    tet_body = np.concatenate([a.tet_body, b.tet_body])
    tris, tri_tet, tri_local = boundary_tris(tets)
    centroid = nodes[tris[:, :3]].mean(axis=1)
    tri_face = np.zeros(len(tris), dtype=np.int32)
    tol = 1e-9 * max(size)
    for axis, length in enumerate(size):
        tri_face[np.abs(centroid[:, axis]) < tol] = 2 * axis + 1
        tri_face[np.abs(centroid[:, axis] - length) < tol] = 2 * axis + 2
    mesh = Mesh(nodes=nodes, tets=tets, tet_body=tet_body, tris=tris, tri_face=tri_face, tri_tet=tri_tet,
                tri_local=tri_local, meta={"mesher": "two_body_mesh"})
    mesh.validate()
    return mesh


def consistent_face_forces(mesh: Mesh, face_id: int, traction: np.ndarray) -> dict[int, np.ndarray]:
    """Nodal forces of a uniform traction on a TET10 face: corners get nothing, each mid-side node a third."""
    out: dict[int, np.ndarray] = {}
    tri = mesh.face_tris(face_id)
    area, _ = mesh.tri_areas_normals(tri)
    for t, a in zip(tri.tolist(), area.tolist(), strict=True):
        for node in mesh.tris[t, 3:].tolist():
            out[node] = out.get(node, np.zeros(3)) + np.asarray(traction) * a / 3.0
    return out


# ---------------------------------------------------------------------------------- result reading
_DAT_HEAD = re.compile(r"^\s*(displacements|stresses|total force|forces)\s.*for set (\S+)", re.I)


def read_dat(path: Path) -> dict[tuple[str, str], np.ndarray]:
    """``.dat`` print blocks of the last time: {(kind, set): rows}. kind is displacements/stresses/total force."""
    out: dict[tuple[str, str], list] = {}
    key = None
    for line in Path(path).read_text().splitlines():
        m = _DAT_HEAD.match(line)
        if m:
            key = (m.group(1).lower(), m.group(2).upper())
            out[key] = []
            continue
        parts = line.split()
        if key and parts:
            try:
                out[key].append([float(p) for p in parts])
            except ValueError:
                key = None
    return {k: np.array(v) for k, v in out.items()}


def read_json(path: Path) -> dict[tuple[str, str], dict]:
    """MultiSolver ``.json`` prints of the last increment: {(set, field): entry}."""
    data = json.loads(Path(path).read_text())
    inc = data["steps"][-1]["increments"][-1]
    out = {}
    for group in ("node_sets", "element_sets"):
        for entry in inc.get(group, {}).values():
            out[(entry["set"], entry["field"])] = entry
    return out


def need_build(build: str) -> None:
    """Skip the calling test when a CalculiX build is not installed (conftest checks only the MultiSolver one)."""
    import pytest

    exe = settings().ccx_multisolver if build == "multisolver" else settings().ccx_conda
    if not exe.is_file():
        pytest.skip(f"CalculiX ({build}) not installed")
