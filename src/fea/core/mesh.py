"""The mesh every engine shares: 10-node tetrahedra (TET10) with 6-node boundary triangles.

Conventions (do not change without changing every engine):

* Coordinates are metres, float64.
* ``tets`` uses the VTK_QUADRATIC_TETRA order, which is also the CalculiX/Abaqus C3D10 order:
  corners 0-3, then mid-edge nodes 4:(0,1) 5:(1,2) 6:(0,2) 7:(0,3) 8:(1,3) 9:(2,3).
  Gmsh's order differs: it swaps nodes 8 and 9.
* Corner ordering is right-handed: ``det[x1-x0, x2-x0, x3-x0] > 0``.
* ``tris`` uses the VTK_QUADRATIC_TRIANGLE order: corners 0-2, then 3:(0,1) 4:(1,2) 5:(2,0).
  A boundary triangle's normal ``(x1-x0) x (x2-x0)`` points out of its parent tetrahedron.
* Local face ``k`` (0-based) of a tetrahedron is CalculiX face ``S(k+1)``; see ``TET_FACES``.
* ``tri_face`` holds the CAD face id (1-based, as in ``GeometryModel.faces``); ``tet_body`` the body id.
* ``tris`` is not only the outer skin. Where two bodies touch and the mesh is conformal, every interface
  triangle appears twice, once per side, each with its own body's CAD face id, its parent tetrahedron in that
  body and its normal pointing out of that body; ``meta["interfaces"]`` lists the ``[face_a, face_b]`` pairs.
  A face glued in the CAD file (one id, two solids) appears once, on the lower body id, and is listed in
  ``meta["shared_faces"]``. Code that wants the outer skin (a viewer, convection on "all outside faces")
  must leave out the faces named in those two lists.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fea.core.errors import MeshError

FORMAT_VERSION = 1

_ARRAY_NAMES = ("nodes", "tets", "tet_body", "tris", "tri_face", "tri_tet", "tri_local")
#: Tries and pause for moving a finished mesh file into place (Windows refuses while a scanner holds the file).
_REPLACE_ATTEMPTS = 10
_REPLACE_PAUSE_S = 0.1


def _whole(name: str, values, dtype) -> np.ndarray:
    """``values`` as a contiguous integer array of ``dtype``, refusing numbers the conversion would change.

    A plain cast cuts 3.9 down to 3 and wraps 256 round to 0 in int8 (or 2**32 + 5 to 5 in int32), which turns a
    wrong index into a valid-looking one.
    """
    a = np.asarray(values)
    if a.size and a.dtype != dtype:
        info = np.iinfo(dtype)
        if a.dtype.kind == "f":
            exact = bool(np.isfinite(a).all()) and bool((a == np.rint(a)).all())
        else:
            exact = a.dtype.kind in "iub"
        if not exact or a.min() < info.min or a.max() > info.max:
            raise MeshError(f"{name} holds values that are not whole numbers or do not fit {np.dtype(dtype).name}",
                            code="bad_index_array", hint="indices and ids are whole numbers; node and element numbers start at 0")
    return np.ascontiguousarray(a, dtype=dtype)


def _replace(src: Path, dst: Path) -> None:
    """``os.replace`` with a short retry for a passing Windows sharing violation."""
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(_REPLACE_PAUSE_S)

#: Local corner pairs of the six mid-edge nodes 4..9.
TET_EDGES = np.array([(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)], dtype=np.int64)

#: Local node indices of the four TRI6 faces, outward-oriented. Row k is CalculiX face S(k+1).
TET_FACES = np.array(
    [
        (0, 2, 1, 6, 5, 4),  # S1: corners 0,1,2
        (0, 1, 3, 4, 8, 7),  # S2: corners 0,1,3
        (1, 2, 3, 5, 9, 8),  # S3: corners 1,2,3
        (0, 3, 2, 7, 9, 6),  # S4: corners 0,2,3
    ],
    dtype=np.int64,
)

#: Gmsh TET10 (element type 11) -> this order: ``tets = gmsh_tets[:, GMSH_TO_VTK_TET10]``.
GMSH_TO_VTK_TET10 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 8], dtype=np.int64)

VTK_QUADRATIC_TETRA = 24
VTK_QUADRATIC_TRIANGLE = 22


@dataclass(eq=False)
class Mesh:
    """A TET10 volume mesh with its tagged TRI6 surface."""

    nodes: np.ndarray  # (n_nodes, 3) float64, metres
    tets: np.ndarray  # (n_tets, 10) int32
    tet_body: np.ndarray  # (n_tets,) int32, body id, 1-based
    tris: np.ndarray  # (n_tris, 6) int32, tagged surface triangles
    tri_face: np.ndarray  # (n_tris,) int32, CAD face id, 1-based
    tri_tet: np.ndarray  # (n_tris,) int32, parent tetrahedron
    tri_local: np.ndarray  # (n_tris,) int8, local face 0..3 of the parent (row of TET_FACES)
    meta: dict[str, Any] = field(default_factory=dict)  # JSON-safe: mesher, recipe, quality, hashes

    def __post_init__(self) -> None:
        self.nodes = np.ascontiguousarray(self.nodes, dtype=np.float64)
        self.tets = _whole("tets", self.tets, np.int32)
        self.tet_body = _whole("tet_body", self.tet_body, np.int32)
        self.tris = _whole("tris", self.tris, np.int32).reshape(-1, 6)
        self.tri_face = _whole("tri_face", self.tri_face, np.int32)
        self.tri_tet = _whole("tri_tet", self.tri_tet, np.int32)
        self.tri_local = _whole("tri_local", self.tri_local, np.int8)

    # ------------------------------------------------------------------ sizes
    @property
    def n_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def n_tets(self) -> int:
        return int(self.tets.shape[0])

    @property
    def n_tris(self) -> int:
        return int(self.tris.shape[0])

    @property
    def n_dof(self) -> int:
        """Structural degrees of freedom (3 per node)."""
        return 3 * self.n_nodes

    # ---------------------------------------------------------------- queries
    def face_ids(self) -> np.ndarray:
        return np.unique(self.tri_face)

    def body_ids(self) -> np.ndarray:
        return np.unique(self.tet_body)

    def face_tris(self, face_ids) -> np.ndarray:
        """Indices into ``tris`` of every triangle on the given CAD faces."""
        ids = np.atleast_1d(_whole("face ids", face_ids, np.int32))
        idx = np.flatnonzero(np.isin(self.tri_face, ids))
        missing = np.setdiff1d(ids, self.tri_face)
        if missing.size:
            raise MeshError(f"the mesh has no triangles on face(s) {missing.tolist()}", code="unknown_face")
        return idx

    def face_nodes(self, face_ids) -> np.ndarray:
        """Sorted unique node indices on the given CAD faces."""
        return np.unique(self.tris[self.face_tris(face_ids)])

    def body_tets(self, body_ids) -> np.ndarray:
        ids = np.atleast_1d(_whole("body ids", body_ids, np.int32))
        return np.flatnonzero(np.isin(self.tet_body, ids))

    def corner_volumes(self) -> np.ndarray:
        """Signed volume of each tetrahedron from its corner nodes (exact for straight edges)."""
        x = self.nodes[self.tets[:, :4]]
        return np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) / 6.0

    def tri_areas_normals(self, tri_idx=None) -> tuple[np.ndarray, np.ndarray]:
        """Flat-triangle area and unit outward normal from the corner nodes."""
        tris = self.tris if tri_idx is None else self.tris[tri_idx]
        x = self.nodes[tris[:, :3]]
        n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        twice = np.linalg.norm(n, axis=1)
        return 0.5 * twice, n / np.where(twice > 0, twice, 1.0)[:, None]

    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        return self.nodes.min(axis=0), self.nodes.max(axis=0)

    # ------------------------------------------------------------- validation
    def validate(self) -> None:
        """Raise ``MeshError`` if the arrays break the conventions above.

        Element shape is checked at the corners only (right-handed, not flat). A curved element can still fold
        between its corners: the mesh quality gate (``fea.mesh.quality``) owns that check.
        """
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3:
            raise MeshError("nodes must have shape (n, 3)")
        if self.tets.ndim != 2 or self.tets.shape[1] != 10:
            raise MeshError("tets must have shape (n, 10)")
        if self.tet_body.shape != (self.n_tets,) or not (self.tri_face.shape == self.tri_tet.shape == self.tri_local.shape == (self.n_tris,)):
            raise MeshError("tag arrays do not match the element counts (each is one-dimensional, one entry per element)")
        if (self.n_tets and self.tet_body.min() < 1) or (self.n_tris and self.tri_face.min() < 1):
            raise MeshError("body and CAD face ids start at 1; tet_body or tri_face holds a smaller id", code="bad_tag")
        if self.n_tets and (self.tets.min() < 0 or self.tets.max() >= self.n_nodes):
            raise MeshError("tets reference nodes that do not exist")
        if self.n_tris and (self.tris.min() < 0 or self.tris.max() >= self.n_nodes):
            raise MeshError("tris reference nodes that do not exist")
        if not np.isfinite(self.nodes).all():
            raise MeshError("node coordinates contain NaN or infinity")
        vol = self.corner_volumes()
        if self.n_tets and vol.min() <= 0.0:
            raise MeshError(f"{int((vol <= 0).sum())} tetrahedra are inverted or flat", code="inverted_elements")
        if self.n_tris:
            if self.tri_tet.min() < 0 or self.tri_tet.max() >= self.n_tets or self.tri_local.min() < 0 or self.tri_local.max() > 3:
                raise MeshError("tri_tet or tri_local is out of range")
            expect = self.tets[self.tri_tet[:, None], TET_FACES[self.tri_local]]
            if not np.array_equal(expect, self.tris):
                raise MeshError("tris do not match the faces of their parent tetrahedra", code="face_mismatch")
            sides = self.tri_tet.astype(np.int64) * 4 + self.tri_local
            if np.unique(sides).size != sides.size:
                # the same side of the same tetrahedron listed twice: its area, and any load on it, would count double
                raise MeshError(f"{sides.size - np.unique(sides).size} surface triangles are listed more than once",
                                code="duplicate_faces")

    # -------------------------------------------------------------------- I/O
    def content_hash(self) -> str:
        h = hashlib.sha256()
        for a in (self.nodes, self.tets, self.tet_body, self.tris, self.tri_face):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()

    def save(self, path: str | Path) -> Path:
        """Write the mesh to HDF5 (gzip). Layout: one dataset per array, ``meta_json`` attribute.

        The file is written beside ``path`` and moved into place when complete, so a save that fails (a ``meta``
        that is not JSON-safe, a full disk) leaves a mesh that was already there untouched.
        """
        import h5py

        path = Path(path)
        meta_json = json.dumps(self.meta)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            with h5py.File(tmp, "w") as f:
                f.attrs["format"] = "fea-mesh"
                f.attrs["format_version"] = FORMAT_VERSION
                f.attrs["meta_json"] = meta_json
                f.attrs["content_hash"] = self.content_hash()
                for name in _ARRAY_NAMES:
                    f.create_dataset(name, data=getattr(self, name), compression="gzip", compression_opts=4, shuffle=True)
            _replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Mesh:
        """Read a mesh written by ``save``. A file from a newer format, with an array missing, or whose arrays no
        longer match the content hash recorded when it was written raises ``MeshError``."""
        import h5py

        damaged = "generate the mesh again without reusing the stored one"
        try:
            f = h5py.File(Path(path), "r")
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise MeshError(f"{path} cannot be read as an HDF5 file: {exc}", code="mesh_file_damaged", hint=damaged) from exc
        try:
            with f:
                if f.attrs.get("format") != "fea-mesh":
                    raise MeshError(f"{path} is not an fea mesh file")
                version = int(f.attrs.get("format_version", FORMAT_VERSION))
                if version > FORMAT_VERSION:
                    raise MeshError(f"{path} was written in mesh format {version}; this build reads up to {FORMAT_VERSION}",
                                    code="mesh_format_newer", hint="update fea, or generate the mesh again")
                missing = [name for name in _ARRAY_NAMES if name not in f]
                if missing:
                    raise MeshError(f"{path} has no {', '.join(missing)}", code="mesh_file_damaged", hint=damaged)
                arrays = {name: f[name][...] for name in _ARRAY_NAMES}
                meta = json.loads(f.attrs.get("meta_json", "{}"))
                recorded = f.attrs.get("content_hash")
        except MeshError:
            raise
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            # how h5py reports a file whose inside is damaged (a link, a header or a chunk that no longer reads),
            # and a record that is not JSON
            raise MeshError(f"{path} cannot be read: {exc}", code="mesh_file_damaged", hint=damaged) from exc
        mesh = cls(meta=meta, **arrays)
        if isinstance(recorded, bytes):
            recorded = recorded.decode("ascii", "replace")
        if recorded is not None:
            # The recorded hash covers nodes, tets, tet_body, tris and tri_face. The other two arrays follow from
            # those (each triangle is one face of its parent), so that is how they are checked.
            if mesh.content_hash() != str(recorded) or not _parents_match(mesh):
                raise MeshError(f"{path} does not match what was recorded when it was written: the file was changed "
                                "or damaged afterwards", code="mesh_file_damaged", hint=damaged)
        return mesh


def _parents_match(mesh: Mesh) -> bool:
    """True when ``tri_tet`` and ``tri_local`` name, for every triangle, the tetrahedron face that carries it."""
    n = mesh.n_tris
    if mesh.tri_tet.shape != (n,) or mesh.tri_local.shape != (n,):
        return False
    if not n:
        return True
    if mesh.tets.ndim != 2 or mesh.tets.shape[1] != 10:
        return False
    if mesh.tri_tet.min() < 0 or mesh.tri_tet.max() >= mesh.n_tets or mesh.tri_local.min() < 0 or mesh.tri_local.max() > 3:
        return False
    return bool(np.array_equal(mesh.tets[mesh.tri_tet[:, None], TET_FACES[mesh.tri_local]], mesh.tris))


def boundary_tris(tets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the faces that belong to exactly one tetrahedron.

    Returns ``(tris, tri_tet, tri_local)`` in the conventions of :class:`Mesh`.
    """
    tets = np.asarray(tets)
    n = tets.shape[0]
    corner_sets = np.sort(tets[:, TET_FACES[:, :3]], axis=2).reshape(-1, 3)  # (4n, 3)
    _, inverse, counts = np.unique(corner_sets, axis=0, return_inverse=True, return_counts=True)
    on_boundary = counts[inverse.reshape(-1)] == 1
    flat = np.flatnonzero(on_boundary)
    tri_tet, tri_local = flat // 4, flat % 4
    tris = tets[tri_tet[:, None], TET_FACES[tri_local]]
    assert tris.shape[0] <= 4 * n
    return tris.astype(np.int32), tri_tet.astype(np.int32), tri_local.astype(np.int8)
