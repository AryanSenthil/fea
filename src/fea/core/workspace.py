"""The on-disk layout of a workspace. The catalog (SQLite) is the system of record; files hold the arrays.

::

    <workspace>/
      catalog.sqlite              jobs, geometry, meshes, studies, results (owned by fea.engine)
      geometry/<geometry_id>/     source.step, model.brep, geometry.json
      meshes/<mesh_id>/           mesh.h5, mesh.json
      studies/<study_id>/         study.json
      results/<result_id>/        result.json, fields.vtkhdf, tables/*.parquet, renders/*.png
      runs/<job_id>/              scratch for one job: solver decks, logs
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fea.core.errors import InputError

#: Characters an id may not contain: path separators, the Windows drive colon and NUL.
_ID_FORBIDDEN = frozenset("/\\:\0")
#: An id as ``new_id`` and ``content_id`` make it: lower-case letters, digits, '_' and '-'.
_ID = re.compile(r"[a-z0-9][a-z0-9_\-]{0,127}")


def is_id(text: Any) -> bool:
    """Whether a text is an id as the stores write them: lower-case letters, digits, '_' and '-', nothing around it."""
    return isinstance(text, str) and bool(_ID.fullmatch(text))


def _plain(item_id: Any) -> bool:
    """Whether a text is one plain folder name."""
    return (
        isinstance(item_id, str)
        and item_id.strip(". ") != ""  # not empty, ".", ".." or blank
        and item_id == item_id.strip()
        and not item_id.endswith(".")  # Windows drops a trailing dot, so "abc." would be the folder "abc"
        and not _ID_FORBIDDEN.intersection(item_id)
    )


def _folder(base: Path, item_id: str) -> Path:
    """``base/item_id``, refusing an id that is not one plain folder name in lower case.

    An id such as ``..\\geometry``, ``D:\\other`` or ``/abs`` would point outside its part of the workspace. One
    with a capital letter would open the folder all the same on Windows, which finds a folder whatever the case of its
    name, while everything that guards an item (what depends on it, which job uses it) compares ids as text.
    """
    if _plain(item_id) and item_id == item_id.lower():
        return base / item_id
    written = item_id.strip().lower() if isinstance(item_id, str) else ""
    if _plain(written):
        raise InputError(f"{item_id!r} is not a valid id: an id is written in lower case, with nothing around it", code="bad_id",
                         hint=f"write '{written}'")
    raise InputError(f"{item_id!r} is not a valid id", code="bad_id",
                     hint="an id is one folder name, such as 'result_3f9a1c2b7d': no slashes, colons or '..'")


@dataclass(frozen=True)
class Workspace:
    root: Path

    def __post_init__(self) -> None:
        # absolute, so a path handed to a worker process means the same folder there
        object.__setattr__(self, "root", Path(self.root).absolute())

    def ensure(self) -> Workspace:
        for name in ("geometry", "meshes", "studies", "results", "runs"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        return self

    @property
    def catalog_path(self) -> Path:
        return self.root / "catalog.sqlite"

    @property
    def lock_path(self) -> Path:
        """Held by the one engine process that serves this workspace."""
        return self.root / "engine.lock"

    def geometry_dir(self, geometry_id: str) -> Path:
        return _folder(self.root / "geometry", geometry_id)

    def mesh_dir(self, mesh_id: str) -> Path:
        return _folder(self.root / "meshes", mesh_id)

    def study_dir(self, study_id: str) -> Path:
        return _folder(self.root / "studies", study_id)

    def result_dir(self, result_id: str) -> Path:
        return _folder(self.root / "results", result_id)

    def run_dir(self, job_id: str) -> Path:
        return _folder(self.root / "runs", job_id)


def new_id(prefix: str) -> str:
    """A short unique id such as ``job_3f9a1c2b7d``."""
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _id_default(value: Any) -> Any:
    """How ``content_id`` reads a value JSON does not know: an array by its exact bytes, anything else by its text."""
    if getattr(value, "shape", ()) and hasattr(value, "tobytes") and hasattr(value, "dtype"):
        # the text of a long array leaves its middle out ("[0 1 2 ... 4999]"), so two arrays would hash alike
        return {"__array__": hashlib.sha256(value.tobytes()).hexdigest(), "dtype": str(value.dtype), "shape": list(value.shape)}
    return str(value)


def content_id(prefix: str, *parts: Any) -> str:
    """A deterministic id from content, so the same input maps to the same cache entry.

    The parts are hashed one after another so that no two part lists give the same bytes: ``(1, 23)`` and
    ``(12, 3)`` differ. Text, lists and dicts are hashed as their JSON text, which ends itself (and is what was
    hashed before, so ids of existing cache entries stay valid); a bare number, true, false or null is closed
    with ``;``; bytes are written with their length in front.
    """
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, (bytes, bytearray, memoryview)):
            raw = bytes(part)
            h.update(b"b%d:" % len(raw))
            h.update(raw)
        else:
            text = json.dumps(part, sort_keys=True, default=_id_default).encode("utf-8")
            h.update(text)
            if text[:1] not in (b'"', b"{", b"["):
                h.update(b";")
    return f"{prefix}_{h.hexdigest()[:12]}"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
