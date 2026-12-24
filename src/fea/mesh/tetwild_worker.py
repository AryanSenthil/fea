"""fTetWild in its own process: read a surface and a job, mesh it, write the finished ``Mesh``.

``fea.mesh.tetwild.generate_mesh_tetwild`` starts this file with the run's own folder as the current
folder, because the fTetWild binary writes a file (``__tracked_surface.stl``) wherever it is started. A
separate process also contains a crash of that binary and can be killed to cancel.

Files in the run folder (all lengths in metres):

* ``job.json``: the resolved settings, see ``fea.mesh.tetwild._job``.
* ``surface.h5``: the input ``Tessellation`` (``write_surface`` and ``read_surface``).
* ``mesh.h5``: the result, written by ``Mesh.save`` with its full ``meta`` (warnings included).
* ``report.json``: ``{"ok", "error": {"type", "code", "message", "hint", "details"}, "loaded", "seconds"}``.

Progress goes to stdout as lines holding ``PROTOCOL_PREFIX`` followed by one JSON object. The worker loads
NumPy, SciPy, h5py and pytetwild (which brings PyVista and VTK). It loads neither gmsh nor OCP: the
caller tessellates the CAD shape.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fea.mesh.surface import Tessellation

PROTOCOL_PREFIX = "@@fea-tetwild "
JOB_FILE, SURFACE_FILE, MESH_FILE, REPORT_FILE = "job.json", "surface.h5", "mesh.h5", "report.json"
#: Libraries whose presence in the worker the report lists (gmsh and OCP must not be there).
_WATCHED = ("OCP", "gmsh", "pytetwild", "pyvista", "scipy", "warp", "cupy")


# ------------------------------------------------------------------ surface files
def write_surface(path: str | Path, tess: Tessellation) -> None:
    """Write a ``Tessellation`` to HDF5, uncompressed."""
    import h5py
    import numpy as np

    with h5py.File(path, "w") as f:
        f.attrs["format"] = "fea-surface"
        f.attrs["n_faces"] = tess.n_faces
        f.attrs["welded"] = tess.welded
        f.attrs["meta_json"] = json.dumps(tess.meta)
        if tess.deflection is not None:
            f.attrs["deflection"] = tess.deflection
        for name in ("vertices", "triangles", "tri_face"):
            f[name] = getattr(tess, name)
        f["body_size"] = np.array([len(b) for b in tess.body_faces], dtype=np.int64)
        f["body_faces"] = np.concatenate(tess.body_faces)
        f["body_face_signs"] = np.concatenate(tess.body_face_signs)
        for name in ("face_area_cad", "body_volume_cad"):
            if getattr(tess, name) is not None:
                f[name] = np.asarray(getattr(tess, name), dtype=np.float64)


def read_surface(path: str | Path) -> Tessellation:
    """Read a ``Tessellation`` written by ``write_surface``."""
    import h5py
    import numpy as np

    from fea.mesh.surface import Tessellation

    with h5py.File(path, "r") as f:
        split = np.cumsum(f["body_size"][...])[:-1]
        return Tessellation(
            vertices=f["vertices"][...], triangles=f["triangles"][...], tri_face=f["tri_face"][...],
            n_faces=int(f.attrs["n_faces"]),
            body_faces=np.split(f["body_faces"][...], split),
            body_face_signs=np.split(f["body_face_signs"][...], split),
            face_area_cad=f["face_area_cad"][...] if "face_area_cad" in f else None,
            body_volume_cad=f["body_volume_cad"][...] if "body_volume_cad" in f else None,
            deflection=float(f.attrs["deflection"]) if "deflection" in f.attrs else None,
            welded=bool(f.attrs["welded"]),
            meta=json.loads(f.attrs["meta_json"]),
        )


# ------------------------------------------------------------------------ the process
def emit(fraction: float, message: str) -> None:
    """Report progress to the parent."""
    sys.stdout.write(PROTOCOL_PREFIX + json.dumps({"fraction": fraction, "message": message}) + "\n")
    sys.stdout.flush()


def _no_crash_dialog() -> None:
    """Make a crash end the process at once instead of waiting on a Windows error dialog."""
    if os.name == "nt":
        import ctypes

        # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)


def _describe(exc: BaseException) -> dict[str, Any]:
    """An exception as data: an engine error keeps its type, code, hint and details."""
    from fea.core.errors import FeaError

    if isinstance(exc, FeaError):
        return {"type": type(exc).__name__, **exc.to_dict()}
    code = "mesh_out_of_memory" if isinstance(exc, MemoryError) else "tetwild_worker_error"
    return {"type": "MeshError", "code": code, "message": f"the fTetWild worker failed: {type(exc).__name__}: {exc}",
            "details": {"traceback": traceback.format_exc()}}


def main(argv: list[str] | None = None) -> int:
    """Entry point: ``tetwild_worker job.json``. Exit code 0 on success, 1 on a failure told in the report."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.stderr.write("usage: python tetwild_worker.py job.json\n")
        return 2
    started = time.perf_counter()
    _no_crash_dialog()
    sys.stdout.reconfigure(encoding="utf-8")
    emit(0.02, "starting fTetWild")
    folder = Path(args[0]).resolve().parent
    report: dict[str, Any] = {"ok": False}
    try:
        from fea.mesh.tetwild import _mesh_surface

        job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        mesh = _mesh_surface(read_surface(folder / SURFACE_FILE), job, emit)
        emit(0.97, "saving the mesh")
        mesh.save(folder / MESH_FILE)
        report["ok"] = True
    except Exception as exc:  # noqa: BLE001 - every failure goes to the parent as data
        report["error"] = _describe(exc)
    report["loaded"] = [name for name in _WATCHED if name in sys.modules]
    report["seconds"] = round(time.perf_counter() - started, 6)
    (folder / REPORT_FILE).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    # The parent starts Python isolated (-I); use the source tree this file belongs to, as the parent does.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)  # every file is closed; do not let VTK's or fTetWild's shutdown code fail a finished mesh
