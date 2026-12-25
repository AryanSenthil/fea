"""Whether the files of the program were edited after this process loaded them.

Python reads a module once. The engine and its workers live for days, so a constant changed in the source acts only after a restart.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

__all__ = ["changed_since_start"]


def _process_start() -> float:
    """When this process started, s since the epoch; the time of this import where the system does not say."""
    try:
        import psutil

        return float(psutil.Process().create_time())
    except Exception:  # a missing counter must not stop a run
        return time.time()


#: Files with a later time of change than this may differ from what is in memory.
STARTED = _process_start()


def changed_since_start(package: str = "fea", since: float | None = None) -> list[str]:
    """The loaded modules of ``package`` whose source file was changed after this process started, by name, sorted.

    A file edited after the start and loaded only then is named too: the time of loading is not known.
    """
    since = STARTED if since is None else since
    out = []
    for name, module in list(sys.modules.items()):
        if name != package and not name.startswith(package + "."):
            continue
        file = getattr(module, "__file__", None)
        try:
            if file and Path(file).stat().st_mtime > since:
                out.append(name)
        except OSError:  # a file that is gone says nothing about its content
            continue
    return sorted(out)
