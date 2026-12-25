"""Delete a folder with read-only files in it, and change nothing outside it.

``shutil.rmtree`` stops at a read-only file on Windows. The usual remedy, making the file writable first, is wrong for a
hard link: the attribute belongs to the file and not to the name, so a file outside the folder that has a second name in
it would lose its write protection. Here the name is deleted and the attribute is left alone.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import shutil
import stat
import sys
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

__all__ = ["delete_tree"]

_DELETE = 0x00010000  # the right to delete, and nothing else
_SHARE_ALL = 0x7
_OPEN_EXISTING = 3
_FLAG_OPEN_REPARSE_POINT = 0x00200000  # a link itself, not what it points to
_FLAG_BACKUP_SEMANTICS = 0x02000000  # needed for a link to a folder
_FILE_DISPOSITION_INFO_EX = 21
_DISPOSITION_DELETE = 0x1
_DISPOSITION_POSIX = 0x2  # the name is gone at once, also while a program has the file open for sharing
_DISPOSITION_IGNORE_READONLY = 0x10


def _delete_name(path: str | os.PathLike[str]) -> None:
    """Delete one name of a file, read-only or not, without touching the file's attributes (Windows). Raises ``OSError``."""
    from fea.engine.affinity import _close, _kernel32

    k32 = _kernel32()
    handle = k32.CreateFileW(os.fspath(path), _DELETE, _SHARE_ALL, None, _OPEN_EXISTING, _FLAG_OPEN_REPARSE_POINT | _FLAG_BACKUP_SEMANTICS, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        flags = ctypes.c_uint32(_DISPOSITION_DELETE | _DISPOSITION_POSIX | _DISPOSITION_IGNORE_READONLY)
        if not k32.SetFileInformationByHandle(handle, _FILE_DISPOSITION_INFO_EX, ctypes.byref(flags), ctypes.sizeof(flags)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        _close(handle)


def _again(function: Callable[..., Any], path: str, exc: BaseException) -> None:
    """Second try at what ``rmtree`` could not delete. What still does not go stays, and the caller sees that it is there."""
    with contextlib.suppress(OSError):
        about = os.lstat(path)
        if stat.S_ISDIR(about.st_mode) and not os.path.isjunction(path):
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)  # a folder has one name, and it is inside the tree
            function(path)
            return
        if sys.platform == "win32":
            try:
                _delete_name(path)
                return
            except OSError as why:  # a file system that does not know this way (a network drive, a USB stick)
                log.debug("could not delete %s by its handle: %s", path, why)
            if about.st_nlink > 1 or not stat.S_ISREG(about.st_mode):
                return  # making it writable would change a file that has a name elsewhere
            os.chmod(path, stat.S_IWRITE)
        function(path)


def delete_tree(folder: str | os.PathLike[str]) -> bool:
    """Delete a folder and everything in it, read-only files too; True when nothing is left.

    A link or a junction in it, or in its place, is removed itself and what it points to stays. A file that has another
    name elsewhere keeps that name, its content and its attributes.
    """
    path = os.fspath(folder)
    if os.path.islink(path) or os.path.isjunction(path):
        try:
            os.unlink(path)
        except OSError as exc:
            _again(os.unlink, path, exc)
    else:
        shutil.rmtree(path, onexc=_again)  # does not go through links or junctions
    return not os.path.lexists(path)
