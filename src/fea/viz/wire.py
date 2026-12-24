"""Arguments and results of a picture function as JSON, with every array in one block of shared memory.

Used between ``fea.viz.helper`` (the engine's side) and ``fea.viz.helper_main`` (the process that draws). JSON has no
word for some of the things a picture function takes, so those travel as ``{"$": kind, ...}``: an array (its place in
the block), a path, a tuple, a pydantic model or a dataclass of this project. A mesh is a dataclass; it is sent once and
named by a token afterwards.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from importlib import import_module
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

__all__ = ["Arrays", "pack", "place", "take", "unpack"]

_KEY = "$"
_ALIGN = 64  # bytes; every array starts at a multiple of this
_PACKAGE = "fea."

#: Where an array lies in the block: element type, shape, first byte.
Arrays = list[dict[str, Any]]


Token = Callable[[Any], str | None]


def pack(value: Any, arrays: list[np.ndarray], token: Token = lambda _: None) -> Any:
    """``value`` as JSON-safe data; arrays are appended to ``arrays`` and named by their position.

    ``token(obj)`` may answer a name for a dataclass object the other side has already; its content is then left out.
    """
    # no inner function here or in ``unpack``: one that calls itself is a reference cycle, which would keep every
    # array alive until the garbage collector runs
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return float(value)  # a NumPy float is one, too; NaN and infinity survive Python's own JSON
    if isinstance(value, Path):
        return {_KEY: "path", "v": str(value)}
    if isinstance(value, tuple):
        return {_KEY: "tuple", "v": [pack(i, arrays, token) for i in value]}
    if isinstance(value, list):
        return [pack(i, arrays, token) for i in value]
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value) and _KEY not in value:
            return {k: pack(v, arrays, token) for k, v in value.items()}
        return {_KEY: "dict", "v": [[pack(k, arrays, token), pack(v, arrays, token)] for k, v in value.items()]}
    if hasattr(value, "model_dump"):
        return {_KEY: "model", "t": _class_name(value), "v": value.model_dump(mode="json", round_trip=True, fallback=_plain)}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        name = token(value)
        if name is not None:
            return {_KEY: "known", "v": name}
        content = {f.name: pack(getattr(value, f.name), arrays, token) for f in dataclasses.fields(value) if f.init}
        return {_KEY: "dataclass", "t": _class_name(value), "v": content}
    if hasattr(value, "__array_interface__") and value.ndim and not value.dtype.hasobject:
        arrays.append(value)
        return {_KEY: "array", "v": len(arrays) - 1}
    if hasattr(value, "item") and getattr(value, "ndim", None) == 0:  # a NumPy number
        return value.item()
    raise TypeError(f"a {type(value).__name__} cannot be sent to the render helper")


def unpack(data: Any, arrays: list[np.ndarray], known: dict[str, Any] | None = None) -> Any:
    """The value ``pack`` was given; ``known`` holds the objects that were sent before, by token."""
    if isinstance(data, list):
        return [unpack(i, arrays, known) for i in data]
    if not isinstance(data, dict):
        return data
    if _KEY not in data:
        return {k: unpack(v, arrays, known) for k, v in data.items()}
    kind, v = data[_KEY], data["v"]
    if kind == "array":
        return arrays[v]
    if kind == "path":
        return Path(v)
    if kind == "tuple":
        return tuple(unpack(i, arrays, known) for i in v)
    if kind == "dict":
        return {unpack(k, arrays, known): unpack(item, arrays, known) for k, item in v}
    if kind == "known":
        return (known or {})[v]
    if kind == "model":
        return _class(data["t"]).model_validate(v, by_alias=True, by_name=True)
    if kind == "dataclass":
        return _class(data["t"])(**{k: unpack(item, arrays, known) for k, item in v.items()})
    raise ValueError(f"unknown kind '{kind}' in a render message")


def place(arrays: list[np.ndarray]) -> tuple[SharedMemory | None, Arrays]:
    """Copy the arrays into one new block of shared memory; the caller closes it when the other side has answered."""
    import numpy as np

    where: Arrays = []
    end = 0
    for a in arrays:
        where.append({"dtype": a.dtype.str, "shape": list(a.shape), "at": end})
        end += math.ceil(a.nbytes / _ALIGN) * _ALIGN
    if not arrays:
        return None, where
    block = SharedMemory(create=True, size=max(end, 1))
    for a, w in zip(arrays, where, strict=True):
        view = np.ndarray(a.shape, dtype=a.dtype, buffer=block.buf, offset=w["at"])
        view[...] = a
        del view  # the block cannot be closed while a view of it lives
    return block, where


def take(block: str | None, where: Arrays) -> list[np.ndarray]:
    """Own copies of the arrays in a block another process made."""
    import numpy as np

    if block is None:
        return []
    memory = SharedMemory(name=block, track=False)
    try:
        return [np.ndarray(w["shape"], dtype=w["dtype"], buffer=memory.buf, offset=w["at"]).copy() for w in where]
    finally:
        memory.close()


def _plain(x: Any) -> Any:
    return x.tolist() if hasattr(x, "tolist") else str(x)


def _class_name(x: Any) -> str:
    cls = type(x)
    if not cls.__module__.startswith(_PACKAGE):
        raise TypeError(f"a {cls.__module__}.{cls.__qualname__} cannot be sent to the render helper")
    return f"{cls.__module__}:{cls.__qualname__}"


def _class(name: str) -> Any:
    module, _, qualname = name.partition(":")
    if not module.startswith(_PACKAGE):
        raise ValueError(f"'{name}' is not a class of this project")
    return getattr(import_module(module), qualname)
