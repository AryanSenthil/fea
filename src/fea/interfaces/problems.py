"""The hint for a value with a wrong unit, as the command line and HTTP word it (``fea.engine.problems`` finds the unit)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel

from fea.engine.problems import force_note, quantity_at

_CONVERTIBLE = re.compile(r"convertible to (\S+)")


def unit_hint(model: type[BaseModel] | None, loc: Iterable[Any], message: str, field: str) -> str:
    """What to write in ``field``, whose value had a wrong or unknown unit (``message`` says what was refused)."""
    found = quantity_at(model, loc)
    named = _CONVERTIBLE.search(message)
    if found:
        hint = f"give {field} as a number in {found[0]} (SI) or as text with a unit convertible to {found[0]}, for example '{found[1]}'"
    elif named:
        hint = f"give {field} as a number in {named[1]} (SI) or as text with a unit convertible to {named[1]}"
    else:
        return f"give {field} as a number in SI units or as text with a unit, for example '2 mm' or '200 GPa'"
    return hint + force_note(found[0] if found else named[1], message)
