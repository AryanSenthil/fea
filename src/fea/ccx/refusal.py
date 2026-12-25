"""A refusal of the CalculiX path: what it cannot do with a study, with the stable code and the hint the run raises with.

The step writers (``fea.ccx.steps_linear``, ``fea.ccx.steps_nonlinear``) and the contact writer (``fea.ccx.contact``)
each have a function ``refused`` that lists the refusals of one study without writing anything. A writer raises the
first of its own list (``raise_first``), and ``fea.ccx.solve.refusals`` returns the lists, so the answer before a run
and the refusal in the run come from the same lines.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from fea.core.errors import NotSupportedError

#: Code of the refusal a step writer raises when it is handed a study that another writer owns. It says nothing about
#: the study: ``fea.ccx.solve`` picks the writer by the study type, so a run never meets it.
WRONG_WRITER = "ccx_wrong_step_writer"


class Refusal(str):
    """One refusal in plain words. The text is the message of the error; ``code`` and ``hint`` are those of the error."""

    code: str
    hint: str | None

    def __new__(cls, text: str, *, code: str, hint: str | None = None) -> Refusal:
        self = super().__new__(cls, text)
        self.code, self.hint = code, hint
        return self

    def __getnewargs_ex__(self) -> tuple[tuple[str], dict[str, Any]]:  # a copy keeps the code and the hint
        return (str(self),), {"code": self.code, "hint": self.hint}

    def error(self) -> NotSupportedError:
        """The error a writer raises for this refusal."""
        return NotSupportedError(str(self), code=self.code, hint=self.hint)


def raise_first(refusals: Iterable[Refusal]) -> None:
    """Raise the first refusal of the list; return when it is empty."""
    for refusal in refusals:
        raise refusal.error()


__all__ = ["WRONG_WRITER", "Refusal", "raise_first"]
