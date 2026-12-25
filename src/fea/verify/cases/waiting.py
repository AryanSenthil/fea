"""A closed-form number that no extraction rule can read yet.

A case whose numbers run ahead of the rules is handed to the harness as a ``WaitingCase``: the harness reads the
targets that carry a ``request`` and lists the others as "not run" with what they need. No case of the registry has
one today.
"""

from __future__ import annotations

from pydantic import Field

from fea.core.results import FieldSelection

from .base import Basis, BenchmarkCase, Citation, TargetStatus, Tolerance, _Model


class WaitingTarget(_Model):
    """A target without an extraction rule: see ``Target`` for the fields the two share."""

    name: str = Field(pattern=r"^[A-Za-z0-9_]+$")
    quantity: str
    value: float  # SI
    unit: str
    tolerances: list[Tolerance] = Field(min_length=1)
    status: TargetStatus = "confirmed"
    basis: Basis = "closed_form"
    citation: Citation
    formula: str
    confirmation: str = "closed form evaluated in code and re-evaluated independently in the tests"
    needs: list[str] = Field(min_length=1)  # what is missing, in a word or two each
    request: FieldSelection | None = None  # the request on a result whose answer is this number, when there is one


class WaitingCase(_Model):
    """A benchmark case together with the numbers that wait for a rule."""

    case: BenchmarkCase
    waiting_targets: list[WaitingTarget] = Field(min_length=1)

    @property
    def id(self) -> str:
        return self.case.id
