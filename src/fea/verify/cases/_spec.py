"""Short helpers for writing cases: name selectors, geometry recipes, closed-form targets."""

from __future__ import annotations

from collections.abc import Sequence

from fea.core.geometry import EdgesBetween, FacesByName
from fea.core.study import Frictionless
from fea.verify.analytic import Reference

from .base import Citation, Extraction, GeometryRecipe, Target, Tolerance


def on(*names: str) -> FacesByName:
    """Select faces by the names the STEP file carries."""
    return FacesByName(names=list(names))


def between(a: str, b: str) -> EdgesBetween:
    """The edge where two named faces meet."""
    return EdgesBetween(faces_a=on(a), faces_b=on(b))


def rollers(*names: str) -> list[Frictionless]:
    """One frictionless (zero normal displacement) support per named face."""
    return [Frictionless(faces=on(n)) for n in names]


def recipe(module: str, params: dict[str, float], description: str) -> GeometryRecipe:
    """The recipe of a case module that defines ``build_geometry`` and ``geometry_facts``."""
    return GeometryRecipe(builder=f"{module}:build_geometry", facts=f"{module}:geometry_facts", params=params,
                          description=description)


def cite(ref: Reference) -> Citation:
    """The citation of a closed form in ``fea.verify.analytic``."""
    return Citation(document=ref.citation, access="paid", note=f"closed form evaluated by fea.verify.analytic: {ref.name}")


def closed_form(name: str, quantity: str, extraction: Extraction, value: float, unit: str,
                tolerances: Sequence[Tolerance], citation: Citation, formula: str,
                confirmation: str = "closed form evaluated in code and re-evaluated independently in the tests",
                ) -> Target:
    """A confirmed target whose value is a closed form."""
    return Target(name=name, quantity=quantity, extraction=extraction, value=value, unit=unit,
                  tolerances=list(tolerances), status="confirmed", basis="closed_form", citation=citation,
                  formula=formula, confirmation=confirmation)
