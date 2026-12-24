"""The loads of a stored study in a few words: the line under a picture, a list of results, a critical load.

``study`` is a study as a result stores it (plain data). An item that cannot be read is left out, so an incomplete
study gives a shorter text and never an error. The words and units are those of ``fea.studies.describe``, which the
study commands use, too.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import cache
from typing import Any

__all__ = ["critical_load", "load_text", "main_load"]

#: Which load a one-line text names first: the largest one of the first kind here that the study has.
MAIN_FIRST = ("force", "pressure", "moment", "displacement", "edge_displacement", "initial_velocity", "rigid_wall", "temperature_change", "temperature_linear",
              "temperature_result", "gravity", "heat_flow", "internal_heat", "heat_flux", "fixed_temperature", "convection", "radiation")
#: The number that gives the size of a load of each kind; the others have none to compare.
_SIZE = {"force": "vector", "pressure": "magnitude", "moment": "vector", "temperature_change": "delta", "gravity": "acceleration",
         "heat_flow": "power", "internal_heat": "power", "heat_flux": "flux", "fixed_temperature": "temperature",
         "initial_velocity": "velocity", "rigid_wall": "velocity"}
_UNITS = {"force": "N", "pressure": "Pa", "moment": "N*m", "temperature_change": "K", "gravity": "m/s^2"}
#: Study types whose load is heat, not force.
_HEAT_TYPES = ("thermal", "electronics_cooling")
#: Study types of an event in time, which a start velocity or a moving wall can load by itself.
_EVENT_TYPES = ("dynamic", "quasi_static")
#: Study types that do not use the loads written in them: the frequencies of a modal study are those of the unloaded part.
_UNLOADED_TYPES = ("modal",)
#: Explanations that ``item_text`` adds and one line has no room for.
_TAILS = (", pushing into the part", ", with no net force", ", from the stress-free state")


@cache
def _adapter(key: str) -> Any:
    from pydantic import TypeAdapter

    from fea.core import study as contract

    return TypeAdapter({"loads": contract.Load, "thermal": contract.ThermalCondition, "supports": contract.Support,
                        "initial_velocity": contract.InitialVelocity, "rigid_walls": contract.RigidWall}[key])


def _items(study: Mapping[str, Any], key: str) -> list[Any]:
    """The readable items of one list of the study, as the contract's models."""
    from pydantic import ValidationError

    adapter = _adapter(key)
    out = []
    for raw in study.get(key) or []:
        try:
            out.append(adapter.validate_python(raw))
        except (ValidationError, TypeError):
            continue
    return out


def _moves(support: Any) -> bool:
    """Whether a support prescribes a displacement other than zero, so that it loads the part."""
    return any(getattr(support, name, None) for name in ("ux", "uy", "uz"))


def _acting(study: Mapping[str, Any]) -> list[Any]:
    """Everything that loads the part: heat for a thermal study, else loads and prescribed displacements, with the heat of a
    thermal stress study that solves its own temperatures, and the start velocities and moving walls of an event."""
    kind = study.get("type")
    if kind in _UNLOADED_TYPES:
        return []  # a load written in such a study is not used, so no picture or list may show it as the load of the run
    if kind in _HEAT_TYPES:
        return _items(study, "thermal")
    acting = _items(study, "loads") + [s for s in _items(study, "supports") if _moves(s)]
    if kind == "thermal_stress" and not study.get("temperature_from"):
        acting += _items(study, "thermal")
    if kind in _EVENT_TYPES:
        acting += [v for v in _items(study, "initial_velocity") if any(v.velocity) or any(v.angular_velocity or ())]
        acting += [w for w in _items(study, "rigid_walls") if any(w.velocity)]
    return acting


def _kind(item: Any) -> str:
    """The kind of a load; a start velocity and a wall have no field for it."""
    return getattr(item, "kind", None) or ("rigid_wall" if hasattr(item, "normal") else "initial_velocity")


def _size(item: Any) -> float:
    value = getattr(item, _SIZE.get(_kind(item), ""), 0.0)
    return math.hypot(*value) if isinstance(value, (tuple, list)) else abs(float(value))


def load_text(item: Any) -> str:
    """One load in a few words, e.g. ``'force 500 N in -X on face 4'``."""
    from fea.studies.describe import item_text

    text = item_text(item)
    for tail in _TAILS:
        text = text.replace(tail, "")
    text = text.replace(" spread over ", " on ")
    head, colon, rest = text.partition(": ")
    if colon and " on " not in head:  # 'Force: 500 N ...', but not 'Prescribed displacement on face 4: ux = ...'
        text = f"{head} {rest}"
    return text[:1].lower() + text[1:]


def main_load(study: Mapping[str, Any]) -> str:
    """The main load of a study and how many others there are; '' when it has none (a modal study)."""
    items = _acting(study)
    if not items:
        source = study.get("temperature_from")
        return f"temperatures from result '{source}'" if source else ""
    order = {kind: k for k, kind in enumerate(MAIN_FIRST)}
    main = min(items, key=lambda i: (order.get(_kind(i), len(order)), -_size(i)))
    others = len(items) - 1 + bool(study.get("temperature_from"))
    return load_text(main) + (f" (and {others} more)" if others else "")


def _times(item: Any, factor: float, study: Mapping[str, Any]) -> Any | None:
    """The same load ``factor`` times as large; None for one whose size is not in the study."""
    if item.kind == "temperature_linear":  # it acts by its rise above the stress-free temperature
        start = float(study.get("reference_temperature") or 0.0)
        return item.model_copy(update={"temperature": start + factor * (item.temperature - start), "gradient": tuple(factor * g for g in item.gradient)})
    if item.kind in ("displacement", "edge_displacement"):
        return item.model_copy(update={n: factor * v for n in ("ux", "uy", "uz") if (v := getattr(item, n)) is not None})
    name = _SIZE.get(item.kind)
    if name is None:
        return None
    value = getattr(item, name)
    return item.model_copy(update={name: tuple(factor * c for c in value) if isinstance(value, (tuple, list)) else factor * value})


def _amount(item: Any) -> str:
    """The size and direction of a load without its place, e.g. ``'45.04 kN in -Z'``."""
    from fea.studies.describe import format_direction, format_quantity, format_vector

    kinds = {"pressure": "pressure", "temperature_change": "temperature_delta"}
    if item.kind == "force":
        return format_vector(item.vector, "force")
    if item.kind == "moment":
        return f"{format_quantity(_size(item), 'moment')} about {format_direction(item.vector)}" if any(item.vector) else "0"
    if item.kind == "gravity":
        return format_vector(item.acceleration, "acceleration")
    return format_quantity(getattr(item, _SIZE[item.kind]), kinds[item.kind]) if item.kind in kinds else ""


def critical_load(study: Mapping[str, Any], factor: float) -> dict[str, Any] | None:
    """The load at which a linear buckling result with this load factor says the part buckles; None without a load.

    A buckling factor multiplies every load of the study together. With one load, ``value`` is its critical size in
    ``unit``. With several there is no single number: ``value`` is null and ``loads`` has each of them at the critical
    point. ``short`` is for a title, ``text`` says it in full. A negative factor means the reversed load.
    """
    items = [] if study.get("type") in _HEAT_TYPES else _acting(study)
    if not items or not math.isfinite(factor):
        return None
    rows = []
    for item in items:
        scaled = _times(item, factor, study)
        rows.append({
            "applied": load_text(item),
            "critical": load_text(scaled) if scaled is not None else f"{factor:.4g} times the rise above the stress-free temperature ({load_text(item)})",
            "value": _size(scaled) if scaled is not None and item.kind in _UNITS else None,
            "unit": _UNITS.get(item.kind),
        })
    if len(items) == 1:
        amount = _amount(_times(items[0], factor, study)) if items[0].kind in _UNITS else ""
        applied = _amount(items[0]) if amount else "displacement" if "displacement" in items[0].kind else "temperature rise"
        return {"factor": factor, "value": rows[0]["value"], "unit": rows[0]["unit"], "short": amount or f"{factor:.4g} times the applied {applied}",
                "text": f"{rows[0]['critical']}, which is {factor:.4g} times the applied {applied}" if amount else rows[0]["critical"], "loads": rows}
    return {"factor": factor, "value": None, "unit": None, "short": f"{factor:.4g} times all {len(items)} loads",
            "text": f"all {len(items)} loads times {factor:.4g}: " + "; ".join(r["critical"] for r in rows), "loads": rows}
