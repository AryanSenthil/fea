"""Nodal stress in material that can yield: no value above what that material can carry.

The nodal ``stress`` field is a straight-line fit through the integration points of each element, carried to its nodes and
averaged over the elements that meet there. In elastic material that is the best value at a node. Where material yields the
stress stops at the yield stress, the field gets a kink, and the fit overshoots: steel that yields at 250 MPa without
hardening showed 311 MPa at a node while no integration point held more than 250.2 MPa. Every engine that can yield (the
in-house nonlinear solver, the explicit engine, CalculiX) has this in its nodal values.

``limit_to_yield`` cuts such values back. For each body that ran with a plastic law the limit on the von Mises stress is

* the largest von Mises stress at its integration points, once they are at yield (``AT_YIELD``);
* else its current yield stress: no point has yielded yet (the fit can pass the yield stress at a surface before a point
  inside does), the part was unloaded again, or the run kept no integration-point values.

That is one number for the body, and with a hardening curve it belongs to the place that has yielded most. At the edge of
the yielded zone the fit overshoots as well, to values below that number and above the hardening curve at the plastic
strain reached there (9 MPa at 17 of 18,626 nodes of a bracket). So a node is held to what the elements that meet at it
can carry too: for each of them the yield stress at the largest plastic strain it has reached, or the largest von Mises
stress at its integration points where that is higher, and the largest of those over the elements at the node.

A nodal stress above the limit keeps its mean (hydrostatic) part and its direction; only its deviator is scaled down, which
is what a return to the yield surface does. A nodal stress below the limit is not changed, so elastic regions are exactly
what they were. A node on the border to a body that cannot yield is not changed either.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import Check, von_mises

#: The integration points of a body count as being at yield when the largest von Mises stress they hold is at least this share
#: of the body's current yield stress. The 1 % covers a finite-strain model, which yields in the Kirchhoff stress while the
#: stored stress is the Cauchy stress (a few parts in a thousand apart for a metal). The owner may change it.
AT_YIELD = 0.99
#: A limited value is put this far below its limit, so that rounding cannot leave it above.
_BELOW = 1.0 - 4.0e-16
#: Largest equivalent plastic strain that plasticity without large deformation is taken to hold for. Small-strain theory
#: leaves out the change of shape: at 5 % strain the true (logarithmic) strain is 2.5 % below the engineering strain and
#: the cross-section of a bar has changed by 5 %, which is the usual place to stop trusting it. The owner may change it.
SMALL_STRAIN_LIMIT = 0.05
#: Name of the check that says so.
CHECK_SMALL_STRAIN = "small_strain_range"

POINTS = "integration_points"
NODES = "nodes"


@dataclass(frozen=True)
class YieldLimit:
    """What ``limit_to_yield`` found and did on one step."""

    yielded: bool  # material has plastic strain, or a nodal value was above the yield stress
    plastic_strain: float  # largest equivalent plastic strain in the bodies with a plastic law; 0: nothing has yielded yet
    limited: np.ndarray  # (n_nodes,) bool: the nodes whose stress was cut back
    limits: dict[int, float]  # body -> the limit on its nodal von Mises stress, Pa
    from_points: dict[int, bool]  # body -> the limit is the largest value at its integration points (else its yield stress)
    peak_before: float  # largest nodal von Mises stress before, Pa
    peak: float  # and after
    #: Where the largest nodal von Mises stress comes from: ``POINTS`` when that node was cut back to the largest value at
    #: the integration points, ``NODES`` when it stands as fitted (or was cut back to the yield stress); None when nothing yielded.
    peak_source: str | None

    def record(self) -> dict[str, Any]:
        """The same as plain JSON-safe data, without the array, for a step's ``meta`` or a summary."""
        return {"yielded": self.yielded, "plastic_strain": self.plastic_strain, "nodes_limited": int(self.limited.sum()),
                "limit": {str(b): float(v) for b, v in self.limits.items()},
                "limit_from": {str(b): POINTS if self.from_points[b] else "yield_stress" for b in self.limits},
                "nodal_peak_before": self.peak_before, "nodal_peak": self.peak, "peak_stress_source": self.peak_source}


def current_yield_stress(material: Material, plastic_strain: float = 0.0) -> float | None:
    """The largest yield stress the material has reached up to this equivalent plastic strain, Pa; None when it cannot yield.

    From the plastic curve (straight between its points, constant after the last), else the yield strength.
    """
    if material.plastic_curve:
        sigma = np.array([p[0] for p in material.plastic_curve], dtype=np.float64)
        alpha = np.array([p[1] for p in material.plastic_curve], dtype=np.float64)
        passed = sigma[alpha <= plastic_strain]
        return float(max(np.interp(plastic_strain, alpha, sigma), passed.max() if passed.size else 0.0))
    return None if material.yield_strength is None else float(material.yield_strength)


def _yield_stress_at(material: Material, plastic_strain: np.ndarray) -> np.ndarray:
    """``current_yield_stress`` for an array of plastic strains, of a material that can yield."""
    if not material.plastic_curve:
        return np.full(plastic_strain.shape, float(material.yield_strength))
    sigma = np.array([p[0] for p in material.plastic_curve], dtype=np.float64)
    alpha = np.array([p[1] for p in material.plastic_curve], dtype=np.float64)
    passed = np.searchsorted(alpha, plastic_strain, side="right")  # curve points at or below each strain
    highest = np.concatenate([[0.0], np.maximum.accumulate(sigma)])[passed]
    return np.maximum(np.interp(plastic_strain, alpha, sigma), highest)


def perfectly_plastic_text(material: Material) -> str | None:
    """'no hardening curve, so perfectly plastic at 250 MPa' for a material with a yield strength and no plastic curve, else None."""
    if material.plastic_curve or material.yield_strength is None:
        return None
    return f"no hardening curve, so perfectly plastic at {material.yield_strength / 1e6:g} MPa"


def limit_to_yield(mesh: Mesh, stress: np.ndarray, laws: Mapping[int, Material], plastic: np.ndarray,
                   stress_ip: np.ndarray | None = None) -> tuple[np.ndarray, YieldLimit]:
    """Nodal ``stress`` (n_nodes, 6) with every von Mises stress above what its body can carry cut back to that; see the module.

    ``laws``: body id -> material, for the bodies that ran with a plastic law only. ``plastic``: the equivalent plastic strain,
    at the integration points (n_tets, n_ip) or at the nodes (n_nodes,). ``stress_ip``: (n_tets, n_ip, 6) when the run kept it.
    Returns a new array (the input when nothing was changed) and what was done.
    """
    stress = np.asarray(stress, dtype=np.float64)
    plastic = np.asarray(plastic, dtype=np.float64)
    size = von_mises(stress)
    cap = np.full(mesh.n_nodes, -np.inf)
    limits: dict[int, float] = {}
    from_points: dict[int, bool] = {}
    yielded, largest = False, 0.0
    for body in (int(b) for b in mesh.body_ids()):
        elems = mesh.body_tets([body])
        nodes = np.zeros(mesh.n_nodes, dtype=bool)
        nodes[mesh.tets[elems]] = True
        law = laws.get(body)
        strain = float((plastic[elems] if plastic.ndim == 2 else plastic[nodes]).max()) if law is not None and elems.size else 0.0
        at_yield = None if law is None else current_yield_stress(law, strain)
        if at_yield is None:  # this body cannot yield: its nodes, and those it shares, stay as they are
            cap[nodes] = np.inf
            continue
        held = float(von_mises(stress_ip[elems]).max()) if stress_ip is not None else None
        from_points[body] = held is not None and strain > 0.0 and held >= AT_YIELD * at_yield
        limits[body] = held if from_points[body] else at_yield
        # what each element can carry: its yield stress at the plastic strain it has reached, or what its points hold
        reached = plastic[elems].max(axis=1) if plastic.ndim == 2 else plastic[mesh.tets[elems]].max(axis=1)
        carried = _yield_stress_at(law, np.maximum(reached, 0.0))
        if stress_ip is not None:
            carried = np.maximum(carried, von_mises(stress_ip[elems]).max(axis=1))
        np.maximum.at(cap, mesh.tets[elems], np.minimum(carried, limits[body])[:, None])
        yielded, largest = yielded or strain > 0.0, max(largest, strain)
    limited = size > cap
    out = stress
    if limited.any():
        out = stress.copy()
        mean = out[limited, :3].mean(axis=1, keepdims=True)
        factor = (_BELOW * cap[limited] / size[limited])[:, None]
        out[limited, :3] = mean + factor * (out[limited, :3] - mean)
        out[limited, 3:] *= factor
    after = von_mises(out)
    top = int(after.argmax()) if after.size else 0
    yielded = yielded or bool(limited.any())
    source = None
    if yielded:
        bodies = np.unique(mesh.tet_body[np.any(mesh.tets == top, axis=1)])
        source = POINTS if limited[top] and any(from_points.get(int(b), False) for b in bodies) else NODES
    return out, YieldLimit(yielded=yielded, plastic_strain=largest, limited=limited, limits=limits, from_points=from_points,
                           peak_before=float(size.max()) if size.size else 0.0, peak=float(after.max()) if after.size else 0.0,
                           peak_source=source)


def summary_entries(records: Sequence[Mapping[str, Any] | None], *, stress: bool = True) -> dict[str, Any]:
    """Summary entries of a result from the ``YieldLimit.record()`` of each of its steps.

    ``peak_stress_source``: ``"integration_points"`` or ``"nodes"``, for the step with the highest nodal von Mises stress;
    ``yield_limit``: the record of that step. A result in which nothing yielded, or that ran without a plastic law, has no
    ``yield_limit`` and reads its peak stress at the ``"nodes"``: that is what the summary says then, for every result
    that reports a peak stress (``stress``: whether this one does).
    """
    have = [r for r in records if r]
    if not any(r["yielded"] for r in have):
        return {"peak_stress_source": NODES} if stress else {}
    top = max(have, key=lambda r: r["nodal_peak"])
    return {"peak_stress_source": top["peak_stress_source"] or NODES, "yield_limit": dict(top)}


def small_strain_check(plastic_strain: float, *, setting: str = "nonlinear.large_deformation") -> Check:
    """The check of a run with plasticity and without large deformation: a warning when the plastic strain left its range."""
    reached, limit = f"{100.0 * plastic_strain:.2g} %", f"{100.0 * SMALL_STRAIN_LIMIT:g} %"
    if plastic_strain > SMALL_STRAIN_LIMIT:
        text = (f"The plastic strain reached {reached} with large deformation off. Plasticity without large deformation holds to about "
                f"{limit}: beyond that the change of shape and of cross-section, which it leaves out, changes stresses and "
                f"displacements by as much as the strain itself. Switch {setting} on and run again.")
    else:
        text = f"The plastic strain reached {reached} at most, within the {limit} that plasticity without large deformation holds for."
    return Check(name=CHECK_SMALL_STRAIN, status="warn" if plastic_strain > SMALL_STRAIN_LIMIT else "pass", value=float(plastic_strain),
                 limit=SMALL_STRAIN_LIMIT, unit="1", message=text)


def limit_text(record: Mapping[str, Any]) -> str | None:
    """One plain sentence for the notes of a result about a step's ``YieldLimit.record()``; None when no node was cut back."""
    if not record or not record.get("nodes_limited"):
        return None
    parts = []
    for body, limit in record["limit"].items():
        what = "the largest stress at its integration points" if record["limit_from"][body] == POINTS else "its yield stress"
        parts.append(f"{limit / 1e6:.4g} MPa in body {body} ({what})")
    if record.get("plastic_strain") == 0.0:  # only the fit passed the yield stress: 'has yielded' beside a plastic strain of 0 was wrong
        return (f"The fit that carries stresses to the nodes overshoots the yield stress: {record['nodes_limited']} nodal von Mises "
                f"stresses, the largest {record['nodal_peak_before'] / 1e6:.4g} MPa, were above it and were cut back to {'; '.join(parts)}. "
                "No integration point has yielded yet on this mesh, so the plastic strain is 0. Nodal stresses below the yield stress "
                "are unchanged.")
    return (f"Material has yielded, and the fit that carries stresses to the nodes overshoots there: {record['nodes_limited']} nodal von Mises "
            f"stresses, the largest {record['nodal_peak_before'] / 1e6:.4g} MPa, were above what the material can carry and were cut back to "
            f"{'; '.join(parts)}, or to what the elements at the node can carry where that is less (at the edge of the yielded zone). "
            "Nodal stresses below that are unchanged.")
