"""Error bands: how far a headline number could be from the converged answer, per quantity, and how we know.

Methods, each named on the card:

* A mesh-convergence series (two meshes or more): Richardson extrapolation and the grid convergence
  index (GCI) of Roache (1994, 1998), following the procedure of Celik et al. (2008, J. Fluids Eng. 130,
  078001). The safety factor and order rule follow Oberkampf and Roy (2010, s8.7): Fs 1.25 when three
  meshes show the element's formal order, otherwise Fs 3 with the observed order, capped at the formal one.
  (They also raise an order below 0.5 to 0.5; that is not done here, because it makes the band of a slow
  series smaller than the series' own power law gives: 4 times too small at order 0.05.)
  The kind of convergence and the observed order are those of ``fea.verify.convergence`` (Celik et al.
  2008, eq. 3-4), the one implementation of that equation in the engine.
  With three meshes or more the band is the larger of that index and a least-squares band at the formal
  order, after Eca and Hoekstra (2014, J. Comput. Phys. 262, 104-130): fit ``f = f0 + a h^p`` to every mesh
  with p the element's order, and take ``3 |f1 - f0| + s + |f1 - fit(h1)|`` with s the standard deviation of
  the fit. The index alone trusts the last refinement step, and understates the error when that step is
  small by accident (a peak that moves between nodes of different kinds; values that cross their limit);
  the fit alone trusts the formal order, and understates the error where a singularity elsewhere slows the
  convergence. Measured on 2,494 series with exact answers (see "Where the counts come from"): the
  index alone held 98.5 percent and was up to 59 times too small; the larger of the two held every one.
  No band is given when the changes do not shrink as the mesh is refined, or swing wider: three values
  cannot tell a mesh that is still too coarse from a singularity, and the engine does not guess.
* One mesh with a Zienkiewicz-Zhu error estimate (``fea.fem.error.zz_estimate`` with patch recovery): an
  estimate, not a bound, widened by the lowest effectivity measured for that estimator.
  A natural frequency, a buckling factor and a steady temperature have their own forms of it (``mode_band``,
  ``temperature_band``), each with the conditions under which it held against known answers.
* Quick runs: ``calibrated_band`` makes a band from how quick runs compared with accurate runs on similar parts, for a caller
  that has such pairs. No run has them today: the card of a quick run rests on the error estimate or a mesh series, as any other.
* Cross-code agreement on the same mesh: evidence about the solver only, never about mesh error.

Every band is relative (0.05 = 5 percent) around the reported, finest-mesh value. No numerical band covers
material data, loads, supports or geometry simplification; the card says so.

Where the counts come from. The counts quoted here and in ``GateDefaults`` (2,494 mesh series, 74 pairs of meshes, 3,669 node
series, the effectivity of the estimator) were made by the study that built these bands, on problems with exact answers. Its
report was not kept in the repository; how often each kind of band held the truth is in
``research/synthesis/build-status.md``. ``tests/studies/test_errorband.py`` holds the same rules against series with a known limit.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fea.core.errors import InputError
from fea.studies.gates import DEFAULTS, GateDefaults, about_percent_text, percent_text

__all__ = [
    "NOT_COVERED", "CalibrationPair", "ErrorBand", "QuickCalibration", "beside_one_mesh", "calibrated_band", "combine_bands",
    "convergence_band", "estimator_bands", "higher_modes_band", "leaving_out", "mode_band", "representative_size", "solver_agreement_band",
    "stated_band", "temperature_band", "unknown_band",
]

Method = Literal["gci_three_mesh", "gci_two_mesh", "estimator", "quick_calibration", "solver_agreement", "stated",
                 "combined", "none"]
Convergence = Literal["monotonic", "oscillatory", "divergent", "converged", "unknown"]

#: What a numerical error band never covers.
NOT_COVERED = ["material data", "loads and supports", "geometry simplification"]

#: Plain names of the methods.
METHOD_TEXT: dict[str, str] = {
    "gci_three_mesh": "3-mesh convergence study",
    "gci_two_mesh": "2-mesh convergence study",
    "estimator": "error estimate on one mesh, an estimate rather than a bound",
    "quick_calibration": "quick-run calibration",
    "solver_agreement": "solver agreement",
    "stated": "stated",
    "combined": "combined",
    "none": "no evidence",
}

#: What to do when one mesh cannot give the band, in words that name real steps (study.mesh_series does them in one job).
FINER_MESH = ("mesh the same geometry with smaller elements, run this study on that mesh and compare the two results "
              "(study.mesh_series does this in one job)")
#: What settles a band of two meshes that is wider than the estimate on the finer of them: the same route, once more.
THIRD_MESH = ("mesh the same geometry with smaller elements once more and run this study on that mesh: three meshes show how "
              "fast the value settles, and the band then rests on that instead of on an assumed order")

log = logging.getLogger(__name__)

#: Relative size below which two values count as equal; also the band of a series that does not move at all
#: (round-off: no number is reported as exact; see also ``GateDefaults.round_off_band``).
_TINY = 1e-12


class ErrorBand(BaseModel):
    """A relative error band for one quantity, with the method and what it does and does not cover."""

    model_config = ConfigDict(extra="forbid")

    quantity: str  # displacement, stress, frequency, buckling_factor, temperature, or another name
    band: float | None  # relative half-width around the reported value; None = unknown
    method: Method
    component: Literal["discretisation", "solver", "total"] = "discretisation"
    summary: str  # one plain sentence that names the method
    #: The method in plain words (``3-mesh convergence study``), or why the band is unknown.
    how: str = ""
    detail: str = ""  # further plain sentences: order, safety factor, assumptions
    estimate_not_bound: bool = True  # every band here is an estimate; none is a guaranteed bound
    asymptotic: bool | None = None  # mesh series: shown to be in the asymptotic range (None = cannot tell)
    convergence: Convergence | None = None
    value: float | None = None  # the finest-mesh value the band is around
    extrapolated: float | None = None  # Richardson-extrapolated value
    observed_order: float | None = None
    order_used: float | None = None
    safety_factor: float | None = None
    n_meshes: int | None = None
    warnings: list[str] = Field(default_factory=list)
    covers: list[str] = Field(default_factory=list)
    not_covered: list[str] = Field(default_factory=lambda: list(NOT_COVERED))
    members: list[str] = Field(default_factory=list)  # combined bands: the methods combined
    #: Mesh series: the two figures the band is the larger of, ``grid_convergence_index`` and
    #: ``least_squares`` (relative), and ``fit_extrapolated``, the converged value the fit gives.
    #: The band of the higher modes: the band of each mode by its name.
    parts: dict[str, float] = Field(default_factory=dict)
    #: Sources of error that are not in the number and must be read with it (``ConfidenceCard.other_errors``).
    #: Each entry is JSON-safe: ``source`` (a short name), ``text`` (a plain phrase) and, when the source was
    #: measured, ``low``, ``high`` and ``unit``: the range the quantity moves over. A cooling result: what the
    #: film coefficients alone do to the temperature. The card never shows the band without them.
    other_errors: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("band", "value", "extrapolated", "observed_order", "order_used", "safety_factor", mode="before")
    @classmethod
    def _no_nan(cls, v: Any) -> Any:
        """A number that is not finite is stored as unknown, so NaN never reaches JSON or the card."""
        return None if isinstance(v, float) and not math.isfinite(v) else v

    @property
    def known(self) -> bool:
        return self.band is not None

    @property
    def also(self) -> str:
        """What the number leaves out, as one phrase: the texts of ``other_errors``."""
        return "; ".join(dict.fromkeys(str(e["text"]) for e in self.other_errors if e.get("text")))

    @property
    def how_text(self) -> str:
        """How the band was obtained, or why there is none, for ``ConfidenceCard.error_band_method``.

        What the band leaves out is not repeated here: the card holds it in ``other_errors``, and a reader that shows
        both would say it twice.
        """
        if self.how:
            return self.how if self.band is not None else f"unknown: {self.how}"
        return METHOD_TEXT[self.method]

    @property
    def method_text(self) -> str:
        """``how_text`` with what the band leaves out, for a place that shows the method alone."""
        return f"{self.how_text}; not in this band: {self.also}" if self.also else self.how_text

    @property
    def full_summary(self) -> str:
        """The summary sentence, with what is not in the band named in the same sentence."""
        return f"{self.summary.rstrip('.')}; not in this band: {self.also}." if self.also else self.summary


def _q(quantity: str) -> str:
    return quantity.replace("_", " ")


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _lower(text: str) -> str:
    return text[:1].lower() + text[1:]


def _d(defaults: GateDefaults | None) -> GateDefaults:
    return defaults if defaults is not None else DEFAULTS


def _known_sentence(quantity: str, band: float, how: str) -> str:
    return f"{_cap(_q(quantity))} within {about_percent_text(band)} ({how})."


def _unknown_sentence(quantity: str, reason: str) -> str:
    return f"{_cap(_q(quantity))} band unknown: {reason}."


def _finite(x: float | None) -> float | None:
    return float(x) if x is not None and math.isfinite(x) else None


def representative_size(count: int, volume: float) -> float:
    """Representative element size ``(volume / count) ** (1/3)`` in m, from an element (or node) count.

    With the mesh at hand, ``fea.verify.convergence.characteristic_size(mesh)`` gives the same from the
    mesh's own volume (curved elements counted with their true volume).
    """
    if count <= 0 or volume <= 0:
        raise InputError("count and volume must be positive")
    return (volume / count) ** (1.0 / 3.0)


def unknown_band(quantity: str, reason: str, *, method: Method = "none",
                 convergence: Convergence | None = None) -> ErrorBand:
    """A band that is not known, with the reason in plain words.

    ``convergence="divergent"`` marks a measured finding that the value does not settle (a singularity);
    ``combine_bands`` then lets no other figure for the quantity stand in its place.
    """
    return ErrorBand(quantity=quantity, band=None, method=method, how=reason, convergence=convergence,
                     summary=_unknown_sentence(quantity, reason))


def leaving_out(band: ErrorBand, source: str, text: str, *, low: float | None = None, high: float | None = None,
                unit: str = "") -> ErrorBand:
    """The band with one more source of error named that its number leaves out and that must be read with it.

    ``source`` is a short name ("film coefficients"), ``text`` a plain phrase that reads after "not counting".
    A source that was measured also gives ``low``, ``high`` and ``unit``: the range the quantity moves over.
    """
    source, text = source.strip(), text.strip().rstrip(".")
    if not source or not text:
        raise InputError("an error source needs a name and a text", code="bad_error_source")
    entry: dict[str, Any] = {"source": source, "text": text}
    if (low is None) != (high is None):
        raise InputError("give both ends of the range or neither", code="bad_error_source")
    if low is not None and high is not None:
        if not (math.isfinite(low) and math.isfinite(high) and low <= high and unit.strip()):
            raise InputError("a measured range needs finite low <= high and a unit", code="bad_error_source")
        entry.update(low=float(low), high=float(high), unit=unit.strip())
    kept = [e for e in band.other_errors if e.get("source") != source]
    return band.model_copy(update={"other_errors": [*kept, entry]})


def stated_band(quantity: str, band: float, reason: str = "given with the run") -> ErrorBand:
    """A band handed in as a number, labelled as stated rather than computed here."""
    b = float(band)
    if not (b >= 0 and math.isfinite(b)):
        raise InputError(f"a band must be a non-negative number, got {band}")
    how = f"stated: {reason}"
    return ErrorBand(quantity=quantity, band=b, method="stated", how=how, summary=_known_sentence(quantity, b, how),
                     covers=["discretisation"])


# --------------------------------------------------------------------------- mesh-convergence series
def _formal(quantity: str, formal_order: float | None, d: GateDefaults) -> float | None:
    if formal_order is not None:
        if formal_order <= 0:
            raise InputError("formal_order must be positive")
        return float(formal_order)
    return d.formal_order.get(quantity)


def _series(values: Sequence[float], sizes: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(values, dtype=np.float64).ravel()
    h = np.asarray(sizes, dtype=np.float64).ravel()
    if f.size != h.size:
        raise InputError("values and sizes must have the same length")
    if f.size < 2:
        raise InputError("a convergence series needs at least two meshes")
    if not (np.isfinite(f).all() and np.isfinite(h).all()) or (h <= 0).any():
        raise InputError("values must be finite and sizes positive")
    order = np.argsort(h, kind="stable")  # finest first
    f, h = f[order], h[order]
    if np.any(np.diff(h) <= 0):
        raise InputError("mesh sizes must all differ")
    return f, h


def _changes(f1: float, f2: float, f3: float) -> str:
    """How much the value moved at each refinement, coarse to fine, in plain words."""
    a = abs(f2 - f3) / abs(f3) if f3 else float("inf")
    b = abs(f1 - f2) / abs(f2) if f2 else float("inf")
    return f"it moved by {percent_text(a)}, then by {percent_text(b)}, with each refinement"


def _extrapolation_text(f1: float, f_ext: float) -> str:
    rel = (f_ext - f1) / abs(f1)
    side = "above" if rel > 0 else "below"
    return f"Extrapolation puts the converged value {percent_text(rel)} {side} the finest-mesh value."


def _refinement_warning(ratios: Iterable[float], d: GateDefaults) -> list[str]:
    small = [r for r in ratios if r < d.min_refinement_ratio]
    if not small:
        return []
    return [f"The refinement ratio {min(small):.3g} is below {d.min_refinement_ratio:g} (Celik et al. 2008), so the "
            "meshes are too alike for a reliable band."]


def _three_mesh(quantity: str, f: np.ndarray, h: np.ndarray, p_formal: float | None, d: GateDefaults) -> ErrorBand:
    """Grid convergence index of the three finest meshes; the kind of convergence and the order are the shared ones."""
    from fea.verify.convergence import grid_convergence_index

    f1, f2, f3 = (float(x) for x in f[:3])
    h1, h2, h3 = (float(x) for x in h[:3])
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    base: dict[str, Any] = {"quantity": quantity, "method": "gci_three_mesh", "value": f1, "n_meshes": 3,
                            "covers": ["discretisation"]}
    study = METHOD_TEXT["gci_three_mesh"]
    warnings = _refinement_warning((r21, r32), d)
    moved = _changes(f1, f2, f3)

    def unknown(reason: str, **more: Any) -> ErrorBand:
        return ErrorBand(**base, band=None, how=reason, summary=_unknown_sentence(quantity, reason),
                         warnings=warnings, **more)

    if f1 == 0.0:
        return unknown("the finest-mesh value is zero, so a relative band is undefined", convergence="unknown")
    scale = abs(f1)
    tiny21, tiny32 = abs(e21) <= _TINY * scale, abs(e32) <= _TINY * scale
    fs3 = d.gci_safety_two_mesh

    if tiny21 and tiny32:
        band = max(fs3 * max(abs(e21), abs(e32)) / scale, d.round_off_band)
        return ErrorBand(**base, band=band, convergence="converged", asymptotic=None, safety_factor=fs3,
                         warnings=warnings, how=study, summary=_known_sentence(quantity, band, study),
                         detail="The value is the same on all three meshes to within round-off.")
    # With e = C h^p the ratio e32/e21 = r21^p (r32^p - 1) / (r21^p - 1) falls to ln r32 / ln r21 as p -> 0, so
    # that, and not 1, is where convergence ends when the two refinement ratios differ; an oscillating series
    # converges while each swing is smaller than the last. ``fea.verify.convergence`` applies both tests, and
    # calls a series with an order below 1e-12 divergent too.
    tolerance = d.order_match_tolerance * p_formal if p_formal is not None else 0.0
    est = None if tiny21 or tiny32 else grid_convergence_index(
        f3, f2, f1, (r32, r21), safety=1.0, expected_order=p_formal, order_tolerance=tolerance)
    if tiny32 or (est is not None and est.convergence == "divergent" and e32 / e21 > 0.0):
        uneven = ", allowing for the unequal refinement ratios" if abs(r21 - r32) > 1e-9 * r21 else ""
        return unknown(f"the value does not settle as the mesh is refined ({moved})", convergence="divergent",
                       asymptotic=False,
                       detail=f"Each refinement changes it as much as or more than the last{uneven}. For a peak "
                              "stress this is the mark of a singularity.")
    if est is not None and est.convergence == "divergent":
        return unknown(f"the value swings more with each refinement ({moved})", convergence="divergent",
                       asymptotic=False,
                       detail="The series oscillates and diverges, so it is not in the asymptotic range.")
    if est is not None and est.convergence == "oscillatory":
        spread = (max(f1, f2, f3) - min(f1, f2, f3)) / scale
        band = d.oscillation_safety * 0.5 * spread
        warnings = [*warnings, "The value oscillates as the mesh is refined, so the series is not in the asymptotic "
                               "range and the band is a rough one from the spread."]
        how = f"{study}, rough"
        # a damped alternating series has its limit between the last two values: the fitted error is at most half
        # the spread, so this band is at least ``oscillation_safety`` times the shared module's error estimate
        return ErrorBand(**base, band=band, convergence="oscillatory", asymptotic=False,
                         safety_factor=d.oscillation_safety, warnings=warnings, how=how,
                         observed_order=_finite(est.order), extrapolated=_finite(est.extrapolated),
                         summary=_known_sentence(quantity, band, how),
                         detail=f"Band = {d.oscillation_safety:g} x half the spread of the three values ({moved}). "
                                f"Errors of alternating sign fitted with order {est.order:.2f} put the converged "
                                f"value {percent_text(est.error_estimate / scale)} from the finest-mesh value.")

    # monotonic convergence
    notes: list[str] = []
    p_obs = None if est is None else float(est.order)
    if p_obs is None:
        notes.append("The two finest meshes agree, so the observed order cannot be computed.")
    # One rule for the asymptotic range: the observed order within ``order_match_tolerance`` of the formal order
    # (the shared module is given the same tolerance and judges it).
    matches = est is not None and p_formal is not None and est.in_asymptotic_range is True
    if matches:
        fs, p, asym = d.gci_safety_three_mesh, p_obs, True
        notes.append(f"The observed order {p_obs:.2f} matches the element's order {p_formal:g}, so the series is in "
                     f"the asymptotic range; safety factor {fs:g}.")
    elif p_formal is not None:
        fs, asym = d.gci_safety_two_mesh, False
        p = p_formal if p_obs is None else min(p_obs, p_formal)
        if p_obs is not None:
            notes.append(f"The observed order {p_obs:.2f} differs from the element's order {p_formal:g}, so the series "
                         f"is not clearly in the asymptotic range; the band uses order {p:.2f} and safety factor {fs:g}.")
    else:
        fs, asym = d.gci_safety_two_mesh, None
        p = d.unknown_order_cap if p_obs is None else min(p_obs, d.unknown_order_cap)
        warnings = [*warnings, f"No formal order is known for {_q(quantity)}, so the asymptotic range cannot be "
                               "confirmed."]
        notes.append(f"The band uses order {p:.2f} and safety factor {fs:g}.")
    grow = math.expm1(p * math.log(r21))  # r21^p - 1, exact for a small order
    band = fs * abs(e21 / f1) / grow
    f_ext = f1 - e21 / grow
    notes.append(_extrapolation_text(f1, f_ext))
    return ErrorBand(**base, band=band, convergence="monotonic", asymptotic=asym, observed_order=_finite(p_obs),
                     order_used=p, safety_factor=fs, extrapolated=_finite(f_ext), warnings=warnings, how=study,
                     summary=_known_sentence(quantity, band, study), detail=" ".join(notes))


def _fit_band(f: np.ndarray, h: np.ndarray, order: float, safety: float) -> tuple[float, float, float, float]:
    """Least-squares band of a mesh series at a fixed order, after Eca and Hoekstra (2014).

    Fits ``f = f0 + a h^order`` to every mesh (finest first). Returns the relative band
    ``(safety |f1 - f0| + s + |f1 - fit(h1)|) / |f1|``, the fitted converged value ``f0``, and the relative
    distance ``|f1 - f0| / |f1|`` and scatter ``s / |f1|`` (s: standard deviation of the fit, n - 2 degrees
    of freedom).
    """
    x = h**order
    design = np.stack([np.ones_like(x), x / x.max()], axis=1)
    coef, *_ = np.linalg.lstsq(design, f, rcond=None)
    misfit = f - design @ coef
    scatter = math.sqrt(float(misfit @ misfit) / max(f.size - 2, 1))
    f0, scale = float(coef[0]), abs(float(f[0]))
    distance = abs(float(f[0]) - f0)
    return (safety * distance + scatter + abs(float(misfit[0]))) / scale, f0, distance / scale, scatter / scale


def _with_fit(band: ErrorBand, f: np.ndarray, h: np.ndarray, p_formal: float | None, d: GateDefaults) -> ErrorBand:
    """A monotonic series' band, widened to the least-squares band of all its meshes where that is larger."""
    order = p_formal if p_formal is not None else band.order_used
    if band.band is None or band.convergence != "monotonic" or order is None:
        return band
    fit, f0, distance, scatter = _fit_band(f, h, order, d.least_squares_safety)
    if not math.isfinite(fit):
        return band
    index = band.band
    which = "sets the band" if fit > index else "is the smaller figure, so the grid convergence index sets the band"
    meshes = "the three meshes" if f.size == 3 else f"all {f.size} meshes"
    note = (f"Grid convergence index {percent_text(index)}. A least-squares fit of {meshes} at order {order:g} puts "
            f"the converged value {percent_text(distance)} from the finest-mesh value, with scatter "
            f"{percent_text(scatter)}; {d.least_squares_safety:g} times that distance plus the scatter and the "
            f"misfit at the finest mesh is {percent_text(fit)}, which {which}.")
    final = max(index, fit)
    return band.model_copy(update={
        "band": final, "summary": _known_sentence(band.quantity, final, band.how),
        "detail": f"{band.detail} {note}".strip(),
        "parts": {"grid_convergence_index": index, "least_squares": fit, "fit_extrapolated": f0}})


def _two_mesh(quantity: str, f: np.ndarray, h: np.ndarray, p_formal: float | None, d: GateDefaults) -> ErrorBand:
    """Roache's two-mesh index at the formal order, as ``fea.verify.convergence`` computes it."""
    from fea.verify.convergence import two_grid_convergence_index

    f1, f2 = float(f[0]), float(f[1])
    r = float(h[1] / h[0])
    base: dict[str, Any] = {"quantity": quantity, "method": "gci_two_mesh", "value": f1, "n_meshes": 2,
                            "covers": ["discretisation"]}
    warnings = _refinement_warning((r,), d)
    study = METHOD_TEXT["gci_two_mesh"]
    for missing, reason in ((p_formal is None, "two meshes need an assumed order, and none is known for this quantity"),
                            (f1 == 0.0, "the finest-mesh value is zero, so a relative band is undefined")):
        if missing:
            return ErrorBand(**base, band=None, warnings=warnings, how=reason,
                             summary=_unknown_sentence(quantity, reason))
    fs = d.gci_safety_two_mesh
    p = min(p_formal, d.two_mesh_order)
    band = max(float(two_grid_convergence_index(f2, f1, r, p, safety=fs).band), d.round_off_band)
    f_ext = float(two_grid_convergence_index(f2, f1, r, p_formal, safety=fs).extrapolated)
    slow = (f"order {p:g}, not the element's order {p_formal:g}, which gave bands that were too small on one test "
            "series in five" if p < p_formal else f"the element's order {p_formal:g}")
    return ErrorBand(**base, band=band, convergence="unknown", asymptotic=None, order_used=p, safety_factor=fs,
                     extrapolated=_finite(f_ext), warnings=warnings, how=study,
                     summary=_known_sentence(quantity, band, study),
                     detail=f"Two meshes cannot show the asymptotic range, so the band assumes {slow}, and uses safety "
                            f"factor {fs:g}. Two meshes can still agree by accident: three show whether the value "
                            f"settles. At the element's order: {_lower(_extrapolation_text(f1, f_ext))}")


def convergence_band(quantity: str, values: Sequence[float], sizes: Sequence[float], *,
                     formal_order: float | None = None, defaults: GateDefaults | None = None) -> ErrorBand:
    """Band from a mesh-convergence series of two meshes or more.

    Three meshes or more: the larger of the grid convergence index of the three finest meshes and a
    least-squares band of all the meshes at the formal order (see the module docstring). No band when the
    value does not settle: the changes do not shrink with refinement, or the value swings wider each time.
    Two meshes: the two-mesh index with the formal order. ``sizes`` are representative element sizes
    (``representative_size``), in any order. ``formal_order`` defaults to the element's order for the
    quantity (``GateDefaults.formal_order``).
    """
    d = _d(defaults)
    f, h = _series(values, sizes)
    p_formal = _formal(quantity, formal_order, d)
    if f.size < 3:
        return _two_mesh(quantity, f, h, p_formal, d)
    band = _three_mesh(quantity, f, h, p_formal, d)
    if f.size > 3:
        band.detail = (band.detail + f" The grid convergence index uses the three finest of {f.size} meshes.").strip()
    return _with_fit(band, f, h, p_formal, d)


def beside_one_mesh(series: ErrorBand, one_mesh: ErrorBand | None, values: Sequence[float], sizes: Sequence[float], *,
                    defaults: GateDefaults | None = None) -> ErrorBand:
    """The band of a mesh series as it may stand beside the band that one mesh gives for the same quantity.

    ``values`` and ``sizes`` are those the series band was made from (``convergence_band``). A series must not make
    the result look worse than one mesh does without a finding behind it, so it gives no figure, and the band of one
    mesh stands, in two cases:

    * the series says that the value does not settle, but its last two changes are at most ``series_small_change`` of
      the band of one mesh: changes that small are scatter between meshes and show no trend;
    * the meshes are closer in size than ``min_refinement_ratio`` and the band of the series is the wider one: dividing
      a small difference by a refinement ratio near 1 gives a large number that measures nothing.

    The band returned for those cases is unknown, says why, and is not marked as a value that does not settle, so
    ``combine_bands`` keeps the band of one mesh. Without a known band of one mesh the series stands as it is.
    """
    d = _d(defaults)
    if one_mesh is None or one_mesh.band is None:
        return series
    f, h = _series(values, sizes)
    if f[0] == 0.0:
        return series
    used = min(f.size, 3)  # the meshes the band of the series rests on, finest first
    changes = np.abs(np.diff(f[:used])) / abs(float(f[0]))
    ratios = h[1:used] / h[:used - 1]
    one = about_percent_text(one_mesh.band)

    def no_figure(reason: str) -> ErrorBand:
        return ErrorBand(quantity=series.quantity, band=None, method=series.method, n_meshes=series.n_meshes, value=series.value,
                         convergence="unknown", how=reason, summary=_unknown_sentence(series.quantity, reason),
                         other_errors=series.other_errors)

    if series.band is None and series.convergence == "divergent" and float(changes.max()) <= d.series_small_change * one_mesh.band:
        moved = _changes(*(float(x) for x in f[:3])) if f.size >= 3 else f"it moved by {percent_text(float(changes[0]))}"
        return no_figure(f"the mesh series shows no trend ({moved}; the estimate from one mesh is {one}), so it adds nothing "
                         "to that estimate")
    if series.band is not None and series.band > one_mesh.band and float(ratios.min()) < d.min_refinement_ratio:
        return no_figure(f"the meshes are too alike for a band from the series (refinement ratio {float(ratios.min()):.3g}, below "
                         f"{d.min_refinement_ratio:g}; the estimate from one mesh is {one}), so it adds nothing to that estimate")
    return series


# --------------------------------------------------------------------------- one mesh, error estimate
def estimator_bands(relative_error: float, *, effectivity: tuple[float, float] | None = None,
                    peak_error: float | None = None, defaults: GateDefaults | None = None) -> list[ErrorBand]:
    """Stress and (rougher) displacement bands from a global relative energy-norm error estimate.

    ``relative_error`` is the Zienkiewicz-Zhu estimate for the whole model and must come from
    ``fea.fem.error.zz_estimate(..., stress_nodal=None)``, which recovers the stress by patches.
    ``effectivity`` is the range of estimated over true error; the true error is taken as at most
    ``eta / effectivity_low``. ``peak_error``, if given, is the local relative error at the stress peak and
    widens the stress band.

    The default range, ``GateDefaults.estimator_effectivity`` = (0.73, 1.05), is what the recovery builder
    measured for that estimator on TET10 box meshes: 0.96 to 1.05 on a
    smooth manufactured solution (48 to 24,576 elements) and 0.73 to 0.79 at a sharp re-entrant corner (144
    to 9,216 elements, good to about 10 percent). The plain nodal average as the recovered stress measured
    0.51 to 0.73: it under-estimates the error by about half and must not be used with this band.
    With stiffness and stress at 15 points (the ``full`` integration preset) the smooth-problem effectivity
    is 0.90 to 0.98, still above the 0.73 the band divides by, so one constant serves both presets.

    What the bands hold was measured on mesh series with exact answers (a bar, a pressurised cylinder and a
    plate with a hole on curved meshes, a smooth manufactured field): the stress band held the peak stress and the displacement band the displacement on every
    mesh, at 4 and at 15 points. It is not a band for the stress at any point: where the stress is small
    its own relative error can be several times the band.
    """
    d = _d(defaults)
    eta = float(relative_error)
    if not (eta >= 0 and math.isfinite(eta)):
        raise InputError(f"the relative error must be a non-negative number, got {relative_error}")
    lo, hi = effectivity if effectivity is not None else d.estimator_effectivity
    source = ("measured on test problems with patch recovery, not on this mesh" if effectivity is None
              else "given by the caller, not measured on this mesh")
    if not (0 < lo <= hi):
        raise InputError(f"effectivity must be (low, high) with 0 < low <= high, got {(lo, hi)}")
    peak = abs(float(peak_error)) if peak_error is not None else 0.0
    warnings = []
    if eta > d.estimator_max_reliable:
        warnings.append(f"The estimated error is large ({percent_text(eta)}): the mesh is too coarse for the estimate "
                        "to be trusted.")
    common = (f"Zienkiewicz-Zhu estimate of the relative energy-norm error, {percent_text(eta)}, divided by the "
              f"lowest effectivity {lo:g} of the range {lo:g} to {hi:g} ({source}). "
              "Poor at singularities and on meshes too coarse to resolve the stress.")
    s_band = max(max(eta, peak) / lo, d.round_off_band)
    rough = "error estimate on one mesh, rough"
    stress = ErrorBand(quantity="stress", band=s_band, method="estimator", n_meshes=1, warnings=list(warnings),
                       covers=["discretisation"], how=METHOD_TEXT["estimator"],
                       summary=_known_sentence("stress", s_band, METHOD_TEXT["estimator"]),
                       detail=common + (f" The local error at the peak, {percent_text(peak)}, sets the band."
                                        if peak > eta else "")
                       + " It is the band of the peak stress: the stress at a point where it is small can be off by a "
                         "larger share of its own value.")
    u_band = max(eta / lo, d.round_off_band)
    disp = ErrorBand(quantity="displacement", band=u_band, method="estimator", n_meshes=1, warnings=list(warnings),
                     covers=["discretisation"], how=rough, summary=_known_sentence("displacement", u_band, rough),
                     detail=common + " Rough: displacement is given the energy-norm error itself. It usually "
                                     "converges faster than stress, so this is usually pessimistic, but it is not a bound.")
    return [stress, disp]


def mode_band(quantity: str, estimate: float | None, elements_through: float | None, *, value: float | None = None,
              defaults: GateDefaults | None = None) -> ErrorBand:
    """Band of the lowest natural ``frequency`` or ``buckling_factor`` from the error estimate of its mode shape.

    ``estimate`` is the estimated relative error of the value itself: with r the Zienkiewicz-Zhu error norm of
    the mode's stress over its energy norm, ``r**2 / 2`` for a frequency and ``r**2`` for a buckling factor (the
    error of an eigenvalue is the square of the energy-norm error of its mode). ``elements_through`` is the
    fewest elements through the thinnest wall. The band is ``mode_error_safety`` times the estimate. It is
    refused where it did not hold against known answers: with fewer than ``mode_min_through_thickness`` elements
    through the thinnest wall (or when that is not known), and above ``mode_max_estimate``. ``estimate`` may be
    ``None`` where the wall alone refuses the band, so the caller need not work it out.
    """
    d = _d(defaults)
    name = _q(quantity)
    least = d.mode_min_through_thickness
    if elements_through is None:
        return unknown_band(quantity, f"the estimate from one mesh needs at least {least:g} elements through the "
                                      "thinnest wall, and that was not measured", method="estimator")
    if elements_through < least:
        return unknown_band(quantity, f"the estimate from one mesh does not hold with fewer than {least:g} elements "
                                      f"through the thinnest wall (here {elements_through:.2g}); to get one, "
                                      f"{FINER_MESH}", method="estimator")
    x = math.nan if estimate is None else float(estimate)
    if not (x >= 0 and math.isfinite(x)):
        raise InputError(f"the estimated error of the {name} must be a non-negative number, got {estimate}")
    if x > d.mode_max_estimate:
        return unknown_band(quantity, f"the mode is not resolved by this mesh (estimated error {percent_text(x)}); "
                                      f"to get one, {FINER_MESH}", method="estimator")
    band = max(d.mode_error_safety * x, d.round_off_band)
    how = "error estimate of the mode shape on one mesh, an estimate rather than a bound"
    return ErrorBand(quantity=quantity, band=band, method="estimator", n_meshes=1, covers=["discretisation"], how=how,
                     value=value, safety_factor=d.mode_error_safety, summary=_known_sentence(quantity, band, how),
                     detail=f"It is {d.mode_error_safety:g} times the estimated error, {percent_text(x)}: the square of "
                            "the energy-norm error of the mode shape (Zienkiewicz-Zhu). It is for the lowest "
                            f"{name} only; higher modes are less exact.")


def higher_modes_band(quantity: str, bands: Mapping[str, ErrorBand]) -> ErrorBand:
    """One band for several modes, from the band of each (by the mode's name): that of the worst.

    A mode without a band leaves the whole without one, and the reason names it: a figure for "the higher modes" that
    holds for some of them only would mislead. ``parts`` holds the band of each mode that has one.
    """
    if not bands:
        raise InputError("the band of the higher modes needs at least one mode")
    known = {name: float(b.band) for name, b in bands.items() if b.band is not None}
    lacking = {name: b for name, b in bands.items() if b.band is None}
    first = next(iter(bands.values()))
    if lacking:
        settles = all(b.convergence != "divergent" for b in lacking.values())
        named = next((name for name, b in lacking.items() if settles or b.convergence == "divergent"))
        same = not known and len({b.how for b in lacking.values()}) == 1
        others = f"; {len(lacking) - 1} more of them has no band either" if len(lacking) == 2 else f"; {len(lacking) - 1} more of them have no band either"
        reason = lacking[named].how if same else f"{named}: {lacking[named].how}{others if len(lacking) > 1 else ''}"
        out = unknown_band(quantity, reason, method=first.method, convergence=None if settles else "divergent")
        return out.model_copy(update={"parts": known})
    worst = max(known, key=lambda name: known[name])
    top = bands[worst]
    how = top.how or METHOD_TEXT[top.method]
    if len(bands) > 1:
        how += f"; the worst of {len(bands)}, {worst}"
    each = ", ".join(f"{name} {about_percent_text(x)}" for name, x in known.items())
    return top.model_copy(update={
        "quantity": quantity, "how": how, "summary": _known_sentence(quantity, known[worst], how), "parts": known,
        "warnings": list(dict.fromkeys(w for b in bands.values() for w in b.warnings)),
        "detail": f"{top.detail.split('It is for the lowest')[0].strip()} Mode by mode (estimates, not bands: the band is the worst of them): {each}.".strip()})


#: What a temperature band is for when the highest temperature is one the study sets.
NOT_PRESCRIBED = "the temperatures that are not prescribed"


def temperature_band(relative_error: float, span: float, highest: float, *, unsettled: float = 0.0,
                     prescribed: bool = False, no_flow: bool = False, defaults: GateDefaults | None = None) -> ErrorBand:
    """Band of the highest steady temperature from the error estimate of the heat flux on one mesh.

    ``relative_error`` is the Zienkiewicz-Zhu estimate of the relative energy-norm error of the heat flux,
    ``span`` the highest less the lowest temperature of the part and ``highest`` the highest one, in K. The
    error is taken as ``temperature_error_safety`` times ``relative_error`` times ``span``, and at least
    ``temperature_error_floor`` times ``span``, plus ``unsettled``: the last change, in K, of an iteration that
    stopped at a tolerance (the film coefficients of a cooling run). The band is that over the absolute
    temperature, as every band is relative to the reported value; the text gives it in K.

    ``prescribed`` says that the highest temperature is one the study sets (a fixed-temperature face). It then has no
    error, and the band says that it is for the temperatures the run worked out: the estimate was measured at 2
    times the true error of the worst node of the part, not only of the hottest.

    ``no_flow`` says that no heat flows through the part (every flow is below what rounding leaves, the rule of the
    heat balance). The part is then at one temperature on any mesh: the heat flux that the estimate reads is rounding
    error, so ``relative_error`` is not used, and the band is the round-off band without a word about the mesh.
    """
    d = _d(defaults)
    eta, width, top, left = float(relative_error), float(span), float(highest), abs(float(unsettled))
    if not (eta >= 0 and width >= 0 and top > 0 and math.isfinite(eta + width + top + left)):
        raise InputError("the temperature band needs an error and a span of zero or more and a highest temperature "
                         f"above 0 K, got {relative_error}, {span}, {highest}")
    if no_flow:
        how = "no heat flows, so the part is at one temperature on any mesh"
        return ErrorBand(quantity="temperature", band=d.round_off_band, method="estimator", n_meshes=1, covers=["discretisation"],
                         how=how, value=top, summary=_known_sentence("temperature", d.round_off_band, how),
                         detail="Every heat flow of the study is below what rounding alone leaves, so the heat flux that an "
                                "error estimate would read is rounding error, and none was used.")
    share = max(d.temperature_error_safety * eta, d.temperature_error_floor)
    kelvin = share * width + left
    band = max(kelvin / top, d.round_off_band)
    warnings = []
    if eta > d.estimator_max_reliable:
        warnings.append(f"The estimated error of the heat flux is large ({percent_text(eta)}): the mesh is too coarse "
                        "for the estimate to be trusted.")
    where = NOT_PRESCRIBED if prescribed else "the highest temperature"
    how = f"error estimate of the heat flux on one mesh, {band * top:.2g} K on {where}"
    summary = _known_sentence("temperature", band, how)
    if prescribed:
        summary = (f"The highest temperature, {top - 273.15:.4g} degC, is prescribed by the study, so it has no error; "
                   f"the temperatures the run worked out are within about {band * top:.2g} K (error estimate of the heat "
                   "flux on one mesh).")
    return ErrorBand(quantity="temperature", band=band, method="estimator", n_meshes=1, covers=["discretisation"],
                     how=how, value=top, safety_factor=d.temperature_error_safety, warnings=warnings, summary=summary,
                     detail=f"The relative energy-norm error of the heat flux is {percent_text(eta)} (Zienkiewicz-Zhu); "
                            f"the band takes {percent_text(share)} of the {width:.4g} K between the coldest and the "
                            "hottest point"
                            + (f", plus the {left:.2g} K by which the film iteration last changed" if left else "")
                            + ", and is given as a share of the highest temperature in K. An estimate, not "
                            "a bound, and usually wide; it does not hold for the heat flux.")


# --------------------------------------------------------------------------- quick mode, calibrated
class CalibrationPair(BaseModel):
    """One part solved both ways: the quick-run value and the accurate-run value of the same quantity."""

    model_config = ConfigDict(extra="forbid")

    quick: float
    accurate: float
    label: str = ""


class QuickCalibration(BaseModel):
    """How quick runs compared with accurate runs on similar parts, for one quantity."""

    model_config = ConfigDict(extra="forbid")

    quantity: str
    pairs: list[CalibrationPair] = Field(default_factory=list)
    source: str = ""  # where the pairs came from, in plain words


def calibrated_band(quantity: str, calibration: QuickCalibration | None = None, *,
                    defaults: GateDefaults | None = None) -> ErrorBand:
    """Band for a quick run from calibration data; unknown, never invented, when there is none.

    Band = safety x the largest relative quick-versus-accurate difference seen; the safety factor is larger
    when there are fewer pairs than ``calibration_min_samples``.
    """
    d = _d(defaults)
    if calibration is None or not calibration.pairs:
        return unknown_band(quantity, "no calibration data compares quick runs with accurate runs on similar parts, "
                                      "and the engine does not invent a band", method="quick_calibration")
    if calibration.quantity != quantity:
        raise InputError(f"calibration is for '{calibration.quantity}', not '{quantity}'")
    errs, signed = [], []
    for pair in calibration.pairs:
        if pair.accurate == 0.0 or not (math.isfinite(pair.quick) and math.isfinite(pair.accurate)):
            continue
        signed.append((pair.quick - pair.accurate) / abs(pair.accurate))
        errs.append(abs(signed[-1]))
    if not errs:
        return unknown_band(quantity, "the calibration pairs have no usable accurate values",
                            method="quick_calibration")
    n = len(errs)
    warnings = []
    if n >= d.calibration_min_samples:
        fs = d.calibration_safety
    else:
        fs = d.calibration_safety_thin
        warnings.append(f"Thin calibration: only {n} quick-versus-accurate pair(s), fewer than "
                        f"{d.calibration_min_samples}.")
    band = fs * max(errs)
    bias = float(np.mean(signed))
    direction = "low" if bias < 0 else "high"
    src = f" from {calibration.source}" if calibration.source else ""
    return ErrorBand(quantity=quantity, band=band, method="quick_calibration", safety_factor=fs, warnings=warnings,
                     covers=["discretisation"], how=METHOD_TEXT["quick_calibration"],
                     summary=_known_sentence(quantity, band, METHOD_TEXT["quick_calibration"]),
                     detail=f"Band = {fs:g} x the largest quick-versus-accurate difference ({percent_text(max(errs))}) "
                            f"over {n} similar part(s){src}; quick runs read {percent_text(abs(bias))} {direction} on "
                            "average. It holds only for parts like those.")


# --------------------------------------------------------------------------- cross-code agreement
def solver_agreement_band(quantity: str, value_a: Any, value_b: Any, *, solver_a: str = "solver A",
                          solver_b: str = "solver B") -> ErrorBand:
    """Difference between two solvers on the same mesh: evidence about the solver, nothing about mesh error.

    Values are numbers or arrays (a field); the band is the largest difference over the largest magnitude.
    """
    a = np.asarray(value_a, dtype=np.float64)
    b = np.asarray(value_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise InputError("the two solvers' values must have the same, non-empty shape")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise InputError("solver values must be finite")
    scale = float(max(np.max(np.abs(a)), np.max(np.abs(b))))
    diff = float(np.max(np.abs(a - b)))
    band = 0.0 if scale == 0.0 else diff / scale
    return ErrorBand(quantity=quantity, band=band, method="solver_agreement", component="solver",
                     how=f"{METHOD_TEXT['solver_agreement']}: {solver_a} against {solver_b} on the same mesh",
                     covers=["solver error"], not_covered=["discretisation", *NOT_COVERED],
                     summary=f"{solver_a} and {solver_b} agree on {_q(quantity)} within {percent_text(band)} on the "
                             "same mesh.",
                     detail="This is evidence about the solver only and says nothing about mesh error.")


# --------------------------------------------------------------------------- combining
def _two_against_one(two: ErrorBand, one: ErrorBand) -> str:
    """Both figures when two meshes give a wider band than the error estimate on the finer of them, and what settles it.

    The wider band stands and is the one graded: two meshes cannot show how fast the value settles, so their band takes
    the slow order and a large safety factor, and can be several times the estimate of one mesh on a value that has in
    fact settled (a plate with a hole: 29 percent from two meshes, 9.6 percent on one, 7.2 percent from three). Said
    in one place, the step from one mesh to two does not read as a result that got worse.
    """
    return (f"Two figures were found: {about_percent_text(two.band)} from the two meshes and {about_percent_text(one.band)} from the "
            "error estimate on the finer mesh alone. The wider one is stated and graded: two meshes cannot show how fast the "
            f"value settles, so their band assumes that it settles slowly. A third mesh settles it: {THIRD_MESH}.")


def _combine(quantity: str, group: list[ErrorBand]) -> ErrorBand:
    disc = [b for b in group if b.component != "solver"]
    solv = [b for b in group if b.component == "solver"]
    known = [b for b in disc if b.band is not None]
    solver_sum = sum(b.band for b in solv if b.band is not None)
    warnings = [w for b in group for w in b.warnings]
    members = [b.method for b in group]
    covers = sorted({c for b in group if b.band is not None for c in b.covers})
    rule = ("Taken as the largest mesh-error band plus the solver difference, added linearly (not root-sum-square), "
            "to stay conservative.")
    left_out: dict[tuple[str, str], dict[str, Any]] = {}
    for b in group:
        for entry in b.other_errors:
            left_out.setdefault((str(entry.get("source")), str(entry.get("text"))), dict(entry))
    also = list(left_out.values())
    refused = [b for b in disc if b.band is None and b.convergence == "divergent"]
    if refused:
        reason = "; ".join(dict.fromkeys(b.how or b.summary.rstrip(".") for b in refused))
        unused = [_lower(b.summary.rstrip(".")) for b in known]
        detail = ("A finding that the value does not settle outranks every other figure, so none is given. Not used: "
                  + "; ".join(unused) + "." if unused else "")
        return ErrorBand(quantity=quantity, band=None, method="combined", component="total", members=members,
                         warnings=warnings, convergence="divergent", asymptotic=False, how=reason, other_errors=also,
                         summary=_unknown_sentence(quantity, reason), detail=detail)
    if not known:
        reasons = "; ".join(b.summary.rstrip(".") for b in disc) or "only solver agreement was given"
        solver_note = (f" Solver agreement within {percent_text(solver_sum)} says nothing about mesh error."
                       if solv else "")
        reason = f"no mesh-error evidence ({reasons})"
        return ErrorBand(quantity=quantity, band=None, method="combined", component="total", members=members,
                         warnings=warnings, how=reason, other_errors=also,
                         summary=f"{_unknown_sentence(quantity, reason)}{solver_note}")
    top = max(known, key=lambda b: b.band or 0.0)
    total = (top.band or 0.0) + solver_sum
    # only what gave a figure is named as its method: a refused estimate beside a mesh series is no support for it
    how = " plus ".join(dict.fromkeys(METHOD_TEXT[b.method] for b in group if b.band is not None and b.method != "none"))
    others = [b for b in known if b is not top]
    # two meshes that say less than the estimate on the finer one: both figures first, and what settles it
    alone = next((b for b in others if top.method == "gci_two_mesh" and b.method == "estimator" and b.band < top.band), None)
    lead = [] if alone is None else [_two_against_one(top, alone)]
    detail_parts = [top.detail]
    detail_parts += [f"Also {_lower(b.summary)}" for b in others if b is not alone]
    detail_parts += [f"Another method gave no figure: {_lower(b.summary)}" for b in disc if b.band is None and b.method != "none"]
    detail_parts += [f"{b.summary} {b.detail}" for b in solv]
    return ErrorBand(quantity=quantity, band=total, method="combined", component="total", members=members,
                     warnings=warnings, covers=covers, asymptotic=top.asymptotic, convergence=top.convergence,
                     value=top.value, extrapolated=top.extrapolated, observed_order=top.observed_order,
                     order_used=top.order_used, safety_factor=top.safety_factor,
                     n_meshes=max((b.n_meshes or 0) for b in known) or None, how=how, other_errors=also,
                     summary=_known_sentence(quantity, total, how), detail=" ".join([*lead, rule, *detail_parts]))


def combine_bands(bands: Iterable[ErrorBand]) -> dict[str, ErrorBand]:
    """One band per quantity: a single mesh-error band stays as it is; several are combined conservatively.

    Rule: total = the largest known mesh-error band + every solver-agreement difference, added linearly.
    Solver agreement alone leaves the band unknown, because it says nothing about mesh error. A band that is
    unknown because the value was found not to settle (``convergence == "divergent"``) leaves the quantity
    unknown whatever else was given: an estimate on one mesh cannot repair a series that diverges.
    """
    groups: dict[str, list[ErrorBand]] = {}
    for b in bands:
        groups.setdefault(b.quantity, []).append(b)
    out = {}
    for q, group in groups.items():
        if len(group) == 1 and group[0].component != "solver":
            out[q] = group[0]
        else:
            out[q] = _combine(q, group)
    return out
