"""Convergence measures for code and solution verification: observed order, Richardson extrapolation, GCI.

Sources:

* Roache, P. J. (1994) "Perspective: a method for uniform reporting of grid refinement studies",
  J. Fluids Eng. 116:405-413; and Roache (1998) *Verification and Validation in Computational Science and
  Engineering*, Hermosa, ch. 5-6: the grid convergence index (GCI), safety factor 1.25 with three grids
  (order observed) and 3 with two grids (order assumed).
* Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., Raad, P. E. (2008) "Procedure for
  estimation and reporting of uncertainty due to discretization in CFD applications", J. Fluids Eng.
  130:078001: the equation for the observed order with non-uniform refinement ratios. The paper iterates
  on it; that iteration fails for many ratio pairs, so it is solved here by a bracketed root-find.

Conventions: ``sizes`` are characteristic element lengths h in metres (larger = coarser). A refinement
ratio ``r = h_coarse / h_fine > 1``. Every pass criterion below is a named constant the owner reviews.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import brentq

from fea.core.errors import InputError

#: Safety factor of the three-grid GCI, where the order is observed (Roache 1998).
GCI_SAFETY_THREE_GRID = 1.25
#: Safety factor of the two-grid GCI, where the order is assumed rather than observed (Roache 1998).
GCI_SAFETY_TWO_GRID = 3.0
#: An observed order matches the design order when within this (review-07 s3.3; suggested).
ORDER_TOLERANCE = 0.2
#: Design convergence rates of the quadratic tetrahedron (TET10) on smooth solutions (build plan s7).
#: ``eigenvalue`` is an estimate (review-07 s3.3, marked E there).
TET10_EXPECTED_ORDER = {"l2": 3.0, "energy": 2.0, "eigenvalue": 4.0}
#: Below this an observed order counts as zero: the values show no convergence, and the result is reported
#: as ``divergent`` with an unbounded band. (Rounding in the values alone moves an order by about 1e-16.)
_ORDER_MIN = 1e-12

Convergence = Literal["monotone", "oscillatory", "divergent", "converged"]


def _json_number(value: float | None) -> float | None:
    """The value, or None when it is missing or not finite (JSON has no nan and no inf)."""
    if value is None or not math.isfinite(value):
        return None
    return float(value)


@dataclass(frozen=True)
class ObservedOrder:
    """Order of convergence measured from errors on a sequence of meshes."""

    order: float  # least-squares slope of log(error) vs log(h) over the three finest meshes
    pairwise: tuple[float, ...]  # order between each consecutive pair, coarse to fine
    fit_all: float  # least-squares slope over every mesh
    constant: float  # C in error = C h^order, from the finest-three fit
    in_asymptotic_range: bool | None  # None with only two meshes
    expected: float | None = None
    tolerance: float = ORDER_TOLERANCE

    def matches(self, expected: float | None = None, tolerance: float | None = None) -> bool:
        """True when the observed order is within ``tolerance`` of the expected (design) order."""
        target = self.expected if expected is None else expected
        if target is None:
            raise InputError("no expected order was given", code="no_expected_order")
        tol = self.tolerance if tolerance is None else tolerance
        return bool(abs(self.order - target) <= tol)

    def to_dict(self) -> dict:
        """Plain data for strict JSON: a number that is not finite becomes None."""
        return {
            "order": _json_number(self.order), "pairwise": [_json_number(p) for p in self.pairwise],
            "fit_all": _json_number(self.fit_all), "constant": _json_number(self.constant),
            "in_asymptotic_range": self.in_asymptotic_range,
            "expected": _json_number(self.expected), "tolerance": _json_number(self.tolerance),
        }


@dataclass(frozen=True)
class ConvergenceEstimate:
    """An extrapolated value with its discretization error band on the finest mesh."""

    value_fine: float
    extrapolated: float
    order: float  # nan when the values are equal or no positive order fits them
    error_estimate: float  # |Richardson correction| = |extrapolated - value_fine| before rounding, unit of the values
    band: float  # relative error band of the fine value, safety factor included (the GCI); inf for a zero fine value
    band_abs: float  # the band in the unit of the values: safety * |f_fine - f_medium| / (r^p - 1)
    safety: float
    convergence: Convergence
    # Roache's GCI_coarse / (r^p GCI_fine), reported only: for monotone convergence with the order observed
    # from the same three values it equals |f_fine / f_medium| whatever the order is
    asymptotic_ratio: float | None = None
    in_asymptotic_range: bool | None = None  # None when no expected order was given to judge by
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        """Plain data for strict JSON: a number that is not finite becomes None.

        That happens by design: the order and the extrapolated value are nan and the band is inf when no
        positive order fits (``convergence`` says which case it is), and the relative band of a zero fine
        value is inf. The attributes keep the float values.
        """
        return {
            "value_fine": _json_number(self.value_fine), "extrapolated": _json_number(self.extrapolated),
            "order": _json_number(self.order), "error_estimate": _json_number(self.error_estimate),
            "band": _json_number(self.band), "band_abs": _json_number(self.band_abs),
            "safety": _json_number(self.safety), "convergence": self.convergence,
            "asymptotic_ratio": _json_number(self.asymptotic_ratio),
            "in_asymptotic_range": self.in_asymptotic_range, "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------- helpers
def _finite(values, what: str) -> np.ndarray:
    a = np.asarray(values, dtype=np.float64).ravel()
    if not np.isfinite(a).all():
        raise InputError(f"{what} must be finite numbers", code="bad_value")
    return a


def _ratio(r, what: str = "refinement ratio") -> float:
    r = float(r)
    if not math.isfinite(r) or r <= 1.0:
        raise InputError(f"the {what} must be greater than 1 (h_coarse / h_fine), got {r}", code="bad_ratio")
    return r


def _safety(value) -> float:
    s = float(value)
    if not math.isfinite(s) or s < 1.0:
        raise InputError(f"the GCI safety factor must be a finite number of at least 1, got {s}", code="bad_value")
    return s


def _assumed_order(value) -> float:
    p = float(value)
    if not math.isfinite(p) or p <= 0.0:
        raise InputError(f"an assumed order must be a finite positive number, got {p}", code="bad_value")
    return p


def _fit(log_h: np.ndarray, log_e: np.ndarray) -> tuple[float, float]:
    slope, intercept = np.polyfit(log_h, log_e, 1)
    return float(slope), float(math.exp(intercept))


# ------------------------------------------------------------------------ public API
def observed_order(
    errors: Sequence[float],
    sizes: Sequence[float],
    *,
    expected: float | None = None,
    tolerance: float = ORDER_TOLERANCE,
) -> ObservedOrder:
    """Observed order p in error = C h^p from errors on two or more meshes of size h.

    The headline ``order`` is the least-squares slope over the three finest meshes (all of them if there
    are only two). The meshes are in the asymptotic range when the last two pairwise orders agree within
    ``tolerance`` and, if ``expected`` is given, the headline order is within ``tolerance`` of it.
    """
    e = _finite(errors, "errors")
    h = _finite(sizes, "sizes")
    if e.size != h.size or e.size < 2:
        raise InputError("give at least two errors and the same number of mesh sizes", code="bad_sequence")
    if (h <= 0).any() or (e <= 0).any():
        raise InputError(
            "errors and sizes must be positive", code="bad_value",
            hint="an error of zero means the field is represented exactly; choose a field the mesh cannot reproduce",
        )
    order_idx = np.argsort(-h)  # coarse to fine
    h, e = h[order_idx], e[order_idx]
    if np.any(np.diff(h) >= 0):
        raise InputError("mesh sizes must be distinct", code="bad_sequence")
    lh, le = np.log(h), np.log(e)
    pairwise = tuple(float((le[i] - le[i + 1]) / (lh[i] - lh[i + 1])) for i in range(len(h) - 1))
    fit_all, _ = _fit(lh, le)
    tail = slice(-3, None) if len(h) >= 3 else slice(None)
    order, constant = _fit(lh[tail], le[tail])
    asymptotic: bool | None = None
    if len(h) >= 3:
        asymptotic = abs(pairwise[-1] - pairwise[-2]) <= tolerance
        if expected is not None:
            asymptotic = asymptotic and abs(order - expected) <= tolerance
    return ObservedOrder(
        order=order, pairwise=pairwise, fit_all=fit_all, constant=constant,
        in_asymptotic_range=asymptotic, expected=expected, tolerance=tolerance,
    )


def richardson_extrapolate(
    values: Sequence[float],
    r: float | Sequence[float],
    *,
    order: float | None = None,
) -> ConvergenceEstimate:
    """Richardson extrapolation of a quantity computed on meshes ordered coarse to fine.

    With two values the ``order`` must be given (assumed) and ``r`` is one ratio. With three values the
    order is observed unless given, and ``r`` is one ratio or the pair (coarse/medium, medium/fine). A given
    order must be finite and positive. The correction added to the fine value is
    (f_fine - f_medium) / (r^p - 1) when the errors keep their sign, and -(f_fine - f_medium) / (r^p + 1)
    when three values show that they alternate (``oscillatory``); two values cannot show that, so they are
    treated as monotone. ``error_estimate`` is the size of that correction (kept apart from the sum, so it
    does not vanish when the correction is below the rounding of the fine value), and ``band`` is
    error_estimate / |fine| with no safety factor (use the GCI for a banded estimate).
    """
    f = _finite(values, "values")
    if f.size == 2:
        if order is None:
            raise InputError("two values need an assumed order", code="no_order", hint="pass order=..., or give three values")
        ratios = np.asarray(r, dtype=np.float64).ravel()
        if ratios.size != 1:
            raise InputError("two values take exactly one refinement ratio", code="bad_ratio")
        r21 = _ratio(ratios[0])
        p = _assumed_order(order)
        conv: Convergence = "converged" if f[1] == f[0] else "monotone"
        notes: tuple[str, ...] = ("two meshes: order assumed, not observed",)
    elif f.size == 3:
        r32, r21 = _ratios(r)
        if order is None:
            p, conv = _three_grid_order(f[0], f[1], f[2], r32, r21)
        else:
            p, conv = _assumed_order(order), _classify(f[0], f[1], f[2], r32, r21)
        notes = ()
        if conv == "oscillatory":
            notes = ("oscillatory convergence: the errors alternate in sign, extrapolated with the denominator r^p + 1",)
        elif conv == "divergent":
            notes = (_NO_ORDER_NOTE,)
    else:
        raise InputError("give two or three values, coarse to fine", code="bad_sequence")
    fine, medium = float(f[-1]), float(f[-2])
    if conv == "converged":
        correction = 0.0
    elif conv == "divergent":
        correction = math.nan
    else:
        correction = _correction(fine, medium, r21, p, oscillatory=conv == "oscillatory")
    err = abs(correction)
    return ConvergenceEstimate(
        value_fine=fine, extrapolated=fine + correction, order=p, error_estimate=err,
        band=err / abs(fine) if fine != 0 else math.inf,
        band_abs=err, safety=1.0, convergence=conv, notes=notes,
    )


def grid_convergence_index(
    f_coarse: float,
    f_medium: float,
    f_fine: float,
    r: float | Sequence[float],
    *,
    safety: float = GCI_SAFETY_THREE_GRID,
    expected_order: float | None = None,
    order_tolerance: float = ORDER_TOLERANCE,
) -> ConvergenceEstimate:
    """Roache's three-grid GCI of a quantity: observed order, extrapolated value and fine-grid error band.

    ``r`` is the constant refinement ratio h_coarse/h_medium = h_medium/h_fine, or the pair
    ``(r_coarse_medium, r_medium_fine)`` (Celik et al. 2008). ``band`` is
    GCI_fine = safety * |(f_medium - f_fine) / f_fine| / (r^p - 1), and ``band_abs`` the same in the unit
    of the values (finite also for a zero fine value). ``safety`` must be finite and at least 1.

    Oscillatory convergence (errors of alternating sign): the order is fitted to the alternating errors, and
    ``extrapolated`` and ``error_estimate`` use that fit, f_fine - (f_fine - f_medium) / (r^p + 1). The
    band keeps the denominator r^p - 1 of the monotone formula, which is the larger of the two: it is a
    conservative band, not the fitted error times the safety factor.

    When no positive order fits the three values (``divergent``; that includes an order below 1e-12) there
    is no extrapolated value and the band is infinite.

    The results are in the asymptotic range when convergence is monotone and the observed order is within
    ``order_tolerance`` of ``expected_order``. Without an expected order the flag is None: three values
    alone cannot show it. Roache's ratio GCI_coarse / (r^p GCI_fine) is reported but not used: for monotone
    convergence it equals |f_fine / f_medium| whatever the order is, because the order is taken from the
    same three values (for oscillatory convergence with unequal ratios it does not, and it is not a check
    there either).
    """
    f3, f2, f1 = (float(v) for v in _finite([f_coarse, f_medium, f_fine], "values"))
    r32, r21 = _ratios(r)
    safety = _safety(safety)
    p, conv = _three_grid_order(f3, f2, f1, r32, r21)
    notes: list[str] = []
    if conv == "converged":
        return ConvergenceEstimate(
            value_fine=f1, extrapolated=f1, order=math.nan, error_estimate=0.0, band=0.0, band_abs=0.0,
            safety=safety, convergence=conv, asymptotic_ratio=None, in_asymptotic_range=None,
            notes=("the two finest values are equal: no discretization error is measurable",),
        )
    if conv == "oscillatory":
        notes.append(
            "oscillatory convergence: the order is fitted to errors of alternating sign and the extrapolated "
            "value and error estimate use the denominator r^p + 1; the band keeps r^p - 1 (conservative) and "
            "is less reliable than for monotone convergence"
        )
    if conv == "divergent":
        notes.append(_NO_ORDER_NOTE)
        return ConvergenceEstimate(
            value_fine=f1, extrapolated=math.nan, order=p, error_estimate=math.nan, band=math.inf,
            band_abs=math.inf, safety=safety, convergence=conv, asymptotic_ratio=None,
            in_asymptotic_range=False, notes=tuple(notes),
        )
    correction = _correction(f1, f2, r21, p, oscillatory=conv == "oscillatory")
    band_abs = safety * abs(f1 - f2) / _power_minus_one(r21, p)
    ratio = math.nan
    if f1 != 0 and f2 != 0:
        gci_growth = -math.expm1(-p * math.log(r21)) / _power_minus_one(r32, p)  # (r21^p - 1) / (r21^p (r32^p - 1))
        ratio = abs((f3 - f2) / f2) / abs((f2 - f1) / f1) * gci_growth
    in_range: bool | None = None
    if conv != "monotone":
        in_range = False
    elif expected_order is None:
        notes.append("no expected order given: the asymptotic range is not judged")
    else:
        in_range = abs(p - expected_order) <= order_tolerance
        if not in_range:
            notes.append(f"observed order {p:.3g} differs from the expected {expected_order:.3g}")
    return ConvergenceEstimate(
        value_fine=f1, extrapolated=f1 + correction, order=p, error_estimate=abs(correction),
        band=band_abs / abs(f1) if f1 != 0 else math.inf, band_abs=band_abs, safety=safety, convergence=conv,
        asymptotic_ratio=ratio, in_asymptotic_range=in_range, notes=tuple(notes),
    )


def two_grid_convergence_index(
    f_coarse: float,
    f_fine: float,
    r: float,
    order: float,
    *,
    safety: float = GCI_SAFETY_TWO_GRID,
) -> ConvergenceEstimate:
    """Roache's two-grid GCI with an assumed (design) order; safety factor 3 by default.

    ``order`` must be finite and positive, ``safety`` finite and at least 1. ``band_abs`` is
    safety * |f_fine - f_coarse| / (r^p - 1) in the unit of the values; ``band`` divides it by |f_fine| and
    is inf for a zero fine value.
    """
    f2, f1 = (float(v) for v in _finite([f_coarse, f_fine], "values"))
    r21 = _ratio(r)
    p = _assumed_order(order)
    safety = _safety(safety)
    if f1 == f2:
        return ConvergenceEstimate(
            value_fine=f1, extrapolated=f1, order=p, error_estimate=0.0, band=0.0, band_abs=0.0, safety=safety,
            convergence="converged", notes=("the two values are equal",),
        )
    correction = _correction(f1, f2, r21, p, oscillatory=False)
    band_abs = safety * abs(f1 - f2) / _power_minus_one(r21, p)
    return ConvergenceEstimate(
        value_fine=f1, extrapolated=f1 + correction, order=p, error_estimate=abs(correction),
        band=band_abs / abs(f1) if f1 != 0 else math.inf, band_abs=band_abs, safety=safety, convergence="monotone",
        notes=("two meshes: order assumed, asymptotic range not checked",),
    )


#: Elements mapped at a time when the volume is integrated, to bound memory.
_VOLUME_CHUNK_ELEMENTS = 100_000


def characteristic_size(mesh) -> float:
    """Representative element size h = (total volume / number of elements)^(1/3), in metres (Celik 2008).

    The volume is the integral of the TET10 Jacobian determinant (a cubic, integrated exactly by the
    14-point rule), so curved elements count with their own volume and not that of their corner
    tetrahedron. Straight-sided meshes give the same value as the corner volumes.
    """
    from fea.fem.elemgeom import tet_jacobian_det
    from fea.fem.shape import tet_rule_degree

    if mesh.n_tets == 0:
        raise InputError("the mesh has no volume", code="empty_mesh")
    points, weights = tet_rule_degree(3)
    vol = 0.0
    for start in range(0, mesh.n_tets, _VOLUME_CHUNK_ELEMENTS):
        wdet, _ = tet_jacobian_det(mesh.nodes, mesh.tets[start:start + _VOLUME_CHUNK_ELEMENTS], points, weights)
        vol += float(wdet.sum())
    if not vol > 0:
        raise InputError("the mesh has no volume", code="empty_mesh")
    return (vol / mesh.n_tets) ** (1.0 / 3.0)


# ---------------------------------------------------------------------- internals
def _ratios(r) -> tuple[float, float]:
    """(r32, r21) from a scalar or a (coarse/medium, medium/fine) pair."""
    if np.ndim(r) == 0:
        rr = _ratio(r)
        return rr, rr
    a = np.asarray(r, dtype=np.float64).ravel()
    if a.size != 2:
        raise InputError("give one refinement ratio or two (coarse/medium, medium/fine)", code="bad_ratio")
    return _ratio(a[0]), _ratio(a[1])


def _classify(f3: float, f2: float, f1: float, r32: float, r21: float) -> Convergence:
    """How the three values behave; ``monotone`` and ``oscillatory`` mean that a positive order exists.

    With e = C h^p, q = e32/e21 = r21^p (r32^p - 1) / (r21^p - 1) rises with p from ln r32 / ln r21 at p = 0,
    so that, and not 1, is the limit of convergence when the ratios differ. An oscillating series
    (minus signs become plus) has |q| = 1 at p = 0.
    """
    e32, e21 = f3 - f2, f2 - f1
    if e21 == 0:
        return "converged"  # the two finest results agree exactly
    q = e32 / e21
    if q > 0:
        return "monotone" if q > math.log(r32) / math.log(r21) else "divergent"
    return "oscillatory" if q < -1 else "divergent"


#: Said when the three values fit no positive order. With unequal ratios that does not mean that the
#: differences grow: (4, 2, 1) on ratios (8, 2) has shrinking differences and still no power law.
_NO_ORDER_NOTE = (
    "no positive observed order exists for these values and refinement ratios: no extrapolated value, no band"
)


def _three_grid_order(f3: float, f2: float, f1: float, r32: float, r21: float) -> tuple[float, Convergence]:
    """Observed order and classification; an order below ``_ORDER_MIN`` is no convergence (``divergent``)."""
    conv = _classify(f3, f2, f1, r32, r21)
    if conv in ("converged", "divergent"):
        return math.nan, conv
    p = _solve_order((f3 - f2) / (f2 - f1), r32, r21)
    if p < _ORDER_MIN:
        return math.nan, "divergent"
    return p, conv


def _solve_order(q: float, r32: float, r21: float) -> float:
    """The positive p with |q| = r21^p (r32^p - s) / (r21^p - s), s = sign(q) (Celik et al. 2008, eq. 3-4).

    The logarithm of the right side is strictly increasing in p, so the root is unique and bracketing finds
    it. It is written with exp(-p ln r), which cannot overflow. Returns 0.0 when the root lies below
    ``_ORDER_MIN`` (the caller reports that as no convergence).
    """
    a, b, target = math.log(r32), math.log(r21), math.log(abs(q))
    if a == b:
        return target / b

    def g(p: float) -> float:
        if q > 0:
            return p * a + math.log(-math.expm1(-p * a)) - math.log(-math.expm1(-p * b)) - target
        return p * a + math.log1p(math.exp(-p * a)) - math.log1p(math.exp(-p * b)) - target

    lo = hi = 1.0
    while g(hi) < 0.0:
        hi *= 2.0
    while g(lo) > 0.0:
        lo *= 0.5
        if lo < _ORDER_MIN:
            return 0.0
    return lo if lo == hi else float(brentq(g, lo, hi, xtol=1e-300, rtol=1e-14))


def _power_minus_one(r: float, p: float) -> float:
    """r^p - 1, inf when it overflows."""
    x = p * math.log(r)
    return math.expm1(x) if x < 700.0 else math.inf


def _correction(fine: float, medium: float, r21: float, p: float, *, oscillatory: bool) -> float:
    """What Richardson extrapolation adds to the fine value; its size is the fine-grid error estimate.

    Errors of one sign, e = C h^p: f_fine - f_medium = e_fine (1 - r^p), so the limit is
    f_fine + (f_fine - f_medium) / (r^p - 1). Errors of alternating sign, e_medium = -r^p e_fine:
    f_fine - f_medium = e_fine (1 + r^p), so the limit is f_fine - (f_fine - f_medium) / (r^p + 1).
    """
    if not math.isfinite(p) or p <= 0:
        return math.nan
    if oscillatory:
        return -(fine - medium) / (_power_minus_one(r21, p) + 2.0)
    return (fine - medium) / _power_minus_one(r21, p)


def _extrapolate(fine: float, medium: float, r21: float, p: float) -> float:
    """Richardson for errors of one sign: f_ext = f_fine + (f_fine - f_medium) / (r^p - 1)."""
    return fine + _correction(fine, medium, r21, p, oscillatory=False)
