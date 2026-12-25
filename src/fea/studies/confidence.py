"""The confidence card: what was checked, what passed, what was assumed, and how far off the numbers could be.

The card is read by the owner and by an AI client explaining the result, so its text is short and plain
and never overstates. Status rule: any failed check fails the card; any warning makes it a warning; an
unknown error band is at best a warning; a result with no gates at all is a warning.

Where things live on ``ConfidenceCard``: ``error_band`` holds one entry per quantity, ``None`` when the band
is unknown (the engine never invents one); ``error_band_method`` says how each band was obtained, or why
there is none; each band also has a check of ``kind`` "error_band" named ``error_band.<quantity>`` that
carries the full wording and the grade against the target; ``scope`` says what the bands do not cover.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from fea.core.errors import InputError
from fea.core.results import Assumption, Check, ConfidenceCard, ResultSet, Status
from fea.studies.errorband import (
    NOT_COVERED,
    NOT_PRESCRIBED,
    ErrorBand,
    _cap,
    combine_bands,
    leaving_out,
    stated_band,
    unknown_band,
)
from fea.studies.gates import (
    BAND_PREFIX,
    EIGEN_RESIDUAL,
    EQUILIBRIUM,
    EVIDENCE,
    FIDELITY,
    HEALING,
    NL_CONVERGED,
    RESIDUAL,
    STRESS_PEAK,
    THERMAL_BALANCE,
    GateDefaults,
    _check_fidelity,
    _d,
    about_percent_text,
    canonical_checks,
    check_title,
    fidelity_gate,
    percent_text,
    sci_text,
)

__all__ = ["CardComparison", "attach", "band_check", "build_card", "card_from_result", "card_markdown", "card_text",
           "compare_cards", "headline"]

#: Order in which quantities are named on the card.
QUANTITY_ORDER = ("stress", "displacement", "frequency", "higher_frequencies", "buckling_factor", "higher_buckling_factors",
                  "temperature")
#: Importance of failed or warned checks when picking the card's top facts (lower = first).
CHECK_PRIORITY = {
    "geometry_gate": 0, "geometry_healing": 1, "mesh_validity": 2, "solver_residual": 3, "nonlinear_converged": 4,
    "equilibrium": 5, "stress_peak": 6, "rigid_body_modes": 7, "eigen_residual": 8, "thermal_balance": 9,
    "buckling_yield": 9, "buckling_mode_place": 9, "stress_above_yield": 9, "energy_balance": 10, "eigen_determinism": 11, "symmetry": 12, "mesh_quality": 13, "mesh_through_thickness": 14,
    "nonlinear_iteration_limit": 15, "nonlinear_cutbacks": 16, "fidelity": 17, "evidence": 18,
}
#: The scope statement every card carries in ``ConfidenceCard.scope``: what no numerical band covers.
#: An assumption handed in with this topic is a scope statement too and is moved there.
SCOPE_TOPIC = "scope"
SCOPE_TEXT = ("The error bands cover numerical error only (mesh and solver). They do not cover "
              + ", ".join(NOT_COVERED[:-1]) + f", or {NOT_COVERED[-1]}.")
_SOURCE_ORDER = ("owner", "default", "engine")
_FIDELITY_RANK = {"quick": 0, "custom": 1, "accurate": 2}


# --------------------------------------------------------------------------- building
def _bands(error_bands: Iterable[ErrorBand] | Mapping[str, ErrorBand | float | None]) -> list[ErrorBand]:
    if isinstance(error_bands, Mapping):
        out = []
        for q, b in error_bands.items():
            if isinstance(b, ErrorBand):
                out.append(b)
            elif b is None:
                out.append(unknown_band(q, "no evidence was given for this quantity"))
            else:
                out.append(stated_band(q, float(b)))
        return out
    return list(error_bands)


def band_check(band: ErrorBand, fidelity: str, defaults: GateDefaults | None = None, *, mesh: str = "") -> Check:
    """The card check for one quantity's band, graded against the target for the fidelity.

    ``mesh`` names a mesh that was made with a given element size: the text then does not call the target by a level.
    """
    d = _d(defaults)
    target = d.band_targets.get(fidelity, {}).get(band.quantity, d.band_target_other.get(fidelity, 0.05))
    text = " ".join(x for x in (band.full_summary, band.detail, *band.warnings) if x)
    if band.band is None:
        status: Status = "warn"
    elif band.warnings:
        status = "warn"
    elif band.band > target:
        status = "warn"
        text += f" This is wider than the {'' if mesh else fidelity + ' '}target of {percent_text(target)}."
    else:
        status = "pass"
    details = band.model_dump(mode="json", exclude={"summary", "detail", "warnings"}, exclude_none=True)
    return Check(name=BAND_PREFIX + band.quantity, kind="error_band", unit="1", status=status, message=text,
                 value=band.band, limit=target, details=details)


def _dedupe(items: Iterable[Assumption]) -> list[Assumption]:
    seen, out = set(), []
    for a in items:
        key = (a.text.strip(), a.source)
        if key not in seen:
            seen.add(key)
            out.append(a)
    return out


def _as_band_check(c: Check) -> Check:
    """A check handed in under a band name is a band check, whatever kind it was given."""
    if c.name.startswith(BAND_PREFIX) and c.kind != "error_band":
        return c.model_copy(update={"kind": "error_band"})
    return c


def _finite_band(x: float | None) -> float | None:
    """A band as the card stores it: a finite number, or None for unknown (never NaN)."""
    return float(x) if x is not None and math.isfinite(x) else None


def build_card(*, fidelity: str, checks: Iterable[Check] = (), assumptions: Iterable[Assumption] = (),
               error_bands: Iterable[ErrorBand] | Mapping[str, ErrorBand | float | None] = (),
               owner_assumptions: Iterable[str] = (), study_type: str | None = None,
               not_run: Mapping[str, str] | None = None, defaults: GateDefaults | None = None,
               other_errors: Mapping[str, Iterable[Mapping[str, Any]]] | None = None,
               mesh: str = "", mesh_note: str = "") -> ConfidenceCard:
    """Assemble the card from gate checks, assumptions and error bands, and apply the status rule.

    ``error_bands`` may be ``ErrorBand`` objects (several per quantity are combined conservatively) or a
    mapping of quantity to band, where a number is a stated band and ``None`` an unknown one. With a
    ``study_type``, every quantity that type must state gets a band, unknown if no evidence was given.
    ``owner_assumptions`` are the owner's own words (``StudySpec.assumptions``), kept verbatim.
    ``not_run`` maps a gate that could not be run to the reason; the fidelity statement lists them.

    ``other_errors`` (quantity -> entries ``{"source", "text"}`` plus ``"low"``, ``"high"``, ``"unit"`` when
    measured) names error sources a band leaves out, in addition to those the bands carry themselves
    (``ErrorBand.other_errors``). They go to ``ConfidenceCard.other_errors`` and into the band's method text,
    its check and the headline, so the band is never shown without them.

    ``mesh`` names a mesh that was made with a given element size ("3 mm mesh"). The card then says "on the 3 mm mesh"
    where it would name the fidelity level, which such a mesh was not made at; ``fidelity`` still picks the limits.
    ``mesh_note`` is one sentence more for the fidelity statement (a mesh that did not reach its size).

    Checks that came in under another runner's name for the same thing are merged (``gates.canonical_checks``).
    """
    d = _d(defaults)
    fid = _check_fidelity(fidelity)
    combined = combine_bands(_bands(error_bands))
    for q in d.required_bands.get(study_type, []) if study_type else []:
        if q not in combined:
            combined[q] = unknown_band(q, "no evidence was given for this quantity")
    for q, entries in (other_errors or {}).items():
        band = combined.get(q) or unknown_band(q, "no evidence was given for this quantity")
        for entry in entries:
            band = leaving_out(band, str(entry.get("source") or ""), str(entry.get("text") or ""),
                               low=entry.get("low"), high=entry.get("high"), unit=str(entry.get("unit") or ""))
        combined[q] = band
    given = [_as_band_check(c) for c in canonical_checks(checks)]
    kept_bands = [c for c in given if _is_band(c) and _quantity(c) not in combined]
    if not combined and not kept_bands:
        combined["result"] = unknown_band("result", "no error band was stated for this result")

    gate_checks = [c for c in given if c.name != FIDELITY and not _is_band(c)]
    fid_checks = [c for c in given if c.name == FIDELITY]
    if not fid_checks:
        meshes = max((b.n_meshes or 0 for b in combined.values() if b.n_meshes and b.n_meshes >= 2), default=0)
        estimate = any("estimator" in (b.method, *b.members) for b in combined.values() if b.band is not None)
        said = fidelity_gate(fid, study_type=study_type, checks=gate_checks, convergence_meshes=meshes,
                             error_estimate=estimate, not_run=not_run, mesh=mesh.strip(), defaults=d)
        if mesh_note.strip():
            said = said.model_copy(update={"message": f"{said.message} {mesh_note.strip()}"})
        fid_checks = [said]
    if not any(c.status != "info" for c in gate_checks):
        gate_checks.append(Check(name=EVIDENCE, kind="note", status="warn",
                                 message="No verification gate was run on this result, so nothing backs its numbers."))
    band_checks = [*kept_bands, *(band_check(b, fid, d, mesh=mesh.strip()) for b in combined.values())]
    all_checks = [*fid_checks, *gate_checks, *band_checks]

    owner = [Assumption(text=t, source="owner") for t in owner_assumptions if t and t.strip()]
    stated = _dedupe([*owner, *assumptions])
    scope = list(dict.fromkeys([SCOPE_TEXT, *(a.text for a in stated if a.topic == SCOPE_TOPIC)]))

    statuses = {c.status for c in all_checks}
    status: Status = "fail" if "fail" in statuses else "warn" if "warn" in statuses else "pass"
    error_band = {_quantity(c): _finite_band(c.value) for c in kept_bands}
    method = {_quantity(c): "stated as a check" for c in kept_bands}
    left_out: dict[str, list[dict[str, Any]]] = {}
    for q, b in combined.items():
        error_band[q] = _finite_band(b.band)
        method[q] = b.how_text  # what the band leaves out is in ``other_errors``: said once
        if b.other_errors:
            left_out[q] = [dict(entry) for entry in b.other_errors]
    return ConfidenceCard(status=status, fidelity=fid, error_band=error_band, error_band_method=method,
                          checks=all_checks, assumptions=[a for a in stated if a.topic != SCOPE_TOPIC], scope=scope,
                          other_errors=left_out)


# --------------------------------------------------------------------------- reading the card
def _is_band(c: Check) -> bool:
    return c.kind == "error_band"


def _quantity(c: Check) -> str:
    return c.name[len(BAND_PREFIX):] if c.name.startswith(BAND_PREFIX) else c.name


def _gate_checks(card: ConfidenceCard) -> list[Check]:
    return [c for c in card.checks if not _is_band(c)]


def _quantity_key(q: str) -> tuple[int, str]:
    return (QUANTITY_ORDER.index(q) if q in QUANTITY_ORDER else len(QUANTITY_ORDER), q)


def _band_checks(card: ConfidenceCard) -> list[Check]:
    return sorted((c for c in card.checks if _is_band(c)), key=lambda c: _quantity_key(_quantity(c)))


def _band_map(card: ConfidenceCard) -> dict[str, float | None]:
    """Quantity -> band (None = unknown) in card order: ``error_band``, plus any band check it does not name.

    A quantity that only ``other_errors`` names is listed too, with an unknown band.
    """
    out: dict[str, float | None] = dict.fromkeys(card.other_errors)
    out.update({_quantity(c): c.value for c in _band_checks(card)})
    out.update(card.error_band)
    return {q: out[q] for q in sorted(out, key=_quantity_key)}


def _band_sentence(card: ConfidenceCard, quantity: str, band: float | None) -> str:
    """One sentence for a band that has no check of its own (a card built by hand)."""
    how = card.error_band_method.get(quantity, "")
    name = _cap(quantity.replace("_", " "))
    if band is None:
        return f"{name} band unknown" + (f": {how.removeprefix('unknown: ')}." if how else ".")
    return f"{name} within {about_percent_text(band)}" + (f" ({how})." if how else ".")


def _band_lines(card: ConfidenceCard) -> list[tuple[str, bool]]:
    """(text, is a warning) per quantity, in card order: the band check's wording when there is one."""
    by = {_quantity(c): c for c in _band_checks(card)}
    return [(by[q].message, by[q].status == "warn") if q in by else (_band_sentence(card, q, band), band is None)
            for q, band in _band_map(card).items()]


def _other_errors(card: ConfidenceCard, quantity: str) -> list[dict[str, Any]]:
    """The error sources a quantity's band leaves out: the card's ``other_errors``, else those in its band check."""
    found = card.other_errors.get(quantity)
    if found:
        return [dict(entry) for entry in found]
    for c in _band_checks(card):
        if _quantity(c) == quantity:
            return [dict(entry) for entry in (c.details or {}).get("other_errors") or []]
    return []


def _entry_text(entry: Mapping[str, Any]) -> str:
    return str(entry.get("text") or entry.get("source") or "another error source").rstrip(".")


def _other_line(entry: Mapping[str, Any]) -> str:
    """One error source a band leaves out: its name, what it does, and the range it gives when measured."""
    source = str(entry.get("source") or "another error source").replace("_", " ")
    text = str(entry.get("text") or "").rstrip(".")
    line = f"Not in this band, {source}: {text}" if text else f"Not in this band: {source}"
    low, high = entry.get("low"), entry.get("high")
    if low is not None and high is not None:
        unit = str(entry.get("unit") or "").strip()
        line += f" (measured: {float(low):.6g} to {float(high):.6g}{' ' + unit if unit else ''})"
    return line + "."


def _band_blocks(card: ConfidenceCard) -> list[tuple[str, str, bool, list[str]]]:
    """(quantity, band line, is a warning, lines for what the band leaves out) per quantity, in card order.

    The band line is the band check's wording without the left-out sources, which follow it one per line.
    """
    also = _also(card)
    out = []
    for (q, _), (text, warn) in zip(_band_map(card).items(), _band_lines(card), strict=True):
        entries = _other_errors(card, q)
        if q in also:
            text = text.replace(f"; not in this band: {also[q]}", "")
        out.append((q, text, warn, [_other_line(entry) for entry in entries]))
    return out


def _counts(card: ConfidenceCard) -> dict[str, int]:
    counted = [c for c in _gate_checks(card) if c.status != "info"]
    return {"total": len(counted), "pass": sum(c.status == "pass" for c in counted),
            "warn": sum(c.status == "warn" for c in counted), "fail": sum(c.status == "fail" for c in counted)}


def _assumptions(card: ConfidenceCard) -> list[Assumption]:
    """The card's assumptions without scope statements (those live in ``card.scope``)."""
    return [a for a in card.assumptions if a.topic != SCOPE_TOPIC]


def _scope(card: ConfidenceCard) -> list[str]:
    return list(dict.fromkeys([*card.scope, *(a.text for a in card.assumptions if a.topic == SCOPE_TOPIC)]))


def _assumption_counts(card: ConfidenceCard) -> dict[str, int]:
    real = _assumptions(card)
    return {s: sum(a.source == s for a in real) for s in _SOURCE_ORDER}


def _also(card: ConfidenceCard) -> dict[str, str]:
    """Quantity -> the error sources its band leaves out and must be read with, as one phrase."""
    found = {q: "; ".join(dict.fromkeys(_entry_text(entry) for entry in _other_errors(card, q)))
             for q in _band_map(card)}
    return {q: text for q, text in found.items() if text}


def _band_clause(card: ConfidenceCard) -> str:
    """The bands for the headline; a band that leaves an error source out is never named without it."""
    also = _also(card)
    parts = []
    for q, band in _band_map(card).items():
        name = q.replace("_", " ")
        part = f"{name} band unknown" if band is None else f"{name} within {about_percent_text(band)}"
        if band is not None and NOT_PRESCRIBED in card.error_band_method.get(q, ""):
            part += " where it is not prescribed"
        parts.append(f"{part}, not counting {also[q]}" if also.get(q) else part)
    return ", ".join(parts) if parts else "no error band stated"


def _assumption_clause(card: ConfidenceCard) -> str:
    n = _assumption_counts(card)

    def are(k: int) -> str:
        return "is" if k == 1 else "are"

    defaults = "1 is a default" if n["default"] == 1 else f"{n['default']} are defaults"
    text = f"{n['owner']} assumption{'s' if n['owner'] != 1 else ''} {are(n['owner'])} yours, {defaults}"
    if n["engine"]:
        text += f", {n['engine']} {'was' if n['engine'] == 1 else 'were'} made by the engine"
    return text


def _mesh_label(card: ConfidenceCard) -> str:
    """What the fidelity statement calls a mesh that was made with a given element size ("3 mm mesh"); else empty."""
    for c in card.checks:
        if c.name == FIDELITY:
            return str((c.details or {}).get("mesh") or "")
    return ""


def _run_words(card: ConfidenceCard) -> str:
    """How the run is named: by its mesh when that was made with a given size, else by its fidelity level."""
    label = _mesh_label(card)
    return f"on the {label}" if label else f"at {card.fidelity} fidelity"


def _band_warnings(card: ConfidenceCard) -> list[str]:
    """The quantities whose error band is a warning (an unknown band is one)."""
    return [q for q, (_, warn) in zip(_band_map(card), _band_lines(card), strict=True) if warn]


def headline(card: ConfidenceCard) -> str:
    """One sentence: checks passed at the fidelity (or on the mesh), the error bands, and whose assumptions they are.

    "Passed 10 of 11 checks with 1 warning at accurate fidelity; ..." for a run named by its level, and "Passed 10 of 11
    checks on the 10 mm mesh, with 1 warning; ..." for one named by its mesh.

    When every check passed and only an error band warns, the sentence says so: the card's status is a warning then,
    and "passed 10 of 10 checks" alone would not say why.
    """
    k = _counts(card)
    # A mesh is named with the checks, and the warnings come after a comma: "with 1 warning on the 10 mm mesh" reads as a
    # warning on the mesh. A fidelity level cannot be read that way and closes the clause, as it always did.
    on_mesh = f" {_run_words(card)}," if _mesh_label(card) else ""
    if k["fail"]:
        failed = ", ".join(_title(c).lower() for c in _gate_checks(card) if c.status == "fail")
        first = f"Failed {k['fail']} of {k['total']} checks ({failed}){on_mesh}"
        if k["warn"]:
            first += f" with {k['warn']} warning{'s' if k['warn'] != 1 else ''}"
    elif k["warn"]:
        first = f"Passed {k['pass']} of {k['total']} checks{on_mesh} with {k['warn']} warning{'s' if k['warn'] != 1 else ''}"
    else:
        first = f"Passed {k['pass']} of {k['total']} checks{on_mesh}"
        warned = _band_warnings(card)
        if warned:
            first += (f" with a warning on the {warned[0].replace('_', ' ')} band" if len(warned) == 1
                      else f" with warnings on {len(warned)} error bands")
    first = first.rstrip(",") if on_mesh else f"{first} {_run_words(card)}"
    return f"{first}; {_band_clause(card)}; {_assumption_clause(card)}."


def _first_sentence(text: str) -> str:
    head = text.split(". ")[0].rstrip(".")
    return head + "."


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:] if text[:2] != text[:2].upper() else text


def _balance_fact(card: ConfidenceCard) -> str | None:
    by = {c.name: c for c in _gate_checks(card) if c.status == "pass"}
    parts = []
    if EQUILIBRIUM in by and by[EQUILIBRIUM].value is not None:
        parts.append(f"loads and reactions balance (imbalance {percent_text(by[EQUILIBRIUM].value)})")
    if THERMAL_BALANCE in by and by[THERMAL_BALANCE].value is not None:
        parts.append(f"heat in matches heat out (difference {percent_text(by[THERMAL_BALANCE].value)})")
    if NL_CONVERGED in by:
        parts.append("the nonlinear solve reached the full load")
    if EIGEN_RESIDUAL in by and by[EIGEN_RESIDUAL].value is not None:
        parts.append(f"every mode satisfies the eigen equation to {sci_text(by[EIGEN_RESIDUAL].value)}")
    if RESIDUAL in by and by[RESIDUAL].value is not None:
        # a check without a limit was accepted on its backward error, and carries that
        kind = "residual" if by[RESIDUAL].limit is not None else "backward error"
        parts.append(f"the solver {kind} is {sci_text(by[RESIDUAL].value)}")
    if not parts:
        return None
    text = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return text[:1].upper() + text[1:] + "."


def _facts(card: ConfidenceCard, n: int = 3) -> list[str]:
    """The most important facts first: failures, prominent warnings, the bands, other warnings, the rest."""
    gates = _gate_checks(card)
    cand: list[tuple[int, int, str]] = []
    for c in gates:
        prio = CHECK_PRIORITY.get(c.name, 50)
        if c.status == "fail":
            cand.append((0, prio, c.message))
        elif c.status == "warn" and c.name in (HEALING, STRESS_PEAK):
            cand.append((1, prio, c.message))
    bands = _band_lines(card)
    if bands:
        cand.append((2, 0, "Error bands: " + "; ".join(_lower_first(_first_sentence(text)).rstrip(".")
                                                       for text, _ in bands) + "."))
    for c in gates:
        if c.status == "warn" and c.name not in (HEALING, STRESS_PEAK):
            cand.append((3, CHECK_PRIORITY.get(c.name, 50), c.message))
    balance = _balance_fact(card)
    if balance:
        cand.append((4, 0, balance))
    cand.append((5, 0, _cap(_assumption_clause(card)) + "; the error bands cover numerical error only, not "
                 "material data, loads or supports."))
    cand.sort(key=lambda t: (t[0], t[1]))
    out: list[str] = []
    for _, _, text in cand:
        if text not in out:
            out.append(text)
        if len(out) == n:
            break
    return out


_SOURCE_TITLE = {"owner": "Yours", "default": "Defaults", "engine": "Made by the engine"}


def _grouped(checks: Iterable[Check]) -> dict[str, list[Check]]:
    groups: dict[str, list[Check]] = {"pass": [], "warn": [], "fail": [], "info": []}
    for c in checks:
        groups[c.status].append(c)
    return groups


def _title(check: Check) -> str:
    """The title of a check: that of the name it was reported under, when the card renamed it."""
    return check_title(str((check.details or {}).get("reported_as") or check.name))


def card_text(card: ConfidenceCard) -> str:
    """Short plain-text rendering: status line, the three most important facts, checks, bands, assumptions.

    Under each band stand the error sources it leaves out (``ConfidenceCard.other_errors``): the source, what
    it does, and the range it gives when it was measured.
    """
    lines = [f"Status: {card.status.upper()}. {headline(card)}", "", "Most important:"]
    lines += [f"{i}. {f}" for i, f in enumerate(_facts(card), start=1)]
    groups = _grouped(_gate_checks(card))
    for key, title in (("pass", "Passed"), ("warn", "Warnings"), ("fail", "Failed")):
        lines.append("")
        if groups[key]:
            lines.append(f"{title} ({len(groups[key])}):")
            lines += [f"- {c.message}" for c in groups[key]]
        elif key == "warn" and _band_warnings(card):  # the status is a warning for an error band: do not say "none"
            lines.append(f"{title}: none among the checks; see the error bands.")
        else:
            lines.append(f"{title}: none.")
    blocks = _band_blocks(card)
    if blocks:
        lines += ["", "Error bands:"]
        for _, text, warn, left_out in blocks:
            lines.append(f"- {'(warning) ' if warn else ''}{text}")
            lines += [f"  {line}" for line in left_out]  # directly under the band they belong to
    if groups["info"]:
        lines += ["", "Notes:"] + [f"- {c.message}" for c in groups["info"]]
    for src in _SOURCE_ORDER:
        items = [a for a in _assumptions(card) if a.source == src]
        if items:
            lines += ["", f"Assumptions, {_SOURCE_TITLE[src].lower()} ({len(items)}):"]
            lines += [f"- {a.text}" for a in items]
    scope = _scope(card)
    if scope:
        lines += ["", *scope]
    return "\n".join(lines)


def _md(text: str) -> str:
    return text.replace("|", "\\|")


def card_markdown(card: ConfidenceCard) -> str:
    """The card as Markdown: status, top facts, a checks table, assumptions grouped by who made them."""
    icon = {"pass": "PASS", "warn": "WARNING", "fail": "FAIL", "info": "NOTE"}
    lines = [f"**{icon[card.status]}** {_run_words(card)}. {headline(card)}", "", "#### Most important", ""]
    lines += [f"{i}. {_md(f)}" for i, f in enumerate(_facts(card), start=1)]
    lines += ["", "#### Checks", "", "| Status | Check | Detail |", "|---|---|---|"]
    groups = _grouped([*_gate_checks(card), *_band_checks(card)])
    blocks = {q: (text, left_out) for q, text, _, left_out in _band_blocks(card)}
    for key in ("fail", "warn", "pass", "info"):
        for c in groups[key]:
            title, detail = _title(c), c.message
            if _is_band(c):
                title = f"Error band, {_quantity(c).replace('_', ' ')}"
                text, left_out = blocks.get(_quantity(c), (c.message, []))
                detail = "<br>".join([text, *left_out])  # what the band leaves out, in the same cell, under it
            lines.append(f"| {icon[c.status]} | {_md(title)} | {_md(detail)} |")
    for src in _SOURCE_ORDER:
        items = [a for a in _assumptions(card) if a.source == src]
        if items:
            lines += ["", f"#### Assumptions: {_SOURCE_TITLE[src].lower()}", ""]
            lines += [f"- {_md(a.text)}" for a in items]
    lines += [x for text in _scope(card) for x in ("", f"_{_md(text)}_")]
    return "\n".join(lines)


# --------------------------------------------------------------------------- result sets
def attach(result: ResultSet, card: ConfidenceCard) -> ResultSet:
    """Put the card on the result: ``result.confidence``, its checks and assumptions, and a short summary.

    The result's checks and assumptions are replaced: build the card from them first.
    ``result.summary["confidence"]`` holds the headline numbers only (JSON-safe); the card itself is
    ``result.confidence``. ``fea.studies.run`` does not call this: a run keeps the checks that it made itself in
    ``result.checks`` and sets ``result.confidence``, which is stored whole and which ``card_from_result`` and every command read.
    This is for a caller that builds a card for a result of its own and wants the short summary with it.
    """
    result.confidence = card.model_copy(deep=True)
    result.checks = [c.model_copy() for c in card.checks]
    result.assumptions = [a.model_copy() for a in card.assumptions]
    result.summary["confidence"] = {
        "status": card.status, "fidelity": card.fidelity, "error_band": dict(card.error_band),
        "error_band_method": dict(card.error_band_method),
        "other_errors": {q: [dict(entry) for entry in entries] for q, entries in card.other_errors.items()},
        "scope": _scope(card), "headline": headline(card),
        "checks": _counts(card), "assumptions": _assumption_counts(card),
    }
    return result


def card_from_result(result: ResultSet) -> ConfidenceCard:
    """The card a result carries: ``result.confidence``, or one put together from its summary and checks.

    The second form serves a result whose card was dropped on the way (stored before results kept the
    card): the summary gives status, fidelity and bands; the result's own checks and assumptions the rest.
    """
    if result.confidence is not None:
        return result.confidence
    conf = result.summary.get("confidence")
    if not isinstance(conf, Mapping) or "status" not in conf or "fidelity" not in conf:
        raise InputError("this result carries no confidence card", hint="build one with build_card and attach it")
    bands = {str(q): _finite_band(b) for q, b in dict(conf.get("error_band") or {}).items()}
    rows = list(result.assumptions)
    left_out = {str(q): [dict(entry) for entry in entries] for q, entries in dict(conf.get("other_errors") or {}).items()}
    return ConfidenceCard(status=conf["status"], fidelity=conf["fidelity"], error_band=bands,
                          error_band_method=dict(conf.get("error_band_method") or {}), other_errors=left_out,
                          checks=[_as_band_check(c) for c in result.checks],
                          assumptions=[a for a in rows if a.topic != SCOPE_TOPIC],
                          scope=list(dict.fromkeys([*(conf.get("scope") or []),
                                                    *(a.text for a in rows if a.topic == SCOPE_TOPIC)])))


# --------------------------------------------------------------------------- comparing
class CheckChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    status_a: Status | None = None  # None: the check is not on card A
    status_b: Status | None = None
    message_a: str | None = None
    message_b: str | None = None


class BandChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quantity: str
    band_a: float | None = None  # None: unknown or not stated
    band_b: float | None = None


class CardComparison(BaseModel):
    """What differs between two runs' evidence, e.g. quick against accurate, or variant against variant."""

    model_config = ConfigDict(extra="forbid")

    label_a: str
    label_b: str
    status: tuple[Status, Status]
    fidelity: tuple[str, str]
    bands: list[BandChange] = Field(default_factory=list)
    checks: list[CheckChange] = Field(default_factory=list)
    assumptions_only_a: list[str] = Field(default_factory=list)
    assumptions_only_b: list[str] = Field(default_factory=list)
    coverage: list[str] = Field(default_factory=list)  # whether one run's band covers the other's value
    summary: list[str] = Field(default_factory=list)

    @property
    def same(self) -> bool:
        return (self.status[0] == self.status[1] and self.fidelity[0] == self.fidelity[1] and not self.bands
                and not self.checks and not self.assumptions_only_a and not self.assumptions_only_b)


def _status_map(card: ConfidenceCard) -> dict[str, list[Check]]:
    out: dict[str, list[Check]] = {}
    for c in _gate_checks(card):
        out.setdefault(c.name, []).append(c)
    return out


def _worst(checks: list[Check]) -> Check:
    rank = {"fail": 0, "warn": 1, "pass": 2, "info": 3}
    return min(checks, key=lambda c: rank[c.status])


def _band_text(x: float | None) -> str:
    return "unknown" if x is None else about_percent_text(x)


def compare_cards(a: ConfidenceCard, b: ConfidenceCard, *, values_a: Mapping[str, float] | None = None,
                  values_b: Mapping[str, float] | None = None, labels: tuple[str, str] = ("A", "B"),
                  band_rtol: float = 1e-3) -> CardComparison:
    """What differs between two cards: status, fidelity, bands, check outcomes and assumptions.

    With ``values_a`` and ``values_b`` (quantity -> headline value), also says whether each run's band
    covers the other run's value: the honest test of a quick band against an accurate run.
    """
    la, lb = labels
    summary: list[str] = []
    if a.status != b.status:
        summary.append(f"Status changed from {a.status} ({la}) to {b.status} ({lb}).")
    if _mesh_label(a) or _mesh_label(b):  # a mesh made with a given size is named by it, not by a level
        if _run_words(a) != _run_words(b):
            summary.append(f"{la} ran {_run_words(a)}, {lb} {_run_words(b)}.")
    elif a.fidelity != b.fidelity:
        summary.append(f"{la} ran at {a.fidelity} fidelity, {lb} at {b.fidelity}.")

    bands = []
    ba, bb = _band_map(a), _band_map(b)
    for q in sorted(set(ba) | set(bb), key=_quantity_key):
        xa, xb = ba.get(q), bb.get(q)
        differ = (xa is None) != (xb is None) or (
            xa is not None and xb is not None and abs(xa - xb) > band_rtol * max(abs(xa), abs(xb), 1e-300))
        if differ:
            bands.append(BandChange(quantity=q, band_a=xa, band_b=xb))
            summary.append(f"{_cap(q.replace('_', ' '))} band: {_band_text(xa)} ({la}) against {_band_text(xb)} ({lb}).")
        for label, left_out in ((la, _also(a).get(q)), (lb, _also(b).get(q))):
            if left_out:
                summary.append(f"{label}'s {q.replace('_', ' ')} band does not count {left_out}.")

    changes = []
    sa, sb = _status_map(a), _status_map(b)
    for name in list(dict.fromkeys([*sa, *sb])):
        ca, cb = (_worst(sa[name]) if name in sa else None), (_worst(sb[name]) if name in sb else None)
        title = check_title(name).lower()
        if ca is None or cb is None:
            changes.append(CheckChange(name=name, status_a=ca.status if ca else None, status_b=cb.status if cb else None,
                                       message_a=ca.message if ca else None, message_b=cb.message if cb else None))
            summary.append(f"The {title} check is only on {la if ca else lb}.")
        elif ca.status != cb.status:
            changes.append(CheckChange(name=name, status_a=ca.status, status_b=cb.status, message_a=ca.message,
                                       message_b=cb.message))
            summary.append(f"The {title} check went from {ca.status} ({la}) to {cb.status} ({lb}).")

    ta = {x.text for x in _assumptions(a)}
    tb = {x.text for x in _assumptions(b)}
    only_a = [x.text for x in _assumptions(a) if x.text not in tb]
    only_b = [x.text for x in _assumptions(b) if x.text not in ta]
    if only_a:
        summary.append(f"{len(only_a)} assumption(s) only on {la}.")
    if only_b:
        summary.append(f"{len(only_b)} assumption(s) only on {lb}.")

    coverage = []
    if values_a and values_b:
        for q in values_a:
            if q not in values_b:
                continue
            # test the lower-fidelity run's band (or, at equal fidelity, the wider band) on the other's value
            runs = [(la, float(values_a[q]), ba.get(q), a.fidelity), (lb, float(values_b[q]), bb.get(q), b.fidelity)]
            if runs[0][3] != runs[1][3]:
                x = min(runs, key=lambda r: _FIDELITY_RANK.get(r[3], 1))
            else:
                x = max(runs, key=lambda r: -1.0 if r[2] is None else r[2])
            y = runs[1] if x is runs[0] else runs[0]
            if y[1] == 0.0:
                continue
            diff = abs(x[1] - y[1]) / abs(y[1])
            name = q.replace("_", " ")
            if x[2] is None:
                coverage.append(f"{x[0]}'s {name} band is unknown; its value differs from {y[0]}'s by {percent_text(diff)}.")
            else:
                verdict = "covers" if diff <= x[2] else "does not cover"
                coverage.append(f"{x[0]}'s {name} band ({about_percent_text(x[2])}) {verdict} {y[0]}'s value "
                                f"(they differ by {percent_text(diff)}).")
        summary += coverage
    if not summary:
        summary.append("The two cards carry the same evidence.")
    return CardComparison(label_a=la, label_b=lb, status=(a.status, b.status), fidelity=(a.fidelity, b.fidelity),
                          bands=bands, checks=changes, assumptions_only_a=only_a, assumptions_only_b=only_b,
                          coverage=coverage, summary=summary)


def card_json(card: ConfidenceCard) -> dict[str, Any]:
    """The card as JSON-safe data."""
    return card.model_dump(mode="json")
