"""results.compare_cards and results.export_card: two confidence cards side by side, and one card as a text to keep.

Both only read. What differs between two cards, and how a card is written out, is in ``fea.studies.confidence``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from fea.commands._resultio import Args, OpenResult, ResultArgs, js, open_result
from fea.core.errors import NotFoundError
from fea.engine.registry import Context, command


class CompareCardsArgs(Args):
    result_id: str = Field(description="First result, 'A' in the answer. results.list shows the stored results.")
    other_id: str = Field(description="Second result, 'B' in the answer.")


class CompareCardsOutput(BaseModel):
    same: bool = Field(description="True: both cards have the same status, fidelity, error bands, check outcomes and assumptions.")
    summary: list[str] = Field(description="What differs, a sentence each, ready to show. 'A' and 'B' are the two results.")
    a: str = Field(description="result_id of A.")
    b: str = Field(description="result_id of B.")
    same_study: bool = Field(description=(
        "True: one study on one part, its mesh and way of solving aside. Only then is the number of one held against the error band of the other."))
    coverage: list[str] = Field(description="Whether the error band of the coarser run covers the number of the other. Empty unless same_study.")
    details: dict[str, Any] = Field(description=(
        "The same as data: status and fidelity (A, B), bands and checks that differ, assumptions_only_a, assumptions_only_b."))
    notes: list[str]


class ExportCardArgs(ResultArgs):
    format: Literal["markdown", "json", "text"] = Field("markdown", description=(
        "markdown: headings and a table of the checks, for a report. json: every field, for a program. text: as results.confidence shows it."))


class ExportCardOutput(BaseModel):
    result_id: str
    format: str
    status: str = Field(description="pass, warn, fail or info.")
    text: str = Field(description="The whole card in the format asked for. Nothing is written to disk.")


def _card_of(res: OpenResult) -> tuple[Any, Any]:
    """The stored result, without its fields, and its card; a result without one is refused by name."""
    from fea.results import store
    from fea.studies.confidence import card_from_result

    stored = store.load_result(res.ws, res.result_id, fields=[])
    if stored.confidence is None and "status" not in ((stored.summary or {}).get("confidence") or {}):
        raise NotFoundError(f"result '{res.result_id}' has no confidence card, so nobody graded its numbers", code="no_confidence_card",
                            hint="results.confidence lists the checks that are stored with it; study.run makes a result with a card")
    return stored, card_from_result(stored)


@command("results.compare_cards", summary="What differs between the confidence cards of two results: checks, error bands, assumptions.",
         input=CompareCardsArgs, output=CompareCardsOutput, tags=("results",))
def compare(ctx: Context, args: CompareCardsArgs) -> CompareCardsOutput:
    """Use it to see what a finer mesh, another solver or a changed study did to the trust in the numbers. When both results are of
    one study it also says whether the error band of the coarser run covers the number of the other: the honest test of a band."""
    from fea.studies.confidence import compare_cards
    from fea.studies.evidence import headline_values, same_but_for_mesh

    (first, a), (second, b) = _card_of(open_result(ctx.workspace, args.result_id)), _card_of(open_result(ctx.workspace, args.other_id))
    one_study = same_but_for_mesh(first.study, second.study)
    values = {"values_a": headline_values(first), "values_b": headline_values(second)} if one_study else {}
    found = compare_cards(a, b, **values)
    notes = [] if one_study else ["The two results are not of one study on one part, so the number of one says nothing about the error of the other: "
                                  "their numbers were not compared."]
    if args.result_id == args.other_id:
        notes = ["Both ids name the same result."]
    data = found.model_dump(mode="json", exclude={"summary", "coverage", "label_a", "label_b"})
    return CompareCardsOutput(same=found.same, summary=found.summary, a=args.result_id, b=args.other_id, same_study=one_study,
                              coverage=found.coverage, details=js(data), notes=notes)


@command("results.export_card", summary="The confidence card of a result as Markdown, JSON or plain text, to put into a report.",
         input=ExportCardArgs, output=ExportCardOutput, tags=("results",))
def export(ctx: Context, args: ExportCardArgs) -> ExportCardOutput:
    """The whole card: status, checks, error bands with what they leave out, assumptions by who made them, and what no band covers."""
    import json

    from fea.studies.confidence import card_json, card_markdown, card_text

    _, card = _card_of(open_result(ctx.workspace, args.result_id))
    if args.format == "json":
        text = json.dumps(js(card_json(card)), indent=2, ensure_ascii=False, allow_nan=False)
    else:
        text = (card_markdown if args.format == "markdown" else card_text)(card)
    return ExportCardOutput(result_id=args.result_id, format=args.format, status=card.status, text=text)
