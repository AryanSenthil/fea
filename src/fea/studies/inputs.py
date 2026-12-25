"""Which engine takes which input of the study contract, asked of the engines themselves.

An input that was added to the contract after an engine was written (``fea.core.study.added_inputs``) must be used by that
engine or refused by name. This module makes the table of who does which: for every such input it builds the smallest study
that uses it and asks ``fea.studies.run.supported``, the same question that is asked before every run. So the table cannot say
something else than a run does.

``python -m fea.studies.inputs`` prints the table as Markdown.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fea.core.study import ADDED_INPUTS, StudySpec, StudyType

__all__ = ["EXAMPLES", "InputRow", "example", "input_rows", "table_markdown"]

_S = StudyType
_FACE, _OTHER = {"by": "id", "ids": [2]}, {"by": "id", "ids": [1]}
_STRUCTURAL = (_S.STATIC, _S.THERMAL_STRESS, _S.BUCKLING, _S.NONLINEAR_STATIC, _S.QUASI_STATIC, _S.DYNAMIC)
_HEATED = tuple(t for t in _STRUCTURAL if t is not _S.THERMAL_STRESS)  # that one computes its temperatures
_EVENTS = (_S.QUASI_STATIC, _S.DYNAMIC)
_NEWTON = (_S.NONLINEAR_STATIC, *_EVENTS)
_PUSH = [{"kind": "pressure", "faces": _FACE, "magnitude": 1000.0}]

#: Input -> (the study types it has a meaning in, the smallest set of fields that uses it).
EXAMPLES: dict[str, tuple[tuple[StudyType, ...], dict[str, Any]]] = {
    "loads.moment": (_STRUCTURAL, {"loads": [{"kind": "moment", "faces": _FACE, "vector": [0.0, 0.0, 1.0]}]}),
    "loads.temperature_linear": (_HEATED, {"loads": [{"kind": "temperature_linear", "temperature": 310.0, "gradient": [0.0, 0.0, 10.0]}]}),
    "loads.temperature_result": (_HEATED, {"loads": [{"kind": "temperature_result", "result_id": "res_example"}]}),
    "supports.edge_displacement": ((_S.STATIC, _S.MODAL, _S.BUCKLING, *_NEWTON),
                                   {"supports": [{"kind": "edge_displacement", "edges": {"faces_a": _FACE, "faces_b": {"by": "id", "ids": [3]}}, "uz": 0.0}]}),
    "thermal.view_factor": ((_S.THERMAL, _S.THERMAL_STRESS, _S.ELECTRONICS_COOLING), {"thermal": [
        {"kind": "radiation", "faces": _FACE, "emissivity": 0.8, "ambient_temperature": 300.0, "view_factor": 0.5}]}),
    "initial_velocity": ((_S.DYNAMIC,), {"initial_velocity": [{"velocity": [0.0, 0.0, -1.0]}]}),
    "rigid_walls": (_EVENTS, {"rigid_walls": [{"point": [0.0, 0.0, -1.0], "normal": [0.0, 0.0, 1.0]}]}),
    "general_contact": (_EVENTS, {"general_contact": {"friction": 0.2}}),
    "nonlinear.residual_tolerance": (_NEWTON, {"nonlinear": {"residual_tolerance": 1e-6}}),
    "nonlinear.correction_tolerance": (_NEWTON, {"nonlinear": {"correction_tolerance": 1e-4}}),
    "nonlinear.max_iterations": (_NEWTON, {"nonlinear": {"max_iterations": 30}}),
    "nonlinear.arc_length": ((_S.NONLINEAR_STATIC,), {"nonlinear": {"arc_length": True}}),
    "nonlinear.load_stiffness": ((_S.NONLINEAR_STATIC,), {"nonlinear": {"load_stiffness": "full"}, "loads": _PUSH}),
    "nonlinear.pressure": (_NEWTON, {"nonlinear": {"pressure": "dead", "large_deformation": False}, "loads": _PUSH}),
    "environment.critical_reynolds": ((_S.ELECTRONICS_COOLING,), {"environment": {"velocity": [1.0, 0.0, 0.0], "critical_reynolds": 1e5}}),
}


@dataclass(frozen=True)
class InputRow:
    """One input in one study type: what each engine answers."""

    name: str
    what: str
    study_type: str
    engine: str
    status: str  # "yes", "no", or "pending" when the engine is not in this build
    reason: str  # the engine's own words when it is not "yes", else empty


def example(name: str, study_type: StudyType, *, explicit: bool = False) -> StudySpec:
    """The smallest study of this type that uses the input ``name``; the rest of it is as plain as it can be."""
    fields = dict(EXAMPLES[name][1])
    nonlinear = dict(fields.pop("nonlinear", {}))
    if study_type in _NEWTON:  # what the engines otherwise refuse for another reason than the input
        nonlinear = {"large_deformation": False, "plasticity": False, **nonlinear}
        fields["nonlinear"] = nonlinear
    if study_type in _EVENTS:
        fields["transient"] = {"duration": 1e-3, "scheme": "explicit" if explicit else "implicit"}
    if study_type is _S.ELECTRONICS_COOLING:
        fields.setdefault("environment", {"velocity": [1.0, 0.0, 0.0]})
        fields["thermal"] = [*fields.get("thermal", []), {"kind": "heat_flow", "faces": _OTHER, "power": 1.0}]
    if study_type in (_S.THERMAL, _S.THERMAL_STRESS):
        fields["thermal"] = [*fields.get("thermal", []), {"kind": "fixed_temperature", "faces": _OTHER, "temperature": 320.0}]
    if study_type not in (_S.THERMAL, _S.ELECTRONICS_COOLING):
        fields["supports"] = [{"kind": "fixed", "faces": _OTHER}, *fields.get("supports", [])]
    return StudySpec.model_validate({"name": "example", "type": study_type.value, "materials": [{"bodies": {"by": "id", "ids": [1]}, "material": "steel"}],
                                     **fields})


def input_rows() -> list[InputRow]:
    """Every added input, in every study type it has a meaning in, with the answer of every engine that runs that type."""
    from fea.studies.extras import ENGINES, engine_of
    from fea.studies.run import supported

    plain = supported()
    rows = []
    for name, (types, _) in EXAMPLES.items():
        for study_type in types:
            for explicit in (False, True) if study_type in _EVENTS else (False,):
                study = example(name, study_type, explicit=explicit)
                for backend, cell in supported(study)[study_type.value].items():
                    if plain[study_type.value][backend].status != "yes" or (backend == "inhouse" and study_type in _EVENTS and not explicit):
                        continue  # no engine of this backend runs the study type, whatever it asks for
                    if backend == "ccx" and explicit and study_type is _S.QUASI_STATIC:
                        continue  # CalculiX solves these implicitly only: the row above has its answer
                    words = "CalculiX" if backend == "ccx" else ENGINES[engine_of(study_type.value, backend)]
                    kind = study_type.value + (f" ({study.transient.scheme})" if study_type in _EVENTS else "")
                    rows.append(InputRow(name, ADDED_INPUTS[name], kind, words, cell.status, "" if cell.status == "yes" else cell.reason))
    return rows


def table_markdown() -> str:
    """The table for a reader: one line per input and study type, with the reason under every "no"."""
    lines = ["| Input | What it is | Study type | Engine | Taken | Why not |", "|---|---|---|---|---|---|"]
    lines += [f"| `{r.name}` | {r.what} | {r.study_type} | {r.engine} | {r.status} | {r.reason.replace('|', '/')} |" for r in input_rows()]
    return "\n".join(lines)


if __name__ == "__main__":
    print(table_markdown())
