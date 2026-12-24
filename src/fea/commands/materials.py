"""Material commands: the library, one material in full, and a check of a custom material against the contract.

Library entries are generic handbook values, and every answer says so: a result that uses one rests on an assumption.
A custom material is not stored here. It is given in full where a study assigns it (``study.update``), and
``materials.check`` says beforehand whether the contract accepts it and which study types it has the properties for.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fea.commands._resultio import js, listed
from fea.core.errors import NotFoundError
from fea.core.materials import LIBRARY, Material
from fea.core.study import MaterialAssignment, StudySpec, StudyType, ThermalOptions, TransientOptions
from fea.engine.registry import Context, command, input_error

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants (the owner may change them)
#: Properties in the order they are written, with the symbol or word used in one-line texts and the kind of quantity.
PROPERTIES = (("youngs_modulus", "E", "pressure"), ("poisson_ratio", "ν", None), ("density", "ρ", "density"), ("yield_strength", "yield", "pressure"),
              ("ultimate_strength", "ultimate", "pressure"), ("conductivity", "k", "conductivity"), ("thermal_expansion", "α", "expansion"),
              ("specific_heat", "c", "specific_heat"))
#: What a custom material is given as; shown to the caller of materials.check.
MATERIAL_DOC = (
    "The material as the study contract takes it. Needed: name, youngs_modulus ('69 GPa'), poisson_ratio (0.33), density ('2700 kg/m^3'). "
    "Optional: yield_strength, ultimate_strength ('276 MPa'), conductivity ('167 W/(m*K)'), thermal_expansion ('23e-6 1/K'), "
    "specific_heat ('896 J/(kg*K)'), plastic_curve ([[true stress, equivalent plastic strain], ...] starting at [yield, 0]), "
    "reference_temperature ('20 degC'), source (where the values come from). A bare number is read as SI.")
GENERIC_NOTE = ("Library values are generic handbook values. A result that uses one rests on that assumption, and says so; "
                "confirm them against the supplier's data sheet, or give the supplier's values in full.")
#: A study of each kind that the checks are run on; "thermal (transient)" also stores heat.
_TRANSIENT_THERMAL = "thermal (transient)"


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


def one_line(material: Material) -> str:
    """The properties a material has, in engineering units: 'E 210 GPa, ν 0.3, ρ 7850 kg/m³, yield 250 MPa'."""
    from fea.studies.describe import format_quantity

    parts = []
    for name, word, kind in PROPERTIES:
        value = getattr(material, name)
        if value is not None:
            parts.append(f"{word} {format_quantity(value, kind, 4) if kind else f'{value:g}'}")
    if material.plastic_curve:
        parts.append(f"plastic curve of {len(material.plastic_curve)} points")
    return ", ".join(parts)


class Use(BaseModel):
    study_type: str
    usable: bool = Field(description="False: a study of this type would be refused with this material.")
    needs: list[str] = Field(description="What is missing for this study type, in words.")


def judge(material: Material) -> tuple[list[Use], list[str], list[str]]:
    """Which study types a material has the properties for, with what the checks warn about and note.

    The checks are the ones every study gets before it runs (``fea.studies.preflight``), here on a study that holds
    nothing but the material, once for each study type.
    """
    from fea.studies.preflight import check_study

    uses, warnings, notes = [], {}, {}
    kinds: list[tuple[str, StudyType, dict[str, Any]]] = [(t.value, t, {}) for t in StudyType]
    kinds.insert(1 + [k[0] for k in kinds].index(StudyType.THERMAL.value), (_TRANSIENT_THERMAL, StudyType.THERMAL, {"thermal_options": ThermalOptions(transient=True)}))
    for label, study_type, more in kinds:
        if study_type in (StudyType.QUASI_STATIC, StudyType.DYNAMIC):
            more = {**more, "transient": TransientOptions(duration=1.0)}
        study = StudySpec(name="material check", type=study_type, materials=[MaterialAssignment(material=material)], **more)
        found = [c for c in check_study(study) if c.name.startswith("material_")]
        failing = list(dict.fromkeys(c.message for c in found if c.status == "fail"))
        uses.append(Use(study_type=label, usable=not failing, needs=failing))
        for c in found:
            if c.status in ("warn", "info"):
                (warnings if c.status == "warn" else notes).setdefault(c.message.split(", which this ")[0], c.message + (f" {c.hint}" if c.hint else ""))
    return uses, list(warnings.values()), list(notes.values())


# ================================================================================================= list
class MaterialRow(BaseModel):
    name: str = Field(description="The name a study assigns it by.")
    text: str = Field(description="Its properties in engineering units.")
    youngs_modulus: float = Field(description="Pa")
    poisson_ratio: float
    density: float = Field(description="kg/m^3")
    yield_strength: float | None = Field(description="Pa")
    conductivity: float | None = Field(description="W/(m*K)")
    thermal_expansion: float | None = Field(description="1/K")


class ListOutput(BaseModel):
    materials: list[MaterialRow]
    note: str = Field(description="What a library value is worth. Pass it on when a study uses one.")


@command("materials.list", summary="List the material library with the main properties of each material.",
         input=Args, output=ListOutput, tags=("materials",))
def list_materials(ctx: Context, args: Args) -> ListOutput:
    """A study assigns a library material by its name. materials.get shows one in full, with the study types it can be used for.
    A material that is not here is given in full in the study; materials.check tests it first."""
    rows = [MaterialRow(name=name, text=one_line(m), youngs_modulus=m.youngs_modulus, poisson_ratio=m.poisson_ratio, density=m.density,
                        yield_strength=m.yield_strength, conductivity=m.conductivity, thermal_expansion=m.thermal_expansion)
            for name, m in LIBRARY.items()]
    return ListOutput(materials=rows, note=GENERIC_NOTE)


# ================================================================================================== get
class GetArgs(Args):
    name: str = Field(description="Library name, e.g. 'aluminum_6061_t6'. materials.list shows them.")


class MaterialOutput(BaseModel):
    name: str
    text: str = Field(description="The properties in engineering units.")
    properties: dict[str, Any] = Field(description="Every property that is given, in SI units, as a study takes them.")
    not_given: list[str] = Field(description="Optional properties this material lacks.")
    source: str = Field(description="Where the values come from.")
    usable_for: list[Use] = Field(description="Study types, and whether this material has what each needs.")
    warnings: list[str] = Field(description="Values outside the range of engineering solids, and the like. Read them.")
    notes: list[str]


def _output(material: Material) -> dict[str, Any]:
    uses, warnings, notes = judge(material)
    data = js(material.model_dump(mode="json", exclude_none=True))
    not_given = [name for name in ("yield_strength", "ultimate_strength", "conductivity", "thermal_expansion", "specific_heat", "plastic_curve")
                 if getattr(material, name) is None]
    return {"name": material.name, "text": one_line(material), "properties": data, "not_given": not_given, "source": material.source,
            "usable_for": uses, "warnings": warnings, "notes": notes}


@command("materials.get", summary="Show one library material in full, in SI units, and the study types it can be used for.",
         input=GetArgs, output=MaterialOutput, tags=("materials",))
def get(ctx: Context, args: GetArgs) -> MaterialOutput:
    """The 'properties' can be copied into a study and changed there, which makes a custom material: give it another name
    and say in 'source' where the values come from."""
    material = LIBRARY.get(args.name)
    if material is None:
        raise NotFoundError(f"no material '{args.name}' in the library", code="unknown_material",
                            hint=f"library materials: {listed(LIBRARY, 30)}; a material that is not there is given in full (materials.check tests it)")
    return MaterialOutput(**_output(material))


# ================================================================================================ check
class CheckArgs(Args):
    material: dict[str, Any] = Field(description=MATERIAL_DOC)


class Problem(BaseModel):
    field: str = Field(description="The property the problem is about; empty when it concerns the material as a whole.")
    message: str
    hint: str


class CheckOutput(BaseModel):
    valid: bool = Field(description="True: the study contract accepts this material. False: see 'problems'; nothing else is filled in.")
    problems: list[Problem] = Field(description="Why the contract refuses it.")
    material: MaterialOutput | None = Field(description="The material as it was read, with what it can be used for; null when it is not valid.")
    assign_with: str | None = Field(description="How to give this material to a study.")


@command("materials.check", summary="Check a custom material against the study contract and say which study types it can be used for.",
         input=CheckArgs, output=CheckOutput, tags=("materials",))
def check(ctx: Context, args: CheckArgs) -> CheckOutput:
    """Nothing is stored. Give the values with their units ('69 GPa'): a bare number is read as SI, and a value that looks like
    another unit written without it is named in 'warnings'. A valid material is assigned in a study by giving these same
    properties in place of a library name."""
    try:
        material = Material.model_validate(args.material)
    except ValidationError as exc:
        error = input_error(exc, Material, command="materials.check")
        known = f"a material has: {', '.join(Material.model_fields)}"
        rows = [Problem(field=str(p.get("field") or ""), message=str(p.get("message") or ""),
                        hint=known if p.get("type") in ("extra_forbidden", "missing") else str(p.get("description") or ""))
                for p in error.details.get("errors", [])]
        return CheckOutput(valid=False, problems=rows, material=None, assign_with=None)
    clash = material.name in LIBRARY and material != LIBRARY[material.name]
    out = MaterialOutput(**_output(material))
    if clash:
        out.warnings.insert(0, f"The name '{material.name}' is also a library material with other values; give this one its own name so the two cannot be mixed up.")
    return CheckOutput(valid=True, problems=[], material=out,
                       assign_with=("study.update with replace={'materials': [{'material': {...these properties...}}]}; "
                                    "add 'bodies': {'by': 'id', 'ids': [...]} to an entry to give it to some bodies only"))
