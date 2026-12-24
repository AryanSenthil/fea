"""Materials. Values are SI. Library entries are generic handbook values and count as assumptions."""

from __future__ import annotations

import math
import unicodedata
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from fea.core.errors import InputError
from fea.core.units import Conductivity, Density, Expansion, Pressure, SpecificHeat, Temperature


def _one_line(value: str) -> str:
    """Refuse a control character (a line break, a tab, NUL and the like). A name or a note is shown on one line in every list,
    card and picture, and names are written into solver decks, where a line break starts a new line of input."""
    found = next((ch for ch in value if unicodedata.category(ch) == "Cc"), None)
    if found is not None:
        raise ValueError(f"the text holds a control character ({found!r}); write it on one line, without tabs or line breaks")
    return value


#: A name or a note of the study contract: text on one line.
OneLine = Annotated[str, AfterValidator(_one_line)]


class Material(BaseModel):
    """An isotropic material: linear elastic, with optional thermal and plastic data."""

    model_config = ConfigDict(extra="forbid")

    name: OneLine
    youngs_modulus: Pressure
    poisson_ratio: float = Field(gt=-1.0, lt=0.5)
    density: Density
    thermal_expansion: Expansion | None = None
    conductivity: Conductivity | None = None
    specific_heat: SpecificHeat | None = None
    yield_strength: Pressure | None = None
    ultimate_strength: Pressure | None = None
    #: Isotropic hardening as (true stress, equivalent plastic strain) points; first point is (yield, 0).
    #: Linear between points; past the last point the yield stress stays constant (every engine here and
    #: CalculiX do the same), so give the curve as far as the strains you expect.
    plastic_curve: list[tuple[Pressure, float]] | None = Field(default=None, description=(
        "Hardening past yield, for a study with plasticity: [[true stress, equivalent plastic strain], ...] starting at [yield, 0], "
        "with rising strains, for example [['276 MPa', 0], ['310 MPa', 0.08]]. The strain is a fraction (0.08 for 8 %). Linear between "
        "the points; past the last one the stress stays constant. Default: none, and the material then yields at yield_strength "
        "without hardening."))
    reference_temperature: Temperature = 293.15
    source: OneLine = "user"

    @model_validator(mode="after")
    def _check(self) -> Material:
        if self.youngs_modulus <= 0 or self.density <= 0:
            raise ValueError("youngs_modulus and density must be positive")
        for name in ("conductivity", "specific_heat", "yield_strength", "ultimate_strength"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive, got {value:g} (leave it out when it is not known)")
        if self.plastic_curve:
            strains = [p[1] for p in self.plastic_curve]
            if strains[0] != 0.0 or any(b <= a for a, b in zip(strains, strains[1:], strict=False)):
                raise ValueError("plastic_curve must start at zero plastic strain and increase")
            if not all(math.isfinite(s) for s in strains) or any(p[0] <= 0 for p in self.plastic_curve):
                raise ValueError("plastic_curve needs positive stresses and finite plastic strains")
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        # A library entry is shared by every study in the process (get_material returns the entry itself, and
        # engines group bodies by that object), so it is read-only: a caller who wants other values changes a copy.
        if any(self is entry for entry in LIBRARY.values()):
            raise TypeError(f"library material '{self.name}' is read-only; change a copy: "
                            f"get_material('{self.name}').model_copy(update={{'{name}': ...}})")
        super().__setattr__(name, value)

    @property
    def shear_modulus(self) -> float:
        return self.youngs_modulus / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def lame_lambda(self) -> float:
        nu = self.poisson_ratio
        return self.youngs_modulus * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))


_GENERIC = "generic handbook value; confirm against the supplier's data sheet"

LIBRARY: dict[str, Material] = {
    m.name: m
    for m in (
        Material(name="steel", youngs_modulus=210e9, poisson_ratio=0.30, density=7850.0, thermal_expansion=12e-6,
                 conductivity=50.0, specific_heat=460.0, yield_strength=250e6, ultimate_strength=400e6, source=_GENERIC),
        Material(name="stainless_304", youngs_modulus=193e9, poisson_ratio=0.29, density=8000.0, thermal_expansion=17.3e-6,
                 conductivity=16.2, specific_heat=500.0, yield_strength=215e6, ultimate_strength=505e6, source=_GENERIC),
        Material(name="aluminum_6061_t6", youngs_modulus=68.9e9, poisson_ratio=0.33, density=2700.0, thermal_expansion=23.6e-6,
                 conductivity=167.0, specific_heat=896.0, yield_strength=276e6, ultimate_strength=310e6, source=_GENERIC),
        Material(name="aluminum_7075_t6", youngs_modulus=71.7e9, poisson_ratio=0.33, density=2810.0, thermal_expansion=23.4e-6,
                 conductivity=130.0, specific_heat=960.0, yield_strength=503e6, ultimate_strength=572e6, source=_GENERIC),
        Material(name="titanium_6al4v", youngs_modulus=113.8e9, poisson_ratio=0.342, density=4430.0, thermal_expansion=8.6e-6,
                 conductivity=6.7, specific_heat=526.0, yield_strength=880e6, ultimate_strength=950e6, source=_GENERIC),
        Material(name="copper", youngs_modulus=110e9, poisson_ratio=0.34, density=8960.0, thermal_expansion=16.5e-6,
                 conductivity=385.0, specific_heat=385.0, yield_strength=70e6, ultimate_strength=220e6, source=_GENERIC),
        Material(name="abs", youngs_modulus=2.2e9, poisson_ratio=0.35, density=1040.0, thermal_expansion=90e-6,
                 conductivity=0.17, specific_heat=1400.0, yield_strength=40e6, ultimate_strength=44e6, source=_GENERIC),
        Material(name="nylon_pa12", youngs_modulus=1.7e9, poisson_ratio=0.39, density=1010.0, thermal_expansion=100e-6,
                 conductivity=0.25, specific_heat=1700.0, yield_strength=45e6, ultimate_strength=48e6, source=_GENERIC),
    )
}


def get_material(ref: str | Material) -> Material:
    """Return a ``Material`` from a library name or pass one through.

    A library name gives the shared library entry itself, which is read-only; use ``model_copy(update=...)``
    for a variant.
    """
    if isinstance(ref, Material):
        return ref
    key = ref.strip().lower().replace(" ", "_").replace("-", "_")
    if key not in LIBRARY:
        raise InputError(f"unknown material '{ref}'", hint=f"library names: {', '.join(sorted(LIBRARY))}; or pass full properties")
    return LIBRARY[key]
