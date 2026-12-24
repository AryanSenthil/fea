"""Cantilever bar: the first four bending frequencies from beam theory."""

from __future__ import annotations

from pathlib import Path

from fea.core.study import Fixed, MaterialAssignment, ModalOptions, StudySpec, StudyType
from fea.verify import analytic

from . import _beam
from ._materials import STEEL
from ._spec import cite, closed_form, on, recipe
from .base import TOL_FREQUENCY, BenchmarkCase, GeometryFacts, MeshGuidance, ModeFrequency, fail_within

CASE_ID = "cantilever_modal"
PARAMS = dict(_beam.DEFAULTS)


def build_geometry(out_dir: Path, *, length: float, width: float, height: float) -> Path:
    """The bar, root at x = 0."""
    return _beam.write(out_dir, CASE_ID, length, width, height)


def geometry_facts(*, length: float, width: float, height: float) -> GeometryFacts:
    return _beam.facts(length, width, height, {})


def case() -> BenchmarkCase:
    L, b, h = (PARAMS[k] * 1e-3 for k in ("length", "width", "height"))
    area, weak, strong = _beam.section(b, h)
    in_z = analytic.beam_frequencies(L, STEEL.youngs_modulus, weak, area, STEEL.density, n_modes=2)
    in_y = analytic.beam_frequencies(L, STEEL.youngs_modulus, strong, area, STEEL.density, n_modes=2)
    rows = [
        (1, "z", 1, in_z["f1"], "1.8751"), (2, "y", 1, in_y["f1"], "1.8751"),
        (3, "z", 2, in_z["f2"], "4.6941"), (4, "y", 2, in_y["f2"], "4.6941"),
    ]  # fmt: skip
    targets = [
        closed_form(f"f{mode}", f"natural frequency {mode}: bending mode {order} in {axis}", ModeFrequency(mode=mode),
                    value, "Hz", fail_within(TOL_FREQUENCY), cite(in_z if axis == "z" else in_y),
                    f"({beta})^2 / (2 pi) sqrt(E I_{'weak' if axis == 'z' else 'strong'} / (rho A L^4))")
        for mode, axis, order, value, beta in rows
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.MODAL,
        materials=[MaterialAssignment(material=STEEL)],
        supports=[Fixed(faces=on("root"))],
        modal=ModalOptions(n_modes=6),
        assumptions=["linear elastic", "undamped", "root face fully fixed"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Cantilever bar: first four bending frequencies",
        study_type=StudyType.MODAL,
        tier="T0",
        summary="The steel bar of the static cantilever (1000 x 30 x 20 mm) fixed at x = 0. Its four lowest modes are "
        "the first and second bending modes in z and in y; beam theory gives their frequencies.",
        source=targets[0].citation,
        geometry=recipe(__name__, PARAMS, "bar 1000 x 30 x 20 mm, root at x = 0, section centred"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.01, 0.005, 0.0025), min_layers=2, notes="at least two TET10 through the depth"),
        traps=[
            "The solid is slightly stiffer than the beam at the clamp (no warping, no contraction): the coordinator "
            "measured +0.33 to +0.36 % on the first mode with the in-house solver.",
            "Shear and rotary inertia lower the second modes by about 0.2 % (z) and 0.5 % (y); the targets are plain "
            "Euler-Bernoulli and the 2 % band covers both effects.",
            "The width and height differ on purpose, so no frequency is repeated and the mode order is fixed.",
        ],
    )
