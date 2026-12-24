"""The study contract: numbers that are not finite, a negative film coefficient, and the wording of the
integration presets (review findings 19, 20, 28)."""

import inspect
import json

import numpy as np
import pytest
from pydantic import ValidationError

from fea.core.geometry import FacesById
from fea.core.study import (
    Amplitude,
    BucklingOptions,
    Contact,
    Convection,
    CoolingEnvironment,
    ForceLoad,
    Gravity,
    MaterialAssignment,
    MeshRecipe,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TransientOptions,
)

NAN, INF = float("nan"), float("inf")
F1 = FacesById(ids=[1])


def study_json(**changes) -> str:
    base = {"name": "s", "type": "static", "materials": [{"material": "steel"}],
            "supports": [{"kind": "fixed", "faces": {"by": "id", "ids": [1]}}],
            "loads": [{"kind": "pressure", "faces": {"by": "id", "ids": [2]}, "magnitude": 1e5}]}
    return json.dumps({**base, **changes})


# ---------------------------------------------------------------------------- finite numbers (finding 19)
@pytest.mark.parametrize("build", [
    lambda v: Amplitude(name="ramp", points=[(0.0, 0.0), (1.0, v)]),  # a load factor
    lambda v: SolverOptions(tolerance=v),
    lambda v: NonlinearOptions(initial_increment=v),
    lambda v: NonlinearOptions(min_increment=v),
    lambda v: NonlinearOptions(max_increment=v),
    lambda v: TransientOptions(duration=1.0, rayleigh_alpha=v),
    lambda v: TransientOptions(duration=1.0, rayleigh_beta=v),
    lambda v: BucklingOptions(accuracy=v),
    lambda v: Contact(kind="frictional", faces_a=F1, faces_b=FacesById(ids=[2]), friction=v),
    lambda v: ForceLoad(faces=F1, vector=(0.0, v, 0.0)),
    lambda v: Gravity(acceleration=(0.0, 0.0, v)),
    lambda v: PressureLoad(faces=F1, magnitude=v),
    lambda v: TransientOptions(duration=v),
    lambda v: MeshRecipe(size=v),
    lambda v: CoolingEnvironment(velocity=(v, 0.0, 0.0)),
])
@pytest.mark.parametrize("value", [NAN, INF, -INF])
def test_a_number_in_a_study_must_be_finite(build, value):
    with pytest.raises(ValidationError):
        build(value)  # NaN compares false with everything, so no later range check could catch it


def test_nan_and_infinity_in_study_json_are_refused():
    assert StudySpec.model_validate_json(study_json()).loads[0].magnitude == 1e5
    for text in ("NaN", "Infinity", "-Infinity"):
        bad = study_json(solver={"tolerance": 1e-10}).replace("1e-10", text)
        assert text in bad
        with pytest.raises(ValidationError):
            StudySpec.model_validate_json(bad)
        with pytest.raises(ValidationError):
            StudySpec.model_validate_json(study_json(amplitudes=[{"name": "a", "points": [[0, 0], [1, 1.5]]}]).replace("1.5", text))


def test_finite_values_and_free_form_extras_are_untouched():
    spec = StudySpec(name="s", type="static", materials=[MaterialAssignment(material="steel")],
                     amplitudes=[Amplitude(name="ramp", points=[("0 s", 0), ("2 ms", -1.5)])],
                     solver=SolverOptions(tolerance=1e-12, extra={"note": NAN}), mesh=MeshRecipe(size="2 mm"))
    assert spec.amplitudes[0].points == [(0.0, 0.0), (0.002, -1.5)] and spec.mesh.size == pytest.approx(0.002)
    assert np.isnan(spec.solver.extra["note"])  # mesher- and solver-specific extras are passed through as given
    again = StudySpec.model_validate_json(StudySpec(name="s", type="modal", materials=[MaterialAssignment(material="steel")]).model_dump_json())
    assert again.modal.n_modes == 6 and again.solver.tolerance == 1e-10


# ----------------------------------------------------------------------- film coefficient (finding 20)
@pytest.mark.parametrize("value", [-25.0, "-25 W/(m^2*K)", -1e-9])
def test_a_negative_film_coefficient_is_refused(value):
    # h < 0 makes a face hotter than the air gain heat from it: the conduction matrix loses definiteness
    with pytest.raises(ValidationError, match="negative"):
        Convection(faces=F1, coefficient=value, ambient_temperature="20 degC")


def test_zero_and_positive_film_coefficients_are_kept():
    assert Convection(faces=F1, coefficient=0.0, ambient_temperature=293.15).coefficient == 0.0  # an insulated face
    c = Convection(faces=F1, coefficient="25 W/(m^2*K)", ambient_temperature="20 degC")
    assert (c.coefficient, c.ambient_temperature) == (25.0, pytest.approx(293.15))
    assert Convection(faces=F1, coefficient=1e7, ambient_temperature=293.15).coefficient == 1e7  # preflight warns


# -------------------------------------------------------------------- integration wording (finding 28)
def _curved_element_error(n_points: int) -> float:
    """Relative error of sum |grad N|^2 det J over one curved TET10 against a composite reference."""
    from fea.fem.shape import tet10_grad, tet_rule

    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    edges = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]
    x = np.vstack([corners, [(corners[a] + corners[b]) / 2 for a, b in edges]])
    x[4] += (0.1, 0.0, 0.0)  # the mid node of edge 0-1 slid 10 % of the edge length along it

    def integrand(xi):
        g = tet10_grad(xi)
        jac = np.einsum("pai,aj->pji", g, x)
        gphys = np.einsum("pai,pij->paj", g, np.linalg.inv(jac))
        return (gphys**2).sum(axis=(1, 2)) * np.linalg.det(jac)

    def split(t):
        a, b, c, d = t
        m01, m12, m02, m03, m13, m23 = ((t[i] + t[j]) / 2 for i, j in edges)
        return [np.array(q) for q in ([a, m01, m02, m03], [m01, b, m12, m13], [m02, m12, c, m23], [m03, m13, m23, d],
                                      [m01, m02, m03, m13], [m01, m02, m12, m13], [m02, m03, m13, m23], [m02, m12, m13, m23])]

    pieces = [corners]
    for _ in range(3):
        pieces = [s for t in pieces for s in split(t)]
    pts, w = tet_rule(24)
    reference = sum(abs(np.linalg.det((t[1:] - t[0]).T)) * float((integrand(t[0] + pts @ (t[1:] - t[0])) * w).sum()) for t in pieces)
    pts, w = tet_rule(n_points)
    return abs(float((integrand(pts) * w).sum()) - reference) / reference


def test_full_integration_is_closer_on_a_curved_element_but_not_exact():
    standard, full = _curved_element_error(4), _curved_element_error(15)
    assert 1e-6 < full < standard / 10  # measured: 1.0e-4 against 3.8e-3; exact would be ~1e-14
    source = inspect.getsource(SolverOptions)
    assert "exact on curved" not in source and "not exact" in source
