"""A bad value of an in-house size option is refused before the run, by the rule the run itself applies."""

import pytest

from fea.core.errors import InputError
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import (
    Fixed,
    FixedTemperature,
    ForceLoad,
    MaterialAssignment,
    ModalOptions,
    SolverOptions,
    StudySpec,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.inhouse import SIZE_OPTIONS, option_problem, size_option_problems
from fea.studies.run import run_study, supported

STEEL = get_material("steel")


def study(kind: str, extra: dict) -> StudySpec:
    x0, x1 = (FacesById(ids=[BOX_FACES[n]]) for n in ("x0", "x1"))
    parts = {"static": {"supports": [Fixed(faces=x0)], "loads": [ForceLoad(faces=x1, vector=(0.0, 0.0, -100.0))]},
             "modal": {"supports": [Fixed(faces=x0)], "modal": ModalOptions(n_modes=2)},
             "thermal": {"thermal": [FixedTemperature(faces=x0, temperature=400.0)]}}[kind]
    return StudySpec(name="bar", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                     solver=SolverOptions(extra=extra), **parts)


@pytest.mark.parametrize("kind", ["static", "modal", "thermal"])
@pytest.mark.parametrize("name", SIZE_OPTIONS)
@pytest.mark.parametrize("value", [-1, 2.5, "many", True])
def test_a_bad_size_option_is_refused_before_the_run(kind, name, value):
    spec = study(kind, {name: value})
    cell = supported(spec)[kind]["inhouse"]
    assert cell.status == "no" and cell.code == "bad_option" and cell.setup_error  # was: "yes", and the run failed
    assert cell.reason == f"solver.extra['{name}'] must be a whole number, zero or more, got {value!r}"
    assert "leave the option out" in cell.hint
    with pytest.raises(InputError) as caught:
        run_study(box_mesh((0.1, 0.01, 0.01), (2, 1, 1)), spec, {1: STEEL}, backend="inhouse")
    assert caught.value.code == "bad_option" and cell.reason in str(caught.value)
    assert caught.value.details["status"] == "no"  # refused by the support table, before anything was assembled


def test_good_values_and_other_options_are_left_alone():
    assert set(SIZE_OPTIONS) == {"small_system_dofs", "gpu_solve_min_dofs", "gpu_assembly_min_elements", "eigen_repeat_max_dofs"}
    good = study("static", {"small_system_dofs": 0, "gpu_solve_min_dofs": 10, "gpu_assembly_min_elements": 5, "nl_max_iterations": -3})
    assert supported(good)["static"]["inhouse"].status == "yes" and size_option_problems(good.solver.extra) == []
    assert supported(study("static", {}))["static"]["inhouse"].status == "yes"
    two = size_option_problems({"small_system_dofs": -1, "gpu_solve_min_dofs": None})
    assert len(two) == 2 and all("must be a whole number, zero or more" in why for why in two)
    assert option_problem("error_estimate", 1) == "solver.extra['error_estimate'] must be true or false, got 1"
    assert option_problem("error_estimate", False) == "" and option_problem("small_system_dofs", 6000) == ""
    assert run_study(box_mesh((0.1, 0.01, 0.01), (2, 1, 1)), good, {1: STEEL}, backend="inhouse", confidence=False).steps
