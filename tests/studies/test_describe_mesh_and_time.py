"""The description of a study names a fidelity level only where one sets the element size, and the real time steps of a heat run."""

from __future__ import annotations

from fea.core.geometry import FacesById
from fea.core.study import (
    Convection,
    Fixed,
    ForceLoad,
    HeatFlow,
    MaterialAssignment,
    MeshRecipe,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies.describe import heat_time_steps, study_text

MESH = box_mesh((0.2, 0.02, 0.02), (10, 2, 2))


def F(*ids: int) -> FacesById:
    return FacesById(ids=list(ids))


def make(kind: str = "static", **kw) -> StudySpec:
    base = dict(name="a", type=kind, materials=[MaterialAssignment(material="steel")], supports=[Fixed(faces=F(1))],
                loads=[ForceLoad(faces=F(2), vector=(0, 0, -100))])
    return StudySpec(**{**base, **kw})


def line(study: StudySpec, start: str) -> str:
    (found,) = [x for x in study_text(study, mesh=MESH).splitlines() if x.startswith(start)]
    return found


def test_a_size_that_is_given_is_not_called_accurate_fidelity():
    """Before: 'Mesh: accurate fidelity, element size 3 mm, ...' for a mesh setting that holds only a size."""
    assert line(make(mesh=MeshRecipe(size="3 mm")), "Mesh:") == "Mesh: element size 3 mm, curved TET10, bodies that touch share nodes."
    assert line(make(mesh=MeshRecipe(size="30 mm")), "Mesh:").startswith("Mesh: element size 30 mm, ")  # nor is a coarse one
    # the level is said where it sets the size, and where it was chosen beside a size (it still sets the rest of the recipe)
    assert line(make(), "Mesh:").startswith("Mesh: accurate fidelity, element size ")
    assert line(make(mesh=MeshRecipe(fidelity="quick")), "Mesh:").startswith("Mesh: quick fidelity, element size ")
    assert line(make(mesh=MeshRecipe(fidelity="quick", size="3 mm")), "Mesh:").startswith("Mesh: quick fidelity, element size 3 mm, ")
    assert line(make(mesh=MeshRecipe(fidelity="custom", size="3 mm")), "Mesh:").startswith("Mesh: custom fidelity, element size 3 mm, ")


HEAT = dict(supports=[], loads=[], thermal=[HeatFlow(faces=F(2), power="5 W"), Convection(faces=F(1), coefficient=10.0, ambient_temperature="20 degC")],
            thermal_options=ThermalOptions(transient=True))


def test_the_time_line_of_a_heat_run_gives_its_steps():
    """Before: 'Time: 60 s, implicit, first increment chosen by the solver.' Both engines take 100 equal steps when none is given."""
    study = make("thermal", **HEAT, transient=TransientOptions(duration=60.0))
    assert line(study, "Time:") == "Time: 60 s, implicit, 100 equal steps of 600 ms (the default: no time step given)."
    assert heat_time_steps(study) == (0.6, 100)
    given = study.model_copy(update={"transient": TransientOptions(duration=60.0, initial_increment=7.0, output_interval=14.0)})
    assert heat_time_steps(given) == (60.0 / 9, 9)  # 9 steps cover 60 s: the step is shortened so that the run ends on time
    assert line(given, "Time:") == "Time: 60 s, implicit, 9 equal steps of 6.667 s, results every 14 s."
    stress = make("thermal_stress", thermal=HEAT["thermal"], thermal_options=HEAT["thermal_options"], transient=TransientOptions(duration=60.0))
    assert "100 equal steps of 600 ms (the default: no time step given)" in line(stress, "Time:")
    # a dynamic event is not stepped by that rule, and a study without time options has no steps to name
    assert "first increment chosen by the solver" in line(make("dynamic", transient=TransientOptions(duration=0.5)), "Time:")
    assert heat_time_steps(make()) is None
    assert heat_time_steps(study.model_copy(update={"transient": TransientOptions.model_construct(duration=0.0, initial_increment=None)})) is None
