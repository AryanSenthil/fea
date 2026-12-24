"""Rows that hold a number hold the real one: modes found, the time steps of a heat run, a size the mesh does not have; and still
fluid without gravity is not said to cool by natural convection."""

from __future__ import annotations

import pytest

from fea.core.geometry import BodiesById, BodyInfo, FaceInfo, FacesById, GateReport, GeometryModel
from fea.core.materials import get_material
from fea.core.study import (
    Convection,
    CoolingEnvironment,
    Fixed,
    ForceLoad,
    HeatFlow,
    MaterialAssignment,
    MeshRecipe,
    ModalOptions,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.mesh.recipes import resolve_recipe
from fea.mesh.size_check import size_missed
from fea.studies.assumptions import collect_assumptions
from fea.studies.run import run_study

ALU = get_material("aluminum_6061_t6")


def F(*ids: int) -> FacesById:
    return FacesById(ids=list(ids))


def bar():
    return box_mesh((0.2, 0.02, 0.02), (10, 2, 2))


def make(kind: str, **kw) -> StudySpec:
    base = dict(name="a", type=kind, materials=[MaterialAssignment(material="aluminum_6061_t6", bodies=BodiesById(ids=[1]))], supports=[Fixed(faces=F(1))],
                loads=[ForceLoad(faces=F(2), vector=(0, 0, -100))])
    return StudySpec(**{**base, **kw})


def rows(study: StudySpec, *starts, **more) -> list[tuple[str, str]]:
    """(source, text) of the rows that start with one of ``starts``."""
    return [(a.source, a.text) for a in collect_assumptions(study, mesh=more.pop("mesh", None) or bar(), **more) if a.text.startswith(tuple(x for s in starts for x in ((s,) if isinstance(s, str) else s)))]


# ---------------------------------------------------------------------------------------------- modes
@pytest.mark.parametrize("modal, found, source, text", [
    # the finding: 4 asked for, 1 below the limit, and the card said "The first 4 modes are computed"
    ({"n_modes": 4, "max_frequency": 5000.0}, 1, "owner", "4 modes were asked for (as given); 1 lies below 5000 Hz."),
    ({"n_modes": 4, "max_frequency": 5000.0}, 3, "owner", "4 modes were asked for (as given); 3 lie below 5000 Hz."),
    ({"n_modes": 4, "max_frequency": 5000.0}, 0, "owner", "4 modes were asked for (as given); none lies below 5000 Hz."),
    ({"n_modes": 3, "min_frequency": 10.0}, 2, "owner", "3 modes were asked for (as given); 2 lie above 10 Hz."),
    ({"n_modes": 3, "min_frequency": 10.0, "max_frequency": 1.0e5}, 2, "owner", "3 modes were asked for (as given); 2 lie between 10 Hz and 100 kHz."),
    ({"max_frequency": 5000.0}, 2, "default", "6 modes were asked for (the default); 2 lie below 5000 Hz."),
    ({}, 2, "default", "6 modes were asked for (the default); 2 were found."),
    # every mode that was asked for came back: the old sentence is true
    ({"n_modes": 4, "max_frequency": 5000.0}, 4, "owner", "The first 4 modes are computed (as given); higher modes are not reported."),
    ({}, 6, "default", "The first 6 modes are computed (the default); higher modes are not reported."),
    # before a run nobody knows; a frequency range then says that fewer may come back
    ({"n_modes": 4, "max_frequency": 5000.0}, None, "owner",
     "The first 4 modes are computed (as given); higher modes are not reported. Fewer are reported when fewer lie in the frequency range given."),
    ({"n_modes": 4}, None, "owner", "The first 4 modes are computed (as given); higher modes are not reported."),
])
def test_the_modes_row_says_how_many_were_asked_for_and_how_many_were_found(modal, found, source, text):
    study = make("modal", loads=[], modal=ModalOptions(**modal))
    assert rows(study, "The first ", "3 modes", "4 modes", "6 modes", modes_found=found) == [(source, text)]


# ---------------------------------------------------------------------------------- transient heat
HEAT = dict(supports=[], loads=[], thermal=[HeatFlow(faces=F(2), power="5 W"), Convection(faces=F(1), coefficient=10.0, ambient_temperature="20 degC")],
            thermal_options=ThermalOptions(transient=True))


def test_a_transient_heat_study_without_a_time_step_says_its_100_steps():
    """Before: 'The first time increment is chosen by the solver (none given).' The solver takes 100 equal steps."""
    study = make("thermal", **HEAT, transient=TransientOptions(duration=60.0), solver=SolverOptions(backend="inhouse", device="cpu"))
    said = [a.text for a in collect_assumptions(study, mesh=bar())]
    assert "The time is cut into 100 equal steps of 600 ms (the default: no time step given)." in said
    assert not any("chosen by the solver" in t for t in said)
    result = run_study(bar(), study, {1: ALU})
    assert (result.summary["n_steps"], result.summary["time_step"]) == (100, pytest.approx(0.6))  # the number in the row is the one that ran
    row = [a for a in result.assumptions if a.text.startswith("The time is cut into")]
    assert [(a.source, a.text) for a in row] == [("default", "The time is cut into 100 equal steps of 600 ms (the default: no time step given).")]
    # a step that is given keeps its own row; a dynamic event, whose first increment CalculiX picks, keeps the old one
    given = [a.text for a in collect_assumptions(study.model_copy(update={"transient": TransientOptions(duration=60.0, initial_increment=5.0)}), mesh=bar())]
    assert "The first time increment is 5 s (as given)." in given and not any("The time is cut into" in t for t in given)
    dynamic = [a.text for a in collect_assumptions(make("dynamic", transient=TransientOptions(duration=0.5)), mesh=bar())]
    assert "The first time increment is chosen by the solver (none given)." in dynamic
    # a duration the run refuses gets no number
    assert rows(study.model_copy(update={"transient": TransientOptions.model_construct(duration=0.0)}), "The time is cut") == []


# ------------------------------------------------------------------------------ cooling without gravity
def test_still_fluid_without_gravity_is_not_said_to_cool_by_natural_convection():
    """Before, with gravity zero: one row 'no convection (still air and zero gravity)', another 'only natural convection can carry heat away'."""
    study = make("electronics_cooling", supports=[], loads=[], thermal=[HeatFlow(faces=F(2), power="5 W")],
                 environment=CoolingEnvironment(gravity=(0.0, 0.0, 0.0)))
    said = [a.text for a in collect_assumptions(study, mesh=bar())]
    assert any("no convection (still air and zero gravity), only conduction into the air" in t for t in said)
    assert not any("only natural convection can carry heat away" in t for t in said)
    assert ("The air is still: no fan, wind or draught (none given). Gravity is zero, so nothing drives natural convection either: heat leaves the "
            "cooled faces by conduction into the air only, and by radiation where it is included.") in said
    # with gravity the row is the old one
    down = [a.text for a in collect_assumptions(study.model_copy(update={"environment": CoolingEnvironment()}), mesh=bar())]
    assert "The air is still: no fan, wind or draught (none given), so only natural convection can carry heat away." in down
    assert not any("Gravity is zero" in t for t in down)


# ------------------------------------------------------------------------------------- a size that was missed
def model(size=(0.2, 0.1, 0.01)) -> GeometryModel:
    box = (0.0, 0.0, 0.0, *size)
    face = FaceInfo(id=1, body=1, surface_type="plane", area=2 * (size[0] * size[1] + size[1] * size[2] + size[0] * size[2]), centroid=(0, 0, 0), bbox=box,
                    normal=(0, 0, 1))
    body = BodyInfo(id=1, volume=size[0] * size[1] * size[2], centroid=(0, 0, 0), bbox=box, face_ids=[1])
    return GeometryModel(id="g", name="plate", source_path="plate.step", source_sha256="0", length_unit="mm", unit_scale_to_m=1e-3, bodies=[body],
                         faces=[face], gate=GateReport(passed=True, checks=[]), brep_path="g.brep", bbox=box)


def meshed(recipe: MeshRecipe, typical_edge: float):
    """A small mesh with the record the Gmsh path writes for this recipe, and the typical edge its quality report measured."""
    mesh = bar()
    resolved = resolve_recipe(model(), recipe)
    mesh.meta = {"mesher": "gmsh", "curved": resolved.curved, "recipe": recipe.model_dump(mode="json"), "resolved": resolved.model_dump(mode="json"),
                 "quality": {"measures": {"edge_length": {"percentiles": {"p50": typical_edge}}}}, "counts": {"nodes": mesh.n_nodes}}
    return mesh


SIZE_ROWS = ("The element size is", "An element size of")


def test_a_size_the_mesh_does_not_have_is_not_as_given():
    """Before: 'The element size is 20 mm (as given).' for a mesh whose typical edge is 4 mm."""
    recipe = MeshRecipe(size="20 mm", elements_per_circle=0)
    reached = meshed(recipe, 0.02)
    assert rows(make("static", mesh=recipe), SIZE_ROWS, mesh=reached, geometry=model()) == [("owner", "The element size is 20 mm (as given).")]
    missed = meshed(recipe, 0.004)
    sentence = size_missed(missed.meta, model())
    assert sentence is not None and sentence.text.startswith("The typical element edge is 4 mm long, where 20 mm was asked for")
    got = rows(make("static", mesh=recipe), SIZE_ROWS, mesh=missed, geometry=model())
    assert got == [("engine", f"An element size of 20 mm was asked for, and the mesh does not have it. {sentence.text}")]
    # without the part the sentence is the one for a mesh whose part is gone
    alone = rows(make("static", mesh=recipe), SIZE_ROWS, mesh=missed)
    assert alone == [("engine", f"An element size of 20 mm was asked for, and the mesh does not have it. {size_missed(missed.meta, None).text}")]
