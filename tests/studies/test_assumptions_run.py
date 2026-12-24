"""What a result says about its own run: solver, card and precision, the mesh values used, heat conditions, plasticity, reversed loads."""

from __future__ import annotations

import itertools

import pytest

from fea.core.geometry import BodyInfo, FaceInfo, FacesById, GateReport, GeometryModel
from fea.core.materials import get_material
from fea.core.results import Provenance
from fea.core.study import (
    Amplitude,
    BodiesById,
    Convection,
    CoolingEnvironment,
    Fixed,
    FixedTemperature,
    ForceLoad,
    HeatFlow,
    LocalSize,
    MaterialAssignment,
    MeshRecipe,
    NonlinearOptions,
    PointSize,
    Radiation,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.mesh.recipes import resolve_recipe
from fea.studies.assumptions import collect_assumptions
from fea.studies.describe import item_text
from fea.studies.run import run_study

ALU = get_material("aluminum_6061_t6")
SOFT = ALU.model_copy(update={"name": "no data", "yield_strength": None, "ultimate_strength": None, "plastic_curve": None})
EVENT = TransientOptions(duration=0.5)


def F(*ids: int) -> FacesById:
    return FacesById(ids=list(ids))


def bar():
    return box_mesh((0.2, 0.02, 0.02), (6, 1, 1))


def make(kind: str, **kw) -> StudySpec:
    base = {"name": "a", "type": kind, "materials": [MaterialAssignment(material="aluminum_6061_t6", bodies=BodiesById(ids=[1]))],
            "supports": [Fixed(faces=F(1))], "loads": [ForceLoad(faces=F(2), vector=(0, 0, -100))]}
    return StudySpec(**{**base, **kw})


def said(rows, topic: str | None = None, source: str | None = None) -> str:
    return "\n".join(a.text for a in rows if topic in (None, a.topic) and source in (None, a.source))


# -------------------------------------------------------------------------------- item 3: what the run really used
def ran(kind: str, backend: str, solver: str, precision: str, device: str, asked: dict | None = None) -> str:
    """The solver rows for a run that ended as given."""
    record = Provenance(backend=backend, linear_solver=solver, precision=precision, device=device, solve_device=device, residual=3.0e-12)
    transient = {"transient": EVENT} if kind in ("dynamic", "quasi_static") else {}
    return said(collect_assumptions(make(kind, solver=SolverOptions(**(asked or {})), **transient), mesh=bar(), provenance=record), "solver")


def test_the_solver_sentence_is_about_the_run_and_not_about_the_default():
    on_cpu = ran("static", "inhouse-cpu", "mumps", "fp64", "cpu")
    assert "solved by MUMPS (direct) on the CPU in FP64, to a relative residual of 3.0e-12" in on_cpu
    assert "FP32" not in on_cpu and "The precision setting 'mixed' (the default) was not used: it acts on the GPU only." in on_cpu
    on_gpu = ran("static", "inhouse-gpu", "cudss", "fp32-factor+fp64-pcg", "cuda:1")
    assert "solved by cuDSS (direct) on the GPU (cuda:1) in mixed precision (FP32 factorization, FP64 refinement)" in on_gpu
    assert "was not used" not in on_gpu
    fell_back = ran("static", "inhouse-gpu", "cudss", "fp64", "cuda:1")
    assert "'mixed' (the default) was not used: FP32 was not accurate enough" in fell_back
    modes = ran("modal", "inhouse-gpu", "cudss", "fp64emu53", "cuda:1")
    assert "in emulated FP64 (cuDSS)" in modes and "eigenvalues need an FP64 factorization" in modes


@pytest.mark.parametrize("asked, precision, device, expect", [
    ("emulated", "fp64emu53", "cuda:1", None),
    ("emulated", "fp64", "cpu", "it acts on the GPU only"),
    ("double", "fp64", "cpu", None),
    ("double", "fp64-factor+fp64-pcg", "cuda:1", None),
    ("double", "fp64emu53", "cuda:1", "it was not available"),
])
def test_a_precision_asked_for_is_used_or_said_not_to_be(asked, precision, device, expect):
    text = ran("static", "inhouse-gpu" if device != "cpu" else "inhouse-cpu", "cudss" if device != "cpu" else "mumps", precision, device, {"precision": asked})
    line = f"The precision setting '{asked}' was not used: {expect}."
    assert (line in text) if expect else ("was not used" not in text)


def test_a_device_a_solver_and_foreign_options_that_were_not_used_are_named():
    text = ran("static", "inhouse-cpu", "superlu", "fp64", "cpu", {"device": "gpu", "linear_solver": "mumps", "extra": {
        "ccx_direct": True, "nl_line_search": False, "film_tolerance": 0.1, "explicit_dt_safety": 0.5, "error_estimate": False}})
    assert "solver.device = 'gpu' was given and the equations were solved on the CPU all the same" in text
    assert "solver.linear_solver = 'mumps' was given and 'superlu' solved the equations" in text
    for key in ("ccx_direct", "nl_line_search", "film_tolerance", "explicit_dt_safety"):
        assert f"solver.extra['{key}'] was given and is not used" in text
    assert text.count("error_estimate") == 1 and "solver.extra['error_estimate'] is False (as given; True by default)" in text  # used, whoever solved
    assert "is not used" not in ran("nonlinear_static", "inhouse-cpu", "superlu", "fp64", "cpu", {"extra": {"nl_line_search": False}})


def test_options_nobody_reads_and_the_other_solver_s_build_are_named():
    text = ran("static", "inhouse-cpu", "superlu", "fp64", "cpu", {"ccx_build": "conda", "extra": {"smal_system_dofs": 0, "buckling_negative_modes": 1}})
    assert "solver.extra['smal_system_dofs'] was given and is not used: no part of the program reads it" in text
    assert "solver.extra['buckling_negative_modes'] was given and is not used: it is an option of the in-house linear solver in another kind of study" in text
    assert "solver.ccx_build = 'conda' was given and is not used: the in-house solver ran, not CalculiX" in text


def test_a_tolerance_is_named_where_it_changes_nothing():
    given = {"tolerance": 1.0e-4}
    on_cpu = ran("static", "inhouse-cpu", "mumps", "fp64", "cpu", given)
    assert "solver.tolerance = 0.0001 was given and is not used: MUMPS (direct) factors the matrix" in on_cpu
    assert "aim for" not in ran("static", "inhouse-cpu", "mumps", "fp64", "cpu") and "tolerance" not in ran("static", "inhouse-cpu", "mumps", "fp64", "cpu")
    assert "not used" not in ran("static", "inhouse-gpu", "cudss", "fp32-factor+fp64-pcg", "cuda:1", given)
    newton = ran("nonlinear_static", "inhouse-gpu", "cudss", "fp64emu53", "cuda:1", given)
    assert "solver.tolerance = 0.0001 was given and is not used: the nonlinear solver judges an increment by" in newton
    # and it is so: the same answer to the last bit
    loose, tight = (run_study(bar(), make("static", solver=SolverOptions(backend="inhouse", device="cpu", tolerance=t)), {1: ALU}) for t in (1e-4, 1e-14))
    assert (loose.steps[0].node_fields["displacement"] == tight.steps[0].node_fields["displacement"]).all()
    assert "solver.tolerance = 0.0001 was given and is not used" in said(collect_assumptions(StudySpec(**loose.study), provenance=loose.provenance))


def test_an_explicit_event_names_the_settings_it_has_no_use_for():
    study = make("dynamic", loads=[ForceLoad(faces=F(2), vector=(0, 0, -10))], transient=TransientOptions(duration=2.0e-6, scheme="explicit"),
                 nonlinear=NonlinearOptions(max_increments=7), solver=SolverOptions(backend="inhouse", device="cpu", tolerance=1e-6, linear_solver="mumps"))
    text = said(run_study(bar(), study, {1: ALU}).assumptions, "solver")
    assert "solver.linear_solver = 'mumps', solver.tolerance = 1e-06 were given and are not used: an explicit run solves no equations" in text
    assert "nonlinear.max_increments = 7 was given and is not used: the time step of an explicit run follows from the smallest element" in text
    plain = said(run_study(bar(), study.model_copy(update={"nonlinear": NonlinearOptions(), "solver": SolverOptions(backend="inhouse", device="cpu")}), {1: ALU}).assumptions)
    assert "given and" not in plain.replace("a first increment given in the study is not used", "")


def test_the_accuracy_of_a_buckling_factor_is_the_one_that_was_used():
    from fea.studies import assumptions, inhouse_structural

    assert assumptions._BUCKLING_ACCURACY == inhouse_structural.EIGEN_TOLERANCE
    record = Provenance(backend="inhouse-cpu", linear_solver="mumps", precision="fp64", device="cpu")
    for asked, words in ((None, "to a relative accuracy of 1e-10: finer than the 1e-06 of buckling.accuracy"), (1e-12, "to a relative accuracy of 1e-12 (as given)")):
        options = {} if asked is None else {"buckling": {"accuracy": asked}}
        assert words in said(collect_assumptions(make("buckling", **options), mesh=bar(), provenance=record), "solver")


def test_a_real_run_and_its_own_record_agree():
    study = make("static", solver=SolverOptions(backend="auto", device="cpu"))
    result = run_study(bar(), study, {1: ALU})
    rows = collect_assumptions(study, mesh=bar(), materials={1: ALU}, provenance=result.provenance)
    assert "The solver backend was chosen automatically (the default): the in-house solver." in said(rows)
    assert f"on the CPU in FP64, to a relative residual of {result.provenance.residual:.1e}." in said(rows, "solver")


def test_without_a_run_the_precision_sentence_is_true_of_every_run():
    text = said(collect_assumptions(make("static"), mesh=bar()), "solver")
    assert "a solve on the GPU uses mixed precision" in text and "a solve on the CPU, and CalculiX, use FP64" in text
    assert "Newton's method works in FP64" in said(collect_assumptions(make("nonlinear_static"), mesh=bar()), "solver")


def test_before_a_run_the_statements_are_those_of_the_engine_that_will_run():
    for rows in (collect_assumptions(make("static"), engine="ccx"), collect_assumptions(make("static", solver=SolverOptions(backend="ccx")))):
        text = said(rows, "solver")
        assert "CalculiX computes on the CPU in FP64, with its own equation solver" in text and "FP32" not in text and "relative residual" not in text


# ------------------------------------------------------------------------------------- item 4: the mesh that was used
def model(size=(0.2, 0.1, 0.01)) -> GeometryModel:
    box = (0.0, 0.0, 0.0, *size)
    face = FaceInfo(id=1, body=1, surface_type="plane", area=2 * (size[0] * size[1] + size[1] * size[2] + size[0] * size[2]), centroid=(0, 0, 0), bbox=box,
                    normal=(0, 0, 1))
    body = BodyInfo(id=1, volume=size[0] * size[1] * size[2], centroid=(0, 0, 0), bbox=box, face_ids=[1])
    return GeometryModel(id="g", name="plate", source_path="plate.step", source_sha256="0", length_unit="mm", unit_scale_to_m=1e-3, bodies=[body],
                         faces=[face], gate=GateReport(passed=True, checks=[]), brep_path="g.brep", bbox=box)


def meshed(recipe: MeshRecipe):
    """A small mesh that carries the record the Gmsh path writes for this recipe."""
    mesh = bar()
    resolved = resolve_recipe(model(), recipe)
    mesh.meta = {"mesher": "gmsh", "curved": resolved.curved, "recipe": recipe.model_dump(mode="json"), "resolved": resolved.model_dump(mode="json")}
    return mesh, resolved


@pytest.mark.parametrize("level, circle, through", [("quick", 8, 1), ("accurate", 16, 3)])
def test_values_of_the_fidelity_level_are_stated_as_such(level, circle, through):
    mesh, resolved = meshed(MeshRecipe(fidelity=level))
    rows = collect_assumptions(make("static", mesh=MeshRecipe(fidelity=level)), mesh=mesh)
    text = said(rows, "mesh", "default")
    assert f"The element size is {1000 * resolved.size:.3g} mm (from" in text and f"the '{level}' fidelity level" in text
    assert f"about {circle} elements around a full circle (from the '{level}' fidelity level)" in text
    assert f"{through} is what the '{level}' fidelity level aims at. The confidence card has the number measured on the finished mesh." in text
    assert " through a wall of" in text and "(estimated as 2 x volume / surface area)" in text
    assert not said(rows, "mesh", "owner")
    assert "chosen from the geometry (no size given)" not in text and "left to the mesher" not in text and "uses the mesher's default" not in text


def test_values_that_were_given_are_stated_as_given():
    recipe = MeshRecipe(size="5 mm", elements_per_circle=24, elements_through_thickness=4, curved=False, extra={"wall_thickness": "10 mm"},
                        refinements=[LocalSize(faces=F(1), size="1 mm")], point_sizes=[PointSize(point=(0.1, 0.05, 0.005), size="1 mm", radius="4 mm")])
    mesh, resolved = meshed(recipe)
    rows = collect_assumptions(make("static", mesh=recipe), mesh=mesh)
    given = said(rows, "mesh", "owner")
    assert resolved.size == pytest.approx(0.0025)  # four elements through 10 mm ask for less than the 5 mm given
    assert "The element size is 2.5 mm" in said(rows, "mesh")
    for words in ("about 24 elements around a full circle (as given)", "about 4 elements through a wall of 10 mm (given); 4 were asked for.",
                  "Elements are straight-sided (as given)", "The element size is 1 mm on face 1", "The element size is 1 mm within 4 mm of (100, 50, 5) mm"):
        assert words in given, words
    assert "Elements are curved" not in said(rows)


def test_curvature_switched_off_and_an_unmet_wall_wish_are_said():
    mesh, _ = meshed(MeshRecipe(size="20 mm", elements_per_circle=0))
    text = said(collect_assumptions(make("static"), mesh=mesh), "mesh")
    assert "Curved faces are not refined: elements around a circle is 0 (as given)" in text and "The element size is 20 mm (as given)." in text
    assert "The number of elements through a wall was not set" in text


def test_a_study_whose_mesh_settings_are_not_those_of_the_mesh_says_so():
    mesh, _ = meshed(MeshRecipe(fidelity="quick"))
    text = said(collect_assumptions(make("static", mesh=MeshRecipe(size="1 mm")), mesh=mesh), "mesh")
    assert "The mesh settings written in the study were not used: mesh.size = 1 mm (" in text and "The element size is 1 mm" not in text
    same = said(collect_assumptions(make("static", mesh=MeshRecipe(fidelity="quick")), mesh=mesh), "mesh")
    assert "were not used" not in same


def test_the_record_of_a_mesh_is_enough_and_a_mesh_without_one_is_measured():
    mesh, _ = meshed(MeshRecipe(fidelity="quick"))
    study = make("static")
    whole = [a.text for a in collect_assumptions(study, mesh=mesh) if a.topic == "mesh"]
    assert [a.text for a in collect_assumptions(study, mesh_meta=mesh.meta) if a.topic == "mesh"] == whole
    text = said(collect_assumptions(study, mesh=box_mesh((0.1, 0.1, 0.1), (10, 10, 10))), "mesh")
    assert "elements with a typical edge of 12.1 mm (measured)" in text and "chosen from the geometry" not in text  # between 10 mm sides and 14.1 mm diagonals


# --------------------------------------------------------------------------------------------- item 2: heat and cooling
CONDITIONS = [HeatFlow(faces=F(2), power="5 W"), Convection(faces=F(4), coefficient=40.0, ambient_temperature="25 degC"),
              Radiation(faces=F(3), emissivity=0.8, view_factor=0.6, ambient_temperature="35 degC"), FixedTemperature(faces=F(1), temperature="60 degC")]


@pytest.mark.parametrize("kind", ["thermal", "thermal_stress"])
def test_a_heat_study_states_each_condition_in_the_words_of_the_description(kind):
    from fea.studies.describe import StudyFacts

    study = make(kind, loads=[], thermal=CONDITIONS, supports=[] if kind == "thermal" else [Fixed(faces=F(1))])
    mesh = bar()
    load = said(collect_assumptions(study, mesh=mesh), "load", "owner").splitlines()
    assert load == [item_text(c, StudyFacts(study, mesh=mesh)) + "." for c in CONDITIONS]
    assert "Radiation: emissivity 0.8 with a view factor of 0.6 to 35 °C surroundings on face 3 (4000 mm²)." in load
    assert "with a view factor of 1 to" in item_text(Radiation(faces=F(3), emissivity=0.8, ambient_temperature="35 degC"))  # a default, so it is said


def test_a_cooling_study_states_its_environment_and_its_own_radiation():
    env = CoolingEnvironment(air_temperature="40 degC")
    study = make("electronics_cooling", supports=[], loads=[], thermal=CONDITIONS[:1], environment=env)
    text = said(collect_assumptions(study, mesh=bar()))
    assert "Cooling: air at 40 °C and 101.3 kPa, natural convection in still air" in text and "Radiation from the cooled faces is left out" in text
    own = study.model_copy(update={"thermal": [CONDITIONS[0], CONDITIONS[2]]})
    text = said(collect_assumptions(own, mesh=bar()))
    assert "only the faces with a radiation condition of their own do" in text and "temperatures come out too high" not in text
    assert "Radiation: left out on the cooled faces (no emissivity given); the faces with a radiation condition of their own do radiate" in text


# -------------------------------------------------------------------------------------- item 5: plasticity, reversed load
@pytest.mark.parametrize("kind, on, material", itertools.product(("nonlinear_static", "quasi_static", "dynamic"), (True, False), (ALU, SOFT)))
def test_plasticity_on_and_linear_elastic_never_stand_together(kind, on, material):
    transient = {} if kind == "nonlinear_static" else {"transient": EVENT}
    text = said(collect_assumptions(make(kind, nonlinear=NonlinearOptions(plasticity=on), **transient), mesh=bar(), materials={1: material}), "material")
    yields = on and material is ALU
    assert ("Plasticity is on" in text) is yields and ("Yielding follows von Mises" in text) is yields
    assert ("stays linear elastic" in text) is not yields
    assert ("no material has a yield strength" in text) is (material is SOFT)


def test_a_material_that_cannot_yield_beside_one_that_can_is_named():
    mesh = bar()
    mesh.tet_body = mesh.tet_body.copy()
    mesh.tet_body[: mesh.n_tets // 2] = 2
    rows = said(collect_assumptions(make("nonlinear_static"), mesh=mesh, materials={1: ALU, 2: SOFT}), "material")
    assert "Material 'no data' cannot yield" in rows and "Plasticity is on" in rows and "stays linear elastic" not in rows


def test_buckling_says_whether_the_reversed_load_was_looked_at():
    one = said(collect_assumptions(make("buckling"), mesh=bar()), "solver")
    both = said(collect_assumptions(make("buckling", solver=SolverOptions(extra={"buckling_negative_modes": 1})), mesh=bar()), "solver")
    assert "with every load reversed was not" in one and "looked at too" not in one
    assert "The reversed loads were looked at too" in both and "was not" not in both
    assert "reversed" not in said(collect_assumptions(make("modal", loads=[]), mesh=bar()))


# ------------------------------------------------------------------------------------------------- inputs without effect
def test_inputs_a_type_does_not_use_are_named():
    static = make("static", thermal=CONDITIONS[:2], environment=CoolingEnvironment(),
                  loads=[ForceLoad(faces=F(2), vector=(0, 0, -1), amplitude="up")], amplitudes=[Amplitude(name="up", points=[(0, 0), (1, 1)])])
    text = said(collect_assumptions(static, mesh=bar()), "load")
    for words in ("The 2 thermal condition(s) of the study have no effect", "The cooling environment of the study has no effect", "Amplitude(s) up have no effect"):
        assert words in text, words
    assert "The 1 structural load(s) of the study have no effect" in said(collect_assumptions(make("thermal", thermal=CONDITIONS), mesh=bar()), "load")
    assert "no effect" not in said(collect_assumptions(make("quasi_static", transient=EVENT, loads=static.loads, amplitudes=static.amplitudes), mesh=bar()), "load")
