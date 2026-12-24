"""The solver sentence of the description names the engine, the card and the precision that will act, and what is not used."""

from __future__ import annotations

import pytest

from fea.core.geometry import FacesById
from fea.core.study import (
    CoolingEnvironment,
    Fixed,
    ForceLoad,
    HeatFlow,
    MaterialAssignment,
    MeshRecipe,
    Radiation,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies.describe import arithmetic_text, describe_study, device_text, engine_of, study_text


def F(*ids: int) -> FacesById:
    return FacesById(ids=list(ids))


def make(kind: str = "static", solver: dict | None = None, **kw) -> StudySpec:
    base = {"name": "a", "type": kind, "materials": [MaterialAssignment(material="aluminum_6061_t6")], "supports": [Fixed(faces=F(1))],
            "loads": [ForceLoad(faces=F(2), vector=(0, 0, -100))], "solver": SolverOptions(**(solver or {}))}
    return StudySpec(**{**base, **kw})


def solver_line(study: StudySpec, **used) -> str:
    line, = [s for s in describe_study(study, **used)["sentences"] if s.startswith("Solver:")]
    return line


@pytest.mark.parametrize("asked, kind, words", [
    ("mixed", "static", "mixed precision (FP32 factorization, FP64 refinement)"),
    ("emulated", "static", "emulated FP64 (cuDSS)"),
    ("double", "static", "in FP64"),
    ("mixed", "modal", "emulated FP64 (cuDSS)"),  # eigenvalues need an FP64 factorization
])
def test_the_precision_that_acts_on_the_card_is_named(asked, kind, words):
    line = solver_line(make(kind, {"backend": "inhouse", "device": "gpu", "precision": asked}), device="cuda:1")
    assert words in line and "on the GPU (cuda:1)" in line and "device gpu" not in line


def test_a_cpu_run_does_not_claim_the_precision_of_the_card():
    line = solver_line(make(solver={"backend": "inhouse", "device": "cpu", "precision": "emulated"}))
    assert "on the CPU in FP64 (precision 'emulated' acts on the GPU only)" in line and "cuDSS" not in line


def test_calculix_is_never_said_to_run_on_the_card():
    study = make(solver={"backend": "ccx", "device": "gpu", "precision": "emulated", "integration": "full"})
    line = solver_line(study)
    assert "CalculiX" in line and "on the CPU in FP64" in line and "device gpu" not in line and "on the GPU" not in line.split("Given but not used")[0]
    unused = line.split("Given but not used by CalculiX: ")[1]
    for name in ("solver.device = 'gpu'", "solver.precision = 'emulated'", "solver.integration = 'full'"):
        assert name in unused
    assert "not used" not in solver_line(make(solver={"backend": "ccx"}))


def test_the_backend_and_device_the_run_will_use_replace_auto():
    study = make()
    assert "backend auto" in solver_line(study) and "device auto" in solver_line(study)
    line = solver_line(study, backend="inhouse", device="cuda:1")
    assert "the in-house solver, chosen automatically, on the GPU (cuda:1)" in line and "auto:" not in line and "backend auto" not in line
    line = solver_line(study, backend="ccx-multisolver", device="cpu")
    assert "CalculiX" in line and "chosen automatically" in line and "in-house" not in line
    assert solver_line(study, backend="ccx") in " ".join(study_text(study, backend="ccx").split())


def test_an_explicit_event_states_its_own_arithmetic():
    event = make("dynamic", {"backend": "inhouse"}, transient=TransientOptions(duration=1e-3, scheme="explicit"))
    line = solver_line(event, device="cuda:1")
    assert "FP32 with the velocities kept in FP64" in line and "factorization" not in line and "tolerance" not in line


def test_the_nonlinear_solver_is_not_said_to_follow_the_tolerance_it_does_not_read():
    assert "tolerance 1e-10" in solver_line(make(solver={"backend": "inhouse"}))
    assert "tolerance" not in solver_line(make("nonlinear_static", {"backend": "inhouse"}))


def test_the_names_a_result_carries_in_words():
    assert [engine_of(b) for b in ("ccx", "ccx-multisolver", "inhouse-gpu", "inhouse", "auto", None)] == ["ccx", "ccx", "inhouse", "inhouse", None, None]
    assert [device_text(d) for d in ("cpu", "gpu", "cuda:1", None)] == ["the CPU", "the GPU", "the GPU (cuda:1)", "the CPU"]
    assert [arithmetic_text(p) for p in ("fp64", "fp32", "fp64emu53", "fp32-factor+fp64-pcg", "fp64-factor+fp64-pcg", "fp64-amg-pcg", None)] == [
        "FP64", "FP32", "emulated FP64 (cuDSS)", "mixed precision (FP32 factorization, FP64 refinement)", "FP64", "FP64", "FP64"]


def test_the_view_factor_is_said_also_when_it_was_left_at_its_default():
    study = make("thermal", supports=[], loads=[], thermal=[HeatFlow(faces=F(2), power=5.0), Radiation(faces=F(3), emissivity=0.9, ambient_temperature="20 degC")])
    assert "emissivity 0.9 with a view factor of 1 to 20 °C surroundings" in " ".join(describe_study(study)["sentences"])


def test_a_cooled_part_with_radiation_of_its_own_is_not_said_to_have_none():
    base = {"supports": [], "loads": [], "environment": CoolingEnvironment(air_temperature="40 degC")}
    heat, glow = HeatFlow(faces=F(2), power=5.0), Radiation(faces=F(3), emissivity=0.9, ambient_temperature="20 degC")
    alone = " ".join(describe_study(make("electronics_cooling", thermal=[heat], **base))["sentences"])
    both = " ".join(describe_study(make("electronics_cooling", thermal=[heat, glow], **base))["sentences"])
    words = "the faces with a radiation condition of their own do radiate"
    assert words in both and words not in alone


def test_a_size_nobody_gave_is_stated_from_the_record_of_the_mesh():
    mesh = box_mesh((0.1, 0.1, 0.1), (2, 2, 2))
    mesh.meta = {"resolved": {"size": 0.0043}}
    assert "element size 4.3 mm, chosen from the geometry" in " ".join(describe_study(make(), mesh=mesh)["sentences"])
    assert "element size 2 mm" in " ".join(describe_study(make(mesh=MeshRecipe(size="2 mm")), mesh=mesh)["sentences"])


def test_a_refinement_that_was_switched_off_is_said():
    assert "curved faces not refined" in " ".join(describe_study(make(mesh=MeshRecipe(elements_per_circle=0)))["sentences"])
    assert "not refined" not in " ".join(describe_study(make())["sentences"])
