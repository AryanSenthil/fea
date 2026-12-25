"""What a wrong unit and an edited program file look like: a size to compare, and a warning on the result."""

import os
import sys
import time
import types

import pytest

from fea.core import source
from fea.core.geometry import GateCheck, GateReport, HealingRecord
from fea.core.materials import get_material
from fea.core.study import StudySpec
from fea.core.testing import box_geometry, box_mesh
from fea.studies.assumptions import collect_assumptions
from fea.studies.gates import HEALING_APPROVED_CODE
from fea.studies.run import CHECK_CODE, run_study

SPEC = {"name": "bar", "type": "static", "materials": [{"material": "steel", "bodies": {"by": "id", "ids": [1]}}], "supports": [{"kind": "fixed", "faces": {"by": "id", "ids": [1]}}],
        "loads": [{"kind": "force", "faces": {"by": "id", "ids": [2]}, "vector": [0, 0, -1]}]}


@pytest.mark.parametrize(("unit", "scale", "size"), [("mm", 1e-3, "100 x 50 x 20 mm"), ("inch", 0.0254, "3.937 x 1.9685 x 0.7874 inch")])
def test_every_study_states_the_size_a_wrong_unit_would_change(unit, scale, size):
    """25.4 times off is still inside 1 mm to 10 m, so no limit of size can catch it: the study has to show the size."""
    part = box_geometry((0.1, 0.05, 0.02)).model_copy(update={"length_unit": unit, "unit_scale_to_m": scale, "name": "plate"})
    said, = [a for a in collect_assumptions(StudySpec.model_validate(SPEC), geometry=part) if "cannot tell a wrong unit" in a.text]
    assert f"Read in {unit}, 'plate' is {size} on the outside" in said.text and "compare this size with the real part" in said.text and said.topic == "geometry"


@pytest.mark.parametrize(("more", "backend"), [({}, "inhouse"), ({"type": "nonlinear_static"}, "inhouse"), pytest.param({}, "ccx", marks=pytest.mark.ccx),
                                               ({"type": "dynamic", "transient": {"duration": 2e-6, "scheme": "explicit"}}, "inhouse")])
def test_the_result_of_every_engine_states_the_unit_and_the_size_once(more, backend):
    """The engines get no geometry; the owner's own words stay first, and a healing that was approved is the owner's."""
    healed = HealingRecord(operation="sew", message="a gap was closed", within_tolerance=False)
    gate = GateReport(passed=True, checks=[GateCheck(code=HEALING_APPROVED_CODE, severity="warn", passed=False, message="approved")])
    part = box_geometry((0.1, 0.02, 0.02)).model_copy(update={"length_unit": "mm", "unit_scale_to_m": 1e-3, "name": "bar", "healing": [healed], "gate": gate})
    study = StudySpec.model_validate({**SPEC, **more, "assumptions": ["my own words"]})
    result = run_study(box_mesh((0.1, 0.02, 0.02), (4, 1, 1)), study, {1: get_material("steel")}, backend=backend, geometry=part)
    assert result.assumptions[0].text == "my own words"
    for rows in (result.assumptions, result.confidence.assumptions):
        about = [a for a in rows if a.topic == "geometry"]
        assert [sum(words in a.text for a in about) for words in ("were read as mm", "100 x 20 x 20 mm on the outside", "stands in for the part")] == [1, 1, 1], about
        assert next(a for a in about if "stands in for the part" in a.text).source == "owner"


def test_a_program_file_edited_after_the_start_is_found(tmp_path, monkeypatch):
    for name, age in (("edited", -60), ("old", 60)):
        file = tmp_path / f"{name}.py"
        file.write_text("LIMIT = 1\n", encoding="ascii")
        os.utime(file, (time.time() - age,) * 2)
        module = types.ModuleType(f"fea.{name}_for_test")
        module.__file__ = str(file)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    assert [n for n in source.changed_since_start(since=time.time()) if n.endswith("_for_test")] == ["fea.edited_for_test"]
    (tmp_path / "edited.py").unlink()
    assert not [n for n in source.changed_since_start(since=time.time()) if n.endswith("_for_test")]
    assert source.STARTED <= time.time()


@pytest.mark.parametrize("changed", [[], ["fea.studies.gates"]])
def test_a_run_of_an_engine_older_than_its_files_says_so_on_the_card(monkeypatch, changed):
    monkeypatch.setattr(source, "changed_since_start", lambda: changed)
    result = run_study(box_mesh((0.1, 0.02, 0.02), (4, 1, 1)), StudySpec.model_validate(SPEC), {1: get_material("steel")}, backend="inhouse")
    for checks in (result.checks, result.confidence.checks):
        said = [c for c in checks if c.name == CHECK_CODE]
        assert [c.status for c in said] == ["warn"] * len(changed)
        assert all("fea.studies.gates" in c.message and "restart" in c.message for c in said)
