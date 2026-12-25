"""No false alarms: preflight must not block the platform's own benchmark studies, which are known to be valid.

Geometry only (no mesh), so it stays quick. The studies named in ``INCOMPLETE`` carry a support or a load the
study contract cannot express (it sits in the case's ``extensions``), so the study by itself really is incomplete.
"""

from __future__ import annotations

import pytest

pytest.importorskip("build123d")
pytest.importorskip("OCP")
registry = pytest.importorskip("fea.verify.cases.registry")
select = pytest.importorskip("fea.geometry.select")
importer = pytest.importorskip("fea.geometry.importer")
inspect = pytest.importorskip("fea.geometry.inspect")

from fea.core.geometry import GateReport, GeometryModel  # noqa: E402
from fea.core.study import resolve_study  # noqa: E402
from fea.studies.assumptions import collect_assumptions  # noqa: E402
from fea.studies.describe import study_text  # noqa: E402
from fea.studies.preflight import blocking, check_study  # noqa: E402

#: Case id -> the one check that blocks the study without its extension.
INCOMPLETE = {
    "nafems_le11": "thermal_source_present",  # a prescribed temperature field
}
#: Reported to the coordinator: the first increment (0.1) is above the largest (0.05), which CalculiX input rejects.
KNOWN_DEFECT = {"epp_thick_cylinder": "increment_options"}


@pytest.mark.parametrize("edge, status", [("uz", "warn"), ("ux", "fail"), (None, "fail")])
def test_an_edge_support_counts_without_a_mesh_only_where_it_could_hold(edge, status, tmp_path):
    """LE10 is held along z by an edge alone, and where an edge runs only the mesh tells: a warning, but still a stop when no edge could help."""
    case = registry.get_case("nafems_le10")
    step = importer.read_step(case.geometry.build(tmp_path))
    bodies, faces = inspect.describe_shape(step.shape, step.unit_scale_to_m, step.face_names, step.body_names)
    model = GeometryModel(id="le10", name="le10", source_path=str(step.path), source_sha256="0", length_unit=step.length_unit,
                          unit_scale_to_m=step.unit_scale_to_m, bodies=bodies, faces=faces, gate=GateReport(passed=True, checks=[]),
                          brep_path="unused.brep", bbox=inspect.shape_bbox(step.shape, step.unit_scale_to_m))
    supports = [s for s in case.study.supports if s.kind != "edge_displacement"]
    if edge:
        held = next(s for s in case.study.supports if s.kind == "edge_displacement")
        supports.append(held.model_copy(update={"uz": None, edge: 0.0}))
    study = resolve_study(case.study.model_copy(update={"supports": supports}), *select.resolver_for(model, shape=step.shape))
    (found,) = [c for c in check_study(study, geometry=model) if c.name == "rigid_body_free"]
    assert found.status == status and ("with the mesh decides" in found.message) == (status == "warn")


@pytest.mark.parametrize("case_id", list(registry.all_cases()))
def test_benchmark_studies_are_not_blocked(case_id, tmp_path):
    case = registry.get_case(case_id)
    step = importer.read_step(case.geometry.build(tmp_path))
    bodies, faces = inspect.describe_shape(step.shape, step.unit_scale_to_m, step.face_names, step.body_names)
    model = GeometryModel(id=case_id, name=case_id, source_path=str(step.path), source_sha256="0", length_unit=step.length_unit,
                          unit_scale_to_m=step.unit_scale_to_m, bodies=bodies, faces=faces, gate=GateReport(passed=True, checks=[]),
                          brep_path="unused.brep", bbox=inspect.shape_bbox(step.shape, step.unit_scale_to_m))
    study = resolve_study(case.study, *select.resolver_for(model, shape=step.shape))
    found = {c.name for c in blocking(check_study(study, geometry=model))}
    if case_id in INCOMPLETE:
        assert found == {INCOMPLETE[case_id]}
    elif case_id in KNOWN_DEFECT:
        assert found <= {KNOWN_DEFECT[case_id]}  # empty once the case is corrected
    else:
        assert found == set()
    # the record and the restatement work on every real study, and keep the case's own words
    stated = [a for a in collect_assumptions(study, geometry=model) if a.source == "owner"]
    assert [a.text for a in stated if a.text in case.study.assumptions] == list(case.study.assumptions)
    added = [a for a in stated if a.text not in case.study.assumptions]  # what the owner gave as well: the heat conditions, and each setting
    assert len([a for a in added if a.topic == "load"]) == len(study.thermal)
    assert all("as given" in a.text or a.text.endswith("(large deformation is off).") for a in added if a.topic != "load")
    assert study_text(study, geometry=model).startswith(study_text(study).splitlines()[0])
