"""CAD files through the whole import gate: read, heal, names, check, coarse mesh.

Two sets. The files of ``cad_files.hard_files`` are written by OpenCascade in the ways real exporters differ. Real
exports are not in the repository: put them in a folder and name it::

    $env:FEA_CAD_FILES = '<folder with .step, .stp, .igs or .iges files>'
    .venv\\Scripts\\python.exe -m pytest tests/geometry/test_cad_files.py -k real -rA -o addopts=""

The folder is searched with its subfolders. ``-rA`` prints the report of every file, also of those that pass. What is
known about ``part.step`` can stand beside it in ``part.json``, with any of: ``bodies``, ``faces``, ``volume_m3`` (from
the CAD system), ``face_names`` (a list) and ``may_simulate`` (false for a file that is broken on purpose).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("OCP")

import cad_files as cad  # noqa: E402
import test_importer_parts as parts  # noqa: E402

from fea.core.errors import NotSupportedError  # noqa: E402
from fea.core.workspace import Workspace  # noqa: E402
from fea.geometry import importer, store  # noqa: E402

VARIABLE = "FEA_CAD_FILES"
HARD = (
    "unit_inch", "unit_m", "unit_cm", "unit_ft", "name_utf8", "name_step_codes", "name_step_letters", "name_kanji", "name_ansi", "name_quote",
    "file_name", "assembly", "splines_shaft", "splines_plate", "splines_ball", "splines_torus", "seam_ball", "seam_torus", "seam_cone",
    "rounded_5", "rounded_4", "rounded_3", "rounded_2",
)  # fmt: skip


def found_in(folder: str | None) -> list[Path]:
    """The CAD files of a folder and its subfolders, sorted; none without a folder."""
    if not folder or not Path(folder).is_dir():
        return []
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in cad.CAD_SUFFIXES)


REAL = found_in(os.environ.get(VARIABLE))


@pytest.fixture(scope="module")
def hard(tmp_path_factory):
    folder = tmp_path_factory.mktemp("hard_cad")
    files = cad.hard_files(folder / "files")
    assert set(files) == set(HARD)
    return files, Workspace(folder / "ws").ensure()


def test_the_folder_of_real_files_holds_some():
    folder = os.environ.get(VARIABLE)
    if not folder:
        pytest.skip(f"no real CAD files: set {VARIABLE} to a folder with STEP exports to run them through the import gate")
    assert Path(folder).is_dir(), f"{VARIABLE} does not name a folder"
    assert REAL, f"the folder of {VARIABLE} holds no file ending in {', '.join(cad.CAD_SUFFIXES)}"


@pytest.mark.parametrize("path", REAL, ids=[p.name for p in REAL])
def test_real_file(path, tmp_path):
    report = cad.run_file(path, Workspace(tmp_path / "ws").ensure(), cad.expected_of(path))
    print(report.text())
    assert report.passed, "\n" + report.text()


@pytest.mark.parametrize("key", HARD)
def test_hard_file(hard, key):
    files, workspace = hard
    path, expected = files[key]
    report = cad.run_file(path, workspace, expected)
    print(report.text())
    assert report.passed, "\n" + report.text()


def test_the_runner_reports_what_is_wrong_and_goes_on(tmp_path):
    """The report has to fail for a broken part, a wrong expectation and a file that is no STEP file."""
    workspace = Workspace(tmp_path / "ws").ensure()
    broken = parts.write_step(parts.open_box(), tmp_path / "open.step")
    report = cad.run_file(broken, workspace)
    assert not report.passed and report.stages["read"][0] and not report.stages["check"][0] and "free_edge" in report.text()
    assert "mesh" not in report.stages
    assert cad.run_file(broken, workspace, {"may_simulate": False}).passed
    good = parts.write_step(parts.box(), tmp_path / "box.step", face_names={1: "side"})
    for wrong in ({"faces": 7}, {"volume_m3": 2e-4}, {"face_names": ["other"]}, {"bodies": 2}, {"may_simulate": False}):
        assert not cad.run_file(good, workspace, wrong).passed, wrong
    text = tmp_path / "text.step"
    text.write_text("no STEP file")
    report = cad.run_file(text, workspace)
    assert not report.stages["read"][0] and "step_unreadable" in report.text() and "not reached" in report.text()


def test_the_folder_is_searched_and_the_facts_beside_a_file_are_read(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("b.STP", "sub/a.step", "c.iges", "notes.txt"):
        (tmp_path / name).write_text("x")
    assert [p.name for p in found_in(str(tmp_path))] == ["b.STP", "c.iges", "a.step"]
    assert found_in(None) == [] and found_in(str(tmp_path / "nowhere")) == []
    (tmp_path / "b.json").write_text(json.dumps({"faces": 6}))
    assert cad.expected_of(tmp_path / "b.STP") == {"faces": 6} and cad.expected_of(tmp_path / "c.iges") == {}
    (tmp_path / "c.json").write_text(json.dumps({"face": 6}))
    with pytest.raises(AssertionError, match="unknown entries"):
        cad.expected_of(tmp_path / "c.iges")


@pytest.mark.parametrize("name", ["part.igs", "part.IGES"])
def test_an_iges_file_is_refused_by_name(tmp_path, workspace, name):
    path = tmp_path / name
    path.write_text("S      1")
    with pytest.raises(NotSupportedError) as err:
        store.import_step(path, workspace)
    assert err.value.code == "iges_not_supported" and "IGES" in err.value.message and "STEP" in err.value.hint
    assert not list((workspace.root / "geometry").glob("*/geometry.json"))


def test_names_in_another_code_page_are_told_and_not_garbled(hard, workspace):
    """The reader took the byte of a letter for the start of a longer sign: 'Fl\\xe4che' lost letters without a word."""
    files, _ = hard
    model = store.import_step(files["name_ansi"][0], workspace)
    told = next(c for c in model.gate.checks if c.code == "names_not_utf8")
    assert model.gate.passed and not told.passed and told.severity == "warn"
    assert repr(cad.UMLAUT) in told.message and told.details == {"codepage": "CP1252", "names": [cad.UMLAUT]}
    # the setting is global to the process: the next file is read as UTF-8 again
    again = importer.read_step(files["name_utf8"][0])
    assert again.assumed_codepage is None and list(again.face_names.values()) == [cad.UMLAUT]


def test_volume_of_spline_faces_is_integrated_until_it_settles(hard, workspace):
    """OpenCascade's plain rule was off by 0.84 % on this shaft, against the closed form."""
    files, _ = hard
    path, expected = files["splines_shaft"]
    model = store.import_step(path, workspace)
    told = next(c for c in model.gate.checks if c.code == store.SETTLED_MEASURES_CODE)
    assert told.passed and told.severity == "info" and told.value == pytest.approx(0.0084, abs=3e-4)
    assert sum(told.details["volumes_m3"].values()) == pytest.approx(expected["volume_m3"], rel=1e-6)
    assert sum(b.volume for b in model.bodies) != pytest.approx(expected["volume_m3"], rel=1e-3)  # what the mesher recognises it by
    plain = store.import_step(files["seam_ball"][0], workspace)
    assert store.SETTLED_MEASURES_CODE not in {c.code for c in plain.gate.checks}


def test_a_repair_that_no_figure_shows_is_proposed_and_recorded(hard, workspace):
    """Points written with four decimals make an invalid shape. The repair made it valid and was thrown away, because no
    area, length or position differs, and the answer was 'healing found nothing to change'."""
    path = hard[0]["rounded_4"][0]
    never = store.import_step(path, workspace)
    assert not never.gate.passed
    report = store.import_step(path, workspace, heal="report")
    assert not report.gate.passed and [h.operation for h in report.healing if not h.applied] == ["proposed:rewrite_face"]
    applied = store.import_step(path, workspace, heal="apply")
    change = next(h for h in applied.healing if h.operation == "rewrite_face")
    assert applied.gate.passed and change.applied and change.within_tolerance and change.where and "was not valid before" in change.message
