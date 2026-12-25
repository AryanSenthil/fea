"""Defects of the model writer found in review: number fields, damaged decks, set lines, material tables."""

from __future__ import annotations

import io
import re
import unicodedata

import numpy as np
import pytest
from pydantic import ValidationError
from test_model_helpers import CCX_THREADS, need_build, parse_deck, run_dir, two_body_mesh

from fea.ccx.dat import read_dat
from fea.ccx.frd import read_frd
from fea.ccx.model import MAX_LINE_CHARS, REAL_FIELD_CHARS, format_reals, real_text, write_deck, write_model
from fea.ccx.runner import run_ccx
from fea.core.errors import FeaError, InputError
from fea.core.geometry import BodiesAll, BodiesById
from fea.core.materials import Material, get_material
from fea.core.study import MaterialAssignment, StudySpec
from fea.core.testing import box_mesh

STEP = "*STEP\n*STATIC\n*END STEP\n"


def _study(*assignments) -> StudySpec:
    return StudySpec(name="t", type="static", materials=list(assignments) or [MaterialAssignment(material="steel")])


def _awkward_box():
    """A small box, turned and moved so that nearly every coordinate needs 17 digits, on both sides of zero."""
    mesh = box_mesh((1.0, 0.1, 0.2), (3, 1, 1))
    a, b = 0.7123456789, 0.31415926535
    R = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]) @ np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(b), -np.sin(b)], [0.0, np.sin(b), np.cos(b)]])
    mesh.nodes[:] = mesh.nodes @ R.T - np.array([1.0 / 3.0, 0.011234567890123, 1.23456789e-7])
    return mesh, R


# ------------------------------------------------------------------ numbers
def test_reals_are_exact_when_an_exact_form_fits():
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.uniform(-1, 1, 20_000), rng.uniform(-1000, 1000, 20_000), [1000000.0, 1000000.00000004]])
    text = [row.tobytes().decode("ascii").strip() for row in format_reals(x)]
    assert max(map(len, text)) <= REAL_FIELD_CHARS
    back = np.array([float(t) for t in text])
    big = np.abs(x) >= 0.01
    np.testing.assert_array_equal(back[big], x[big])
    assert back[-1] != back[-2]  # two nodes 40 nm apart, 1000 km from the origin, stay two nodes
    np.testing.assert_allclose(back, x, rtol=5.0001e-14, atol=0)


def test_reals_are_rounded_once():
    """Scaling to an integer mantissa first rounded twice and was off by one in the 14th digit now and then."""
    v = 1.00000000000025e-30  # needs rounding in any form of 20 characters
    rng = np.random.default_rng(5)
    x = np.append(rng.uniform(1.0, 10.0, 50_000) * 1e-30, v)
    for value, row in zip(x.tolist(), format_reals(x), strict=True):
        text = row.tobytes().decode("ascii").strip()
        assert len(text) <= REAL_FIELD_CHARS
        assert abs(float(text) - value) <= abs(float(f"{value:.13e}") - value)
        assert text == real_text(value) or float(text) == float(real_text(value))


@pytest.mark.parametrize("bad", ["*CLOAD\n1,1,-1.23456789012345e+02\n", "*CLOAD\n1, 1, 1.2345678901234567e+02\n",
                                 "*BOUNDARY\nNF1,1,1,0.123456789012345678901\n", "*DAMPING, ALPHA=1.23456789012345678e+01\n",
                                 "*STATIC\n0.1,1.0,  1.000000000000000000001  \n"])
def test_step_text_with_a_number_calculix_would_cut_is_refused(tmp_path, bad):
    with pytest.raises(InputError) as err:
        write_deck(tmp_path / "a.inp", box_mesh(), _study(), None, "*STEP\n" + bad + "*END STEP\n")
    assert err.value.code == "deck_number_too_long"
    with pytest.raises(InputError):
        write_deck(tmp_path / "a.inp", box_mesh(), _study(), None, STEP, model_cards=bad)
    assert not list(tmp_path.iterdir())


def test_long_text_that_is_no_number_is_fine(tmp_path):
    step = ("** a comment with 1234567890123456789012345\n*STEP, INC=100\n*STATIC\n"
            "*DSLOAD\nSURFACE_WITH_A_NAME_LONGER_THAN_20,P,                    1.0\n*END STEP\n")
    write_deck(tmp_path / "a.inp", box_mesh(), _study(), None, step)
    assert (tmp_path / "a.inp").read_text().endswith(step)


@pytest.mark.ccx
@pytest.mark.parametrize("build", ["multisolver", "conda"])
def test_calculix_reads_awkward_coordinates_exactly(build):
    """The binary .frd holds the node coordinates as CalculiX read them, in double precision."""
    need_build(build)
    mesh, R = _awkward_box()
    folder = run_dir(f"review_awkward_{build}")
    p = 1.0e6
    force = p * 0.02 * R[:, 0]  # the resultant of the traction on the far end
    share = {n: 0.0 for n in mesh.face_nodes(2).tolist()}
    tri = mesh.face_tris(2)
    area, _ = mesh.tri_areas_normals(tri)
    for t, a in zip(tri.tolist(), area.tolist(), strict=True):
        for n in mesh.tris[t, 3:].tolist():
            share[n] += a / 3.0 / 0.02
    loads = "".join(f"{n + 1},{k + 1},{real_text(w * force[k])}\n" for n, w in share.items() for k in range(3) if w)
    step = f"*BOUNDARY\nNF1,1,3\n*STEP\n*STATIC\n*CLOAD\n{loads}*NODE OUTPUT\nU\n*NODE PRINT, NSET=NF1, TOTALS=ONLY\nRF\n*END STEP\n"
    write_deck(folder / "job.inp", mesh, _study(), None, step)
    deck = parse_deck((folder / "job.inp").read_text())
    assert not deck["long_reals"]
    run = run_ccx(folder, "job", build=build, threads=CCX_THREADS)
    frd = read_frd(run.outputs["frd"])
    got = frd.coords[np.argsort(frd.node_ids)]
    big = np.abs(mesh.nodes) >= 0.01
    np.testing.assert_array_equal(got[big], mesh.nodes[big])
    np.testing.assert_allclose(got, mesh.nodes, rtol=5.0001e-14, atol=0)
    (total,) = read_dat(run.outputs["dat"]).find("total force", set_name="NF1")
    np.testing.assert_allclose(total.values[0], -force, rtol=0, atol=1e-6 * np.linalg.norm(force))


@pytest.mark.ccx
@pytest.mark.parametrize("build", ["multisolver", "conda"])
def test_calculix_ignores_characters_after_the_twentieth(build):
    """Why the limit is checked: a load of -123.456789012345 N written with 21 characters acts as -1.23 N, exit 0."""
    need_build(build)
    mesh = box_mesh((1.0, 0.1, 0.2), (2, 1, 1))
    folder = run_dir(f"review_cut_{build}")
    step = "*BOUNDARY\nNF1,1,3\n*STEP\n*STATIC\n*CLOAD\n{}\n*NODE PRINT, NSET=NF1, TOTALS=ONLY\nRF\n*END STEP\n"
    node = int(mesh.face_nodes(2)[0]) + 1
    write_deck(folder / "job.inp", mesh, _study(), None, step.format(f"{node},1,-1.2345678901234e+02"))
    path = folder / "job.inp"
    path.write_text(path.read_text().replace("-1.2345678901234e+02", "-1.23456789012345e+02"))
    run = run_ccx(folder, "job", build=build, threads=CCX_THREADS)
    (total,) = read_dat(run.outputs["dat"]).find("total force", set_name="NF1")
    assert run.ok and total.values[0, 0] == pytest.approx(1.2345678901234, rel=1e-6)


# ------------------------------------------------------------------ files
def test_a_failed_deck_leaves_the_old_one(tmp_path):
    path = tmp_path / "beam.inp"
    write_deck(path, box_mesh(), _study(), None, STEP)
    before = path.read_bytes()
    with pytest.raises(FeaError):
        write_deck(path, box_mesh(), StudySpec(name="t", type="static", materials=[]), None, STEP)
    with pytest.raises(FeaError):
        write_model(box_mesh(), StudySpec(name="t", type="static", materials=[]), None, path)
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["beam.inp"]


def test_model_cards_stand_between_the_model_and_the_first_step(tmp_path):
    path = tmp_path / "a.inp"
    cards = "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL,293.15"
    info = write_deck(path, box_mesh(), _study(), None, "*AMPLITUDE, NAME=A1\n0.,0.,1.,1.\n" + STEP, model_cards=cards)
    text = path.read_text()
    order = [text.index(k) for k in ("*SOLID SECTION", "*INITIAL CONDITIONS", "*AMPLITUDE", "*STEP")]
    assert order == sorted(order) and "NALL,293.15\n*AMPLITUDE" in text
    assert info.bytes_written == path.stat().st_size
    write_deck(path, box_mesh(), _study(), None, STEP, model_cards=["*AMPLITUDE, NAME=A1", "0.,0.,1.,1."])
    assert "0.,0.,1.,1.\n*STEP" in path.read_text()
    with pytest.raises(InputError, match="step"):
        write_deck(path, box_mesh(), _study(), None, STEP, model_cards=STEP)


@pytest.mark.ccx
@pytest.mark.parametrize("build", ["multisolver", "conda"])
def test_calculix_uses_the_model_cards(build):
    """A table given as a model card scales the load of the step to a quarter."""
    need_build(build)
    mesh = box_mesh((1.0, 0.1, 0.2), (2, 1, 1))
    folder = run_dir(f"review_model_cards_{build}")
    step = ("*BOUNDARY\nNF1,1,3\n*STEP\n*STATIC\n*DSLOAD, AMPLITUDE=QUARTER\nSF2,P,-1.0e6\n"
            "*NODE PRINT, NSET=NF1, TOTALS=ONLY\nRF\n*END STEP\n")
    write_deck(folder / "job.inp", mesh, _study(), None, step, model_cards="*AMPLITUDE, NAME=QUARTER\n0.,0.25,1.,0.25")
    run = run_ccx(folder, "job", build=build, threads=CCX_THREADS)
    (total,) = read_dat(run.outputs["dat"]).find("total force", set_name="NF1")
    assert total.values[0, 0] == pytest.approx(-0.25 * 1.0e6 * 0.02, rel=1e-6)


# ------------------------------------------------------------------ sets and materials
def test_long_body_ids_keep_the_element_set_lines_short():
    mesh = box_mesh((1.0, 1.0, 1.0), (4, 1, 1))
    mesh.tet_body[:] = 100_000 + np.arange(mesh.n_tets) % 17
    buf = io.BytesIO()
    write_model(mesh, _study(), None, buf)
    text = buf.getvalue().decode("ascii")
    assert max(map(len, text.splitlines())) <= MAX_LINE_CHARS
    assert sorted(parse_deck(text)["elsets"]["EALL"]) == list(range(1, mesh.n_tets + 1))


def test_a_partial_materials_table_does_not_leak_to_other_bodies():
    """Table {1: aluminium} with one steel assignment on bodies 1 and 2: body 2 must not become aluminium."""
    mesh = two_body_mesh()
    alloy = Material(name="alloy", youngs_modulus=70e9, poisson_ratio=0.33, density=2700.0)
    with pytest.raises(InputError) as err:
        write_model(mesh, _study(), {1: alloy}, io.BytesIO())
    assert err.value.code == "material_conflict"
    # the same values as the study names are no conflict, and a material only the table knows is the assignment's
    write_model(mesh, _study(), {1: get_material("steel")}, io.BytesIO())
    own = _study(MaterialAssignment(bodies=BodiesById(ids=[1, 2]), material="unobtainium"))
    info = write_model(mesh, own, {1: alloy}, io.BytesIO())
    assert info.materials == {"MAT1": "alloy"} and any("[2]" in n for n in info.notes)


@pytest.mark.parametrize("name", ["x\n*STEP", "x\r\n*STEP", "x\r*STEP", "x\x0b*STEP", "x\x1e*STEP", "x\x85*STEP", "x\u2028*STEP"])
def test_a_material_name_cannot_add_a_card(name):
    """Two guards. The material model refuses a control character in a name; the deck writer puts whatever name reaches it
    on one comment line, so a material built past the model's check (``model_construct``) cannot start a card either."""
    values = {"youngs_modulus": 70e9, "poisson_ratio": 0.33, "density": 2700.0}
    if any(unicodedata.category(ch) == "Cc" for ch in name):
        with pytest.raises(ValidationError, match="control character"):
            Material(name=name, **values)
    odd = Material.model_construct(name=name, **values)  # skips the model's check: the writer is on its own
    assert odd.name == name
    buf = io.BytesIO()
    info = write_model(box_mesh(), _study(MaterialAssignment.model_construct(bodies=BodiesAll(), material=odd)), {1: odd}, buf)
    text = buf.getvalue().decode("ascii")
    lines = text.splitlines()
    assert not re.search(r"(?m)^\*STEP", text) and not any(line.startswith("*STEP") for line in lines)
    assert not re.search(r"[\x00-\x09\x0b-\x1f\x7f]", text)  # nothing but line feeds among the control characters
    (label,) = [line for line in lines if line.startswith("** MAT1:")]
    assert label == ("** MAT1: x *STEP" if name.isascii() else "** MAT1: x?*STEP")  # the whole name, on the comment line
    assert lines[lines.index(label) + 1] == "*MATERIAL, NAME=MAT1" and info.materials == {"MAT1": name}
    assert text.count("*MATERIAL") == 1
