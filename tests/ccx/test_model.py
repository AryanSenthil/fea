"""The CalculiX model writer without running CalculiX: number formatting, sets, surfaces, materials."""

from __future__ import annotations

import io

import numpy as np
import pytest
from test_model_helpers import parse_deck, two_body_mesh

from fea.ccx import names
from fea.ccx.model import (
    MAX_LINE_CHARS,
    REAL_FIELD_CHARS,
    format_ints,
    format_reals,
    real_text,
    write_deck,
    write_model,
)
from fea.core.errors import InputError
from fea.core.geometry import BodiesById, BodiesByName
from fea.core.materials import Material, get_material
from fea.core.study import MaterialAssignment, NonlinearOptions, StudySpec
from fea.core.testing import BOX_FACES, box_mesh

#: Relative rounding of a 14-significant-digit real (half a unit in the 14th digit).
REAL_RTOL = 5.0001e-14


def _study(*assignments, type="static", **kw) -> StudySpec:
    return StudySpec(name="t", type=type, materials=list(assignments), **kw)


def _deck(mesh, study, materials=None) -> tuple[str, object]:
    buf = io.BytesIO()
    info = write_model(mesh, study, materials, buf)
    return buf.getvalue().decode("ascii"), info


# ------------------------------------------------------------------------------------------ numbers
def test_reals_fit_the_field_and_round_trip():
    rng = np.random.default_rng(7)
    x = rng.standard_normal(200_000) * 10.0 ** rng.integers(-40, 40, 200_000)
    edge = [0.0, -0.0, 1.0, -1.0, 10.0, 1000.0, 1e-5, 0.1, -0.3, 1 / 3, 9.999999999999996, 99999.99999999999,
            9.99999999999999e98, 1e-99, -2.5e-12, 123456789.123456789]
    x = np.concatenate([x, edge])
    chars = format_reals(x)
    assert chars.shape == (len(x), REAL_FIELD_CHARS)
    text = [row.tobytes().decode("ascii") for row in chars]
    assert max(len(t.strip()) for t in text) <= REAL_FIELD_CHARS
    back = np.array([float(t) for t in text])
    rel = np.abs(back - x) / np.maximum(np.abs(x), 1e-300)
    assert rel[x != 0].max() <= REAL_RTOL
    assert np.all(back[x == 0] == 0.0)
    assert text[len(x) - len(edge) + 2].strip() == "1.0000000000000e+00"


def test_reals_reject_what_cannot_be_written():
    with pytest.raises(InputError):
        format_reals(np.array([1.0, np.nan]))
    with pytest.raises(InputError):
        format_reals(np.array([1e100]))
    assert float(format_reals(np.array([3e-120])).tobytes()) == 0.0  # below 1e-99 -> zero


def test_real_text_is_exact_when_short():
    assert real_text(210e9) == "210000000000.0"
    assert real_text(0.3) == "0.3"
    assert float(real_text(1 / 3)) == 1 / 3
    long = real_text(-1.2345678901234567e-45)
    assert len(long) <= REAL_FIELD_CHARS and abs(float(long) / -1.2345678901234567e-45 - 1) <= REAL_RTOL


def test_ints_right_aligned():
    got = format_ints(np.array([0, 7, 42, 999, 1000, 1234567]), 7)
    assert [r.tobytes().decode() for r in got] == ["      0", "      7", "     42", "    999", "   1000", "1234567"]
    with pytest.raises(InputError):
        format_ints(np.array([12345678]), 7)
    with pytest.raises(InputError):
        format_ints(np.array([1]), 11)


# ------------------------------------------------------------------------------- mesh, sets, surfaces
def test_model_round_trip_nodes_elements_sets_surfaces():
    mesh = box_mesh((1.0, 0.1, 0.2), (5, 2, 3))
    text, info = _deck(mesh, _study(MaterialAssignment(material="steel")))
    deck = parse_deck(text)
    assert not deck["long_lines"] and not deck["long_reals"]
    assert max(len(line) for line in text.splitlines()) <= MAX_LINE_CHARS
    assert deck["set_line_entries"] <= 16

    ids = np.array(sorted(deck["nodes"]))
    np.testing.assert_array_equal(ids, np.arange(1, mesh.n_nodes + 1))
    xyz = np.array([deck["nodes"][i] for i in ids])
    np.testing.assert_allclose(xyz, mesh.nodes, rtol=REAL_RTOL, atol=0)
    eids = np.array(sorted(deck["elements"]))
    np.testing.assert_array_equal(eids, np.arange(1, mesh.n_tets + 1))
    conn = np.array([deck["elements"][i] for i in eids])
    np.testing.assert_array_equal(conn, mesh.tets + 1)  # C3D10 order is the mesh order
    assert set(deck["element_type"].values()) == {"C3D10"}

    assert sorted(deck["nsets"][names.ALL_NODES]) == list(range(1, mesh.n_nodes + 1))
    assert sorted(deck["elsets"][names.ALL_ELEMENTS]) == list(range(1, mesh.n_tets + 1))
    assert sorted(deck["elsets"][names.body_element_set(1)]) == list(range(1, mesh.n_tets + 1))
    for fid in BOX_FACES.values():
        got = np.array(sorted(deck["nsets"][names.face_node_set(fid)]))
        np.testing.assert_array_equal(got, mesh.face_nodes(fid) + 1)
        tri = mesh.face_tris(fid)
        surf = deck["surfaces"][names.face_surface(fid)]
        assert len(surf) == len(tri) == info.surfaces[names.face_surface(fid)]  # one entry per triangle
        expect = sorted(zip((mesh.tri_tet[tri] + 1).tolist(), [f"S{k + 1}" for k in mesh.tri_local[tri]], strict=True))
        assert sorted(surf) == expect

    assert info.n_nodes == mesh.n_nodes and info.n_elements == mesh.n_tets
    assert info.face_ids == [1, 2, 3, 4, 5, 6] and info.body_ids == [1]
    assert info.node_sets == ["NALL"] + [f"NF{i}" for i in range(1, 7)]
    assert info.element_sets == ["EB1", "EALL"]
    assert info.bytes_written == len(text)


def test_surface_labels_follow_the_manual_corner_sets():
    """CalculiX tet faces (manual 7.128): S1 = 1-2-3, S2 = 1-4-2, S3 = 2-4-3, S4 = 3-4-1 (1-based corners)."""
    manual = {"S1": {0, 1, 2}, "S2": {0, 3, 1}, "S3": {1, 3, 2}, "S4": {2, 3, 0}}
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    text, _ = _deck(mesh, _study(MaterialAssignment(material="steel")))
    deck = parse_deck(text)
    for fid in BOX_FACES.values():
        face_nodes = set(mesh.face_nodes(fid).tolist())
        for elem, label in deck["surfaces"][names.face_surface(fid)]:
            corners = {int(mesh.tets[elem - 1, c]) for c in manual[label]}
            assert corners <= face_nodes


def test_text_and_binary_streams_give_the_same_bytes():
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 1, 1))
    study = _study(MaterialAssignment(material="steel"))
    text_buf = io.StringIO()
    write_model(mesh, study, None, text_buf)
    raw, _ = _deck(mesh, study)
    assert text_buf.getvalue() == raw


def test_large_ids_keep_lines_short():
    """Eight-digit ids: fewer entries per set line so a line stays within 132 characters."""
    from fea.ccx.model import _id_table, _Sink, _write_id_lines

    buf = io.BytesIO()
    table = _id_table(12_345_678)
    _write_id_lines(_Sink(buf), np.arange(12_345_000, 12_345_679), table)
    lines = buf.getvalue().decode().splitlines()
    assert max(len(line) for line in lines) <= MAX_LINE_CHARS
    assert max(len(line.split(",")) for line in lines) == 14
    values = [int(v) for line in lines for v in line.split(",")]
    assert values == list(range(12_345_000, 12_345_679))


# -------------------------------------------------------------------------------------------- materials
def test_library_material_blocks_and_section():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    text, info = _deck(mesh, _study(MaterialAssignment(material="steel")))
    mat = parse_deck(text)["materials"]["MAT1"]
    steel = get_material("steel")
    assert mat["*ELASTIC"]["rows"] == [[steel.youngs_modulus, steel.poisson_ratio]]
    assert mat["*DENSITY"]["rows"] == [[steel.density]]
    assert mat["*EXPANSION"]["rows"] == [[steel.thermal_expansion]]
    assert float(mat["*EXPANSION"]["params"]["ZERO"]) == steel.reference_temperature
    assert mat["*CONDUCTIVITY"]["rows"] == [[steel.conductivity]]
    assert mat["*SPECIFICHEAT"]["rows"] == [[steel.specific_heat]]
    assert "*PLASTIC" not in mat  # static study: no plasticity
    assert parse_deck(text)["sections"] == [("EB1", "MAT1")]
    assert info.materials == {"MAT1": "steel"} and info.body_material == {1: "MAT1"} and not info.notes


def test_optional_material_data_is_left_out():
    bare = Material(name="bare", youngs_modulus=1e9, poisson_ratio=0.2, density=1000.0)
    text, _ = _deck(box_mesh(), _study(MaterialAssignment(material=bare)), {1: bare})
    mat = parse_deck(text)["materials"]["MAT1"]
    assert set(mat) == {"*ELASTIC", "*DENSITY"}


def test_plasticity_only_for_nonlinear_studies():
    curve = Material(name="hard", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, yield_strength=250e6,
                     plastic_curve=[(250e6, 0.0), (300e6, 0.02), (400e6, 0.2)])
    mesh = box_mesh()
    text, info = _deck(mesh, _study(MaterialAssignment(material=curve), type="nonlinear_static"))
    rows = parse_deck(text)["materials"]["MAT1"]["*PLASTIC"]["rows"]
    assert rows == [[250e6, 0.0], [300e6, 0.02], [400e6, 0.2]]
    assert info.plastic == {"MAT1": "curve"}

    text, info = _deck(mesh, _study(MaterialAssignment(material="steel"), type="nonlinear_static"))
    assert parse_deck(text)["materials"]["MAT1"]["*PLASTIC"]["rows"] == [[250e6, 0.0]]
    assert info.plastic == {"MAT1": "perfectly_plastic"}
    assert any("perfectly plastic" in n and "assumption" in n for n in info.notes)

    off = _study(MaterialAssignment(material="steel"), type="nonlinear_static",
                 nonlinear=NonlinearOptions(plasticity=False))
    text, info = _deck(mesh, off)
    assert "*PLASTIC" not in parse_deck(text)["materials"]["MAT1"] and not info.plastic

    elastic = Material(name="glass", youngs_modulus=70e9, poisson_ratio=0.22, density=2500.0)
    _, info = _deck(mesh, _study(MaterialAssignment(material=elastic), type="quasi_static",
                                 transient={"duration": 1.0}), {1: elastic})
    assert any("stays elastic" in n for n in info.notes)


# ------------------------------------------------------------------------------------- bodies
def test_two_bodies_get_two_sections():
    mesh = two_body_mesh()
    a = Material(name="a", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0)
    b = Material(name="b", youngs_modulus=100e9, poisson_ratio=0.15, density=2700.0)
    study = _study(MaterialAssignment(bodies=BodiesById(ids=[1]), material=a),
                   MaterialAssignment(bodies=BodiesById(ids=[2]), material=b))
    text, info = _deck(mesh, study, {1: a, 2: b})
    deck = parse_deck(text)
    assert deck["sections"] == [("EB1", "MAT1"), ("EB2", "MAT2")]
    assert info.body_material == {1: "MAT1", 2: "MAT2"} and info.materials == {"MAT1": "a", "MAT2": "b"}
    for body in (1, 2):
        got = sorted(deck["elsets"][names.body_element_set(body)])
        assert got == (mesh.body_tets(body) + 1).tolist()
    assert sorted(deck["elsets"]["EALL"]) == list(range(1, mesh.n_tets + 1))
    assert deck["materials"]["MAT2"]["*ELASTIC"]["rows"] == [[100e9, 0.15]]


def test_interleaved_bodies_keep_element_numbers():
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 1))
    mesh.tet_body[1::2] = 2
    study = _study(MaterialAssignment(material="steel"))  # "all bodies"
    text, info = _deck(mesh, study)
    deck = parse_deck(text)
    conn = np.array([deck["elements"][i] for i in range(1, mesh.n_tets + 1)])
    np.testing.assert_array_equal(conn, mesh.tets + 1)
    assert sorted(deck["elsets"]["EB2"]) == list(range(2, mesh.n_tets + 1, 2))
    assert info.body_material == {1: "MAT1", 2: "MAT1"}


def test_later_assignment_wins_and_is_noted():
    mesh = two_body_mesh()
    study = _study(MaterialAssignment(material="steel"), MaterialAssignment(bodies=BodiesById(ids=[2]), material="copper"))
    text, info = _deck(mesh, study)
    assert info.body_material == {1: "MAT1", 2: "MAT2"}
    assert any("replaces" in n for n in info.notes)


def test_material_errors():
    mesh = two_body_mesh()
    with pytest.raises(InputError, match="no material"):
        _deck(mesh, _study(MaterialAssignment(bodies=BodiesById(ids=[1]), material="steel")))
    with pytest.raises(InputError) as err:
        _deck(mesh, _study(MaterialAssignment(bodies=BodiesByName(names=["x"]), material="steel")))
    assert err.value.code == "study_not_resolved"
    with pytest.raises(InputError) as err:
        _deck(mesh, _study(MaterialAssignment(material="steel")), {1: get_material("steel"), 2: get_material("copper")})
    assert err.value.code == "material_conflict"
    with pytest.raises(InputError):
        _deck(mesh, _study(MaterialAssignment(material="unobtainium")))


def test_materials_table_wins_over_the_study_name():
    mesh = box_mesh()
    custom = get_material("steel").model_copy(update={"youngs_modulus": 199e9})
    text, info = _deck(mesh, _study(MaterialAssignment(material="steel")), {1: custom})
    assert parse_deck(text)["materials"]["MAT1"]["*ELASTIC"]["rows"][0][0] == 199e9
    assert any("table was used" in n for n in info.notes)


# -------------------------------------------------------------------------------------------- deck
def test_write_deck_appends_steps():
    from fea.core.config import settings

    folder = settings().root / "scratch" / "ccx_model" / "unit"
    path = folder / "deck.inp"
    step = "*STEP\n*STATIC\n*END STEP"
    info = write_deck(path, box_mesh(), _study(MaterialAssignment(material="steel")), None, step)
    text = path.read_text()
    assert text.endswith("*STEP\n*STATIC\n*END STEP\n")
    assert info.path == str(path) and info.bytes_written == len(text.encode())
    with pytest.raises(InputError):
        write_deck(folder / "deck.txt", box_mesh(), _study(MaterialAssignment(material="steel")), None, step)
    with pytest.raises(InputError):
        write_deck(path, box_mesh(), _study(MaterialAssignment(material="steel")), None, "** 25 °C")
    info = write_deck(path, box_mesh(), _study(MaterialAssignment(material="steel")), None, ["*STEP", "*END STEP"])
    assert path.read_text().endswith("*STEP\n*END STEP\n")


#: Suggested ceiling for writing a model of about a million nodes (measured about 2 s on the 3990X).
WRITE_SECONDS_PER_MILLION_NODES = 10.0


@pytest.mark.slow
def test_write_speed_about_a_million_nodes():
    import time

    from fea.core.config import settings

    mesh = box_mesh((1.0, 1.0, 1.0), (50, 50, 50))  # 1,030,301 nodes, 750,000 C3D10
    path = settings().root / "scratch" / "ccx_model" / "unit" / "million.inp"
    t0 = time.perf_counter()
    info = write_model(mesh, _study(MaterialAssignment(material="steel")), None, path)
    seconds = time.perf_counter() - t0
    size = path.stat().st_size
    path.unlink()
    assert info.n_nodes == 1_030_301 and info.bytes_written == size
    assert seconds <= WRITE_SECONDS_PER_MILLION_NODES * mesh.n_nodes / 1e6, f"{seconds:.2f} s for {size / 1e6:.0f} MB"
