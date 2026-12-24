"""The mesh container: index arrays that cannot change silently, tags, duplicate faces, and HDF5 files that
survive a failed save and are checked when read back (review findings 5, 14, 16, 17, 18)."""

import h5py
import numpy as np
import pytest

from fea.core.errors import MeshError
from fea.core.mesh import FORMAT_VERSION, Mesh, boundary_tris
from fea.core.testing import BOX_FACES, box_mesh

ARRAYS = ("nodes", "tets", "tet_body", "tris", "tri_face", "tri_tet", "tri_local")


def parts(mesh: Mesh) -> dict:
    return {name: getattr(mesh, name).copy() for name in ARRAYS}


@pytest.fixture
def box() -> Mesh:
    return box_mesh((1.0, 1.0, 1.0), (1, 1, 1))


# ------------------------------------------------------------------ narrowing of index arrays (finding 16)
@pytest.mark.parametrize(("name", "change"), [
    ("tri_local", lambda a: a.astype(np.int64) + 256),  # 256 used to wrap to local face 0 and pass validate()
    ("tets", lambda a: a.astype(np.int64) + 2**32),  # wrapped back onto the same, valid node numbers
    ("tris", lambda a: a.astype(np.int64) + 2**32),
    ("tri_face", lambda a: a.astype(np.int64) + 2**32),
    ("tet_body", lambda a: a.astype(np.int64) - 2**32),
    ("tri_tet", lambda a: a.astype(np.uint64) + np.uint64(2**33)),
    ("tets", lambda a: a + 0.9),  # 0.9 was cut off: node 3.9 became node 3
    ("tri_face", lambda a: a + 0.5),
    ("tets", lambda a: np.where(a == a.max(), np.nan, a.astype(float))),
    ("tet_body", lambda a: a.astype(object)),
])
def test_an_index_array_that_would_change_on_conversion_is_refused(box, name, change):
    data = parts(box)
    data[name] = change(data[name])
    with pytest.raises(MeshError) as err:
        Mesh(**data)
    assert err.value.code == "bad_index_array" and name in err.value.message


def test_whole_numbers_of_any_width_are_still_accepted(box):
    data = parts(box)
    wide = Mesh(**{**data, "tets": data["tets"].astype(np.int64), "tri_local": data["tri_local"].astype(np.float64),
                   "tri_face": data["tri_face"].astype(np.uint8), "tet_body": data["tet_body"].tolist(),
                   "tris": data["tris"].astype(np.uint64), "tri_tet": data["tri_tet"].astype(np.int16)})
    wide.validate()
    for name in ARRAYS:
        assert np.array_equal(getattr(wide, name), getattr(box, name)) and getattr(wide, name).dtype == getattr(box, name).dtype
    empty = Mesh(nodes=np.zeros((0, 3)), tets=np.zeros((0, 10)), tet_body=[], tris=np.zeros((0, 6)), tri_face=[], tri_tet=[], tri_local=[])
    empty.validate()
    assert empty.n_tets == 0 and empty.tri_local.dtype == np.int8


def test_face_and_body_queries_do_not_round_their_ids(box):
    assert box.face_tris(np.int64(BOX_FACES["x1"])).size == 2
    with pytest.raises(MeshError):
        box.face_tris([1.9])  # was read as face 1
    with pytest.raises(MeshError):
        box.body_tets([2**32 + 1])  # wrapped to body 1


# ------------------------------------------------------------------------------- tags (finding 17)
def test_tag_arrays_must_be_one_dimensional(box):
    one = parts(box)
    one["tris"], one["tri_tet"], one["tri_local"] = one["tris"][:1], one["tri_tet"][:1], one["tri_local"][:1]
    one["tri_face"] = np.array([[1, 2]])  # length 1 along the first axis, so the old length check passed
    with pytest.raises(MeshError, match="tag arrays"):
        Mesh(**one).validate()
    for name in ("tet_body", "tri_tet", "tri_local"):
        bad = parts(box)
        bad[name] = bad[name][:, None]
        with pytest.raises(MeshError):
            Mesh(**bad).validate()


@pytest.mark.parametrize(("name", "value"), [("tri_face", 0), ("tri_face", -3), ("tet_body", 0), ("tet_body", -1)])
def test_face_and_body_ids_are_one_based(box, name, value):
    bad = parts(box)
    bad[name][0] = value
    with pytest.raises(MeshError) as err:
        Mesh(**bad).validate()
    assert err.value.code == "bad_tag"


# ------------------------------------------------------------------- duplicate surface rows (finding 18)
def test_a_face_listed_twice_is_refused(box):
    area = box.tri_areas_normals(box.face_tris(int(box.tri_face[0])))[0].sum()
    assert area == pytest.approx(1.0)
    dup = parts(box)
    for name in ("tris", "tri_face", "tri_tet", "tri_local"):
        dup[name] = np.concatenate([dup[name], dup[name][:1]])
    twice = Mesh(**dup)
    assert twice.tri_areas_normals(twice.face_tris(int(box.tri_face[0])))[0].sum() == pytest.approx(1.5)  # counted twice
    with pytest.raises(MeshError) as err:
        twice.validate()
    assert err.value.code == "duplicate_faces"


def test_an_interface_triangle_seen_from_both_sides_is_two_different_faces():
    # two tetrahedra back to back: the shared triangle, listed once from each parent, is not a duplicate
    c = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    nodes, edge = [*c], {}

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in edge:
            nodes.append((c[a] + c[b]) / 2)
            edge[key] = len(nodes) - 1
        return edge[key]

    def tet(i, j, k, m):
        return [i, j, k, m, mid(i, j), mid(j, k), mid(i, k), mid(i, m), mid(j, m), mid(k, m)]

    tets = np.array([tet(0, 1, 2, 3), tet(0, 2, 1, 4)])
    outer, parent, local = boundary_tris(tets)
    shared = [(0, 0), (1, 0)]  # local face S1 of each tetrahedron is the triangle 0-1-2
    from fea.core.mesh import TET_FACES

    tris = np.vstack([outer, [tets[t, TET_FACES[k]] for t, k in shared]])
    mesh = Mesh(np.array(nodes), tets, [1, 2], tris, [*([1] * len(outer)), 2, 2],
                [*parent, *(t for t, _ in shared)], [*local, *(k for _, k in shared)])
    mesh.validate()


# ------------------------------------------------------------------------------ saving (finding 5)
def test_a_failed_save_leaves_the_existing_file_alone(box, tmp_path):
    path = box.save(tmp_path / "mesh.h5")
    before = path.read_bytes()
    bad = Mesh(**parts(box), meta={"count": np.int64(10)})  # not JSON-safe: json.dumps raises
    with pytest.raises(TypeError):
        bad.save(path)
    assert path.read_bytes() == before  # the old code had already truncated the file here
    assert Mesh.load(path).content_hash() == box.content_hash()
    assert [p.name for p in tmp_path.iterdir()] == ["mesh.h5"]  # no temporary file left behind


def test_a_save_that_fails_while_writing_leaves_the_existing_file_alone(box, tmp_path, monkeypatch):
    path = box.save(tmp_path / "mesh.h5")
    before = path.read_bytes()
    real = h5py.File.create_dataset
    calls = []

    def failing(self, name, *args, **kw):
        calls.append(name)
        if len(calls) == 4:
            raise OSError("disk full")
        return real(self, name, *args, **kw)

    monkeypatch.setattr(h5py.Group, "create_dataset", failing)
    with pytest.raises(OSError, match="disk full"):
        box.save(path)
    monkeypatch.undo()
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["mesh.h5"]


def test_save_overwrites_and_round_trips(box, tmp_path):
    path = box.save(tmp_path / "sub" / "mesh.h5")
    other = box_mesh((2.0, 1.0, 0.5), (2, 1, 1))
    other.meta["note"] = "second"
    assert other.save(path) == path
    again = Mesh.load(path)
    for name in ARRAYS:
        assert np.array_equal(getattr(again, name), getattr(other, name)) and getattr(again, name).dtype == getattr(other, name).dtype
    assert again.meta == other.meta and again.content_hash() == other.content_hash()
    again.validate()


# ------------------------------------------------------------------------------ loading (finding 14)
def test_a_file_from_a_newer_format_is_refused(box, tmp_path):
    path = box.save(tmp_path / "mesh.h5")
    with h5py.File(path, "r+") as f:
        f.attrs["format_version"] = FORMAT_VERSION + 1
    with pytest.raises(MeshError) as err:
        Mesh.load(path)
    assert err.value.code == "mesh_format_newer"


@pytest.mark.parametrize(("name", "index", "value"), [
    ("tets", (0, 0), -1),  # a negative node number picks the last node in NumPy
    ("tri_face", (0,), 99), ("tet_body", (0,), 7), ("tris", (0, 3), 0), ("nodes", (0, 0), 0.123),
])
def test_a_file_changed_after_it_was_written_is_refused(box, tmp_path, name, index, value):
    path = box.save(tmp_path / "mesh.h5")
    with h5py.File(path, "r+") as f:
        f[name][index] = value
    with pytest.raises(MeshError) as err:
        Mesh.load(path)
    assert err.value.code == "mesh_file_damaged"


@pytest.mark.parametrize(("name", "modulus"), [("tri_tet", None), ("tri_local", 4)])
def test_a_changed_parent_record_is_refused_although_the_hash_does_not_cover_it(box, tmp_path, name, modulus):
    """``content_hash`` leaves ``tri_tet`` and ``tri_local`` out; they are checked against the arrays it does cover."""
    path = box.save(tmp_path / "mesh.h5")
    with h5py.File(path, "r+") as f:
        f[name][0] = (int(f[name][0]) + 1) % (modulus or box.n_tets)  # another valid tetrahedron or local face
        stored_hash = f.attrs["content_hash"]
    assert stored_hash == box.content_hash()  # the recorded hash still matches the file
    with pytest.raises(MeshError) as err:
        Mesh.load(path)
    assert err.value.code == "mesh_file_damaged"


def test_a_file_without_a_recorded_hash_still_loads(box, tmp_path):
    path = box.save(tmp_path / "mesh.h5")
    with h5py.File(path, "r+") as f:
        del f.attrs["content_hash"]
    assert Mesh.load(path).content_hash() == box.content_hash()


def test_files_that_are_not_meshes(box, tmp_path):
    missing = box.save(tmp_path / "missing.h5")
    with h5py.File(missing, "r+") as f:
        del f["tri_local"]
    with pytest.raises(MeshError) as err:
        Mesh.load(missing)
    assert err.value.code == "mesh_file_damaged" and "tri_local" in err.value.message
    junk = tmp_path / "junk.h5"
    junk.write_bytes(b"not an HDF5 file")
    with pytest.raises(MeshError) as err:
        Mesh.load(junk)
    assert err.value.code == "mesh_file_damaged"
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f.attrs["format"] = "something-else"
    with pytest.raises(MeshError, match="not an fea mesh file"):
        Mesh.load(tmp_path / "other.h5")
    with pytest.raises(FileNotFoundError):
        Mesh.load(tmp_path / "nope.h5")


def test_a_file_with_damaged_bytes_is_a_mesh_error(tmp_path):
    """Bytes changed on disk (a bad sector, a copy cut short) give the mesh error, never a raw HDF5 or JSON one."""
    mesh = box_mesh(divisions=(6, 6, 6))
    good = mesh.save(tmp_path / "good.h5").read_bytes()
    assert Mesh.load(tmp_path / "good.h5").content_hash() == mesh.content_hash()
    outcomes = set()
    for k, at in enumerate(range(len(good) // 8, len(good), len(good) // 8)):
        hurt = bytearray(good)
        hurt[at:at + 64] = bytes(64)
        path = tmp_path / f"hurt{k}.h5"
        path.write_bytes(hurt)
        try:
            again = Mesh.load(path)
        except MeshError as exc:
            outcomes.add(exc.code)
        else:  # the zeros fell on bytes no array uses
            assert again.content_hash() == mesh.content_hash()
            again.validate()
    assert "mesh_file_damaged" in outcomes and outcomes <= {"mesh_file_damaged", "bad_index_array"}
    cut = tmp_path / "cut.h5"
    cut.write_bytes(good[: len(good) // 2])
    with pytest.raises(MeshError) as err:
        Mesh.load(cut)
    assert err.value.code == "mesh_file_damaged"
    bad_meta = mesh.save(tmp_path / "meta.h5")
    with h5py.File(bad_meta, "r+") as f:
        f.attrs["meta_json"] = "{not json"
    with pytest.raises(MeshError) as err:
        Mesh.load(bad_meta)
    assert err.value.code == "mesh_file_damaged"


def test_validate_says_what_it_does_not_check():
    """A curved element can fold while its corners stay right-handed: that check belongs to the mesh quality gate."""
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    mids = np.array([(corners[a] + corners[b]) / 2 for a, b in [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]])
    mids[0] = (0.1, 0.0, 0.0)  # the mapping folds at corner 0 (det J = -0.6 there)
    tets = np.arange(10)[None, :]
    tris, tri_tet, tri_local = boundary_tris(tets)
    Mesh(np.vstack([corners, mids]), tets, [1], tris, [1, 1, 1, 1], tri_tet, tri_local).validate()
    assert "quality" in Mesh.validate.__doc__
