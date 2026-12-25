"""The .frd reader on hand-made files: fixed-width traps, missing nodes, truncation, binary, speed."""

from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pytest

from fea.ccx.frd import _decode_e12, parse_frd_bytes, read_frd, summarise, to_result_steps
from fea.core.errors import SolverError
from fea.core.mesh import Mesh
from fea.core.testing import box_mesh

HEAD = b"    1C\n    1UVERSION           Version 2.24\n"


def node_block(ids, xyz, fmt: int = 1) -> bytes:
    w = 10 if fmt == 1 else 5
    lines = [b"    2C" + b" " * 18 + b"%12d" % len(ids) + b" " * 37 + b"%d" % fmt]
    lines += [b" -1" + b"%*d" % (w, i) + b"".join(b"%12.5E" % v for v in x) for i, x in zip(ids, xyz, strict=True)]
    lines.append(b" -3")
    return b"\n".join(lines) + b"\n"


def result_block(name: bytes, comps: list[bytes], ids, vals, *, step=1, inc=1, value=1.0, ictype=0, fmt=1,
                 ctype=2, extra_all=True, lines=None) -> bytes:
    w = 10 if fmt == 1 else 5
    out = [b"    1PSTEP%25d%12d%12d" % (1, inc, step),
           b"  100CL  101%12.5E%12d%20s%2d%5d%10s%2d" % (value, len(ids), b"", ictype, 1, b"", fmt),
           b" -4  %-8s%5d%5d" % (name, len(comps) + (1 if extra_all else 0), 1)]
    tensor = [(1, 1), (2, 2), (3, 3), (1, 2), (2, 3), (3, 1)]
    for k, c in enumerate(comps):
        i1, i2 = tensor[k] if ctype == 4 else (k + 1, 0)
        out.append(b" -5  %-8s%5d%5d%5d%5d" % (c, 1, ctype, i1, i2))
    if extra_all:
        out.append(b" -5  ALL         1    2    0    0    1ALL")
    if lines is not None:
        out += lines
    else:
        for i, row in zip(ids, vals, strict=True):
            row = list(row)
            out.append(b" -1" + b"%*d" % (w, i) + b"".join(b"%12.5E" % v for v in row[:6]))
            for j in range(6, len(row), 6):
                out.append(b" -2" + b" " * w + b"".join(b"%12.5E" % v for v in row[j:j + 6]))
    out.append(b" -3")
    return b"\n".join(out) + b"\n"


def small_file(**kw) -> tuple[bytes, np.ndarray, np.ndarray]:
    ids = np.array([1, 2, 3, 4])
    xyz = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    u = np.array([[1e-3, -2e-3, 3.5e-4], [0.0, 1.25e-5, -7e-8], [4.0, 5.0, -6.0], [1e5, -1e-5, 2e-1]])
    return HEAD + node_block(ids, xyz) + result_block(b"DISP", [b"D1", b"D2", b"D3"], ids, u, **kw) + b" 9999\n", xyz, u


# ------------------------------------------------------------------------------------------- number decoding
def test_decode_e12_matches_strtod_bit_for_bit():
    rng = np.random.default_rng(7)
    vals = np.concatenate([
        rng.standard_normal(20000) * 10.0 ** rng.integers(-40, 40, 20000),
        [0.0, -0.0, 1.0, -1.0, 9.99999e22, 1e-17, 123456.0, 5e-324, 1.7e308],
    ])
    text = np.array([b"%12.5E" % v for v in vals], dtype="S12")
    expect = text.astype(np.float64)
    got = _decode_e12(text.view(np.uint8).reshape(-1, 12))
    assert np.array_equal(got.view(np.uint64), expect.view(np.uint64))


def test_glued_fields_are_split_by_column():
    line = b" -1         1 1.00000E+00-2.50000E-03-3.00000E+05"
    data = HEAD + node_block([1], [[0.0, 0.0, 0.0]]) + result_block(
        b"DISP", [b"D1", b"D2", b"D3"], [1], None, lines=[line]) + b" 9999\n"
    frd = parse_frd_bytes(data)
    assert frd.blocks[0].values.tolist() == [[1.0, -2.5e-3, -3.0e5]]


def test_overflowing_field_falls_back_to_tokenizer():
    # C printf writes a 3-digit exponent with 13 characters and pushes the next fields right
    lines = [b" -1         1 1.00000E+00 2.00000E+00 3.00000E+00",
             b" -1         2-1.00000E-100 2.00000E+00-3.00000E+00",
             b" -1         3 4.00000E+00 5.00000E+00 6.00000E+00"]
    data = HEAD + node_block([1, 2, 3], np.zeros((3, 3))) + result_block(
        b"DISP", [b"D1", b"D2", b"D3"], [1, 2, 3], None, lines=lines) + b" 9999\n"
    b = parse_frd_bytes(data).blocks[0]
    assert b.node_ids.tolist() == [1, 2, 3]
    assert b.values.tolist() == [[1.0, 2.0, 3.0], [-1e-100, 2.0, -3.0], [4.0, 5.0, 6.0]]


def test_nan_and_msvc_nan_become_nan():
    lines = [b" -1         1         nan 1.#QNAN0E+00 2.00000E+00", b" -1         2-1.#IND00E+00        -inf 1.00000E+00"]
    data = HEAD + node_block([1, 2], np.zeros((2, 3))) + result_block(
        b"DISP", [b"D1", b"D2", b"D3"], [1, 2], None, lines=lines) + b" 9999\n"
    v = parse_frd_bytes(data).blocks[0].values
    assert np.isnan(v[0, :2]).all() and v[0, 2] == 2.0
    assert np.isnan(v[1, 0]) and v[1, 1] == -np.inf and v[1, 2] == 1.0
    assert summarise(parse_frd_bytes(data))["blocks"][0]["n_nonfinite"] == 4


# ------------------------------------------------------------------------------------------- layouts
@pytest.mark.parametrize("fmt", [0, 1])
def test_short_and_long_format(fmt):
    ids = np.array([3, 70000 if fmt == 1 else 9999, 12])
    xyz = np.arange(9.0).reshape(3, 3) * 0.5
    vals = np.array([[1.5, -2.25, 3e-12], [4e7, 5.0, 6.0], [-7.0, 8.0, 9.0]])
    data = HEAD + node_block(ids, xyz, fmt) + result_block(b"DISP", [b"D1", b"D2", b"D3"], ids, vals, fmt=fmt) + b" 9999\n"
    frd = parse_frd_bytes(data)
    assert frd.node_ids.tolist() == ids.tolist()
    assert np.array_equal(frd.coords, xyz)
    assert np.array_equal(frd.blocks[0].values, vals)


def test_continuation_lines_for_more_than_six_components():
    ids = np.array([1, 2, 3])
    vals = np.arange(24.0).reshape(3, 8) - 5.5
    comps = [b"C%d" % k for k in range(8)]
    data = HEAD + node_block(ids, np.zeros((3, 3))) + result_block(b"MANY", comps, ids, vals, ctype=1,
                                                                    extra_all=False) + b" 9999\n"
    b = parse_frd_bytes(data).blocks[0]
    assert b.components == tuple(c.decode() for c in comps)
    assert np.array_equal(b.values, vals)


def test_crlf_line_ends_read_the_same():
    data, _, u = small_file()
    a = parse_frd_bytes(data)
    b = parse_frd_bytes(data.replace(b"\n", b"\r\n"))
    assert np.array_equal(a.blocks[0].values, b.blocks[0].values) and np.array_equal(b.blocks[0].values, u)


def test_header_fields():
    data, _, _ = small_file(step=2, inc=3, value=0.75, ictype=1)
    b = parse_frd_bytes(data).blocks[0]
    assert (b.name, b.step, b.increment, b.value, b.ictype) == ("DISP", 2, 3, 0.75, 1)
    assert b.components == ("D1", "D2", "D3") and b.entity_types == (2, 2, 2)


# ------------------------------------------------------------------------------------------- missing nodes
def test_missing_nodes_and_noncontiguous_ids():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))  # 27 nodes
    keep = np.array([0, 4, 9, 26])  # mesh indices written in the node block
    ids = keep + 1
    u = np.arange(12.0).reshape(4, 3) / 1000.0  # exact through the E12.5 round trip
    sub = np.array([1, 3])  # the DISP and FORC blocks hold only two of them
    data = (HEAD + node_block(ids, mesh.nodes[keep])
            + result_block(b"DISP", [b"D1", b"D2", b"D3"], ids[sub], u[sub])
            + result_block(b"FORC", [b"F1", b"F2", b"F3"], ids[sub], u[sub]) + b" 9999\n")
    frd = parse_frd_bytes(data)
    disp = frd.blocks[0]
    assert disp.node_ids.tolist() == [5, 27]
    al = frd.aligned(disp)
    assert np.isnan(al[[0, 2]]).all() and np.array_equal(al[[1, 3]], u[sub])
    (step,) = to_result_steps(frd, mesh, kind="static")
    d, rf = step.node_fields["displacement"], step.node_fields["reaction_force"]
    assert d.shape == (27, 3) and rf.shape == (27, 3)
    assert np.array_equal(d[keep[sub]], u[sub]) and np.isnan(np.delete(d, keep[sub], axis=0)).all()
    assert np.array_equal(rf[keep[sub]], u[sub]) and (np.delete(rf, keep[sub], axis=0) == 0).all()


def test_coordinates_that_do_not_match_the_mesh_raise():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    ids = np.arange(1, mesh.n_nodes + 1)
    xyz = mesh.nodes.copy()
    xyz[5] += [0.0, 1e-3, 0.0]
    data = HEAD + node_block(ids, xyz) + result_block(b"DISP", [b"D1", b"D2", b"D3"], ids, xyz) + b" 9999\n"
    with pytest.raises(SolverError) as err:
        to_result_steps(parse_frd_bytes(data), mesh)
    assert err.value.code == "frd_mesh_mismatch" and err.value.details["node"] == 6


# ------------------------------------------------------------------------------------------- truncation
def test_truncated_file_raises_clean_error():
    data, _, _ = small_file()
    cut = data[: data.index(b" -1         3", data.index(b"DISP")) + 20]  # inside the DISP block
    with pytest.raises(SolverError) as err:
        parse_frd_bytes(cut)
    assert err.value.code == "frd_truncated"
    partial = parse_frd_bytes(cut, strict=False)
    assert not partial.complete and partial.blocks == [] and partial.node_ids.size == 4


def test_missing_end_record_raises_unless_lenient():
    data, _, u = small_file()
    body = data.replace(b" 9999\n", b"")
    with pytest.raises(SolverError) as err:
        parse_frd_bytes(body)
    assert err.value.code == "frd_incomplete"
    frd = parse_frd_bytes(body, strict=False)
    assert not frd.complete and np.array_equal(frd.blocks[0].values, u)


def test_missing_and_empty_files(tmp_path):
    with pytest.raises(SolverError) as err:
        read_frd(tmp_path / "nope.frd")
    assert err.value.code == "frd_missing"
    (tmp_path / "empty.frd").write_bytes(b"")
    with pytest.raises(SolverError) as err:
        read_frd(tmp_path / "empty.frd")
    assert err.value.code == "frd_empty"


# ------------------------------------------------------------------------------------------- binary
def binary_file(ids, xyz, vals, *, coord_fmt: int, val_fmt: int, cut: int = 0) -> bytes:
    n = len(ids)
    ct = np.float64 if coord_fmt == 3 else np.float32
    vt = np.float64 if val_fmt == 3 else np.float32
    nodes = np.zeros(n, [("i", "<i4"), ("x", ct, (3,))])
    nodes["i"], nodes["x"] = ids, xyz
    res = np.zeros(n, [("i", "<i4"), ("v", vt, (3,))])
    res["i"], res["v"] = ids, vals
    elem = np.array([[1, 3, 0, 1, *ids[:4]]], "<i4")  # one te4
    out = (HEAD + b"    2C" + b" " * 18 + b"%12d" % n + b" " * 37 + b"%d\n" % coord_fmt + nodes.tobytes()
           + b"    3C" + b" " * 18 + b"%12d" % 1 + b" " * 37 + b"2\n" + elem.tobytes()
           + result_block(b"DISP", [b"D1", b"D2", b"D3"], [], None, fmt=val_fmt, lines=[]).replace(b" -3\n", b"")
           .replace(b"           0                     0", b"%12d                     0" % n)
           + res.tobytes() + b" 9999\n")
    return out[:-cut] if cut else out


@pytest.mark.parametrize("coord_fmt,val_fmt", [(3, 2), (2, 3)])
def test_binary_blocks(coord_fmt, val_fmt):
    ids = np.array([1, 2, 3, 4, 10])
    rng = np.random.default_rng(1)
    xyz, vals = rng.standard_normal((5, 3)), rng.standard_normal((5, 3))
    frd = parse_frd_bytes(binary_file(ids, xyz, vals, coord_fmt=coord_fmt, val_fmt=val_fmt))
    assert frd.binary and frd.complete
    ctype = np.float64 if coord_fmt == 3 else np.float32
    vtype = np.float64 if val_fmt == 3 else np.float32
    assert np.array_equal(frd.coords, xyz.astype(ctype).astype(np.float64))
    assert np.array_equal(frd.blocks[0].values, vals.astype(vtype).astype(np.float64))
    assert frd.elements[0].frd_type == 3 and frd.elements[0].nodes.tolist() == [[1, 2, 3, 4]]
    with pytest.raises(SolverError) as err:
        parse_frd_bytes(binary_file(ids, xyz, vals, coord_fmt=coord_fmt, val_fmt=val_fmt, cut=20))
    assert err.value.code == "frd_truncated"


# ------------------------------------------------------------------------------------------- speed
def _int_field(values: np.ndarray, width: int) -> np.ndarray:
    """Right-aligned decimal digits of non-negative ints as an (n, width) uint8 array."""
    out = np.full((values.size, width), 32, np.uint8)
    v = values.astype(np.int64).copy()
    for col in range(width - 1, -1, -1):
        d = (v % 10).astype(np.uint8) + 48
        out[:, col] = np.where((v > 0) | (col == width - 1), d, 32)
        v //= 10
    return out


def synth_frd(path, n_nodes: int, n_tets: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Write a long-format ASCII .frd in CalculiX's exact layout; return the values it holds."""
    rng = np.random.default_rng(seed)
    pool_vals = rng.standard_normal(8192) * 10.0 ** rng.integers(-12, 9, 8192)
    pool_txt = np.array([b"%12.5E" % v for v in pool_vals], "S12")
    pool = pool_txt.view(np.uint8).reshape(-1, 12)
    pool_num = pool_txt.astype(np.float64)
    ids = np.arange(1, n_nodes + 1)
    idf = _int_field(ids, 10)
    expect: dict[str, np.ndarray] = {}

    def rows(nval: int) -> tuple[bytes, np.ndarray]:
        pick = rng.integers(0, pool.shape[0], (n_nodes, nval))
        a = np.empty((n_nodes, 13 + 12 * nval + 1), np.uint8)
        a[:, :3] = np.frombuffer(b" -1", np.uint8)
        a[:, 3:13] = idf
        a[:, 13:-1] = pool[pick].reshape(n_nodes, 12 * nval)
        a[:, -1] = 10
        return a.tobytes(), pool_num[pick]

    with open(path, "wb") as f:
        f.write(HEAD)
        f.write(b"    2C" + b" " * 18 + b"%12d" % n_nodes + b" " * 37 + b"1\n")
        body, expect["coords"] = rows(3)
        f.write(body + b" -3\n")
        f.write(b"    3C" + b" " * 18 + b"%12d" % n_tets + b" " * 37 + b"1\n")
        e = np.empty((n_tets, 29 + 1 + 103 + 1), np.uint8)
        e[:, :3] = np.frombuffer(b" -1", np.uint8)
        e[:, 3:13] = _int_field(np.arange(1, n_tets + 1), 10)
        e[:, 13:28] = np.frombuffer(b"    6    0    1", np.uint8)
        e[:, 28] = 10
        e[:, 29:32] = np.frombuffer(b" -2", np.uint8)
        conn = rng.integers(1, n_nodes + 1, (n_tets, 10))
        e[:, 32:132] = _int_field(conn.ravel(), 10).reshape(n_tets, 100)
        e[:, 132] = 10
        f.write(e[:, :133].tobytes() + b" -3\n")
        expect["conn"] = conn
        for name, comps in [(b"DISP", [b"D1", b"D2", b"D3"]), (b"STRESS", [b"SXX", b"SYY", b"SZZ", b"SXY", b"SYZ", b"SZX"]),
                            (b"TOSTRAIN", [b"EXX", b"EYY", b"EZZ", b"EXY", b"EYZ", b"EZX"]), (b"FORC", [b"F1", b"F2", b"F3"]),
                            (b"ERROR", [b"STR(%)"])]:
            head = result_block(name, comps, [], None, lines=[], extra_all=False, ctype=4 if len(comps) == 6 else 2)
            head = head.replace(b" -3\n", b"").replace(b"%12d" % 0 + b" " * 20, b"%12d" % n_nodes + b" " * 20, 1)
            f.write(head)
            body, expect[name.decode()] = rows(len(comps))
            f.write(body + b" -3\n")
        f.write(b" 9999\n")
    return expect


SPEED_LIMIT_S = 15.0  # generous bound for a shared machine; the report gives the measured time


@pytest.mark.slow
def test_speed_one_million_nodes(tmp_path):
    n_nodes, n_tets = 1_000_000, 700_000
    path = tmp_path / "big.frd"
    expect = synth_frd(path, n_nodes, n_tets)
    size_mb = path.stat().st_size / 1e6
    t0 = time.perf_counter()
    frd = read_frd(path)
    dt = time.perf_counter() - t0
    del frd
    tracemalloc.start()  # second read for memory: tracemalloc slows NumPy allocation, so it is not timed
    frd = read_frd(path)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"\n1M-node frd: {size_mb:.0f} MB, {len(frd.blocks)} blocks, parsed in {dt:.2f} s, "
          f"peak traced memory {peak / 1e6:.0f} MB")
    assert frd.node_ids.shape == (n_nodes,)
    assert np.array_equal(frd.coords, expect["coords"])
    assert np.array_equal(frd.elements[0].nodes, expect["conn"])
    for b in frd.blocks:
        assert np.array_equal(b.values, expect[b.name]), b.name
    assert dt < SPEED_LIMIT_S


def test_speed_small_synthetic_is_exact(tmp_path):
    expect = synth_frd(tmp_path / "s.frd", 5000, 3000, seed=3)
    frd = read_frd(tmp_path / "s.frd")
    assert np.array_equal(frd.coords, expect["coords"])
    for b in frd.blocks:
        assert np.array_equal(b.values, expect[b.name]), b.name
    mesh = Mesh(nodes=frd.coords, tets=np.zeros((0, 10)), tet_body=[], tris=np.zeros((0, 6)), tri_face=[], tri_tet=[],
                tri_local=[])
    (step,) = to_result_steps(frd, mesh)
    assert np.array_equal(step.node_fields["stress"], expect["STRESS"])  # file order is xx yy zz xy yz zx
    assert np.array_equal(step.node_fields["strain"], expect["TOSTRAIN"])
    assert set(step.node_fields) == {"displacement", "stress", "strain", "reaction_force", "ccx_stress_error_percent"}
