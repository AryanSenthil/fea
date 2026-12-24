"""VTKHDF writer and reader: round trips with h5py, and the proof that VTK reads the same file.

Tolerances: float64 storage is exact (bitwise). float32 storage equals ``a.astype(float32)``
bitwise, i.e. relative error at most 2**-24 (round to nearest). Volumes agree to 1e-12 relative.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from fea.core.errors import InputError, NotFoundError
from fea.core.mesh import Mesh
from fea.core.results import STRESS_COMPONENTS, ResultStep
from fea.core.testing import box_mesh
from fea.results import vtkhdf
from fea.results.vtkhdf import read_step, read_steps, read_vtkhdf, write_vtkhdf

FLOAT32_REL = 2.0**-24  # half an ulp of float32, relative
E, NU = 200e9, 0.3
K = 1e-3  # displacement amplitude, 1/m


# ----------------------------------------------------------------------------- analytic fields
def analytic_fields(nodes: np.ndarray) -> dict[str, np.ndarray]:
    """u = K (x y, y z, z x); small strain and isotropic stress from it; T = 293.15 + 50 x."""
    x, y, z = nodes.T
    u = K * np.column_stack([x * y, y * z, z * x])
    exx, eyy, ezz = K * y, K * z, K * x
    exy, eyz, ezx = 0.5 * K * x, 0.5 * K * y, 0.5 * K * z  # tensor shear, not engineering
    strain = np.column_stack([exx, eyy, ezz, exy, eyz, ezx])
    lam, mu = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
    tr = exx + eyy + ezz
    stress = np.column_stack([lam * tr + 2 * mu * exx, lam * tr + 2 * mu * eyy, lam * tr + 2 * mu * ezz,
                              2 * mu * exy, 2 * mu * eyz, 2 * mu * ezx])
    return {"displacement": u, "strain": strain, "stress": stress, "temperature": 293.15 + 50.0 * x}


def mode_shape(nodes: np.ndarray, k: int) -> np.ndarray:
    x, y, z = nodes.T
    return np.column_stack([np.sin(k * np.pi * x), np.cos(k * np.pi * y), x * z * k])


def analytic_steps(mesh: Mesh, n_modes: int = 2) -> list[ResultStep]:
    """One static step with every field, then ``n_modes`` mode steps with displacement only."""
    rng = np.random.default_rng(7)
    fields = analytic_fields(mesh.nodes)
    static = ResultStep(
        index=0, kind="static", value=1.0, label="load case 1",
        node_fields=dict(fields, reaction_force=np.zeros((mesh.n_nodes, 3))),
        elem_fields={
            "stress_error": rng.random(mesh.n_tets),
            "stress_ip": rng.normal(size=(mesh.n_tets, 4, 6)) * 1e6,
        },
    )
    modes = [
        ResultStep(index=k, kind="mode", value=10.0 * k * k + 0.25, label=f"mode {k}",
                   node_fields={"displacement": mode_shape(mesh.nodes, k)})
        for k in range(1, n_modes + 1)
    ]
    return [static, *modes]


@pytest.fixture(scope="module")
def mesh() -> Mesh:
    return box_mesh(size=(2.0, 1.0, 0.5), divisions=(3, 2, 2))


@pytest.fixture(scope="module")
def steps(mesh) -> list[ResultStep]:
    return analytic_steps(mesh)


# ----------------------------------------------------------------------------- h5py round trip
def _assert_steps_equal(got: list[ResultStep], want: list[ResultStep], cast) -> None:
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        assert (g.index, g.kind, g.value, g.label) == (w.index, w.kind, w.value, w.label)
        assert set(g.node_fields) == set(w.node_fields)
        assert set(g.elem_fields) == set(w.elem_fields)
        for name in w.node_fields:
            a, b = g.node_fields[name], np.asarray(w.node_fields[name])
            assert a.shape == b.shape, name
            np.testing.assert_array_equal(a, cast(b), err_msg=name)
        for name in w.elem_fields:
            a, b = g.elem_fields[name], np.asarray(w.elem_fields[name])
            assert a.shape == b.shape, name
            np.testing.assert_array_equal(a, cast(b), err_msg=name)


def test_round_trip_float32(tmp_path, mesh, steps):
    path = write_vtkhdf(tmp_path / "f.vtkhdf", mesh, steps)
    arrays, got = read_vtkhdf(path)
    _assert_steps_equal(got, steps, lambda a: a.astype(np.float32))
    for g, w in zip(got, steps, strict=True):
        for name, a in g.node_fields.items():
            assert a.dtype == np.float32
            b = w.node_fields[name]
            assert np.all(np.abs(a - b) <= FLOAT32_REL * np.abs(b)), name
    # the mesh comes back exactly and rebuilds a valid Mesh
    back = Mesh(**arrays)
    back.validate()
    assert back.content_hash() == mesh.content_hash()
    assert back.meta == mesh.meta


def test_round_trip_float64_exact(tmp_path, mesh, steps):
    path = write_vtkhdf(tmp_path / "f.vtkhdf", mesh, steps, dtype="float64")
    _, got = read_vtkhdf(path)
    _assert_steps_equal(got, steps, lambda a: a)
    assert got[0].node_fields["stress"].dtype == np.float64


def test_uncompressed_and_int_bool_fields(tmp_path, mesh):
    flags = np.arange(mesh.n_nodes) % 3 == 0
    ids = np.arange(mesh.n_tets, dtype=np.int64) * 7
    st = [ResultStep(0, "static", 1.0, node_fields={"flag": flags}, elem_fields={"ids": ids})]
    path = write_vtkhdf(tmp_path / "f.vtkhdf", mesh, st, compression=None)
    got = read_step(path, 0)
    assert got.node_fields["flag"].dtype == np.bool_
    np.testing.assert_array_equal(got.node_fields["flag"], flags)
    np.testing.assert_array_equal(got.elem_fields["ids"], ids)
    with h5py.File(path) as f:
        assert f["VTKHDF/PointData/flag"].dtype == np.uint8
        assert f["VTKHDF/Points"].compression is None


def test_layout_matches_spec(tmp_path, mesh, steps):
    """The datasets VTK's own writer produces for a static temporal grid, with our names."""
    path = write_vtkhdf(tmp_path / "f.vtkhdf", mesh, steps)
    n, nt, ns = mesh.n_nodes, mesh.n_tets, len(steps)
    with h5py.File(path) as f:
        v = f["VTKHDF"]
        assert v.attrs["Type"] == b"UnstructuredGrid"
        assert list(v.attrs["Version"]) == list(vtkhdf.VTKHDF_VERSION)
        assert v["NumberOfPoints"][...].tolist() == [n]
        assert v["NumberOfCells"][...].tolist() == [nt]
        assert v["NumberOfConnectivityIds"][...].tolist() == [10 * nt]
        assert v["Points"].shape == (n, 3) and v["Points"].dtype == np.float64
        assert v["Points"].compression == "gzip" and v["Points"].shuffle
        assert set(v["Types"][...].tolist()) == {24}
        s = v["Steps"]
        assert int(s.attrs["NSteps"]) == ns
        for name in ("PartOffsets", "PointOffsets", "CellOffsets", "ConnectivityIdOffsets"):
            assert s[name][...].tolist() == [0] * ns, name  # static mesh: geometry read once
        # displacement in all 3 steps; stress only in step 0, steps 1-2 point at one NaN block
        assert s["PointDataOffsets/displacement"][...].tolist() == [0, n, 2 * n]
        assert s["PointDataOffsets/stress"][...].tolist() == [0, n, n]
        assert v["PointData/stress"].shape == (2 * n, 6)
        assert np.isnan(v["PointData/stress"][n:]).all()
        assert v["PointData/stress"].dtype == np.float32
        assert [c.decode() for c in v["PointData/stress"].attrs["ComponentNames"]] == list(STRESS_COMPONENTS)
        assert v["PointData/displacement"].attrs["Attribute"] == b"Vectors"
        assert s["CellDataOffsets/body_id"][...].tolist() == [0] * ns
        # integration-point stress is outside /VTKHDF, whole
        assert f["FEA/StepData/0/elem_fields/stress_ip"].shape == (nt, 4, 6)
        assert "stress_ip" not in v["CellData"]


def test_read_step_selected_fields(tmp_path, mesh, steps):
    path = write_vtkhdf(tmp_path / "f.vtkhdf", mesh, steps)
    s0 = read_step(path, 0, fields=["stress"])
    assert list(s0.node_fields) == ["stress"] and s0.elem_fields == {}
    np.testing.assert_array_equal(s0.node_fields["stress"], steps[0].node_fields["stress"].astype(np.float32))
    last = read_step(path, -1, fields=["displacement", "stress"])  # stress is absent in a mode step
    assert last.kind == "mode" and list(last.node_fields) == ["displacement"]
    ip = read_step(path, 0, fields="stress_ip")
    assert ip.elem_fields["stress_ip"].shape == (mesh.n_tets, 4, 6)
    two = read_steps(path, [2, 0], fields=["displacement"])
    assert [s.index for s in two] == [2, 0]
    with pytest.raises(NotFoundError):
        read_step(path, 3)
    with pytest.raises(NotFoundError):
        read_step(path, 0, fields=["von_mises"])


def test_mixed_kinds_step_by_step(tmp_path, mesh):
    """Static, two modes, a buckling mode and a thermal step, read back one at a time."""
    f = analytic_fields(mesh.nodes)
    st = [
        ResultStep(0, "static", 1.0, "static", node_fields={"displacement": f["displacement"], "stress": f["stress"]}),
        ResultStep(1, "mode", 40.0, "mode 1", node_fields={"displacement": mode_shape(mesh.nodes, 1)}),
        ResultStep(2, "mode", 90.0, "mode 2", node_fields={"displacement": mode_shape(mesh.nodes, 2)}),
        ResultStep(1, "buckling_mode", 3.5, "buckling 1", node_fields={"displacement": mode_shape(mesh.nodes, 3)}),
        ResultStep(0, "thermal", 0.0, "steady", node_fields={"temperature": f["temperature"]}),
    ]
    path = write_vtkhdf(tmp_path / "f.vtkhdf", mesh, st, dtype="float64")
    for pos, want in enumerate(st):
        got = read_step(path, pos)
        _assert_steps_equal([got], [want], lambda a: a)
    assert vtkhdf.read_manifest(path)["time_axis"] == "position"


def test_bad_inputs(tmp_path, mesh, steps):
    with pytest.raises(InputError, match="compression"):
        write_vtkhdf(tmp_path / "a.vtkhdf", mesh, steps, compression="lzf")
    bad = [ResultStep(0, "static", 1.0, node_fields={"displacement": np.zeros((mesh.n_nodes - 1, 3))})]
    with pytest.raises(InputError) as e:
        write_vtkhdf(tmp_path / "b.vtkhdf", mesh, bad)
    assert e.value.code == "field_shape"
    with pytest.raises(InputError):
        write_vtkhdf(tmp_path / "c.vtkhdf", mesh, [ResultStep(0, "static", 1.0, node_fields={"a.b": np.zeros(mesh.n_nodes)})])
    with pytest.raises(InputError):
        write_vtkhdf(tmp_path / "d.vtkhdf", mesh, [ResultStep(0, "static", 1.0, elem_fields={"body_id": np.zeros(mesh.n_tets)})])
    two = [ResultStep(0, "static", 1.0, node_fields={"u": np.zeros((mesh.n_nodes, 3))}),
           ResultStep(1, "static", 2.0, node_fields={"u": np.zeros((mesh.n_nodes, 2))})]
    with pytest.raises(InputError):
        write_vtkhdf(tmp_path / "e.vtkhdf", mesh, two)
    assert not list(tmp_path.iterdir())  # nothing half-written


def test_interrupted_write_leaves_nothing(tmp_path, mesh, steps, monkeypatch):
    target = tmp_path / "f.vtkhdf"

    def boom(*a, **k):
        raise RuntimeError("simulated crash midway")

    monkeypatch.setattr(vtkhdf, "_write_steps", boom)  # after the fields, before the step tables
    with pytest.raises(RuntimeError):
        write_vtkhdf(target, mesh, steps)
    assert list(tmp_path.iterdir()) == []


def test_no_steps(tmp_path, mesh):
    path = write_vtkhdf(tmp_path / "f.vtkhdf", mesh, [])
    arrays, got = read_vtkhdf(path)
    assert got == [] and arrays["nodes"].shape == (mesh.n_nodes, 3)
    vtk = pytest.importorskip("vtkmodules.vtkIOHDF")
    r = vtk.vtkHDFReader()
    r.SetFileName(str(path))
    r.Update()
    assert r.GetOutputAsDataSet().GetNumberOfCells() == mesh.n_tets


# ----------------------------------------------------------------------------- VTK reads the same file
def _vtk_read(path, step=None, time=None):
    from vtkmodules.vtkIOHDF import vtkHDFReader

    r = vtkHDFReader()
    r.SetFileName(str(path))
    r.UpdateInformation()
    if step is not None:
        r.SetStep(step)
    if time is not None:
        r.UpdateTimeStep(time)
    else:
        r.Update()
    return r, r.GetOutputAsDataSet()


def _vtk_array(attrs, name):
    from vtkmodules.util.numpy_support import vtk_to_numpy

    a = attrs.GetArray(name)
    assert a is not None, name
    return vtk_to_numpy(a)


def test_vtk_reader_sees_grid_steps_and_values(tmp_path, mesh, steps):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP

    path = write_vtkhdf(tmp_path / "f.vtkhdf", mesh, steps)
    r, out = _vtk_read(path, step=0)
    assert r.GetHasTemporalData() and r.GetNumberOfSteps() == len(steps)
    assert list(r.GetOutputInformation(0).Get(SDDP.TIME_STEPS())) == [0.0, 1.0, 2.0]  # mixed kinds: positions
    assert out.GetClassName() == "vtkUnstructuredGrid"
    assert out.GetNumberOfPoints() == mesh.n_nodes and out.GetNumberOfCells() == mesh.n_tets
    assert set(vtk_to_numpy(out.GetCellTypes()).tolist()) == {24}
    np.testing.assert_array_equal(vtk_to_numpy(out.GetPoints().GetData()), mesh.nodes)
    conn = vtk_to_numpy(out.GetCells().GetConnectivityArray()).reshape(-1, 10)
    np.testing.assert_array_equal(conn, mesh.tets)
    for pos in range(len(steps)):
        r, out = _vtk_read(path, step=pos)
        pd = out.GetPointData()
        want = steps[pos].node_fields
        for name in ("displacement", "stress", "strain", "temperature"):
            got = _vtk_array(pd, name)
            if name in want:
                np.testing.assert_array_equal(got, want[name].astype(np.float32), err_msg=f"{pos} {name}")
            else:
                assert np.isnan(got).all(), f"step {pos} shows {name} it does not have"
        assert _vtk_array(out.GetFieldData(), "step_value").tolist() == [steps[pos].value]
        assert _vtk_array(out.GetFieldData(), "step_index").tolist() == [steps[pos].index]
        np.testing.assert_array_equal(_vtk_array(out.GetCellData(), "body_id"), mesh.tet_body)
    _, out = _vtk_read(path, step=0)
    np.testing.assert_array_equal(_vtk_array(out.GetCellData(), "stress_error"),
                                  steps[0].elem_fields["stress_error"].astype(np.float32))
    assert out.GetPointData().GetVectors().GetName() == "displacement"
    assert out.GetPointData().GetTensors().GetName() == "stress"


def test_vtk_time_axis_uses_mode_frequencies(tmp_path, mesh):
    modes = analytic_steps(mesh, n_modes=3)[1:]
    path = write_vtkhdf(tmp_path / "m.vtkhdf", mesh, modes)
    assert vtkhdf.read_manifest(path)["time_axis"] == "value"
    for want in modes:
        _, out = _vtk_read(path, time=want.value)  # what ParaView does when the time slider moves
        np.testing.assert_array_equal(_vtk_array(out.GetPointData(), "displacement"),
                                      want.node_fields["displacement"].astype(np.float32))


def _iso_volumes(nodes: np.ndarray, tets: np.ndarray, grad: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Isoparametric volume: sum_q w_q det(J_q), J = sum_a x_a (x) dN_a."""
    J = np.einsum("eai,qaj->eqij", nodes[tets], grad)
    return np.einsum("q,eq->e", w, np.linalg.det(J))


def _vtk_iso_volumes(out) -> np.ndarray:
    """The same volume, but with VTK's own TET10 derivatives on the cells VTK read from the file."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkQuadraticTetra

    from fea.fem.shape import tet_rule_degree

    xq, wq = tet_rule_degree(3)
    grad = np.empty((len(xq), 10, 3))
    for q, p in enumerate(xq):
        d = [0.0] * 30
        vtkQuadraticTetra.InterpolationDerivs(list(p), d)
        grad[q] = np.array(d).reshape(3, 10).T
    pts = vtk_to_numpy(out.GetPoints().GetData())
    conn = vtk_to_numpy(out.GetCells().GetConnectivityArray()).reshape(-1, 10)
    return _iso_volumes(pts, conn, grad, wq)


def _curved_mesh() -> Mesh:
    m = box_mesh(divisions=(2, 2, 2))
    mid = np.setdiff1d(np.arange(m.n_nodes), m.tets[:, :4])
    rng = np.random.default_rng(3)
    nodes = m.nodes.copy()
    nodes[mid] += rng.uniform(-0.04, 0.04, size=(len(mid), 3))  # edge length 0.5: curved, still valid
    return Mesh(nodes=nodes, tets=m.tets, tet_body=m.tet_body, tris=m.tris, tri_face=m.tri_face,
                tri_tet=m.tri_tet, tri_local=m.tri_local, meta=m.meta)


def test_vtk_cell_volumes_positive_and_node_order(tmp_path, mesh):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkFiltersVerdict import vtkCellSizeFilter

    from fea.fem.shape import tet10_grad, tet_rule_degree

    # straight-edged mesh: VTK's cell size equals the corner volume
    path = write_vtkhdf(tmp_path / "s.vtkhdf", mesh, [])
    _, out = _vtk_read(path)
    f = vtkCellSizeFilter()
    f.SetInputData(out)
    f.Update()
    vol = vtk_to_numpy(f.GetOutput().GetCellData().GetArray("Volume"))
    assert vol.min() > 0
    np.testing.assert_allclose(vol, mesh.corner_volumes(), rtol=1e-12)

    # curved mesh: VTK's isoparametric volume equals ours to 1e-12, so VTK puts every mid-edge
    # node on the same edge we do
    curved = _curved_mesh()
    xq, wq = tet_rule_degree(3)  # det J of a quadratic map is cubic
    ours = _iso_volumes(curved.nodes, curved.tets, tet10_grad(xq), wq)
    assert ours.min() > 0
    path = write_vtkhdf(tmp_path / "c.vtkhdf", curved, [])
    _, out = _vtk_read(path)
    theirs = _vtk_iso_volumes(out)
    np.testing.assert_allclose(theirs, ours, rtol=1e-12)
    assert not np.allclose(ours, curved.corner_volumes(), rtol=1e-3)  # the curvature is real
    f.SetInputData(out)
    f.Update()
    assert vtk_to_numpy(f.GetOutput().GetCellData().GetArray("Volume")).min() > 0

    # negative control: Gmsh order (8 and 9 swapped) gives VTK a different element
    swapped = Mesh(nodes=curved.nodes, tets=curved.tets[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]],
                   tet_body=curved.tet_body, tris=curved.tris, tri_face=curved.tri_face,
                   tri_tet=curved.tri_tet, tri_local=curved.tri_local)
    path = write_vtkhdf(tmp_path / "w.vtkhdf", swapped, [])
    _, out = _vtk_read(path)
    rel = np.abs(_vtk_iso_volumes(out) - ours) / ours
    assert rel.max() > 1e-3


def test_pyvista_opens_file(tmp_path, mesh, steps):
    pv = pytest.importorskip("pyvista")
    path = write_vtkhdf(tmp_path / "f.vtkhdf", mesh, steps)
    grid = pv.read(path)
    assert grid.n_points == mesh.n_nodes and grid.n_cells == mesh.n_tets
    sizes = grid.compute_cell_sizes(length=False, area=False, volume=True)
    assert sizes.cell_data["Volume"].min() > 0
    np.testing.assert_allclose(sizes.cell_data["Volume"].sum(), 2.0 * 1.0 * 0.5, rtol=1e-12)
