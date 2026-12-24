"""Assembly must not go wrong silently: stale patterns, narrow index types, wide meshes, massless bodies."""

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.materials import get_material
from fea.core.mesh import Mesh
from fea.core.testing import box_mesh
from fea.fem import assembly
from fea.fem.assembly import assemble_mass, assemble_stiffness, csr_pattern, element_mass

STEEL = {1: get_material("steel")}
#: The same tetrahedron with its local nodes renumbered (a rotation about the axis through corner 3).
SAME_ELEMENT_OTHER_ORDER = [1, 2, 0, 3, 5, 6, 4, 8, 9, 7]


def with_tets(mesh: Mesh, tets: np.ndarray) -> Mesh:
    out = Mesh(nodes=mesh.nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
               tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    out.tets = tets  # after construction, so the array keeps its own dtype
    return out


# ------------------------------------------------------------------------------ stale patterns
@pytest.mark.parametrize("d", [3, 1])
def test_pattern_notices_connectivity_changed_in_place(d):
    """Renumbering the local nodes of mesh.tets in place must not leave a pattern that still 'matches'."""
    mesh = box_mesh((1.0, 0.8, 0.6), (2, 2, 1))
    pattern = csr_pattern(mesh, d)

    def assemble(pattern=None):
        return assemble_stiffness(mesh, STEEL, pattern=pattern) if d == 3 else assemble_mass(mesh, STEEL, pattern=pattern)

    before = assemble(pattern)
    original = mesh.tets.copy()
    mesh.tets[:] = original[:, SAME_ELEMENT_OTHER_ORDER]
    assert not pattern.matches(mesh)
    with pytest.raises(InputError) as err:
        assemble(pattern)
    assert err.value.code == "pattern_mismatch"
    # the mesh is the same physical mesh, so a fresh pattern gives the same matrix (to round-off)
    assert abs(assemble() - before).max() < 1e-12 * abs(before).max()
    # and the old pattern is intact: it serves the original numbering again
    mesh.tets[:] = original
    assert pattern.matches(mesh)
    assert np.array_equal(assemble(pattern).data, before.data)


def test_pattern_keeps_its_own_read_only_connectivity():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    pattern = csr_pattern(mesh, 3)
    assert not np.shares_memory(pattern.tets, mesh.tets)
    assert not pattern.tets.flags.writeable
    with pytest.raises(ValueError):
        pattern.tets[0, 0] = 1


# --------------------------------------------------------------------------------- index types
@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int64])
def test_connectivity_index_type_does_not_change_the_matrices(dtype):
    """125 nodes: 3 * node overflows uint8 from node 86 on, which used to send entries to wrong rows."""
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    assert mesh.n_nodes == 125
    narrow = with_tets(mesh, mesh.tets.astype(dtype))
    assert narrow.tets.dtype == dtype
    K, M, L = assemble_stiffness(mesh, STEEL), assemble_mass(mesh, STEEL), assemble_mass(mesh, STEEL, lumped=True)
    assert np.array_equal(assemble_stiffness(narrow, STEEL).toarray(), K.toarray())
    assert np.array_equal(assemble_mass(narrow, STEEL).toarray(), M.toarray())
    assert np.array_equal(assemble_mass(narrow, STEEL, lumped=True).toarray(), L.toarray())


def test_lumped_mass_uses_wide_indices_when_the_dofs_need_them(monkeypatch):
    """The lumped CSR index arrays follow the dof count: 32-bit ones cannot count past 715,827,882 nodes.

    A mesh of that size cannot be built here, so the 32-bit limit is lowered instead and the index
    arrays are read as they are handed to SciPy (which narrows them again when the values fit).
    """
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    L = assemble_mass(mesh, STEEL, lumped=True)
    handed = []
    real = assembly.sp.csr_matrix

    def spy(arg, *args, **kwargs):
        if isinstance(arg, tuple) and len(arg) == 3:
            handed.append((arg[1].dtype, arg[2].dtype, int(arg[2][-1])))
        return real(arg, *args, **kwargs)

    monkeypatch.setattr(assembly.sp, "csr_matrix", spy)
    assemble_mass(mesh, STEEL, lumped=True)
    monkeypatch.setattr(assembly, "_INT32_MAX", 3 * mesh.n_nodes - 1)  # 3n no longer fits
    wide = assemble_mass(mesh, STEEL, lumped=True)
    assert handed == [(np.int32, np.int32, 3 * mesh.n_nodes), (np.int64, np.int64, 3 * mesh.n_nodes)]
    assert np.array_equal(wide.indptr, L.indptr) and np.array_equal(wide.indices, L.indices) and np.array_equal(wide.data, L.data)


# ------------------------------------------------------------------------------ massless body
def test_lumped_mass_of_a_massless_body_is_zero_not_nan():
    """Material refuses density 0; a copy made around its validation must still not poison the matrix."""
    a = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    b = box_mesh((1.0, 1.0, 1.0), (1, 1, 1), origin=(1.0, 0.0, 0.0), body=2)
    off = a.n_nodes
    mesh = Mesh(nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + off]),
                tet_body=np.concatenate([a.tet_body, b.tet_body]), tris=np.vstack([a.tris, b.tris + off]),
                tri_face=np.concatenate([a.tri_face, b.tri_face]), tri_tet=np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]),
                tri_local=np.concatenate([a.tri_local, b.tri_local]))
    steel = get_material("steel")
    mats = {1: steel, 2: steel.model_copy(update={"density": 0.0})}
    with np.errstate(all="raise"):
        Ml = element_mass(mesh, mats, lumped=True)
        L = assemble_mass(mesh, mats, lumped=True)
    assert np.isfinite(Ml).all() and np.array_equal(Ml[a.n_tets :], np.zeros((b.n_tets, 10)))
    assert np.array_equal(element_mass(mesh, mats)[a.n_tets :], np.zeros((b.n_tets, 10, 10)))  # as the consistent mass
    assert L.diagonal()[: 3 * off].sum() == pytest.approx(3 * steel.density * 1.0, rel=1e-13)
    assert np.array_equal(L.diagonal()[3 * off :], np.zeros(3 * b.n_nodes))


def test_lumped_mass_is_hrz_for_two_densities():
    """HRZ against its definition from the consistent matrix, with the density taken out of the ratio."""
    mesh = box_mesh((1.0, 0.7, 0.4), (2, 1, 1))
    mesh.tet_body[mesh.n_tets // 2 :] = 2
    mats = {1: get_material("steel"), 2: get_material("abs")}
    Me = element_mass(mesh, mats)
    diag = Me[:, range(10), range(10)]
    expected = diag * (Me.sum(axis=(1, 2)) / diag.sum(axis=1))[:, None]
    assert np.abs(element_mass(mesh, mats, lumped=True) / expected - 1.0).max() < 1e-13


# ------------------------------------------------------------------------------- matrix dtype
def test_pattern_matrix_keeps_the_dtype_it_is_given():
    """``Pattern.matrix`` wraps values as they are (a float32 copy for a single-precision solver stays float32);
    the assembled matrices themselves are float64."""
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    pattern = csr_pattern(mesh, 3)
    K = assemble_stiffness(mesh, STEEL, pattern=pattern)
    assert K.dtype == np.float64 and assemble_mass(mesh, STEEL).dtype == np.float64
    assert assemble_mass(mesh, STEEL, lumped=True).dtype == np.float64
    single = pattern.matrix(K.data.astype(np.float32))
    assert single.dtype == np.float32 and np.array_equal(single.indices, K.indices)
