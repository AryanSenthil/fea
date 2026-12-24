import numpy as np
import pytest

from fea.core import Material, Mesh, StudySpec, UnitError, get_material
from fea.core.geometry import FacesById
from fea.core.mesh import TET_FACES, boundary_tris
from fea.core.study import is_resolved, resolve_study
from fea.core.testing import BOX_FACES, box_mesh
from fea.core.units import to_si


def test_units():
    assert to_si("2 mm", "m") == pytest.approx(2e-3)
    assert to_si("200 GPa", "Pa") == pytest.approx(200e9)
    assert to_si(5, "m") == 5.0
    assert to_si("25 degC", "K") == pytest.approx(298.15)
    assert to_si("50 degC", "K", delta=True) == pytest.approx(50.0)
    assert to_si("23e-6 1/K", "1/K", delta=True) == pytest.approx(23e-6)
    assert to_si("7.85 g/cm^3", "kg/m^3") == pytest.approx(7850.0)
    with pytest.raises(UnitError):
        to_si("2 kg", "m")
    with pytest.raises(UnitError):
        to_si("2 bananas", "m")


def test_material_library_and_parsing():
    assert get_material("Aluminum 6061-T6").youngs_modulus == pytest.approx(68.9e9)
    m = Material(name="x", youngs_modulus="70 GPa", poisson_ratio=0.33, density="2.7 g/cm^3")
    assert m.youngs_modulus == pytest.approx(70e9) and m.density == pytest.approx(2700.0)


def test_box_mesh_conventions(tmp_path):
    mesh = box_mesh((2.0, 1.0, 0.5), (4, 2, 2))
    mesh.validate()
    assert mesh.corner_volumes().sum() == pytest.approx(1.0)
    assert set(mesh.face_ids()) == set(BOX_FACES.values())
    area, normal = mesh.tri_areas_normals(mesh.face_tris(BOX_FACES["x1"]))
    assert area.sum() == pytest.approx(0.5)
    assert np.allclose(normal, [1.0, 0.0, 0.0])
    # mid-edge nodes sit at edge midpoints, in VTK / C3D10 order
    x = mesh.nodes[mesh.tets]
    for k, (a, b) in enumerate([(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]):
        assert np.allclose(x[:, 4 + k], 0.5 * (x[:, a] + x[:, b]))
    tris, tri_tet, tri_local = boundary_tris(mesh.tets)
    assert np.array_equal(tris, mesh.tets[tri_tet[:, None], TET_FACES[tri_local]])
    path = mesh.save(tmp_path / "m.h5")
    again = Mesh.load(path)
    assert again.content_hash() == mesh.content_hash() and again.meta["mesher"] == "box_mesh"


def test_study_spec_roundtrip_and_resolve():
    spec = StudySpec.model_validate(
        {
            "name": "bracket", "type": "static",
            "materials": [{"material": "steel"}],
            "supports": [{"kind": "fixed", "faces": {"by": "extreme", "direction": [-1, 0, 0]}}],
            "loads": [{"kind": "force", "faces": {"by": "name", "names": ["tip"]}, "vector": [0, 0, "-500 N"]},
                      {"kind": "pressure", "faces": {"by": "id", "ids": [4]}, "magnitude": "2 MPa"}],
        }
    )
    assert spec.loads[0].vector == (0.0, 0.0, -500.0) and spec.loads[1].magnitude == pytest.approx(2e6)
    assert not is_resolved(spec)
    resolved = resolve_study(spec, lambda sel: [1] if sel.by != "id" else sel.ids, lambda sel: [1])
    assert is_resolved(resolved) and isinstance(resolved.supports[0].faces, FacesById)
    assert StudySpec.model_validate_json(resolved.model_dump_json()) == resolved
    assert "anyOf" in str(StudySpec.model_json_schema())
    with pytest.raises(ValueError):
        StudySpec.model_validate({"name": "x", "type": "dynamic", "materials": [{"material": "steel"}]})
