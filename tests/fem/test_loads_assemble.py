"""``assemble_loads``: a resolved ``StudySpec`` turned into one load vector, with amplitudes."""

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.materials import get_material
from fea.core.mesh import Mesh
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.fem import loads

SIZE = (2.0, 1.0, 0.5)
STEEL = get_material("steel")
ALU = get_material("aluminum_6061_t6")
RTOL = 1e-12


def ids(*face_ids):
    return {"by": "id", "ids": list(face_ids)}


def study(load_list, **extra) -> StudySpec:
    return StudySpec(name="loads", type="static", materials=[{"material": "steel"}], loads=load_list, **extra)


@pytest.fixture(scope="module")
def mesh() -> Mesh:
    return box_mesh(SIZE, (4, 2, 2))


@pytest.fixture(scope="module")
def two_bodies(mesh) -> Mesh:
    centroid_x = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 0]
    return Mesh(mesh.nodes, mesh.tets, np.where(centroid_x < 1.0, 1, 2), mesh.tris, mesh.tri_face, mesh.tri_tet, mesh.tri_local)


def test_each_load_kind_and_their_sum(mesh):
    mats = {1: STEEL}
    parts = {
        "force": ({"kind": "force", "faces": ids(2), "vector": ("1 kN", 0.0, "-250 N")},
                  loads.force_vector(mesh, 2, (1000.0, 0.0, -250.0))),
        "pressure": ({"kind": "pressure", "faces": ids(4, 6), "magnitude": "2 bar"}, loads.pressure_vector(mesh, [4, 6], 2.0e5)),
        "gravity": ({"kind": "gravity"}, loads.gravity_vector(mesh, mats, (0.0, 0.0, -9.80665))),
        "temperature": ({"kind": "temperature_change", "delta": "50 K"}, loads.thermal_load_vector(mesh, mats, 50.0)),
    }
    for spec, want in parts.values():
        got = loads.assemble_loads(mesh, study([spec]), mats)
        assert np.abs(got - want).max() <= RTOL * np.abs(want).max()
    total = loads.assemble_loads(mesh, study([spec for spec, _ in parts.values()]), mats)
    want = sum(vec for _, vec in parts.values())
    assert np.abs(total - want).max() <= RTOL * np.abs(want).max()
    force, _ = loads.resultant(mesh, total)
    # force + pressure on y1 (area 1) and z1 (area 2) + weight; the thermal part is self-equilibrated
    expect = np.array([1000.0, -2.0e5 * 1.0, -250.0 - 2.0e5 * 2.0 - STEEL.density * 9.80665 * 1.0])
    assert np.abs(force - expect).max() <= 1e-11 * np.abs(expect).max()
    assert not loads.assemble_loads(mesh, study([]), mats).any()


def test_amplitudes_scale_loads_at_a_time(mesh):
    mats = {1: STEEL}
    spec = study(
        [
            {"kind": "force", "faces": ids(2), "vector": (100.0, 0.0, 0.0), "amplitude": "ramp"},
            {"kind": "pressure", "faces": ids(6), "magnitude": 1.0e4, "amplitude": "pulse"},
            {"kind": "gravity"},
        ],
        amplitudes=[
            {"name": "ramp", "points": [(0.0, 0.0), (1.0, 1.0), (2.0, 0.5)]},
            {"name": "pulse", "points": [("0 s", 0.0), ("500 ms", 2.0), (1.0, 0.0)]},
        ],
    )
    force = loads.force_vector(mesh, 2, (100.0, 0.0, 0.0))
    pressure = loads.pressure_vector(mesh, 6, 1.0e4)
    gravity = loads.gravity_vector(mesh, mats, (0.0, 0.0, -9.80665))
    cases = {None: (1.0, 1.0), 0.0: (0.0, 0.0), 0.25: (0.25, 1.0), 0.5: (0.5, 2.0), 1.5: (0.75, 0.0), 9.0: (0.5, 0.0), -1.0: (0.0, 0.0)}
    for time, (a_force, a_pressure) in cases.items():
        got = loads.assemble_loads(mesh, spec, mats, time=time)
        want = a_force * force + a_pressure * pressure + gravity  # no amplitude: always the full load
        assert np.abs(got - want).max() <= RTOL * np.abs(want).max(), time
    assert loads.amplitude_factor(spec, "ramp", 1.5) == pytest.approx(0.75, rel=1e-15)
    assert loads.amplitude_factor(spec, None, 1.5) == 1.0
    with pytest.raises(InputError) as err:
        loads.amplitude_factor(spec, "missing", 1.0)
    assert err.value.code == "unknown_amplitude"


def test_amplitude_times_must_not_decrease(mesh):
    spec = study(
        [{"kind": "gravity", "amplitude": "bad"}], amplitudes=[{"name": "bad", "points": [(0.0, 0.0), (2.0, 1.0), (1.0, 0.5)]}]
    )
    with pytest.raises(InputError) as err:
        loads.assemble_loads(mesh, spec, {1: STEEL}, time=0.5)
    assert err.value.code == "bad_amplitude"
    assert loads.assemble_loads(mesh, spec, {1: STEEL}).any()  # without a time the amplitude is not evaluated


def test_temperature_change_by_body_and_nodal_field(two_bodies):
    mats = {1: STEEL, 2: ALU}
    in_one = np.zeros(two_bodies.n_tets)
    in_one[two_bodies.body_tets(1)] = 1.0
    # body 1 warms by 30 K, every body by 10 K more
    spec = study([
        {"kind": "temperature_change", "bodies": {"by": "id", "ids": [1]}, "delta": 30.0},
        {"kind": "temperature_change", "delta": "10 degC"},
    ])
    got = loads.assemble_loads(two_bodies, spec, mats)
    want = loads._thermal(two_bodies, mats, None, 10.0 + 30.0 * in_one, None)
    assert np.array_equal(got, want)
    # the same by superposition, one body at a time (a single nodal field cannot say it: the bodies share nodes)
    only_two = loads.assemble_loads(two_bodies, study([{"kind": "temperature_change", "bodies": {"by": "id", "ids": [2]}, "delta": 10.0}]), mats)
    only_one = loads.assemble_loads(two_bodies, study([{"kind": "temperature_change", "bodies": {"by": "id", "ids": [1]}, "delta": 40.0}]), mats)
    assert np.abs(got - only_one - only_two).max() <= RTOL * np.abs(got).max()
    force, moment = loads.resultant(two_bodies, got)
    assert np.abs(force).max() <= RTOL * np.abs(got).max() and np.abs(moment).max() <= RTOL * np.abs(got).max()
    # a nodal field from a thermal solve adds to the uniform changes
    field = np.linspace(-5.0, 45.0, two_bodies.n_nodes)
    both = loads.assemble_loads(two_bodies, spec, mats, delta_t_nodal=field)
    assert np.abs(both - got - loads.thermal_load_vector(two_bodies, mats, field)).max() <= RTOL * np.abs(both).max()
    alone = loads.assemble_loads(two_bodies, study([]), mats, delta_t_nodal=field)
    assert np.array_equal(alone, loads.thermal_load_vector(two_bodies, mats, field))
    with pytest.raises(InputError) as err:
        loads.assemble_loads(two_bodies, study([{"kind": "temperature_change", "bodies": {"by": "id", "ids": [3]}, "delta": 1.0}]), mats)
    assert err.value.code == "unknown_body"


def test_unresolved_selectors_are_rejected(mesh):
    spec = study([{"kind": "pressure", "faces": {"by": "extreme", "direction": (0, 0, 1)}, "magnitude": 1.0}])
    with pytest.raises(InputError) as err:
        loads.assemble_loads(mesh, spec, {1: STEEL})
    assert err.value.code == "unresolved_selector" and "resolve_study" in err.value.hint
    spec = study([{"kind": "temperature_change", "bodies": {"by": "name", "names": ["lid"]}, "delta": 1.0}])
    with pytest.raises(InputError) as err:
        loads.assemble_loads(mesh, spec, {1: STEEL})
    assert err.value.code == "unresolved_selector"
