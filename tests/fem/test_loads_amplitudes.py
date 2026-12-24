"""Load histories on structural loads: the amplitude arithmetic, and a temperature change that ramps."""

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.materials import get_material
from fea.core.mesh import Mesh
from fea.core.study import Amplitude, StudySpec
from fea.core.testing import box_mesh
from fea.fem import loads

STEEL = get_material("steel")
ALU = get_material("aluminum_6061_t6")
RTOL = 1e-12


def ids(*numbers):
    return {"by": "id", "ids": list(numbers)}


def study(load_list, **extra) -> StudySpec:
    return StudySpec(name="ramps", type="quasi_static", materials=[{"material": "steel"}], loads=load_list,
                     transient={"duration": 1.0}, **extra)


RAMP = {"name": "ramp", "points": [(0.0, 0.0), (2.0, 1.0), (4.0, 0.5)]}
STEP = {"name": "step", "points": [(0.0, 1.0), (1.0, 1.0), (1.0, 3.0)]}


@pytest.fixture(scope="module")
def two_bodies() -> Mesh:
    box = box_mesh((2.0, 1.0, 0.5), (4, 2, 2))
    centroid_x = box.nodes[box.tets[:, :4]].mean(axis=1)[:, 0]
    return Mesh(box.nodes, box.tets, np.where(centroid_x < 1.0, 1, 2), box.tris, box.tri_face, box.tri_tet, box.tri_local)


@pytest.fixture(scope="module")
def curved() -> Mesh:
    """A quarter of a thick cylinder, two elements over 90 degrees: strongly curved elements."""
    box = box_mesh((1.0, 1.0, 0.5), (1, 2, 1))
    r, t = 0.6 + 0.4 * box.nodes[:, 0], 0.5 * np.pi * box.nodes[:, 1]
    nodes = np.column_stack([r * np.cos(t), r * np.sin(t), box.nodes[:, 2]])
    mesh = Mesh(nodes, box.tets, box.tet_body, box.tris, box.tri_face, box.tri_tet, box.tri_local)
    mesh.validate()
    return mesh


def test_amplitude_value_holds_the_ends_and_takes_the_later_point_of_a_jump():
    ramp, step = Amplitude(**RAMP), Amplitude(**STEP)
    want = {-1.0: 0.0, 0.0: 0.0, 1.0: 0.5, 2.0: 1.0, 3.0: 0.75, 4.0: 0.5, 9.0: 0.5}
    for time, factor in want.items():
        assert loads.amplitude_value(ramp, time) == pytest.approx(factor, abs=1e-15)
    assert loads.amplitude_value(step, 0.999999) == 1.0
    assert loads.amplitude_value(step, 1.0) == 3.0
    spec = study([], amplitudes=[RAMP, STEP])
    assert loads.find_amplitude(spec, "step") == step
    with pytest.raises(InputError) as err:
        loads.find_amplitude(spec, "missing")
    assert err.value.code == "unknown_amplitude"


def test_amplitude_integral_is_exact():
    ramp, step = Amplitude(**RAMP), Amplitude(**STEP)
    cases = [
        (ramp, 0.0, 2.0, 1.0), (ramp, 0.0, 4.0, 2.5), (ramp, 1.0, 3.0, 0.75 + 0.875), (ramp, 4.0, 6.0, 1.0), (ramp, -3.0, 1.0, 0.25),
        (step, 0.0, 1.0, 1.0),  # ends on the jump: the value before it counts
        (step, 1.0, 2.0, 3.0), (step, 0.5, 1.5, 0.5 + 1.5),
    ]
    for history, start, end, want in cases:
        assert loads.amplitude_integral(history, start, end) == pytest.approx(want, rel=1e-14), (history.name, start, end)
    swing = Amplitude(name="swing", points=[(0.0, 1.0), (2.0, -3.0)])  # crosses zero at t = 0.5
    assert loads.amplitude_integral(swing, 0.0, 2.0) == pytest.approx(-2.0, rel=1e-14)
    assert loads.amplitude_integral(swing, 0.0, 2.0, magnitude=True) == pytest.approx(0.25 + 2.25, rel=1e-14)


@pytest.mark.parametrize("time, factor", [(0.0, 0.0), (0.5, 0.25), (3.0, 0.75), (None, 1.0)])
def test_a_temperature_change_follows_its_amplitude(two_bodies, time, factor):
    mats = {1: STEEL, 2: ALU}
    load = {"kind": "temperature_change", "delta": 60.0}
    full = loads.assemble_loads(two_bodies, study([load]), mats)
    assert np.abs(full - loads.thermal_load_vector(two_bodies, mats, 60.0)).max() <= RTOL * np.abs(full).max()
    spec = study([{**load, "amplitude": "ramp"}], amplitudes=[RAMP])
    got = loads.assemble_loads(two_bodies, spec, mats, time=time)
    assert np.abs(got - factor * full).max() <= RTOL * np.abs(full).max()
    assert np.array_equal(loads.uniform_temperature_change(two_bodies, spec, time=time), np.full(two_bodies.n_tets, factor * 60.0))
    # without an amplitude the change is there in full at any time
    assert np.array_equal(loads.assemble_loads(two_bodies, study([load]), mats, time=time), full)


def test_bodies_ramp_separately_and_add_to_a_nodal_field(two_bodies):
    mats = {1: STEEL, 2: ALU}
    spec = study(
        [
            {"kind": "temperature_change", "bodies": ids(1), "delta": 40.0, "amplitude": "ramp"},
            {"kind": "temperature_change", "bodies": ids(2), "delta": -10.0, "amplitude": "step"},
            {"kind": "temperature_change", "delta": 5.0},
        ],
        amplitudes=[RAMP, STEP],
    )
    body_1 = two_bodies.body_tets(1)
    for time, in_1, in_2 in ((0.0, 5.0, -5.0), (1.0, 25.0, -25.0), (3.0, 35.0, -25.0)):
        want = np.full(two_bodies.n_tets, in_2)
        want[body_1] = in_1
        assert np.allclose(loads.uniform_temperature_change(two_bodies, spec, time=time), want, rtol=1e-14)
        field = np.linspace(-20.0, 80.0, two_bodies.n_nodes)
        got = loads.assemble_loads(two_bodies, spec, mats, time=time, delta_t_nodal=field)
        expect = loads._thermal(two_bodies, mats, field, want, None)
        assert np.abs(got - expect).max() <= RTOL * np.abs(expect).max()
    assert loads.uniform_temperature_change(two_bodies, study([{"kind": "gravity"}])) is None


def test_quadrature_degrees_reach_the_integrals(curved):
    mats = {1: STEEL}
    force = {"kind": "force", "faces": ids(2), "vector": (1.0e3, 0.0, -2.0e3)}
    pressure = {"kind": "pressure", "faces": ids(2), "magnitude": 1.0e5}
    gravity, heat = {"kind": "gravity"}, {"kind": "temperature_change", "delta": 80.0}

    def close(a, b):
        return np.abs(a - b).max() <= RTOL * np.abs(b).max()

    def assemble(load, **degrees):
        return loads.assemble_loads(curved, study([load]), mats, **degrees)

    coarse = assemble(force, surface_degree=2)
    assert close(coarse, loads.force_vector(curved, 2, force["vector"], degree=2)) and not close(coarse, assemble(force))
    coarse = assemble(pressure, surface_degree=2)
    assert close(coarse, loads.pressure_vector(curved, 2, 1.0e5, degree=2)) and not close(coarse, assemble(pressure))
    coarse = assemble(gravity, body_degree=2)
    assert close(coarse, loads.gravity_vector(curved, mats, (0.0, 0.0, -9.80665), degree=2)) and not close(coarse, assemble(gravity))
    fine = assemble(heat, thermal_degree=5)
    assert close(fine, loads.thermal_load_vector(curved, mats, 80.0, degree=5)) and not close(fine, assemble(heat))
