"""Preflight: a well-posed study passes; each check fires, with the right status, on a study built to break it."""

from __future__ import annotations

import numpy as np
import pytest

from fea.core.geometry import FacesById, FacesByPlane
from fea.core.materials import Material, get_material
from fea.core.mesh import TET_FACES, Mesh
from fea.core.results import Check
from fea.core.study import (
    Amplitude,
    BucklingOptions,
    Contact,
    Convection,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    HeatFlow,
    MaterialAssignment,
    ModalOptions,
    NonlinearOptions,
    PressureLoad,
    StudySpec,
    TemperatureChange,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies import preflight
from fea.studies.preflight import PreflightLimits, blocking, check_study

# box_mesh face ids: x0 1, x1 2, y0 3, y1 4, z0 5, z1 6
BAR = (0.2, 0.02, 0.02)
BAR_DIV = (10, 2, 2)


def F(*ids):
    return FacesById(ids=list(ids))


def bar_mesh():
    return box_mesh(BAR, BAR_DIV)


def bar_study(**kw) -> StudySpec:
    """A cantilever bar: fixed at x = 0, 100 N down at x = 200 mm; aluminum. Nominal stress 15 MPa."""
    base = dict(name="bar", type="static", materials=[MaterialAssignment(material="aluminum_6061_t6")],
                supports=[Fixed(faces=F(1))], loads=[ForceLoad(faces=F(2), vector=(0, 0, -100))])
    base.update(kw)
    return StudySpec(**base)


def problems(checks):
    return {(c.name, c.status) for c in checks if c.status in ("warn", "fail")}


def named(checks, name):
    out = [c for c in checks if c.name == name]
    assert out, f"no '{name}' check in {[(c.name, c.status) for c in checks]}"
    return out


def two_box_mesh(gap: float = 0.0, conformal: bool = False) -> Mesh:
    """Two unit boxes side by side along X. Faces of body 2 are 7..12. Conformal: one mesh, shared nodes."""
    if conformal:
        m = box_mesh((2.0, 1.0, 1.0), (4, 2, 2))
        cent = m.nodes[m.tets[:, :4]].mean(axis=1)
        m.tet_body = np.where(cent[:, 0] < 1.0, 1, 2).astype(np.int32)
        return m
    a = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    b = box_mesh((1.0, 1.0, 1.0), (2, 2, 2), origin=(1.0 + gap, 0.0, 0.0), body=2)
    n = a.n_nodes
    return Mesh(nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + n]),
                tet_body=np.concatenate([a.tet_body, b.tet_body]), tris=np.vstack([a.tris, b.tris + n]),
                tri_face=np.concatenate([a.tri_face, b.tri_face + 6]),
                tri_tet=np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]),
                tri_local=np.concatenate([a.tri_local, b.tri_local]))


def custom(**kw) -> Material:
    base = dict(name="custom", youngs_modulus=70e9, poisson_ratio=0.3, density=2700.0, yield_strength=250e6)
    base.update(kw)
    return Material(**base)


# ------------------------------------------------------------------------------------------- baseline
def test_well_posed_static_has_no_failures_or_warnings():
    checks = check_study(bar_study(), mesh=bar_mesh())
    assert problems(checks) == set()
    assert not blocking(checks)
    assert named(checks, "rigid_body_free")[0].status == "pass"
    res = named(checks, "load_resultant")[0]
    assert res.status == "info" and res.value == pytest.approx(100.0)
    assert "10 N·m in +Y" in res.message  # 100 N at 100 mm from the centroid


def test_every_message_has_a_hint_when_it_is_a_problem():
    s = bar_study(supports=[], loads=[ForceLoad(faces=F(99), vector=(0, 0, 0))])
    for c in check_study(s, mesh=bar_mesh()):
        if c.status in ("warn", "fail"):
            assert c.hint, c.name
            assert c.to_check().message.endswith(c.hint)


def test_plain_check_keeps_the_hint_and_the_item():
    c = named(check_study(bar_study(loads=[ForceLoad(faces=F(99), vector=(0, 0, -1))]), mesh=bar_mesh()), "unknown_face")[0]
    plain = c.to_check()
    assert type(plain) is Check and plain.status == "fail" and plain.kind == "gate"
    assert plain.details == {"hint": c.hint, "subject": "loads[0]", "faces": [99]}
    assert Check.model_validate_json(plain.model_dump_json()) == plain


# ---------------------------------------------------------------------------------------- completeness
def test_no_supports_fails_static_but_is_a_note_for_modal():
    checks = check_study(bar_study(supports=[]), mesh=bar_mesh())
    assert named(checks, "supports_present")[0].status == "fail"
    modal = check_study(bar_study(type="modal", supports=[], loads=[]), mesh=bar_mesh())
    assert named(modal, "supports_present")[0].status == "info"
    assert not blocking(modal)


def test_no_loads_fails():
    checks = check_study(bar_study(loads=[]), mesh=bar_mesh())
    assert problems(checks) == {("loads_present", "fail")}


def test_prescribed_displacement_counts_as_a_load():
    s = bar_study(loads=[], supports=[Fixed(faces=F(1)), Displacement(faces=F(2), uz="-1 mm")])
    assert problems(check_study(s, mesh=bar_mesh())) == set()


def test_buckling_needs_a_reference_load():
    checks = check_study(bar_study(type="buckling", loads=[]), mesh=bar_mesh())
    assert problems(checks) == {("reference_load_present", "fail")}


def test_steady_thermal_with_only_heat_input_has_no_steady_state():
    s = bar_study(type="thermal", supports=[], loads=[], thermal=[HeatFlow(faces=F(2), power="5 W")])
    checks = check_study(s, mesh=bar_mesh())
    assert problems(checks) == {("thermal_level_fixed", "fail")}
    # the same heat input with convection is well posed
    s2 = s.model_copy(update={"thermal": [HeatFlow(faces=F(2), power="5 W"),
                                          Convection(faces=F(3, 4, 5, 6), coefficient=10.0, ambient_temperature="20 degC")]})
    assert problems(check_study(s2, mesh=bar_mesh())) == set()
    # transient: the initial temperature sets the level, so heat input alone is fine
    s3 = s.model_copy(update={"thermal_options": ThermalOptions(transient=True), "transient": TransientOptions(duration=10.0)})
    assert problems(check_study(s3, mesh=bar_mesh())) == set()


def test_thermal_without_conditions_and_trivial_thermal():
    s = bar_study(type="thermal", supports=[], loads=[])
    assert ("thermal_conditions_present", "fail") in problems(check_study(s, mesh=bar_mesh()))
    s2 = s.model_copy(update={"thermal": [Convection(faces=F(3), coefficient=10.0, ambient_temperature="20 degC")]})
    checks = check_study(s2, mesh=bar_mesh())
    assert problems(checks) == {("thermal_trivial", "warn")}
    assert "20 °C" in named(checks, "thermal_trivial")[0].message
    # in a thermal stress study a uniform temperature away from the stress-free one is a real load, so only a note
    hot = bar_study(type="thermal_stress", loads=[], thermal=[FixedTemperature(faces=F(1), temperature="120 degC")])
    c = named(check_study(hot, mesh=bar_mesh()), "thermal_trivial")[0]
    assert c.status == "info" and "+100 K" in c.message
    cold = bar_study(type="thermal_stress", loads=[], thermal=[FixedTemperature(faces=F(1), temperature="20 degC")])
    assert named(check_study(cold, mesh=bar_mesh()), "thermal_trivial")[0].status == "warn"


def test_transient_thermal_needs_time_options():
    s = bar_study(type="thermal", supports=[], loads=[], thermal_options=ThermalOptions(transient=True),
                  thermal=[FixedTemperature(faces=F(1), temperature="80 degC")])
    assert problems(check_study(s, mesh=bar_mesh())) == {("time_options_present", "fail")}


def test_thermal_stress_needs_a_temperature_source():
    s = bar_study(type="thermal_stress", loads=[])
    assert problems(check_study(s, mesh=bar_mesh())) == {("thermal_source_present", "fail")}


# ------------------------------------------------------------------------------------------ materials
def test_material_missing_overlap_and_unknown():
    m = two_box_mesh(gap=0.5)
    base = dict(name="two", type="static", supports=[Fixed(faces=F(1)), Fixed(faces=F(7))],
                loads=[ForceLoad(faces=F(2), vector=(0, 0, -10)), ForceLoad(faces=F(8), vector=(0, 0, -10))])
    one = StudySpec(materials=[MaterialAssignment(bodies={"by": "id", "ids": [1]}, material="steel")], **base)
    c = named(check_study(one, mesh=m), "material_missing")[0]
    assert c.status == "fail" and "Body 2" in c.message
    both = StudySpec(materials=[MaterialAssignment(material="steel"),
                                MaterialAssignment(bodies={"by": "id", "ids": [2]}, material="copper")], **base)
    c = named(check_study(both, mesh=m), "material_overlap")[0]
    assert c.status == "fail" and "body 2" in c.message and c.subject == "materials[1]"
    bad = bar_study(materials=[MaterialAssignment(material="unobtanium")])
    c = named(check_study(bad, mesh=bar_mesh()), "material_unknown")[0]
    assert c.status == "fail" and "unobtanium" in c.message
    none = bar_study(materials=[])
    assert named(check_study(none, mesh=bar_mesh()), "material_missing")[0].status == "fail"


@pytest.mark.parametrize("study_kw, prop", [
    (dict(type="thermal", supports=[], loads=[], thermal=[FixedTemperature(faces=F(1), temperature=350.0),
                                                          Convection(faces=F(2), coefficient=10.0, ambient_temperature=293.15)]),
     "thermal conductivity"),
    (dict(type="thermal_stress", loads=[], thermal=[FixedTemperature(faces=F(1), temperature=350.0),
                                                    Convection(faces=F(2), coefficient=10.0, ambient_temperature=293.15)]),
     "thermal expansion coefficient"),
    (dict(loads=[TemperatureChange(delta="50 K")]), "thermal expansion coefficient"),
])
def test_material_property_missing(study_kw, prop):
    mat = custom(conductivity=None if prop == "thermal conductivity" else 150.0)
    s = bar_study(materials=[MaterialAssignment(material=mat)], **study_kw)
    c = [c for c in check_study(s, mesh=bar_mesh()) if c.name == "material_property_missing"]
    assert c and c[0].status == "fail" and prop in c[0].message and "'custom'" in c[0].message


def test_transient_thermal_needs_specific_heat():
    mat = custom(conductivity=150.0)
    s = bar_study(type="thermal", supports=[], loads=[], materials=[MaterialAssignment(material=mat)],
                  thermal=[FixedTemperature(faces=F(1), temperature=350.0)],
                  thermal_options=ThermalOptions(transient=True), transient=TransientOptions(duration=5.0))
    c = named(check_study(s, mesh=bar_mesh()), "material_property_missing")
    assert c[0].status == "fail" and "specific heat" in c[0].message


def test_implausible_modulus_is_flagged_as_a_unit_slip():
    s = bar_study(materials=[MaterialAssignment(material=custom(youngs_modulus=200.0, yield_strength=None))])
    c = named(check_study(s, mesh=bar_mesh()), "material_plausible")
    msg = " ".join(x.message for x in c)
    assert all(x.status == "warn" for x in c)
    assert "200 Pa" in msg and "200 GPa" in msg and "1e+05 Pa" not in msg


def test_library_material_is_noted_as_generic():
    c = named(check_study(bar_study(), mesh=bar_mesh()), "material_generic")[0]
    assert c.status == "info" and "aluminum 6061-T6" in c.message


def test_plasticity_without_yield_data():
    mat = custom(yield_strength=None)
    s = bar_study(type="nonlinear_static", materials=[MaterialAssignment(material=mat)])
    # a warning, not a refusal: every engine runs it elastically, with the numbers of plasticity off (test_preflight_engines.py)
    c = named(check_study(s, mesh=bar_mesh()), "material_plastic_data")[0]
    assert c.status == "warn" and "'custom'" in c.message and "the run is elastic" in c.message
    assert c.subject == "nonlinear.plasticity" and "set nonlinear.plasticity to false" in c.hint
    off = s.model_copy(update={"nonlinear": s.nonlinear.model_copy(update={"plasticity": False})})
    assert "material_plastic_data" not in {c.name for c in check_study(off, mesh=bar_mesh())}


# ----------------------------------------------------------------------------------- conflicts, loads
def test_load_on_a_fixed_face_does_nothing():
    s = bar_study(loads=[ForceLoad(faces=F(1), vector=(0, 0, -100))])
    checks = check_study(s, mesh=bar_mesh())
    c = named(checks, "load_on_support")[0]
    assert c.status == "warn" and "loads[0]" in c.message and "supports[0] (fixed)" in c.message
    assert c.value == pytest.approx(1.0)
    assert named(checks, "loads_effective")[0].status == "fail"


def test_force_partly_into_a_frictionless_face():
    # face 6 (z1) slides in its plane; a 45 degree force: the Z half goes into the support
    s = bar_study(supports=[Fixed(faces=F(1)), Frictionless(faces=F(6))],
                  loads=[ForceLoad(faces=F(6), vector=(100, 0, -100))])
    c = named(check_study(s, mesh=bar_mesh()), "load_on_support")[0]
    assert c.value == pytest.approx(np.sqrt(0.5), rel=1e-9)


def test_two_supports_disagree_on_shared_nodes():
    s = bar_study(supports=[Fixed(faces=F(1)), Displacement(faces=F(3), ux="1 mm")])
    c = named(check_study(s, mesh=bar_mesh()), "support_conflict")[0]
    assert c.status == "fail" and "supports[0]" in c.message and "supports[1]" in c.message
    assert "5 shared nodes" in c.message  # the x = 0 edge of face y0: 3 corner + 2 mid-edge nodes
    # agreeing values on the same edge are fine
    ok = bar_study(supports=[Fixed(faces=F(1)), Displacement(faces=F(3), ux=0.0), Frictionless(faces=F(5))])
    assert not [c for c in check_study(ok, mesh=bar_mesh()) if c.name == "support_conflict"]
    # without a mesh, only the same face listed twice can be compared
    same = bar_study(supports=[Fixed(faces=F(1)), Displacement(faces=F(1), uy="0.5 mm")])
    assert named(check_study(same), "support_conflict")[0].status == "fail"


def test_load_on_a_face_the_mesh_does_not_have():
    s = bar_study(loads=[ForceLoad(faces=F(2), vector=(0, 0, -100)), ForceLoad(faces=F(17), vector=(0, 0, -1))])
    c = named(check_study(s, mesh=bar_mesh()), "unknown_face")[0]
    assert c.status == "fail" and c.subject == "loads[1]" and "face 17" in c.message and c.faces == [17]


def test_contact_between_faces_of_one_body_and_overlapping_sides():
    s = bar_study(contacts=[Contact(faces_a=F(1), faces_b=F(2))])
    assert named(check_study(s, mesh=bar_mesh()), "contact_same_body")[0].status == "fail"
    s2 = bar_study(contacts=[Contact(faces_a=F(3), faces_b=F(3))])
    assert named(check_study(s2, mesh=bar_mesh()), "contact_overlap")[0].status == "fail"


def test_sliding_contact_in_a_linear_study_and_frictional_without_friction():
    m = two_box_mesh(gap=0.0)
    s = StudySpec(name="pair", type="static", materials=[MaterialAssignment(material="steel")],
                  supports=[Fixed(faces=F(1)), Fixed(faces=F(8))], loads=[ForceLoad(faces=F(6), vector=(0, 0, -10))],
                  contacts=[Contact(kind="frictional", faces_a=F(2), faces_b=F(7))])
    checks = check_study(s, mesh=m)
    c, = named(checks, "contact_kind_fit")  # friction 0; the sliding contact itself is no longer a warning that it may be
    assert c.status == "warn" and "friction coefficient of 0" in c.message  # 'treated as bonded': every engine refuses it
    refused, = named(checks, "backend_support")
    assert refused.status == "fail" and refused.final and refused.subject == "contacts[0]" and "nonlinear_static" in refused.hint


def test_loads_that_cancel():
    sup = [Frictionless(faces=F(3)), Frictionless(faces=F(5)), Displacement(faces=F(6), ux=0.0)]
    s = bar_study(supports=sup, loads=[ForceLoad(faces=F(2), vector=(500, 0, 0)), ForceLoad(faces=F(1), vector=(-500, 0, 0))])
    checks = check_study(s, mesh=bar_mesh())
    assert problems(checks) == {("loads_cancel", "warn")}
    assert "net moment" in named(checks, "loads_cancel")[0].message


def test_pressure_over_the_whole_surface_only_squeezes():
    s = bar_study(supports=[Fixed(faces=F(1))], loads=[PressureLoad(faces=F(1, 2, 3, 4, 5, 6), magnitude="1 MPa")])
    c = named(check_study(s, mesh=bar_mesh()), "pressure_closed_surface")[0]
    assert c.status == "warn" and c.value < 1e-9


@pytest.mark.parametrize("force, name", [(1e9, "load_magnitude"), (1e-6, "load_magnitude")])
def test_force_magnitude_far_off(force, name):
    checks = check_study(bar_study(loads=[ForceLoad(faces=F(2), vector=(0, 0, -force))]), mesh=bar_mesh())
    c = named(checks, name)[0]
    assert c.status == "warn" and "M = F·a" in c.message
    assert ("too large" in c.message) == (force > 1)


def test_nominal_stress_beyond_yield_suggests_nonlinear():
    # steel cantilever: sigma = 6 F L / (b h^2) = 6 * 3333 * 0.2 / (0.02 * 0.02^2) = 500 MPa, 2x yield
    s = bar_study(materials=[MaterialAssignment(material="steel")], loads=[ForceLoad(faces=F(2), vector=(0, 0, -3333.3))])
    checks = check_study(s, mesh=bar_mesh())
    assert problems(checks) == {("beyond_yield", "warn")}
    c = named(checks, "beyond_yield")[0]
    assert c.value == pytest.approx(2.0, rel=1e-3)
    assert "500 MPa" in c.message
    # the same load in a nonlinear study with plasticity is what that study is for
    nl = s.model_copy(update={"type": "nonlinear_static"})
    assert ("beyond_yield", "warn") not in problems(check_study(nl, mesh=bar_mesh()))


def test_large_deflection_of_a_thin_strip():
    # 200 x 20 x 2 mm aluminum strip, 1 N at the tip: delta = F L^3 / (3 E I) = 2.90 mm, 1.45x the 2 mm depth
    m = box_mesh((0.2, 0.02, 0.002), (100, 10, 2))
    s = bar_study(loads=[ForceLoad(faces=F(2), vector=(0, 0, -1.0))])
    checks = check_study(s, mesh=m)
    assert problems(checks) == {("large_deflection", "warn")}
    c = named(checks, "large_deflection")[0]
    I = 0.02 * 0.002**3 / 12
    assert c.value == pytest.approx(1.0 * 0.2**3 / (3 * 68.9e9 * I) / 0.002, rel=1e-6)


def test_slender_column_under_compression_suggests_buckling():
    # 10 x 10 x 500 mm aluminum column, fixed at the bottom, 200 N down on top: Euler (K = 2) = 566 N
    m = box_mesh((0.01, 0.01, 0.5), (2, 2, 60))
    s = bar_study(supports=[Fixed(faces=F(5))], loads=[ForceLoad(faces=F(6), vector=(0, 0, -200))])
    checks = check_study(s, mesh=m)
    assert problems(checks) == {("buckling_risk", "warn")}
    euler = np.pi**2 * 68.9e9 * (0.01**4 / 12) / (2 * 0.5) ** 2
    assert named(checks, "buckling_risk")[0].value == pytest.approx(200 / euler, rel=1e-9)
    # pulling instead of pushing: no warning
    pull = s.model_copy(update={"loads": [ForceLoad(faces=F(6), vector=(0, 0, 200))]})
    assert problems(check_study(pull, mesh=m)) == set()
    # a buckling study with that pulling load cannot buckle
    b = pull.model_copy(update={"type": "buckling"})
    assert problems(check_study(b, mesh=m)) == {("buckling_load_direction", "warn")}


def test_temperature_load_without_expansion_and_its_estimate():
    s = bar_study(loads=[TemperatureChange(delta="50 K")])
    checks = check_study(s, mesh=bar_mesh())
    est = named(checks, "thermal_stress_estimate")[0]
    assert est.status == "info" and est.value == pytest.approx(68.9e9 * 23.6e-6 * 50)
    nox = s.model_copy(update={"materials": [MaterialAssignment(material=custom())]})
    assert ("material_property_missing", "fail") in problems(check_study(nox, mesh=bar_mesh()))


# ------------------------------------------------------------------------------------- units and scale
def test_part_size_suggests_a_unit_slip():
    big = box_mesh((200.0, 20.0, 20.0), (10, 2, 2))
    s = bar_study(loads=[ForceLoad(faces=F(2), vector=(0, 0, -1e9))])
    c = named(check_study(s, mesh=big), "part_size")[0]
    assert c.status == "warn" and "millimetres read as metres" in c.message
    tiny = box_mesh((2e-4, 2e-5, 2e-5), (10, 2, 2))
    assert named(check_study(bar_study(loads=[ForceLoad(faces=F(2), vector=(0, 0, -1e-4))]), mesh=tiny),
                 "part_size")[0].status == "warn"


def test_pressure_gravity_temperature_and_film_values():
    s = bar_study(loads=[ForceLoad(faces=F(2), vector=(0, 0, -100)), PressureLoad(faces=F(6), magnitude=5.0),
                         Gravity(acceleration=(0, 0, -9810.0))], reference_temperature=20.0)
    checks = check_study(s, mesh=bar_mesh())
    assert {"pressure_magnitude", "gravity_magnitude", "temperature_plausible"} <= {n for n, _ in problems(checks)}
    assert "5 MPa" in named(checks, "pressure_magnitude")[0].message
    assert "20 degC" in named(checks, "temperature_plausible")[0].message
    th = bar_study(type="thermal", supports=[], loads=[],
                   thermal=[HeatFlow(faces=F(2), power=5.0), Convection(faces=F(3), coefficient=1e7, ambient_temperature=293.15)])
    assert named(check_study(th, mesh=bar_mesh()), "film_coefficient_range")[0].status == "warn"


# ------------------------------------------------------------------------------------------------ mesh
def test_coarse_loaded_face():
    coarse = box_mesh(BAR, (10, 1, 1))  # 2 triangles on each end face
    c = named(check_study(bar_study(), mesh=coarse), "face_mesh_density")[0]
    assert c.status == "warn" and c.value == 2 and c.faces == [1, 2]


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_elements_through_the_wall_are_measured(layers):
    pytest.importorskip("fea.mesh.thickness")
    m = box_mesh((0.06, 0.06, 0.004), (15 * layers, 15 * layers, layers))  # a 4 mm plate, 1 to 3 cubes thick
    checks = check_study(bar_study(), mesh=m)
    found = [c for c in checks if c.name == "elements_through_thickness"]
    if layers >= 2:
        assert not found
        return
    c = found[0]
    assert c.status == "warn" and c.value == pytest.approx(1.0, rel=1e-9) and c.limit == 2.0
    assert "4 mm thick" in c.message and "has 1 element through it" in c.message
    assert {5, 6} <= set(c.faces)
    # temperatures alone do not bend: no wall check in a thermal study
    th = bar_study(type="thermal", supports=[], loads=[], thermal=[FixedTemperature(faces=F(1), temperature=350.0)])
    assert not [c for c in check_study(th, mesh=m) if c.name == "elements_through_thickness"]


def test_walls_of_two_joined_bodies_are_measured_one_by_one():
    pytest.importorskip("fea.mesh.thickness")
    m = box_mesh((0.06, 0.06, 0.012), (15, 15, 3))  # three 4 mm layers of cells
    z = m.nodes[m.tets[:, :4]].mean(axis=1)[:, 2]
    m.tet_body = np.where(z > 0.008, 2, 1).astype(np.int32)  # body 2 is the top layer: one element thick
    c = named(check_study(bar_study(), mesh=m), "elements_through_thickness")[0]
    assert "of body 2" in c.message and "4 mm thick" in c.message and c.value == pytest.approx(1.0, rel=1e-9)


def test_mesh_quality_gate_is_passed_on():
    pytest.importorskip("fea.mesh.quality")
    good = named(check_study(bar_study(), mesh=bar_mesh()), "mesh.jacobian")[0]
    assert good.status == "pass"
    m = bar_mesh()
    m.nodes[m.tets[0, 4]] += (0.0, 0.03, 0.03)  # drag one mid-edge node through the element
    c = named(check_study(bar_study(), mesh=m), "mesh.jacobian")[0]
    assert c.status == "fail" and c.hint and c in blocking(check_study(bar_study(), mesh=m))


def l_mesh() -> Mesh:
    """An L of 20 mm square arms, 60 mm long along X and Z; sharp inside corner along Y at x = z = 20 mm.

    Faces: x0 1, x = 60 mm 2, y0 3, y1 4, z0 5, z = 60 mm 6, inside faces x = 20 mm 7 and z = 20 mm 8.
    """
    b = box_mesh((0.06, 0.02, 0.06), (6, 2, 6))
    c = b.nodes[b.tets[:, :4]].mean(axis=1)
    tets = b.tets[~((c[:, 0] > 0.02) & (c[:, 2] > 0.02))]
    used, tets = np.unique(tets, return_inverse=True)
    nodes, tets = b.nodes[used], tets.reshape(-1, 10)
    tris = tets[:, TET_FACES].reshape(-1, 6)
    _, inv, count = np.unique(np.sort(tris[:, :3], axis=1), axis=0, return_inverse=True, return_counts=True)
    outer = np.flatnonzero(count[inv.ravel()] == 1)
    x = nodes[tris[outer]]
    face = np.zeros(len(outer), dtype=np.int32)
    for fid, axis, at in ((7, 0, 0.02), (8, 2, 0.02), (1, 0, 0.0), (2, 0, 0.06), (3, 1, 0.0), (4, 1, 0.02), (5, 2, 0.0), (6, 2, 0.06)):
        face[np.isclose(x[:, :, axis], at).all(axis=1)] = fid
    assert face.all()
    return Mesh(nodes=nodes, tets=tets, tet_body=np.ones(len(tets), dtype=np.int32), tris=tris[outer], tri_face=face,
                tri_tet=outer // 4, tri_local=outer % 4)


def test_sharp_inside_corner_on_and_off_the_load_path():
    pytest.importorskip("fea.fem.error")
    m = l_mesh()
    # held at the top of one arm, loaded at the end of the other: the load turns the corner
    s = bar_study(supports=[Fixed(faces=F(6))], loads=[ForceLoad(faces=F(2), vector=(0, 0, -10))])
    c = named(check_study(s, mesh=m), "sharp_inside_corner")[0]
    assert c.status == "warn" and c.faces == [7, 8]
    assert "between the supports and the loads" in c.message and "near (20, 10, 20) mm" in c.message
    # held along the bottom, loaded at the end of the same arm: the corner is off to the side
    aside = bar_study(supports=[Fixed(faces=F(5))], loads=[ForceLoad(faces=F(2), vector=(0, 0, -10))])
    c = named(check_study(aside, mesh=m), "sharp_inside_corner")[0]
    assert c.status == "info" and c.kind == "note"
    # frequencies converge despite the corner, and a box has no inside corner
    modal = bar_study(type="modal", loads=[], supports=[Fixed(faces=F(6))])
    assert not [c for c in check_study(modal, mesh=m) if c.name == "sharp_inside_corner"]
    assert not [c for c in check_study(bar_study(), mesh=bar_mesh()) if c.name == "sharp_inside_corner"]


def test_checks_of_a_missing_engine_are_skipped(monkeypatch):
    real = preflight.importlib.import_module

    def without(name, *args):
        if name in ("fea.mesh.quality", "fea.mesh.thickness", "fea.fem.error"):
            raise ImportError(name)
        return real(name, *args)

    monkeypatch.setattr(preflight.importlib, "import_module", without)
    checks = check_study(bar_study(), mesh=l_mesh())
    assert not [c for c in checks if c.name.startswith("mesh.") or c.name in ("sharp_inside_corner", "elements_through_thickness")]
    assert named(checks, "rigid_body_free")[0].status == "pass"


def test_explicit_dynamic_step_count():
    s = bar_study(type="dynamic", transient=TransientOptions(duration=100.0, scheme="explicit"))
    m = bar_mesh()
    c = named(check_study(s, mesh=m), "explicit_step_count")[0]
    # cells 20 x 10 x 10 mm cut into 6 tets of volume 333.3 mm^3; largest face half of 10 mm x the 24.49 mm diagonal
    # or half of 20 mm x 14.14 mm, so the smallest height is 3 * 333.3 / 141.4 = 7.07 mm
    height = 3 * (20 * 10 * 10 / 6) / (0.5 * 20 * np.hypot(10, 10)) * 1e-3
    al = get_material("aluminum_6061_t6")
    speed = np.sqrt(al.youngs_modulus * (1 - al.poisson_ratio) / (al.density * (1 + al.poisson_ratio) * (1 - 2 * al.poisson_ratio)))
    assert c.value == pytest.approx(100.0 / (0.177 * height / speed), rel=1e-9)
    # the same step the CalculiX path expects
    ccx = pytest.importorskip("fea.ccx.steps_nonlinear")
    assert c.value == pytest.approx(100.0 / ccx.explicit_increment_estimate(m, {1: al}), rel=1e-9)
    slow = s.model_copy(update={"transient": TransientOptions(duration=0.001, scheme="explicit")})
    assert not [c for c in check_study(slow, mesh=m) if c.name == "explicit_step_count"]


def test_dynamic_load_without_a_history_is_a_sudden_load():
    s = bar_study(type="dynamic", transient=TransientOptions(duration=0.1))
    checks = check_study(s, mesh=bar_mesh())
    assert problems(checks) == {("sudden_load", "warn")}
    c = named(checks, "sudden_load")[0]
    assert c.subject == "loads[0]" and "twice the static" in c.message
    stated = bar_study(type="dynamic", transient=TransientOptions(duration=0.1), amplitudes=[Amplitude(name="step", points=[(0, 1), (0.1, 1)])],
                       loads=[ForceLoad(faces=F(2), vector=(0, 0, -100), amplitude="step")])
    assert problems(check_study(stated, mesh=bar_mesh())) == set()


def test_amplitude_tables_and_explicit_damping():
    def event(points, **transient):
        return bar_study(type="dynamic", transient=TransientOptions(duration=0.1, **transient),
                         amplitudes=[Amplitude(name="hit", points=points)],
                         loads=[ForceLoad(faces=F(2), vector=(0, 0, -100), amplitude="hit")])

    for points in ([], [(0.0, 0.0), (0.05, 1.0), (0.05, 0.0)], [(-0.01, 0.0), (0.1, 1.0)]):
        c = named(check_study(event(points), mesh=bar_mesh()), "amplitude_points")[0]
        assert c.status == "fail" and c.subject == "amplitudes[0]" and "'hit'" in c.message
    # milliseconds typed as seconds: the load history outlasts the event
    c = named(check_study(event([(0.0, 0.0), (5.0, 1.0)]), mesh=bar_mesh()), "amplitude_points")[0]
    assert c.status == "warn" and "never applied" in c.message
    # stiffness damping in an explicit event: the in-house engine takes it, CalculiX's explicit scheme does not
    damped = event([(0.0, 0.0), (0.1, 1.0)], scheme="explicit", rayleigh_beta=1e-6)
    assert not [c for c in check_study(damped, mesh=bar_mesh()) if "rayleigh_beta" in c.message and c.status in ("fail", "warn")]
    on_ccx = damped.model_copy(update={"solver": damped.solver.model_copy(update={"backend": "ccx"})})
    c = [c for c in named(check_study(on_ccx, mesh=bar_mesh()), "transient_options") if "rayleigh_beta" in c.message][0]
    assert c.status == "fail" and c.final and "CalculiX" in c.message and "'inhouse'" in c.hint


# -------------------------------------------------------------------------------- study-type mismatch
def test_items_the_study_type_ignores():
    s = bar_study(thermal=[FixedTemperature(faces=F(1), temperature=350.0)])
    c = named(check_study(s, mesh=bar_mesh()), "ignored_by_study_type")[0]
    assert c.status == "warn" and "thermal[0]" in c.message
    modal = bar_study(type="modal")
    assert named(check_study(modal, mesh=bar_mesh()), "ignored_by_study_type")[0].subject == "loads[0]"


def test_amplitude_in_a_static_study():
    s = bar_study(amplitudes=[Amplitude(name="ramp", points=[(0.0, 0.0), (1.0, 1.0)])],
                  loads=[ForceLoad(faces=F(2), vector=(0, 0, -100), amplitude="ramp")])
    assert problems(check_study(s, mesh=bar_mesh())) == {("amplitude_ignored", "warn")}
    # a steady thermal study has no time axis either; a transient one does
    th = bar_study(type="thermal", supports=[], loads=[], amplitudes=s.amplitudes,
                   thermal=[HeatFlow(faces=F(2), power=5.0, amplitude="ramp"), FixedTemperature(faces=F(1), temperature=300.0)])
    c = named(check_study(th, mesh=bar_mesh()), "amplitude_ignored")[0]
    assert c.status == "warn" and c.subject == "thermal[0]"
    th = th.model_copy(update={"thermal_options": ThermalOptions(transient=True), "transient": TransientOptions(duration=10.0)})
    assert not [c for c in check_study(th, mesh=bar_mesh()) if c.name == "amplitude_ignored"]


def test_option_ranges():
    s = bar_study(type="modal", loads=[], modal=ModalOptions(min_frequency=500.0, max_frequency=100.0))
    assert named(check_study(s, mesh=bar_mesh()), "modal_range")[0].status == "fail"
    s = bar_study(type="nonlinear_static", nonlinear=NonlinearOptions(initial_increment=1e-8))
    assert named(check_study(s, mesh=bar_mesh()), "increment_options")[0].status == "fail"
    s = bar_study(type="quasi_static", transient=TransientOptions(duration=1.0, initial_increment=2.0))
    assert named(check_study(s, mesh=bar_mesh()), "transient_options")[0].status == "fail"
    s = bar_study(type="buckling", buckling=BucklingOptions(n_modes=2))
    assert problems(check_study(s, mesh=bar_mesh())) == set()


# --------------------------------------------------------------------------------------------- selections
def test_unresolved_empty_and_unknown_selections():
    s = bar_study(loads=[ForceLoad(faces=FacesByPlane(normal=(1, 0, 0)), vector=(0, 0, -100))])
    c = named(check_study(s, mesh=bar_mesh()), "unresolved_selector")[0]
    assert c.status == "warn" and "loads[0]" in c.message
    s = bar_study(supports=[Fixed(faces=F())])
    assert named(check_study(s, mesh=bar_mesh()), "empty_selection")[0].status == "fail"
    s = bar_study(loads=[ForceLoad(faces=F(2), vector=(0, 0, -100)), TemperatureChange(bodies={"by": "id", "ids": [3]}, delta=10.0)])
    c = named(check_study(s, mesh=bar_mesh()), "unknown_body")[0]
    assert c.status == "fail" and c.subject == "loads[1]"


def test_without_mesh_or_geometry_the_skipped_checks_are_said():
    checks = check_study(bar_study())
    assert named(checks, "model_not_given")[0].status == "info"
    assert not blocking(checks)


def test_thermal_conflicts():
    s = bar_study(type="thermal", supports=[], loads=[],
                  thermal=[FixedTemperature(faces=F(1), temperature=350.0), FixedTemperature(faces=F(3), temperature=300.0),
                           HeatFlow(faces=F(1), power=2.0)])
    checks = check_study(s, mesh=bar_mesh())
    assert named(checks, "thermal_conflict")[0].status == "fail"
    assert named(checks, "heat_on_fixed_temperature")[0].subject == "thermal[2]"


def test_limits_are_one_reviewable_model():
    lim = PreflightLimits(far_stress_ratio=1e6)
    s = bar_study(loads=[ForceLoad(faces=F(2), vector=(0, 0, -1e9))])
    names = {c.name for c in check_study(s, mesh=bar_mesh(), limits=lim)}
    assert "load_magnitude" in names  # the deflection test still fires: 1e9 N moves the tip kilometres
    assert set(PreflightLimits.model_fields) >= {"far_stress_ratio", "min_face_triangles", "rigid_free_tol"}


def test_check_with_materials_argument():
    mats = {1: get_material("steel")}
    checks = check_study(bar_study(), mesh=bar_mesh(), materials=mats)
    assert problems(checks) == set()


# -------------------------------------------------------------------------------- the remaining small checks
def test_items_that_do_nothing_are_named():
    s = bar_study(supports=[Fixed(faces=F(1)), Displacement(faces=F(3))])
    c = named(check_study(s, mesh=bar_mesh()), "support_empty")[0]
    # blocking: the in-house solver and the CalculiX writer both refuse such a support (empty_support)
    assert c.status == "fail" and c.subject == "supports[1]"
    push = ForceLoad(faces=F(2), vector=(0, 0, -100))
    for nothing in (ForceLoad(faces=F(2), vector=(0, 0, 0)), PressureLoad(faces=F(6), magnitude=0.0), TemperatureChange(delta="0 K")):
        checks = check_study(bar_study(loads=[push, nothing]), mesh=bar_mesh())
        c = named(checks, "zero_load")[0]
        assert c.status == "warn" and c.subject == "loads[1]"
        assert not blocking(checks)


def test_one_material_per_body_and_a_missing_yield_strength():
    assert named(check_study(bar_study(), mesh=bar_mesh()), "material_assigned")[0].status == "pass"
    s = bar_study(materials=[MaterialAssignment(material=custom(yield_strength=None))])
    checks = check_study(s, mesh=bar_mesh())
    assert named(checks, "material_yield_missing")[0].status == "info"
    assert problems(checks) == set()
