"""The in-house path against CalculiX on the same mesh, both through ``run_study``.

Both solve the same discrete problem when the study uses the "calculix" integration preset (4 points for every
matrix, which is what CalculiX does for C3D10), so the two results should differ by what the CalculiX output
files can hold and nothing else. Each field is compared at the precision of the file the CalculiX value was read
from (``step.meta["sources"]``), relative to the largest magnitude of the field:

- ``json`` (11 digits kept): 1e-8. Measured: displacement 3e-11, reaction force 3e-11, frequency 2e-11,
  temperature 9e-14.
- ``dat`` (7 digits): 1e-6. Measured: integration-point stress 2e-7, buckling load factor 3e-9, reaction heat
  4e-8, buckling shapes 1.8e-7 (the pair, as a space) and 7.3e-7 (the third mode), effective mass 4e-8 of the
  total mass.
- ``frd`` (6 digits): 1e-5 for a field CalculiX solved (mode shape: measured 3e-6). Nodal stress, strain and heat
  flux are CalculiX's own extrapolation from the integration points, which carries a factor 0.99999 (noted in
  the CalculiX result), so these get 3e-5 (measured: stress 8e-6, strain 1.1e-5, heat flux 1.0e-5).

Mode shapes. The beam has a square section, so its bending modes come in pairs whose values differ by 1e-3 only
(the mesh is not symmetric, or they would be equal). Inside such a pair the two shapes are not separately
determined to file precision: two solvers that agree on the pair's plane can turn the shapes inside it by their
solve error divided by the gap (measured: 2.6e-6 shape by shape, against 1.8e-7 for the pair as a space), and the
scale and sign of one shape hang on which entry is largest, which is a tie for a shape at 45 degrees. So shapes
are compared as spaces: modes whose values are
within ``CLUSTER_GAP`` of each other form a group, every CalculiX shape of a group is fitted by the in-house
shapes of the same group (least squares: this takes out scale, sign and the turn inside a pair), and what is
left is held to the file precision. Participation is compared as the effective mass summed over a group, which
does not change with the turn either.

One difference is not a file precision: CalculiX's participation factors leave the supported nodes out of the
unit motion; the in-house ones move the whole body (what a base excitation does). See the modal test.

Curved meshes. On flat faces and straight elements every load rule gives the same nodal values. On curved ones
CalculiX's rules (3 points on a face, 4 in an element) give the same total and another split between the nodes
than the engines' better rules, so the "calculix" preset takes CalculiX's rules for the loads CalculiX integrates
itself (pressure, gravity, film, heat flux). Measured on a quarter cylinder, with CalculiX's rules and, in
brackets, with the engines' own: displacement 1.8e-11 (2.4e-5), reaction force 3.2e-11 (5.6e-4), stress at the
points 1.3e-7 (2.6e-4); temperature under a film 1.2e-11 (6.7e-3) and under a heat flux 2.6e-11 (8.1e-5).

Transients. CalculiX's heat step and the in-house backward Euler agree to file precision (temperature rise
9e-10). Its temperature-displacement step does not solve the same heat problem: its temperatures differ from the
heat step by an amount in proportion to the thermal expansion (measured: 2.1e-4 of the rise with steel's 1.2e-5 /K
and a 12 K rise, 2.1e-3 with ten times the expansion, 4e-10 with none), which is the size of the thermal strain.
See ``test_transient_thermal_stress``.
"""

from __future__ import annotations

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.mesh import Mesh
from fea.core.study import (
    Convection,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Gravity,
    HeatFluxLoad,
    InternalHeat,
    MaterialAssignment,
    ModalOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem.assembly import assemble_mass
from fea.studies.run import run_study, supported

pytestmark = pytest.mark.ccx

STEEL = get_material("steel")
MATERIALS = {1: STEEL}

RTOL = {"json": 1e-8, "dat": 1e-6, "frd": 1e-5}
EXTRAPOLATED_RTOL = 3e-5  # frd, plus CalculiX's 0.99999 extrapolation factor
CLUSTER_GAP = 0.01  # modes whose values differ by less than this (relative) are compared as one space
FIT_CONDITION = 10.0  # a fit worse conditioned than this means the two sets of shapes do not span the same space


def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def study(kind: str, **kw) -> StudySpec:
    return StudySpec(name="parity", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                     solver=SolverOptions(integration="calculix"), **kw)


HOLD = [Fixed(faces=faces("x0"))]
STUDIES = {
    "static": study("static", supports=HOLD, loads=[
        ForceLoad(faces=faces("x1"), vector=(0.0, 1000.0, 0.0)), PressureLoad(faces=faces("y1"), magnitude=2.0e4),
        Gravity(acceleration=(0.0, 0.0, -9.81))]),
    "modal": study("modal", supports=HOLD, modal=ModalOptions(n_modes=6)),
    "buckling": study("buckling", supports=HOLD, loads=[PressureLoad(faces=faces("x1"), magnitude=1.0e6)]),
    "thermal": study("thermal", thermal=[
        FixedTemperature(faces=faces("x0"), temperature=400.0),
        Convection(faces=faces("x1"), coefficient=50.0, ambient_temperature=300.0),
        InternalHeat(bodies=BodiesById(ids=[1]), power=20.0)]),
    "thermal_stress": study("thermal_stress", supports=HOLD, thermal=[
        FixedTemperature(faces=faces("x0"), temperature=293.15),
        Convection(faces=faces("x1"), coefficient=200.0, ambient_temperature=343.15)]),
}


@pytest.fixture(scope="module")
def mesh():
    return box_mesh((1.0, 0.1, 0.1), (10, 2, 2))


@pytest.fixture(scope="module")
def pair(mesh):
    """``pair(name)`` -> (CalculiX result, in-house result) of one study, each run once."""
    done: dict[str, tuple] = {}

    def get(name: str):
        if name not in done:
            spec = STUDIES[name]
            done[name] = (run_study(mesh, spec, MATERIALS, backend="ccx", confidence=False),
                          run_study(mesh, spec, MATERIALS, backend="inhouse", confidence=False))
        return done[name]

    return get


def difference(ours, theirs) -> float:
    """Largest difference relative to the largest magnitude of the in-house field."""
    ours, theirs = np.asarray(ours, dtype=float), np.asarray(theirs, dtype=float)
    return float(np.abs(theirs - ours).max() / np.abs(ours).max())


def check_fields(ccx_step, own_step, expected_sources: dict[str, str], extrapolated: tuple[str, ...] = ()) -> dict[str, float]:
    measured = {}
    for name, source in expected_sources.items():
        assert ccx_step.meta["sources"][name] == source, name
        theirs = ccx_step.elem_fields[name] if name in ccx_step.elem_fields else ccx_step.node_fields[name]
        ours = own_step.elem_fields[name] if name in own_step.elem_fields else own_step.node_fields[name]
        measured[name] = difference(ours, theirs)
        assert measured[name] < (EXTRAPOLATED_RTOL if name in extrapolated else RTOL[source]), (name, measured[name])
    return measured


def clusters(values, gap: float = CLUSTER_GAP) -> list[list[int]]:
    """Indices of ascending ``values`` in groups: a value joins the group of its neighbour when they are within ``gap``."""
    groups: list[list[int]] = []
    for index, value in enumerate(values):
        if groups and abs(value - values[index - 1]) < gap * abs(value):
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def shape_difference(theirs: np.ndarray, ours: np.ndarray) -> float:
    """How far the columns of ``theirs`` are from the space spanned by the columns of ``ours`` (same count).

    Each column of ``theirs`` is fitted by the columns of ``ours``; returned is the largest entry left over,
    relative to the largest entry of that column. The fit must be well conditioned: with as many columns on
    both sides, that makes the two spaces the same, not one inside the other.
    """
    fit, *_ = np.linalg.lstsq(ours, theirs, rcond=None)
    assert np.linalg.cond(fit) < FIT_CONDITION, fit
    left = theirs - ours @ fit
    return float((np.abs(left).max(axis=0) / np.abs(theirs).max(axis=0)).max())


def columns(steps, group: list[int]) -> np.ndarray:
    return np.column_stack([steps[i].node_fields["displacement"].ravel() for i in group])


def test_shape_comparison_sees_what_it_should():
    """The comparison ignores scale, sign and a turn inside a pair, and nothing else."""
    rng = np.random.default_rng(7)
    ours = np.linalg.qr(rng.standard_normal((300, 3)))[0]
    pair = ours[:, :2]
    turn = np.array([[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]])
    assert shape_difference(pair @ turn * [-2.5, 0.4], pair) < 1e-12
    assert shape_difference(-3.0 * ours[:, 2:], ours[:, 2:]) < 1e-12
    leak = 1e-4  # a shape with a little of a mode outside the pair in it is not in the pair's space
    assert 0.2 * leak < shape_difference(pair + leak * ours[:, 2:], pair) < 5.0 * leak
    with pytest.raises(AssertionError):  # two shapes that are one shape twice do not span the pair
        shape_difference(np.column_stack([pair[:, 0], 1.0001 * pair[:, 0]]), pair)
    assert clusters([433.28, 433.70, 3675.0]) == [[0, 1], [2]]
    assert clusters([83.83, 83.89, 503.40, 504.36, 752.99, 1299.48]) == [[0, 1], [2, 3], [4], [5]]


def test_both_backends_are_offered(mesh):
    for name, spec in STUDIES.items():
        row = supported(spec, mesh)[spec.type]
        assert {b: c.status for b, c in row.items()} == {"inhouse": "yes", "ccx": "yes"}, name


def test_static_displacement_and_stress(pair):
    ccx, own = pair("static")
    assert ccx.provenance.backend.startswith("ccx") and own.provenance.backend == "inhouse-cpu"
    assert own.provenance.integration_points["stiffness"] == 4
    check_fields(ccx.steps[0], own.steps[0],
                 {"displacement": "json", "reaction_force": "json", "stress_ip": "dat", "stress": "frd", "strain": "frd"},
                 extrapolated=("stress", "strain"))
    assert own.summary["max_displacement"] == pytest.approx(ccx.summary["max_displacement"], rel=RTOL["json"])
    assert own.summary["max_von_mises_ip"] == pytest.approx(ccx.summary["max_von_mises_ip"], rel=RTOL["dat"])
    assert own.summary["strain_energy"] == pytest.approx(ccx.summary["strain_energy"], rel=RTOL["dat"])


def test_modal_frequencies_and_shapes(pair, mesh):
    ccx, own = pair("modal")
    assert len(ccx.steps) == len(own.steps) == 6
    assert all(s.meta["frequency_source"] == "json" for s in ccx.steps)
    assert all(s.meta["sources"]["displacement"] == "frd" for s in ccx.steps)
    ours, theirs = np.array([s.value for s in own.steps]), np.array([s.value for s in ccx.steps])
    assert np.abs(theirs / ours - 1.0).max() < RTOL["json"]
    # both results say why their participation factors differ, for whoever compares them
    assert any("moves the whole body, supported nodes included" in note for note in own.provenance.notes)
    assert any("CalculiX leaves the supported nodes out of the unit motion" in note for note in ccx.provenance.notes)

    mass = assemble_mass(mesh, MATERIALS, rule_points=4)
    moving = np.zeros((mesh.n_dof, 3))  # unit translations of the nodes that are not supported
    for axis in range(3):
        moving[axis::3, axis] = 1.0
    moving.reshape(-1, 3, 3)[mesh.face_nodes([BOX_FACES["x0"]])] = 0.0
    total = MATERIALS[1].density * float(mesh.corner_volumes().sum())  # straight edges: exact
    groups = clusters(list(ours))
    assert groups == [[0, 1], [2, 3], [4], [5]]  # two bending pairs of the square section, torsion, axial
    for group in groups:
        a, b = columns(ccx.steps, group), columns(own.steps, group)
        assert shape_difference(a, b) < RTOL["frd"], group
        # CalculiX's effective masses: the in-house shapes against the unit motion of the unsupported nodes
        theirs_mass = sum(np.array([ccx.steps[i].meta["effective_mass"][k] for k in "xyz"]) for i in group)
        free_only = ((b.T @ (mass @ moving)) ** 2).sum(axis=0)  # the shapes are mass-normalised
        assert np.abs(theirs_mass - free_only).max() < RTOL["dat"] * total, group
    # the in-house factors move the supported nodes too: on this mesh that changes a bending mode's by 1e-4
    first = own.steps[0]
    whole_body = np.abs(first.meta["participation"])
    free_only = np.abs(first.node_fields["displacement"].ravel() @ (mass @ moving))
    assert 1e-5 < np.abs(whole_body - free_only).max() / whole_body.max() < 1e-3


def test_buckling_load_factors_and_shapes(pair):
    ccx, own = pair("buckling")
    modes = [s for s in ccx.steps if s.kind == "buckling_mode"]
    assert [s.kind for s in ccx.steps] == ["static", "buckling_mode", "buckling_mode", "buckling_mode"]
    assert all(s.meta["sources"]["displacement"] == "dat" for s in modes)
    ours, theirs = np.array([s.value for s in own.steps]), np.array([s.value for s in modes])
    assert np.abs(theirs / ours - 1.0).max() < RTOL["dat"]
    groups = clusters(list(ours))
    assert groups == [[0, 1], [2]]  # the square column buckles alike in both planes: a pair, then the next mode
    for group in groups:
        assert shape_difference(columns(modes, group), columns(own.steps, group)) < RTOL["dat"], group
    # the pre-stress run CalculiX reports is the in-house static solve behind the buckling factors
    assert own.summary["prestress"]["max_von_mises_ip"] == pytest.approx(ccx.summary["max_von_mises_ip"], rel=RTOL["dat"])


def test_steady_temperature(pair):
    ccx, own = pair("thermal")
    measured = check_fields(ccx.steps[0], own.steps[0], {"temperature": "json", "reaction_heat": "dat", "heat_flux": "frd"},
                            extrapolated=("heat_flux",))
    span = np.ptp(own.steps[0].node_fields["temperature"])
    assert measured["temperature"] * np.abs(own.steps[0].node_fields["temperature"]).max() < RTOL["json"] * span


def test_thermal_stress(pair):
    ccx, own = pair("thermal_stress")
    assert [s.kind for s in ccx.steps] == ["thermal", "static"]
    check_fields(ccx.steps[-1], own.steps[0],
                 {"displacement": "json", "reaction_force": "json", "stress_ip": "dat", "temperature": "frd", "stress": "frd"},
                 extrapolated=("stress",))


def test_standard_preset_differs_only_in_the_mass_matrix(mesh):
    """Stiffness uses 4 points in both presets; the default preset integrates the mass matrix with 15."""
    spec = STUDIES["modal"].model_copy(update={"solver": SolverOptions(integration="standard")})
    standard = run_study(mesh, spec, MATERIALS, backend="inhouse", confidence=False)
    calculix = run_study(mesh, STUDIES["modal"], MATERIALS, backend="inhouse", confidence=False)
    shift = np.array([s.value for s in standard.steps]) / np.array([s.value for s in calculix.steps]) - 1.0
    # measured: -5e-7 on the first bending mode, -4e-5 on the torsion mode; the 4-point mass is the lighter one
    assert 1e-9 < np.abs(shift).max() < 1e-3 and np.all(shift < 0.0)


# --------------------------------------------------------------------------------- transients
T_START = 293.15
TIMED = {"thermal_options": ThermalOptions(transient=True, initial_temperature=T_START),
         "transient": TransientOptions(duration=200.0, initial_increment=20.0, output_interval=40.0)}
HEATING = [FixedTemperature(faces=faces("x0"), temperature=T_START),
           Convection(faces=faces("x1"), coefficient=200.0, ambient_temperature=343.15),
           HeatFluxLoad(faces=faces("y1"), flux=2000.0)]
#: The temperatures of CalculiX's temperature-displacement step against its heat step, as a multiple of the
#: thermal strain (expansion coefficient times the largest temperature rise). Measured: 1.5 for the temperature
#: rise, 2.3 for the stress at the points, 0.4 for the displacement.
COUPLED_STEP_FACTOR = 5.0


def rise(step) -> np.ndarray:
    return step.node_fields["temperature"] - T_START


def by_time(result) -> dict[float, object]:
    return {round(float(step.value), 9): step for step in result.steps}


@pytest.fixture(scope="module")
def transient_heat(mesh):
    """(CalculiX result, in-house result) of the transient heat study."""
    spec = study("thermal", thermal=HEATING, **TIMED)
    return (run_study(mesh, spec, MATERIALS, backend="ccx", confidence=False),
            run_study(mesh, spec, MATERIALS, backend="inhouse", confidence=False))


def test_transient_temperature(transient_heat):
    """Backward Euler on both sides, 10 increments of 20 s, a result every 40 s.

    Measured: temperature rise 4.2e-10 to 9.3e-10 of the largest rise, reaction heat 2.9e-8 to 2.1e-7, heat flux
    6.2e-6 to 8.0e-6. CalculiX returns no result for time 0 (its summary gives the initial temperature).
    """
    ccx, own = transient_heat
    assert ccx.summary["transient"] and own.summary["transient"] and ccx.summary["time_step"] == own.summary["time_step"] == 20.0
    assert [s.value for s in own.steps] == [0.0, 40.0, 80.0, 120.0, 160.0, 200.0]
    assert [s.value for s in ccx.steps] == [40.0, 80.0, 120.0, 160.0, 200.0]
    assert ccx.summary["initial_temperature"] == T_START and np.all(own.steps[0].node_fields["temperature"] == T_START)
    ours = by_time(own)
    for theirs in ccx.steps:
        mine = ours[round(float(theirs.value), 9)]
        assert theirs.meta["sources"]["temperature"] == "json"
        assert difference(rise(mine), rise(theirs)) < RTOL["json"], theirs.value
        check_fields(theirs, mine, {"reaction_heat": "dat", "heat_flux": "frd"}, extrapolated=("heat_flux",))
    assert own.summary["max_temperature"] == pytest.approx(ccx.summary["temperature_max"], rel=RTOL["json"])


@pytest.mark.parametrize("expansion_scale", [1.0, 1.0e-3])
def test_transient_thermal_stress(mesh, transient_heat, expansion_scale):
    """CalculiX's temperature-displacement step against the in-house chain: the transient heat run, then the
    thermal stress of the temperatures at each time (``temperature=``). The in-house thermal stress study in time
    does that by itself, and gives the same numbers to rounding.

    The two do not solve the same heat problem. The temperatures of CalculiX's step differ from those of its own
    heat step by an amount in proportion to the expansion coefficient: with steel (1.2e-5 /K, largest rise 12 K,
    thermal strain 1.4e-4) the rise differs by 2.1e-4, the displacement by 5.5e-5, the reaction force by 6.2e-5
    and the stress at the points by 3.3e-4; with a thousandth of the expansion the rise differs by 2.1e-7. So the
    limit is ``COUPLED_STEP_FACTOR`` times the thermal strain, not a file precision, and the second case shows
    that nothing else separates the two.
    """
    material = STEEL.model_copy(update={"thermal_expansion": STEEL.thermal_expansion * expansion_scale})
    spec = study("thermal_stress", supports=HOLD, thermal=HEATING, **TIMED)
    assert {b: c.status for b, c in supported(spec, mesh)["thermal_stress"].items()} == {"inhouse": "yes", "ccx": "yes"}
    ccx = run_study(mesh, spec, {1: material}, backend="ccx", confidence=False)
    assert [s.value for s in ccx.steps] == [40.0, 80.0, 120.0, 160.0, 200.0]
    in_time = by_time(run_study(mesh, spec, {1: material}, backend="inhouse", confidence=False))
    assert sorted(in_time) == [0.0, 40.0, 80.0, 120.0, 160.0, 200.0]
    heat = by_time(transient_heat[1])
    strain = material.thermal_expansion * float(rise(heat[200.0]).max())
    limit = COUPLED_STEP_FACTOR * strain + RTOL["json"]
    worst = {"temperature": 0.0, "displacement": 0.0, "reaction_force": 0.0, "stress_ip": 0.0}
    for theirs in ccx.steps[-2:]:
        temperature = heat[round(float(theirs.value), 9)].node_fields["temperature"]
        own = run_study(mesh, spec, {1: material}, backend="inhouse", temperature=temperature, confidence=False).steps[0]
        whole = in_time[round(float(theirs.value), 9)]  # the same time of the in-house run in time
        assert difference(rise(whole), temperature - T_START) < 1e-12
        assert difference(whole.node_fields["displacement"], own.node_fields["displacement"]) < 1e-9
        assert difference(whole.elem_fields["stress_ip"], own.elem_fields["stress_ip"]) < 1e-9
        worst["temperature"] = max(worst["temperature"], difference(temperature - T_START, rise(theirs)))
        for name in ("displacement", "reaction_force"):
            worst[name] = max(worst[name], difference(own.node_fields[name], theirs.node_fields[name]))
        worst["stress_ip"] = max(worst["stress_ip"], difference(own.elem_fields["stress_ip"], theirs.elem_fields["stress_ip"]))
    assert worst["temperature"] < limit and worst["displacement"] < limit and worst["reaction_force"] < limit, worst
    assert worst["stress_ip"] < limit + RTOL["dat"], worst
    if expansion_scale == 1.0:  # the difference is there, and it is the size of the thermal strain
        assert worst["temperature"] > 0.2 * strain, worst


# --------------------------------------------------------------------------------- a curved mesh
def quarter_cylinder(n_radius: int = 2, n_angle: int = 4, n_height: int = 2) -> Mesh:
    """A quarter of a thick cylinder (radii 0.6 and 1.0 m): every node of a box, mid-edge ones too, moved onto
    cylinders, so faces and elements are curved. Faces: x0 the bore, x1 the outside, y0 on y = 0, y1 on x = 0."""
    box = box_mesh((1.0, 1.0, 0.2), (n_radius, n_angle, n_height))
    r, t = 0.6 + 0.4 * box.nodes[:, 0], 0.5 * np.pi * box.nodes[:, 1]
    curved = Mesh(np.column_stack([r * np.cos(t), r * np.sin(t), box.nodes[:, 2]]), box.tets, box.tet_body, box.tris,
                  box.tri_face, box.tri_tet, box.tri_local)
    curved.validate()
    return curved


CURVED = {
    # a pressure in the bore, gravity, and a total force on the curved outside
    "static": study("static", supports=[Fixed(faces=faces("y0"))], loads=[
        PressureLoad(faces=faces("x0"), magnitude=2.0e6), Gravity(acceleration=(0.0, 0.0, -9.81)),
        ForceLoad(faces=faces("x1"), vector=(1000.0, 500.0, 200.0))]),
    # a film on the curved outside and a heat flux in the bore
    "thermal": study("thermal", thermal=[
        FixedTemperature(faces=faces("y0"), temperature=400.0),
        Convection(faces=faces("x1"), coefficient=500.0, ambient_temperature=300.0),
        HeatFluxLoad(faces=faces("x0"), flux=5.0e4)]),
    "thermal_stress": study("thermal_stress", supports=[Fixed(faces=faces("y0"))],
                            loads=[PressureLoad(faces=faces("x0"), magnitude=2.0e6)],
                            thermal=[FixedTemperature(faces=faces("y0"), temperature=293.15),
                                     Convection(faces=faces("x1"), coefficient=500.0, ambient_temperature=393.15)]),
}


@pytest.mark.parametrize("name", sorted(CURVED))
def test_curved_mesh_parity(name):
    """With CalculiX's load rules the two backends solve one problem on curved faces and elements too.

    Measured (96 curved elements): static displacement 1.8e-11, reaction force 3.2e-11, stress at the points
    1.3e-7; thermal temperature 7.6e-12, reaction heat 1.5e-7; thermal stress displacement 3.3e-11, reaction force
    9.6e-12, stress at the points 7.4e-8. With the engines' own rules the same numbers were 2.4e-5, 5.6e-4, 2.6e-4;
    6.7e-3, 7.4e-2; 8.1e-3, 6.8e-2, 7.2e-2.
    """
    curved, spec = quarter_cylinder(), CURVED[name]
    ccx = run_study(curved, spec, MATERIALS, backend="ccx", confidence=False)
    own = run_study(curved, spec, MATERIALS, backend="inhouse", confidence=False)
    assert own.provenance.load_degrees == {"surface": 2, "body": 2}
    expected = {"static": {"displacement": "json", "reaction_force": "json", "stress_ip": "dat"},
                "thermal": {"temperature": "json", "reaction_heat": "dat"},
                "thermal_stress": {"displacement": "json", "reaction_force": "json", "stress_ip": "dat"}}[name]
    check_fields(ccx.steps[-1], own.steps[-1], expected)


def test_standard_preset_keeps_its_own_load_rules():
    """Only "calculix" takes CalculiX's load rules: the other presets keep the engines' better ones, and on a
    curved mesh that changes how a load is split between the nodes, not its total."""
    from fea.ccx import _reactions
    from fea.fem import thermal
    from fea.studies.inhouse import CALCULIX_LOAD_DEGREES, Run, load_vector

    assert CALCULIX_LOAD_DEGREES == {"surface": _reactions.CCX_FACE_RULE_DEGREE, "body": _reactions.CCX_BODY_RULE_DEGREE}
    assert CALCULIX_LOAD_DEGREES["surface"] == thermal.CCX_SURFACE_RULE_DEGREE
    curved, spec = quarter_cylinder(), CURVED["static"]
    vectors = {}
    for preset in ("standard", "full", "calculix"):
        run = Run(curved, spec.model_copy(update={"solver": SolverOptions(integration=preset)}), MATERIALS)
        assert run.load_degrees == ({"surface": 2, "body": 2} if preset == "calculix" else {"surface": None, "body": None})
        assert run.thermal_surface() == ({"surface_degree": 2} if preset == "calculix" else {})
        vectors[preset] = load_vector(run, curved, run.study, MATERIALS).reshape(-1, 3)
    assert np.array_equal(vectors["standard"], vectors["full"])
    size = np.abs(vectors["standard"]).max()
    split = np.abs(vectors["calculix"] - vectors["standard"]).max() / size
    assert 1e-6 < split < 1e-2, split  # measured: 4.4e-3 of the largest nodal force
    # gravity and the total force keep their resultant under every rule (a pressure on a curved face does not: its
    # resultant is an integral of the normal, which a 3-point rule does not take exactly)
    only = spec.model_copy(update={"loads": spec.loads[1:]})
    totals = [load_vector(Run(curved, only.model_copy(update={"solver": SolverOptions(integration=preset)}), MATERIALS),
                          curved, only, MATERIALS).reshape(-1, 3).sum(axis=0) for preset in ("standard", "calculix")]
    assert np.abs(totals[0] - totals[1]).max() < 1e-12 * np.abs(totals[0]).max()
    # a total force is the platform's own load: the deck carries the platform's nodal forces, under every preset
    force = spec.model_copy(update={"loads": spec.loads[2:]})
    forces = [load_vector(Run(curved, force.model_copy(update={"solver": SolverOptions(integration=preset)}), MATERIALS),
                          curved, force, MATERIALS) for preset in ("standard", "calculix")]
    assert np.abs(forces[0] - forces[1]).max() < 1e-12 * np.abs(forces[0]).max()

