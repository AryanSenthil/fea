"""Every benchmark part: valid solids, closed-form volumes and face areas, names that survive STEP."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

pytest.importorskip("build123d")
importer = pytest.importorskip("fea.geometry.importer")
inspect = pytest.importorskip("fea.geometry.inspect")

from fea.core.errors import GeometryError  # noqa: E402
from fea.verify.cases import BenchmarkCase, EdgeSupport, GeometryFacts, get_case  # noqa: E402
from fea.verify.cases.registry import CASE_MODULES  # noqa: E402

NORMAL_TOL = 1e-9
POINT_TOL_MM = 1e-6
MM3 = 1e9
MM2 = 1e6


@dataclass
class Built:
    case: BenchmarkCase
    facts: GeometryFacts
    step: importer.StepData
    bodies: list
    faces: list

    def named(self, name: str) -> list:
        return [f for f in self.faces if f.name == name]


@pytest.fixture(scope="module", params=CASE_MODULES)
def built(request, tmp_path_factory) -> Built:
    """One case, written to STEP and read back by the engine's own importer."""
    case = get_case(request.param)
    step = importer.read_step(case.build_geometry(tmp_path_factory.mktemp(request.param)))
    bodies, faces = inspect.describe_shape(step.shape, step.unit_scale_to_m, step.face_names, step.body_names)
    return Built(case, case.expected_geometry(), step, bodies, faces)


def test_solids_are_valid_and_read_without_repair(built):
    from OCP.BRepCheck import BRepCheck_Analyzer

    assert BRepCheck_Analyzer(built.step.shape, True).IsValid()
    assert built.step.repairs == "none"
    assert not built.step.fails
    assert built.step.length_unit == "mm" and built.step.unit_scale_to_m == 1e-3


def test_volumes_match_the_closed_form(built):
    facts = built.facts
    got = {b.name: b.volume * MM3 for b in built.bodies}
    assert got == pytest.approx(facts.bodies, rel=facts.volume_rel_tol)
    assert sum(facts.bodies.values()) == pytest.approx(facts.volume, rel=1e-14)


def test_named_faces_have_the_expected_area_type_and_normal(built):
    assert {f.name for f in built.faces} == {ff.name for ff in built.facts.faces}
    assert len(built.faces) == sum(ff.count for ff in built.facts.faces)
    for expected in built.facts.faces:
        faces = built.named(expected.name)
        assert len(faces) == expected.count, expected.name
        assert sum(f.area for f in faces) * MM2 == pytest.approx(expected.area, rel=built.facts.area_rel_tol)
        if expected.surface != "other":
            assert {f.surface_type for f in faces} == {expected.surface}, expected.name
        if expected.normal is not None:
            assert faces[0].normal == pytest.approx(expected.normal, abs=NORMAL_TOL), expected.name


def test_every_flat_single_face_states_its_normal(built):
    for expected in built.facts.faces:
        if expected.surface == "plane" and expected.count == 1:
            assert expected.normal is not None, expected.name


def test_case_uses_only_faces_that_exist(built):
    assert built.case.face_names_used() <= {f.name for f in built.faces}


def _points_mm(case: BenchmarkCase) -> dict[str, tuple[float, float, float]]:
    points = dict(case.expected_geometry().points)
    for t in case.targets:
        rules = [t.extraction, *(getattr(t.extraction, part, None) for part in ("series", "of", "minus", "over"))]
        for i, rule in enumerate(rules):
            for attr in ("point", "start", "end"):
                p = getattr(rule, attr, None)
                if p is not None:
                    points[f"{t.name}[{i}].{attr}"] = tuple(1e3 * v for v in p)
    for i, hint in enumerate(case.mesh.local):
        if hint.near_point is not None:
            points[f"mesh.local[{i}]"] = tuple(1e3 * v for v in hint.near_point)
    return points


def test_extraction_points_lie_on_the_body(built):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN, TopAbs_ON

    solids = inspect.solids_in_order(built.step.shape)
    for name, p in _points_mm(built.case).items():
        states = [BRepClass3d_SolidClassifier(s, gp_Pnt(*p), POINT_TOL_MM).State() for s in solids]
        assert any(s in (TopAbs_IN, TopAbs_ON) for s in states), f"{name} at {p} mm is outside the part"


def test_symmetry_faces_lie_on_their_planes(built):
    for plane in built.case.symmetry:
        for name in plane.faces:
            for f in built.named(name):
                along = abs(sum(a * b for a, b in zip(f.normal, plane.normal, strict=True)))
                assert along == pytest.approx(1.0, abs=NORMAL_TOL), name
                where = sum(a * b for a, b in zip(f.centroid, plane.normal, strict=True))
                assert where == pytest.approx(plane.offset, abs=1e-9), name


def _shared_edges(built: Built, a: str, b: str) -> list:
    """Edges that belong to faces of both names."""
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS

    shapes = inspect.faces_in_order(built.step.shape)

    def edges(name: str) -> list:
        maps = [importer.shape_map(shapes[f.id - 1], TopAbs_EDGE) for f in built.named(name)]
        return [m.FindKey(i) for m in maps for i in range(1, m.Extent() + 1)]

    others = edges(b)
    return [TopoDS.Edge(e) for e in edges(a) if any(e.IsSame(o) for o in others)]


def test_edge_supports_name_faces_that_share_one_edge(built):
    for s in (e for e in built.case.extensions if isinstance(e, EdgeSupport)):
        assert len(_shared_edges(built, *s.between)) == 1, s.between


# ------------------------------------------------------- boundary conditions
def _place(face) -> str:
    """Where a face is, without its name: '-x@0' is the flat face looking to -x at x = 0 mm."""
    if face.normal is None:
        return f"curved@{face.bbox[3] * 1e3:.0f}"  # by its largest x
    axis = max(range(3), key=lambda i: abs(face.normal[i]))
    assert abs(face.normal[axis]) > 1 - 1e-9, "only axis-aligned faces carry conditions here"
    return f"{'+' if face.normal[axis] > 0 else '-'}{'xyz'[axis]}@{round(face.centroid[axis] * 1e3)}"


def _conditions(built: Built) -> dict[str, object]:
    """What the study really applies, by place: held directions, forces, pressures and thermal conditions."""
    out: dict[str, object] = {}

    def each(names):
        return [f for n in names for f in built.named(n)]

    def put(kind: str, faces, value) -> None:
        for f in faces:
            slot = out.setdefault(kind, {})
            place = _place(f)
            assert slot.get(place, value) == value, f"two different conditions on {place}"
            slot[place] = value

    study = built.case.study
    for s in study.supports:
        for f in each(s.faces.names):
            if s.kind == "fixed":
                held = "xyz"
            elif s.kind == "frictionless":
                held = _place(f)[1]
            else:
                held = "".join(a for a in "xyz" if getattr(s, f"u{a}") == 0.0)
            put("held", [f], held)
    for x in study.loads:
        if x.kind == "force":
            put("force", each(x.faces.names), tuple(round(v, 6) for v in x.vector))
        elif x.kind == "pressure":
            put("pressure", each(x.faces.names), round(x.magnitude, 0))
        elif x.kind == "moment":
            put("moment", each(x.faces.names), tuple(round(v, 3) for v in x.vector))
        elif x.kind == "gravity":
            out["gravity"] = (*(round(v, 5) for v in x.acceleration), x.amplitude)
        else:
            assert x.kind == "temperature_change"
            out["heated by"] = x.delta
    for t in study.thermal:
        if t.kind == "fixed_temperature":
            put("temperature", each(t.faces.names), t.temperature)
        elif t.kind == "convection":
            put("film", each(t.faces.names), (t.coefficient, t.ambient_temperature))
        elif t.kind == "heat_flow":
            put("heat in", each(t.faces.names), t.power)
        else:
            assert t.kind == "internal_heat"
            out["heat"] = t.power
    if study.environment is not None:  # a cooling study: the faces the air cools and its temperature [K], then the air itself
        air = study.environment
        put("cooled", each(air.faces.names), air.air_temperature)
        out["air"] = (air.velocity, air.gravity, air.emissivity)
    if study.thermal_options.transient:  # a transient: the start temperature [K] and how long it is followed [s]
        out["starts at"] = (study.thermal_options.initial_temperature, round(study.transient.duration, 6))
    if study.type.value == "quasi_static":  # an event in time: its length [s], the kind of its pressure, the history of each load
        out["event"] = (round(study.transient.duration, 6), study.nonlinear.pressure, *(x.amplitude for x in study.loads))
    for c in study.contacts:
        out["contact"] = (c.kind, *(_place(f) for f in each([*c.faces_a.names, *c.faces_b.names])))
    for v in study.initial_velocity:
        for name in v.bodies.names if v.bodies.by == "name" else [b.name for b in built.bodies]:
            out.setdefault("starts with", {})[name] = v.velocity
    for w in study.rigid_walls:
        assert w.velocity == (0.0, 0.0, 0.0)
        out.setdefault("walls", []).append((w.point, w.normal, w.friction))
    return out


OCTANT = {"-x@0": "x", "-y@0": "y", "-z@0": "z"}
QUARTER = {"-x@0": "x", "-y@0": "y"}
ORIGIN, UP = (0, 0, 0), (0, 0, 1)
#: Written from the problem statements, independently of the case modules.
CONDITIONS = {
    "patch_uniaxial": {"held": OCTANT, "force": {"+x@100": (80e3, 0, 0)}},
    "cantilever_static": {"held": {"-x@0": "xyz"}, "force": {"+x@1000": (0, 0, -100)}},
    "lame_cylinder": {"held": {**OCTANT, "+z@20": "z"}, "pressure": {"curved@100": 100e6}},
    "kirsch_plate": {"held": {**OCTANT, "+z@10": "z"}, "force": {"+x@400": (200e3, 0, 0)}},
    "macneal_harder_cylinder": {"held": {**OCTANT, "+z@10": "z"}, "pressure": {"curved@30": 1e6}},
    "nafems_le1": {"held": {**OCTANT, "+z@100": "z"}, "pressure": {"curved@3250": -10e6}},
    "nafems_le1_plane_stress_3d": {"held": OCTANT, "pressure": {"curved@3250": -10e6}},
    "nafems_le10": {"held": {"-x@0": "x", "-y@0": "y", "curved@3250": "xy"}, "pressure": {"+z@300": 1e6}},
    "euler_column": {"held": {"-x@0": "xyz"}, "force": {"+x@1000": (-1000, 0, 0)}},
    "plate_buckling_ss": {"held": {"-x@0": "z", "-y@0": "z", "+x@250": "x", "+y@250": "y"}, "pressure": {"-x@0": 1e6}},
    "free_free_block": {},
    "cantilever_modal": {"held": {"-x@0": "xyz"}},
    "nafems_fv32": {"held": {"-x@0": "xy", "-z@0": "z"}},
    "nafems_fv52": {},
    "slab_1d_convection": {"temperature": {"-x@0": 373.15}, "film": {"+x@100": (100, 293.15)}},
    "slab_1d_generation": {"temperature": {"-x@0": 293.15, "+x@100": 293.15}, "heat": 250},
    "pin_fin": {"temperature": {"-x@0": 373.15}, "film": {"curved@100": (25, 293.15)}},
    "lumped_block_cooling": {"film": {f"{sign}{axis}@{at}": (20, 293.15) for axis in "xyz" for sign, at in (("-", 0), ("+", 20))},
                             "starts at": (373.15, 810.0)},
    "free_expansion": {"held": OCTANT, "heated by": 100},
    # still air and gravity down the plate, which also radiates; then a fan along +x and no gravity
    "plate_in_still_air": {"heat": 12, "cooled": {"-y@0": 293.15, "+y@4": 293.15}, "air": (None, (0, 0, -9.80665), 0.85)},
    "wall_in_air_stream": {"heat in": {"-z@0": 8}, "cooled": {"+z@20": 303.15}, "air": ((3, 0, 0), (0, 0, 0), None)},
    "restrained_bar": {"held": {**OCTANT, "+x@200": "x"}, "temperature": {"-x@0": 393.15, "+x@200": 393.15}},
    "nafems_le11": {"held": {**OCTANT, "+z@1790": "z"}},
    "epp_thick_cylinder": {"held": {**OCTANT, "+z@10": "z"}, "pressure": {"curved@100": 211299640}},  # 1.1 p_limit
    "end_moment_cantilever": {"held": {"-x@0": "xyz"}, "moment": {"+x@1000": (0, -1099.557, 0)}},  # 2 pi E I / L
    "hertz_sphere_flat": {"held": {"-x@0": "x", "-y@0": "y", "-z@-25": "z"}, "force": {"+z@50": (0, 0, -2500)},
                          "contact": ("frictionless", "curved@50", "+z@0")},
    "impact_bar_wall": {"starts with": {"bar": (-2, 0, 0)}, "walls": [(ORIGIN, (1, 0, 0), 0)]},
    "impact_two_bars_equal": {"starts with": {"striker": (4, 0, 0)}, "contact": ("frictionless", "+x@0", "-x@0")},
    "impact_two_bars_unequal": {"starts with": {"striker": (4, 0, 0)}, "contact": ("frictionless", "+x@0", "-x@0")},
    "impact_hertz_sphere": {"held": QUARTER, "starts with": {"ball": (0, 0, -5)}, "walls": [(ORIGIN, UP, 0)]},
    "impact_hertz_sphere_points": {"held": QUARTER, "starts with": {"ball": (0, 0, -5)}, "walls": [(ORIGIN, UP, 0)]},
    "impact_ball_drop": {"held": QUARTER, "gravity": (0, 0, -9.80665, None), "walls": [(ORIGIN, UP, 0)]},
    "impact_sliding_block": {"starts with": {"block": (0.3, 0, 0)}, "gravity": (0, 0, -9.80665, None),
                             "walls": [(ORIGIN, UP, 0.5)]},
    # friction angle atan(0.2) = 11.310 degrees, slopes of 6.310 and 16.310 degrees; gravity comes on over a ramp
    "impact_block_slope_holds": {"gravity": (1.07782, 0, -9.74724, "weight_on"), "walls": [(ORIGIN, UP, 0.2)]},
    "impact_block_slope_slides": {"gravity": (2.75403, 0, -9.412, "weight_on"), "walls": [(ORIGIN, UP, 0.2)]},
    "impact_taylor_bar": {"held": QUARTER, "starts with": {"rod": (0, 0, -227)}, "walls": [(ORIGIN, UP, 0)]},
    # the end face z = 10 mm is free; the pressure stays on the bore as drawn and follows a history over 34 ms
    "autofrettage_ring": {"held": OCTANT, "pressure": {"curved@100": 160e6}, "event": (0.034, "dead", "pressure_cycle")},
}


def test_boundary_conditions_match_the_problem_statement(built):
    assert _conditions(built) == CONDITIONS[built.case.id]


# --------------------------------------------------------------- single facts
def test_le10_volume_against_the_build_plan(tmp_path):
    """The plan's 3.269e9 mm^3 is a four-digit rounding; the exact closed form is met to 1e-9."""
    case = get_case("nafems_le10")
    exact = math.pi / 4 * (3250 * 2750 - 2000 * 1000) * 600
    step = importer.read_step(case.build_geometry(tmp_path))
    bodies, _ = inspect.describe_shape(step.shape, step.unit_scale_to_m, step.face_names, step.body_names)
    assert bodies[0].volume * MM3 == pytest.approx(exact, rel=1e-9)
    assert round(exact / 1e9, 3) == 3.269


def test_le10_line_support_is_the_outer_quarter_ellipse(tmp_path):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from scipy.special import ellipe

    case = get_case("nafems_le10")
    step = importer.read_step(case.build_geometry(tmp_path))
    bodies, faces = inspect.describe_shape(step.shape, step.unit_scale_to_m, step.face_names, step.body_names)
    (edge,) = _shared_edges(Built(case, case.expected_geometry(), step, bodies, faces), "outer_lower", "outer_upper")
    props = GProp_GProps()
    BRepGProp.LinearProperties_s(edge, props)
    assert props.Mass() == pytest.approx(3250 * ellipe(1 - (2750 / 3250) ** 2), rel=1e-6)
    assert props.CentreOfMass().Z() == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("case_id", "override"),
    [("kirsch_plate", {"hole_radius": 15.0}), ("nafems_le10", {"half_thickness": 250.0}),
     ("nafems_le11", {"height": 1900.0}), ("hertz_sphere_flat", {"ball_radius": 40.0}),
     ("nafems_fv32", {"tip_half_depth": 700.0}), ("pin_fin", {"length": 60.0})],
)
def test_parameters_change_part_and_facts_together(tmp_path, case_id, override):
    case = get_case(case_id)
    step = importer.read_step(case.build_geometry(tmp_path, **override))
    bodies, _ = inspect.describe_shape(step.shape, step.unit_scale_to_m, step.face_names, step.body_names)
    facts = case.expected_geometry(**override)
    assert facts.volume != pytest.approx(case.expected_geometry().volume, rel=1e-3)
    assert sum(b.volume for b in bodies) * MM3 == pytest.approx(facts.volume, rel=1e-9)


# ------------------------------------------------------------- naming helpers
def test_naming_rejects_unnamed_doubly_named_and_unmatched_faces():
    from fea.verify.cases._geom import name_faces, plane
    from fea.verify.cases._parts import box_solid

    box = box_solid((10.0, 10.0, 10.0), (0.0, 0.0, 0.0))
    everything = {"all": lambda f: True}
    assert len(name_faces(box, everything)["all"]) == 6
    with pytest.raises(GeometryError, match="several names"):
        name_faces(box, {**everything, "top": plane((0, 0, 1), 10.0)})
    with pytest.raises(GeometryError, match="no name"):
        name_faces(box, {"top": plane((0, 0, 1), 10.0)})
    with pytest.raises(GeometryError, match="no face matched"):
        name_faces(box, {**everything, "missing": plane((0, 0, 1), 11.0)})


# ------------------------------------------------------------------ selectors
def test_selectors_resolve_to_the_intended_faces(built):
    select = pytest.importorskip("fea.geometry.select")
    from fea.core.geometry import GateReport, GeometryModel
    from fea.core.study import is_resolved, resolve_study

    model = GeometryModel(
        id="test", name=built.case.id, source_path=str(built.step.path), source_sha256="0" * 64,
        length_unit=built.step.length_unit, unit_scale_to_m=built.step.unit_scale_to_m, bodies=built.bodies,
        faces=built.faces, gate=GateReport(passed=True, checks=[]), brep_path="unused.brep",
        bbox=inspect.shape_bbox(built.step.shape, built.step.unit_scale_to_m),
    )
    faces, bodies = select.resolver_for(model, shape=built.step.shape)
    by_name = {ff.name: ff for ff in built.facts.faces}
    for level in ("coarse", "medium", "fine"):
        study = built.case.study_for(level)
        resolved = resolve_study(study, faces, bodies)
        assert is_resolved(resolved)
    pairs = SimpleNamespace(count=0)
    placed = [(raw, done) for group in ("supports", "loads", "thermal", "contacts")
              for raw, done in zip(getattr(study, group), getattr(resolved, group), strict=True)]
    if study.environment is not None:  # the faces a cooling study cools
        placed.append((study.environment, resolved.environment))
    for raw, done in placed:
        for attr in ("faces", "faces_a", "faces_b"):
            if not hasattr(raw, attr):
                continue
            names, ids = getattr(raw, attr).names, getattr(done, attr).ids
            area = sum(built.faces[i - 1].area for i in ids) * MM2
            assert area == pytest.approx(sum(by_name[n].area for n in names), rel=1e-9)
            assert {built.faces[i - 1].name for i in ids} == set(names)
            pairs.count += 1
    on_faces = [x for x in (*study.supports, *study.loads, *study.thermal) if x.kind != "gravity"]
    assert pairs.count or not on_faces
    assert sorted(i for m in resolved.materials for i in m.bodies.ids) == [b.id for b in built.bodies]
    # The same flat faces found by geometry alone (normal and offset) must be the named ones.
    for ff in built.facts.faces:
        if ff.normal is None:
            continue
        (face,) = built.named(ff.name)
        offset = sum(a * b for a, b in zip(face.centroid, ff.normal, strict=True))
        rule = {"by": "plane", "normal": list(ff.normal), "offset": offset}
        assert face.id in faces(rule), ff.name
