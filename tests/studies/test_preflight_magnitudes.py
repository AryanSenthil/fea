"""The pre-run check on values that ran to a wrong number with every check green, and on what it costs.

Measured on both engines with a steel bar of 200 x 20 x 20 mm (``scratch/fix_preflight/REPORT.md``): heat drawn out
of a part gave -2702 K, 5 kW typed for 5 W gave 300,298 K, a plastic strain in percent gave 97 times the
displacement, and CalculiX kept only the last of two temperature changes of one body.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material, get_material
from fea.core.mesh import TET_FACES, Mesh
from fea.core.study import (
    Amplitude,
    Convection,
    CoolingEnvironment,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Gravity,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    LocalSize,
    MaterialAssignment,
    MeshRecipe,
    Radiation,
    SolverOptions,
    StudySpec,
    TemperatureChange,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.mesh import quality
from fea.studies import preflight
from fea.studies.describe import StudyFacts
from fea.studies.preflight import PreflightLimits, blocking, check_study

SRC = Path(__file__).resolve().parents[2] / "src" / "fea"
BAR = (0.2, 0.02, 0.02)  # box_mesh face ids: x0 1, x1 2, y0 3, y1 4, z0 5, z1 6
MESH = box_mesh(BAR, (10, 2, 2))
STEEL = get_material("steel")
MATERIALS = [MaterialAssignment(material="steel")]


def F(*ids):
    return FacesById(ids=list(ids))


FILM = Convection(faces=F(1), coefficient=50.0, ambient_temperature="25 degC")  # h A = 0.02 W/K
TIP = ForceLoad(faces=F(2), vector=(0, 0, -100))


def bar(**kw) -> StudySpec:
    base = dict(name="bar", type="static", materials=MATERIALS, supports=[Fixed(faces=F(1))], loads=[TIP])
    return StudySpec(**{**base, **kw})


def heat(*conditions, **kw) -> StudySpec:
    return StudySpec(**{"name": "heat", "type": "thermal", "materials": MATERIALS, "thermal": list(conditions), **kw})


def event(**kw) -> StudySpec:
    transient = {"duration": 0.001, **kw.pop("transient", {})}
    ramp = kw.pop("points", [(0.0, 0.0), (0.0005, 1.0)])
    return bar(type="dynamic", loads=[TIP.model_copy(update={"amplitude": "ramp"})], amplitudes=[Amplitude(name="ramp", points=ramp)],
               transient=TransientOptions(**transient), **kw)


def findings(study, name, mesh=MESH, **kw):
    return [c for c in check_study(study, mesh=mesh, **kw) if c.name == name and c.status in ("warn", "fail")]


def one(study, name, mesh=MESH, **kw):
    found = findings(study, name, mesh, **kw)
    assert len(found) == 1, [c.message for c in found]
    assert found[0].hint and found[0].message.isprintable()
    return found[0]


def stack(*parts: Mesh) -> Mesh:
    """Several meshes as one, each its own body and with its own faces (6 per part)."""
    nodes = np.cumsum([0] + [m.n_nodes for m in parts])
    tets = np.cumsum([0] + [m.n_tets for m in parts])
    mesh = Mesh(nodes=np.vstack([m.nodes for m in parts]), tets=np.vstack([m.tets + n for m, n in zip(parts, nodes, strict=False)]),
                tet_body=np.concatenate([np.full(m.n_tets, i + 1) for i, m in enumerate(parts)]),
                tris=np.vstack([m.tris + n for m, n in zip(parts, nodes, strict=False)]),
                tri_face=np.concatenate([m.tri_face + 6 * i for i, m in enumerate(parts)]),
                tri_tet=np.concatenate([m.tri_tet + t for m, t in zip(parts, tets, strict=False)]),
                tri_local=np.concatenate([m.tri_local for m in parts]))
    mesh.validate()
    return mesh


def moved(mesh: Mesh, shift) -> Mesh:
    return Mesh(nodes=mesh.nodes + np.asarray(shift), tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
                tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)


APART = stack(MESH, moved(MESH, (0.0, 0.5, 0.0)))  # two bars that share no node


# ------------------------------------------------------------------------------------------- heat balance
def test_more_heat_drawn_out_than_can_flow_in_blocks():
    c = one(heat(HeatFlow(faces=F(2), power=-50.0), FILM), "heat_balance")
    assert c.status == "fail" and c.subject == "thermal[0]" and "below 0 K" in c.message
    assert c.value == pytest.approx(0.02 * 298.15 - 50.0, rel=1e-9)  # W missing even at absolute zero


def test_far_too_much_heat_is_named_with_the_temperature_it_leads_to():
    c = one(heat(HeatFlow(faces=F(2), power=5000.0), FILM), "heat_balance")
    # both engines: 250,298 K on the cooled face (T = T_ambient + Q / (h A))
    assert c.status == "warn" and c.value == pytest.approx(298.15 + 5000.0 / 0.02, rel=1e-9) and c.limit == 2000.0


@pytest.mark.parametrize("source", [
    lambda watts: HeatFlow(faces=F(2), power=watts), lambda watts: HeatFluxLoad(faces=F(2), flux=watts / 4e-4),
    lambda watts: InternalHeat(power=watts), lambda watts: InternalHeat(bodies=BodiesById(ids=[1]), power=watts),
])
def test_every_heat_input_counts_and_a_sound_one_is_silent(source):
    assert one(heat(source(5000.0), FILM), "heat_balance").value == pytest.approx(298.15 + 250_000.0, rel=1e-6)
    assert not findings(heat(source(5.0), FILM), "heat_balance")


def test_radiation_and_conduction_to_a_fixed_face_are_ways_out():
    # 5 W from 4e-4 m^2 needs 610 K by radiation alone; 5 kW needs 3850 K
    shine = Radiation(faces=F(1), emissivity=0.9, ambient_temperature="25 degC")
    assert not findings(heat(HeatFlow(faces=F(2), power=5.0), shine), "heat_balance")
    c = one(heat(HeatFlow(faces=F(2), power=5000.0), shine), "heat_balance")
    assert c.value == pytest.approx((5000.0 / (0.9 * 5.670374419e-8 * 4e-4) + 298.15**4) ** 0.25, rel=1e-6)
    # Q L / (k A): 5 W over 0.2 m of steel is 50 K, as both engines find
    sink = FixedTemperature(faces=F(1), temperature=300.0)
    assert not findings(heat(HeatFlow(faces=F(2), power=5.0), sink), "heat_balance")
    c = one(heat(HeatFlow(faces=F(2), power=5000.0), sink), "heat_balance")
    assert c.value == pytest.approx(300.0 + 50_000.0, rel=1e-6) and "about" in c.message


def test_a_negative_power_that_leaves_the_part_very_cold_warns():
    c = one(heat(HeatFlow(faces=F(2), power=-5.0), FILM), "heat_balance")
    assert c.status == "warn" and c.value == pytest.approx(48.15, rel=1e-6) and "negative" in c.message
    assert not findings(heat(HeatFlow(faces=F(2), power=-1.0), FILM), "heat_balance")  # 248 K: a cooler


def test_a_transient_is_judged_by_the_heat_it_can_store():
    start = ThermalOptions(transient=True, initial_temperature="25 degC")

    def warmed(power, seconds, **kw):
        return heat(HeatFlow(faces=F(2), power=power, **kw), FILM, thermal_options=start, transient=TransientOptions(duration=seconds),
                    amplitudes=[Amplitude(name="pulse", points=[(0.0, 1.0), (seconds / 1000.0, 1.0), (seconds / 500.0, 0.0)])] if kw else [])

    c = one(warmed(5000.0, 1000.0), "heat_balance")  # Q t / (m c) = 5e6 / (0.628 * 460)
    assert c.value == pytest.approx(298.15 + 5e6 / (7850.0 * 8e-5 * 460.0), rel=1e-6)
    assert not findings(warmed(5000.0, 10.0), "heat_balance")  # 173 K more: a short pulse of the same power is fine
    assert not findings(warmed(5000.0, 1000.0, amplitude="pulse"), "heat_balance")  # on for 1.5 s of the 1000 s


def test_a_separate_body_with_no_way_for_heat_to_leave_blocks():
    both = heat(HeatFlow(faces=F(2), power=5.0), FILM)
    c = one(both, "thermal_body_level", APART)  # CalculiX returned 293.15 K for body 2, with every check green
    assert c.status == "fail" and "body 2" in c.message and "shared mesh nodes" in c.message
    held = heat(HeatFlow(faces=F(2), power=5.0), FILM, Convection(faces=F(7), coefficient=50.0, ambient_temperature="25 degC"))
    assert not blocking(check_study(held, mesh=APART))
    # each body has its own balance: the second bar has the cooling, the first has the heat
    c = one(heat(HeatFlow(faces=F(2), power=5000.0), FILM, held.thermal[2]), "heat_balance", APART)
    assert "bod" in c.message and c.value == pytest.approx(298.15 + 250_000.0, rel=1e-6)


# --------------------------------------------------------------------------------------- repeats, overlaps
@pytest.mark.parametrize(("study", "path"), [
    (lambda: bar(loads=[TIP, Gravity(), TIP]), "loads[2]"),
    (lambda: bar(loads=[Gravity(), Gravity()]), "loads[1]"),
    (lambda: heat(FILM, HeatFlow(faces=F(2), power=5.0), HeatFlow(faces=F(2), power=5.0)), "thermal[2]"),
])
def test_the_same_item_twice_is_named(study, path):
    c = one(study(), "repeated_item")
    assert c.status == "warn" and c.subject == path and "acts twice" in c.message


def test_items_that_differ_are_not_repeats():
    assert not findings(bar(loads=[TIP, ForceLoad(faces=F(2), vector=(0, 0, -101)), Gravity()]), "repeated_item")
    assert not blocking(check_study(bar(supports=[Fixed(faces=F(1)), Fixed(faces=F(1))]), mesh=MESH))  # held twice is held


def test_two_temperature_changes_of_one_body_are_named_with_their_sum():
    warm = [TemperatureChange(delta=50), TemperatureChange(bodies=BodiesById(ids=[1]), delta=30)]
    # both backends add them up (CalculiX kept the last one until 2026-12-23: scratch/fix_preflight/probe_overlap_now.txt)
    for study in (bar(loads=warm), bar(loads=warm, solver=SolverOptions(backend="ccx")), bar(loads=warm, type="nonlinear_static")):
        c = one(study, "temperature_change_overlap")
        assert c.status == "warn" and "loads[0] and loads[1]" in c.message and "body 1" in c.message
        assert c.value == 80.0 and "+80 K" in c.message
    apart = [TemperatureChange(bodies=BodiesById(ids=[b]), delta=50) for b in (1, 2)]
    assert not findings(bar(loads=apart, supports=[Fixed(faces=F(1)), Fixed(faces=F(7))]), "temperature_change_overlap", APART)


def test_two_films_on_one_face_depend_on_the_solver():
    twice = heat(HeatFlow(faces=F(2), power=5.0), FILM, Convection(faces=F(1, 3), coefficient=5.0, ambient_temperature="25 degC"))
    c = one(twice, "film_overlap")
    assert c.status == "warn" and c.faces == [1] and c.subject == "thermal[2]"
    assert one(twice.model_copy(update={"solver": SolverOptions(backend="ccx")}), "film_overlap").status == "fail"
    shine = Radiation(faces=F(1), emissivity=0.9, ambient_temperature="25 degC")
    assert not findings(heat(HeatFlow(faces=F(2), power=5.0), FILM, shine), "film_overlap")  # a film and radiation belong together


# ---------------------------------------------------------------------------------------- dynamic events
@pytest.mark.parametrize(("name", "value"), [("rayleigh_beta", 0.02), ("rayleigh_alpha", 1e7)])
def test_damping_far_above_critical_is_named(name, value):
    c = one(event(transient={name: value}), "damping_magnitude")
    assert c.status == "warn" and c.subject == f"transient.{name}" and c.value > 100.0
    ordinary = {"rayleigh_beta": 1e-5, "rayleigh_alpha": 100.0}
    assert not findings(event(transient={name: ordinary[name]}), "damping_magnitude")


def test_an_event_shorter_than_a_wave_crossing_is_named():
    c = one(event(transient={"duration": 1e-5}, points=[(0.0, 0.0), (1e-5, 1.0)]), "event_duration")
    assert c.subject == "transient.duration" and c.value == pytest.approx(1e-5 / (0.2 / np.sqrt(210e9 / 7850.0)), rel=1e-9)
    assert not findings(event(), "event_duration")


def test_an_amplitude_that_starts_late_at_full_size_acts_from_time_zero():
    c = one(event(points=[(1e-4, 1.0), (2e-4, 0.0)]), "amplitude_points")
    assert "from time zero" in c.message and c.subject == "amplitudes[0]"
    assert not findings(event(points=[(1e-4, 0.0), (2e-4, 1.0)]), "amplitude_points")


# --------------------------------------------------------------------------------- materials, temperatures
def test_plastic_strain_in_percent_is_named():
    def curve(end):
        return [MaterialAssignment(material=Material(**{**STEEL.model_dump(), "source": "test", "plastic_curve": [(250e6, 0.0), (400e6, end)]}))]

    c = one(bar(type="nonlinear_static", materials=curve(20.0)), "material_plausible")
    assert "as percent it is 0.2" in c.message and c.value == 20.0
    assert not findings(bar(type="nonlinear_static", materials=curve(0.2)), "material_plausible")


def test_an_absolute_temperature_typed_as_a_change_is_named():
    c = one(bar(loads=[TemperatureChange(delta=353.15)]), "temperature_change_range")
    assert c.status == "warn" and c.subject == "loads[0].delta" and "80 °C" in c.message and "60 K" in c.hint
    for delta in (80, "80 degC", 350.0, -100):  # differences, however they are written
        assert not findings(bar(loads=[TemperatureChange(delta=delta)]), "temperature_change_range"), delta


# ----------------------------------------------------------------------------------- options and references
def test_a_misspelt_option_is_named_with_the_nearest_one():
    c = one(bar(solver=SolverOptions(extra={"ccx_buckle_acuracy": 1e-6, "error_estimate": False})), "solver_options")
    assert c.status == "warn" and c.subject == "solver.extra.ccx_buckle_acuracy" and "'ccx_buckle_accuracy'" in c.message
    c = one(bar(mesh=MeshRecipe(extra={"wall_thicknes": 0.002})), "mesh_recipe")
    assert c.subject == "mesh.extra.wall_thicknes" and "'wall_thickness'" in c.message
    assert not findings(bar(mesh=MeshRecipe(extra={"wall_thickness": 0.002, "tetwild_epsilon": 1e-3})), "mesh_recipe")


def test_every_key_an_engine_reads_from_solver_extra_is_known():
    """A new option that is missing here would be reported as unknown to a caller who spelt it right."""
    read = set()
    for path in [*SRC.glob("ccx/*.py"), *SRC.glob("studies/*.py"), *SRC.glob("nonlinear/*.py"), *SRC.glob("explicit/*.py"), *SRC.glob("fem/*.py")]:
        text = path.read_text(encoding="utf-8")
        read |= set(re.findall(r"""solver\.extra(?:\.get\(|\[)["']([a-z]\w+)["']""", text))
        read |= set(re.findall(r"""_(?:extra|option)\(study, ["']([a-z]\w+)["']""", text))
    known = preflight.known_solver_extra()
    assert {"ccx_frd_binary", "ccx_buckle_accuracy", "nl_growth_factor"} <= read
    assert known is not None and not {k for k in read if not k.endswith("_")} - known


@pytest.mark.parametrize(("recipe", "subject"), [
    ({"refinements": [LocalSize(faces=F(2), size=0.5)]}, "mesh.refinements[0].size"),  # 0.5 mm typed as 0.5 m
    ({"size": 0.002, "refinements": [LocalSize(faces=F(2), size=0.004)]}, "mesh.refinements[0].size"),
    ({"refinements": [LocalSize(faces=F(2), size=1e-6)]}, "mesh.refinements[0].size"),
    ({"elements_per_circle": 5000}, "mesh.elements_per_circle"),
    ({"elements_through_thickness": 200}, "mesh.elements_through_thickness"),
])
def test_mesh_numbers_that_refine_nothing_or_everything_are_named(recipe, subject):
    c = one(bar(mesh=MeshRecipe(**recipe)), "mesh_recipe")
    assert c.status == "warn" and c.subject == subject


def test_ordinary_mesh_numbers_are_silent():
    recipe = MeshRecipe(size=0.004, elements_per_circle=16, elements_through_thickness=3, refinements=[LocalSize(faces=F(2), size=0.001)])
    assert not findings(bar(mesh=recipe), "mesh_recipe")


def test_an_empty_temperature_from_blocks():
    # the contract refuses a blank id now, when the study is written; the check stays for a study that got past it
    with pytest.raises(ValidationError, match="is not the id of a result"):
        bar(type="thermal_stress", loads=[], temperature_from=" ")
    unchecked = bar(type="thermal_stress", loads=[]).model_copy(update={"temperature_from": " "})
    c = one(unchecked, "temperature_from_empty")
    assert c.status == "fail" and c.subject == "temperature_from"


def test_a_study_checked_against_another_geometry_blocks():
    from fea.core.geometry import GateReport, GeometryModel

    model = GeometryModel(id="geo_b", name="b", source_path="b.step", source_sha256="0", length_unit="mm", unit_scale_to_m=1e-3, bodies=[], faces=[],
                          gate=GateReport(passed=True, checks=[]), brep_path="unused.brep", bbox=(0, 0, 0, 0.2, 0.02, 0.02))
    found = [c for c in check_study(bar(geometry_id="geo_a"), geometry=model) if c.name == "geometry_mismatch"]
    assert len(found) == 1 and found[0].status == "fail" and found[0].subject == "geometry_id"
    assert not [c for c in check_study(bar(geometry_id="geo_b"), geometry=model) if c.name == "geometry_mismatch"]


# ----------------------------------------------------------------------- the stored mesh quality report
def _count_gate(monkeypatch):
    calls = []
    work_out = quality.quality_checks
    monkeypatch.setattr(quality, "quality_checks", lambda *a, **kw: calls.append(1) or work_out(*a, **kw))
    return calls


def _said(checks):
    return [(c.name, c.status, c.message, c.value, c.limit, c.hint) for c in checks]


def test_the_report_stored_with_the_mesh_replaces_the_gate(monkeypatch):
    sliver = moved(MESH, (0, 0, 0))
    sliver.nodes[:, 2] *= 0.02  # flat elements: the gate warns, so there is something to lose
    report = quality.mesh_quality(sliver)
    plain = check_study(bar(), mesh=sliver)
    assert [c for c in plain if c.name.startswith("mesh.") and c.status == "warn"]
    calls = _count_gate(monkeypatch)
    stored = report.model_dump(exclude={"timings"}, mode="json")  # what mesh.json holds under "quality"
    import json

    for given in (json.loads(json.dumps(stored)), report, report.checks):
        assert _said(check_study(bar(), mesh=sliver, mesh_checks=given)) == _said(plain)
    assert not calls


@pytest.mark.parametrize("change", [
    lambda r: r.update(n_tets=r["n_tets"] + 1),
    lambda r: r["faces"][0].update(area=r["faces"][0]["area"] * 1.001),
    lambda r: r["thresholds"].update(max_aspect_ratio=1000.0),
    lambda r: r.pop("thresholds"),
    lambda r: r.update(checks=[c for c in r["checks"] if c["name"] != "mesh.jacobian"]),
    lambda r: r.update(checks=None),
    lambda r: r.update(checks=[{"name": "mesh.jacobian"}]),
    lambda r: r.update(faces=None),
    lambda r: r["faces"][0].update(area="wide"),
], ids=["counts", "area", "looser limits", "no limits", "no verdict", "no checks", "damaged check", "no faces", "damaged area"])
def test_a_report_that_cannot_be_trusted_never_drops_a_check(monkeypatch, change):
    plain = check_study(bar(), mesh=MESH)
    stored = quality.mesh_quality(MESH).model_dump(exclude={"timings"}, mode="json")
    change(stored)
    calls = _count_gate(monkeypatch)
    assert _said(check_study(bar(), mesh=MESH, mesh_checks=stored)) == _said(plain) and calls == [1]


# --------------------------------------------------------------------------------------------- cost
def _slow_groups(mesh: Mesh) -> list[list[int]]:
    """Bodies joined by shared nodes, the plain way."""
    groups = [{int(b)} for b in mesh.body_ids()]
    nodes = {int(b): set(np.unique(mesh.tets[mesh.tet_body == b]).tolist()) for b in mesh.body_ids()}
    for a in nodes:
        for b in nodes:
            if a < b and nodes[a] & nodes[b]:
                ga, gb = next(g for g in groups if a in g), next(g for g in groups if b in g)
                if ga is not gb:
                    groups.remove(gb)
                    ga |= gb
    return sorted(sorted(g) for g in groups)


@pytest.mark.parametrize("seed", range(6))
def test_bodies_are_grouped_as_by_a_plain_count_of_shared_nodes(seed):
    rng = np.random.default_rng(seed)
    parts = [box_mesh((0.1, 0.02, 0.02), (int(rng.integers(1, 6)), 1, 1)) for _ in range(4)]
    mesh = stack(*(moved(m, (0, 0.1 * i, 0)) for i, m in enumerate(parts)))
    mesh.tet_body = (4 * rng.integers(0, 3, mesh.n_tets) + mesh.tet_body).astype(np.int32)  # up to three bodies in each part
    run = preflight._Run(bar(), StudyFacts(bar(), mesh=mesh), PreflightLimits())
    assert preflight.body_groups(run)[0] == _slow_groups(mesh)


def test_the_groups_are_worked_out_once(monkeypatch):
    calls = []
    work_out = preflight.body_groups
    monkeypatch.setattr(preflight, "body_groups", lambda run: calls.append(1) or work_out(run))
    check_study(bar(supports=[Fixed(faces=F(1)), Fixed(faces=F(7))]), mesh=APART)
    assert calls == [1]  # twice before: 9 s each on two bodies with a million elements


def test_the_tagged_surface_is_used_only_when_it_is_the_whole_surface():
    volumes = MESH.corner_volumes()
    faces = np.zeros((MESH.n_tets, 4), dtype=np.int32)
    faces[MESH.tri_tet, MESH.tri_local] = MESH.tri_face
    matched = preflight._body_surface(MESH, 1, faces)  # no volume given: every side of every element is matched
    tagged = preflight._body_surface(MESH, 1, faces, float(volumes.sum()))
    for a, b in zip(matched, tagged, strict=True):
        assert np.array_equal(a, b)
    assert preflight._tagged_surface(MESH, 1, float(volumes.sum())) is not None
    keep = MESH.tri_face != 3
    open_ = Mesh(nodes=MESH.nodes, tets=MESH.tets, tet_body=MESH.tet_body, tris=MESH.tris[keep], tri_face=MESH.tri_face[keep],
                 tri_tet=MESH.tri_tet[keep], tri_local=MESH.tri_local[keep])
    assert preflight._tagged_surface(open_, 1, float(volumes.sum())) is None  # a side is missing
    assert preflight._tagged_surface(MESH, 1, 1.01 * float(volumes.sum())) is None  # a cavity is missing


@pytest.mark.parametrize(("size", "cells"), [
    ((0.1, 0.1, 0.01), (8, 8, 2)),  # 2 layers, flat elements: the check said 1.3 elements, the card and the mesh answer 2
    ((0.1, 0.1, 0.01), (8, 8, 1)), ((0.06, 0.06, 0.004), (15, 15, 1)), ((0.06, 0.06, 0.004), (45, 45, 3)), ((0.2, 0.02, 0.02), (10, 1, 2)), ((0.1, 0.02, 0.002), (50, 10, 1))])
def test_the_walls_are_counted_as_the_card_and_the_mesh_answer_count_them(size, cells):
    from fea.studies.evidence import thickness_evidence

    mesh = box_mesh(size, cells)
    card = thickness_evidence(mesh)
    found = [c for c in check_study(bar(), mesh=mesh) if c.name == "elements_through_thickness"]
    if card.elements_through >= PreflightLimits().min_elements_through_thickness:
        assert not found
        return
    c, = found
    assert c.value == card.elements_through and f"has {card.elements_through:g} element" in c.message
    assert f"= {card.measured:.2g})" in c.message and preflight.format_quantity(card.thickness, "length", 3) in c.message
    assert "wall_thickness that mesh.thickness measures" in c.hint and "mesh.extra.wall_thickness" in c.hint


def test_the_walls_of_several_bodies_are_counted_as_on_the_card():
    from fea.studies.evidence import thickness_evidence

    mesh = stack(box_mesh((0.06, 0.06, 0.012), (12, 12, 3)), moved(box_mesh((0.06, 0.06, 0.004), (12, 12, 1)), (0, 0, 0.1)))
    card = thickness_evidence(mesh)
    c, = [c for c in check_study(bar(), mesh=mesh) if c.name == "elements_through_thickness"]
    assert (c.value, card.body) == (card.elements_through, 2) and "of body 2" in c.message and card.face in c.faces


def test_an_inside_corner_is_sharp_from_the_angle_of_the_card(monkeypatch):
    from fea.fem import error

    assert PreflightLimits().sharp_corner_angle == error.SHARP_EDGE_ANGLE_DEG == 30.0
    monkeypatch.setattr(error, "SHARP_EDGE_ANGLE_DEG", 41.0)
    assert PreflightLimits().sharp_corner_angle == 41.0


def test_the_smallest_height_is_the_smallest_height():
    x = MESH.nodes[MESH.tets[:, :4]]
    plain = min(6.0 * abs(v) / max(np.linalg.norm(np.cross(t[j] - t[i], t[k] - t[i])) for i, j, k in TET_FACES[:, :3])
                for v, t in zip(MESH.corner_volumes(), x, strict=True))
    for block in (7, 65536):
        assert preflight._smallest_height(MESH, MESH.corner_volumes(), block) == pytest.approx(plain, rel=1e-12)


def test_no_heavy_engine_is_loaded_for_a_study_without_free_form_options():
    """``known_solver_extra`` imports five engines: only a study that uses ``solver.extra`` may pay for it."""
    code = ("import sys; from fea.studies.preflight import check_study; from fea.core.testing import box_mesh; "
            "from fea.core.study import *; from fea.core.geometry import FacesById; "
            "s = StudySpec(name='n', type='static', materials=[MaterialAssignment(material='steel')], supports=[Fixed(faces=FacesById(ids=[1]))], "
            "loads=[Gravity()]); check_study(s, mesh=box_mesh((1, 1, 1), (2, 2, 2))); "
            "print([m for m in ('fea.explicit.study_plan', 'fea.nonlinear.study', 'fea.ccx.contact') if m in sys.modules])")
    import subprocess

    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True,
                         env={**__import__("os").environ, "PYTHONPATH": str(SRC.parent)})
    assert out.stdout.strip().splitlines()[-1] == "[]"


def test_a_cooling_study_keeps_its_own_estimate():
    study = heat(InternalHeat(power=5000.0), type="electronics_cooling", environment=CoolingEnvironment(emissivity=0.9))
    assert not findings(study, "heat_balance") and importlib.util.find_spec("fea.cooling") is not None
