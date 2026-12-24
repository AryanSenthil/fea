"""Numbers from a recorded history (``HistoryValue``) and from two readings (``Combined``): made-up records, then a real run."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from fea.core.geometry import BodiesByName
from fea.core.materials import Material
from fea.core.results import BodyMean, HistoryValue, Provenance, ResultSet, ResultStep, ValueAtPoint
from fea.core.testing import box_mesh
from fea.verify.cases.base import Combined
from fea.verify.harness_extract import ResultView, evaluate, read_combined, read_history

TIME = np.linspace(0.0, 1.0, 11)
#: Force of the floor: nothing, then a triangle that peaks at 0.4 s; a side force that turns round; a second wall far away.
FLOOR = np.interp(TIME, [0.0, 0.2, 0.4, 0.6, 1.0], [0.0, 0.0, 10.0, 0.0, 0.0])
SIDE = np.interp(TIME, [0.0, 0.2, 0.3, 0.5, 0.6, 1.0], [0.0, 0.0, -3.0, 3.0, 0.0, 0.0])


@pytest.fixture(scope="module")
def mesh():
    return box_mesh((1.0, 0.5, 0.5), (2, 1, 1))


def _forces(*columns):
    """(records, walls, 3) with x = the side force and z = the given column."""
    return np.stack([np.stack([SIDE if k == 0 else 0 * SIDE, 0 * TIME, z], axis=1) for k, z in enumerate(columns)], axis=1)


def _summary(**more):
    force = _forces(FLOOR, 2.0 + 0 * TIME)
    steps = np.diff(TIME)[:, None, None]
    impulse = np.concatenate([np.zeros((1, 2, 3)), np.cumsum(0.5 * (force[1:] + force[:-1]) * steps, axis=0)])
    return {
        "contact": {"walls": [{"name": "floor"}, {"name": "ceiling"}], "pairs": []},
        "contact_history": {"time": TIME.tolist(), "wall_force": force.tolist(), "wall_impulse": impulse.tolist(),
                            "pair_force": [[]] * 11, "max_penetration": (1e-6 * FLOOR).tolist()},
        "energy_history": {"time": TIME.tolist(), "kinetic": (5.0 - TIME).tolist(), "internal": (2.0 * TIME).tolist(),
                           "contact_friction": (3.0 * TIME**2).tolist()},
        **more,
    }


def _view(mesh, summary=None, steps=(), complete=True):
    result = ResultSet(study={}, steps=list(steps), provenance=Provenance(backend="test"), summary=_summary() if summary is None else summary)
    steel = Material(name="m", youngs_modulus=2e11, poisson_ratio=0.3, density=7850.0)
    return ResultView(mesh=mesh, result=result, materials={1: steel}, face_ids=lambda names: [], complete=complete,
                      body_ids=lambda selector: [1] if "box" in selector.names else [])


def _read(mesh, summary=None, complete=True, **ask):
    return read_history(_view(mesh, summary, complete=complete), HistoryValue(**ask))


# ------------------------------------------------------------------------------------------------ made-up records
@pytest.mark.parametrize(("ask", "want"), [
    ({"component": "z", "reduce": "max"}, 10.0),
    ({"component": "x", "reduce": "min"}, -3.0),
    ({"component": "z", "reduce": "last"}, 0.0),
    ({"component": "z", "reduce": "time_of_max"}, 0.4),
    ({"component": "x", "reduce": "time_of_min"}, 0.3),
    ({"component": "z", "reduce": "impulse"}, 2.0),  # half of 0.4 s x 10 N
    ({"component": "x", "reduce": "impulse"}, 0.0),
    ({"component": "z", "reduce": "impulse", "since": 0.4}, 1.0),
    ({"component": "z", "reduce": "mean", "since": 0.2, "until": 0.6}, 5.0),
    ({"component": "z", "reduce": "mean", "since": 0.25, "until": 0.55}, 1.75 / 0.3),  # between records: linear in the impulse, 0.125 and 1.875
    ({"component": "z", "reduce": "max", "since": 0.5}, 5.0),
    ({"component": "magnitude", "reduce": "max"}, 10.0),
    ({"component": "z", "reduce": "first_time"}, 0.3),  # the first record with a force
    ({"component": "z", "reduce": "last_time", "level": 5.0}, 0.5),
    ({"component": "z", "reduce": "first_time", "level": 2.5}, 0.25),  # on the line between two records
    ({"component": "z", "reduce": "duration", "level": 2.5}, 0.3),
])
def test_one_wall_of_two(mesh, ask, want):
    for of in ("floor", 0):
        assert _read(mesh, series="wall_force", of=of, **ask).value == pytest.approx(want, abs=1e-12)


def test_a_contact_counts_when_only_its_impulse_shows_it(mesh):
    """A blow between two records leaves no force at either: the impulse the solver summed tells of it."""
    summary = _summary()
    rows = np.asarray(summary["contact_history"]["wall_force"])
    impulse = np.asarray(summary["contact_history"]["wall_impulse"])
    impulse[8:, 0, 2] += 0.01
    summary["contact_history"] |= {"wall_force": rows.tolist(), "wall_impulse": impulse.tolist()}
    assert _read(mesh, summary, series="wall_force", of="floor", component="z", reduce="last_time").value == pytest.approx(0.8)
    assert _read(mesh, summary, series="wall_force", of="floor", component="z", reduce="impulse").value == pytest.approx(2.01)
    del summary["contact_history"]["wall_impulse"]
    got = _read(mesh, summary, series="wall_force", of="floor", component="z", reduce="impulse")
    assert got.value == pytest.approx(2.0) and "trapezoids" in got.detail
    assert _read(mesh, summary, series="wall_force", of="floor", component="z", reduce="last_time").value == pytest.approx(0.6 - 0.1)


def test_all_walls_together_and_a_contact_that_is_not_over(mesh):
    assert _read(mesh, series="wall_force", component="z", reduce="max").value == pytest.approx(12.0)
    assert _read(mesh, series="wall_force", component="z", reduce="mean").value == pytest.approx(4.0)
    late = _read(mesh, series="wall_force", of="ceiling", component="z", reduce="last_time")
    assert late.value == 1.0 and "not over yet" in late.detail


def test_energies_of_the_model_and_of_a_body(mesh):
    assert _read(mesh, series="mechanical", reduce="last").value == pytest.approx(6.0)
    assert _read(mesh, series="contact_friction", reduce="last", until=0.5).value == pytest.approx(0.75)
    assert _read(mesh, series="kinetic", reduce="mean").value == pytest.approx(4.5)
    assert _read(mesh, series="max_penetration", reduce="max").value == pytest.approx(1e-5)
    refused = evaluate(_target(HistoryValue(series="kinetic", of="box", reduce="last")), _view(mesh))
    assert refused.value is None and "summary['body_energy_history'] is missing" in refused.reason
    stored = _summary(body_energy_history={"1": {"kinetic": TIME.tolist(), "internal": (0.5 * TIME).tolist()}})
    assert _read(mesh, stored, series="mechanical", of="box", reduce="last").value == pytest.approx(1.5)


def _target(rule):
    from types import SimpleNamespace

    return SimpleNamespace(name="t", extraction=rule)


@pytest.mark.parametrize(("ask", "summary", "words"), [
    ({"series": "wall_force", "of": "roof", "component": "z", "reduce": "max"}, None, "no contact wall 'roof'; it has floor, ceiling"),
    ({"series": "pair_force", "component": "z", "reduce": "max"}, None, "has no contact pair"),
    ({"series": "wall_force", "component": "z", "reduce": "max"}, {}, "recorded no contact"),
    ({"series": "strain", "reduce": "last"}, None, "recorded no 'strain'"),
    ({"series": "kinetic", "reduce": "max", "until": 2.0}, None, "the records cover 0 to 1 s"),
    ({"series": "kinetic", "reduce": "max", "since": 0.52, "until": 0.55}, None, "no record lies between"),
    ({"series": "wall_force", "of": "floor", "component": "z", "reduce": "first_time", "since": 0.7}, None, "no contact in this time"),
    ({"series": "kinetic", "reduce": "last_time", "level": 9.0}, None, "never exceeds 9"),
])
def test_what_cannot_be_read_says_why(mesh, ask, summary, words):
    got = evaluate(_target(HistoryValue(**ask)), _view(mesh, summary))
    assert got.value is None and words in got.reason


def test_a_pair_whose_force_cancels_is_refused(mesh):
    summary = _summary()
    summary["contact"]["pairs"] = [{"name": "general contact", "why_no_force": "one surface against itself"}]
    summary["contact_history"]["pair_force"] = [None] * 11
    got = evaluate(_target(HistoryValue(series="pair_force", component="z", reduce="max")), _view(mesh, summary))
    assert got.value is None and "one surface against itself" in got.reason


def test_a_run_that_stopped_gives_only_what_lies_before_a_stated_end(mesh):
    ask = {"series": "wall_force", "of": "floor", "component": "z", "reduce": "max"}
    assert "stopped before its end" in _read(mesh, complete=False, **ask).reason
    assert _read(mesh, complete=False, until=0.7, **ask).value == 10.0


def _moving_steps(mesh):
    """The box moves along x: u = t (1 - t), v = 1 - 2 t."""
    out = []
    for k, t in enumerate(TIME):
        u, v = np.zeros((mesh.n_nodes, 3)), np.zeros((mesh.n_nodes, 3))
        u[:, 0], v[:, 0] = t * (1 - t) * (1 + 0 * mesh.nodes[:, 0]), 1 - 2 * t
        out.append(ResultStep(index=k, kind="time", value=float(t), node_fields={"displacement": u, "velocity": v}))
    return out


def test_a_field_followed_over_the_steps(mesh):
    view = _view(mesh, steps=_moving_steps(mesh))
    speed = BodyMean(field="velocity", component="x", bodies=BodiesByName(names=["box"]))
    way = ValueAtPoint(field="displacement", component="x", point=(0.3, 0.2, 0.2))
    assert read_history(view, HistoryValue(series=way, reduce="max")).value == pytest.approx(0.25)
    assert read_history(view, HistoryValue(series=way, reduce="time_of_max")).value == pytest.approx(0.5)
    assert read_history(view, HistoryValue(series=speed, reduce="last_time", level=0.33, until=0.5)).value == pytest.approx(0.335)
    assert read_combined(view, Combined(of=speed)).value == pytest.approx(-1.0)
    early = speed.model_copy(update={"time": 0.25})
    assert read_combined(view, Combined(of=speed, minus=early, over=0.5)).value == pytest.approx(-3.0)
    assert read_combined(view, Combined(of=speed, over=early)).value == pytest.approx(-2.0)
    assert read_combined(view, Combined(of=speed, over=speed.model_copy(update={"time": 0.5}))).reason == "the number to divide by is zero"
    assert "no result at time 3" in read_combined(view, Combined(of=speed.model_copy(update={"time": 3.0}))).reason


@pytest.mark.parametrize("bad", [
    {"series": "wall_force", "reduce": "max"},  # which component
    {"series": "wall_force", "component": "magnitude", "reduce": "impulse"},
    {"series": "kinetic", "component": "x", "reduce": "max"},
    {"series": "kinetic", "reduce": "impulse"},
    {"series": "kinetic", "reduce": "max", "level": 1.0},
    {"series": "strain", "of": "box", "reduce": "last"},
    {"series": "kinetic", "reduce": "max", "since": 1.0, "until": 0.5},
    {"series": "speed", "reduce": "max"},
    {"series": {"kind": "body_mean", "field": "velocity", "component": "x", "time": 1.0}, "reduce": "max"},
])
def test_a_request_that_makes_no_sense_is_refused(bad):
    with pytest.raises(ValidationError):
        HistoryValue(**bad)


# ------------------------------------------------------------------------------------------------ against a real run
@pytest.mark.gpu
def test_readings_agree_with_the_engine_and_with_the_body_mean(tmp_path):
    """The bar on the wall: what is read from the history against the engine's own headline numbers."""
    pytest.importorskip("build123d")
    from fea.core.study import resolve_study
    from fea.core.workspace import Workspace
    from fea.explicit.study import run_explicit_study
    from fea.fem.loads import body_mean
    from fea.geometry.select import resolver_for
    from fea.geometry.store import import_step
    from fea.mesh.generate import generate_mesh
    from fea.verify.cases import get_case

    case = get_case("impact_bar_wall")
    workspace = Workspace(tmp_path / "ws").ensure()
    model = import_step(case.build_geometry(tmp_path / "step"), workspace, name=case.id)
    faces, bodies = resolver_for(model)
    study = resolve_study(case.study_for("coarse"), faces, bodies)
    mesh = generate_mesh(model, study.mesh, workspace=workspace)
    materials = {b: m.material for m in study.materials for b in m.bodies.ids}
    result = run_explicit_study(mesh, study, materials)
    view = ResultView(mesh=mesh, result=result, materials=materials, face_ids=faces, body_ids=bodies)

    (wall,) = result.summary["contact"]["walls"]

    def read(**ask):
        return read_history(view, HistoryValue(series="wall_force", of="wall", component="x", **ask)).value

    assert read(reduce="last_time") == wall["last_contact"] and read(reduce="first_time") == wall["first_contact"]
    assert read(reduce="time_of_max") == wall["peak_time"]
    assert read(reduce="max") == pytest.approx(wall["peak_force"], rel=1e-6)
    assert read(reduce="impulse") == pytest.approx(wall["impulse"][0], rel=1e-12)
    speed = body_mean(mesh, materials, result.steps[-1].node_fields["velocity"], None)[0]
    assert evaluate(case.target("rebound_speed"), view).value == pytest.approx(speed, rel=1e-12)
    momentum = case.study.materials[0].material.density * 1e-5 * (speed + 2.0)
    assert read(reduce="impulse") == pytest.approx(momentum, rel=1e-3), "the impulse is the change of momentum"
