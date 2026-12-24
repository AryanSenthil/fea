"""The loads of a stored study in words, and the critical load of a buckling result."""

import math

import numpy as np
import pytest

from fea.core.results import Provenance, ResultSet, ResultStep
from fea.core.testing import box_mesh
from fea.results import loads, query


def faces(*ids):
    return {"by": "id", "ids": list(ids)}


def study(*items, type="static", **more):
    return {"type": type, "loads": list(items), **more}


FORCE = {"kind": "force", "faces": faces(4), "vector": [-500.0, 0.0, 0.0]}
PUSH = {"kind": "pressure", "faces": faces(2), "magnitude": 2e6}


def test_the_main_load_in_words():
    assert loads.main_load(study(FORCE)) == "force 500 N in -X on face 4"
    assert loads.main_load(study(PUSH, FORCE)) == "force 500 N in -X on face 4 (and 1 more)"  # a force before a pressure
    small = {**FORCE, "faces": faces(7), "vector": [0.0, 20.0, 0.0]}
    assert loads.main_load(study(small, FORCE, PUSH)) == "force 500 N in -X on face 4 (and 2 more)"  # the larger of two forces
    assert loads.main_load(study(PUSH)) == "pressure 2 MPa on face 2"
    heat = {"type": "thermal", "thermal": [{"kind": "fixed_temperature", "faces": faces(4), "temperature": 363.15}]}
    assert loads.main_load(heat) == "fixed temperature 90 °C on face 4"
    pulled = {"type": "static", "supports": [{"kind": "displacement", "faces": faces(3), "ux": 1e-3}]}
    assert "face 3" in loads.main_load(pulled) and "1 mm" in loads.main_load(pulled)


def test_the_heat_that_strains_a_part_and_what_sets_it_in_motion_are_loads():
    """A thermal stress study with heat only, and a drop, had an empty load."""
    heat = {"type": "thermal_stress", "thermal": [{"kind": "fixed_temperature", "faces": faces(4), "temperature": 363.15},
                                                  {"kind": "convection", "faces": faces(1), "coefficient": 10.0, "ambient_temperature": 293.15}]}
    assert loads.main_load(heat) == "fixed temperature 90 °C on face 4 (and 1 more)"
    assert loads.main_load({**heat, "loads": [FORCE]}) == "force 500 N in -X on face 4 (and 2 more)"
    assert loads.main_load({**heat, "temperature_from": "res_1"}) == "temperatures from result 'res_1'"  # its own heat is not solved then
    assert loads.main_load({**heat, "type": "static"}) == ""  # a static study does not use it
    fall = {"velocity": [0.0, 0.0, -4.0], "bodies": {"by": "id", "ids": [1]}}
    floor = {"point": [0.0, 0.0, -0.01], "normal": [0.0, 0.0, 1.0]}
    drop = {"type": "dynamic", "loads": [{"kind": "gravity"}], "initial_velocity": [fall], "rigid_walls": [floor]}
    assert loads.main_load(drop) == "start velocity 4 m/s in -Z for body 1 (and 1 more)"  # gravity; a wall at rest is no load
    assert loads.main_load({**drop, "loads": [], "initial_velocity": [{**fall, "velocity": [0.0, 0.0, 0.0]}]}) == ""
    press = {**drop, "loads": [], "initial_velocity": [], "rigid_walls": [floor, {**floor, "velocity": [0.0, 0.0, 1.5]}]}
    assert loads.main_load(press).startswith("rigid wall") and "moving at 1.5 m/s in +Z" in loads.main_load(press)


def test_a_study_without_a_readable_load_gives_no_text_and_no_error():
    assert loads.main_load({}) == "" and loads.main_load({"type": "modal"}) == ""
    assert loads.main_load(study({"kind": "force"}, {"kind": "no such load"}, FORCE)) == "force 500 N in -X on face 4"
    assert loads.critical_load({}, 3.0) is None and loads.critical_load({"type": "thermal"}, 3.0) is None
    assert loads.critical_load(study(FORCE), math.nan) is None


def test_the_critical_load_is_the_factor_times_the_applied_load():
    down = {**FORCE, "vector": [0.0, 0.0, -500.0]}
    out = loads.critical_load(study(down, type="buckling"), 90.0896)
    assert out["value"] == pytest.approx(45044.8) and out["unit"] == "N" and out["factor"] == 90.0896
    assert out["short"] == "45.04 kN in -Z"
    assert out["text"] == "force 45.04 kN in -Z on face 4, which is 90.09 times the applied 500 N in -Z"
    back = loads.critical_load(study(down, type="buckling"), -2.0)  # the reversed load buckles the part
    assert back["short"] == "1 kN in +Z" and back["value"] == pytest.approx(1000.0)
    pushed = loads.critical_load(study(PUSH, type="buckling"), 3.0)
    assert pushed["short"] == "6 MPa" and pushed["value"] == pytest.approx(6e6) and pushed["unit"] == "Pa"


def test_several_loads_have_no_single_critical_number():
    out = loads.critical_load(study(FORCE, PUSH, type="buckling"), 10.0)
    assert out["value"] is None and out["unit"] is None and out["short"] == "10 times all 2 loads"
    assert [(r["value"], r["unit"]) for r in out["loads"]] == [(pytest.approx(5000.0), "N"), (pytest.approx(2e7), "Pa")]
    assert "5 kN in -X" in out["text"] and "20 MPa" in out["text"]


def test_the_buckling_summary_gives_the_critical_load():
    mesh = box_mesh((0.2, 0.02, 0.02), (4, 1, 1))
    steps = [ResultStep(index=k, kind="buckling_mode", value=v, node_fields={"displacement": np.ones((mesh.n_nodes, 3))})
             for k, v in enumerate([-1.5, 2.0, 3.25])]

    def summary(stored):
        return query.result_summary(ResultSet(study=stored, steps=steps, provenance=Provenance(backend="synthetic")), mesh)

    s = summary(study(FORCE, type="buckling"))
    assert s["load_factors"]["critical"] == 2.0  # the lowest positive factor, not the reversed load
    assert s["critical_load"]["short"] == "1 kN in -X" and s["critical_load"]["value"] == pytest.approx(1000.0)
    assert "critical_load" not in summary({"type": "buckling"})  # no readable load: nothing is claimed
