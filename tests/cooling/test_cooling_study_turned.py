"""The cooling study of a part that is turned in space: the gaps are found on the mesh, so nothing changes."""

import numpy as np
import pytest
from cooling_parts import (
    block_part,
    faces_with,
    pin_in_a_pocket,
    plate_fin_part,
    rotation,
    turned,
    turned_air,
)

from fea.cooling.study import run_cooling_study
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import (
    CoolingEnvironment,
    HeatFlow,
    InternalHeat,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
)

pytest.importorskip("fea.fem.thermal")
pytest.importorskip("fea.studies.inhouse")

ALUMINIUM = get_material("aluminum_6061_t6")
PARTS = {
    "five fins": lambda: plate_fin_part(width=0.05, length=0.08, height=0.02, thickness=0.002, count=5, base=0.004),
    "pin in a pocket": pin_in_a_pocket,
}
ROTATIONS = {
    "quarter turn about z": rotation((0, 0, 1), 90.0),
    "30 deg about z": rotation((0, 0, 1), 30.0),
    "40 deg about x": rotation((1, 0, 0), 40.0),
    "73 deg about a skew axis": rotation((1, 2, 3), 73.0),
    "two turns": rotation((0, 1, 0), -110.0) @ rotation((3, -1, 2), 17.0),
}
AIR = {"still air": {}, "wind askew": {"velocity": (1.0, 2.0, 0.5), "emissivity": 0.8}}


@pytest.mark.parametrize("part", PARTS)
@pytest.mark.parametrize("air", AIR)
def test_a_turned_part_reaches_the_same_temperatures(part, air):
    """5 W into the underside. Gravity and the air stream are turned with the part: the same faces lie in gaps, with the
    same film coefficients, and every face reaches the same temperature."""
    mesh, model = PARTS[part]()
    materials = {int(b): ALUMINIUM for b in mesh.body_ids()}
    heated = faces_with(model, (0, 0, -1))
    results = {}
    for turn, matrix in {"none": np.eye(3), **ROTATIONS}.items():
        study = StudySpec(name="turned", type="electronics_cooling", thermal=[HeatFlow(faces=FacesById(ids=heated), power=5.0)],
                          materials=[MaterialAssignment(bodies=BodiesById(ids=sorted(materials)), material="aluminum_6061_t6")],
                          environment=turned_air(CoolingEnvironment, matrix, **AIR[air]), solver=SolverOptions(device="cpu"))
        turned_mesh, turned_model = (mesh, model) if turn == "none" else turned(mesh, model, matrix)
        result = run_cooling_study(turned_mesh, study, materials, turned_model)
        results[turn] = result.summary["max_temperature"], {row["face"]: row for row in result.steps[0].meta["films"]}, [a.text for a in result.assumptions]
    hottest, rows, said = results.pop("none")
    in_gaps = [i for i, row in rows.items() if row["gap"] is not None]
    assert len(in_gaps) == {"five fins": 12, "pin in a pocket": 9}[part]
    assert any("measured on the mesh" in text for text in said) and not any("bounding boxes" in text for text in said)
    for other_hottest, other, other_said in results.values():
        # the hottest point is 52.6 and 29.4 degC (fins), 67.0 and 34.3 degC (pocket); measured difference 1.2e-9 K at most
        assert other_hottest == pytest.approx(hottest, abs=1e-7)
        assert not any("not square to the coordinate axes" in text for text in other_said)
        for i, row in rows.items():
            assert (other[i]["gap"] is None) == (row["gap"] is None)
            assert other[i]["surface_temperature"] == pytest.approx(row["surface_temperature"], abs=1e-7)  # K; measured 1.2e-9
            assert other[i]["film_coefficient"] == pytest.approx(row["film_coefficient"], rel=1e-9)  # measured 8.5e-12
            if row["gap"] is not None:
                assert (other[i]["gap"]["wall"], other[i]["gap"]["across"]) == (row["gap"]["wall"], row["gap"]["across"])
                assert other[i]["gap"]["width"] == pytest.approx(row["gap"]["width"], rel=1e-12)


@pytest.mark.parametrize("turn", ROTATIONS)
def test_a_wall_that_gets_no_heat_is_known_as_such_on_a_turned_part(turn):
    """A 4 mm plate with 3 W in it stands 3 mm from a second plate that shares no node with it and gets no heat. The gap
    between them is found on the mesh in any direction, and it is still a channel with one heated wall: same faces,
    same film, same temperatures as before the part was turned."""
    mesh, model = block_part([0, 0.004, 0.007, 0.011], np.linspace(0, 0.06, 4), np.linspace(0, 0.08, 5),
                             np.array([1, 0, 2]).reshape(3, 1, 1).repeat(3, 1).repeat(4, 2))
    inner = faces_with(model, (1, 0, 0), at=0.004)[0]  # the heated plate's side of the gap
    across = faces_with(model, (-1, 0, 0), at=0.007)[0]
    materials = {1: ALUMINIUM, 2: ALUMINIUM}
    results = []
    for matrix in (np.eye(3), ROTATIONS[turn]):
        study = StudySpec(name="turned", type="electronics_cooling", thermal=[InternalHeat(bodies=BodiesById(ids=[1]), power=3.0)],
                          materials=[MaterialAssignment(bodies=BodiesById(ids=[1, 2]), material="aluminum_6061_t6")],
                          environment=turned_air(CoolingEnvironment, matrix), solver=SolverOptions(device="cpu"))
        part = (mesh, model) if not results else turned(mesh, model, matrix)
        result = run_cooling_study(part[0], study, materials, part[1])
        results.append((result, {row["face"]: row for row in result.steps[0].meta["films"]}))
    (straight, rows), (askew, other) = results
    assert rows[inner]["gap"]["across"] == across and rows[inner]["gap"]["heated_walls"] == 1
    assert rows[inner]["correlations"][0]["inputs"]["heated walls"] == 1
    for i in (inner, across):
        assert (other[i]["gap"]["wall"], other[i]["gap"]["across"], other[i]["gap"]["heated_walls"]) == (
            rows[i]["gap"]["wall"], rows[i]["gap"]["across"], 1)
        assert other[i]["gap"]["width"] == pytest.approx(0.003, rel=1e-9)
        assert other[i]["film_coefficient"] == pytest.approx(rows[i]["film_coefficient"], rel=1e-9)
    assert askew.summary["max_temperature"] == pytest.approx(straight.summary["max_temperature"], abs=1e-7)
    for result in (straight, askew):
        assert any("2 of them lie in gaps with a wall that gets no heat" in a.text for a in result.assumptions)
