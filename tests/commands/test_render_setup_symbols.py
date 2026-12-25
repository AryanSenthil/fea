"""setup.render: moments and general contact are on the picture, and what is not is still said in words."""

from __future__ import annotations

import pytest
from test_study_parts import FIXED, ask, study_shop


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return study_shop(tmp_path_factory)


def test_general_contact_is_drawn_and_a_far_wall_is_said(shop, can_render):
    made = ask(shop.ws, "study.create", name="Drop, drawn", type="dynamic", geometry_id=shop.bar, material="steel", transient={"duration": "20 us", "scheme": "explicit"})
    ask(shop.ws, "study.update", study_id=made.study_id, add={"initial_velocity": [{"velocity": [0, 0, "-4 m/s"]}], "general_contact": {}, "supports": [FIXED],
                                                               "rigid_walls": [{"point": [0, 0, "-5.01 mm"], "normal": [0, 0, 1]}, {"point": [0, 0, "-2 m"], "normal": [0, 0, 1]}]})
    shown = ask(shop.ws, "setup.render", study_id=made.study_id, views=["iso"])
    assert shown.notes[0].startswith("Not on the picture, so confirm it in words: Rigid wall: through (0, 0, -2) m") and "General contact" not in shown.notes[0]
    rows = {line.split(" ", 1)[0]: line for line in shown.conditions}
    assert list(rows) == ["S1", "V1", "W1", "W2", "G1"] and "not drawn" not in rows["G1"] and rows["W2"].endswith("not drawn, too far from the part")
    assert "4 conditions drawn on the grey part, each with its tag, and 1 only in the list" in shown.description
