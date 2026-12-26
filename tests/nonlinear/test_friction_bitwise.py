"""Runs with contact and without friction give what they gave before the kernel knew of friction, bit for bit.

``friction_records.json`` was made before the first edit (``made`` in the file says how). A frictional contact with the coefficient 0 is held to
the same records: it is a contact without friction.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import contact_cases as cc
import numpy as np
import pytest
import scipy
import tie_nl_cases as tc

from fea.nonlinear.contact import plan_contacts

STORED = json.loads((Path(__file__).parent / "friction_records.json").read_text(encoding="ascii"))
#: On another machine the last digits differ: the largest values of a field against the stored ones.
ELSEWHERE_TOL = 1.0e-9
QUICK = [name for name in cc.RECORDED_CONTACTS if name != "hertz"]


def assert_same(got: dict, want: dict) -> None:
    if {"processor": platform.processor(), "numpy": np.__version__, "scipy": scipy.__version__} == STORED["machine"]:
        assert got == want
        return
    assert got["increments"] == want["increments"] and got["closed"] == want["closed"]
    for field, values in want["picked"].items():
        a, b = (np.array([float.fromhex(v) for _, v in side]) for side in (values, got["picked"][field]))
        assert np.abs(a - b).max() <= ELSEWHERE_TOL * np.abs(a).max(), field


def test_every_recorded_run_is_there():
    assert set(STORED["runs"]) == set(cc.RECORDED_CONTACTS)


@pytest.mark.parametrize("how", [{}, {"kind": "frictional", "friction": 0.0}], ids=["frictionless", "coefficient 0"])
@pytest.mark.parametrize("name", QUICK)
def test_a_run_without_friction_is_what_it_was(name, how):
    result, contacts = cc.RECORDED_CONTACTS[name](how)
    assert_same(cc.contact_record_of(result, contacts), STORED["runs"][name])
    assert not contacts.has_friction and result.state.contact_elastic is None and result.summary["symmetric_tangent"]
    assert all(report.n_sliding == 0 for report in result.reports)
    assert "sliding_share" not in result.steps[-1].meta and "contact_shear" not in result.steps[-1].node_fields
    assert "held_by_friction" not in result.summary["contact"]


@pytest.mark.slow
def test_the_coarse_ball_is_what_it_was(tmp_path):
    result, contacts = cc.RECORDED_CONTACTS["hertz"]({}, tmp_path)
    if contacts.mesh.content_hash() != STORED["runs"]["hertz"]["mesh"]:
        pytest.skip("the mesher of this machine makes another mesh of the ball")
    assert_same(cc.contact_record_of(result, contacts), STORED["runs"]["hertz"])


def test_a_coefficient_of_zero_is_said():
    spec = cc.guided(contacts=[cc.touching(*cc.JOINT, kind="frictional")])
    plan, = plan_contacts(tc.two_blocks(), spec, tc.materials_of(spec), finite=False, friction=True)
    assert plan.ok and plan.friction == 0.0 and any("coefficient 0" in note for note in plan.notes)
