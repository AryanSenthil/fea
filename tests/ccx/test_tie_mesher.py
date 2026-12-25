"""Joints of the real mesher through the product: CalculiX's ``*TIE`` ties the nodes the in-house tie takes, and gives its answer.

On these joints one side reaches past the other, or both have a round outline cut into different chords, so some nodes lie just
beside the other side. With the faces on the ``*TIE`` card CalculiX tied such nodes as well (its in-face tolerance), which moved the
answer by up to 23 % of the largest displacement (one node of ``box_on_box``) and 14 % (five nodes of ``pad_on_pad``).
"""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h
import tie_parity_cases as pc

from fea.ccx import run_ccx_study
from fea.ccx.contact import contact_cards, plan_contacts
from fea.core.study import Fixed, ForceLoad
from fea.fem.ties import plan_ties

pytestmark = pytest.mark.ccx

PARITY_TOL = 1e-6  # gate of the plan
#: part -> places (axis, mm, body) of the joint on both bodies, of the held face and of the loaded one
JOINTS = {
    "box_on_box": ((2, 10.0, 1), (2, 10.0, 2), (2, 0.0, 1), (2, 25.0, 2)),
    "boss_on_plate": ((2, 6.0, 1), (2, 6.0, 2), (2, 0.0, 1), (2, 14.0, 2)),
    "pad_on_pad": ((2, 6.0, 1), (2, 6.0, 2), (2, 0.0, 1), (2, 12.0, 2)),
}


@pytest.fixture
def parts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "fem"))
    return importlib.import_module("tie_curved_cases")


@pytest.mark.parametrize("gap", [0.0, 1.0e-5])
@pytest.mark.parametrize(("part", "side"), [("box_on_box", "a"), ("box_on_box", "b"), ("boss_on_plate", "a"), ("boss_on_plate", "b"), ("pad_on_pad", "b")])
def test_a_joint_of_the_mesher_is_that_of_the_in_house_tie(tmp_path, parts, part, side, gap):
    """``pad_on_pad`` with the other side dependent is left out: there CalculiX puts nodes near an edge of a facet onto it (same
    nodes tied, 1.4e-4 apart), which ``test_tie_reactions_ccx.py`` judges by CalculiX's own weights."""
    a, b, held, loaded = (parts.plane_face(part, *place) for place in JOINTS[part])
    mesh = parts.two_meshes(part, 0.004, 0.0028)
    x = mesh.nodes.copy()
    x[np.unique(mesh.tets[mesh.tet_body == 2]), 2] += gap
    mesh = replace(mesh, nodes=x)
    fields = {"supports": [Fixed(faces=h.faces(held))], "loads": [ForceLoad(faces=h.faces(loaded), vector=(200.0, 50.0, 400.0))], "a": a, "b": b}
    study = pc.tied_study("nonlinear_static", extra={"ccx_contact_dependent": side}, **fields)
    study.nonlinear.large_deformation = False
    twin = pc.tied_study(extra={"tie_method": "collocation", "tie_dependent": side}, **fields)
    plan, pairing = plan_contacts(study, mesh)[0], plan_ties(mesh, twin)[0]
    inside = plan.tie_distance <= plan.tie_tolerance
    assert np.array_equal(plan.tie_nodes[inside], pairing.nodes)
    assert ("TYPE=NODE" in contact_cards(study, mesh)[0]) == plan.tie_by_nodes and (plan.tie_by_nodes or part == "boss_on_plate" or inside.all())
    result, ours = run_ccx_study(mesh, study, pc.materials_of(study), workdir=tmp_path), pc.solve_tied(mesh, twin)
    step = result.steps[-1]
    displacement, nodal = pc.apart(step.node_fields["displacement"], ours.u), pc.apart(step.node_fields["reaction_force"], ours.reaction)
    stress = pc.apart(step.elem_fields["stress_ip"], ours.stress)
    print(f"\n[measured] {part}, side {side}, gap {gap:g}: {inside.sum()} of {inside.size} nodes tied, displacement {displacement:.1e}, "
          f"nodal reaction {nodal:.1e}, stress {stress:.1e}")
    assert displacement <= PARITY_TOL and nodal <= PARITY_TOL and stress <= PARITY_TOL
    assert "tied_nodes" not in {c.name for c in result.checks}
