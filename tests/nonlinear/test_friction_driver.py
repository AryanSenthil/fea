"""Friction through the driver: how fast it converges, with ties, symmetry planes and plastic parts, and what the run says."""

from __future__ import annotations

import dataclasses
import json
import logging

import contact_cases as cc
import numpy as np
import pytest
import tie_nl_cases as tc
from nonlinear_helpers import faces, traction_vector
from scipy.spatial import cKDTree

from fea.core.errors import ConvergenceError
from fea.core.mesh import TET_FACES, Mesh
from fea.core.study import Displacement, Fixed, Frictionless
from fea.core.testing import box_mesh
from fea.nonlinear.history import LoadHistory
from fea.nonlinear.linsolve import SparseLU

#: The forces between the bodies against the load, over the load; the least power with which the residual falls; half a model against the whole one.
FORCE_TOL, POWER, HALF_TOL = 1.0e-9, 1.5, 1.0e-4
P, MU, TOP = cc.P, cc.MU, 12
AREA = 1e-4  # m^2, of the upper block of ``pushed_block``


def held_base(contacts=None, bodies=(1, 2), material=cc.STEEL, **fields):
    return cc.study([Fixed(faces=faces(5))], [cc.rubbing()] if contacts is None else contacts, {body: material for body in bodies}, **fields)


def pushed(mesh: Mesh, q: float) -> np.ndarray:
    return traction_vector(mesh, TOP, (q * MU * P, 0.0, -P))


@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_near_the_limit_in_one_increment(model):
    """0.95 of what friction holds, at once: the forces are the loads, points slide (each in its own direction, so the sum stays below the limit), and the residual falls fast."""
    mesh, spec = cc.pushed_block(), held_base()
    contacts = cc.contact_set(mesh, spec, finite=model == "svk")
    states = cc.watched_states(contacts)
    result = cc.run(mesh, spec, model=model, contacts=contacts, f_ext=pushed(mesh, 0.95), steps=cc.steps_of(1.0), controls=cc.TIGHT)
    report, = result.reports
    row, = result.steps[-1].meta["contacts"]
    want = np.array([0.95 * MU * P * AREA, 0.0, -P * AREA])
    off = max(np.abs(np.array(row["force"]) - want).max(), np.abs(np.array(row["force_b"]) + want).max(),
              np.abs(np.array(row["friction_force"]) - [want[0], 0.0, 0.0]).max() if model == "linear_elastic" else 0.0) / np.abs(want).max()
    falls = [r for r in report.residuals if 1e-9 < r < 1e-1]
    powers = [np.log(c / b) / np.log(b / a) for a, b, c in zip(falls, falls[1:], falls[2:], strict=False)]
    share = result.steps[-1].meta["sliding_share"]
    print(f"\n{model}: forces off by {off:.1e}, share {share:.6f}, sliding {report.n_sliding} of {report.n_closed}, "
          f"residuals {[f'{r:.1e}' for r in report.residuals]}, powers {np.round(powers, 2)}")
    assert off < FORCE_TOL and share == pytest.approx(0.95, abs=1e-3)
    assert 0 < report.n_sliding <= report.n_closed and report.n_sliding == np.count_nonzero(states[-1][1].sliding)
    assert powers[-1] > POWER


def test_the_residual_falls_fast_while_the_whole_face_slides():
    """Pressed and then moved well beyond the grip on a path that turns: the increments of the slide end with a power above 1.5.

    The first residual of an increment holds the whole prescribed movement, which one linear step meets: it is not of the fall."""
    mesh, spec = cc.pushed_block(), cc.base_held(Displacement(faces=faces(TOP), ux=1.0, uy=1.0))
    u0, down = cc.supports_of(mesh, spec).u0, traction_vector(mesh, TOP, (0.0, 0.0, -P))
    moments = [0.0, 0.25, 0.5, 0.75, 1.0]
    history = LoadHistory(points=(0.25, 0.5, 0.75), turns=(0.25, 0.5, 0.75), held=lambda t: np.where(np.arange(u0.size) % 3 == 0, np.interp(t, moments, [0.0, 0.0, 2e-5, 2e-5, 0.0]),
                                                np.interp(t, moments, [0.0, 0.0, 0.0, 2e-5, 2e-5])) * u0)
    contacts = cc.contact_set(mesh, spec, finite=True)
    result = cc.run(mesh, spec, model="svk", contacts=contacts, f_ext=lambda t: min(1.0, 4 * t) * down, history=history, steps=cc.steps_of(0.25), controls=cc.TIGHT)
    last = result.reports[-1]
    assert last.n_sliding == last.n_closed > 0
    powers = []
    for report in result.reports[2:]:
        falls = [r for r in report.residuals[1:] if r > 3e-11]
        powers += [np.log(falls[-1] / falls[-2]) / np.log(falls[-2] / falls[-3])] if len(falls) > 2 else []
        print(f"\n{[f'{r:.1e}' for r in report.residuals]} powers {np.round(powers, 2)}")
    assert len(powers) >= 2 and min(powers) > POWER


@pytest.mark.parametrize("following", ["a", "b"])
@pytest.mark.parametrize("both", [False, True], ids=["one body in contact", "both"])
def test_nodes_that_are_tied_and_rub(both, following):
    """Body 3 is tied to the side of body 2, whose lower edge lies in the contact with friction: the base takes the load to round-off."""
    low = box_mesh((0.03, 0.02, 0.01), (5, 4, 2), body=1)
    upper = tc.shift_faces(box_mesh((0.01, 0.01, 0.01), (3, 3, 3), origin=(0.005, 0.004, 0.01), body=2), 6)
    side = tc.shift_faces(box_mesh((0.005, 0.01, 0.01), (2, 4, 4), origin=(0.015, 0.004, 0.01), body=3), 12)
    mesh = tc.merge_meshes([low, upper, side])
    spec = held_base([cc.rubbing(sides=((6,), (11, 17) if both else (11,))), cc.touching((8,), (13,), "bonded")], (1, 2, 3))
    contacts = cc.contact_set(mesh, spec, following=following)
    states = cc.watched_states(contacts)
    load = pushed(mesh, 0.6)
    result = cc.run(mesh, spec, contacts=contacts, f_ext=load, controls=cc.TIGHT)
    tied = np.union1d(mesh.face_nodes(8), mesh.face_nodes(13))
    dependent = np.unique(np.concatenate([tie.dependent for tie in cc.supports_of(mesh, spec).ties]))
    assert np.isin(dependent, tied).all() and (np.isin(dependent, contacts.nodes).any() or np.isin(dependent, contacts.other_nodes).any()) == both
    shared = np.intersect1d(tied, np.union1d(contacts.nodes, contacts.other_nodes))
    want = load.reshape(-1, 3).sum(axis=0)
    row = result.steps[-1].meta["contacts"][0]
    off = np.abs(np.array(row["force"]) - want).max() / np.abs(want).max()
    print(f"\n{shared.size} nodes tied and in contact, force off by {off:.1e}, iterations {[r.iterations for r in result.reports]}, "
          f"sliding {np.count_nonzero(states[-1][1].sliding)}")
    assert shared.size > 0 and off < FORCE_TOL


def half_and_whole() -> tuple[Mesh, Mesh]:
    """Half of a small block on half of a large one, cut at y = 0 (faces 3 and 9), and the whole model with the mesh mirrored."""
    swap, local = np.array([1, 0, 2, 3, 4, 6, 5, 8, 7, 9]), np.array([0, 1, 3, 2])  # corners 0 and 1 change places: so do their two facets
    halves, wholes = [], []
    for k, part in enumerate((box_mesh((0.02, 0.01, 0.01), (4, 2, 2), body=1), box_mesh((0.01, 0.005, 0.005), (3, 2, 2), origin=(0.005, 0.0, 0.01), body=2))):
        part = tc.shift_faces(part, 6 * k)
        halves.append(part)
        tets, facets = part.tets[:, swap], local[part.tri_local]
        other = dataclasses.replace(part, nodes=part.nodes * [1.0, -1.0, 1.0], tets=tets, tris=tets[part.tri_tet[:, None], TET_FACES[facets]], tri_local=facets, meta={})
        whole, _ = tc.welded(tc.merge_meshes([dataclasses.replace(part, meta={}), other]))
        keep = np.abs(whole.nodes[whole.tris][:, :, 1]).max(axis=1) > 1e-12  # not the cut
        whole = dataclasses.replace(whole, tris=whole.tris[keep], tri_face=whole.tri_face[keep], tri_tet=whole.tri_tet[keep], tri_local=whole.tri_local[keep], meta={})
        whole.validate()
        wholes.append(whole)
    return tc.merge_meshes(halves), tc.merge_meshes(wholes)


@pytest.mark.parametrize("q", [0.5, 0.9])
def test_a_symmetry_plane_through_the_contact(q):
    """Not to round-off: the cut polygons of the whole model are not themselves symmetric, and with friction every point decides for itself."""
    half, whole = half_and_whole()
    answers = []
    for mesh, supports in ((half, [Fixed(faces=faces(5)), Frictionless(faces=faces(3, 9))]), (whole, [Fixed(faces=faces(5))])):
        spec = cc.study(supports, [cc.rubbing()])
        answers.append(cc.run(mesh, spec, f_ext=pushed(mesh, q), controls=cc.TIGHT))
    keys = [np.column_stack([mesh.nodes, np.isin(np.arange(mesh.n_nodes), tc.body_nodes(mesh, 2))]) for mesh in (half, whole)]
    away, at = cKDTree(keys[1]).query(keys[0])
    off = np.abs(answers[0].u - answers[1].u[at]).max() / np.abs(answers[1].u).max()
    print(f"\nhalf against whole {off:.1e}, sliding {answers[0].reports[-1].n_sliding} and {answers[1].reports[-1].n_sliding}, "
          f"shares {[a.steps[-1].meta['sliding_share'] for a in answers]}")
    assert away.max() < 1e-12 and answers[0].reports[-1].n_sliding > 0
    assert off < HALF_TOL
    for answer in answers:
        assert answer.steps[-1].meta["sliding_share"] == pytest.approx(q, abs=1e-3)


def plastic_case(q: float):
    """Three blocks: the upper two are tied, all of them yield, and the lower joint has friction."""
    mesh = cc.stack(0.0, 0.0)
    spec = held_base([cc.rubbing(), cc.touching((12,), (17,), "bonded")], (1, 2, 3), tc.HARDENING)
    pressure = 230e6
    return mesh, spec, traction_vector(mesh, 18, (q * MU * pressure, 0.0, -pressure)), pressure


def test_plastic_parts_with_large_deformation_and_a_tie():
    mesh, spec, load, pressure = plastic_case(0.5)
    contacts = cc.contact_set(mesh, spec, finite=True)
    result = cc.run(mesh, spec, model="j2_log", contacts=contacts, f_ext=load, steps=cc.steps_of(0.25), controls=cc.TIGHT)
    row, want = result.steps[-1].meta["contacts"][0], load.reshape(-1, 3).sum(axis=0)
    #: By hand: the yielding column leans over, and the loads act on the joint as it lies in the end.
    triangles = (mesh.nodes + result.u)[mesh.tris[mesh.tri_face == 6][:, :3]]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]).sum(axis=0)
    normal /= np.linalg.norm(normal)
    across = float(want @ normal)
    hand, share = np.linalg.norm(want - across * normal) / (MU * abs(across)), result.steps[-1].meta["sliding_share"]
    off = np.abs(np.array(row["force"]) - want).max() / np.abs(want).max()
    print(f"\nplastic points {result.reports[-1].plastic_points}, sliding {result.reports[-1].n_sliding} of {result.reports[-1].n_closed}, force off by {off:.1e}, "
          f"iterations {[r.iterations for r in result.reports]}, share {share:.5f}, by hand {hand:.5f} at a tilt of {np.arcsin(normal[0]):.2e} rad")
    assert result.reports[-1].plastic_points > 0 and off < FORCE_TOL
    assert share == pytest.approx(hand, abs=0.01)


def test_plastic_parts_stop_with_the_name_of_what_stopped_them():
    mesh, spec, load, _ = plastic_case(1.05)
    with pytest.raises(ConvergenceError) as info:
        cc.run(mesh, spec, model="j2_log", f_ext=load, steps=cc.steps_of(0.25))
    print(f"\n{info.value.code}: {info.value.message}\nshare {info.value.details['sliding_share']}")
    assert info.value.code == "contact_slides" and info.value.details["sliding_share"] > 0.995


def test_the_run_says_what_the_friction_did(caplog):
    """The matrix is not symmetric, so no count of negative pivots is passed on; the steps, the summary and the reports carry the friction."""
    mesh, spec = cc.pushed_block(), held_base()
    solve = SparseLU()
    with caplog.at_level(logging.WARNING):
        result = cc.run(mesh, spec, f_ext=pushed(mesh, 0.8), linear_solve=solve)
    said = [r.getMessage() for r in caplog.records if "not symmetric" in r.getMessage()]
    assert len(said) == 1 and "contact with friction" in said[0] and "follower" not in said[0]
    step, summary = result.steps[-1], result.summary
    assert not summary["symmetric_tangent"] and all(report.negative_pivots is None for report in result.reports)
    json.dumps({"meta": step.meta, "summary": summary, "reports": [report.to_dict() for report in result.reports]})
    assert result.reports[-1].to_dict()["n_sliding"] == result.reports[-1].n_sliding > 0
    row, = step.meta["contacts"]
    assert set(row) >= {"friction", "stick_stiffness", "friction_force", "friction_force_b", "max_shear", "sticking_area", "sliding_area", "friction_used", "max_elastic_slip"}
    assert summary["contact"]["contacts"] == [row]
    assert summary["contact"]["held_by_friction"] == ["body 2: translation along x", "body 2: translation along y", "body 2: rotation about z"]
    for name in ("contact_shear", "contact_slip"):
        assert step.node_fields[name].shape == (mesh.n_nodes, 3)
    assert result.state.contact_elastic.shape[1] == 2


def test_the_marks_of_a_contact_name_its_friction():
    mesh = tc.two_blocks()
    smooth, rough, other = (cc.contact_set(mesh, held_base([contact])).marks()[0] for contact in (cc.touching(*cc.JOINT), cc.rubbing(), cc.rubbing(0.31)))
    assert "friction" not in smooth and rough != other and rough["points"] == smooth["points"]
    assert (rough["friction"], rough["stick_stiffness"]) == (MU, rough["stiffness"])


def test_one_contact_with_friction_beside_one_without():
    """The row and the points of the smooth joint say nothing of friction, and it carries no shear."""
    mesh = cc.stack(0.0, 0.0)
    spec = cc.study([Fixed(faces=faces(5)), Frictionless(faces=faces(13, 15))], [cc.rubbing(), cc.touching((12,), (17,))], {body: cc.STEEL for body in (1, 2, 3)})
    contacts = cc.contact_set(mesh, spec)
    states = cc.watched_states(contacts)
    load = traction_vector(mesh, 18, (0.0, 0.0, -P)) + traction_vector(mesh, 12, (0.2 * P, 0.0, 0.0))
    result = cc.run(mesh, spec, contacts=contacts, f_ext=load, controls=cc.TIGHT)
    rough, smooth = result.steps[-1].meta["contacts"]
    assert "friction_force" not in smooth and not states[-1][1].elastic[contacts.owner == 1].any()
    assert rough["friction_force"][0] == pytest.approx(0.2 * P * tc.SIDE**2, rel=1e-8)
    assert np.abs(np.array(smooth["force"])[:2]).max() < 1e-9 * abs(smooth["force"][2])
