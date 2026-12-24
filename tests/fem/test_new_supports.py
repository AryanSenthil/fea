"""Supports on edges: which nodes an edge selector finds, and a stress state that three edge supports leave exact."""

import numpy as np
import pytest
from test_new_loads import ALU, NU, E, hollow_shaft, ids, study, two_boxes

from fea.core.errors import InputError, NotSupportedError, SelectionError
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem.constraints import build_constraints, edge_nodes
from fea.studies.run import run_study

X0, X1, Y0, Y1, Z0, Z1 = (BOX_FACES[k] for k in ("x0", "x1", "y0", "y1", "z0", "z1"))
#: A state the elements hold exactly, after a direct solve.
ROUND_OFF = 1e-9
#: Simply supported beam, length over height 20, against Timoshenko: measured -1.9e-3, 2.1e-4 and 8.9e-4 with 1, 2 and 4
#: elements through the height (2 here). The last grows again because the support line dents in, which beam theory leaves out.
BEAM_TOL = 2e-3


def edge(a, b, **more):
    return {"kind": "edge_displacement", "edges": {"faces_a": ids(*a), "faces_b": ids(*b), **more.pop("near", {})}, **more}


def test_an_edge_is_every_node_both_faces_have_there():
    mesh = box_mesh((2, 1, 1), (4, 3, 2))
    x, y, z = mesh.nodes.T
    found = edge_nodes(mesh, X0, Z0)
    assert np.array_equal(found, np.flatnonzero((x == 0) & (z == 0))) and found.size == 7  # 4 corners and 3 mid nodes
    assert np.array_equal(edge_nodes(mesh, Z0, X0), found)
    around = edge_nodes(mesh, Z1, [X0, X1, Y0, Y1])
    assert np.array_equal(around, np.flatnonzero((z == 1) & ((x == 0) | (x == 2) | (y == 0) | (y == 1))))
    assert np.array_equal(edge_nodes(mesh, [X0, Z0], [X0, Z0]), found)  # one set, both sides: the edge between its faces
    with pytest.raises(SelectionError, match="do not share an edge"):
        edge_nodes(mesh, X0, X1)
    with pytest.raises(SelectionError, match="do not share an edge"):
        edge_nodes(mesh, X0, X0)


def test_near_keeps_one_of_two_edges_and_refuses_a_tie():
    mesh = box_mesh((2, 1, 1), (4, 3, 2))
    x, _, z = mesh.nodes.T
    both = edge_nodes(mesh, Z0, [X0, X1])
    assert np.array_equal(both, np.flatnonzero((z == 0) & ((x == 0) | (x == 2))))
    assert np.array_equal(edge_nodes(mesh, Z0, [X0, X1], near=(1.4, 0.2, 0)), np.flatnonzero((z == 0) & (x == 2)))
    with pytest.raises(SelectionError, match="equally near"):
        edge_nodes(mesh, Z0, [X0, X1], near=(1.0, 0.5, 0))


def test_round_edges_and_edges_between_joined_bodies():
    shaft = hollow_shaft()
    ring = edge_nodes(shaft, 6, 2)  # the end plane and the outside
    assert np.allclose(np.hypot(*shaft.nodes[ring, :2].T), 0.05) and np.allclose(shaft.nodes[ring, 2], 0.2) and ring.size == 24
    joined = two_boxes(0.0)
    line = edge_nodes(joined, Z0, Z0 + 6)  # the undersides of both bodies meet on the shared face
    assert np.array_equal(line, np.flatnonzero((joined.nodes[:, 0] == 1) & (joined.nodes[:, 2] == 0)))
    with pytest.raises(SelectionError, match="do not share an edge"):
        edge_nodes(two_boxes(0.5), Z0, Z0 + 6)


def test_three_edges_hold_a_block_without_disturbing_a_uniform_stress():
    """Tension p along x: ``u = p/E (x, -nu y, -nu z)``. The edges below lie where the held components are zero."""
    p, mesh = 5e6, box_mesh((0.4, 0.2, 0.1), (3, 2, 2))
    spec = study(supports=[edge((X0,), (Y0,), ux=0, uy=0), edge((X0,), (Z0,), ux=0, uz=0)], solver={"device": "cpu"},
                 loads=[{"kind": "pressure", "faces": ids(X0), "magnitude": -p}, {"kind": "pressure", "faces": ids(X1), "magnitude": -p}])
    result = run_study(mesh, spec, {1: ALU}, confidence=False)
    fields = result.steps[0].node_fields
    exact = p / E * mesh.nodes * [1, -NU, -NU]
    assert np.abs(fields["displacement"] - exact).max() < ROUND_OFF * np.abs(exact).max()
    assert np.abs(fields["stress"] - [p, 0, 0, 0, 0, 0]).max() < ROUND_OFF * p
    assert np.abs(fields["reaction_force"]).max() < ROUND_OFF * p * 0.02


def test_a_beam_on_two_edges_bends_as_closed_form():
    L, h, b, q = 0.4, 0.02, 0.02, 1e5
    mesh = box_mesh((L, b, h), (40, 2, 2))
    spec = study(supports=[edge((X0,), (Z0,), ux=0, uy=0, uz=0), edge((X1,), (Z0,), uz=0)], solver={"device": "cpu"},
                 loads=[{"kind": "pressure", "faces": ids(Z1), "magnitude": q}])
    result = run_study(mesh, spec, {1: ALU}, confidence=False)
    kappa, G, line = 10 * (1 + NU) / (12 + 11 * NU), E / (2 * (1 + NU)), q * b
    exact = 5 * line * L**4 / (384 * E * b * h**3 / 12) + line * L**2 / (8 * kappa * G * b * h)
    middle = np.argmin(np.linalg.norm(mesh.nodes - [L / 2, b / 2, h / 2], axis=1))
    ratio = -result.steps[0].node_fields["displacement"][middle, 2] / exact
    assert ratio == pytest.approx(1.0, abs=BEAM_TOL), ratio
    assert np.asarray(result.summary["support_reactions"])[:, 2] == pytest.approx([line * L / 2] * 2, rel=1e-6)


def test_a_prescribed_edge_moves_by_its_amplitude_and_conflicts_are_named():
    mesh = box_mesh()
    spec = study(supports=[edge((X0,), (Z0,), uz=0.002, amplitude="a")], amplitudes=[{"name": "a", "points": [[0, 0], [1, 1]]}])
    c = build_constraints(mesh, spec, time=0.5, require_restraint=False)
    held = edge_nodes(mesh, X0, Z0)
    assert np.array_equal(c.fixed_dofs, 3 * held + 2) and np.allclose(c.fixed_values, 0.001)
    clash = study(supports=[edge((X0,), (Z0,), uz=0.002), {"kind": "fixed", "faces": ids(X0)}])
    with pytest.raises(InputError, match="different displacements"):
        build_constraints(mesh, clash)


def test_an_edge_line_alone_leaves_the_part_free_to_turn_about_it():
    spec = study(supports=[edge((X0,), (Z0,), ux=0, uy=0, uz=0)])
    with pytest.raises(InputError, match="rigid|free|restrain") as e:
        build_constraints(box_mesh(), spec)
    assert e.value.code == "unconstrained"


def test_a_mesh_with_approximate_borders_is_refused():
    mesh = box_mesh()
    mesh.meta["mesher"] = "ftetwild"
    with pytest.raises(NotSupportedError, match="only approximately"):
        edge_nodes(mesh, X0, Z0)
