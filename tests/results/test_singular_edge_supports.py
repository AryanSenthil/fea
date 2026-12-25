"""Edges that an edge support holds: named as singular by the one rule, in the note at a node and in ``singular_edges``."""

import dataclasses
import json

import numpy as np

from fea.core.geometry import EdgesBetween, FacesById, FacesByName
from fea.core.study import (
    Displacement,
    EdgeDisplacement,
    Fixed,
    Frictionless,
    MaterialAssignment,
    PressureLoad,
    StudySpec,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.results import query, singular


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def edge(a, b, **held):
    return EdgeDisplacement(edges=EdgesBetween(faces_a=faces(a), faces_b=faces(b)), **held)


def study(*supports):
    return StudySpec(name="s", type="static", materials=[MaterialAssignment(material="steel")], supports=list(supports),
                     loads=[PressureLoad(faces=faces("z1"), magnitude=1e6)])


def codes(mesh, st):
    return singular.singular_edges(mesh, st).node_codes()


def test_the_nodes_of_a_held_edge_are_named_and_no_others():
    mesh = box_mesh((0.2, 0.04, 0.04), (4, 2, 2))
    st = study(edge("x0", "z0", uz=0.0))
    on_edge = set(np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.0) & np.isclose(mesh.nodes[:, 2], 0.0)).tolist())
    assert len(on_edge) == 5  # two elements along the edge: three corner nodes and two mid-edge nodes
    assert codes(mesh, st) == dict.fromkeys(on_edge, "support_edge") == codes(mesh, st.model_dump(mode="json"))
    assert set(singular.edge_support_nodes(mesh, st.supports[0]).tolist()) == on_edge
    found = singular.singular_edges(mesh, st)
    assert found.held_line.all() and (found.faces == sorted((BOX_FACES["x0"], BOX_FACES["z0"]))).all()


def test_an_edge_support_that_only_repeats_a_face_support_adds_nothing():
    mesh = box_mesh((0.2, 0.04, 0.04), (4, 2, 2))
    mirror = Frictionless(faces=faces("z0"))
    assert codes(mesh, study(mirror, edge("x0", "z0", uz=0.0))) == {}  # the face holds uz along its border already
    assert codes(mesh, study(Displacement(faces=faces("z0"), uz=0.0), edge("x0", "z0", uz=0.0))) == {}
    assert len(codes(mesh, study(mirror, edge("x0", "z0", ux=0.0)))) == 5  # ux is new there
    # the rim of a fixed face is the rim of a fixed face, whatever else holds it
    both = singular.singular_edges(mesh, study(Fixed(faces=faces("x0")), edge("x0", "z0", uz=0.0)))
    alone = singular.singular_edges(mesh, study(Fixed(faces=faces("x0"))))
    assert np.array_equal(both.nodes, alone.nodes) and not both.held_line.any()


def test_the_note_at_a_node_names_the_edge_support():
    mesh = box_mesh((0.2, 0.04, 0.04), (4, 2, 2))
    stored = study(edge("x0", "z0", ux=0.0, uy=0.0, uz=0.0)).model_dump(mode="json")
    node = int(np.argmin(np.linalg.norm(mesh.nodes - [0.0, 0.02, 0.0], axis=1)))
    note = query.stress_at_singularity_note(mesh, node, study=stored)
    reason, = note["reasons"]
    assert note["likely_singular"] is True and (reason["code"], reason["kind"]) == ("support_edge", "support")
    assert reason["name"] == "edge held by an edge support"
    assert reason["text"].startswith("on an edge that an edge support holds (between faces ") and "a line has no width" in reason["text"]
    assert "Read the stress away from the support" in note["advice"] and "not screened" not in note["limits"]
    json.dumps(note, allow_nan=False)
    away = int(np.argmin(np.linalg.norm(mesh.nodes - [0.1, 0.02, 0.0], axis=1)))
    assert query.stress_at_singularity_note(mesh, away, study=stored)["likely_singular"] is False


def test_an_edge_that_cannot_be_found_is_said_in_the_limits():
    mesh = box_mesh((0.2, 0.04, 0.04), (4, 2, 2))
    stored = study(edge("x0", "z0", uz=0.0)).model_dump(mode="json")
    rough = dataclasses.replace(mesh, meta={**mesh.meta, "mesher": "ftetwild"})  # follows face borders only approximately
    assert codes(rough, stored) == {}
    assert "the edge of support 0 is not screened: this mesh was made by ftetwild" in query.stress_at_singularity_note(rough, 0, study=stored)["limits"]
    stored["supports"][0]["edges"]["faces_a"] = FacesByName(names=["base"]).model_dump(mode="json")
    assert codes(mesh, stored) == {}
    assert "not resolved to ids" in query.stress_at_singularity_note(mesh, 0, study=stored)["limits"]
