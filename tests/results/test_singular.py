"""Where an elastic stress is singular: the one rule the result store and the confidence card both read."""

import json
import math

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.study import (
    Contact,
    Displacement,
    Fixed,
    ForceLoad,
    Frictionless,
    MaterialAssignment,
    MomentLoad,
    PressureLoad,
    SolverOptions,
    StudySpec,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import error
from fea.results import query, singular
from fea.results.derive import von_mises
from fea.studies.run import run_study


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def study(supports=(), loads=(), contacts=()):
    return StudySpec(name="s", type="static", materials=[MaterialAssignment(material="steel")],
                     supports=list(supports), loads=list(loads), contacts=list(contacts))


def l_shaped_mesh(n=2):
    """An L-shaped extrusion: [0,2]x[0,2]x[0,1] minus the quadrant x>1, y>1; the notch walls are faces 7 and 8."""
    m = box_mesh((2.0, 2.0, 1.0), (2 * n, 2 * n, 2))
    cen = m.nodes[m.tets[:, :4]].mean(axis=1)
    keep = ~((cen[:, 0] > 1.0) & (cen[:, 1] > 1.0))
    used = np.unique(m.tets[keep])
    remap = np.full(m.n_nodes, -1)
    remap[used] = np.arange(len(used))
    tets, nodes = remap[m.tets[keep]], m.nodes[used]
    tris, tri_tet, tri_local = boundary_tris(tets)
    c = nodes[tris[:, :3]].mean(axis=1)
    face = np.zeros(len(tris), dtype=np.int32)
    for axis, value, tag in ((0, 0.0, 1), (0, 2.0, 2), (1, 0.0, 3), (1, 2.0, 4), (2, 0.0, 5), (2, 1.0, 6)):
        face[np.isclose(c[:, axis], value)] = tag
    face[np.isclose(c[:, 0], 1.0) & (c[:, 1] > 1)] = 7
    face[np.isclose(c[:, 1], 1.0) & (c[:, 0] > 1)] = 8
    mesh = Mesh(nodes=nodes, tets=tets, tet_body=m.tet_body[keep], tris=tris, tri_face=face, tri_tet=tri_tet,
                tri_local=tri_local)
    mesh.validate()
    return mesh


def quarter_ring(k, a=0.05, b=0.1, t=0.01):
    """A quarter ring a <= r <= b on a curved mesh (mid-edge nodes on the true surface): x0 is the bore, y0 and y1 the cuts."""
    m = box_mesh((1.0, 1.0, 1.0), (2 * k, 4 * k, 1))
    r, th = a + (b - a) * m.nodes[:, 0], 0.5 * math.pi * m.nodes[:, 1]
    mesh = Mesh(nodes=np.column_stack([r * np.cos(th), r * np.sin(th), t * m.nodes[:, 2]]), tets=m.tets,
                tet_body=m.tet_body, tris=m.tris, tri_face=m.tri_face, tri_tet=m.tri_tet, tri_local=m.tri_local)
    mesh.validate()
    return mesh


def node_at(mesh, p):
    return int(np.argmin(np.linalg.norm(mesh.nodes - np.asarray(p), axis=1)))


def codes(mesh, st=None, **more):
    return singular.singular_edges(mesh, st, **more).node_codes()


# ----------------------------------------------------------------------------- the surface
def test_boundary_edges_of_a_box_are_flat_or_square_and_cached():
    mesh = box_mesh((1.0, 2.0, 3.0), (2, 2, 2))
    edges = singular.boundary_edges(mesh)
    assert len(edges.nodes) == 3 * mesh.n_tris // 2  # a closed surface: every edge is shared by two triangles
    assert set(np.round(edges.interior_angle, 9).tolist()) == {90.0, 180.0} and not edges.concave.any()
    sharp = mesh.tri_face[edges.tri_a] != mesh.tri_face[edges.tri_b]
    assert np.allclose(edges.interior_angle[sharp], 90.0) and np.allclose(edges.interior_angle[~sharp], 180.0)
    assert singular.boundary_edges(mesh) is edges  # measured once per mesh
    assert singular.boundary_edges(box_mesh((1.0, 2.0, 3.0), (2, 2, 2))) is not edges
    with pytest.raises(ValueError):
        edges.cos_turn[0] = 0.0  # shared, so read-only
    assert len(singular.singular_edges(mesh).nodes) == 0  # a box alone has no singular edge


def test_reentrant_edges_are_those_the_error_estimator_finds():
    for n in (1, 2, 3):
        mesh = l_shaped_mesh(n)
        found = singular.singular_edges(mesh)
        assert set(found.code.tolist()) == {"reentrant_edge"} and np.allclose(found.interior_angle, 270.0)
        assert (found.faces == [7, 8]).all()
        assert np.array_equal(np.unique(found.nodes), np.sort(error.reentrant_edge_nodes(mesh)))
    assert singular.SHARP_EDGE_ANGLE_DEG == error.SHARP_EDGE_ANGLE_DEG
    blunt = singular.singular_edges(mesh, sharp_edge_angle_deg=100.0)  # a 90 degree turn is no longer sharp
    assert len(blunt.nodes) == 0 and len(error.reentrant_edge_nodes(mesh, 100.0)) == 0


def test_angles_are_measured_on_the_curved_surface_not_on_flat_facets():
    """A coarse mesh of a round bore: flat facets meet the symmetry cut at 101 degrees, the true surface at 90."""
    for k, flat_angle in ((1, 101.25), (2, 95.625), (4, 92.8125)):
        mesh = quarter_ring(k)
        edges = singular.boundary_edges(mesh)
        pair = np.sort(np.column_stack([mesh.tri_face[edges.tri_a], mesh.tri_face[edges.tri_b]]), axis=1)
        rim = (pair[:, 0] == BOX_FACES["x0"]) & np.isin(pair[:, 1], [BOX_FACES["y0"], BOX_FACES["y1"]])
        assert rim.sum() == 2 and np.allclose(edges.interior_angle[rim], 90.0, atol=0.15)
        _, normal = mesh.tri_areas_normals()
        cos = np.clip(np.einsum("ij,ij->i", normal[edges.tri_a], normal[edges.tri_b]), -1.0, 1.0)
        flat = 180.0 - np.degrees(np.arccos(cos))
        assert np.allclose(flat[rim], flat_angle, atol=1e-6)  # what facet normals would give: past the 95 degree limit
        # the bore is smooth: no re-entrant edge, whatever the mesh, as the error estimator says too
        assert len(singular.singular_edges(mesh).nodes) == 0 and len(error.reentrant_edge_nodes(mesh)) == 0
        # a pressurised ring on sliding symmetry cuts (the Lame cylinder) has no singular edge at all
        lame = study([Frictionless(faces=faces("y0", "y1", "z0", "z1"))], [PressureLoad(faces=faces("x0"), magnitude=1e6)])
        assert codes(mesh, lame) == {}


# ----------------------------------------------------------------------------- supports and contacts
def test_which_edges_of_supports_and_contacts_are_singular():
    mesh = box_mesh((0.2, 0.04, 0.04), (4, 2, 2))
    on_x0 = np.isclose(mesh.nodes[:, 0], 0.0)
    on_side = (np.isclose(mesh.nodes[:, 1], 0.0) | np.isclose(mesh.nodes[:, 1], 0.04)
               | np.isclose(mesh.nodes[:, 2], 0.0) | np.isclose(mesh.nodes[:, 2], 0.04))
    x0_rim = set(np.flatnonzero(on_x0 & on_side).tolist())

    fixed = codes(mesh, study([Fixed(faces=faces("x0"))]))
    assert set(fixed) == x0_rim and set(fixed.values()) == {"support_edge"}  # corner and mid-edge nodes of the rim
    corners = singular.singular_edges(mesh, study([Fixed(faces=faces("x0"))])).node_codes(corners_only=True)
    assert set(corners) < x0_rim and len(corners) == 8
    assert codes(mesh, study([Frictionless(faces=faces("x0")), Frictionless(faces=faces("y0"))])) == {}  # mirrors at 90 deg
    assert codes(mesh, study([Displacement(faces=faces("x0"), ux=1e-4)])) == {}  # along the normal only: it slides
    assert set(codes(mesh, study([Displacement(faces=faces("x0"), uy=1e-4)]))) == x0_rim  # holds a tangential direction
    assert set(codes(mesh, study([Displacement(faces=faces("x0"), ux=0.0, uy=0.0, uz=0.0)]))) == x0_rim
    # a fixed face next to a sliding one at a right angle: only the rim against free faces is singular
    partly = codes(mesh, study([Fixed(faces=faces("x0")), Frictionless(faces=faces("y0"))]))
    y0_edge = {i for i in x0_rim if np.isclose(mesh.nodes[i, 1], 0.0) and 0.0 < mesh.nodes[i, 2] < 0.04}
    assert set(partly) == x0_rim - y0_edge
    # a load ends at an edge without a singularity, and the inside of a supported face is not an edge
    loaded = codes(mesh, study([Fixed(faces=faces("x0"))], [PressureLoad(faces=faces("x1"), magnitude=1e6)]))
    assert loaded == fixed and not any(np.isclose(mesh.nodes[i, 0], 0.2) for i in loaded)
    assert node_at(mesh, (0.0, 0.02, 0.02)) not in fixed
    touching = codes(mesh, study(contacts=[Contact(faces_a=faces("x1"), faces_b=faces("x1"))]))
    assert len(touching) == len(x0_rim) and set(touching.values()) == {"contact_edge"}
    # two contact faces that share an edge: the shared edge is inside the contact, not a rim
    both = singular.singular_edges(mesh, study(contacts=[Contact(faces_a=faces("x1"), faces_b=faces("y1"))]))
    assert not ((both.faces == sorted((BOX_FACES["x1"], BOX_FACES["y1"]))).all(axis=1)).any()


def test_a_sliding_support_is_singular_only_past_a_right_angle():
    mesh = l_shaped_mesh()
    slide = study([Frictionless(faces=FacesById(ids=[7]))])  # one wall of the notch; the other meets it at 270 degrees
    found = singular.singular_edges(mesh, slide, sharp_edge_angle_deg=120.0)  # leave the re-entrant rule out of it
    assert set(found.code.tolist()) == {"sliding_support_edge"} and (found.faces == [7, 8]).all()
    assert np.allclose(mesh.nodes[np.unique(found.nodes)][:, :2], 1.0)
    assert len(singular.singular_edges(mesh, slide, sharp_edge_angle_deg=120.0, sliding_safe_angle_deg=275.0).nodes) == 0
    # with every rule on, the edge is named once, by its strongest reason
    assert set(singular.singular_edges(mesh, slide).code.tolist()) == {"reentrant_edge"}
    assert singular.SLIDING_SUPPORT_SAFE_ANGLE_DEG == 95.0


def test_the_study_can_be_the_stored_json_form_and_unresolved_selectors_name_no_face():
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    model = study([Fixed(faces=faces("x0")), Frictionless(faces=faces("y0"))],
                  contacts=[Contact(faces_a=faces("x1"), faces_b=faces("z1"))])
    assert codes(mesh, model.model_dump(mode="json")) == codes(mesh, model) != {}
    kinds, contact = singular.support_faces(mesh, model)
    assert kinds == {BOX_FACES["x0"]: "sticking", BOX_FACES["y0"]: "sliding"}
    assert contact == {BOX_FACES["x1"], BOX_FACES["z1"]}
    by_name = {"supports": [{"kind": "fixed", "faces": {"by": "name", "names": ["base"]}}]}
    assert singular.support_faces(mesh, by_name) == ({}, set()) and codes(mesh, by_name) == {}
    # a face under two supports takes the stronger
    twice = study([Frictionless(faces=faces("x0")), Fixed(faces=faces("x0"))])
    assert singular.support_faces(mesh, twice)[0] == {BOX_FACES["x0"]: "sticking"}


# ----------------------------------------------------------------------------- the edge of a load along the surface
PATCH = FacesById(ids=[7])
MPA = 1.0e6


def slab(n, turn=0.0):
    """A slab 1 x 0.5 m, one element thick; the top for x < 0.5 is face 7 and turns down by ``turn`` degrees at its end."""
    m = box_mesh((1.0, 1.0 / n, 0.5), (n, 1, n // 2))
    centre = m.nodes[m.tris[:, :3]].mean(axis=1)
    x = m.nodes.copy()
    x[:, 2] -= np.maximum(x[:, 0] - 0.5, 0.0) * math.tan(math.radians(turn)) * x[:, 2] / 0.5
    face = np.where((m.tri_face == BOX_FACES["z1"]) & (centre[:, 0] < 0.5), 7, m.tri_face).astype(np.int32)
    return Mesh(nodes=x, tets=m.tets, tet_body=m.tet_body, tris=m.tris, tri_face=face, tri_tet=m.tri_tet, tri_local=m.tri_local)


def slab_study(mesh, load):
    return StudySpec(name="slab", type="static", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="steel")],
                     supports=[Fixed(faces=faces("z0")), Frictionless(faces=faces("y0", "y1"))], loads=[load],
                     solver=SolverOptions(device="cpu"))


def shear(mesh, *direction):
    area = float(mesh.tri_areas_normals(mesh.face_tris([7]))[0].sum())
    return ForceLoad(faces=PATCH, vector=tuple(MPA * area * d for d in direction))


def test_the_peak_grows_at_the_edge_of_a_shear_load_and_settles_at_that_of_a_pressure():
    peaks = {"shear": [], "pressure": []}
    for n in (16, 32, 64):
        mesh = slab(n)
        for name, load in (("shear", shear(mesh, 1, 0, 0)), ("pressure", PressureLoad(faces=PATCH, magnitude=MPA))):
            st = slab_study(mesh, load)
            result = run_study(mesh, st, {1: get_material("steel")}, confidence=False)
            stress = von_mises(result.steps[-1].node_fields["stress"])
            near = np.hypot(mesh.nodes[:, 0] - 0.5, mesh.nodes[:, 2] - 0.5) < 0.1
            node = int(np.argmax(np.where(near, stress, 0.0)))
            peaks[name].append(stress[node] / MPA)
            note = query.stress_at_singularity_note(mesh, node, study=st.model_dump(mode="json"))
            assert note["likely_singular"] is (name == "shear")
            if name == "shear":
                reason, = note["reasons"]
                assert (reason["code"], reason["kind"], reason["faces"]) == ("load_edge", "load", [6, 7])
                assert "pulls along the surface" in reason["text"] and "a real load fades out" in note["advice"]
    steps = np.diff(peaks["shear"])  # theory: 0.39 of the load per halving, without end
    assert (steps > 0.25).all() and steps[1] >= steps[0]
    assert abs(np.diff(peaks["pressure"])).max() < 0.01


def test_which_loads_and_surfaces_have_a_singular_edge():
    mesh = slab(8)
    end = set(np.flatnonzero(np.isclose(mesh.nodes[:, 0], 0.5) & np.isclose(mesh.nodes[:, 2], 0.5)).tolist())
    for load, named in ((shear(mesh, 1, 0, 0), True), (shear(mesh, 0, 1, 0), True), (shear(mesh, 1, 0, -1), True),
                        (shear(mesh, 0, 0, -1), False), (shear(mesh, 0.05, 0, -1), False),  # along the normal, or nearly
                        (MomentLoad(faces=PATCH, vector=(0, 0, 10.0)), True), (MomentLoad(faces=PATCH, vector=(0, 10.0, 0)), False),
                        (PressureLoad(faces=PATCH, magnitude=MPA), False)):
        found = codes(mesh, study(loads=[load]))
        assert found == (dict.fromkeys(end, "load_edge") if named else {}), load
    # the same traction on both sides of the edge is no step; a load on top of a pressure still is one
    whole = float(mesh.tri_areas_normals(mesh.face_tris([6, 7]))[0].sum())
    assert codes(mesh, study(loads=[ForceLoad(faces=FacesById(ids=[6, 7]), vector=(MPA * whole, 0, 0))])) == {}
    assert set(codes(mesh, study(loads=[PressureLoad(faces=PATCH, magnitude=MPA), shear(mesh, 1, 0, 0)]))) == end
    # a load that ends at a corner of the part is bounded there; a small turn of the surface is still smooth
    square = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    assert codes(square, study(loads=[ForceLoad(faces=faces("x1"), vector=(0, 0, -1e3))])) == {}
    for turn, named in ((15.0, True), (25.0, False), (-15.0, True)):
        bent = slab(8, turn)
        assert bool(codes(bent, study(loads=[shear(bent, 1, 0, 0)]))) is named, turn
    # a stronger reason names the edge: the rest of the side is held
    held = study([Fixed(faces=faces("z1"))], [shear(mesh, 1, 0, 0)])
    assert {codes(mesh, held)[n] for n in end} == {"support_edge"}


def test_a_peak_beside_the_edge_of_a_shear_load_is_named_too():
    mesh = slab(8)
    st = study(loads=[shear(mesh, 1, 0, 0)])
    beside, away = node_at(mesh, (0.4375, 0.0, 0.5)), node_at(mesh, (0.125, 0.0, 0.5))
    reason, = singular.singular_reasons(mesh, beside, st)
    assert reason["code"] == "load_edge" and reason["text"].startswith("in an element at the edge of a load that pulls along the surface")
    assert singular.singular_reasons(mesh, away, st) == []


# ----------------------------------------------------------------------------- reasons at a node
def test_reasons_at_a_node_are_json_safe_and_the_strongest_comes_first():
    import json

    mesh = l_shaped_mesh()
    node = node_at(mesh, (1.0, 1.0, 0.5))
    reason, = singular.singular_reasons(mesh, node)
    assert reason == {
        "code": "reentrant_edge", "kind": "geometry", "faces": [7, 8], "angle_deg": pytest.approx(90.0),
        "interior_angle_deg": pytest.approx(270.0), "name": "sharp re-entrant edge between faces 7 and 8",
        "text": ("on a sharp re-entrant edge between faces 7 and 8 (about 270 deg inside); elastic stress there grows "
                 "without limit as the mesh is refined"),
        "advice": "Read the stress a short distance away, or add a fillet.",
    }
    json.dumps(reason)
    assert singular.singular_reasons(mesh, node_at(mesh, (0.0, 0.0, 0.5))) == []  # a convex edge
    assert singular.singular_reasons(mesh, node_at(mesh, (0.5, 0.0, 0.5))) == []  # the middle of a face

    # the foot of the notch edge on a fixed base: a re-entrant edge and two support rims meet there
    held = study([Fixed(faces=FacesById(ids=[5]))])
    found = singular.singular_reasons(mesh, node_at(mesh, (1.0, 1.0, 0.0)), held)
    assert [r["code"] for r in found] == ["reentrant_edge", "support_edge", "support_edge"]
    assert [r["faces"] for r in found] == [[7, 8], [5, 7], [5, 8]] and [r["kind"] for r in found][1:] == ["support"] * 2
    assert found[1]["name"] == "edge of a fixed support"
    assert found[1]["advice"] == "Read the stress away from the support: an ideal support is stiffer than any real one."
    edges = singular.singular_edges(mesh, held)
    assert singular.singular_reasons(mesh, node_at(mesh, (1.0, 1.0, 0.0)), edges=edges) == found  # reusing the edges
    assert edges.node_codes()[node_at(mesh, (1.0, 1.0, 0.0))] == "reentrant_edge"


def test_the_result_summary_reads_a_node_by_the_same_rule():
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    spec = study([Fixed(faces=faces("x0"))], [PressureLoad(faces=faces("z1"), magnitude=1e6)],
                 [Contact(faces_a=faces("y1"), faces_b=faces("x1"))])
    stored = spec.model_dump(mode="json")
    places = {(0, 0.5, 0): ["support_edge"], (0, 0.5, 0.5): [], (0.5, 0, 1): [], (0.5, 1, 0): ["contact_edge"], (0.5, 0.5, 0.5): []}
    for place, found in places.items():  # not singular: the inside of a support, the edge of a loaded face, the inside of the part
        node = node_at(mesh, place)
        note = query.stress_at_singularity_note(mesh, node, study=stored)
        assert [r["code"] for r in note["reasons"]] == found and note["likely_singular"] is bool(found)
        assert note["reasons"] == singular.singular_reasons(mesh, node, spec) and json.dumps(note)
        assert all(r["advice"] in note["advice"] for r in note["reasons"])
    assert note["thresholds"] == {"sharp_edge_angle_deg": 30.0, "sliding_support_safe_angle_deg": 95.0}
    # without a study the supports are not known: a held node is not called singular, and the limits say why
    held = np.zeros((mesh.n_nodes, 3))
    held[node_at(mesh, (0, 0.5, 0)), 0] = 1.0
    note = query.stress_at_singularity_note(mesh, node_at(mesh, (0, 0.5, 0)), reaction_force=held)
    assert not note["likely_singular"] and "this node is held, and without the study it is not known" in note["limits"]
    assert "held" not in query.stress_at_singularity_note(mesh, node_at(mesh, (1, 0.5, 0)), reaction_force=held)["limits"]


def test_every_code_has_a_kind_and_every_kind_its_advice():
    assert set(singular.KIND) == {"reentrant_edge", "support_edge", "sliding_support_edge", "contact_edge", "load_edge"}
    assert set(singular.KIND.values()) == {"geometry", "support", "load"}
    assert set(singular.ADVICE) == {"geometry", "support", "load", "point"}
    assert "fillet" in singular.ADVICE["geometry"] and "fillet" not in singular.ADVICE["support"]
