"""Rigid-body freedom: count the motions supports leave free, by geometry, and name them.

Method under test: each support adds rows a . (t + w x x) = 0 at sample points of its faces (fixed: a = X, Y, Z;
a prescribed component: that axis; frictionless: the face normal). The free motions are the null space of
the stacked rows (relative singular value below 1e-6). Bodies that share mesh nodes or a bonded contact are
counted together.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.geometry import BodyInfo, FaceInfo, FacesById, GateReport, GeometryModel
from fea.core.mesh import Mesh
from fea.core.study import (
    Contact,
    Displacement,
    Fixed,
    ForceLoad,
    Frictionless,
    MaterialAssignment,
    StudySpec,
)
from fea.core.testing import box_mesh
from fea.studies.preflight import check_study, rigid_body_modes


def F(*ids):
    return FacesById(ids=list(ids))


def study(supports, *, type="static", loads=None, contacts=()):
    return StudySpec(name="rb", type=type, materials=[MaterialAssignment(material="steel")], supports=supports,
                     loads=loads if loads is not None else [ForceLoad(faces=F(6), vector=(0, 0, -100))],
                     contacts=list(contacts))


def rigid(checks):
    out = [c for c in checks if c.name == "rigid_body_free"]
    assert out
    return out


def n_free(checks) -> int:
    return int(sum(c.value for c in rigid(checks)))


MESH = box_mesh((0.1, 0.02, 0.02), (5, 2, 2))  # faces: x0 1, x1 2, y0 3, y1 4, z0 5, z1 6


@pytest.mark.parametrize("supports, expect, words", [
    ([Fixed(faces=F(1))], 0, None),
    ([Frictionless(faces=F(1))], 3, "slide along Y and Z and spin about X"),
    ([Frictionless(faces=F(1)), Frictionless(faces=F(3)), Frictionless(faces=F(5))], 0, None),
    ([Frictionless(faces=F(1)), Frictionless(faces=F(2))], 3, "slide along Y and Z and spin about X"),
    ([Displacement(faces=F(1), ux=0.0)], 3, "slide along Y and Z and spin about X"),
    ([Displacement(faces=F(1), uz=0.0)], 4, "slide along X and Y and spin about Y (axis through (0, "),
    ([Frictionless(faces=F(5)), Frictionless(faces=F(3))], 1, "can still slide along X."),
])
def test_rigid_body_count_on_a_box(supports, expect, words):
    checks = check_study(study(supports), mesh=MESH)
    assert n_free(checks) == expect
    c = rigid(checks)[0]
    assert c.status == ("pass" if expect == 0 else "fail")
    if words:
        assert words in c.message, c.message


def test_single_prescribed_component_names_all_four_motions():
    c = rigid(check_study(study([Displacement(faces=F(1), uz=0.0)]), mesh=MESH))[0]
    assert "and about Z" in c.message  # spin about Z is free anywhere: no axis location given
    assert "about Z (" not in c.message


def test_crosscheck_against_fem_rigid():
    """Same counts as fea.fem.rigid.constrained_rigid_modes (axis-aligned supports only)."""
    rigid_mod = pytest.importorskip("fea.fem.rigid")
    if not hasattr(rigid_mod, "constrained_rigid_modes"):
        pytest.skip("fea.fem.rigid.constrained_rigid_modes is not there yet")

    def dofs(face, comps):
        nodes = MESH.face_nodes([face])
        return np.concatenate([3 * nodes + c for c in comps])

    cases = [
        ([Fixed(faces=F(1))], dofs(1, (0, 1, 2))),
        ([Frictionless(faces=F(1))], dofs(1, (0,))),
        ([Frictionless(faces=F(1)), Frictionless(faces=F(3)), Frictionless(faces=F(5))],
         np.concatenate([dofs(1, (0,)), dofs(3, (1,)), dofs(5, (2,))])),
        ([Displacement(faces=F(1), uz=0.0)], dofs(1, (2,))),
        ([Frictionless(faces=F(5)), Frictionless(faces=F(3))], np.concatenate([dofs(5, (2,)), dofs(3, (1,))])),
        ([Displacement(faces=F(2), uy=0.0, uz=0.0)], dofs(2, (1, 2))),
    ]
    for supports, fixed in cases:
        ours = n_free(check_study(study(supports), mesh=MESH))
        theirs = rigid_mod.constrained_rigid_modes(MESH, fixed)
        assert ours == theirs, (supports, ours, theirs)


def test_crosscheck_against_the_solver_constraints():
    """Same count as fea.fem.constraints.build_constraints, which the solver uses, and the same verdict on conflicts."""
    constraints = pytest.importorskip("fea.fem.constraints")
    cases = [
        [Fixed(faces=F(1))], [Frictionless(faces=F(1))], [Frictionless(faces=F(1)), Frictionless(faces=F(3))],
        [Frictionless(faces=F(1)), Frictionless(faces=F(3)), Frictionless(faces=F(5))],
        [Displacement(faces=F(1), uz=0.0)], [Displacement(faces=F(2), uy=0.0, uz=0.0)],
        [Displacement(faces=F(1), ux=0.0), Frictionless(faces=F(6))],
    ]
    for supports in cases:
        theirs = constraints.build_constraints(MESH, study(supports), require_restraint=False)
        assert n_free(check_study(study(supports), mesh=MESH)) == theirs.rigid_body_modes, supports
        assert theirs.rigid_body_modes == len(theirs.free_motions)
    clash = study([Fixed(faces=F(1)), Displacement(faces=F(3), ux="1 mm")])
    assert [c.status for c in check_study(clash, mesh=MESH) if c.name == "support_conflict"] == ["fail"]
    with pytest.raises(InputError) as err:
        constraints.build_constraints(MESH, clash)
    assert err.value.code == "conflicting_constraints"


def test_fixed_line_and_fixed_point():
    """The contract cannot put a support on an edge or a vertex; the counting method handles them directly."""
    line = np.column_stack([np.zeros(5), np.linspace(0, 0.1, 5), np.zeros(5)])
    m = rigid_body_modes([(line, np.eye(3)[k]) for k in range(3)])
    assert m.n_free == 1
    assert m.describe().startswith("spin about Y (axis through (0, ")
    point = np.array([[0.01, 0.02, 0.03]])
    m = rigid_body_modes([(point, np.eye(3)[k]) for k in range(3)])
    assert m.n_free == 3
    assert m.describe() == "rotate about any axis through (10, 20, 30) mm"
    assert rigid_body_modes([]).n_free == 6


def test_tilted_frictionless_face():
    m = box_mesh((0.1, 0.02, 0.02), (5, 2, 2))
    a = math.radians(30)
    rot = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    m.nodes = m.nodes @ rot.T
    checks = check_study(study([Frictionless(faces=F(1))]), mesh=m)
    c = rigid(checks)[0]
    assert c.value == 3
    assert "slide in the plane normal to (0.866, 0.5, 0)" in c.message
    assert "spin about (0.866, 0.5, 0)" in c.message


def two_boxes(gap=0.0) -> Mesh:
    a = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    b = box_mesh((1.0, 1.0, 1.0), (2, 2, 2), origin=(1.0 + gap, 0.0, 0.0), body=2)
    n = a.n_nodes
    return Mesh(nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + n]),
                tet_body=np.concatenate([a.tet_body, b.tet_body]), tris=np.vstack([a.tris, b.tris + n]),
                tri_face=np.concatenate([a.tri_face, b.tri_face + 6]),
                tri_tet=np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]),
                tri_local=np.concatenate([a.tri_local, b.tri_local]))


def test_bodies_are_counted_separately_unless_joined():
    m = two_boxes()
    checks = check_study(study([Fixed(faces=F(1))]), mesh=m)
    bad = [c for c in rigid(checks) if c.status == "fail"]
    assert len(bad) == 1 and bad[0].value == 6
    assert "body 2 can still move in any direction and rotate about any axis" in bad[0].message
    joined = check_study(study([Fixed(faces=F(1))], contacts=[Contact(faces_a=F(2), faces_b=F(7))]), mesh=m)
    assert [c.status for c in rigid(joined)] == ["pass"]
    # one mesh, two bodies sharing the nodes of their interface: one rigid group
    shared = box_mesh((2.0, 1.0, 1.0), (4, 2, 2))
    cent = shared.nodes[shared.tets[:, :4]].mean(axis=1)
    shared.tet_body = np.where(cent[:, 0] < 1.0, 1, 2).astype(np.int32)
    assert [c.status for c in rigid(check_study(study([Fixed(faces=F(1))]), mesh=shared))] == ["pass"]


def test_free_body_is_a_note_for_modal_and_dynamic_and_a_warning_through_sliding_contact():
    modal = rigid(check_study(study([], type="modal", loads=[]), mesh=MESH))[0]
    assert modal.status == "info" and modal.value == 6
    m = two_boxes()
    nl = study([Fixed(faces=F(1))], type="nonlinear_static", loads=[ForceLoad(faces=F(12), vector=(0, 0, -1))],
               contacts=[Contact(kind="frictional", friction=0.2, faces_a=F(2), faces_b=F(7))])
    statuses = sorted(c.status for c in rigid(check_study(nl, mesh=m)))
    assert statuses == ["warn"]


# ------------------------------------------------------------------------------- geometry only, no mesh
def _plane(fid, normal, centroid, area, bbox):
    return FaceInfo(id=fid, body=1, surface_type="plane", area=area, centroid=centroid, bbox=bbox, normal=normal)


def cylinder_geometry(r=0.01, h=0.05) -> GeometryModel:
    faces = [
        FaceInfo(id=1, body=1, surface_type="cylinder", area=2 * math.pi * r * h, centroid=(0, 0, h / 2),
                 bbox=(-r, -r, 0, r, r, h), axis_origin=(0, 0, 0), axis_direction=(0, 0, 1), radius=r, is_hole=False),
        _plane(2, (0, 0, -1), (0, 0, 0), math.pi * r * r, (-r, -r, 0, r, r, 0)),
        _plane(3, (0, 0, 1), (0, 0, h), math.pi * r * r, (-r, -r, h, r, r, h)),
    ]
    body = BodyInfo(id=1, volume=math.pi * r * r * h, centroid=(0, 0, h / 2), bbox=(-r, -r, 0, r, r, h), face_ids=[1, 2, 3])
    return GeometryModel(id="cyl", name="pin", source_path="pin.step", source_sha256="0", length_unit="mm",
                         unit_scale_to_m=1e-3, bodies=[body], faces=faces, gate=GateReport(passed=True, checks=[]),
                         brep_path="pin.brep", bbox=(-r, -r, 0, r, r, h))


def test_geometry_only_counting():
    g = cylinder_geometry()
    s = study([Frictionless(faces=F(1))], loads=[ForceLoad(faces=F(3), vector=(0, 0, -10))])
    checks = check_study(s, geometry=g)
    assert [c.status for c in checks if c.name == "frictionless_not_planar"] == ["fail"]
    c = rigid(checks)[0]
    assert c.value == 2 and "slide along Z and spin about Z" in c.message
    ok = study([Fixed(faces=F(2))], loads=[ForceLoad(faces=F(3), vector=(1, 0, 0))])
    assert [c.status for c in rigid(check_study(ok, geometry=g))] == ["pass"]
    sym = study([Frictionless(faces=F(2))], loads=[ForceLoad(faces=F(3), vector=(0, 0, -10))])
    c = rigid(check_study(sym, geometry=g))[0]
    assert c.value == 3 and "slide along X and Y and spin about Z" in c.message


def test_a_sliding_support_of_unknown_shape_is_reported_as_uncertain():
    """A freeform face has no recorded normal, so without a mesh its sliding directions cannot be counted."""
    g = cylinder_geometry()
    g.faces[0] = g.faces[0].model_copy(update={"surface_type": "bspline", "axis_direction": None, "radius": None, "normal": None})
    s = study([Fixed(faces=F(2)), Frictionless(faces=F(1))], loads=[ForceLoad(faces=F(3), vector=(1, 0, 0))])
    checks = check_study(s, geometry=g)
    assert [c.status for c in checks if c.name == "rigid_body_uncertain"] == ["warn"]
    assert [c.status for c in rigid(checks)] == ["pass"]  # the fixed face holds the part on its own
