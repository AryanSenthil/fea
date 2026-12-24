"""Setup pictures and the setup summary: the numbers are right and the picture says the same thing."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("vtkmodules")
from PIL import Image  # noqa: E402

from fea.core.errors import InputError  # noqa: E402
from fea.core.mesh import Mesh  # noqa: E402
from fea.core.study import StudySpec, resolve_study  # noqa: E402
from fea.core.testing import box_mesh  # noqa: E402
from fea.viz import faces, setup  # noqa: E402

BOX = ((0.2, 0.1, 0.05), (8, 4, 2))


def quarter_cylinder(ri=0.03, ro=0.05, length=0.08, div=(3, 10, 6)) -> Mesh:
    """Quarter of a thick tube (curved TET10). Faces: 1 r = ri, 2 r = ro, 3 y = 0, 4 x = 0, 5 z = 0, 6 z = length."""
    m = box_mesh((1.0, 1.0, 1.0), div)
    u, v, w = m.nodes.T
    r, th = ri + u * (ro - ri), v * np.pi / 2
    nodes = np.column_stack([r * np.cos(th), r * np.sin(th), w * length])
    out = Mesh(nodes=nodes, tets=m.tets, tet_body=m.tet_body, tris=m.tris, tri_face=m.tri_face, tri_tet=m.tri_tet,
               tri_local=m.tri_local)
    out.validate()
    return out


STEEL_DENSITY = 7850.0
G = 9.80665


def make_study(**kw) -> StudySpec:
    base = dict(name="bracket check", type="static", materials=[{"material": "steel"}],
                supports=[{"kind": "fixed", "faces": {"by": "id", "ids": [1]}}],
                loads=[{"kind": "force", "faces": {"by": "id", "ids": [6]}, "vector": [0, 0, -1000]},
                       {"kind": "pressure", "faces": {"by": "id", "ids": [2]}, "magnitude": "2 MPa"},
                       {"kind": "gravity"}])
    base.update(kw)
    return resolve_study(StudySpec.model_validate(base), lambda sel: sorted(sel.ids), lambda sel: [1])


def _image(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


# ------------------------------------------------------------------------ setup_summary
def test_summary_box_resultants_equal_applied_totals():
    mesh = box_mesh(*BOX)
    s = setup.setup_summary(mesh, make_study())
    S1, (L1, L2, L3) = s["supports"][0], s["loads"]
    assert S1["area"] == pytest.approx(0.1 * 0.05, rel=1e-12)
    assert L1["area"] == pytest.approx(0.2 * 0.1, rel=1e-12)
    assert L1["resultant"] == pytest.approx([0.0, 0.0, -1000.0], abs=1e-9)
    assert L1["traction"] == pytest.approx([0.0, 0.0, -1000.0 / 0.02])
    assert L2["resultant"] == pytest.approx([-2e6 * 0.1 * 0.05, 0.0, 0.0], abs=1e-6)  # pushes into the +X face
    mass = STEEL_DENSITY * 0.2 * 0.1 * 0.05
    assert s["model"]["mass"] == pytest.approx(mass, rel=1e-12)
    assert L3["resultant"] == pytest.approx([0.0, 0.0, -mass * G], rel=1e-12)
    total = np.array(L1["resultant"]) + L2["resultant"] + L3["resultant"]
    assert s["totals"]["applied_force"] == pytest.approx(total.tolist())
    assert s["rigid_body"]["supported"] is True
    assert s["lines"][0] == "S1 Fixed support (all displacements zero); face 1, area 5000 mm²"
    assert "Net applied force (-10.0, 0, -1.08) kN" in s["lines"]


def test_summary_curved_faces():
    """Quarter tube r 30..50 mm, 80 mm long: pressure on the outer face, fixed bottom, closed-form totals."""
    ri, ro, L, p = 0.03, 0.05, 0.08, 1e6
    mesh = quarter_cylinder(ri, ro, L)
    s = setup.setup_summary(mesh, make_study(
        supports=[{"kind": "fixed", "faces": {"by": "id", "ids": [5]}}],
        loads=[{"kind": "pressure", "faces": {"by": "id", "ids": [2]}, "magnitude": p}, {"kind": "gravity"}]))
    press, grav = s["loads"]
    # the integral of n dA over the outer quarter cylinder is ro L (1, 1, 0) whatever the facets
    assert press["resultant"] == pytest.approx([-p * ro * L, -p * ro * L, 0.0], rel=1e-10, abs=1e-6)
    assert press["area"] == pytest.approx(math.pi / 2 * ro * L, rel=1e-5)
    assert s["supports"][0]["area"] == pytest.approx(math.pi / 4 * (ro**2 - ri**2), rel=1e-5)
    vol = math.pi / 4 * (ro**2 - ri**2) * L
    assert s["model"]["bodies"][0]["volume"] == pytest.approx(vol, rel=1e-5)
    assert grav["resultant"][2] == pytest.approx(-STEEL_DENSITY * vol * G, rel=1e-5)


def test_rigid_body_motions():
    mesh = box_mesh(*BOX)
    free = setup.setup_summary(mesh, make_study(supports=[], loads=[]))["rigid_body"]
    assert len(free["parts"][0]["free"]) == 6 and free["supported"] is False
    slide = setup.setup_summary(mesh, make_study(supports=[{"kind": "frictionless", "faces": {"by": "id", "ids": [5]}}],
                                                 loads=[]))["rigid_body"]
    names = [m["text"] for m in slide["parts"][0]["free"]]
    assert names == ["translation along X", "translation along Y", "rotation about Z"]
    held = setup.setup_summary(mesh, make_study(supports=[
        {"kind": "frictionless", "faces": {"by": "id", "ids": [5]}},
        {"kind": "frictionless", "faces": {"by": "id", "ids": [1]}},
        {"kind": "displacement", "faces": {"by": "id", "ids": [3]}, "uy": 0.0}], loads=[]))["rigid_body"]
    assert held["supported"] is True, held


def test_summary_thermal_and_contact_items():
    mesh = box_mesh(*BOX)
    s = setup.setup_summary(mesh, make_study(
        type="thermal_stress", supports=[{"kind": "fixed", "faces": {"by": "id", "ids": [1]}}], loads=[
            {"kind": "temperature_change", "delta": "50 K"}],
        thermal=[{"kind": "fixed_temperature", "faces": {"by": "id", "ids": [1]}, "temperature": "20 degC"},
                 {"kind": "heat_flux", "faces": {"by": "id", "ids": [6]}, "flux": "500 W/m^2"},
                 {"kind": "convection", "faces": {"by": "id", "ids": [2]}, "coefficient": 25, "ambient_temperature": "25 degC"}],
        contacts=[{"kind": "bonded", "faces_a": {"by": "id", "ids": [3]}, "faces_b": {"by": "id", "ids": [4]}}]))
    T1, T2, T3 = s["thermal"]
    assert T1["text"].startswith("Fixed temperature 20.0 °C")
    assert T2["power"] == pytest.approx(500 * 0.02)
    assert s["totals"]["heat_input"] == pytest.approx(10.0)
    assert T3["hA"] == pytest.approx(25 * 0.005)
    assert s["contacts"][0]["area_a"] == pytest.approx(0.2 * 0.05)
    assert s["loads"][0]["text"].startswith("Temperature change +50.0 K")


def test_summary_errors_and_warnings():
    mesh = box_mesh(*BOX)
    raw = StudySpec.model_validate(dict(name="x", type="static", materials=[{"material": "steel"}]))
    with pytest.raises(InputError) as exc:
        setup.setup_summary(mesh, raw)
    assert exc.value.code == "unresolved_study"
    with pytest.raises(InputError) as exc:
        setup.setup_summary(mesh, make_study(supports=[{"kind": "fixed", "faces": {"by": "id", "ids": [9]}}]))
    assert exc.value.code == "unknown_face"
    s = setup.setup_summary(mesh, make_study(loads=[{"kind": "force", "faces": {"by": "id", "ids": [1]}, "vector": [1, 0, 0]}]))
    assert any("acts on supported face 1" in w for w in s["warnings"])


# ------------------------------------------------------------------------ arrow geometry
def test_arrows_point_the_right_way():
    """A force in -Z on the top face: arrows above it, tips on it. A pressure on the +X face: arrows outside, tips on it."""
    mesh = box_mesh(*BOX)
    s = setup.setup_summary(mesh, make_study())
    surf = faces.mesh_surface(mesh)
    syms = {tag: (kind, poly) for tag, kind, poly, _ in setup._symbols(mesh, s, surf.size, surf.center, np.array([1, -1, 1]) / 3**0.5)}
    kind, force = syms["L1"]
    z = force.points[:, 2]
    assert kind == "force"
    assert z.min() == pytest.approx(0.05, abs=1e-9)  # tips touch the top face
    assert z.max() == pytest.approx(0.05 + setup.FORCE_ARROW_LENGTH * surf.size, rel=1e-6)
    kind, press = syms["L2"]
    x = press.points[:, 0]
    assert x.min() == pytest.approx(0.2, abs=1e-9)  # tips on the +X face, shafts outside: pointing in -X
    assert x.max() == pytest.approx(0.2 + setup.PRESSURE_ARROW_LENGTH * surf.size, rel=1e-6)
    kind, grav = syms["L3"]
    lo, hi = mesh.bbox()
    assert kind == "gravity" and grav.points[:, 2].max() - grav.points[:, 2].min() == pytest.approx(
        setup.GRAVITY_ARROW_LENGTH * surf.size, rel=1e-6)


# ------------------------------------------------------------------------ render_setup
def test_render_setup_box(tmp_path):
    mesh = box_mesh(*BOX)
    study = make_study()
    size = (1024, 768)
    a = setup.render_setup(mesh, study, tmp_path / "a.png", size=size)
    b = setup.render_setup(mesh, study, tmp_path / "b.png", size=size)
    img = _image(a.path)
    assert img.shape == (768, 1024, 3) and img.std() > 20
    assert np.array_equal(img, _image(b.path))
    # the fixed face x = 0 faces away from the iso view: drawn as a dashed outline, tagged, and reported
    assert sorted(a.data["tags_drawn"]) == ["L1", "L2", "L3", "S1"]
    assert a.data["tags_hidden"] == ["S1"] and a.views[0].hidden == [1] and a.data["tags_not_drawn"] == []
    assert any(line.startswith("S1 ") and line.endswith("hidden here, dashed outline") for line in a.legend)
    assert any("does not show" in line for line in a.legend)
    summary = setup.setup_summary(mesh, study)
    assert a.data["summary"]["lines"] == summary["lines"]
    for item in summary["supports"] + summary["loads"]:
        assert any(line.startswith(f"{item['tag']} {item['text']}") for line in a.legend), item["tag"]
    auto = setup.render_setup(mesh, study, tmp_path / "auto.png", size=size, view="auto")
    # x = 0 (S1) and x = 0.2 (L2) are opposite faces: auto prefers the support, and L2 is the hidden one
    assert auto.views[0].name == "iso_back"
    assert set(auto.data["tags_drawn"]) == {"S1", "L1", "L2", "L3"} and auto.data["tags_hidden"] == ["L2"]


def test_render_setup_curved_thermal_and_contact(tmp_path):
    mesh = quarter_cylinder()
    study = make_study(
        type="thermal_stress",
        supports=[{"kind": "fixed", "faces": {"by": "id", "ids": [5]}},
                  {"kind": "frictionless", "faces": {"by": "id", "ids": [3]}},
                  {"kind": "displacement", "faces": {"by": "id", "ids": [4]}, "ux": "0.1 mm"}],
        loads=[{"kind": "force", "faces": {"by": "id", "ids": [6]}, "vector": [0, 0, -500]}, {"kind": "gravity"}],
        thermal=[{"kind": "convection", "faces": {"by": "id", "ids": [2]}, "coefficient": 25, "ambient_temperature": 293.15},
                 {"kind": "heat_flow", "faces": {"by": "id", "ids": [1]}, "power": "15 W"}],
        contacts=[{"kind": "frictional", "friction": 0.2, "faces_a": {"by": "id", "ids": [1]}, "faces_b": {"by": "id", "ids": [6]}}])
    info = setup.render_setup(mesh, study, tmp_path / "q.png", size=(1024, 768), view="iso_back")
    assert _image(info.path).shape == (768, 1024, 3)
    assert {"L1", "L2"} <= set(info.data["tags_drawn"])
    assert set(info.data["tags_drawn"]) == {"S1", "S2", "S3", "L1", "L2", "T1", "T2", "C1"}
    assert info.data["tags_not_drawn"] == []
    # a long legend shrinks its text instead of dropping a condition
    for tag in info.data["tags_drawn"]:
        assert any(line.startswith(tag + " ") for line in info.legend), tag
    assert not any("more in setup_summary" in line for line in info.legend)


# ------------------------------------------------------------------------- render_mesh
def test_render_mesh(tmp_path):
    mesh = quarter_cylinder()
    q = np.random.default_rng(1).random(mesh.n_tets)
    a = setup.render_mesh(mesh, tmp_path / "a.png", quality=q, size=(900, 700))
    b = setup.render_mesh(mesh, tmp_path / "b.png", quality=q, size=(900, 700))
    assert np.array_equal(_image(a.path), _image(b.path))
    assert _image(a.path).shape == (700, 900, 3)
    worst = a.data["worst"]
    assert [w["element"] for w in worst] == np.argsort(q, kind="stable")[: setup.WORST_ELEMENTS].tolist()
    assert all(w["labelled"] for w in worst)
    assert a.legend[0].startswith(f"Mesh: {mesh.n_tets:,} TET10 elements, {mesh.n_nodes:,} nodes")
    plain = setup.render_mesh(box_mesh(*BOX), tmp_path / "c.png", size=(640, 480))
    assert plain.data["size_median"] == pytest.approx(np.median(setup._element_sizes(box_mesh(*BOX))))
    with pytest.raises(InputError):
        setup.render_mesh(mesh, tmp_path / "d.png", quality=q[:-1])


def test_hidden_support_is_outlined_in_its_colour(tmp_path):
    """The fixed face is behind the part: blue dashes appear along its border, and none without the support."""
    mesh = box_mesh(*BOX)
    blue = np.array(faces._rgb(setup.COLORS["fixed"]), dtype=int)

    def blue_pixels(study, name):
        img = _image(setup.render_setup(mesh, study, tmp_path / name, size=(1024, 768), legend=False).path).astype(int)
        return int((np.abs(img - blue).max(axis=2) < 25).sum())

    load = [{"kind": "force", "faces": {"by": "id", "ids": [6]}, "vector": [0, 0, -1000]}]
    with_support = blue_pixels(make_study(loads=load), "with.png")
    assert with_support > blue_pixels(make_study(supports=[], loads=load), "without.png") + 200


def test_outline_is_one_closed_chain():
    mesh = quarter_cylinder()
    paths = setup._outline_paths(mesh, [2])
    assert len(paths) == 1
    p = paths[0]
    assert np.allclose(p[0], p[-1])
    length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    assert length == pytest.approx(2 * 0.08 + 2 * (math.pi / 2 * 0.05), rel=1e-2)


# ------------------------------------------------------------------------- arrow rules
def test_displacement_arrows_never_start_inside_the_body():
    """ux = +0.1 mm on the face x = 0 points into the body: the tips touch the face and the shafts stay outside."""
    mesh = box_mesh(*BOX)
    surf = faces.mesh_surface(mesh)
    for ux, face_x in ((1e-4, 0.0), (-1e-4, 0.2)):
        face = 1 if face_x == 0.0 else 2
        s = setup.setup_summary(mesh, make_study(
            supports=[{"kind": "displacement", "faces": {"by": "id", "ids": [face]}, "ux": ux}], loads=[]))
        ((tag, kind, shape, _),) = setup._symbols(mesh, s, surf.size, surf.center, np.array([1, -1, 1]) / 3**0.5)
        x = shape.points[:, 0]
        assert (tag, kind) == ("S1", "displacement")
        if face_x == 0.0:
            assert x.max() == pytest.approx(0.0, abs=1e-9) and x.min() < -0.5 * setup.DISPLACEMENT_ARROW_LENGTH * surf.size
        else:
            assert x.min() == pytest.approx(0.2, abs=1e-9)


def test_arrows_stand_in_the_interior_of_the_face():
    """Force arrows keep clear of the rim, so they do not seem to load the neighbouring faces."""
    mesh = box_mesh(BOX[0], (20, 10, 5))
    pts, normals = setup._sample_points(mesh, [6], setup.FORCE_ARROWS_MAX)
    assert len(pts) == setup.FORCE_ARROWS_MAX
    assert np.allclose(normals, [0, 0, 1])
    assert pts[:, 0].min() > 0.02 and pts[:, 0].max() < 0.18  # at least 10 % of the side from each edge
    assert pts[:, 1].min() > 0.01 and pts[:, 1].max() < 0.09
    gaps = np.linalg.norm(pts[:, None] - pts[None], axis=2)[np.triu_indices(len(pts), 1)]
    assert gaps.min() > 0.03  # and they stay apart
    # a narrow face gets fewer arrows, not a crowd
    strip = box_mesh((0.2, 0.05, 0.005), (20, 10, 2))
    size = faces.mesh_surface(strip).size
    few, _ = setup._sample_points(strip, [2], setup.PRESSURE_ARROWS_MAX, setup.ARROW_MIN_GAP * size)
    assert 2 <= len(few) <= 6


def test_contact_inside_one_body_is_flagged():
    mesh = box_mesh(*BOX)

    def warnings(b):
        return setup.setup_summary(mesh, make_study(contacts=[
            {"kind": "bonded", "faces_a": {"by": "id", "ids": [3]}, "faces_b": {"by": "id", "ids": [b]}}]))["warnings"]

    assert any("same body (1)" in w for w in warnings(4))


def test_whole_body_conditions_are_named_as_legend_only(tmp_path):
    info = setup.render_setup(box_mesh(*BOX), make_study(loads=[{"kind": "temperature_change", "delta": 50}]),
                              tmp_path / "t.png", size=(800, 600), view="iso_back")
    assert info.data["tags_not_drawn"] == ["L1"] and info.data["tags_hidden"] == []
    assert any("In the legend only: L1" in line for line in info.legend)


# ------------------------------------------------------------------------- real element quality
def test_mesh_picture_uses_the_quality_the_mesh_knows(tmp_path):
    """A mesher stores a report without values per element: the picture shows the measure the report ranks by."""
    from fea.mesh.quality import element_measures, mesh_quality

    mesh = quarter_cylinder()
    report = mesh_quality(mesh)
    grey = setup.render_mesh(mesh, tmp_path / "grey.png", size=(640, 480))
    assert grey.value_range is None and "quality_min" not in grey.data
    mesh.meta["quality"] = report.model_dump(mode="json")
    a = setup.render_mesh(mesh, tmp_path / "a.png", size=(640, 480))
    values = element_measures(mesh)["scaled_jacobian_curved"]
    assert a.data["quality_min"] == values.min() == pytest.approx(report.measures["scaled_jacobian_curved"].min)
    assert a.value_range == a.data_range == (values.min(), values.max()) and a.unit == "1"
    assert [w["element"] for w in a.data["worst"]] == [w.id for w in report.worst][: setup.WORST_ELEMENTS]
    assert "Scaled Jacobian (low is worse)" in a.legend
    assert not np.array_equal(_image(a.path), _image(grey.path))
    named = setup.render_mesh(mesh, tmp_path / "b.png", quality="aspect_ratio", size=(640, 480))
    ratio = element_measures(mesh)["aspect_ratio"]
    assert "Aspect ratio (high is worse)" in named.legend and named.data["worst"][0]["quality"] == ratio.max()
    big = setup.render_mesh(mesh, tmp_path / "big.png")  # the usual size
    for info in (a, named, big):  # the lines of the side panel are wrapped, not cut off at the edge
        assert info.legend[1].endswith("is worse)") and cut_off(info.path) == 0
    plain = setup.render_mesh(mesh, tmp_path / "c.png", quality="none", size=(640, 480))
    assert np.array_equal(_image(plain.path), _image(grey.path))
    mesh.meta["quality"] = values.tolist()  # one value per element
    assert setup.render_mesh(mesh, tmp_path / "d.png", size=(640, 480)).data["quality_min"] == values.min()
    with pytest.raises(InputError, match="unknown quality measure"):
        setup.render_mesh(mesh, tmp_path / "e.png", quality="beauty")


def test_a_flat_element_does_not_eat_the_colour_range(tmp_path):
    mesh = box_mesh(*BOX)
    q = np.linspace(1.0, 3.0, mesh.n_tets)
    q[5] = 1e30  # the cap that stands for infinity
    info = setup.render_mesh(mesh, tmp_path / "a.png", quality=q, worse="high", size=(640, 480))
    assert info.value_range == (1.0, 3.0) and info.data["worst"][0]["element"] == 5


# ----------------------------------------------------------------------------- long names, many conditions
def cut_off(path) -> int:
    """Rows with ink in the last columns: text that runs over the edge. The rules of the layout do run to the edge."""
    edge = np.asarray(Image.open(path).convert("L"))[:, -3:]
    return int(((edge < 200) & ~((edge > 185) & (edge < 200))).any(axis=1).sum())


def thermal_study() -> StudySpec:
    def at(face: int) -> dict:
        return {"faces": {"by": "id", "ids": [face]}}

    return make_study(name="Gearbox bracket, second load case with the oil at 90 degC and the cover bolted on", type="thermal", supports=[], loads=[], thermal=[
        {"kind": "fixed_temperature", "temperature": "90 degC", **at(1)}, {"kind": "convection", "coefficient": 25.0, "ambient_temperature": "20 degC", **at(6)},
        {"kind": "heat_flux", "flux": 5e4, **at(2)}, {"kind": "radiation", "emissivity": 0.8, "ambient_temperature": "20 degC", **at(3)},
        {"kind": "heat_flow", "power": 12.0, **at(4)}, {"kind": "internal_heat", "power": 5.0}])


@pytest.mark.parametrize("size", [(640, 480), (1280, 960)])
def test_setup_text_fits_and_the_record_says_what_is_missing(tmp_path, size):
    info = setup.render_setup(box_mesh(*BOX), thermal_study(), tmp_path / "a.png", size=size)
    assert cut_off(info.path) == 0 and info.kind == "setup" and info.size == size and len(info.views) == len(info.cameras) == 1
    rows = [line for line in info.legend if line[:2] in ("T1", "T2", "T3", "T4", "T5", "T6")]
    if size[0] == 1280:
        assert len(rows) == 6
    else:  # no room for all: the picture says how many are missing
        assert f"... {6 - len(rows)} more in the returned data" in info.legend
    assert info.data["tags_not_drawn"] == ["T6"] and info.data["tags_hidden"] == ["T1", "T5"]
    assert info.notes == ["On faces this view does not show (outlined with dashes): T1, T5. In the legend only: T6."]


# ----------------------------------------------------------------------------- start velocities, walls, general contact
FALL = {"velocity": [0, 0, -4]}
FLOOR = {"point": [0, 0, -0.005], "normal": [0, 0, 1]}


def drop(**kw) -> StudySpec:
    return make_study(**{"type": "dynamic", "transient": {"duration": 1e-4, "scheme": "explicit"}, "supports": [], "loads": [], **kw})


@pytest.mark.parametrize("view", ["iso", "top", "front", "iso_below"])
def test_a_drop_is_drawn_and_what_is_not_drawn_is_said(tmp_path, view):
    """The picture of a drop was an empty part, and its footer said that everything is visible."""
    study = drop(initial_velocity=[FALL, {"angular_velocity": [0, 50, 0]}], rigid_walls=[FLOOR, {"point": [0, 0, 9], "normal": [0, 0, -1]}],
                 general_contact={"friction": 0.2}, loads=[{"kind": "gravity"}])
    info = setup.render_setup(box_mesh(*BOX), study, tmp_path / "drop.png", view=view)
    assert sorted(info.data["tags_drawn"]) == ["L1", "V1", "W1"] and info.data["tags_not_drawn"] == ["V2", "W2", "G1"]
    rows = {line.split(" ", 1)[0]: line for line in info.legend if line[:2] in ("V1", "V2", "W1", "W2", "G1")}
    assert "Start velocity: 4 m/s in -Z" in rows["V1"] and "Rigid wall: through (0, 0, -5) mm" in rows["W1"] and "friction coefficient 0.2" in rows["G1"]
    assert [tag for tag, line in rows.items() if "not drawn" in line] == ["V2", "W2", "G1"] and rows["W2"].endswith("too far from the part")
    assert info.notes == ["No face carries a support or a load. In the legend only: V2, W2, G1."]
    violet = np.array([106, 76, 226])
    drawn = (np.abs(_image(info.path)[:, :800].astype(int) - violet).sum(axis=2) < 40).sum()
    assert drawn > 100, drawn  # the arrow itself, not only the frame of its tag


def test_only_faces_that_are_there_are_called_visible(tmp_path):
    def note(study):
        return setup.render_setup(box_mesh(*BOX), study, tmp_path / "n.png", size=(800, 600), view="iso").data["note_lines"]

    assert note(drop(initial_velocity=[FALL])) == ["No face carries a support or a load."]
    held = {"kind": "fixed", "faces": {"by": "id", "ids": [2]}}
    assert note(drop(initial_velocity=[FALL], supports=[held])) == ["Every supported and loaded face is visible in this view."]


def test_a_wall_is_drawn_in_its_own_plane():
    mesh = box_mesh(*BOX)
    size = faces.mesh_surface(mesh).size
    wall = {"point": [0.22, 5.0, 0.0], "normal": [-2.0, 0.0, 0.4]}  # the point is far to the side: a wall has no edge
    lines = setup._wall_lines(mesh, wall, size, np.array([0.1, 0.05, 0.025]))
    points = np.vstack(lines)
    assert len(lines) == 1 + setup.WALL_HATCHES and np.allclose((points - wall["point"]) @ wall["normal"], 0.0, atol=1e-12)
    assert np.linalg.norm(points - [0.2, 0.05, 0.025], axis=1).max() < size  # beside the part, not around the point
    assert setup._wall_lines(mesh, {"point": [9.0, 0, 0], "normal": [1, 0, 0]}, size, np.zeros(3)) == []


@pytest.mark.parametrize(("pieces", "tags", "words"), [
    ({"loads": [{"kind": "moment", "faces": {"by": "id", "ids": [2]}, "vector": [0, 5, 0]}]}, ["S1", "L1"], "Moment: 5 N·m about +Y on face 2"),
    ({"loads": [{"kind": "temperature_linear", "temperature": "50 degC", "gradient": [100, 0, 0]}]}, ["S1"], "Temperature field: 50 °C"),
    ({"loads": [{"kind": "temperature_result", "result_id": "res_1"}]}, ["S1"], "Temperatures: from result 'res_1'"),
    ({"loads": [], "supports": [{"kind": "edge_displacement", "edges": {"by": "between", "faces_a": {"by": "id", "ids": [1]}, "faces_b": {"by": "id", "ids": [5]}},
                                 "ux": 0, "uy": 0, "uz": 0}]}, ["S1"], "Prescribed displacement on the edge between face 1 and face 5"),
])
def test_every_kind_of_support_and_load_makes_a_picture(tmp_path, pieces, tags, words):
    """These four stopped the picture with an internal error."""
    info = setup.render_setup(box_mesh(*BOX), make_study(**pieces), tmp_path / "k.png", view="iso")
    assert sorted(info.data["tags_drawn"], reverse=True) == tags and any(words in line for line in info.legend), info.legend
    assert set(tags) | set(info.data["tags_not_drawn"]) == {x["tag"] for x in [*info.data["summary"]["supports"], *info.data["summary"]["loads"]]}


def test_an_edge_that_is_held_leaves_the_part_a_hinge():
    held = {"kind": "edge_displacement", "edges": {"by": "between", "faces_a": {"by": "id", "ids": [1]}, "faces_b": {"by": "id", "ids": [5]}}, "ux": 0, "uy": 0, "uz": 0}
    free = setup.setup_summary(box_mesh(*BOX), make_study(supports=[held], loads=[]))["rigid_body"]
    assert free["supported"] is False and len(free["parts"][0]["free"]) == 1 and "rotation about axis" in free["text"]
