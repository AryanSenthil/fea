"""Off-screen rendering: files, legend range, extremes, projection, clip, determinism, styles and units."""

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.testing import BOX_FACES, box_mesh
from fea.viz import render, style, units

pytest.importorskip("vtkmodules")
Image = pytest.importorskip("PIL.Image")

L = 1.0
SIZE = (640, 480)


@pytest.fixture(scope="module")
def bar():
    return box_mesh((L, 0.1, 0.1), (12, 2, 2))


def linear_uz(mesh, tip=2e-3):
    u = np.zeros_like(mesh.nodes)
    u[:, 2] = tip * mesh.nodes[:, 0] / L
    return u


def load(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


# ----------------------------------------------------------------------------------- style
def test_display_units_pick_engineering_prefixes():
    assert style.display_unit("Pa", 2.45e8).symbol == "MPa"
    assert style.display_unit("Pa", 3.5e9).symbol == "GPa"
    assert style.display_unit("Pa", 0.0).symbol == "MPa"
    assert style.display_unit("m", 0.5).symbol == "mm"
    assert style.display_unit("m", 1.5e-4).symbol == "µm"
    assert style.display_unit("m", 2.0).symbol == "m"
    assert style.display_unit("K", 300.0).symbol == "°C"
    assert style.display_unit("delta_K", 12.0).symbol == "K"
    assert style.display_unit("W/m2", 5e4).symbol == "kW/m²"
    assert style.display_unit("m/m", 2e-3).symbol == "µm/m"
    assert style.display_unit("m/m", 0.05).symbol == "%"
    assert style.display_unit("J/m^3", 2.5e5).symbol == "kJ/m³"
    assert style.display_unit("J/kg", 5.0).symbol == "J/kg"  # unknown: as given


def test_format_value_and_labels():
    assert style.format_value(2.453e8, "Pa") == "245 MPa"
    assert style.format_value(1.234e-5, "m") == "12.3 µm"
    assert style.format_value(373.15, "K") == "100 °C"
    assert style.format_value(-4.56e6, "Pa") == "-4.56 MPa"
    assert style.format_value(0.0, "m") == "0 mm"
    assert style.format_number(1.23456e7) == "1.23e+07"
    assert style.label_decimals(0.0, 245.3, 10) == 0
    assert style.label_decimals(-3.2, 10.4, 10) == 1
    assert style.format_label(-0.0001, 2) == "0.00"
    assert style.round_down_nice(187.3) == 100.0 and style.round_down_nice(0.0042) == 0.002


def _lightness(rgb: np.ndarray) -> np.ndarray:
    """CIELAB L* of sRGB colours in 0..1."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = lin @ np.array([0.2126, 0.7152, 0.0722])
    f = np.where(y > (6 / 29) ** 3, np.cbrt(y), y / (3 * (6 / 29) ** 2) + 4 / 29)
    return 116 * f - 16


def test_colormaps_are_baked_correctly_and_ordered():
    mpl = pytest.importorskip("matplotlib")
    for name in style.COLORMAP_KIND:
        ref = mpl.colormaps[name](np.linspace(0, 1, 256))[:, :3]
        np.testing.assert_allclose(style.colormap_rgb(name), ref, atol=0.5 / 255 + 1e-9)
    for name in ("viridis", "cividis"):  # sequential: lightness rises monotonically (8-bit rounding: 0.1 L*)
        lightness = _lightness(style.colormap_rgb(name))
        assert np.all(np.diff(lightness) > -0.1) and np.all(np.diff(lightness[::8]) > 0)
    cw = _lightness(style.colormap_rgb("coolwarm"))  # diverging: dark ends of equal lightness, light grey centre
    assert 112 <= np.argmax(cw) <= 144 and cw.max() > 85
    assert abs(cw[0] - cw[-1]) < 1.0
    assert np.all(np.diff(cw[:112:8]) > 0) and np.all(np.diff(cw[144::8]) < 0)


def test_band_colors_centre_diverging_maps_on_zero():
    table = style.colormap_rgb("coolwarm")
    c = style.band_colors("coolwarm", -1.0, 1.0, 2)
    assert np.allclose(c[0], table[63], atol=0.01) and np.allclose(c[1], table[191], atol=0.01)
    asym = style.band_colors("coolwarm", -1.0, 9.0, 10)  # the band [-1, 0] as in the symmetric range [-9, 9]
    np.testing.assert_allclose(asym[0], style.band_colors("coolwarm", -9.0, 9.0, 18)[8], atol=1e-12)
    assert style.pick_colormap(-1.0, 3.0) == "coolwarm" and style.pick_colormap(0.0, 3.0) == "viridis"
    with pytest.raises(InputError):
        style.colormap_rgb("jet")


# ----------------------------------------------------------------------------------- renders
@pytest.fixture(scope="module")
def uz_render(bar, tmp_path_factory):
    """z-displacement growing linearly along the bar, drawn on the deformed shape."""
    d = tmp_path_factory.mktemp("render")
    u = linear_uz(bar)
    info = render.render_field(bar, u[:, 2], d / "uz.png", title="uz along a bar", unit="m", label="uz",
                               displacement=u, size=SIZE)
    return info, u


def test_render_field_file_size_and_content(uz_render):
    info, _ = uz_render
    img = load(info.path)
    assert img.shape == (SIZE[1], SIZE[0], 3)
    colours = np.unique(img.reshape(-1, 3), axis=0)
    assert len(colours) > 200  # shaded bands, text and markers: not blank
    assert (img.sum(axis=2) < 3 * 250).mean() > 0.08  # enough non-white pixels
    assert info.width == SIZE[0] and info.height == SIZE[1]
    assert info.seconds > 0
    assert info.n_triangles == 4 * 2 * (2 * 12 * 2 + 2 * 12 * 2 + 2 * 2 * 2)  # 4 per TRI6, 2 TRI6 per square


def test_legend_range_is_data_range(uz_render, bar):
    info, u = uz_render
    assert info.data_range == (float(u[:, 2].min()), float(u[:, 2].max()))
    assert info.value_range == info.data_range
    assert info.display_unit == "mm"
    assert info.display_range == pytest.approx((0.0, 2.0), abs=1e-12)
    img = load(info.path)
    # every legend band colour is drawn as is (unlit) somewhere in the picture
    fld = render._prepare_field(u[:, 2], np.arange(bar.n_nodes), unit="m", label="uz", value_range=None,
                                colormap=None, bands=style.DEFAULT_BANDS)
    flat = img.reshape(-1, 3).astype(int)
    for c in np.round(fld.colors * 255).astype(int):
        assert (np.abs(flat - c).sum(axis=1) == 0).sum() >= 50


def test_auto_deformation_scale_rule(uz_render):
    info, _ = uz_render
    # largest displacement 2 mm, model size 1 m: 10 % of 1 m / 2 mm = 50 (already a 1-2-5 number)
    assert info.deformation_scale == 50.0
    assert "×50" in info.deformation_note and "2.00 mm" in info.deformation_note


def test_extremes_marked_where_expected(uz_render):
    info, u = uz_render
    ext = {e.kind: e for e in info.extremes}
    assert ext["max"].position[0] == pytest.approx(L) and ext["max"].value == pytest.approx(2e-3)
    assert ext["min"].position[0] == pytest.approx(0.0)
    assert ext["max"].where == "visible" and ext["min"].where == "visible"
    assert ext["max"].text == "max 2.00 mm"
    # a dark ring is drawn around the projected (deformed) max node
    img = load(info.path)
    p = np.asarray(ext["max"].position) + 50.0 * u[ext["max"].node]
    x, y = render._project(info.camera, (0, 0, *SIZE), p[None, :])[0]
    row, col = SIZE[1] - y, x
    yy, xx = np.mgrid[0:SIZE[1], 0:SIZE[0]]
    r = np.hypot(yy - row, xx - col)
    r0 = render._marker_radius(SIZE[1])
    ring = (r > r0 - 1.0) & (r < r0 + 1.0)
    assert (img[ring].sum(axis=1) < 200).mean() > 0.5


def test_camera_fit_matches_pixels(bar, tmp_path):
    """Front view: the projected bounding box of the bar is where its pixels are."""
    v = bar.nodes[:, 0]
    info = render.render_field(bar, v, tmp_path / "front.png", title="x", unit="m", view="front", size=SIZE,
                               annotate_extremes=False)
    img = load(info.path)
    corners = np.array([[0, 0, 0], [L, 0, 0], [0, 0, 0.1], [L, 0, 0.1]], dtype=float)
    pts = render._project(info.camera, (0, 0, *SIZE), corners)
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    r0, r1 = SIZE[1] - pts[:, 1].max(), SIZE[1] - pts[:, 1].min()
    pad = 6
    box = img[int(r0) - pad:int(r1) + pad, int(x0) - pad:int(x1) + pad].sum(axis=2) < 3 * 245
    rows, cols = np.flatnonzero(box.any(axis=1)), np.flatnonzero(box.any(axis=0))
    assert abs(cols[0] - pad - (x0 - int(x0))) <= 2 and abs((cols[-1] - pad) - (x1 - int(x0))) <= 2
    assert abs(rows[0] - pad - (r0 - int(r0))) <= 2 and abs((rows[-1] - pad) - (r1 - int(r0))) <= 2


def test_two_runs_give_identical_files(bar, tmp_path):
    u = linear_uz(bar)
    kw = dict(title="uz", unit="m", displacement=u, size=SIZE, clip="x", show_edges=True)
    a = render.render_field(bar, u[:, 2], tmp_path / "a.png", **kw)
    b = render.render_field(bar, u[:, 2], tmp_path / "b.png", **kw)
    assert open(a.path, "rb").read() == open(b.path, "rb").read()


def test_clip_interpolates_inside(bar):
    """Cut at x = 0.4: the cut face lies on the plane and carries the linear field exactly."""
    f = lambda x: 1.0 + 2.0 * x[:, 0] - 3.0 * x[:, 1] + 5.0 * x[:, 2]  # noqa: E731
    scene = render._build_scene(bar, faces=None, bodies=None, disp=None, values_display=f(bar.nodes),
                                clip={"origin": (0.4, 0.0, 0.0), "normal": (1.0, 0.0, 0.0)})
    assert scene.cut_points is not None and len(scene.cut_triangles) > 0
    np.testing.assert_allclose(scene.cut_points[:, 0], 0.4, atol=1e-12)
    np.testing.assert_allclose(scene.cut_scalars, f(scene.cut_points), atol=1e-9)
    assert scene.points[:, 0].max() <= 0.4 + 1e-12
    np.testing.assert_allclose(scene.scalars, f(scene.points), atol=1e-9)
    # the cut face covers the cross-section
    tri = scene.cut_points[scene.cut_triangles]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    assert area == pytest.approx(0.01, rel=1e-9)
    assert "x = 400 mm" in scene.clip_note


def test_temperature_is_shown_in_celsius(bar, tmp_path):
    t = 300.0 + 100.0 * bar.nodes[:, 0].astype(np.float32)  # results may come back as float32
    info = render.render_field(bar, t, tmp_path / "t.png", title="Temperature", unit="K", size=SIZE)
    assert info.display_unit == "°C"
    assert info.display_range == pytest.approx((26.85, 126.85), abs=1e-4)
    assert info.colormap == "viridis"


def test_value_range_override_and_signed_field(bar, tmp_path):
    s = 1e6 * (bar.nodes[:, 2] - 0.03) / 0.07  # -0.43 .. 1 MPa
    info = render.render_field(bar, s, tmp_path / "s.png", title="s", unit="Pa", value_range=(-2e6, 2e6), size=SIZE,
                               bands=None)
    assert info.value_range == (-2e6, 2e6) and info.display_range == (-2.0, 2.0)
    assert info.data_range == pytest.approx((float(s.min()), float(s.max())))
    assert info.colormap == "coolwarm" and any("fixed" in n for n in info.notes)


def test_render_views_sheet(bar, tmp_path):
    u = linear_uz(bar)
    info = render.render_views(bar, u[:, 2], tmp_path / "views.png", title="uz", unit="m", displacement=u, size=SIZE)
    assert load(info.path).shape == (SIZE[1], SIZE[0], 3)
    assert [c.view for c in info.cameras] == list(render.SHEET_VIEWS)
    assert {e.kind for e in info.extremes} == {"max", "min"}
    assert all(e.where == "visible" for e in info.extremes)


def test_reusing_a_camera_reproduces_the_framing(bar, tmp_path):
    v = bar.nodes[:, 0]
    a = render.render_field(bar, v, tmp_path / "a.png", title="x", unit="m", size=SIZE, view=(1.0, 1.0, 0.5))
    b = render.render_field(bar, v, tmp_path / "b.png", title="x", unit="m", size=SIZE, view=a.camera)
    assert a.camera == b.camera
    assert open(a.path, "rb").read() == open(b.path, "rb").read()


def test_mode_frames_and_animations(bar, tmp_path):
    mode = np.zeros_like(bar.nodes)
    mode[:, 1] = np.sin(np.pi * bar.nodes[:, 0] / L)
    info = render.render_mode_frames(bar, mode, tmp_path / "mode", n_frames=6, title="Mode 1, 42.0 Hz", size=(320, 240))
    assert len(info.frames) == 6
    first, half = load(info.frames[0]), load(info.frames[3])
    assert first.shape == (240, 320, 3) and not np.array_equal(first, half)
    with Image.open(info.gif) as g:
        assert g.n_frames == 6
    with Image.open(info.apng) as a:
        assert a.n_frames == 6
    assert info.deformation_scale == pytest.approx(0.1 * L / 1.0, rel=1e-3)


def test_vectors_point_out_of_the_part(bar, tmp_path):
    f = np.zeros_like(bar.nodes)
    fixed = bar.face_nodes([BOX_FACES["x0"]])
    f[fixed, 0] = -250.0  # reaction pulling the bar towards -x
    f[fixed[:3], 2] = 100.0
    info = render.render_vectors(bar, f, tmp_path / "r.png", title="Reaction force", unit="N", show_sum=True, size=SIZE)
    assert load(info.path).shape == (SIZE[1], SIZE[0], 3)
    assert info.extremes[0].kind == "max"
    assert info.data_range[1] == pytest.approx(np.hypot(250.0, 100.0))
    assert info.value_range[0] == 0.0 and info.display_unit == "N"


def test_thinning_is_even_and_deterministic():
    rng = np.random.default_rng(1)
    pts = rng.random((5000, 3))
    mag = rng.random(5000)
    keep = render._thin(pts, mag, 200, 1.0)
    assert 50 < len(keep) <= 200
    np.testing.assert_array_equal(keep, render._thin(pts, mag, 200, 1.0))


def test_bad_inputs_raise(bar, tmp_path):
    v = bar.nodes[:, 0]
    with pytest.raises(InputError):
        render.render_field(bar, v[:-1], tmp_path / "x.png", title="x", unit="m")
    with pytest.raises(InputError):
        render.render_field(bar, v, tmp_path / "x.png", title="x", unit="m", view="sideways")
    with pytest.raises(InputError):
        render.render_field(bar, v, tmp_path / "x.png", title="x", unit="m", colormap="jet")
    with pytest.raises(InputError):
        render.render_field(bar, v, tmp_path / "x.png", title="x", unit="m", clip="w")
    with pytest.raises(InputError):
        render.render_field(bar, v, tmp_path / "x.png", title="x", unit="m", size=(10, 10))


def test_face_selection_judges_only_those_faces(bar, tmp_path):
    v = bar.nodes[:, 0] + 10.0 * bar.nodes[:, 2]
    top = BOX_FACES["z1"]
    u = linear_uz(bar).astype(np.float32)
    info = render.render_field(bar, v.astype(np.float32), tmp_path / "top.png", title="top face", unit="m", faces=[top],
                               displacement=u, size=SIZE, view="top")
    nodes = bar.face_nodes([top])
    assert info.data_range == pytest.approx((float(v[nodes].min()), float(v[nodes].max())), rel=1e-6)
    assert {e.kind: e for e in info.extremes}["max"].position[2] == pytest.approx(0.1)
    assert load(info.path).shape == (SIZE[1], SIZE[0], 3)


# ------------------------------------------------------------------- unit and label from a field name
def _step(mesh, kind="static"):
    from fea.core.results import ResultStep

    x = mesh.nodes[:, 0]
    stress = np.zeros((mesh.n_nodes, 6), dtype=np.float32)
    stress[:, 0] = 2e8 * (1.0 - x / L)  # uniaxial: von Mises = xx
    flux = np.zeros((mesh.n_nodes, 3), dtype=np.float32)
    flux[:, 0] = 5e4
    fields = {"displacement": linear_uz(mesh).astype(np.float32), "stress": stress, "strain": stress / 2e11, "heat_flux": flux}
    return ResultStep(index=0, kind=kind, value=1.0, node_fields=fields)


def test_field_name_gives_unit_and_label(bar, tmp_path):
    derive = pytest.importorskip("fea.results.derive")
    query = pytest.importorskip("fea.results.query")
    vm = derive.field(_step(bar), "stress.von_mises")
    a = render.render_field(bar, vm, tmp_path / "a.png", title="Bar", field="stress.von_mises", step_kind="static", size=SIZE)
    b = render.render_field(bar, vm, tmp_path / "b.png", title="Bar", unit="Pa", label="Von Mises stress", size=SIZE)
    assert (a.unit, a.display_unit) == ("Pa", "MPa")
    assert open(a.path, "rb").read() == open(b.path, "rb").read()  # the name only stands in for unit and label
    for e in a.extremes:  # the picture and the query engine agree on the peak value
        assert e.value == pytest.approx(query.extreme(bar, vm, kind=e.kind)["value"], abs=1e-6)
    sheet = render.render_views(bar, vm, tmp_path / "s.png", title="Bar", field="stress.von_mises", size=SIZE)
    assert (sheet.unit, sheet.display_unit) == ("Pa", "MPa")
    q = render.render_vectors(bar, _step(bar).node_fields["heat_flux"], tmp_path / "q.png", title="Bar", field="heat_flux", size=SIZE)
    assert (q.unit, q.display_unit) == ("W/m^2", "kW/m²")


def test_field_name_rules():
    pytest.importorskip("fea.results.derive")

    def resolve(field, *, unit=None, label=None, kind=None):
        return render._resolve_unit_label(unit, label, field, kind, "Title")

    assert resolve("temperature") == ("K", "Temperature")
    assert resolve("reaction_heat") == ("W", "Reaction heat")  # stored, no derived entry: FIELD_UNITS
    assert resolve("strain.xx") == ("m/m", "Strain XX") and resolve("plastic_strain")[0] == "m/m"
    assert resolve("safety_factor")[0] == "1"
    # explicit values win
    assert resolve("stress.p1", unit="N") == ("N", "Stress principal 1")
    assert resolve("stress.p1", label="s1") == ("Pa", "s1")
    assert resolve(None, unit="Pa") == ("Pa", "Title")
    # a mode shape has no physical amplitude: never metres or pascals
    assert resolve("displacement.magnitude", kind="mode") == ("kg^-1/2", "Displacement magnitude (mass-normalised)")
    assert resolve("displacement.magnitude", kind="buckling_mode") == ("", "Displacement magnitude (relative)")
    assert resolve("stress.von_mises", kind="mode") == ("", "Von Mises stress (relative)")
    with pytest.raises(InputError, match="unknown field"):
        resolve("stress.vonmises")
    with pytest.raises(InputError) as err:
        resolve(None)
    assert err.value.code == "missing_unit"


def test_every_named_field_has_a_known_display_unit():
    derive = pytest.importorskip("fea.results.derive")
    from fea.core.results import FIELD_UNITS

    for name in {*derive.FIELDS, *FIELD_UNITS}:
        unit, label = render._resolve_unit_label(None, None, name, None, "Title")
        assert style.canonical_unit(unit) in {*units._LADDERS, "K"} and label != "Title", name


# ------------------------------------------------------------------------------- mode shapes and frames
def test_a_mode_shape_gets_no_displacement_in_metres(bar, tmp_path):
    """Mass-normalised, a mode can be many times the part's size: it is scaled down, and no text calls it a length."""
    mode = np.zeros_like(bar.nodes)
    mode[:, 1] = 40.0 * np.sin(np.pi * bar.nodes[:, 0] / L)
    options = {"title": "Mode 1", "field": "displacement.magnitude", "step_kind": "mode", "displacement": mode, "size": SIZE}
    info = render.render_field(bar, np.linalg.norm(mode, axis=1), tmp_path / "m.png", **options)
    assert info.deformation_scale == pytest.approx(0.002)  # 10 % of 1 m / 40, rounded down to 1, 2 or 5
    assert info.deformation_note == "Mode shape drawn ×0.00200 to make it visible; its amplitude has no physical meaning."
    sheet = render.render_views(bar, np.linalg.norm(mode, axis=1), tmp_path / "s.png", views=["top"], deformation_scale=0.01, **options)
    assert sheet.deformation_note == "Mode shape drawn ×0.0100; its amplitude has no physical meaning."


def test_the_frame_callback_reports_and_stops(bar, tmp_path):
    steps: list[tuple[int, int]] = []
    mode = np.zeros_like(bar.nodes)
    mode[:, 1] = bar.nodes[:, 0]
    render.render_mode_frames(bar, mode, tmp_path / "a", n_frames=4, size=(160, 120), on_frame=lambda k, n: steps.append((k, n)))
    done = [k for k, _ in steps]
    assert {n for _, n in steps} == {12} and done == sorted(done) and done[:9] == list(range(9)) and done[-1] == 11  # drawn, GIF, animated PNG

    class Stop(Exception):
        pass

    def stop_at_two(k: int, n: int) -> None:
        if k == 2:
            raise Stop

    with pytest.raises(Stop):
        render.render_mode_frames(bar, mode, tmp_path / "b", n_frames=4, size=(160, 120), on_frame=stop_at_two)
    assert sorted(p.name for p in (tmp_path / "b").iterdir()) == ["frame_000.png", "frame_001.png"]


# --------------------------------------------------------------------------------------- the record
def test_the_record_says_the_same_for_every_kind(bar, tmp_path):
    from fea.viz import faces
    from fea.viz.info import RenderInfo

    a = render.render_field(bar, bar.nodes[:, 0], tmp_path / "a.png", title="t", unit="m", size=SIZE, view="right")
    b = faces.render_faces(bar, tmp_path / "b.png", size=SIZE, view="right")
    for info, kind in ((a, "field"), (b, "faces")):
        assert isinstance(info, RenderInfo) and info.kind == kind and info.size == SIZE == (info.width, info.height)
        assert info.title and len(info.views) == len(info.cameras) == 1 and info.views[0].name == info.camera.view == "right"
        assert info.views[0].direction == pytest.approx((1, 0, 0)) and info.views[0].up == pytest.approx((0, 0, 1))
        text = info.to_dict()
        assert text["size"] == list(SIZE) and RenderInfo.model_validate(info.model_dump(mode="json")) == info
    assert a.value_range == (0.0, L) and b.value_range is None and b.unit == ""
    # the camera of a face picture frames a result picture
    again = render.render_field(bar, bar.nodes[:, 0], tmp_path / "c.png", title="t", unit="m", size=SIZE, view=b.camera)
    assert again.camera == b.camera


def test_a_picture_that_is_being_read_can_be_replaced(tmp_path):
    path = tmp_path / "a.png"
    style.save_png(Image.new("RGB", (8, 8), "red"), path)
    with path.open("rb") as reader:
        reader.read(4)
        style.save_png(Image.new("RGB", (8, 8), "blue"), path)
    assert load(path)[0, 0].tolist() == [0, 0, 255] and [p.name for p in tmp_path.iterdir()] == ["a.png"]
