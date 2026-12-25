"""An animation over the steps of a result: every frame shows its own step, on the scale that all of them share."""

from __future__ import annotations

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.testing import box_mesh
from fea.viz import render, style

pytest.importorskip("vtkmodules")
Image = pytest.importorskip("PIL.Image")

SIZE = (400, 300)
N = 5
TIP = 0.08  # m, the largest displacement, on the last step
PEAK = 1e8  # Pa


@pytest.fixture(scope="module")
def bar():
    return box_mesh((1.0, 0.1, 0.1), (10, 2, 2))


def step_of(mesh, k: int):
    """Step k of 0 to N - 1: a uniform stress that grows with k, on a bar that bends up."""
    u = np.zeros_like(mesh.nodes)
    u[:, 2] = TIP * k / (N - 1) * mesh.nodes[:, 0]
    return np.full(mesh.n_nodes, PEAK * k / (N - 1)), u


def play(mesh, folder, load=None, n=N, **options):
    return render.render_step_frames(mesh, load or (lambda k: step_of(mesh, k)), [f"Step {k}" for k in range(n)], folder,
                                     **{"title": "Bar", "unit": "Pa", "label": "s", "size": SIZE, "view": "front", **options})


@pytest.fixture(scope="module")
def shown(bar, tmp_path_factory):
    return play(bar, tmp_path_factory.mktemp("steps") / "a")


def picture(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(int)


def pixel(info, point) -> tuple[int, int]:
    x, y = render._project(info.camera, (0, 0, *SIZE), np.asarray(point, dtype=float)[None])[0]
    return int(round(SIZE[1] - y)), int(round(x))


def test_each_frame_has_the_colour_and_the_shape_of_its_step(bar, shown):
    assert len(shown.frames) == N and shown.value_range == shown.data_range == (0.0, PEAK) and shown.deformation_scale == 1.0
    assert shown.frame_ranges == [(PEAK * k / 4, PEAK * k / 4) for k in range(N)] and "same factor in every frame" in shown.deformation_note
    colours = style.band_colors("viridis", 0.0, PEAK, style.DEFAULT_BANDS) * 255
    for k, path in enumerate(shown.frames):
        img = picture(path)
        row, col = pixel(shown, (0.25, 0.0, 0.05 + 0.25 * TIP * k / 4))
        seen = img[row - 1:row + 2, col - 1:col + 2].mean(axis=(0, 1))
        nearest = int(np.abs(colours - seen).sum(axis=1).argmin())
        assert nearest == min(int(k / 4 * style.DEFAULT_BANDS), style.DEFAULT_BANDS - 1), k  # the band of this step's value
        # just under the top of the last shape, at the free end: only the last frames have the part there
        row, col = pixel(shown, (0.97, 0.0, 0.09 + 0.97 * TIP))
        assert (img[row, col].sum() < 3 * 245) == (k == N - 1), k


def test_the_first_and_last_frame_are_the_first_and_last_step_in_both_files(shown):
    frames = [picture(p) for p in shown.frames]
    assert all(not np.array_equal(a, b) for a, b in zip(frames, frames[1:], strict=False))
    for path, close in ((shown.gif, 6.0), (shown.apng, 0.0)):
        with Image.open(path) as im:
            assert im.n_frames == N and im.size == SIZE
            stands = []
            for k in range(N):
                im.seek(k)
                stands.append(im.info["duration"])
                apart = [np.abs(np.asarray(im.convert("RGB")).astype(int) - f).mean() for f in frames]
                assert int(np.argmin(apart)) == k and apart[k] <= close, (path, k)
        assert stands == [200] * (N - 1) + [render.LAST_FRAME_MS]


def test_nothing_moves_but_the_part(shown):
    """The legend and the axes are the same pixels in every frame."""
    frames = np.stack([picture(p) for p in shown.frames])
    assert np.ptp(frames[0, 100:, -58:]) > 200 and (frames[:, 100:, -58:] == frames[:1, 100:, -58:]).all() and (frames[:, -60:, :60] == frames[:1, -60:, :60]).all()


def test_one_range_and_one_factor_can_be_chosen(bar, tmp_path):
    info = play(bar, tmp_path / "a", value_range=(0.0, 2 * PEAK), deformation_scale=0, colormap="cividis", bands=None, gif=False, apng=False)
    assert info.value_range == (0.0, 2 * PEAK) and info.data_range == (0.0, PEAK) and info.deformation_scale is None and info.gif is info.apng is None
    assert (info.colormap, info.bands) == ("cividis", None)
    tiny = play(bar, tmp_path / "b", load=lambda k: (step_of(bar, k)[0], 1e-3 * step_of(bar, k)[1]), gif=False, apng=False)
    assert tiny.deformation_scale == 1000.0  # from the largest displacement of all steps, 0.08 mm


def test_a_step_without_values_is_grey_and_said(bar, tmp_path):
    def load(k):
        return (np.full(bar.n_nodes, np.nan) if k == 0 else step_of(bar, k)[0]), None

    info = play(bar, tmp_path / "a", load=load, gif=False, apng=False)
    assert info.frame_ranges[0] is None and info.data_range == (PEAK / 4, PEAK) and any("In 1 of 5 frames" in n for n in info.notes)
    r, g, b = picture(info.frames[0])[pixel(info, (0.25, 0.0, 0.05))]
    assert r == g == b and r < 130
    with pytest.raises(InputError) as e:
        play(bar, tmp_path / "b", load=lambda k: (np.full(bar.n_nodes, np.nan), None))
    assert e.value.code == "empty_field"


def test_frames_and_size_are_bounded(bar, tmp_path):
    for code, options in (("too_few_frames", {"n": 1}), ("too_many_frames", {"n": render.MAX_STEP_FRAMES + 1}), ("frame_too_large", {"size": (1601, 300)})):
        with pytest.raises(InputError) as e:
            play(bar, tmp_path / "no", **options)
        assert e.value.code == code
    assert not (tmp_path / "no").exists()


def test_the_callback_reports_and_stops(bar, tmp_path):
    seen = []
    play(bar, tmp_path / "a", n=3, size=(160, 120), on_frame=lambda k, n: seen.append((k, n)))
    done = [k for k, _ in seen]
    assert {n for _, n in seen} == {12} and done == sorted(done) and done[0] == 0 and done[-1] == 11

    def stop(k, n):
        if k == 5:
            raise KeyError("stop")

    with pytest.raises(KeyError):
        play(bar, tmp_path / "b", n=3, size=(160, 120), on_frame=stop)
    assert sorted(p.name for p in (tmp_path / "b").iterdir()) == ["frame_000.png", "frame_001.png"]


# ------------------------------------------------------------------------------------------------ the map of the safety factor
def test_the_safety_factor_map_changes_at_its_limits(bar, tmp_path):
    """0.4 at one end to 4.4 at the other: red below 1, orange to 1.5, grey above, whatever the largest value is."""
    values = 0.4 + 4.0 * bar.nodes[:, 0]
    info = render.render_field(bar, values, tmp_path / "s.png", title="t", field="safety_factor", colormap="safety_factor", view="front", size=(800, 600),
                               annotate_extremes=False)
    assert (info.value_range, info.bands, info.colormap) == (style.SAFETY_RANGE, 6, "safety_factor") and style.SAFETY_NOTE in info.notes
    img = picture(info.path)

    def colour(value: float) -> np.ndarray:
        x, y = render._project(info.camera, (0, 0, 800, 600), np.array([[(value - 0.4) / 4.0, 0.0, 0.05]]))[0]
        return img[int(round(600 - y)), int(round(x))]

    for value in (0.55, 0.95):
        r, g, b = colour(value)
        assert r > 2.5 * g and r > 2.5 * b, value
    for value in (1.05, 1.45):
        r, g, b = colour(value)
        assert r > g > 2 * b, value
    greys = [colour(v) for v in (1.55, 2.2, 2.8, 4.2)]
    assert all(np.ptp(c) < 12 for c in greys) and greys[0].sum() < greys[1].sum() < greys[2].sum() and np.abs(greys[2] - greys[3]).max() <= 1


def test_what_the_colours_refuse(bar, tmp_path):
    v = bar.nodes[:, 0]

    def refused(**options) -> InputError:
        with pytest.raises(InputError) as e:
            render.render_field(bar, v, tmp_path / "x.png", **{"title": "t", "unit": "m", **options})
        return e.value

    assert all(name in refused(colormap="jet").hint for name in style.COLORMAPS)
    assert refused(colormap="safety_factor").code == "colormap_needs_safety_factor"
    assert refused(colormap="safety_factor", field="safety_factor", value_range=(0, 5)).code == "bad_range"
    assert refused(bands=1).code == refused(bands=style.MAX_BANDS + 1).code == "bad_bands"
