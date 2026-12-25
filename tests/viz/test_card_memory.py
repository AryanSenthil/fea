"""A picture on the card that also computes: edge smoothing gives way when little memory is left, and CUDA is never opened."""

import subprocess
import sys
from pathlib import Path

import numpy as np

from fea.core.testing import box_mesh
from fea.viz import card, render, style

SRC = Path(card.__file__).resolve().parents[2]


def test_fewer_samples_when_little_is_free():
    # 1000 x 1000 pixels: 20 MB + 40 MB + 8 MB per sample, and a picture may take half of what is free
    assert card.picture_bytes(1000, 1000, 8) == 124e6 and card.picture_bytes(1000, 1000, 0) == 60e6
    for free, samples in ((None, 8), (1e12, 8), (248e6, 8), (247e6, 4), (184e6, 4), (183e6, 2), (152e6, 2), (151e6, 0), (0, 0)):
        assert card.samples_that_fit(1000, 1000, 8, free) == samples, free


def test_a_picture_on_a_full_card_is_drawn_and_says_so(tmp_path, monkeypatch):
    mesh = box_mesh((1.0, 0.4, 0.1), (4, 2, 1))

    def draw(name, free):
        monkeypatch.setattr(card, "free_bytes", lambda: free)
        info = render.render_field(mesh, mesh.nodes[:, 0], tmp_path / name, title="t", unit="m", size=(640, 480))
        return info, (tmp_path / name).read_bytes()

    (plenty, smooth), (unknown, same), (full, rough) = draw("a.png", 10**12), draw("b.png", None), draw("c.png", 10**6)
    assert smooth == same and smooth != rough and style.MULTISAMPLES == 8
    assert plenty.notes == unknown.notes and [n for n in full.notes if n not in plenty.notes] == [
        "The graphics card is nearly full, so the edges in this picture are drawn less smoothly."]
    assert np.isclose(full.value_range, plenty.value_range).all()


def test_it_asks_without_opening_the_card_for_computing():
    code = (f"import sys; sys.path.insert(0, r'{SRC}'); from fea.viz import card; f = card.free_bytes(); assert f is None or f > 0; "
            "print([m for m in ('cupy', 'warp', 'numpy', 'vtkmodules') if m in sys.modules])")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
