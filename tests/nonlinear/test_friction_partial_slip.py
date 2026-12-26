"""Partial slip: two equal elastic bodies touch in a small circle, are pressed together and then pushed sideways (Cattaneo and Mindlin).

The rim of the circle slides and its middle sticks. With the contact radius ``a``, the largest pressure ``p0`` and the pushing force ``Q`` below
``mu P``, the stuck circle, the shear and the movement are

    c = a (1 - Q / (mu P))^(1/3)
    q(r) = mu p0 [sqrt(1 - r^2/a^2) - (c/a) sqrt(1 - r^2/c^2)]            the second term only for r < c
    shift = 3 mu P (2 - nu) / (8 G a) [1 - (1 - Q / (mu P))^(2/3)]

When the push goes back from ``Q*``, the change is the same solution with the limit doubled (Mindlin and Deresiewicz): slip starts again at the
rim and reaches ``c' = a (1 - (Q* - Q) / (2 mu P))^(1/3)``. ``P`` and ``Q`` are those of the run, so the size of the blocks does not enter.

The stuck radius while loading comes from a moment of what the shear lacks to its limit, ``sum w (mu p - q) r^2``, which uses all points. The
movement is the extra over a joint that sticks everywhere (coefficient 50), which takes out the give of the blocks. Half of the model is made.
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import contact_cases as cc
import contact_study_cases as csc
import event_cases as ec
import friction_study_cases as fsc
import numpy as np
import pytest
import tie_nl_cases as tc
from nonlinear_helpers import faces

from fea.core.mesh import Mesh
from fea.core.study import Displacement, Fixed, Frictionless, TransientOptions
from fea.core.testing import box_mesh

MU, NU, E = cc.MU, cc.NU, cc.E
RADIUS, ABOUT_A, SIZE = 0.05, 1.0e-3, 8.0e-3  # m: of the ball, about that of the contact, of the blocks
SHEAR = E / (2.0 * (1.0 + NU))
E_STAR = E / (2.0 * (1.0 - NU**2))
PRESS, PUSH = -2.35e-5, 6.0e-6  # m
#: Pressed at 0.4 s, pushed to the end at 0.7 s and back to the other side at 1 s.
PRESSED, PUSHED, BACK = 0.4, 0.7, 1.0

#: The gates of the design, for the large mesh. The small one, with elements 1.6 times as long at the contact, has twice the gates.
FULL = {"radius": 0.01, "shift": 0.05, "shift back": 0.06, "radius back": 0.03, "shear": 0.06, "shear back": 0.09, "symmetry": 0.01}


def spaced(inner: float, cells: int, outer: float, more: int) -> np.ndarray:
    """``cells`` equal steps to ``inner`` and ``more`` growing ones to ``outer``."""
    step, low, high = inner / cells, 1.0001, 6.0
    for _ in range(80):
        ratio = 0.5 * (low + high)
        low, high = (ratio, high) if step * ratio * (ratio**more - 1.0) / (ratio - 1.0) < outer - inner else (low, ratio)
    out = np.r_[np.linspace(0.0, inner, cells + 1), inner + np.cumsum(step * low ** np.arange(1, more + 1))]
    out[-1] = outer
    return out


def block(cells: int, more: int, layers: int, up: bool, body: int) -> Mesh:
    """Half a block (y > 0) with fine elements at the middle of its contact face; the upper one is round there, with ``RADIUS``."""
    y, z = spaced(1.25 * ABOUT_A, cells, SIZE, more), spaced(1.25 * ABOUT_A / cells, 1, SIZE, layers)
    x = np.r_[-y[:0:-1], y]
    mesh = box_mesh((1.0, 1.0, 1.0), (len(x) - 1, len(y) - 1, len(z) - 1), body=body)
    at = mesh.nodes
    new_x, new_y = (np.interp(at[:, k], np.linspace(0.0, 1.0, len(grid)), grid) for k, grid in ((0, x), (1, y)))
    new_z = np.interp(at[:, 2] if up else 1.0 - at[:, 2], np.linspace(0.0, 1.0, len(z)), z) * (1.0 if up else -1.0)
    if up:
        new_z = new_z + (new_x**2 + new_y**2) / (2.0 * RADIUS) * (1.0 - new_z / SIZE)
    return dataclasses.replace(mesh, nodes=np.stack([new_x, new_y, new_z], axis=1), meta={})


def model(cells: tuple[int, int], more: int, layers: int) -> Mesh:
    mesh = tc.merge_meshes([block(cells[0], more, layers, False, 1), tc.shift_faces(block(cells[1], more, layers, True, 2), 6)])
    mesh.validate()
    return mesh


def study(friction: float, step: float, end: float, device: str):
    amplitudes = [ec.amplitude("press", (0.0, 0.0), (PRESSED, 1.0), (BACK, 1.0)), ec.amplitude("push", (0.0, 0.0), (PRESSED, 0.0), (PUSHED, 1.0), (BACK, -1.0))]
    supports = [Fixed(faces=faces(5)), Frictionless(faces=faces(3, 9)), Displacement(faces=faces(12), uz=PRESS, amplitude="press"),
                Displacement(faces=faces(12), ux=PUSH, amplitude="push")]
    asked = csc.asking(cc.study(supports, [cc.rubbing(friction)], type="quasi_static", amplitudes=amplitudes, transient=TransientOptions(duration=end, output_interval=step),
                               nonlinear=cc.steps_of(step / end, large_deformation=False)), nl_contact_following="b")
    return asked.model_copy(update={"solver": asked.solver.model_copy(update={"device": device})})


def cap(r: np.ndarray, radius: float) -> np.ndarray:
    return np.sqrt(np.clip(1.0 - (r / radius) ** 2, 0.0, None)) if radius > 0.0 else np.zeros_like(r)


def looks(monkeypatch, mesh: Mesh, friction: float, step: float, end: float, device: str) -> list[SimpleNamespace]:
    """What the points of the contact carry at every moment after the pressing. Forces are of the whole bodies."""
    run = fsc.watched_run(monkeypatch, mesh, study(friction, step, end, device))
    assert run.error is None
    contacts, top, out = run.contacts, mesh.face_nodes(12), []
    place = np.einsum("na,nai->ni", contacts.shape, mesh.nodes[contacts.nodes])
    r, w = np.hypot(place[:, 0], place[:, 1]), contacts.weight
    for u, state in run.states:
        p, t = contacts.pressure(contacts.gap(u.ravel())), fsc.shear_on(contacts, state)
        pressing, pushing = 2.0 * float(w @ (p * contacts.normal[:, 2])), 2.0 * float(w @ t[:, 0])
        a = (3.0 * abs(pressing) * RADIUS / (4.0 * E_STAR)) ** (1.0 / 3.0)
        out.append(SimpleNamespace(p=p, t=t, r=r, w=w, P=abs(pressing), Q=pushing, a=a, p0=1.5 * abs(pressing) / (math.pi * a**2), sliding=state.sliding,
                                   moved=float(u.reshape(-1, 3)[top, 0].mean())))
    pressed = next(k for k, look in enumerate(out) if abs(look.moved) > 0.01 * PUSH / 10) - 1
    print(f"\n{mesh.n_dof} unknowns, {contacts.n_points} points, coefficient {friction}: {run.result.summary['increments']} increments, "
          f"{run.result.summary['iterations'] if 'iterations' in run.result.summary else ''} iterations")
    return out[pressed:]


def judge(monkeypatch, mesh: Mesh, step: float, device: str) -> dict[str, float]:
    """The largest distance from the closed form of everything that is judged."""
    # a joint that sticks depends little on the increments: a few are enough
    stuck = looks(monkeypatch, mesh, 50.0, 0.35, PUSHED, device)[-1]
    give = stuck.moved / stuck.Q  # m/N, when every point sticks
    seen = looks(monkeypatch, mesh, MU, step, BACK, device)
    turn = max(range(len(seen)), key=lambda k: seen[k].moved)
    most, worst = seen[turn], dict.fromkeys(FULL, 0.0)

    def note(name: str, value: float) -> None:
        worst[name] = max(worst[name], abs(value))

    for k, look in enumerate(seen[1:], 1):
        limit, a = MU * look.P, look.a
        full, line = 3.0 * limit * (2.0 - NU) / (8.0 * SHEAR * a), (2.0 - NU) / (4.0 * SHEAR * a)
        near = look.r < 1.2 * a
        if k <= turn:
            c = a * (1.0 - look.Q / limit) ** (1.0 / 3.0)
            wanted = cap(look.r, a) - c / a * cap(look.r, c)
            lack = look.w * (MU * look.p - look.t[:, 0])
            radius, name = math.sqrt(2.5 * (lack @ look.r**2) / lack.sum()), ""
            extra = full * (1.0 - (1.0 - look.Q / limit) ** (2.0 / 3.0)) - line * look.Q
            judged = look.Q > 0.5 * limit
        else:
            first, c = a * (1.0 - most.Q / limit) ** (1.0 / 3.0), a * (1.0 - (most.Q - look.Q) / (2.0 * limit)) ** (1.0 / 3.0)
            wanted = -cap(look.r, a) + 2.0 * c / a * cap(look.r, c) - first / a * cap(look.r, first)
            radius, name = math.sqrt(2.0 * look.w[(look.p > 0.0) & ~look.sliding].sum() / math.pi), " back"
            extra = full * (2.0 * (1.0 - (most.Q - look.Q) / (2.0 * limit)) ** (2.0 / 3.0) - (1.0 - most.Q / limit) ** (2.0 / 3.0) - 1.0) - line * look.Q
            judged = k == len(seen) - 1
        rms = math.sqrt(look.w[near] @ (look.t[near, 0] / (MU * look.p0) - wanted[near]) ** 2 / look.w[near].sum())
        shift = (look.moved - give * look.Q) / extra - 1.0
        print(f"{'back' if name else 'push'} Q/(mu P) {look.Q / limit:+.3f}: a {1e3 * a:.4f} mm, stuck radius {radius / a:.4f} ({c / a:.4f} by hand), "
              f"shear rms {rms:.4f}, extra shift {100 * shift:+.1f} %{'' if judged else ' (not judged)'}")
        note("radius" + name, (radius - c) / a if name else radius / c - 1.0)
        note("shear" + name, rms)
        if judged:
            note("shift" + name, shift)
    worst["symmetry"] = abs(seen[-1].Q / most.Q + 1.0)
    print({name: f"{value:.4f} of {FULL[name]}" for name, value in worst.items()})
    return worst


def test_partial_slip_on_a_small_mesh(monkeypatch):
    worst = judge(monkeypatch, model((5, 6), 2, 4), 0.1, "auto")
    assert all(worst[name] <= 2.0 * gate for name, gate in FULL.items())


@pytest.mark.slow
def test_partial_slip_and_reversal(monkeypatch):
    worst = judge(monkeypatch, model((8, 9), 4, 6), 0.1, "auto")
    assert all(worst[name] <= gate for name, gate in FULL.items())
