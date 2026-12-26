"""Friction with the elements and the solver on the card: the joined tangent, which is not symmetric, and the answers. Skipped without a card.

This compares two ways through one code; whether friction is right is tested in the other files of this name.
"""

from __future__ import annotations

import gc

import contact_cases as cc
import numpy as np
import pytest
from nonlinear_helpers import faces, traction_vector

from fea.core.study import Fixed
from fea.nonlinear.contact import ContactLink
from fea.nonlinear.driver import NewtonControls
from fea.nonlinear.linsolve import SessionSolve, gpu_usable

#: The tangent put together on the card against the one on the host, over the largest entry; the answers of the two runs.
JOIN_TOL, ANSWER_TOL = 1.0e-14, 1.0e-8
CARD = NewtonControls(residual_tolerance=1e-11, correction_tolerance=1e-10, linear_bypass=1e-30, element_device="gpu", threads=1)


@pytest.fixture
def card():
    """Skips without a card, and checks that the test gave back what it took."""
    ok, why = gpu_usable()
    if not ok:
        pytest.skip(why)
    import cupy as cp

    from fea.core.gpu import resolve_device

    with cp.cuda.Device(resolve_device(None)):
        before = cp.get_default_memory_pool().used_bytes()
        yield cp
        gc.collect()
        assert cp.get_default_memory_pool().used_bytes() <= before


@pytest.mark.gpu
@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
def test_the_joined_tangent_and_the_answers_are_those_of_the_host(card, model, monkeypatch):
    mesh, spec = cc.pushed_block(), cc.study([Fixed(faces=faces(5))], [cc.rubbing()])
    load = traction_vector(mesh, 12, (0.8 * cc.MU * cc.P, 0.0, -cc.P))
    host = cc.run(mesh, spec, model=model, f_ext=load, controls=cc.TIGHT)
    offs, skews, original = [], [], ContactLink.join

    def both(self, tangent, ev):
        joined = original(self, tangent, ev)
        if type(tangent).__module__.startswith("cupyx"):
            want, got = original(self, tangent.get(), ev), joined.get()
            assert np.array_equal(want.indptr, got.indptr) and np.array_equal(want.indices, got.indices)
            offs.append(float(np.abs(want.data - got.data).max() / np.abs(want.data).max()))
            skews.append(float(abs(want - want.T).max() / np.abs(want.data).max()))
        return joined

    monkeypatch.setattr(ContactLink, "join", both)
    with SessionSolve(backend="cudss") as solve:
        result = cc.run(mesh, spec, model=model, f_ext=load, controls=CARD, linear_solve=solve)
        assert set(solve.stats["by_backend"]) == {"cudss"}
    off = np.abs(result.u - host.u).max() / np.abs(host.u).max()
    slip = np.abs(result.state.contact_elastic - host.state.contact_elastic).max() / np.abs(host.state.contact_elastic).max()
    print(f"\n{len(offs)} joined tangents off by {max(offs):.1e}, asymmetry up to {max(skews):.1e}; answers off by {off:.1e}, elastic slip by {slip:.1e}")
    assert offs and max(offs) < JOIN_TOL and max(skews) > 1e-6
    assert off < ANSWER_TOL and slip < ANSWER_TOL
    assert result.reports[-1].n_sliding == host.reports[-1].n_sliding > 0
