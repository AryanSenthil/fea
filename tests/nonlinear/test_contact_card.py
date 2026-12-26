"""Contact with the elements and the solver on the card: the joined tangent, the answers, one analysis, the memory. Skipped without a card."""

from __future__ import annotations

import gc

import contact_cases as cc
import numpy as np
import pytest
import tie_nl_cases as tc
from nonlinear_helpers import faces, pressure_vector, traction_vector

from fea.core.study import Contact, Frictionless
from fea.nonlinear.contact import ContactLink
from fea.nonlinear.driver import NewtonControls
from fea.nonlinear.linsolve import SessionSolve, gpu_usable

#: The tangent put together on the card against the one on the host, over the largest entry; the answers of the two runs.
JOIN_TOL, ANSWER_TOL = 1.0e-14, 1.0e-8
CARD = NewtonControls(element_device="gpu", threads=1)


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


def on_card(mesh, spec, **more):
    """A run with the solver named: these systems are so small that the default solver would keep them on the host."""
    with SessionSolve(backend="cudss") as solve:
        result = cc.run(mesh, spec, controls=CARD, linear_solve=solve, **more)
        assert set(solve.stats["by_backend"]) == {"cudss"}
        return result


def plain_case():
    mesh = tc.two_blocks(gap=1e-5)
    return mesh, cc.guided(), pressure_vector(mesh, 12, cc.P)


def tied_case():
    mesh = cc.stack(0.0, 1e-5)
    spec = cc.study([Frictionless(faces=faces(1, 7, 13, 3, 9, 15, 5))], [cc.touching((12,), (17,)), Contact(kind="bonded", faces_a=faces(6), faces_b=faces(11))],
                    {body: cc.STEEL for body in (1, 2, 3)})
    spec = spec.model_copy(update={"solver": spec.solver.model_copy(update={"extra": {"nl_tie_method": "mortar"}})})
    return mesh, spec, pressure_vector(mesh, 18, cc.P)


@pytest.mark.parametrize("model", ["linear_elastic", "svk"])
@pytest.mark.parametrize("case", [plain_case, tied_case])
def test_the_joined_tangent_and_the_answers_are_those_of_the_host(card, case, model, monkeypatch):
    """Every joined tangent of the run on the card is made again on the host from the same parts. With a tie the driver reduces the
    tangent on the host (``reduction.HOST_TANGENT_NOTE``) and the contact joins it there: then only the answers can be compared."""
    mesh, spec, load = case()
    offs, original = [], ContactLink.join

    def both(self, tangent, ev):
        joined = original(self, tangent, ev)
        if type(tangent).__module__.startswith("cupyx"):
            want, got = original(self, tangent.get(), ev), joined.get()
            assert np.array_equal(want.indptr, got.indptr) and np.array_equal(want.indices, got.indices)
            offs.append(float(np.abs(want.data - got.data).max() / np.abs(want.data).max()))
        return joined

    host = cc.run(mesh, spec, model=model, f_ext=load)
    monkeypatch.setattr(ContactLink, "join", both)
    result = on_card(mesh, spec, model=model, f_ext=load)
    off = np.abs(result.u - host.u).max() / np.abs(host.u).max()
    print(f"\njoined tangents {len(offs)}, off by {max(offs, default=np.nan):.1e}; answers off by {off:.1e}")
    if case is tied_case:
        assert not offs and result.summary["tie"]["tangent"] == "host" and result.summary["element_device"].startswith("cuda")
    else:
        assert offs and max(offs) < JOIN_TOL
    assert off < ANSWER_TOL
    assert np.nanmax(np.abs(result.steps[-1].node_fields["contact_pressure"] - host.steps[-1].node_fields["contact_pressure"])) < ANSWER_TOL * cc.P
    assert [r.iterations for r in result.reports] == [r.iterations for r in host.reports]


@pytest.mark.gpu
@pytest.mark.parametrize("where", ["with the contact", "of the elements", "in the middle of the run"])
def test_a_card_without_room_for_the_tangent_hands_it_to_the_host(card, where, monkeypatch):
    """The tangent goes through the host, the answer is that of the host, and the run says how often it happened."""
    from fea.nonlinear.gpu_element import DeviceBlocks

    mesh, spec, load = plain_case()
    host, calls = cc.run(mesh, spec, f_ext=load), []
    owner, name = (DeviceBlocks, "matrix") if where == "of the elements" else (ContactLink, "_join_on_card")
    original = getattr(owner, name)

    def crowded(self, *args):
        calls.append(1)
        if where != "in the middle of the run" or len(calls) == 2:
            raise card.cuda.memory.OutOfMemoryError(1 << 30, 1 << 30)
        return original(self, *args)

    monkeypatch.setattr(owner, name, crowded)
    result = on_card(mesh, spec, f_ext=load)
    off = np.abs(result.u - host.u).max() / np.abs(host.u).max()
    print(f"\nno room for the tangent {where}: {result.summary['tangents_through_host']} of {len(calls)} through the host, answers off by {off:.1e}")
    assert off < ANSWER_TOL and [r.iterations for r in result.reports] == [r.iterations for r in host.reports]
    assert len(calls) >= 2 and result.summary["tangents_through_host"] == (1 if where == "in the middle of the run" else len(calls))
    assert "tangents_through_host" not in host.summary and result.summary["element_device"].startswith("cuda")


def test_the_matrix_is_analysed_once_while_points_open_and_close(card):
    """A block that stands on an edge comes down: the set changes, the pattern stays."""
    mesh, held = cc.tilted(-1e-2)
    result = on_card(mesh, cc.study([]), f_ext=traction_vector(mesh, 12, (0.0, 0.0, -5e7)), steps=cc.steps_of(0.25),
                    fixed_dofs=held, fixed_values=np.zeros(held.size))
    solves = result.summary["linear_solves"]
    print(f"\n{solves}")
    assert result.summary["contact"]["closing_evaluations"] > 0  # the set changed
    assert solves["solves"] >= 4 and solves["refactorizations"] == solves["solves"] - 1
