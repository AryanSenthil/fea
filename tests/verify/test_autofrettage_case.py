"""The autofrettage case: its closed form checked numerically, its load history, and runs through the harness.

The case is built here by its module, not looked up in the catalogue, so these tests do not need it listed there;
the one test of its listing does.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytest.importorskip("build123d")

from scipy.integrate import quad, solve_ivp  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from fea.core.errors import InputError  # noqa: E402
from fea.verify import analytic  # noqa: E402
from fea.verify.cases import autofrettage_ring as ring  # noqa: E402

#: The problem data, typed again: bore and outer radius [m], yield stress and peak pressure [Pa], steel.
A, B, Y, P, E, NU = 0.1, 0.2, 240e6, 160e6, 210e9, 0.3
CASE = ring.case()
REF = ring.reference()
C = REF["plastic_radius"]
LAME = P * A**2 / (B**2 - A**2)  # Lame's constant of the elastic ring under the peak pressure


def mises(sr, st, sz=0.0):
    return np.sqrt(0.5 * ((sr - st) ** 2 + (st - sz) ** 2 + (sz - sr) ** 2))


# ------------------------------------------------------------------------------------ the closed form, worked out again
def ring_by_integration(a: float, b: float, sy: float, p: float, youngs: float) -> tuple[float, dict[str, float]]:
    """The plastic radius and the targets of the case without its closed form: the plastic zone is integrated.

    Only three things go in: equilibrium ``d sigma_r / dr = (sigma_t - sigma_r) / r``, the von Mises condition in plane
    stress (``sigma_t`` is its larger root for a given ``sigma_r``) and Lame's elastic ring with a free outside.
    """
    def elastic_constant(c: float) -> float:  # Lame's ring c..b that just yields at its inner edge r = c
        return sy / math.sqrt(1.0 + 3.0 * b**4 / c**4)

    def bore_pressure(c: float) -> float:
        def slope(r, s):
            return [(0.5 * (s[0] + math.sqrt(4.0 * sy**2 - 3.0 * s[0] ** 2)) - s[0]) / r]

        start = elastic_constant(c) * (1.0 - b**2 / c**2)
        return -float(solve_ivp(slope, (c, a), [start], method="DOP853", rtol=1e-13, atol=1e-3).y[0, -1])

    c = brentq(lambda x: bore_pressure(x) - p, a, b, xtol=1e-15, rtol=1e-15)
    ae, k = elastic_constant(c), p * a**2 / (b**2 - a**2)
    hoop_bore = 0.5 * (math.sqrt(4.0 * sy**2 - 3.0 * p**2) - p)  # the yield condition with sigma_r = -p
    return c, {
        "ur_outer_loaded": 2.0 * ae * b / youngs, "hoop_outer_loaded": 2.0 * ae,
        "hoop_plastic_radius_loaded": ae * (1.0 + b**2 / c**2), "hoop_bore_loaded": hoop_bore,
        "plastic_strain_elastic_zone": 0.0, "residual_hoop_bore": hoop_bore - k * (1.0 + b**2 / a**2),
        "residual_hoop_plastic_radius": (ae - k) * (1.0 + b**2 / c**2), "residual_hoop_outer": 2.0 * (ae - k),
        "residual_ur_outer": 2.0 * (ae - k) * b / youngs,
    }


def test_closed_form_agrees_with_an_integration_of_the_plastic_zone():
    c, again = ring_by_integration(A, B, Y, P, E)
    assert C == pytest.approx(c, rel=1e-10)
    assert A < C < B
    assert (C - A) / (B - A) == pytest.approx(0.397, abs=0.001)  # "the inner 40 % of the wall"
    assert {t.name: t.value for t in CASE.targets} == pytest.approx(again, rel=1e-8, abs=1e-12)


def test_reference_is_in_equilibrium_in_both_zones():
    sr, st = REF["radial_stress"], REF["hoop_stress"]
    for lo, hi in ((A, C), (C, B)):
        r = np.linspace(lo, hi, 43)[1:-1]
        step = 1e-6 * r
        slope = (sr(r + step) - sr(r - step)) / (2.0 * step)
        np.testing.assert_allclose(slope, (st(r) - sr(r)) / r, rtol=1e-6)


def test_reference_meets_the_pressure_at_the_bore_and_nothing_at_the_outside():
    sr = REF["radial_stress"]
    assert float(sr(A)) == pytest.approx(-P, rel=1e-12)
    assert float(sr(B)) == pytest.approx(0.0, abs=1e-9 * Y)
    assert REF["yield_onset_pressure"] == pytest.approx(Y * (B**2 - A**2) / math.sqrt(A**4 + 3.0 * B**4), rel=1e-12)
    assert REF["yield_onset_pressure"] < P < REF["limit_pressure"]


def test_reference_is_continuous_at_the_plastic_radius():
    for field in ("radial_stress", "hoop_stress", "residual_radial", "residual_hoop"):
        f = REF[field]
        assert float(f(C * (1 - 1e-12))) == pytest.approx(float(f(C * (1 + 1e-12))), rel=1e-9), field


def test_reference_is_at_yield_in_the_plastic_zone_and_below_it_outside():
    sr, st = REF["radial_stress"], REF["hoop_stress"]
    inside, outside = np.linspace(A, C, 41), np.linspace(C, B, 41)[1:]
    np.testing.assert_allclose(mises(sr(inside), st(inside)), Y, rtol=1e-10)
    assert np.all(mises(sr(outside), st(outside)) < Y)
    assert np.all(np.diff(mises(sr(outside), st(outside))) < 0)  # and falling all the way to the outside


def test_hoop_force_across_the_wall_balances_the_pressure():
    """Cut the ring along a diameter: the hoop stress over the wall carries p a under load and nothing after unloading."""
    for field, force in (("hoop_stress", P * A), ("residual_hoop", 0.0)):
        f = REF[field]
        total = sum(quad(lambda r, f=f: float(f(r)), lo, hi, epsabs=1e-3, epsrel=1e-12)[0] for lo, hi in ((A, C), (C, B)))
        assert total == pytest.approx(force, abs=1e-9 * P * A), field


def test_unloading_is_elastic_and_leaves_the_bore_in_compression():
    r = np.linspace(A, B, 201)
    lame_r, lame_t = LAME * (1.0 - B**2 / r**2), LAME * (1.0 + B**2 / r**2)
    res_r, res_t = REF["residual_radial"](r), REF["residual_hoop"](r)
    np.testing.assert_allclose(res_r, REF["radial_stress"](r) - lame_r, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(res_t, REF["hoop_stress"](r) - lame_t, rtol=1e-12, atol=1e-6)
    assert res_r[0] == pytest.approx(0.0, abs=1e-9 * Y)
    assert res_r[-1] == pytest.approx(0.0, abs=1e-9 * Y)
    # no yield on the way back: the state after unloading lies inside the yield surface at every radius
    left = mises(res_r, res_t)
    assert left.max() == pytest.approx(left[0]) == pytest.approx(-res_t[0])
    assert left.max() < 0.65 * Y
    assert REF["reverse_yield"] == 0.0
    assert res_t[0] < 0.0 < float(REF["residual_hoop"](C))
    # the highest tension that stays is at the plastic radius: the hoop stress rises up to it and falls beyond it
    assert np.all(np.diff(REF["residual_hoop"](np.linspace(A, C, 81))) > 0)
    assert np.all(np.diff(REF["residual_hoop"](np.linspace(C, B, 81))) < 0)


def test_growth_of_the_outside_follows_from_its_hoop_stress():
    """The outside is free and elastic, so its hoop strain u / b is the hoop stress over E, under load and after."""
    assert REF["outer_displacement"] == pytest.approx(B * float(REF["hoop_stress"](B)) / E, rel=1e-12)
    spring_back = 2.0 * LAME * B / E  # Lame's growth of the outside under the peak pressure
    assert ring.residual_outer_displacement() == pytest.approx(REF["outer_displacement"] - spring_back, rel=1e-12)
    # the step from the hoop stress to the displacement is this module's, and the record of that one target says so
    notes = {t.name: t.citation.note for t in CASE.targets}
    assert "residual_outer_displacement" in notes["residual_ur_outer"]
    assert all("residual_outer_displacement" not in note for name, note in notes.items() if name != "residual_ur_outer")


def test_the_plane_strain_form_breaks_the_yield_condition_of_this_material():
    """Why the case has free ends: with held ends the textbook form is over yield next to its own plastic radius."""
    held = analytic.elastic_plastic_cylinder(A, B, Y, pressure=P, criterion="mises", youngs_modulus=E, poisson_ratio=NU,
                                             ends="plane_strain")
    c = held["plastic_radius"]
    sr, st = float(held["radial_stress"](c * (1 + 1e-12))), float(held["hoop_stress"](c * (1 + 1e-12)))
    over = float(mises(sr, st, NU * (sr + st))) / Y  # plane strain: the elastic zone carries nu (sigma_r + sigma_t) along z
    assert over == pytest.approx(math.sqrt(1.0 + (1.0 - 2.0 * NU) ** 2 * c**4 / (3.0 * B**4)), rel=1e-9)
    assert 1.005 < over < 1.008
    assert float(mises(REF["radial_stress"](C), REF["hoop_stress"](C))) == pytest.approx(Y, rel=1e-10)  # free ends: on it


# ------------------------------------------------------------------------------------ the part
def test_points_of_the_part_are_where_the_targets_read():
    points = CASE.expected_geometry().points
    assert points["bore"] == (100.0, 0.0, 5.0) and points["outer"] == (200.0, 0.0, 5.0)
    assert points["plastic_radius"] == pytest.approx((C * 1e3, 0.0, 5.0))
    # the reading that must show no plastic strain: half a coarse element beyond the plastic radius, inside the wall
    assert points["elastic"] == pytest.approx((C * 1e3 + 10.0, 0.0, 5.0)) and points["elastic"][0] < 200.0
    assert CASE.mesh.sizes[0] / 2 == ring.ELASTIC_PROBE == 0.010
    (guard,) = [t for t in CASE.targets if t.name == "plastic_strain_elastic_zone"]
    assert guard.extraction.point == pytest.approx((C + 0.010, 0.0, 0.005))
    # its own text says what it is: a guard against yield far beyond the plastic radius, not a check of that radius
    assert "A guard against yield far beyond that radius, not a check" in guard.quantity
    # and the two displacement targets say that they read one point
    assert all("read at one point" in t.quantity for t in CASE.targets if t.extraction.field == "displacement")


def test_plastic_radius_and_growth_follow_the_pressure_as_the_case_says():
    """The closed-form figures in the texts on the reading beyond the plastic radius.

    With 1 % more pressure the outside grows 2.3 % more. With 5 % more the plastic radius lies 9.6 mm further out,
    0.4 mm short of that reading, and the outside grows 13 % more; with 6 % more it lies 1.8 mm beyond the reading.
    """
    def ring_at(share: float):
        return analytic.elastic_plastic_cylinder(A, B, Y, pressure=P * share, criterion="mises", youngs_modulus=E,
                                                 poisson_ratio=NU, ends="plane_stress")

    assert ring_at(1.01)["outer_displacement"] / REF["outer_displacement"] - 1.0 == pytest.approx(0.0232, abs=0.0001)
    more = ring_at(1.05)
    assert more["plastic_radius"] - C == pytest.approx(9.56e-3, abs=0.01e-3)
    assert C + ring.ELASTIC_PROBE - more["plastic_radius"] == pytest.approx(0.44e-3, abs=0.01e-3)
    assert more["outer_displacement"] / REF["outer_displacement"] - 1.0 == pytest.approx(0.129, abs=0.001)
    assert ring_at(1.06)["plastic_radius"] - (C + ring.ELASTIC_PROBE) == pytest.approx(1.79e-3, abs=0.01e-3)
    assert C - ring_at(0.95)["plastic_radius"] == pytest.approx(7.81e-3, abs=0.01e-3)
    assert ring_at(0.95)["outer_displacement"] / REF["outer_displacement"] - 1.0 == pytest.approx(-0.102, abs=0.001)
    # The pressures at which the test of the nodes first fails and last passes (measured in steps of 1 %, see its text),
    # coarse, medium and fine mesh: how far the closed form then puts the plastic radius, in elements of each mesh
    def moved(shares: tuple[float, float, float]) -> list[float]:
        return [(ring_at(share)["plastic_radius"] - C) / size for share, size in zip(shares, CASE.mesh.sizes, strict=True)]

    assert moved((1.03, 1.03, 1.02)) == pytest.approx([0.27, 0.41, 0.53], abs=0.005)  # too much pressure: it fails
    assert moved((0.90, 0.94, 0.97)) == pytest.approx([-0.72, -0.69, -0.73], abs=0.005)  # too little: it fails
    assert moved((0.91, 0.95, 0.98)) == pytest.approx([-0.66, -0.59, -0.49], abs=0.005)  # too little: it still passes
    assert [1e3 * (C - ring_at(share)["plastic_radius"]) for share in (0.91, 0.95, 0.98)] == pytest.approx([13.2, 7.8, 3.3], abs=0.05)
    assert [1e3 * (ring_at(share)["plastic_radius"] - C) for share in (1.03, 1.02)] == pytest.approx([5.5, 3.6], abs=0.05)


def test_no_trap_or_note_is_cut_where_a_reader_lists_the_case():
    """A listing of the case cuts each trap at 240 characters, the report at 300: nothing of this case is longer."""
    from fea.commands.verify import TEXT_LIMIT
    from fea.verify.harness_report import CELL_LIMIT

    assert TEXT_LIMIT == 240 <= CELL_LIMIT
    for text in [*CASE.traps, *CASE.notes]:
        assert len(" ".join(text.split())) <= TEXT_LIMIT, text
    # the one reading that passes with a warning is told first, in the words of the harness (outside the warn band)
    (warning,) = [t for t in CASE.traps if "warning" in t]
    assert warning.startswith("On the medium mesh residual_hoop_plastic_radius passes with a warning: 5.6 % low, outside the "
                              "5 % warn band, inside the 10 % fail band.")
    (stays,) = [t for t in CASE.targets if t.name == "residual_hoop_plastic_radius"]
    assert {tol.kind: tol.relative for tol in stays.tolerances} == {"warn": 0.05, "fail": 0.10}
    # one trap names the test that holds the plastic radius, and the test is here
    assert any(test_plastic_zone_ends_at_the_plastic_radius.__name__ in t and "tests/verify/test_autofrettage_case.py" in t
               for t in CASE.traps)


def test_listing_of_the_case_keeps_its_text_copy(tmp_path):
    """``verify.list`` for this case stays under the size above which a client that reads text gets no copy of the answer.

    The MCP interface counts an answer as compact JSON and leaves its text copy out above 20,000 characters. The answer
    for one case is that case's own part (its targets and its traps; no notes) and the list of all cases, which grows by
    about 244 characters with every case added to the catalogue. This case has the largest own part of the catalogue
    (the next is 7,282 characters), and that part is what the test holds. Measured: 9,779 characters of its own, of
    which 1,566 in 8 traps, and 18,801 in all with the 37 cases of this catalogue: 1,199 characters of room, four more
    cases and nearly a fifth. Before its traps were shortened it was 10,725 (2,500 in 12 traps) and 19,747, with room
    for one case.
    """
    from fea.core.workspace import Workspace
    from fea.engine.registry import LocalContext, call, load_commands
    from fea.interfaces.mcp import TEXT_JSON_MAX_CHARS

    def size(value) -> int:  # as fea.interfaces.mcp counts it
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))

    load_commands()
    answer = call("verify.list", {"case": CASE.id}, LocalContext(Workspace(tmp_path / "ws").ensure())).model_dump(mode="json")
    assert answer["case_caveats"] == list(CASE.traps) and answer["notes"] == []  # every trap whole, and no note of the case
    assert len(answer["case_targets"]) == len(CASE.targets) and CASE.id in {c["id"] for c in answer["cases"]}
    own = size(answer) - size(answer["cases"])
    # measured 9,779: the limit is that and 21 more, which leaves 10,200 of the interface's 20,000 to the list of all cases
    assert own <= 9_800, "the case's own part of its listing has grown: shorten a trap, or move what it says to a note"
    assert sum(len(trap) for trap in CASE.traps) <= 1_580  # measured 1,566 in 8 traps (2,500 in 12 before)
    assert TEXT_JSON_MAX_CHARS == 20_000
    # measured 18,801. This line fails once the catalogue has five more cases: the list of all cases is then what to cut
    assert size(answer) <= TEXT_JSON_MAX_CHARS, "the list of all cases has grown until this case's listing has no text copy"


def test_points_of_another_ring_follow_its_radii():
    """A ring with a bore of 90 mm: every point is that ring's, with the plastic radius of that ring at this pressure."""
    facts = CASE.expected_geometry(inner_radius=90.0)
    c = 1e3 * analytic.elastic_plastic_cylinder(0.09, B, Y, pressure=P, criterion="mises", youngs_modulus=E, poisson_ratio=NU,
                                                ends="plane_stress")["plastic_radius"]
    assert 90.0 < c < C * 1e3 - 20.0  # the thicker wall yields less far: 115.8 mm against 139.7 mm
    expected = {"bore": (90.0, 0.0, 5.0), "plastic_radius": (c, 0.0, 5.0), "elastic": (c + 10.0, 0.0, 5.0),
                "outer": (200.0, 0.0, 5.0)}
    assert set(facts.points) == set(expected)
    for name, point in expected.items():
        assert facts.points[name] == pytest.approx(point), name
    assert facts.volume == pytest.approx(math.pi / 4 * (200.0**2 - 90.0**2) * 10.0)
    # a ring that cannot carry the peak pressure has no plastic radius to point at, and says so
    with pytest.raises(InputError, match="limit pressure"):
        CASE.expected_geometry(inner_radius=120.0)


def test_ring_that_cannot_carry_the_pressure_is_refused_before_its_part_is_written(tmp_path):
    """The part and its facts are refused alike: a part written without a word would have no facts to be checked against."""
    with pytest.raises(InputError, match="limit pressure"):
        CASE.build_geometry(tmp_path, inner_radius=120.0)
    assert not list(tmp_path.iterdir())
    assert CASE.build_geometry(tmp_path, inner_radius=90.0).name == "autofrettage_ring.step"  # a ring the case takes is written


@pytest.mark.parametrize(("radii", "plastic_radius"), [({"outer_radius": 183.0}, 175.02), ({"inner_radius": 109.45}, 198.93),
                                                       ({"outer_radius": 182.75}, 180.44), ({"inner_radius": 109.25}, 190.30)])
def test_ring_yielded_almost_through_is_refused(radii, plastic_radius, tmp_path):
    """A ring with no elastic wall left for the reading beyond the plastic radius: its facts and its part are refused.

    Every ring refused here is within half a percent of its limit pressure. The converse does not hold: the refusal
    starts 0.41 % below the limit pressure when the outer radius is made smaller (at 183.16 mm) and 0.34 % below it
    when the bore is made larger (at 109.24 mm), and the ring of 183.2 mm that the next test takes is at 0.9956 of its
    limit. Without the refusal the point would be returned outside the part: 2.0 mm and 8.9 mm outside for the first
    two rings.
    """
    full = {"inner_radius": 100.0, "outer_radius": 200.0} | radii
    ref = analytic.elastic_plastic_cylinder(full["inner_radius"] * 1e-3, full["outer_radius"] * 1e-3, Y, pressure=P, criterion="mises",
                                            youngs_modulus=E, poisson_ratio=NU, ends="plane_stress")
    assert 0.995 * ref["limit_pressure"] < P <= ref["limit_pressure"]
    assert ref["plastic_radius"] * 1e3 == pytest.approx(plastic_radius, abs=0.01)
    assert ref["plastic_radius"] * 1e3 + 10.0 >= full["outer_radius"]
    with pytest.raises(InputError, match="would lie outside the ring") as refusal:
        CASE.expected_geometry(**radii)
    assert f"({ref['plastic_radius'] * 1e3:.2f} mm)" in str(refusal.value) and refusal.value.code == "bad_value"
    # the part of such a ring is refused in the same words, before anything is written
    with pytest.raises(InputError, match="would lie outside the ring") as unbuilt:
        CASE.build_geometry(tmp_path, **radii)
    assert str(unbuilt.value) == str(refusal.value) and not list(tmp_path.iterdir())


def test_where_the_refusal_for_want_of_elastic_wall_starts():
    """The figures in the text of the test above: the largest outer radius and the smallest bore refused, found by halving."""
    def taken(**radii) -> bool:
        try:
            CASE.expected_geometry(**radii)
        except InputError as refusal:
            assert "would lie outside the ring" in str(refusal)
            return False
        return True

    def share_of_limit(inner: float, outer: float) -> float:
        return P / analytic.elastic_plastic_cylinder(inner * 1e-3, outer * 1e-3, Y, pressure=P, criterion="mises", youngs_modulus=E,
                                                     poisson_ratio=NU, ends="plane_stress")["limit_pressure"]

    def edge(name: str, refused: float, accepted: float) -> float:
        assert not taken(**{name: refused}) and taken(**{name: accepted})
        for _ in range(40):
            middle = 0.5 * (refused + accepted)
            refused, accepted = (refused, middle) if taken(**{name: middle}) else (middle, accepted)
        return accepted

    outer, inner = edge("outer_radius", 183.0, 183.5), edge("inner_radius", 109.4, 109.0)
    assert (outer, inner) == pytest.approx((183.1595, 109.2370), abs=0.0002)
    assert 1.0 - share_of_limit(100.0, outer) == pytest.approx(0.0041, abs=0.0001)  # 0.405 %
    assert 1.0 - share_of_limit(inner, 200.0) == pytest.approx(0.0034, abs=0.0001)  # 0.339 %
    assert share_of_limit(100.0, 183.2) == pytest.approx(0.9956, abs=0.0001) and taken(outer_radius=183.2)


def test_ring_with_room_for_the_reading_is_not_refused():
    """A ring 0.05 mm thicker than the thickest one refused (outer radius 183.15 mm): the reading lies 0.45 mm inside it."""
    with pytest.raises(InputError, match="would lie outside the ring"):
        CASE.expected_geometry(outer_radius=183.15)
    points = CASE.expected_geometry(outer_radius=183.2).points
    assert points["plastic_radius"][0] + 10.0 == pytest.approx(points["elastic"][0])
    assert 183.2 - points["elastic"][0] == pytest.approx(0.45, abs=0.01)


# ------------------------------------------------------------------------------------ the study
def test_load_history_is_the_smooth_step_in_straight_pieces():
    (history,) = CASE.study.amplitudes
    t, share = np.array(history.points).T
    assert np.all(np.diff(t) > 0) and t[0] == 0.0 and t[-1] == CASE.study.transient.duration == ring.DURATION
    n = ring.RAMP_PIECES
    assert n == 64 and len(t) == 2 * (n + 1) + 1
    s = np.arange(n + 1) / n
    cubic = 3 * s**2 - 2 * s**3
    # the rise meets the cubic at the end of every piece, the fall is its mirror image, and the two holds are flat
    np.testing.assert_allclose(t[: n + 1], s * ring.RAMP, rtol=0, atol=1e-15)
    np.testing.assert_allclose(share[: n + 1], cubic, rtol=0, atol=1e-15)
    np.testing.assert_allclose(t[n + 1 : 2 * n + 2], ring.RAMP + ring.HOLD + s * ring.RAMP, rtol=0, atol=1e-15)
    np.testing.assert_allclose(share[n + 1 : 2 * n + 2], 1.0 - cubic, rtol=0, atol=1e-15)
    assert share[n] == share[n + 1] == 1.0 and share[2 * n + 1] == share[-1] == 0.0
    # between its points a history is straight, so the rate of loading changes in steps; in units of 1 / RAMP it
    # starts and ends at 0.046, is 1.5 at most, and changes by at most 0.091 from one piece to the next
    rate = np.diff(cubic) * n
    assert rate[0] == pytest.approx(rate[-1]) == pytest.approx(0.0464, abs=1e-4)
    assert rate.max() == pytest.approx(1.4995, abs=1e-4)
    assert np.abs(np.diff(rate)).max() == pytest.approx(0.0908, abs=1e-4)
    coarse = np.diff(np.array(ring.load_history(pieces=16).points)[:17, 1]) * 16  # the 16 pieces the case text compares with
    assert coarse[0] == pytest.approx(0.1797, abs=1e-4) and np.abs(np.diff(coarse)).max() == pytest.approx(0.3281, abs=1e-4)
    (load,) = CASE.study.loads
    assert load.amplitude == history.name == ring.HISTORY and load.magnitude == P


def test_targets_are_read_at_stored_times():
    step = CASE.study.transient.output_interval
    loaded = ring.RAMP + ring.HOLD
    assert step == pytest.approx(ring.HOLD / 2)
    assert loaded / step == pytest.approx(round(loaded / step), abs=1e-9)
    assert CASE.study.transient.duration / step == pytest.approx(ring.OUTPUTS, abs=1e-9)
    when = {t.name: t.extraction.at for t in CASE.targets}
    assert {name for name, at in when.items() if at == "last"} == {n for n in when if n.startswith("residual_")}
    assert {at for name, at in when.items() if not name.startswith("residual_")} == {loaded}


def test_study_is_the_event_the_closed_form_is_for():
    study = CASE.study
    assert study.type.value == "quasi_static" and study.transient.scheme == "explicit"
    assert study.nonlinear.large_deformation and study.nonlinear.plasticity and study.nonlinear.pressure == "dead"
    assert sorted(name for s in study.supports for name in s.faces.names) == ["end_z0", "sym_x", "sym_y"]  # end_z1 is free
    (assigned,) = study.materials
    assert (assigned.material.youngs_modulus, assigned.material.poisson_ratio, assigned.material.yield_strength) == (E, NU, Y)
    assert assigned.material.plastic_curve is None  # no hardening
    assert ring.PARAMS == {"inner_radius": A * 1e3, "outer_radius": B * 1e3, "height": 10.0}
    # the event: ramps of 16 ms and holds of 1 ms, in steps of 0.2 microseconds
    assert (ring.RAMP, ring.HOLD) == (16e-3, 1e-3) and study.transient.duration == pytest.approx(34e-3)
    assert study.solver.extra == {"explicit_quasi_static_steps": 170_000}
    assert study.transient.duration / study.solver.extra["explicit_quasi_static_steps"] == pytest.approx(ring.TIME_STEP) == 2.0e-7


def test_case_passes_the_check_before_a_run(tmp_path):
    """The check every study of the app gets before it runs, on the imported part: nothing may block the case."""
    from fea.core.study import resolve_study
    from fea.core.workspace import Workspace
    from fea.geometry.select import resolver_for
    from fea.geometry.store import import_step
    from fea.studies.preflight import blocking, check_study

    model = import_step(CASE.build_geometry(tmp_path / "step"), Workspace(tmp_path / "ws").ensure(), name=CASE.id)
    faces, bodies = resolver_for(model)
    found = check_study(resolve_study(CASE.study_for("coarse"), faces, bodies), geometry=model)
    assert found
    assert not [(c.name, c.message) for c in blocking(found)]


# ------------------------------------------------------------------------------------ runs through the harness
LOADED = ring.RAMP + ring.HOLD
LEVELS = ("coarse", "medium", "fine")
_KEPT: dict[tuple[str, str, int, float], tuple] = {}


def _slower(case, times: int):
    """The case with every time of its event ``times`` as long, at the same time step, read after unloading only.

    The harness takes the targets of a listed case from verify/targets.yaml, with the times written there. A reading
    under load would then be taken at the case's own time, in the middle of the longer ramp, so the copy keeps only
    the targets that read the last result; a test that needs the state under load reads it from the result.
    """
    study = case.study
    (history,) = study.amplitudes
    transient = study.transient
    study = study.model_copy(update={
        "amplitudes": [history.model_copy(update={"points": [(t * times, share) for t, share in history.points]})],
        "transient": transient.model_copy(update={"duration": transient.duration * times,
                                                  "output_interval": transient.output_interval * times}),
        "solver": study.solver.model_copy(update={"extra": {"explicit_quasi_static_steps": ring.STEPS * times}})})
    return case.model_copy(update={"study": study, "targets": [t for t in case.targets if t.extraction.at == "last"]})


def _run(level: str, tmp_path_factory, pressure: str = "dead", times: int = 1, overload: float = 1.0):
    """The case on the explicit engine: (report, mesh, result), kept per mesh level, kind of pressure and length of the event.

    ``overload`` multiplies the peak pressure in the study only: the targets keep the closed form of the case's own.
    """
    from fea.verify import harness

    key = (level, pressure, times, overload)
    if key not in _KEPT:
        seen = {}

        def runner(mesh, study, materials, **options):
            seen["mesh"] = mesh
            seen["result"] = harness.DEFAULT_RUNNERS["inhouse"](mesh, study, materials, **options)
            return seen["result"]

        case = CASE if times == 1 else _slower(CASE, times)
        (load,) = case.study.loads
        study = case.study.model_copy(update={"nonlinear": case.study.nonlinear.model_copy(update={"pressure": pressure}),
                                              "loads": [load.model_copy(update={"magnitude": P * overload})]})
        report = harness.run_case(case.model_copy(update={"study": study}),
                                  workdir=tmp_path_factory.mktemp(f"{level}_{pressure}_{times}_{overload:g}"), backends=("inhouse",),
                                  levels=(level,), integration=("standard",), runners={"inhouse": runner})
        assert [m.status for m in report.meshes] == ["meshed"], report.meshes[0].reason
        assert [r.status for r in report.runs] == ["ran"], report.runs[0].reason
        _KEPT[key] = (report, seen["mesh"], seen["result"])
    return _KEPT[key]


def _step(result, time: float):
    """The stored step at a time of the event."""
    (step,) = [s for s in result.steps if abs(float(s.value) - time) < 1e-9]
    return step


def _around(mesh, step, radius: float) -> np.ndarray:
    """Radial displacement of every node on the cylinder of a radius (the bore or the outside)."""
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    r = np.hypot(x, y)
    on = np.abs(r - radius) < 1e-6
    u = np.asarray(step.node_fields["displacement"])
    return (u[on, 0] * x[on] + u[on, 1] * y[on]) / r[on]


def _radial(mesh, step, radius: float) -> float:
    """Mean radial displacement of the nodes on the cylinder of a radius."""
    return float(_around(mesh, step, radius).mean())


#: Limits per mesh level on the explicit engine, each one near what was measured on that mesh. Everything measured
#: here is for the engine's default arithmetic, solver.precision "mixed" (single precision), which is what the case runs.
#: Share of the ring's mass that is added to hold the time step: measured 0.141, 0.545 and 8.389 %. The limit is 1.56
#: times that on the coarse and the medium mesh; the fine mesh keeps the 9 % it had, 1.07 times its share.
MASS_ADDED_LIMIT = {"coarse": 0.0022, "medium": 0.0085, "fine": 0.09}
#: Kinetic energy as a share of the internal energy: measured 6.23e-5, 6.25e-5 and 6.76e-5; one and a half times each.
#: Ramps a fifth shorter (12.8 ms) trip each of the three: 9.85e-5, 9.88e-5 and 1.064e-4 measured.
KINETIC_SHARE_LIMIT = {"coarse": 9.4e-5, "medium": 9.4e-5, "fine": 1.0e-4}
#: Growth of the outside around the ring in % above the closed form, measured on the explicit engine in its default
#: arithmetic ("mixed"). In double precision the outside grows about 0.03 % of the closed form less: the means are then
#: 0.132, 0.138 and 0.128 under load and 0.093, 0.112 and 0.056 after unloading (measured), so the test that holds
#: these figures to 0.02 % would fail on all three meshes; the nine targets pass in both. The figures are the mean over
#: its nodes, the least and the largest, at the end of the hold at the peak and after unloading.
AROUND = {"coarse": {"loaded": (0.164, 0.126, 0.195), "last": (0.122, -0.073, 0.318)},
          "medium": {"loaded": (0.170, 0.148, 0.191), "last": (0.142, 0.042, 0.224)},
          "fine": {"loaded": (0.160, 0.152, 0.171), "last": (0.087, 0.051, 0.119)}}


@pytest.mark.gpu
@pytest.mark.parametrize("level", LEVELS)
def test_case_meets_its_targets_on_the_explicit_engine(level, tmp_path_factory):
    report, _, result = _run(level, tmp_path_factory)
    assert not report.runs[0].failed_checks
    bad = {r.target: (r.value, r.reference, r.fail_band, r.reason) for r in report.results if r.verdict != "pass"}
    assert not bad
    assert len(report.results) == len(CASE.targets) == 9
    # One reading passes with a warning, on the medium mesh only: the hoop stress that stays at the plastic radius is
    # 5.6 % low there, outside its 5 % warn band and inside its 10 % fail band. Coarse and fine: 1.0 % and 3.6 % low
    assert {r.target for r in report.results if r.warn} == ({"residual_hoop_plastic_radius"} if level == "medium" else set())
    # half a coarse element beyond the plastic radius no node has yielded: the reading is 0 to the last digit on all three
    assert {r.target: r.value for r in report.results}["plastic_strain_elastic_zone"] == 0.0
    summary = result.summary
    assert summary["pressure"] == "dead"
    # the time step is the one asked for, and holding it adds little mass: each mesh has its own limit, near its own share
    assert ring.STEPS <= summary["time_steps"] < 1.01 * ring.STEPS
    assert summary["mass_added"] < MASS_ADDED_LIMIT[level] * summary["mass"]
    # The share of kinetic energy says how fast the event is; it goes with 1 / ramp^2. Whether that is slow enough for
    # a target is another question, which the test with doubled ramps answers
    assert summary["kinetic_energy_share"] < KINETIC_SHARE_LIMIT[level]
    assert summary["energy_balance_error"] < 0.001  # measured: 0.038 % on all three
    assert [round(float(s.value) / CASE.study.transient.output_interval) for s in result.steps] == list(range(ring.OUTPUTS + 1))
    # the nodes carry no more than the material can (240.02 MPa measured), and what stays is highest at the bore, where
    # the closed form leaves 150.7 MPa of hoop stress alone (measured: 149.5, 150.1 and 150.5 MPa)
    assert summary["max_von_mises_over_time"] == pytest.approx(Y, rel=1e-3)
    assert summary["yield_limit"]["peak_stress_source"] == "integration_points"
    assert summary["max_von_mises"] == pytest.approx(-float(REF["residual_hoop"](A)), rel=0.02)


@pytest.mark.gpu
@pytest.mark.parametrize("level", LEVELS)
def test_plastic_zone_ends_at_the_plastic_radius(level, tmp_path_factory):
    """The largest radius with plastic strain at the peak pressure lies within half an element of the plastic radius.

    Nodal values carry plastic strain a little beyond that radius (3.7, 2.1 and 1.0 mm on the three meshes: 0.19, 0.16
    and 0.14 of an element), so this holds the plastic radius better outward than inward. Measured with the pressure of
    the study changed in steps of 1 %, on the coarse, medium and fine mesh: the test first fails with 3, 3 and 2 % too
    much pressure, where the closed form puts the radius 0.27, 0.41 and 0.53 of an element further out, and with 10, 6
    and 3 % too little, the radius 0.72, 0.69 and 0.73 of an element further in. It still passes with 9, 5 and 2 % too
    little (0.66, 0.59 and 0.49 of an element further in): what shows too small a zone there is the growth of the
    outside, 17, 10 and 4 % less. The slow test of the reading beyond the plastic radius runs four of these cases on
    the medium mesh.
    """
    _, mesh, result = _run(level, tmp_path_factory)
    plastic = np.asarray(_step(result, LOADED).node_fields["plastic_strain"])
    r = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
    yielded = plastic > ring.TOL_NO_PLASTIC_STRAIN * Y / E
    size = CASE.mesh.sizes[LEVELS.index(level)]
    assert abs(r[yielded].max() - C) < 0.5 * size  # measured: 3.7, 2.1 and 1.0 mm beyond it, of 10, 6.7 and 3.3 mm
    # no node beyond the reading of the target carries any plastic strain (the last one that does: 4.6, 3.5, 1.8 mm beyond c)
    assert r[plastic > 0].max() < C + ring.ELASTIC_PROBE
    assert r[int(np.argmax(plastic))] == pytest.approx(A, abs=1e-6)  # the bore has yielded most
    assert np.all(np.asarray(result.steps[-1].node_fields["plastic_strain"]) == plastic)  # and nothing yields on the way back


@pytest.mark.gpu
@pytest.mark.parametrize("level", LEVELS)
def test_growth_of_the_outside_all_around_the_ring(level, tmp_path_factory):
    """The two displacement targets read one point of the outside: this holds what the case says of the rest of it.

    On these meshes the outside does not grow by the same amount all around the ring. The mean over its nodes, the
    least and the largest are held to 0.02 % of the closed form beside what was measured (2 % of the target's band),
    and the reading of the target lies between the least and the largest.
    """
    report, mesh, result = _run(level, tmp_path_factory)
    got = {r.target: r for r in report.results}
    for when, step, target in (("loaded", _step(result, LOADED), "ur_outer_loaded"), ("last", result.steps[-1], "residual_ur_outer")):
        growth = 100.0 * (_around(mesh, step, B) / got[target].reference - 1.0)
        mean, least, largest = AROUND[level][when]
        assert (float(growth.mean()), float(growth.min()), float(growth.max())) == pytest.approx((mean, least, largest), abs=0.02)
        assert float(growth.min()) - 1e-3 <= 100.0 * got[target].relative_error <= float(growth.max()) + 1e-3
    # after unloading the point of the target is nearly the largest of the outside on the coarse mesh (0.313 %), nearly
    # the least on the medium one (0.045 %), and near the mean on the fine one (0.070 %): no order of the meshes in it
    stays = 100.0 * got["residual_ur_outer"].relative_error
    assert stays == pytest.approx({"coarse": 0.313, "medium": 0.045, "fine": 0.070}[level], abs=0.02)
    spread = float(growth.max() - growth.min())
    assert spread == pytest.approx({"coarse": 0.39, "medium": 0.18, "fine": 0.07}[level], abs=0.02)  # the figures of the trap


@pytest.mark.gpu
def test_reading_at_the_kink_of_the_hoop_stress_is_low(tmp_path_factory):
    """The figures the case gives for the hoop stress at the plastic radius on the medium mesh, and its one warning."""
    report, _, _ = _run("medium", tmp_path_factory)
    got = {r.target: r for r in report.results}
    loaded, stays = got["hoop_plastic_radius_loaded"], got["residual_hoop_plastic_radius"]
    assert loaded.reference - loaded.value == pytest.approx(1.76e6, abs=0.1e6)  # measured 1.761 MPa: 0.887 % of 198.4
    assert stays.reference - stays.value == pytest.approx(2.00e6, abs=0.1e6)  # measured 1.997 MPa: 5.576 % of 35.8
    # the harness's words: it passes, outside the warn band (5 % of 35.8 MPa) and inside the fail band (10 %)
    assert stays.verdict == "pass" and stays.warn
    assert stays.warn_band == pytest.approx(0.05 * stays.reference) and stays.fail_band == pytest.approx(0.10 * stays.reference)
    assert stays.warn_band < stays.reference - stays.value < stays.fail_band
    assert loaded.verdict == "pass" and not loaded.warn
    # unloading takes more off there than Lame's elastic step K (1 + b^2 / c^2) = 162.640 MPa: 0.145 % more (measured)
    lame = LAME * (1.0 + B**2 / C**2)
    assert lame == pytest.approx(162.640e6, rel=1e-5)
    assert (loaded.value - stays.value) / lame - 1.0 == pytest.approx(0.00145, abs=0.0003)


@pytest.mark.gpu
@pytest.mark.slow
def test_reading_beyond_the_plastic_radius_is_a_coarse_guard(tmp_path_factory):
    """What the target plastic_strain_elastic_zone can show and what it cannot, as its own text says (medium mesh).

    The bore pressure is changed in the study only. With 5 % too much the closed form puts the plastic radius 9.6 mm
    further out, 0.4 mm short of the reading: the target still passes, while the growth of the outside is 13 times
    its band off and the test of the nodes (the conditions of test_plastic_zone_ends_at_the_plastic_radius) fails. With
    6 % too much the target misses. With 5 % too little it reads 0 like the case itself: it cannot see too small a
    zone. Nor does the test of the nodes on this mesh, whose half element is 6.65 mm: the growth of the outside does.

    The test of the nodes does not hold the plastic radius equally well both ways. Outward it fails with 3 % too much
    pressure already, the closed-form radius 0.41 of an element further out. Inward it passes with 5 % too little
    (0.59 of an element further in) and first fails with 6 % too little (0.69 of an element).
    """
    size = CASE.mesh.sizes[LEVELS.index("medium")]
    band = ring.TOL_NO_PLASTIC_STRAIN * Y / E
    seen = {}
    for overload in (1.05, 1.06, 0.95, 0.94, 1.03):
        report, mesh, result = _run("medium", tmp_path_factory, overload=overload)
        plastic = np.asarray(_step(result, LOADED).node_fields["plastic_strain"])
        r = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
        seen[overload] = ({x.target: x for x in report.results}, float(r[plastic > band].max() - C),
                          int(((plastic > 0) & (r > C + ring.ELASTIC_PROBE)).sum()))
    got, yielded_beyond, nodes_beyond = seen[1.05]
    guard = got["plastic_strain_elastic_zone"]
    assert guard.fail_band == pytest.approx(band) == pytest.approx(1.143e-5, rel=1e-3)
    assert guard.verdict == "pass" and guard.value == pytest.approx(4.1e-6, rel=0.1)  # measured 4.10e-6: 36 % of its band
    assert got["ur_outer_loaded"].verdict == "miss"
    assert got["ur_outer_loaded"].relative_error == pytest.approx(0.131, abs=0.002)  # measured +13.07 %: 13 bands
    assert got["residual_ur_outer"].relative_error == pytest.approx(0.488, abs=0.005)  # measured +48.8 %
    # the test of the nodes would fail on this run: yield 12.1 mm beyond the plastic radius of the case (limit 6.65 mm),
    # and 53 nodes with plastic strain beyond the reading
    assert yielded_beyond == pytest.approx(12.1e-3, abs=0.3e-3) and yielded_beyond > 0.5 * size
    assert nodes_beyond > 0
    got, yielded_beyond, nodes_beyond = seen[1.06]
    guard = got["plastic_strain_elastic_zone"]
    assert guard.verdict == "miss" and guard.value == pytest.approx(1.65e-5, rel=0.1)  # measured 1.649e-5
    assert got["ur_outer_loaded"].relative_error == pytest.approx(0.162, abs=0.002)  # measured +16.17 %
    got, yielded_beyond, nodes_beyond = seen[0.95]
    guard = got["plastic_strain_elastic_zone"]
    assert guard.verdict == "pass" and guard.value == 0.0 and nodes_beyond == 0
    assert got["ur_outer_loaded"].verdict == "miss"
    assert got["ur_outer_loaded"].relative_error == pytest.approx(-0.100, abs=0.002)  # measured -10.03 %
    # The closed form puts the plastic radius 7.8 mm further in (0.59 of an element); the nodes yield to 5.5 mm short of
    # the case's plastic radius. That is inside half an element of this mesh (6.65 mm), so the test of the nodes would
    # still pass here
    assert yielded_beyond == pytest.approx(-5.5e-3, abs=0.3e-3) and abs(yielded_beyond) < 0.5 * size
    # with 6 % too little it would fail: the closed-form radius 9.2 mm (0.69 of an element) further in, the nodes 7.1 mm
    # short. The growth of the outside is then 12 bands off
    got, yielded_beyond, nodes_beyond = seen[0.94]
    assert yielded_beyond == pytest.approx(-7.1e-3, abs=0.3e-3) and abs(yielded_beyond) > 0.5 * size  # measured -7.06 mm
    assert got["plastic_strain_elastic_zone"].value == 0.0 and nodes_beyond == 0
    assert got["ur_outer_loaded"].relative_error == pytest.approx(-0.118, abs=0.002)  # measured -11.82 %
    # outward it is sharper: with 3 % too much pressure the closed-form radius is 5.5 mm (0.41 of an element) further
    # out, the nodes yield to 7.6 mm beyond the case's plastic radius, and the test of the nodes would fail. The target
    # reads 4.5e-7, 4 % of its band, and no node beyond its point carries plastic strain yet
    got, yielded_beyond, nodes_beyond = seen[1.03]
    assert yielded_beyond == pytest.approx(7.6e-3, abs=0.3e-3) and yielded_beyond > 0.5 * size  # measured +7.58 mm
    assert got["plastic_strain_elastic_zone"].verdict == "pass" and nodes_beyond == 0
    assert got["plastic_strain_elastic_zone"].value == pytest.approx(4.5e-7, rel=0.1)  # measured 4.51e-7
    assert got["ur_outer_loaded"].relative_error == pytest.approx(0.075, abs=0.002)  # measured +7.51 %


@pytest.mark.gpu
def test_ring_is_at_rest_at_the_end_of_each_hold(tmp_path_factory):
    """No ringing: over the second half of each hold the outside moves by less than 0.00015 % of its growth under load.

    Measured 7.3e-7 of that growth at the end of the hold at the peak and 3.0e-7 at the end of the event; each limit is
    twice its measurement. Rougher events fail both: ramps of 4 ms give 3.7e-6 and 1.1e-6, ramps of 16 ms in 16 pieces
    2.6e-6 and 1.5e-6 (measured).
    """
    _, mesh, result = _run("medium", tmp_path_factory)
    half = CASE.study.transient.output_interval
    peak = _radial(mesh, _step(result, LOADED), B)
    for end, limit in ((LOADED, 1.5e-6), (ring.DURATION, 6.0e-7)):
        assert abs(_radial(mesh, _step(result, end), B) - _radial(mesh, _step(result, end - half), B)) < limit * peak


@pytest.mark.gpu
@pytest.mark.slow
def test_event_twice_as_slow_leaves_the_same_growth(tmp_path_factory):
    """Slow enough for its most sensitive target: every time of the event doubled, at the same time step.

    The growth of the outside that stays is the target that feels the speed of the event most (see the traps and the
    notes of the case). It may change by a twentieth of its band, at the point the target reads and in the mean over the outside;
    the growth under load by a hundredth of the same share (1 %).
    """
    report, mesh, result = _run("medium", tmp_path_factory)
    slower_report, slower_mesh, slower = _run("medium", tmp_path_factory, times=2)
    assert slower.summary["time_steps"] == pytest.approx(2 * result.summary["time_steps"], rel=0.01)
    assert [round(float(s.value) * 1e3) for s in slower.steps] == list(range(2 * round(ring.DURATION * 1e3) + 1))  # every ms
    was, now = ({r.target: r for r in rep.results} for rep in (report, slower_report))
    assert set(now) == {name for name in was if name.startswith("residual_")} and len(now) == 4
    assert not [name for name, r in now.items() if r.verdict != "pass"]
    # measured: 0.045 % above the closed form with the case's event, 0.034 % with the doubled one: 1.1 % of the band
    stays = "residual_ur_outer"
    assert abs(now[stays].value - was[stays].value) < 0.05 * was[stays].fail_band
    # The mean over the outside feels the speed of the event more than that one point: 0.142 % above the closed form
    # with the case's event, 0.121 % with the doubled one, 2.1 % of the band (measured). Ramps of 8 ms against the case's
    # 16 would pass the line above and fail this one: 0.020 % at the point, 0.081 % in the mean
    stays_mean, slower_stays_mean = _radial(mesh, result.steps[-1], B), _radial(slower_mesh, slower.steps[-1], B)
    assert abs(slower_stays_mean - stays_mean) < 0.05 * was[stays].fail_band
    assert abs(slower_stays_mean - stays_mean) == pytest.approx(0.021 * was[stays].fail_band, abs=0.005 * was[stays].fail_band)
    # the other three that stay, hoop stresses, move by less than 0.01 % of their closed forms (measured); held to 0.05 %
    for name in set(now) - {stays}:
        assert abs(now[name].value - was[name].value) < 5e-4 * abs(was[name].reference), name
    # under load, at the end of the hold at the peak of each event: the mean growth of the outside (measured: 0.0014 %
    # of the closed form apart)
    loaded, slower_loaded = _radial(mesh, _step(result, LOADED), B), _radial(slower_mesh, _step(slower, 2 * LOADED), B)
    assert abs(slower_loaded - loaded) < 0.01 * 0.01 * REF["outer_displacement"]
    # and the kinetic energy is a quarter, as it must be at half the speed (measured: 1.5e-5 of 6.3e-5)
    assert slower.summary["kinetic_energy_share"] == pytest.approx(result.summary["kinetic_energy_share"] / 4, rel=0.2)


@pytest.mark.gpu
@pytest.mark.slow
def test_pressure_that_follows_the_bore_loads_the_ring_more(tmp_path_factory):
    """What large deformation does to the comparison, and why the case states a dead pressure.

    A pressure that follows the bore acts on the grown bore: the load is larger by the growth of the bore's area. The
    closed form at that larger pressure says how much more the outside then grows, and how much more of it stays.
    """
    _, mesh, dead = _run("medium", tmp_path_factory)
    report, _, follower = _run("medium", tmp_path_factory, pressure="follower")
    assert follower.summary["pressure"] == "follower"
    # the reading of the two displacement targets with this pressure, above the closed form: 0.604 % and 1.661 % measured
    got = {r.target: r for r in report.results}
    assert got["ur_outer_loaded"].relative_error == pytest.approx(0.0060, abs=0.0003)
    assert got["residual_ur_outer"].relative_error == pytest.approx(0.0166, abs=0.0005)
    assert got["ur_outer_loaded"].verdict == "pass" and got["residual_ur_outer"].verdict == "miss"
    h = ring.PARAMS["height"] * 1e-3
    step = _step(follower, LOADED)
    top_of_bore = (np.abs(np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1]) - A) < 1e-6) & (np.abs(mesh.nodes[:, 2] - h) < 1e-9)
    thickness_strain = float(np.asarray(step.node_fields["displacement"])[top_of_bore, 2].mean()) / h
    area = _radial(mesh, step, A) / A + thickness_strain
    assert area == pytest.approx(0.0020, abs=0.0002)  # the bore's area has grown by 0.20 %
    more = analytic.elastic_plastic_cylinder(A, B, Y, pressure=P * (1 + area), criterion="mises", youngs_modulus=E,
                                             poisson_ratio=NU, ends="plane_stress")["outer_displacement"]
    stays, more_stays = ring.residual_outer_displacement(), more - 2.0 * LAME * (1 + area) * B / E
    for when, expected in ((LOADED, more / REF["outer_displacement"] - 1.0), (ring.DURATION, more_stays / stays - 1.0)):
        measured = _radial(mesh, _step(follower, when), B) / _radial(mesh, _step(dead, when), B) - 1.0
        assert measured == pytest.approx(expected, rel=0.05)  # measured 0.45 % and 1.6 %, as expected
    assert expected > 0.01  # more than the 1 % band of a displacement: the growth that stays would miss with this pressure


# ------------------------------------------------------------------------------------ a second code
_CALCULIX: dict[bool, tuple] = {}


def _static_copy(*, large_deformation: bool):
    """The study as CalculiX can run it: solved statically, with small strains or with a pressure that follows.

    A static solve does not feel the speed of the event, so the copy keeps the loads and drops what only the explicit
    run needs: 8 pieces per ramp for 64, and results asked for at the two times the targets read for 68. CalculiX ends
    an increment at every point of the history and at every result asked for, and stores a result at each: 18 here.
    That is what its run time goes with. Measured, the run without the meshing: 10 to 11 s with this copy, 27 to 29 s
    with 16 pieces and 20 results, 61 to 63 s with the case's 64 pieces and 68 results. Small strains: no figure of
    these tests moves by more than 0.01 % of its closed form between the three. With a pressure that follows, the
    growth that stays falls a little as the increments get smaller: 1.57, 1.55 and 1.54 % above the closed form.
    """
    study = CASE.study
    nonlinear = study.nonlinear.model_copy(
        update={"large_deformation": True, "pressure": "follower"} if large_deformation else {"large_deformation": False})
    transient = study.transient.model_copy(update={"scheme": "implicit", "rayleigh_alpha": 0.0, "output_interval": LOADED})
    return study.model_copy(update={"amplitudes": [ring.load_history(pieces=8)], "transient": transient, "nonlinear": nonlinear})


def _with_calculix(tmp_path_factory, *, large_deformation: bool, whole: bool = False):
    """The static copy on the medium mesh in CalculiX, once per kind: its results by target (with ``whole``: and mesh, result)."""
    from fea.verify import harness

    if large_deformation not in _CALCULIX:
        seen = {}

        def runner(mesh, study, materials, **options):
            seen["mesh"] = mesh
            seen["result"] = harness.DEFAULT_RUNNERS["ccx"](mesh, study, materials, **options)
            return seen["result"]

        case = CASE.model_copy(update={"study": _static_copy(large_deformation=large_deformation)})
        report = harness.run_case(case, workdir=tmp_path_factory.mktemp(f"ccx_{large_deformation}"), backends=("ccx",),
                                  levels=("medium",), runners={"ccx": runner})
        assert [r.status for r in report.runs] == ["ran"], report.runs[0].reason
        _CALCULIX[large_deformation] = ({r.target: r for r in report.results}, seen["mesh"], seen["result"])
    return _CALCULIX[large_deformation] if whole else _CALCULIX[large_deformation][0]


@pytest.mark.ccx
def test_calculix_with_small_strains_agrees_with_the_closed_form(tmp_path_factory):
    """A second code, statically and with small strains, which is what the closed form is for."""
    results = _with_calculix(tmp_path_factory, large_deformation=False)
    assert not {name: (r.value, r.reference, r.fail_band, r.reason) for name, r in results.items() if r.verdict != "pass"}
    assert abs(results["ur_outer_loaded"].relative_error) < 1e-3  # measured: -0.010 %
    assert abs(results["residual_ur_outer"].relative_error) < 2e-3  # measured: -0.044 %
    # the kink of the hoop stress reads low here as well (measured: -0.93 % under load, -5.4 % after unloading), and
    # the reading after unloading passes with the same warning as on the explicit engine
    assert results["hoop_plastic_radius_loaded"].relative_error == pytest.approx(-0.0093, abs=0.002)
    assert results["residual_hoop_plastic_radius"].relative_error == pytest.approx(-0.054, abs=0.005)
    assert {name for name, r in results.items() if r.warn} == {"residual_hoop_plastic_radius"}
    # unloading takes 0.05 % more than Lame's step off there (the explicit engine: 0.15 %)
    taken_off = results["hoop_plastic_radius_loaded"].value - results["residual_hoop_plastic_radius"].value
    assert taken_off / (LAME * (1.0 + B**2 / C**2)) - 1.0 == pytest.approx(0.0005, abs=0.0002)
    # 10 mm beyond the plastic radius it reads a plastic strain of 6e-8 where the explicit engine reads 0: far inside the band
    assert results["plastic_strain_elastic_zone"].value == pytest.approx(5.9e-8, rel=0.2)


@pytest.mark.ccx
def test_calculix_has_the_same_pattern_around_the_ring(tmp_path_factory):
    """The growth of the outside varies around the ring in a static solve as well: it is the mesh's, not the event's.

    After unloading, in % above the closed form on the medium mesh: CalculiX with small strains has the mean at +0.043,
    the least at -0.047 and the largest at +0.115, and its reading at the target's point (-0.044) is nearly the least,
    as on the explicit engine (mean +0.142, least +0.042, largest +0.224, point +0.045).
    """
    results, mesh, result = _with_calculix(tmp_path_factory, large_deformation=False, whole=True)
    assert len(result.steps) == 18  # one result at each point of the history of 8 pieces per ramp
    growth = 100.0 * (_around(mesh, result.steps[-1], B) / results["residual_ur_outer"].reference - 1.0)
    assert (float(growth.mean()), float(growth.min()), float(growth.max())) == pytest.approx((0.043, -0.047, 0.115), abs=0.01)
    assert 100.0 * results["residual_ur_outer"].relative_error == pytest.approx(float(growth.min()), abs=0.01)
    spread = float(growth.max() - growth.min())
    assert spread == pytest.approx(AROUND["medium"]["last"][2] - AROUND["medium"]["last"][1], abs=0.03)  # 0.16 against 0.18
    under_load = 100.0 * (_around(mesh, _step(result, LOADED), B) / results["ur_outer_loaded"].reference - 1.0)
    assert float(under_load.mean()) == pytest.approx(0.007, abs=0.005)


@pytest.mark.ccx
def test_calculix_with_large_deformation_has_a_pressure_that_follows(tmp_path_factory):
    """The figures the case's text gives for CalculiX: large deformation with a following pressure, the only kind it has.

    Its growth of the outside is compared with its own small-strain run and with the closed form, under load and after
    unloading. Both differences are mostly the following pressure (0.45 % and 1.6 % by the closed form at the larger
    load), and the second one is more than the band of the target: that is why the case states a dead pressure.
    """
    small = _with_calculix(tmp_path_factory, large_deformation=False)
    large = _with_calculix(tmp_path_factory, large_deformation=True)
    more = {name: large[name].value / small[name].value - 1.0 for name in ("ur_outer_loaded", "residual_ur_outer")}
    assert more["ur_outer_loaded"] == pytest.approx(0.0058, abs=0.0003)  # measured: 0.578 %
    assert more["residual_ur_outer"] == pytest.approx(0.0162, abs=0.0005)  # measured: 1.618 %
    assert large["ur_outer_loaded"].relative_error == pytest.approx(0.0057, abs=0.0003)  # measured: 0.568 %
    assert large["residual_ur_outer"].relative_error == pytest.approx(0.0157, abs=0.0005)  # measured: 1.573 %
    assert large["residual_ur_outer"].verdict == "miss" and large["ur_outer_loaded"].verdict == "pass"


@pytest.mark.ccx
def test_calculix_refuses_the_case_as_written(tmp_path):
    """CalculiX has no dead pressure with large deformation, and says so: the case runs on the explicit engine only."""
    from fea.verify import harness

    report = harness.run_case(CASE, workdir=tmp_path, backends=("ccx",), levels=("medium",))
    assert [r.status for r in report.runs] == ["refused"]
    assert "its pressure always follows the deformed face" in report.runs[0].reason
    assert {r.verdict for r in report.results} == {"not_run"}
