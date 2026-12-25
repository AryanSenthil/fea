"""The transient heat case on the in-house solver: every target at its time, and where its small miss comes from.

The closed form takes the block as one temperature and time as continuous. The run differs from it by three
known amounts, each with a closed form of its own, and together they account for the miss to a millikelvin:
the backward-Euler time step, the temperature difference inside the block, and the slower cooling of a block
whose skin is colder than its mean.
"""

from __future__ import annotations

import math

import pytest

from fea.verify.cases import get_case
from fea.verify.cases import lumped_block_cooling as block
from fea.verify.cases.base import TOL_TEMPERATURE_SPAN
from fea.verify.harness import run_case

THREADS = 4
VARIANT = "inhouse:standard"
SPAN = block.T_INITIAL - block.T_AMBIENT
SIDE = block.PARAMS["side"] * 1e-3  # m
#: h a / k of the cube: the temperature differences inside it are this number times a factor, times the excess.
SLENDERNESS = block.FILM * SIDE / block.MATERIAL.conductivity
#: Times of the centre targets, in time constants.
CENTRE_TIMES = {"t_centre_half_tau": 0.5, "t_centre_tau": 1.0, "t_centre_end": 2.0}
#: What the three closed forms below leave unexplained must stay under this [K]; measured 1.2e-4 at most.
UNEXPLAINED = 1.0e-3


def euler_excess(steps_per_tau: int, time_in_tau: float) -> float:
    """How far backward Euler lies above the exponential [K]: one decaying temperature, n steps per time constant."""
    return SPAN * ((1.0 + 1.0 / steps_per_tau) ** (-steps_per_tau * time_in_tau) - math.exp(-time_in_tau))


def centre_excess(theta: float, time_in_tau: float) -> float:
    """How far the centre lies above the lumped temperature [K] when the block is ``theta`` above the air.

    A block that cools at an even rate holds a parabola, T = c - g r^2 / (6 k) with g = 6 h theta / a: the centre
    is h a theta / (4 k) above the mean. The faces are on average h a theta / (6 k) below the mean, which is the
    Biot number times theta, so the heat leaves that much more slowly and the excess grows by Bi t / tau.
    """
    return theta * SLENDERNESS * (1.0 / 4.0 + time_in_tau / 6.0)


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("transient_heat")


@pytest.fixture(scope="module")
def report(workdir):
    return run_case(block.CASE_ID, backends=("inhouse",), levels=("coarse", "medium"), workdir=workdir / "case",
                    integration="standard", threads=THREADS)


def test_every_target_passes_at_its_time(report):
    targets = get_case(block.CASE_ID).targets
    assert report.status == "ran" and [(r.level, r.status) for r in report.runs] == [("coarse", "ran"), ("medium", "ran")]
    assert len(report.results) == 2 * len(targets) == 8
    for r in report.results:
        assert r.verdict == "pass" and not r.warn and r.reason is None, r.target
        assert r.fail_band == pytest.approx(TOL_TEMPERATURE_SPAN * SPAN)
        assert abs(r.error) < 0.25 * r.fail_band, "measured 0.12 to 0.17 K against a band of 0.8 K"
    # the references are the exponential at 0.5, 1 and 2 time constants of 405 s
    tau = block.MATERIAL.density * block.MATERIAL.specific_heat * SIDE / (6.0 * block.FILM)
    assert tau == pytest.approx(405.0)
    for target in targets:
        time = target.extraction.at
        assert target.value == pytest.approx(block.T_AMBIENT + SPAN * math.exp(-time / tau), rel=1e-12)
        assert round(time / tau, 9) in (0.5, 1.0, 2.0)


@pytest.mark.parametrize(("name", "time_in_tau"), CENTRE_TIMES.items())
def test_the_miss_is_the_time_step_and_the_gradient_inside_the_block(report, name, time_in_tau):
    r = report.result(name, "coarse", VARIANT)
    theta = r.value - block.T_AMBIENT
    step = euler_excess(block.STEPS_PER_TAU, time_in_tau)
    assert r.error == pytest.approx(step + centre_excess(theta, time_in_tau), abs=UNEXPLAINED)
    assert step > 0.7 * r.error, "the time step is the larger part"


def test_the_corner_is_colder_than_the_centre_by_the_parabola(report):
    centre, corner = (report.result(name, "coarse", VARIANT) for name in ("t_centre_tau", "t_corner_tau"))
    theta = 0.5 * (centre.value + corner.value) - block.T_AMBIENT
    # from the centre to a corner r^2 is 3 (a / 2)^2: a drop of 3 h a theta / (4 k), 0.044 K here
    assert centre.value - corner.value == pytest.approx(0.75 * SLENDERNESS * theta, rel=5e-3)  # measured 1.5e-4 off
    assert corner.error < euler_excess(block.STEPS_PER_TAU, 1.0) < centre.error  # the lumped value lies between them


def test_a_finer_mesh_gives_the_same_temperatures(report):
    for target in get_case(block.CASE_ID).targets:
        coarse, medium = (report.result(target.name, level, VARIANT) for level in ("coarse", "medium"))
        assert medium.n_nodes > 3 * coarse.n_nodes
        assert medium.value == pytest.approx(coarse.value, abs=1.0e-4), "the field is a parabola, which TET10 holds"


def test_half_the_time_step_halves_its_share_of_the_miss(report, workdir):
    case = get_case(block.CASE_ID)
    tau = case.study.transient.duration / block.DURATION_IN_TAU
    finer = case.study.transient.model_copy(update={"initial_increment": tau / (2 * block.STEPS_PER_TAU)})
    halved = run_case(case.model_copy(update={"study": case.study.model_copy(update={"transient": finer})}),
                      backends=("inhouse",), levels=("coarse",), workdir=workdir / "half_step", integration="standard",
                      threads=THREADS)
    for name, time_in_tau in CENTRE_TIMES.items():
        before, after = report.result(name, "coarse", VARIANT), halved.result(name, "coarse", VARIANT)
        gained = euler_excess(block.STEPS_PER_TAU, time_in_tau) - euler_excess(2 * block.STEPS_PER_TAU, time_in_tau)
        assert before.error - after.error == pytest.approx(gained, abs=UNEXPLAINED)
        assert gained == pytest.approx(0.5 * euler_excess(block.STEPS_PER_TAU, time_in_tau), rel=0.02)  # first order
