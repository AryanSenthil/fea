"""Load histories through the study adapter against CalculiX 2.24: tests B4 to B6 and B9 of research/synthesis/stream-1-load-history-design.md.

One ``quasi_static`` study goes to both programs. With plasticity the answer depends on the increments, also on the way back once a point
yields there, so both must take the same ones where that happens: CalculiX refuses ``*STATIC, DIRECT`` in such a study, and ``transient.initial_increment``,
``transient.output_interval`` and ``nonlinear.max_increment`` are therefore all a tenth of the event. Both tolerances are at 1e-8
(amendment 16): with the default ones CalculiX stops early enough to show. The equivalent plastic strain at the points is not in the product's
CalculiX result and is compared through a deck written here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h
import tie_parity_cases as pc

from fea.ccx.dat import ip_stress
from fea.ccx.solve import run_ccx_study
from fea.core.study import ForceLoad, Frictionless
from fea.core.testing import box_mesh
from fea.fem.loads import assemble_loads
from fea.nonlinear.driver import NewtonControls

sys.path.append(str(Path(__file__).resolve().parents[1] / "nonlinear"))  # the sphere and the studies of the in-house tests

import event_cases as ec
import sphere_cases as sc

#: Section 5.6: through the product, relative to the largest value of the state at the peak and at the end.
PRODUCT_TOL = 1e-5
#: By the hand-written deck.
DECK_TOL = {"displacement": 1e-6, "stress": 1e-5, "peeq": 1e-5}
#: Reverse yielding (B6), in yield stresses.
REVERSE_TOL = 1e-5
#: Times of the steps against those of CalculiX, relative to the event.
TIME_TOL = 1e-6
STEPS = 10

pytestmark = pytest.mark.ccx


def _one_study(sphere: sc.Sphere):
    """The one study of both programs."""
    return ec.sphere_study(sphere, step=1.0 / STEPS, output=1.0 / STEPS, transient={"initial_increment": ec.DURATION / STEPS},
                           nonlinear={"residual_tolerance": 1e-8, "correction_tolerance": 1e-8}, solver={"integration": "calculix"})


def _both(sphere: sc.Sphere, mesh, folder):
    study = _one_study(sphere)
    ours = ec.run(mesh, study)
    theirs = run_ccx_study(mesh, study, {1: sphere.material}, workdir=folder)
    assert ours.summary["increments"] == len(ours.steps) == len(theirs.steps) == STEPS and ours.summary["cuts"] == 0
    # CalculiX took the same ones wherever a point yields. Between two results without yielding it may take more: near collapse it cuts the
    # first increment of the way back, and an elastic stretch ends in the same state however it is divided
    taken = np.diff([0, *(step.meta["increment"] for step in theirs.steps)])
    flows = np.array([entry["yielding_points"] > 0 for entry in ours.summary["increment_history"]])
    assert (taken[flows] == 1).all() and flows.sum() >= 3
    if (taken > 1).any():
        print(f"\nCalculiX took {taken.sum()} increments, more than one between two results only at {np.flatnonzero(taken > 1) + 1}, where nothing yields")
    return ours, theirs


def _same_steps(ours, theirs, duration: float) -> float:
    """B9: kinds and labels are equal; returns the largest distance of two times, as a share of the event."""
    assert [step.kind for step in ours.steps] == [step.kind for step in theirs.steps] == ["time"] * len(ours.steps)
    assert [step.label for step in ours.steps] == [step.label for step in theirs.steps]
    assert ours.summary["study_type"] == theirs.summary["study_type"] == "quasi_static"
    return float(np.abs(np.subtract(ours.summary["times"], theirs.summary["times"])).max()) / duration


@pytest.mark.parametrize("hardening", [0.0, 10e9], ids=["perfectly plastic", "hardening"])
def test_b4_the_sphere_through_one_study_is_that_of_calculix(tmp_path, hardening):
    sphere = sc.Sphere(H=hardening)
    ours, theirs = _both(sphere, ec.octant(sphere, 6, 8), tmp_path)
    apart = _same_steps(ours, theirs, ec.DURATION)
    print(f"\nB9 on the sphere: times {apart:.1e} of the event")
    assert apart <= TIME_TOL
    for name, k in (("peak", STEPS // 2 - 1), ("unloaded", STEPS - 1)):
        a, b = ours.steps[k], theirs.steps[k]
        off = {"displacement": pc.apart(b.node_fields["displacement"], a.node_fields["displacement"]),
               "stress": pc.apart(b.elem_fields["stress_ip"], a.elem_fields["stress_ip"]),
               "reaction": pc.apart(b.node_fields["reaction_force"], a.node_fields["reaction_force"])}
        print(f"B4, H {hardening:.0e}, {name}: " + ", ".join(f"{key} {value:.1e}" for key, value in off.items()))
        assert max(off.values()) <= PRODUCT_TOL


@pytest.mark.parametrize("hardening", [0.0, 10e9], ids=["perfectly plastic", "hardening"])
def test_b5_the_plastic_strain_at_the_points_is_that_of_a_hand_written_deck(tmp_path, hardening):
    sphere = sc.Sphere(H=hardening)
    mesh, study = ec.octant(sphere, 6, 8), _one_study(sphere)
    ours = ec.run(mesh, study, controls=NewtonControls(linear_bypass=1e-30, shrink_iterations=25))
    assert ours.summary["increments"] == STEPS and ours.summary["cuts"] == 0

    from fea.studies.inhouse import CALCULIX_LOAD_DEGREES

    load = assemble_loads(mesh, study, {1: sphere.material}, surface_degree=CALCULIX_LOAD_DEGREES["surface"])
    held = "*BOUNDARY\n" + "".join(f"NF{face}, {axis + 1}, {axis + 1}\n" for axis, face in enumerate(sc.PLANES))
    deck = (h.model_cards(mesh, {1: sphere.material}) + "*AMPLITUDE, NAME=WAY\n0., 0., 0.5, 1., 1., 0.\n"
            + pc.step("*STATIC, DIRECT", f"{1.0 / STEPS}, 1.\n", pc.TIGHT, held,
                      pc.load_cards(load).replace("*CLOAD\n", "*CLOAD, AMPLITUDE=WAY\n"), pc.output_cards(points="S, PEEQ"), head=", NLGEOM=NO, INC=100"))
    run = pc.run_ccx(tmp_path, deck, job="sphere")
    assert run.ok, run.log[-2000:]
    for name, k, time in (("peak", STEPS // 2 - 1, 0.5), ("unloaded", STEPS - 1, 1.0)):
        def table(data, title, time=time):
            return [t for t in data.tables if t.name == title and not t.total and abs(t.time - time) < 1e-6][-1]

        moved, strain = table(run.json, "displacements"), table(run.dat, "equivalent plastic strain")
        u, peeq = np.full((mesh.n_nodes, 3), np.nan), np.full((mesh.n_tets, 4), np.nan)
        u[moved.ids[:, 0] - 1] = moved.values
        peeq[strain.ids[:, 0] - 1, strain.ids[:, 1] - 1] = strain.values[:, 0]
        step = ours.steps[k]
        off = {"displacement": pc.apart(u, step.node_fields["displacement"]),
               "stress": pc.apart(ip_stress(table(run.dat, "stresses"), mesh), step.elem_fields["stress_ip"]),
               "peeq": pc.apart(peeq, step.elem_fields["plastic_strain_ip"])}
        print(f"\nB5, H {hardening:.0e}, {name}: " + ", ".join(f"{key} {value:.1e}" for key, value in off.items()))
        assert all(off[key] <= gate for key, gate in DECK_TOL.items())


@pytest.mark.parametrize("hardening", [0.0, 10e9], ids=["perfectly plastic", "hardening"])
def test_b6_yielding_on_the_way_back_is_that_of_calculix(tmp_path, hardening):
    """Beyond the limit of elastic unloading there is no closed form: the bore yields the other way, and CalculiX is the reference."""
    sphere = sc.Sphere(b=0.03, c=0.019, H=hardening)
    assert sphere.reverse_yield_share > 1.05
    mesh = ec.octant(sphere, 6, 8)
    ours, theirs = _both(sphere, mesh, tmp_path)
    peak, end = (ours.steps[k].elem_fields["plastic_strain_ip"] for k in (STEPS // 2 - 1, STEPS - 1))
    stress = max(np.abs(a.elem_fields["stress_ip"] - b.elem_fields["stress_ip"]).max() for a, b in zip(ours.steps, theirs.steps, strict=True)) / sphere.Y
    moved = max(pc.apart(b.node_fields["displacement"], a.node_fields["displacement"]) for a, b in zip(ours.steps, theirs.steps, strict=True))
    reaction = max(pc.apart(b.node_fields["reaction_force"], a.node_fields["reaction_force"]) for a, b in zip(ours.steps, theirs.steps, strict=True))
    print(f"\nB6, H {hardening:.0e}, p {sphere.reverse_yield_share:.2f} of the limit, all steps: stress {stress:.1e} Y, displacement {moved:.1e}, "
          f"reaction {reaction:.1e}; largest plastic strain {peak.max():.5f} at the peak, {end.max():.5f} at the end")
    assert stress <= REVERSE_TOL
    assert end.max() > 1.02 * peak.max() and (end >= peak).all()


def test_b9_steps_at_corners_that_are_no_multiple_of_the_interval_are_those_of_calculix(tmp_path):
    material = sc.Sphere(H=10e9).material
    mesh = box_mesh((0.02, 0.01, 0.01), (2, 1, 1))
    study = ec.event_study(material, [Frictionless(faces=h.faces(k)) for k in (1, 3, 5)],
                           [ForceLoad(faces=h.faces(2), vector=(2.0e4, 0.0, 0.0), amplitude="odd"), ForceLoad(faces=h.faces(4), vector=(0.0, 3.0e3, 0.0))],
                           amplitudes=[ec.amplitude("odd", (0.0, 0.0), (3.7, 1.0), (7.123456, -0.5), (15.0, 1.0)), ec.amplitude("idle", (0.0, 1.0), (5.5, 1.0))],
                           step=0.1, output=0.3, solver={"integration": "calculix"})
    ours, theirs = ec.run(mesh, study), run_ccx_study(mesh, study, {1: material}, workdir=tmp_path)
    apart = _same_steps(ours, theirs, ec.DURATION)
    assert ours.summary["times"] == pytest.approx([3.6, 3.7, 5.5, 7.123456, 7.2, 10.8, 12.0])
    off = max(pc.apart(b.node_fields["displacement"], a.node_fields["displacement"]) for a, b in zip(ours.steps, theirs.steps, strict=True))
    print(f"\nB9: times {apart:.1e} of the event, displacement {off:.1e} (a load without a history and one that goes on after the end)")
    assert apart <= TIME_TOL and off <= PRODUCT_TOL
