"""Loading past yield and unloading across a tie: the in-house driver with a load history against ``*TIE`` of CalculiX 2.24.

Test A12 of research/synthesis/stream-1-load-history-design.md (its section 5.6 has the gates). Two rules make it one and the
same discrete problem: the increments are equal on both sides, because the plastic strain depends on them, and the unloading
is divided finely: with ``*STATIC, DIRECT`` CalculiX can diverge in a large first unloading increment (seen here at a fifth
of the load, in one of four decks). The increments of the unloading matter too as soon as a point yields on the way back, which happens under two of the three loads:
with 5 increments against the 50 of CalculiX the second load came out 1.6e-4 apart in stress.
"""

from __future__ import annotations

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h
import tie_parity_cases as pc

from fea.ccx.dat import ip_stress
from fea.core.study import Fixed, ForceLoad, NonlinearOptions
from fea.fem.loads import assemble_loads
from fea.fem.ties import build_tied_constraints
from fea.nonlinear.driver import NewtonControls, solve_nonlinear
from fea.nonlinear.history import LoadHistory, PiecewiseLinear

#: The gates of section 5.6 across a tie: displacement, stress and equivalent plastic strain at the points, over the largest value.
DISPLACEMENT_TOL, STRESS_TOL, PLASTIC_TOL = 1e-6, 1e-5, 1e-5
LOADING, UNLOADING = 5, 50
PEAK = 0.5  # fraction of the event


def _calculix(folder, mesh, study, load):
    """Displacement (JSON), stress and plastic strain (.dat) at the end of each of the two steps."""
    base = "*BOUNDARY\nNF5, 1, 3\n"
    rows = load.reshape(-1, 3)
    off = "*CLOAD\n" + "".join(f"{n + 1}, {d + 1}, 0.\n" for n, d in zip(*np.nonzero(rows), strict=True))
    out = pc.output_cards(points="S, PEEQ")
    steps = [pc.step("*STATIC, DIRECT", f"{1.0 / LOADING}, 1.\n", pc.TIGHT, base, pc.load_cards(load), out, head=", NLGEOM=NO, INC=100"),
             pc.step("*STATIC, DIRECT", f"{1.0 / UNLOADING}, 1.\n", pc.TIGHT, base, off, out, head=", NLGEOM=NO, INC=100")]
    run = pc.run_ccx(folder, pc.deck(mesh, study, *steps, plasticity=True))
    assert run.ok, run.log[-2000:]
    fields = []
    for step in (1, 2):
        def last(name, time=float(step)):
            return [t for t in run.dat.tables if t.name == name and abs(t.time - time) < 1e-6][-1]

        table = last("equivalent plastic strain")
        peeq = np.full((mesh.n_tets, 4), np.nan)
        peeq[table.ids[:, 0] - 1, table.ids[:, 1] - 1] = table.values[:, 0]
        fields.append((run.nodal("displacements", mesh.n_nodes, step=step), ip_stress(last("stresses"), mesh), peeq))
    return fields


@pytest.mark.ccx
@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("pull", [(0.3, 0.0, 1.3), (0.2, 0.1, 1.15), (0.3, 0.0, 1.2)], ids=["elastic back", "yields back", "yields back more"])
def test_a12_load_and_unload_across_a_tie(tmp_path, pull, side):
    mesh = h.two_blocks()
    force = tuple(pc.SY * pc.SIDE**2 * k for k in pull)
    study = pc.tied_study("nonlinear_static", material=pc.HARDENING, supports=[Fixed(faces=h.faces(pc.BASE))],
                          loads=[ForceLoad(faces=h.faces(pc.TOP), vector=force)],
                          extra={"nl_tie_method": "collocation", "nl_tie_dependent": side})
    materials = pc.materials_of(study)
    load = assemble_loads(mesh, study, materials)
    factor = PiecewiseLinear((0.0, PEAK, 1.0), (0.0, 1.0, 0.0))
    controls = NewtonControls(residual_tolerance=1e-11, correction_tolerance=1e-10, linear_bypass=1e-30, element_device="cpu",
                              load_points=(*(PEAK * k / LOADING for k in range(1, LOADING)),
                                           *(PEAK + (1.0 - PEAK) * k / UNLOADING for k in range(1, UNLOADING))), shrink_iterations=25)
    ours = solve_nonlinear(mesh, materials, f_ext=lambda t: factor(t) * load, constraints=build_tied_constraints(mesh, study), model="j2_small",
                           options=NonlinearOptions(initial_increment=PEAK / LOADING, max_increment=PEAK / LOADING), controls=controls,
                           history=LoadHistory(points=(PEAK,), turns=(PEAK,), results=(PEAK,)))
    assert ours.summary["cuts"] == 0 and [step.value for step in ours.steps] == [PEAK, 1.0]
    assert len([r for r in ours.reports if r.load_factor <= PEAK]) == LOADING and len(ours.reports) == LOADING + UNLOADING
    theirs = _calculix(tmp_path, mesh, study, load)
    for name, step, (u, stress, peeq) in zip(("peak", "unloaded"), ours.steps, theirs, strict=True):
        off = (pc.apart(u, step.node_fields["displacement"]), pc.apart(stress, step.elem_fields["stress_ip"]),
               pc.apart(peeq, step.elem_fields["plastic_strain_ip"]))
        largest = step.elem_fields["plastic_strain_ip"].max()
        print(f"\nA12, {pull}, side {side} follows, {name}: displacement {off[0]:.1e}, stress {off[1]:.1e}, peeq {off[2]:.1e} (largest {largest:.4f})")
        assert largest > 2e-3 and off[0] <= DISPLACEMENT_TOL and off[1] <= STRESS_TOL and off[2] <= PLASTIC_TOL
    peak, end = (step.elem_fields["plastic_strain_ip"] for step in ours.steps)
    residual = np.abs(ours.steps[-1].elem_fields["stress_ip"]).max() / pc.SY
    print(f"plastic strain grew by up to {(end - peak).max():.1e} on the way back; largest residual stress {residual:.2f} Y")
    assert residual > 0.05  # the unloaded blocks are not free of stress: there is something to compare
