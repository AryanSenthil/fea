"""Large deformation (``NLGEOM``) through CalculiX: a rigid rotation and a cantilever against the elastica."""

from __future__ import annotations

import math

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from fea.ccx.steps_nonlinear import NonlinearControls, build_steps
from fea.core.materials import Material
from fea.core.study import Fixed, ForceLoad, NonlinearOptions
from fea.core.testing import BOX_FACES, box_mesh

pytestmark = pytest.mark.ccx

E = 200e9
#: Strain allowed after a rigid rotation (CalculiX prints seven digits; the exact answer is zero).
RIGID_STRAIN_TOL = 1e-9
#: Tip displacement of the solid cantilever against the inextensible elastica (the solid also shears
#: and stretches a little; the mesh is one element through the thickness).
ELASTICA_TOL = 0.01


def rotation_cards(mesh, angle: float) -> str:
    """Prescribe on every surface node the displacement of a rigid rotation about the z axis through the centre."""
    c, s = math.cos(angle), math.sin(angle)
    centre = mesh.nodes.mean(axis=0)
    nodes = np.unique(mesh.tris)
    rel = mesh.nodes[nodes] - centre
    ux = c * rel[:, 0] - s * rel[:, 1] - rel[:, 0]
    uy = s * rel[:, 0] + c * rel[:, 1] - rel[:, 1]
    lines = ["*BOUNDARY"]
    for node, dx, dy in zip(nodes, ux, uy, strict=True):
        lines += [f"{node + 1}, 1, 1, {dx:.12e}", f"{node + 1}, 2, 2, {dy:.12e}", f"{node + 1}, 3, 3, 0."]
    return "\n".join(lines) + "\n"


def run_rotation(large_deformation: bool, job: str):
    material = Material(name="elastic", youngs_modulus=E, poisson_ratio=0.3, density=7800.0)
    mesh = box_mesh((0.2, 0.1, 0.1), (2, 2, 2))
    study = h.make_study("nonlinear_static", {1: material}, nonlinear=NonlinearOptions(large_deformation=large_deformation))
    deck = build_steps(study, mesh, {1: material}, controls=NonlinearControls(ip_output=True))
    extra = rotation_cards(mesh, math.radians(30.0)) + f"*NODE PRINT, NSET={h.names.ALL_NODES}\nU\n"
    return mesh, h.run_deck(h.full_deck(mesh, {1: material}, study, deck, extra_step=extra), job)


def test_rigid_rotation_gives_no_strain_and_no_stress():
    mesh, run = run_rotation(True, "rotation_nlgeom")
    assert run.ok, run.stdout[-2000:]
    strain = h.ip_values(run.last("strains"))
    stress = h.ip_values(run.last("stresses"))
    assert np.abs(strain).max() <= RIGID_STRAIN_TOL
    assert np.abs(stress).max() <= RIGID_STRAIN_TOL * E
    # the interior nodes followed the rotation
    u = h.node_table(run.last("displacements", h.names.ALL_NODES), mesh.n_nodes)
    c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    rel = mesh.nodes - mesh.nodes.mean(axis=0)
    exact = np.column_stack([c * rel[:, 0] - s * rel[:, 1] - rel[:, 0], s * rel[:, 0] + c * rel[:, 1] - rel[:, 1], 0 * rel[:, 2]])
    assert np.abs(u - exact).max() <= 1e-6 * np.abs(exact).max()
    # halfway the prescribed motion is not rigid (displacements are ramped linearly), so strain is real there
    assert np.abs(h.ip_values(run.find("strains")[0])).max() > 1e-4
    print(f"\n{run.summary()}; largest strain {np.abs(strain).max():.2e}, largest stress {np.abs(stress).max():.2e} Pa")


def test_without_large_deformation_the_same_rotation_strains_the_body():
    _, run = run_rotation(False, "rotation_small")
    assert run.ok, run.stdout[-2000:]
    strain = h.ip_values(run.last("strains"))
    # linearised strain of a 30 degree rotation: cos(30 deg) - 1 on the two in-plane diagonals
    assert strain[:, 0] == pytest.approx(math.cos(math.radians(30.0)) - 1.0, rel=1e-5)
    assert strain[:, 1] == pytest.approx(math.cos(math.radians(30.0)) - 1.0, rel=1e-5)


def elastica_tip(alpha: float) -> tuple[float, float]:
    """Tip deflection and shortening over length of a cantilever with a dead end load, ``alpha = P L^2 / (E I)``."""

    def shoot(curvature0: float):
        return solve_ivp(lambda s, y: [y[1], -alpha * math.cos(y[0]), math.cos(y[0]), math.sin(y[0])],
                         (0.0, 1.0), [0.0, curvature0, 0.0, 0.0], rtol=1e-11, atol=1e-13)

    curvature0 = brentq(lambda k: shoot(k).y[1, -1], 0.0, alpha * 1.0001, xtol=1e-13)
    y = shoot(curvature0).y[:, -1]
    return float(y[3]), float(1.0 - y[2])


def test_elastica_solver_reproduces_published_values():
    # Mattiasson (1981), cantilever with end load: alpha = 1 and 2
    assert elastica_tip(1.0) == pytest.approx((0.30172, 0.05643), abs=2e-5)
    assert elastica_tip(2.0) == pytest.approx((0.49346, 0.16064), abs=2e-5)


@pytest.mark.parametrize("alpha", [2.0])
def test_cantilever_with_a_large_end_load_follows_the_elastica(alpha):
    length, side = 1.0, 0.05
    inertia = side**4 / 12.0
    load = alpha * E * inertia / length**2
    material = Material(name="elastic", youngs_modulus=E, poisson_ratio=0.0, density=7800.0)
    mesh = box_mesh((length, side, side), (20, 1, 1))
    x0, x1 = BOX_FACES["x0"], BOX_FACES["x1"]
    results = {}
    for large in (True, False):
        study = h.make_study("nonlinear_static", {1: material}, supports=[Fixed(faces=h.faces(x0))],
                             loads=[ForceLoad(faces=h.faces(x1), vector=(0.0, 0.0, -load))],
                             nonlinear=NonlinearOptions(large_deformation=large))
        deck = build_steps(study, mesh, {1: material})
        extra = f"*NODE PRINT, NSET={h.names.face_node_set(x1)}\nU\n"
        run = h.run_deck(h.full_deck(mesh, {1: material}, study, deck, extra_step=extra), f"cantilever_{'nlgeom' if large else 'linear'}")
        assert run.ok, run.stdout[-2000:]
        tip = run.last("displacements", h.names.face_node_set(x1)).data[:, 1:].mean(axis=0)
        results[large] = (-tip[2] / length, -tip[0] / length, run)
        reaction = run.last("total force", h.names.face_node_set(x0)).data[0]
        assert reaction[2] == pytest.approx(load, rel=1e-6)  # the support carries the whole load

    deflection, shortening = elastica_tip(alpha)
    w, u, run = results[True]
    w_lin, u_lin, _ = results[False]
    assert w == pytest.approx(deflection, rel=ELASTICA_TOL)
    assert u == pytest.approx(shortening, rel=ELASTICA_TOL)
    # the linear answer overshoots the deflection and has no shortening at all
    assert w_lin == pytest.approx(alpha / 3.0, rel=ELASTICA_TOL)
    assert w < w_lin and abs(u_lin) < 1e-3 * u
    print(f"\n{run.summary()}; w/L {w:.5f} (elastica {deflection:.5f}, linear {w_lin:.5f}), "
          f"u/L {u:.5f} (elastica {shortening:.5f})")
