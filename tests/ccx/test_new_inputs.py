"""Moment, edge support, temperature field, start velocity and view factor in CalculiX decks.

Each is checked against a closed form and against the in-house matrices on the same mesh. The states in the first group
are quadratic in the coordinates, which straight-sided elements hold exactly, so no mesh error enters.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_solve_linear import THREADS, run_dir

from fea.ccx import run_ccx_study
from fea.ccx.bc import initial_velocity_cards, temperatures_as_field
from fea.ccx.steps_nonlinear import build_steps, nonlinear_controls, refused_inputs
from fea.core.errors import InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.study import StudySpec
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import loads
from fea.fem.assembly import assemble_stiffness
from fea.fem.recovery import strain_stress_ip
from fea.studies.run import run_study

E, NU, ALPHA, RHO, K, T_REF = 70e9, 0.33, 23e-6, 2700.0, 160.0, 293.15
ALU = Material(name="alu", youngs_modulus=E, poisson_ratio=NU, density=RHO, thermal_expansion=ALPHA, conductivity=K, specific_heat=900.0)
X0, X1, Y0, Y1, Z0, Z1 = (BOX_FACES[k] for k in ("x0", "x1", "y0", "y1", "z0", "z1"))
#: CalculiX displacements come with 11 digits (JSON), stresses at the nodes with 6 (.frd), at the points with 7 (.dat).
TOL_U, TOL_FRD, TOL_IP = 1e-7, 3e-5, 1e-5
#: Rod that starts with a uniform speed, tip against the travelling-wave solution at the first peak.
WAVE_TOL = 2e-2
SMALL = {"large_deformation": False, "plasticity": False}


def ids(*n):
    return {"by": "id", "ids": list(n)}


def held(face, **components):
    return {"kind": "displacement", "faces": ids(face), **components}


def edge(a, b, **more):
    return {"kind": "edge_displacement", "edges": {"faces_a": ids(a), "faces_b": ids(b)}, **more}


def study(kind="static", material=ALU, **changes) -> StudySpec:
    base = {"name": "s", "type": kind, "materials": [{"material": material.model_dump(), "bodies": ids(1)}], "reference_temperature": T_REF}
    return StudySpec.model_validate({**base, **changes})


def solve(mesh, spec, name, material=ALU, **more):
    return run_ccx_study(mesh, spec, {1: material}, workdir=run_dir(f"new_{name}"), threads=THREADS, keep_files=False, **more)


def close(actual, exact, tol, scale=None):
    exact = np.asarray(exact, dtype=float)
    error = np.abs(np.asarray(actual) - exact).max() / (np.abs(exact).max() if scale is None else scale)
    print(f"[measured] {error:.2e} (limit {tol:.0e})")
    assert error < tol


def closest(result, field="displacement"):
    return result.steps[-1].node_fields[field]


#: Every side but the free ones held along its normal, for a bar that can only strain along x.
SLEEVE = [held(X0, ux=0), held(X1, ux=0), held(Y0, uy=0), held(Y1, uy=0), held(Z0, uz=0), held(Z1, uz=0)]


# ---------------------------------------------------------------------------------------------- closed forms
@pytest.mark.ccx
def test_moment_and_edge_support_bend_a_beam_exactly():
    """Pure bending without lateral contraction: ``u = k (x z, 0, -x^2/2)`` with z from mid height, ``k = M / (E I)``."""
    L, b, h, M = 0.2, 0.02, 0.03, 50.0
    mesh, soft = box_mesh((L, b, h), (6, 2, 2)), ALU.model_copy(update={"poisson_ratio": 0.0})
    spec = study(material=soft, supports=[held(X0, ux=0), edge(X0, Z0, uz=0), held(Y0, uy=0)],
                 loads=[{"kind": "moment", "faces": ids(X1), "vector": [0, M, 0]}])
    result = solve(mesh, spec, "bending", soft)
    x, _, z = mesh.nodes.T
    k = M / (E * b * h**3 / 12)
    exact = k * np.column_stack([x * (z - h / 2), 0 * x, -(x**2) / 2])
    close(closest(result), exact, TOL_U)
    force, moment = loads.resultant(mesh, closest(result, "reaction_force").ravel())
    assert np.abs(force).max() < 1e-5 * M / h
    close(moment, [0, -M, 0], 1e-5)


@pytest.mark.ccx
def test_linear_temperature_in_a_sleeve_is_the_closed_form():
    """Bar held on all six sides, ``T - T_ref = t0 + g x``: one strain, along x, that evens out the stress along x."""
    L, t0, g = 0.4, 20.0, 150.0
    mesh = box_mesh((L, 0.1, 0.1), (4, 1, 1))
    spec = study(supports=SLEEVE, loads=[{"kind": "temperature_linear", "point": [0, 0, 0], "temperature": T_REF + t0, "gradient": [g, 0, 0]}])
    result = solve(mesh, spec, "sleeve")
    x = mesh.nodes[:, 0]
    close(closest(result)[:, 0], ALPHA * (1 + NU) / (1 - NU) * g * (x**2 - L * x) / 2, TOL_U)
    lam, mu = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
    strain, free = ALPHA * (1 + NU) / (1 - NU) * g * (x - L / 2), (3 * lam + 2 * mu) * ALPHA * (t0 + g * x)
    zero = 0 * x
    exact = np.column_stack([(lam + 2 * mu) * strain - free, lam * strain - free, lam * strain - free, zero, zero, zero])
    close(closest(result, "stress"), exact, TOL_FRD)


@pytest.mark.ccx
def test_radiation_with_a_view_factor_is_the_scalar_equation_and_agrees_in_house():
    """Slab held at T1 on one side; the other sees surroundings at Ta with share F, and for the rest faces just like itself.

    With J the heat leaving the face and G the heat arriving, per area: ``G = F s Ta^4 + (1 - F) J`` and
    ``J = e s T^4 + (1 - e) G``. What is lost, ``J - G``, comes through the slab: ``k (T1 - T) / L``. The plain product
    ``e F`` in place of this balance would give 12.7 K more here.
    """
    L, k, T1, Ta, eps, F = 0.1, 2.0, 900.0, 300.0, 0.8, 0.35
    slab = ALU.model_copy(update={"conductivity": k})
    mesh = box_mesh((L, 0.02, 0.02), (4, 1, 1))
    spec = study("thermal", slab, thermal=[{"kind": "fixed_temperature", "faces": ids(X0), "temperature": T1},
                                           {"kind": "radiation", "faces": ids(X1), "emissivity": eps, "ambient_temperature": Ta, "view_factor": F}])
    low, high, s = Ta, T1, 5.670374419e-8
    for _ in range(100):
        T = 0.5 * (low + high)
        J, G = np.linalg.solve([[1.0, -(1.0 - eps)], [-(1.0 - F), 1.0]], [eps * s * T**4, F * s * Ta**4])
        low, high = (T, high) if k * (T1 - T) / L > J - G else (low, T)
    exact = T1 + (T - T1) * mesh.nodes[:, 0] / L
    ours = run_study(mesh, spec.model_copy(update={"solver": spec.solver.model_copy(update={"device": "cpu"})}), {1: slab}, confidence=False)
    close(closest(ours, "temperature"), exact, 1e-6)
    close(closest(solve(mesh, spec, "view_factor", slab), "temperature"), exact, 1e-6)


@pytest.mark.ccx
def test_start_velocity_of_a_free_body_and_of_a_held_rod():
    """Free body: ``u = (v + w x r) t`` in small rotations. Rod held at one end: its tip stops at ``v L / c`` when the wave is back."""
    v, w, about, t = np.array([3.0, -1.0, 2.0]), np.array([5.0, 7.0, -4.0]), np.array([0.1, 0.0, 0.2]), 1e-4
    mesh = box_mesh((0.1, 0.05, 0.05), (2, 1, 1))
    spec = study("dynamic", nonlinear=SMALL, transient={"duration": t, "initial_increment": t / 10, "output_interval": t},
                 initial_velocity=[{"velocity": v.tolist(), "angular_velocity": w.tolist(), "about": about.tolist()}])
    close(closest(solve(mesh, spec, "free_flight")), (v + np.cross(w, mesh.nodes - about)) * t, 1e-5)

    L, speed, soft = 0.2, 2.0, ALU.model_copy(update={"poisson_ratio": 0.0})
    rod, c = box_mesh((L, 0.01, 0.01), (20, 1, 1)), np.sqrt(E / RHO)
    spec = study("dynamic", soft, nonlinear=SMALL, supports=[held(X0, ux=0), held(Y0, uy=0), held(Z0, uz=0)],
                 transient={"duration": L / c, "initial_increment": L / c / 100, "output_interval": L / c},
                 initial_velocity=[{"velocity": [speed, 0, 0]}])
    tip = closest(solve(rod, spec, "rod", soft))[rod.face_nodes(X1), 0]
    close(tip, np.full(tip.size, speed * L / c), WAVE_TOL)


# -------------------------------------------------------------------------------- in-house on the same mesh
@pytest.mark.ccx
def test_moment_and_edges_agree_with_the_in_house_solution():
    mesh = box_mesh((0.2, 0.03, 0.02), (6, 2, 2))
    spec = study(supports=[{"kind": "fixed", "faces": ids(X0)}, edge(X1, Z0, uy=0, uz=1e-5)], solver={"device": "cpu"},
                 loads=[{"kind": "moment", "faces": ids(X1), "vector": [4.0, -20.0, 9.0]}, {"kind": "moment", "faces": ids(Y1, Z1), "vector": [0, 3.0, 0]}])
    ours, theirs = run_study(mesh, spec, {1: ALU}, confidence=False), solve(mesh, spec, "both")
    close(closest(theirs), closest(ours), TOL_U)
    close(closest(theirs, "reaction_force"), closest(ours, "reaction_force"), 1e-5)
    for result in (ours, theirs):
        assert not [c.name for c in result.checks if c.status == "fail"]


@pytest.mark.ccx
def test_stored_temperatures_agree_with_the_in_house_matrices():
    """A curved temperature field from a stored result plus a uniform change: CalculiX against ``K u = f`` of our own load."""
    mesh = box_mesh((0.2, 0.05, 0.05), (4, 2, 2))
    x, y, z = mesh.nodes.T
    stored = {"r1": 350.0 + 900.0 * x * (0.3 - x) + 400.0 * y * z}
    spec = study(supports=[{"kind": "fixed", "faces": ids(X0)}],
                 loads=[{"kind": "temperature_result", "result_id": "r1"}, {"kind": "temperature_change", "delta": 12.0}])
    result = solve(mesh, spec, "stored", temperatures=stored)
    change = stored["r1"] - T_REF + 12.0
    close(loads.temperature_change_field(mesh, spec, stored=stored) + 12.0, change, 1e-12)
    f = loads.assemble_loads(mesh, spec, {1: ALU}, load_field_change=change - 12.0)
    stiffness, free = assemble_stiffness(mesh, {1: ALU}), np.repeat(x > 0, 3)
    from scipy.sparse.linalg import spsolve

    u = np.zeros(mesh.n_dof)
    u[free] = spsolve(stiffness[free][:, free].tocsc(), f[free])
    close(closest(result), u.reshape(-1, 3), TOL_U)
    _, stress = strain_stress_ip(mesh, {1: ALU}, u, delta_t_nodal=change)
    close(result.steps[-1].elem_fields["stress_ip"], stress, TOL_IP)
    with pytest.raises(InputError, match="r1"):
        solve(mesh, spec, "stored_missing")


@pytest.mark.ccx
@pytest.mark.parametrize("nonlinear", [SMALL, {"large_deformation": True, "plasticity": False}])
def test_a_temperature_field_follows_its_history(nonlinear):
    """Nodes with different changes under one amplitude: at half time, a quarter of the load gives a quarter of the answer."""
    mesh, L, g = box_mesh((0.4, 0.1, 0.1), (4, 1, 1)), 0.4, 150.0
    spec = study("quasi_static", supports=SLEEVE, nonlinear=nonlinear, transient={"duration": 2.0, "output_interval": 1.0},
                 amplitudes=[{"name": "a", "points": [[0, 0], [1, 0.25], [2, 1]]}],
                 loads=[{"kind": "temperature_linear", "temperature": T_REF + 20.0, "gradient": [g, 0, 0], "amplitude": "a"}])
    result = solve(mesh, spec, f"history_{nonlinear['large_deformation']}")
    x = mesh.nodes[:, 0]
    exact = ALPHA * (1 + NU) / (1 - NU) * g * (x**2 - L * x) / 2
    assert [s.value for s in result.steps] == pytest.approx([1.0, 2.0])
    # with large deformation the strain measure adds terms of the size of the strain itself (6e-3 here)
    for step, factor in zip(result.steps, (0.25, 1.0), strict=True):
        close(step.node_fields["displacement"][:, 0], factor * exact, 2e-2 if nonlinear["large_deformation"] else TOL_U)


# --------------------------------------------------------------------------------- what is written and refused
def test_one_card_per_temperature_and_one_history():
    mesh = box_mesh((1, 1, 1), (1, 1, 1))
    uniform = {"kind": "temperature_change", "delta": 5.0}
    assert not temperatures_as_field(study(loads=[uniform]))
    assert temperatures_as_field(study(loads=[uniform, uniform]))  # a second card would replace the first one
    spec = study("quasi_static", loads=[uniform, {**uniform, "amplitude": "a"}], amplitudes=[{"name": "a", "points": [[0, 0], [1, 1]]}],
                 supports=[{"kind": "fixed", "faces": ids(X0)}], transient={"duration": 1.0})
    with pytest.raises(NotSupportedError, match="one history"):
        build_steps(spec, mesh, {1: ALU})


def test_a_held_direction_does_not_start_moving():
    mesh = box_mesh((1, 1, 1), (1, 1, 1))
    spec = study("dynamic", supports=[held(X0, ux=0)], transient={"duration": 1.0}, initial_velocity=[{"velocity": [1.0, 2.0, 0.0]}])
    rows = [line.split(", ") for line in initial_velocity_cards(spec, mesh, {1: ALU}).model.splitlines()[1:]]
    along = {int(n) - 1 for n, k, _ in rows if k == "1"}
    assert along == set(range(mesh.n_nodes)) - set(mesh.face_nodes(X0).tolist()) and {k for _, k, _ in rows} == {"1", "2"}


def test_typed_controls_write_what_the_named_extras_write():
    mesh, base = box_mesh((1, 1, 1), (1, 1, 1)), {"supports": [{"kind": "fixed", "faces": ids(X0)}]}
    values = {"residual_tolerance": 1e-4, "correction_tolerance": 1e-3, "max_iterations": 30}
    typed = study("nonlinear_static", nonlinear=values, **base)
    named = study("nonlinear_static", solver={"extra": {f"ccx_{k}": v for k, v in values.items()}}, **base)
    assert nonlinear_controls(typed) == nonlinear_controls(named)
    assert build_steps(typed, mesh, {1: ALU}).text == build_steps(named, mesh, {1: ALU}).text != build_steps(study("nonlinear_static", **base), mesh, {1: ALU}).text


@pytest.mark.ccx
def test_the_iteration_limit_is_kept():
    """CalculiX looks at its limit only from a certain iteration on: with the default of that, 2 was asked for and 4 were done."""
    mesh, most = box_mesh((0.1, 0.02, 0.02), (5, 1, 1)), {}
    for limit in (None, 2):
        spec = study("nonlinear_static", supports=[{"kind": "fixed", "faces": ids(X0)}], loads=[{"kind": "force", "faces": ids(X1), "vector": [0, 0, -3000.0]}],
                     nonlinear={"large_deformation": True, "plasticity": False, "residual_tolerance": 1e-9, "max_iterations": limit})
        folder = run_dir(f"new_limit_{limit}")
        run_ccx_study(mesh, spec, {1: ALU}, workdir=folder, threads=THREADS)
        rows = [line.split() for line in next(folder.rglob("*.sta")).read_text().splitlines()]
        most[limit] = max(int(r[3]) for r in rows if len(r) == 7 and r[0].isdigit())
    assert most[None] > 2 and most[2] == 2


PRESSURE = [{"kind": "pressure", "faces": ids(X1), "magnitude": 1.0}]
MOMENT = [{"kind": "moment", "faces": ids(X1), "vector": [1.0, 0, 0]}]


@pytest.mark.parametrize(("nonlinear", "acting", "word"), [
    ({"arc_length": True}, [], "arc-length"),
    ({"load_stiffness": "none"}, [], "load_stiffness"),
    ({"pressure": "dead", "large_deformation": True}, PRESSURE, "follows the deformed face"),
    ({"pressure": "follower", "large_deformation": False}, PRESSURE, "stays on the undeformed face"),
    ({"large_deformation": True}, MOMENT, "would not turn"),
    ({"pressure": "follower", "large_deformation": True}, PRESSURE, None),
    ({"pressure": "dead", "large_deformation": False}, PRESSURE, None),
    ({"large_deformation": False}, MOMENT, None),
])
def test_what_calculix_cannot_do_is_refused(nonlinear, acting, word):
    spec = study("nonlinear_static", nonlinear=nonlinear, loads=acting, supports=[{"kind": "fixed", "faces": ids(X0)}])
    if word is None:
        assert not refused_inputs(spec)
        return
    with pytest.raises(NotSupportedError, match=word) as caught:
        build_steps(spec, box_mesh((1, 1, 1), (1, 1, 1)), {1: ALU})
    assert caught.value.code == "ccx_input_not_supported"


@pytest.mark.parametrize("asked", [{"rigid_walls": [{"name": "w", "point": [0, 0, -1], "normal": [0, 0, 1]}]}, {"general_contact": {"friction": 0.1}}])
def test_walls_and_general_contact_are_refused_before_a_deck_is_written(asked, tmp_path):
    with pytest.raises(NotSupportedError) as caught:
        run_ccx_study(box_mesh(), study("dynamic", transient={"duration": 1.0}, **asked), {1: ALU}, workdir=tmp_path / "w")
    assert caught.value.code == "input_not_supported" and not (tmp_path / "w").exists()
