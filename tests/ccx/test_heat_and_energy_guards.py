"""What CalculiX would get wrong without a word: several films on one face, a body without a way for its heat, an unstable run.

Also that a run says which limits it converged to, and that ``supported`` gives the refusal of a run before it.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq
from test_new_inputs import ALU, SMALL, X0, X1, Y1, K, close, ids, study

from fea.ccx.bc import one_film_per_face
from fea.ccx.solve import refusals
from fea.core.errors import InputError, NotSupportedError
from fea.core.mesh import Mesh
from fea.core.study import Convection, Radiation
from fea.core.testing import box_mesh
from fea.studies.run import run_study, supported

SIGMA = 5.670374419e-8
L = 0.1
HOT = {"kind": "fixed_temperature", "faces": ids(X0), "temperature": 300.0}
FIX = {"kind": "fixed", "faces": ids(X0)}


def film(h, around, *on):
    return {"kind": "convection", "faces": ids(*(on or (X1,))), "coefficient": h, "ambient_temperature": around}


def glow(e, around, **more):
    return {"kind": "radiation", "faces": ids(X1), "emissivity": e, "ambient_temperature": around, **more}


def end_temperature(thermal, mesh=None):
    mesh = box_mesh((L, 0.02, 0.02), (4, 1, 1)) if mesh is None else mesh
    T = run_study(mesh, study("thermal", thermal=[HOT, *thermal]), {1: ALU}, backend="ccx", confidence=False).steps[-1].node_fields["temperature"]
    return T[mesh.face_nodes(X1)]


# ------------------------------------------------------------------------------------ several films on one face
@pytest.mark.ccx
def test_two_films_on_one_face_both_act():
    """A bar at 300 K at one end, two films at the other: ``k (T - 300) / L + h1 (T - T1) + h2 (T - T2) = 0``."""
    exact = (K / L * 300.0 + 500.0 * 400.0 + 300.0 * 500.0) / (K / L + 800.0)
    close(end_temperature([film(500.0, 400.0), film(300.0, 500.0)]), exact, 1e-9)


@pytest.mark.ccx
def test_two_radiation_conditions_on_one_face_both_act():
    """The same with ``e sigma (T^4 - T_i^4)``, one with a view factor; the emissivities add up to more than 1."""
    second = 1.0 / ((1.0 - 0.9) / 0.9 + 1.0 / 0.8)
    exact = brentq(lambda T: K / L * (T - 300.0) + SIGMA * (0.5 * (T**4 - 700.0**4) + second * (T**4 - 900.0**4)), 300.0, 900.0)
    assert 0.5 + second > 1.0
    close(end_temperature([glow(0.5, 700.0), glow(0.9, 900.0, view_factor=0.8)]), exact, 1e-7)


def test_only_the_faces_with_several_films_are_rewritten():
    conditions = study("thermal", thermal=[HOT, film(10.0, 300.0, X1, Y1), film(30.0, 400.0, X1), glow(0.5, 300.0), film(0.0, 350.0, Y1)]).thermal
    out = one_film_per_face(conditions)
    films = {f: c for c in out if isinstance(c, Convection) for f in c.faces.ids}
    assert (films[X1].coefficient, films[X1].ambient_temperature) == (40.0, pytest.approx(375.0))
    assert (films[Y1].coefficient, films[Y1].ambient_temperature) == (10.0, pytest.approx(300.0))
    assert sum(isinstance(c, Convection) for c in out) == 2 and [c for c in out if isinstance(c, Radiation)] == [conditions[3]]
    assert one_film_per_face(conditions[:2]) == list(conditions[:2])


# ------------------------------------------------------------------------------------ no way for the heat
@pytest.mark.ccx
def test_a_body_without_a_way_for_its_heat_is_refused():
    """Two separate boxes, only one of them cooled: CalculiX alone gives the other its start temperature back."""
    one = box_mesh((L, 0.02, 0.02), (2, 1, 1))
    n, t = one.n_nodes, one.n_tets
    two = Mesh(nodes=np.vstack([one.nodes, one.nodes + [0, 0, 0.05]]), tets=np.vstack([one.tets, one.tets + n]), tet_body=np.repeat([1, 2], t),
               tris=np.vstack([one.tris, one.tris + n]), tri_face=np.concatenate([one.tri_face, one.tri_face + 6]),
               tri_tet=np.concatenate([one.tri_tet, one.tri_tet + t]), tri_local=np.concatenate([one.tri_local, one.tri_local]))
    heated = {"kind": "internal_heat", "bodies": ids(2), "power": 5.0}
    both = [{"material": ALU.model_dump(), "bodies": ids(1, 2)}]
    for thermal in ([HOT, heated], [HOT, heated, film(0.0, 300.0, X1 + 6)]):  # a film with coefficient 0 takes no heat
        for backend in ("ccx", "inhouse"):
            with pytest.raises(InputError, match=r"not determined on bodies \[2\]") as caught:
                run_study(two, study("thermal", materials=both, thermal=thermal), {1: ALU, 2: ALU}, backend=backend, confidence=False)
            assert caught.value.code == "unanchored_thermal"
    cooled = study("thermal", materials=both, thermal=[HOT, heated, film(50.0, 300.0, X1 + 6)])
    T = run_study(two, cooled, {1: ALU, 2: ALU}, backend="ccx", confidence=False).steps[-1].node_fields["temperature"]
    assert T[n:].min() > 300.0 + 5.0 / (50.0 * 0.02**2) - 1e-3  # at the film: power over h A


# ------------------------------------------------------------------------------------ dynamic runs
def shaken(scheme="explicit", alpha=0.0, loads=(), speed=None, **more):
    start = {} if speed is None else {"initial_velocity": [{"bodies": ids(1), "velocity": speed}]}
    spec = study("dynamic", supports=[FIX], loads=list(loads), nonlinear={**SMALL, **more},
                 transient={"duration": 4e-5, "scheme": scheme, "rayleigh_alpha": alpha}, **start)
    return run_study(box_mesh((L, 0.02, 0.02), (2, 1, 1)), spec, {1: ALU}, backend="ccx", confidence=False)


def energy(result):
    return next(c for c in result.checks if c.name == "energy_growth")


PULL = {"kind": "force", "faces": ids(X1), "vector": [2000.0, 0.0, -500.0]}


@pytest.mark.ccx
@pytest.mark.filterwarnings("ignore:overflow")
def test_an_unstable_explicit_run_fails_a_check():
    """Damping far above what the explicit step carries: before, 3.45e159 m came back with every check green."""
    assert energy(shaken(alpha=1e7, loads=[PULL])).status == "fail"


@pytest.mark.ccx
@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
def test_a_sound_dynamic_run_passes_the_energy_check(scheme):
    """With a start speed alone the bound is the start energy, and nothing takes any out: the ratio is just below 1."""
    pushed, moving = energy(shaken(scheme, loads=[PULL])), energy(shaken(scheme, speed=[0.0, 0.0, 3.0]))
    assert pushed.status == moving.status == "pass"
    assert 0.8 < moving.value < 1.05 and pushed.value < 1.0


@pytest.mark.ccx
def test_the_limits_a_run_converged_to_are_recorded():
    plain = shaken("implicit", loads=[PULL]).provenance.convergence
    assert (plain["residual_tolerance"], plain["correction_tolerance"], plain["max_iterations"]) == (0.005, 0.01, 16)  # CalculiX's own
    asked = shaken("implicit", loads=[PULL], residual_tolerance=1e-6, max_iterations=12).provenance.convergence
    assert (asked["residual_tolerance"], asked["correction_tolerance"], asked["max_iterations"]) == (1e-6, 0.01, 12)
    assert shaken(loads=[PULL]).provenance.convergence is None  # explicit: nothing is iterated


# ------------------------------------------------------------------------------------ asked before the run
def test_supported_gives_the_refusal_of_the_run():
    warm = {"kind": "temperature_linear", "bodies": ids(1), "temperature": 320.0}
    event = {"transient": {"duration": 1.0}, "supports": [FIX]}
    for spec, word in ((study("nonlinear_static", supports=[FIX], nonlinear={"arc_length": True}), "arc-length"),
                       (study("dynamic", rigid_walls=[{"point": [0, 0, 0], "normal": [0, 0, 1]}], **event), "a rigid wall"),
                       (study("buckling", supports=[FIX], loads=[warm]), "no thermal loads in a buckling study")):
        assert any(word in text for text in refusals(spec)), refusals(spec)
        cell = supported(spec)[spec.type.value]["ccx"]
        assert cell.status == "no" and word in cell.reason
        with pytest.raises(NotSupportedError, match=word):
            run_study(box_mesh(), spec, {1: ALU}, backend="ccx", confidence=False)
    fine = study(supports=[FIX], loads=[warm])
    assert refusals(fine) == [] and {c.status for c in supported(fine)["static"].values()} == {"yes"}
