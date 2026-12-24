"""``run_ccx_study`` on closed-form cases: every linear study type, asserted on the returned ``ResultSet``.

Each test goes through ``run_ccx_study`` only (deck, run and reading are its business) with 4 threads on a
small ``box_mesh``. Tolerances follow the source of each number, which the result records per field in
``ResultStep.meta["sources"]``: MultiSolver JSON 11 digits, ``.dat`` 7 digits, ``.frd`` 6 digits (and
CalculiX's nodal extrapolation, 0.99999 times the integration-point value on a uniform field).
"""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

import numpy as np
import psutil
import pytest

from fea.ccx import run_ccx_study
from fea.core.config import settings
from fea.core.geometry import FacesById
from fea.core.materials import get_material
from fea.core.mesh import Mesh
from fea.core.results import Check, ResultSet
from fea.core.study import (
    Convection,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    HeatFluxLoad,
    InternalHeat,
    MaterialAssignment,
    PressureLoad,
    StudySpec,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem.loads import assemble_loads, force_vector, gravity_vector, pressure_vector, resultant
from fea.fem.recovery import strain_stress_ip
from fea.results.query import face_resultant
from fea.verify import analytic

pytestmark = pytest.mark.ccx

THREADS = 4
RUN_ROOT = settings().root / "scratch" / "integ_ccx" / "runs"
STEEL = get_material("steel")
E, NU, RHO = STEEL.youngs_modulus, STEEL.poisson_ratio, STEEL.density
ALPHA, K = STEEL.thermal_expansion, STEEL.conductivity
#: Relative tolerance for numbers read from the MultiSolver JSON (11 significant digits).
TOL_JSON = 1e-8
#: Relative tolerance for numbers read from the .dat file (7 significant digits).
TOL_DAT = 1e-6
#: Relative tolerance for nodal fields from the .frd file (6 digits, and the 0.99999 extrapolation factor).
TOL_FRD = 2e-5


# ================================================================================== helpers
def _own_run_root() -> Path:
    """This test process's folder under scratch/integ_ccx/runs; the folders of ended test processes are removed.

    One folder per process: several test runs at once (more than one agent works on this machine) would
    otherwise delete each other's files in the middle of a run. The folder stays after the run for inspection
    until the next test process starts.
    """
    if RUN_ROOT.is_dir():
        for old in RUN_ROOT.glob(f"{RUN_PREFIX}*"):
            pid = old.name.removeprefix(RUN_PREFIX)
            if pid.isdigit() and not psutil.pid_exists(int(pid)):
                shutil.rmtree(old, ignore_errors=True)
    return RUN_ROOT / f"{RUN_PREFIX}{os.getpid()}"


RUN_PREFIX = "pid_"
OWN_RUN_ROOT = _own_run_root()


def run_dir(name: str) -> Path:
    """A fresh work folder for one run, under this test process's own folder (see ``_own_run_root``)."""
    path = OWN_RUN_ROOT / name
    if path.exists():
        shutil.rmtree(path)
    return path


def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def study(type_: str, **kw) -> StudySpec:
    return StudySpec(name="t", type=type_, materials=[MaterialAssignment(material=kw.pop("material", STEEL))], **kw)


def solve(spec: StudySpec, mesh: Mesh, name: str, **kw) -> ResultSet:
    kw.setdefault("threads", THREADS)
    return run_ccx_study(mesh, spec, kw.pop("materials", None), workdir=run_dir(name), **kw)


def check(result: ResultSet, name: str) -> Check:
    found = [c for c in result.checks if c.name == name]
    assert len(found) == 1, f"expected one '{name}' check, got {[c.name for c in result.checks]}"
    return found[0]


def assert_close(actual, expected, rel: float, scale: float | None = None, what: str = "") -> float:
    """Assert ``|actual - expected| <= rel * scale`` everywhere; returns the measured relative error."""
    actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    scale = float(np.abs(expected).max()) if scale is None else scale
    err = float(np.abs(actual - expected).max()) / scale
    print(f"[measured] {what}: relative error {err:.2e} (tolerance {rel:.0e})")
    assert err <= rel, f"{what}: relative error {err:.3e} > {rel:.1e}"
    return err


def voigt(t: np.ndarray) -> np.ndarray:
    """A symmetric 3x3 tensor in the contract order xx, yy, zz, xy, yz, zx."""
    return np.array([t[0, 0], t[1, 1], t[2, 2], t[0, 1], t[1, 2], t[2, 0]])


def rotation() -> np.ndarray:
    a, b, c = 0.4, -0.7, 1.1
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def only_static_step(result: ResultSet):
    assert [s.kind for s in result.steps] == ["static"]
    step = result.steps[0]
    assert step.index == 0 and step.value == 1.0
    return step


def free_of_supports(mesh: Mesh, *keys: str) -> np.ndarray:
    held = mesh.face_nodes([BOX_FACES[k] for k in keys])
    return np.setdiff1d(np.arange(mesh.n_nodes), held)


# =================================================================================== static
L, B, H = 2.0, 0.5, 0.4  # bar along x
BAR = dict(size=(L, B, H), divisions=(4, 1, 1))
SLIDE = [Frictionless(faces=faces("x0")), Frictionless(faces=faces("y0")), Frictionless(faces=faces("z0"))]


def _uniaxial(result: ResultSet, mesh: Mesh, sigma: float) -> None:
    """Uniform stress ``sigma`` along x in a bar sliding on x0, y0 and z0."""
    step = only_static_step(result)
    n = mesh.n_nodes
    x = mesh.nodes
    u = np.column_stack([x[:, 0], -NU * x[:, 1], -NU * x[:, 2]]) * sigma / E
    assert step.meta["sources"]["displacement"] == "json"
    assert_close(step.node_fields["displacement"], u, TOL_JSON, what="displacement (JSON)")
    s6 = np.array([sigma, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert step.meta["sources"]["stress_ip"] == "dat"
    assert_close(step.elem_fields["stress_ip"], np.broadcast_to(s6, (mesh.n_tets, 4, 6)), TOL_DAT, scale=abs(sigma),
                 what="stress at the integration points (.dat)")
    assert_close(step.node_fields["stress"], np.broadcast_to(s6, (n, 6)), TOL_FRD, scale=abs(sigma),
                 what="nodal stress (.frd)")
    e6 = np.array([1.0, -NU, -NU, 0.0, 0.0, 0.0]) * sigma / E
    assert_close(step.node_fields["strain"], np.broadcast_to(e6, (n, 6)), TOL_FRD, scale=abs(sigma) / E,
                 what="nodal strain (.frd)")
    assert result.summary["max_von_mises_ip"] == pytest.approx(abs(sigma), rel=TOL_DAT)
    assert result.summary["max_displacement"] == pytest.approx(float(np.linalg.norm(u, axis=1).max()), rel=TOL_JSON)


def _reaction_checks(result: ResultSet, mesh: Mesh, applied: np.ndarray, *supported: str) -> np.ndarray:
    """Reaction total is minus the applied force, nothing away from the supports, and the gate passes."""
    step = result.steps[0]
    r = step.node_fields["reaction_force"]
    assert step.meta["sources"]["reaction_force"] == "json"
    scale = float(np.linalg.norm(applied))
    assert_close(r.sum(axis=0), -applied, TOL_JSON, scale=scale, what="reaction total (JSON)")
    assert not r[free_of_supports(mesh, *supported)].any(), "reaction away from the supports"
    balance = check(result, "force_balance")
    assert balance.status == "pass" and balance.kind == "gate" and balance.value <= TOL_JSON
    assert balance.details["source"] == "json" and balance.details["digits"] == 11
    assert_close(result.summary["reaction_total"], -applied, TOL_JSON, scale=scale, what="summary reaction total")
    return r


def test_tension_by_force():
    mesh = box_mesh(**BAR)
    force = 3.0e5
    spec = study("static", supports=SLIDE, loads=[ForceLoad(faces=faces("x1"), vector=(force, 0.0, 0.0))])
    result = solve(spec, mesh, "tension_force")
    _uniaxial(result, mesh, force / (B * H))
    r = _reaction_checks(result, mesh, np.array([force, 0.0, 0.0]), "x0", "y0", "z0")
    # the whole reaction sits on the x0 face, along x
    assert_close(face_resultant(mesh, r, BOX_FACES["x0"])["force"], [-force, 0.0, 0.0], TOL_JSON, scale=force,
                 what="reaction on x0")
    assert check(result, "ccx_run").status == "pass"


def test_tension_by_pressure():
    mesh = box_mesh(**BAR)
    p = 2.0e6
    spec = study("static", supports=SLIDE, loads=[PressureLoad(faces=faces("x1"), magnitude=-p)])
    result = solve(spec, mesh, "tension_pressure")
    _uniaxial(result, mesh, p)
    _reaction_checks(result, mesh, np.array([p * B * H, 0.0, 0.0]), "x0", "y0", "z0")


def test_tension_by_prescribed_displacement():
    mesh = box_mesh(**BAR)
    delta = 1.0e-4
    sigma = E * delta / L
    spec = study("static", supports=[*SLIDE, Displacement(faces=faces("x1"), ux=delta)])
    result = solve(spec, mesh, "tension_displacement")
    _uniaxial(result, mesh, sigma)
    r = result.steps[0].node_fields["reaction_force"]
    force = sigma * B * H
    assert_close(face_resultant(mesh, r, BOX_FACES["x1"])["force"], [force, 0.0, 0.0], TOL_JSON, scale=force,
                 what="reaction on the pulled face")
    assert_close(face_resultant(mesh, r, BOX_FACES["x0"])["force"], [-force, 0.0, 0.0], TOL_JSON, scale=force,
                 what="reaction on the held face")
    assert not r[free_of_supports(mesh, "x0", "y0", "z0", "x1")].any()
    balance = check(result, "force_balance")  # no load: the two reactions cancel
    assert balance.status == "pass" and balance.value <= TOL_JSON


def test_gravity_with_a_fixed_base():
    """The reaction is the whole weight although part of the gravity load acts on the fixed nodes themselves."""
    mesh = box_mesh((0.3, 0.2, 0.5), (2, 2, 3))
    g = (0.0, 0.0, -9.80665)
    spec = study("static", supports=[Fixed(faces=faces("z0"))], loads=[Gravity(acceleration=g)])
    result = solve(spec, mesh, "gravity")
    step = only_static_step(result)
    weight = RHO * 0.3 * 0.2 * 0.5 * 9.80665
    r = _reaction_checks(result, mesh, np.array([0.0, 0.0, -weight]), "z0")
    # the same from the platform's own load vector, and the moments balance too
    f = gravity_vector(mesh, {1: STEEL}, g).reshape(-1, 3)
    total, moment = resultant(mesh, f)
    assert_close(r.sum(axis=0), -total, TOL_JSON, scale=weight, what="reaction against fea.fem.loads")
    assert_close(resultant(mesh, r)[1], -moment, TOL_JSON, scale=weight * 0.5, what="reaction moment")
    on_base = float(f[mesh.face_nodes(BOX_FACES["z0"]), 2].sum()) / total[2]
    print(f"[measured] share of the weight applied on the fixed nodes: {on_base:.4f}")
    assert on_base > 0.01, "the case must load the fixed nodes to prove the correction"
    assert np.abs(step.node_fields["displacement"][mesh.face_nodes(BOX_FACES["z0"])]).max() == 0.0


def test_load_face_sharing_an_edge_with_a_support():
    """Pressure on y1 next to the fixed face x0: the edge nodes carry load and are supported."""
    mesh = box_mesh(**BAR)
    p = 1.0e5
    spec = study("static", supports=[Fixed(faces=faces("x0"))], loads=[PressureLoad(faces=faces("y1"), magnitude=p)])
    result = solve(spec, mesh, "shared_edge")
    only_static_step(result)
    force = p * L * H  # 80 kN pushing in -y
    _reaction_checks(result, mesh, np.array([0.0, -force, 0.0]), "x0")
    f = pressure_vector(mesh, [BOX_FACES["y1"]], p).reshape(-1, 3)
    on_support = float(f[mesh.face_nodes(BOX_FACES["x0"]), 1].sum()) / -force
    print(f"[measured] share of the load applied on supported nodes: {on_support:.4f} "
          f"(a reaction that left it out would read {force * (1 - on_support):.1f} N instead of {force:.1f} N)")
    assert on_support > 0.01


def test_load_on_a_node_supported_in_another_direction():
    """A y load on nodes that slide on x0: their y force is load, not reaction (a per-direction mask)."""
    mesh = box_mesh(**BAR)
    force = 4.0e4
    spec = study("static", supports=SLIDE, loads=[ForceLoad(faces=faces("y1"), vector=(0.0, -force, 0.0))])
    result = solve(spec, mesh, "per_direction")
    r = _reaction_checks(result, mesh, np.array([0.0, -force, 0.0]), "x0", "y0", "z0")
    edge = np.intersect1d(mesh.face_nodes(BOX_FACES["x0"]), mesh.face_nodes(BOX_FACES["y1"]))
    f = force_vector(mesh, [BOX_FACES["y1"]], (0.0, -force, 0.0)).reshape(-1, 3)
    assert np.abs(f[edge, 1]).max() > 0.0, "the case must load the edge nodes"
    assert not r[edge, 1].any(), "load on a free direction of a supported node was reported as reaction"
    only_x0 = np.setdiff1d(mesh.face_nodes(BOX_FACES["x0"]),
                           np.union1d(mesh.face_nodes(BOX_FACES["y0"]), mesh.face_nodes(BOX_FACES["z0"])))
    assert not r[only_x0, 1:].any()
    assert_close(face_resultant(mesh, r, BOX_FACES["y0"])["force"], [0.0, force, 0.0], TOL_JSON, scale=force,
                 what="reaction on y0")


def test_frictionless_supports_on_rotated_faces():
    mesh = box_mesh(**BAR)
    R = rotation()
    mesh.nodes = mesh.nodes @ R.T  # every face is oblique now: the supports are equations
    p = 2.0e6
    spec = study("static", supports=SLIDE, loads=[PressureLoad(faces=faces("x1"), magnitude=-p)])
    result = solve(spec, mesh, "rotated")
    step = only_static_step(result)
    sigma = R @ np.diag([p, 0.0, 0.0]) @ R.T
    assert_close(step.elem_fields["stress_ip"], np.broadcast_to(voigt(sigma), (mesh.n_tets, 4, 6)), TOL_DAT, scale=p,
                 what="rotated stress")
    eps = R @ np.diag([1.0, -NU, -NU]) @ R.T * p / E
    assert_close(step.node_fields["displacement"], mesh.nodes @ eps.T, TOL_JSON, what="rotated displacement")
    pull = p * B * H * R[:, 0]
    r = _reaction_checks(result, mesh, pull, "x0", "y0", "z0")
    assert_close(face_resultant(mesh, r, BOX_FACES["x0"])["force"], -pull, TOL_JSON, scale=p * B * H,
                 what="reaction on the oblique face")
    # a node inside the x0 face is held along the face normal only
    inside = np.setdiff1d(mesh.face_nodes(BOX_FACES["x0"]),
                          np.union1d(mesh.face_nodes(BOX_FACES["y0"]), mesh.face_nodes(BOX_FACES["z0"])))
    tangential = r[inside] - np.outer(r[inside] @ R[:, 0], R[:, 0])
    assert np.abs(tangential).max() <= TOL_JSON * p * B * H
    assert any("oblique" in note for note in result.provenance.notes)


def test_reaction_is_minus_the_inhouse_load_resultant():
    """Pressure next to the support, an oblique force and gravity together, against ``fea.fem.loads``."""
    mesh = box_mesh((1.0, 0.1, 0.2), (6, 1, 2))
    spec = study("static", supports=[Fixed(faces=faces("x0"))],
                 loads=[PressureLoad(faces=faces("y1"), magnitude=3.0e4),
                        ForceLoad(faces=faces("x1"), vector=(150.0, -80.0, 220.0)), Gravity()])
    result = solve(spec, mesh, "combined_loads")
    r = only_static_step(result).node_fields["reaction_force"]
    total, moment = resultant(mesh, assemble_loads(mesh, spec, {1: STEEL}))
    scale = float(np.linalg.norm(total))
    assert_close(r.sum(axis=0), -total, TOL_JSON, scale=scale, what="reaction total against assemble_loads")
    assert_close(resultant(mesh, r)[1], -moment, TOL_JSON, scale=float(np.linalg.norm(moment)),
                 what="reaction moment against assemble_loads")
    assert not r[free_of_supports(mesh, "x0")].any()
    assert check(result, "force_balance").status == "pass"


def test_stress_ip_is_the_inhouse_recovery_of_the_returned_displacement():
    """Bending, so the stress varies: ``stress_ip`` equals ``strain_stress_ip`` of CalculiX's displacement."""
    mesh = box_mesh((1.0, 0.1, 0.2), (6, 1, 2))
    spec = study("static", supports=[Fixed(faces=faces("x0"))],
                 loads=[PressureLoad(faces=faces("z1"), magnitude=2.0e4), Gravity()])
    result = solve(spec, mesh, "recovery")
    step = only_static_step(result)
    assert step.meta["sources"]["displacement"] == "json" and step.meta["sources"]["stress_ip"] == "dat"
    _, stress = strain_stress_ip(mesh, {1: STEEL}, step.node_fields["displacement"])
    got = step.elem_fields["stress_ip"]
    assert got.shape == stress.shape == (mesh.n_tets, 4, 6)
    assert float(np.abs(stress).max()) > 1.0e6  # a real stress field, not a patch test
    assert_close(got, stress, TOL_DAT, what="stress_ip against fea.fem.recovery (.dat precision)")


# ================================================================================ frequency
#: Cantilever frequencies against beam theory. Measured on this mesh (20 x 2 x 2 cells): the first pair is
#: +0.36 % and +0.40 % against Euler-Bernoulli (+0.56 %, +0.60 % against Timoshenko), the second pair
#: -0.75 % and -0.69 % (+0.60 %, +0.67 %). The solid is stiffer than a beam at the clamp (the section
#: cannot contract there) and the mesh has two cells through the thickness.
MODAL_TOL = 0.01


def test_modal_cantilever():
    length, h = 1.0, 0.05
    mesh = box_mesh((length, h, h), (20, 2, 2))
    spec = study("modal", supports=[Fixed(faces=faces("x0"))], modal={"n_modes": 4})
    result = solve(spec, mesh, "modal")
    assert [s.kind for s in result.steps] == ["mode"] * 4
    f = np.array([s.value for s in result.steps])
    assert np.all(np.diff(f) >= 0.0) and result.summary["frequencies_hz"] == pytest.approx(f.tolist())
    inertia, area = h**4 / 12.0, h * h
    slender = analytic.beam_frequencies(length, E, inertia, area, RHO, n_modes=2)
    shear = analytic.shear_correction_factor("rectangle", NU) * STEEL.shear_modulus * area
    thick = analytic.beam_frequencies(length, E, inertia, area, RHO, n_modes=2, shear_stiffness=shear)
    # the square section bends the same way about y and z: modes come in pairs
    for pair, key in ((f[:2], "f1"), (f[2:], "f2")):
        for value in pair:
            off_slender, off_thick = value / slender[key] - 1.0, value / thick[key] - 1.0
            print(f"[measured] {key}: {value:.4f} Hz, Euler-Bernoulli {slender[key]:.4f} ({off_slender:+.3%}), "
                  f"Timoshenko {thick[key]:.4f} ({off_thick:+.3%})")
            assert abs(off_slender) < MODAL_TOL, f"{key} {value:.3f} Hz against beam theory {slender[key]:.3f} Hz"
            assert abs(off_thick) < MODAL_TOL, f"{key} {value:.3f} Hz against Timoshenko {thick[key]:.3f} Hz"
    mass = RHO * length * area
    lateral = 0.0
    for k, step in enumerate(result.steps, start=1):
        meta = step.meta
        assert meta["mode"] == k and meta["frequency_hz"] == step.value and meta["frequency_source"] == "json"
        assert meta["omega"] == pytest.approx(2.0 * math.pi * step.value, rel=1e-9)
        assert meta["eigenvalue"] == pytest.approx(meta["omega"] ** 2, rel=1e-9)
        assert meta["generalised_mass"] == pytest.approx(1.0)
        assert meta["generalised_stiffness"] == pytest.approx(meta["eigenvalue"], rel=1e-6)
        factors, effective = meta["participation_factors"], meta["effective_mass"]
        assert set(factors) == set(effective) == {"x", "y", "z", "rx", "ry", "rz"}
        for d in ("x", "y", "z"):  # unit generalised mass: effective mass is the participation factor squared
            assert effective[d] == pytest.approx(factors[d] ** 2, rel=1e-5, abs=1e-9 * mass)
        assert set(meta["effective_mass_fraction"]) == set(effective)
        shape = step.node_fields["displacement"]
        assert set(step.node_fields) == {"displacement"} and shape.shape == (mesh.n_nodes, 3)
        assert shape.dtype == np.float64 and np.abs(shape).max() > 0.0
        assert not shape[mesh.face_nodes(BOX_FACES["x0"])].any()
        if k <= 2:
            lateral += effective["y"] + effective["z"]
    # first bending mode of a cantilever carries 61.3 % of the mass (twice: y and z)
    print(f"[measured] effective mass of the first pair: {lateral / (2 * mass):.4f} of the beam mass each")
    assert lateral / (2.0 * mass) == pytest.approx(0.6131, rel=0.02)
    assert set(result.summary["total_effective_mass"]) == {"x", "y", "z", "rx", "ry", "rz"}
    assert not [c for c in result.checks if c.name == "force_balance"]


# ================================================================================= buckling
#: Measured on the 2 x 2 x 20 column below: the two critical loads are +0.43 % and +0.47 % above Euler's
#: (+0.53 % and +0.57 % above the shear-corrected value): the mesh is slightly too stiff in bending.
BUCKLING_TOL = 0.01


def test_buckling_clamped_free_column():
    length, h = 1.0, 0.04
    mesh = box_mesh((h, h, length), (2, 2, 20))
    load = 1.0e4
    spec = study("buckling", supports=[Fixed(faces=faces("z0"))],
                 loads=[ForceLoad(faces=faces("z1"), vector=(0.0, 0.0, -load))], buckling={"n_modes": 2})
    result = solve(spec, mesh, "buckling")
    assert [s.kind for s in result.steps] == ["static", "buckling_mode", "buckling_mode"]
    base, modes = result.steps[0], result.steps[1:]
    assert base.value == 1.0 and "base state" in base.label
    # the base state is the static answer under the reference load; an eigenvalue step prints no JSON tables
    assert base.meta["sources"]["reaction_force"] == "dat"
    assert_close(base.node_fields["reaction_force"].sum(axis=0), [0.0, 0.0, load], TOL_DAT, scale=load,
                 what="reference-load reaction (.dat)")
    assert_close(base.elem_fields["stress_ip"][..., 2].mean(), -load / h**2, 1e-4, what="mean axial stress")
    column = analytic.euler_column(length, E, h**4 / 12.0, ends="fixed-free", area=h * h, poisson_ratio=NU,
                                   section="rectangle")
    for k, step in enumerate(modes, start=1):
        critical = step.value * load
        off, off_shear = (critical / column["critical_load"] - 1.0,
                          critical / column["critical_load_shear_corrected"] - 1.0)
        print(f"[measured] buckling mode {k}: {critical:.1f} N, Euler {column['critical_load']:.1f} N ({off:+.3%}), "
              f"with shear {column['critical_load_shear_corrected']:.1f} N ({off_shear:+.3%})")
        assert abs(off) < BUCKLING_TOL, f"critical load {critical:.1f} N against Euler {column['critical_load']:.1f} N"
        assert step.meta["mode"] == k and step.meta["load_factor"] == step.value
        shape = step.node_fields["displacement"]
        assert np.abs(shape[:, :2]).max() > 10.0 * np.abs(shape[:, 2]).max(), "the mode is not a sideways bow"
    assert result.summary["load_factors"] == pytest.approx([s.value for s in modes])
    assert check(result, "force_balance").status == "pass"


# ============================================================================ heat transfer
LS, WS, HS = 0.5, 0.2, 0.1  # slab: thickness along x
SLAB = dict(size=(LS, WS, HS), divisions=(4, 2, 1))
AREA = WS * HS


def only_thermal_step(result: ResultSet):
    assert [s.kind for s in result.steps] == ["thermal"]
    step = result.steps[0]
    assert step.value == 1.0 and step.meta["sources"]["temperature"] == "json"
    return step


def test_slab_fixed_temperatures():
    mesh = box_mesh(**SLAB)
    t0, t1 = 300.0, 400.0
    spec = study("thermal", thermal=[FixedTemperature(faces=faces("x0"), temperature=t0),
                                     FixedTemperature(faces=faces("x1"), temperature=t1)])
    result = solve(spec, mesh, "slab_fixed")
    step = only_thermal_step(result)
    ref = analytic.slab_conduction(LS, K, left=("temperature", t0), right=("temperature", t1))
    x = mesh.nodes[:, 0]
    assert_close(step.node_fields["temperature"], ref["temperature"](x), TOL_JSON, what="temperature (JSON)")
    flux = np.zeros((mesh.n_nodes, 3))
    flux[:, 0] = ref["heat_flux"](x)
    assert_close(step.node_fields["heat_flux"], flux, TOL_FRD, what="nodal heat flux (.frd)")
    q = step.node_fields["reaction_heat"]
    assert step.meta["sources"]["reaction_heat"] == "dat"
    left, right = mesh.face_nodes(BOX_FACES["x0"]), mesh.face_nodes(BOX_FACES["x1"])
    scale = abs(ref["heat_in_left"]) * AREA
    assert_close(q[left].sum(), ref["heat_in_left"] * AREA, TOL_DAT, scale=scale, what="heat put in at x0 (.dat)")
    assert_close(q[right].sum(), ref["heat_in_right"] * AREA, TOL_DAT, scale=scale, what="heat put in at x1 (.dat)")
    assert not q[np.setdiff1d(np.arange(mesh.n_nodes), np.union1d(left, right))].any()
    balance = check(result, "heat_balance")
    assert balance.status == "pass" and balance.value <= TOL_DAT and balance.details["source"] == "dat"
    assert result.summary["temperature_min"] == pytest.approx(t0)
    assert result.summary["temperature_max"] == pytest.approx(t1)


def test_slab_flux_and_film():
    mesh = box_mesh(**SLAB)
    q_in, h, t_inf = 5.0e3, 25.0, 290.0
    spec = study("thermal", thermal=[HeatFluxLoad(faces=faces("x0"), flux=q_in),
                                     Convection(faces=faces("x1"), coefficient=h, ambient_temperature=t_inf)])
    result = solve(spec, mesh, "slab_flux_film")
    step = only_thermal_step(result)
    ref = analytic.slab_conduction(LS, K, left=("flux", q_in), right=("film", h, t_inf))
    assert_close(step.node_fields["temperature"], ref["temperature"](mesh.nodes[:, 0]), TOL_JSON,
                 what="temperature (JSON)")
    assert not step.node_fields["reaction_heat"].any(), "no fixed temperature, so no reaction heat"
    applied = result.summary["applied_heat"]
    assert applied["flux"] == pytest.approx(q_in * AREA, rel=TOL_JSON)
    assert applied["film"] == pytest.approx(-q_in * AREA, rel=TOL_JSON)  # the film takes out what the flux puts in
    balance = check(result, "heat_balance")
    assert balance.status == "pass" and balance.value <= TOL_JSON


def test_slab_internal_heat():
    mesh = box_mesh(**SLAB)
    t0, power = 300.0, 1.0e4
    spec = study("thermal", thermal=[FixedTemperature(faces=faces("x0", "x1"), temperature=t0),
                                     InternalHeat(power=power)])
    result = solve(spec, mesh, "slab_internal")
    step = only_thermal_step(result)
    ref = analytic.slab_conduction(LS, K, left=("temperature", t0), right=("temperature", t0),
                                   heat_generation=power / (LS * AREA))
    t = step.node_fields["temperature"]
    assert_close(t, ref["temperature"](mesh.nodes[:, 0]), TOL_JSON, what="temperature (JSON)")
    assert result.summary["temperature_max"] == pytest.approx(ref["max_temperature"], rel=TOL_JSON)
    q = step.node_fields["reaction_heat"]
    assert_close(q[mesh.face_nodes(BOX_FACES["x0"])].sum(), ref["heat_in_left"] * AREA, TOL_DAT, scale=power,
                 what="heat taken out at x0 (.dat)")
    assert_close(q.sum(), -power, TOL_DAT, scale=power, what="all generated heat leaves through the fixed faces")
    balance = check(result, "heat_balance")
    assert balance.status == "pass" and balance.value <= TOL_DAT
    assert result.summary["reaction_heat_total"] == pytest.approx(-power, rel=TOL_DAT)


def test_heat_applied_on_fixed_temperature_nodes():
    """A flux on y1 next to the fixed-temperature face x0, plus internal heat: the heat analogue of the edge case."""
    mesh = box_mesh(**SLAB)
    flux, power = 2.0e3, 300.0
    spec = study("thermal", thermal=[FixedTemperature(faces=faces("x0"), temperature=300.0),
                                     HeatFluxLoad(faces=faces("y1"), flux=flux), InternalHeat(power=power)])
    result = solve(spec, mesh, "heat_shared_edge")
    step = only_thermal_step(result)
    q = step.node_fields["reaction_heat"]
    total = flux * LS * HS + power
    assert_close(q.sum(), -total, TOL_DAT, scale=total, what="reaction heat total (.dat)")
    assert not q[free_of_supports(mesh, "x0")].any()
    assert check(result, "heat_balance").status == "pass"


# ============================================================================ thermal stress
def test_thermal_stress_restrained_bar():
    """A bar heated uniformly with its length blocked and its sides free: uniaxial compression."""
    mesh = box_mesh((1.0, 0.2, 0.2), (6, 1, 1))
    t_ref, t_hot = 293.15, 393.15
    spec = study("thermal_stress", reference_temperature=t_ref,
                 thermal=[FixedTemperature(faces=faces("x0", "x1"), temperature=t_hot)],
                 supports=[Frictionless(faces=faces("x0", "x1")), Frictionless(faces=faces("y0")),
                           Frictionless(faces=faces("z0"))])
    result = solve(spec, mesh, "thermal_stress")
    assert [(s.kind, s.value) for s in result.steps] == [("thermal", 1.0), ("static", 1.0)]
    heat, static = result.steps
    assert_close(heat.node_fields["temperature"], np.full(mesh.n_nodes, t_hot), TOL_JSON, what="uniform temperature")
    assert_close(static.node_fields["temperature"], np.full(mesh.n_nodes, t_hot), TOL_FRD,
                 what="temperature carried into the static step")
    ref = analytic.restrained_thermal_stress(E, NU, ALPHA, t_hot - t_ref, restraint="axial")
    blocked = abs(ref["blocked_stress"])
    assert_close(static.elem_fields["stress_ip"], ref["stress"](np.zeros((mesh.n_tets * 4, 3))).reshape(-1, 4, 6),
                 TOL_DAT, scale=blocked, what="stress at the integration points (.dat)")
    assert_close(static.node_fields["stress"], ref["stress"](mesh.nodes), TOL_FRD, scale=blocked,
                 what="nodal stress (.frd)")
    x = mesh.nodes
    u = np.column_stack([ref["strain_xx"] * x[:, 0], ref["strain_yy"] * x[:, 1], ref["strain_zz"] * x[:, 2]])
    assert_close(static.node_fields["displacement"], u, TOL_JSON, what="displacement (JSON)")
    r = static.node_fields["reaction_force"]
    push = blocked * 0.2 * 0.2  # the walls push the bar back
    assert_close(face_resultant(mesh, r, BOX_FACES["x0"])["force"], [push, 0.0, 0.0], TOL_JSON, scale=push,
                 what="reaction on x0")
    assert_close(face_resultant(mesh, r, BOX_FACES["x1"])["force"], [-push, 0.0, 0.0], TOL_JSON, scale=push,
                 what="reaction on x1")
    assert check(result, "force_balance").status == "pass"
    balance = check(result, "heat_balance")  # uniform temperature: no heat flows, so there is nothing to judge
    assert balance.kind == "note" and balance.status == "info"
    assert result.summary["max_von_mises_ip"] == pytest.approx(ref["von_mises"], rel=TOL_DAT)
