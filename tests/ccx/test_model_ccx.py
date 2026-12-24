"""Decks from ``write_model`` run on both CalculiX builds and reproduce closed-form answers.

A bar under uniform tension (rollers on x=0, y=0, z=0) has a linear displacement field, which TET10
represents exactly, so CalculiX must return it to round-off. That checks the node order, the face numbers of
the surfaces (pressure applied through ``*DSLOAD`` on ``SF*`` and through ``*DLOAD`` on element faces) and
the units. The MultiSolver ``.json`` prints 11 significant digits, so its checks are at 1e-8; the ``.dat``
prints 7, so the conda (SPOOLES) build is checked to print precision and against the other build.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_model_helpers import (
    CCX_THREADS,
    consistent_face_forces,
    need_build,
    read_dat,
    read_json,
    run_dir,
    two_body_mesh,
)

from fea.ccx.model import write_deck
from fea.ccx.runner import run_ccx
from fea.core.geometry import BodiesById
from fea.core.materials import Material
from fea.core.study import MaterialAssignment, StudySpec
from fea.core.testing import box_mesh

pytestmark = pytest.mark.ccx

#: Exactness through the MultiSolver .json (11 significant digits).
EXACT_RTOL = 1e-8
#: The .dat prints 7 significant digits: half a unit in the 7th digit, relative to the largest value.
PRINT_RTOL = 1e-6
#: Two builds on the same deck.
BUILD_RTOL = 1e-6

SIZE = (1.0, 0.1, 0.2)
DIVS = (6, 2, 2)
P = 1.0e6  # Pa, tension on the x=1 face
MAT = Material(name="bar", youngs_modulus=200e9, poisson_ratio=0.25, density=7800.0)

ROLLERS = "*BOUNDARY\nNF1,1,1\nNF3,2,2\nNF5,3,3\n"
OUTPUT = ("*NODE PRINT, NSET=NALL\nU\n*NODE PRINT, NSET=NF1, TOTALS=ONLY\nRF\n"
          "*EL PRINT, ELSET=EALL\nS\n")


def _study(*assignments) -> StudySpec:
    return StudySpec(name="bar", type="static", materials=list(assignments))


def _load_text(mesh, how: str) -> str:
    if how == "cload":
        forces = consistent_face_forces(mesh, 2, np.array([P, 0.0, 0.0]))
        return "*CLOAD\n" + "".join(f"{n + 1},1,{float(f[0])!r}\n" for n, f in sorted(forces.items()))
    if how == "dsload":
        return f"*DSLOAD\nSF2,P,{-P!r}\n"
    if how == "dload":  # element faces straight from the mesh, not from the writer's surface
        tri = mesh.face_tris(2)
        return "*DLOAD\n" + "".join(f"{e + 1},P{k + 1},{-P!r}\n"
                                    for e, k in zip(mesh.tri_tet[tri].tolist(), mesh.tri_local[tri].tolist(), strict=True))
    raise ValueError(how)


def _run_bar(how: str, build: str):
    need_build(build)
    mesh = box_mesh(SIZE, DIVS)
    folder = run_dir(f"bar_{how}_{build}")
    step = ROLLERS + "*STEP\n*STATIC\n" + _load_text(mesh, how) + OUTPUT + "*END STEP\n"
    write_deck(folder / "bar.inp", mesh, _study(MaterialAssignment(bodies=BodiesById(ids=[1]), material=MAT)),
               {1: MAT}, step)
    run = run_ccx(folder, "bar", build=build, threads=CCX_THREADS)
    return mesh, run


def _exact_u(nodes: np.ndarray) -> np.ndarray:
    eps = P / MAT.youngs_modulus
    nu = MAT.poisson_ratio
    return np.column_stack([eps * nodes[:, 0], -nu * eps * nodes[:, 1], -nu * eps * nodes[:, 2]])


def _check_dat(mesh, dat_path, rtol):
    dat = read_dat(dat_path)
    u = dat[("displacements", "NALL")]
    np.testing.assert_array_equal(u[:, 0], np.arange(1, mesh.n_nodes + 1))
    exact = _exact_u(mesh.nodes)
    assert np.abs(u[:, 1:] - exact).max() <= rtol * np.abs(exact).max()
    s = dat[("stresses", "EALL")]
    assert len(s) == 4 * mesh.n_tets  # four integration points per C3D10
    assert np.abs(s[:, 2] - P).max() <= rtol * P
    assert np.abs(s[:, 3:]).max() <= EXACT_RTOL * P  # no lateral or shear stress, even in the print
    rf = dat[("total force", "NF1")][0]
    area = SIZE[1] * SIZE[2]
    assert abs(rf[0] + P * area) <= rtol * P * area and np.abs(rf[1:]).max() <= EXACT_RTOL * P * area
    return u[:, 1:]


@pytest.mark.parametrize("how", ["cload", "dsload", "dload"])
def test_bar_exact_on_multisolver(how):
    mesh, run = _run_bar(how, "multisolver")
    assert run.ok and run.solver == "MUMPS"
    js = read_json(run.outputs["json"])
    u_entry = js[("NALLN", "U")]
    u = np.zeros((mesh.n_nodes, 3))
    u[np.asarray(u_entry["nodes"]) - 1] = u_entry["values"]
    exact = _exact_u(mesh.nodes)
    err = np.abs(u - exact).max() / np.abs(exact).max()
    assert err <= EXACT_RTOL, f"displacement error {err:.2e}"
    rf = js[("NF1N", "RF")]["total"]
    area = SIZE[1] * SIZE[2]
    assert abs(rf[0] + P * area) <= EXACT_RTOL * P * area
    s = np.array([v["s"] for v in js[("EALLE", "S")]["values"]])
    assert np.abs(s[:, 0] - P).max() <= EXACT_RTOL * P and np.abs(s[:, 1:]).max() <= EXACT_RTOL * P
    _check_dat(mesh, run.outputs["dat"], PRINT_RTOL)


@pytest.mark.parametrize("how", ["cload", "dsload"])
def test_bar_exact_on_conda_and_builds_agree(how):
    mesh, run_c = _run_bar(how, "conda")
    assert run_c.ok and run_c.solver.lower() == "spooles"
    u_c = _check_dat(mesh, run_c.outputs["dat"], PRINT_RTOL)
    _, run_m = _run_bar(how, "multisolver")
    u_m = _check_dat(mesh, run_m.outputs["dat"], PRINT_RTOL)
    assert np.abs(u_c - u_m).max() <= BUILD_RTOL * np.abs(u_m).max()


def test_pressure_on_every_surface():
    """Pressure on all six SF surfaces gives hydrostatic stress -p and u = -p (1 - 2 nu) / E * x."""
    mesh = box_mesh(SIZE, (3, 2, 2))
    folder = run_dir("bar_hydro")
    loads = "*DSLOAD\n" + "".join(f"SF{f},P,{P!r}\n" for f in range(1, 7))
    step = ROLLERS + "*STEP\n*STATIC\n" + loads + "*NODE PRINT, NSET=NALL\nU\n*EL PRINT, ELSET=EALL\nS\n*END STEP\n"
    write_deck(folder / "hydro.inp", mesh, _study(MaterialAssignment(material=MAT)), {1: MAT}, step)
    run = run_ccx(folder, "hydro", build="multisolver", threads=CCX_THREADS)
    js = read_json(run.outputs["json"])
    u = np.zeros((mesh.n_nodes, 3))
    u[np.asarray(js[("NALLN", "U")]["nodes"]) - 1] = js[("NALLN", "U")]["values"]
    exact = -P * (1 - 2 * MAT.poisson_ratio) / MAT.youngs_modulus * mesh.nodes
    assert np.abs(u - exact).max() <= EXACT_RTOL * np.abs(exact).max()
    s = read_dat(run.outputs["dat"])[("stresses", "EALL")]
    np.testing.assert_allclose(s[:, 2:5], -P, rtol=PRINT_RTOL)
    assert np.abs(s[:, 5:]).max() <= EXACT_RTOL * P


@pytest.mark.parametrize("build", ["multisolver", "conda"])
def test_two_bodies_two_materials(build):
    """Two bonded blocks in series. nu/E is the same in both, so the lateral strains match and the state stays
    uniform: u_x = p x / E1 in block 1 and p L1 / E1 + p (x - L1) / E2 in block 2."""
    need_build(build)
    mesh = two_body_mesh(split=0.4, size=SIZE, divisions=(3, 2, 2))
    a = Material(name="a", youngs_modulus=200e9, poisson_ratio=0.30, density=7800.0)
    b = Material(name="b", youngs_modulus=100e9, poisson_ratio=0.15, density=2700.0)
    study = _study(MaterialAssignment(bodies=BodiesById(ids=[1]), material=a),
                   MaterialAssignment(bodies=BodiesById(ids=[2]), material=b))
    folder = run_dir(f"two_body_{build}")
    step = ROLLERS + "*STEP\n*STATIC\n" + f"*DSLOAD\nSF2,P,{-P!r}\n" + "*NODE PRINT, NSET=NALL\nU\n*END STEP\n"
    info = write_deck(folder / "two.inp", mesh, study, {1: a, 2: b}, step)
    assert info.body_material == {1: "MAT1", 2: "MAT2"}
    run = run_ccx(folder, "two", build=build, threads=CCX_THREADS)
    assert run.ok
    x, y, z = mesh.nodes.T
    l1 = 0.4
    ux = np.where(x <= l1, P * x / a.youngs_modulus, P * l1 / a.youngs_modulus + P * (x - l1) / b.youngs_modulus)
    lateral = -a.poisson_ratio * P / a.youngs_modulus
    exact = np.column_stack([ux, lateral * y, lateral * z])
    if build == "multisolver":
        js = read_json(run.outputs["json"])[("NALLN", "U")]
        u = np.zeros((mesh.n_nodes, 3))
        u[np.asarray(js["nodes"]) - 1] = js["values"]
        rtol = EXACT_RTOL
    else:
        u = read_dat(run.outputs["dat"])[("displacements", "NALL")][:, 1:]
        rtol = PRINT_RTOL
    assert np.abs(u - exact).max() <= rtol * np.abs(exact).max()
