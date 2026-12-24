"""``run_ccx_study`` on meshes from the real path: catalogue part, STEP file, geometry import, Gmsh.

Two things a box mesh cannot show:

* Curved faces. A quarter of a thick cylinder with curved TET10 elements carries a bore pressure; reactions,
  displacements and stresses are compared with Lame's closed form, free at the outside and inside a rigid
  frictionless sleeve (a frictionless support on a curved face, held along nodal normals by equations).
* A conformal two-body mesh. Two overlapping plates share the nodes of their overlap, and the triangles
  there are in ``mesh.tris`` twice, once per body.

Stated tolerances. Reactions that statics alone fixes (the force a symmetry face carries, a weight) are exact
on any mesh: ``STATICS_TOL``. Displacements and stresses carry the discretisation error of the mesh: the
tolerances below are for the "quick" recipe (8 elements per circle, about 6,000 nodes) and the measured values
are printed; a finer mesh must be closer. Skipped when the geometry engine or Gmsh is not installed.
"""

from __future__ import annotations

import importlib.util
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("OCP")
if importlib.util.find_spec("gmsh") is None:  # looked up, never imported: Gmsh must not load beside OCP
    pytest.skip("gmsh is not installed", allow_module_level=True)
catalog = pytest.importorskip("fea.geometry.fixtures.catalog")
store = pytest.importorskip("fea.geometry.store")

from test_solve_linear import NU, RHO, STEEL, THREADS, TOL_DAT, TOL_JSON, E, check, run_dir  # noqa: E402

import fea.ccx._reactions as rx  # noqa: E402
from fea.ccx import run_ccx_study  # noqa: E402
from fea.core.geometry import BodiesById, FacesById  # noqa: E402
from fea.core.study import (  # noqa: E402
    Fixed,
    ForceLoad,
    Frictionless,
    Gravity,
    MaterialAssignment,
    MeshRecipe,
    PressureLoad,
    SolverOptions,
    StudySpec,
)
from fea.core.workspace import Workspace  # noqa: E402
from fea.fem.loads import gravity_vector, pressure_vector, resultant  # noqa: E402
from fea.mesh.generate import generate_mesh  # noqa: E402
from fea.results.query import face_resultant  # noqa: E402
from fea.studies.run import run_study  # noqa: E402
from fea.verify import analytic  # noqa: E402

pytestmark = pytest.mark.ccx

#: Reactions fixed by statics alone, relative to the load (measured 1e-12; the solve itself is good to 1e-10).
STATICS_TOL = 1e-9
#: Quick mesh against Lame: radial displacement relative to its largest value (measured 2.5e-4 free, 3.7e-4 sleeved).
LAME_DISPLACEMENT_TOL = 1e-3
#: Quick mesh against Lame: nodal stress relative to the hoop stress at the bore (measured 1.1e-2 free, 2.6e-2 sleeved).
LAME_STRESS_TOL = 5e-2
A, B, LENGTH = 0.05, 0.1, 0.02  # bore radius, outer radius, length of the quarter cylinder in m
P = 1.0e8  # bore pressure in Pa
G = (3.0, -9.81, 5.0)  # m/s^2


def spec_for(bodies: list[int], **kw) -> StudySpec:
    """A static study with the platform's CalculiX integration preset (for the in-house comparison)."""
    return StudySpec(name="gmsh", type="static", solver=SolverOptions(integration="calculix"),
                     materials=[MaterialAssignment(bodies=BodiesById(ids=bodies), material=STEEL)], **kw)


def _part(name: str, folder: str, **params) -> SimpleNamespace:
    """A catalogue part imported into its own workspace under this test process's run folder, with a mesh cache."""
    root = run_dir(folder)
    workspace = Workspace(root / "ws").ensure()
    fixture = catalog.build(name, root / "step", **params)
    model = store.import_step(fixture.step_path, workspace)
    assert model.gate.passed
    face = {f.name: f.id for f in model.faces}
    meshes: dict[tuple, object] = {}

    def mesh(**recipe):
        key = tuple(sorted(recipe.items()))
        if key not in meshes:
            meshes[key] = generate_mesh(model, MeshRecipe(threads=THREADS, **recipe), workspace=workspace)
        return meshes[key]

    def faces(*names: str) -> FacesById:
        return FacesById(ids=[face[n] for n in names])

    return SimpleNamespace(root=root, fixture=fixture, model=model, face=face, mesh=mesh, faces=faces)


@pytest.fixture(scope="module")
def cylinder() -> SimpleNamespace:
    """A quarter of a thick cylinder along z: faces inner, outer, sym_x (x = 0), sym_y (y = 0), end_1 (z = 0), end_2."""
    return _part("thick_cylinder", "gmsh_cylinder", inner_radius=A * 1e3, outer_radius=B * 1e3, length=LENGTH * 1e3,
                 symmetry="quarter")


@pytest.fixture(scope="module")
def plates() -> SimpleNamespace:
    """Two 100 x 50 x 5 mm plates that overlap by 40 mm: faces fixed (plate 1), load (plate 2), contact_1, contact_2."""
    return _part("two_plate_assembly", "gmsh_plates")


def run(part: SimpleNamespace, spec: StudySpec, mesh, name: str):
    return run_ccx_study(mesh, spec, None, workdir=part.root / name, threads=THREADS)


def radial(mesh, field: np.ndarray) -> np.ndarray:
    """Radial component of a nodal vector field about the z axis."""
    r = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
    return (field[:, 0] * mesh.nodes[:, 0] + field[:, 1] * mesh.nodes[:, 1]) / r


def lame_errors(mesh, step, ref) -> tuple[float, float]:
    """Largest error of the radial displacement and of the nodal stress against a Lame reference."""
    x, y, z = mesh.nodes.T
    exact = ref["radial_displacement"](np.hypot(x, y))
    displacement = float(np.abs(radial(mesh, step.node_fields["displacement"]) - exact).max() / np.abs(exact).max())
    stress = float(np.abs(step.node_fields["stress"] - ref["stress"](x, y, z)).max() / abs(ref["hoop_inner"]))
    return displacement, stress


# ============================================================ curved faces: a pressurised cylinder
def bore_pressure(cylinder, *held: str) -> StudySpec:
    return spec_for([1], supports=[Frictionless(faces=cylinder.faces("sym_x", "sym_y", "end_1", *held))],
                    loads=[PressureLoad(faces=cylinder.faces("inner"), magnitude=P)])


def test_the_quick_mesh_of_the_cylinder_is_curved(cylinder):
    mesh = cylinder.mesh(fidelity="quick")
    for name, radius in (("inner", A), ("outer", B)):
        tris = mesh.tris[mesh.face_tris(cylinder.face[name])]
        r = np.hypot(*mesh.nodes[np.unique(tris), :2].T)
        assert np.abs(r - radius).max() <= 1e-9 * radius  # midside nodes included: the faces are not flat
    chord = np.hypot(*mesh.nodes[np.unique(mesh.tris[mesh.face_tris(cylinder.face["inner"])][:, :3]), :2].T)
    assert chord.size >= 3 and 3000 < mesh.n_nodes < 12000


def test_bore_pressure_against_lame(cylinder):
    """Open ends (no axial stress): reactions of the symmetry faces from statics, the rest from Lame."""
    mesh = cylinder.mesh(fidelity="quick")
    result = run(cylinder, bore_pressure(cylinder), mesh, "lame_quick")
    step = result.steps[0]
    assert check(result, "ccx_run").status == "pass" and step.meta["sources"]["displacement"] == "json"
    reaction = step.node_fields["reaction_force"]
    # the hoop stress over a cut carries the pressure on the bore's projection: integral of sigma_t dr = p a
    carried = P * A * LENGTH
    on_x = np.array(face_resultant(mesh, reaction, cylinder.faces("sym_x").ids)["force"])
    on_y = np.array(face_resultant(mesh, reaction, cylinder.faces("sym_y").ids)["force"])
    print(f"[measured] reaction of the symmetry faces: {on_x[0]:.9e} N and {on_y[1]:.9e} N; -p a L = {-carried:.9e} N")
    assert on_x[0] == pytest.approx(-carried, rel=STATICS_TOL) and on_y[1] == pytest.approx(-carried, rel=STATICS_TOL)
    assert abs(float(reaction[:, 2].sum())) <= STATICS_TOL * carried  # nothing pushes along the axis
    balance = check(result, "force_balance")
    print(f"[measured] force balance with a pressure on a curved face: {balance.value:.2e}")
    assert balance.status == "pass" and balance.value <= STATICS_TOL
    held = mesh.face_nodes(cylinder.faces("sym_x", "sym_y", "end_1").ids)
    assert not reaction[np.setdiff1d(np.arange(mesh.n_nodes), held)].any()
    assert not [c for c in result.checks if c.name == "restraint_check_skipped"]  # every held face is flat

    ref = analytic.lame_cylinder(A, B, inner_pressure=P, youngs_modulus=E, poisson_ratio=NU, ends="plane_stress")
    displacement, stress = lame_errors(mesh, step, ref)
    print(f"[measured] quick mesh ({mesh.n_nodes} nodes) against Lame: radial displacement {displacement:.2e} "
          f"(tolerance {LAME_DISPLACEMENT_TOL:.0e}), nodal stress {stress:.2e} of the hoop stress at the bore "
          f"(tolerance {LAME_STRESS_TOL:.0e})")
    assert displacement <= LAME_DISPLACEMENT_TOL and stress <= LAME_STRESS_TOL
    # sigma_z = 0, so the axial strain is -nu (sigma_r + sigma_t) / E = -2 nu A / E, the same everywhere
    constant = P * A**2 / (B**2 - A**2)
    axial = step.node_fields["displacement"][:, 2] - (-2.0 * NU * constant / E) * mesh.nodes[:, 2]
    assert np.abs(axial).max() <= LAME_DISPLACEMENT_TOL * float(ref["radial_displacement"](A))
    bore = mesh.face_nodes(cylinder.faces("inner").ids)
    angle = np.arctan2(mesh.nodes[bore, 1], mesh.nodes[bore, 0])
    c, s = np.cos(angle), np.sin(angle)
    sxx, syy, sxy = (step.node_fields["stress"][bore, k] for k in (0, 1, 3))
    hoop = sxx * s * s + syy * c * c - 2.0 * sxy * s * c
    print(f"[measured] hoop stress at the bore nodes {hoop.min():.4e} to {hoop.max():.4e} Pa; Lame {ref['hoop_inner']:.4e}")
    assert np.abs(hoop / ref["hoop_inner"] - 1.0).max() <= 0.02

    # a finer mesh is closer, and its reactions are as exact
    fine = cylinder.mesh(fidelity="custom", size=0.0035)
    finer = run(cylinder, bore_pressure(cylinder), fine, "lame_finer")
    d_fine, s_fine = lame_errors(fine, finer.steps[0], ref)
    print(f"[measured] 3.5 mm mesh ({fine.n_nodes} nodes) against Lame: radial displacement {d_fine:.2e}, "
          f"nodal stress {s_fine:.2e}")
    assert fine.n_nodes > 2 * mesh.n_nodes and d_fine < 0.7 * displacement and s_fine < 0.9 * stress
    on_x = face_resultant(fine, finer.steps[0].node_fields["reaction_force"], cylinder.faces("sym_x").ids)["force"]
    assert on_x[0] == pytest.approx(-carried, rel=STATICS_TOL)


def test_bore_pressure_inside_a_frictionless_sleeve(cylinder):
    """The outer face is held along its normals: Lame with u(b) = 0, sleeve pressure 2 p a^2 / ((1-nu) b^2 + (1+nu) a^2)."""
    mesh = cylinder.mesh(fidelity="quick")
    result = run(cylinder, bore_pressure(cylinder, "outer"), mesh, "sleeve_quick")
    step = result.steps[0]
    note = check(result, "restraint_check_skipped")
    assert note.kind == "note" and "curved face" in note.message
    assert any("held along oblique normals by equations" in n for n in result.provenance.notes)
    sleeve = 2.0 * P * A**2 / ((1.0 - NU) * B**2 + (1.0 + NU) * A**2)
    ref = analytic.lame_cylinder(A, B, inner_pressure=P, outer_pressure=sleeve, youngs_modulus=E, poisson_ratio=NU,
                                 ends="plane_stress")
    assert abs(float(ref["radial_displacement"](B))) <= 1e-12 * float(ref["radial_displacement"](A))
    reaction, moved = step.node_fields["reaction_force"], step.node_fields["displacement"]
    outer = mesh.face_nodes(cylinder.faces("outer").ids)
    assert np.abs(radial(mesh, moved)[outer]).max() <= 1e-6 * float(ref["radial_displacement"](A))  # the sleeve holds
    pushed = float(radial(mesh, reaction)[outer].sum())
    exact = -sleeve * 0.5 * math.pi * B * LENGTH
    print(f"[measured] radial reaction of the sleeve {pushed:.7e} N; closed form -p_o (pi / 2) b L = {exact:.7e} N "
          f"({abs(pushed / exact - 1.0):.1e})")
    assert pushed == pytest.approx(exact, rel=2e-5)
    # the cut at x = 0 carries what the sleeve does not: (p a - p_o b) L
    on_x = float(face_resultant(mesh, reaction, cylinder.faces("sym_x").ids)["force"][0])
    cut = -(P * A - sleeve * B) * LENGTH
    print(f"[measured] reaction of the symmetry face {on_x:.6e} N; closed form {cut:.6e} N ({abs(on_x / cut - 1.0):.1e})")
    assert on_x == pytest.approx(cut, rel=1e-3)
    assert float(reaction[:, 0].sum()) == pytest.approx(-P * A * LENGTH, rel=STATICS_TOL)  # all of it, exactly
    balance = check(result, "force_balance")
    assert balance.status == "pass" and balance.value <= STATICS_TOL
    displacement, stress = lame_errors(mesh, step, ref)
    print(f"[measured] sleeved cylinder against Lame: radial displacement {displacement:.2e}, nodal stress {stress:.2e} "
          f"of the hoop stress at the bore ({ref['hoop_inner']:.3e} Pa)")
    assert displacement <= LAME_DISPLACEMENT_TOL and stress <= LAME_STRESS_TOL


def test_weight_of_a_curved_body_held_on_a_curved_face(cylinder):
    mesh = cylinder.mesh(fidelity="quick")
    spec = spec_for([1], supports=[Fixed(faces=cylinder.faces("outer"))], loads=[Gravity(acceleration=G)])
    result = run(cylinder, spec, mesh, "weight_quick")
    volume = 0.25 * math.pi * (B**2 - A**2) * LENGTH
    assert cylinder.fixture.volume_exact == pytest.approx(volume, rel=1e-12)
    total = result.steps[0].node_fields["reaction_force"].sum(axis=0)
    off = float(np.abs(total + RHO * volume * np.array(G)).max() / (RHO * volume * np.linalg.norm(G)))
    print(f"[measured] reaction against -rho V g with the closed-form volume: {off:.1e}")
    assert off <= TOL_DAT  # the curved elements hold the volume of the ring to 4e-8
    balance = check(result, "force_balance")
    assert balance.status == "pass" and balance.value <= STATICS_TOL


@pytest.mark.parametrize("load", ["pressure", "gravity"])
def test_load_copies_on_curved_meshes_need_calculix_rules(cylinder, monkeypatch, load):
    """The runner subtracts its own copy of a load at held nodes: it must split the load the way CalculiX does.

    With the default rules of ``fea.fem.loads`` (degree 8 on faces, 5 in elements) the totals are the same and
    the nodal values are not: the balance is then off by 3e-6 (pressure) and 1e-6 (gravity) of the load.
    """
    mesh = cylinder.mesh(fidelity="quick")
    if load == "pressure":  # nodes of the bore that lie on the symmetry faces are held and loaded
        spec = bore_pressure(cylinder)
    else:  # every node of the fixed face carries a share of the weight
        spec = spec_for([1], supports=[Fixed(faces=cylinder.faces("outer"))], loads=[Gravity(acceleration=G)])
    right = check(run(cylinder, spec, mesh, f"rules_{load}_calculix"), "force_balance")
    assert right.status == "pass" and right.value <= STATICS_TOL
    monkeypatch.setattr(rx, "CCX_FACE_RULE_DEGREE", 8)
    monkeypatch.setattr(rx, "CCX_BODY_RULE_DEGREE", 5)
    wrong = check(run(cylinder, spec, mesh, f"rules_{load}_default"), "force_balance")
    print(f"[measured] {load} on the curved mesh: balance {right.value:.1e} with CalculiX's rules, {wrong.value:.1e} "
          "with the default rules")
    assert wrong.status == "fail" and 5e-7 < wrong.value < 1e-5


def test_inhouse_solver_agrees_on_the_curved_mesh_with_calculix_load_rules(cylinder, monkeypatch):
    """Same mesh, same stiffness rule: what is left between the two solvers is how the pressure is integrated.

    As it is, the in-house path integrates a pressure with a degree-8 rule under every preset (measured
    difference to CalculiX: 1.4e-5 in the displacements, 5e-4 in the stresses at the integration points);
    that number is printed, not asserted, because it belongs to the in-house path.
    """
    import fea.fem.loads as loads

    mesh = cylinder.mesh(fidelity="quick")
    spec = bore_pressure(cylinder)
    ours = run(cylinder, spec, mesh, "parity_curved").steps[0]

    def difference() -> tuple[float, float]:
        own = run_study(mesh, spec, {1: STEEL}, backend="inhouse", confidence=False).steps[0]
        u, s = ours.node_fields["displacement"], ours.elem_fields["stress_ip"]
        return (float(np.abs(own.node_fields["displacement"] - u).max() / np.abs(u).max()),
                float(np.abs(own.elem_fields["stress_ip"] - s).max() / np.abs(s).max()))

    as_is = difference()
    monkeypatch.setattr(loads, "SURFACE_QUAD_DEGREE", rx.CCX_FACE_RULE_DEGREE)
    same_rule = difference()
    print(f"[measured] in-house against CalculiX on the curved mesh: displacement {as_is[0]:.1e}, stress_ip {as_is[1]:.1e} "
          f"as it is; {same_rule[0]:.1e}, {same_rule[1]:.1e} with the pressure integrated by CalculiX's 3-point rule")
    assert same_rule[0] <= TOL_JSON and same_rule[1] <= TOL_DAT


# ================================================================ a conformal two-body mesh
def test_two_plates_that_share_the_nodes_of_their_overlap(plates):
    mesh = plates.mesh(fidelity="quick")
    assert mesh.meta["conformal"] is True and mesh.body_ids().tolist() == [1, 2]
    ((first, second),) = mesh.meta["interfaces"]
    assert {first, second} == {plates.face["contact_1"], plates.face["contact_2"]}
    tris_a = {tuple(sorted(t)) for t in mesh.tris[mesh.face_tris(first)].tolist()}
    tris_b = {tuple(sorted(t)) for t in mesh.tris[mesh.face_tris(second)].tolist()}
    twice = tris_a & tris_b
    print(f"[measured] {mesh.n_nodes} nodes; {len(twice)} interface triangles are in mesh.tris twice "
          f"({len(tris_a)} and {len(tris_b)} triangles on the two faces)")
    assert twice and twice != tris_a and twice != tris_b

    force = np.array([2000.0, 300.0, -150.0])
    spec = spec_for([1, 2], supports=[Fixed(faces=plates.faces("fixed"))],
                    loads=[ForceLoad(faces=plates.faces("load"), vector=tuple(force)),
                           Gravity(acceleration=(0.0, 0.0, -9.81))])
    result = run(plates, spec, mesh, "plates_quick")
    step = result.steps[0]
    assert check(result, "ccx_run").status == "pass"
    assert not [c for c in result.checks if c.name == "load_on_interface_face"]  # the loads are on outside faces
    reaction = step.node_fields["reaction_force"]
    weight = np.array([0.0, 0.0, -9.81]) * RHO * plates.fixture.volume
    held = mesh.face_nodes(plates.faces("fixed").ids)
    at_support = face_resultant(mesh, reaction, plates.faces("fixed").ids)
    print(f"[measured] reaction at the fixed face {np.array(at_support['force'])} N; -(force + weight) = {-(force + weight)} N")
    assert np.array(at_support["force"]) == pytest.approx(-(force + weight), rel=TOL_DAT, abs=TOL_DAT * 2000.0)
    assert not reaction[np.setdiff1d(np.arange(mesh.n_nodes), held)].any()  # nothing at the interface
    # moments about the origin: the force acts at the centroid of its face, the weight where the mesh has its mass
    centroid = np.array(plates.fixture.named_faces["load"].centroid)
    _, weight_moment = resultant(mesh, gravity_vector(mesh, {1: STEEL, 2: STEEL}, (0.0, 0.0, -9.81)))
    expected = -(np.cross(centroid, force) + weight_moment)
    print(f"[measured] reaction moment {np.array(at_support['moment'])} N m; closed form {expected} N m")
    assert np.array(at_support["moment"]) == pytest.approx(expected, rel=TOL_DAT, abs=TOL_DAT * np.abs(expected).max())
    balance = check(result, "force_balance")
    assert balance.status == "pass" and balance.value <= STATICS_TOL

    own = run_study(mesh, spec, {1: STEEL, 2: STEEL}, backend="inhouse", confidence=False).steps[0]
    measured = {}
    for name, tolerance, mine, theirs in (
            ("displacement", TOL_JSON, step.node_fields["displacement"], own.node_fields["displacement"]),
            ("reaction_force", TOL_JSON, reaction, own.node_fields["reaction_force"]),
            ("stress_ip", TOL_DAT, step.elem_fields["stress_ip"], own.elem_fields["stress_ip"])):
        measured[name] = float(np.abs(mine - theirs).max() / np.abs(theirs).max())
        assert measured[name] <= tolerance, name
    print(f"[measured] in-house against CalculiX on the two-body mesh: {measured}")


def test_a_pressure_on_an_interface_face_acts_on_one_body_and_is_flagged(plates):
    mesh = plates.mesh(fidelity="quick")
    side, other = plates.face["contact_1"], plates.face["contact_2"]
    spec = spec_for([1, 2], supports=[Fixed(faces=plates.faces("fixed"))],
                    loads=[PressureLoad(faces=plates.faces("contact_1"), magnitude=1.0e5)])
    result = run(plates, spec, mesh, "plates_interface_pressure")
    note = check(result, "load_on_interface_face")
    assert note.kind == "note" and note.details["faces"] == {str(side): other}
    assert f"{side} (other side: {other})" in note.message
    # the whole face of plate 1 is loaded, the part under plate 2 included
    applied, _ = resultant(mesh, pressure_vector(mesh, [side], 1.0e5))
    area = plates.fixture.named_faces["contact_1"].area
    assert np.linalg.norm(applied) == pytest.approx(1.0e5 * area, rel=TOL_JSON)
    total = result.steps[0].node_fields["reaction_force"].sum(axis=0)
    assert total == pytest.approx(-applied, rel=TOL_JSON, abs=TOL_JSON * 1.0e5 * area)
    assert check(result, "force_balance").status == "pass"
