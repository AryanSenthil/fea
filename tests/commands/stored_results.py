"""Small real results, written through the store, for the results and render command tests.

``stored.static``  bar L x W x H of steel, one body. Step 0 (solver index 1): the linear displacement field of a
bar pulled with ``FORCE`` and the uniform stress it implies. Step 1 (solver index 2): a stress that is linear in
x, y and z, so its largest value is at one known corner; it also has fields per element.
``stored.modal``   three mode shapes. ``stored.thermal`` one steady step on two bodies, temperature linear in x.
``transient_result`` two time steps; in the first ``reaction_heat`` is NaN on the held face, as after a temperature jump.
"""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import numpy as np

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.results import Assumption, Check, Provenance, ResultSet, ResultStep
from fea.core.study import Fixed, ForceLoad, MaterialAssignment, StudySpec, StudyType
from fea.core.testing import BOX_FACES, box_mesh
from fea.core.workspace import Workspace
from fea.results.store import save_result

L, W, H = 0.2, 0.04, 0.02  # m
E, NU = 210e9, 0.3
FORCE = 16.0e3  # N along x, so 20 MPa
SIGMA = FORCE / (W * H)
S0 = 10e6  # Pa, step 1: S0 (1 + x/L + y/(2W) + z/(4H)), largest 27.5 MPa at the far corner
FREQUENCIES = (112.5, 340.0, 702.25)  # Hz
T0, T1 = 400.0, 300.0  # K at x = 0 and x = L
K_AL = 167.0  # W/(m K)
DIVISIONS = (8, 4, 2)


def strained(nodes: np.ndarray) -> np.ndarray:
    """The displacement of a bar pulled along x, fixed at the origin: linear in the coordinates."""
    eps = SIGMA / E
    return nodes * np.array([eps, -NU * eps, -NU * eps])


def linear_stress(p: np.ndarray) -> np.ndarray:
    return S0 * (1.0 + p[..., 0] / L + 0.5 * p[..., 1] / W + 0.25 * p[..., 2] / H)


def temperature(p: np.ndarray) -> np.ndarray:
    return T0 + (T1 - T0) * p[..., 0] / L


def _nodal_shares(mesh, face: int) -> np.ndarray:
    """Each node's share of a uniform traction on a flat face of straight TRI6: a third per midside node."""
    tris = mesh.face_tris([face])
    area, _ = mesh.tri_areas_normals(tris)
    share = np.zeros(mesh.n_nodes)
    for k in (3, 4, 5):
        np.add.at(share, mesh.tris[tris][:, k], area / 3.0)
    return share / area.sum()


def static_result(mesh) -> ResultSet:
    n = mesh.n_nodes
    uniform = np.zeros((n, 6))
    uniform[:, 0] = SIGMA
    strain = np.zeros((n, 6))
    strain[:, :3] = np.array([1.0, -NU, -NU]) * SIGMA / E
    reaction = np.zeros((n, 3))
    reaction[:, 0] = -FORCE * _nodal_shares(mesh, BOX_FACES["x0"])
    varying = np.zeros((n, 6))
    varying[:, 0] = linear_stress(mesh.nodes)
    study = StudySpec(
        name="bar pull", type=StudyType.STATIC, materials=[MaterialAssignment(material="steel")],
        supports=[Fixed(faces=FacesById(ids=[BOX_FACES["x0"]]))],
        loads=[ForceLoad(faces=FacesById(ids=[BOX_FACES["x1"]]), vector=(FORCE, 0.0, 0.0))],
    ).model_dump(mode="json")
    error = np.linspace(0.01, 0.2, mesh.n_tets)
    return ResultSet(
        study=study, provenance=Provenance(backend="synthetic", residual=1e-12, timings={"solve": 0.1}),
        steps=[
            ResultStep(index=1, kind="static", value=1.0, label="pull", meta={"converged": True, "history": list(range(500))},
                       node_fields={"displacement": strained(mesh.nodes), "stress": uniform, "strain": strain, "reaction_force": reaction}),
            ResultStep(index=2, kind="static", value=1.0, label="linear stress",
                       node_fields={"displacement": strained(mesh.nodes), "stress": varying},
                       elem_fields={"stress_error": error, "stress_ip": np.full((mesh.n_tets, 4, 6), S0),
                                    "strain_ip": np.full((mesh.n_tets, 4, 6), S0 / E), "plastic_strain_ip": np.full((mesh.n_tets, 4), 0.002)}),
        ],
        checks=[Check(name="residual", status="pass", message="residual 1e-12", value=1e-12, limit=1e-8)],
        assumptions=[Assumption(text="small displacements", source="engine", topic="physics")])


def modal_result(mesh) -> ResultSet:
    x = mesh.nodes[:, 0] / L
    steps = []
    for k, freq in enumerate(FREQUENCIES):
        shape = np.zeros((mesh.n_nodes, 3))
        shape[:, 2 if k != 1 else 1] = 3.0 * x**2 if k < 2 else 3.0 * np.sin(1.5 * np.pi * x)
        steps.append(ResultStep(index=k + 1, kind="mode", value=freq, label=f"mode {k + 1}", node_fields={"displacement": shape}))
    study = StudySpec(name="bar modes", type=StudyType.MODAL, materials=[MaterialAssignment(material="steel")],
                      supports=[Fixed(faces=FacesById(ids=[BOX_FACES["x0"]]))]).model_dump(mode="json")
    return ResultSet(study=study, steps=steps, provenance=Provenance(backend="synthetic"))


def thermal_result(mesh) -> ResultSet:
    n = mesh.n_nodes
    flux = np.zeros((n, 3))
    flux[:, 0] = K_AL * (T0 - T1) / L
    heat = np.zeros(n)
    power = flux[0, 0] * W * H
    heat += power * _nodal_shares(mesh, BOX_FACES["x0"]) - power * _nodal_shares(mesh, BOX_FACES["x1"])
    aluminium = get_material("aluminum_6061_t6")
    study = StudySpec(name="bar heat", type=StudyType.THERMAL, materials=[
        MaterialAssignment(bodies=BodiesById(ids=[1]), material="aluminum_6061_t6"),
        MaterialAssignment(bodies=BodiesById(ids=[2]), material=aluminium.model_copy(update={"name": "dense aluminium", "density": 5400.0})),
    ]).model_dump(mode="json")
    step = ResultStep(index=0, kind="thermal", value=1.0, label="steady",
                      node_fields={"temperature": temperature(mesh.nodes), "heat_flux": flux, "reaction_heat": heat})
    return ResultSet(study=study, steps=[step], provenance=Provenance(backend="synthetic", residual=float("nan")))


def transient_result(mesh) -> ResultSet:
    """Two time steps on one body. The heat put in at the held face x = 0 is undefined on the first, known on the second."""
    steady = thermal_result(mesh).steps[0].node_fields
    jump = steady["reaction_heat"].copy()
    jump[mesh.face_nodes([BOX_FACES["x0"]])] = np.nan
    study = StudySpec(name="bar warm-up", type=StudyType.THERMAL, materials=[MaterialAssignment(material="aluminum_6061_t6")]).model_dump(mode="json")
    steps = [ResultStep(index=k, kind="time", value=0.5 * k, label=f"t = {0.5 * k:g} s", node_fields={**steady, "reaction_heat": heat})
             for k, heat in enumerate((jump, steady["reaction_heat"]))]
    return ResultSet(study=study, steps=steps, provenance=Provenance(backend="synthetic"))


def split_in_two(mesh):
    """The same mesh with the half beyond x = L/2 as body 2."""
    centre = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)
    return dataclasses.replace(mesh, tet_body=np.where(centre[:, 0] > L / 2, 2, 1).astype(np.int32))


def fill(ws: Workspace) -> SimpleNamespace:
    """Write the three results into a workspace (float64, so the tests can compare to round-off)."""
    mesh = box_mesh((L, W, H), DIVISIONS)
    halves = split_in_two(mesh)
    return SimpleNamespace(
        ws=ws, mesh=mesh, halves=halves,
        static=save_result(ws, static_result(mesh), mesh, result_id="res_static", dtype="float64"),
        modal=save_result(ws, modal_result(mesh), mesh, result_id="res_modal", dtype="float64"),
        thermal=save_result(ws, thermal_result(halves), halves, result_id="res_thermal", dtype="float64"))


def checked(out):
    """The answer itself, after checking that it is strict JSON and survives a round trip."""
    text = json.dumps(out.model_dump(mode="json"), allow_nan=False)
    assert type(out).model_validate_json(text).model_dump(mode="json") == json.loads(text)
    return out
