"""Reactions in the results contract from what CalculiX reports at the nodes.

CalculiX's ``RF`` (the ``FORC`` block of the .frd file) is the internal nodal force ``K u``: at a supported
degree of freedom that is the reaction plus any load applied there, at a free one it is the applied load.
Its ``RFL`` is the same thing for heat: the conducted nodal heat flow ``K_T T``, which is the heat a fixed
temperature puts in plus the flux, film, radiation and internal heat applied at that node (measured on 2.24:
at free nodes ``RFL`` equals the applied nodal heat to print precision).

The contract wants the force the supports put on the body, zero away from supports, and the heat the fixed
temperatures put in, zero away from them. So the applied nodal loads are subtracted on the constrained
directions and everything else is dropped. The constrained directions are found the way ``fea.ccx.bc``
writes them into the deck: single components for fixed, prescribed and axis-aligned frictionless faces, the
averaged nodal normal for any other frictionless face.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from fea.ccx.bc import AXIS_ALIGNED_TOL, body_ids, face_ids, face_node_normals
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import (
    Convection,
    Displacement,
    EdgeDisplacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    MomentLoad,
    PressureLoad,
    Radiation,
    StudySpec,
)
from fea.fem.constraints import support_edge_nodes

#: Constraint directions at a node are independent when their eigenvalue exceeds this fraction of the largest.
RANK_TOL = 1e-6
#: A component of a node carries a reaction when its row of the projector has an entry above this.
MASK_TOL = 1e-12
#: Points of the rule CalculiX integrates the heat capacity of a C3D10 with (tests/fem/test_thermal_amplitudes.py).
CCX_CAPACITY_RULE_POINTS = 4
#: Degree of the rules CalculiX integrates a pressure on a 6-node face (3 points) and a body force in a C3D10
#: (4 points) with. The copies subtracted at held nodes must split a load between the nodes the same way. On
#: flat faces and straight elements every rule of this degree or better gives the same nodal forces; on
#: curved ones a better rule gives the same total and other nodal values. Measured on a Gmsh quarter cylinder
#: with the default rules of ``fea.fem.loads`` (degree 8 and 5): the reaction of the symmetry faces under a
#: bore pressure was 3.1e-6 of the load off, that of a fixed curved face under gravity 1.2e-6.
CCX_FACE_RULE_DEGREE = 2
CCX_BODY_RULE_DEGREE = 2


@dataclass(eq=False)
class SupportMap:
    """Where the supports of a study can carry a reaction."""

    nodes: np.ndarray  # (k,) sorted nodes with at least one constrained direction
    projector: np.ndarray  # (k, 3, 3) orthogonal projector onto each node's constrained directions
    mask: np.ndarray  # (n_nodes, 3) bool: components that can hold a reaction (for ``to_result_steps``)
    oblique_nodes: np.ndarray  # (m,) nodes held along a direction that is not a global axis

    @property
    def empty(self) -> bool:
        return self.nodes.size == 0


def support_map(mesh: Mesh, supports: Sequence) -> SupportMap:
    """Constrained directions of every supported node, as ``fea.ccx.bc.support_cards`` writes them."""
    n = mesh.n_nodes
    axis = np.zeros((n, 3), dtype=bool)
    oblique_nodes: list[np.ndarray] = []
    oblique_normals: list[np.ndarray] = []
    for support in supports:
        if isinstance(support, Fixed):
            axis[mesh.face_nodes(face_ids(support.faces))] = True
        elif isinstance(support, Displacement):
            held = [k for k, v in enumerate((support.ux, support.uy, support.uz)) if v is not None]
            if held:
                nodes = mesh.face_nodes(face_ids(support.faces))
                axis[np.ix_(nodes, held)] = True
        elif isinstance(support, EdgeDisplacement):
            held = [k for k, v in enumerate((support.ux, support.uy, support.uz)) if v is not None]
            axis[np.ix_(support_edge_nodes(mesh, support, "an edge support"), held)] = True
        elif isinstance(support, Frictionless):
            for f in face_ids(support.faces):
                nodes, normals = face_node_normals(mesh, f)
                k = int(np.argmax(np.abs(normals).sum(axis=0)))
                if np.abs(np.delete(normals, k, axis=1)).max() <= AXIS_ALIGNED_TOL:
                    axis[nodes, k] = True
                else:
                    oblique_nodes.append(nodes)
                    oblique_normals.append(normals)
    mask = axis.copy()
    nodes = np.flatnonzero(axis.any(axis=1))
    projector = np.zeros((nodes.size, 3, 3))
    idx = np.arange(3)
    projector[:, idx, idx] = axis[nodes]
    general = np.zeros(0, dtype=np.int64)
    if oblique_nodes:
        on, onrm = np.concatenate(oblique_nodes), np.concatenate(oblique_normals)
        general, inverse = np.unique(on, return_inverse=True)
        M = np.zeros((general.size, 3, 3))
        M[:, idx, idx] = axis[general]
        np.add.at(M, inverse, onrm[:, :, None] * onrm[:, None, :])
        w, v = np.linalg.eigh(M)
        keep = w > RANK_TOL * w[:, -1:]
        P = np.einsum("kij,kj,klj->kil", v, keep.astype(np.float64), v)
        mask[general] = np.abs(P).max(axis=2) > MASK_TOL
        nodes = np.union1d(nodes, general)
        projector = np.zeros((nodes.size, 3, 3))
        projector[:, idx, idx] = axis[nodes]
        projector[np.searchsorted(nodes, general)] = P
    return SupportMap(nodes=nodes, projector=projector, mask=mask, oblique_nodes=general)


def applied_force_parts(
    mesh: Mesh, study: StudySpec, materials: Mapping[int, Material]
) -> list[tuple[object, np.ndarray]]:
    """Each mechanical load of the study with its full nodal forces (n_nodes, 3) in N.

    Forces, moments, pressures and gravity. A temperature change is left out: its effect is inside CalculiX's
    internal force already. A force is split between the nodes the way ``fea.ccx.bc`` writes it into the
    deck; a pressure and gravity are split the way CalculiX integrates them (``CCX_FACE_RULE_DEGREE``,
    ``CCX_BODY_RULE_DEGREE``).
    """
    from fea.fem.loads import force_vector, gravity_vector, moment_vector, pressure_vector

    parts: list[tuple[object, np.ndarray]] = []
    for load in study.loads:
        if isinstance(load, ForceLoad):
            vector = force_vector(mesh, face_ids(load.faces), load.vector)
        elif isinstance(load, MomentLoad):
            vector = moment_vector(mesh, face_ids(load.faces), load.vector)
        elif isinstance(load, PressureLoad):
            vector = pressure_vector(mesh, face_ids(load.faces), load.magnitude, degree=CCX_FACE_RULE_DEGREE)
        elif isinstance(load, Gravity):
            vector = gravity_vector(mesh, materials, load.acceleration, degree=CCX_BODY_RULE_DEGREE)
        else:
            continue
        parts.append((load, vector.reshape(-1, 3)))
    return parts


def deformed_pressure(mesh: Mesh, load: PressureLoad, displacement: np.ndarray) -> np.ndarray:
    """Nodal forces (n_nodes, 3) of a pressure acting on the displaced faces.

    With large deformation CalculiX applies a pressure to the current surface (a follower load), so its
    resultant changes with the area and the direction of the faces.
    """
    from fea.fem.loads import pressure_vector

    moved = replace(mesh, nodes=mesh.nodes + np.asarray(displacement, dtype=np.float64))
    return pressure_vector(moved, face_ids(load.faces), load.magnitude, degree=CCX_FACE_RULE_DEGREE).reshape(-1, 3)


def applied_forces(
    mesh: Mesh,
    study: StudySpec,
    materials: Mapping[int, Material],
    *,
    factor: Callable[[object], float] | None = None,
) -> np.ndarray:
    """Nodal forces (n_nodes, 3) in N of the study's mechanical loads.

    ``factor`` gives the multiplier of each load (its amplitude at a time); without it the full load is applied.
    """
    f = np.zeros((mesh.n_nodes, 3))
    for load, vector in applied_force_parts(mesh, study, materials):
        f += (1.0 if factor is None else float(factor(load))) * vector
    return f


def reaction_force(internal: np.ndarray, applied: np.ndarray, supports: SupportMap) -> np.ndarray:
    """Contract ``reaction_force`` (n_nodes, 3): internal minus applied force on the constrained directions."""
    out = np.zeros_like(np.asarray(internal, dtype=np.float64))
    if not supports.empty:
        diff = internal[supports.nodes] - applied[supports.nodes]
        out[supports.nodes] = np.einsum("kij,kj->ki", supports.projector, diff)
    return out


def fixed_temperature_nodes(mesh: Mesh, study: StudySpec) -> np.ndarray:
    """Sorted nodes on the faces of every fixed-temperature condition."""
    faces = sorted({f for c in study.thermal if isinstance(c, FixedTemperature) for f in face_ids(c.faces)})
    return mesh.face_nodes(faces) if faces else np.zeros(0, dtype=np.int64)


def applied_heat(mesh: Mesh, study: StudySpec, temperature: np.ndarray, *,
                 factor: Callable[[object], float] | None = None) -> dict[str, np.ndarray]:
    """Nodal heat (n_nodes,) in W put in by each kind of thermal condition except fixed temperatures.

    Keys: ``flux`` (heat flux and heat flow), ``internal`` (internal heat), ``film`` (convection at the given
    temperatures) and ``radiation``. Surface terms use CalculiX's rule (``CCX_SURFACE_RULE_DEGREE``), so the
    nodal shares match what CalculiX applied. ``factor`` gives the multiplier of a heat flux, heat flow or
    internal heat (its amplitude at a time of a transient); without it the full value is applied.
    """
    from fea.fem import thermal as th

    n = mesh.n_nodes
    degree = th.CCX_SURFACE_RULE_DEGREE
    T = np.asarray(temperature, dtype=np.float64)
    out = {key: np.zeros(n) for key in ("flux", "internal", "film", "radiation")}
    for c in study.thermal:
        scale = 1.0 if factor is None else float(factor(c))
        if isinstance(c, HeatFluxLoad):
            out["flux"] += scale * th.flux_vector(mesh, face_ids(c.faces), c.flux, degree=degree)
        elif isinstance(c, HeatFlow):
            out["flux"] += scale * th.heat_flow_vector(mesh, face_ids(c.faces), c.power, degree=degree)
        elif isinstance(c, InternalHeat):
            out["internal"] += scale * th.internal_heat_vector(mesh, body_ids(c.bodies, mesh), c.power)
        elif isinstance(c, Convection):
            H, rhs = th.convection_terms(mesh, face_ids(c.faces), c.coefficient, c.ambient_temperature, degree=degree)
            out["film"] += rhs - H @ T
        elif isinstance(c, Radiation):
            H, rhs = th.radiation_terms(mesh, face_ids(c.faces), c.effective_emissivity, c.ambient_temperature, T, degree=degree)
            out["radiation"] += rhs - H @ T
    return out


def stored_heat(mesh: Mesh, materials: Mapping[int, Material], rate: np.ndarray) -> np.ndarray:
    """Heat (n_nodes,) in W that warming at ``rate`` = dT/dt (K/s) takes up at each node, with CalculiX's capacity rule.

    CalculiX's ``RFL`` is ``K_T T`` in a transient too, without ``C dT/dt`` (measured on 2.24: at free nodes it equals
    the applied heat minus the stored heat). The heat a fixed temperature puts in includes what its nodes store, so
    in a transient pass ``applied - stored_heat(...)`` to ``reaction_heat``, with the rate of that increment,
    ``(T1 - T0) / dt``. Without it the reaction of a face that heats a cold body comes out too small.
    """
    from fea.fem import thermal as th

    capacity = th.assemble_capacity(mesh, dict(materials), rule_points=CCX_CAPACITY_RULE_POINTS)
    return np.asarray(capacity @ np.asarray(rate, dtype=np.float64))


def reaction_heat(internal: np.ndarray, applied: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Contract ``reaction_heat`` (n_nodes,): conducted minus applied nodal heat at the fixed-temperature nodes."""
    out = np.zeros(np.asarray(internal).shape[0], dtype=np.float64)
    if nodes.size:
        out[nodes] = internal[nodes] - applied[nodes]
    return out
