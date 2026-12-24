"""Consistent nodal load vectors on a TET10 mesh: traction, force, moment, pressure, gravity, thermal strain.

Every vector is float64 of length ``mesh.n_dof`` in newtons, with structural dof = 3 * node + component.
Loads are integrated with the element shape functions and never lumped by hand: on a straight TET10 the
corner nodes get a negative share of a body force (-V/20 each, mid-edge nodes +V/5), and that is correct.

Also here, because they come from the same integrals: the nodal temperatures of the study's temperature-field loads
(``temperature_change_field``), the nodal start velocities of a dynamic event (``initial_velocity_field``) and the
mass-weighted mean of a nodal field over bodies (``body_mean``).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

import numpy as np

from fea.core.errors import InputError, MeshError, NotSupportedError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.results import ResultStep
from fea.core.study import (
    TEMPERATURE_FIELD_LOADS,
    Amplitude,
    ForceLoad,
    Gravity,
    LinearTemperature,
    MomentLoad,
    PressureLoad,
    StudySpec,
    TemperatureChange,
    TemperatureFromResult,
)
from fea.fem.elemgeom import tri_geometry
from fea.fem.shape import tet10_grad, tet10_shape, tet_rule_degree, tri_rule_degree

#: Triangle rule degree for surface loads (16 points). A flat TRI6 needs 2 and pressure on a curved TRI6
#: is exact at 4; area and traction on a curved TRI6 integrate a square root, so more points help there.
SURFACE_QUAD_DEGREE = 8
#: Tetrahedron rule degree for body forces (15 points): exact on straight (needs 2) and curved (needs 5) TET10.
BODY_QUAD_DEGREE = 5
#: Tetrahedron rule degree for thermal strain loads. 2 is the 4-point C3D10 stiffness rule: load and
#: stiffness then use the same points, so a free expansion is stress-free to round-off on curved meshes too.
THERMAL_QUAD_DEGREE = 2
#: Elements mapped at a time, to bound memory.
CHUNK_ELEMENTS = 100_000
#: A moment is refused on faces whose second moments of area differ by more than this: they are a line, not a
#: surface, and a moment about that line would need tractions without limit.
MAX_INERTIA_RATIO = 1e12
#: Two bodies that share nodes start with the same velocity there when it agrees within this fraction of the
#: largest start velocity of the study.
SHARED_VELOCITY_RTOL = 1e-9
#: The same for the temperature change at shared nodes, as a fraction of the largest change.
SHARED_TEMPERATURE_RTOL = 1e-9

__all__ = [
    "amplitude_factor",
    "amplitude_integral",
    "amplitude_value",
    "assemble_loads",
    "body_mean",
    "face_area",
    "find_amplitude",
    "force_vector",
    "gravity_vector",
    "initial_velocity_field",
    "moment_vector",
    "pressure_vector",
    "resultant",
    "stored_temperature",
    "temperature_change_field",
    "thermal_load_vector",
    "traction_vector",
    "uniform_temperature_change",
]


# ------------------------------------------------------------------ input helpers
def _face_ids(face_ids) -> np.ndarray:
    ids = np.unique(np.atleast_1d(np.asarray(face_ids, dtype=np.int64)))
    if ids.size == 0:
        raise InputError("no faces were given", code="no_faces", hint="select at least one face for this load or support")
    return ids


def _vec3(value, what: str) -> np.ndarray:
    v = np.asarray(value, dtype=np.float64)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise InputError(f"{what} must be three finite numbers (x, y, z)", code="bad_vector")
    return v


def _scalar(value, what: str) -> float:
    v = float(value)
    if not np.isfinite(v):
        raise InputError(f"{what} must be a finite number", code="bad_value")
    return v


def selector_ids(selector, what: str) -> list[int]:
    """Ids of a resolved (``by: "id"``) selector."""
    if getattr(selector, "by", None) != "id":
        raise InputError(
            f"{what} uses an unresolved '{getattr(selector, 'by', '?')}' selector",
            code="unresolved_selector",
            hint="run fea.core.study.resolve_study on the study before building loads or constraints",
        )
    return [int(i) for i in selector.ids]


def _chunks(idx: np.ndarray) -> Iterator[np.ndarray]:
    for start in range(0, len(idx), CHUNK_ELEMENTS):
        yield idx[start : start + CHUNK_ELEMENTS]


def _body_groups(mesh: Mesh, materials: Mapping[int, Material]) -> Iterator[tuple[int, Material, np.ndarray]]:
    for body in mesh.body_ids():
        material = materials.get(int(body))
        if material is None:
            raise InputError(
                f"body {int(body)} has no material", code="missing_material",
                hint="pass materials as a dict keyed by body id that covers every body in the mesh",
            )
        yield int(body), material, mesh.body_tets(body)


def find_amplitude(study: StudySpec, name: str) -> Amplitude:
    """The load history called ``name`` in the study."""
    for amplitude in study.amplitudes:
        if amplitude.name == name:
            return amplitude
    raise InputError(f"amplitude '{name}' is not defined in the study", code="unknown_amplitude")


def _history(amplitude: Amplitude) -> np.ndarray:
    points = np.asarray(amplitude.points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        raise InputError(f"amplitude '{amplitude.name}' has no points", code="bad_amplitude")
    if np.any(np.diff(points[:, 0]) < 0.0):
        raise InputError(f"the times of amplitude '{amplitude.name}' must not decrease", code="bad_amplitude")
    return points


def amplitude_value(amplitude: Amplitude, time: float) -> float:
    """Factor of a load history at ``time``: linear between points, held constant outside them.

    Two points at the same time are a jump; at that very time the later point counts.
    """
    points = _history(amplitude)
    return float(np.interp(_scalar(time, "time"), points[:, 0], points[:, 1]))


def amplitude_integral(amplitude: Amplitude, start: float, end: float, *, magnitude: bool = False) -> float:
    """Exact integral (s) of a load history from ``start`` to ``end``; ``magnitude`` integrates its size instead.

    With ``end`` before ``start`` the result is minus the integral from ``end`` to ``start``.
    """
    points = _history(amplitude)
    start, end = _scalar(start, "start"), _scalar(end, "end")
    if end < start:  # the jump handling below reads the history forwards
        return -amplitude_integral(amplitude, end, start, magnitude=magnitude)
    inside = points[(points[:, 0] > start) & (points[:, 0] < end)]
    at_end = points[points[:, 0] == end]
    last = float(at_end[0, 1]) if len(at_end) else amplitude_value(amplitude, end)  # value just before a jump
    t = np.concatenate([[start], inside[:, 0], [end]])
    v = np.concatenate([[amplitude_value(amplitude, start)], inside[:, 1], [last]])
    if not magnitude:
        return float(np.trapezoid(v, t))
    a, b, width = np.abs(v[:-1]), np.abs(v[1:]), np.diff(t)
    crosses = v[:-1] * v[1:] < 0.0  # two triangles instead of one trapezoid where the sign changes
    mean = np.where(crosses, 0.5 * (a * a + b * b) / np.where(crosses, a + b, 1.0), 0.5 * (a + b))
    return float(mean @ width)


def amplitude_factor(study: StudySpec, name: str | None, time: float | None) -> float:
    """Factor of the named load history at ``time`` (see ``amplitude_value``).

    Returns 1 when the item has no amplitude or when ``time`` is None (the full load).
    """
    if name is None or time is None:
        return 1.0
    return amplitude_value(find_amplitude(study, name), time)


# ------------------------------------------------------------------ surface loads
def _surface(mesh: Mesh, face_ids, degree: int | None):
    """Yield ``(tris, N, wdA, normal)`` for the triangles of the faces, a chunk at a time."""
    tri_idx = mesh.face_tris(_face_ids(face_ids))
    points, weights = tri_rule_degree(SURFACE_QUAD_DEGREE if degree is None else degree)
    for part in _chunks(tri_idx):
        tris = mesh.tris[part]
        N, wdA, normal, _ = tri_geometry(mesh.nodes, tris, points, weights)
        yield tris, N, wdA, normal


def _area_share(mesh: Mesh, face_ids, degree: int | None) -> np.ndarray:
    """Integral of each node's shape function over the faces, (n_nodes,) in m^2. Sums to the area."""
    share = np.zeros(mesh.n_nodes)
    for tris, N, wdA, _ in _surface(mesh, face_ids, degree):
        share += np.bincount(tris.ravel(), weights=(wdA @ N).ravel(), minlength=mesh.n_nodes)
    return share


def face_area(mesh: Mesh, face_ids, *, degree: int | None = None) -> float:
    """Area in m^2 of the given CAD faces, by quadrature on the curved TRI6 triangles."""
    return float(sum(float(wdA.sum()) for _, _, wdA, _ in _surface(mesh, face_ids, degree)))


def traction_vector(mesh: Mesh, face_ids, traction: Sequence[float], *, degree: int | None = None) -> np.ndarray:
    """Consistent nodal forces of a uniform traction vector in Pa on the given faces."""
    t = _vec3(traction, "traction")
    return np.outer(_area_share(mesh, face_ids, degree), t).ravel()


def force_vector(mesh: Mesh, face_ids, total_force: Sequence[float], *, degree: int | None = None) -> np.ndarray:
    """Consistent nodal forces of a total force in N spread as a uniform traction (force / area)."""
    force = _vec3(total_force, "total_force")
    share = _area_share(mesh, face_ids, degree)
    area = float(share.sum())
    if not area > 0.0:
        raise MeshError("the selected faces have no area", code="zero_area")
    return np.outer(share / area, force).ravel()


def moment_vector(mesh: Mesh, face_ids, moment: Sequence[float], *, degree: int | None = None) -> np.ndarray:
    """Consistent nodal forces of a pure moment in N m on the faces together (see ``fea.core.study.MomentLoad``).

    The traction is ``t = w x (x - c)`` with ``c`` the area centroid and ``J w = M``, ``J`` the second moment of area
    ``int (|r|^2 I - r r^T) dA``. The nodal forces add up to no force and to the moment to round-off on curved
    faces too, because centroid, ``J`` and forces use the same points.
    """
    M = _vec3(moment, "moment")
    parts = [(tris, N, wdA, np.einsum("qa,tai->tqi", N, mesh.nodes[tris])) for tris, N, wdA, _ in _surface(mesh, face_ids, degree)]
    area = sum(float(wdA.sum()) for _, _, wdA, _ in parts)
    if not area > 0.0:
        raise MeshError("the selected faces have no area", code="zero_area")
    centroid = sum(np.einsum("tq,tqi->i", wdA, x) for _, _, wdA, x in parts) / area
    second = sum(np.einsum("tq,tqi,tqj->ij", wdA, x - centroid, x - centroid) for _, _, wdA, x in parts)
    J = np.trace(second) * np.eye(3) - second
    values = np.linalg.eigvalsh(J)
    if not values[0] * MAX_INERTIA_RATIO > values[-1]:
        raise MeshError("the selected faces have no width, so they cannot carry a moment about their own line", code="zero_width")
    w = np.linalg.solve(J, M)
    f = np.zeros((mesh.n_nodes, 3))
    for tris, N, wdA, x in parts:
        fe = np.einsum("qa,tq,tqi->tai", N, wdA, np.cross(w, x - centroid))
        for i in range(3):
            f[:, i] += np.bincount(tris.ravel(), weights=fe[:, :, i].ravel(), minlength=mesh.n_nodes)
    return f.ravel()


def pressure_vector(mesh: Mesh, face_ids, pressure: float, *, degree: int | None = None) -> np.ndarray:
    """Consistent nodal forces of a pressure in Pa normal to the (possibly curved) faces; positive pushes in."""
    p = _scalar(pressure, "pressure")
    n = mesh.n_nodes
    f = np.zeros((n, 3))
    for tris, N, wdA, normal in _surface(mesh, face_ids, degree):
        fe = np.einsum("qa,tq,tqi->tai", N, wdA, normal)  # (nt, 6, 3): integral of N_a * outward normal
        flat = tris.ravel()
        for i in range(3):
            f[:, i] -= p * np.bincount(flat, weights=fe[:, :, i].ravel(), minlength=n)
    return f.ravel()


# --------------------------------------------------------------------- body loads
def _jacobian(nodes: np.ndarray, tets: np.ndarray, dN: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``J[e, q, i, k] = d x_i / d xi_k`` and its determinant (ne, nq).

    The same mapping as ``fea.fem.elemgeom.tet_geometry`` without the physical gradients, which body
    loads do not need and which cost most of the time there; a test holds the two together.
    """
    J = np.einsum("qak,eai->eqik", dN, nodes[tets], optimize=True)
    det = np.einsum("eqi,eqi->eq", J[..., 0], np.cross(J[..., 1], J[..., 2]))
    if det.size and not (det.min() > 0.0 and det.max() < np.inf):  # a NaN fails both comparisons
        nonfinite = int((~np.isfinite(det)).any(axis=1).sum())
        inverted = int((det <= 0.0).any(axis=1).sum())
        if nonfinite:  # the same two errors as fea.fem.elemgeom.tet_geometry
            also = f"; {inverted} more have a non-positive Jacobian" if inverted else ""
            raise MeshError(
                f"{nonfinite} elements have a Jacobian that is not finite{also}", code="nonfinite_geometry",
                hint="a node coordinate is NaN or infinite",
            )
        raise MeshError(f"{inverted} elements have a non-positive Jacobian", code="inverted_elements")
    return J, det


def _nodal_mass(mesh: Mesh, materials: Mapping[int, Material], degree: int | None, bodies: Sequence[int] | None = None) -> np.ndarray:
    """Integral of density times each node's shape function, (n_nodes,) in kg. Sums to the mass (of ``bodies`` when given)."""
    points, weights = tet_rule_degree(BODY_QUAD_DEGREE if degree is None else degree)
    wN, dN = weights[:, None] * tet10_shape(points), tet10_grad(points)
    mass = np.zeros(mesh.n_nodes)
    for body, material, idx in _body_groups(mesh, materials):
        if bodies is not None and body not in bodies:
            continue
        for part in _chunks(idx):
            tets = mesh.tets[part]
            _, det = _jacobian(mesh.nodes, tets, dN)
            mass += material.density * np.bincount(tets.ravel(), weights=(det @ wN).ravel(), minlength=mesh.n_nodes)
    return mass


def _body_selection(mesh: Mesh, selector, what: str) -> list[int]:
    """Body ids of a resolved selector (``all`` = every body), each one in the mesh."""
    if getattr(selector, "by", None) == "all":
        return [int(b) for b in mesh.body_ids()]
    ids = sorted(set(selector_ids(selector, what)))
    if not ids:
        raise InputError(f"{what} selects no body", code="no_bodies", hint="select at least one body, or all of them")
    missing = np.setdiff1d(ids, mesh.body_ids())
    if missing.size:
        raise InputError(f"the mesh has no body {missing.tolist()}", code="unknown_body")
    return ids


def body_mean(mesh: Mesh, materials: Mapping[int, Material], values, bodies=None) -> np.ndarray:
    """Mass-weighted mean of a nodal field over bodies (ids, or None for all): a number, or one per component.

    ``values`` is (n_nodes,) or (n_nodes, k). For displacement and velocity this is the motion of the centre of mass,
    exactly as the elements carry it: the total momentum is the mass times this mean.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.ndim not in (1, 2) or v.shape[0] != mesh.n_nodes:
        raise InputError(f"the field must have one row per node ({mesh.n_nodes}), got shape {v.shape}", code="bad_field")
    chosen = [int(b) for b in mesh.body_ids()] if bodies is None else [int(b) for b in np.atleast_1d(bodies)]
    unknown = np.setdiff1d(chosen, mesh.body_ids())
    if unknown.size or not chosen:
        raise InputError(f"the mesh has no body {unknown.tolist()}", code="unknown_body")
    mass = _nodal_mass(mesh, materials, None, chosen)
    if not mass.sum() > 0.0:
        raise InputError(f"body(ies) {chosen} have no mass", code="zero_mass", hint="give their material a density")
    return (mass @ v) / mass.sum()


def _claim(mesh: Mesh, owner: np.ndarray, field: np.ndarray, bodies: Sequence[int], values: np.ndarray, tol: float) -> np.ndarray:
    """Nodes of ``bodies`` where ``values`` (one row per node) disagrees with what another body already holds there."""
    nodes = np.unique(mesh.tets[mesh.body_tets(list(bodies))])
    gap = np.abs(field[nodes] - values[nodes]).reshape(nodes.size, -1).max(axis=1)
    return nodes[owner[nodes] & (gap > tol)]


def initial_velocity_field(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material]) -> np.ndarray | None:
    """Nodal start velocities (n_nodes, 3) in m/s of ``study.initial_velocity``, or None when the study has none.

    A body in no entry starts at rest. Refused: a body in two entries, and bodies that share nodes but would start
    with different velocities there (the shared nodes can only move one way).
    """
    if not study.initial_velocity:
        return None
    velocity, used = np.zeros((mesh.n_nodes, 3)), np.zeros(mesh.n_nodes, dtype=bool)
    fields: list[tuple[list[int], np.ndarray]] = []
    seen: set[int] = set()
    for k, item in enumerate(study.initial_velocity):
        bodies = _body_selection(mesh, item.bodies, f"start velocity {k}")
        twice = sorted(seen & set(bodies))
        if twice:
            raise InputError(f"body(ies) {twice} have two start velocities", code="conflicting_velocity",
                             hint="name every body in one entry of initial_velocity only")
        seen |= set(bodies)
        v = np.tile(_vec3(item.velocity, "velocity"), (mesh.n_nodes, 1))
        if item.angular_velocity is not None:
            about = body_mean(mesh, materials, mesh.nodes, bodies) if item.about is None else _vec3(item.about, "about")
            v += np.cross(_vec3(item.angular_velocity, "angular velocity"), mesh.nodes - about)
        fields.append((bodies, v))
    at_rest = [int(b) for b in mesh.body_ids() if int(b) not in seen]
    if at_rest:
        fields.append((at_rest, np.zeros((mesh.n_nodes, 3))))
    tol = SHARED_VELOCITY_RTOL * max(float(np.abs(v[np.unique(mesh.tets[mesh.body_tets(b)])]).max()) for b, v in fields)
    for bodies, v in fields:
        clash = _claim(mesh, used, velocity, bodies, v, tol)
        if clash.size:
            raise InputError(f"body(ies) {bodies} share {clash.size} node(s) with another body that starts with a different velocity",
                             code="conflicting_velocity", details={"bodies": bodies, "nodes": clash[:20].tolist()},
                             hint="give joined bodies the same motion, or mesh them apart (conformal_interfaces off) with contact between them")
        nodes = np.unique(mesh.tets[mesh.body_tets(bodies)])
        velocity[nodes], used[nodes] = v[nodes], True
    return velocity


def gravity_vector(
    mesh: Mesh, materials: Mapping[int, Material], acceleration: Sequence[float], *, degree: int | None = None
) -> np.ndarray:
    """Consistent nodal forces of the body force density * acceleration (m/s^2) in every body."""
    g = _vec3(acceleration, "acceleration")
    return np.outer(_nodal_mass(mesh, materials, degree), g).ravel()


def _thermal(
    mesh: Mesh,
    materials: Mapping[int, Material],
    dt_nodal: np.ndarray | None,
    dt_tet: np.ndarray | None,
    degree: int | None,
) -> np.ndarray:
    """Thermal strain load for a nodal field plus a uniform change per tetrahedron (either may be None)."""
    points, weights = tet_rule_degree(THERMAL_QUAD_DEGREE if degree is None else degree)
    N, dN = tet10_shape(points), tet10_grad(points)
    n = mesh.n_nodes
    f = np.zeros((n, 3))
    for body, material, idx in _body_groups(mesh, materials):
        for part in _chunks(idx):
            tets = mesh.tets[part]
            dT = np.zeros((len(part), 10))
            if dt_nodal is not None:
                dT += dt_nodal[tets]
            if dt_tet is not None:
                dT += dt_tet[part, None]
            if not dT.any():
                continue
            if material.thermal_expansion is None:
                raise InputError(
                    f"material '{material.name}' of body {body} has no thermal expansion coefficient",
                    code="missing_thermal_expansion",
                    hint="give the material a thermal_expansion value, or remove the temperature change from this body",
                )
            # stress of a fully restrained thermal strain: E * alpha * dT / (1 - 2 nu), equal in x, y, z
            beta = material.youngs_modulus * material.thermal_expansion / (1.0 - 2.0 * material.poisson_ratio)
            J, _ = _jacobian(mesh.nodes, tets, dN)
            c0, c1, c2 = J[..., 0], J[..., 1], J[..., 2]
            # cof[e, q, k, i] = det * d xi_k / d x_i, so dN/dx * det needs no matrix inverse
            cof = np.stack([np.cross(c1, c2), np.cross(c2, c0), np.cross(c0, c1)], axis=2)
            scale = (beta * weights) * (dT @ N.T)  # (ne, nq)
            fe = np.einsum("qak,eqki->eai", dN, scale[..., None, None] * cof, optimize=True)  # (ne, 10, 3)
            flat = tets.ravel()
            for i in range(3):
                f[:, i] += np.bincount(flat, weights=fe[:, :, i].ravel(), minlength=n)
    return f.ravel()


def _nodal_field(mesh: Mesh, values, what: str) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 0:
        v = np.full(mesh.n_nodes, float(v))
    if v.shape != (mesh.n_nodes,) or not np.isfinite(v).all():
        raise InputError(f"{what} must be one finite value per node ({mesh.n_nodes})", code="bad_field")
    return v


def thermal_load_vector(
    mesh: Mesh, materials: Mapping[int, Material], delta_t_nodal, *, degree: int | None = None
) -> np.ndarray:
    """Equivalent nodal forces of the thermal strain alpha * dT, with dT (K) interpolated by the TET10 shapes."""
    return _thermal(mesh, materials, _nodal_field(mesh, delta_t_nodal, "delta_t_nodal"), None, degree)


# ----------------------------------------------------------------------- assembly
def uniform_temperature_change(mesh: Mesh, study: StudySpec, *, time: float | None = None) -> np.ndarray | None:
    """Temperature change (n_tets,) in K of the study's ``TemperatureChange`` loads, or None when it has none.

    It is kept per tetrahedron because bodies that share nodes may change by different amounts. With
    ``time`` each change is scaled by its amplitude.
    """
    dt_tet: np.ndarray | None = None
    for load in study.loads:
        if not isinstance(load, TemperatureChange):
            continue
        if dt_tet is None:
            dt_tet = np.zeros(mesh.n_tets)
        delta = amplitude_factor(study, load.amplitude, time) * load.delta
        if load.bodies.by == "all":
            dt_tet += delta
            continue
        ids = selector_ids(load.bodies, "a temperature change")
        if not ids:  # it would change nothing and say nothing; a load on no face is refused the same way
            raise InputError(
                "a temperature change selects no body", code="no_bodies",
                hint="select at least one body for the temperature change, or all of them",
            )
        missing = np.setdiff1d(ids, mesh.body_ids())
        if missing.size:
            raise InputError(f"the mesh has no body {missing.tolist()}", code="unknown_body")
        dt_tet[mesh.body_tets(ids)] += delta
    return dt_tet


def stored_temperature(steps: Sequence[ResultStep], time: float | None = None) -> np.ndarray:
    """Nodal temperatures (K) of a finished thermal result: its last step, or at ``time`` s of a transient one.

    Between two stored steps the temperature is interpolated linearly; a time outside them is refused.
    """
    with_field = [s for s in steps if "temperature" in s.node_fields]
    if not with_field:
        raise InputError("the result has no temperatures", code="no_temperature", hint="name a finished thermal result")
    if time is None:
        return np.asarray(with_field[-1].node_fields["temperature"], dtype=np.float64)
    timed = sorted((s for s in with_field if s.kind == "time"), key=lambda s: s.value)
    if not timed:
        raise InputError("a time was asked for, but the result is a steady one", code="no_time_axis", hint="leave 'time' out")
    t = np.array([s.value for s in timed])
    if not t[0] <= time <= t[-1]:
        raise InputError(f"the result covers {t[0]:g} s to {t[-1]:g} s, not {time:g} s", code="time_out_of_range")
    k = min(int(np.searchsorted(t, time, side="right")), len(t) - 1)
    after = np.asarray(timed[k].node_fields["temperature"], dtype=np.float64)
    if k == 0 or t[k] == t[k - 1]:
        return after
    before, share = np.asarray(timed[k - 1].node_fields["temperature"], dtype=np.float64), (time - t[k - 1]) / (t[k] - t[k - 1])
    return (1.0 - share) * before + share * after


def temperature_change_field(
    mesh: Mesh, study: StudySpec, *, stored: Mapping[str, np.ndarray] | None = None, time: float | None = None
) -> np.ndarray | None:
    """Nodal change (n_nodes,) in K from the stress-free temperature of the study's temperature-field loads.

    None when the study has none (``LinearTemperature``, ``TemperatureFromResult``). ``stored`` maps the ``result_id`` of
    each ``TemperatureFromResult`` to that result's nodal temperatures in K (``stored_temperature``), on this mesh.
    ``time`` scales each load by its amplitude. Several loads on a body add up, like ``TemperatureChange`` loads do.
    """
    loads = [(k, x) for k, x in enumerate(study.loads) if isinstance(x, TEMPERATURE_FIELD_LOADS)]
    if not loads:
        return None
    times: dict[str, set[float | None]] = {}
    for _, load in loads:
        if isinstance(load, TemperatureFromResult):
            times.setdefault(load.result_id, set()).add(load.time)
    if twice := sorted(r for r, asked in times.items() if len(asked) > 1):
        raise NotSupportedError(f"loads take the temperatures of result '{twice[0]}' at more than one time", code="temperature_times",
                                hint="name one time of a result per study: only one set of temperatures is passed in for it")
    per_body = {int(b): np.zeros(mesh.n_nodes) for b in mesh.body_ids()}
    for k, load in loads:
        if isinstance(load, LinearTemperature):
            T = load.temperature + (mesh.nodes - _vec3(load.point, "point")) @ _vec3(load.gradient, "gradient")
        elif load.result_id in (stored or {}):
            T = _nodal_field(mesh, stored[load.result_id], f"the temperature of result '{load.result_id}'")
        else:
            raise InputError(f"load {k} takes its temperatures from result '{load.result_id}', which was not passed in",
                             code="temperature_missing", hint="load that result's nodal temperatures and pass them in 'stored'")
        bodies = _body_selection(mesh, load.bodies, f"load {k} ({load.kind})")
        low = float(T[np.unique(mesh.tets[mesh.body_tets(bodies)])].min())
        if low < 0.0:
            raise InputError(f"load {k} ({load.kind}) goes down to {low:.6g} K, below absolute zero", code="bad_field",
                             hint="check the point, the gradient and the units")
        factor = amplitude_factor(study, load.amplitude, time)
        for body in bodies:
            per_body[body] += factor * (T - study.reference_temperature)
    change, used = np.zeros(mesh.n_nodes), np.zeros(mesh.n_nodes, dtype=bool)
    tol = SHARED_TEMPERATURE_RTOL * max(float(np.abs(v).max()) for v in per_body.values())
    for body, v in per_body.items():
        clash = _claim(mesh, used, change, [body], v, tol)
        if clash.size:
            raise NotSupportedError(
                f"body {body} shares {clash.size} node(s) with another body at a different temperature", code="temperature_jump",
                hint="give the temperature load to every body that is joined to this one: a node can only have one temperature",
                details={"body": body, "nodes": clash[:20].tolist()})
        nodes = np.unique(mesh.tets[mesh.body_tets([body])])
        change[nodes], used[nodes] = v[nodes], True
    return change


def assemble_loads(
    mesh: Mesh,
    study: StudySpec,
    materials: Mapping[int, Material],
    *,
    time: float | None = None,
    delta_t_nodal=None,
    load_field_change=None,
    surface_degree: int | None = None,
    body_degree: int | None = None,
    thermal_degree: int | None = None,
) -> np.ndarray:
    """Total structural load vector of a resolved study, in N.

    With ``time`` each load, ``TemperatureChange`` included, is scaled by its amplitude at that time;
    without it the full load is applied. ``delta_t_nodal`` is a nodal temperature change in K from the
    stress-free state (for thermal stress); it adds to the uniform ``TemperatureChange`` loads of the study.

    ``load_field_change`` is what ``temperature_change_field`` returned for this study at this time. A study with such a
    load is refused without it, because the stress is only right when the caller takes the same field off again
    in the stress recovery (``recovery.strain_stress_ip(..., delta_t_nodal=...)``).

    The degrees override the quadrature rules (``SURFACE_QUAD_DEGREE``, ``BODY_QUAD_DEGREE``,
    ``THERMAL_QUAD_DEGREE``). Change ``thermal_degree`` only together with the stiffness rule: when the two
    differ, a free expansion of a curved mesh is no longer stress-free.
    """
    f = np.zeros(mesh.n_dof)
    for k, load in enumerate(study.loads):
        if isinstance(load, TemperatureChange):
            continue  # gathered below: one thermal load for all of them
        if isinstance(load, TEMPERATURE_FIELD_LOADS):
            if load_field_change is None:
                raise NotSupportedError(f"load {k} ({load.kind}) is a temperature field, which this solve does not support",
                                        code="temperature_field_not_passed",
                                        hint="use CalculiX, or a uniform temperature_change load; code that calls assemble_loads "
                                             "passes temperature_change_field(...) as load_field_change")
            continue
        factor = amplitude_factor(study, getattr(load, "amplitude", None), time)
        if isinstance(load, ForceLoad):
            f += factor * force_vector(mesh, selector_ids(load.faces, f"load {k} (force)"), load.vector, degree=surface_degree)
        elif isinstance(load, MomentLoad):
            f += factor * moment_vector(mesh, selector_ids(load.faces, f"load {k} (moment)"), load.vector, degree=surface_degree)
        elif isinstance(load, PressureLoad):
            faces = selector_ids(load.faces, f"load {k} (pressure)")
            f += factor * pressure_vector(mesh, faces, load.magnitude, degree=surface_degree)
        elif isinstance(load, Gravity):
            f += factor * gravity_vector(mesh, materials, load.acceleration, degree=body_degree)
        else:
            raise NotSupportedError(f"load {k} of kind '{getattr(load, 'kind', type(load).__name__)}' is not supported")
    dt_tet = uniform_temperature_change(mesh, study, time=time)
    dt_nodal = None if delta_t_nodal is None else _nodal_field(mesh, delta_t_nodal, "delta_t_nodal")
    if load_field_change is not None:
        extra = _nodal_field(mesh, load_field_change, "load_field_change")
        dt_nodal = extra if dt_nodal is None else dt_nodal + extra
    if dt_tet is not None or dt_nodal is not None:
        f += _thermal(mesh, materials, dt_nodal, dt_tet, thermal_degree)
    return f


def resultant(mesh: Mesh, vector: np.ndarray, about: Sequence[float] = (0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Total force (N) and moment (N m) about a point of a nodal force vector, (3n,) or (n, 3)."""
    f = np.asarray(vector, dtype=np.float64).reshape(-1, 3)
    if f.shape[0] != mesh.n_nodes:
        raise InputError(f"the force vector must have {mesh.n_dof} entries", code="bad_vector")
    arm = mesh.nodes - _vec3(about, "about")
    return f.sum(axis=0), np.cross(arm, f).sum(axis=0)
