"""CalculiX cards for supports, loads and thermal conditions (shared by the linear and nonlinear step writers).

Every function returns ``Cards``: text for the model-definition part of the deck (before the first
``*STEP``) and text for inside a step. The model is referred to only through ``fea.ccx.names``; node and
element numbers are mesh indices plus one. Keyword syntax follows the CalculiX 2.24 manual:

* Supports: ``*BOUNDARY`` on the face node set ``NF<id>``. A frictionless face whose normal is a global
  axis gets ``*BOUNDARY`` on that component. Any other normal gets one homogeneous ``*EQUATION``
  ``n . u = 0`` per node (model definition). ``*TRANSFORM`` is not used: the manual says the last
  transformation of a node wins, which breaks nodes on the edge between two oblique faces, whereas
  per-node equations combine any number of normals and stay clear of SPC'd components.
* Pressure: ``*DSLOAD`` on the surface ``SF<id>`` with label ``P``; positive pushes into the body
  (manual 7.44/7.45; checked by test). A total force: consistent nodal forces by quadrature on the
  TRI6 faces, written as ``*CLOAD``. A moment: the nodal forces of ``fea.fem.loads.moment_vector``, also as
  ``*CLOAD``. Gravity: ``*DLOAD`` ``GRAV`` on ``EALL``.
* An edge support: ``*BOUNDARY`` node by node, on the nodes ``fea.fem.constraints.support_edge_nodes`` finds.
* Temperature change: ``*INITIAL CONDITIONS, TYPE=TEMPERATURE`` (the stress-free state) plus
  ``*TEMPERATURE`` in the step. An amplitude on ``*TEMPERATURE`` multiplies the temperature itself, not
  its change from the stress-free state (measured on 2.24), so a temperature change that follows a
  history gets its own derived table (``temperature_history_cards``). Temperature fields, and changes that add up on
  one body, are written as one value per node (``temperature_field_cards``).
* Start velocity: ``*INITIAL CONDITIONS, TYPE=VELOCITY`` per node (``initial_velocity_cards``).
* Thermal: fixed temperature is ``*BOUNDARY`` on dof 11; flux and heat flow are ``*DFLUX`` label ``S``
  on the surface (positive enters the body); convection ``*FILM`` and radiation ``*RADIATE`` are listed
  per element face (``Fk`` / ``Rk``), because CalculiX 2.24 rejects their surface-name form; radiation
  also needs ``*PHYSICAL CONSTANTS``; internal heat is ``*DFLUX`` label ``BF`` on ``EB<id>``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from fea.ccx import names
from fea.core.errors import InputError, MeshError, NotSupportedError
from fea.core.geometry import FacesById
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import (
    TEMPERATURE_FIELD_LOADS,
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
    LinearTemperature,
    MomentLoad,
    PressureLoad,
    Radiation,
    StudySpec,
    TemperatureChange,
)
from fea.fem.constraints import support_edge_nodes
from fea.fem.elemgeom import tet_geometry, tri_geometry
from fea.fem.loads import initial_velocity_field, moment_vector, temperature_change_field
from fea.fem.shape import TRI6_NODES, tet_rule_degree, tri_rule_degree

log = logging.getLogger(__name__)

#: (time, factor) pairs on one data line of an ``*AMPLITUDE`` table. The manual allows four, but a line may
#: hold 132 characters and four pairs of 20-character numbers need 174; three always fit.
AMPLITUDE_PAIRS_PER_LINE = 3
#: CalculiX reads a number from at most 20 characters of a field; longer text is cut silently.
MAX_FIELD_CHARS = 20
#: A frictionless normal counts as a global axis when its other components are below this (radians).
AXIS_ALIGNED_TOL = 1e-6
#: Rows of a node's constraint system smaller than this after elimination are dropped as dependent.
RANK_TOL = 1e-6
#: Equation coefficients below this are written as absent.
COEF_ZERO_TOL = 1e-12
#: Nodal forces below this fraction of the largest nodal force of the same load are not written.
CLOAD_DROP_REL = 1e-13
#: Triangle rule degree for areas and surface forces (16 points), the same as ``fea.fem.loads``.
SURFACE_QUAD_DEGREE = 8
#: Tetrahedron rule degree for volumes: the TET10 Jacobian determinant is cubic, so 3 is exact.
VOLUME_QUAD_DEGREE = 3
#: Stefan-Boltzmann constant in W m^-2 K^-4 (CODATA 2018, exact). Temperatures are in kelvin.
STEFAN_BOLTZMANN = 5.670374419e-8
#: Elements mapped at a time, to bound memory.
CHUNK = 100_000


@dataclass(frozen=True)
class Cards:
    """Deck text: ``model`` goes before the first ``*STEP``, ``step`` inside a step."""

    model: str = ""
    step: str = ""

    def __add__(self, other: Cards) -> Cards:
        return Cards(self.model + other.model, self.step + other.step)

    @staticmethod
    def join(items: Iterable[Cards]) -> Cards:
        """Concatenate several ``Cards`` in order."""
        out = Cards()
        for item in items:
            out = out + item
        return out


# ---------------------------------------------------------------------------------- text helpers
def fmt(value: float) -> str:
    """A number as CalculiX text: shortest round-trip form, cut to at most 20 characters."""
    x = float(value)
    if not math.isfinite(x):
        raise InputError(f"cannot write the non-finite number {x} into a CalculiX deck", code="bad_value")
    text = repr(x)
    digits = 16
    while len(text) > MAX_FIELD_CHARS:
        text = f"{x:.{digits}g}"
        digits -= 1
    return text


def _keyword(name: str, amplitude: str | None = None) -> str:
    return f"{name}, AMPLITUDE={amplitude}\n" if amplitude else f"{name}\n"


def element_face_lines(mesh: Mesh, faces: Sequence[int], label: str, values: str) -> str:
    """One data line per element face of CAD faces: ``element, <label><face number>, values``.

    Used for ``*FILM`` and ``*RADIATE``: CalculiX 2.24 rejects their surface-name form (label without
    face number) that the manual describes, so the faces are listed one by one.
    """
    idx = mesh.face_tris(list(faces))
    elems, local = (mesh.tri_tet[idx] + 1).tolist(), (mesh.tri_local[idx] + 1).tolist()
    return "".join(f"{e}, {label}{k}, {values}\n" for e, k in zip(elems, local, strict=True))


# ------------------------------------------------------------------------------- selector helpers
def face_ids(selector) -> list[int]:
    """Face ids of a resolved (``by: "id"``) face selector."""
    if getattr(selector, "by", None) != "id":
        raise InputError(
            f"a face selector is unresolved ('{getattr(selector, 'by', '?')}')",
            code="unresolved_selector",
            hint="run fea.core.study.resolve_study before writing CalculiX cards",
        )
    ids = sorted({int(i) for i in selector.ids})
    if not ids:
        raise InputError("a face selector selects no faces", code="no_faces")
    return ids


def body_ids(selector, mesh: Mesh) -> list[int]:
    """Body ids of a resolved body selector (``all`` means every body in the mesh)."""
    by = getattr(selector, "by", None)
    if by == "all":
        return [int(b) for b in mesh.body_ids()]
    if by != "id":
        raise InputError(
            f"a body selector is unresolved ('{by}')", code="unresolved_selector",
            hint="run fea.core.study.resolve_study before writing CalculiX cards",
        )
    ids = sorted({int(i) for i in selector.ids})
    missing = sorted(set(ids) - {int(b) for b in mesh.body_ids()})
    if missing:
        raise MeshError(f"the mesh has no elements in body(ies) {missing}", code="unknown_body")
    if not ids:
        raise InputError("a body selector selects no bodies", code="no_bodies")
    return ids


def _all_bodies(ids: Sequence[int], mesh: Mesh) -> bool:
    return set(ids) == {int(b) for b in mesh.body_ids()}


# ------------------------------------------------------------------------------- mesh integrals
def face_area(mesh: Mesh, faces: Sequence[int]) -> float:
    """Area in m^2 of CAD faces, by quadrature on the (possibly curved) TRI6 triangles."""
    points, weights = tri_rule_degree(SURFACE_QUAD_DEGREE)
    idx = mesh.face_tris(list(faces))
    total = 0.0
    for start in range(0, len(idx), CHUNK):
        _, wdA, _, _ = tri_geometry(mesh.nodes, mesh.tris[idx[start : start + CHUNK]], points, weights)
        total += float(wdA.sum())
    return total


def body_volume(mesh: Mesh, bodies: Sequence[int]) -> float:
    """Volume in m^3 of bodies, by quadrature on the (possibly curved) TET10 elements."""
    points, weights = tet_rule_degree(VOLUME_QUAD_DEGREE)
    idx = mesh.body_tets(list(bodies))
    total = 0.0
    for start in range(0, len(idx), CHUNK):
        _, wdet, _ = tet_geometry(mesh.nodes, mesh.tets[idx[start : start + CHUNK]], points, weights)
        total += float(wdet.sum())
    return total


def nodal_forces(mesh: Mesh, faces: Sequence[int], total_force: Sequence[float]) -> np.ndarray:
    """Consistent nodal forces (n_nodes, 3) of a total force spread as a uniform traction over faces."""
    force = np.asarray(total_force, dtype=np.float64)
    points, weights = tri_rule_degree(SURFACE_QUAD_DEGREE)
    idx = mesh.face_tris(list(faces))
    share = np.zeros(mesh.n_nodes)
    for start in range(0, len(idx), CHUNK):
        tris = mesh.tris[idx[start : start + CHUNK]]
        N, wdA, _, _ = tri_geometry(mesh.nodes, tris, points, weights)
        share += np.bincount(tris.ravel(), weights=(wdA @ N).ravel(), minlength=mesh.n_nodes)
    area = float(share.sum())
    if not area > 0.0:
        raise MeshError(f"face(s) {list(faces)} have no area", code="zero_area")
    return np.outer(share / area, force)


def face_node_normals(mesh: Mesh, face: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes of one CAD face and their unit outward normals, averaged over the face's triangles."""
    tris = mesh.tris[mesh.face_tris([face])]
    _, _, normal, _ = tri_geometry(mesh.nodes, tris, TRI6_NODES, np.ones(len(TRI6_NODES)))
    acc = np.zeros((mesh.n_nodes, 3))
    for i in range(3):
        acc[:, i] = np.bincount(tris.ravel(), weights=normal[:, :, i].ravel(), minlength=mesh.n_nodes)
    nodes = np.unique(tris)
    n = acc[nodes]
    return nodes, n / np.linalg.norm(n, axis=1)[:, None]


# ------------------------------------------------------------------------------------- supports
def _axis_of(normals: np.ndarray) -> int | None:
    """The global axis all normals lie along, or None."""
    k = int(np.argmax(np.abs(normals).sum(axis=0)))
    off = np.delete(normals, k, axis=1)
    return k if np.abs(off).max() <= AXIS_ALIGNED_TOL else None


def _reduce(rows: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Reduced row echelon form of a few constraint rows: ``(pivot, row)`` with ``row[pivot] == 1``.

    Each pivot column is zero in every other row, so each pivot can be an equation's dependent term. The choice of the
    pivots is used by ``fea.ccx._reactions.support_map`` too: CalculiX leaves those components out of a ``*TIE``.
    """
    out: list[tuple[int, np.ndarray]] = []
    for r in rows:
        r = np.array(r, dtype=np.float64)
        for p, prow in out:
            r = r - r[p] * prow
        if np.abs(r).max() <= RANK_TOL:
            continue
        k = int(np.argmax(np.abs(r)))
        r = r / r[k]
        out = [(p, prow - prow[k] * r) for p, prow in out]
        out.append((k, r))
    return out


def support_cards(supports: Sequence, mesh: Mesh, *, amplitudes: bool = False, homogeneous: bool = False) -> Cards:
    """Cards for all supports of a study together (oblique frictionless faces need the whole picture).

    With ``amplitudes`` a ``Displacement`` that names an amplitude gets ``AMPLITUDE=`` on its card.
    With ``homogeneous`` prescribed displacements are written as zero (eigenvalue steps).
    Supports are written in order; where two prescribe the same node and direction, the later wins
    (the CalculiX rule).
    """
    step: list[str] = []
    prescribed = np.full((mesh.n_nodes, 3), np.nan)  # value per node and component; NaN = free
    oblique: dict[int, list[np.ndarray]] = {}
    for support in supports:
        if isinstance(support, Fixed):
            step.append("*BOUNDARY\n")
            for f in face_ids(support.faces):
                step.append(f"{names.face_node_set(f)}, 1, 3\n")
                prescribed[mesh.face_nodes([f])] = 0.0
        elif isinstance(support, Displacement):
            values = [(k, v) for k, v in enumerate((support.ux, support.uy, support.uz)) if v is not None]
            if not values:
                log.warning("a displacement support prescribes no component; it is ignored")
                continue
            if homogeneous:
                values = [(k, 0.0) for k, _ in values]
            step.append(_keyword("*BOUNDARY", support.amplitude if amplitudes and not homogeneous else None))
            for f in face_ids(support.faces):
                nodes = mesh.face_nodes([f])
                for k, v in values:
                    value = f", {fmt(v)}" if v != 0.0 else ""
                    step.append(f"{names.face_node_set(f)}, {k + 1}, {k + 1}{value}\n")
                    prescribed[nodes, k] = float(v)
        elif isinstance(support, EdgeDisplacement):
            nodes = support_edge_nodes(mesh, support, "an edge support")
            step.append(_keyword("*BOUNDARY", support.amplitude if amplitudes and not homogeneous else None))
            for k, v in enumerate((support.ux, support.uy, support.uz)):
                if v is None:
                    continue
                value = 0.0 if homogeneous else float(v)
                text = f", {fmt(value)}" if value != 0.0 else ""
                step += [f"{node + 1}, {k + 1}, {k + 1}{text}\n" for node in nodes.tolist()]
                prescribed[nodes, k] = value
        elif isinstance(support, Frictionless):
            for f in face_ids(support.faces):
                nodes, normals = face_node_normals(mesh, f)
                axis = _axis_of(normals)
                if axis is not None:
                    step.append(f"*BOUNDARY\n{names.face_node_set(f)}, {axis + 1}, {axis + 1}\n")
                    prescribed[nodes, axis] = 0.0
                else:
                    for node, n in zip(nodes.tolist(), normals, strict=True):
                        oblique.setdefault(node, []).append(n)
        else:
            raise NotSupportedError(f"support kind '{getattr(support, 'kind', type(support).__name__)}' has no CalculiX card",
                                    code="ccx_support_kind", hint="use another support, or the in-house backend")
    model, extra = _oblique_constraints(oblique, prescribed)
    if extra:
        step.append("*BOUNDARY\n" + "".join(extra))
    return Cards(model="".join(model), step="".join(step))


def _oblique_constraints(oblique: dict[int, list[np.ndarray]], prescribed: np.ndarray) -> tuple[list[str], list[str]]:
    """``*EQUATION`` text and per-node ``*BOUNDARY`` lines for zero normal displacement on oblique faces."""
    equations: list[str] = []
    spc: list[str] = []
    for node in sorted(oblique):
        rows = np.array(oblique[node])
        fixed = ~np.isnan(prescribed[node])
        clash = fixed & (prescribed[node] != 0.0) & (np.abs(rows).max(axis=0) > COEF_ZERO_TOL)
        if clash.any():
            raise NotSupportedError(
                f"node {node + 1} lies on an oblique frictionless face and has a nonzero prescribed "
                "displacement along a direction the face normal involves", code="ccx_oblique_displacement",
                hint="CalculiX equations are homogeneous; prescribe that displacement on faces that do not touch the oblique support",
            )
        rows[:, fixed] = 0.0
        for pivot, row in _reduce(rows):
            terms = [pivot] + [k for k in range(3) if k != pivot and abs(row[k]) > COEF_ZERO_TOL]
            if len(terms) == 1:
                spc.append(f"{node + 1}, {pivot + 1}, {pivot + 1}\n")
                continue
            coef = ", ".join(f"{node + 1}, {k + 1}, {fmt(row[k])}" for k in terms)
            equations.append(f"{len(terms)}\n{coef}\n")
    model = ["*EQUATION\n", *equations] if equations else []
    return model, spc


# ---------------------------------------------------------------------------------------- loads
def initial_temperature_cards(temperature: float) -> str:
    """Model-definition card setting every node's initial (stress-free) temperature in kelvin."""
    return f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\n{names.ALL_NODES}, {fmt(temperature)}\n"


def temperature_history_cards(name: str, history: Sequence[tuple[float, float]], *, reference_temperature: float,
                              delta: float, total_time: bool = False) -> str:
    """The ``*AMPLITUDE`` table ``name`` that makes a temperature change follow ``history``.

    ``history`` holds (time, factor) points; the change at a time is ``delta * factor``. CalculiX multiplies
    the temperature on ``*TEMPERATURE`` by the amplitude, not its change from the stress-free state: with
    the plain history, half of a 100 K change from 293.15 K gave the strain of 196.6 K (-1.16e-3) instead
    of +6.0e-4. The table written here is ``(T_ref + delta * factor) / (T_ref + delta)``, which makes the
    change follow the history. ``total_time`` puts the table on the time since the first step.
    """
    reference, change = float(reference_temperature), float(delta)
    final = reference + change
    if final == 0.0:
        raise InputError("a temperature change down to 0 K cannot follow an amplitude", code="bad_temperature",
                         hint="the amplitude scales the absolute temperature, which is zero here")
    points = [(float(t), float(f)) for t, f in history]
    if not points:
        raise InputError(f"the history of temperature amplitude '{name}' has no points", code="empty_amplitude")
    if any(b[0] <= a[0] for a, b in zip(points, points[1:], strict=False)):
        raise InputError(f"the times of temperature amplitude '{name}' must increase", code="amplitude_order")
    pairs = [f"{fmt(t)}, {fmt((reference + change * f) / final)}" for t, f in points]
    lines = [", ".join(pairs[i : i + AMPLITUDE_PAIRS_PER_LINE]) + "\n"
             for i in range(0, len(pairs), AMPLITUDE_PAIRS_PER_LINE)]
    clock = ", TIME=TOTAL TIME" if total_time else ""
    return f"*AMPLITUDE, NAME={name}{clock}\n" + "".join(lines)


def load_cards(load, mesh: Mesh, *, reference_temperature: float = 293.15, amplitude: str | None = None,
               history: Sequence[tuple[float, float]] | None = None, total_time: bool = False) -> Cards:
    """Cards for one structural load. ``reference_temperature`` is the stress-free temperature in K.

    ``amplitude`` is a deck amplitude name put on the card. A temperature change that follows an amplitude
    needs ``history`` as well, the (time, factor) points its change follows: the cards then hold a derived
    table of that name (``temperature_history_cards``), which must be a name of its own for every
    temperature change. An amplitude without ``history`` is refused for a temperature change
    (``temperature_history_missing``): CalculiX would multiply the temperature itself by the table, not its
    change. Other loads ignore ``history``.
    """
    if isinstance(load, PressureLoad):
        lines = [f"{names.face_surface(f)}, P, {fmt(load.magnitude)}\n" for f in face_ids(load.faces)]
        return Cards(step=_keyword("*DSLOAD", amplitude) + "".join(lines))
    if isinstance(load, ForceLoad | MomentLoad):
        if isinstance(load, MomentLoad):
            forces = moment_vector(mesh, face_ids(load.faces), load.vector, degree=SURFACE_QUAD_DEGREE).reshape(-1, 3)
        else:
            forces = nodal_forces(mesh, face_ids(load.faces), load.vector)
        cutoff = CLOAD_DROP_REL * float(np.abs(forces).max()) if forces.size else 0.0
        lines = [
            f"{node + 1}, {k + 1}, {fmt(forces[node, k])}\n"
            for node, k in zip(*np.nonzero(np.abs(forces) > cutoff), strict=True)
        ]
        if not lines:
            return Cards()
        return Cards(step=_keyword("*CLOAD", amplitude) + "".join(lines))
    if isinstance(load, Gravity):
        g = np.asarray(load.acceleration, dtype=np.float64)
        size = float(np.linalg.norm(g))
        if size == 0.0:
            return Cards()
        d = g / size
        line = f"{names.ALL_ELEMENTS}, GRAV, {fmt(size)}, {fmt(d[0])}, {fmt(d[1])}, {fmt(d[2])}\n"
        return Cards(step=_keyword("*DLOAD", amplitude) + line)
    if isinstance(load, TemperatureChange):
        bodies = body_ids(load.bodies, mesh)
        value = fmt(reference_temperature + float(load.delta))
        if _all_bodies(bodies, mesh):
            data = f"{names.ALL_NODES}, {value}\n"
        else:
            nodes = np.unique(mesh.tets[mesh.body_tets(bodies)])
            data = "".join(f"{n + 1}, {value}\n" for n in nodes.tolist())
        model = initial_temperature_cards(reference_temperature)
        if amplitude and history is None:
            raise InputError(
                f"the temperature change was given the amplitude '{amplitude}' without its history",
                code="temperature_history_missing",
                hint="pass history=[(time, factor), ...] too: CalculiX scales the temperature itself by an "
                     "amplitude, so the change needs a table derived from its history",
            )
        if history is not None:
            if not amplitude:
                raise InputError("a temperature change with a history needs a deck amplitude name",
                                 code="amplitude_name_missing", hint="pass amplitude='<name of its own table>'")
            model += temperature_history_cards(amplitude, history, reference_temperature=reference_temperature,
                                               delta=load.delta, total_time=total_time)
        return Cards(model=model, step=_keyword("*TEMPERATURE", amplitude) + data)
    raise NotSupportedError(f"load kind '{getattr(load, 'kind', type(load).__name__)}' has no CalculiX card",
                            code="ccx_load_kind", hint="use another load, or the in-house backend")


def temperatures_as_field(study: StudySpec) -> bool:
    """True when the study's temperature loads must be written as one value per node (``temperature_field_cards``).

    That is so for a temperature field, and for two uniform changes on one body: a second ``*TEMPERATURE`` card replaces
    the first one at a node, while the loads of a study add up.
    """
    seen: set[int] = set()
    for load in study.loads:
        if isinstance(load, TEMPERATURE_FIELD_LOADS):
            return True
        if isinstance(load, TemperatureChange):
            ids = {0} if load.bodies.by == "all" else {int(i) for i in load.bodies.ids}
            if seen and (0 in ids or 0 in seen or ids & seen):
                return True
            seen |= ids
    return False


def temperature_field_cards(study: StudySpec, mesh: Mesh, *, stored: Mapping[str, np.ndarray] | None = None,
                            amplitude: str | None = None) -> Cards:
    """All temperature loads of the study as one temperature per node. ``stored``: see ``temperature_change_field``.

    Without ``amplitude`` the deck holds absolute temperatures. With one it counts them from the stress-free temperature
    (initial value 0, the change as value), because CalculiX multiplies the temperature itself by the table and one
    table cannot be right for nodes with different changes. The strain is the same: with a constant expansion
    coefficient only the change from the initial temperature counts.
    """
    reference = float(study.reference_temperature)
    # a uniform change is a field with no gradient, so that everything is added up in one place
    loads = [LinearTemperature(bodies=x.bodies, temperature=reference + float(x.delta)) if isinstance(x, TemperatureChange) else x
             for x in study.loads if isinstance(x, (TemperatureChange, *TEMPERATURE_FIELD_LOADS))]
    change = temperature_change_field(mesh, study.model_copy(update={"loads": loads}), stored=stored)
    if change is None:
        return Cards()
    start = 0.0 if amplitude else reference
    lines = [f"{node + 1}, {fmt(start + value)}\n" for node, value in enumerate(change.tolist())]
    return Cards(model=initial_temperature_cards(start), step=_keyword("*TEMPERATURE", amplitude) + "".join(lines))


def initial_velocity_cards(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material]) -> Cards:
    """The study's start velocities, node by node; a direction that a support holds at a node starts at rest."""
    velocity = initial_velocity_field(mesh, study, materials)
    if velocity is None:
        return Cards()
    from fea.ccx._reactions import support_map

    free = velocity != 0.0
    if study.supports:
        held = support_map(mesh, study.supports)
        free[held.nodes] &= ~held.mask[held.nodes]
    lines = [f"{node + 1}, {k + 1}, {fmt(velocity[node, k])}\n" for node, k in zip(*np.nonzero(free), strict=True)]
    return Cards(model="*INITIAL CONDITIONS, TYPE=VELOCITY\n" + "".join(lines)) if lines else Cards()


# ----------------------------------------------------------------------------- thermal conditions
def physical_constants_cards() -> str:
    """Model-definition card radiation needs: absolute zero 0 K and the Stefan-Boltzmann constant."""
    return f"*PHYSICAL CONSTANTS, ABSOLUTE ZERO=0., STEFAN BOLTZMANN={fmt(STEFAN_BOLTZMANN)}\n"


def one_film_per_face(conditions: Sequence) -> list:
    """The heat conditions with several films, or several radiation conditions, on one face put into one each.

    CalculiX keeps only the last ``*FILM`` and the last ``*RADIATE`` of an element face (measured on 2.24); heat fluxes,
    and a film beside a radiation condition, do add up. The one that replaces them is exact at every temperature:
    ``sum h_i (T - T_i) = H (T - sum h_i T_i / H)`` with ``H = sum h_i``, and the same with the fourth powers and the
    emissivities. The sum of emissivities may pass 1. A list without such a face comes back as it is.
    """
    given: dict[tuple[type, int], list] = {}
    for c in conditions:
        if isinstance(c, Convection | Radiation):
            for face in face_ids(c.faces):
                given.setdefault((type(c), face), []).append(c)
    several = {key: found for key, found in given.items() if len(found) > 1}
    if not several:
        return list(conditions)
    out = []
    for c in conditions:
        if not isinstance(c, Convection | Radiation):
            out.append(c)
        elif left := [f for f in face_ids(c.faces) if (type(c), f) not in several]:
            out.append(c.model_copy(update={"faces": FacesById(ids=left)}))
    for (kind, face), found in several.items():
        power = 1 if kind is Convection else 4
        weights = [float(c.coefficient if kind is Convection else c.effective_emissivity) for c in found]
        total = math.fsum(weights)
        around = [float(c.ambient_temperature) for c in found]
        mean = around[0] if total == 0.0 else (math.fsum(w * t**power for w, t in zip(weights, around, strict=True)) / total) ** (1.0 / power)
        name, more = ("coefficient", {"kind": "convection"}) if kind is Convection else ("emissivity", {"kind": "radiation", "view_factor": 1.0})
        # model_construct: the contract's limit of 1 is for one surface, not for a sum
        out.append(kind.model_construct(faces=FacesById(ids=[face]), ambient_temperature=mean, **{name: total}, **more))
    log.info("%d face(s) with several films or radiation conditions: written as one each", len(several))
    return out


def thermal_cards(condition, mesh: Mesh, *, amplitude: str | None = None,
                  amplitudes: Mapping[str, str] | None = None) -> Cards:
    """Cards for one thermal condition (temperatures in K, fluxes in W/m^2, powers in W).

    ``amplitude`` is a deck amplitude name put on the card as it is. ``amplitudes`` maps the study's
    amplitude names to deck names: with it, a heat flow, heat flux or internal heat that names an amplitude
    gets that history (transient steps). Without either, the condition's own amplitude is not written: a
    steady step applies the full value.
    """
    own = getattr(condition, "amplitude", None)
    if amplitude is None and amplitudes is not None and own:
        if own not in amplitudes:
            raise InputError(f"amplitude '{own}' is not defined in the study", code="unknown_amplitude",
                             hint=f"defined: {', '.join(amplitudes) or 'none'}")
        amplitude = amplitudes[own]
    if isinstance(condition, FixedTemperature):
        lines = [f"{names.face_node_set(f)}, 11, 11, {fmt(condition.temperature)}\n" for f in face_ids(condition.faces)]
        return Cards(step=_keyword("*BOUNDARY", amplitude) + "".join(lines))
    if isinstance(condition, HeatFluxLoad | HeatFlow):
        faces = face_ids(condition.faces)
        if isinstance(condition, HeatFlow):
            area = face_area(mesh, faces)
            if not area > 0.0:
                raise MeshError(f"face(s) {faces} have no area", code="zero_area")
            flux = float(condition.power) / area
        else:
            flux = float(condition.flux)
        lines = [f"{names.face_surface(f)}, S, {fmt(flux)}\n" for f in faces]
        return Cards(step=_keyword("*DFLUX", amplitude) + "".join(lines))
    if isinstance(condition, Convection):
        values = f"{fmt(condition.ambient_temperature)}, {fmt(condition.coefficient)}"
        return Cards(step=_keyword("*FILM", amplitude) + element_face_lines(mesh, face_ids(condition.faces), "F", values))
    if isinstance(condition, Radiation):
        values = f"{fmt(condition.ambient_temperature)}, {fmt(condition.effective_emissivity)}"
        lines = element_face_lines(mesh, face_ids(condition.faces), "R", values)
        return Cards(model=physical_constants_cards(), step=_keyword("*RADIATE", amplitude) + lines)
    if isinstance(condition, InternalHeat):
        bodies = body_ids(condition.bodies, mesh)
        volume = body_volume(mesh, bodies)
        if not volume > 0.0:
            raise MeshError(f"body(ies) {bodies} have no volume", code="zero_volume")
        q = fmt(float(condition.power) / volume)
        lines = [f"{names.body_element_set(b)}, BF, {q}\n" for b in bodies]
        return Cards(step=_keyword("*DFLUX", amplitude) + "".join(lines))
    raise NotSupportedError(f"thermal condition '{getattr(condition, 'kind', type(condition).__name__)}' has no CalculiX card",
                            code="ccx_thermal_kind", hint="use another thermal condition, or the in-house backend")
