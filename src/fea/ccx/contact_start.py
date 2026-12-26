"""Where a body that only a contact can hold starts in a static CalculiX run.

A body whose supports leave it free to move onto the other side of a contact is loose while no contact point is closed: a ball that
touches a flat in one point (the integration points beside it are open), or a part with a gap in front of it. The load then
meets no stiffness in the first iteration. Measured on CalculiX 2.24 with the ball of the case ``hertz_sphere_flat``:

* iteration 1 finds no contact element and moves the ball 2e6 m;
* CalculiX accepts an increment once the last correction is below 1 % of the largest change of displacement in it. That change is now
  2e6 m, so the test says nothing. The elements are linear, so the residual force is zero after every solution and says nothing
  either. What is left is the number of contact elements, which may still change by 0.1 %;
* the run stores states in which nearly 60,000 contact elements are left where about 600 belong, most of them in tension: the ball
  has moved 0.94 mm where 0.006 mm is right, and the largest pressure is 107 GPa where Hertz gives 0.80 GPa.

The cure is a start position: ``start_cards`` gives the loose body, as ``*INITIAL CONDITIONS, TYPE=DISPLACEMENT``, the small rigid
motion along its load that brings the first points into touch, so contact elements exist in iteration 1. A rigid motion strains
nothing and a static equilibrium does not depend on where the iteration starts. One trace is left: CalculiX takes the overlap it
finds at the start of a step for an interference and works it off in proportion to the step, so at the load factor ``x`` the
faces are taken to stand ``(1 - x)`` times the overlap farther apart than they do. The motion is therefore kept to what closes the nearest point: 4e-8 m on that
ball, against an approach of 6e-6 m in the first increment. At the end of the step nothing of it is left. CalculiX treats the
overlap of points that close later in the step alike, with or without a start position: on that ball the peak stress between the ends of
the step is up to 4 % below that of the in-house contact, and equal to it at the end.

Nothing is written, and the deck stays what it was, when the supports and the points closed at the start hold every body against
its load, for contact that is not face-to-face penalty contact (node-to-face contact has springs across a small gap), where the study lets
CalculiX close the gap itself (``ccx_contact_adjust``), and in dynamics, where a displacement at time zero would be part of the event. Only translations are looked at: a body that has to turn
about a hinge before it touches is left where it is, and ``contact_tension`` (``fea.ccx.solve``) is what speaks then.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from fea.ccx import _reactions as rx
from fea.ccx.contact import ContactOptions, ContactPlan, contact_options, plan_contacts
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import StudySpec, StudyType
from fea.fem.shape import tri6_shape, tri_rule_degree

#: Study types whose answer does not depend on where the iteration starts.
STATIC_EVENTS = frozenset({StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC})
#: Points looked at on each facet of the dependent side: a rule of this degree (6 points).
SAMPLE_DEGREE = 4
#: Facets of the other side looked at for each point, the nearest ones by their centres.
NEAR_FACETS = 24
#: Overlap, and gap that still counts as closed, as a share of the size of the model (the round-off of the coordinates is 1e-16 of it).
TOUCH = 1e-9
#: Directions held by less than this share of the best held one are free.
FREE_TOL = 1e-8
#: A load along the free directions below this share of all loads pushes nothing, and a point that comes nearer by less than this share
#: of the motion is not being closed by it.
PUSH_TOL, APPROACH_TOL = 1e-6, 1e-2
INITIAL_CARD = "*INITIAL CONDITIONS, TYPE=DISPLACEMENT"
#: Rounds of "move along the load until the next point closes".
MAX_ROUNDS = 30


@dataclass(frozen=True, eq=False)
class StartMotion:
    """The rigid motion one loose part starts with."""

    nodes: np.ndarray  # sorted nodes of the part
    vector: np.ndarray  # (3,) m


def _parts(mesh: Mesh, study: StudySpec, plans: list[ContactPlan]) -> tuple[np.ndarray, int]:
    """Number of the part each node belongs to (elements joined by shared nodes and by bonded contacts), and how many there are."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    first = np.repeat(mesh.tets[:, :1], mesh.tets.shape[1] - 1, axis=1).ravel()
    links = [np.stack([first, mesh.tets[:, 1:].ravel()])]
    for plan in plans:
        if plan.kind == "bonded":
            contact = study.contacts[plan.index]
            nodes = mesh.face_nodes([*contact.faces_a.ids, *contact.faces_b.ids])
            links.append(np.stack([np.full(nodes.size, nodes[0]), nodes]))
    row, column = np.concatenate(links, axis=1)
    part = connected_components(coo_matrix((np.ones(row.size), (row, column)), shape=(mesh.n_nodes, mesh.n_nodes)), directed=False)[1]
    used, first = np.unique(part[mesh.tets[:, 0]]), np.full(mesh.n_nodes, -1, dtype=np.int64)
    first[used] = np.arange(used.size)  # a node of no element is a part of its own there: it has no number here
    return first[part], int(used.size)


def _free(held: np.ndarray) -> np.ndarray:
    """Orthogonal projector onto the motions that ``held``, a sum of ``row^T row`` over what holds the parts, leaves free."""
    w, v = np.linalg.eigh(held)
    loose = v[:, w <= FREE_TOL * max(float(w[-1]), 1.0)]
    return loose @ loose.T


@dataclass(eq=False)
class _Joint:
    """One contact pair: sample points of the dependent side and the facets of the other side near them."""

    points: np.ndarray  # (n, 3) m
    normals: np.ndarray  # (n, 3) outward normals of the facets the points lie on
    facets: np.ndarray  # (m, 6, 3) m
    facing: np.ndarray  # (m, 3) outward normals of the facets of the other side
    dependent: int  # part
    other: int  # part
    sticks: bool  # friction: a closed point holds in the plane too

    def gaps(self, move: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Gap (m, negative: overlap) and normal of the other side for the points straight across from it, after ``move`` of the
        dependent part against the other one."""
        from scipy.spatial import cKDTree

        x = self.points + move
        near = min(NEAR_FACETS, len(self.facets))
        f = cKDTree(self.facets.mean(axis=1)).query(x, k=near)[1].reshape(len(x), near)
        p = np.repeat(np.arange(len(x)), near)
        f = f.ravel()
        look = np.einsum("pi,pi->p", self.normals[p], self.facing[f]) < rx.TIE_FACING
        p, f = p[look], f[look]
        corners = self.facets[f]
        flat = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]], axis=2)
        at = np.einsum("nki,ni->nk", np.linalg.pinv(flat), x[p] - corners[:, 0])
        beside = np.minimum(at.min(axis=1, initial=1.0), 1.0 - at.sum(axis=1)) > -0.25
        p, f, corners, at = p[beside], f[beside], corners[beside], at[beside]
        at = rx._nearest_on_facet(x[p], corners, at, np.broadcast_to(np.eye(2), (p.size, 2, 2)))
        on = np.minimum(at.min(axis=1, initial=1.0), 1.0 - at.sum(axis=1)) >= -1e-9
        p, f = p[on], f[on]
        gap = np.einsum("ni,ni->n", x[p] - np.einsum("na,nai->ni", tri6_shape(at[on]), corners[on]), self.facing[f])
        # a point can lie across from two facets of a curved side: the nearer one counts
        order = np.lexsort((np.abs(gap), p))
        first = order[np.r_[True, p[order][1:] != p[order][:-1]]] if order.size else order
        return gap[first], self.facing[f[first]]


def _joint(mesh: Mesh, study: StudySpec, plan: ContactPlan, part: np.ndarray) -> _Joint:
    contact = study.contacts[plan.index]
    sides = {"a": list(contact.faces_a.ids), "b": list(contact.faces_b.ids)}
    own, across = mesh.face_tris(sides[plan.dependent]), mesh.face_tris(sides["b" if plan.dependent == "a" else "a"])
    shape = tri6_shape(tri_rule_degree(SAMPLE_DEGREE)[0])
    points = np.einsum("qa,nai->nqi", shape, mesh.nodes[mesh.tris[own]])
    return _Joint(points=points.reshape(-1, 3), normals=np.repeat(mesh.tri_areas_normals(own)[1], len(shape), axis=0),
                  facets=mesh.nodes[mesh.tris[across]], facing=mesh.tri_areas_normals(across)[1],
                  dependent=int(part[mesh.tris[own[0], 0]]), other=int(part[mesh.tris[across[0], 0]]), sticks=plan.friction > 0.0)


def _push(mesh: Mesh, study: StudySpec, materials: Mapping[int, Material], factor: Callable[[Any], float], part: np.ndarray,
          count: int) -> tuple[np.ndarray, float]:
    """Total load on each part (N, three numbers a part, one after the other) and the sum of the sizes of all loads."""
    push, size = np.zeros((count, 3)), 0.0
    for load, vector in rx.applied_force_parts(mesh, study, materials):
        scaled = float(factor(load)) * vector
        np.add.at(push, part[part >= 0], scaled[part >= 0])
        size += float(np.linalg.norm(scaled, axis=1).sum())
    return push.ravel(), size


def start_motions(study: StudySpec, mesh: Mesh, materials: Mapping[int, Material], factor: Callable[[Any], float],
                  options: ContactOptions | None = None) -> list[StartMotion]:
    """The rigid motions that bring the loose parts of a static study into touch; empty when nothing is loose or nothing would touch.

    ``factor`` gives the multiplier of a load in the first increment. A part moves along its load, in the directions that neither
    supports nor closed points hold, until the first point closes; then the same again with that point closed, so that a stack
    closes joint by joint.
    """
    opts = options or contact_options(study)
    if study.type not in STATIC_EVENTS or not study.contacts or opts.type != "surface_to_surface" or opts.adjust is not None:
        return []
    plans = plan_contacts(study, mesh, materials, opts)
    sliding = [plan for plan in plans if plan.method == "contact_pair"]
    if not sliding:
        return []
    part, count = _parts(mesh, study, plans)
    push, size = _push(mesh, study, materials, factor, part, count)
    supports = rx.support_map(mesh, study.supports)
    held = np.zeros((3 * count, 3 * count))
    for number in np.unique(part[supports.nodes]).tolist():
        at = slice(3 * number, 3 * number + 3)
        held[at, at] = supports.projector[part[supports.nodes] == number].mean(axis=0)
    if not size > 0.0 or np.abs(_free(held) @ push).max() <= PUSH_TOL * size:
        return []  # the supports alone carry the loads

    joints = [joint for joint in (_joint(mesh, study, plan, part) for plan in sliding) if joint.dependent != joint.other]
    touch = TOUCH * float(np.linalg.norm(np.ptp(mesh.nodes, axis=0)))
    move, closed_any = np.zeros((count, 3)), False
    for _ in range(MAX_ROUNDS):
        now, open_ = held.copy(), []
        for joint in joints:
            gap, normal = joint.gaps(move[joint.dependent] - move[joint.other])
            shut = gap <= 0.5 * touch
            if shut.any():
                hold = np.eye(3) if joint.sticks else np.einsum("ni,nj->ij", normal[shut], normal[shut]) / int(shut.sum())
                a, b = (slice(3 * k, 3 * k + 3) for k in (joint.dependent, joint.other))
                now[a, a] += hold
                now[b, b] += hold
                now[a, b] -= hold
                now[b, a] -= hold
            open_.append((joint, gap[~shut], normal[~shut]))
        way = _free(now) @ push
        if np.abs(way).max() <= PUSH_TOL * size:
            break
        way = (way / np.abs(way).max()).reshape(-1, 3)
        reach = np.inf
        for joint, gap, normal in open_:
            speed = -normal @ (way[joint.dependent] - way[joint.other])
            nearing = speed > APPROACH_TOL
            reach = min(reach, float(((gap[nearing] + touch) / speed[nearing]).min(initial=np.inf)))
        if not np.isfinite(reach):
            break  # nothing lies in the way of the load
        move, closed_any = move + reach * way, True
    if not closed_any:
        return []
    return [StartMotion(np.flatnonzero(part == number), move[number]) for number in np.flatnonzero(np.abs(move).max(axis=1) > 0.0).tolist()]


def start_cards(motions: list[StartMotion]) -> str:
    """The model cards of ``start_motions``: one node set a part and its displacement before the first iteration."""
    out: list[str] = []
    for number, motion in enumerate(motions, start=1):
        name = f"NSTART{number}"
        out.append("** a part only a contact holds starts in touch: rigid motion before the first iteration\n")
        out.append(f"*NSET, NSET={name}\n" + "".join(f"{node + 1}\n" for node in motion.nodes.tolist()))
        out.append(f"{INITIAL_CARD}\n"
                   + "".join(f"{name}, {axis + 1}, {value:.12g}\n" for axis, value in enumerate(motion.vector.tolist()) if value != 0.0))
    return "".join(out)


def started_with(lines: list[str]) -> list[tuple[float, float, float]]:
    """The rigid motions (m) ``start_cards`` wrote into the lines of a deck."""
    out: list[tuple[float, float, float]] = []
    for at, line in enumerate(lines):
        if line.strip() == INITIAL_CARD:
            vector = [0.0, 0.0, 0.0]
            for row in lines[at + 1:]:
                if row.startswith("*"):
                    break
                _, axis, value = row.split(",")
                vector[int(axis) - 1] = float(value)
            out.append((vector[0], vector[1], vector[2]))
    return out
