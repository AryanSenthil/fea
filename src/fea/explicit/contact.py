"""Penalty contact for the explicit engine: rigid planes, surface pairs and self-contact, with Coulomb friction.

Method (what explicit codes have done since Hallquist, Goudreau and Benson 1985): node-to-segment penalty
contact in two passes. Every node of one side is tested against the flat facets of the other side and the
other way round. A node that is behind a facet is pushed toward the closest point of that facet with a
force ``k * (closest point - node)``; the facet's three nodes receive the opposite force in the shares of
that point. The force is central, so linear and angular momentum are kept between the two sides.

The stiffness is tied to the nodal masses and to the element stable step (the "soft constraint" form),
``k = penalty * (2 / stable_dt)^2 / (1 / m_node + sum_a N_a / m_a)``, so each contact adds a known fraction
of the highest element frequency and the step limit follows from a row-sum bound that is evaluated on the
device every step and folded into the solver's own bound.

Friction is Coulomb with an elastic stick spring (stiffness ``friction_stiffness * k``) and a radial return
to the limit ``mu * normal force``; the history is one tangential force per node and surface.

That is the scheme "nodes". A uniform pressure loads only the mid nodes of a six-node triangle, and node by node contact pushes on
the corners too, so it fails the patch test: force, impulse and duration converge, the stress right at the contact does not. The
scheme "points" (``contact_point_kernels``) integrates a penalty pressure over the triangles at ``POINTS`` points each and spreads it
by the shape functions of both sides, with one stiffness per area for a whole pair or wall; it passes the patch test.

The interface to the solver is described in ``scratch/explicit_contact/INTERFACE.md``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from fea.core import gpu
from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.explicit import contact_kernels as CK
from fea.explicit.contact_surface import (
    FLAT_RATE,
    POINTS,
    contact_points,
    corner_areas,
    face_triangles,
    facets_of,
    neighbour_depth,
    node_sizes,
    part_labels,
    point_faces,
    rim_flags,
    ring_neighbours,
    tri6_shape,
)
from fea.explicit.extras import default_of

log = logging.getLogger(__name__)

# The defaults below that a study can set are written in ``fea.explicit.extras``, the table of the ``explicit_`` options.
#: Where contact is evaluated: "nodes" (each surface node against the flat facets of the other side) or "points"
#: (integration points of the six-node triangles against the curved triangles of the other side). "points" gives the stress at a
#: contact, which "nodes" does not, and keeps energy better. "nodes" is the default because it costs less, holds the border of a
#: contact closer to the surface (a Taylor bar's foot) and is more exact in friction near the friction angle. REPORT.md, section 12.
SCHEMES = ("nodes", "points")
DEFAULT_SCHEME = default_of("explicit_contact_scheme")

#: Contact frequency squared of one contact as a fraction of the highest element frequency squared.
#: 0.05 means: a node on a wall lowers the stable step by 2.4 %; see REPORT.md for what it costs and buys.
DEFAULT_PENALTY = default_of("explicit_contact_penalty")

#: Stiffness of the stick spring of friction as a multiple of the normal penalty stiffness.
DEFAULT_FRICTION_STIFFNESS = default_of("explicit_contact_friction_stiffness")

#: A node deeper behind a facet than this fraction of the height of the facet's tetrahedron gets no force
#: from it (it has passed through; it is counted as released). Walls have no such limit.
DEFAULT_MAX_PENETRATION = default_of("explicit_contact_max_penetration")

#: What to do when nodes start inside another surface or behind a wall: "refuse", "offset" or "allow".
DEFAULT_INITIAL_PENETRATION = default_of("explicit_contact_initial_penetration")

#: Start penetrations below this fraction of the local facet size count as touching, not penetrating.
DEFAULT_INITIAL_PENETRATION_TOLERANCE = default_of("explicit_contact_initial_penetration_tolerance")

#: Reach of the candidate lists as a fraction of the smallest contact facet height: a facet this far from a
#: node (beyond the cut-off depth) is on its list, and the lists are rebuilt when a node has moved half of it.
DEFAULT_SEARCH_MARGIN = default_of("explicit_contact_search_margin")

#: The boxes of the search tree are grown, once per chunk of steps, by this factor times the largest nodal speed
#: times the duration of the chunk (2 for two sides closing on each other, 2 for speeds that rise in the chunk).
DEFAULT_SEARCH_SPEED_FACTOR = default_of("explicit_contact_search_speed_factor")

#: Two sides closing at the largest nodal speed each: if that covers the smallest cut-off depth within one time
#: step, a node can pass through a surface unseen and the chunk is counted as missed.
FAST_SPEED_FACTOR = 2.0

#: Facets kept on the candidate list of each node. Nodes in or near contact have up to 9 on the meshes measured; nodes
#: further off, which cannot touch before the next search, up to 17. With 16 places those raised a false ``dropped``;
#: 32 places cost 1 % of a contact step and 12 bytes per place and node.
DEFAULT_MAX_CANDIDATES = default_of("explicit_contact_max_candidates")

#: The contact frequency squared the step allows for before anything touches, as a multiple of the penalty: 1 for a
#: node on a wall, this value for a two-pass surface pair. The true value is 1.9 to 2.0 between like meshes, 2.0 for
#: a node on its own two-pass partner, 0.6 to 1 for an edge or a corner on a face, and up to 5 when flat, wide
#: elements meet fine ones. From the first touch on the device takes the row-sum bound of what is in contact,
#: which was above the true value in all but a few of thousands of random cases (REPORT.md); this number only
#: keeps the step from falling, and the chunk from being repeated, at that moment.
PAIR_FREQUENCY_FACTOR = 3.0

#: The same for contact at points, as multiples of FLAT_RATE: one surface against a wall; two surfaces, with 5 % for points
#: of one side that fall unevenly on the triangles of the other.
POINT_WALL_FACTOR = 1.0
POINT_PAIR_FACTOR = 2.1

#: Contact at points: the most the values of the shape functions add up to in size, over the points (nodes of one triangle that
#: move against each other can move a point further than themselves).
POINT_SPREAD = 1.5

#: A closest point counts only if it lies within this cosine of the facet normal as seen from the node.
NORMAL_CONE = 0.5

#: A node whose closest point is on the rim of a surface is in contact only if it lies beside the rim by less than
#: this fraction of the facet size (the square root of twice the facet's area).
RIM_SLACK = 0.05

#: The contact frequency is counted in units of 1 / FREQUENCY_UNITS of the element frequency squared.
FREQUENCY_UNITS = 65536

#: Nodal forces are summed in units of (largest plausible contact force) / 2^FORCE_BITS.
FORCE_BITS = 54

#: The search tree is rebuilt, not only refitted, every this many chunks.
REBUILD_EVERY = 32

#: A node counts as inside a tetrahedron of another body at the start when its smallest barycentric coordinate is
#: above this (used only for nodes that no facet is near enough to test).
INSIDE_TOLERANCE = 1.0e-3

#: Start penetrations listed in the report and in the error.
REPORT_MAX_PENETRATIONS = 20

#: One surface against itself gives its force part by part while it spans no more parts than this (a row per pair of parts,
#: summed in every step: 1225 rows at 50 parts).
MAX_SPLIT_PARTS = 50


@dataclass(frozen=True)
class SurfacePair:
    """Two sets of CAD faces that may touch; ``faces_b=None`` means ``faces_a`` against itself."""

    faces_a: Sequence[int]
    faces_b: Sequence[int] | None = None
    friction: float = 0.0  # Coulomb coefficient
    penalty: float | None = None  # overrides ContactOptions.penalty
    two_pass: bool = True  # False: only the nodes of a are tested, against the facets of b
    #: One surface against itself only (general contact next to named pairs): the two face sets ``(faces_a, faces_b)`` of
    #: each pair beside it. The surface keeps every face, so it stays closed and any other part meets the faces of a pair as
    #: it meets any face. What it leaves to a pair: a node of this surface on a face of one side (contact at points: a point
    #: of a triangle of that face) is not tested here against the part of the mesh the other side lies on. The pair holds it
    #: there, and held twice it would be pushed twice. That goes for the whole of that part, not only for the pair's faces: a
    #: node on the rim of a pair's face is otherwise found behind the side faces of the part it rests on (measured: a steel
    #: block on a softer one of the same outline, 28 N of its 624 N weight went through the side faces).
    beside: Sequence[tuple[Sequence[int], Sequence[int]]] = ()


@dataclass(frozen=True)
class RigidWall:
    """A rigid infinite plane through ``point`` whose ``normal`` points to the side the bodies are on."""

    point: Sequence[float]
    normal: Sequence[float]
    velocity: Sequence[float] = (0.0, 0.0, 0.0)  # constant, m/s
    friction: float = 0.0
    penalty: float | None = None
    faces: Sequence[int] | None = None  # CAD faces whose nodes can touch the wall; None: every surface node
    name: str = ""


@dataclass(frozen=True)
class ContactOptions:
    """Settings of the contact module. See the module constants for what each default means."""

    penalty: float = DEFAULT_PENALTY
    friction_stiffness: float = DEFAULT_FRICTION_STIFFNESS
    max_penetration: float = DEFAULT_MAX_PENETRATION
    initial_penetration: str = DEFAULT_INITIAL_PENETRATION
    initial_penetration_tolerance: float = DEFAULT_INITIAL_PENETRATION_TOLERANCE
    search_margin: float = DEFAULT_SEARCH_MARGIN
    search_speed_factor: float = DEFAULT_SEARCH_SPEED_FACTOR
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    #: Contact frequency squared the step always allows for, as a fraction of the element frequency squared.
    #: None: the penalty for walls, PAIR_FREQUENCY_FACTOR times the penalty for surface pairs ("points": FLAT_RATE times
    #: POINT_WALL_FACTOR and POINT_PAIR_FACTOR).
    frequency_floor: float | None = None
    scheme: str = DEFAULT_SCHEME  # one of SCHEMES


@dataclass(eq=False)
class ContactReport:
    """What was set up and what was found at the start."""

    n_pairs: int = 0
    n_walls: int = 0
    n_facets: int = 0
    n_pair_nodes: int = 0  # node-against-surface tests per step (scheme "points": contact points)
    n_wall_nodes: int = 0  # node-against-wall tests per step (scheme "points": contact points)
    n_contact_nodes: int = 0
    penalty: list[float] = field(default_factory=list)  # per pair, then per wall
    #: N/m: smallest, median, largest stiffness of one contact (nodes: penalty * m * omega^2; points: stiffness per area * area)
    node_stiffness: tuple[float, float, float] = (0.0, 0.0, 0.0)
    stable_dt: float = 0.0  # s, the element bound the penalty is tied to
    frequency_floor: float = 0.0  # fraction of the element frequency squared the step always allows for
    step_factor_floor: float = 1.0  # what that floor does to the stable step
    search_margin: float = 0.0  # m
    initial_penetration: str = DEFAULT_INITIAL_PENETRATION
    initial_penetration_count: int = 0
    initial_penetration_max: float = 0.0  # m
    initial_penetrations: list[dict[str, Any]] = field(default_factory=list)  # worst first
    faceting_count: int = 0  # nodes that start inside a flat facet by no more than the sag of the curved face it stands for
    faceting_max: float = 0.0  # m, the deepest of those
    notes: list[str] = field(default_factory=list)
    scheme: str = DEFAULT_SCHEME
    #: The pairs of one surface against itself (general contact), each ``{"pair": index, "n_parts": parts of the mesh it lies on,
    #: "parts": the body ids of each of them, "why_not": "", "left_to_pairs": [...]}``. With ``parts`` its force is recorded
    #: part by part (``part_rows``); without, ``why_not`` says why it is not. ``left_to_pairs``: what the surface leaves to the
    #: pairs beside it (``SurfacePair.beside``), each ``{"beside": index into beside, "faces": CAD faces of this surface on one
    #: side of that pair, "bodies": the body ids of each part their nodes are not tested against here}``.
    self_surfaces: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """The report as plain JSON data."""
        return asdict(self)


def _resolve_device(device):
    """Warp and the device: one the solver already resolved, or what ``run_explicit`` accepts."""
    if hasattr(device, "is_cuda"):
        return gpu.warp(cpu_only=True), device
    on_cpu = isinstance(device, str) and device.strip().lower() == "cpu"
    if device is None and not gpu.gpu_allowed():
        on_cpu = True
    if on_cpu:
        wp = gpu.warp(cpu_only=True)
        return wp, wp.get_device("cpu")
    wp = gpu.warp()
    return wp, wp.get_device(f"cuda:{gpu.resolve_device(device)}")


def _check_options(options: ContactOptions) -> None:
    if not options.penalty > 0.0:
        raise InputError("the contact penalty must be positive")
    if not options.friction_stiffness > 0.0:
        raise InputError("friction_stiffness must be positive")
    if not options.max_penetration > 0.0:
        raise InputError("max_penetration must be positive")
    if options.initial_penetration not in ("refuse", "offset", "allow"):
        raise InputError(f"initial_penetration must be 'refuse', 'offset' or 'allow', got {options.initial_penetration!r}")
    if options.initial_penetration_tolerance < 0.0:
        raise InputError("initial_penetration_tolerance cannot be negative")
    if not (options.search_margin > 0.0 and options.search_speed_factor >= 0.0):
        raise InputError("search_margin must be positive and search_speed_factor cannot be negative")
    if options.max_candidates < 1:
        raise InputError("max_candidates must be at least 1")
    if options.frequency_floor is not None and options.frequency_floor < 0.0:
        raise InputError("frequency_floor cannot be negative")
    if options.scheme not in SCHEMES:
        raise InputError(f"scheme must be one of {', '.join(SCHEMES)}, got {options.scheme!r}")


def _vector(values, what: str) -> np.ndarray:
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise InputError(f"{what} must be three finite numbers")
    return a


#: The node of a six-node triangle that is nearest to each of its contact points (by the size of its shape function).
NEAREST_NODE = np.abs(tri6_shape(contact_points())).argmax(axis=1)


def _lists(keys: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each of ``keys``: the second entries of the ``rows`` (n, 2) that begin with it. Returns how many each key has, and
    all of them one key after the other."""
    rows = np.unique(np.asarray(rows, dtype=np.int64).reshape(-1, 2), axis=0)
    keys = np.asarray(keys, dtype=np.int64)
    start = np.searchsorted(rows[:, 0], keys, side="left")
    counts = np.searchsorted(rows[:, 0], keys, side="right") - start
    within = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    return counts.astype(np.int32), rows[np.repeat(start, counts) + within, 1]


def part_rows(report: Any) -> tuple[list[tuple[int, list[int], list[int]]], list[tuple[int, list[int]]]]:
    """What the rows of ``part_force`` and of ``within_force`` in a contact record stand for, from the report of that contact.

    The first list has (pair, body ids of the first part, body ids of the second) per row of ``part_force``, ``part_impulse``
    and ``part_active``: the force on the first part from the second, where both lie on the one surface of that pair. The
    second list has (pair, body ids) per entry of ``within_force``, ``within_impulse`` and ``within_active``: the contacts of
    one part with itself."""
    surfaces = report.get("self_surfaces", []) if isinstance(report, dict) else getattr(report, "self_surfaces", [])
    between, within = [], []
    for surface in surfaces:
        parts = surface.get("parts") or []
        between += [(int(surface["pair"]), list(parts[a]), list(parts[b])) for a in range(len(parts)) for b in range(a + 1, len(parts))]
        within += [(int(surface["pair"]), list(part)) for part in parts]
    return between, within


class ExplicitContact:
    """Device state of the contact of one explicit run. Build it with :func:`build_contact`."""

    def __init__(
        self, mesh: Mesh, materials: dict[int, Material], pairs: Sequence[SurfacePair], walls: Sequence[RigidWall],
        device, dtype: str, options: ContactOptions, mass, stable_dt, held, displacement, step_factor: float,
    ):
        if dtype not in ("float32", "float64"):
            raise InputError(f"dtype must be 'float32' or 'float64', got {dtype!r}")
        _check_options(options)
        if not step_factor > 0.0:
            raise InputError("step_factor must be positive")
        wp, self.dev = _resolve_device(device)
        self.wp, self.k, self.options = wp, CK.kernels(dtype), options
        self.dtype = dtype
        npf = np.float64 if dtype == "float64" else np.float32
        nn = mesh.n_nodes
        self._mesh_nodes = mesh.nodes
        self._tri_face = mesh.tri_face
        self._mesh = mesh  # let go of after the start check
        pairs, walls = list(pairs), list(walls)

        if mass is None:
            from fea.explicit.setup import lumped_mass

            mass = lumped_mass(mesh, materials)
        mass = np.asarray(mass, dtype=np.float64).reshape(-1)
        if mass.shape != (nn,) or not mass.min() > 0.0:
            raise InputError("mass must be one positive value per node")
        if stable_dt is None:
            from fea.explicit.setup import stable_time_step

            stable_dt = stable_time_step(mesh, materials)
        if not (stable_dt > 0.0 and math.isfinite(stable_dt)):
            raise InputError("stable_dt must be a positive time in seconds")
        self.stable_dt = float(stable_dt)
        omega2 = (2.0 / self.stable_dt) ** 2  # highest element frequency squared, 1/s^2
        held = np.zeros(nn, np.int32) if held is None else np.asarray(held, dtype=np.int32).reshape(-1)
        if held.shape != (nn,):
            raise InputError("held must be one bit mask per node")
        u0 = np.zeros((nn, 3)) if displacement is None else np.ascontiguousarray(np.asarray(displacement, dtype=np.float64).reshape(nn, 3))

        # ------------------------------------------------------------ surfaces, in mesh node numbers
        f_nodes, f_group, f_height, f_size, f_tri, f_flag, f_list, f_sag = [], [], [], [], [], [], [], []
        s_node, s_pair, s_target, s_sign = [], [], [], []
        excl_counts, excl_items = [], []
        skip_counts, skip_items = [], []  # per node (points: per triangle) the parts it is not tested against: ``SurfacePair.beside``
        left_said: dict[int, list[dict[str, Any]]] = {}
        node_part = part_labels(mesh)[1] if any(pair.faces_b is None for pair in pairs) else None
        pair_pen, pair_mu = [], []
        points = options.scheme == "points"
        seen, tested_by, m_flag, pair_two, rate_a, rate_b = [], [], [], [], [], []  # scheme "points": the triangles of each side
        n_seen = 0
        self_spans = []  # of each surface against itself: its pair, its first entry and how many it has
        for p, pair in enumerate(pairs):
            what = f"contact pair {p}"
            before = sum(len(part) for part in s_node)
            if pair.friction < 0.0 or not math.isfinite(pair.friction):
                raise InputError(f"{what}: the friction coefficient cannot be negative")
            pen = options.penalty if pair.penalty is None else float(pair.penalty)
            if not pen > 0.0:
                raise InputError(f"{what}: the penalty must be positive")
            pair_pen.append(pen)
            pair_mu.append(float(pair.friction))
            tri_a = face_triangles(mesh, pair.faces_a, f"{what}, side a")
            nodes_a = np.unique(mesh.tris[tri_a])
            sides = [(tri_a, nodes_a, 2 * p)]
            if pair.faces_b is not None:
                tri_b = face_triangles(mesh, pair.faces_b, f"{what}, side b")
                nodes_b = np.unique(mesh.tris[tri_b])
                common = np.intersect1d(nodes_a, nodes_b).size
                if common:
                    raise InputError(
                        f"{what}: the two sides share {common} nodes", code="contact_on_shared_nodes",
                        hint="faces that share nodes are joined, not in contact; for one surface against itself leave faces_b out",
                    )
                sides.append((tri_b, nodes_b, 2 * p + 1))
            pair_two.append(int(pair.faces_b is None or pair.two_pass))
            if pair.beside and pair.faces_b is not None:
                raise InputError(f"{what}: beside is for one surface against itself (faces_b left out)")
            left = self._left_to_pairs(mesh, pair, tri_a, node_part, what) if pair.beside else None
            if left is not None:
                left_said[p] = left.said
            for side, (tri, nodes, group) in enumerate(sides):
                is_self = pair.faces_b is None
                if points:
                    faces = point_faces(mesh, tri, mass)
                    (rate_b if side else rate_a).append(float(faces.rate.max()))
                    if is_self:
                        rate_b.append(rate_a[-1])
                    own = -1
                    if is_self or side == 1 or pair.two_pass:
                        seen.append(faces)
                        m_flag.append(rim_flags(faces.nodes[:, :3]))
                        own, n_seen = n_seen, n_seen + len(tri)
                    if is_self or side == 0 or pair.two_pass:
                        tested_by.append((faces, p, group if is_self else 2 * p + 1 - side, 1 if side == 0 else -1, own if is_self else -1))
                        s_node.append(np.repeat(faces.nodes, POINTS, axis=0)[np.arange(len(tri) * POINTS), np.tile(NEAREST_NODE, len(tri))])
                        s_pair.append(np.full(len(tri) * POINTS, p, np.int32))
                        s_target.append(np.full(len(tri) * POINTS, tested_by[-1][2], np.int32))
                        s_sign.append(np.full(len(tri) * POINTS, tested_by[-1][3], np.int32))
                        counts, items = _lists(tri, left.tri_rows) if left is not None else (np.zeros(len(tri), np.int32), np.zeros(0, np.int64))
                        skip_counts.append(counts)
                        skip_items.append(items)
                tested = is_self or side == 1 or pair.two_pass  # are the facets of this side tested by any node?
                if tested:
                    facets = facets_of(mesh, tri)
                    f_nodes.append(facets.nodes)
                    f_group.append(np.full(len(facets.nodes), group, np.int32))
                    f_height.append(facets.height)
                    f_size.append(facets.size)
                    f_tri.append(facets.tri)
                    f_flag.append(rim_flags(facets.nodes))
                    f_sag.append(facets.sag)
                    f_list.append(neighbour_depth(facets.nodes, options.max_penetration * facets.height, nn))
                if not points and (is_self or side == 0 or pair.two_pass):
                    s_node.append(nodes)
                    counts, items = _lists(nodes, left.node_rows) if left is not None else (np.zeros(len(nodes), np.int32), np.zeros(0, np.int64))
                    skip_counts.append(counts)
                    skip_items.append(items)
                    s_pair.append(np.full(len(nodes), p, np.int32))
                    s_target.append(np.full(len(nodes), group if is_self else 2 * p + 1 - side, np.int32))
                    s_sign.append(np.full(len(nodes), 1 if side == 0 else -1, np.int32))
                    if is_self:
                        offsets, items = ring_neighbours(facets.nodes, nodes)
                        excl_counts.append(np.diff(offsets))
                        excl_items.append(items)
                    else:
                        excl_counts.append(np.zeros(len(nodes), np.int32))
            if pair.faces_b is None:
                self_spans.append((p, before, sum(len(part) for part in s_node) - before))

        def cat(parts, dtype, width=None):
            if parts:
                return np.concatenate(parts).astype(dtype)
            return np.zeros((0,) if width is None else (0, width), dtype)

        f_nodes, f_group = cat(f_nodes, np.int64, 3), cat(f_group, np.int32)
        f_height, f_size, self._f_tri = cat(f_height, np.float64), cat(f_size, np.float64), cat(f_tri, np.int32)
        f_flag, f_list, self._f_sag = cat(f_flag, np.int32), cat(f_list, np.float64), cat(f_sag, np.float64)
        s_node, s_pair = cat(s_node, np.int64), cat(s_pair, np.int32)
        s_target, s_sign = cat(s_target, np.int32), cat(s_sign, np.int32)
        excl_off = np.zeros(len(s_node) + 1, np.int32)
        if excl_counts:
            np.cumsum(cat(excl_counts, np.int64), out=excl_off[1:])
        excl_items = cat(excl_items, np.int64)
        skip_items = cat(skip_items, np.int32)
        self.beside = bool(len(skip_items))  # is anything left to pairs beside one surface against itself?
        skip_off = np.zeros(2, np.int32)
        if self.beside:
            skip_off = np.concatenate([[0], np.cumsum(cat(skip_counts, np.int64))]).astype(np.int32)
        self.nf, self.ns = len(f_nodes), len(s_node)

        surface_nodes = np.unique(mesh.tris)
        w_node, w_wall, wall_faces, wall_rate = [], [], [], []
        wall_p0, wall_n, wall_v, wall_pen, wall_mu = [], [], [], [], []
        self.wall_names = []
        for w, wall in enumerate(walls):
            what = f"wall {w}" + (f" ('{wall.name}')" if wall.name else "")
            normal = _vector(wall.normal, f"{what}: normal")
            length = float(np.linalg.norm(normal))
            if not length > 0.0:
                raise InputError(f"{what}: the normal has no length")
            if wall.friction < 0.0 or not math.isfinite(wall.friction):
                raise InputError(f"{what}: the friction coefficient cannot be negative")
            pen = options.penalty if wall.penalty is None else float(wall.penalty)
            if not pen > 0.0:
                raise InputError(f"{what}: the penalty must be positive")
            nodes = surface_nodes if wall.faces is None else np.unique(mesh.tris[face_triangles(mesh, wall.faces, what)])
            if points:
                faces = point_faces(mesh, np.arange(mesh.n_tris) if wall.faces is None else face_triangles(mesh, wall.faces, what), mass)
                wall_faces.append(faces)
                wall_rate.append(float(faces.rate.max()))
                nodes = np.repeat(faces.nodes, POINTS, axis=0)[np.arange(len(faces.tri) * POINTS), np.tile(NEAREST_NODE, len(faces.tri))]
            w_node.append(nodes)
            w_wall.append(np.full(len(nodes), w, np.int32))
            wall_p0.append(_vector(wall.point, f"{what}: point"))
            wall_n.append(normal / length)
            wall_v.append(_vector(wall.velocity, f"{what}: velocity"))
            wall_pen.append(pen)
            wall_mu.append(float(wall.friction))
            self.wall_names.append(wall.name or f"wall {w}")
        w_node, w_wall = cat(w_node, np.int64), cat(w_wall, np.int32)
        self.nwe, self.n_pairs, self.n_walls = len(w_node), len(pairs), len(walls)
        self._s_node, self._s_pair, self._w_node, self._w_wall = s_node, s_pair, w_node, w_wall

        # ------------------------------------------------------------ contact nodes: a compact numbering
        held_by = [faces.nodes.reshape(-1) for faces, *_ in tested_by] + [faces.nodes.reshape(-1) for faces in wall_faces]
        cnodes = np.unique(np.concatenate([f_nodes.reshape(-1), s_node, w_node, *held_by])).astype(np.int64)
        self.ncn = len(cnodes)
        self._cnodes = cnodes

        def compact(nodes):
            return np.searchsorted(cnodes, nodes).astype(np.int32)

        mass_c = mass[cnodes]
        sizes = node_sizes(mesh, cnodes) if self.ncn else np.zeros(0)
        self._size_c = sizes

        def arr(a, dtype):
            return wp.array(np.ascontiguousarray(a), dtype=dtype, device=self.dev)

        def zeros(n, dtype):
            return wp.zeros(max(int(n), 1), dtype=dtype, device=self.dev)

        dev, S, V = self.dev, self.k.S, self.k.V
        kt = float(options.friction_stiffness)
        self.gid = arr(cnodes.astype(np.int32) if self.ncn else np.zeros(1, np.int32), wp.int32)
        self.xref = arr(mesh.nodes[cnodes] if self.ncn else np.zeros((1, 3)), wp.vec3d)
        self.minv = arr((1.0 / mass_c).astype(npf) if self.ncn else np.ones(1, npf), S)
        self.held = arr(held[cnodes] if self.ncn else np.zeros(1, np.int32), wp.int32)
        self.ub, self.uc = zeros(self.ncn, wp.vec3d), zeros(self.ncn, wp.vec3d)  # positions at the last list build, at the chunk start
        self.acc = wp.zeros((max(self.ncn, 1), 3), dtype=wp.int64, device=dev)
        self.cunits = zeros(self.ncn, wp.int32)
        self.work = zeros(self.ncn, wp.vec2d)
        self.force = wp.zeros(nn, dtype=V, device=dev)
        self.stat = wp.zeros(CK.STAT_SIZE, dtype=wp.int32, device=dev)
        self.par = wp.zeros(CK.PAR_SIZE, dtype=S, device=dev)

        # surface pairs
        hpen = options.max_penetration * f_height
        self.f_nodes = arr(compact(f_nodes).reshape(-1, 3) if self.nf else np.zeros((1, 3), np.int32), wp.vec3i)
        self.f_group = arr(f_group if self.nf else np.zeros(1, np.int32), wp.int32)
        self.f_hpen = arr(hpen.astype(npf) if self.nf else np.zeros(1, npf), S)
        self.f_list = arr(f_list.astype(npf) if self.nf else np.zeros(1, npf), S)  # listed up to this distance (plus the reach)
        self.f_flag = arr(f_flag if self.nf else np.zeros(1, np.int32), wp.int32)
        self.lowers, self.uppers = zeros(self.nf, wp.vec3), zeros(self.nf, wp.vec3)
        self.s_cn = arr(compact(s_node) if self.ns else np.zeros(1, np.int32), wp.int32)
        self.s_pair = arr(s_pair if self.ns else np.zeros(1, np.int32), wp.int32)
        self.s_target = arr(s_target if self.ns else np.zeros(1, np.int32), wp.int32)
        self.s_sign = arr(s_sign if self.ns else np.zeros(1, np.int32), wp.int32)
        self.excl_off = arr(excl_off if self.ns else np.zeros(2, np.int32), wp.int32)
        self.excl_node = arr(compact(excl_items) if len(excl_items) else np.zeros(1, np.int32), wp.int32)
        # one surface against itself beside other pairs: the parts each node (points: each triangle) is not tested against, and
        # the part every facet lies on. Read by the search kernels made with ``beside`` only.
        self.skip_off = arr(skip_off, wp.int32)
        self.skip_part = arr(skip_items if self.beside else np.zeros(1, np.int32), wp.int32)
        self.f_mesh_part = arr(node_part[f_nodes[:, 0]].astype(np.int32) if self.beside else np.zeros(1, np.int32), wp.int32)
        self._skip = (skip_off, skip_items) if self.beside else None
        self._tet_part = node_part[mesh.tets[:, 0]] if self.beside else None  # let go of after the start check
        self.p_kfac = arr((np.array(pair_pen) * omega2).astype(npf) if pairs else np.zeros(1, npf), S)
        self.p_mu = arr(np.array(pair_mu, npf) if pairs else np.zeros(1, npf), S)
        self.p_kt = arr(np.full(max(len(pairs), 1), kt, npf), S)
        room = int(options.max_candidates) + 1  # one more for the nearest facet of a node's own neighbourhood
        self.cand = wp.full((max(self.ns, 1), room), -1, dtype=wp.int32, device=dev)
        self.cand_d = wp.zeros((max(self.ns, 1), room), dtype=S, device=dev)
        self.s_ft, self.s_es, self.s_off = zeros(self.ns, V), zeros(self.ns, S), zeros(self.ns, S)
        self.s_en, self.s_pen, self.s_stat = zeros(self.ns, wp.vec2d), zeros(self.ns, S), zeros(self.ns, wp.int32)
        self.s_f, self.s_hit = zeros(self.ns, V), zeros(self.ns, wp.int32)
        self.s_imp = zeros(self.ns, wp.vec3d)

        # walls
        self.w_cn = arr(compact(w_node) if self.nwe else np.zeros(1, np.int32), wp.int32)
        self.w_wall = arr(w_wall if self.nwe else np.zeros(1, np.int32), wp.int32)
        self.wall_p0 = arr(np.array(wall_p0) if walls else np.zeros((1, 3)), wp.vec3d)
        self.wall_n = arr(np.array(wall_n) if walls else np.zeros((1, 3)), wp.vec3d)
        self.wall_v = arr(np.array(wall_v) if walls else np.zeros((1, 3)), wp.vec3d)
        self.wall_kfac = arr((np.array(wall_pen) * omega2).astype(npf) if walls else np.zeros(1, npf), S)
        self.wall_mu = arr(np.array(wall_mu, npf) if walls else np.zeros(1, npf), S)
        self.wall_kt = arr(np.full(max(len(walls), 1), kt, npf), S)
        self.w_ft, self.w_es, self.w_off = zeros(self.nwe, V), zeros(self.nwe, S), zeros(self.nwe, S)
        self.w_fprev, self.w_en = zeros(self.nwe, V), zeros(self.nwe, wp.vec3d)
        self.w_pen, self.w_stat = zeros(self.nwe, S), zeros(self.nwe, wp.int32)
        self.w_imp = zeros(self.nwe, wp.vec3d)
        self.w_plus = wp.ones(max(self.nwe, 1), dtype=wp.int32, device=dev)

        # contact at points: the triangles behind the entries above, POINTS entries each
        self.points = points
        self._s_faces = self._w_faces = None  # (n, 6) mesh nodes of the triangles the points are on
        contact_stiffness = None
        if points:
            from fea.explicit.contact_point_kernels import point_kernels

            self.pk = point_kernels(dtype)
            self.q_xy = arr(contact_points().astype(npf), self.pk.V2)

            def device_faces(parts):
                out = self.pk.Faces()
                n = sum(len(faces.tri) for faces in parts)
                out.nodes = arr(compact(np.vstack([faces.nodes for faces in parts])) if n else np.zeros((1, 6), np.int32), wp.int32)
                out.weight = arr(np.vstack([faces.weight for faces in parts]).astype(npf) if n else np.zeros((1, POINTS), npf), S)
                out.inv_area = arr(np.vstack([faces.inv_area for faces in parts]).astype(npf) if n else np.zeros((1, 6), npf), S)
                out.rate = arr(np.concatenate([faces.rate for faces in parts]).astype(npf) if n else np.zeros(1, npf), S)
                return out

            # Stiffness per area, N/m^3: the penalty's share of omega^2 times the mass per area the surfaces act with. One value for
            # the whole pair or wall, from its weakest triangle: where it changes, a uniform pressure needs an uneven gap, and the
            # stress next to the surface is wrong by an amount that no finer mesh removes (REPORT.md, section 12).
            kappa = [pen * omega2 * FLAT_RATE * 2.0 / (a + b) for pen, a, b in zip(pair_pen, rate_a, rate_b, strict=True)]
            wall_kappa = [pen * omega2 * FLAT_RATE / rate for pen, rate in zip(wall_pen, wall_rate, strict=True)]
            self.ne, self.nwf = sum(len(item[0].tri) for item in tested_by), sum(len(faces.tri) for faces in wall_faces)
            self.sec = device_faces([item[0] for item in tested_by])
            self.prim = device_faces(seen)
            self.wall_faces = device_faces(wall_faces)
            self.m_flag = arr(cat(m_flag, np.int32) if n_seen else np.zeros(1, np.int32), wp.int32)
            self.p_kappa = arr(np.array(kappa, npf) if pairs else np.zeros(1, npf), S)
            self.p_two = arr(np.array(pair_two, np.int32) if pairs else np.zeros(1, np.int32), wp.int32)
            self.wall_kappa = arr(np.array(wall_kappa, npf) if walls else np.zeros(1, npf), S)
            self.area_c = arr(corner_areas(mesh)[cnodes].astype(npf) if self.ncn else np.zeros(1, npf), S)

            def per_face(value):
                parts = [np.asarray(value(*item), np.int32) for item in tested_by]
                return arr(np.concatenate(parts) if parts else np.zeros(1, np.int32), wp.int32)

            self.e_pair = per_face(lambda faces, p, target, sign, own: np.full(len(faces.tri), p))
            self.e_target = per_face(lambda faces, p, target, sign, own: np.full(len(faces.tri), target))
            self.e_self = per_face(lambda faces, p, target, sign, own: own + np.arange(len(faces.tri)) if own >= 0 else np.full(len(faces.tri), -1))
            self.wf_wall = arr(w_wall[::POINTS] if self.nwf else np.zeros(1, np.int32), wp.int32)
            self._s_faces = np.vstack([item[0].nodes for item in tested_by]) if self.ne else None
            self._w_faces = np.vstack([faces.nodes for faces in wall_faces]) if self.nwf else None
            stiffness = [kappa[p] * faces.weight.reshape(-1) for faces, p, *_ in tested_by]
            stiffness += [k * faces.weight.reshape(-1) for k, faces in zip(wall_kappa, wall_faces, strict=True)]
            contact_stiffness = np.concatenate(stiffness) if stiffness else None

        # one surface against itself: its force part by part
        split = self._split_by_parts(mesh, self_spans, s_node, f_nodes, f_group, node_part, left_said)
        self._spans, self.n_rows = split.spans, len(split.between) + len(split.within)
        self._between, self._within = np.array(split.between, np.int64), np.array(split.within, np.int64)
        if self.n_rows:
            from fea.explicit.contact_part_kernels import part_kernels

            self.kp = part_kernels(dtype)
            self.s_key, self.s_part = arr(split.s_key, wp.int32), arr(split.s_part, wp.int32)
            self.f_part, self.row_of = arr(split.f_part, wp.int32), arr(split.row_of, wp.int32)
            self.row_f = wp.zeros((self.n_rows, 3), dtype=wp.int64, device=dev)  # of the step at work
            self.row_n = wp.zeros(self.n_rows, dtype=wp.int32, device=dev)
            self.row_force = wp.zeros((self.n_rows, 3), dtype=wp.int64, device=dev)  # of the last step, in force quanta
            self.row_active = wp.zeros(self.n_rows, dtype=wp.int32, device=dev)
            self.row_imp = wp.zeros(self.n_rows, dtype=wp.vec3d, device=dev)

        # report arrays
        self.rep_i = wp.zeros(2, dtype=wp.int32, device=dev)
        self.rep_pen = wp.zeros(1, dtype=S, device=dev)
        self.rep_force = wp.zeros((max(self.n_pairs + self.n_walls, 1), 3), dtype=wp.int64, device=dev)
        self.rep_imp = wp.zeros((max(self.n_pairs + self.n_walls, 1), 3), dtype=wp.int64, device=dev)
        self.rep_imp_max = wp.zeros(1, dtype=wp.float64, device=dev)
        self._imp_units = 2.0**62 / max(self.ns + self.nwe, 1)  # the largest sum there can be still fits

        # ------------------------------------------------------------ scales
        penalties = pair_pen + wall_pen
        stick = max(1.0, kt) if any(mu > 0.0 for mu in pair_mu + wall_mu) else 1.0
        floor = options.frequency_floor
        if floor is None:
            of_pair, of_wall = (FLAT_RATE * POINT_PAIR_FACTOR, FLAT_RATE * POINT_WALL_FACTOR) if points else (PAIR_FREQUENCY_FACTOR, 1.0)
            floor = max([of_pair * pen for pen in pair_pen] + [of_wall * pen for pen in wall_pen] + [0.0]) * stick
        self.frequency_floor = float(floor)
        self.omega2_ref = omega2
        self.omega2_floor = self.frequency_floor * omega2
        self.step_factor = float(step_factor)
        self.beta = 0.0  # stiffness damping of the elements, s (``set_stiffness_damping``)
        self._floor_units = int(math.ceil(self.frequency_floor * FREQUENCY_UNITS))
        self._units_scale = FREQUENCY_UNITS / omega2
        self._unit_omega2 = omega2 / FREQUENCY_UNITS
        lo, hi = mesh.bbox()
        force_cap = max(penalties, default=1.0) * omega2 * (float(mass_c.max()) if self.ncn else 1.0) * max(float(np.linalg.norm(hi - lo)), 1e-300)
        self._q = force_cap * 2.0 ** (-FORCE_BITS)  # newtons per whole unit of the nodal force sums
        self._inv_q = 1.0 / self._q
        self._margin = options.search_margin * float(f_size.min()) if self.nf else 0.0
        self._depth_min = float(hpen.min()) if self.nf else math.inf  # smallest cut-off depth of a facet, m
        self._list_use = 0.5 / (POINT_SPREAD if points else 1.0)  # share of the reach a node may move before the lists are rebuilt: both sides move
        self._chunks = 0
        self.bvh = None

        #: Arrays a chunk changes: the solver saves and restores them together with its own state.
        self.state = [self.force, self.work, self.stat, self.s_ft, self.s_es, self.s_off, self.s_en, self.s_stat, self.s_f,
                      self.s_imp, self.w_imp, self.w_ft, self.w_es, self.w_off, self.w_fprev, self.w_en]
        if self.n_rows:
            self.state += [self.row_force, self.row_active, self.row_imp]

        self.report = ContactReport(
            n_pairs=self.n_pairs, n_walls=self.n_walls, n_facets=self.nf, n_pair_nodes=self.ns, n_wall_nodes=self.nwe,
            n_contact_nodes=self.ncn, penalty=[float(x) for x in penalties], stable_dt=self.stable_dt,
            frequency_floor=self.frequency_floor, step_factor_floor=1.0 / math.sqrt(1.0 + self.frequency_floor / step_factor**2),
            search_margin=self._margin, initial_penetration=options.initial_penetration, scheme=options.scheme,
            self_surfaces=split.surfaces,
        )
        if self.ncn:
            stiff = max(penalties) * omega2 * mass_c if contact_stiffness is None else contact_stiffness
            self.report.node_stiffness = (float(stiff.min()), float(np.median(stiff)), float(stiff.max()))
        self._f_nodes, self._f_group, self._s_target = f_nodes, f_group, s_target
        self._penalty0 = 0.0
        self._what = "contact points" if points else "nodes"
        if self.ns:
            self.s_hit.fill_(-1)
        self._start(u0)
        del self._mesh, self._f_nodes, self._f_group, self._s_target, self._f_sag, self._tet_part

    # ---------------------------------------------------------------- one surface against itself, part by part
    @staticmethod
    def _left_to_pairs(mesh: Mesh, pair: SurfacePair, tri: np.ndarray, node_part: np.ndarray, what: str) -> SimpleNamespace:
        """What one surface against itself (its mesh triangles: ``tri``) leaves to the pairs beside it (``SurfacePair.beside``).

        For each side of each of those pairs: the nodes of this surface on the faces of that side are not tested against the
        parts of the mesh the other side lies on. Returns ``node_rows`` (mesh node, part) and ``tri_rows`` (mesh triangle,
        part) of all that is left out so, and ``said``: a line per side for the report (``ContactReport.self_surfaces``).
        """
        on_surface = np.zeros(mesh.n_tris, dtype=bool)
        on_surface[tri] = True
        here = np.unique(node_part[mesh.tris[tri, 0]])  # the parts this surface lies on
        part_of_tet = node_part[mesh.tets[:, 0]]
        node_rows, tri_rows, said = [np.zeros((0, 2), np.int64)], [np.zeros((0, 2), np.int64)], []
        for k, sides in enumerate(pair.beside):
            if len(sides) != 2:
                raise InputError(f"{what}: beside[{k}] must be the two face sets of a pair, (faces_a, faces_b)")
            found = [face_triangles(mesh, faces, f"{what}, beside[{k}], side {name}") for faces, name in zip(sides, "ab", strict=True)]
            for mine, other in ((found[0], found[1]), (found[1], found[0])):
                mine = mine[on_surface[mine]]
                parts = np.intersect1d(node_part[mesh.tris[other, 0]], here)
                if not mine.size or not parts.size:
                    continue  # that side has no face on this surface, or the other side lies on no part of it: nothing to leave
                nodes = np.unique(mesh.tris[mine])
                node_rows.append(np.stack(np.meshgrid(nodes, parts, indexing="ij"), axis=-1).reshape(-1, 2))
                tri_rows.append(np.stack(np.meshgrid(mine, parts, indexing="ij"), axis=-1).reshape(-1, 2))
                said.append({"beside": k, "faces": [int(face) for face in np.unique(mesh.tri_face[mine])],
                             "bodies": [sorted({int(b) for b in mesh.tet_body[part_of_tet == part]}) for part in parts]})
        return SimpleNamespace(node_rows=np.concatenate(node_rows), tri_rows=np.concatenate(tri_rows), said=said)

    def _split_by_parts(self, mesh: Mesh, spans: list[tuple[int, int, int]], s_node: np.ndarray, f_nodes: np.ndarray,
                        f_group: np.ndarray, node_part: np.ndarray | None, left_said: dict[int, list[dict[str, Any]]]) -> SimpleNamespace:
        """The rows in which the force of each surface against itself is summed part by part (``contact_part_kernels``).

        A part is a group of elements that shares no node with the rest of the mesh (``part_labels``): one body, or bodies
        that are joined. A surface on two parts or more, up to ``MAX_SPLIT_PARTS``, gets a row per pair of its parts and a
        row per part for the contacts of that part with itself. ``spans``: (pair, first entry, entries) of each surface;
        ``node_part``: the part of every node; ``left_said``: per pair, what it leaves to the pairs beside it (for the report).
        Returns, for the device, ``s_key`` and ``s_part`` per entry, ``f_part`` per facet and the table ``row_of``; for the
        record, the rows of the pairs of parts (``between``) and of the single parts (``within``); the entries the kernel
        runs over (``spans``); and what the report says of each surface (``surfaces``).
        """
        out = SimpleNamespace(s_key=np.zeros(max(len(s_node), 1), np.int32), s_part=np.zeros(max(len(s_node), 1), np.int32),
                              f_part=np.zeros(max(len(f_nodes), 1), np.int32), row_of=[], between=[], within=[], spans=[], surfaces=[])
        rows = 0
        for p, first, count in spans:
            mine, facets = slice(first, first + count), np.flatnonzero(f_group == 2 * p)
            here = np.unique(np.concatenate([node_part[s_node[mine]], node_part[f_nodes[facets, 0]]]))
            n = len(here)
            said: dict[str, Any] = {"pair": p, "n_parts": n, "parts": [], "why_not": "", "left_to_pairs": left_said.get(p, [])}
            out.surfaces.append(said)
            if n < 2:
                said["why_not"] = "the surface lies on one part: it can only touch itself, and that is no force between two parts"
                continue
            if n > MAX_SPLIT_PARTS:
                said["why_not"] = (f"the surface lies on {n} parts, more than the {MAX_SPLIT_PARTS} for which a force is recorded for every "
                                   "pair of parts")
                continue
            part_of_tet = node_part[mesh.tets[:, 0]]
            said["parts"] = [sorted({int(b) for b in mesh.tet_body[part_of_tet == part]}) for part in here]
            table = np.zeros((n, n), np.int32)  # the row plus one; negative: the force on the node is that on the second part
            upper = np.triu_indices(n, 1)
            table[upper] = rows + 1 + np.arange(len(upper[0]))
            table.T[upper] = -table[upper]
            table[np.diag_indices(n)] = rows + len(upper[0]) + 1 + np.arange(n)
            out.between += (rows + np.arange(len(upper[0]))).tolist()
            out.within += (rows + len(upper[0]) + np.arange(n)).tolist()
            rows += len(upper[0]) + n
            out.s_part[mine] = np.searchsorted(here, node_part[s_node[mine]])
            out.s_key[mine] = len(out.row_of) + n * out.s_part[mine]
            out.f_part[facets] = np.searchsorted(here, node_part[f_nodes[facets, 0]])
            out.row_of += table.reshape(-1).tolist()
            out.spans.append((first, count))
        out.row_of = np.array(out.row_of or [0], np.int32)
        return out

    # ---------------------------------------------------------------- start
    def _start(self, u0: np.ndarray) -> None:
        """Build the search tree, run one search and one force evaluation at t = 0, and deal with start penetrations."""
        wp, dev, opts = self.wp, self.dev, self.options
        if not self.ncn:
            return
        u = wp.array(u0, dtype=wp.vec3d, device=dev)
        v = wp.zeros(len(u0), dtype=self.k.V, device=dev)
        scal = wp.array(np.array([0.0, 0.0, 1.0e300, 1.0e300]), dtype=wp.float64, device=dev)
        self.begin_chunk(u, v, 0.0, 0)
        self.step(u, v, scal)
        found = self._start_penetrations(u0)
        if self.ns and opts.initial_penetration != "allow":
            # Two curved faces that fit closely start with nodes inside each other's flat facets although the parts do not
            # overlap: up to the sag of a facet the depth is the surface's error, not an overlap, and starts without force.
            depth, hit = self.s_pen.numpy(), self.s_hit.numpy()
            size = self._size_c[np.searchsorted(self._cnodes, self._s_node)]
            curved = self._f_sag[hit] > opts.initial_penetration_tolerance * size  # not the rounding of a plane face
            faceted = (self.s_stat.numpy() == CK.ACTIVE) & curved & (depth <= self._f_sag[hit])
            if faceted.any():
                self.report.faceting_count, self.report.faceting_max = int(faceted.sum()), float(depth[faceted].max())
                self.report.notes.append(
                    f"{self.report.faceting_count} {self._what} start up to {self.report.faceting_max:.3e} m inside the flat facets that stand for a "
                    "curved face: no more than the facets lie off that face, so the parts need not overlap. They start without force "
                    "(offset); a finer mesh makes this smaller.")
                if not found:
                    self.s_off.assign(np.where(faceted, depth, 0.0).astype(depth.dtype))
                    self.step(u, v, scal)
        if self.ns:
            # deeper than the cut-off at the start: the far side of a thin part (one surface against itself), or an
            # overlap that is reported below. Neither is a node that passed through during the run.
            status = self.s_stat.numpy()
            status[status == CK.RELEASED] = CK.BEHIND
            self.s_stat.assign(status)
        report = self.report
        report.initial_penetration_count = len(found)
        report.initial_penetrations = found[:REPORT_MAX_PENETRATIONS]
        report.initial_penetration_max = float(found[0]["depth"]) if found else 0.0
        if found:
            worst = found[0]
            summary = (f"{len(found)} {self._what} start inside another surface or behind a wall; the deepest is {'at' if self.points else 'node'} "
                       f"{'node ' if self.points else ''}{worst['node']} at "
                       f"({worst['position'][0]:.6g}, {worst['position'][1]:.6g}, {worst['position'][2]:.6g}) m, "
                       f"{worst['depth']:.3e} m into {worst['against']}")
            if opts.initial_penetration == "refuse":
                raise InputError(
                    summary, code="initial_penetration",
                    hint="move the parts apart, or set initial_penetration to 'offset' to start from this state without force",
                    details={"count": len(found), "max_depth": report.initial_penetration_max, "worst": found[:REPORT_MAX_PENETRATIONS]},
                )
            deep = sum(1 for item in found if item["beyond_cutoff"])
            if opts.initial_penetration == "offset":
                # every contact that carries force at the start gets its depth as an offset; it shrinks as the node backs out
                if self.ns:
                    depth = self.s_pen.numpy()
                    self.s_off.assign(np.where(self.s_stat.numpy() == CK.ACTIVE, depth, 0.0).astype(depth.dtype))
                if self.nwe:
                    self.w_off.assign(self.w_pen.numpy())
                report.notes.append(summary + ". They start without force (offset); the offset of a node shrinks as it backs out.")
                self.step(u, v, scal)
            else:
                report.notes.append(summary + ". The run starts with these under force (allowed by the options).")
            if deep:
                report.notes.append(f"{deep} of them are deeper than the cut-off depth and get no force at all: they stay inside.")
            log.warning("explicit contact: %s", summary)
        # the start evaluation counted nothing that belongs to the run
        for a in (self.work, self.stat):
            a.zero_()
        if self.ns:
            en = self.s_en.numpy()
            en[:, 1] = 0.0
            self.s_en.assign(en)
        if self.nwe:
            en = self.w_en.numpy()
            en[:, 1:] = 0.0
            self.w_en.assign(en)
        self._penalty0 = self._stored()

    def _start_penetrations(self, u0: np.ndarray) -> list[dict[str, Any]]:
        """Nodes (or contact points, named by the node nearest to them) that penetrate at t = 0, deepest first: node, position (m),
        depth (m), what they are in."""
        tol = self.options.initial_penetration_tolerance
        found: list[dict[str, Any]] = []
        x0 = self._mesh_nodes + u0
        if self.ns:
            stat, pen, hit = self.s_stat.numpy()[: self.ns], self.s_pen.numpy()[: self.ns], self.s_hit.numpy()[: self.ns]
            size = self._size_c[np.searchsorted(self._cnodes, self._s_node)]
            for item in self._deep_starts(x0, (hit < 0) | (stat == CK.RELEASED)):
                found.append(item)
            sag = self._f_sag[hit] if self.options.initial_penetration != "allow" else 0.0
            for s in np.flatnonzero((stat == CK.ACTIVE) & (pen > np.maximum(tol * size, sag))):
                p = int(self._s_pair[s])
                face = int(self._tri_face[self._f_tri[hit[s]]])
                found.append({"node": int(self._s_node[s]), "position": [float(c) for c in self._places(x0, "s", s)],
                              "depth": float(pen[s]), "against": f"CAD face {face} (contact pair {p})", "pair": p, "face": face,
                              "beyond_cutoff": False})
        if self.nwe:
            stat, pen = self.w_stat.numpy()[: self.nwe], self.w_pen.numpy()[: self.nwe]
            size = self._size_c[np.searchsorted(self._cnodes, self._w_node)]
            for e in np.flatnonzero((stat == CK.ACTIVE) & (pen > tol * size)):
                w = int(self._w_wall[e])
                found.append({"node": int(self._w_node[e]), "position": [float(c) for c in self._places(x0, "w", e)],
                              "depth": float(pen[e]), "against": self.wall_names[w], "wall": w, "beyond_cutoff": False})
        found.sort(key=lambda item: (-item["depth"], item["node"]))
        return found

    def _places(self, x0: np.ndarray, side: str, entries) -> np.ndarray:
        """Where the given entries (nodes or contact points; ``side`` "s" for pairs, "w" for walls) are at the positions ``x0``."""
        faces = self._s_faces if side == "s" else self._w_faces
        if faces is None:
            return x0[(self._s_node if side == "s" else self._w_node)[entries]]
        shape = tri6_shape(contact_points())
        return np.einsum("...i,...ic->...c", shape[np.asarray(entries) % POINTS], x0[faces[np.asarray(entries) // POINTS]])

    def _deep_starts(self, x0: np.ndarray, asked: np.ndarray) -> list[dict[str, Any]]:
        """Of the ``asked`` entries (nodes that no facet of the other side is near, or that are deeper behind one than the
        cut-off): those that sit inside a tetrahedron of a body of the other side, with their distance to that side.

        A node behind an open surface need not be inside anything (it may be on the far side of a thin part), so the
        tetrahedra decide."""
        wp, k, dev, mesh = self.wp, self.k, self.dev, self._mesh
        entries = np.flatnonzero(asked)
        if not entries.size or len(mesh.body_ids()) < 2:
            return []
        node_body = np.zeros(mesh.n_nodes, np.int32)
        node_body[mesh.tets.reshape(-1)] = np.repeat(mesh.tet_body, mesh.tets.shape[1])
        nodes = self._s_node[entries]
        places = self._places(x0, "s", entries)
        corner = x0[mesh.tets[:, :4]]
        lo, hi = corner.min(axis=1), corner.max(axis=1)
        near = np.flatnonzero((hi >= places.min(axis=0)).all(axis=1) & (lo <= places.max(axis=0)).all(axis=1))
        if not near.size:
            return []
        slack = 4.0e-7 * np.abs(x0).max()  # what float32 rounding can move a box
        inside = np.zeros(len(entries), np.int32)
        for pick, leave in self._asked_apart(entries):
            # the entries ``pick`` against the tetrahedra near them, without those of the parts ``leave``
            use = near[~np.isin(self._tet_part[near], leave)] if len(leave) else near
            if not use.size or not pick.size:
                continue
            bvh = wp.Bvh(wp.array((lo[use] - slack).astype(np.float32), dtype=wp.vec3, device=dev),
                         wp.array((hi[use] + slack).astype(np.float32), dtype=wp.vec3, device=dev))
            body = wp.zeros(len(pick), dtype=wp.int32, device=dev)
            wp.launch(k.inside_tets, dim=len(pick), device=dev, inputs=[
                bvh.id, wp.array(places[pick], dtype=wp.vec3d, device=dev),
                wp.array(np.full(len(pick), -1, np.int32) if self.points else nodes[pick].astype(np.int32), dtype=wp.int32, device=dev),
                wp.array(node_body[nodes[pick]], dtype=wp.int32, device=dev), wp.array(corner[use], dtype=wp.vec3d, device=dev),
                wp.array(mesh.tets[use][:, :4].astype(np.int32), dtype=wp.int32, device=dev),
                wp.array(mesh.tet_body[use].astype(np.int32), dtype=wp.int32, device=dev), INSIDE_TOLERANCE, body])
            inside[pick] = body.numpy()
        out: list[dict[str, Any]] = []
        far = float(np.linalg.norm(x0.max(axis=0) - x0.min(axis=0))) * 1.01
        target, facet_body = self._s_target[entries], mesh.tet_body[mesh.tri_tet[self._f_tri]]
        for group, inner in np.unique(np.column_stack([target, inside])[inside > 0], axis=0):
            # only the faces of the body it is in: a side that holds several bodies holds the node's own faces too
            facets = np.flatnonzero((self._f_group == group) & (facet_body == inner))
            pick = np.flatnonzero((inside == inner) & (target == group))
            if not facets.size:
                continue
            surface = wp.Mesh(points=wp.array(x0.astype(np.float32), dtype=wp.vec3, device=dev),
                              indices=wp.array(self._f_nodes[facets].reshape(-1).astype(np.int32), dtype=wp.int32, device=dev))
            distance, hit = wp.zeros(len(pick), dtype=wp.float32, device=dev), wp.zeros(len(pick), dtype=wp.int32, device=dev)
            wp.launch(k.surface_distance, dim=len(pick), device=dev,
                      inputs=[surface.id, wp.array(places[pick].astype(np.float32), dtype=wp.vec3, device=dev), far, distance, hit])
            for i, d, f in zip(pick, distance.numpy(), hit.numpy(), strict=True):
                p, face = int(self._s_pair[entries[i]]), int(self._tri_face[self._f_tri[facets[f]]])
                out.append({"node": int(nodes[i]), "position": [float(c) for c in places[i]], "depth": float(d),
                            "against": f"body {int(inside[i])}, nearest CAD face {face} (contact pair {p})", "pair": p, "face": face,
                            "beyond_cutoff": True})
        return out

    def _asked_apart(self, entries: np.ndarray) -> list[tuple[np.ndarray, tuple[int, ...]]]:
        """The ``entries`` in groups that are not tested against the same parts (``SurfacePair.beside``): (positions in
        ``entries``, those parts). One group of all of them where no surface has pairs beside it."""
        if self._skip is None:
            return [(np.arange(len(entries)), ())]
        offsets, parts = self._skip
        unit = entries // POINTS if self.points else entries  # the lists are per triangle with contact at points
        listed = offsets[unit + 1] > offsets[unit]
        groups: dict[tuple[int, ...], list[int]] = {}
        for position in np.flatnonzero(listed):  # the few on a face of a pair
            u = unit[position]
            groups.setdefault(tuple(int(part) for part in parts[offsets[u]:offsets[u + 1]]), []).append(int(position))
        return [(np.flatnonzero(~listed), ()), *((np.array(positions), leave) for leave, positions in groups.items())]

    # ---------------------------------------------------------------- the calls of the step loop
    def begin_chunk(self, u, v, dt: float, n: int) -> None:
        """Refit the search tree for the next ``n`` steps of size ``dt`` and rebuild the candidate lists (not captured)."""
        if not self.ns:
            if self.ncn and self._chunks == 0:
                self.par.assign(np.array([0.0, 0.0, 1.0e30, 0.0, 1.0e30], dtype=self.par.numpy().dtype))  # walls only: nothing to search
                self._chunks = 1
            return
        wp, k, dev = self.wp, self.k, self.dev
        self.par.zero_()
        wp.launch(k.speed_max, dim=self.ncn, inputs=[self.gid, v, self.par], device=dev)
        wp.launch(k.set_reach, dim=1, device=dev,
                  inputs=[self.par, self._margin, self.options.search_speed_factor, float(dt) * int(n), FAST_SPEED_FACTOR, float(dt),
                          self._depth_min, self._list_use, self.stat])
        wp.launch(k.facet_bounds, dim=self.nf, inputs=[self.f_nodes, self.f_list, self.xref, self.gid, u, self.par, self.lowers, self.uppers], device=dev)
        if self.bvh is None:
            self.bvh = wp.Bvh(self.lowers, self.uppers)
        elif self._chunks % REBUILD_EVERY == 0:
            self.bvh.rebuild()
        else:
            self.bvh.refit()
        self._chunks += 1
        self._search(u, 1)
        wp.launch(k.snapshot, dim=self.ncn, inputs=[self.gid, u, 1, self.stat, self.uc], device=dev)

    def _search(self, u, always: int) -> None:
        """New candidate lists and the positions they belong to; with ``always`` 0 only if the last step asked for them."""
        wp, k, dev = self.wp, self.k, self.dev
        if self.points:
            wp.launch(
                self.pk.point_list_kernels[self.beside], dim=self.ns, device=dev,
                inputs=[self.bvh.id, self.sec.nodes, self.e_target, self.e_self, self.skip_off, self.skip_part, self.f_mesh_part, self.q_xy,
                        self.f_nodes, self.f_group, self.f_list,
                        self.prim.nodes, self.xref, self.gid, u, self.par, NORMAL_CONE, always, self.cand, self.cand_d, self.stat],
            )
        else:
            wp.launch(
                k.candidate_kernels[self.beside], dim=self.ns, device=dev,
                inputs=[self.bvh.id, self.s_cn, self.s_target, self.excl_off, self.excl_node, self.skip_off, self.skip_part, self.f_mesh_part,
                        self.f_nodes, self.f_group, self.f_list,
                        self.xref, self.gid, u, self.par, always, self.cand, self.cand_d, self.stat],
            )
        wp.launch(k.snapshot, dim=self.ncn, inputs=[self.gid, u, always, self.stat, self.ub], device=dev)

    def step(self, u, v, scal) -> None:
        """Contact forces at ``u`` with half-step velocities ``v`` into ``self.force``; the step limit into ``scal[2]``."""
        if not self.ncn:
            return
        wp, k, dev = self.wp, self.k, self.dev
        if self.ns:
            self._search(u, 0)
        if self.ns and self.points:
            wp.launch(
                self.pk.pair_points, dim=self.ns, device=dev,
                inputs=[self.sec, self.prim, self.e_pair, self.q_xy, self.cand, self.f_nodes, self.f_hpen, self.m_flag, self.p_kappa,
                        self.p_two, self.p_mu, self.p_kt, self.area_c, self.xref, self.gid, u, v, scal, self._inv_q, self._units_scale,
                        NORMAL_CONE, RIM_SLACK**2, self.s_ft, self.s_es, self.s_off, self.s_en, self.s_pen, self.s_stat, self.s_f,
                        self.s_imp, self.s_hit, self.acc, self.cunits],
            )
        elif self.ns:
            wp.launch(
                k.pair_forces, dim=self.ns, device=dev,
                inputs=[self.s_cn, self.s_pair, self.cand, self.f_nodes, self.f_hpen, self.f_flag, self.p_kfac, self.p_mu, self.p_kt,
                        self.xref, self.gid, self.minv, u, v, scal, self._inv_q, self._units_scale, NORMAL_CONE, RIM_SLACK**2,
                        self.s_ft, self.s_es, self.s_off,
                        self.s_en, self.s_pen, self.s_stat, self.s_f, self.s_imp, self.s_hit, self.acc, self.cunits],
            )
        if self.nwe and self.points:
            wp.launch(
                self.pk.wall_points, dim=self.nwf, device=dev,
                inputs=[self.wall_faces, self.wf_wall, self.q_xy, self.wall_p0, self.wall_n, self.wall_v, self.wall_kappa, self.wall_mu,
                        self.wall_kt, self.xref, self.gid, u, v, scal, self._inv_q, self._units_scale, self.w_ft, self.w_es, self.w_off,
                        self.w_fprev, self.w_imp, self.w_en, self.w_pen, self.w_stat, self.acc, self.cunits],
            )
        elif self.nwe:
            wp.launch(
                k.wall_forces, dim=self.nwe, device=dev,
                inputs=[self.w_cn, self.w_wall, self.wall_p0, self.wall_n, self.wall_v, self.wall_kfac, self.wall_mu, self.wall_kt,
                        self.xref, self.gid, self.minv, u, v, scal, self._inv_q, self._units_scale, self.w_ft, self.w_es, self.w_off,
                        self.w_fprev, self.w_imp, self.w_en, self.w_pen, self.w_stat, self.acc, self.cunits],
            )
        for first, count in self._spans:  # one surface against itself: every contact into the row of its two parts
            wp.launch(self.kp.part_forces, dim=count, device=dev,
                      inputs=[first, self.s_key, self.s_part, self.f_part, self.row_of, self.s_stat, self.s_hit, self.s_f, self._inv_q,
                              self.row_f, self.row_n])
        if self.n_rows:
            wp.launch(self.kp.part_impulses, dim=self.n_rows, device=dev,
                      inputs=[scal, self._q, self.row_f, self.row_n, self.row_force, self.row_active, self.row_imp])
        wp.launch(
            k.finish, dim=self.ncn, device=dev,
            inputs=[self.gid, self.held, u, v, scal, self._q, self.par, self.ub, self.uc, self.acc, self.cunits, self.force, self.work,
                    self.stat],
        )
        wp.launch(k.fold, dim=1, device=dev,
                  inputs=[scal, self.stat, self._floor_units, self._unit_omega2, 1.0 / self.step_factor**2, self._b1, self.beta])

    @property
    def _b1(self) -> float:
        """The linear bulk viscosity behind ``step_factor = sqrt(1 + b1^2) - b1``."""
        return (1.0 - self.step_factor**2) / (2.0 * self.step_factor)

    def set_stiffness_damping(self, beta: float) -> None:
        """Tell the contact that the elements have stiffness-proportional damping ``beta`` (s). Call it before the first
        step: the stable step with contact is then worked out as ``fold`` (contact kernels) says."""
        if not beta >= 0.0:
            raise InputError("the stiffness damping cannot be negative")
        self.beta = float(beta)

    def limit_dt(self, dt_elements: float) -> float:
        """The stable step with contact from the step of the elements alone, at the frequency floor."""
        if self.beta > 0.0 and math.isfinite(dt_elements):
            b1 = self._b1
            free = dt_elements * (b1 + math.sqrt(1.0 + b1 * b1 + 2.0 * self.beta / dt_elements))
            both = 1.0 / math.sqrt((1.0 / free) ** 2 + 0.25 * self.omega2_floor)
            xi = b1 + self.beta / both
            return both / (math.sqrt(1.0 + xi * xi) + xi)
        return 1.0 / math.sqrt((1.0 / dt_elements) ** 2 + 0.25 * self.omega2_floor / self.step_factor**2)

    # ---------------------------------------------------------------- reporting
    def _stored(self) -> float:
        """Energy in the penalty springs now, J."""
        wp = self.wp
        total = 0.0
        if self.ns:
            total += float(np.asarray(wp.utils.array_sum(self.s_en))[0])
        if self.nwe:
            total += float(np.asarray(wp.utils.array_sum(self.w_en))[0])
        return total

    def record(self) -> dict[str, Any]:
        """Energy terms (J), forces (N) and counts at a record time; see INTERFACE.md for the keys. Where one surface against
        itself is summed part by part there are ``part_force``, ``part_impulse``, ``part_active`` and ``within_force``,
        ``within_impulse``, ``within_active`` as well: ``part_rows`` says what their rows stand for."""
        wp, k, dev = self.wp, self.k, self.dev
        stored = friction = wall_work = 0.0
        work = np.zeros(2)
        stat = np.zeros(CK.STAT_SIZE, np.int64)
        active = released = 0
        deepest = 0.0
        forces = np.zeros((self.n_pairs + self.n_walls, 3))
        impulses = np.zeros((self.n_pairs + self.n_walls, 3))
        if self.ncn:
            for a in (self.rep_i, self.rep_pen, self.rep_force, self.rep_imp, self.rep_imp_max):
                a.zero_()
            if self.ns:
                wp.launch(k.pair_report, dim=self.ns, device=dev,
                          inputs=[self.s_stat, self.s_pen, self.s_f, self.s_pair, self.s_sign, self._inv_q, self.rep_i, self.rep_pen, self.rep_force])
                en = np.asarray(wp.utils.array_sum(self.s_en))
                stored, friction = stored + float(en[0]), friction + float(en[1])
            if self.nwe:
                wp.launch(k.wall_report, dim=self.nwe, device=dev,
                          inputs=[self.w_stat, self.w_pen, self.w_fprev, self.w_wall, self._inv_q, self.n_pairs, self.rep_i, self.rep_pen, self.rep_force])
                en = np.asarray(wp.utils.array_sum(self.w_en))
                stored, friction, wall_work = stored + float(en[0]), friction + float(en[1]), float(en[2])
            sides = ((self.ns, self.s_imp, self.s_pair, self.s_sign, 0), (self.nwe, self.w_imp, self.w_wall, self.w_plus, self.n_pairs))
            for n, imp, *_ in sides:
                if n:
                    wp.launch(k.impulse_max, dim=n, inputs=[imp, self.rep_imp_max], device=dev)
            for n, imp, row, sign, row0 in sides:
                if n:
                    wp.launch(k.impulse_sum, dim=n, inputs=[imp, row, sign, row0, self._imp_units, self.rep_imp_max, self.rep_imp], device=dev)
            impulses = self.rep_imp.numpy()[: self.n_pairs + self.n_walls].astype(np.float64) * (float(self.rep_imp_max.numpy()[0]) / self._imp_units)
            work = np.asarray(wp.utils.array_sum(self.work), dtype=np.float64)
            stat = self.stat.numpy().astype(np.int64)
            counts = self.rep_i.numpy()
            active, released = int(counts[CK.REP_ACTIVE]), int(counts[CK.REP_RELEASED])
            deepest = float(self.rep_pen.numpy()[0])
            forces = self.rep_force.numpy()[: self.n_pairs + self.n_walls].astype(np.float64) * self._q
            fresh = self.stat.numpy()
            for slot in (CK.STAT_UNITS_PEAK, CK.STAT_OVERRUN, CK.STAT_DROPPED, CK.STAT_FAST, CK.STAT_SEARCHES):
                fresh[slot] = 0  # these counts are "since the last record"
            self.stat.assign(fresh)
        explained = wall_work - friction - (stored - self._penalty0)
        by_part: dict[str, Any] = {}
        if self.n_rows:
            # one surface against itself, part by part: the force on the first part of each pair from the second, and for
            # each part the sizes of the forces of its contacts with itself, added up (their vectors cancel)
            force = self.row_force.numpy().astype(np.float64) * self._q
            impulse, count = self.row_imp.numpy().astype(np.float64), self.row_active.numpy().astype(np.int64)
            by_part = {"part_force": force[self._between], "part_impulse": impulse[self._between], "part_active": count[self._between],
                       "within_force": force[self._within, 0], "within_impulse": impulse[self._within, 0],
                       "within_active": count[self._within]}
        return by_part | {
            "nodal_work": float(work[0]),
            "nodal_work_held": float(work[1]),
            "penalty": stored,
            "friction": friction,
            "wall_work": wall_work,
            "energy_error": float(work[0] + work[1] - explained),
            "max_penetration": deepest,
            "active": active,
            "released": released,
            "missed": int(stat[CK.STAT_OVERRUN] + stat[CK.STAT_DROPPED] + stat[CK.STAT_FAST]),
            "overrun": int(stat[CK.STAT_OVERRUN]),
            "dropped": int(stat[CK.STAT_DROPPED]),
            "too_fast": int(stat[CK.STAT_FAST]),
            "searches": int(stat[CK.STAT_SEARCHES]),
            "wall_force": forces[self.n_pairs:].copy(),
            "pair_force": forces[: self.n_pairs].copy(),
            "wall_impulse": impulses[self.n_pairs:].copy(),
            "pair_impulse": impulses[: self.n_pairs].copy(),
            "frequency_ratio": float(stat[CK.STAT_UNITS_PEAK]) / FREQUENCY_UNITS,
        }


def build_contact(
    mesh: Mesh,
    materials: dict[int, Material],
    *,
    pairs: Sequence[SurfacePair] = (),
    walls: Sequence[RigidWall] = (),
    device=None,
    dtype: str = "float32",
    options: ContactOptions = ContactOptions(),
    mass: np.ndarray | None = None,
    stable_dt: float | None = None,
    held: np.ndarray | None = None,
    displacement: np.ndarray | None = None,
    step_factor: float = 1.0,
) -> ExplicitContact:
    """Set up penalty contact for an explicit run: surface pairs (CAD face ids) and rigid walls.

    ``mass`` (kg per node) and ``stable_dt`` (s, the element bound ``2 / omega_max`` without safety factor) are the
    solver's own values; without them they are computed from the mesh. ``held`` is the solver's constraint bit
    mask and ``displacement`` the displacement at t = 0 when it is not zero. Raises ``InputError`` with code
    ``initial_penetration`` when nodes start inside another surface and the options say to refuse that.
    """
    return ExplicitContact(mesh, materials, pairs, walls, device, dtype, options, mass, stable_dt, held, displacement, step_factor)
