"""Stress recovery on TET10 meshes: strain and stress at integration points, nodal values, strain energy.

Conventions (the results contract):

* Component order is xx, yy, zz, xy, yz, zx.
* Strain is the total strain, stored as tensor components (e_xy, not gamma_xy).
* Stress is computed from the total strain minus the thermal strain ``alpha * dT``.

Extrapolation to nodes. A linear field is fitted through the element's integration points in reference
coordinates and evaluated at the nodes. With the 4-point rule the fit is exact interpolation and its
corner rows are the CalculiX C3D10 matrix (1.92705 on the own point, -0.30902 on the others). A linear
fit is the right order for mechanical loads: the TET10 stress is then linear inside a straight-sided
element, so nothing is lost, and no value is invented beyond what four points can carry.

Thermal stress is the exception. With the default quadratic interpolation of the nodal temperatures the
thermal strain, and so the stress, has a quadratic part inside the element that four points cannot carry.
The nodal value is still the linear extrapolation of the integration-point stress, thermal part included,
which is what CalculiX writes (same mesh, every node held, quadratic temperature field: 7e-6). It is a
second-order value, not the pointwise ``C (strain - alpha dT)`` at the node: on a held block with a
quadratic temperature it is off by 13 %, 3.3 %, 0.8 % of ``E alpha dT`` at 2, 4, 8 elements along the
gradient, where the pointwise value is exact; with a free end, or on the thick cylinder with a radial
temperature difference, it is the nearer of the two (by 1.7 times and 1.3 times). In the extreme, a
temperature change that is zero at all four points of an element and not at its nodes gives no stress
there at all.

Averaging at shared nodes. Inside one body every node, corner or mid-edge, gets the plain mean of the
values that the elements sharing it extrapolate to it. This is what CalculiX 2.24 writes to the .frd file
for C3D10 (checked on the same mesh: integration-point stress agrees to 7e-8, nodal stress to 8e-6, which
is the print precision of the two files). At a node shared by several bodies the default (``by_body=True``)
takes that mean inside each body first and then the mean of the per-body values, so every body counts
once however many of its elements meet there; ``by_body=False`` counts every element equally, whatever
its body. ``patch_recover`` gives a more accurate nodal field for error estimation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh
from fea.fem.assembly import _in_order
from fea.fem.elemgeom import tet_geometry
from fea.fem.shape import TET10_NODES, tet10_shape, tet_rule

__all__ = [
    "BodyNodalField",
    "element_property",
    "element_strain_energy",
    "extrapolate_by_body",
    "extrapolate_to_nodes",
    "extrapolation_matrix",
    "linear_fit_matrix",
    "nodal_stress",
    "patch_recover",
    "strain_energy",
    "strain_stress_ip",
]

ThermalInterpolation = Literal["quadratic", "linear"]

#: Element-integration-point pairs mapped per chunk. 400k pairs keep the gradient arrays near 100 MB.
CHUNK_POINTS = 400_000
#: Threads the element chunks are computed on (measured at 211k elements: more than 4 does not help). The sums are made
#: on one thread, in element order, so the values are the same bit for bit whatever this number is.
RECOVERY_THREADS = 4
#: A patch needs this many sampling points before its 10-coefficient quadratic fit is used.
SPR_MIN_SAMPLES = 30
#: Smallest eigenvalue of a patch's normal matrix, relative to the largest, below which the fit is not used.
SPR_MIN_EIGENVALUE = 1e-10
#: ``BodyNodalField.source`` codes of ``patch_recover``.
SOURCE_AVERAGE, SOURCE_OWN_PATCH, SOURCE_NEIGHBOUR_PATCH = 0, 1, 2
#: How nodal temperatures are interpolated to integration points; "quadratic" uses the TET10 shape functions.
DEFAULT_THERMAL_INTERPOLATION: ThermalInterpolation = "quadratic"


# --------------------------------------------------------------------------- small helpers
def _for_chunks(n_tets: int, n_ip: int, work: Callable[[slice], Any], add: Callable[[Any], None] = lambda done: None) -> None:
    """``work(elements)`` for chunks of ``CHUNK_POINTS`` points, on a few threads; ``add(result)`` on this one, in element order."""
    _in_order(n_tets, work, add, threads=RECOVERY_THREADS, chunk_elements=max(1, CHUNK_POINTS // max(n_ip, 1)))


def _sum_rows(index: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """Rows of ``values`` summed by ``index`` into (n, k), in row order (``np.bincount`` for every column at once)."""
    gather = sp.csc_array((np.ones(len(index)), index, np.arange(len(index) + 1)), shape=(n, len(index)))
    return gather @ values


def _nodal_vectors(mesh: Mesh, u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    if u.shape == (mesh.n_dof,):
        return u.reshape(mesh.n_nodes, 3)
    if u.shape != (mesh.n_nodes, 3):
        raise InputError(f"displacement has shape {u.shape}; expected ({mesh.n_nodes}, 3) or ({mesh.n_dof},)", code="bad_shape")
    return u


def _ip_field(mesh: Mesh, ip_field: np.ndarray) -> np.ndarray:
    field = np.asarray(ip_field, dtype=np.float64)
    if field.ndim == 2:
        field = field[:, :, None]
    if field.ndim != 3 or field.shape[0] != mesh.n_tets:
        raise InputError(f"integration-point field has shape {np.shape(ip_field)}; expected ({mesh.n_tets}, n_ip[, k])", code="bad_shape")
    return field


def element_property(mesh: Mesh, materials: dict[int, Material], name: str) -> np.ndarray:
    """One material property per element, looked up through the element's body id."""
    bodies, inverse = np.unique(mesh.tet_body, return_inverse=True)
    missing = [int(b) for b in bodies if int(b) not in materials]
    if missing:
        raise InputError(f"no material for body id(s) {missing}", code="missing_material", hint="pass materials keyed by body id")
    values = [getattr(materials[int(b)], name) for b in bodies]
    unset = [int(b) for b, v in zip(bodies, values, strict=True) if v is None]
    if unset:
        raise InputError(f"material of body id(s) {unset} has no {name}", code=f"missing_{name}", hint=f"set {name} on the material")
    return np.asarray(values, dtype=np.float64)[inverse]


def _linear_basis(points: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(points)), points])


@cache
def _fit_pinv(n_ip: int) -> np.ndarray:
    points, _ = tet_rule(n_ip)
    return np.linalg.pinv(_linear_basis(points))  # (4, n_ip)


def linear_fit_matrix(n_ip: int, points: np.ndarray) -> np.ndarray:
    """Matrix (n_points, n_ip): fit a linear field through the integration points, evaluate it at ``points``.

    The fit is least squares in reference coordinates; with four integration points it is exact interpolation.
    A one-point rule gives a constant field.
    """
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if n_ip < 4:
        return np.full((len(points), n_ip), 1.0 / n_ip)
    return _linear_basis(points) @ _fit_pinv(n_ip)


@cache
def extrapolation_matrix(n_ip: int = 4) -> np.ndarray:
    """Matrix (10, n_ip) that takes integration-point values to the ten element nodes (read-only)."""
    matrix = linear_fit_matrix(n_ip, TET10_NODES)
    matrix.setflags(write=False)
    return matrix


# --------------------------------------------------------------------------- integration points
def _on_ip_chunks(
    mesh: Mesh,
    materials: dict[int, Material],
    u: np.ndarray,
    delta_t_nodal: np.ndarray | None,
    rule_points: int,
    thermal_interpolation: ThermalInterpolation,
    keep: Callable[[slice, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None], None],
) -> None:
    """Call ``keep(elements, strain, stress, wdet, thermal_strain)`` for every chunk, on a few threads at once."""
    u = _nodal_vectors(mesh, u)
    points, weights = tet_rule(rule_points)
    lam = element_property(mesh, materials, "lame_lambda")
    mu = element_property(mesh, materials, "shear_modulus")
    alpha = t_shape = None
    if delta_t_nodal is not None:
        delta_t_nodal = np.asarray(delta_t_nodal, dtype=np.float64)
        if delta_t_nodal.shape != (mesh.n_nodes,):
            raise InputError(f"delta_t_nodal has shape {delta_t_nodal.shape}; expected ({mesh.n_nodes},)", code="bad_shape")
        alpha = element_property(mesh, materials, "thermal_expansion")
        if thermal_interpolation == "quadratic":
            t_shape = tet10_shape(points)  # (nq, 10)
        elif thermal_interpolation == "linear":
            t_shape = np.column_stack([1.0 - points.sum(axis=1), points])  # (nq, 4), corner nodes only
        else:
            raise InputError(f"unknown thermal_interpolation '{thermal_interpolation}'", hint="use 'quadratic' or 'linear'")

    def work(sl: slice) -> None:
        tets = mesh.tets[sl]
        dN_dx, wdet, _ = tet_geometry(mesh.nodes, tets, points, weights)
        grad = np.einsum("eqaj,eai->eqij", dN_dx, u[tets], optimize=True)  # grad[e, q, i, j] = d u_i / d x_j
        strain = np.empty(grad.shape[:2] + (6,))
        strain[..., 0] = grad[..., 0, 0]
        strain[..., 1] = grad[..., 1, 1]
        strain[..., 2] = grad[..., 2, 2]
        strain[..., 3] = 0.5 * (grad[..., 0, 1] + grad[..., 1, 0])
        strain[..., 4] = 0.5 * (grad[..., 1, 2] + grad[..., 2, 1])
        strain[..., 5] = 0.5 * (grad[..., 2, 0] + grad[..., 0, 2])

        thermal = None
        trace = strain[..., 0] + strain[..., 1] + strain[..., 2]
        if alpha is not None:
            nodal_t = delta_t_nodal[tets[:, : t_shape.shape[1]]]
            thermal = alpha[sl, None] * (nodal_t @ t_shape.T)  # (ne, nq)
            trace = trace - 3.0 * thermal
        two_mu = 2.0 * mu[sl, None, None]
        stress = two_mu * strain
        stress[..., :3] += (lam[sl, None] * trace)[..., None]
        if thermal is not None:
            stress[..., :3] -= two_mu * thermal[..., None]
        keep(sl, strain, stress, wdet, thermal)

    _for_chunks(mesh.n_tets, len(weights), work)


def strain_stress_ip(
    mesh: Mesh,
    materials: dict[int, Material],
    u: np.ndarray,
    *,
    delta_t_nodal: np.ndarray | None = None,
    rule_points: int = 4,
    thermal_interpolation: ThermalInterpolation = DEFAULT_THERMAL_INTERPOLATION,
) -> tuple[np.ndarray, np.ndarray]:
    """Total strain and stress at the integration points, each (n_tets, n_ip, 6).

    Points are those of ``fea.fem.shape.tet_rule(rule_points)``, in that order. For the default four
    points that is (b, b, b), (a, b, b), (b, a, b), (b, b, a) with a = 0.5854, b = 0.1382 in reference
    coordinates: the CalculiX C3D10 order, and the order the geometric stiffness expects.
    """
    n_ip = len(tet_rule(rule_points)[1])
    strain_ip = np.empty((mesh.n_tets, n_ip, 6))
    stress_ip = np.empty((mesh.n_tets, n_ip, 6))

    def keep(sl: slice, strain: np.ndarray, stress: np.ndarray, *_: Any) -> None:
        strain_ip[sl] = strain
        stress_ip[sl] = stress

    _on_ip_chunks(mesh, materials, u, delta_t_nodal, rule_points, thermal_interpolation, keep)
    return strain_ip, stress_ip


def element_strain_energy(
    mesh: Mesh,
    materials: dict[int, Material],
    u: np.ndarray,
    *,
    delta_t_nodal: np.ndarray | None = None,
    rule_points: int = 4,
    thermal_interpolation: ThermalInterpolation = DEFAULT_THERMAL_INTERPOLATION,
) -> np.ndarray:
    """Elastic strain energy of each element in joules, (n_tets,): half of stress times mechanical strain.

    ``rule_points`` is this integral's own rule; its default is the stiffness rule, the energy the solve
    worked with. With a nodal temperature field the energy density is of degree four on a straight element
    and four points integrate degree two: the result is then fourth-order accurate, not exact. Pass 14, 15
    or 24 points for the exact integral of the interpolated fields (a held tetrahedron with 6 K at the
    corners and 1 K at the mid-edge nodes: 0 J with four points, the exact 5 J with fifteen). Neither is
    nearer in general: with a free end the four-point value is the nearer by four times.
    """
    energy = np.empty(mesh.n_tets)

    def keep(sl: slice, strain: np.ndarray, stress: np.ndarray, wdet: np.ndarray, thermal: np.ndarray | None) -> None:
        density = np.einsum("eqc,eqc->eq", stress[..., :3], strain[..., :3]) + 2.0 * np.einsum("eqc,eqc->eq", stress[..., 3:], strain[..., 3:])
        if thermal is not None:
            density -= thermal * stress[..., :3].sum(axis=2)
        energy[sl] = 0.5 * np.einsum("eq,eq->e", wdet, density)

    _on_ip_chunks(mesh, materials, u, delta_t_nodal, rule_points, thermal_interpolation, keep)
    return energy


def strain_energy(
    mesh: Mesh,
    materials: dict[int, Material],
    u: np.ndarray,
    *,
    delta_t_nodal: np.ndarray | None = None,
    rule_points: int = 4,
    thermal_interpolation: ThermalInterpolation = DEFAULT_THERMAL_INTERPOLATION,
) -> float:
    """Total elastic strain energy in joules; equals 0.5 u.K.u when K uses the same rule and dT is zero."""
    return float(
        element_strain_energy(
            mesh, materials, u, delta_t_nodal=delta_t_nodal, rule_points=rule_points, thermal_interpolation=thermal_interpolation
        ).sum()
    )


# --------------------------------------------------------------------------- nodal values
@dataclass(frozen=True, eq=False)
class BodyNodalField:
    """Nodal values kept separate for each body, so nothing is averaged across a material interface.

    A row ("slot") is one (node, body) pair. A node inside one body has one row; a node shared by two
    bodies has two.
    """

    values: np.ndarray  # (n_slots, k)
    slot_node: np.ndarray  # (n_slots,) node index of each row
    slot_body: np.ndarray  # (n_slots,) body id of each row; 0 when the bodies were merged
    tet_slots: np.ndarray  # (n_tets, 10) row of each element node
    n_nodes: int
    #: (n_slots,) where each row came from: one of the ``SOURCE_*`` codes; ``None`` means plain averaging.
    source: np.ndarray | None = None

    def for_body(self, body_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Node indices and values, (n,) and (n, k), of one body."""
        rows = np.flatnonzero(self.slot_body == body_id)
        return self.slot_node[rows], self.values[rows]

    def element_values(self, elements: slice | np.ndarray = slice(None)) -> np.ndarray:
        """Values at the ten nodes of the given elements, (n, 10, k)."""
        return self.values[self.tet_slots[elements]]

    def node_average(self) -> np.ndarray:
        """One value per node, (n_nodes, k): the mean over the bodies that touch it; NaN at unused nodes."""
        count = np.bincount(self.slot_node, minlength=self.n_nodes)
        out = np.full((self.n_nodes, self.values.shape[1]), np.nan)
        used = count > 0
        for j in range(self.values.shape[1]):
            total = np.bincount(self.slot_node, weights=self.values[:, j], minlength=self.n_nodes)
            out[used, j] = total[used] / count[used]
        return out


def _slots(mesh: Mesh, by_body: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Number the (node, body) pairs: ``(tet_slots, slot_node, slot_body)``."""
    n = mesh.n_nodes
    bodies = np.unique(mesh.tet_body) if by_body else np.zeros(1, dtype=np.int32)
    if len(bodies) <= 1:
        used = np.zeros(n, dtype=bool)
        used[mesh.tets] = True
        slot_node = np.flatnonzero(used)
        if len(slot_node) == n:
            tet_slots = mesh.tets.astype(np.int64)
        else:
            tet_slots = (np.cumsum(used) - 1)[mesh.tets]
        return tet_slots, slot_node, np.full(len(slot_node), bodies[0] if len(bodies) else 0, dtype=np.int32)
    body_index = np.searchsorted(bodies, mesh.tet_body).astype(np.int64)
    keys, inverse = np.unique(body_index[:, None] * n + mesh.tets, return_inverse=True)
    return inverse.reshape(mesh.tets.shape), keys % n, bodies[keys // n]


def _extrapolate(mesh: Mesh, field: np.ndarray, slots: tuple[np.ndarray, np.ndarray, np.ndarray]) -> BodyNodalField:
    tet_slots, slot_node, slot_body = slots
    n_tets, n_ip, k = field.shape
    n_slots = len(slot_node)
    matrix = extrapolation_matrix(n_ip)
    total = np.zeros((n_slots, k))
    count = np.zeros(n_slots)

    def work(sl: slice) -> tuple[np.ndarray, np.ndarray]:
        index = tet_slots[sl].ravel()
        local = np.einsum("an,enk->eak", matrix, field[sl], optimize=True).reshape(-1, k)
        return np.bincount(index, minlength=n_slots), _sum_rows(index, local, n_slots)

    def add(done: tuple[np.ndarray, np.ndarray]) -> None:
        nonlocal count, total
        count += done[0]
        total += done[1]

    _for_chunks(n_tets, 10, work, add)
    values = total / np.maximum(count, 1.0)[:, None]
    return BodyNodalField(values=values, slot_node=slot_node, slot_body=slot_body, tet_slots=tet_slots, n_nodes=mesh.n_nodes)


def extrapolate_by_body(mesh: Mesh, ip_field: np.ndarray, *, by_body: bool = True) -> BodyNodalField:
    """Extrapolate integration-point values to nodes and average inside each body (the per-body variant)."""
    return _extrapolate(mesh, _ip_field(mesh, ip_field), _slots(mesh, by_body))


def extrapolate_to_nodes(mesh: Mesh, ip_field: np.ndarray, *, by_body: bool = True) -> np.ndarray:
    """Extrapolate integration-point values (n_tets, n_ip[, k]) to nodes and average: (n_nodes[, k]).

    With ``by_body=True`` the average is taken inside each body first; a node on a material interface then
    gets the mean of its per-body values. Use ``extrapolate_by_body`` to keep the per-body values apart.
    With ``by_body=False`` every element at a node counts equally, whatever its body. Unused nodes get NaN.
    """
    out = extrapolate_by_body(mesh, ip_field, by_body=by_body).node_average()
    return out[:, 0] if np.ndim(ip_field) == 2 else out


def nodal_stress(
    mesh: Mesh,
    materials: dict[int, Material],
    u: np.ndarray,
    *,
    delta_t_nodal: np.ndarray | None = None,
    rule_points: int = 4,
    by_body: bool = True,
    thermal_interpolation: ThermalInterpolation = DEFAULT_THERMAL_INTERPOLATION,
) -> tuple[np.ndarray, np.ndarray]:
    """Nodal stress and nodal total strain, each (n_nodes, 6), from a displacement field.

    Both are linear extrapolations of the integration-point values (see the module text for what that means
    for the thermal part of the stress); a node shared by several bodies gets the mean of its per-body values.
    """
    strain_ip, stress_ip = strain_stress_ip(
        mesh, materials, u, delta_t_nodal=delta_t_nodal, rule_points=rule_points, thermal_interpolation=thermal_interpolation
    )
    slots = _slots(mesh, by_body)
    stress = _extrapolate(mesh, stress_ip, slots).node_average()
    strain = _extrapolate(mesh, strain_ip, slots).node_average()
    return stress, strain


# --------------------------------------------------------------------------- patch recovery
def _quadratic_basis(d: np.ndarray) -> np.ndarray:
    """Complete quadratic in three variables at offsets ``d`` (..., 3): returns (..., 10)."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([np.ones_like(x), x, y, z, x * x, y * y, z * z, x * y, y * z, z * x], axis=-1)


def patch_recover(mesh: Mesh, ip_field: np.ndarray, *, by_body: bool = True) -> BodyNodalField:
    """Superconvergent patch recovery (Zienkiewicz-Zhu 1992): a smoother nodal field for error estimation.

    Around every corner node a complete quadratic is fitted, by least squares, through the integration
    points of the elements that share the node (inside one body). The node takes the fit's value there;
    a mid-edge node takes the mean of the fits of its two end corners. A corner whose patch is too small
    or ill-conditioned (``SPR_MIN_SAMPLES``, ``SPR_MIN_EIGENVALUE``) borrows the fits of the neighbouring
    corners, and falls back to the plain average when it has none. ``source`` records which was used.
    """
    field = _ip_field(mesh, ip_field)
    n_tets, n_ip, k = field.shape
    slots = _slots(mesh, by_body)
    tet_slots, slot_node, slot_body = slots
    n_slots = len(slot_node)
    shape = tet10_shape(tet_rule(n_ip)[0])  # (n_ip, 10)

    # corner slots get a compact patch number
    corner_slots = np.unique(tet_slots[:, :4])
    n_patch = len(corner_slots)
    patch_of_slot = np.full(n_slots, -1, dtype=np.int64)
    patch_of_slot[corner_slots] = np.arange(n_patch)
    tet_patch = patch_of_slot[tet_slots[:, :4]]  # (n_tets, 4)
    centre = mesh.nodes[slot_node[corner_slots]]  # (n_patch, 3)

    # length scale of each patch: the longest element edge around its node
    corners = mesh.nodes[mesh.tets[:, :4]]
    edge = np.linalg.norm(corners[:, TET_EDGES[:, 0]] - corners[:, TET_EDGES[:, 1]], axis=2).max(axis=1)
    scale = np.zeros(n_patch)
    np.maximum.at(scale, tet_patch.ravel(), np.repeat(edge, 4))

    iu, ju = np.triu_indices(10)
    normal = np.zeros((n_patch, len(iu)))
    rhs = np.zeros((n_patch, 10, k))
    samples = np.zeros(n_patch)

    def work(sl: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        patch = tet_patch[sl]  # (ne, 4)
        xq = np.einsum("qa,eai->eqi", shape, mesh.nodes[mesh.tets[sl]])  # (ne, n_ip, 3)
        basis = _quadratic_basis((xq[:, None] - centre[patch][:, :, None]) / scale[patch][:, :, None, None])  # (ne, 4, n_ip, 10)
        index = patch.ravel()
        # plain einsum, not matmul: millions of 10 x 4 BLAS calls queue at the library's lock when several threads make them
        products = np.einsum("epqi,epqj->epij", basis, basis)[:, :, iu, ju].reshape(-1, len(iu))
        moments = np.einsum("epqi,eqk->epik", basis, field[sl]).reshape(-1, 10 * k)
        return np.bincount(index, minlength=n_patch), _sum_rows(index, products, n_patch), _sum_rows(index, moments, n_patch)

    def add(done: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        nonlocal samples, normal, rhs
        samples += done[0] * n_ip
        normal += done[1]
        rhs += done[2].reshape(n_patch, 10, k)

    _for_chunks(n_tets, 4 * n_ip, work, add)

    matrix = np.zeros((n_patch, 10, 10))
    matrix[:, iu, ju] = normal
    matrix[:, ju, iu] = normal
    eig = np.linalg.eigvalsh(matrix)
    strong = (samples >= SPR_MIN_SAMPLES) & (eig[:, 0] >= SPR_MIN_EIGENVALUE * eig[:, -1])
    coef = np.zeros((n_patch, 10, k))
    coef[strong] = np.linalg.solve(matrix[strong], rhs[strong])

    values = np.zeros((n_slots, k))
    source = np.full(n_slots, SOURCE_AVERAGE, dtype=np.int8)
    values[corner_slots[strong]] = coef[strong, 0]
    source[corner_slots[strong]] = SOURCE_OWN_PATCH

    def fit_at(patch: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Value of the fits of the given patches at points ``x``."""
        return np.einsum("ni,nik->nk", _quadratic_basis((x - centre[patch]) / scale[patch][:, None]), coef[patch])

    # mid-edge rows: the mean of the fits of the two end corners (those that have a usable fit)
    ends = np.empty((n_slots, 2), dtype=np.int64)
    ends[tet_slots[:, 4:], 0] = tet_slots[:, TET_EDGES[:, 0]]
    ends[tet_slots[:, 4:], 1] = tet_slots[:, TET_EDGES[:, 1]]
    mid_rows = np.flatnonzero(patch_of_slot < 0)
    step = max(1, CHUNK_POINTS // 2)
    for start in range(0, len(mid_rows), step):
        rows = mid_rows[start : start + step]
        x = mesh.nodes[slot_node[rows]]
        total = np.zeros((len(rows), k))
        count = np.zeros(len(rows))
        for side in range(2):
            patch = patch_of_slot[ends[rows, side]]
            ok = strong[patch]
            total[ok] += fit_at(patch[ok], x[ok])
            count[ok] += 1.0
        got = count > 0
        values[rows[got]] = total[got] / count[got, None]
        source[rows[got]] = SOURCE_OWN_PATCH

    # rows still empty: borrow the fits of every usable corner of the elements around them
    missing = np.flatnonzero(source == SOURCE_AVERAGE)
    if len(missing):
        compact = np.full(n_slots, -1, dtype=np.int64)
        compact[missing] = np.arange(len(missing))
        elements = np.flatnonzero((compact[tet_slots] >= 0).any(axis=1))
        total = np.zeros((len(missing), k))
        count = np.zeros(len(missing))
        step = max(1, CHUNK_POINTS // 40)
        for start in range(0, len(elements), step):
            el = elements[start : start + step]
            rows = np.broadcast_to(compact[tet_slots[el]][:, :, None], (len(el), 10, 4))
            patch = np.broadcast_to(tet_patch[el][:, None, :], (len(el), 10, 4))
            keep = (rows >= 0) & strong[patch]
            x = np.broadcast_to(mesh.nodes[mesh.tets[el]][:, :, None, :], (len(el), 10, 4, 3))[keep]
            rows, fitted = rows[keep], fit_at(patch[keep], x)
            count += np.bincount(rows, minlength=len(missing))
            for j in range(k):
                total[:, j] += np.bincount(rows, weights=fitted[:, j], minlength=len(missing))
        got = count > 0
        values[missing[got]] = total[got] / count[got, None]
        source[missing[got]] = SOURCE_NEIGHBOUR_PATCH
        missing = missing[~got]
    if len(missing):
        values[missing] = _extrapolate(mesh, field, slots).values[missing]
    return BodyNodalField(values=values, slot_node=slot_node, slot_body=slot_body, tet_slots=tet_slots, n_nodes=mesh.n_nodes, source=source)
