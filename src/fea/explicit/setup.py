"""What an explicit run needs before the first step, computed once on the CPU in float64.

Reference geometry at the four integration points, the lumped (HRZ) mass, the per-element frequency
bound that sets the stable time step, and the node-to-element list used for deterministic assembly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fea.core.errors import InputError, MeshError
from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh
from fea.fem.shape import tet10_grad, tet10_shape, tet_rule, tet_rule_degree

#: Elements handled per NumPy batch while building the setup arrays (bounds memory to a few hundred MB).
SETUP_CHUNK_ELEMENTS = 20_000

#: A mid-edge node closer to its edge midpoint than this fraction of the edge length counts as straight.
STRAIGHT_EDGE_TOLERANCE = 1e-12

#: Rows and columns of the six stored entries of a symmetric 3 x 3 matrix: xx, yy, zz, xy, yz, zx (as in the kernels).
MOMENT_ROWS = (0, 1, 2, 0, 1, 0)
MOMENT_COLS = (0, 1, 2, 1, 2, 2)

#: The element frequency bound is the Schatten norm of this order of the mass-scaled element stiffness.
#: It is an upper bound on the largest eigenvalue for every even order; order 16 is within a few
#: percent of the exact value (measured, see tests) and needs three small matrix products per element.
FREQUENCY_BOUND_ORDER = 16


@dataclass(eq=False)
class ReferenceData:
    """Arrays in the reference configuration, float64, in mesh element and node order."""

    jinv_t: np.ndarray  # (ne, 4, 3, 3) transpose of the inverse Jacobian: grad_X N_a = jinv_t @ dN_a/dxi
    wdet: np.ndarray  # (ne, 4) quadrature weight times Jacobian determinant
    volume: np.ndarray  # (ne,)
    mass_elem: np.ndarray  # (ne, 10) each element's share of its nodes' lumped mass, after mass scaling
    mass_node: np.ndarray  # (nn,)
    omega2: np.ndarray  # (ne,) upper bound on the element's largest squared frequency [1/s^2]
    trace_ref: np.ndarray  # (ne,) the cheap trace bound in the reference configuration [1/s^2]
    #: (ne,) largest eigenvalue of the gradient moment in the reference configuration [1/s^2]: what the GPU
    #: re-evaluates every step, scaled by ``omega2 / moment_ref`` (see ``gradient_moment``)
    moment_ref: np.ndarray
    moment_q: np.ndarray  # (ne, 4, 6) sum_a grad N_a (x) grad N_a / m_a at each integration point, after mass scaling
    adj_offset: np.ndarray  # (nn + 1,) int32, CSR offsets of the node-to-element list
    adj_slot: np.ndarray  # (10 ne,) int32, element * 10 + local node, sorted by node then element
    mass_added: float  # kg added by mass scaling (0 when off)
    scaled_elements: int  # number of elements whose density was scaled up


def _jacobian(x: np.ndarray, dn: np.ndarray) -> np.ndarray:
    """``J[e, q, i, k] = d x_i / d xi_k`` from element coordinates (ne, 10, 3) and dN/dxi (nq, 10, 3)."""
    return np.tensordot(x, dn, axes=([1], [1])).transpose(0, 2, 1, 3)


def _components(j: np.ndarray) -> np.ndarray:
    """The nine entries of (..., 3, 3) matrices as nine contiguous arrays, shape (9, ...)."""
    return np.ascontiguousarray(np.moveaxis(j.reshape(j.shape[:-2] + (9,)), -1, 0))


def _det3(c: np.ndarray) -> np.ndarray:
    """Determinant from ``_components`` (written out: much faster than LAPACK for small matrices)."""
    return c[0] * (c[4] * c[8] - c[5] * c[7]) - c[1] * (c[3] * c[8] - c[5] * c[6]) + c[2] * (c[3] * c[7] - c[4] * c[6])


def _inverse_transpose3(c: np.ndarray, det: np.ndarray) -> np.ndarray:
    """Inverse transpose from ``_components``: the cofactor matrix over the determinant, shape (..., 3, 3)."""
    out = np.empty(det.shape + (3, 3))
    for r in range(3):
        r1, r2 = (r + 1) % 3, (r + 2) % 3
        for k in range(3):
            k1, k2 = (k + 1) % 3, (k + 2) % 3
            out[..., r, k] = (c[3 * r1 + k1] * c[3 * r2 + k2] - c[3 * r1 + k2] * c[3 * r2 + k1]) / det
    return out


def reference_geometry(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-transpose Jacobians and weights at the four integration points of every element."""
    points, weights = tet_rule(4)
    dn = tet10_grad(points)  # (4, 10, 3)
    ne = mesh.n_tets
    jinv_t = np.empty((ne, 4, 3, 3))
    wdet = np.empty((ne, 4))
    for start in range(0, ne, SETUP_CHUNK_ELEMENTS):
        sl = slice(start, min(start + SETUP_CHUNK_ELEMENTS, ne))
        with np.errstate(invalid="ignore", over="ignore"):  # coordinates that are not finite are reported below, not warned about
            comp = _components(_jacobian(mesh.nodes[mesh.tets[sl]], dn))
            det = _det3(comp)
        if det.size and not det.min() > 0.0:  # written so that a NaN fails the test too
            nonfinite = int((~np.isfinite(det)).any(axis=1).sum())
            inverted = int((det <= 0.0).any(axis=1).sum())
            if nonfinite:
                also = f"; {inverted} more have a non-positive Jacobian" if inverted else ""
                raise MeshError(f"{nonfinite} elements have a Jacobian that is not finite{also}", code="nonfinite_geometry",
                                hint="a node coordinate is NaN or infinite")
            raise MeshError(f"{inverted} elements have a non-positive Jacobian", code="inverted_elements")
        jinv_t[sl] = _inverse_transpose3(comp, det)
        wdet[sl] = det * weights[None, :]
    return jinv_t, wdet


def element_density(mesh: Mesh, materials: dict[int, Material]) -> np.ndarray:
    """Density of every element from its body's material."""
    rho = np.empty(mesh.n_tets)
    for body in mesh.body_ids():
        if int(body) not in materials:
            raise InputError(f"no material was given for body {int(body)}", hint="materials is a dict keyed by body id")
        rho[mesh.tet_body == body] = materials[int(body)].density
    return rho


def hrz_element_mass(mesh: Mesh, density: np.ndarray) -> np.ndarray:
    """HRZ-lumped nodal masses of every element, shape (ne, 10); every entry is positive.

    The diagonal of the consistent mass matrix is scaled so that it sums to the element mass
    (Hinton, Rock and Zienkiewicz 1976). On a straight-sided element this gives 1/36 of the element
    mass at each corner and 4/27 at each mid-edge node. Row-sum lumping would give -1/20 at the corners.
    """
    x = mesh.nodes[mesh.tets]  # (ne, 10, 3)
    corners = x[:, TET_EDGES]  # (ne, 6, 2, 3)
    offset = np.abs(x[:, 4:] - corners.mean(axis=2)).max(axis=(1, 2))
    edge = np.abs(corners[:, :, 1] - corners[:, :, 0]).max(axis=(1, 2))
    curved = np.flatnonzero(offset > STRAIGHT_EDGE_TOLERANCE * edge)
    out = np.empty((mesh.n_tets, 10))
    out[:, :4] = (density * mesh.corner_volumes() / 36.0)[:, None]
    out[:, 4:] = 4.0 * out[:, :1] * (36.0 / 27.0)
    if curved.size:
        points, weights = tet_rule_degree(6)  # N_a^2 is degree 4; a curved Jacobian adds up to 3 more
        shape2 = tet10_shape(points) ** 2  # (nq, 10), never negative, so the masses are positive
        dn = tet10_grad(points)
        for start in range(0, curved.size, SETUP_CHUNK_ELEMENTS):
            idx = curved[start : start + SETUP_CHUNK_ELEMENTS]
            wdet = _det3(_components(_jacobian(x[idx], dn))) * weights[None, :]
            diag = wdet @ shape2  # (n, 10) integral of N_a^2
            out[idx] = diag * (density[idx] * wdet.sum(axis=1) / diag.sum(axis=1))[:, None]
    return out


def lame_per_element(mesh: Mesh, materials: dict[int, Material]) -> tuple[np.ndarray, np.ndarray]:
    """Lame's first parameter and the shear modulus of every element."""
    lam = np.empty(mesh.n_tets)
    mu = np.empty(mesh.n_tets)
    for body in mesh.body_ids():
        sel = mesh.tet_body == body
        lam[sel] = materials[int(body)].lame_lambda
        mu[sel] = materials[int(body)].shear_modulus
    return lam, mu


def element_frequency_bounds(
    jinv_t: np.ndarray, wdet: np.ndarray, mass_elem: np.ndarray, lam: np.ndarray, mu: np.ndarray, *,
    exact: bool = False, xp=np,
) -> tuple[np.ndarray, np.ndarray]:
    """Upper bounds on each element's largest squared natural frequency, linear elasticity.

    Returns ``(omega2, trace)``. ``omega2`` bounds the largest eigenvalue of the 30 x 30 element
    stiffness (four-point rule) against the element's lumped masses: the Schatten norm of order
    ``FREQUENCY_BOUND_ORDER``, or the exact eigenvalue with ``exact=True`` (slow, for checks).
    The largest frequency of the assembled mesh cannot exceed the largest element value.
    ``trace`` is the looser bound ``(lambda + 2 mu) sum_q w_q sum_a |grad N_a|^2 / m_a`` (kept for
    comparison; the per-step estimate of the kernels is built from ``gradient_moment``).
    ``xp`` is NumPy, or CuPy to run the small matrix products on the GPU (same arithmetic, float64).
    """
    points, _ = tet_rule(4)
    dn = xp.asarray(tet10_grad(points))
    ne = len(wdet)
    omega2 = np.empty(ne)
    trace = np.empty(ne)
    eye = xp.eye(3)

    def host(a):
        return a.get() if hasattr(a, "get") else a

    for start in range(0, ne, SETUP_CHUNK_ELEMENTS):
        sl = slice(start, min(start + SETUP_CHUNK_ELEMENTS, ne))
        w, la, m2, me = (xp.asarray(a[sl]) for a in (wdet, lam, mu, mass_elem))
        n = len(w)
        flat = xp.einsum("eqik,qak->eqai", xp.asarray(jinv_t[sl]), dn).reshape(n, 4, 30)  # physical gradients
        # K[a i, b j] = sum_q w (lam g_ai g_bj + mu g_aj g_bi + mu delta_ij g_a . g_b)
        gg = (xp.swapaxes(flat, 1, 2) @ (flat * w[:, :, None])).reshape(n, 10, 3, 10, 3)
        k = la[:, None, None, None, None] * gg + m2[:, None, None, None, None] * xp.swapaxes(gg, 2, 4)
        dots = xp.einsum("eaibi->eab", gg)
        k += m2[:, None, None, None, None] * dots[:, :, None, :, None] * eye[None, None, :, None, :]
        scale = 1.0 / xp.sqrt(xp.repeat(me, 3, axis=1))  # (n, 30)
        kt = k.reshape(n, 30, 30) * scale[:, :, None] * scale[:, None, :]
        trace[sl] = host((la + 2.0 * m2) * xp.einsum("eaa,ea->e", dots, 1.0 / me))
        if exact:
            omega2[sl] = host(xp.linalg.eigvalsh(kt)[:, -1])
            continue
        norm = xp.einsum("eaa->e", kt)  # the trace bounds the largest eigenvalue, so powers stay <= 1
        p = kt / norm[:, None, None]
        order = 2
        while order < FREQUENCY_BOUND_ORDER:
            p = p @ p
            order *= 2
        omega2[sl] = host(norm * xp.einsum("eab,eab->e", p, p) ** (1.0 / FREQUENCY_BOUND_ORDER))
    return omega2, trace


def _largest_eigenvalue(a, xp=np):
    """Largest eigenvalue of symmetric 3 x 3 matrices, shape (..., 3, 3): the trigonometric closed form."""
    q = (a[..., 0, 0] + a[..., 1, 1] + a[..., 2, 2]) / 3.0
    b = a - q[..., None, None] * xp.eye(3)
    p = xp.sqrt(xp.einsum("...ij,...ij->...", b, b) / 6.0)
    b = b / xp.where(p > 0.0, p, 1.0)[..., None, None]
    det = (b[..., 0, 0] * (b[..., 1, 1] * b[..., 2, 2] - b[..., 1, 2] * b[..., 2, 1])
           - b[..., 0, 1] * (b[..., 1, 0] * b[..., 2, 2] - b[..., 1, 2] * b[..., 2, 0])
           + b[..., 0, 2] * (b[..., 1, 0] * b[..., 2, 1] - b[..., 1, 1] * b[..., 2, 0]))
    return q + 2.0 * p * xp.cos(xp.arccos(xp.clip(det / 2.0, -1.0, 1.0)) / 3.0)


def gradient_moment(
    jinv_t: np.ndarray, wdet: np.ndarray, mass_elem: np.ndarray, lam: np.ndarray, mu: np.ndarray, *, xp=np
) -> tuple[np.ndarray, np.ndarray]:
    """What the per-step estimate of the stable step is built from: ``(largest, sums)``.

    ``sums[e, q]`` is the symmetric 3 x 3 matrix ``sum_a grad N_a (x) grad N_a / m_a`` at integration point
    ``q`` in the order (xx, yy, zz, xy, yz, zx), in 1/(kg m^2): how steep the shape functions are in each
    direction, against the nodal masses. ``largest[e]`` is the largest eigenvalue of
    ``(lambda + 2 mu) sum_q w_q sums[e, q]`` in 1/s^2.

    That eigenvalue follows the thinnest direction of an element, which is what limits the step when an
    element is flattened or sheared; the trace of the same matrix (the estimate used before) adds the three
    directions and overstates the step of a flattened element by up to 35 % (measured). The GPU kernel
    evaluates the matrix with the current gradients, ``F^-T sums F^-1``, every step.
    """
    points, _ = tet_rule(4)
    dn = xp.asarray(tet10_grad(points))
    ne = len(wdet)
    largest = np.empty(ne)
    sums = np.empty((ne, 4, 6))

    def host(a):
        return a.get() if hasattr(a, "get") else a

    for start in range(0, ne, SETUP_CHUNK_ELEMENTS):
        sl = slice(start, min(start + SETUP_CHUNK_ELEMENTS, ne))
        w, wave, me = xp.asarray(wdet[sl]), xp.asarray(lam[sl] + 2.0 * mu[sl]), xp.asarray(mass_elem[sl])
        g = xp.einsum("eqik,qak->eqai", xp.asarray(jinv_t[sl]), dn) / xp.sqrt(me)[:, None, :, None]  # (n, 4, 10, 3)
        s = xp.swapaxes(g, 2, 3) @ g  # (n, 4, 3, 3)
        largest[sl] = host(_largest_eigenvalue(wave[:, None, None] * xp.einsum("eq,eqij->eij", w, s), xp))
        sums[sl] = host(s[:, :, MOMENT_ROWS, MOMENT_COLS])
    return largest, sums


def part_labels(mesh: Mesh) -> tuple[int, np.ndarray]:
    """Number of groups of elements that share no node with the others, and the group of every node."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    first = np.repeat(mesh.tets[:, 0], 9)
    graph = coo_matrix((np.ones(first.size, dtype=np.int8), (first, mesh.tets[:, 1:].ravel())), shape=(mesh.n_nodes, mesh.n_nodes))
    count, label = connected_components(graph, directed=False)
    used = np.unique(label[mesh.tets[:, 0]])  # a node no element uses is a group of its own: not a part
    renumber = np.full(count, -1, dtype=np.int64)
    renumber[used] = np.arange(used.size)
    return int(used.size), renumber[label]


def node_adjacency(tets: np.ndarray, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """CSR list of the (element, local node) slots that touch each node, in a fixed order."""
    flat = tets.reshape(-1).astype(np.int64)
    order = np.argsort(flat, kind="stable")  # stable: slots of one node stay in element order
    counts = np.bincount(flat, minlength=n_nodes)
    offset = np.zeros(n_nodes + 1, dtype=np.int32)
    np.cumsum(counts, out=offset[1:])
    return offset, order.astype(np.int32)


def build_reference(
    mesh: Mesh, materials: dict[int, Material], *, mass_scaling_dt: float | None = None, dt_factor: float = 1.0, xp=np
) -> ReferenceData:
    """Assemble every reference array. ``dt_factor`` is the factor between ``2 / omega`` and the step used.

    With ``mass_scaling_dt`` the density of every element whose usable step is below that value is
    scaled up until it reaches it; the added mass is returned, never hidden.
    """
    if mesh.n_tets == 0:
        raise InputError("the mesh has no elements")
    jinv_t, wdet = reference_geometry(mesh)
    density = element_density(mesh, materials)
    mass_elem = hrz_element_mass(mesh, density)
    lam, mu = lame_per_element(mesh, materials)
    omega2, trace = element_frequency_bounds(jinv_t, wdet, mass_elem, lam, mu, xp=xp)
    mass_added, scaled = 0.0, 0
    if mass_scaling_dt is not None:
        if mass_scaling_dt <= 0:
            raise InputError("mass_scaling_dt must be positive")
        dt_elem = dt_factor * 2.0 / np.sqrt(omega2)
        factor = np.maximum(1.0, (mass_scaling_dt / dt_elem) ** 2)
        scaled = int((factor > 1.0).sum())
        mass_added = float(((factor - 1.0) * mass_elem.sum(axis=1)).sum())
        mass_elem = mass_elem * factor[:, None]
        omega2 = omega2 / factor
        trace = trace / factor
    moment, moment_q = gradient_moment(jinv_t, wdet, mass_elem, lam, mu, xp=xp)  # after mass scaling: it uses the scaled masses
    mass_node = np.bincount(mesh.tets.reshape(-1), weights=mass_elem.reshape(-1), minlength=mesh.n_nodes)
    if mass_node.min() <= 0.0:
        raise MeshError("some nodes belong to no element, so they have no mass", code="orphan_nodes")
    adj_offset, adj_slot = node_adjacency(mesh.tets, mesh.n_nodes)
    return ReferenceData(
        jinv_t=jinv_t, wdet=wdet, volume=wdet.sum(axis=1), mass_elem=mass_elem, mass_node=mass_node, omega2=omega2,
        trace_ref=trace, moment_ref=moment, moment_q=moment_q, adj_offset=adj_offset, adj_slot=adj_slot, mass_added=mass_added, scaled_elements=scaled,
    )


def lumped_mass(mesh: Mesh, materials: dict[int, Material]) -> np.ndarray:
    """HRZ-lumped nodal masses in kg, shape (n_nodes,)."""
    mass_elem = hrz_element_mass(mesh, element_density(mesh, materials))
    return np.bincount(mesh.tets.reshape(-1), weights=mass_elem.reshape(-1), minlength=mesh.n_nodes)


def stable_time_step(mesh: Mesh, materials: dict[int, Material], *, exact_elements: bool = False) -> float:
    """The element-by-element bound ``2 / max_e omega_e`` on the central-difference step: undamped, no safety factor."""
    jinv_t, wdet = reference_geometry(mesh)
    mass_elem = hrz_element_mass(mesh, element_density(mesh, materials))
    lam, mu = lame_per_element(mesh, materials)
    omega2, _ = element_frequency_bounds(jinv_t, wdet, mass_elem, lam, mu, exact=exact_elements)
    return float(2.0 / np.sqrt(omega2.max()))
