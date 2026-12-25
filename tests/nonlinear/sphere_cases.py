"""A thick sphere under internal pressure, loaded past yield and unloaded: closed form and mesh. This file holds no tests.

Section 5 of research/synthesis/stream-1-load-history-design.md. Small strain, von Mises, linear isotropic hardening
``sigma_y = Y + H peeq``. By symmetry the only shear measure is ``q = sigma_t - sigma_r``, the direction of the deviator never
changes while the pressure rises, and von Mises and Tresca agree, so the state is known in closed form. Nothing here uses
``fea.nonlinear``.

The mesh is one octant. ``INNER`` and ``OUTER`` are the spherical faces, ``PLANES`` the flat cut faces x = 0, y = 0 and z = 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh, boundary_tris
from fea.core.testing import tet4_to_tet10
from fea.fem.shape import tet10_shape, tet_rule

INNER, OUTER = 1, 2
PLANES = (3, 4, 5)


@dataclass(frozen=True)
class Sphere:
    """The problem and its answer. The plastic zone at the peak reaches the radius ``c``, which gives the pressure."""

    a: float = 0.010  # m, inner radius
    b: float = 0.020  # m, outer radius
    c: float = 0.013  # m, radius of the plastic zone at the peak
    E: float = 200e9
    nu: float = 0.3
    Y: float = 250e6
    H: float = 0.0  # Pa, d(yield stress) / d(equivalent plastic strain)

    @property
    def material(self) -> Material:
        curve = {"yield_strength": self.Y} if self.H == 0.0 else {"plastic_curve": [(self.Y, 0.0), (self.Y + self.H, 1.0)]}
        return Material(name="sphere", youngs_modulus=self.E, poisson_ratio=self.nu, density=7800.0, **curve)

    @property
    def beta(self) -> float:
        k = 2.0 * (1.0 - self.nu)
        return k * self.Y / (self.E + k * self.H)

    @property
    def pressure(self) -> float:
        """The pressure at which the plastic zone reaches ``c``."""
        y, hb, x = self.Y, self.H * self.beta, (self.c / self.a) ** 3
        return 2.0 * (y - hb) * np.log(self.c / self.a) + 2.0 * hb / 3.0 * (x - 1.0) + 2.0 * y / 3.0 * (1.0 - (self.c / self.b) ** 3)

    @property
    def first_yield(self) -> float:
        return 2.0 * self.Y / 3.0 * (1.0 - (self.a / self.b) ** 3)

    @property
    def collapse(self) -> float:
        """The limit pressure without hardening."""
        return 2.0 * self.Y * float(np.log(self.b / self.a))

    @property
    def reverse_yield_share(self) -> float:
        """1 when the bore just yields the other way at zero pressure; the closed form for the unloaded state holds up to there."""
        q_bore = self.Y + self.H * float(self.loaded(self.a)["peeq"])
        return 1.5 * self.pressure * self.b**3 / (self.b**3 - self.a**3) / (2.0 * q_bore)

    def loaded(self, r) -> dict[str, np.ndarray]:
        """``radial`` and ``hoop`` stress, ``peeq`` and the radial displacement ``u`` at the radii ``r``, at the peak."""
        r = np.asarray(r, dtype=np.float64)
        y, hb, x = self.Y, self.H * self.beta, (self.c / r) ** 3
        inside = r < self.c
        peeq = np.where(inside, self.beta * (x - 1.0), 0.0)
        q = np.where(inside, y + self.H * peeq, y * x)
        elastic = -2.0 * y / 3.0 * (self.c / self.b) ** 3 * ((self.b / r) ** 3 - 1.0)
        plastic = (-self.pressure + 2.0 * (y - hb) * np.log(r / self.a)
                   + 2.0 * hb / 3.0 * ((self.c / self.a) ** 3 - x))
        radial = np.where(inside, plastic, elastic)
        u = ((1.0 - 2.0 * self.nu) * radial * r + (1.0 - self.nu) * y * self.c**3 / r**2) / self.E
        return {"radial": radial, "hoop": radial + q, "peeq": peeq, "u": u}

    def unloaded(self, r) -> dict[str, np.ndarray]:
        """The same at zero pressure after the peak, when unloading is elastic (``reverse_yield_share`` at most 1)."""
        assert self.reverse_yield_share <= 1.0, "the bore yields on the way back: no closed form"
        r = np.asarray(r, dtype=np.float64)
        out = self.loaded(r)
        f, x = self.pressure * self.a**3 / (self.b**3 - self.a**3), (self.b / r) ** 3
        out["radial"] = out["radial"] + f * (x - 1.0)
        out["hoop"] = out["hoop"] - f * (0.5 * x + 1.0)
        out["u"] = out["u"] - f * r / self.E * ((1.0 - 2.0 * self.nu) + (1.0 + self.nu) * 0.5 * x)
        return out


def octant(a: float, b: float, n: int, layers: int) -> Mesh:
    """One octant: the spherical triangle in ``n^2`` triangles, ``layers`` layers whose radii grow geometrically, and every prism
    in three tetrahedra. Every node lies on a sphere, the mid-side ones too."""
    grid = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
    number = {ij: k for k, ij in enumerate(grid)}
    flat = np.array([(i, j, n - i - j) for i, j in grid], dtype=np.float64)
    direction = flat / np.linalg.norm(flat, axis=1, keepdims=True)
    triangles = []
    for i, j in grid:
        if i + j < n:
            triangles.append((number[i, j], number[i + 1, j], number[i, j + 1]))
        if i + j < n - 1:
            triangles.append((number[i + 1, j], number[i + 1, j + 1], number[i, j + 1]))
    low = np.sort(np.array(triangles), axis=1)  # rising numbers: neighbours then cut their common side the same way
    radii = a * (b / a) ** (np.arange(layers + 1) / layers)
    radii[-1] = b
    size = len(grid)
    points = (radii[:, None, None] * direction[None]).reshape(-1, 3)
    parts = []
    for k in range(layers):
        p, q = low + k * size, low + (k + 1) * size
        parts += [np.column_stack([p, q[:, 2]]), np.column_stack([p[:, :2], q[:, 1:]]), np.column_stack([p[:, :1], q])]
    tet4 = np.vstack(parts)
    x = points[tet4]
    turned = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) < 0.0
    tet4[turned] = tet4[turned][:, [0, 2, 1, 3]]

    nodes, tets = tet4_to_tet10(points, tet4)
    ends, mid = tets[:, TET_EDGES], tets[:, 4:]
    radius = np.linalg.norm(points, axis=1)
    away = nodes[mid]  # the middle of the straight edge: its direction is kept, its distance is the mean of the two ends
    nodes[mid] = away / np.linalg.norm(away, axis=2, keepdims=True) * radius[ends].mean(axis=2)[:, :, None]

    tris, tri_tet, tri_local = boundary_tris(tets)
    tri_face = np.zeros(len(tris), dtype=np.int32)
    r = np.linalg.norm(nodes, axis=1)[tris]
    tri_face[(np.abs(r - a) < 1e-9 * b).all(axis=1)] = INNER
    tri_face[(np.abs(r - b) < 1e-9 * b).all(axis=1)] = OUTER
    for axis, face in enumerate(PLANES):
        tri_face[(np.abs(nodes[tris][:, :, axis]) < 1e-9 * b).all(axis=1)] = face
    assert tri_face.min() >= 1
    mesh = Mesh(nodes=nodes, tets=tets, tet_body=np.ones(len(tets), dtype=np.int32), tris=tris, tri_face=tri_face,
                tri_tet=tri_tet, tri_local=tri_local, meta={"mesher": "sphere_octant"})
    mesh.validate()
    return mesh


def symmetry_dofs(mesh: Mesh) -> np.ndarray:
    """The degrees of freedom held on the three cut faces, one direction on each (what ``Frictionless`` holds there)."""
    return np.unique(np.concatenate([3 * mesh.face_nodes(face).astype(np.int64) + axis for axis, face in enumerate(PLANES)]))


def point_positions(mesh: Mesh, rule_points: int = 4) -> np.ndarray:
    """Positions of the integration points, (n_tets, n_ip, 3)."""
    points, _ = tet_rule(rule_points)
    return np.einsum("qa,eai->eqi", tet10_shape(points), mesh.nodes[mesh.tets])


def radial_and_hoop(positions: np.ndarray, stress: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radius, radial stress and mean hoop stress from stresses (..., 6) in the order xx, yy, zz, xy, yz, zx."""
    r = np.linalg.norm(positions, axis=-1)
    x, y, z = np.moveaxis(positions / r[..., None], -1, 0)
    s = np.moveaxis(stress, -1, 0)
    radial = s[0] * x * x + s[1] * y * y + s[2] * z * z + 2.0 * (s[3] * x * y + s[4] * y * z + s[5] * z * x)
    return r, radial, 0.5 * (s[0] + s[1] + s[2] - radial)
