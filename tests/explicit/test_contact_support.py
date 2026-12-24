"""Meshes and a small integrator shared by the contact tests (no tests in this file).

``Particles`` moves the lumped nodal masses of a mesh under the contact forces alone (plus gravity and an
optional spring to the start position), in the step order of the explicit engine: half kick and drift, contact
forces at the new position, second half kick. The bodies have no stiffness of their own, so every result has a
closed form that involves nothing but the contact law.
"""

# No "from __future__ import annotations": Warp reads kernel argument annotations as objects.
from types import SimpleNamespace

import numpy as np

from fea.core.gpu import build_once, warp
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.testing import box_mesh
from fea.explicit import lumped_mass, stable_time_step
from fea.explicit.contact import ContactOptions, build_contact

NO_BOUND = 1.0e300


def steel(**changes) -> Material:
    values = {"name": "steel", "youngs_modulus": 200e9, "poisson_ratio": 0.3, "density": 7800.0} | changes
    return Material(**values)


def merge(meshes: list[Mesh]) -> Mesh:
    """Several meshes as one: body ids 1, 2, ... in order, CAD face ids shifted so that each mesh keeps its own."""
    nodes, tets, tet_body, tris, tri_face, tri_tet, tri_local = [], [], [], [], [], [], []
    n_nodes = n_tets = n_faces = 0
    for body, mesh in enumerate(meshes, start=1):
        nodes.append(mesh.nodes)
        tets.append(mesh.tets + n_nodes)
        tet_body.append(np.full(mesh.n_tets, body, np.int32))
        tris.append(mesh.tris + n_nodes)
        tri_face.append(mesh.tri_face + n_faces)
        tri_tet.append(mesh.tri_tet + n_tets)
        tri_local.append(mesh.tri_local)
        n_nodes, n_tets, n_faces = n_nodes + mesh.n_nodes, n_tets + mesh.n_tets, n_faces + int(mesh.tri_face.max())
    out = Mesh(nodes=np.vstack(nodes), tets=np.vstack(tets), tet_body=np.concatenate(tet_body), tris=np.vstack(tris),
               tri_face=np.concatenate(tri_face), tri_tet=np.concatenate(tri_tet), tri_local=np.concatenate(tri_local))
    out.validate()
    return out


def placed(mesh: Mesh, rotation=None, shift=(0.0, 0.0, 0.0)) -> Mesh:
    """The mesh turned about its centre by the rotation matrix and then moved by ``shift``."""
    centre = 0.5 * (mesh.nodes.min(axis=0) + mesh.nodes.max(axis=0))
    turn = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
    nodes = (mesh.nodes - centre) @ turn.T + centre + np.asarray(shift, dtype=np.float64)
    return Mesh(nodes=nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
                tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)


def rotation(axis: str, angle: float) -> np.ndarray:
    """Rotation matrix about a coordinate axis by ``angle`` radians."""
    c, s = np.cos(angle), np.sin(angle)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    turn = np.eye(3)
    turn[i, i], turn[i, j], turn[j, i], turn[j, j] = c, -s, s, c
    return turn


def two_boxes(size_a, div_a, origin_a, size_b, div_b, origin_b) -> Mesh:
    """Two separate boxes in one mesh: body 1 with faces 1..6, body 2 with faces 7..12 (x0, x1, y0, y1, z0, z1 each)."""
    return merge([box_mesh(size_a, div_a, origin=origin_a), box_mesh(size_b, div_b, origin=origin_b)])


def body_nodes(mesh: Mesh, body: int) -> np.ndarray:
    return np.unique(mesh.tets[mesh.tet_body == body])


def face_nodes(mesh: Mesh, face: int) -> np.ndarray:
    return np.unique(mesh.tris[mesh.tri_face == face])


def momentum(mass: np.ndarray, x: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear and angular momentum (about the origin) of lumped masses."""
    return (mass[:, None] * v).sum(axis=0), np.cross(x, mass[:, None] * v).sum(axis=0)


@build_once
def _verlet(dtype: str) -> SimpleNamespace:
    wp = warp(cpu_only=True)
    S = wp.float64 if dtype == "float64" else wp.float32
    V = wp.types.vector(3, S)
    mod = f"fea_contact_test_{dtype}"

    @wp.kernel(enable_backward=False, module=mod)
    def begin(scal: wp.array(dtype=wp.float64), element_bound: wp.float64):
        scal[3] = wp.min(scal[3], scal[2])
        scal[2] = element_bound  # what the element kernel of the engine leaves here
        scal[0] = scal[0] + scal[1]

    @wp.kernel(enable_backward=False, module=mod)
    def kick_drift(v: wp.array(dtype=V), acc: wp.array(dtype=V), u: wp.array(dtype=wp.vec3d), scal: wp.array(dtype=wp.float64)):
        i = wp.tid()
        vh = v[i] + S(0.5) * S(scal[1]) * acc[i]
        v[i] = vh
        u[i] = u[i] + scal[1] * wp.vec3d(wp.float64(vh[0]), wp.float64(vh[1]), wp.float64(vh[2]))

    @wp.kernel(enable_backward=False, module=mod)
    def update(
        minv: wp.array(dtype=S), held: wp.array(dtype=wp.int32), fcon: wp.array(dtype=V), gravity: V, spring: S,
        u: wp.array(dtype=wp.vec3d), v: wp.array(dtype=V), acc: wp.array(dtype=V), scal: wp.array(dtype=wp.float64),
    ):
        i = wp.tid()
        pull = V(S(u[i][0]), S(u[i][1]), S(u[i][2])) * spring
        a = (fcon[i] - pull) * minv[i] + gravity
        mask = held[i]
        a = V(wp.where(mask & 1 != 0, S(0.0), a[0]), wp.where(mask & 2 != 0, S(0.0), a[1]), wp.where(mask & 4 != 0, S(0.0), a[2]))
        acc[i] = a
        v[i] = v[i] + S(0.5) * S(scal[1]) * a

    return SimpleNamespace(S=S, V=V, begin=begin, kick_drift=kick_drift, update=update)


class Particles:
    """The lumped masses of a mesh under contact forces, gravity and an optional spring to the start, on the device."""

    def __init__(self, mesh, materials=None, *, pairs=(), walls=(), device="cpu", dtype="float64", options=ContactOptions(),
                 velocity=None, gravity=(0.0, 0.0, 0.0), held=None, spring=0.0, chunk=32, displacement=None, element_bound=NO_BOUND):
        materials = {int(b): steel() for b in mesh.body_ids()} if materials is None else materials
        self.mesh, self.dtype, self.chunk = mesh, dtype, int(chunk)
        self.mass = lumped_mass(mesh, materials)
        self.stable_dt = stable_time_step(mesh, materials)
        nn = mesh.n_nodes
        self.held = np.zeros(nn, np.int32) if held is None else np.asarray(held, np.int32)
        self.contact = build_contact(mesh, materials, pairs=pairs, walls=walls, device=device, dtype=dtype, options=options,
                                     mass=self.mass, stable_dt=self.stable_dt, held=self.held, displacement=displacement)
        self.wp, self.dev, self.k = self.contact.wp, self.contact.dev, _verlet(dtype)
        wp, dev, V = self.wp, self.dev, self.k.V
        npf = np.float64 if dtype == "float64" else np.float32
        u0 = np.zeros((nn, 3)) if displacement is None else np.asarray(displacement, np.float64)
        v0 = np.zeros((nn, 3)) if velocity is None else np.broadcast_to(np.asarray(velocity, np.float64), (nn, 3))
        self.u = wp.array(u0, dtype=wp.vec3d, device=dev)
        self.v = wp.array(np.ascontiguousarray(v0).astype(npf), dtype=V, device=dev)
        self.acc = wp.zeros(nn, dtype=V, device=dev)
        self.minv = wp.array((1.0 / self.mass).astype(npf), dtype=self.k.S, device=dev)
        self.held_dev = wp.array(self.held, dtype=wp.int32, device=dev)
        self.scal = wp.array(np.array([0.0, 0.0, NO_BOUND, NO_BOUND]), dtype=wp.float64, device=dev)
        self.gravity = tuple(float(g) for g in gravity)
        self.spring = float(spring)
        self.element_bound = float(element_bound)
        self.steps = 0
        # accelerations at t = 0, as the engine's initial_forces() does
        self.contact.begin_chunk(self.u, self.v, 0.0, 0)
        self.contact.step(self.u, self.v, self.scal)
        self._update()
        self.scal.assign(np.array([0.0, 0.0, NO_BOUND, NO_BOUND]))

    def _update(self) -> None:
        self.wp.launch(self.k.update, dim=self.mesh.n_nodes, device=self.dev,
                       inputs=[self.minv, self.held_dev, self.contact.force, self.gravity, self.spring, self.u, self.v, self.acc, self.scal])

    def run(self, dt: float, steps: int) -> None:
        """``steps`` steps of size ``dt``, with a new search every ``chunk`` steps."""
        wp, k, dev, nn = self.wp, self.k, self.dev, self.mesh.n_nodes
        done = 0
        while done < steps:
            n = min(self.chunk, steps - done)
            scal = self.scal.numpy()
            scal[1] = dt
            self.scal.assign(scal)
            self.contact.begin_chunk(self.u, self.v, dt, n)
            for _ in range(n):
                wp.launch(k.begin, dim=1, inputs=[self.scal, self.element_bound], device=dev)
                wp.launch(k.kick_drift, dim=nn, inputs=[self.v, self.acc, self.u, self.scal], device=dev)
                self.contact.step(self.u, self.v, self.scal)
                self._update()
            done += n
        self.steps += steps

    # ------------------------------------------------------------ what the tests read
    @property
    def time(self) -> float:
        return float(self.scal.numpy()[0])

    @property
    def bound(self) -> float:
        """The stable-step bound the contact left for the last step, s."""
        return float(self.scal.numpy()[2])

    def evaluate(self, u: np.ndarray) -> np.ndarray:
        """Contact forces (n_nodes, 3) with the nodes displaced by ``u``: a new search and one force evaluation, no motion."""
        self.u.assign(np.asarray(u, dtype=np.float64))
        self.contact.begin_chunk(self.u, self.v, 0.0, 0)
        self.contact.step(self.u, self.v, self.scal)
        return self.forces()

    def positions(self) -> np.ndarray:
        return self.mesh.nodes + self.u.numpy()

    def velocities(self) -> np.ndarray:
        return self.v.numpy().astype(np.float64)

    def forces(self) -> np.ndarray:
        return self.contact.force.numpy().astype(np.float64)

    def kinetic(self) -> float:
        v = self.velocities()
        return 0.5 * float((self.mass[:, None] * v * v).sum())

    def leapfrog_kinetic(self, dt: float) -> float:
        """Kinetic energy less the central-difference ripple dt^2 m a^2 / 8: this is what the nodal work changes exactly."""
        a = self.acc.numpy().astype(np.float64)
        return self.kinetic() - 0.125 * dt * dt * float((self.mass[:, None] * a * a).sum())

    def potential(self) -> float:
        """Gravity and spring potential energy relative to the start, J."""
        u = self.u.numpy()
        free = np.column_stack([(self.held >> c) & 1 == 0 for c in range(3)])
        return -float((self.mass[:, None] * u * np.asarray(self.gravity) * free).sum()) + 0.5 * self.spring * float((u * u * free).sum())
