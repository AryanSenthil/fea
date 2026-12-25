"""Stand-ins and helpers for the tests of the contact hook and of impact on rigid walls.

``WallContact`` is a rigid frictionless plane by a penalty method, with the calls of the contact module
(``scratch/explicit_contact/INTERFACE.md``): it lets the hook, the step control and the energy record of the
engine be tested with a one-sided force before, and beside, the module itself. It is a test helper, not the
platform's contact.
"""

# No "from __future__ import annotations": Warp reads kernel argument annotations as objects.
import importlib.util

import numpy as np

from fea.core.gpu import build_once, warp
from fea.core.mesh import Mesh, boundary_tris
from fea.core.testing import box_mesh, tet4_to_tet10
from fea.explicit import ContactSetup

#: Penalty of the stand-in wall: the contact frequency squared as a share of the element frequency squared.
WALL_PENALTY = 0.1


def contact_module_present() -> bool:
    """Whether the platform's contact module can be imported in this build."""
    return importlib.util.find_spec("fea.explicit.contact") is not None


@build_once
def _wall_kernel(dtype: str):
    wp = warp(cpu_only=True)
    S = wp.float64 if dtype == "float64" else wp.float32
    V = wp.types.vector(3, S)
    f64 = wp.float64

    @wp.kernel(enable_backward=False, module=f"fea_test_wall_{dtype}")
    def push(
        x0: wp.array(dtype=wp.vec3d), u: wp.array(dtype=wp.vec3d), v: wp.array(dtype=V), stiff: wp.array(dtype=S),
        held: wp.array(dtype=wp.int32), point: wp.vec3d, normal: wp.vec3d, bound_term: f64, scal: wp.array(dtype=f64),
        force: wp.array(dtype=V), work: wp.array(dtype=f64),
    ):
        """Penalty force of the plane on every node behind it, the work of that force on free dofs, and the step bound."""
        i = wp.tid()
        gap = wp.dot(x0[i] + u[i] - point, normal)
        new = V()
        if gap < f64(0.0):
            push_back = stiff[i] * S(-gap)
            new = V(push_back * S(normal[0]), push_back * S(normal[1]), push_back * S(normal[2]))
        old = force[i]
        done = f64(0.0)
        for c in range(3):
            if (held[i] >> c) & 1 == 0:
                done += f64(0.5) * scal[1] * f64(v[i][c]) * (f64(old[c]) + f64(new[c]))  # the solver's trapezoid rule
        work[i] = work[i] + done
        force[i] = new
        if i == 0:
            scal[2] = f64(1.0) / wp.sqrt(f64(1.0) / (scal[2] * scal[2]) + bound_term)

    return push, V, S


class WallContact:
    """A rigid frictionless plane through ``point`` with unit ``normal`` towards the bodies, by a penalty on every node."""

    def __init__(self, mesh, *, point, normal, device, dtype, mass, stable_dt, held=None, step_factor=1.0, penalty=WALL_PENALTY):
        wp = self.wp = warp(cpu_only=True)
        self.kernel, V, S = _wall_kernel(dtype)
        npf = np.float64 if dtype == "float64" else np.float32
        self.dev, self.n = device, mesh.n_nodes
        self.point, self.normal = np.asarray(point, dtype=np.float64), np.asarray(normal, dtype=np.float64)
        self.nodes = mesh.nodes.copy()
        omega2 = penalty * (2.0 / stable_dt) ** 2  # contact frequency squared of every node [1/s^2]
        self.stiffness = omega2 * np.asarray(mass, dtype=np.float64)  # N/m per node
        self.bound_term = 0.25 * omega2 / step_factor**2
        mask = np.zeros(self.n, dtype=np.int32) if held is None else np.asarray(held, dtype=np.int32)
        self.x0 = wp.array(self.nodes, dtype=wp.vec3d, device=device)
        self.stiff = wp.array(self.stiffness.astype(npf), dtype=S, device=device)
        self.held = wp.array(mask, dtype=wp.int32, device=device)
        self.force = wp.zeros(self.n, dtype=V, device=device)
        self.work = wp.zeros(self.n, dtype=wp.float64, device=device)
        self.state = [self.force, self.work]
        self.report = {"notes": [f"stand-in rigid wall of the tests: penalty {penalty:g}, no friction"]}
        self.chunks = 0
        self._u = None

    def begin_chunk(self, u, v, dt: float, n: int) -> None:
        self.chunks += 1

    def step(self, u, v, scal) -> None:
        self._u = u
        self.wp.launch(
            self.kernel, dim=self.n, device=self.dev,
            inputs=[self.x0, u, v, self.stiff, self.held, self.wp.vec3d(*self.point), self.wp.vec3d(*self.normal), self.bound_term, scal],
            outputs=[self.force, self.work],
        )

    def limit_dt(self, dt_elements: float) -> float:
        return 1.0 / np.sqrt(1.0 / dt_elements**2 + self.bound_term)

    def record(self) -> dict:
        u = np.zeros((self.n, 3)) if self._u is None else self._u.numpy()
        depth = np.maximum(-(self.nodes + u - self.point) @ self.normal, 0.0)
        stored = 0.5 * float(self.stiffness @ depth**2)
        done = float(self.work.numpy().sum())
        return {
            "nodal_work": done, "nodal_work_held": 0.0, "penalty": stored, "friction": 0.0, "wall_work": 0.0,
            "energy_error": done + stored, "max_penetration": float(depth.max(initial=0.0)), "active": int((depth > 0.0).sum()),
            "released": 0, "missed": 0, "wall_force": self.force.numpy().astype(np.float64).sum(axis=0)[None, :],
            "pair_force": np.zeros((0, 3)), "frequency_ratio": float(self.bound_term * 0.0),
        }


def wall_setup(kind: str, point, normal, made: list | None = None, penalty: float | None = None) -> ContactSetup:
    """A rigid frictionless wall: the stand-in of this file (``"stand-in"``) or the contact module's ``RigidWall`` (``"module"``)."""
    if kind == "module":
        from fea.explicit.contact import RigidWall

        return ContactSetup(walls=(RigidWall(point=tuple(point), normal=tuple(normal), penalty=penalty),))

    def build(mesh, materials, *, pairs, walls, device, dtype, mass, stable_dt, held, displacement, step_factor, **_):
        wall = WallContact(mesh, point=point, normal=normal, device=device, dtype=dtype, mass=mass, stable_dt=stable_dt, held=held,
                           step_factor=step_factor, penalty=WALL_PENALTY if penalty is None else penalty)
        if made is not None:
            made.append(wall)
        return wall

    return ContactSetup(builder=build)


# ------------------------------------------------------------------------------------------ meshes
def join(meshes: list) -> Mesh:
    """Several meshes as one that share no nodes: bodies 1, 2, ... in order; the CAD faces of mesh k are shifted by 6 (k - 1)."""
    nodes, tets, body, tris, face, tri_tet, tri_local = [], [], [], [], [], [], []
    n_nodes = n_tets = 0
    for index, mesh in enumerate(meshes):
        nodes.append(mesh.nodes)
        tets.append(mesh.tets + n_nodes)
        body.append(np.full(mesh.n_tets, index + 1, dtype=np.int32))
        tris.append(mesh.tris + n_nodes)
        face.append(mesh.tri_face + 6 * index)
        tri_tet.append(mesh.tri_tet + n_tets)
        tri_local.append(mesh.tri_local)
        n_nodes, n_tets = n_nodes + mesh.n_nodes, n_tets + mesh.n_tets
    out = Mesh(nodes=np.vstack(nodes), tets=np.vstack(tets).astype(np.int32), tet_body=np.concatenate(body),
               tris=np.vstack(tris).astype(np.int32), tri_face=np.concatenate(face), tri_tet=np.concatenate(tri_tet).astype(np.int32),
               tri_local=np.concatenate(tri_local))
    out.validate()
    return out


def ball_mesh(radius: float, divisions: int, *, centre=(0.0, 0.0, 0.0), focus: float = 0.0) -> Mesh:
    """A ball of TET10 elements with every surface node (midside nodes included) on the sphere; CAD face id 1.

    One octant is a cube of ``divisions`` cells per side mapped radially (a point keeps its direction and its
    largest coordinate becomes its radius; the kinks of that map lie on element faces of the Kuhn split), and
    the ball is its eight mirror images. No element has more than one face on the surface. ``focus`` between 0
    and 1 makes the cells smaller towards the centre planes and the surface: the spacing at the six points
    where the axes leave the ball is (1 - ``focus``) times the even spacing ``radius / divisions``.
    """
    nodes, tets = _octants(divisions, focus, np.array(np.meshgrid([1, -1], [1, -1], [1, -1], indexing="ij")).reshape(3, -1).T)
    tris, tri_tet, tri_local = boundary_tris(tets)
    skin = np.unique(tris)
    nodes[skin] /= np.linalg.norm(nodes[skin], axis=1)[:, None]
    mesh = Mesh(nodes=radius * nodes + np.asarray(centre, dtype=np.float64), tets=tets, tet_body=np.ones(len(tets), dtype=np.int32),
                tris=tris, tri_face=np.ones(len(tris), dtype=np.int32), tri_tet=tri_tet, tri_local=tri_local)
    mesh.validate()
    return mesh


def _octants(divisions: int, focus: float, signs) -> tuple[np.ndarray, np.ndarray]:
    """Mirror images of one octant of the unit ball, joined: TET10 nodes and elements. The mid nodes of the surface are still on the
    chords; ``signs`` has one row of three signs per image."""
    box = box_mesh((1.0, 1.0, 1.0), (divisions,) * 3)
    used, tet4 = np.unique(box.tets[:, :4], return_inverse=True)
    grid = box.nodes[used]
    grid = grid - focus * np.sin(2.0 * np.pi * grid) / (2.0 * np.pi)
    length = np.linalg.norm(grid, axis=1)
    octant = grid * (grid.max(axis=1) / np.where(length > 0.0, length, 1.0))[:, None]
    tet4 = tet4.reshape(-1, 4)
    points, cells = [], []
    for index, image in enumerate(np.asarray(signs)):
        points.append(octant * image)
        cells.append((tet4[:, [0, 2, 1, 3]] if image.prod() < 0 else tet4) + index * len(octant))  # a mirror image turns inside out
    points = np.vstack(points)
    _, first, number = np.unique(np.round(points * 1e9).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return tet4_to_tet10(points[first], number.reshape(-1)[np.vstack(cells)])


#: CAD faces of ``quarter_ball_mesh``: the sphere, and the two planes of symmetry.
QUARTER_BALL_FACES = {"sphere": 1, "x0": 2, "y0": 3}


def quarter_ball_mesh(radius: float, divisions: int, *, centre=(0.0, 0.0, 0.0), focus: float = 0.0) -> Mesh:
    """The quarter x >= 0, y >= 0 of ``ball_mesh``, with the same elements: two of its octants. Faces as in ``QUARTER_BALL_FACES``.

    The planes x = 0 and y = 0 are flat to the last bit, so a frictionless support on them makes the quarter stand for a whole
    ball that is loaded along z. ``centre`` moves the ball along z only, or the planes would no longer pass through the origin.
    """
    if centre[0] != 0.0 or centre[1] != 0.0:
        raise ValueError("the planes of symmetry of a quarter ball pass through the z axis: its centre must lie on it")
    nodes, tets = _octants(divisions, focus, [(1, 1, 1), (1, 1, -1)])
    tris, tri_tet, tri_local = boundary_tris(tets)
    on_x0, on_y0 = ((nodes[tris][:, :, axis] == 0.0).all(axis=1) for axis in (0, 1))
    face = np.where(on_x0, QUARTER_BALL_FACES["x0"], np.where(on_y0, QUARTER_BALL_FACES["y0"], QUARTER_BALL_FACES["sphere"])).astype(np.int32)
    skin = np.unique(tris[face == QUARTER_BALL_FACES["sphere"]])
    nodes[skin] /= np.linalg.norm(nodes[skin], axis=1)[:, None]
    mesh = Mesh(nodes=radius * nodes + np.asarray(centre, dtype=np.float64), tets=tets, tet_body=np.ones(len(tets), dtype=np.int32),
                tris=tris, tri_face=face, tri_tet=tri_tet, tri_local=tri_local)
    mesh.validate()
    return mesh
