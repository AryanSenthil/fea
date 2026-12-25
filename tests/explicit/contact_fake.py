"""A stand-in for the contact module with the same calls, for testing the solver's hook.

It is not contact: every node is tied to where it started by a linear spring of stiffness ``k``. The force,
the step limit and the energy terms go through the same seams as the real module
(see ``scratch/explicit_contact/INTERFACE.md``), and all three have closed forms a hook test can check.
It is a test helper, handed to the engine through ``ContactSetup.builder``; it is not part of the package.
"""

# No "from __future__ import annotations": Warp reads kernel argument annotations as objects.
import numpy as np

from fea.core.gpu import build_once, warp


@build_once
def _spring_kernel(dtype: str):
    wp = warp(cpu_only=True)
    S = wp.float64 if dtype == "float64" else wp.float32
    V = wp.types.vector(3, S)

    @wp.kernel(enable_backward=False, module=f"fea_test_contact_fake_{dtype}")
    def spring(u: wp.array(dtype=wp.vec3d), k: S, omega2: wp.float64, scal: wp.array(dtype=wp.float64), force: wp.array(dtype=V)):
        i = wp.tid()
        d = u[i]
        force[i] = V(-k * S(d[0]), -k * S(d[1]), -k * S(d[2]))
        if i == 0:  # fold the spring frequency into the stable-step bound of this step: 2 / sqrt(4 / dt^2 + omega2)
            scal[2] = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) / (scal[2] * scal[2]) + wp.float64(0.25) * omega2)

    return spring, V


class FakeContact:
    """Springs of stiffness ``k`` [N/m] from every node to its start position; ``mass_min`` [kg] sets the step limit."""

    def __init__(self, n_nodes: int, dtype: str, device, k: float = 1.0e6, mass_min: float = 1.0):
        self.wp = warp(cpu_only=True)
        self.kernel, V = _spring_kernel(dtype)
        self.dev, self.n, self.k = device, n_nodes, float(k)
        self.omega2 = self.k / float(mass_min)  # highest spring frequency squared [1/s^2]
        self.force = self.wp.zeros(n_nodes, dtype=V, device=device)  # the solver's gather kernel reads this
        self.state = [self.force]  # what a chunk changes (for the solver's rollback)
        self.report = {"notes": ["fake contact: linear springs to the start position"]}
        self._u = None

    def begin_chunk(self, u, v, dt: float, n: int) -> None:
        """Called outside the captured step, before the steps of a chunk (and before the forces at t = 0)."""

    def step(self, u, v, scal) -> None:
        """Called once per step between ``element_forces`` and ``gather_update``: writes ``force``, limits ``scal[2]``."""
        self._u = u
        self.wp.launch(self.kernel, dim=self.n, inputs=[u, self.k, self.omega2, scal], outputs=[self.force], device=self.dev)

    def limit_dt(self, dt_elements: float) -> float:
        """The stable step with the springs, from the step without them (the same formula the device applies)."""
        return 1.0 / np.sqrt((1.0 / dt_elements) ** 2 + 0.25 * self.omega2)

    def record(self) -> dict:
        """Energy terms at a record time. A linear spring under the trapezoid rule gives nodal_work = -penalty exactly
        when no dof is held."""
        u = np.zeros((self.n, 3)) if self._u is None else self._u.numpy()
        stored = 0.5 * self.k * float((u * u).sum())
        return {"penalty": stored, "friction": 0.0, "wall_work": 0.0, "nodal_work": -stored, "nodal_work_held": 0.0,
                "energy_error": 0.0, "max_penetration": float(np.abs(u).max(initial=0.0)), "active": self.n,
                "released": 0, "missed": 0, "wall_force": np.zeros((0, 3)), "pair_force": np.zeros((0, 3))}
