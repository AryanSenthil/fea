"""``internal_forces`` with the plastic model: one call is one step of the material law, and calls walk a load history.

The step against the closed form of the law in uniaxial stress (yield stress, hardening curve, plastic strain, elastic
unloading and loading again, each with the nodal forces of its stress); a pure volume change; the elastic law the model
has below yield; a rigid turn of yielded material, near, far and of a long body, alone and beside a part that stays;
and the same steps against the plasticity of the implicit solver (``fea.nonlinear``), point by point at small strain
and on a bar twisted in steps at finite strain. Then heat, a mesh with an elastic and a plastic body, what is refused,
and which states are taken.

A limit states the value measured beside it (on one RTX A6000) and is ten times that value, or says why it is not.
"""

import dataclasses

import numpy as np
import pytest
from explicit_cases import face_traction, material, rotation, skfem_matrices
from impact_cases import join
from scipy.optimize import brentq

from fea.core.errors import InputError, NotSupportedError
from fea.core.results import von_mises
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import ExplicitOptions, PlasticState, ThermalStrain, internal_forces
from fea.nonlinear.kernels import ElementKernel

pytestmark = pytest.mark.gpu

E, NU, YIELD, H1, H2 = 200e9, 0.3, 300e6, 2e9, 1e9
MU, KAPPA = E / (2 * (1 + NU)), E / (3 * (1 - 2 * NU))
#: Yield stress against plastic strain: two straight pieces, and flat after the last point.
CURVE = [(YIELD, 0.0), (YIELD + 0.02 * H1, 0.02), (YIELD + 0.02 * H1 + 0.08 * H2, 0.10)]
STEEL = material(E=E, nu=NU, rho=7800.0, yield_strength=YIELD, plastic_curve=CURVE)
#: The plastic model with a yield stress that nothing here reaches.
STRONG = material(name="strong", E=E, nu=NU, rho=7800.0, yield_strength=1e12)
J2 = ExplicitOptions(material_model="j2")
DTYPES = ["float64", "float32"]
X0, X1 = BOX_FACES["x0"], BOX_FACES["x1"]

#: A step in uniaxial stress against the closed form of the step, each limit ten times the worst of all steps of the three
#: tests below. Stress over the first yield stress (measured: 9.0e-13 in double precision, 1.3e-5 in single); nodal
#: forces over those of the first yield stress on an end face (3.6e-12 and 2.6e-5); the stress deviator the state holds
#: over the first yield stress (1.1e-13 and 4.3e-6); the plastic strain (1.4e-15 and 3.6e-8).
STEP_STRESS_TOL = {"float64": 9e-12, "float32": 1.3e-4}
STEP_FORCE_TOL = {"float64": 3.6e-11, "float32": 2.6e-4}
STEP_HELD_TOL = {"float64": 1.1e-12, "float32": 4.3e-5}
STEP_STRAIN_TOL = {"float64": 1.4e-14, "float32": 3.6e-7}


def check(measured: float, limit: float, what: str) -> None:
    assert measured < limit, f"{what}: {measured:.3g} against a limit of {limit:.3g}"


def yield_stress(plastic: float) -> float:
    points = np.array(CURVE)
    return float(np.interp(plastic, points[:, 1], points[:, 0]))


def root(function) -> float:
    return brentq(function, 0.5, 1.5, xtol=1e-16, rtol=1e-15)


def six(m: np.ndarray) -> np.ndarray:
    """A symmetric matrix as (xx, yy, zz, xy, yz, zx)."""
    return np.array([m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[1, 2], m[0, 2]])


def matrix(v: np.ndarray) -> np.ndarray:
    """(..., 6) as symmetric matrices (..., 3, 3)."""
    return np.stack([np.stack([v[..., 0], v[..., 3], v[..., 5]], -1), np.stack([v[..., 3], v[..., 1], v[..., 4]], -1),
                     np.stack([v[..., 5], v[..., 4], v[..., 2]], -1)], -2)


def deviator(v: np.ndarray) -> np.ndarray:
    out = np.array(v, dtype=np.float64)
    out[..., :3] -= out[..., :3].mean(axis=-1, keepdims=True)
    return out


def homogeneous(mesh, gradient: np.ndarray) -> np.ndarray:
    """The displacement field of the deformation gradient ``gradient``, the same everywhere."""
    return mesh.nodes @ (gradient - np.eye(3)).T


def smooth_field(mesh, which: int) -> np.ndarray:
    """Two displacement fields that are not uniform, of size one."""
    x = mesh.nodes / np.ptp(mesh.nodes, axis=0).max()
    if which == 0:
        return np.column_stack([np.sin(2 * x[:, 1]) + x[:, 2] ** 2, np.cos(3 * x[:, 0]) * x[:, 2], x[:, 0] * x[:, 1] + np.sin(x[:, 2])])
    return np.column_stack([x[:, 0] * x[:, 2] - 0.5 * x[:, 1], np.sin(2 * x[:, 0]) + 0.3 * x[:, 1] ** 2, np.cos(2 * x[:, 1]) * x[:, 0]])


class Uniaxial:
    """A bar in uniaxial stress along x under the plastic law, taken step by step in closed form.

    The law (Simo 1988, as the element kernel has it): the Kirchhoff stress is ``kappa / 2 (J^2 - 1) I + mu dev(b)`` with
    ``b`` the elastic left Cauchy-Green tensor at unit volume, in the bar ``diag(a, c, c)`` with ``a c^2 = 1``. The axial
    stress is then ``q = mu (a - c)``, and no lateral stress means ``kappa / 2 (J^2 - 1) = q / 3``. A step that stretches
    the bar by ``x`` along its axis at unit volume gives the trial values ``x^2 a`` and ``c / x``. Below yield they are
    the new state. A step that yields by ``d`` returns to ``mu (a - c) - mu (a + 2 c) d = sigma_y(plastic strain + d)``
    of the trial values, and the new state is the one at unit volume with that yield stress as ``mu (a - c)``.

    Every step is taken from its end: the stress or the plastic strain to reach is chosen, the equation above is solved
    for the trial values, and the stretches of the bar that lead there follow.
    """

    def __init__(self, mesh):
        self.mesh = mesh
        self.a = self.c = self.volume = self.axial = self.lateral = 1.0
        self.plastic = self.q = 0.0

    def _step(self, c_trial: float, q: float) -> None:
        x = 1.0 / (c_trial * np.sqrt(self.a))  # the trial axial value 1 / c_trial^2 is x^2 a
        volume = np.sqrt(1.0 + 2.0 * q / (3.0 * KAPPA))
        grown = (volume / self.volume) ** (1.0 / 3.0)
        self.axial *= grown * x
        self.lateral *= grown / np.sqrt(x)
        self.volume, self.q = volume, q
        self.c = root(lambda c: 1.0 / c**2 - c - q / MU)
        self.a = 1.0 / self.c**2

    def yield_to(self, plastic: float) -> Uniaxial:
        """Stretch until the plastic strain is ``plastic``."""
        d, q = plastic - self.plastic, yield_stress(plastic)
        self._step(root(lambda c: (1.0 - d) / c**2 - (1.0 + 2.0 * d) * c - q / MU), q)
        self.plastic = plastic
        return self

    def elastic_to(self, q: float) -> Uniaxial:
        """Move without yielding until the axial Kirchhoff stress is ``q``."""
        self._step(root(lambda c: 1.0 / c**2 - c - q / MU), q)
        return self

    def copy(self) -> Uniaxial:
        other = Uniaxial(self.mesh)
        other.__dict__.update(self.__dict__)
        return other

    @property
    def displacement(self) -> np.ndarray:
        return self.mesh.nodes * (np.array([self.axial, self.lateral, self.lateral]) - 1.0)

    @property
    def stress(self) -> np.ndarray:
        """The Cauchy stress: the Kirchhoff stress over the volume ratio."""
        return np.array([self.q / self.volume, 0.0, 0.0, 0.0, 0.0, 0.0])

    @property
    def forces(self) -> np.ndarray:
        """Nodal forces of that uniform stress: its traction on the two end faces, per undeformed area ``q / stretch``."""
        pull = self.q / self.axial
        return face_traction(self.mesh, X1, [pull, 0.0, 0.0]) + face_traction(self.mesh, X0, [-pull, 0.0, 0.0])

    def compare(self, forces, stress, state, dtype, what: str) -> None:
        """The answer of ``internal_forces`` for this step against the closed form."""
        scale = np.abs(face_traction(self.mesh, X1, [YIELD, 0.0, 0.0])).max()
        check(np.abs(stress - self.stress).max() / YIELD, STEP_STRESS_TOL[dtype], f"{what}, stress")
        check(np.abs(state.plastic_strain - self.plastic).max(), STEP_STRAIN_TOL[dtype], f"{what}, plastic strain")
        check(np.abs(forces - self.forces).max() / scale, STEP_FORCE_TOL[dtype], f"{what}, forces")
        held = MU * deviator(state.elastic_shape) - self.q * np.array([2.0, -1.0, -1.0, 0.0, 0.0, 0.0]) / 3.0
        check(np.abs(held).max() / YIELD, STEP_HELD_TOL[dtype], f"{what}, the deviator the state holds")


def bar():
    return box_mesh((0.02, 0.005, 0.005), (2, 2, 2))


# -------------------------------------------------------------------------------- uniaxial stress: the closed form
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("plastic", [0.012, 0.05, 0.15])
def test_one_step_past_yield_in_uniaxial_stress_is_the_closed_form_of_the_law(plastic, dtype):
    """Material that has not yielded, stretched in one step to a plastic strain on the first piece of the hardening
    curve, on the second (the return crosses the corner of the curve) and past its last point (no hardening left). The
    Kirchhoff stress is the yield stress of the curve at the plastic strain reached, the Cauchy stress that over the
    volume ratio, there is no lateral stress, and the nodal forces are those of that stress on the two end faces."""
    mesh = bar()
    law = Uniaxial(mesh).yield_to(plastic)
    forces, stress, state = internal_forces(mesh, {1: STEEL}, law.displacement, dtype=dtype, options=J2)
    assert law.q == yield_stress(plastic) and law.stress[0] > 0.99 * YIELD
    law.compare(forces, stress, state, dtype, f"one step to {plastic}")
    assert isinstance(state, PlasticState) and np.array_equal(state.displacement, law.displacement)
    assert state.elastic_shape.shape == (mesh.n_tets, 4, 6) and state.plastic_strain.shape == (mesh.n_tets, 4)
    # the elastic shape change is kept at unit volume (measured: 4.0e-14 in double precision, 3.4e-10 in single)
    volume = np.linalg.det(np.eye(3) + matrix(state.elastic_shape)) - 1.0
    check(np.abs(volume).max(), {"float64": 4e-13, "float32": 3.4e-9}[dtype], "volume of the elastic shape change")


#: The slope of unloading, true stress against logarithmic strain, over Young's modulus less one (measured: 6.7e-5 at
#: most, in either precision; the closed form of the law has the same 6.6e-5, so it is the law at these strains).
UNLOADING_TOL = 7e-4
#: A step of no length: stress over the first yield stress and forces over their largest (measured: 3.6e-15 and 3.4e-15
#: in double precision, 7.2e-7 and 3.9e-7 in single). The plastic strain stays what it was to the last bit.
NO_STEP_TOL = {"float64": 3.6e-14, "float32": 7.2e-6}


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_load_history_is_walked_call_by_call_with_the_state_of_the_call_before(dtype):
    """Load past yield, unload, load again past the old yield point and on past the end of the hardening curve, each call
    from the state of the one before. Unloading is elastic: the plastic strain stays what it was to the last bit, and the
    stress falls with Young's modulus. Loading again yields at the stress the material had been taken to."""
    mesh = bar()
    law = Uniaxial(mesh).yield_to(0.012)
    forces, stress, loaded = internal_forces(mesh, {1: STEEL}, law.displacement, dtype=dtype, options=J2)
    law.compare(forces, stress, loaded, dtype, "loading")
    kept = dataclasses.replace(loaded, elastic_shape=loaded.elastic_shape.copy(), plastic_strain=loaded.plastic_strain.copy())

    # unloading from that state: to four tenths of the stress, to none, and into compression inside the yield surface
    for share in (0.4, 0.0, -0.6):
        back = law.copy().elastic_to(share * law.q)
        forces, stress, state = internal_forces(mesh, {1: STEEL}, back.displacement, dtype=dtype, options=J2, state=loaded)
        back.compare(forces, stress, state, dtype, f"unloading to {share} of the stress")
        assert np.array_equal(state.plastic_strain, loaded.plastic_strain)
        slope = (law.stress[0] - stress[:, 0].mean()) / np.log(law.axial / back.axial)  # true stress against logarithmic strain
        check(abs(slope / E - 1.0), UNLOADING_TOL, f"unloading to {share} of the stress, slope over Young's modulus")
        if share == 0.4:
            unloaded, state_unloaded = back, state
    # the state that went in is as it was
    assert np.array_equal(loaded.elastic_shape, kept.elastic_shape) and np.array_equal(loaded.plastic_strain, kept.plastic_strain)

    # the shape of the unloaded bar reached in one step from material that has not yielded is another answer: that step
    # yields, and ends at the yield stress (measured: 258 MPa and a plastic strain of 0.0112, against 130 MPa and 0.012)
    _, direct, state_direct = internal_forces(mesh, {1: STEEL}, unloaded.displacement, dtype=dtype, options=J2)
    assert direct[:, 0].mean() > 1.9 * unloaded.stress[0]
    assert 0.9 * 0.012 < state_direct.plastic_strain.mean() < 0.95 * 0.012

    # loading again, past the corner of the curve, and then past its end
    law, state = unloaded, state_unloaded
    for plastic in (0.06, 0.15):
        law.yield_to(plastic)
        forces, stress, state = internal_forces(mesh, {1: STEEL}, law.displacement, dtype=dtype, options=J2, state=state)
        law.compare(forces, stress, state, dtype, f"loading again to {plastic}")

    # a step of no length changes nothing
    forces_again, stress_again, again = internal_forces(mesh, {1: STEEL}, law.displacement, dtype=dtype, options=J2, state=state)
    check(np.abs(stress_again - stress).max() / YIELD, NO_STEP_TOL[dtype], "a step of no length, stress")
    check(np.abs(forces_again - forces).max() / np.abs(forces).max(), NO_STEP_TOL[dtype], "a step of no length, forces")
    assert np.array_equal(again.plastic_strain, state.plastic_strain)


#: A bar taken to a plastic strain of 5 % in fifty steps: the plastic strain against the logarithmic strain less the
#: stress over Young's modulus, which is what a true stress-strain curve gives (measured: 0.20 %; 0.15 % stay however
#: small the steps, measured with 500: the law is not that curve to the last digit, the two differ by the order of the
#: elastic strain, which is 0.18 % here). In five steps: 0.64 %; in one: 2.5 %. So the limit is twice the measured value,
#: not ten times: at ten times five steps would pass as well.
WALK_TOL = 4e-3
ONE_STEP_OFF = 0.02


@pytest.mark.parametrize("dtype", DTYPES)
def test_small_steps_follow_the_stress_strain_curve_and_one_large_step_does_not(dtype):
    """What one call means for material that yields: the answer depends on the steps taken. Fifty steps to a plastic
    strain of 5 % give the plastic strain of the stress-strain curve; one step to the same plastic strain ends at another
    stretch, 2.5 % from the curve. Every step of either is the closed form of the step."""
    mesh = bar()

    def walked(steps: int):
        law, state = Uniaxial(mesh), None
        for k in range(1, steps + 1):
            law.yield_to(0.05 * k / steps)
            forces, stress, state = internal_forces(mesh, {1: STEEL}, law.displacement, dtype=dtype, options=J2, state=state)
            law.compare(forces, stress, state, dtype, f"step {k} of {steps}")
        from_curve = np.log(law.axial) - stress[:, 0].mean() / E  # logarithmic strain less the elastic strain
        return abs(state.plastic_strain.mean() / from_curve - 1.0)

    check(walked(50), WALK_TOL, "fifty steps against the stress-strain curve")
    assert walked(1) > ONE_STEP_OFF


# ------------------------------------------------------------------------------------------- below yield
#: A pure volume change: normal and shear stress over the pressure and forces over the largest (measured: 1.0e-15,
#: 1.5e-15 and 2.8e-15 in double precision; 2.2e-7, 2.0e-7 and 1.4e-7 in single); what the state holds as elastic shape
#: change (measured: 5.1e-16 and 6.7e-8).
VOLUME_TOL = {"float64": 2.8e-14, "float32": 2.2e-6}
VOLUME_SHAPE_TOL = {"float64": 5.1e-15, "float32": 6.7e-7}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("stretch", [0.9, 1.1])
def test_a_pure_volume_change_stays_elastic(stretch, dtype):
    """Every line shorter or longer by a tenth: a pressure of 160 to 180 times the yield stress and no change of shape,
    so nothing yields. The stress is ``kappa / 2 (J^2 - 1) / J`` in every direction, and the forces are those of that
    pressure on the six faces of the body as it now is."""
    mesh = bar()
    forces, stress, state = internal_forces(mesh, {1: STEEL}, (stretch - 1.0) * mesh.nodes, dtype=dtype, options=J2)
    volume = stretch**3
    pressure = 0.5 * KAPPA * (volume * volume - 1.0) / volume
    assert abs(pressure) > 160 * YIELD
    expected = np.zeros((mesh.n_nodes, 3))
    for axis, names in enumerate((("x0", "x1"), ("y0", "y1"), ("z0", "z1"))):
        for side, name in zip((-1.0, 1.0), names, strict=True):
            expected += face_traction(mesh, BOX_FACES[name], side * pressure * stretch**2 * np.eye(3)[axis])
    check(np.abs(stress[:, :3] - pressure).max() / abs(pressure), VOLUME_TOL[dtype], "normal stress")
    check(np.abs(stress[:, 3:]).max() / abs(pressure), VOLUME_TOL[dtype], "shear stress")
    check(np.abs(forces - expected).max() / np.abs(expected).max(), VOLUME_TOL[dtype], "forces")
    assert not state.plastic_strain.any()
    check(np.abs(state.elastic_shape).max(), VOLUME_SHAPE_TOL[dtype], "elastic shape change")


#: The elastic law at a large stretch with a turn: Cauchy stress over Young's modulus (measured: 2.4e-15 in double
#: precision, 5.9e-7 in single).
ELASTIC_TOL = {"float64": 2.4e-14, "float32": 5.9e-6}
#: Nodal forces at strains of 1e-8 against K u with the stiffness matrix of scikit-fem (measured: 1.3e-8 in double
#: precision, which is the size of the strain: the law is not linear; 4.6e-7 in single, of which the limit is 9.4 times).
SMALL_STRAIN_TOL = {"float64": 1.3e-7, "float32": 4.3e-6}


@pytest.mark.parametrize("dtype", DTYPES)
def test_below_yield_one_step_is_the_elastic_law_of_the_model(dtype):
    """A stretch of up to 25 % and a turn of 75 degrees of material that cannot reach its yield stress: the Cauchy stress
    is ``(kappa / 2 (J^2 - 1) I + mu dev(J^(-2/3) F F^T)) / J``, the elastic law the plastic model is built on."""
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    gradient = rotation((0.3, -1.0, 0.7), np.deg2rad(75.0)) @ np.diag([1.25, 0.9, 1.1])
    _, stress, state = internal_forces(mesh, {1: STRONG}, homogeneous(mesh, gradient), dtype=dtype, options=J2)
    volume = np.linalg.det(gradient)
    shape = volume ** (-2.0 / 3.0) * gradient @ gradient.T
    sigma = (0.5 * KAPPA * (volume * volume - 1.0) * np.eye(3) + MU * (shape - np.trace(shape) / 3.0 * np.eye(3))) / volume
    check(np.abs(stress - six(sigma)).max() / E, ELASTIC_TOL[dtype], "stress")
    assert not state.plastic_strain.any()


@pytest.mark.parametrize("dtype", DTYPES)
def test_below_yield_at_small_strain_the_forces_are_stiffness_times_displacement(dtype):
    mesh = box_mesh((0.1, 0.08, 0.06), (2, 2, 2))
    stiff, _ = skfem_matrices(mesh, STEEL)
    u = 1e-9 * smooth_field(mesh, 0)
    forces, _, state = internal_forces(mesh, {1: STEEL}, u, dtype=dtype, options=J2)
    expected = (stiff @ u.reshape(-1)).reshape(-1, 3)
    check(np.abs(forces - expected).max() / np.abs(expected).max(), SMALL_STRAIN_TOL[dtype], "forces against K u")
    assert not state.plastic_strain.any()


#: The same displacement below yield in one step and in two, by way of another shape turned by 40 degrees: stress and
#: forces over their largest. Steel at strains of 0.1 % (measured: 1.1e-12 and 1.1e-12 in double precision), and material
#: that cannot yield at strains of 10 % (measured: 1.1e-6 and 1.1e-6: the elastic shape change is kept at unit volume to
#: third order in its size). In single precision the step that turns the material by 40 degrees at once loses digits that
#: the small steps of a run keep (measured: 7.1e-4 and 2.9e-4 for steel; 9.3e-6 and 4.1e-6 at the large strains, of
#: which the limit is 8.8 times).
TWO_STEP_TOL = {("steel", "float64"): 1.1e-11, ("steel", "float32"): 7.1e-3, ("strong", "float64"): 1.1e-5, ("strong", "float32"): 8.2e-5}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name, size", [("steel", 1e-3), ("strong", 0.1)])
def test_steps_in_which_nothing_yields_do_not_depend_on_the_way(name, size, dtype):
    mesh = bar()
    mat = STEEL if name == "steel" else STRONG
    by_way_of = rotation((1.0, 2.0, -0.5), np.deg2rad(40.0)) @ (np.eye(3) + size * np.array([[0.5, 0.3, -0.2], [0.1, -0.4, 0.25], [0.0, 0.35, 0.3]]))
    end = homogeneous(mesh, np.eye(3) + size * np.array([[-0.3, 0.2, 0.1], [0.4, 0.5, -0.15], [0.2, -0.1, 0.2]]))
    forces, stress, direct = internal_forces(mesh, {1: mat}, end, dtype=dtype, options=J2)
    _, _, half_way = internal_forces(mesh, {1: mat}, homogeneous(mesh, by_way_of), dtype=dtype, options=J2)
    forces_two, stress_two, two = internal_forces(mesh, {1: mat}, end, dtype=dtype, options=J2, state=half_way)
    assert not direct.plastic_strain.any() and not half_way.plastic_strain.any() and not two.plastic_strain.any()
    check(np.abs(stress_two - stress).max() / np.abs(stress).max(), TWO_STEP_TOL[name, dtype], "stress")
    check(np.abs(forces_two - forces).max() / np.abs(forces).max(), TWO_STEP_TOL[name, dtype], "forces")


# ---------------------------------------------------------------------------------- a turn of yielded material
#: Yielded material turned by 137 degrees in a second step: moved with it by about the size of the body (near) or by
#: 112 m (far), or a bar of the same elements that is 200 times as long, 4 m, turned about one end (long). Stress and
#: forces against the turned ones of the first step, over their largest, what the state holds against its turned
#: values, and the plastic strain the turn added.
#: In single precision a turn this far in one step loses digits that the small steps of a run keep, and it loses the
#: same ones near, far and long: the element kernel of such a step reads the change of displacement in double
#: precision and takes its differences inside the element, so neither a move of the body this far nor the number of
#: its elements enters, only their shape (these are four times as long as wide; cubes lose an eighth of it in the
#: forces and two thirds in the stress, and elements 16 times as long as wide 4.5 times as much in both, see
#: ``internal_forces``). Read at the nodes in single precision, as a time step reads its velocity, the forces of the
#: long bar were wrong by 90 % of their size and those of the far one by 5.9 times it; with the mean of the change
#: taken off first, which is what this step did before, the far one was as the near one and the forces of the long one
#: were wrong by 43 % (stress 6.3 %, plastic strain added 7.5e-5).
#: In double precision the far and the long case lose the digits that 112 m and 4 m take from a displacement.
#: Measured, in that order: 4.0e-12, 1.3e-11, 2.9e-12 and 2.5e-15 near, 7.9e-9, 5.0e-8, 7.9e-9 and 6.8e-12 far and
#: 1.3e-9, 6.3e-9, 1.1e-9 and 7.1e-13 long in double precision; 1.1e-3, 2.9e-3, 8.7e-4 and 5.7e-7 in single, the same
#: near, far and long to the last digit.
TURN_STRESS_TOL = {("near", "float64"): 4.1e-11, ("far", "float64"): 7.9e-8, ("long", "float64"): 1.3e-8, "float32": 1.1e-2}
TURN_FORCE_TOL = {("near", "float64"): 1.3e-10, ("far", "float64"): 5.0e-7, ("long", "float64"): 6.3e-8, "float32": 2.9e-2}
TURN_HELD_TOL = {("near", "float64"): 3.0e-11, ("far", "float64"): 7.9e-8, ("long", "float64"): 1.1e-8, "float32": 8.7e-3}
TURN_STRAIN_TOL = {("near", "float64"): 2.6e-14, ("far", "float64"): 6.8e-11, ("long", "float64"): 7.1e-12, "float32": 5.7e-6}


def turn_limit(limits: dict, where: str, dtype: str) -> float:
    """One limit in single precision, wherever the body is and however long: that is what the test is for."""
    return limits["float32"] if dtype == "float32" else limits[where, dtype]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("where", ["near", "far", "long"])
def test_a_rigid_turn_of_yielded_material_turns_its_stress_and_adds_no_plastic_strain(where, dtype):
    """The second step is a turn and a shift of the body as the first step left it. The stress, the forces and the elastic
    shape change the state holds turn with it, and nothing yields further. Neither a move of the body by 112 m nor how
    many elements it has along enters what single precision loses in such a step (``internal_forces`` says from what
    distance a move does)."""
    mesh = box_mesh((4.0, 0.005, 0.005), (400, 2, 2)) if where == "long" else bar()
    first = homogeneous(mesh, np.eye(3) + np.array([[0.02, 0.012, 0.0], [0.0, -0.008, 0.006], [0.004, 0.0, -0.011]]))
    forces, stress, state = internal_forces(mesh, {1: STEEL}, first, dtype=dtype, options=J2)
    assert state.plastic_strain.min() > 0.015  # all of it has yielded (measured: 0.020)
    turn = rotation((1.0, 2.0, -0.5), np.deg2rad(137.0))
    shift = {"near": 1.0, "far": 3000.0, "long": 0.0}[where]
    turned = (mesh.nodes + first) @ turn.T - mesh.nodes + np.array([0.02, -0.01, 0.03]) * shift
    forces_turned, stress_turned, state_turned = internal_forces(mesh, {1: STEEL}, turned, dtype=dtype, options=J2, state=state)

    def with_the_body(values):
        full = turn @ matrix(values) @ turn.T
        return np.stack([full[..., 0, 0], full[..., 1, 1], full[..., 2, 2], full[..., 0, 1], full[..., 1, 2], full[..., 0, 2]], -1)

    check(np.abs(stress_turned - with_the_body(stress)).max() / np.abs(stress).max(), turn_limit(TURN_STRESS_TOL, where, dtype), "stress")
    check(np.abs(forces_turned - forces @ turn.T).max() / np.abs(forces).max(), turn_limit(TURN_FORCE_TOL, where, dtype), "forces")
    check(np.abs(state_turned.elastic_shape - with_the_body(state.elastic_shape)).max() / np.abs(state.elastic_shape).max(),
          turn_limit(TURN_HELD_TOL, where, dtype), "elastic shape change")
    check(np.abs(state_turned.plastic_strain - state.plastic_strain).max(), turn_limit(TURN_STRAIN_TOL, where, dtype), "plastic strain")


#: Two bars that share no node, of which one stays where it is: its forces against those before, over the largest
#: (measured: 1.5e-15 in double precision; 9.9e-7 in single, of which the limit is 8.3 times).
STAYED_TOL = {"float64": 1.5e-14, "float32": 8.2e-6}


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_part_that_moves_far_from_another_keeps_the_digits_of_its_step(dtype):
    """Two yielded bars in one mesh that share no node. In the second step one stays, and the other is turned by 137
    degrees and moved 112 m. The bar that stayed has the forces it had; the one that moved has the answer of the far
    case of the test above, to its limits. (The change of displacement is read in double precision, element by
    element. Read at the nodes in single precision, the forces of the bar that moved were wrong by 5.9 times their
    size.)"""
    one = bar()
    mesh, n = join([one, one]), one.n_nodes
    first_one = homogeneous(one, np.eye(3) + np.array([[0.02, 0.012, 0.0], [0.0, -0.008, 0.006], [0.004, 0.0, -0.011]]))
    first = np.vstack([first_one, first_one])
    mats = {1: STEEL, 2: STEEL}
    forces, _, state = internal_forces(mesh, mats, first, dtype=dtype, options=J2)
    turn = rotation((1.0, 2.0, -0.5), np.deg2rad(137.0))
    moved = first.copy()
    moved[n:] = (one.nodes + first_one) @ turn.T - one.nodes + 3000.0 * np.array([0.02, -0.01, 0.03])
    forces_moved, _, state_moved = internal_forces(mesh, mats, moved, dtype=dtype, options=J2, state=state)
    largest = np.abs(forces).max()
    check(np.abs(forces_moved[:n] - forces[:n]).max() / largest, STAYED_TOL[dtype], "forces of the bar that stayed")
    check(np.abs(forces_moved[n:] - forces[n:] @ turn.T).max() / largest, turn_limit(TURN_FORCE_TOL, "far", dtype), "forces of the bar that moved")
    check(np.abs(state_moved.plastic_strain - state.plastic_strain).max(), turn_limit(TURN_STRAIN_TOL, "far", dtype), "plastic strain")


# ------------------------------------------------------------------------- against the implicit solver's plasticity
def weaker(scale: float):
    """Steel with its yield stress, its hardening curve and so its strains at yield scaled down."""
    curve = [(scale * stress, scale * strain) for stress, strain in CURVE]
    return material(E=E, nu=NU, rho=7800.0, yield_strength=scale * YIELD, plastic_curve=curve)


#: Three steps on a field that is not uniform against the return mapping of the implicit solver at small strain
#: (``fea.nonlinear.plasticity``, through its element kernel), at every integration point: nodal forces, plastic strain
#: and stress deviator, each over its largest, and how far the largest nodal von Mises stress is above the largest of
#: the points. The two are the same law in the limit of small strain, and what is measured is their difference, which
#: is as large as the strain: 5.5e-3, 3.0e-3, 3.2e-3 and 3.9e-4 with steel (strains to 0.17 %), and a hundredth of each
#: (5.5e-5, 3.0e-5, 3.2e-5 and 3.9e-6) with a hundredth of the yield stress and so of the strains, in either precision.
#: The limits are per unit of that scale and twice the measured values, not ten times: a limit that goes down with the
#: strain holds the kernel to four digits at the small strains, which ten times the value at the strains of steel
#: would not.
SMALL_FORCE_TOL, SMALL_STRAIN_PLASTIC_TOL, SMALL_STRESS_TOL, SMALL_NODAL_TOL = 1.1e-2, 6e-3, 6.4e-3, 8e-4
#: Size of the displacement fields of that test for steel, in metres.
SMALL_FIELD_SIZE = 1.2e-4


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scale", [1.0, 0.01])
def test_steps_at_small_strain_match_the_return_mapping_of_the_implicit_solver(scale, dtype):
    """Load, a second step that takes most of the first away and loads another way, and a third further on: part of the
    body yields in each. The explicit kernel is walked with ``internal_forces``, the implicit one with its own state."""
    mesh = box_mesh((0.1, 0.08, 0.06), (3, 2, 2))
    mat = weaker(scale)
    size = SMALL_FIELD_SIZE * scale
    steps = [size * smooth_field(mesh, 0), size * (0.4 * smooth_field(mesh, 0) + 0.9 * smooth_field(mesh, 1)),
             size * (1.5 * smooth_field(mesh, 1) - 0.5 * smooth_field(mesh, 0))]
    reference = ElementKernel(mesh, {1: mat}, "j2_small", rule_points=4, threads=1)
    shares = []
    try:
        state, theirs = None, reference.new_state()
        for k, u in enumerate(steps):
            forces, stress, state = internal_forces(mesh, {1: mat}, u, dtype=dtype, options=J2, state=state)
            answer = reference.evaluate(u.reshape(-1), theirs, tangent=False)
            theirs = answer.state
            shares.append(((theirs.peeq > 0.0).mean(), answer.yielding.mean()))  # points that have yielded, and that yield in this step
            expected = answer.f_int.reshape(-1, 3)
            check(np.abs(forces - expected).max() / np.abs(expected).max(), SMALL_FORCE_TOL * scale, f"step {k}, forces")
            check(np.abs(state.plastic_strain - theirs.peeq).max() / theirs.peeq.max(), SMALL_STRAIN_PLASTIC_TOL * scale, f"step {k}, plastic strain")
            ours, their_deviator = MU * deviator(state.elastic_shape), deviator(answer.stress_ip)
            check(np.abs(ours - their_deviator).max() / np.abs(their_deviator).max(), SMALL_STRESS_TOL * scale, f"step {k}, stress deviator")
            # the nodal stress is the one a run stores: no more than the points hold (the straight fit to the nodes alone
            # is 14 % above them for the first of these fields in material that cannot yield)
            check(von_mises(stress).max() / von_mises(answer.stress_ip).max() - 1.0, SMALL_NODAL_TOL * scale, f"step {k}, nodal stress over that of the points")
    finally:
        reference.close()
    # measured: 59 % of the points yield in the first step; 77 % have yielded after the second, in which 49 % yield; then all
    assert 0.5 < shares[0][0] < 0.7 and shares[1][1] < 0.6 < shares[1][0] and shares[2][1] == 1.0


def twisted(mesh, rate: float, turn: float) -> np.ndarray:
    """Displacement of a bar along x that is twisted by ``rate`` radians per metre about its axis and then turned as a
    whole by ``turn`` radians about another axis. A twist changes no volume."""
    centre = 0.5 * (mesh.nodes.min(axis=0) + mesh.nodes.max(axis=0))
    rel = mesh.nodes - centre
    c, s = np.cos(rate * rel[:, 0]), np.sin(rate * rel[:, 0])
    new = np.column_stack([rel[:, 0], c * rel[:, 1] - s * rel[:, 2], s * rel[:, 1] + c * rel[:, 2]])
    return new @ rotation((1.0, 2.0, -0.5), turn).T + centre - mesh.nodes


#: A bar twisted to a shear strain of 5 % at its corners in 25 steps, while it turns by 60 degrees, against the
#: finite-strain plasticity of the implicit solver (its ``j2_log`` model, plasticity in logarithmic strain): nodal forces
#: over their largest (measured: 0.51 % in double precision, 0.52 % in single) and plastic strain at every integration
#: point over its largest (measured: 9.8e-5 and 1.0e-4). The forces differ by what the two elastic laws differ by, the
#: order of the elastic strain (the yield stress over the shear modulus, 0.4 %). Their limit is twice the measured value
#: and not ten times: the same twist in one step is 2.8 % from the implicit answer, and would pass at ten times.
TWIST_FORCE_TOL, TWIST_STRAIN_TOL = 1e-2, 1e-3
#: No net force and no net moment of the internal forces of the twisted bar, over the largest force and over that times
#: the length of the bar (measured: 2.4e-15 and 1.7e-15 in double precision; 8.4e-7 and 4.2e-7 in single, of which the
#: limit is 7.8 times).
BALANCE_TOL = {"float64": 2.3e-14, "float32": 6.6e-6}


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_bar_twisted_in_steps_matches_the_finite_strain_plasticity_of_the_implicit_solver(dtype):
    """Finite strain, a field that is not uniform, and a body that turns while it yields. The two laws are not the same
    one: both are J2 plasticity with the same hardening curve, on elastic laws that differ by the order of the elastic
    strain. A twist keeps the volume, so the volume part of the two laws, which differs more, stays out of it."""
    mesh = box_mesh((0.1, 0.02, 0.02), (4, 2, 2))
    rate, turn, steps = 0.05 / (0.01 * np.sqrt(2.0)), np.deg2rad(60.0), 25
    reference = ElementKernel(mesh, {1: STEEL}, "j2_log", rule_points=4, threads=1)
    try:
        state, theirs = None, reference.new_state()
        for k in range(1, steps + 1):
            u = twisted(mesh, rate * k / steps, turn * k / steps)
            forces, _, state = internal_forces(mesh, {1: STEEL}, u, dtype=dtype, options=J2, state=state)
            answer = reference.evaluate(u.reshape(-1), theirs, tangent=False)
            theirs = answer.state
    finally:
        reference.close()
    expected = answer.f_int.reshape(-1, 3)
    assert theirs.peeq.max() > 0.02 and theirs.peeq.min() > 0.0  # all of the bar has yielded (measured: 0.0026 to 0.0235)
    check(np.abs(forces - expected).max() / np.abs(expected).max(), TWIST_FORCE_TOL, "forces")
    check(np.abs(state.plastic_strain - theirs.peeq).max() / theirs.peeq.max(), TWIST_STRAIN_TOL, "plastic strain")
    # the internal forces of any stress field are in balance: no net force, and no net moment on the deformed shape
    largest = np.abs(forces).max()
    check(np.abs(forces.sum(axis=0)).max() / largest, BALANCE_TOL[dtype], "net force")
    check(np.abs(np.cross(mesh.nodes + u, forces).sum(axis=0)).max() / (largest * 0.1), BALANCE_TOL[dtype], "net moment")


# ------------------------------------------------------------------------------------- heat, two bodies, refusals
#: Heat with the plastic model: a body grown by its expansion, forces and stress over those of the same shape without
#: heat (measured: 8.6e-16 and 8.0e-16 in double precision, 2.1e-7 and 2.5e-7 in single), and a held body, stress against
#: the closed form (measured: 1.2e-14 and 2.4e-7).
HEAT_FREE_TOL = {"float64": 8.6e-15, "float32": 2.5e-6}
HEAT_HELD_TOL = {"float64": 1.2e-13, "float32": 2.4e-6}


@pytest.mark.parametrize("dtype", DTYPES)
def test_heat_strains_a_plastic_body_by_its_volume_only(dtype):
    """A body that is free to grow by its expansion has no stress. A held one has the pressure of its volume change,
    ``kappa / 2 (J^2 - 1) / J`` with ``J = (1 + x)^-3``, three times the yield stress here, and does not yield: heat
    changes no shape."""
    mesh, x = box_mesh((0.1, 0.08, 0.06), (3, 2, 2)), 2e-3
    heat = ThermalStrain(np.full(mesh.n_tets, x))
    forces, stress, state = internal_forces(mesh, {1: STEEL}, x * mesh.nodes, dtype=dtype, options=J2, thermal=heat)
    cold_forces, cold_stress, _ = internal_forces(mesh, {1: STEEL}, x * mesh.nodes, dtype=dtype, options=J2)
    check(np.abs(forces).max() / np.abs(cold_forces).max(), HEAT_FREE_TOL[dtype], "forces of the grown body")
    check(np.abs(stress).max() / np.abs(cold_stress).max(), HEAT_FREE_TOL[dtype], "stress of the grown body")
    assert not state.plastic_strain.any()

    _, stress, state = internal_forces(mesh, {1: STEEL}, np.zeros_like(mesh.nodes), dtype=dtype, options=J2, thermal=heat)
    volume = (1.0 + x) ** -3
    pressure = 0.5 * KAPPA * (volume * volume - 1.0) / volume
    assert -pressure > 3.0 * YIELD
    check(np.abs(stress[:, :3] - pressure).max() / abs(pressure), HEAT_HELD_TOL[dtype], "normal stress of the held body")
    check(np.abs(stress[:, 3:]).max() / abs(pressure), HEAT_HELD_TOL[dtype], "shear stress of the held body")
    assert not state.plastic_strain.any()


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_settings_of_a_run_change_nothing_in_a_step_of_the_plastic_model(dtype):
    """The step has no time in it: the bulk viscosity and the stiffness damping answer no velocity here, the mass
    damping and a body acceleration are no forces of the material, and the highest stress of every element is not
    asked for. With any of them set, and with heat, the answer is the one without, to the last bit. (It also runs
    every element kernel a step of the plastic model can use: with and without heat, with and without the peak.)"""
    mesh = bar()
    first = homogeneous(mesh, np.eye(3) + np.diag([0.01, -0.004, -0.004]))
    second = homogeneous(mesh, rotation((1.0, 2.0, -0.5), np.deg2rad(20.0)) @ (np.eye(3) + np.diag([0.012, -0.004, -0.005])))
    heat = ThermalStrain(np.linspace(0.0, 1e-3, mesh.n_tets))
    settings = {
        "stiffness damping": dict(stiffness_damping=1e-6),
        "bulk viscosity": dict(bulk_viscosity_linear=0.5, bulk_viscosity_quadratic=3.0),
        "no peak stress": dict(peak_stress=False),
        "mass damping and gravity": dict(mass_damping=50.0, body_acceleration=(0.0, 0.0, -9.81)),
    }
    for thermal in (None, heat):
        def walk(options, thermal=thermal):
            _, _, state = internal_forces(mesh, {1: STEEL}, first, dtype=dtype, options=options, thermal=thermal)
            return internal_forces(mesh, {1: STEEL}, second, dtype=dtype, options=options, thermal=thermal, state=state)

        forces, stress, state = walk(J2)
        assert state.plastic_strain.min() > 0.005  # all of it yields (measured: 0.0097, with heat and without)
        for what, values in settings.items():
            other_forces, other_stress, other = walk(ExplicitOptions(material_model="j2", **values))
            assert np.array_equal(other_forces, forces) and np.array_equal(other_stress, stress), what
            assert np.array_equal(other.elastic_shape, state.elastic_shape) and np.array_equal(other.plastic_strain, state.plastic_strain), what


@pytest.mark.parametrize("dtype", DTYPES)
def test_two_bodies_of_which_one_is_plastic(dtype):
    """Half of a bar is neo-Hookean and half plastic. Away from the surface the two share, the forces are those of a
    bar that is all of the one model or all of the other, number for number, and the state of the elastic half stays
    empty."""
    mesh = box_mesh((0.1, 0.02, 0.02), (4, 2, 2))
    second = mesh.nodes[mesh.tets[:, :4], 0].mean(axis=1) > 0.05
    two = dataclasses.replace(mesh, tet_body=np.where(second, 2, 1).astype(np.int32))
    u = 4e-4 * smooth_field(mesh, 0)
    mats = {1: STEEL, 2: STEEL}
    mixed = ExplicitOptions(material_model={1: "neo_hookean", 2: "j2"})
    forces, _, state = internal_forces(two, mats, u, dtype=dtype, options=mixed)
    elastic, _ = internal_forces(mesh, {1: STEEL}, u, dtype=dtype, options=ExplicitOptions(material_model="neo_hookean"))
    plastic, _, all_plastic = internal_forces(mesh, {1: STEEL}, u, dtype=dtype, options=J2)
    in_first, in_second = np.zeros(mesh.n_nodes, bool), np.zeros(mesh.n_nodes, bool)
    in_first[mesh.tets[~second]] = True
    in_second[mesh.tets[second]] = True
    assert (in_first & in_second).any() and (in_first & ~in_second).any() and (in_second & ~in_first).any()
    assert np.array_equal(forces[in_first & ~in_second], elastic[in_first & ~in_second])
    assert np.array_equal(forces[in_second & ~in_first], plastic[in_second & ~in_first])
    assert np.array_equal(state.plastic_strain[second], all_plastic.plastic_strain[second]) and state.plastic_strain[second].max() > 0.0
    assert not state.plastic_strain[~second].any() and not state.elastic_shape[~second].any()
    # that state goes into the next call as it is; one with values where the kernel reads none is refused, not dropped
    _, _, onward = internal_forces(two, mats, 1.5 * u, dtype=dtype, options=mixed, state=state)
    assert (onward.plastic_strain[second] >= state.plastic_strain[second]).all() and onward.plastic_strain.max() > state.plastic_strain.max()
    assert not onward.plastic_strain[~second].any() and not onward.elastic_shape[~second].any()
    with pytest.raises(InputError, match="does not use the j2 model"):
        internal_forces(two, mats, 1.5 * u, dtype=dtype, options=mixed, state=all_plastic)


def test_what_a_step_of_the_plastic_model_refuses():
    mesh = bar()
    u = np.zeros((mesh.n_nodes, 3))
    _, _, state = internal_forces(mesh, {1: STEEL}, u, options=J2)
    # a velocity: the forces of bulk viscosity and stiffness damping are not built for a step of the plastic model
    with pytest.raises(NotSupportedError) as refused:
        internal_forces(mesh, {1: STEEL}, u, options=J2, velocity=np.zeros((mesh.n_nodes, 3)))
    assert refused.value.code == "plastic_step_velocity" and "velocity" in str(refused.value)
    # a state where no body is plastic
    with pytest.raises(InputError, match="no body uses the j2 model"):
        internal_forces(mesh, {1: STEEL}, u, state=state)
    # what is not a state, a state of another mesh, and values no state can hold
    with pytest.raises(InputError, match="PlasticState"):
        internal_forces(mesh, {1: STEEL}, u, options=J2, state=(u, state.elastic_shape, state.plastic_strain))
    other = box_mesh((0.02, 0.005, 0.005), (3, 2, 2))
    with pytest.raises(InputError, match="for this mesh"):
        internal_forces(other, {1: STEEL}, np.zeros((other.n_nodes, 3)), options=J2, state=state)
    with pytest.raises(InputError, match="displacement of the plastic state"):
        internal_forces(mesh, {1: STEEL}, u, options=J2, state=dataclasses.replace(state, displacement=np.zeros(5)))
    with pytest.raises(InputError, match="cannot be negative"):
        internal_forces(mesh, {1: STEEL}, u, options=J2, state=dataclasses.replace(state, plastic_strain=state.plastic_strain - 1e-3))
    with pytest.raises(InputError, match="finite"):
        internal_forces(mesh, {1: STEEL}, u, options=J2, state=dataclasses.replace(state, elastic_shape=np.full_like(state.elastic_shape, np.nan)))
    # a displacement that is not finite at one node, of the call or of the state: the step would hand back a state that
    # is none (measured before it was refused: the elastic shape not a number in all 48 elements, the plastic strain as
    # it went in, and forces that are not numbers at all 125 nodes)
    for value in (np.nan, np.inf):
        broken = u.copy()
        broken[3, 1] = value
        with pytest.raises(InputError, match="finite"):
            internal_forces(mesh, {1: STEEL}, broken, options=J2, state=state)
        with pytest.raises(InputError, match="finite"):
            internal_forces(mesh, {1: STEEL}, broken, options=J2)
        with pytest.raises(InputError, match="finite"):
            internal_forces(mesh, {1: STEEL}, u, options=J2, state=dataclasses.replace(state, displacement=broken))
    # a precision that is none of the two (it was taken as single precision without a word)
    with pytest.raises(InputError, match="dtype must be 'float32' or 'float64'"):
        internal_forces(mesh, {1: STEEL}, u, options=J2, dtype="double")


def test_a_state_that_no_material_holds_is_refused():
    """The elastic shape of a state is ``bbar_e - I`` of a tensor that is positive definite and at unit volume. A state
    that is not is refused, where it was taken as it is: the kernel reads the trace of what it is given into the
    stiffness of the return to the yield surface and stores a shape at unit volume again (measured with 0.2 I added, a
    volume of 1.73: the forces 1.3 % from those of the state as it was, the plastic strain 0.010501 against 0.010446,
    and nothing of the added volume in the state handed back)."""
    mesh = bar()
    first = homogeneous(mesh, np.eye(3) + np.diag([0.01, -0.004, -0.004]))
    second = homogeneous(mesh, np.eye(3) + np.diag([0.012, -0.004, -0.005]) + 0.004 * np.outer([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
    _, _, state = internal_forces(mesh, {1: STEEL}, first, options=J2)
    assert state.plastic_strain.min() > 0.005  # all of it has yielded (measured: 0.0080)

    def step(shape):
        return internal_forces(mesh, {1: STEEL}, second, options=J2, state=dataclasses.replace(state, elastic_shape=shape))

    eye, size = six(np.eye(3)), np.abs(state.elastic_shape).max()
    everywhere = (mesh.n_tets, 4, 1)
    no_state = {
        "a volume of 1.73": state.elastic_shape + 0.2 * eye,
        "not positive": np.tile(-2.0 * eye, everywhere),
        # det(bbar_e) is one, and two of its directions are turned inside out
        "inside out at unit volume": np.tile(np.array([-2.0, -2.0, 0.0, 0.0, 0.0, 0.0]), everywhere),
        # twice the elastic strain deviator, with the trace that keeps the volume left out: its volume is off by half the
        # square of its size (measured: 5.6e-6, where 1.1e-8 is taken)
        "the deviator alone": deviator(state.elastic_shape),
        # measured: a volume off by 8.2e-8, where 1.1e-8 is taken
        "a trace off by 1e-5 of the largest number": state.elastic_shape + 1e-5 * size * eye,
    }
    for what, shape in no_state.items():
        with pytest.raises(InputError, match="no material holds"):
            step(shape)
            pytest.fail(f"a state with {what} was taken")
    # what rounding to single precision does to the numbers is taken: a trace off by 1e-7 of the largest number (a volume
    # off by 8.2e-10), and the forces are those of the state as it was (measured: to 2.0e-11 of the largest)
    forces, _, _ = step(state.elastic_shape)
    rounded, _, _ = step(state.elastic_shape + 1e-7 * size * eye)
    check(np.abs(rounded - forces).max() / np.abs(forces).max(), 2e-10, "forces of a state with a rounded trace")


#: A step of no length from a state at large elastic strain, the state the kernel made and one made by hand at a
#: determinant of exactly one: the stress against that of the call before, over its largest (measured: 3.8e-16 and
#: 8.1e-15 in double precision; 2.5e-6 and 2.4e-6 where the state or the call is in single precision).
SAME_STATE_TOL = {"float64": 8e-14, "float32": 2.5e-5}


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_states_of_the_kernel_are_taken_and_so_is_one_at_exactly_unit_volume(dtype):
    """At elastic strains far above those of any metal the check of a state takes what the kernel itself hands back,
    in either precision: there the series the kernel keeps the volume with leaves the determinant visibly off one
    (measured: by 1.0e-4 at stretches of 1.25, 0.9 and 1.1, and by 1.5 at 0.4, 1.5 and 1.6). And it takes the tensor
    of the definition, whose determinant is one. The series ends at an elastic stretch of two: the state the kernel
    makes beyond it is not positive definite, and the next call says so. (The other end, material with no strain
    that a step turned, is the test below.)"""
    mesh = bar()
    turn = rotation((0.3, -1.0, 0.7), np.deg2rad(75.0))
    for stretches, off_one in (((1.25, 0.9, 1.1), 5e-5), ((0.4, 1.5, 1.6), 1.0)):
        gradient = turn @ np.diag(stretches)
        u = homogeneous(mesh, gradient)
        _, stress, state = internal_forces(mesh, {1: STRONG}, u, dtype=dtype, options=J2)
        assert not state.plastic_strain.any()
        assert np.abs(np.linalg.det(np.eye(3) + matrix(state.elastic_shape)) - 1.0).min() > off_one
        for other in DTYPES:  # a state made in one precision goes into a call of the other
            _, again, _ = internal_forces(mesh, {1: STRONG}, u, dtype=other, options=J2, state=state)
            check(np.abs(again - stress).max() / np.abs(stress).max(), SAME_STATE_TOL["float32" if "float32" in (dtype, other) else "float64"],
                  f"stretches {stretches}, the state of the kernel into a call in {other}")
        exact = np.linalg.det(gradient) ** (-2.0 / 3.0) * gradient @ gradient.T - np.eye(3)
        by_hand = PlasticState(u, np.tile(six(exact), (mesh.n_tets, 4, 1)), np.zeros((mesh.n_tets, 4)))
        _, same, _ = internal_forces(mesh, {1: STRONG}, u, dtype=dtype, options=J2, state=by_hand)
        check(np.abs(same - stress).max() / np.abs(stress).max(), SAME_STATE_TOL[dtype], f"stretches {stretches}, a state made by hand")
    # where the series ends (measured: the smallest eigenvalue of I + elastic_shape is 0.30 at a stretch of 1.9 at unit
    # volume, 0.03 at 2.05, -0.09 at 2.1 and -0.41 at 2.2)
    for stretch, taken in ((1.9, True), (2.2, False)):
        u = homogeneous(mesh, np.diag([stretch, stretch**-0.5, stretch**-0.5]))
        _, _, state = internal_forces(mesh, {1: STRONG}, u, dtype=dtype, options=J2)
        assert not state.plastic_strain.any()
        if taken:
            internal_forces(mesh, {1: STRONG}, u, dtype=dtype, options=J2, state=state)
        else:
            with pytest.raises(InputError, match="no material holds"):
                internal_forces(mesh, {1: STRONG}, u, dtype=dtype, options=J2, state=state)


# --------------------------------------------------------------- material with no strain that a step has turned
#: A stretch next to nothing beside the first turn of the test below, at which the check of a state still refused
#: states of the kernel before it had ``SHAPE_DUST`` (in single precision a stress of 20 kPa in steel).
NEXT_TO_NOTHING = {"float64": 1e-15, "float32": 1e-7}
#: Bars turned four times with no strain in them and then stretched past yield: their plastic strain against that of a
#: bar stretched the same way from nothing, with no turn before (measured: 5.4e-15 in double precision; 2.4e-6 in
#: single, where every turn leaves its rounding in the state).
TURNED_FIRST_TOL = {"float64": 5.4e-14, "float32": 2.4e-5}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("stretched", [False, True])
def test_the_state_of_material_that_a_step_turned_with_no_strain_in_it_goes_into_the_next_call(stretched, dtype):
    """A history may start with a turn of material that carries no strain, or next to none. The elastic shape the
    kernel hands back for it is what rounding leaves, and that is not at unit volume to a share of its own numbers:
    the kernel takes the mean off the diagonal of the tensor it has, and the mean it takes off is rounded. The check
    of a state allowed a share of the numbers alone and refused such states of the kernel (measured on the first call
    of this test: at 12 of its 180 turns in double precision and at 16 in single with no strain, at 7 and at 7 with
    the stretch).

    One mesh of bars that share no node. One is stretched past yield in the first call and further in the second, and
    stays where it is. The other 180 are turned by 1 to 180 degrees in the first call, with no strain or with a
    stretch next to nothing; left there in the second call; turned on three times, each by a turn of its own; and
    then stretched past yield as they lie. Every state goes into the next call, the last one into a step of no
    length, and the state of the first call also into a call of the other precision. At the end the bars that were
    turned hold the plastic strain of the one that was stretched with no turn.

    A state of that material made by hand as the definition has it, ``bbar_e - I`` in double precision, is taken as
    well. And what the check allows for all this is not wide: with 1e-12 added to the diagonal of the turned bars, a
    volume off by 3e-12, the state is refused (the kernel leaves 8.5e-14 at most, see ``SHAPE_DUST`` in the solver).
    """
    one = bar()
    first_turns = [rotation((1.0, 2.0, -0.5), np.deg2rad(float(degrees))) for degrees in range(1, 181)]
    mesh, ne = join([one] * (1 + len(first_turns))), one.n_tets
    mats = {body: STEEL for body in range(1, len(first_turns) + 2)}
    yielded, further = np.eye(3) + np.diag([0.01, -0.004, -0.004]), np.eye(3) + np.diag([0.012, -0.004, -0.005])
    next_to_none = np.eye(3) + (NEXT_TO_NOTHING[dtype] if stretched else 0.0) * np.diag([1.0, -0.3, -0.3])

    def field(first, gradients):
        return np.vstack([homogeneous(one, gradient) for gradient in (first, *gradients)])

    rng = np.random.default_rng(1)
    turns = first_turns
    walk = [field(yielded, [turn @ next_to_none for turn in turns]), field(further, [turn @ next_to_none for turn in turns])]
    for _ in range(3):
        turns = [rotation(rng.normal(size=3), np.deg2rad(rng.uniform(0.0, 180.0))) @ turn for turn in turns]
        walk.append(field(further, [turn @ next_to_none for turn in turns]))
    walk.append(field(further, [turn @ yielded for turn in turns]))

    state, states = None, []
    for u in walk:
        _, _, state = internal_forces(mesh, mats, u, dtype=dtype, options=J2, state=state)
        states.append(state)
    internal_forces(mesh, mats, walk[-1], dtype=dtype, options=J2, state=state)
    internal_forces(mesh, mats, walk[1], dtype=DTYPES[1 - DTYPES.index(dtype)], options=J2, state=states[0])
    assert states[0].plastic_strain[:ne].min() > 0.005  # the first bar has yielded (measured: 0.0080)
    assert not any(reached.plastic_strain[ne:].any() for reached in states[:-1])
    check(np.abs(state.plastic_strain[ne:].reshape(-1, ne, 4) - states[0].plastic_strain[:ne]).max(), TURNED_FIRST_TOL[dtype],
          "plastic strain of the bars that were turned first")

    # by hand: the tensor of the definition for the gradient of the first call, computed in double precision (measured:
    # its volume is off by up to 1.0e-15, the rounding of numbers at one; with no strain its own numbers are 4.4e-16 at
    # most, and the check refused it at 175 of the 180 turns)
    exact = [six(np.linalg.det(gradient) ** (-2.0 / 3.0) * gradient @ gradient.T - np.eye(3)) for gradient in (turn @ next_to_none for turn in first_turns)]
    by_hand = np.concatenate([states[0].elastic_shape[:ne]] + [np.tile(shape, (ne, 4, 1)) for shape in exact])
    internal_forces(mesh, mats, walk[1], dtype=dtype, options=J2, state=dataclasses.replace(states[0], elastic_shape=by_hand))

    off = states[0].elastic_shape.copy()
    off[ne:, :, :3] += 1e-12
    with pytest.raises(InputError, match="no material holds"):
        internal_forces(mesh, mats, walk[1], dtype=dtype, options=J2, state=dataclasses.replace(states[0], elastic_shape=off))
