"""Options, load and boundary-condition records, and the result of an explicit run.

Every threshold here is a suggestion for the owner to review; each one is a named default.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fea.core.results import ResultStep
from fea.explicit.extras import default_of

# The values below that a study can set are written in ``fea.explicit.extras``, the table of the ``explicit_`` options.
#: Fraction of the estimated stable time step that is actually used.
DEFAULT_DT_SAFETY = default_of("explicit_dt_safety")

#: Linear and quadratic bulk viscosity coefficients (the usual defaults of commercial explicit codes).
#: The linear term damps ringing behind a wave front in the highest element mode; the quadratic term
#: acts in compression only and spreads a shock over a few elements.
DEFAULT_BULK_VISCOSITY_LINEAR, DEFAULT_BULK_VISCOSITY_QUADRATIC = default_of("explicit_bulk_viscosity")

#: Mass-proportional damping coefficient alpha [1/s]; the damping force is ``-alpha m v``. Off by default.
DEFAULT_MASS_DAMPING = 0.0
DEFAULT_STIFFNESS_DAMPING = 0.0

#: The run stops when the energy balance is off by more than this fraction of the largest energy the run has had so far.
#: Two balances are kept: the plain one (kinetic + internal + viscous + damping - external work against the
#: initial kinetic energy), which carries a bounded ripple of order (omega dt)^2 from central differences
#: (measured: 4.4 % behind an undamped step wave), and the same sum with the leapfrog kinetic energy,
#: which has no such ripple. The run stops when both are over the limit, or when the plain one shows the
#: runaway growth of an unstable step (``UNSTABLE_BALANCE`` in the solver).
DEFAULT_ENERGY_BALANCE_LIMIT = default_of("explicit_energy_balance_limit")

#: The run stops when the stable step falls below this fraction of its initial value.
DEFAULT_DT_COLLAPSE_FRACTION = 1.0e-3

#: Steps run on the GPU between two visits of the host (time-step update, cancel, progress).
DEFAULT_MAX_CHUNK_STEPS = default_of("explicit_max_chunk_steps")

MATERIAL_MODELS = ("linear", "neo_hookean", "svk", "j2")

Amplitude = Callable[[float], float]


@dataclass(frozen=True, eq=False)
class NodalLoad:
    """Nodal forces ``amplitude(t) * pattern`` in newtons; ``pattern`` is (n_nodes, 3) or (n_dof,)."""

    pattern: np.ndarray
    amplitude: Amplitude | None = None  # None: constant in time


@dataclass(frozen=True, eq=False)
class FacePressure:
    """A pressure ``amplitude(t) * magnitude`` in pascals on the CAD faces ``faces`` that follows the surface: it stays
    normal to the deformed faces and acts on their deformed area. Positive pushes into the body."""

    faces: Sequence[int] | np.ndarray
    magnitude: float
    amplitude: Amplitude | None = None  # None: constant in time


@dataclass(frozen=True, eq=False)
class ThermalStrain:
    """Thermal strain of the elements: the linear expansion ``amplitude(t) * expansion``.

    ``expansion`` is the expansion coefficient times the temperature change, ``alpha dT``, at amplitude 1: one value
    per element (n_tets,) or per integration point (n_tets, 4). The temperatures are given, not solved: no heat flows
    in the run. The linear model takes the expansion off its strain; the finite-strain models see ``F / (1 + x)``, as
    ``fea.nonlinear`` does, so a body that is free to expand stays free of stress at any expansion.
    """

    expansion: np.ndarray
    amplitude: Amplitude | None = None  # None: constant in time, so in full from the start


@dataclass(frozen=True, eq=False)
class FaceMoment:
    """A moment ``amplitude(t) * vector`` in N m (global axes) on the CAD faces ``faces`` taken together, which keeps its
    size and direction in space while the faces turn.

    It is the traction ``w x (x - c)`` of ``fea.core.study.MomentLoad``, taken on the deformed positions at every step
    with the undeformed area as the weight (as ``fea.nonlinear.moment`` does): no net force, and the moment ``vector``
    about every point, at any rotation. The faces stay free to warp and stretch.

    It is not a conservative load. A moment fixed in space never is once the faces turn about another axis than its own,
    and this one is a field ``w x r`` around every node of its faces, which does work on a node that circles. The share
    of it in the stiffness is about the strain at the faces, so at the strains of metals it is far below what any
    damping takes out over an event. Measured on a rubber strip rolled up by its end face, with critical mass damping
    of its first mode: at rest on the static answer and quiet up to a surface strain of 12 % (three eighths of a
    circle); at 16 % (a half circle) it reaches the static answer and then shakes the loaded face, and the external
    work grows while the strip stays where it is.
    """

    faces: Sequence[int] | np.ndarray
    vector: Sequence[float] | np.ndarray
    amplitude: Amplitude | None = None  # None: constant in time


@dataclass(frozen=True, eq=False)
class SlidingPlane:
    """Nodes that slide without friction in a plane fixed in space: their motion along ``normal`` is held at zero.

    The plane of a node is the one with this normal through its start position, so the nodes of a flat face stay on
    that face's plane while they are free to move in it. A node in two planes slides along their line, one in three
    planes with different normals is fixed; held dofs of the node (``fixed_dofs``) count as planes square to their
    axes. A prescribed motion at such a node must be square to the normal. The support does no work, and its force is
    in the reaction forces of the result.
    """

    nodes: Sequence[int] | np.ndarray
    normal: Sequence[float] | np.ndarray  # any length but zero


@dataclass(frozen=True, eq=False)
class PrescribedMotion:
    """Displacement ``amplitude(t) * scale`` in metres on ``dofs`` (dof = 3 * node + component)."""

    dofs: np.ndarray
    amplitude: Amplitude
    scale: float | np.ndarray = 1.0


@dataclass(frozen=True, eq=False)
class PlasticState:
    """What material of the plastic model (``j2``) holds at one point of a load history: ``internal_forces`` starts a
    step of the material law from it and hands back the one the step ends in.

    The three arrays belong together. The elastic shape change is a tensor on the shape that ``displacement`` gives,
    and the next step carries it on from that shape. Elements of a body with another model hold zeros.

    ``internal_forces`` refuses a state that is none: arrays of another size, values that are not finite, a negative
    plastic strain, values in elements of a body with another model, and an elastic shape that no material holds
    (``I + elastic_shape`` not positive definite, or its determinant not one as closely as the element kernel keeps
    it: to fifth order in the size of the shape, to 2e-6 of its numbers for rounding, and to 8.5e-13 whatever its
    numbers are: a step in single precision that turns material with no strain leaves up to a tenth of that). It
    does not check that the state is one the material could have reached: a plastic strain that does not go with the
    stress, say.
    """

    #: (n_nodes, 3) in metres: the displacement at which the material is in this state.
    displacement: np.ndarray
    #: (n_tets, 4, 6): the elastic part of the change of shape at every integration point, ``bbar_e - I`` with ``bbar_e``
    #: the elastic left Cauchy-Green tensor at unit volume, as (xx, yy, zz, xy, yz, zx) in the global axes. The shear
    #: modulus times its deviator is the deviator of the Kirchhoff stress; at small strain it is twice the elastic
    #: strain deviator.
    elastic_shape: np.ndarray
    #: (n_tets, 4): the equivalent plastic strain at every integration point.
    plastic_strain: np.ndarray


@dataclass(frozen=True)
class ExplicitOptions:
    """Settings of an explicit run. See the module constants for the defaults."""

    #: One of ``MATERIAL_MODELS`` for every body, or a mapping body id -> model.
    #: ``linear``: small-strain linear elasticity. ``neo_hookean`` and ``svk``: finite-strain
    #: hyperelasticity, total Lagrangian. ``j2``: finite-strain J2 plasticity with isotropic
    #: hardening from the material's ``plastic_curve`` (or perfectly plastic at ``yield_strength``).
    material_model: str | Mapping[int, str] = "linear"
    dt_safety: float = DEFAULT_DT_SAFETY
    #: Use exactly this step [s] instead of the estimate (no safety factor, no adaptation). For studies of stability.
    dt_fixed: float | None = None
    bulk_viscosity_linear: float = DEFAULT_BULK_VISCOSITY_LINEAR
    bulk_viscosity_quadratic: float = DEFAULT_BULK_VISCOSITY_QUADRATIC
    mass_damping: float = DEFAULT_MASS_DAMPING
    #: Stiffness-proportional damping [s], the ``beta`` of Rayleigh damping: the stress ``beta C : d`` of the initial
    #: elastic moduli on the rate of deformation, so a vibration of angular frequency ``omega`` has the damping ratio
    #: ``beta omega / 2``. It shortens the stable step of every element from ``dt`` to ``dt (sqrt(1 + xi^2) - xi)`` with
    #: ``xi = beta / dt`` (about ``dt^2 / (2 beta)`` once ``beta`` is well above ``dt``): the price of damping the
    #: fastest motion most.
    stiffness_damping: float = DEFAULT_STIFFNESS_DAMPING
    #: Acceleration of the whole body [m/s^2], e.g. gravity: a 3-vector or a function of time returning one.
    body_acceleration: Sequence[float] | Callable[[float], Sequence[float]] | None = None
    #: Raise the density of small elements until their usable step reaches this value [s]. Off by default;
    #: the added mass is reported in the result.
    mass_scaling_dt: float | None = None
    energy_balance_limit: float | None = DEFAULT_ENERGY_BALANCE_LIMIT
    #: Record the energies this often [s] in addition to every output step.
    energy_interval: float | None = None
    #: Energy-only record times nearer than this many time steps to the record before them are passed over, so
    #: that a short ``energy_interval`` does not shorten the time steps (0: every record time is met exactly).
    energy_min_steps: int = 0
    dt_collapse_fraction: float = DEFAULT_DT_COLLAPSE_FRACTION
    max_chunk_steps: int = DEFAULT_MAX_CHUNK_STEPS
    #: Also store the Cauchy stress and the equivalent plastic strain at the integration points
    #: (``stress_ip`` (n_tets, 4, 6) and ``plastic_strain_ip`` (n_tets, 4)) in every output step.
    store_ip_fields: bool = default_of("explicit_store_ip_fields")
    #: Keep the highest von Mises stress of every element over all time steps (``ExplicitResult.stress_peak``).
    peak_stress: bool = default_of("explicit_peak_stress")


#: Keys of ``ExplicitResult.energy``; each is an array with one entry per record, in joules except where noted.
ENERGY_KEYS = (
    "time",  # s
    "kinetic",
    "internal",  # strain + plastic
    "strain",  # stored elastic energy, from the energy function of each material at the current state
    "plastic",  # plastic dissipation, accumulated step by step
    "viscous",  # bulk-viscosity dissipation, accumulated step by step
    "damping",  # dissipation of the mass-proportional and of the stiffness-proportional damping
    "external",  # work of applied loads, body acceleration and supports with prescribed motion
    "total",  # kinetic + internal + viscous + damping - external (- thermal, with thermal strain); stays at the initial kinetic energy
    "balance_error",  # |total - initial kinetic| / largest energy so far in the run, dimensionless (the plain balance)
    # work of the assembled internal nodal forces: an independent measure of internal + viscous (+ what the
    # stiffness-proportional damping took out, whose stress is part of those forces)
    "nodal_work",
    # total with the kinetic energy taken as the leapfrog product of the two neighbouring half-step velocities.
    # A linear model at a fixed step keeps it constant to round-off, so its drift measures the arithmetic.
    "shadow_total",
    # the balance error with the leapfrog kinetic energy, dimensionless: free of the central-difference ripple.
    # The smaller of this and ``balance_error`` is what the run is stopped on.
    "leapfrog_balance_error",
)


#: A further key of ``ExplicitResult.energy`` when the run has thermal strain, in joules: what the change of the
#: temperatures has put into the stored energy at a fixed shape (heating a body that is held stores energy with no
#: work done on it). The balance takes it off ``total`` as it does ``external``; ``nodal_work`` does not hold it.
THERMAL_ENERGY_KEYS = ("thermal",)

#: Further keys of ``ExplicitResult.energy`` when contact is on, in joules, from the contact object's record.
CONTACT_ENERGY_KEYS = (
    "contact_work",  # work of the contact forces on the free dofs since the start: what the balance takes off ``total``
    "contact_penalty",  # energy stored now in the penalty springs (recoverable)
    "contact_friction",  # energy dissipated by friction since the start
    "contact_wall_work",  # work the moving rigid walls have done on the model
    "contact_energy_error",  # energy the discretised contact created (+) or lost (-)
)

#: Keys of ``ExplicitResult.contact`` that hold one entry per energy record.
CONTACT_HISTORY_KEYS = ("time", "max_penetration", "active", "released", "missed", "frequency_ratio", "wall_force", "pair_force",
                        "wall_impulse", "pair_impulse")


@dataclass(frozen=True)
class ContactSetup:
    """Contact of a run, handed to ``fea.explicit.contact.build_contact`` (see ``scratch/explicit_contact/INTERFACE.md``).

    ``pairs`` are ``SurfacePair`` and ``walls`` ``RigidWall`` records of the contact module; ``options`` its
    ``ContactOptions`` (None: its defaults). ``builder`` replaces ``build_contact`` and is called with the same
    arguments: ``builder(mesh, materials, pairs=, walls=, device=, dtype=, mass=, stable_dt=, held=, displacement=,
    step_factor=[, options=])``. It returns the object the step loop drives.
    """

    pairs: tuple = ()
    walls: tuple = ()
    options: Any = None
    builder: Callable[..., Any] | None = None


@dataclass(eq=False)
class ExplicitResult:
    """What ``run_explicit`` returns."""

    #: kind "time"; node fields displacement, velocity, acceleration, stress, plastic_strain, reaction_force
    steps: list[ResultStep]
    energy: dict[str, np.ndarray]  # see ENERGY_KEYS; with thermal strain also THERMAL_ENERGY_KEYS, with contact CONTACT_ENERGY_KEYS
    n_steps: int  # time steps taken
    wall_time: float  # seconds spent in the time loop (setup and kernel compilation excluded)
    element_steps_per_second: float
    dt_initial: float  # s
    dt_min: float  # s, smallest step used
    dt_max: float  # s, largest step used
    stable_dt_estimate: float  # s, the element-by-element estimate at the start, before the safety factor
    stable_dt_min: float  # s, the smallest value that estimate took during the run
    mass_total: float  # kg, including any added mass
    mass_added: float  # kg added by mass scaling
    mass_scaled_elements: int
    dtype: str
    device: str
    rollbacks: int  # chunks repeated with a smaller step because the stable step shrank during them
    time_reached: float = 0.0  # s, the time of the last step taken: the duration, or less when the run stopped early
    timings: dict[str, float] = field(default_factory=dict)  # seconds: setup, compile, loop, output
    notes: list[str] = field(default_factory=list)  # what the run did not model, in plain words
    info: dict[str, Any] = field(default_factory=dict)  # JSON-safe extras
    #: The highest von Mises stress of the material at the integration points, followed at every time step (the stored
    #: steps hold the stress of their own times only). ``time`` [s] and ``von_mises`` [Pa]: the highest so far at every
    #: energy record that passed its checks; ``by_element`` [Pa]: the highest of every element up to the last of these
    #: records, (n_elements,), and ``element`` where the highest was (a run that stopped later than its last record does
    #: not give the steps after it: ``time[-1]`` says how far the stress was followed); ``stored`` [Pa] and
    #: ``stored_by_element`` [Pa]: the highest at the stored output times alone, at the same points, of all and of every
    #: element. Empty when the run did not follow it (``ExplicitOptions.peak_stress`` off).
    stress_peak: dict[str, Any] = field(default_factory=dict)
    #: Per body id: "kinetic" and "internal" (stored elastic plus plastic) energy in J, one entry per energy record. A node that
    #: two bodies share counts for each by its share of the mass. Empty for more bodies than ``solver.MAX_BODY_SERIES``.
    body_energy: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)
    #: With contact: one array per key of ``CONTACT_HISTORY_KEYS`` with an entry per energy record (``time`` s,
    #: ``max_penetration`` m, counts, ``wall_force`` (records, n_walls, 3) and ``pair_force`` (records, n_pairs, 3) in N),
    #: Forces are those on the model from a wall, and on side a of a pair from side b. For one surface against itself the two
    #: sides are in the same sum and cancel: that row says nothing about the size of the contact.
    #: ``wall_impulse`` and ``pair_impulse`` are the same shape in N s since the start; ``impulse_every_step`` says whether
    #: the contact object summed them in every step (true) or they are integrated from the forces at the records (false: a
    #: force that rises and falls between two records is then missed). ``report``: what the contact object set up and found
    #: at the start. Empty without contact.
    contact: dict[str, Any] = field(default_factory=dict)
