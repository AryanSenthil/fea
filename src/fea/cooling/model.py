"""Film coefficients for described surfaces and for the faces of a CAD model.

This is the standard first pass in thermal design: every face is treated as if it stood alone in open air, and a
published correlation gives its average film coefficient. No air flow is solved, so air that is heated by one
part and then passes another, recirculation, shielding and closed boxes are not seen. Expect 10 to 30 % where a
correlation fits (``UNCERTAINTY`` in ``fea.cooling.correlations``), 40 % on a curved face that is treated as a
plate, and 50 % where the flow strikes a face or a gap is closed at an end, lies flat or is met across (the
constants below). Flat faces that face each other across a gap (fins, slots) use channel correlations instead of
open-air ones, whatever their direction in space; see ``fea.cooling.gaps``. Given the mesh of the part, the lengths
of a flat face are measured on its outline there; without it they come from its bounding box, which fits only a
face square to the coordinate axes. SI units.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.optimize import brentq

from fea.cooling import correlations as corr
from fea.cooling.fluids import FluidState, fluid_state
from fea.cooling.gaps import (
    MAX_GAP_VARIATION,
    MAX_LEAN_DEG,
    ROUND_OFF,
    Gap,
    Outline,
    find_gaps,
    outlines,
    rows_across,
    wall_directions,
)
from fea.core.errors import InputError, SelectionError
from fea.core.geometry import FaceInfo, FacesById, GeometryModel
from fea.core.mesh import Mesh
from fea.core.results import Assumption
from fea.core.study import Convection, CoolingEnvironment, Radiation
from fea.core.units import Area, Direction, Length

#: Below this difference between surface and air the natural correlations are evaluated at this value, K.
MIN_TEMPERATURE_DIFFERENCE = 0.1
#: Flow within this angle of a face counts as parallel to it; steeper flow strikes the face or leaves a wake.
PARALLEL_FLOW_LIMIT_DEG = 30.0
#: Relative uncertainty given to a face the flow strikes, or that lies in the wake.
STRUCK_FACE_UNCERTAINTY = 0.50
#: Relative uncertainty given to a face in a gap whose end is closed to the flow, or in a horizontal gap. For these
#: the channel formula is only a ceiling, so they get ``BLOCKED_GAP_SHARE`` of it: the band then ends at the ceiling.
BLOCKED_GAP_UNCERTAINTY = 0.50
BLOCKED_GAP_SHARE = 1.0 / (1.0 + BLOCKED_GAP_UNCERTAINTY)
#: How the caution of a gap across the air begins.
ACROSS_GAP_NOTE = "the air meets the walls of this gap"
#: How the caution of a gap with one heated wall begins.
ONE_WALL_NOTE = "the wall across this gap gets no heat"
#: Relative uncertainty given to a curved face that is treated as a vertical plate.
CURVED_FACE_UNCERTAINTY = 0.40
#: In opposing flow the combined coefficient is kept above this fraction of the larger one.
OPPOSING_FLOOR = 0.75
#: Exponent of the rule that combines natural and forced convection.
MIXED_EXPONENT = 3.0
#: Natural and forced convection are both reported when Gr/Re^2 lies in this range.
MIXED_RICHARDSON = (0.1, 10.0)
#: A cylindrical face covering less of the circle than this is a rounded edge, not a cylinder.
MIN_CYLINDER_COVERAGE = 0.45
#: Tilts (degrees) inside this band use the lower-confidence "inclined" uncertainty.
INCLINED_BAND_DEG = (10.0, 80.0)
#: Surface temperatures above ambient that a heat-flux search may reach, K.
MAX_TEMPERATURE_RISE = 3000.0
#: Pairs of faces that are named in one sentence before the rest is only counted.
MAX_PAIRS_IN_TEXT = 6


class Environment(CoolingEnvironment):
    """The study contract's air side, made read-only for the formulas. It adds no field: fields and defaults come
    from ``CoolingEnvironment``, and ``from_contract`` is the only place one is made from the other."""

    model_config = ConfigDict(frozen=True)

    @classmethod
    def from_contract(cls, environment: CoolingEnvironment, **extra: Any) -> Environment:
        """The study's environment as this module uses it. Fields the owner left alone stay marked as defaults."""
        given = {name: getattr(environment, name) for name in environment.model_fields_set}
        return cls(**{**given, **extra})

    @property
    def radiation_temperature(self) -> float:
        return self.air_temperature if self.surroundings_temperature is None else self.surroundings_temperature

    @property
    def moving(self) -> bool:
        return self.velocity is not None and any(self.velocity)


class Surface(BaseModel):
    """One surface as the correlations see it. Missing sizes are taken from the area, as for a square plate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["plate", "cylinder", "sphere"] = "plate"
    normal: Direction | None = None  # plate: out of the body, into the air
    axis: Direction | None = None  # cylinder
    area: Area | None = None  # plate
    perimeter: Length | None = None  # plate
    height: Length | None = None  # plate: extent up its steepest slope
    flow_length: Length | None = None  # plate: extent along the air flow
    diameter: Length | None = None  # cylinder, sphere
    length: Length | None = None  # cylinder: along the axis
    gap: Length | None = None  # plate: distance to a parallel plate it faces; None = open air
    gap_closed: tuple[Direction, ...] = ()  # plate: outward normals of the faces that close the sides of the gap
    #: plate: walls that lean have no one distance; ``gap`` is its mean, and this the largest departure from it as a share of it
    gap_variation: float = 0.0
    gap_heated_walls: Literal[1, 2] = 2  # plate: walls of the gap that give off heat; 1 = the wall across gets none
    view_factor: float = 1.0  # share of its view that is surroundings, for radiation
    minimum_uncertainty: float = 0.0
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class FilmResult:
    """A film coefficient with the inputs and evidence behind it."""

    coefficient: float  # W/(m^2 K), average over the surface
    uncertainty: float  # relative, typical
    regime: Literal["natural", "forced", "mixed"]
    surface_temperature: float  # K
    air_temperature: float  # K
    film_temperature: float  # K, where the properties are taken
    natural: corr.Correlation
    forced: corr.Correlation | None
    natural_coefficient: float
    forced_coefficient: float
    natural_length: float  # m
    forced_length: float  # m
    richardson: float | None = None  # Gr / Re^2
    direction: str | None = None  # buoyancy against the flow: assisting, transverse, opposing
    flags: tuple[str, ...] = ()

    @property
    def correlations(self) -> tuple[corr.Correlation, ...]:
        """The correlations that matter for this regime, the forced one first."""
        used = {"natural": (self.natural,), "forced": (self.forced,), "mixed": (self.forced, self.natural)}[self.regime]
        return tuple(c for c in used if c is not None)

    def describe(self) -> str:
        """One sentence: coefficient, correlation, inputs and flags."""
        parts = []
        for c, L in ((self.forced, self.forced_length), (self.natural, self.natural_length)):
            if c is not None and c in self.correlations:
                numbers = ", ".join(f"{k} = {v:.3g}" for k, v in c.inputs.items())
                parts.append(f"{c.name} [{c.source}] with {c.length_basis} {1000 * L:.3g} mm, {numbers}, Nu = {c.nusselt:.3g}")
        text = (f"{self.regime} convection, h = {self.coefficient:.3g} W/(m^2 K) +/-{100 * self.uncertainty:.0f} % at a surface "
                f"temperature of {self.surface_temperature - 273.15:.1f} degC: " + "; ".join(parts))
        return text + (". Caution: " + "; ".join(self.flags) if self.flags else "") + "."


# ------------------------------------------------------------------ vectors
def _unit(v, what: str) -> np.ndarray:
    if v is None:
        raise InputError(f"the surface needs its {what}", code="missing_value")
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if a.shape != (3,) or not math.isfinite(n) or n == 0.0:
        raise InputError(f"{what} must be a non-zero vector of three numbers", code="bad_value")
    return a / n


def _up(env: Environment) -> tuple[np.ndarray, float]:
    """The direction against gravity, and the size of gravity (0 in free fall)."""
    g = np.asarray(env.gravity, dtype=np.float64)
    size = float(np.linalg.norm(g))
    return (-g / size, size) if size > 0.0 else (np.array([0.0, 0.0, 1.0]), 0.0)


def _size(value: float | None, fallback: float | None, what: str) -> float:
    v = fallback if value is None else value
    if v is None or not math.isfinite(v) or v <= 0.0:
        raise InputError(f"the surface needs a positive {what}", code="missing_value")
    return float(v)


# ------------------------------------------------------------------ one surface
@dataclass
class _Mode:
    """One way of cooling a surface: still air, or air moving past."""

    h: float  # W/(m^2 K)
    correlation: corr.Correlation
    length: float  # m, that the Nusselt number is built on
    group: float  # Grashof (natural) or Reynolds (forced) number ...
    group_length: float  # ... and the length it is built on, m
    notes: list[str] = field(default_factory=list)

    def at_least(self, uncertainty: float, basis: str) -> None:
        if uncertainty > self.correlation.uncertainty:
            self.correlation = replace(self.correlation, uncertainty=uncertainty, uncertainty_basis=basis)

    def hold_back(self, share: float, note: str) -> None:
        """Use ``share`` of the value, for a gap that breathes worse than the correlation assumes."""
        self.h *= share
        self.correlation = replace(self.correlation, nusselt=self.correlation.nusselt * share)
        self.notes.append(f"{note}; {100 * share:.0f} % of the channel value was used")
        self.at_least(BLOCKED_GAP_UNCERTAINTY, "judgement; the channel formula is a ceiling for this gap")

    def lean(self, variation: float) -> None:
        """The walls of the gap lean, so its width varies by the share ``variation`` about the mean that was used.

        Taken strip by strip, each at its own width, the mean of the value over a width that varies evenly differs
        from the value at the mean width by at most the square of that share: in a narrow gap in still air the
        coefficient goes with the cube of the width, and the mean of the cube is (1 + v^2) times the cube of the
        mean. With moving air it is less. The air does not flow strip by strip, so this is a judgement, added to
        the uncertainty of the formula.
        """
        if variation > 0.0:
            self.notes.append(f"the walls of this gap lean: its width varies by {100 * variation:.0f} % about the mean, which was used")
            self.at_least(self.correlation.uncertainty + variation**2,
                          f"{self.correlation.uncertainty_basis}; raised by the square of the share by which the width of the gap varies (judgement)")


def _blocked(s: Surface, way: np.ndarray) -> bool:
    """True when a face closes the gap at the end the flow comes from or goes to."""
    return any(abs(float(_unit(n, "gap_closed") @ way)) > 0.5 for n in s.gap_closed)


def _turned(into: float) -> float:
    """How far air turns from along a face to square on it, from the cosine to its normal: 0 up to the limit for parallel flow, then to 1."""
    flat = math.sin(math.radians(PARALLEL_FLOW_LIMIT_DEG))
    return max(0.0, (abs(into) - flat) / (1.0 - flat))


def _longest_side(s: Surface) -> float:
    """Longer side of the rectangle with the area and perimeter of a plate."""
    area = _size(s.area, None, "area")
    quarter = _size(s.perimeter, 4.0 * math.sqrt(area), "perimeter") / 4.0
    return quarter + math.sqrt(max(0.0, quarter**2 - area))


def _natural(s: Surface, env: Environment, Ts: float, state: FluidState) -> _Mode:
    """Still air."""
    up, g = _up(env)
    dT = Ts - env.air_temperature
    hot = dT >= 0.0
    dT = max(abs(dT), MIN_TEMPERATURE_DIFFERENCE)
    k, Pr = state.conductivity, state.prandtl

    def Ra(L: float, share: float) -> float:
        return corr.rayleigh(dT, L, state, g * share)

    def mode(c: corr.Correlation, L: float, share: float) -> _Mode:
        return _Mode(c.nusselt * k / L, c, L, Ra(L, share) / Pr, L)

    options: list[_Mode] = []
    tilt = n_up = steep = 0.0
    if s.kind == "sphere":
        D = _size(s.diameter, None, "diameter")
        options.append(mode(corr.sphere_natural(Ra(D, 1.0), Pr), D, 1.0))
    elif s.kind == "cylinder":
        a = min(1.0, abs(float(_unit(s.axis, "axis") @ up)))
        D, L = _size(s.diameter, None, "diameter"), _size(s.length, None, "length")
        across = math.sqrt(1.0 - a * a)
        if across > 1e-6 or g == 0.0:
            options.append(mode(corr.horizontal_cylinder(Ra(D, across), Pr), D, across))
        if a > 1e-6 and g > 0.0:
            options.append(mode(corr.vertical_cylinder(Ra(L, a), Pr, L / D), L, a))
        tilt = math.degrees(math.asin(a))
    else:
        n_up = max(-1.0, min(1.0, float(_unit(s.normal, "normal") @ up)))
        area = _size(s.area, None, "area")
        side = math.sqrt(area)
        steep = math.sqrt(1.0 - n_up * n_up)  # share of gravity along the plate
        if steep > 1e-6:
            H = _size(s.height, side, "height")
            options.append(mode(corr.vertical_plate(Ra(H, steep), Pr), H, steep))
        if abs(n_up) > 1e-6:
            L = area / _size(s.perimeter, 4.0 * side, "perimeter")
            face_up = (n_up > 0.0) == hot  # a cold plate facing down behaves like a hot one facing up
            plate = corr.horizontal_plate_up if face_up else corr.horizontal_plate_down
            options.append(mode(plate(Ra(L, abs(n_up)), Pr), L, abs(n_up)))
        tilt = math.degrees(math.asin(abs(n_up)))
    # Raithby & Hollands (1998): of the vertical and horizontal modes, the one with the larger h sets the flow
    best = max(options, key=lambda o: o.h)
    if INCLINED_BAND_DEG[0] < tilt < INCLINED_BAND_DEG[1]:
        best.notes.append(f"tilted surface ({tilt:.0f} deg): the stronger of the vertical and horizontal modes was used")
        best.at_least(*corr.UNCERTAINTY["inclined_plate"])
    if g == 0.0:
        best.notes.append("no gravity: natural convection reduces to conduction into still air")
    elif s.gap is not None:
        S, H = s.gap, _size(s.height, math.sqrt(s.area), "height")
        longest = _longest_side(s)
        if S < longest * (1.0 - ROUND_OFF):  # a gap wider than it is long is open air; so is one just as wide, however the part is turned
            flat = math.sin(math.radians(PARALLEL_FLOW_LIMIT_DEG))
            lying = max(0.0, (abs(n_up) - flat) / (1.0 - flat))  # 0 up to the limit, 1 for a horizontal gap
            H += (longest - H) * lying  # lying down it breathes no better than standing on its longest side
            share = max(steep, math.sqrt(1.0 - flat * flat))
            # air only moves along the gap; a wide one tends to the open upright plate
            channel = mode(corr.vertical_channel(Ra(S, share), S / H, heated_walls=s.gap_heated_walls), S, share)
            best = min(mode(corr.vertical_plate(Ra(H, share), Pr), H, share), channel, key=lambda o: o.h)
            if best is channel and s.gap_heated_walls == 1:
                best.notes.append(f"{ONE_WALL_NOTE}: the channel formula for one heated wall was used")
            if lying > 0.0:
                best.hold_back(1.0 - lying * (1.0 - BLOCKED_GAP_SHARE), "the face lies in a horizontal gap, which no correlation here covers")
            elif _blocked(s, up):
                best.hold_back(BLOCKED_GAP_SHARE, "the gap is closed above or below, so less air gets in than the channel formula assumes")
            best.lean(s.gap_variation)
    return best


def _forced(s: Surface, env: Environment, Ts: float, state: FluidState) -> _Mode:
    """Air moving at ``env.velocity``."""
    V = np.asarray(env.velocity, dtype=np.float64)
    U = float(np.linalg.norm(V))
    way = V / U
    k, Pr = state.conductivity, state.prandtl

    def mode(c: corr.Correlation, L: float, Re: float) -> _Mode:
        return _Mode(c.nusselt * k / L, c, L, Re, L)

    def plate(speed: float, L: float) -> _Mode:
        Re = corr.reynolds(speed, L, state)
        return mode(corr.flat_plate(Re, Pr, critical_reynolds=env.critical_reynolds), L, Re)

    if s.kind == "sphere":
        D = _size(s.diameter, None, "diameter")
        stream = fluid_state(env.fluid, env.air_temperature, env.pressure)
        wall = fluid_state(env.fluid, Ts, env.pressure)
        Re = corr.reynolds(U, D, stream)
        c = corr.sphere_forced(Re, stream.prandtl, stream.viscosity / wall.viscosity)
        return _Mode(c.nusselt * stream.conductivity / D, c, D, Re, D)
    if s.kind == "cylinder":
        a = min(1.0, abs(float(_unit(s.axis, "axis") @ way)))
        D, L = _size(s.diameter, None, "diameter"), _size(s.length, None, "length")
        options = []
        if a < 1.0 - 1e-9:
            Re = corr.reynolds(U * math.sqrt(1.0 - a * a), D, state)
            options.append(mode(corr.cylinder_crossflow(Re, Pr), D, Re))
        if a > 1e-6:
            options.append(plate(U * a, L))
        best = max(options, key=lambda o: o.h)
        if 0.26 < a < 0.97:  # 15 to 75 degrees off the axis
            best.notes.append("the flow meets the cylinder at an angle; the larger of the cross-flow and lengthwise values was used")
        return best
    into = max(-1.0, min(1.0, float(_unit(s.normal, "normal") @ way)))
    L = _size(s.flow_length, math.sqrt(_size(s.area, None, "area")), "flow_length")
    turned = _turned(into)
    if s.gap is not None and (turned == 0.0 or s.gap < _longest_side(s) * (1.0 - ROUND_OFF)):  # as in still air: a gap wider than long is open air
        # the gap comes first: the walls of a gap across the air shelter each other, so neither is an open plate in the wind.
        # What gets in cools no better than air blown along the longest side, held back like a gap that is closed at an end.
        S = s.gap
        L += (max(L, _longest_side(s)) - L) * turned
        best = plate(U, L)
        Re_star = corr.reynolds(U, S, state) * S / L
        c = corr.fin_channel_forced(Re_star, Pr)
        h = c.nusselt * k / S
        if Re_star <= corr.FIN_CHANNEL_MAX_REYNOLDS or h > best.h:  # beyond its range it tends to the open plate
            best = _Mode(h, c, S, corr.reynolds(U, L, state), L)
            if s.gap_heated_walls == 1:
                best.notes.append(f"{ONE_WALL_NOTE}; the formula for moving air is for two heated walls, so this value is on the low side")
        if _blocked(s, way):
            best.hold_back(BLOCKED_GAP_SHARE, "the gap is closed at an end the air should pass, so less air gets through than assumed")
        elif turned > 0.0:
            best.hold_back(1.0 - turned * (1.0 - BLOCKED_GAP_SHARE), f"{ACROSS_GAP_NOTE} at {math.degrees(math.asin(abs(into))):.0f} deg "
                           "instead of passing along it, so less air gets in than the channel formula assumes")
        best.lean(s.gap_variation)
        return best
    best = plate(U, L)
    if turned > 0.0:
        best.at_least(STRUCK_FACE_UNCERTAINTY, "judgement; no simple correlation fits this face")
        best.notes.append(f"{'the air strikes this face' if into < 0.0 else 'this face lies in the wake'}; "
                          "the parallel-flow formula is only an estimate")
    return best


def _at_temperature(s: Surface, env: Environment, Ts: float) -> FilmResult:
    if not (math.isfinite(Ts) and Ts > 0.0):
        raise InputError(f"surface temperature must be positive kelvin, got {Ts}", code="bad_value")
    Ta = env.air_temperature
    Tf = 0.5 * (Ts + Ta)
    state = fluid_state(env.fluid, Tf, env.pressure)
    still = _natural(s, env, Ts, state)
    cn, hn = still.correlation, still.h
    if not env.moving:
        return FilmResult(hn, max(cn.uncertainty, s.minimum_uncertainty), "natural", Ts, Ta, Tf, cn, None, hn, 0.0, still.length, 0.0,
                          flags=(*s.notes, *still.notes, *state.flags, *cn.flags))
    blown = _forced(s, env, Ts, state)
    cf, hf = blown.correlation, blown.h
    up, _ = _up(env)
    lift = float(_unit(env.velocity, "velocity") @ up) * (1.0 if Ts >= Ta else -1.0)
    flat = s.kind == "plate" and abs(float(_unit(s.normal, "normal") @ up)) > 0.5
    direction = "transverse" if flat or abs(lift) < 0.5 else "assisting" if lift > 0.0 else "opposing"
    h = corr.combine_mixed(hf, hn, direction, exponent=MIXED_EXPONENT)
    if direction == "opposing":
        h = max(h, OPPOSING_FLOOR * max(hf, hn))
    Ri = still.group * (blown.group_length / still.group_length) ** 3 / blown.group**2  # both on the length of the flow
    regime = "forced" if Ri < MIXED_RICHARDSON[0] else "natural" if Ri > MIXED_RICHARDSON[1] else "mixed"
    u = {"forced": cf.uncertainty, "natural": cn.uncertainty,
         "mixed": max(cf.uncertainty, cn.uncertainty, corr.UNCERTAINTY["mixed"][0])}[regime]
    flags = [*s.notes, *state.flags]
    if regime != "natural":
        flags += [*blown.notes, *cf.flags]
    if regime != "forced":
        flags += [*still.notes, *cn.flags]
    if regime == "mixed" and direction == "opposing":
        flags.append("the air flow works against the buoyancy; the coefficient can be lower than either alone")
    return FilmResult(h, max(u, s.minimum_uncertainty), regime, Ts, Ta, Tf, cn, cf, hn, hf, still.length, blown.length, Ri,
                      direction, tuple(flags))


def film_coefficient(
    surface: Surface, environment: Environment, *, surface_temperature: float | None = None,
    heat_flux: float | None = None, emissivity: float | None = None, view_factor: float = 1.0,
) -> FilmResult:
    """Average film coefficient of a surface.

    Give the surface temperature [K], or the heat flux [W/m^2] leaving the surface; with a flux the surface
    temperature is found so that convection (plus radiation, if ``emissivity`` is given) carries exactly that flux.
    When the air moves, natural and forced convection are both evaluated and combined (``MIXED_EXPONENT``).
    """
    if (surface_temperature is None) == (heat_flux is None):
        raise InputError("give either surface_temperature or heat_flux", code="missing_value")
    if surface_temperature is not None:
        return _at_temperature(surface, environment, float(surface_temperature))
    q = float(heat_flux)
    if not math.isfinite(q):
        raise InputError("heat_flux must be a number", code="bad_value")
    Ta, Tr = environment.air_temperature, environment.radiation_temperature
    eps = None if emissivity is None else corr.effective_emissivity(emissivity, view_factor)
    if eps is None:
        Tr = Ta

    def excess(Ts: float) -> float:
        lost = _at_temperature(surface, environment, Ts).coefficient * (Ts - Ta)
        if eps is not None:
            lost += eps * corr.STEFAN_BOLTZMANN * (Ts**4 - Tr**4)
        return lost - q

    low, high, step = min(Ta, Tr), max(Ta, Tr), 10.0
    while excess(high) < 0.0:
        high += step
        step *= 2.0
        if high > Ta + MAX_TEMPERATURE_RISE:
            raise InputError(f"{q:g} W/m^2 heats the surface more than {MAX_TEMPERATURE_RISE:g} K above the air", code="no_solution")
    step = 10.0
    while excess(low) > 0.0:
        low -= step
        step *= 2.0
        if low <= 1.0:
            raise InputError(f"the surface cannot draw {-q:g} W/m^2 from the air", code="no_solution")
    Ts = low if low == high else brentq(excess, low, high, xtol=1e-9)
    return _at_temperature(surface, environment, Ts)


# ------------------------------------------------------------------ CAD faces
def _extent(face: FaceInfo, direction: np.ndarray, outline: Outline | None = None) -> float:
    """Length of a face along a direction: that of its outline on the mesh, which is exact for a flat face whatever its
    direction; without one, that of its bounding box (exact for rectangles with edges along the axes)."""
    if outline is not None:
        return outline.extent(direction)
    b = face.bbox
    return float(np.abs(direction) @ np.array([b[3] - b[0], b[4] - b[1], b[5] - b[2]]))


def _plate_from(face: FaceInfo, n: np.ndarray, env: Environment, notes: tuple[str, ...], floor: float,
                outline: Outline | None = None) -> Surface:
    """A plate with the face's area and the sizes of its outline on the mesh, or else of its bounding box."""
    up, _ = _up(env)
    side = math.sqrt(face.area)

    def along(d: np.ndarray) -> float:
        t = d - (d @ n) * n
        size = float(np.linalg.norm(t))
        L = _extent(face, t / size, outline) if size > 1e-6 else 0.0
        return L if L > 0.0 else side

    e = np.zeros(3)
    e[int(np.argmin(np.abs(n)))] = 1.0
    a = e - (e @ n) * n
    a /= np.linalg.norm(a)
    if face.surface_type == "plane" and face.perimeter:
        perimeter = face.perimeter
    elif face.surface_type == "plane" and face.n_edges == 1:  # a full disc has one edge
        perimeter = 2.0 * math.sqrt(math.pi * face.area)
    elif outline is not None:  # that of the smallest rectangle around the face, in the face's own plane
        perimeter = 2.0 * float((outline.high - outline.low).sum())
    else:
        perimeter = 2.0 * (_extent(face, a) + _extent(face, np.cross(n, a)))
    flow = along(_unit(env.velocity, "velocity")) if env.moving else side
    return Surface(kind="plate", normal=tuple(float(x) for x in n), area=face.area, perimeter=perimeter or 4.0 * side,
                   height=along(up), flow_length=flow, minimum_uncertainty=floor, notes=notes)


def surface_from_face(face: FaceInfo, environment: Environment, *, holes: Literal["skip", "external"] = "skip",
                      gap: Gap | None = None, outline: Outline | None = None) -> Surface | None:
    """Describe a CAD face for the correlations; ``None`` for the inside of a hole when ``holes="skip"``.

    Sizes come from the bounding box, and the perimeter of a flat face from the geometry when it was measured. Rounded edges (part cylinders) count as plates facing outward; cones, tori
    and free-form faces count as vertical plates of their own height with a larger uncertainty. ``gap`` (from
    ``find_gaps``) puts a flat face in a channel; pass the gap's wall as ``face`` to describe a channel floor.
    ``outline`` is the outline of a flat face on the mesh (``fea.cooling.gaps.outlines``): its sizes are then measured
    there, which a bounding box gives only for a face square to the coordinate axes.
    """
    if face.area <= 0.0:
        raise InputError(f"face {face.id} has no area", code="bad_value")
    if face.surface_type == "plane" and face.normal is not None:
        plate = _plate_from(face, _unit(face.normal, f"normal of face {face.id}"), environment, (), 0.0, outline)
        if gap is None:
            return plate
        return plate.model_copy(update={"gap": gap.width, "gap_closed": gap.closed, "view_factor": gap.view_factor,
                                        "gap_variation": gap.variation, "gap_heated_walls": gap.heated_walls})
    if face.surface_type == "cylinder" and face.radius and face.axis_direction and face.axis_origin:
        axis = _unit(face.axis_direction, f"axis of face {face.id}")
        i = int(np.argmax(np.abs(axis)))
        share, span = abs(float(axis[i])), face.bbox[3 + i] - face.bbox[i]
        length = (span - 2.0 * face.radius * math.sqrt(max(0.0, 1.0 - share * share))) / share
        length = length if length > 0.0 else span / share
        if length > 0.0 and face.area / (2.0 * math.pi * face.radius * length) < MIN_CYLINDER_COVERAGE:
            out = np.asarray(face.centroid) - np.asarray(face.axis_origin)
            out = out - (out @ axis) * axis
            if np.linalg.norm(out) > 1e-9 * face.radius:
                n = _unit(out, "outward direction") * (-1.0 if face.is_hole else 1.0)
                return _plate_from(face, n, environment, ("rounded edge treated as a flat strip",), 0.0)
        shape = {"kind": "cylinder", "axis": tuple(float(x) for x in axis), "diameter": 2.0 * face.radius, "length": length}
        if not face.is_hole:
            return Surface(**shape)
        if holes == "skip":
            return None
        return Surface(**shape, minimum_uncertainty=1.0,
                       notes=("inside of a hole treated as the outside of a cylinder; likely too much cooling",))
    if face.surface_type == "sphere" and face.radius and face.area > MIN_CYLINDER_COVERAGE * 4.0 * math.pi * face.radius**2:
        return Surface(kind="sphere", diameter=2.0 * face.radius)
    up, _ = _up(environment)
    v = np.zeros(3) if environment.velocity is None else np.asarray(environment.velocity, dtype=np.float64)
    n = np.cross(up, v)
    if np.linalg.norm(n) <= 1e-9 * max(1.0, float(np.linalg.norm(v))):
        n = np.cross(up, np.eye(3)[int(np.argmin(np.abs(up)))])
    note = f"{face.surface_type} face treated as a vertical plate of its own height"
    return _plate_from(face, _unit(n, "normal"), environment, (note,), CURVED_FACE_UNCERTAINTY)


def _in_a_row(surface: Surface, face: FaceInfo, rows: Sequence[tuple[np.ndarray, Mapping[int, tuple[float, float]]]], way: np.ndarray,
              outline: Outline | None = None) -> Surface:
    """An open face that the air reaches over the openings of gaps, such as a fin tip with the wind across the fins.

    Hardly any air enters the gaps, so one boundary layer grows over the whole row. A plate that starts at each strip would get
    several times the film coefficient, and a finned part would look better cooled across the fins than along them.
    ``rows`` holds, for each direction in which gaps are crossed, the rows of ``fea.cooling.gaps.rows_across``.
    """
    mine = [(across, row[face.id]) for across, row in rows if face.id in row]
    if not mine or surface.kind != "plate" or face.surface_type != "plane":
        return surface
    n = _unit(surface.normal, "normal")
    flow = way - (way @ n) * n
    # the face along the first row it lies in, and square to that
    first = mine[0][0] - (mine[0][0] @ n) * n
    first = first / np.linalg.norm(first)
    sides = (first, np.cross(n, first))
    size = [_extent(face, side, outline) for side in sides]
    for across, (start, end) in mine:
        k = 0 if abs(across @ sides[0]) >= abs(across @ sides[1]) else 1
        size[k] += (end - start - size[k]) * _turned(float(way @ across))
    length = float((abs(flow @ sides[0]) * size[0] + abs(flow @ sides[1]) * size[1]) / np.linalg.norm(flow))
    if not length > (surface.flow_length or 0.0):
        return surface
    return surface.model_copy(update={
        "flow_length": length, "minimum_uncertainty": max(surface.minimum_uncertainty, BLOCKED_GAP_UNCERTAINTY),
        "notes": (*surface.notes, f"the air crosses a row of faces with gaps between them: they are taken as one surface, {1000 * length:.3g} mm "
                                  "along the flow")})


@dataclass(frozen=True)
class CoolingConditions:
    """Thermal conditions for a study, with the assumptions behind them and the evidence per face."""

    conditions: list[Convection | Radiation]
    general_assumptions: list[Assumption]  # about the air side and the method
    films: dict[int, FilmResult] = field(default_factory=dict)  # by face id
    surface_temperatures: dict[int, float] = field(default_factory=dict)  # K, that the films were evaluated at
    skipped: tuple[int, ...] = ()  # face ids left without a condition (insides of holes)
    face_assumptions: list[Assumption] = field(default_factory=list)  # one or two per face
    gaps: dict[int, Gap] = field(default_factory=dict)  # faces treated as part of a channel

    @property
    def assumptions(self) -> list[Assumption]:
        return self.general_assumptions + self.face_assumptions


def _per_face(value: float | Mapping[int, float], face_id: int, what: str) -> float:
    if isinstance(value, Mapping):
        if face_id not in value:
            raise InputError(f"no {what} given for face {face_id}", code="missing_value")
        return float(value[face_id])
    return float(value)


def _label(face: FaceInfo) -> str:
    text = f"Face {face.id}{f' ({face.name})' if face.name else ''}, "
    if face.normal is None:
        return text + face.surface_type
    i = int(np.argmax(np.abs(face.normal)))
    if abs(face.normal[i]) > 0.999:
        return text + f"plane facing {'+' if face.normal[i] > 0 else '-'}{'xyz'[i]}"
    return text + "plane with normal (" + ", ".join(f"{x:.2f}" for x in face.normal) + ")"


def _environment_assumptions(env: Environment) -> list[Assumption]:
    def given(name: str) -> bool:
        """Whether the owner gave the value. A stored study holds every field, so a value equal to its default counts as the default."""
        return getattr(env, name) != type(env).model_fields[name].get_default(call_default_factory=True)

    def make(text: str, name: str) -> Assumption:
        return Assumption(text=text, source="owner" if given(name) else "default", topic="load")

    fluid = env.fluid.capitalize()
    out = [
        make(f"{fluid} temperature {env.air_temperature - 273.15:.1f} degC away from the part.", "air_temperature"),
        make(f"{fluid} pressure {env.pressure / 1000:.4g} kPa.", "pressure"),
        make("Gravity acts along (" + ", ".join(f"{g:.3g}" for g in env.gravity) + ") m/s^2.", "gravity"),
    ]
    if not env.moving:
        left = "natural convection only" if any(env.gravity) else f"gravity is zero, so no convection, only conduction into the {env.fluid}"
        out.append(make(f"Still {env.fluid}: {left}, no fan or draught.", "velocity"))
    else:
        out.append(make(f"{fluid} approaches uniformly at (" + ", ".join(f"{v:.3g}" for v in env.velocity) + ") m/s.", "velocity"))
        out.append(Assumption(text=f"The flow along flat faces turns turbulent at Re = {env.critical_reynolds:.2g}.",
                              source="owner" if given("critical_reynolds") else "default", topic="physics"))
    return out


def _pairs(pairs: Sequence[tuple[int, int]]) -> str:
    """Pairs of faces for a sentence."""
    text = ", ".join(f"{a} and {b}" for a, b in pairs[:MAX_PAIRS_IN_TEXT])
    return f"Faces {text}" + (f" and {len(pairs) - MAX_PAIRS_IN_TEXT} more pairs" if len(pairs) > MAX_PAIRS_IN_TEXT else "")


def _left_open(found: Mapping[int, Gap], cooled: Mapping[int, FilmResult], known: Mapping[int, FaceInfo]) -> list[Assumption]:
    """What the search for gaps did not cover, said of the faces that are cooled."""
    out = []
    for reason, limit in (("angle", f"more than {MAX_LEAN_DEG:g} deg from parallel (up to {{angle:.0f}} deg)"),
                          ("width", f"so that the distance between them varies by more than {100 * MAX_GAP_VARIATION:.0f} % about its mean")):
        pairs = {tuple(sorted((p.face, p.across))): p for p in getattr(found, "left_open", ()) if p.reason == reason and p.face in cooled}
        if pairs:
            text = limit.format(angle=max(p.angle for p in pairs.values()))
            out.append(Assumption(
                text=f"{_pairs(sorted(pairs))} face each other, but lean {text}: they are not taken as the walls of a channel and "
                     "are cooled as open faces, which is too much cooling if the gap between them is narrow.", source="engine", topic="physics"))
    unknown = [i for i in getattr(found, "unknown", ()) if i in cooled]
    if unknown:
        out.append(Assumption(
            text=f"{len(unknown)} flat faces are not square to the coordinate axes, and without the mesh of the part their shape is not "
                 "known: no gaps were looked for at them, and they are cooled as open faces, which is too much cooling for fins.",
            source="engine", topic="geometry"))
    curved = [i for i in cooled if known[i].surface_type != "plane"]
    if curved:
        out.append(Assumption(
            text=f"Gaps are looked for between flat faces only: the {len(curved)} curved faces are cooled as if alone in open air, which is "
                 "too much cooling where they stand close together (pins, round fins, curved walls).", source="engine", topic="physics"))
    return out


def conditions_for_faces(
    model: GeometryModel, face_ids: Iterable[int], environment: Environment, *,
    surface_temperature_guess: float | Mapping[int, float], emissivity: float | Mapping[int, float] | None = None,
    view_factors: Mapping[int, float] | None = None, holes: Literal["skip", "external"] = "skip",
    gaps: Mapping[int, Gap] | None = None, mesh: Mesh | None = None,
) -> CoolingConditions:
    """Convection (and radiation) conditions for the faces of a CAD model, one set per face.

    ``surface_temperature_guess`` [K] is one value or one per face; refine it with ``iterate_film``.
    ``emissivity`` (one value or one per face) adds radiation to the surroundings; ``None`` takes the
    environment's value, and with none there either radiation is left out. Flat faces that face each other are treated
    as channels (fins); ``gaps`` takes the answer of ``find_gaps`` if you have it, or ``{}`` to treat every face as open. A gap with
    ``heated_walls=1`` is cooled as a channel whose other wall gets no heat. ``view_factors`` gives, per face, the share of its view that is surroundings;
    the default is 1 in open air and the gap's own value in a gap. It is passed on as ``Radiation.view_factor``.
    ``mesh`` is the mesh of the part: with it (or with gaps that ``find_gaps`` found on it) the shape of each flat face is
    taken from its triangles, so gaps are found and lengths measured whatever the direction of the faces. Without it
    only faces square to the coordinate axes are searched for gaps, and lengths come from bounding boxes.
    """
    ids = list(dict.fromkeys(int(i) for i in face_ids))
    known = {f.id: f for f in model.faces}
    missing = [i for i in ids if i not in known]
    if missing:
        raise SelectionError(f"the model has no face {missing[0]}", details={"missing": missing})
    if not ids:
        raise SelectionError("no faces were given to cool")
    if emissivity is None:
        emissivity = environment.emissivity
    found = find_gaps(model, mesh) if gaps is None else gaps
    shapes = getattr(found, "outlines", None)
    if shapes is None:
        shapes = outlines(model, mesh)[0] if mesh is not None else {}
    shapes = {i: s for i, s in shapes.items() if s.measured}  # a bounding box is read as before, from the face itself
    way = _unit(environment.velocity, "velocity") if environment.moving else np.zeros(3)
    crossed = [d for d in wall_directions(model, found) if _turned(float(way @ d)) > 0.0] if found and environment.moving else []
    rows = [(d, rows_across(model, found, d)) for d in crossed]
    conditions: list[Convection | Radiation] = []
    films: dict[int, FilmResult] = {}
    used: dict[int, float] = {}
    skipped: list[int] = []
    inside: list[int] = []
    per_face: list[Assumption] = []
    for i in ids:
        face = known[i]
        gap = found.get(i)
        described = face if gap is None else known[gap.wall]
        surface = surface_from_face(described, environment, holes=holes, gap=gap, outline=shapes.get(described.id))
        if surface is None:
            skipped.append(i)
            continue
        if face.is_hole and surface.kind == "cylinder":
            inside.append(i)
        if gap is None:
            surface = _in_a_row(surface, face, rows, way, shapes.get(i))
        Ts = _per_face(surface_temperature_guess, i, "surface temperature")
        film = film_coefficient(surface, environment, surface_temperature=Ts)
        films[i], used[i] = film, Ts
        select, label = FacesById(ids=[i]), _label(face)
        if gap is not None:
            label += (f", {1000 * gap.width:.3g} mm from face {gap.across}" if gap.wall == i else
                      f", floor of the {1000 * gap.width:.3g} mm gap between faces {gap.wall} and {gap.across}")
            if gap.lean > 0.0:
                label += f", whose walls lean at {gap.lean:.1f} deg to each other"
        conditions.append(Convection(faces=select, coefficient=film.coefficient, ambient_temperature=environment.air_temperature))
        per_face.append(Assumption(text=f"{label}: {film.describe()}", source="engine", topic="physics"))
        if emissivity is not None:
            eps = _per_face(emissivity, i, "emissivity")
            F = float((view_factors or {}).get(i, surface.view_factor))
            if F <= 0.0:
                continue  # it sees only faces at its own temperature
            radiation = Radiation(faces=select, emissivity=eps, view_factor=F, ambient_temperature=environment.radiation_temperature)
            conditions.append(radiation)
            seen = ("sees only the surroundings" if F == 1.0 else
                    f"sees the surroundings over {100 * F:.0f} % of its view and surfaces at its own temperature over the rest")
            if F < 1.0 and gap is not None and gap.heated_walls == 1:
                seen += f" ({ONE_WALL_NOTE} and is cooler: radiation to it is left out)"
            per_face.append(Assumption(
                text=f"{label}: emissivity {eps:g}, radiates to {environment.radiation_temperature - 273.15:.1f} degC and {seen}; "
                     f"applied as emissivity {radiation.effective_emissivity:.3g}.", source="owner", topic="physics"))
    flat = [known[i] for i in films if known[i].surface_type == "plane"]
    measured = bool(flat) and all(f.perimeter for f in flat)
    shared = _environment_assumptions(environment)
    shared.append(Assumption(
        text="Film coefficients come from published correlations, not from a flow solution. Each face is treated as if alone in "
             "open air: heating of the air by other parts, shielding, recirculation and closed boxes are not included.",
        source="engine", topic="physics"))
    on_mesh = [f for f in flat if f.id in shapes]
    if not on_mesh:
        sizes = ("Face lengths come from bounding boxes; cut-outs are ignored." if measured else
                 "Face lengths and perimeters come from bounding boxes; cut-outs are ignored.")
    else:
        rest = len(films) - len(on_mesh)
        sizes = ("The lengths of flat faces are measured on the mesh, across the whole face in the direction that counts; cut-outs are ignored."
                 + ("" if measured else " Their perimeters are those of the smallest rectangle around each face.")
                 + (f" The lengths of the other {rest} faces come from bounding boxes." if rest else ""))
    shared.append(Assumption(text=sizes, source="engine", topic="geometry"))
    if measured:
        shared.append(Assumption(text="Perimeters of flat faces were measured on the geometry, the borders of holes included.",
                                 source="engine", topic="geometry"))
    in_gap = {i: found[i] for i in films if i in found}
    if in_gap:
        air = (" The air moves along them at the full approach speed: no air bypasses them and the narrowing does not speed it up."
               if environment.moving else "")
        met = sum(any(ACROSS_GAP_NOTE in flag for flag in films[i].flags) for i in in_gap)
        if met:
            air += (f" {met} of them lie in gaps whose walls meet the air: it hardly enters there, and they get a value below that of a "
                    "gap the air blows along.")
        leaning = [g for g in in_gap.values() if g.lean > 0.0]
        if leaning:
            air += (f" {len(leaning)} of them lie in gaps whose walls lean, by up to {max(g.lean for g in leaning):.1f} deg to each other: "
                    "the mean width of such a gap was used, and the uncertainty raised by the square of the share by which its width varies.")
        one = sum(g.heated_walls == 1 for g in in_gap.values())
        if one:
            air += (f" {one} of them lie in gaps with a wall that gets no heat: in still {environment.fluid} they are cooled as channels "
                    "with one heated wall.")
        shared.append(Assumption(
            text=f"{len(in_gap)} flat faces that face each other across a gap are treated as channels.{air}", source="engine", topic="physics"))
    shared += _left_open(found, films, known)
    if emissivity is None:
        shared.append(Assumption(
            text="Radiation is left out because no emissivity was given. In still air it often carries as much heat as convection, "
                 "so temperatures come out too high.", source="default", topic="physics"))
    if skipped:
        shared.append(Assumption(text=f"The insides of holes (faces {', '.join(map(str, skipped))}) get no cooling.",
                                 source="engine", topic="physics"))
    if inside:
        shared.append(Assumption(
            text=f"The insides of holes (faces {', '.join(map(str, inside))}) are cooled like the outside of a cylinder of the same size, as "
                 "asked for. That is a ceiling: less air reaches the inside of a hole, so these film coefficients carry 100 % uncertainty.",
            source="owner", topic="physics"))
    return CoolingConditions(conditions, shared, films, used, tuple(skipped), per_face, in_gap)
