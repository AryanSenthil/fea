"""Autofrettage of a thick ring: bore pressure past first yield, then taken off; the stresses that stay (GPU).

The first ``quasi_static`` case. A ring of an elastic, perfectly plastic steel (von Mises) with free end faces is
loaded at the bore until the inner 40 % of the wall has yielded, held, and unloaded. The yielded bore has grown and
no longer fits the elastic rest of the wall, which squeezes it: a compressive hoop stress stays at the bore and a
tensile one further out.

Why free ends (plane stress) and not the plane-strain slice of ``epp_thick_cylinder``, whose part and material this
case takes over: the closed form for the tube with held ends, ``sigma_t - sigma_r = 2 k``, needs
``sigma_z = (sigma_r + sigma_t) / 2`` in the plastic zone, which a von Mises material gives at Poisson's ratio 1/2
only. This project's plastic law is von Mises, and at 0.3 that form breaks its own yield condition: with the axial
stress ``nu (sigma_r + sigma_t)`` that plane strain demands of the elastic zone, its von Mises stress next to the
plastic radius is ``Y sqrt(1 + (1 - 2 nu)^2 c^4 / (3 b^4))``, 0.6 % over yield at this pressure (a test says so). With
free ends the von Mises ring has an exact closed form, Nadai's, which holds for any Poisson's ratio.

The closed form, derived here (r from the bore a to the outside b, sigma_z = 0, yield stress Y, bore pressure p):

* equilibrium of a ring: ``d sigma_r / dr = (sigma_t - sigma_r) / r``;
* the plastic zone a <= r <= c is at yield, ``sigma_r^2 - sigma_r sigma_t + sigma_t^2 = Y^2``. Write
  ``sigma_r = (2 Y / sqrt 3) cos(phi + pi/6)`` and ``sigma_t = (2 Y / sqrt 3) cos(phi - pi/6)``: the yield equation
  holds for every phi, ``sigma_t - sigma_r = (2 Y / sqrt 3) sin(phi)``, and equilibrium becomes
  ``dr / r = -(sqrt 3 / 2 + cot(phi) / 2) dphi``, so ``r^2 sin(phi) exp(sqrt 3 phi)`` is the same at every radius of
  the zone. phi runs from pi/3 (hoop tension alone) to 5 pi/6 (the highest bore pressure, 2 Y / sqrt 3);
* the elastic zone c <= r <= b is Lame's with a free outside: ``sigma_r = A (1 - b^2/r^2)``, ``sigma_t = A (1 +
  b^2/r^2)``. It just yields at r = c, which gives ``A = Y c^2 / sqrt(c^4 + 3 b^4)`` and ``tan(phi_c) = sqrt 3
  b^2 / c^2``;
* the bore pressure of a plastic radius c is ``-sigma_r(a)``, with phi at the bore from the constant above. First
  yield (c = a) is at ``Y (b^2 - a^2) / sqrt(a^4 + 3 b^4)``;
* the outside is elastic and free, with ``sigma_r = sigma_z = 0`` there: ``u(b) = b sigma_t(b) / E = 2 A b / E``;
* unloading takes Lame's elastic stresses of the full pressure off again: ``sigma_r - K (1 - b^2/r^2)`` and
  ``sigma_t - K (1 + b^2/r^2)`` with ``K = p a^2 / (b^2 - a^2)``. That holds while nothing yields on the way back.
  The way back is a straight line in stress between two states inside or on the yield surface, which is convex, so it
  is enough that the state it ends in lies inside the surface at every radius. Here its von Mises stress is 151 MPa
  at most (at the bore, where the hoop stress stands alone) against 240 MPa;
* the outside after unloading, by the same argument as under load: ``u(b) = b sigma_t,residual(b) / E``.

Where each formula comes from: all but the last are ``fea.verify.analytic.elastic_plastic_cylinder`` with
``criterion="mises"`` and ``ends="plane_stress"`` (its fields ``hoop_stress`` and ``residual_hoop`` and its values
``plastic_radius``, ``outer_displacement`` and ``reverse_yield``), which names Nadai (1931), Hill (1950, ch. V) and
Chakrabarty (2006) as its sources. Those books were not at hand when this case was written: the derivation above
stands in for them, and ``tests/verify/test_autofrettage_case.py`` checks the fields at this case's numbers
(equilibrium, the bore and the outside, continuity at c, the yield condition inside and outside the zone, the state
after unloading). The last formula is evaluated in this module, and the record of its target says so.

The closed form is for small strains, for a pressure on the bore as drawn and for a ring thin enough to have no
stress across its thickness. The run differs in three ways: the engine's plastic law is the one for large
deformation; the ring is 20 mm thick against a wall of 100 mm; and the run is an event in time, with mass and
damping, not a static solve. The traps of the case say what follows from each, and its notes give what was measured.
The event is what the growth that stays after unloading feels most; how slow it has to be, and in how many pieces
its ramps, was measured. Every measured figure in the notes and in the tests is for the engine's default arithmetic,
single precision (``solver.precision`` "mixed"): in double precision the outside grows about 0.03 % of the closed
form less, under load and after unloading, on all three meshes, and the nine targets pass in both.

Two things about the targets. The harness reads a displacement at a point (it has no mean over a face), and on
these meshes the outside does not grow by the same amount all around the ring. The two displacement targets are
therefore readings at one point; a difference between two meshes or two events that is smaller than the spread
around the ring says nothing of the ring as a whole, and the notes give the mean over the outside beside each
reading. And the reading of plastic strain beyond the plastic radius is a coarse guard against yield far beyond
that radius, not a check of it. What holds the radius itself is a test of the nodes
(``test_plastic_zone_ends_at_the_plastic_radius``), and it does not hold it equally well both ways: outward to half
an element, inward to about 0.7 of an element (it first fails once the closed form puts the radius 0.27 to 0.53 of
an element further out, or 0.69 to 0.73 further in; measured on the three meshes in steps of 1 % of pressure). Too
small a zone is caught by the growth of the outside, which feels the plastic radius much sooner: 10 % less at 5 %
less pressure, ten times its band.

The tolerances are suggestions for the owner to review: the plan's bands for a displacement (1 %) and for a stress
(warn at 5 %, fail at 10 %), and one of this case's own for a plastic strain that should not be there.

A listing of the case (``verify.list``) cuts each trap at 240 characters and shows no notes; the report of a run
shows traps and notes, each cut at 300. No trap and no note of the case is longer than 240 characters. The traps are
few and short for a second reason: the listing has to stay under the 20,000 characters of JSON above which the MCP
interface gives a client no text copy of an answer, and a test holds its size. What a trap has no room for is in a
note.
"""

from __future__ import annotations

from pathlib import Path

from fea.core.errors import InputError
from fea.core.study import (
    Amplitude,
    MaterialAssignment,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
    StudyType,
    TransientOptions,
)
from fea.verify import analytic

from . import _parts
from ._spec import cite, closed_form, on, recipe, rollers
from .base import (
    TOL_DISPLACEMENT,
    BenchmarkCase,
    Citation,
    GeometryFacts,
    LineAverage,
    MeshGuidance,
    PointValue,
    SymmetryPlane,
    Target,
    Vec3,
    fail_within,
    stress_bands,
)
from .epp_thick_cylinder import MATERIAL, NAMES, PARAMS

CASE_ID = "autofrettage_ring"
PRESSURE = 160e6  # Pa on the bore at the peak: between first yield (102.9 MPa) and the limit (184.7 MPa)
#: The event, in seconds: the pressure rises, is held, falls and stays off. The lowest vibration that an even
#: pressure excites is the whole ring breathing (5.7 kHz, a period of about 0.18 ms): each ramp lasts about 90 of
#: them. The ring's lowest vibration is another one, ovalling (2.4 kHz, 0.41 ms; both from a plane-stress model of
#: the quarter ring with these supports). An even pressure on an even mesh would not drive it. These meshes are
#: not even, and a part of the growth that stays goes with cos 2 theta: -6 nm of 22 um on the medium mesh. CalculiX
#: has -5 nm of it in a static solve, so that much is the mesh's own; ramps of 4 ms make it -9 nm, and the default
#: number of time steps, which adds mass unevenly, +23 nm (all measured).
RAMP = 16.0e-3
HOLD = 1.0e-3
DURATION = 2 * (RAMP + HOLD)
#: Results are written this many times over the event, every half hold; the targets read the end of the first hold
#: and the last result.
OUTPUTS = 68
#: Straight pieces of each ramp of the load history. The history meets 3 s^2 - 2 s^3 at the ends of the pieces and
#: is straight in between, so the rate of loading changes in steps: it starts and ends at 0.046 / RAMP and changes
#: by at most 0.091 / RAMP from one piece to the next. The steps count: with 16 pieces (0.18 and 0.33 / RAMP) the
#: growth that stays after unloading came out 0.09 % larger, at the target's point and in the mean over the outside
#: alike (measured, see the notes of the case).
RAMP_PIECES = 64
HISTORY = "pressure_cycle"
#: Damping by mass, 1/s: a vibration dies as exp(-alpha t / 2), so within 0.1 ms here, a tenth of a hold.
DAMPING = 2.0e4
#: The time step the explicit engine is to take, s. It gives a quasi-static event a number of steps and adds mass to
#: the elements that need a shorter step; the default number (50,000) makes the step 0.68 microseconds over this
#: event and adds 3.7 times the ring's mass on the medium mesh. The case asks for DURATION / TIME_STEP steps instead,
#: which adds 0.1, 0.5 and 8.4 % of the ring's mass on the three meshes (all measured).
TIME_STEP = 2.0e-7
STEPS = round(DURATION / TIME_STEP)
#: Element sizes of the three meshes, m: the coarse one has 5 elements through the wall.
SIZES = (0.02, 0.0133, 0.00667)
#: How far beyond the plastic radius the reading that must show no plastic strain is taken, m: half a coarse element.
#: Nodal plastic strain spreads 4.6, 3.5 and 1.8 mm beyond the plastic radius on the three meshes (measured). From
#: this far the reading is a guard against yield far beyond the radius and no more: see the target's own text.
ELASTIC_PROBE = SIZES[0] / 2
# ------------------------------------------------------------ suggested tolerance
#: A plastic strain counts as none below this share of the yield strain Y / E (this case's own choice).
TOL_NO_PLASTIC_STRAIN = 0.01

SOURCE = Citation(
    document="Nadai, A. (1931) Plasticity, McGraw-Hill (thick ring in plane stress with the von Mises condition); "
    "Hill, R. (1950) The Mathematical Theory of Plasticity, Oxford, ch. V (expansion of a tube, residual stresses)",
    access="paid",
    note="not read for this case: the closed form is derived in the case module and checked numerically in the tests",
)


def reference(inner_radius: float = PARAMS["inner_radius"], outer_radius: float = PARAMS["outer_radius"]) -> analytic.Reference:
    """Nadai's ring at the peak pressure, with the stresses that stay after elastic unloading (radii in mm, as the part)."""
    return analytic.elastic_plastic_cylinder(inner_radius * 1e-3, outer_radius * 1e-3, MATERIAL.yield_strength,
                                             pressure=PRESSURE, criterion="mises", youngs_modulus=MATERIAL.youngs_modulus,
                                             poisson_ratio=MATERIAL.poisson_ratio, ends="plane_stress")


def residual_outer_displacement() -> float:
    """Radial displacement of the outside after unloading, m: ``b sigma_t,residual(b) / E`` (see the module text)."""
    b = PARAMS["outer_radius"] * 1e-3
    return b * float(reference()["residual_hoop"](b)) / MATERIAL.youngs_modulus


def radii(inner_radius: float = PARAMS["inner_radius"], outer_radius: float = PARAMS["outer_radius"]) -> dict[str, float]:
    """The radii at which the targets are read, m, for a ring of these radii in mm.

    A ring that the peak pressure yields to within ``ELASTIC_PROBE`` of its outside has no place for the reading
    beyond the plastic radius, and is refused (one that the pressure yields right through is refused by the closed
    form itself, which has no answer above the limit pressure).
    """
    c = reference(inner_radius, outer_radius)["plastic_radius"]
    if c + ELASTIC_PROBE >= outer_radius * 1e-3:
        raise InputError(
            f"the reading {ELASTIC_PROBE * 1e3:g} mm beyond the plastic radius ({c * 1e3:.2f} mm) would lie outside the ring "
            f"(outer radius {outer_radius:g} mm): {PRESSURE / 1e6:g} MPa yields this ring almost through", code="bad_value",
            hint="take a thicker wall: the case needs more than that distance of elastic wall beyond the plastic radius")
    return {"bore": inner_radius * 1e-3, "plastic_radius": c, "elastic": c + ELASTIC_PROBE, "outer": outer_radius * 1e-3}


def load_history(pieces: int = RAMP_PIECES) -> Amplitude:
    """Share of the peak pressure over the event: a smooth rise, a hold, a smooth fall, a hold with the pressure off.

    Each ramp is ``pieces`` straight pieces between points of ``3 s^2 - 2 s^3``, s the share of the ramp gone by.
    """
    def smooth(s: float) -> float:
        return s * s * (3.0 - 2.0 * s)

    shares = [k / pieces for k in range(pieces + 1)]
    rise = [(s * RAMP, smooth(s)) for s in shares]
    fall = [(RAMP + HOLD + s * RAMP, 1.0 - smooth(s)) for s in shares]
    return Amplitude(name=HISTORY, points=[*rise, *fall, (DURATION, 0.0)])


def build_geometry(out_dir: Path, *, inner_radius: float, outer_radius: float, height: float) -> Path:
    """The x >= 0, y >= 0 quarter of the ring, z from 0 (its middle plane) to ``height`` (a free end face).

    A ring that the case refuses (see ``radii``) is refused here as well, before anything is written.
    """
    radii(inner_radius, outer_radius)
    return _parts.write_quarter_ring(out_dir, CASE_ID, inner_radius, outer_radius, height, NAMES, "ring")


def geometry_facts(*, inner_radius: float, outer_radius: float, height: float) -> GeometryFacts:
    points = {name: (r * 1e3, 0.0, height / 2) for name, r in radii(inner_radius, outer_radius).items()}
    return _parts.quarter_ring_facts(inner_radius, outer_radius, height, NAMES, "ring", points)


def case() -> BenchmarkCase:
    ref = reference()
    if ref["reverse_yield"]:
        raise ValueError("the bore yields again on unloading at this pressure: the stresses that stay are not Lame's")
    h = PARAMS["height"] * 1e-3
    at = radii()
    a, b, c = at["bore"], at["outer"], at["plastic_radius"]
    E, Y = MATERIAL.youngs_modulus, MATERIAL.yield_strength
    loaded = RAMP + HOLD
    source = cite(ref)
    # the one target whose last step is worked out here, not in fea.verify.analytic: its record says which step
    source_stays = source.model_copy(update={"note": (
        f"residual_hoop(b) from fea.verify.analytic: {ref.name}; u(b) = b residual_hoop(b) / E is worked out in the case "
        "module (residual_outer_displacement)")})
    disp = fail_within(TOL_DISPLACEMENT)
    amplitude = "A = Y c^2 / sqrt(c^4 + 3 b^4)"
    lame = "K = p a^2 / (b^2 - a^2)"

    def mid_height(where: str) -> Vec3:
        return (at[where], 0.0, h / 2)

    def hoop(name: str, quantity: str, where: str, when: float | str, value: float, formula: str) -> Target:
        """A hoop stress: yy on the y = 0 face, averaged from the middle plane to the free face."""
        r = at[where]
        return closed_form(name, f"hoop stress (yy on the y = 0 plane) {quantity}, averaged through the thickness",
                           LineAverage(field="stress", component="yy", start=(r, 0.0, 0.0), end=(r, 0.0, h), at=when), value,
                           "Pa", stress_bands(), source, formula)

    targets = [
        closed_form("ur_outer_loaded", "radial displacement (x) of the outside at the peak pressure, read at one point on the y = 0 plane",
                    PointValue(field="displacement", component="x", point=mid_height("outer"), at=loaded),
                    ref["outer_displacement"], "m", disp, source, f"2 A b / E, {amplitude}"),
        hoop("hoop_outer_loaded", "at the outside at the peak pressure", "outer", loaded, float(ref["hoop_stress"](b)),
             f"2 A, {amplitude}"),
        hoop("hoop_plastic_radius_loaded", "at the plastic radius at the peak pressure: the highest in the wall", "plastic_radius",
             loaded, float(ref["hoop_stress"](c)), f"A (1 + b^2 / c^2), {amplitude}"),
        hoop("hoop_bore_loaded", "at the bore at the peak pressure", "bore", loaded, float(ref["hoop_stress"](a)),
             "(sqrt(4 Y^2 - 3 p^2) - p) / 2 (the yield condition with sigma_r = -p)"),
        closed_form("plastic_strain_elastic_zone", f"equivalent plastic strain at the peak pressure {ELASTIC_PROBE * 1e3:g} mm "
                    "(half a coarse element) beyond the plastic radius. A guard against yield far beyond that radius, not a "
                    "check: it still passes with 5 % too much pressure and cannot see too small a zone",
                    PointValue(field="plastic_strain", point=mid_height("elastic"), at=loaded), 0.0, "1",
                    fail_within(absolute=TOL_NO_PLASTIC_STRAIN * Y / E), source, "0 for r > c"),
        hoop("residual_hoop_bore", "at the bore after unloading", "bore", "last", float(ref["residual_hoop"](a)),
             f"(sqrt(4 Y^2 - 3 p^2) - p) / 2 - K (1 + b^2 / a^2), {lame}"),
        hoop("residual_hoop_plastic_radius", "at the plastic radius after unloading: the highest tension that stays",
             "plastic_radius", "last", float(ref["residual_hoop"](c)), f"(A - K) (1 + b^2 / c^2), {amplitude}, {lame}"),
        hoop("residual_hoop_outer", "at the outside after unloading", "outer", "last", float(ref["residual_hoop"](b)),
             f"2 (A - K), {amplitude}, {lame}"),
        closed_form("residual_ur_outer", "radial displacement (x) of the outside after unloading, read at one point on the y = 0 plane",
                    PointValue(field="displacement", component="x", point=mid_height("outer"), at="last"),
                    residual_outer_displacement(), "m", disp, source_stays, f"2 (A - K) b / E, {amplitude}, {lame}"),
    ]
    study = StudySpec(
        name=CASE_ID,
        type=StudyType.QUASI_STATIC,
        materials=[MaterialAssignment(material=MATERIAL)],
        supports=rollers("sym_x", "sym_y", "end_z0"),
        loads=[PressureLoad(faces=on("bore"), magnitude=PRESSURE, amplitude=HISTORY)],
        amplitudes=[load_history()],
        nonlinear=NonlinearOptions(large_deformation=True, plasticity=True, pressure="dead"),
        transient=TransientOptions(duration=DURATION, output_interval=DURATION / OUTPUTS, scheme="explicit",
                                   rayleigh_alpha=DAMPING),
        solver=SolverOptions(extra={"explicit_quasi_static_steps": STEPS}),
        assumptions=["perfect plasticity (von Mises, no hardening)", "free end faces: a ring in plane stress",
                     "the pressure acts on the bore as drawn (dead), as the small-strain closed form has it",
                     f"the event is slow, with ramps of {RAMP * 1e3:g} ms: with ramps twice as long the growth of the outside "
                     "that stays changes by 0.01 % of the closed form at the point the target reads and by 0.02 % in the mean "
                     "over the outside (measured on the medium mesh; a test holds both)"],
    )
    return BenchmarkCase(
        id=CASE_ID,
        title="Autofrettage of a thick ring: stresses that stay after overpressure",
        study_type=StudyType.QUASI_STATIC,
        tier="T1",
        summary="A ring with a 100 mm bore radius, a 200 mm outer radius and free end faces yields at 240 MPa without "
        "hardening. The bore pressure rises smoothly to 160 MPa, which yields the inner 40 % of the wall, is held, and is "
        "taken off again. The hoop stresses and the growth of the outside under the peak pressure, and those that stay "
        "after unloading, are compared with Nadai's closed form for a von Mises ring in plane stress.",
        source=SOURCE,
        geometry=recipe(__name__, PARAMS, "quarter ring a = 100, b = 200 mm, 10 mm along z from its middle plane"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=SIZES, notes="coarse = 5 TET10 through the wall"),
        model_fraction=0.125,
        symmetry=[SymmetryPlane(normal=(1, 0, 0), faces=["sym_x"]), SymmetryPlane(normal=(0, 1, 0), faces=["sym_y"]),
                  SymmetryPlane(normal=(0, 0, 1), faces=["end_z0"])],
        traps=[
            "Do not hold the end face z = 10 mm: that is the plane-strain slice, for which this closed form is not.",
            "State the pressure dead (on the bore as drawn), as in the closed form. The engine's default with large "
            "deformation follows the bore, and the growth that stays then reads 1.7 % high: out of its 1 % band.",
            "CalculiX 2.24 cannot run the case as written: with large deformation its pressure always follows. In its static "
            "run with small strains the two readings of the growth of the outside are within 0.05 % of the closed form.",
            "On the medium mesh residual_hoop_plastic_radius passes with a warning: 5.6 % low, outside the 5 % warn band, "
            "inside the 10 % fail band. Nodal values round off the kink of the hoop stress there (CalculiX: 5.4 % low).",
            "The displacement targets read one point of the outside. After unloading the growth varies around the ring by "
            "0.39, 0.18 and 0.07 % of the closed form (coarse to fine): a smaller difference says nothing of the ring.",
            "Compare hoop stresses averaged through the thickness, as the targets do: the middle plane carries up to 3 MPa "
            "(2 %) more than the free face.",
            "Do not shorten the ramps, give them fewer pieces or leave the time steps to the engine (its 50,000 add 3.7 times "
            "the ring's mass): more growth stays, 0.52 % above the closed form with ramps of 4 ms against 0.14 % (mean over "
            "the outside).",
            "test_plastic_zone_ends_at_the_plastic_radius in tests/verify/test_autofrettage_case.py holds the plastic radius "
            "outward to half an element, inward to 0.7 of one. Too small a zone shows in the growth of the outside: -10 % at "
            "5 % less load.",
        ],
        notes=[f"first yield at {ref['yield_onset_pressure'] / 1e6:.2f} MPa, limit pressure {ref['limit_pressure'] / 1e6:.2f} MPa, "
               f"plastic radius {c * 1e3:.3f} mm at the peak of {PRESSURE / 1e6:.0f} MPa",
               f"results are needed at every {DURATION / OUTPUTS * 1e3:g} ms; the targets read {loaded * 1e3:g} ms (the end "
               "of the hold at the peak) and the last one",
               "the points of the targets sit on the y = 0 symmetry face, so radial = x and hoop = y there",
               f"the event is given {STEPS:,} time steps of {TIME_STEP * 1e6:g} microseconds (solver.extra "
               "'explicit_quasi_static_steps'): that adds 0.1, 0.5 and 8.4 % of the ring's mass on the three meshes, and the "
               "kinetic energy stays below 0.007 % of the internal energy",
               "the engine's default of 50,000 time steps adds 3.7 times the ring's mass on the medium mesh; the growth that "
               "stays is then 0.21 % above the closed form at the target's point and 0.27 % in the mean over the outside "
               "(case: 0.05, 0.14 %)",
               "CalculiX runs a static copy of the study (scheme 'implicit', the same loads at fewer times) with either small "
               "strains or a pressure that follows the bore; it refuses a dead pressure with large deformation",
               "the measured figures here are for the default arithmetic (solver.precision 'mixed', single precision). In "
               "double the outside grows 0.02 to 0.03 % of the closed form less on every mesh, under load and after; the nine "
               "targets pass in both",
               "growth of the outside above the closed form, at the target's point / in the mean over the outside, coarse, "
               "medium, fine mesh: under load 0.19 / 0.16, 0.15 / 0.17, 0.15 / 0.16 %; after unloading 0.31 / 0.12, "
               "0.05 / 0.14, 0.07 / 0.09 %",
               "range of that growth around the outside after unloading: -0.07 to +0.32 %, +0.04 to +0.22 % and +0.05 to "
               "+0.12 % on the three meshes. CalculiX with small strains has the same pattern on the medium mesh (-0.05 to "
               "+0.12 %): it is the mesh's",
               "the growth that stays is the small difference of the growth under load (124 um) and the elastic spring-back "
               "(102 um): an error of 1 % in the first is 5.5 % of it. It is the target that feels the event and the pressure "
               "most",
               "ramps, medium mesh, growth at the point above the closed form under load / after unloading: 4 ms in "
               "16 pieces 0.23 / 0.63 %; 4 ms in 64 pieces 0.18 / 0.35 %; 16 ms in 16 pieces 0.17 / 0.14 %; the case 0.15 / "
               "0.05 %; 32 ms 0.15 / 0.03 %",
               "the same in the mean over the outside: 0.25 / 0.80 %; 0.20 / 0.52 %; 0.19 / 0.23 %; the case 0.17 / 0.14 %; "
               "32 ms 0.17 / 0.12 %; and 8 ms in 64 pieces 0.17 / 0.22 %. The 0.17 % under load is not the speed of the event: "
               "it stays",
               "time step, fine mesh: half the step (0.27 % of mass added, not 8.4 %) moves the mean growth of the outside "
               "by 0.003 % at most. The point's reading after unloading moves from 0.07 to 0.05 %: a 2 nm part going with "
               "cos 2 theta changes sign",
               "pressure that follows the bore, medium mesh, growth at the point above the closed form under load / after "
               "unloading: explicit engine 0.60 (pass) / 1.66 % (miss); CalculiX, static, 0.57 / 1.57 % with 8 pieces per "
               "ramp, 0.56 / 1.54 % with 64",
               "a pressure that follows acts on the grown bore, 0.20 % larger in area at the peak: by the closed form at that "
               "load the outside grows 0.45 % more under load and 1.6 % more after unloading, and so the engine's two runs "
               "differ (in the mean)",
               "CalculiX with a pressure that follows, over its own run with small strains: 0.58 / 1.62 % with 8 pieces per "
               "ramp (the copy the tests run), 0.57 / 1.59 % with 64",
               "kink at the plastic radius, medium mesh: the reading is 1.8 MPa low under load (0.9 % of 198.4) and 2.0 MPa "
               "low after unloading (5.6 % of 35.8): the same 1.8 MPa, and 0.2 MPa more as unloading takes 0.15 % more than "
               "Lame's 162.6 MPa off",
               "that reading after unloading on the coarse and fine mesh: 1.0 % and 3.6 % low, no warning. CalculiX with "
               "small strains on the medium mesh: 1.9 MPa low at both times (0.9 % and 5.4 %, the same warning); it takes "
               "0.05 % more than Lame's off",
               "thickness (20 mm, wall 100 mm), medium mesh: in the plastic zone the hoop stress at the middle plane is up to "
               "2.9 MPa (2 %) above that at the free face under load, 2.7 MPa after unloading. The growth of the outside does "
               "not feel it",
               "CalculiX, static, small strains, medium mesh, against the closed form: growth of the outside at the target's "
               "point -0.01 % under load, -0.04 % after unloading (in the mean +0.01, +0.04 %); hoop stresses at bore and "
               "outside within 0.9 %",
               "plastic strain 10 mm beyond the plastic radius, three meshes: 0 as written; 2.9e-6, 4.1e-6 and 3.8e-6 "
               "with 5 % too much pressure (band 1.14e-5: pass, growth of the outside +13 %); 1.4e-5, 1.6e-5 and 1.9e-5 with "
               "6 % (miss, growth +16 %)",
               "nodes with plastic strain above that band end 3.7, 2.1 and 1.0 mm beyond the plastic radius, the last node "
               "with any 4.6, 3.5 and 1.8 mm beyond. With 5 % less pressure the medium mesh still reads 0 (growth -10 %). "
               "CalculiX reads 6e-8 there",
               "test of the nodes, pressure changed in steps of 1 %, coarse / medium / fine mesh: it first fails with 3 / 3 / "
               "2 % too much, where the closed form puts the plastic radius 5.5 / 5.5 / 3.6 mm (0.27 / 0.41 / 0.53 of an "
               "element) further out",
               "with too little pressure it first fails at 10 / 6 / 3 % less (radius 0.72 / 0.69 / 0.73 of an element further "
               "in) and passes at 9 / 5 / 2 % less (0.66 / 0.59 / 0.49), where the outside grows 17 / 10 / 4 % less: 2.3 % per "
               "1 % of pressure"],
    )
