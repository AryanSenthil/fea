"""Two elastic bars meeting end on (Saint-Venant): the study and the targets both two-bar cases share."""

from __future__ import annotations

import math

from fea.core.geometry import BodiesByName
from fea.core.materials import Material
from fea.core.results import HistoryValue
from fea.core.study import Contact, MaterialAssignment, StudyType
from fea.verify import analytic

from ._impact import (
    TOL_ENERGY_FAIL,
    TOL_ENERGY_WARN,
    TOL_EVENT_TIME_FAIL,
    TOL_EVENT_TIME_WARN,
    TOL_IMPACT_FORCE_FAIL,
    TOL_IMPACT_FORCE_WARN,
    TOL_SPEED_FAIL,
    TOL_SPEED_WARN,
    at_point,
    contact_force,
    explicit_study,
    mean_velocity,
    motion_bands,
    relative_bands,
)
from ._spec import cite, closed_form, on, recipe
from .base import BenchmarkCase, Citation, Combined, MeshGuidance, Vec3, stress_bands

#: Results are written this many times per wave transit of the striker; the targets sit on these times.
OUTPUTS_PER_TRANSIT = 20
#: A stress target must sit on a plateau: the closed form is the same this many outputs before and after it.
PLATEAU_MARGIN = 3
SOURCE = Citation(document="Timoshenko & Goodier, Theory of Elasticity, 3rd ed. (McGraw-Hill, 1970)",
                  section="ch. 14, longitudinal impact of bars (Saint-Venant's solution)", access="paid")


def bar_points(length_1: float, length_2: float, side: float) -> dict[str, Vec3]:
    """Probe points in millimetres: the middle and the free end of each bar, on the axis."""
    h = side / 2
    return {"striker_middle": (-length_1 / 2, h, h), "striker_free": (-length_1, h, h),
            "target_middle": (length_2 / 2, h, h), "target_free": (length_2, h, h)}


def reference(params: dict[str, float], striker: Material, target: Material, speed: float) -> analytic.Reference:
    a = params["side"] * 1e-3
    return analytic.bar_bar_impact(
        params["length_1"] * 1e-3, params["length_2"] * 1e-3, striker.youngs_modulus, striker.density, speed,
        area=a * a, modulus_2=target.youngs_modulus, density_2=target.density)


def _on_plateau(field, s: float, k: int, step: float) -> float:
    """The closed-form stress at output k, checked to be the same a few outputs before and after."""
    around = [float(field(s, (k + j) * step)) for j in (-PLATEAU_MARGIN, 0, PLATEAU_MARGIN)]
    if max(around) - min(around) > 1e-9 * max(abs(v) for v in around):
        raise ValueError(f"output {k} is not on a stress plateau at s = {s}: {around}")
    return around[1]


def two_bar_case(module: str, case_id: str, title: str, summary: str, params: dict[str, float], striker: Material,
                 target: Material, speed: float, notes: list[str]) -> BenchmarkCase:
    """The case of a striker bar (moving at ``speed`` along +x) that meets a target bar at rest."""
    ref = reference(params, striker, target, speed)
    points = bar_points(**params)
    l1, l2 = params["length_1"] * 1e-3, params["length_2"] * 1e-3
    t1, t2 = ref["transit_time_1"], ref["transit_time_2"]
    step = t1 / OUTPUTS_PER_TRANSIT
    outputs = math.ceil((ref["contact_time"] + 2 * max(t1, t2)) / step)
    end = outputs * step
    # the middle of the first stress plateau at the middle of each bar
    k1 = round(t1 / step)
    k2 = round(0.5 * (0.5 * t2 + min(2 * t1 + 0.5 * t2, 1.5 * t2)) / step)
    reach = speed * max(t1, t2)
    plateau = 2 * min(t1, t2)  # the contact force is constant until the first reflection comes back
    energy = ref["kinetic_energy"]
    energy_1 = ref["mass_1"] * ref["final_speed_1"] ** 2 / 2 + ref["vibration_energy_1"]
    energy_2 = ref["mass_2"] * ref["final_speed_2"] ** 2 / 2 + ref["vibration_energy_2"]
    source = cite(ref)
    targets = [
        closed_form("striker_stress_xx_first_plateau", "stress xx at the middle of the striker while the first wave has "
                    "passed it and its reflection has not", at_point("stress", "xx", points["striker_middle"], k1 * step),
                    _on_plateau(ref["stress_1"], l1 / 2, k1, step), "Pa", stress_bands(), source,
                    "-Z1 Z2 v / ((Z1 + Z2) A), Z = rho c A"),
        closed_form("target_stress_xx_first_plateau", "stress xx at the middle of the target on its first plateau",
                    at_point("stress", "xx", points["target_middle"], k2 * step),
                    _on_plateau(ref["stress_2"], l2 / 2, k2, step), "Pa", stress_bands(), source,
                    "-Z1 Z2 v / ((Z1 + Z2) A)"),
        closed_form("striker_free_end_ux_final", "displacement x of the free end of the striker at the end of the run",
                    at_point("displacement", "x", points["striker_free"]), float(ref["displacement_1"](l1, end)), "m",
                    motion_bands(reach), source, "time integral of the wave solution's velocity at the free end"),
        closed_form("target_free_end_ux_final", "displacement x of the free end of the target at the end of the run",
                    at_point("displacement", "x", points["target_free"]), float(ref["displacement_2"](l2, end)), "m",
                    motion_bands(reach), source, "time integral of the wave solution's velocity at the free end"),
        closed_form("striker_final_speed", "mean velocity x of the striker after the last contact", mean_velocity("striker", "x"),
                    ref["final_speed_1"], "m/s", motion_bands(speed, TOL_SPEED_WARN, TOL_SPEED_FAIL), source,
                    "momentum of the striker over its mass"),
        closed_form("target_final_speed", "mean velocity x of the target after the last contact", mean_velocity("target", "x"),
                    ref["final_speed_2"], "m/s", motion_bands(speed, TOL_SPEED_WARN, TOL_SPEED_FAIL), source,
                    "momentum of the target over its mass"),
        closed_form("restitution", "separation speed of the two centres of mass over the closing speed",
                    Combined(of=mean_velocity("target", "x"), minus=mean_velocity("striker", "x"), over=speed),
                    ref["restitution"], "1", motion_bands(1.0, TOL_SPEED_WARN, TOL_SPEED_FAIL), source, "(V2 - V1) / v"),
        closed_form("contact_time", "time from first touch (t = 0) to the end of the contact force",
                    contact_force("pair_force", "x", "last_time"), ref["contact_time"], "s",
                    relative_bands(TOL_EVENT_TIME_WARN, TOL_EVENT_TIME_FAIL), source,
                    "when the returning waves first ask for tension across the contact"),
        closed_form("first_contact_force", "force x of the target on the striker on its first plateau: mean over 10 to 90 % of it",
                    contact_force("pair_force", "x", "mean", 0.1 * plateau, 0.9 * plateau), -ref["contact_force"], "N",
                    relative_bands(TOL_IMPACT_FORCE_WARN, TOL_IMPACT_FORCE_FAIL), source, "-Z1 Z2 v / (Z1 + Z2)"),
        closed_form("striker_final_energy", "kinetic and strain energy of the striker after the last contact",
                    HistoryValue(series="mechanical", of="striker", reduce="last"), energy_1, "J",
                    motion_bands(energy, TOL_ENERGY_WARN, TOL_ENERGY_FAIL), source,
                    "m1 V1^2 / 2 plus the energy of the waves left in the striker"),
        closed_form("target_final_energy", "kinetic and strain energy of the target after the last contact",
                    HistoryValue(series="mechanical", of="target", reduce="last"), energy_2, "J",
                    motion_bands(energy, TOL_ENERGY_WARN, TOL_ENERGY_FAIL), source,
                    "m2 V2^2 / 2 plus the energy of the waves left in the target"),
    ]
    start = {"striker": (speed, 0.0, 0.0), "target": (0.0, 0.0, 0.0)}
    study = explicit_study(
        case_id,
        [MaterialAssignment(bodies=BodiesByName(names=["striker"]), material=striker),
         MaterialAssignment(bodies=BodiesByName(names=["target"]), material=target)],
        duration=end, output_interval=step,
        contacts=[Contact(kind="frictionless", faces_a=on("striker_front"), faces_b=on("target_front"))],
        assumptions=["linear elastic, Poisson's ratio 0", "frictionless contact over the whole end faces",
                     "the bars touch at t = 0", "no gravity, no damping",
                     f"the striker starts at {speed:g} m/s along +x, the target at rest"],
        velocity=start,
    )
    return BenchmarkCase(
        id=case_id,
        title=title,
        study_type=StudyType.DYNAMIC,
        tier="T1",
        summary=summary,
        source=SOURCE,
        geometry=recipe(module, params, "two bars of the same square section along x, touching at x = 0: the striker on "
                        "x < 0, the target on x > 0"),
        study=study,
        targets=targets,
        mesh=MeshGuidance(sizes=(0.005, 0.0025, 0.00125), curved=False, conformal_interfaces=False,
                          notes="the bars must not share nodes; wave fronts spread over a few elements and ring"),
        traps=[
            "The bars are two bodies that only touch: merged nodes would make one bar of them.",
            "Stress steps are not smooth fields: read plateaus, not fronts.",
            "The mean speed of a bar is its momentum over its mass, not the velocity of one point: a bar that keeps "
            "vibrating has no single velocity.",
            "With equal impedances the ends stay together without force after the shorter bar is unloaded, until the "
            "longer bar's wave returns: a gap that stays shut is not a force.",
        ],
        notes=[*notes,
               f"transit times {t1 * 1e6:.3f} and {t2 * 1e6:.3f} us, impedance ratio {ref['impedance_1'] / ref['impedance_2']:.4f}, "
               f"contact time {ref['contact_time'] * 1e6:.3f} us, final speeds {ref['final_speed_1']:.6g} and "
               f"{ref['final_speed_2']:.6g} m/s, restitution {ref['restitution']:.6g}",
               f"results are needed at every transit time of the striker / {OUTPUTS_PER_TRANSIT}; the run lasts {outputs} outputs",
               f"of the energies at the end {ref['vibration_energy_1']:.4g} J (striker) and {ref['vibration_energy_2']:.4g} J (target) "
               "are vibration, the rest is the motion of the centre of mass"],
    )
