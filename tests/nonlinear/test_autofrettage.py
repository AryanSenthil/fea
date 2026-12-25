"""Autofrettage of a thick sphere through the study adapter: pressed past yield, unloaded, compared with the closed form.

Tests B1 to B3 of research/synthesis/stream-1-load-history-design.md. The closed form and the mesh are in ``sphere_cases.py``; the gates are
those of section 5.5 of that design for the mesh (6, 8). They find a wrong history: a peak pressure only 1 % low moves the hoop
stress at the bore by more than 2 %, the plastic strain by 3.5 % and the displacement of the bore by more than 5 %.
"""

import event_cases as ec
import numpy as np
import pytest
import sphere_cases as sc

HARDENINGS = {"perfectly plastic": 0.0, "hardening": 10e9}
#: Gates after unloading on the mesh (6, 8): stresses over the yield stress, the others relative to the exact value.
GATES = {"hoop rms": 0.005, "hoop max": 0.02, "radial max": 0.02, "bore hoop": 0.01, "peeq": 0.025, "u(a)": 0.015, "u(b)": 0.011}
#: The two study types with equal increments are one calculation (amendment 10).
SAME_TOL = 1e-12


def _errors(mesh, sphere: sc.Sphere, step, exact) -> dict[str, float]:
    """The errors of one state against the closed form, in the measures of ``GATES``."""
    r, radial, hoop = sc.radial_and_hoop(sc.point_positions(mesh), step.elem_fields["stress_ip"])
    want = exact(r)
    bore, outside = mesh.face_nodes(sc.INNER), mesh.face_nodes(sc.OUTER)
    _, _, nodal = sc.radial_and_hoop(mesh.nodes[bore], step.node_fields["stress"][bore])
    at_bore = exact(sphere.a)
    out = {"hoop rms": float(np.sqrt(np.mean((hoop - want["hoop"]) ** 2))) / sphere.Y,
           "hoop max": float(np.abs(hoop - want["hoop"]).max()) / sphere.Y,
           "radial max": float(np.abs(radial - want["radial"]).max()) / sphere.Y,
           "bore hoop": abs(float(nodal.mean() / at_bore["hoop"]) - 1.0),
           "peeq": float(np.abs(step.elem_fields["plastic_strain_ip"] - want["peeq"]).max() / at_bore["peeq"])}
    for name, nodes, radius in (("u(a)", bore, sphere.a), ("u(b)", outside, sphere.b)):
        outward = np.einsum("ij,ij->i", step.node_fields["displacement"][nodes], mesh.nodes[nodes]) / radius
        out[name] = float(np.abs(outward / exact(radius)["u"] - 1.0).max())
    return out


@pytest.mark.parametrize("hardening", HARDENINGS)
@pytest.mark.parametrize("study_type", ec.EVENT_TYPES)
def test_b1_the_residual_state_is_the_closed_form(study_type, hardening):
    sphere = sc.Sphere(H=HARDENINGS[hardening])
    mesh = ec.octant(sphere, 6, 8)
    result = ec.run(mesh, ec.sphere_study(sphere, study_type))
    peak, end = ec.at_time(result, 0.5 * ec.DURATION), result.steps[-1]
    assert end.value == ec.DURATION and result.summary["completed"] is True
    errors = _errors(mesh, sphere, end, sphere.unloaded)
    print(f"\nB1, {study_type}, {hardening}, p/Y {sphere.pressure / sphere.Y:.4f}, unloaded: " + ", ".join(f"{k} {v:.4f}" for k, v in errors.items()))
    print("at the peak: " + ", ".join(f"{k} {v:.4f}" for k, v in _errors(mesh, sphere, peak, sphere.loaded).items()))
    assert all(errors[name] <= gate for name, gate in GATES.items()), errors
    # the way back is elastic: nothing flows, and what flowed on the way up stays to the last bit
    assert np.array_equal(end.elem_fields["plastic_strain_ip"], peak.elem_fields["plastic_strain_ip"])
    back = [entry for entry in result.summary["increment_history"] if entry["load_factor"] > 0.5]
    assert len(back) == 5 and all(entry["yielding_points"] == 0 for entry in back)
    assert result.summary["cuts"] == 0 and ec.status(result)["equilibrium"] == "pass"


@pytest.mark.parametrize("hardening", HARDENINGS)
def test_b2_a_finer_mesh_is_closer_to_the_closed_form(hardening):
    sphere = sc.Sphere(H=HARDENINGS[hardening])
    coarse, fine = (_errors(mesh, sphere, ec.run(mesh, ec.sphere_study(sphere)).steps[-1], sphere.unloaded)
                    for mesh in (ec.octant(sphere, 4, 6), ec.octant(sphere, 8, 12)))
    better = {name: coarse[name] / fine[name] for name in ("hoop rms", "u(a)")}
    print(f"\nB2, {hardening}, errors fall from the mesh (4, 6) to (8, 12) by: " + ", ".join(f"{k} {v:.2f}" for k, v in better.items()))
    assert min(better.values()) >= 2.0


@pytest.mark.parametrize("hardening", HARDENINGS)
def test_b3_both_study_types_give_one_and_the_same_state(hardening):
    sphere = sc.Sphere(H=HARDENINGS[hardening])
    mesh = ec.octant(sphere, 6, 8)
    a, b = (ec.run(mesh, ec.sphere_study(sphere, study_type)).steps[-1] for study_type in ec.EVENT_TYPES)
    apart = {name: ec.largest_apart(getattr(a, kind)[name], getattr(b, kind)[name])
             for kind, name in (("node_fields", "displacement"), ("elem_fields", "stress_ip"), ("elem_fields", "plastic_strain_ip"))}
    print(f"\nB3, {hardening}: " + ", ".join(f"{k} {v:.1e}" for k, v in apart.items()))
    assert max(apart.values()) <= SAME_TOL
