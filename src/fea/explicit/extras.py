"""The keys the explicit engine reads from ``study.solver.extra``: name, default, meaning.

This table is the one place these defaults are written: ``fea.explicit.options`` and ``fea.explicit.contact`` take
their constants from it, and the unknown-key check and the descriptions read it. It imports nothing, so reading it
costs nothing. Its keys act in ``dynamic`` and ``quasi_static`` studies with ``transient.scheme`` "explicit" only; a
key that starts with ``explicit_`` and is not here is refused. The forms of the longer ones are in
``fea.explicit.study_plan`` and ``fea.explicit.study_contact``.
"""

from __future__ import annotations

from typing import Any

#: key -> (default, what it does). ``None``: the text says what happens when it is not given.
EXTRA_OPTIONS: dict[str, tuple[Any, str]] = {
    # older names of fields of the study: an input given both ways is refused
    "explicit_initial_velocity": (None, "Start velocity [vx, vy, vz] in m/s of every body, or a mapping of body id to one (older name of initial_velocity). Not given: at rest."),
    "explicit_rigid_walls": (None, "Rigid planes to hit, each {point, normal} with optional friction (0), velocity, faces, name and penalty (older name of rigid_walls, which has no faces and penalty). Not given: none."),
    "explicit_general_contact": (None, "true, or {friction (0), bodies}: every outer face can touch every other one (older name of general_contact); a face in a contact pair of the study is left to that pair. Not given: only named contacts act."),
    "explicit_pressure": (None, "dead: a pressure keeps its first direction and area although large deformation is on; follower: it follows the deformed surface (older name of nonlinear.pressure). Not given: follower with large deformation, dead without."),
    # material, mass and loads
    "explicit_material_model": ("auto", "Material model by name (linear, neo_hookean, svk, j2), for all bodies or per body id; auto takes it from large_deformation, plasticity and the materials."),
    "explicit_mass_scaling_dt": (None, "Raise the mass of small elements until they allow this time step, in s. Not given: no mass is added in a dynamic event; in a quasi-static one duration / explicit_quasi_static_steps."),
    "explicit_quasi_static_steps": (50_000, "Time steps a quasi-static event should take; its mass is raised to get there. More steps are slower and closer to a slow event."),
    "explicit_body_acceleration": (None, "Accelerations in m/s^2 on every body, like gravity, each {acceleration, amplitude} (a shaken base). Not given: none."),
    # time step, damping of shocks and the energy check
    "explicit_dt_safety": (0.9, "Share of the largest stable time step that is used (above 0, up to 1). Lower it when a run diverges."),
    "explicit_bulk_viscosity": ((0.06, 1.2), "[linear, quadratic] viscosity that spreads a shock over a few elements and damps the ringing behind it; [0, 0] switches it off."),
    "explicit_energy_balance_limit": (0.05, "The run stops when the energy balance is off by more than this share of the largest energy."),
    "explicit_energy_interval": (None, "Time between two energy and contact records, in s. Not given: duration / 200, and duration / 1000 with contact."),
    "explicit_store_ip_fields": (False, "Also store stress and plastic strain at the integration points in every output step."),
    "explicit_peak_stress": (True, "Follow the highest von Mises stress of every element at every time step, so that a peak between two stored times is not missed. Off: 2 to 7 % faster, and the highest stress is that of the stored times only."),
    "explicit_max_chunk_steps": (64, "Time steps run on the card between two looks of the host. It changes the time, not the answer."),
    # contact
    "explicit_contact_penalty": (0.05, "Contact stiffness, as a share of the stiffness scale of the elements. Higher: less give in the contact, smaller time steps; far above 1 a run can diverge."),
    "explicit_contact_scheme": ("nodes", "Where contact acts: at the surface nodes (nodes), or at points inside the surface triangles (points: better stress at the contact, unreliable friction, slower)."),
    "explicit_contact_friction_stiffness": (1.0, "Stiffness that holds a sticking contact, as a multiple of the contact stiffness."),
    "explicit_contact_max_penetration": (0.5, "A node deeper than this share of the element height behind a surface is let through, without force, and counted."),
    "explicit_contact_initial_penetration": ("refuse", "Parts that overlap at the start: refuse the run, offset (take it as touching, without force) or allow (start with the force)."),
    "explicit_contact_initial_penetration_tolerance": (1.0e-5, "An overlap at the start below this share of the facet size counts as touching."),
    "explicit_contact_search_margin": (0.25, "How far around a node facets are looked for, as a share of the smallest contact element."),
    "explicit_contact_search_speed_factor": (4.0, "How much the search for contact reaches further as parts move faster."),
    "explicit_contact_max_candidates": (32, "Facets kept in the list of each node."),
    "explicit_contact_frequency_floor": (None, "Contact stiffness the time step allows for before anything touches, on the scale of the penalty. Not given: the penalty for a wall, three times it for two surfaces."),
}


def default_of(name: str) -> Any:
    """The default of one key of the table."""
    return EXTRA_OPTIONS[name][0]
