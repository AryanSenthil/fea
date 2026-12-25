"""Explicit dynamics on the GPU: the engine of the "dynamic event" study type, and of slow events with mass scaling.

Central differences with a lumped (HRZ) mass on 10-node tetrahedra, linear, hyperelastic and J2-plastic
materials, energy accounting, and penalty contact with Coulomb friction between bodies and against rigid walls.
``run_explicit`` is the engine (see ``fea.explicit.solver`` for what is and is not modelled);
``run_explicit_study`` runs a study of the platform on it and ``supported`` says whether it can (see
``fea.explicit.study``). Contact is described by ``SurfacePair`` and ``RigidWall`` records in a ``ContactSetup``.

Names load on first use, so importing the package loads neither Warp nor NumPy.
"""

from fea._lazy import lazy

__getattr__, __dir__, __all__ = lazy(__name__, {
    # the engine
    "run_explicit": "solver", "internal_forces": "solver", "pressure_forces": "solver", "moment_forces": "solver", "lumped_mass": "setup", "stable_time_step": "setup",
    "ExplicitOptions": "options", "ExplicitResult": "options", "NodalLoad": "options", "PrescribedMotion": "options",
    "FacePressure": "options", "FaceMoment": "options", "ThermalStrain": "options", "SlidingPlane": "options", "PlasticState": "options",
    "ENERGY_KEYS": "options", "CONTACT_ENERGY_KEYS": "options", "THERMAL_ENERGY_KEYS": "options",
    # contact
    "ContactSetup": "options", "SurfacePair": "contact", "RigidWall": "contact", "ContactOptions": "contact",
    "ContactReport": "contact", "ExplicitContact": "contact", "build_contact": "contact", "exterior_faces": "contact_surface",
    # studies of the platform
    "run_explicit_study": "study", "supported": "study",
})
