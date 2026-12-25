"""The Hertz case ``hertz_sphere_flat`` on the meshes of its own recipe, for the tests of contact. This file holds no tests.

``hertz(level, folder)`` builds the geometry, imports and meshes it as the verification harness does, and returns the mesh, the
resolved study and the faces by name. The closed form is written out here: ``a = (3 F R / (4 E*))^(1/3)``, ``p0 = 3 F / (2 pi a^2)``,
``1 / E* = 2 (1 - nu^2) / E``.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fea.core.study import StudySpec, resolve_study
from fea.core.workspace import Workspace

LEVELS = ("coarse", "medium", "fine")
FORCE, RADIUS, YOUNG, POISSON = 1.0e4, 0.05, 210e9, 0.3  # N on the full ball, m, Pa
QUARTER = FORCE / 4.0
E_STAR = YOUNG / (2.0 * (1.0 - POISSON**2))
A = (3.0 * FORCE * RADIUS / (4.0 * E_STAR)) ** (1.0 / 3.0)
P0 = 3.0 * FORCE / (2.0 * math.pi * A**2)


def hertz(level: str, folder: Path) -> SimpleNamespace:
    """Mesh, resolved study, materials and face ids of one level. Skips the test where the geometry engine or Gmsh is not there."""
    pytest.importorskip("OCP")
    if importlib.util.find_spec("gmsh") is None:  # looked up, never imported: Gmsh must not load beside OCP
        pytest.skip("gmsh is not installed")
    from fea.geometry.select import resolver_for
    from fea.geometry.store import import_step
    from fea.mesh.generate import generate_mesh
    from fea.verify.cases import hertz_sphere_flat

    case = hertz_sphere_flat.case()
    workspace = Workspace(folder / "workspace").ensure()
    model = import_step(case.build_geometry(folder / "step"), workspace, name=case.id)
    assert model.gate.passed
    select_faces, select_bodies = resolver_for(model)
    study = resolve_study(case.study_for(level), select_faces, select_bodies)
    mesh = generate_mesh(model, study.mesh, workspace=workspace, timeout=600.0)
    material = hertz_sphere_flat.MATERIAL
    assert (material.youngs_modulus, material.poisson_ratio) == (YOUNG, POISSON)
    return SimpleNamespace(mesh=mesh, study=study, materials={int(b): material for b in mesh.body_ids()},
                           face={face.name: int(face.id) for face in model.faces})


def in_house(study: StudySpec, *, whole: bool = False, device: str = "auto", large: bool = False, **extra) -> StudySpec:
    """The study with its contact solved in-house; ``whole`` puts the load on in one increment."""
    solver = study.solver.model_copy(update={"device": device, "extra": {**study.solver.extra, "nl_contact_method": "stiffness", **extra}})
    change = {"large_deformation": large, **({"initial_increment": 1.0, "max_increment": 1.0} if whole else {})}
    return study.model_copy(update={"solver": solver, "nonlinear": study.nonlinear.model_copy(update=change)})


def centre_stress(case: SimpleNamespace, step) -> dict[str, float]:
    """The stress across the contact at the first point of contact over ``-p0``, minus 1, in the ball and in the block."""
    at = np.flatnonzero(np.linalg.norm(case.mesh.nodes, axis=1) < 1e-9)
    ball = set(case.mesh.face_nodes(case.face["ball_surface"]).tolist())
    assert at.size == 2  # the origin lies in both bodies
    return {"ball" if int(n) in ball else "block": float(step.node_fields["stress"][n, 2] / -P0 - 1.0) for n in at}


def radius_from_moment(contacts, u: np.ndarray) -> float:
    """The contact radius from the second moment of the pressure over that of Hertz, minus 1: ``sum(F r^2) / sum(F) = 2 a^2 / 5``."""
    force = contacts.weight * contacts.pressure(contacts.gap(u))
    place = np.einsum("na,nai->ni", contacts.shape, contacts.mesh.nodes[contacts.nodes])
    return math.sqrt(2.5 * float(force @ (place[:, 0] ** 2 + place[:, 1] ** 2)) / float(force.sum())) / A - 1.0
