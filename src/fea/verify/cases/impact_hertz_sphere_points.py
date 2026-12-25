"""The Hertz impact of ``impact_hertz_sphere`` with contact at points inside the surface triangles.

Geometry, material, speed and closed form are those of ``impact_hertz_sphere``. The engine key
``explicit_contact_scheme`` = "points" is the one difference, and the stress at the first point of contact is held
to a band that only this contact method meets.
"""

from __future__ import annotations

from pathlib import Path

from fea.verify import analytic

from . import impact_hertz_sphere as nodes_case
from ._impact import relative_bands, write_quarter_ball
from ._spec import recipe
from .base import BenchmarkCase, GeometryFacts

CASE_ID = "impact_hertz_sphere_points"
PARAMS = nodes_case.PARAMS
#: The engine key and the value this case runs with.
SCHEME_KEY, SCHEME = "explicit_contact_scheme", "points"
#: The stress at the first point of contact. Measured on the coarse, medium and fine mesh: 0.87 % below, 1.34 % above
#: and 0.68 % below Hertz. Contact at nodes, the default, is 2.8, 7.0 and 17.0 % below on the same meshes.
TOL_CONTACT_STRESS_WARN = 0.02
TOL_CONTACT_STRESS_FAIL = 0.03
STRESS_TARGET = "contact_szz_at_peak"


def build_geometry(out_dir: Path, *, radius: float, clearance: float, cap: float) -> Path:
    """A quarter of the ball (x >= 0, y >= 0) touching the plane z = 0 at the origin."""
    return write_quarter_ball(out_dir, CASE_ID, radius, clearance, cap)


def geometry_facts(*, radius: float, clearance: float, cap: float) -> GeometryFacts:
    return nodes_case.geometry_facts(radius=radius, clearance=clearance, cap=cap)


def reference() -> analytic.Reference:
    return nodes_case.reference()


def case() -> BenchmarkCase:
    parent = nodes_case.case()
    solver = parent.study.solver.model_copy(update={"extra": {**parent.study.solver.extra, SCHEME_KEY: SCHEME}})
    study = parent.study.model_copy(update={"name": CASE_ID, "solver": solver})
    bands = relative_bands(TOL_CONTACT_STRESS_WARN, TOL_CONTACT_STRESS_FAIL)
    targets = [t.model_copy(update={"tolerances": bands}) if t.name == STRESS_TARGET else t for t in parent.targets]
    assert sum(t.name == STRESS_TARGET for t in targets) == 1
    return parent.model_copy(update={
        "id": CASE_ID,
        "title": "Hertz impact of an elastic ball on a rigid plane, contact at points",
        "summary": parent.summary + " This is impact_hertz_sphere run with the contact method 'points', which integrates "
        "the contact pressure over the surface triangles: the stress at the first point of contact then follows Hertz, "
        "and the case holds it to 3 %.",
        "geometry": recipe(__name__, PARAMS, parent.geometry.description),
        "study": study,
        "targets": targets,
        "traps": [
            *(t for t in parent.traps if "does not converge" not in t),
            "The contact method is an engine key, solver.extra['explicit_contact_scheme'] = 'points'. The default, 'nodes', "
            "reads the stress at the first point of contact 2.8, 7.0 and 17.0 % low on the three meshes and does not settle; "
            "with 'points' it is 0.87 % below, 1.34 % above and 0.68 % below.",
            "Force and contact time are a little closer with 'points' as well: the largest force is 1.7, 2.7 and 2.9 % above "
            "Hertz on the three meshes (2.9, 3.3 and 3.4 % with 'nodes'), the contact 0.0, 1.2 and 1.4 % shorter (1.4, 2.0 and "
            "2.0 %). Both are read from records a fortieth of the contact time apart.",
        ],
        "notes": [*parent.notes, "the same mesh sizes as impact_hertz_sphere, so the two cases differ in the contact method alone"],
    })
